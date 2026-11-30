"""Patch isolated SGLang tree for Full-Stack Attention TP2 + MoE EP2 (K=64 = 32 disjoint full experts/rank):
  1. KTEPWrapperMethod EP2 residency layout (rank 0: 0..31, rank 1: 32..63 initially; CPU skips all 64).
  2. FusedMoE._map_global_expert_id_to_local_expert_id preserves global 0..63 during checkpoint load.
  3. Fail-fast EP2 streaming prefill: each rank streams E=128 full I=2048 experts, masks out-of-shard routes
     to weight=0, then AllReduces across EP2 ranks.
  4. Dynamic inline residency under EP2: each rank picks top-32 from its 128-expert shard (zero cross-rank
     weight transfer), exchanges [43, 32] IDs in one 11 KB all_gather at layer 42, updates local NPU masks (32)
     and rank-0 CPU mask (64 = r0_top32 U r1_top32), logs cross-rank resident_digest & ep2 vs global64 share.
  5. Zero-extra-sync NPU-event prefill profiler (KT_TP2_PREFILL_PROFILE=1).
"""
import hashlib
import json
from pathlib import Path
import shutil
import sys

BASE = 'python/sglang/srt/layers/moe/'
EXPECTED_BASE_SHA = {
    BASE + 'kt_ep_wrapper.py': '04a54a8aff6db034cb41f402ef4f27cb95f32cb2c80b2cf3a1536421b195e1b3',
    BASE + 'kt_stream_prefill.py': '5afa161f09c9d4af808d1f3bad23d670edc20879c1016d1ab1cd26941e4559d4',
    BASE + 'fused_moe_triton/layer.py': '53ac234dce482d88feb19cacf3a4e375a2b0c8b8396e4dac1b2719a5ba3dffde',
}


def once(text, old, new):
    count = text.count(old)
    if count != 1:
        raise ValueError(f'Anchor count={count} (expected 1): {old[:120]!r}')
    return text.replace(old, new, 1)


def patch_ep_wrapper(text: str) -> str:
    text = once(
        text,
        '        if server_args.tp_size != 1 or server_args.ep_size != 1:\n'
        '            raise ValueError(\n'
        '                "KT expert offload on NPU currently supports only "\n'
        '                "--tensor-parallel-size 1 and --expert-parallel-size 1"\n'
        '            )',
        '        experimental_ep2 = (\n'
        '            os.environ.get("KT_NPU_EXPERIMENTAL_EP2") == "1"\n'
        '            and server_args.tp_size == 2\n'
        '            and server_args.ep_size == 2\n'
        '            and server_args.kt_num_gpu_experts == 64\n'
        '            and server_args.kt_expert_placement_strategy == "prefix"\n'
        '            and not server_args.enable_eplb\n'
        '        )\n'
        '        if (server_args.tp_size != 1 or server_args.ep_size != 1) and not experimental_ep2:\n'
        '            raise ValueError(\n'
        '                "KT expert offload on NPU currently supports only "\n'
        '                "--tensor-parallel-size 1 and --expert-parallel-size 1"\n'
        '            )',
    )
    text = once(
        text,
        '        self.override_num_local_experts = True\n',
        '        self.npu_ep2 = os.environ.get("KT_NPU_EXPERIMENTAL_EP2") == "1"\n'
        '        self.cpu_gpu_experts_mask = self.gpu_experts_mask\n'
        '        _par = get_parallel()\n'
        '        self.ep_rank = int(_par.moe_ep_rank)\n'
        '        self.ep_size = int(_par.moe_ep_size)\n'
        '        self.tp_size = int(_par.moe_tp_size)\n'
        '        if self.npu_ep2:\n'
        '            if (_par.tp_size, _par.moe_ep_size, _par.moe_tp_size) != (2, 2, 1):\n'
        '                raise ValueError("EP2 requires TP2 attention / EP2 experts / MoE TP1")\n'
        '            if self.num_gpu_experts != 64 or self.gpu_experts_mask.numel() != 256:\n'
        '                raise ValueError("EP2 requires 64 globally resident experts out of 256")\n'
        '            _start = self.ep_rank * 32\n'
        '            _cpu_skip = torch.tensor([i < 64 for i in range(256)], dtype=torch.bool, device="cpu")\n'
        '            if not torch.equal(self.gpu_experts_mask.cpu(), _cpu_skip):\n'
        '                raise ValueError("EP2 requires prefix residency and identity expert placement")\n'
        '            _local_mask = [_start <= i < _start + 32 for i in range(256)]\n'
        '            _slots = [i - _start if _local_mask[i] else -1 for i in range(256)]\n'
        '            self.gpu_experts_mask = torch.tensor(_local_mask, dtype=torch.bool, device="cpu")\n'
        '            self.logical_to_gpu_index = torch.tensor(_slots, dtype=torch.long, device="cpu")\n'
        '            self.num_gpu_experts = 32\n'
        '        self.override_num_local_experts = True\n',
    )
    text = once(
        text,
        '        self.global_num_experts = num_experts\n',
        '        if self.npu_ep2:\n'
        '            if num_experts != 128 or intermediate_size_per_partition != 2048:\n'
        '                raise ValueError(f"Unexpected EP2 model geometry: num_experts={num_experts}, I={intermediate_size_per_partition}")\n'
        '            num_experts = 256\n'
        '        self.global_num_experts = num_experts\n',
    )
    text = once(
        text,
        '                gpu_experts_mask=self.gpu_experts_mask,\n',
        '                gpu_experts_mask=self.cpu_gpu_experts_mask if self.npu_ep2 else self.gpu_experts_mask,\n',
    )
    text = once(
        text,
        '            self.wrapper.load_weights(physical_to_logical_map_cpu)\n',
        '            if self.npu_ep2 and not torch.equal(\n'
        '                physical_to_logical_map_cpu.cpu().to(torch.long), torch.arange(256, device="cpu")\n'
        '            ):\n'
        '                raise ValueError("EP2 trial does not support expert placement remapping")\n'
        '            self.wrapper.load_weights(physical_to_logical_map_cpu)\n',
    )
    text = once(
        text,
        '        return int(self.logical_to_gpu_index[logical_expert_id].item())\n',
        '        slot = int(self.logical_to_gpu_index[logical_expert_id].item())\n'
        '        if self.npu_ep2 and slot >= 0:\n'
        '            if "_ep2_loaded_ids" not in self.__dict__:\n'
        '                self._ep2_loaded_ids = set()\n'
        '            self._ep2_loaded_ids.add(logical_expert_id)\n'
        '        return slot\n',
    )
    text = once(
        text,
        '        # 3. Load CPU weights using KT wrapper\n',
        '        if self.npu_ep2:\n'
        '            _start = self.ep_rank * 32\n'
        '            _expected = torch.arange(256, device=self.gpu_experts_mask.device)\n'
        '            if not torch.equal(self.gpu_experts_mask, (_expected >= _start) & (_expected < _start + 32)):\n'
        '                raise ValueError("EP2 local residency changed")\n'
        '            if (self.wrapper is not None) != (self.tp_rank == 0):\n'
        '                raise ValueError("EP2 CPU executor duplicated or missing")\n'
        '            if self.__dict__.get("_ep2_loaded_ids", set()) != set(range(_start, _start + 32)):\n'
        '                raise ValueError("EP2 checkpoint loader did not visit the assigned 32 global experts")\n'
        '            _shapes = {k: list(getattr(layer, k).shape) for k in ("w13_weight", "w2_weight")}\n'
        '            if _shapes != {"w13_weight": [32, 4096, 4096], "w2_weight": [32, 2048, 4096]}:\n'
        '                raise ValueError(f"EP2 full-expert weight shapes differ: {_shapes}")\n'
        '            logger.warning(\n'
        '                "[KT EP2 AUDIT] layer=%s rank=%s start=%s stop=%s local=32 global=64 "\n'
        '                "cpu_experts=192 moe_tp=1 intermediate=2048 cpu_owner=%s shapes=%s",\n'
        '                self.kt_config.layer_idx, self.ep_rank, _start, _start + 32,\n'
        '                self.tp_rank == 0, _shapes,\n'
        '            )\n\n'
        '        # 3. Load CPU weights using KT wrapper\n',
    )
    return text


def patch_layer(text: str) -> str:
    anchor = '    def _map_global_expert_id_to_local_expert_id(self, expert_id: int) -> int:\n'
    return once(
        text,
        anchor,
        anchor
        + '        if isinstance(self.quant_method, KTEPWrapperMethod) and getattr(self.quant_method, "npu_ep2", False):\n'
        + '            return expert_id if 0 <= expert_id < 64 else -1\n',
    )


def patch_stream_prefill(text: str) -> str:
    # 0. Profiler globals
    text = once(
        text,
        'logger = logging.getLogger(__name__)',
        'logger = logging.getLogger(__name__)\n'
        '_KT_TP2_PREFILL_PROFILE = os.environ.get("KT_TP2_PREFILL_PROFILE", "") == "1"\n'
        '_PROF_EVENTS: dict = {}\n'
        '_PROF_HOST: dict = {}',
    )
    # 1. maybe_reserve_slot: allow rank 1 under EP2 and reserve E // ep_size slot
    text = once(
        text,
        '    if not _KT_PREFILL_STREAM or wrapper.tp_rank != 0:\n'
        '        return',
        '    _ep2_ok = os.environ.get("KT_NPU_EXPERIMENTAL_EP2") == "1"\n'
        '    if not _KT_PREFILL_STREAM or (wrapper.tp_rank != 0 and not _ep2_ok):\n'
        '        return',
    )
    text = once(
        text,
        '            if E and H and I:\n'
        '                from sglang.srt.layers.moe.kt_prefill_opt import ENABLED as _OPT_EN\n'
        '                (reserve_slot if _OPT_EN else reserve_slot_depool)(E, H, I, dev)\n'
        '            return',
        '            if E and H and I:\n'
        '                from sglang.srt.layers.moe.kt_prefill_opt import ENABLED as _OPT_EN\n'
        '                _ep_sz = int(getattr(wrapper, "ep_size", 1)) if _ep2_ok else 1\n'
        '                _e_slot = E // _ep_sz if _ep_sz > 1 else E\n'
        '                (reserve_slot if _OPT_EN else reserve_slot_depool)(_e_slot, H, I, dev)\n'
        '            return',
    )
    # 2. _streaming_forward: EP2 masked shard streaming + AllReduce + fail-fast + zero-sync profiler
    old_sf = (
        'def _streaming_forward(layer_idx, x, topk_output, top_k, num_experts) -> torch.Tensor:\n'
        '    from sglang.srt.layers.moe.kt_prefill_opt import stream_layer_weights\n'
        '    w13, s13b, w2, s2b = stream_layer_weights(layer_idx, x.device)\n'
        '    out = _streaming_fused_experts(\n'
        '        hidden_states=x,\n'
        '        w13=w13,\n'
        '        w13_scale=s13b,\n'
        '        w2=w2,\n'
        '        w2_scale=s2b,\n'
        '        topk_weights=topk_output.topk_weights,\n'
        '        topk_ids=topk_output.topk_ids,\n'
        '        top_k=top_k,\n'
        '        num_experts=num_experts,\n'
        '    )\n\n'
        '    # Dynamic resident: the W8A8 path gathers from the resident W8A8 pool at the end of the\n'
        '    # prefill; the depool path gathers the hot-K experts out of the weights it just converted.\n'
        '    if _KT_DYN_RESIDENT:\n'
        '        E, _, _, num_layers = _get_cfg()\n'
        '        if _KT_MXFP4_DEPOOL:\n'
        '            try:\n'
        '                _apply_resident_layer_depool(layer_idx, topk_output, w13, s13b, w2, s2b)\n'
        '            except Exception as e:\n'
        '                logger.warning(\n'
        '                    "[KT_STREAM] inline resident L%d failed (%s); static set kept",\n'
        '                    layer_idx,\n'
        '                    repr(e)[:140],\n'
        '                )\n'
        '        else:'
    )
    new_sf = (
        'def _prof_layer_events(layer_idx: int):\n'
        '    ev = _PROF_EVENTS.get(layer_idx)\n'
        '    if ev is None:\n'
        '        ev = tuple(torch.npu.Event(enable_timing=True) for _ in range(5))\n'
        '        _PROF_EVENTS[layer_idx] = ev\n'
        '    return ev\n\n'
        'def _streaming_forward(\n'
        '    layer_idx, x, topk_output, top_k, num_experts,\n'
        '    ep_rank=0, ep_size=1, tp_reduce_needed=False,\n'
        ') -> torch.Tensor:\n'
        '    import time as _t\n'
        '    from sglang.srt.layers.moe.kt_prefill_opt import stream_layer_weights\n'
        '    if _KT_TP2_PREFILL_PROFILE:\n'
        '        t_enter = _t.perf_counter_ns()\n'
        '        if layer_idx == 0:\n'
        '            _PROF_HOST.clear()\n'
        '            _PROF_HOST["req_start_ns"] = t_enter\n'
        '            _PROF_HOST["tokens"] = int(x.shape[0])\n'
        '            _PROF_HOST["inter_layer_ms"] = 0.0\n'
        '            _PROF_HOST["host_enqueue_ms"] = 0.0\n'
        '            _PROF_HOST["final_mask_ms"] = 0.0\n'
        '        elif "last_exit_ns" in _PROF_HOST:\n'
        '            _PROF_HOST["inter_layer_ms"] += (t_enter - _PROF_HOST["last_exit_ns"]) / 1e6\n'
        '    w13, s13b, w2, s2b = stream_layer_weights(\n'
        '        layer_idx, x.device, ep_rank=ep_rank, ep_size=ep_size,\n'
        '    )\n'
        '    t_after_conv = _t.perf_counter_ns() if _KT_TP2_PREFILL_PROFILE else 0\n'
        '    ev = _prof_layer_events(layer_idx) if _KT_TP2_PREFILL_PROFILE else None\n'
        '    if ev is not None:\n'
        '        ev[0].record()\n'
        '    if ep_size > 1:\n'
        '        e_local = num_experts // ep_size\n'
        '        ep_start = ep_rank * e_local\n'
        '        ep_end = ep_start + e_local\n'
        '        t_ids = topk_output.topk_ids\n'
        '        t_w = topk_output.topk_weights\n'
        '        in_shard = (t_ids >= ep_start) & (t_ids < ep_end)\n'
        '        local_ids = torch.where(in_shard, t_ids - ep_start, torch.zeros_like(t_ids))\n'
        '        local_w = torch.where(in_shard, t_w, torch.zeros_like(t_w))\n'
        '        out = _streaming_fused_experts(\n'
        '            hidden_states=x,\n'
        '            w13=w13,\n'
        '            w13_scale=s13b,\n'
        '            w2=w2,\n'
        '            w2_scale=s2b,\n'
        '            topk_weights=local_w,\n'
        '            topk_ids=local_ids,\n'
        '            top_k=top_k,\n'
        '            num_experts=e_local,\n'
        '        )\n'
        '    else:\n'
        '        out = _streaming_fused_experts(\n'
        '            hidden_states=x,\n'
        '            w13=w13,\n'
        '            w13_scale=s13b,\n'
        '            w2=w2,\n'
        '            w2_scale=s2b,\n'
        '            topk_weights=topk_output.topk_weights,\n'
        '            topk_ids=topk_output.topk_ids,\n'
        '            top_k=top_k,\n'
        '            num_experts=num_experts,\n'
        '        )\n'
        '    if ev is not None:\n'
        '        ev[1].record()\n'
        '    if tp_reduce_needed:\n'
        '        from sglang.srt.distributed import tensor_model_parallel_all_reduce\n'
        '        out = tensor_model_parallel_all_reduce(out)\n'
        '    if ev is not None:\n'
        '        ev[2].record()\n\n'
        '    # Dynamic resident: fail-fast when ep_size > 1 to prevent cross-rank slot/mask divergence.\n'
        '    if _KT_DYN_RESIDENT:\n'
        '        E, _, _, num_layers = _get_cfg()\n'
        '        if _KT_MXFP4_DEPOOL:\n'
        '            try:\n'
        '                _apply_resident_layer_depool(\n'
        '                    layer_idx, topk_output, w13, s13b, w2, s2b,\n'
        '                    ep_rank=ep_rank, ep_size=ep_size, prof_events=ev,\n'
        '                )\n'
        '            except Exception as e:\n'
        '                if ep_size > 1:\n'
        '                    logger.error("[KT_STREAM] fatal EP2 inline resident L%d error: %s", layer_idx, repr(e))\n'
        '                    raise\n'
        '                logger.warning(\n'
        '                    "[KT_STREAM] inline resident L%d failed (%s); static set kept",\n'
        '                    layer_idx,\n'
        '                    repr(e)[:140],\n'
        '                )\n'
        '        else:'
    )
    text = once(text, old_sf, new_sf)

    text = once(
        text,
        '    return out\n\n\ndef _hist_ids',
        '    if _KT_TP2_PREFILL_PROFILE:\n'
        '        t_exit = _t.perf_counter_ns()\n'
        '        _PROF_HOST["host_enqueue_ms"] += (t_exit - t_after_conv) / 1e6\n'
        '        _PROF_HOST["last_exit_ns"] = t_exit\n'
        '        _, _, _, _n_layers = _get_cfg()\n'
        '        if layer_idx == _n_layers - 1:\n'
        '            from sglang.srt.layers.moe import kt_prefill_opt as _kpo\n'
        '            _PROF_EVENTS[_n_layers - 1][4].synchronize()\n'
        '            opt_p = _kpo.snapshot_profile_request()\n'
        '            gmm_ms = sum(_PROF_EVENTS[i][0].elapsed_time(_PROF_EVENTS[i][1]) for i in range(_n_layers))\n'
        '            ar_ms = sum(_PROF_EVENTS[i][1].elapsed_time(_PROF_EVENTS[i][2]) for i in range(_n_layers))\n'
        '            topk_ms = sum(_PROF_EVENTS[i][2].elapsed_time(_PROF_EVENTS[i][3]) for i in range(_n_layers))\n'
        '            rcopy_ms = sum(_PROF_EVENTS[i][3].elapsed_time(_PROF_EVENTS[i][4]) for i in range(_n_layers))\n'
        '            l_recs = opt_p["layers"]\n'
        '            prof_rec = dict(\n'
        '                rank=ep_rank,\n'
        '                tokens=_PROF_HOST.get("tokens", 0),\n'
        '                wall_l0_to_l42_ms=round((t_exit - _PROF_HOST["req_start_ns"]) / 1e6, 2),\n'
        '                init_pf_ms=round(opt_p["init_pf_ms"], 2),\n'
        '                init_acl_ms=round(opt_p["init_acl_ms"], 2),\n'
        '                bg_gguf_sum_ms=round(sum(opt_p["bg_gguf_ms"].values()), 2),\n'
        '                bg_copy_sum_ms=round(sum(opt_p["bg_copy_ms"].values()), 2),\n'
        '                prefetch_wait_sum_ms=round(sum(v.get("prefetch_wait_ms", 0.0) for v in l_recs.values()), 2),\n'
        '                convert_pre_sync_sum_ms=round(sum(v.get("convert_pre_sync_ms", 0.0) for v in l_recs.values()), 2),\n'
        '                convert_exec_sum_ms=round(sum(v.get("convert_exec_ms", 0.0) for v in l_recs.values()), 2),\n'
        '                convert_cast_sum_ms=round(sum(v.get("convert_cast_ms", 0.0) for v in l_recs.values()), 2),\n'
        '                dev_gmm_sum_ms=round(gmm_ms, 2),\n'
        '                dev_allreduce_sum_ms=round(ar_ms, 2),\n'
        '                dev_topk_sum_ms=round(topk_ms, 2),\n'
        '                dev_resident_copy_sum_ms=round(rcopy_ms, 2),\n'
        '                final_mask_publish_ms=round(_PROF_HOST.get("final_mask_ms", 0.0), 2),\n'
        '                inter_layer_non_moe_ms=round(_PROF_HOST.get("inter_layer_ms", 0.0), 2),\n'
        '                host_enqueue_sum_ms=round(_PROF_HOST.get("host_enqueue_ms", 0.0), 2),\n'
        '            )\n'
        '            logger.info("[KT PREFILL PROFILE] %s", json.dumps(prof_rec, sort_keys=True))\n'
        '    return out\n\n\ndef _hist_ids',
    )

    # 3. _set_resident_masks: allow separate cpu_top_cpu (union of 64 experts for EP2)
    text = once(
        text,
        'def _set_resident_masks(wrap, top_cpu, K, E):\n'
        '    """Rewrite the routing structures so the resident set is exactly ``top_cpu``.\n\n'
        '    In place, therefore safe for both decode graph replay and the C++ side.\n'
        '    """\n'
        '    new_mask = torch.zeros(E, dtype=torch.bool)\n'
        '    new_mask[top_cpu] = True\n'
        '    l2g = torch.full((E,), -1, dtype=torch.int64)\n'
        '    l2g[top_cpu] = torch.arange(K, dtype=torch.int64)\n'
        '    wrap.gpu_experts_mask.copy_(new_mask.to(wrap.gpu_experts_mask.device))\n'
        '    wrap.logical_to_gpu_index.copy_(\n'
        '        l2g.to(\n'
        '            device=wrap.logical_to_gpu_index.device,\n'
        '            dtype=wrap.logical_to_gpu_index.dtype,\n'
        '        )\n'
        '    )\n'
        '    if wrap.wrapper is not None:  # pinned CPU mask, the C++ side reads it live\n'
        '        wrap.wrapper.gpu_experts_mask.copy_(new_mask)',
        'def _set_resident_masks(wrap, top_cpu, K, E, cpu_top_cpu=None):\n'
        '    """Rewrite the routing structures so local NPU holds ``top_cpu`` and CPU skips ``cpu_top_cpu``."""\n'
        '    new_mask = torch.zeros(E, dtype=torch.bool)\n'
        '    new_mask[top_cpu] = True\n'
        '    l2g = torch.full((E,), -1, dtype=torch.int64)\n'
        '    l2g[top_cpu] = torch.arange(K, dtype=torch.int64)\n'
        '    wrap.gpu_experts_mask.copy_(new_mask.to(wrap.gpu_experts_mask.device))\n'
        '    wrap.logical_to_gpu_index.copy_(\n'
        '        l2g.to(\n'
        '            device=wrap.logical_to_gpu_index.device,\n'
        '            dtype=wrap.logical_to_gpu_index.dtype,\n'
        '        )\n'
        '    )\n'
        '    if wrap.wrapper is not None:  # pinned CPU mask, the C++ side reads it live\n'
        '        if cpu_top_cpu is None:\n'
        '            wrap.wrapper.gpu_experts_mask.copy_(new_mask)\n'
        '        else:\n'
        '            cpu_mask = torch.zeros(E, dtype=torch.bool)\n'
        '            cpu_mask[cpu_top_cpu] = True\n'
        '            wrap.wrapper.gpu_experts_mask.copy_(cpu_mask)',
    )

    # 4. _apply_resident_layer_depool: EP2 per-shard top-32 + layer-42 single all_gather + CPU union-64 mask
    old_depool = (
        'def _apply_resident_layer_depool(L, topk_output, w13, s13b, w2, s2b):\n'
        '    """Depool: populate the decode resident slots from this layer\'s converted expert set.\n\n'
        '    ``index_select`` gathers the hot-K experts of the already-converted weights straight into\n'
        '    the resident params (zero-alloc, and a first-dim gather is format-safe on NZ).  The mask\n'
        '    updates are deferred to the last layer so no per-layer host sync is needed.  This folds the\n'
        '    decode hot-expert update into the streaming prefill at roughly zero cost.\n\n'
        '    Prerequisite (see :func:`_remap_resident_params_to_cache`): the resident params must have\n'
        '    been remapped to caching-allocator memory at model load, otherwise writing them stalls the\n'
        '    per-layer host syncs.\n'
        '    """\n'
        '    layer, wrap = _REGISTRY[L]\n'
        '    K = int(wrap.num_gpu_experts)\n'
        '    if K <= 0 or wrap.gpu_experts_mask is None or wrap.logical_to_gpu_index is None:\n'
        '        return\n'
        '    E, H, I, num_layers = _get_cfg()\n'
        '    if L == 0:\n'
        '        _RES_PEND.clear()\n'
        '    counts = torch.bincount(\n'
        '        _hist_ids(topk_output.topk_ids).to(torch.int64), minlength=E\n'
        '    )[:E]\n'
        '    top = _pick_resident_top(counts, K)\n'
        '    # index_select(..., out=<param>.data) 在目标带 ACL 私有格式(FRACTAL_NZ)时是**静默 no-op**:\n'
        '    # torch_npu 无法往 NZ 的 out 里写, 于是把 .data 返回的临时 Tensor 重绑定到一个新分配的\n'
        '    # ND tensor 并丢弃, nn.Parameter 自己的 storage 一个字节都没动 —— 无异常无告警。\n'
        '    # 紧邻的 scale 是 ND, 所以 scale 写进去了; mask/l2g 也写进去了。结果是槽位 i 用专家 i 的\n'
        '    # 权重配专家 top[i] 的 scale, 而 CPU 又因 mask 认为 top[i] 已常驻而跳过它。\n'
        '    # Tensor.copy_ 是格式感知的, 原地写 Parameter 自己的 storage(decode NPU graph 捕获的正是它)。\n'
        '    layer.w13_weight.data.copy_(torch.index_select(w13, 0, top))\n'
        '    layer.w2_weight.data.copy_(torch.index_select(w2, 0, top))\n'
        '    layer.w13_weight_scale.data.copy_(torch.index_select(s13b, 0, top))\n'
        '    layer.w2_weight_scale.data.copy_(torch.index_select(s2b, 0, top))\n'
        '    _RES_PEND[L] = (wrap, top, counts)\n'
        '    if L == num_layers - 1:\n'
        '        share_sum = 0.0\n'
        '        for _LL, (wr, tp, cnt) in sorted(_RES_PEND.items()):\n'
        '            _set_resident_masks(wr, tp.cpu(), K, E)\n'
        '            share_sum += float(cnt[tp].sum().item()) / max(float(cnt.sum().item()), 1.0)\n'
        '        n = len(_RES_PEND)\n'
        '        _RES_PEND.clear()\n'
        '        logger.info(\n'
        '            "[KT_STREAM] inline resident: top-%d x %d layers folded into prefill, share=%.3f",\n'
        '            K,\n'
        '            n,\n'
        '            share_sum / max(n, 1),\n'
        '        )'
    )
    new_depool = (
        'def _apply_resident_layer_depool(\n'
        '    L, topk_output, w13, s13b, w2, s2b, ep_rank=0, ep_size=1, prof_events=None\n'
        '):\n'
        '    layer, wrap = _REGISTRY[L]\n'
        '    K = int(wrap.num_gpu_experts)\n'
        '    if K <= 0 or wrap.gpu_experts_mask is None or wrap.logical_to_gpu_index is None:\n'
        '        return\n'
        '    E, H, I, num_layers = _get_cfg()\n'
        '    if L == 0:\n'
        '        _RES_PEND.clear()\n'
        '    counts = torch.bincount(\n'
        '        _hist_ids(topk_output.topk_ids).to(torch.int64), minlength=E\n'
        '    )[:E]\n'
        '    if ep_size > 1:\n'
        '        e_local = E // ep_size\n'
        '        ep_start = ep_rank * e_local\n'
        '        local_counts = counts[ep_start : ep_start + e_local]\n'
        '        top_local = _pick_resident_top(local_counts, K)\n'
        '        top_global = top_local + ep_start\n'
        '    else:\n'
        '        top_local = _pick_resident_top(counts, K)\n'
        '        top_global = top_local\n'
        '    if prof_events is not None:\n'
        '        prof_events[3].record()\n'
        '    layer.w13_weight.data.copy_(torch.index_select(w13, 0, top_local))\n'
        '    layer.w2_weight.data.copy_(torch.index_select(w2, 0, top_local))\n'
        '    layer.w13_weight_scale.data.copy_(torch.index_select(s13b, 0, top_local))\n'
        '    layer.w2_weight_scale.data.copy_(torch.index_select(s2b, 0, top_local))\n'
        '    if prof_events is not None:\n'
        '        prof_events[4].record()\n'
        '    _RES_PEND[L] = (wrap, top_global, counts)\n'
        '    if L == num_layers - 1:\n'
        '        import hashlib as _hl, time as _t\n'
        '        _t_fm0 = _t.perf_counter_ns()\n'
        '        n = len(_RES_PEND)\n'
        '        if ep_size > 1:\n'
        '            import torch.distributed as _dist\n'
        '            from sglang.srt.distributed import get_tp_group\n'
        '            local_stack = torch.stack([_RES_PEND[i][1] for i in range(num_layers)], dim=0).contiguous()\n'
        '            gathered = torch.empty((ep_size, num_layers, K), dtype=local_stack.dtype, device=local_stack.device)\n'
        '            _dist.all_gather_into_tensor(gathered, local_stack, group=get_tp_group().device_group)\n'
        '            gathered_cpu = gathered.cpu()\n'
        '            digest = _hl.sha256(gathered_cpu.numpy().tobytes()).hexdigest()\n'
        '            share_sum = 0.0\n'
        '            global64_sum = 0.0\n'
        '            e_local = E // ep_size\n'
        '            for _LL in range(num_layers):\n'
        '                wr, _, cnt = _RES_PEND[_LL]\n'
        '                r0_ids = gathered_cpu[0, _LL]\n'
        '                r1_ids = gathered_cpu[1, _LL]\n'
        '                if not (bool((r0_ids >= 0).all()) and bool((r0_ids < e_local).all())\n'
        '                        and bool((r1_ids >= e_local).all()) and bool((r1_ids < E).all())):\n'
        '                    raise RuntimeError(f"EP2 resident shard invariant violated at layer {_LL}")\n'
        '                my_ids = gathered_cpu[ep_rank, _LL]\n'
        '                union_ids = torch.cat([r0_ids, r1_ids], dim=0)\n'
        '                _set_resident_masks(wr, my_ids, K, E, cpu_top_cpu=union_ids)\n'
        '                cnt_cpu = cnt.cpu()\n'
        '                tot = max(float(cnt_cpu.sum().item()), 1.0)\n'
        '                share_sum += float(cnt_cpu[union_ids].sum().item()) / tot\n'
        '                g64 = _pick_resident_top(cnt_cpu, K * ep_size)\n'
        '                global64_sum += float(cnt_cpu[g64].sum().item()) / tot\n'
        '            _RES_PEND.clear()\n'
        '            if _KT_TP2_PREFILL_PROFILE:\n'
        '                _PROF_HOST["final_mask_ms"] = (_t.perf_counter_ns() - _t_fm0) / 1e6\n'
        '            logger.info(\n'
        '                "[KT_STREAM] resident_digest rank=%d layers=%d top_k=%d sha256=%s",\n'
        '                ep_rank, n, K * ep_size, digest,\n'
        '            )\n'
        '            logger.info(\n'
        '                "[KT_STREAM] inline resident: rank=%d top-%d(%d+%d) x %d layers folded into prefill, share=%.3f global64_share=%.3f",\n'
        '                ep_rank, K * ep_size, K, K, n, share_sum / max(n, 1), global64_sum / max(n, 1),\n'
        '            )\n'
        '        else:\n'
        '            share_sum = 0.0\n'
        '            _hasher = _hl.sha256()\n'
        '            for _LL, (wr, tp, cnt) in sorted(_RES_PEND.items()):\n'
        '                tp_cpu = tp.cpu()\n'
        '                _hasher.update(tp_cpu.numpy().tobytes())\n'
        '                _set_resident_masks(wr, tp_cpu, K, E)\n'
        '                share_sum += float(cnt[tp].sum().item()) / max(float(cnt.sum().item()), 1.0)\n'
        '            _RES_PEND.clear()\n'
        '            if _KT_TP2_PREFILL_PROFILE:\n'
        '                _PROF_HOST["final_mask_ms"] = (_t.perf_counter_ns() - _t_fm0) / 1e6\n'
        '            logger.info(\n'
        '                "[KT_STREAM] resident_digest rank=%d layers=%d top_k=%d sha256=%s",\n'
        '                0, n, K, _hasher.hexdigest(),\n'
        '            )\n'
        '            logger.info(\n'
        '                "[KT_STREAM] inline resident: rank=0 top-%d x %d layers folded into prefill, share=%.3f",\n'
        '                K, n, share_sum / max(n, 1),\n'
        '            )'
    )
    text = once(text, old_depool, new_depool)

    # 5. maybe_streaming_forward: EP2 gate + fail-fast
    text = once(
        text,
        '    if not _KT_PREFILL_STREAM or tp_reduce_needed:\n'
        '        return None\n'
        '    if not isinstance(quant_method, KTEPWrapperMethod) or quant_method.tp_rank != 0:\n'
        '        return None',
        '    _ep2_ok = os.environ.get("KT_NPU_EXPERIMENTAL_EP2") == "1"\n'
        '    if not _KT_PREFILL_STREAM or (tp_reduce_needed and not _ep2_ok):\n'
        '        return None\n'
        '    if not isinstance(quant_method, KTEPWrapperMethod) or (quant_method.tp_rank != 0 and not _ep2_ok):\n'
        '        return None',
    )
    text = once(
        text,
        '        out = _streaming_forward(layer_idx, hidden_states, topk_output, top_k, E)\n'
        '        logger.info("[KT PREFILL AUDIT] layer=%d tokens=%d handled=True", layer_idx, hidden_states.shape[0])\n'
        '        return out\n'
        '    except (\n'
        '        Exception\n'
        '    ) as e:  # any failure -> fall back to hybrid, never crash the forward\n'
        '        logger.warning(\n'
        '            "[KT_STREAM] streaming failed (%s) -> hybrid fallback", repr(e)[:160]\n'
        '        )\n'
        '        return None',
        '        ep_rank = int(getattr(quant_method, "ep_rank", 0))\n'
        '        ep_size = int(getattr(quant_method, "ep_size", 1))\n'
        '        out = _streaming_forward(\n'
        '            layer_idx, hidden_states, topk_output, top_k, E,\n'
        '            ep_rank=ep_rank, ep_size=ep_size, tp_reduce_needed=tp_reduce_needed,\n'
        '        )\n'
        '        logger.info(\n'
        '            "[KT PREFILL AUDIT] rank=%d layer=%d tokens=%d handled=True",\n'
        '            ep_rank, layer_idx, hidden_states.shape[0],\n'
        '        )\n'
        '        return out\n'
        '    except Exception as e:\n'
        '        if _ep2_ok:\n'
        '            logger.error("[KT_STREAM] fatal EP2 streaming error (fail-fast to prevent collective deadlock): %s", repr(e))\n'
        '            raise\n'
        '        logger.warning(\n'
        '            "[KT_STREAM] streaming failed (%s) -> hybrid fallback", repr(e)[:160]\n'
        '        )\n'
        '        return None',
    )
    return text


def main(sglang_root: Path, patch_dir: Path):
    after = {}
    patchers = {
        BASE + 'kt_ep_wrapper.py': patch_ep_wrapper,
        BASE + 'kt_stream_prefill.py': patch_stream_prefill,
        BASE + 'fused_moe_triton/layer.py': patch_layer,
    }
    for rel, expected_sha in EXPECTED_BASE_SHA.items():
        path = sglang_root / rel
        raw = path.read_bytes()
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(f'Base SHA mismatch for {rel}: got {actual_sha}, expected {expected_sha}')
        new_text = patchers[rel](raw.decode('utf-8'))
        compile(new_text, rel, 'exec')
        path.write_text(new_text, encoding='utf-8', newline='\n')
        after[rel] = hashlib.sha256(path.read_bytes()).hexdigest()

    for fname in ('kt_prefill_opt.py', 'mxfp4_fused_fast.cpp', 'kt_host_copy.cpp'):
        src = patch_dir / fname
        dst = sglang_root / BASE / fname
        shutil.copyfile(src, dst)
        if fname.endswith('.py'):
            compile(dst.read_text(encoding='utf-8'), fname, 'exec')
        after[BASE + fname] = hashlib.sha256(dst.read_bytes()).hexdigest()

    out = dict(
        before=EXPECTED_BASE_SHA,
        after=after,
        feature='Full-Stack Attention TP2 + MoE EP2 (K=64 = 32 disjoint full experts/rank, fail-fast streaming + union-64 CPU mask)',
    )
    (sglang_root.parent / 'ep2-patch-manifest.json').write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(out, indent=2), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
