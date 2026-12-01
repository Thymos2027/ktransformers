"""Patch isolated SGLang tree for Step 2A:
  1. All Step 1 TP2 patches (Fail-fast TP2, zero-extra-sync profiler + even/odd bg_copy split,
     cross-rank Top-K SHA-256 resident_digest, KT_SKIP_R1_ZERO_ADD=1).
  2. Idle-only ZMQ micro-coalescing toggle in request_receiver.py:_pull_raw_reqs controlled
     at runtime via /experiment/coalesce_cfg.json (0 ms = 100% untouched baseline; >0 ms =
     poll recv_from_tokenizer when idle until target_bs generate requests arrive or timeout).
"""
import hashlib
import json
from pathlib import Path
import shutil
import sys

MOE_BASE = 'python/sglang/srt/layers/moe/'
RECV_REL = 'python/sglang/srt/managers/scheduler_components/request_receiver.py'

EXPECTED_BASE_SHA = {
    MOE_BASE + 'kt_ep_wrapper.py': '04a54a8aff6db034cb41f402ef4f27cb95f32cb2c80b2cf3a1536421b195e1b3',
    MOE_BASE + 'kt_stream_prefill.py': '5afa161f09c9d4af808d1f3bad23d670edc20879c1016d1ab1cd26941e4559d4',
    RECV_REL: '899ac13dc79cf41a7582357298a40a03fa4f7d931955ddbc89705301916b4d5e',
}


def once(text, old, new):
    count = text.count(old)
    if count != 1:
        raise ValueError(f'Anchor count={count} (expected 1): {old[:120]!r}')
    return text.replace(old, new, 1)


def patch_ep_wrapper(text: str) -> str:
    text = once(
        text,
        '_KT_DECODE_FAST_CB = os.environ.get("KT_DECODE_FAST_CB", "") == "1"',
        '_KT_DECODE_FAST_CB = os.environ.get("KT_DECODE_FAST_CB", "") == "1"\n'
        '_KT_SKIP_R1_ZERO_ADD = os.environ.get("KT_SKIP_R1_ZERO_ADD", "") == "1"',
    )
    text = once(
        text,
        '        if server_args.tp_size != 1 or server_args.ep_size != 1:\n'
        '            raise ValueError(\n'
        '                "KT expert offload on NPU currently supports only "\n'
        '                "--tensor-parallel-size 1 and --expert-parallel-size 1"\n'
        '            )',
        '        experimental_tp2 = (\n'
        '            os.environ.get("KT_NPU_EXPERIMENTAL_TP2") == "1"\n'
        '            and server_args.tp_size == 2\n'
        '            and server_args.ep_size == 1\n'
        '        )\n'
        '        if (server_args.tp_size != 1 or server_args.ep_size != 1) and not experimental_tp2:\n'
        '            raise ValueError(\n'
        '                "KT expert offload on NPU currently supports only "\n'
        '                "--tensor-parallel-size 1 and --expert-parallel-size 1"\n'
        '            )',
    )
    text = once(
        text,
        '        # 3. Initialize KT wrapper for CPU experts',
        '        self.tp_size = int(layer.moe_tp_size)\n'
        '        if os.environ.get("KT_NPU_EXPERIMENTAL_TP2") == "1":\n'
        '            if layer.moe_tp_size != 2:\n'
        '                raise ValueError("TP2 trial requires MoE tensor parallel size 2")\n'
        '            logger.warning(\n'
        '                "[KT TP2 EXPERIMENT] layer=%s rank=%s moe_tp=%s local_intermediate=%s "\n'
        '                "full_intermediate=%s resident_experts=%s cpu_owner=%s",\n'
        '                self.kt_config.layer_idx, self.tp_rank, layer.moe_tp_size,\n'
        '                intermediate_size_per_partition, intermediate_size_full,\n'
        '                self.num_gpu_experts, self.tp_rank == 0,\n'
        '            )\n\n'
        '        # 3. Initialize KT wrapper for CPU experts',
    )
    text = once(
        text,
        '        cpu_output = self.sync(\n'
        '            original,\n'
        '            cpu_already_synced=self._ascend_pending_graph,\n'
        '        )\n'
        '        self._ascend_pending_hidden_states = None\n'
        '        self._ascend_pending_graph = False\n'
        '        return hidden_states + cpu_output',
        '        if _KT_SKIP_R1_ZERO_ADD and (self.tp_rank != 0 or self.wrapper is None) and pending_join is None:\n'
        '            self._ascend_pending_hidden_states = None\n'
        '            self._ascend_pending_graph = False\n'
        '            if not getattr(self, "_kt_r1_skip_audit_logged", False):\n'
        '                logger.info("[KT R1 SKIP ZERO AUDIT] layer=%d rank=%d skipped=True", self.kt_config.layer_idx, self.tp_rank)\n'
        '                self._kt_r1_skip_audit_logged = True\n'
        '            return hidden_states\n'
        '        cpu_output = self.sync(\n'
        '            original,\n'
        '            cpu_already_synced=self._ascend_pending_graph,\n'
        '        )\n'
        '        self._ascend_pending_hidden_states = None\n'
        '        self._ascend_pending_graph = False\n'
        '        return hidden_states + cpu_output',
    )
    return text


def patch_stream_prefill(text: str) -> str:
    text = once(
        text,
        'logger = logging.getLogger(__name__)',
        'logger = logging.getLogger(__name__)\n'
        '_KT_TP2_PREFILL_PROFILE = os.environ.get("KT_TP2_PREFILL_PROFILE", "") == "1"\n'
        '_PROF_EVENTS: dict = {}\n'
        '_PROF_HOST: dict = {}',
    )
    text = once(
        text,
        '    if not _KT_PREFILL_STREAM or wrapper.tp_rank != 0:\n'
        '        return',
        '    _tp2_ok = os.environ.get("KT_NPU_EXPERIMENTAL_TP2") == "1"\n'
        '    if not _KT_PREFILL_STREAM or (wrapper.tp_rank != 0 and not _tp2_ok):\n'
        '        return',
    )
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
        '    tp_rank=0, tp_size=1, tp_reduce_needed=False,\n'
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
        '    w13, s13b, w2, s2b = stream_layer_weights(layer_idx, x.device, tp_rank=tp_rank, tp_size=tp_size)\n'
        '    t_after_conv = _t.perf_counter_ns() if _KT_TP2_PREFILL_PROFILE else 0\n'
        '    ev = _prof_layer_events(layer_idx) if _KT_TP2_PREFILL_PROFILE else None\n'
        '    if ev is not None:\n'
        '        ev[0].record()\n'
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
        '    )\n'
        '    if ev is not None:\n'
        '        ev[1].record()\n'
        '    if tp_reduce_needed:\n'
        '        from sglang.srt.distributed import tensor_model_parallel_all_reduce\n'
        '        out = tensor_model_parallel_all_reduce(out)\n'
        '    if ev is not None:\n'
        '        ev[2].record()\n\n'
        '    # Dynamic resident: fail-fast when tp_size > 1 to prevent cross-rank slot/mask divergence.\n'
        '    if _KT_DYN_RESIDENT:\n'
        '        E, _, _, num_layers = _get_cfg()\n'
        '        if _KT_MXFP4_DEPOOL:\n'
        '            try:\n'
        '                _apply_resident_layer_depool(\n'
        '                    layer_idx, topk_output, w13, s13b, w2, s2b,\n'
        '                    tp_rank=tp_rank, tp_size=tp_size, prof_events=ev,\n'
        '                )\n'
        '            except Exception as e:\n'
        '                if tp_size > 1:\n'
        '                    logger.error("[KT_STREAM] fatal TP2 inline resident L%d error: %s", layer_idx, repr(e))\n'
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
        '            bcast_ms = sum(_PROF_EVENTS[i][2].elapsed_time(_PROF_EVENTS[i][3]) for i in range(_n_layers))\n'
        '            rcopy_ms = sum(_PROF_EVENTS[i][3].elapsed_time(_PROF_EVENTS[i][4]) for i in range(_n_layers))\n'
        '            l_recs = opt_p["layers"]\n'
        '            bg_even = sum(v for k, v in opt_p["bg_copy_ms"].items() if int(k) % 2 == 0)\n'
        '            bg_odd = sum(v for k, v in opt_p["bg_copy_ms"].items() if int(k) % 2 == 1)\n'
        '            prof_rec = dict(\n'
        '                rank=tp_rank,\n'
        '                tokens=_PROF_HOST.get("tokens", 0),\n'
        '                wall_l0_to_l42_ms=round((t_exit - _PROF_HOST["req_start_ns"]) / 1e6, 2),\n'
        '                init_pf_ms=round(opt_p["init_pf_ms"], 2),\n'
        '                init_acl_ms=round(opt_p["init_acl_ms"], 2),\n'
        '                bg_gguf_sum_ms=round(sum(opt_p["bg_gguf_ms"].values()), 2),\n'
        '                bg_copy_sum_ms=round(sum(opt_p["bg_copy_ms"].values()), 2),\n'
        '                bg_copy_even_ms=round(bg_even, 2),\n'
        '                bg_copy_odd_ms=round(bg_odd, 2),\n'
        '                prefetch_wait_sum_ms=round(sum(v.get("prefetch_wait_ms", 0.0) for v in l_recs.values()), 2),\n'
        '                convert_pre_sync_sum_ms=round(sum(v.get("convert_pre_sync_ms", 0.0) for v in l_recs.values()), 2),\n'
        '                convert_exec_sum_ms=round(sum(v.get("convert_exec_ms", 0.0) for v in l_recs.values()), 2),\n'
        '                convert_cast_sum_ms=round(sum(v.get("convert_cast_ms", 0.0) for v in l_recs.values()), 2),\n'
        '                dev_gmm_sum_ms=round(gmm_ms, 2),\n'
        '                dev_allreduce_sum_ms=round(ar_ms, 2),\n'
        '                dev_topk_bcast_sum_ms=round(bcast_ms, 2),\n'
        '                dev_resident_copy_sum_ms=round(rcopy_ms, 2),\n'
        '                final_mask_publish_ms=round(_PROF_HOST.get("final_mask_ms", 0.0), 2),\n'
        '                inter_layer_non_moe_ms=round(_PROF_HOST.get("inter_layer_ms", 0.0), 2),\n'
        '                host_enqueue_sum_ms=round(_PROF_HOST.get("host_enqueue_ms", 0.0), 2),\n'
        '            )\n'
        '            logger.info("[KT PREFILL PROFILE] %s", json.dumps(prof_rec, sort_keys=True))\n'
        '    return out\n\n\ndef _hist_ids',
    )

    text = once(
        text,
        'def _apply_resident_layer_depool(L, topk_output, w13, s13b, w2, s2b):',
        'def _apply_resident_layer_depool(L, topk_output, w13, s13b, w2, s2b, tp_rank=0, tp_size=1, prof_events=None):',
    )
    text = once(
        text,
        '    top = _pick_resident_top(counts, K)\n',
        '    top = _pick_resident_top(counts, K)\n'
        '    if tp_size > 1:\n'
        '        from sglang.srt.distributed import get_tp_group\n'
        '        top = top.contiguous()\n'
        '        get_tp_group().broadcast(top, src=0)\n'
        '    if prof_events is not None:\n'
        '        prof_events[3].record()\n',
    )
    text = once(
        text,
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
        '        )',
        '    layer.w2_weight_scale.data.copy_(torch.index_select(s2b, 0, top))\n'
        '    if prof_events is not None:\n'
        '        prof_events[4].record()\n'
        '    _RES_PEND[L] = (wrap, top, counts)\n'
        '    if L == num_layers - 1:\n'
        '        import hashlib as _hl, time as _t\n'
        '        _t_fm0 = _t.perf_counter_ns()\n'
        '        share_sum = 0.0\n'
        '        _hasher = _hl.sha256()\n'
        '        for _LL, (wr, tp, cnt) in sorted(_RES_PEND.items()):\n'
        '            tp_cpu = tp.cpu()\n'
        '            _hasher.update(tp_cpu.numpy().tobytes())\n'
        '            _set_resident_masks(wr, tp_cpu, K, E)\n'
        '            share_sum += float(cnt[tp].sum().item()) / max(float(cnt.sum().item()), 1.0)\n'
        '        n = len(_RES_PEND)\n'
        '        _RES_PEND.clear()\n'
        '        if _KT_TP2_PREFILL_PROFILE:\n'
        '            _PROF_HOST["final_mask_ms"] = (_t.perf_counter_ns() - _t_fm0) / 1e6\n'
        '        logger.info(\n'
        '            "[KT_STREAM] resident_digest rank=%d layers=%d top_k=%d sha256=%s",\n'
        '            tp_rank, n, K, _hasher.hexdigest(),\n'
        '        )\n'
        '        logger.info(\n'
        '            "[KT_STREAM] inline resident: rank=%d top-%d x %d layers folded into prefill, share=%.3f",\n'
        '            tp_rank,\n'
        '            K,\n'
        '            n,\n'
        '            share_sum / max(n, 1),\n'
        '        )',
    )

    text = once(
        text,
        '    if not _KT_PREFILL_STREAM or tp_reduce_needed:\n'
        '        return None\n'
        '    if not isinstance(quant_method, KTEPWrapperMethod) or quant_method.tp_rank != 0:\n'
        '        return None',
        '    _tp2_ok = os.environ.get("KT_NPU_EXPERIMENTAL_TP2") == "1"\n'
        '    if not _KT_PREFILL_STREAM or (tp_reduce_needed and not _tp2_ok):\n'
        '        return None\n'
        '    if not isinstance(quant_method, KTEPWrapperMethod) or (quant_method.tp_rank != 0 and not _tp2_ok):\n'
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
        '        tp_rank = int(getattr(quant_method, "tp_rank", 0))\n'
        '        tp_size = int(getattr(quant_method, "tp_size", 1))\n'
        '        out = _streaming_forward(\n'
        '            layer_idx, hidden_states, topk_output, top_k, E,\n'
        '            tp_rank=tp_rank, tp_size=tp_size, tp_reduce_needed=tp_reduce_needed,\n'
        '        )\n'
        '        logger.info(\n'
        '            "[KT PREFILL AUDIT] rank=%d layer=%d tokens=%d handled=True",\n'
        '            tp_rank, layer_idx, hidden_states.shape[0],\n'
        '        )\n'
        '        return out\n'
        '    except Exception as e:\n'
        '        if _tp2_ok:\n'
        '            logger.error("[KT_STREAM] fatal TP2 streaming error (fail-fast to prevent collective deadlock): %s", repr(e))\n'
        '            raise\n'
        '        logger.warning(\n'
        '            "[KT_STREAM] streaming failed (%s) -> hybrid fallback", repr(e)[:160]\n'
        '        )\n'
        '        return None',
    )
    return text


def patch_request_receiver(text: str) -> str:
    helper = (
        'import json as _kt_json\n'
        'import logging as _kt_logging\n'
        'import os as _kt_os\n'
        'import time as _kt_time\n\n'
        '_kt_recv_logger = _kt_logging.getLogger(__name__)\n'
        '_KT_COALESCE_CFG_PATH = _kt_os.environ.get("KT_COALESCE_CFG_PATH", "/experiment/coalesce_cfg.json")\n\n'
        'def _kt_count_gen_reqs(reqs) -> int:\n'
        '    cnt = 0\n'
        '    for r in reqs:\n'
        '        if isinstance(r, TokenizedGenerateReqInput):\n'
        '            cnt += 1\n'
        '        elif isinstance(r, BatchTokenizedGenerateReqInput):\n'
        '            cnt += len(getattr(r, "rids", None) or getattr(r, "rid", None) or [1])\n'
        '    return cnt\n\n'
        'def _kt_maybe_coalesce_idle_zmq(receiver, recv_reqs) -> None:\n'
        '    if not recv_reqs:\n'
        '        return\n'
        '    last_b = receiver.get_last_batch()\n'
        '    if last_b is not None and (not hasattr(last_b, "is_empty") or not last_b.is_empty()):\n'
        '        return\n'
        '    init_gen = _kt_count_gen_reqs(recv_reqs)\n'
        '    if init_gen <= 0:\n'
        '        return\n'
        '    try:\n'
        '        with open(_KT_COALESCE_CFG_PATH, "r", encoding="utf-8") as _cf:\n'
        '            cfg = _kt_json.load(_cf)\n'
        '        coal_ms = float(cfg.get("coalesce_ms", 0.0))\n'
        '        target_bs = int(cfg.get("target_bs", receiver.server_args.max_running_requests or 8))\n'
        '    except Exception:\n'
        '        return\n'
        '    if coal_ms <= 0.0:\n'
        '        return\n'
        '    t0_ns = _kt_time.perf_counter_ns()\n'
        '    deadline_ns = t0_ns + int(coal_ms * 1_000_000)\n'
        '    while _kt_count_gen_reqs(recv_reqs) < target_bs and not receiver.recv_limit_reached(len(recv_reqs)):\n'
        '        rem_ns = deadline_ns - _kt_time.perf_counter_ns()\n'
        '        if rem_ns <= 0:\n'
        '            break\n'
        '        wait_ms = max(1, int((rem_ns + 999_999) // 1_000_000))\n'
        '        if not receiver.recv_from_tokenizer.poll(timeout=wait_ms, flags=zmq.POLLIN):\n'
        '            break\n'
        '        while not receiver.recv_limit_reached(len(recv_reqs)):\n'
        '            try:\n'
        '                r_more = sock_recv(receiver.recv_from_tokenizer, zmq.NOBLOCK)\n'
        '            except zmq.ZMQError:\n'
        '                break\n'
        '            recv_reqs.append(r_more)\n'
        '    waited_ms = (_kt_time.perf_counter_ns() - t0_ns) / 1e6\n'
        '    _kt_recv_logger.info(\n'
        '        "[KT COALESCE AUDIT] init_gen=%d final_gen=%d target_bs=%d window_ms=%.2f waited_ms=%.3f",\n'
        '        init_gen, _kt_count_gen_reqs(recv_reqs), target_bs, coal_ms, waited_ms,\n'
        '    )\n\n\n'
        '@dataclass(kw_only=True, slots=True, frozen=True)\n'
        'class SchedulerRequestReceiver:'
    )
    text = once(
        text,
        '@dataclass(kw_only=True, slots=True, frozen=True)\nclass SchedulerRequestReceiver:',
        helper,
    )
    text = once(
        text,
        '                while True:\n'
        '                    try:\n'
        '                        if self.recv_limit_reached(len(recv_reqs)):\n'
        '                            break\n'
        '                        recv_req = sock_recv(self.recv_from_tokenizer, zmq.NOBLOCK)\n'
        '                    except zmq.ZMQError:\n'
        '                        break\n'
        '                    recv_reqs.append(recv_req)\n',
        '                while True:\n'
        '                    try:\n'
        '                        if self.recv_limit_reached(len(recv_reqs)):\n'
        '                            break\n'
        '                        recv_req = sock_recv(self.recv_from_tokenizer, zmq.NOBLOCK)\n'
        '                    except zmq.ZMQError:\n'
        '                        break\n'
        '                    recv_reqs.append(recv_req)\n'
        '                _kt_maybe_coalesce_idle_zmq(self, recv_reqs)\n',
    )
    return text


def main(sglang_root: Path, patch_dir: Path):
    after = {}
    for rel, expected_sha in EXPECTED_BASE_SHA.items():
        path = sglang_root / rel
        raw = path.read_bytes()
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(f'Base SHA mismatch for {rel}: got {actual_sha}, expected {expected_sha}')
        text = raw.decode('utf-8')
        if rel.endswith('kt_ep_wrapper.py'):
            new_text = patch_ep_wrapper(text)
        elif rel.endswith('kt_stream_prefill.py'):
            new_text = patch_stream_prefill(text)
        else:
            new_text = patch_request_receiver(text)
        compile(new_text, rel, 'exec')
        path.write_text(new_text, encoding='utf-8', newline='\n')
        after[rel] = hashlib.sha256(path.read_bytes()).hexdigest()

    for fname in ('kt_prefill_opt.py', 'mxfp4_fused_fast.cpp', 'kt_host_copy.cpp'):
        src = patch_dir / fname
        dst = sglang_root / MOE_BASE / fname
        shutil.copyfile(src, dst)
        if fname.endswith('.py'):
            compile(dst.read_text(encoding='utf-8'), fname, 'exec')
        after[MOE_BASE + fname] = hashlib.sha256(dst.read_bytes()).hexdigest()

    out = dict(
        before=EXPECTED_BASE_SHA,
        after=after,
        feature='Step 2A: TP2 + Pinned-Buffer Physical NUMA Audit + Runtime Idle ZMQ Coalescing',
    )
    (sglang_root.parent / 'probe2a-patch-manifest.json').write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(out, indent=2), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
