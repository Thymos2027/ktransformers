"""Unified 4-Way Parallelism Patcher on top of prefill-v5-20261210/sglang.

Enables apples-to-apples execution of all four dual-card topologies on the exact
same Unified Full-Stack + Prefill v5 (Skip-Resident + Bare ACL D2D + Ring4 + Dec-09
Shared Overlap / NEON Small-Batch / Fast Graph Meta + ZMQ Idle Micro-Coalescing) base:
  1. TP2: --tp-size 2 --ep-size 1 --pp-size 1 (KT_NPU_EXPERIMENTAL_TP2=1, K=64, c96)
  2. EP2: --tp-size 2 --ep-size 2 --pp-size 1 (KT_NPU_EXPERIMENTAL_EP2=1, K=32+32, c96, compact_v2 + Skip-Resident)
  3. DP2: --tp-size 1 --ep-size 1 --pp-size 1 x2 Socket-isolated replicas (KT_NUMA_NODES=0,1 / 2,3, K=28x2, 48+48, Skip-Resident)
  4. PP2: --tp-size 1 --ep-size 1 --pp-size 2 --disable-overlap-schedule (KT_NPU_EXPERIMENTAL_PP2=1, K=64/layer, stage-aware hooks + Socket-isolated 48+48 WorkerPools + Skip-Resident)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def once(txt: str, old: str, new: str) -> str:
    cnt = txt.count(old)
    if cnt != 1:
        raise RuntimeError(f"Anchor count={cnt} (expected 1):\n{old[:260]}")
    return txt.replace(old, new, 1)


def patch_layer(p: Path) -> str:
    txt = p.read_text(encoding="utf-8")
    if 'getattr(self.quant_method, "npu_ep2", False)' in txt:
        return sha256_file(p)
    anchor = "    def _map_global_expert_id_to_local_expert_id(self, expert_id: int) -> int:\n"
    txt = once(
        txt,
        anchor,
        anchor
        + '        if isinstance(self.quant_method, KTEPWrapperMethod) and getattr(self.quant_method, "npu_ep2", False):\n'
        + "            return expert_id if 0 <= expert_id < 64 else -1\n",
    )
    compile(txt, str(p), "exec")
    p.write_text(txt, encoding="utf-8", newline="\n")
    return sha256_file(p)


def patch_ep_wrapper(p: Path) -> str:
    txt = p.read_text(encoding="utf-8")
    if "KT_NPU_EXPERIMENTAL_PP2" in txt:
        return sha256_file(p)

    # 1. Allow TP2, EP2, and TP1 (including PP2 / DP2) in create_kt_config_from_server_args
    old_gate = (
        '        experimental_tp2 = (\n'
        '            os.environ.get("KT_NPU_EXPERIMENTAL_TP2") == "1"\n'
        '            and server_args.tp_size == 2\n'
        '            and server_args.ep_size == 1\n'
        '        )\n'
        '        if (server_args.tp_size != 1 or server_args.ep_size != 1) and not experimental_tp2:\n'
        '            raise ValueError(\n'
        '                "KT expert offload on NPU currently supports only "\n'
        '                "--tensor-parallel-size 1 and --expert-parallel-size 1"\n'
        '            )'
    )
    new_gate = (
        '        experimental_tp2 = (\n'
        '            os.environ.get("KT_NPU_EXPERIMENTAL_TP2") == "1"\n'
        '            and server_args.tp_size == 2\n'
        '            and server_args.ep_size == 1\n'
        '        )\n'
        '        experimental_ep2 = (\n'
        '            os.environ.get("KT_NPU_EXPERIMENTAL_EP2") == "1"\n'
        '            and server_args.tp_size == 2\n'
        '            and server_args.ep_size == 2\n'
        '            and server_args.kt_num_gpu_experts == 64\n'
        '            and not server_args.enable_eplb\n'
        '        )\n'
        '        if (server_args.tp_size != 1 or server_args.ep_size != 1) and not (experimental_tp2 or experimental_ep2):\n'
        '            raise ValueError(\n'
        '                "KT expert offload on NPU currently supports only "\n'
        '                "--tensor-parallel-size 1 and --expert-parallel-size 1 (or experimental TP2/EP2)"\n'
        '            )'
    )
    txt = once(txt, old_gate, new_gate)

    # 2. Record ep_rank/ep_size/pp_rank/pp_size and EP2 32+32 split in KTEPWrapperMethod.__init__
    old_init = (
        "        self.override_num_local_experts = True\n"
        "        self.gpu_method.num_gpu_experts = self.num_gpu_experts\n"
        "        self.tp_rank = get_parallel().tp_rank\n"
    )
    new_init = (
        '        self.npu_ep2 = os.environ.get("KT_NPU_EXPERIMENTAL_EP2") == "1"\n'
        '        self.npu_pp2 = os.environ.get("KT_NPU_EXPERIMENTAL_PP2") == "1"\n'
        "        self.cpu_gpu_experts_mask = self.gpu_experts_mask\n"
        "        _par = get_parallel()\n"
        "        self.tp_rank = int(_par.tp_rank)\n"
        "        self.ep_rank = int(_par.moe_ep_rank)\n"
        "        self.ep_size = int(_par.moe_ep_size)\n"
        '        self.pp_rank = int(getattr(_par, "pp_rank", 0) or 0)\n'
        '        self.pp_size = int(getattr(_par, "pp_size", 1) or 1)\n'
        "        if self.npu_ep2:\n"
        "            if (_par.tp_size, _par.moe_ep_size, _par.moe_tp_size) != (2, 2, 1):\n"
        '                raise ValueError("EP2 requires TP2 attention / EP2 experts / MoE TP1")\n'
        "            if self.num_gpu_experts != 64 or self.gpu_experts_mask.numel() != 256:\n"
        '                raise ValueError("EP2 requires 64 globally resident experts out of 256")\n'
        "            _start = self.ep_rank * 32\n"
        "            _local_mask = [_start <= i < _start + 32 for i in range(256)]\n"
        "            _slots = [i - _start if _local_mask[i] else -1 for i in range(256)]\n"
        '            self.gpu_experts_mask = torch.tensor(_local_mask, dtype=torch.bool, device="cpu")\n'
        '            self.logical_to_gpu_index = torch.tensor(_slots, dtype=torch.long, device="cpu")\n'
        "            self.num_gpu_experts = 32\n"
        "        self.override_num_local_experts = True\n"
        "        self.gpu_method.num_gpu_experts = self.num_gpu_experts\n"
    )
    txt = once(txt, old_init, new_init)

    # 3. EP2 global_num_experts=256 + PP2 stage-safe deferred disable + DP2/PP2 NUMA socket isolation
    old_cw = "        self.global_num_experts = num_experts\n"
    new_cw = (
        "        if self.npu_ep2:\n"
        "            if num_experts != 128 or intermediate_size_per_partition != 2048:\n"
        '                raise ValueError(f"Unexpected EP2 geometry: num_experts={num_experts}, I={intermediate_size_per_partition}")\n'
        "            num_experts = 256\n"
        "        self.global_num_experts = num_experts\n"
    )
    txt = once(txt, old_cw, new_cw)

    old_def = (
        "        if (\n"
        "            self.kt_config.max_deferred_experts_per_token is not None\n"
        "            and self.kt_config.num_layers is not None\n"
        "            and self.kt_config.layer_idx == self.kt_config.num_layers - 1\n"
        "        ):\n"
        "            layer_max_deferred = 0\n"
    )
    new_def = (
        "        if (\n"
        "            self.kt_config.max_deferred_experts_per_token is not None\n"
        "            and (\n"
        "                self.pp_size > 1\n"
        "                or (\n"
        "                    self.kt_config.num_layers is not None\n"
        "                    and self.kt_config.layer_idx == self.kt_config.num_layers - 1\n"
        "                )\n"
        "            )\n"
        "        ):\n"
        "            layer_max_deferred = 0\n"
    )
    txt = once(txt, old_def, new_def)

    old_kt_init = (
        "        if self.tp_rank == 0:\n"
        "            self.wrapper = KTMoEWrapper(\n"
        "                layer_idx=self.kt_config.layer_idx,\n"
        "                num_experts=num_experts,\n"
        "                num_experts_per_tok=num_experts_per_tok,\n"
        "                hidden_size=hidden_size,\n"
        "                moe_intermediate_size=intermediate_size_full,\n"
        "                gpu_experts_mask=self.gpu_experts_mask,\n"
        "                cpuinfer_threads=self.kt_config.cpuinfer_threads,\n"
        "                threadpool_count=self.kt_config.threadpool_count,\n"
        "                numa_nodes=None,\n"
    )
    new_kt_init = (
        "        if self.tp_rank == 0:\n"
        '            _numa_env = os.environ.get("KT_NUMA_NODES", "").strip()\n'
        "            _cpu_threads = int(self.kt_config.cpuinfer_threads)\n"
        "            _tp_count = int(self.kt_config.threadpool_count)\n"
        "            if _numa_env:\n"
        '                _numa_nodes = [int(x) for x in _numa_env.split(",") if x.strip()]\n'
        "                _tp_count = len(_numa_nodes)\n"
        "            elif self.pp_size > 1:\n"
        '                _pp_map_raw = os.environ.get("KT_PP_NUMA_MAP", "0,1;2,3")\n'
        '                _pp_groups = [g.strip() for g in _pp_map_raw.split(";") if g.strip()]\n'
        "                _chosen_grp = _pp_groups[self.pp_rank % len(_pp_groups)]\n"
        '                _numa_nodes = [int(x) for x in _chosen_grp.split(",") if x.strip()]\n'
        "                _tp_count = len(_numa_nodes)\n"
        '                _pp_thr_env = os.environ.get("KT_PP_CPUINFER_PER_STAGE", "").strip()\n'
        "                _cpu_threads = int(_pp_thr_env) if _pp_thr_env else max(1, _cpu_threads // self.pp_size)\n"
        '                if not getattr(KTEPWrapperMethod, "_pp2_numa_logged", False):\n'
        "                    KTEPWrapperMethod._pp2_numa_logged = True\n"
        "                    logger.warning(\n"
        '                        "[KT PP2 SOCKET AUDIT] pp_rank=%d/%d first_layer=%d numa_nodes=%s threadpool_count=%d cpuinfer_threads=%d resident_k=%d",\n'
        "                        self.pp_rank, self.pp_size, self.kt_config.layer_idx, _numa_nodes, _tp_count, _cpu_threads, self.num_gpu_experts,\n"
        "                    )\n"
        "            else:\n"
        "                _numa_nodes = None\n"
        "            self.wrapper = KTMoEWrapper(\n"
        "                layer_idx=self.kt_config.layer_idx,\n"
        "                num_experts=num_experts,\n"
        "                num_experts_per_tok=num_experts_per_tok,\n"
        "                hidden_size=hidden_size,\n"
        "                moe_intermediate_size=intermediate_size_full,\n"
        "                gpu_experts_mask=self.cpu_gpu_experts_mask if self.npu_ep2 else self.gpu_experts_mask,\n"
        "                cpuinfer_threads=_cpu_threads,\n"
        "                threadpool_count=_tp_count,\n"
        "                numa_nodes=_numa_nodes,\n"
    )
    txt = once(txt, old_kt_init, new_kt_init)

    compile(txt, str(p), "exec")
    p.write_text(txt, encoding="utf-8", newline="\n")
    return sha256_file(p)


def patch_kt_prefill_opt(p: Path) -> str:
    txt = p.read_text(encoding="utf-8")
    if "ep_rank: int = 0" in txt:
        return sha256_file(p)

    # 1. Worker-aware NUMA pair resolution (supports TP2, EP2, PP2, and DP2)
    old_np = (
        "def _numa_pair_for_rank(tp_rank: int, tp_size: int) -> str:\n"
        "    if tp_size > 1:\n"
        "        raw = os.environ.get('KT_PREFILL_OPT_NUMA_PAIRS', NUMA_PAIRS_ENV)\n"
        "        parts = [p.strip() for p in raw.split(';') if p.strip()]\n"
        "        if tp_rank < len(parts):\n"
        "            return parts[tp_rank]\n"
        "    return os.environ.get('KT_PREFILL_OPT_NUMA_PAIR', NUMA_PAIR_ENV)\n"
    )
    new_np = (
        "def _numa_pair_for_rank(worker_rank: int, worker_world: int) -> str:\n"
        "    if worker_world > 1:\n"
        "        raw = os.environ.get('KT_PREFILL_OPT_NUMA_PAIRS', NUMA_PAIRS_ENV)\n"
        "        parts = [p.strip() for p in raw.split(';') if p.strip()]\n"
        "        if worker_rank < len(parts):\n"
        "            return parts[worker_rank]\n"
        "    return os.environ.get('KT_PREFILL_OPT_NUMA_PAIR', NUMA_PAIR_ENV)\n"
    )
    txt = once(txt, old_np, new_np)

    # 2. Allow indexed copy (SKIP_RESIDENT & EP2 shard copy) even when tp_size == 1!
    old_fill = (
        "    if tp_size == 1:\n"
        "        clib.kt_copy_pool_copy_layer(\n"
        "            pf['pools'][par],\n"
        "            ctypes.c_void_p(int(pf['w13'][par].data_ptr())),\n"
        "            ctypes.c_void_p(int(pf['w2'][par].data_ptr())),\n"
        "            ctypes.c_void_p(int(gate.ctypes.data)),\n"
        "            ctypes.c_void_p(int(up.ctypes.data)),\n"
        "            ctypes.c_void_p(int(down.ctypes.data)),\n"
        "            pf['E'], pf['half_e'], pf['down_bytes'], USE_NT,\n"
        "        )\n"
        "    else:\n"
        "        I_full = I_local * tp_size\n"
    )
    new_fill = (
        "    if tp_size == 1 and miss_ids_np is None:\n"
        "        clib.kt_copy_pool_copy_layer(\n"
        "            pf['pools'][par],\n"
        "            ctypes.c_void_p(int(pf['w13'][par].data_ptr())),\n"
        "            ctypes.c_void_p(int(pf['w2'][par].data_ptr())),\n"
        "            ctypes.c_void_p(int(gate.ctypes.data)),\n"
        "            ctypes.c_void_p(int(up.ctypes.data)),\n"
        "            ctypes.c_void_p(int(down.ctypes.data)),\n"
        "            pf['E'], pf['half_e'], pf['down_bytes'], USE_NT,\n"
        "        )\n"
        "    else:\n"
        "        I_full = I_local * tp_size\n"
    )
    txt = once(txt, old_fill, new_fill)

    # 3. Stage-aware prefetch boundary: only prefetch nxt if nxt is owned by this stage (_REGISTRY)!
    old_nxt = (
        "    nxt = layer_idx + 1\n"
        "    if nxt < num_layers:\n"
        "        m_nxt = miss_getter(nxt) if miss_getter is not None else None\n"
        "        pf['futs'][nxt] = pf['ex'].submit(fill_stage_numa, nxt, E, H, I_local, tp_rank, tp_size, m_nxt)\n"
    )
    new_nxt = (
        "    from . import kt_stream_prefill as _stream_mod\n"
        "    nxt = layer_idx + 1\n"
        "    if (_stream_mod._REGISTRY and nxt in _stream_mod._REGISTRY) or (not _stream_mod._REGISTRY and nxt < num_layers):\n"
        "        m_nxt = miss_getter(nxt) if miss_getter is not None else None\n"
        "        pf['futs'][nxt] = pf['ex'].submit(fill_stage_numa, nxt, E, H, I_local, tp_rank, tp_size, m_nxt)\n"
    )
    txt = once(txt, old_nxt, new_nxt)

    # 4. Upgrade stream_layer_weights to support TP2, EP2 (E_slot=128), DP2 (tp_size=1), and PP2 (pp_size=2)!
    old_slw = (
        "def stream_layer_weights(layer_idx: int, dev, tp_rank: int = 0, tp_size: int = 1):\n"
        '    """Drop-in replacement for kt_stream_prefill._stream_layer_weights with TP2, skip-K64 & profiler support."""\n'
        "    from . import kt_stream_prefill as stream\n"
        "\n"
        "    if not ENABLED or not (stream._KT_MXFP4_DEPOOL and stream._KT_GGUF_DEDUP and stream._KT_BLK_KERNEL):\n"
        "        return stream._stream_layer_weights(layer_idx, dev)\n"
        "\n"
        "    E, H, I_local, num_layers = stream._get_cfg()\n"
        "    slot13, slot2 = stream._SLOT.get('w13'), stream._SLOT.get('w2')\n"
        "    if slot13 is None or slot2 is None:\n"
        "        return stream._stream_layer_weights(layer_idx, dev)\n"
        "\n"
        "    if layer_idx == 0 and PROFILE:\n"
        "        reset_profile_request()\n"
        "\n"
        '    use_skip = SKIP_RESIDENT and tp_size > 1 and hasattr(stream, "get_layer_miss_ids_np")\n'
        "    miss_getter = stream.get_layer_miss_ids_np if use_skip else None\n"
        "\n"
        "    if stream._KT_PREFETCH:\n"
        "        par = prefetch_ensure_numa(layer_idx, num_layers, E, H, I_local, tp_rank=tp_rank, tp_size=tp_size, miss_getter=miss_getter)\n"
        "    else:\n"
        "        t0 = time.perf_counter_ns()\n"
        "        m_cur = miss_getter(layer_idx) if miss_getter is not None else None\n"
        "        par = fill_stage_numa(layer_idx, E, H, I_local, tp_rank=tp_rank, tp_size=tp_size, miss_ids_np=m_cur)\n"
        "        if PROFILE:\n"
        "            with _prof_lock:\n"
        "                _prof_state['layers'].setdefault(layer_idx, {})['prefetch_wait_ms'] = (time.perf_counter_ns() - t0) / 1e6\n"
        "\n"
        "    pf = _numa_pf\n"
        "    num_stream = int(miss_getter(layer_idx).shape[0]) if use_skip else E\n"
        "    layer_obj = stream._REGISTRY[layer_idx][0] if (use_skip and num_stream < E) else None\n"
        "    w13, s13b, w2, s2b = convert_layer_async_pinned(\n"
        "        pf['w13'][par], pf['w2'][par], slot13, slot2, H, I_local, dev, layer_idx=layer_idx, num_stream=num_stream,\n"
        "        res_w13=(layer_obj.w13_weight.data if layer_obj is not None else None),\n"
        "        res_w2=(layer_obj.w2_weight.data if layer_obj is not None else None),\n"
        "    )\n"
        "    if layer_obj is not None:\n"
        "        s13b[num_stream:E].copy_(layer_obj.w13_weight_scale.data)\n"
        "        s2b[num_stream:E].copy_(layer_obj.w2_weight_scale.data)\n"
        "    return w13, s13b, w2, s2b\n"
    )
    new_slw = (
        "def stream_layer_weights(\n"
        "    layer_idx: int, dev, tp_rank: int = 0, tp_size: int = 1,\n"
        "    ep_rank: int = 0, ep_size: int = 1, pp_rank: int = 0, pp_size: int = 1,\n"
        "):\n"
        '    """Unified v5 weight streamer supporting TP2, EP2, DP2, and PP2 with Skip-Resident & Ring4."""\n'
        "    from . import kt_stream_prefill as stream\n"
        "\n"
        "    if not ENABLED or not (stream._KT_MXFP4_DEPOOL and stream._KT_GGUF_DEDUP and stream._KT_BLK_KERNEL):\n"
        "        return stream._stream_layer_weights(layer_idx, dev)\n"
        "\n"
        "    E_global, H, I_local, num_layers = stream._get_cfg()\n"
        "    slot13, slot2 = stream._SLOT.get('w13'), stream._SLOT.get('w2')\n"
        "    if slot13 is None or slot2 is None:\n"
        "        return stream._stream_layer_weights(layer_idx, dev)\n"
        "\n"
        "    first_l = min(stream._REGISTRY) if stream._REGISTRY else 0\n"
        "    if layer_idx == first_l and PROFILE:\n"
        "        reset_profile_request()\n"
        "\n"
        "    E_slot = (E_global // ep_size) if ep_size > 1 else E_global\n"
        "    # Determine NUMA worker rank/world so TP2, EP2, and PP2 each place host staging on local Socket NUMA!\n"
        "    if tp_size > 1:\n"
        "        w_rank, w_world = tp_rank, tp_size\n"
        "    elif ep_size > 1:\n"
        "        w_rank, w_world = ep_rank, ep_size\n"
        "    elif pp_size > 1:\n"
        "        w_rank, w_world = pp_rank, pp_size\n"
        "    else:\n"
        "        w_rank, w_world = 0, 1\n"
        "\n"
        "    # Pin this worker process's NUMA pair permanently (background prefetch thread also reads it!)\n"
        "    np_spec = _numa_pair_for_rank(w_rank, w_world)\n"
        "    if tp_size == 1 and w_world > 1:\n"
        "        os.environ['KT_PREFILL_OPT_NUMA_PAIR'] = np_spec\n"
        "    if ep_size > 1:\n"
        "        miss_getter = (lambda L: stream.get_layer_miss_ids_np_ep(L, ep_rank, ep_size, SKIP_RESIDENT))\n"
        "    elif SKIP_RESIDENT and hasattr(stream, 'get_layer_miss_ids_np'):\n"
        "        miss_getter = stream.get_layer_miss_ids_np\n"
        "    else:\n"
        "        miss_getter = None\n"
        "\n"
        "    moe_tp_rank = tp_rank if tp_size > 1 else 0\n"
        "    if stream._KT_PREFETCH:\n"
        "        par = prefetch_ensure_numa(layer_idx, num_layers, E_slot, H, I_local, tp_rank=moe_tp_rank, tp_size=tp_size, miss_getter=miss_getter)\n"
        "    else:\n"
        "        t0 = time.perf_counter_ns()\n"
        "        m_cur = miss_getter(layer_idx) if miss_getter is not None else None\n"
        "        par = fill_stage_numa(layer_idx, E_slot, H, I_local, tp_rank=moe_tp_rank, tp_size=tp_size, miss_ids_np=m_cur)\n"
        "        if PROFILE:\n"
        "            with _prof_lock:\n"
        "                _prof_state['layers'].setdefault(layer_idx, {})['prefetch_wait_ms'] = (time.perf_counter_ns() - t0) / 1e6\n"
        "\n"
        "    pf = _numa_pf\n"
        "    m_now = miss_getter(layer_idx) if miss_getter is not None else None\n"
        "    num_stream = int(m_now.shape[0]) if m_now is not None else E_slot\n"
        "    layer_obj = stream._REGISTRY[layer_idx][0] if (SKIP_RESIDENT and num_stream < E_slot) else None\n"
        "    w13, s13b, w2, s2b = convert_layer_async_pinned(\n"
        "        pf['w13'][par], pf['w2'][par], slot13, slot2, H, I_local, dev, layer_idx=layer_idx, num_stream=num_stream,\n"
        "        res_w13=(layer_obj.w13_weight.data if layer_obj is not None else None),\n"
        "        res_w2=(layer_obj.w2_weight.data if layer_obj is not None else None),\n"
        "    )\n"
        "    if layer_obj is not None:\n"
        "        s13b[num_stream:E_slot].copy_(layer_obj.w13_weight_scale.data)\n"
        "        s2b[num_stream:E_slot].copy_(layer_obj.w2_weight_scale.data)\n"
        "    return w13, s13b, w2, s2b\n"
    )
    txt = once(txt, old_slw, new_slw)

    compile(txt, str(p), "exec")
    p.write_text(txt, encoding="utf-8", newline="\n")
    return sha256_file(p)


def patch_kt_stream_prefill(p: Path) -> str:
    txt = p.read_text(encoding="utf-8")
    if "_stage_first_layer" in txt:
        return sha256_file(p)

    # 1. Stage boundary helpers + stage-aware dyn_guard log
    old_dg = (
        "def _kt_dyn_resident_allowed(layer_idx: int, tp_rank: int, num_tokens: int) -> bool:\n"
        "    if not _KT_DYN_RESIDENT:\n"
        "        return False\n"
        "    allow = _KT_DYN_ALLOW_NEXT\n"
        "    if layer_idx == 0 and _KT_DYN_GUARD:\n"
    )
    new_dg = (
        "def _stage_first_layer() -> int:\n"
        "    return min(_REGISTRY) if _REGISTRY else 0\n\n"
        "def _stage_last_layer() -> int:\n"
        "    if _REGISTRY:\n"
        "        return max(_REGISTRY)\n"
        "    _, _, _, _nl = _get_cfg()\n"
        "    return _nl - 1\n\n"
        "def _kt_dyn_resident_allowed(layer_idx: int, tp_rank: int, num_tokens: int) -> bool:\n"
        "    if not _KT_DYN_RESIDENT:\n"
        "        return False\n"
        "    allow = _KT_DYN_ALLOW_NEXT\n"
        "    if layer_idx == _stage_first_layer() and _KT_DYN_GUARD:\n"
    )
    txt = once(txt, old_dg, new_dg)

    # 2. Fallback non-NUMA _prefetch_ensure stage boundary
    txt = once(
        txt,
        "    nxt = layer + 1\n    if nxt < num_layers:\n",
        "    nxt = layer + 1\n    if (_REGISTRY and nxt in _REGISTRY) or (not _REGISTRY and nxt < num_layers):\n",
    )

    # 3. maybe_reserve_slot: allow EP2 rank 1 and reserve E // ep_size slot
    old_mrs = (
        '    _tp2_ok = os.environ.get("KT_NPU_EXPERIMENTAL_TP2") == "1"\n'
        "    if not _KT_PREFILL_STREAM or (wrapper.tp_rank != 0 and not _tp2_ok):\n"
        "        return"
    )
    new_mrs = (
        '    _tp2_ok = os.environ.get("KT_NPU_EXPERIMENTAL_TP2") == "1"\n'
        '    _ep2_ok = os.environ.get("KT_NPU_EXPERIMENTAL_EP2") == "1"\n'
        "    if not _KT_PREFILL_STREAM or (wrapper.tp_rank != 0 and not (_tp2_ok or _ep2_ok)):\n"
        "        return"
    )
    txt = once(txt, old_mrs, new_mrs)

    # Check how maybe_reserve_slot reserves the slot in .ref/kt_stream_prefill.py
    if "                (reserve_slot if _OPT_EN else reserve_slot_depool)(E, H, I, dev)\n" in txt:
        txt = once(
            txt,
            "                (reserve_slot if _OPT_EN else reserve_slot_depool)(E, H, I, dev)\n",
            "                _ep_sz = int(getattr(wrapper, 'ep_size', 1)) if _ep2_ok else 1\n"
            "                _e_slot = (E // _ep_sz) if _ep_sz > 1 else E\n"
            "                (reserve_slot if _OPT_EN else reserve_slot_depool)(_e_slot, H, I, dev)\n",
        )
    else:
        txt = once(
            txt,
            "            if E and H and I:\n                reserve_slot_depool(E, H, I, dev)\n            return",
            "            if E and H and I:\n"
            "                from sglang.srt.layers.moe.kt_prefill_opt import ENABLED as _OPT_EN\n"
            "                _ep_sz = int(getattr(wrapper, 'ep_size', 1)) if _ep2_ok else 1\n"
            "                _e_slot = (E // _ep_sz) if _ep_sz > 1 else E\n"
            "                (reserve_slot if _OPT_EN else reserve_slot_depool)(_e_slot, H, I, dev)\n"
            "            return",
        )

    # 4. Add EP2 compact_v2 helper + EP2 skip-resident cache helpers + universal _set_resident_masks
    old_set_mask = (
        "def _set_resident_masks(wrap, top_cpu, K, E):\n"
        '    """Rewrite the routing structures so the resident set is exactly ``top_cpu``.\n\n'
        "    In place, therefore safe for both decode graph replay and the C++ side.\n"
        '    """\n'
        "    new_mask = torch.zeros(E, dtype=torch.bool)\n"
        "    new_mask[top_cpu] = True\n"
        "    l2g = torch.full((E,), -1, dtype=torch.int64)\n"
        "    l2g[top_cpu] = torch.arange(K, dtype=torch.int64)\n"
        "    wrap.gpu_experts_mask.copy_(new_mask.to(wrap.gpu_experts_mask.device))\n"
        "    wrap.logical_to_gpu_index.copy_(\n"
        "        l2g.to(\n"
        "            device=wrap.logical_to_gpu_index.device,\n"
        "            dtype=wrap.logical_to_gpu_index.dtype,\n"
        "        )\n"
        "    )\n"
        "    if wrap.wrapper is not None:  # pinned CPU mask, the C++ side reads it live\n"
        "        wrap.wrapper.gpu_experts_mask.copy_(new_mask)\n"
    )
    new_set_mask = (
        "def _set_resident_masks(wrap, top_cpu, K, E, cpu_top_cpu=None):\n"
        '    """Rewrite routing structures so local NPU holds ``top_cpu`` and CPU skips ``cpu_top_cpu``."""\n'
        "    new_mask = torch.zeros(E, dtype=torch.bool)\n"
        "    new_mask[top_cpu] = True\n"
        "    l2g = torch.full((E,), -1, dtype=torch.int64)\n"
        "    l2g[top_cpu] = torch.arange(K, dtype=torch.int64)\n"
        "    wrap.gpu_experts_mask.copy_(new_mask.to(wrap.gpu_experts_mask.device))\n"
        "    wrap.logical_to_gpu_index.copy_(\n"
        "        l2g.to(\n"
        "            device=wrap.logical_to_gpu_index.device,\n"
        "            dtype=wrap.logical_to_gpu_index.dtype,\n"
        "        )\n"
        "    )\n"
        "    if wrap.wrapper is not None:  # pinned CPU mask, the C++ side reads it live\n"
        "        if cpu_top_cpu is None:\n"
        "            wrap.wrapper.gpu_experts_mask.copy_(new_mask)\n"
        "        else:\n"
        "            cpu_mask = torch.zeros(E, dtype=torch.bool)\n"
        "            cpu_mask[cpu_top_cpu] = True\n"
        "            wrap.wrapper.gpu_experts_mask.copy_(cpu_mask)\n\n"
        "_SKIP_RES_EP_MISS_NP = {}\n"
        "_SKIP_RES_EP_LUT_DEV = {}\n"
        "_SKIP_RES_EP_ACTIVE = {}\n"
        "def _invalidate_ep_skip_cache(layer_idx: int) -> None:\n"
        "    _SKIP_RES_EP_MISS_NP.pop(layer_idx, None)\n"
        "    _SKIP_RES_EP_LUT_DEV.pop(layer_idx, None)\n"
        "    _SKIP_RES_EP_ACTIVE.pop(layer_idx, None)\n"
        "def _ensure_ep_skip_cache(layer_idx: int, ep_rank: int, ep_size: int, skip_enabled: bool) -> None:\n"
        "    key = (layer_idx, ep_rank, ep_size, bool(skip_enabled))\n"
        "    if key in _SKIP_RES_EP_MISS_NP:\n"
        "        return\n"
        "    import numpy as _np\n"
        "    layer, wrap = _REGISTRY[layer_idx]\n"
        "    E, _, _, _ = _get_cfg()\n"
        "    e_local = E // ep_size\n"
        "    ep_start = ep_rank * e_local\n"
        "    ep_end = ep_start + e_local\n"
        "    dev = layer.w13_weight.device\n"
        "    K = int(wrap.num_gpu_experts)\n"
        "    mask_cpu = wrap.gpu_experts_mask.cpu()\n"
        "    res = [int(x) for x in torch.nonzero(mask_cpu, as_tuple=False).reshape(-1).tolist()]\n"
        "    in_shard_all = skip_enabled and (len(res) == K) and all(ep_start <= x < ep_end for x in res)\n"
        "    if in_shard_all:\n"
        "        res_set = set(res)\n"
        "        miss_global = [e for e in range(ep_start, ep_end) if e not in res_set]\n"
        "        lut = [0] * e_local\n"
        "        for i, ge in enumerate(miss_global):\n"
        "            lut[ge - ep_start] = i\n"
        "        base = len(miss_global)\n"
        "        for j, ge in enumerate(res):\n"
        "            lut[ge - ep_start] = base + j\n"
        "        _SKIP_RES_EP_MISS_NP[key] = _np.array(miss_global, dtype=_np.int32)\n"
        "        _SKIP_RES_EP_LUT_DEV[key] = torch.tensor(lut, dtype=torch.int32, device=dev)\n"
        "        _SKIP_RES_EP_ACTIVE[key] = True\n"
        "    else:\n"
        "        _SKIP_RES_EP_MISS_NP[key] = _np.arange(ep_start, ep_end, dtype=_np.int32)\n"
        "        _SKIP_RES_EP_LUT_DEV[key] = torch.arange(e_local, dtype=torch.int32, device=dev)\n"
        "        _SKIP_RES_EP_ACTIVE[key] = False\n"
        "def get_layer_miss_ids_np_ep(layer_idx: int, ep_rank: int, ep_size: int, skip_enabled: bool):\n"
        "    key = (layer_idx, ep_rank, ep_size, bool(skip_enabled))\n"
        "    _ensure_ep_skip_cache(layer_idx, ep_rank, ep_size, skip_enabled)\n"
        "    return _SKIP_RES_EP_MISS_NP[key]\n"
        "def get_layer_slot_lut_ep(layer_idx: int, ep_rank: int, ep_size: int, skip_enabled: bool):\n"
        "    key = (layer_idx, ep_rank, ep_size, bool(skip_enabled))\n"
        "    _ensure_ep_skip_cache(layer_idx, ep_rank, ep_size, skip_enabled)\n"
        "    return _SKIP_RES_EP_LUT_DEV[key]\n"
    )
    txt = once(txt, old_set_mask, new_set_mask)

    # 5. Replace _streaming_forward with unified TP2 / EP2 / DP2 / PP2 stage-aware implementation
    old_sf_block = (
        "def _streaming_forward(\n"
        "    layer_idx, x, topk_output, top_k, num_experts,\n"
        "    tp_rank=0, tp_size=1, tp_reduce_needed=False,\n"
        ") -> torch.Tensor:\n"
        "    import time as _t\n"
        "    from sglang.srt.layers.moe.kt_prefill_opt import stream_layer_weights\n"
        "    if _KT_TP2_PREFILL_PROFILE:\n"
        "        t_enter = _t.perf_counter_ns()\n"
        "        if layer_idx == 0:\n"
        "            _PROF_HOST.clear()\n"
        '            _PROF_HOST["req_start_ns"] = t_enter\n'
        '            _PROF_HOST["tokens"] = int(x.shape[0])\n'
        '            _PROF_HOST["inter_layer_ms"] = 0.0\n'
        '            _PROF_HOST["host_enqueue_ms"] = 0.0\n'
        '            _PROF_HOST["final_mask_ms"] = 0.0\n'
        '        elif "last_exit_ns" in _PROF_HOST:\n'
        '            _PROF_HOST["inter_layer_ms"] += (t_enter - _PROF_HOST["last_exit_ns"]) / 1e6\n'
        "    w13, s13b, w2, s2b = stream_layer_weights(layer_idx, x.device, tp_rank=tp_rank, tp_size=tp_size)\n"
        "    t_after_conv = _t.perf_counter_ns() if _KT_TP2_PREFILL_PROFILE else 0\n"
        "    ev = _prof_layer_events(layer_idx) if _KT_TP2_PREFILL_PROFILE else None\n"
        "    if ev is not None:\n"
        "        ev[0].record()\n"
        '    _use_skip_res = (os.environ.get("KT_PREFILL_SKIP_RESIDENT", "0") == "1" and tp_size > 1)\n'
        "    _gmm_topk_ids = get_layer_slot_lut(layer_idx)[topk_output.topk_ids.to(torch.int64)].to(topk_output.topk_ids.dtype) if _use_skip_res else topk_output.topk_ids\n"
        "    out = _streaming_fused_experts(\n"
        "        hidden_states=x,\n"
        "        w13=w13,\n"
        "        w13_scale=s13b,\n"
        "        w2=w2,\n"
        "        w2_scale=s2b,\n"
        "        topk_weights=topk_output.topk_weights,\n"
        "        topk_ids=_gmm_topk_ids,\n"
        "        top_k=top_k,\n"
        "        num_experts=num_experts,\n"
        "    )\n"
        "    if ev is not None:\n"
        "        ev[1].record()\n"
        "    if tp_reduce_needed:\n"
        "        from sglang.srt.distributed import tensor_model_parallel_all_reduce\n"
        "        out = tensor_model_parallel_all_reduce(out)\n"
        "    if ev is not None:\n"
        "        ev[2].record()\n"
        "\n"
        "    # Dynamic resident: fail-fast when tp_size > 1 to prevent cross-rank slot/mask divergence.\n"
        "    if _kt_dyn_resident_allowed(layer_idx, tp_rank, int(x.shape[0])):\n"
        "        E, _, _, num_layers = _get_cfg()\n"
        "        if _KT_MXFP4_DEPOOL:\n"
        "            try:\n"
        "                _apply_resident_layer_depool(\n"
        "                    layer_idx, topk_output, w13, s13b, w2, s2b,\n"
        "                    tp_rank=tp_rank, tp_size=tp_size, prof_events=ev,\n"
        "                )\n"
        "            except Exception as e:\n"
        "                if tp_size > 1:\n"
        '                    logger.error("[KT_STREAM] fatal TP2 inline resident L%d error: %s", layer_idx, repr(e))\n'
        "                    raise\n"
        "                logger.warning(\n"
        '                    "[KT_STREAM] inline resident L%d failed (%s); static set kept",\n'
        "                    layer_idx,\n"
        "                    repr(e)[:140],\n"
        "                )\n"
        "        else:\n"
        "            if layer_idx == 0:\n"
        "                _REQ_HIST.clear()\n"
        "            _REQ_HIST[layer_idx] = torch.bincount(\n"
        "                _hist_ids(topk_output.topk_ids).to(torch.int64), minlength=E\n"
        "            )[:E]\n"
        "            if layer_idx == num_layers - 1 and len(_REQ_HIST) == num_layers:\n"
        "                try:\n"
        "                    _apply_dynamic_residency()\n"
        "                except Exception as e:\n"
        "                    logger.warning(\n"
        '                        "[KT_STREAM] dynamic residency failed (%s); static set kept",\n'
        "                        repr(e)[:160],\n"
        "                    )\n"
        "    if _KT_TP2_PREFILL_PROFILE:\n"
        "        t_exit = _t.perf_counter_ns()\n"
        '        _PROF_HOST["host_enqueue_ms"] += (t_exit - t_after_conv) / 1e6\n'
        '        _PROF_HOST["last_exit_ns"] = t_exit\n'
        "        _, _, _, _n_layers = _get_cfg()\n"
        "        if layer_idx == _n_layers - 1:\n"
        "            from sglang.srt.layers.moe import kt_prefill_opt as _kpo\n"
        "            _PROF_EVENTS[_n_layers - 1][4].synchronize()\n"
        "            opt_p = _kpo.snapshot_profile_request()\n"
        "            gmm_ms = sum(_PROF_EVENTS[i][0].elapsed_time(_PROF_EVENTS[i][1]) for i in range(_n_layers))\n"
        "            ar_ms = sum(_PROF_EVENTS[i][1].elapsed_time(_PROF_EVENTS[i][2]) for i in range(_n_layers))\n"
        "            bcast_ms = sum(_PROF_EVENTS[i][2].elapsed_time(_PROF_EVENTS[i][3]) for i in range(_n_layers))\n"
        "            rcopy_ms = sum(_PROF_EVENTS[i][3].elapsed_time(_PROF_EVENTS[i][4]) for i in range(_n_layers))\n"
    )
    new_sf_block = (
        "def _streaming_forward(\n"
        "    layer_idx, x, topk_output, top_k, num_experts,\n"
        "    tp_rank=0, tp_size=1, ep_rank=0, ep_size=1, pp_rank=0, pp_size=1, tp_reduce_needed=False,\n"
        ") -> torch.Tensor:\n"
        "    import time as _t\n"
        "    from sglang.srt.layers.moe.kt_prefill_opt import stream_layer_weights\n"
        "    first_l = _stage_first_layer()\n"
        "    last_l = _stage_last_layer()\n"
        "    if _KT_TP2_PREFILL_PROFILE:\n"
        "        t_enter = _t.perf_counter_ns()\n"
        "        if layer_idx == first_l:\n"
        "            _PROF_HOST.clear()\n"
        '            _PROF_HOST["req_start_ns"] = t_enter\n'
        '            _PROF_HOST["tokens"] = int(x.shape[0])\n'
        '            _PROF_HOST["inter_layer_ms"] = 0.0\n'
        '            _PROF_HOST["host_enqueue_ms"] = 0.0\n'
        '            _PROF_HOST["final_mask_ms"] = 0.0\n'
        '        elif "last_exit_ns" in _PROF_HOST:\n'
        '            _PROF_HOST["inter_layer_ms"] += (t_enter - _PROF_HOST["last_exit_ns"]) / 1e6\n'
        "    w13, s13b, w2, s2b = stream_layer_weights(\n"
        "        layer_idx, x.device, tp_rank=tp_rank, tp_size=tp_size,\n"
        "        ep_rank=ep_rank, ep_size=ep_size, pp_rank=pp_rank, pp_size=pp_size,\n"
        "    )\n"
        "    t_after_conv = _t.perf_counter_ns() if _KT_TP2_PREFILL_PROFILE else 0\n"
        "    ev = _prof_layer_events(layer_idx) if _KT_TP2_PREFILL_PROFILE else None\n"
        "    if ev is not None:\n"
        "        ev[0].record()\n"
        '    _skip_flag = os.environ.get("KT_PREFILL_SKIP_RESIDENT", "0") == "1"\n'
        "    if ep_size > 1:\n"
        "        e_local = num_experts // ep_size\n"
        "        ep_start = ep_rank * e_local\n"
        "        ep_end = ep_start + e_local\n"
        "        t_ids = topk_output.topk_ids\n"
        "        t_w = topk_output.topk_weights\n"
        "        in_shard = (t_ids >= ep_start) & (t_ids < ep_end)\n"
        "        local_raw = torch.where(in_shard, (t_ids - ep_start).to(torch.int64), torch.zeros_like(t_ids, dtype=torch.int64))\n"
        "        local_lut = get_layer_slot_lut_ep(layer_idx, ep_rank, ep_size, _skip_flag)\n"
        "        local_ids = torch.where(in_shard, local_lut[local_raw].to(t_ids.dtype), torch.zeros_like(t_ids))\n"
        "        local_w = torch.where(in_shard, t_w, torch.zeros_like(t_w))\n"
        "        out = _streaming_fused_experts(\n"
        "            hidden_states=x,\n"
        "            w13=w13,\n"
        "            w13_scale=s13b,\n"
        "            w2=w2,\n"
        "            w2_scale=s2b,\n"
        "            topk_weights=local_w,\n"
        "            topk_ids=local_ids,\n"
        "            top_k=top_k,\n"
        "            num_experts=e_local,\n"
        "        )\n"
        "    else:\n"
        "        _gmm_topk_ids = get_layer_slot_lut(layer_idx)[topk_output.topk_ids.to(torch.int64)].to(topk_output.topk_ids.dtype) if _skip_flag else topk_output.topk_ids\n"
        "        out = _streaming_fused_experts(\n"
        "            hidden_states=x,\n"
        "            w13=w13,\n"
        "            w13_scale=s13b,\n"
        "            w2=w2,\n"
        "            w2_scale=s2b,\n"
        "            topk_weights=topk_output.topk_weights,\n"
        "            topk_ids=_gmm_topk_ids,\n"
        "            top_k=top_k,\n"
        "            num_experts=num_experts,\n"
        "        )\n"
        "    if ev is not None:\n"
        "        ev[1].record()\n"
        "    if tp_reduce_needed:\n"
        "        from sglang.srt.distributed import tensor_model_parallel_all_reduce\n"
        "        out = tensor_model_parallel_all_reduce(out)\n"
        "    if ev is not None:\n"
        "        ev[2].record()\n"
        "\n"
        "    if _kt_dyn_resident_allowed(layer_idx, tp_rank, int(x.shape[0])):\n"
        "        E, _, _, num_layers = _get_cfg()\n"
        "        if _KT_MXFP4_DEPOOL:\n"
        "            try:\n"
        "                _apply_resident_layer_depool(\n"
        "                    layer_idx, topk_output, w13, s13b, w2, s2b,\n"
        "                    tp_rank=tp_rank, tp_size=tp_size,\n"
        "                    ep_rank=ep_rank, ep_size=ep_size,\n"
        "                    pp_rank=pp_rank, pp_size=pp_size,\n"
        "                    prof_events=ev,\n"
        "                )\n"
        "            except Exception as e:\n"
        "                if tp_size > 1 or ep_size > 1 or pp_size > 1:\n"
        '                    logger.error("[KT_STREAM] fatal multi-card inline resident L%d error: %s", layer_idx, repr(e))\n'
        "                    raise\n"
        "                logger.warning(\n"
        '                    "[KT_STREAM] inline resident L%d failed (%s); static set kept",\n'
        "                    layer_idx,\n"
        "                    repr(e)[:140],\n"
        "                )\n"
        "        else:\n"
        "            if layer_idx == first_l:\n"
        "                _REQ_HIST.clear()\n"
        "            _REQ_HIST[layer_idx] = torch.bincount(\n"
        "                _hist_ids(topk_output.topk_ids).to(torch.int64), minlength=E\n"
        "            )[:E]\n"
        "            if layer_idx == last_l and len(_REQ_HIST) == len(_REGISTRY):\n"
        "                try:\n"
        "                    _apply_dynamic_residency()\n"
        "                except Exception as e:\n"
        "                    logger.warning(\n"
        '                        "[KT_STREAM] dynamic residency failed (%s); static set kept",\n'
        "                        repr(e)[:160],\n"
        "                    )\n"
        "    if _KT_TP2_PREFILL_PROFILE:\n"
        "        t_exit = _t.perf_counter_ns()\n"
        '        _PROF_HOST["host_enqueue_ms"] += (t_exit - t_after_conv) / 1e6\n'
        '        _PROF_HOST["last_exit_ns"] = t_exit\n'
        "        _stage_layers = sorted(_REGISTRY.keys()) if _REGISTRY else list(range(_get_cfg()[3]))\n"
        "        if layer_idx == last_l:\n"
        "            from sglang.srt.layers.moe import kt_prefill_opt as _kpo\n"
        "            _PROF_EVENTS[last_l][4].synchronize()\n"
        "            opt_p = _kpo.snapshot_profile_request()\n"
        "            gmm_ms = sum(_PROF_EVENTS[i][0].elapsed_time(_PROF_EVENTS[i][1]) for i in _stage_layers if i in _PROF_EVENTS)\n"
        "            ar_ms = sum(_PROF_EVENTS[i][1].elapsed_time(_PROF_EVENTS[i][2]) for i in _stage_layers if i in _PROF_EVENTS)\n"
        "            bcast_ms = sum(_PROF_EVENTS[i][2].elapsed_time(_PROF_EVENTS[i][3]) for i in _stage_layers if i in _PROF_EVENTS)\n"
        "            rcopy_ms = sum(_PROF_EVENTS[i][3].elapsed_time(_PROF_EVENTS[i][4]) for i in _stage_layers if i in _PROF_EVENTS)\n"
    )
    txt = once(txt, old_sf_block, new_sf_block)

    # 6. Upgrade _apply_resident_layer_depool to support TP2, EP2, DP2, and PP2 (stage-aware + universal skip-resident)
    old_depool = (
        "def _apply_resident_layer_depool(L, topk_output, w13, s13b, w2, s2b, tp_rank=0, tp_size=1, prof_events=None):\n"
        '    """Depool: populate the decode resident slots from this layer\'s converted expert set.\n\n'
        "    ``index_select`` gathers the hot-K experts of the already-converted weights straight into\n"
        "    the resident params (zero-alloc, and a first-dim gather is format-safe on NZ).  The mask\n"
        "    updates are deferred to the last layer so no per-layer host sync is needed.  This folds the\n"
        "    decode hot-expert update into the streaming prefill at roughly zero cost.\n\n"
        "    Prerequisite (see :func:`_remap_resident_params_to_cache`): the resident params must have\n"
        "    been remapped to caching-allocator memory at model load, otherwise writing them stalls the\n"
        "    per-layer host syncs.\n"
        '    """\n'
        "    layer, wrap = _REGISTRY[L]\n"
        "    K = int(wrap.num_gpu_experts)\n"
        "    if K <= 0 or wrap.gpu_experts_mask is None or wrap.logical_to_gpu_index is None:\n"
        "        return\n"
        "    E, H, I, num_layers = _get_cfg()\n"
        "    if L == 0:\n"
        "        _RES_PEND.clear()\n"
        "    counts = torch.bincount(\n"
        "        _hist_ids(topk_output.topk_ids).to(torch.int64), minlength=E\n"
        "    )[:E]\n"
        "    top = _pick_resident_top(counts, K)\n"
        "    if tp_size > 1:\n"
        "        from sglang.srt.distributed import get_tp_group\n"
        "        top = top.contiguous()\n"
        "        get_tp_group().broadcast(top, src=0)\n"
        "    if prof_events is not None:\n"
        "        prof_events[3].record()\n"
        "    # index_select(..., out=<param>.data) 在目标带 ACL 私有格式(FRACTAL_NZ)时是**静默 no-op**:\n"
        "    # torch_npu 无法往 NZ 的 out 里写, 于是把 .data 返回的临时 Tensor 重绑定到一个新分配的\n"
        "    # ND tensor 并丢弃, nn.Parameter 自己的 storage 一个字节都没动 —— 无异常无告警。\n"
        "    # 紧邻的 scale 是 ND, 所以 scale 写进去了; mask/l2g 也写进去了。结果是槽位 i 用专家 i 的\n"
        "    # 权重配专家 top[i] 的 scale, 而 CPU 又因 mask 认为 top[i] 已常驻而跳过它。\n"
        "    # Tensor.copy_ 是格式感知的, 原地写 Parameter 自己的 storage(decode NPU graph 捕获的正是它)。\n"
        '    _src_top = get_layer_slot_lut(L)[top].to(torch.int64) if (os.environ.get("KT_PREFILL_SKIP_RESIDENT", "0") == "1" and tp_size > 1) else top\n'
        "    layer.w13_weight.data.copy_(torch.index_select(w13, 0, _src_top))\n"
        "    layer.w2_weight.data.copy_(torch.index_select(w2, 0, _src_top))\n"
        "    layer.w13_weight_scale.data.copy_(torch.index_select(s13b, 0, _src_top))\n"
        "    layer.w2_weight_scale.data.copy_(torch.index_select(s2b, 0, _src_top))\n"
        "    if prof_events is not None:\n"
        "        prof_events[4].record()\n"
        "    _RES_PEND[L] = (wrap, top, counts)\n"
        "    if L == num_layers - 1:\n"
        "        import hashlib as _hl, time as _t\n"
        "        _t_fm0 = _t.perf_counter_ns()\n"
        "        share_sum = 0.0\n"
        "        _hasher = _hl.sha256()\n"
        "        for _LL, (wr, tp, cnt) in sorted(_RES_PEND.items()):\n"
        "            tp_cpu = tp.cpu()\n"
        "            _hasher.update(tp_cpu.numpy().tobytes())\n"
        "            _set_resident_masks(wr, tp_cpu, K, E)\n"
        "            _refresh_skip_res_cache(_LL, tp_cpu, K, E, wr.gpu_experts_mask.device)\n"
        "            share_sum += float(cnt[tp].sum().item()) / max(float(cnt.sum().item()), 1.0)\n"
        "        n = len(_RES_PEND)\n"
        "        _RES_PEND.clear()\n"
        "        if _KT_TP2_PREFILL_PROFILE:\n"
        '            _PROF_HOST["final_mask_ms"] = (_t.perf_counter_ns() - _t_fm0) / 1e6\n'
        "        logger.info(\n"
        '            "[KT_STREAM] resident_digest rank=%d layers=%d top_k=%d sha256=%s",\n'
        "            tp_rank, n, K, _hasher.hexdigest(),\n"
        "        )\n"
        "        logger.info(\n"
        '            "[KT_STREAM] inline resident: rank=%d top-%d x %d layers folded into prefill, share=%.3f",\n'
        "            tp_rank,\n"
        "            K,\n"
        "            n,\n"
        "            share_sum / max(n, 1),\n"
        "        )\n"
    )
    new_depool = (
        "def _apply_resident_layer_depool(\n"
        "    L, topk_output, w13, s13b, w2, s2b,\n"
        "    tp_rank=0, tp_size=1, ep_rank=0, ep_size=1, pp_rank=0, pp_size=1, prof_events=None,\n"
        "):\n"
        "    layer, wrap = _REGISTRY[L]\n"
        "    K = int(wrap.num_gpu_experts)\n"
        "    if K <= 0 or wrap.gpu_experts_mask is None or wrap.logical_to_gpu_index is None:\n"
        "        return\n"
        "    E, H, I, num_layers = _get_cfg()\n"
        "    first_l = _stage_first_layer()\n"
        "    last_l = _stage_last_layer()\n"
        "    if L == first_l:\n"
        "        _RES_PEND.clear()\n"
        "    counts = torch.bincount(\n"
        "        _hist_ids(topk_output.topk_ids).to(torch.int64), minlength=E\n"
        "    )[:E]\n"
        '    _skip_flag = os.environ.get("KT_PREFILL_SKIP_RESIDENT", "0") == "1"\n'
        "    if ep_size > 1:\n"
        "        e_local = E // ep_size\n"
        "        ep_start = ep_rank * e_local\n"
        "        local_counts = counts[ep_start : ep_start + e_local]\n"
        "        top_local = _pick_resident_top(local_counts, K)\n"
        "        top_global = top_local + ep_start\n"
        "        local_lut = get_layer_slot_lut_ep(L, ep_rank, ep_size, _skip_flag)\n"
        "        _src_top = local_lut[top_local.to(torch.int64)].to(torch.int64)\n"
        "    else:\n"
        "        top_global = _pick_resident_top(counts, K)\n"
        "        if tp_size > 1:\n"
        "            from sglang.srt.distributed import get_tp_group\n"
        "            top_global = top_global.contiguous()\n"
        "            get_tp_group().broadcast(top_global, src=0)\n"
        "        _src_top = get_layer_slot_lut(L)[top_global].to(torch.int64) if _skip_flag else top_global\n"
        "    if prof_events is not None:\n"
        "        prof_events[3].record()\n"
        "    layer.w13_weight.data.copy_(torch.index_select(w13, 0, _src_top))\n"
        "    layer.w2_weight.data.copy_(torch.index_select(w2, 0, _src_top))\n"
        "    layer.w13_weight_scale.data.copy_(torch.index_select(s13b, 0, _src_top))\n"
        "    layer.w2_weight_scale.data.copy_(torch.index_select(s2b, 0, _src_top))\n"
        "    if prof_events is not None:\n"
        "        prof_events[4].record()\n"
        "    _RES_PEND[L] = (wrap, top_global, counts)\n"
        "    if L == last_l:\n"
        "        import hashlib as _hl, time as _t\n"
        "        _t_fm0 = _t.perf_counter_ns()\n"
        "        n = len(_RES_PEND)\n"
        "        if ep_size > 1:\n"
        "            import torch.distributed as _dist\n"
        "            from sglang.srt.distributed import get_tp_group\n"
        "            stage_ls = sorted(_RES_PEND.keys())\n"
        "            local_stack = torch.stack([_RES_PEND[i][1] for i in stage_ls], dim=0).contiguous()\n"
        "            gathered = torch.empty((ep_size, len(stage_ls), K), dtype=local_stack.dtype, device=local_stack.device)\n"
        "            _dist.all_gather_into_tensor(gathered, local_stack, group=get_tp_group().device_group)\n"
        "            gathered_cpu = gathered.cpu()\n"
        "            digest = _hl.sha256(gathered_cpu.numpy().tobytes()).hexdigest()\n"
        "            share_sum = 0.0\n"
        "            e_local = E // ep_size\n"
        "            for _idx_l, _LL in enumerate(stage_ls):\n"
        "                wr, _, cnt = _RES_PEND[_LL]\n"
        "                r0_ids = gathered_cpu[0, _idx_l]\n"
        "                r1_ids = gathered_cpu[1, _idx_l]\n"
        "                my_ids = gathered_cpu[ep_rank, _idx_l]\n"
        "                union_ids = torch.cat([r0_ids, r1_ids], dim=0)\n"
        "                _set_resident_masks(wr, my_ids, K, E, cpu_top_cpu=union_ids)\n"
        "                _SKIP_RES_EP_MISS_NP.clear()\n"
        "                _SKIP_RES_EP_LUT_DEV.clear()\n"
        "                _SKIP_RES_EP_ACTIVE.clear()\n"
        "                cnt_cpu = cnt.cpu()\n"
        "                share_sum += float(cnt_cpu[union_ids].sum().item()) / max(float(cnt_cpu.sum().item()), 1.0)\n"
        "            _RES_PEND.clear()\n"
        "            if _KT_TP2_PREFILL_PROFILE:\n"
        '                _PROF_HOST["final_mask_ms"] = (_t.perf_counter_ns() - _t_fm0) / 1e6\n'
        "            logger.info(\n"
        '                "[KT_STREAM] resident_digest rank=%d layers=%d top_k=%d sha256=%s",\n'
        "                ep_rank, n, K * ep_size, digest,\n"
        "            )\n"
        "            logger.info(\n"
        '                "[KT_STREAM] inline resident: rank=%d top-%d x %d layers folded into prefill, share=%.3f",\n'
        "                ep_rank, K * ep_size, n, share_sum / max(n, 1),\n"
        "            )\n"
        "        else:\n"
        "            share_sum = 0.0\n"
        "            _hasher = _hl.sha256()\n"
        "            for _LL, (wr, tp, cnt) in sorted(_RES_PEND.items()):\n"
        "                tp_cpu = tp.cpu()\n"
        "                _hasher.update(tp_cpu.numpy().tobytes())\n"
        "                _set_resident_masks(wr, tp_cpu, K, E)\n"
        "                _refresh_skip_res_cache(_LL, tp_cpu, K, E, wr.gpu_experts_mask.device)\n"
        "                share_sum += float(cnt[tp].sum().item()) / max(float(cnt.sum().item()), 1.0)\n"
        "            _RES_PEND.clear()\n"
        "            if _KT_TP2_PREFILL_PROFILE:\n"
        '                _PROF_HOST["final_mask_ms"] = (_t.perf_counter_ns() - _t_fm0) / 1e6\n'
        "            _log_rank = pp_rank if pp_size > 1 else tp_rank\n"
        "            logger.info(\n"
        '                "[KT_STREAM] resident_digest rank=%d pp_rank=%d layers=%d top_k=%d sha256=%s",\n'
        "                _log_rank, pp_rank, n, K, _hasher.hexdigest(),\n"
        "            )\n"
        "            logger.info(\n"
        '                "[KT_STREAM] inline resident: rank=%d pp_rank=%d top-%d x %d layers folded into prefill, share=%.3f",\n'
        "                _log_rank, pp_rank, K, n, share_sum / max(n, 1),\n"
        "            )\n"
    )
    txt = once(txt, old_depool, new_depool)

    # 7. Stage-aware _warmup_consumes + maybe_streaming_forward for TP2/EP2/DP2/PP2
    txt = once(
        txt,
        '    if layer_idx == 0:\n        st["seen"] = st.get("seen", 0) + 1\n    if st.get("seen", 0) > _KT_STREAM_WARMUP:\n        return False\n    if layer_idx == 0:\n',
        '    if layer_idx == _stage_first_layer():\n        st["seen"] = st.get("seen", 0) + 1\n    if st.get("seen", 0) > _KT_STREAM_WARMUP:\n        return False\n    if layer_idx == _stage_first_layer():\n',
    )

    old_msf_head = (
        '    _tp2_ok = os.environ.get("KT_NPU_EXPERIMENTAL_TP2") == "1"\n'
        "    if not _KT_PREFILL_STREAM or (tp_reduce_needed and not _tp2_ok):\n"
        "        return None\n"
        "    if not isinstance(quant_method, KTEPWrapperMethod) or (quant_method.tp_rank != 0 and not _tp2_ok):\n"
        "        return None"
    )
    new_msf_head = (
        '    _tp2_ok = os.environ.get("KT_NPU_EXPERIMENTAL_TP2") == "1"\n'
        '    _ep2_ok = os.environ.get("KT_NPU_EXPERIMENTAL_EP2") == "1"\n'
        '    _pp2_ok = os.environ.get("KT_NPU_EXPERIMENTAL_PP2") == "1"\n'
        "    _multi_ok = _tp2_ok or _ep2_ok\n"
        "    if not _KT_PREFILL_STREAM or (tp_reduce_needed and not _multi_ok):\n"
        "        return None\n"
        "    if not isinstance(quant_method, KTEPWrapperMethod) or (quant_method.tp_rank != 0 and not _multi_ok):\n"
        "        return None"
    )
    txt = once(txt, old_msf_head, new_msf_head)

    old_msf_tail = (
        '        tp_rank = int(getattr(quant_method, "tp_rank", 0))\n'
        '        tp_size = int(getattr(quant_method, "tp_size", 1))\n'
        "        out = _streaming_forward(\n"
        "            layer_idx, hidden_states, topk_output, top_k, E,\n"
        "            tp_rank=tp_rank, tp_size=tp_size, tp_reduce_needed=tp_reduce_needed,\n"
        "        )\n"
        "        logger.info(\n"
        '            "[KT PREFILL AUDIT] rank=%d layer=%d tokens=%d handled=True",\n'
        "            tp_rank, layer_idx, hidden_states.shape[0],\n"
        "        )\n"
        "        return out\n"
        "    except Exception as e:\n"
        "        if _tp2_ok:\n"
        '            logger.error("[KT_STREAM] fatal TP2 streaming error (fail-fast to prevent collective deadlock): %s", repr(e))\n'
        "            raise\n"
    )
    new_msf_tail = (
        '        tp_rank = int(getattr(quant_method, "tp_rank", 0))\n'
        '        tp_size = int(getattr(quant_method, "tp_size", 1))\n'
        '        ep_rank = int(getattr(quant_method, "ep_rank", 0))\n'
        '        ep_size = int(getattr(quant_method, "ep_size", 1))\n'
        '        pp_rank = int(getattr(quant_method, "pp_rank", 0))\n'
        '        pp_size = int(getattr(quant_method, "pp_size", 1))\n'
        "        out = _streaming_forward(\n"
        "            layer_idx, hidden_states, topk_output, top_k, E,\n"
        "            tp_rank=tp_rank, tp_size=tp_size,\n"
        "            ep_rank=ep_rank, ep_size=ep_size,\n"
        "            pp_rank=pp_rank, pp_size=pp_size,\n"
        "            tp_reduce_needed=tp_reduce_needed,\n"
        "        )\n"
        "        _aud_rank = ep_rank if ep_size > 1 else (pp_rank if pp_size > 1 else tp_rank)\n"
        "        if layer_idx in (_stage_first_layer(), _stage_last_layer()):\n"
        "            logger.info(\n"
        '                "[KT PREFILL AUDIT] rank=%d pp_rank=%d layer=%d tokens=%d handled=True",\n'
        "                _aud_rank, pp_rank, layer_idx, hidden_states.shape[0],\n"
        "            )\n"
        "        return out\n"
        "    except Exception as e:\n"
        "        if _multi_ok or _pp2_ok:\n"
        '            logger.error("[KT_STREAM] fatal multi-card streaming error (fail-fast): %s", repr(e))\n'
        "            raise\n"
    )
    txt = once(txt, old_msf_tail, new_msf_tail)

    compile(txt, str(p), "exec")
    p.write_text(txt, encoding="utf-8", newline="\n")
    return sha256_file(p)


def patch_dsv4_npu_memory_pool(p: Path) -> str:
    txt = p.read_text(encoding="utf-8")
    if "self.swa_kv_pool.kv_buffer[self._swa_local_layer_id(layer_id)]" in txt:
        return sha256_file(p)
    txt = once(
        txt,
        "        if ratio == 0:\n            return self.swa_kv_pool.kv_buffer[item.compress_layer_id]\n",
        "        if ratio == 0:\n            return self.swa_kv_pool.kv_buffer[self._swa_local_layer_id(layer_id)]\n",
    )
    txt = once(
        txt,
        "        kv = self.swa_kv_pool.kv_buffer[layer_id]\n",
        "        kv = self.swa_kv_pool.kv_buffer[self._swa_local_layer_id(layer_id)]\n",
    )
    txt = once(
        txt,
        "        buf = self.swa_kv_pool.kv_buffer[layer_id]\n",
        "        buf = self.swa_kv_pool.kv_buffer[self._swa_local_layer_id(layer_id)]\n",
    )
    compile(txt, str(p), "exec")
    p.write_text(txt, encoding="utf-8", newline="\n")
    return sha256_file(p)


def patch_scheduler_pp_mixin(p: Path) -> str:
    txt = p.read_text(encoding="utf-8")
    if 'getattr(self, "device", "") == "npu"' in txt:
        return sha256_file(p)
    txt = once(
        txt,
        "        send_first = (not is_xpu()) or ((self.ps.pp_rank % 2) == 0)\n",
        '        send_first = (not (is_xpu() or getattr(self, "device", "") == "npu")) or ((self.ps.pp_rank % 2) == 0)\n',
    )
    txt = once(
        txt,
        '            with torch.profiler.record_function("recv_res_dict_from_prev_stage"):\n'
        "                next_pp_outputs = PPProxyTensors(self._pp_recv_dict_from_prev_stage())\n"
        "            with self.copy_stream_ctx:\n"
        "                self.copy_stream.wait_stream(self.schedule_stream)\n",
        '            with torch.profiler.record_function("recv_res_dict_from_prev_stage"):\n'
        "                next_pp_outputs = PPProxyTensors(self._pp_recv_dict_from_prev_stage())\n"
        "            _recv_stream = self.device_module.current_stream()\n"
        "            with self.copy_stream_ctx:\n"
        "                self.copy_stream.wait_stream(_recv_stream)\n"
        "                self.copy_stream.wait_stream(self.schedule_stream)\n",
    )
    compile(txt, str(p), "exec")
    p.write_text(txt, encoding="utf-8", newline="\n")
    return sha256_file(p)


def main():
    root = Path(sys.argv[1]).resolve()
    manifest = Path(sys.argv[2]).resolve()
    moe = root / "python/sglang/srt/layers/moe"
    npu_dsv4 = root / "python/sglang/srt/hardware_backend/npu/dsv4"
    mgr = root / "python/sglang/srt/managers"
    out = {
        "layer.py": patch_layer(moe / "fused_moe_triton/layer.py"),
        "kt_ep_wrapper.py": patch_ep_wrapper(moe / "kt_ep_wrapper.py"),
        "kt_prefill_opt.py": patch_kt_prefill_opt(moe / "kt_prefill_opt.py"),
        "kt_stream_prefill.py": patch_kt_stream_prefill(moe / "kt_stream_prefill.py"),
        "dsv4_memory_pool.py": patch_dsv4_npu_memory_pool(npu_dsv4 / "dsv4_memory_pool.py"),
        "scheduler_pp_mixin.py": patch_scheduler_pp_mixin(mgr / "scheduler_pp_mixin.py"),
    }
    manifest.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("[PATCH 4WAY OK]", json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
