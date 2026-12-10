"""Patch kt_ep_wrapper.py and deepseek_v2.py to overlap TP2 MoE HCCL AllReduce with CPU MoE.

Controlled by KT_OVERLAP_MOE_AR=1 (requires KT_SIDE_STREAM=1, KT_DECODE_FAST_CB=1, tp_size==2):
  1. During NPU graph capture, Rank 0 forks CPU MoE + SHM publish + local H2D onto Rank 0 side_stream.
  2. Concurrently, Rank 1 forks SHM recv + local H2D onto Rank 1 side_stream.
  3. Main stream runs Shared Experts + NPU K=64 MoE + routed scaling + HCCL AllReduce(NPU + Shared)
     WITHOUT waiting for side_stream (100% overlapping all 43 MoE AllReduces behind CPU MoE!).
  4. Immediately after HCCL AllReduce, both ranks join side_stream (wait_event) and add scaled cpu_output.
"""
import hashlib
import json
from pathlib import Path
import sys


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def once(txt: str, old: str, new: str) -> str:
    cnt = txt.count(old)
    if cnt != 1:
        raise RuntimeError(f'Anchor count={cnt} (expected 1):\n{old[:240]}')
    return txt.replace(old, new, 1)


def patch_kt_ep_wrapper(p: Path) -> str:
    txt = p.read_text(encoding='utf-8')
    if '_KT_OVERLAP_MOE_AR' in txt:
        return sha256_file(p)

    # 1. Add env flags & SHM bridge helper right after _KT_SKIP_R1_ZERO_ADD
    shm_helper = (
        '_KT_OVERLAP_MOE_AR = os.environ.get("KT_OVERLAP_MOE_AR", "0") == "1"\n'
        '_KT_SHM_LIB = None\n'
        '_KT_SHM_READY = False\n'
        'def _kt_get_shm_bridge(tp_rank: int):\n'
        '    global _KT_SHM_LIB, _KT_SHM_READY\n'
        '    if _KT_SHM_READY:\n'
        '        return _KT_SHM_LIB\n'
        '    import ctypes\n'
        '    so_path = os.environ.get("KT_SHM_BRIDGE_SO", "/experiment/libkt_shm_bridge.so")\n'
        '    lib = ctypes.CDLL(so_path)\n'
        '    lib.kt_shm_init.argtypes = [ctypes.c_char_p, ctypes.c_int]\n'
        '    lib.kt_shm_init.restype = ctypes.c_int\n'
        '    lib.kt_shm_launch_publish.argtypes = [ctypes.c_int64, ctypes.c_int, ctypes.c_int64, ctypes.c_size_t]\n'
        '    lib.kt_shm_launch_publish.restype = ctypes.c_int\n'
        '    lib.kt_shm_launch_recv.argtypes = [ctypes.c_int64, ctypes.c_int, ctypes.c_int64, ctypes.c_size_t]\n'
        '    lib.kt_shm_launch_recv.restype = ctypes.c_int\n'
        '    shm_key = os.environ.get("KT_SHM_KEY", "kt_moe_ar_bridge").encode("utf-8")\n'
        '    rc = lib.kt_shm_init(shm_key, 1 if tp_rank == 0 else 0)\n'
        '    if rc != 0:\n'
        '        raise RuntimeError(f"kt_shm_init failed rc={rc} rank={tp_rank} key={shm_key}")\n'
        '    _KT_SHM_LIB = lib\n'
        '    _KT_SHM_READY = True\n'
        '    logger.info("[KT_MOE_AR_OVERLAP] shm bridge initialized rank=%d key=%s", tp_rank, shm_key.decode())\n'
        '    return lib\n'
    )
    txt = once(
        txt,
        '_KT_SKIP_R1_ZERO_ADD = os.environ.get("KT_SKIP_R1_ZERO_ADD", "") == "1"\n',
        '_KT_SKIP_R1_ZERO_ADD = os.environ.get("KT_SKIP_R1_ZERO_ADD", "") == "1"\n' + shm_helper,
    )

    # 2. Pre-subscribe Rank 1 side_stream & pre-allocate Rank 1 pinned CPU buffer in process_weights_after_loading
    old_sub_end = (
        '                except Exception as exc:\n'
        '                    logger.warning(\n'
        '                        "[KT] pre-capture ACL report subscribe failed (non-fatal): %s",\n'
        '                        exc,\n'
        '                    )\n'
    )
    new_sub_end = (
        old_sub_end +
        '        if _KT_OVERLAP_MOE_AR and _KT_SIDE_STREAM and self.tp_size == 2 and layer.w13_weight.device.type == "npu":\n'
        '            _kt_get_shm_bridge(self.tp_rank)\n'
        '            if self.tp_rank == 1:\n'
        '                _ensure_npu_subscribe_report(_get_kt_side_stream(layer.w13_weight.device))\n'
        '                if getattr(self, "_kt_r1_pinned_cpu", None) is None:\n'
        '                    h_dim = int(max(layer.w2_weight.shape[1], layer.w2_weight.shape[2])) if (hasattr(layer, "w2_weight") and layer.w2_weight.ndim >= 3) else 4096\n'
        '                    self._kt_r1_pinned_cpu = torch.empty((16, h_dim), dtype=torch.bfloat16, pin_memory=True)\n'
    )
    txt = once(txt, old_sub_end, new_sub_end)

    # 3. Extend _submit_raw_npu_graph_forked + add Rank 1 SHM recv fork & deferred join helper
    old_pre_disp = (
        '    def _ascend_pre_dispatch(self, dispatcher, hidden_states, topk_output):\n'
        '        del dispatcher\n'
        '        use_graph = (\n'
        '            self.tp_rank == 0\n'
        '            and self.wrapper is not None\n'
        '            and _npu_use_graph_host_callback(hidden_states.device)\n'
        '        )\n'
        '        self._ascend_pending_hidden_states = hidden_states\n'
        '        self._ascend_pending_graph = use_graph\n'
        '        if use_graph and _KT_SIDE_STREAM:\n'
        '            self._submit_raw_npu_graph_forked(hidden_states, topk_output)\n'
        '        elif use_graph:\n'
        '            self._submit_raw_npu_graph(hidden_states, topk_output)\n'
        '        else:\n'
        '            self._submit_raw(hidden_states, topk_output)\n'
    )
    new_pre_disp = (
        '    def _submit_moe_ar_overlap_forked(self, hidden_states: torch.Tensor, topk_output) -> None:\n'
        '        device = hidden_states.device\n'
        '        compute_stream = kt_current_stream(device)\n'
        '        side_stream = _get_kt_side_stream(device)\n'
        '        fork_event = kt_new_event(device)\n'
        '        join_event = kt_new_event(device)\n'
        '        self._kt_side_events.append((fork_event, join_event))\n'
        '        fork_event.record(compute_stream)\n'
        '        side_stream.wait_event(fork_event)\n'
        '        lib = _kt_get_shm_bridge(self.tp_rank)\n'
        '        qlen = int(hidden_states.shape[0])\n'
        '        h_dim = int(hidden_states.shape[-1])\n'
        '        nbytes = qlen * h_dim * hidden_states.element_size()\n'
        '        with kt_stream_context(side_stream, device):\n'
        '            if self.tp_rank == 0:\n'
        '                self._submit_raw_npu_graph(hidden_states, topk_output)\n'
        '                from kt_kernel.experts_base import KExpertsCPUBuffer\n'
        '                flat_x = hidden_states.view(-1, h_dim)\n'
        '                _, _, _, _, out_cpu, _, out_gpu = KExpertsCPUBuffer.get_buffer(flat_x, self.wrapper.num_experts_per_tok)\n'
        '                cslot = self.wrapper.layer_idx % KExpertsCPUBuffer.buffer_depth\n'
        '                rc = lib.kt_shm_launch_publish(int(side_stream.npu_stream), int(self.kt_config.layer_idx), int(out_cpu[cslot].data_ptr()), nbytes)\n'
        '                if rc != 0:\n'
        '                    raise RuntimeError(f"kt_shm_launch_publish failed rc={rc}")\n'
        '                out_gpu[cslot].copy_(out_cpu[cslot], non_blocking=True)\n'
        '                cpu_dev_out = out_gpu[cslot]\n'
        '            else:\n'
        '                r1_pin = self._kt_r1_pinned_cpu[:qlen]\n'
        '                if not hasattr(self, "_kt_r1_dev_outs"):\n'
        '                    self._kt_r1_dev_outs = {}\n'
        '                r1_dev = self._kt_r1_dev_outs.get((qlen, hidden_states.dtype))\n'
        '                if r1_dev is None:\n'
        '                    r1_dev = torch.empty((qlen, h_dim), dtype=hidden_states.dtype, device=device)\n'
        '                    self._kt_r1_dev_outs[(qlen, hidden_states.dtype)] = r1_dev\n'
        '                rc = lib.kt_shm_launch_recv(int(side_stream.npu_stream), int(self.kt_config.layer_idx), int(r1_pin.data_ptr()), nbytes)\n'
        '                if rc != 0:\n'
        '                    raise RuntimeError(f"kt_shm_launch_recv failed rc={rc}")\n'
        '                r1_dev.copy_(r1_pin, non_blocking=True)\n'
        '                cpu_dev_out = r1_dev\n'
        '            join_event.record(side_stream)\n'
        '        self._kt_deferred_ar_join = (join_event, compute_stream, cpu_dev_out)\n'
        '        if not getattr(self, "_kt_moe_ar_audit_logged", False):\n'
        '            logger.info("[KT_MOE_AR_OVERLAP AUDIT] rank=%d layer=%d qlen=%d active=True", self.tp_rank, self.kt_config.layer_idx, qlen)\n'
        '            self._kt_moe_ar_audit_logged = True\n\n'
        '    def _finish_deferred_moe_ar_join(self):\n'
        '        pending = getattr(self, "_kt_deferred_ar_join", None)\n'
        '        if pending is None:\n'
        '            return None\n'
        '        self._kt_deferred_ar_join = None\n'
        '        join_event, compute_stream, cpu_dev_out = pending\n'
        '        compute_stream.wait_event(join_event)\n'
        '        return cpu_dev_out\n\n'
        '    def _ascend_pre_dispatch(self, dispatcher, hidden_states, topk_output):\n'
        '        del dispatcher\n'
        '        self._kt_deferred_ar_join = None\n'
        '        is_capturing = _npu_use_graph_host_callback(hidden_states.device)\n'
        '        use_ar_overlap = (\n'
        '            _KT_OVERLAP_MOE_AR\n'
        '            and _KT_SIDE_STREAM\n'
        '            and self.tp_size == 2\n'
        '            and is_capturing\n'
        '            and getattr(self, "_kt_allow_ar_overlap", False)\n'
        '            and 0 < int(hidden_states.shape[0]) <= 16\n'
        '            and (self.tp_rank == 1 or (self.tp_rank == 0 and self.wrapper is not None))\n'
        '        )\n'
        '        use_graph = (\n'
        '            self.tp_rank == 0\n'
        '            and self.wrapper is not None\n'
        '            and is_capturing\n'
        '        )\n'
        '        self._ascend_pending_hidden_states = hidden_states\n'
        '        self._ascend_pending_graph = use_graph\n'
        '        if use_ar_overlap:\n'
        '            self._submit_moe_ar_overlap_forked(hidden_states, topk_output)\n'
        '        elif use_graph and _KT_SIDE_STREAM:\n'
        '            self._submit_raw_npu_graph_forked(hidden_states, topk_output)\n'
        '        elif use_graph:\n'
        '            self._submit_raw_npu_graph(hidden_states, topk_output)\n'
        '        else:\n'
        '            self._submit_raw(hidden_states, topk_output)\n'
    )
    txt = once(txt, old_pre_disp, new_pre_disp)

    # 4. In _ascend_post_combine, if _kt_deferred_ar_join is active, skip waiting/adding here!
    old_post = (
        '    def _ascend_post_combine(self, dispatcher, hidden_states):\n'
        '        del dispatcher\n'
        '        original = self._ascend_pending_hidden_states\n'
        '        pending_join = self._ascend_pending_join\n'
        '        self._ascend_pending_join = None\n'
    )
    new_post = (
        '    def _ascend_post_combine(self, dispatcher, hidden_states):\n'
        '        del dispatcher\n'
        '        if getattr(self, "_kt_deferred_ar_join", None) is not None:\n'
        '            self._ascend_pending_hidden_states = None\n'
        '            self._ascend_pending_graph = False\n'
        '            return hidden_states\n'
        '        original = self._ascend_pending_hidden_states\n'
        '        pending_join = self._ascend_pending_join\n'
        '        self._ascend_pending_join = None\n'
    )
    txt = once(txt, old_post, new_post)

    compile(txt, str(p), 'exec')
    p.write_text(txt, encoding='utf-8', newline='\n')
    return sha256_file(p)


def patch_deepseek_v2(p: Path) -> str:
    txt = p.read_text(encoding='utf-8')
    if '_finish_deferred_moe_ar_join' in txt:
        return sha256_file(p)

    # Enable _kt_allow_ar_overlap ONLY when this call will actually run tensor_model_parallel_all_reduce!
    old_enter = (
        '        if _kt_shared_overlap:\n'
        '            _shared_box = [None]\n'
    )
    new_enter = (
        '        _kt_ar_will_run = (\n'
        '            os.environ.get("KT_OVERLAP_MOE_AR", "0") == "1"\n'
        '            and isinstance(self.experts.quant_method, KTEPWrapperMethod)\n'
        '            and self.tp_size == 2\n'
        '            and not should_skip_post_experts_all_reduce(is_tp_path=True)\n'
        '            and 0 < hidden_states.shape[0] <= 16\n'
        '        )\n'
        '        if _kt_ar_will_run:\n'
        '            self.experts.quant_method._kt_allow_ar_overlap = True\n'
        '        if _kt_shared_overlap:\n'
        '            _shared_box = [None]\n'
    )
    txt = once(txt, old_enter, new_enter)

    old_ret = (
        '        if shared_output is not None and self._shared_expert_tp1:\n'
        '            final_hidden_states += shared_output\n'
        '        return final_hidden_states\n'
    )
    new_ret = (
        '        if shared_output is not None and self._shared_expert_tp1:\n'
        '            final_hidden_states += shared_output\n'
        '        if _kt_ar_will_run:\n'
        '            self.experts.quant_method._kt_allow_ar_overlap = False\n'
        '            _cpu_out = self.experts.quant_method._finish_deferred_moe_ar_join()\n'
        '            if _cpu_out is not None:\n'
        '                if self.routed_scaling_factor == 1.0:\n'
        '                    final_hidden_states.add_(_cpu_out)\n'
        '                else:\n'
        '                    final_hidden_states.add_(_cpu_out, alpha=self.routed_scaling_factor)\n'
        '        return final_hidden_states\n'
    )
    txt = once(txt, old_ret, new_ret)

    compile(txt, str(p), 'exec')
    p.write_text(txt, encoding='utf-8', newline='\n')
    return sha256_file(p)


def main():
    root = Path(sys.argv[1]).resolve()
    manifest = Path(sys.argv[2]).resolve()
    out = {
        'kt_ep_wrapper.py': patch_kt_ep_wrapper(root / 'python/sglang/srt/layers/moe/kt_ep_wrapper.py'),
        'deepseek_v2.py': patch_deepseek_v2(root / 'python/sglang/srt/models/deepseek_v2.py'),
    }
    manifest.write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
    print('[PATCH MOE_AR_OVERLAP OK]', json.dumps(out), flush=True)


if __name__ == '__main__':
    main()
