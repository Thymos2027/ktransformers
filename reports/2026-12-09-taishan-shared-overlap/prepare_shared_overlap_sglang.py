"""Patch deepseek_v2.py and kt_ep_wrapper.py to overlap Shared Experts on main_stream
inside the CPU MoE side_stream window (controlled by KT_OVERLAP_SHARED_EXPERTS=1).

Zero extra NPU streams, zero extra Events, zero tensor clones, zero AI Core contention
with resident K=64 MoE, and 100% Bit-Exact reduction order.
"""
import hashlib
from pathlib import Path
import sys


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def once(txt: str, old: str, new: str) -> str:
    cnt = txt.count(old)
    if cnt != 1:
        raise RuntimeError(f'Expected 1 match, got {cnt} for:\n{old[:240]}')
    return txt.replace(old, new, 1)


def main():
    root = Path(sys.argv[1])

    # 1) Patch deepseek_v2.py
    dv2_p = root / 'python/sglang/srt/models/deepseek_v2.py'
    dv2 = dv2_p.read_text(encoding='utf-8')
    if 'KT_OVERLAP_SHARED_EXPERTS' not in dv2:
        dv2 = once(dv2, 'import logging\n', 'import logging\nimport os\n')

        old_pre = (
            '        shared_output = None\n'
            '        if hidden_states.shape[0] > 0:\n'
            '            # Quantize-once (SGLANG_OPT_MOE_QUANT_ONCE): only worthwhile when\n'
            '            # the shared expert also runs here on the same tensor.\n'
            '            pre_quant_input = (\n'
            '                None\n'
            '                if skip_shared_experts\n'
            '                else self._maybe_quant_moe_input_once(hidden_states)\n'
            '            )\n'
            '            if (\n'
            '                not defer_shared\n'
            '                and not self._fuse_shared_experts_inside_sbo\n'
            '                and not skip_shared_experts\n'
            '            ):\n'
            '                shared_output = self._forward_shared_experts(\n'
            '                    hidden_states,\n'
            '                    gemm_output_zero_allocator,\n'
            '                    pre_quant_input=pre_quant_input,\n'
            '                )\n'
        )
        new_pre = (
            '        shared_output = None\n'
            '        _kt_shared_overlap = (\n'
            '            os.environ.get("KT_OVERLAP_SHARED_EXPERTS", "0") == "1"\n'
            '            and isinstance(self.experts.quant_method, KTEPWrapperMethod)\n'
            '            and hasattr(self, "shared_experts")\n'
            '            and self.shared_experts is not None\n'
            '            and not defer_shared\n'
            '            and not self._fuse_shared_experts_inside_sbo\n'
            '            and not skip_shared_experts\n'
            '            and 0 < hidden_states.shape[0] <= 64\n'
            '        )\n'
            '        if hidden_states.shape[0] > 0:\n'
            '            # Quantize-once (SGLANG_OPT_MOE_QUANT_ONCE): only worthwhile when\n'
            '            # the shared expert also runs here on the same tensor.\n'
            '            pre_quant_input = (\n'
            '                None\n'
            '                if skip_shared_experts\n'
            '                else self._maybe_quant_moe_input_once(hidden_states)\n'
            '            )\n'
            '            if (\n'
            '                not _kt_shared_overlap\n'
            '                and not defer_shared\n'
            '                and not self._fuse_shared_experts_inside_sbo\n'
            '                and not skip_shared_experts\n'
            '            ):\n'
            '                shared_output = self._forward_shared_experts(\n'
            '                    hidden_states,\n'
            '                    gemm_output_zero_allocator,\n'
            '                    pre_quant_input=pre_quant_input,\n'
            '                )\n'
        )
        dv2 = once(dv2, old_pre, new_pre)

        old_call = (
            '        if pre_quant_input is not None:\n'
            '            final_hidden_states = self.experts(\n'
            '                hidden_states,\n'
            '                topk_output,\n'
            '                pre_quant_input=pre_quant_input,\n'
            '            )\n'
            '        else:\n'
            '            final_hidden_states = self.experts(\n'
            '                hidden_states,\n'
            '                topk_output,\n'
            '            )\n'
        )
        new_call = (
            '        if _kt_shared_overlap:\n'
            '            _shared_box = [None]\n'
            '            def _kt_run_shared(_x):\n'
            '                _shared_box[0] = self._forward_shared_experts(\n'
            '                    _x,\n'
            '                    gemm_output_zero_allocator,\n'
            '                    pre_quant_input=pre_quant_input,\n'
            '                )\n'
            '            self.experts.quant_method._kt_pending_shared_cb = _kt_run_shared\n'
            '            try:\n'
            '                if pre_quant_input is not None:\n'
            '                    final_hidden_states = self.experts(\n'
            '                        hidden_states,\n'
            '                        topk_output,\n'
            '                        pre_quant_input=pre_quant_input,\n'
            '                    )\n'
            '                else:\n'
            '                    final_hidden_states = self.experts(\n'
            '                        hidden_states,\n'
            '                        topk_output,\n'
            '                    )\n'
            '            finally:\n'
            '                self.experts.quant_method._kt_pending_shared_cb = None\n'
            '            shared_output = _shared_box[0]\n'
            '            if shared_output is None:\n'
            '                shared_output = self._forward_shared_experts(\n'
            '                    hidden_states,\n'
            '                    gemm_output_zero_allocator,\n'
            '                    pre_quant_input=pre_quant_input,\n'
            '                )\n'
            '        elif pre_quant_input is not None:\n'
            '            final_hidden_states = self.experts(\n'
            '                hidden_states,\n'
            '                topk_output,\n'
            '                pre_quant_input=pre_quant_input,\n'
            '            )\n'
            '        else:\n'
            '            final_hidden_states = self.experts(\n'
            '                hidden_states,\n'
            '                topk_output,\n'
            '            )\n'
        )
        dv2 = once(dv2, old_call, new_call)
        dv2_p.write_text(dv2, encoding='utf-8')
        print(f'[SHARED-OVERLAP PATCH OK] deepseek_v2.py sha256={sha256_file(dv2_p)}', flush=True)

    # 2) Patch kt_ep_wrapper.py: invoke _kt_pending_shared_cb inside _ascend_pre_dispatch
    #    RIGHT AFTER _submit_raw_npu_graph_forked launches side_stream CPU MoE, and BEFORE
    #    mask_cpu_expert_routing_npu / resident MoE dispatch (so hidden_states is untouched).
    kt_p = root / 'python/sglang/srt/layers/moe/kt_ep_wrapper.py'
    kt = kt_p.read_text(encoding='utf-8')
    if '_kt_pending_shared_cb' not in kt:
        old_pre_disp = (
            '        if use_graph and _KT_SIDE_STREAM:\n'
            '            self._submit_raw_npu_graph_forked(hidden_states, topk_output)\n'
            '        elif use_graph:\n'
            '            self._submit_raw_npu_graph(hidden_states, topk_output)\n'
            '        else:\n'
            '            self._submit_raw(hidden_states, topk_output)\n'
            '\n'
            '        safe_ids, safe_weights = mask_cpu_expert_routing_npu(\n'
        )
        new_pre_disp = (
            '        if use_graph and _KT_SIDE_STREAM:\n'
            '            self._submit_raw_npu_graph_forked(hidden_states, topk_output)\n'
            '        elif use_graph:\n'
            '            self._submit_raw_npu_graph(hidden_states, topk_output)\n'
            '        else:\n'
            '            self._submit_raw(hidden_states, topk_output)\n'
            '\n'
            '        # KT_OVERLAP_SHARED_EXPERTS=1: run Shared Experts on main_stream right after\n'
            '        # side_stream CPU MoE is forked, completely hidden behind CPU MoE latency.\n'
            '        _scb = getattr(self, "_kt_pending_shared_cb", None)\n'
            '        if _scb is not None:\n'
            '            self._kt_pending_shared_cb = None\n'
            '            _seen = getattr(self, "_kt_shared_audit_seen", None)\n'
            '            if _seen is None:\n'
            '                _seen = self._kt_shared_audit_seen = set()\n'
            '            _akey = (int(hidden_states.shape[0]), bool(use_graph))\n'
            '            if _akey not in _seen:\n'
            '                _seen.add(_akey)\n'
            '                print(f"[KT_SHARED_OVERLAP AUDIT] rank={self.tp_rank} layer={self.kt_config.layer_idx} bs={hidden_states.shape[0]} graph={use_graph} active=True", flush=True)\n'
            '            _scb(hidden_states)\n'
            '\n'
            '        safe_ids, safe_weights = mask_cpu_expert_routing_npu(\n'
        )
        kt = once(kt, old_pre_disp, new_pre_disp)
        kt_p.write_text(kt, encoding='utf-8')
        print(f'[SHARED-OVERLAP PATCH OK] kt_ep_wrapper.py sha256={sha256_file(kt_p)}', flush=True)


if __name__ == '__main__':
    main()
