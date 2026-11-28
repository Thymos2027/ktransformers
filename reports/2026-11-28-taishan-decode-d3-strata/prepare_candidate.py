"""Patch an isolated, pinned SGLang tree for Direction 3 (Full-Stack v4+D1+D2 + Strata Online Residency)."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

BASE = 'python/sglang/srt/'
IDENTITIES = {
    BASE + 'layers/moe/kt_stream_prefill.py': 'cbe7904dd2ddd87f4e94c2a7fda56af7f84be9d54a80117e564e54a318047dd2',
    BASE + 'layers/moe/kt_ep_wrapper.py': 'ac454c4aa5410181625a8c9aa520b7c18b6ab210e2706586e0fc7d64aad4dd8f',
    BASE + 'model_executor/model_runner.py': 'aaeb661f2b6b385f6fe667f96039e569b6ff933a33530fe6d559675ea31f6f76',
}


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('Pinned integration site changed: ' + old[:100])
    return text.replace(old, new)


def patched(name, text):
    if name.endswith('kt_stream_prefill.py'):
        text = once(
            text,
            '            if E and H and I:\n                reserve_slot_depool(E, H, I, dev)\n            return',
            '            if E and H and I:\n'
            '                from sglang.srt.layers.moe.kt_prefill_opt import ENABLED as _OPT_EN\n'
            '                (reserve_slot if _OPT_EN else reserve_slot_depool)(E, H, I, dev)\n'
            '            return',
        )
        text = once(
            text,
            '    w13, s13b, w2, s2b = _stream_layer_weights(layer_idx, x.device)',
            '    from sglang.srt.layers.moe.kt_prefill_opt import stream_layer_weights\n'
            '    w13, s13b, w2, s2b = stream_layer_weights(layer_idx, x.device)',
        )
        text = once(
            text,
            '    layer.w2_weight_scale.data.copy_(torch.index_select(s2b, 0, top))',
            '    layer.w2_weight_scale.data.copy_(torch.index_select(s2b, 0, top))\n'
            '    from sglang.srt.layers.moe.kt_strata_residency import on_prefill_layer\n'
            '    on_prefill_layer(L, counts, w13, s13b, w2, s2b)',
        )
        return once(
            text,
            '        return _streaming_forward(layer_idx, hidden_states, topk_output, top_k, E)',
            '        out = _streaming_forward(layer_idx, hidden_states, topk_output, top_k, E)\n'
            '        logger.info("[KT PREFILL AUDIT] layer=%d tokens=%d handled=True", layer_idx, hidden_states.shape[0])\n'
            '        return out',
        )
    if name.endswith('kt_ep_wrapper.py'):
        text = once(
            text,
            '_KT_SIDE_STREAM = os.environ.get("KT_SIDE_STREAM", "") == "1"',
            '_KT_SIDE_STREAM = os.environ.get("KT_SIDE_STREAM", "") == "1"\n'
            '_KT_DECODE_FAST_CB = os.environ.get("KT_DECODE_FAST_CB", "") == "1"',
        )
        text = once(
            text,
            '        maybe_reserve_slot(self, layer.w13_weight.device, layer)',
            '        maybe_reserve_slot(self, layer.w13_weight.device, layer)\n'
            '        from sglang.srt.layers.moe.kt_strata_residency import register as _strata_register\n'
            '        _strata_register(self, layer)',
        )
        text = once(
            text,
            '        self.wrapper.copy_inputs_to_cpu_buffers(hidden_states, topk_ids, topk_weights)\n'
            '        torch_npu.npu._launch_host_func(\n'
            '            stream,\n'
            '            _kt_npu_graph_host_forward,\n'
            '            (self.wrapper, hidden_states, stream_handle),\n'
            '        )',
            '        self.wrapper.copy_inputs_to_cpu_buffers(hidden_states, topk_ids, topk_weights)\n'
            '        if _KT_DECODE_FAST_CB and hasattr(self.wrapper, "launch_pinned_forward_direct_ascend"):\n'
            '            direct_handle = int(stream.npu_stream)\n'
            '            if self.wrapper.launch_pinned_forward_direct_ascend(hidden_states, direct_handle):\n'
            '                if not getattr(self, "_kt_fast_cb_audit_logged", False):\n'
            '                    logger.info("[KT FAST CB AUDIT] layer=%d direct_cpp=True", self.kt_config.layer_idx)\n'
            '                    self._kt_fast_cb_audit_logged = True\n'
            '                return\n'
            '        torch_npu.npu._launch_host_func(\n'
            '            stream,\n'
            '            _kt_npu_graph_host_forward,\n'
            '            (self.wrapper, hidden_states, stream_handle),\n'
            '        )',
        )
        return once(
            text,
            '        self._ascend_pending_join = (join_event, side_stream, compute_stream)',
            '        self._ascend_pending_join = (join_event, side_stream, compute_stream)\n'
            '        if not getattr(self, "_kt_side_audit_logged", False):\n'
            '            logger.info("[KT SIDE AUDIT] layer=%d forked=True", self.kt_config.layer_idx)\n'
            '            self._kt_side_audit_logged = True',
        )
    return once(
        text,
        '        forward_batch.apply_deprecated_skip_attn_backend_init(skip_attn_backend_init)',
        '        forward_batch.apply_deprecated_skip_attn_backend_init(skip_attn_backend_init)\n'
        '        if not self.is_draft_worker:\n'
        '            from sglang.srt.layers.moe.kt_strata_residency import before_forward as _strata_before\n'
        '            _strata_before(forward_batch)',
    )


def main(root):
    after, contents = {}, {}
    for name, expected in IDENTITIES.items():
        data = (root / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError('Source identity mismatch: ' + name)
        contents[name] = patched(name, data.decode('utf-8'))
        compile(contents[name], name, 'exec')
    for name, text in contents.items():
        (root / name).write_text(text, encoding='utf-8', newline='\n')
        after[name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
    for extra in (
        'kt_prefill_opt.py',
        'mxfp4_fused_fast.cpp',
        'kt_host_copy.cpp',
        'strata_policy.py',
        'kt_strata_residency.py',
    ):
        target = root / BASE / 'layers/moe' / extra
        if target.exists():
            raise ValueError('Integration file already exists: ' + extra)
        shutil.copyfile(Path(__file__).parent / extra, target)
        after[str(target.relative_to(root)).replace('\\', '/')] = hashlib.sha256(target.read_bytes()).hexdigest()
    (root.parent / 'candidate.json').write_text(
        json.dumps(
            dict(
                before=IDENTITIES,
                after=after,
                feature='Direction 3: Strata Generic Online Hot-Expert Residency + Prefill Runner-Up Async D2H/H2D on Full-Stack Prefill v4 + Decode D1+D2',
                tp=1,
                ep=1,
                max_running_requests=1,
                new_native_extension=True,
            ),
            indent=2,
        )
        + '\n',
        encoding='utf-8',
    )


if __name__ == '__main__':
    main(Path(sys.argv[1]))
