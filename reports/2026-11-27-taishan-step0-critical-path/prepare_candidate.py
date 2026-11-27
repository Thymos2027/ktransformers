"""Patch an isolated, pinned SGLang tree for Step 0 critical-path profiling."""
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
        return once(
            text,
            '        return _streaming_forward(layer_idx, hidden_states, topk_output, top_k, E)',
            '        from sglang.srt.layers.moe.kt_step0_profile import streaming_forward\n'
            '        out = streaming_forward(layer_idx, hidden_states, topk_output, top_k, E)\n'
            '        logger.info("[KT PREFILL AUDIT] layer=%d tokens=%d handled=True", layer_idx, hidden_states.shape[0])\n'
            '        return out',
        )
    if name.endswith('kt_ep_wrapper.py'):
        text = once(
            text,
            '    wrapper.run_pinned_forward_sync(hidden_states, stream_handle)',
            '    from sglang.srt.layers.moe.kt_step0_profile import run_host_forward\n'
            '    run_host_forward(wrapper, hidden_states, stream_handle)',
        )
        text = once(
            text,
            '        maybe_reserve_slot(self, layer.w13_weight.device, layer)',
            '        maybe_reserve_slot(self, layer.w13_weight.device, layer)\n'
            '        from sglang.srt.layers.moe.kt_step0_profile import register\n'
            '        register(self, layer)',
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
        '            from sglang.srt.layers.moe.kt_step0_profile import before_forward\n'
        '            before_forward(forward_batch)',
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
    target = root / BASE / 'layers/moe/kt_step0_profile.py'
    if target.exists():
        raise ValueError('Integration module already exists: kt_step0_profile.py')
    shutil.copyfile(Path(__file__).parent / 'kt_step0_profile.py', target)
    after[str(target.relative_to(root)).replace('\\', '/')] = hashlib.sha256(target.read_bytes()).hexdigest()
    (root.parent / 'candidate.json').write_text(
        json.dumps(
            dict(
                before=IDENTITIES,
                after=after,
                feature='Step 0 critical-path breakdown: clean baseline vs staged prefill + zero-sync decode profile + KT_MOE_PHASE_TIMING',
                tp=1,
                ep=1,
                max_running_requests=1,
                new_native_extension=False,
            ),
            indent=2,
        )
        + '\n',
        encoding='utf-8',
    )


if __name__ == '__main__':
    main(Path(sys.argv[1]))
