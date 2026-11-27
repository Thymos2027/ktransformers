"""Patch an isolated, pinned SGLang tree for the four controlled arms."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

BASE = 'python/sglang/srt/'
IDENTITIES = {
    BASE+'layers/moe/kt_stream_prefill.py': 'cbe7904dd2ddd87f4e94c2a7fda56af7f84be9d54a80117e564e54a318047dd2',
    BASE+'layers/moe/kt_ep_wrapper.py': 'ac454c4aa5410181625a8c9aa520b7c18b6ab210e2706586e0fc7d64aad4dd8f',
    BASE+'model_executor/model_runner.py': 'aaeb661f2b6b385f6fe667f96039e569b6ff933a33530fe6d559675ea31f6f76',
}


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('Pinned integration site changed: '+old[:100])
    return text.replace(old, new)


def patched(name, text):
    if name.endswith('kt_stream_prefill.py'):
        return once(text, '        return _streaming_forward(layer_idx, hidden_states, topk_output, top_k, E)',
            '''        out = _streaming_forward(layer_idx, hidden_states, topk_output, top_k, E)
        from sglang.srt.layers.moe.kt_ablation import after_prefill
        after_prefill(layer_idx)
        logger.info("[KT PREFILL AUDIT] layer=%d tokens=%d handled=True", layer_idx, hidden_states.shape[0])
        return out''')
    if name.endswith('kt_ep_wrapper.py'):
        old = '    wrapper.run_pinned_forward_sync(hidden_states, stream_handle)'
        text = once(text, old, old+'''
    from sglang.srt.layers.moe.kt_ablation import record_decode
    record_decode(wrapper, hidden_states)''')
        old = '        maybe_reserve_slot(self, layer.w13_weight.device, layer)'
        text = once(text, old, old+'''
        from sglang.srt.layers.moe.kt_ablation import register
        register(self, layer)''')
        old = '        self._ascend_pending_join = (join_event, side_stream, compute_stream)'
        return once(text, old, old+'''
        if not getattr(self, "_kt_side_audit_logged", False):
            logger.info("[KT SIDE AUDIT] layer=%d forked=True", self.kt_config.layer_idx)
            self._kt_side_audit_logged = True''')
    old = '        forward_batch.apply_deprecated_skip_attn_backend_init(skip_attn_backend_init)'
    return once(text, old, old+'''
        if not self.is_draft_worker:
            from sglang.srt.layers.moe.kt_ablation import before_forward
            before_forward(forward_batch)''')


def main(root):
    after, contents = {}, {}
    for name, expected in IDENTITIES.items():
        data = (root/name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError('Source identity mismatch: '+name)
        contents[name] = patched(name, data.decode())
        compile(contents[name], name, 'exec')
    for name, text in contents.items():
        (root/name).write_text(text, encoding='utf-8', newline='\n')
        after[name] = hashlib.sha256((root/name).read_bytes()).hexdigest()
    for name in ('kt_ablation.py', 'base_residency.py', 'residency_policy.py'):
        target = root/BASE/'layers/moe'/name
        if target.exists():
            raise ValueError('Integration module already exists')
        shutil.copyfile(Path(__file__).parent/name, target)
        after[str(target.relative_to(root)).replace('\\', '/')] = hashlib.sha256(target.read_bytes()).hexdigest()
    (root.parent/'candidate.json').write_text(json.dumps(dict(before=IDENTITIES, after=after,
        feature='Observation/fixed/prepared-online ablation; identical startup cache in all arms',
        reference='PR18604 physical layout; unchanged original bounded frequency policy',
        tp=1, ep=1, max_running_requests=1, new_native_extension=False), indent=2)+'\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
