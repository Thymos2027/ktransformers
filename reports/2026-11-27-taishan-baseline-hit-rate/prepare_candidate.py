"""Install only observer hooks in an isolated, identity-checked baseline tree."""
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


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('Pinned integration site changed: '+old[:100])
    return text.replace(old, new)


def patched(name, text):
    if name.endswith('kt_stream_prefill.py'):
        old = '        return _streaming_forward(layer_idx, hidden_states, topk_output, top_k, E)'
        return replace_once(text, old, '''        out = _streaming_forward(layer_idx, hidden_states, topk_output, top_k, E)
        logger.info("[KT PREFILL AUDIT] layer=%d tokens=%d handled=True", layer_idx, hidden_states.shape[0])
        return out''')
    if name.endswith('kt_ep_wrapper.py'):
        old = '    wrapper.run_pinned_forward_sync(hidden_states, stream_handle)'
        text = replace_once(text, old, old+'''
    from sglang.srt.layers.moe.kt_route_audit import record_decode
    record_decode(wrapper, hidden_states)''')
        old = '        maybe_reserve_slot(self, layer.w13_weight.device, layer)'
        text = replace_once(text, old, old+'''
        from sglang.srt.layers.moe.kt_route_audit import register
        register(self, layer)''')
        old = '        self._ascend_pending_join = (join_event, side_stream, compute_stream)'
        return replace_once(text, old, old+'''
        if not getattr(self, "_kt_side_audit_logged", False):
            logger.info("[KT SIDE AUDIT] layer=%d forked=True", self.kt_config.layer_idx)
            self._kt_side_audit_logged = True''')
    old = '        forward_batch.apply_deprecated_skip_attn_backend_init(skip_attn_backend_init)'
    return replace_once(text, old, old+'''
        if not self.is_draft_worker:
            from sglang.srt.layers.moe.kt_route_audit import before_forward
            before_forward(forward_batch)''')


def main(root):
    before, after = {}, {}
    for name, expected in IDENTITIES.items():
        path = root/name
        data = path.read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected:
            raise ValueError('Source identity mismatch: '+name)
        before[name] = actual
        text = patched(name, data.decode())
        compile(text, name, 'exec')
        path.write_text(text, encoding='utf-8', newline='\n')
        after[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    for name in ('kt_route_audit.py', 'route_analysis.py'):
        source = Path(__file__).parent/name
        destination = root/BASE/'layers/moe'/name
        if destination.exists():
            raise ValueError('Audit module already exists')
        shutil.copyfile(source, destination)
        after[str(destination.relative_to(root)).replace('\\', '/')] = hashlib.sha256(destination.read_bytes()).hexdigest()
    (root.parent/'candidate.json').write_text(json.dumps(dict(before=before, after=after,
        feature='Fixed-resident baseline decode route diagnostic', changes_resident_set=False,
        scalar_input_read_per_step=True, performance_measurement=False), indent=2)+'\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
