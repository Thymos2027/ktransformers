from pathlib import Path
import shutil

src = Path('/data/deploy/dsv4-cpu-npu-balance-20261223/sglang')
dst = Path('sglang')
shutil.copytree(src, dst, symlinks=True, ignore=shutil.ignore_patterns('.git', '__pycache__', '*.pyc'))
srt = dst / 'python/sglang/srt'

def patch(name, changes):
    path = srt / name
    assert path.resolve().is_relative_to(dst.resolve())
    s = path.read_text()
    for old, new in changes:
        assert s.count(old) == 1, old
        s = s.replace(old, new)
    compile(s, name, 'exec')
    path.write_text(s)

patch('model_executor/model_runner.py', [
    ('            self._apply_kt_split_balance_routing(m_cpu=_init_cpu, tag=f"init_c{_init_cpu}")',
     '''            if _init_cpu >= 0:
                self._apply_kt_split_balance_routing(m_cpu=_init_cpu, tag=f"init_c{_init_cpu}")'''),
    ('# Coprime strides: gcd(5, 32)=1, gcd(37, 224)=1', '''# Resolve packed slots to logical ids separately in each layer.
            mask = qm.gpu_experts_mask.detach().cpu().numpy().astype(bool)
            assert int(mask.sum()) == K
            order = _np.concatenate((_np.flatnonzero(mask), _np.flatnonzero(~mask))).astype(_np.int32)'''),
    ('            assert len(set(npu_slots))', '''            npu_slots = [int(order[i]) for i in npu_slots]
            cpu_slots = [int(order[i]) for i in cpu_slots]
            assert len(set(npu_slots))'''),
    ('arr = _np.concatenate(cols, axis=1).astype(_np.int32)', 'arr = order[_np.concatenate(cols, axis=1)]'),
    ('print(f"[KT_SPLIT SWITCH ERR] err={_se}", flush=True)', 'raise RuntimeError("split switch failed") from _se'),
    ('                return ModelRunnerOutput(logits_output=ret, can_run_graph=can_run_graph)', '''                # Read retained graph outputs only on a separate diagnostic request.
                if self.ps.tp_rank == 0 and _kt_sp_os.path.isfile("/experiment/probe.json"):
                    import json as _probe_json
                    import torch as _pt
                    with open("/experiment/probe.json") as _pf:
                        _ptag = _probe_json.load(_pf)["tag"]
                    _pbs = int(forward_batch.batch_size)
                    _pt.npu.synchronize()
                    _r = _pt._balance_refs
                    _ids = _pt.stack([_r[_pbs, i][0] for i in range(43)]).cpu().long()
                    _mask = _pt.stack([_r[_pbs, i][1] for i in range(43)]).cpu().bool()
                    assert _ids.shape == (43, _pbs, 6) and _ids.min() >= 0 and _ids.max() < 256
                    _miss = (~_mask.gather(1, _ids.reshape(43, -1)).view_as(_ids)).sum(-1)
                    with open("/experiment/routes.jsonl", "a") as _pf:
                        _pf.write(_probe_json.dumps(dict(tag=_ptag, bs=_pbs, ids=_ids.tolist(), cpu=_miss.tolist())) + "\\n")
                return ModelRunnerOutput(logits_output=ret, can_run_graph=can_run_graph)''')
])
patch('layers/moe/kt_ep_wrapper.py', [
    ('_cpu_per_tok = (_ids >= _k).sum(dim=-1)', '''assert _ids.min() >= 0 and _ids.max() < self.gpu_experts_mask.numel()
                    _cpu_per_tok = (~self.gpu_experts_mask.detach().cpu().bool()[_ids.long()]).sum(dim=-1)'''),
    ('        if use_graph and _KT_SIDE_STREAM:', '''        if use_graph:
            # Keep these tensors live across replay, without adding copy kernels to the timed path.
            if not hasattr(torch, "_balance_refs"):
                torch._balance_refs = {}
            torch._balance_refs[int(hidden_states.shape[0]), int(self.kt_config.layer_idx)] = (
                topk_output.topk_ids, self.gpu_experts_mask)
        if use_graph and _KT_SIDE_STREAM:''')
])
for d in ('logs', 'cache', 'prof_out'):
    Path(d).mkdir(exist_ok=True)
print("Prepared isolated SGLang copy")
