"""Run with TORCH_DEVICE_BACKEND_AUTOLOAD=0 inside the inference image on CPU."""
import torch, ast, types
from pathlib import Path
N = types.SimpleNamespace
s = Path("/experiment/sglang/python/sglang/srt/model_executor/model_runner.py").read_text()
f = next(n for n in ast.walk(ast.parse(s)) if isinstance(n,ast.FunctionDef) and n.name=="_apply_kt_split_balance_routing")
f.decorator_list = []
exec(compile(ast.Module(body=[f],type_ignores=[]),"route","exec"))
torch.manual_seed(20261224)
for k in [80,160]:
    mods = []
    for layer in range(43):
        mask = torch.randperm(256)<k
        qm = N(num_gpu_experts=k,kt_config=N(layer_idx=layer),gpu_experts_mask=mask)
        mods.append((str(layer), N(experts=N(quant_method=qm),topk=N(tid2eid=torch.zeros(128,6,dtype=torch.int32) if layer<3 else None),gate=N(e_score_correction_bias=torch.zeros(256)))))
    runner = N(ps=N(tp_rank=0),model=N(named_modules=lambda:mods))
    for m in range(7):
        _apply_kt_split_balance_routing(runner,m,"test")
        for idx, mod in mods:
            ids = mod.topk.tid2eid if int(idx)<3 else mod.gate.e_score_correction_bias.topk(6).indices[None,:]
            assert all(len(set(row))==6 for row in ids.tolist())
            assert (mod.experts.quant_method.gpu_experts_mask[ids.long()].sum(-1)==6-m).all()
print("PASS both K, 43 layers, all splits")
