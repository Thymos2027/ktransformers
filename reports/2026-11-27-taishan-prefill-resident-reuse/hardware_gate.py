"""Real full-layer conversion, format-aware gather and stable-address replay."""
import json
import os
from pathlib import Path
from types import SimpleNamespace


def main():
    import original_hardware_gate
    original_hardware_gate.main()
    import torch
    import torch_npu
    from sglang.srt.layers.moe import kt_stream_prefill as stream
    from sglang.srt.layers.moe.kt_ablation import NAMES, convert_expert
    device=torch.device('npu:0')
    cfg=json.loads((Path(os.environ['DSV4_MODEL_PATH'])/'config.json').read_text())
    H,I=cfg['hidden_size'],cfg['moe_intermediate_size']
    layer=torch.nn.Module()
    for name,shape in (('w13_weight',(2,H,2*I)),('w2_weight',(2,I,H)),
                       ('w13_weight_scale',(2,2*I)),('w2_weight_scale',(2,H))):
        dtype=torch.int8 if name.endswith('weight') else torch.bfloat16
        value=torch.empty(shape,dtype=dtype,device=device)
        if dtype==torch.int8:value=torch_npu.npu_format_cast(value,29)
        setattr(layer,name,torch.nn.Parameter(value,requires_grad=False))
    references={e:convert_expert(0,e,layer) for e in (0,5,7)}
    pool=stream._stream_layer_weights(0,device)
    wrap=SimpleNamespace(num_gpu_experts=2,gpu_experts_mask=torch.zeros(256,dtype=torch.bool),
                         logical_to_gpu_index=torch.full((256,),-1,dtype=torch.int64),wrapper=None)
    stream._REGISTRY[0]=(layer,wrap)
    pointers={n:getattr(layer,n).data_ptr() for n in NAMES}
    hidden=torch.randn((1,H),dtype=torch.bfloat16,device=device)*.01
    weights=torch.ones((1,1),dtype=torch.bfloat16,device=device)
    route=torch.ones((1,1),dtype=torch.int32,device=device)

    def forward(values,ids,count):
        return stream._streaming_fused_experts(hidden,values['w13_weight'],values['w13_weight_scale'],
            values['w2_weight'],values['w2_weight_scale'],weights,ids,1,count)

    def gather(expert):
        topk=SimpleNamespace(topk_ids=torch.tensor([[0,expert]],dtype=torch.int64,device=device))
        stream._apply_resident_layer_depool(0,topk,*pool)
        torch.npu.synchronize()
        for slot,e in enumerate((0,expert)):
            for name in NAMES:
                torch.testing.assert_close(getattr(layer,name).cpu()[slot:slot+1],
                                           references[e][name].cpu(),rtol=0,atol=0)
        if pointers!={n:getattr(layer,n).data_ptr() for n in NAMES}:
            raise RuntimeError('Gather replaced captured storage')

    expected={e:forward(references[e],torch.zeros_like(route),1).clone() for e in (5,7)}
    resident={n:getattr(layer,n) for n in NAMES}
    gather(5);forward(resident,route,2);torch.npu.synchronize()
    graph=torch.npu.NPUGraph()
    with torch.npu.graph(graph,stream=torch.npu.Stream(device=device)):
        output=forward(resident,route,2)
    errors=[]
    for e in (7,5,7,5,7):
        gather(e);graph.replay();torch.npu.synchronize()
        torch.testing.assert_close(output,expected[e],rtol=.01,atol=.01)
        errors.append(float((output-expected[e]).abs().max().item()))
    result=dict(passed=True,source='Actual streaming full-256-expert layer0 conversion',
                gather_weights_scales_exact=True,stable_addresses=True,graph_replays=5,
                max_abs_errors=errors,full_model_checks='All 1376 fixed experts checked separately before timing')
    Path('/experiment/prefill-reuse-hardware-gate.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
