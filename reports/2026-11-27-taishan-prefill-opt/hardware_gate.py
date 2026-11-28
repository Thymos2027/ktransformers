"""Real 910B bit-exact hardware gate: verify mxfp4_fused_blk_nd_t + async H2D matches original byte-for-byte."""
import json
import os
from pathlib import Path
import time


def main():
    import torch
    import torch_npu
    torch.npu.config.allow_internal_format = True

    from sglang.srt.layers.moe import kt_stream_prefill as stream
    from sglang.srt.layers.moe import kt_prefill_opt as opt

    device = torch.device('npu:0')
    cfg = json.loads((Path(os.environ['DSV4_MODEL_PATH']) / 'config.json').read_text())
    E = int(cfg['n_routed_experts'])
    H = int(cfg['hidden_size'])
    I = int(cfg['moe_intermediate_size'])
    L = int(cfg['num_hidden_layers'])
    stream._remember_dims(E, H, I, L)

    # Compile/load our fast AscendC kernel first and record build time.
    t_build = time.perf_counter()
    lib = opt.get_lib()
    build_s = time.perf_counter() - t_build

    # Load real Layer 0 GGUF blocks into ping-pong pinned host buffers.
    stream._fill_stage(0)
    host_b13 = stream._MX_PP['w13'][0]
    host_b2 = stream._MX_PP['w2'][0]

    # Allocate reference ND slots (baseline reserve_slot_depool) and optimized FRACTAL_NZ slots (reserve_slot).
    ref_slot13 = torch.empty((E, H, 2 * I), dtype=torch.int8, device=device)
    ref_slot2 = torch.empty((E, I, H), dtype=torch.int8, device=device)
    opt_slot13 = torch_npu.npu_format_cast(torch.empty((E, H, 2 * I), dtype=torch.int8, device=device), 29)
    opt_slot2 = torch_npu.npu_format_cast(torch.empty((E, I, H), dtype=torch.int8, device=device), 29)

    # Run baseline once (warmup) + timed pass.
    def run_ref():
        blk13 = host_b13.to(device, non_blocking=True)
        blk2 = host_b2.to(device, non_blocking=True)
        w13, s13, w2, s2 = stream._mxfp4_convert_blk_fn()(blk13, blk2, H, I, out_w13=ref_slot13, out_w2=ref_slot2)
        torch.npu.synchronize()
        del blk13, blk2
        return w13, s13, w2, s2

    def run_opt():
        w13, s13, w2, s2 = opt.convert_layer_async_pinned(host_b13, host_b2, opt_slot13, opt_slot2, H, I, device)
        torch.npu.synchronize()
        return w13, s13, w2, s2

    run_ref()
    run_opt()

    t0 = time.perf_counter()
    rw13, rs13, rw2, rs2 = run_ref()
    ref_ms = 1000.0 * (time.perf_counter() - t0)

    t1 = time.perf_counter()
    ow13, os13, ow2, os2 = run_opt()
    opt_ms = 1000.0 * (time.perf_counter() - t1)

    # Strict bit-exact logical value verification on ALL 256 experts of Layer 0 (de-formats NZ on CPU).
    eq_w13 = bool(torch.equal(rw13.cpu(), ow13.cpu()))
    eq_w2 = bool(torch.equal(rw2.cpu(), ow2.cpu()))
    eq_s13 = bool(torch.equal(rs13.cpu(), os13.cpu()))
    eq_s2 = bool(torch.equal(rs2.cpu(), os2.cpu()))

    # Also verify format-aware gather into FRACTAL_NZ resident parameter matches bit-for-bit!
    top = torch.tensor([0, 5, 31, 127, 255], dtype=torch.long, device=device)
    res_ref = torch_npu.npu_format_cast(torch.empty((5, H, 2 * I), dtype=torch.int8, device=device), 29)
    res_opt = torch_npu.npu_format_cast(torch.empty((5, H, 2 * I), dtype=torch.int8, device=device), 29)
    res_ref.copy_(torch.index_select(rw13, 0, top))
    res_opt.copy_(torch.index_select(ow13, 0, top))
    torch.npu.synchronize()
    eq_gather = bool(torch.equal(res_ref.cpu(), res_opt.cpu()))

    # Also verify _streaming_fused_experts numerical equivalence on real Layer 0 weights!
    torch.manual_seed(0)
    hidden = torch.randn((8, H), dtype=torch.bfloat16, device=device) * 0.02
    topk_ids = torch.randint(0, E, (8, 6), dtype=torch.int32, device=device)
    topk_weights = torch.full((8, 6), 1.0 / 6.0, dtype=torch.bfloat16, device=device)
    out_ref = stream._streaming_fused_experts(hidden, rw13, rs13, rw2, rs2, topk_weights, topk_ids, 6, E)
    out_opt = stream._streaming_fused_experts(hidden, ow13, os13, ow2, os2, topk_weights, topk_ids, 6, E)
    torch.npu.synchronize()
    gmm_max_abs = float((out_ref - out_opt).abs().max().item())
    if gmm_max_abs > 0.02:
        raise RuntimeError(f'Streaming GMM mismatch between ND ref and NZ opt: max_abs={gmm_max_abs}')

    if not (eq_w13 and eq_w2 and eq_s13 and eq_s2 and eq_gather):
        diff_w13 = int((rw13 != ow13).sum().item()) if not eq_w13 else 0
        diff_w2 = int((rw2 != ow2).sum().item()) if not eq_w2 else 0
        diff_s13 = int((rs13 != os13).sum().item()) if not eq_s13 else 0
        diff_s2 = int((rs2 != os2).sum().item()) if not eq_s2 else 0
        raise RuntimeError(
            f'Bit-exact hardware gate FAILED: diff_w13={diff_w13} diff_w2={diff_w2} '
            f'diff_s13={diff_s13} diff_s2={diff_s2} eq_gather={eq_gather}'
        )

    result = dict(
        passed=True,
        library=lib._name,
        build_seconds=round(build_s, 3),
        layer=0,
        experts=E,
        hidden=H,
        intermediate=I,
        bit_exact=dict(w13=eq_w13, w2=eq_w2, s13=eq_s13, s2=eq_s2, resident_gather=eq_gather),
        gmm_max_abs=round(gmm_max_abs, 6),
        checked_bytes=int(rw13.numel() + rw2.numel() + rs13.numel() * 2 + rs2.numel() * 2),
        ref_layer_ms=round(ref_ms, 2),
        opt_layer_ms=round(opt_ms, 2),
        layer_speedup=round(ref_ms / opt_ms, 3),
        projected_43layer_saved_s=round((ref_ms - opt_ms) * 43 / 1000.0, 2),
    )
    Path('/experiment/prefill-opt-hardware-gate.json').write_text(json.dumps(result, indent=2) + '\n')
    print('[HARDWARE GATE] ' + json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
