"""Hardware Gate for Decode Direction 1+2:
Compares untouched baseline kt_kernel vs Direction 1+2 candidate on real DeepSeek-V4-Flash
Layer 0 GGUF weights (96t / 4-NUMA / K=32):
  1) 8/8 bit-exact BF16 check (m=0..6 + qlen=4) through real 43L NPUGraph replay.
  2) L3-hot 43L NPUGraph timing across m=0..6 + 4K weighted average.
  3) DDR4-cold 43L sweep cycling 224 CPU experts [32..255] (144 MB/NUMA >> 32 MB L3).
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def run_arm(arm: str, out_path: str):
    if arm == 'opt':
        sys.path.insert(0, '/experiment/pypkg_opt')
    import torch
    import torch_npu
    import kt_kernel
    from kt_kernel import KTMoEWrapper, kt_kernel_ext

    ext_real = os.path.realpath(kt_kernel_ext.__file__)
    ext_sha = hashlib.sha256(Path(ext_real).read_bytes()).hexdigest()
    print(f'[{arm.upper()}] kt_kernel={kt_kernel.__file__} ext={ext_real} sha={ext_sha[:12]}', flush=True)
    if arm == 'opt':
        assert '/experiment/kt-kernel-opt/' in ext_real, ext_real
    else:
        assert ext_sha == '9b21e209ff3cfd63fe1068b18516b686962f69b7f4f8342a4bcef366931ef8c8', ext_sha

    device = torch.device('npu:0')
    cfg = json.loads((Path(os.environ['DSV4_MODEL_PATH']) / 'config.json').read_text())
    E = int(cfg['n_routed_experts'])
    H = int(cfg['hidden_size'])
    I = int(cfg['moe_intermediate_size'])
    K_TOP = 6
    NUM_GPU = 32
    gguf_path = os.environ['DSV4_GGUF_TEMPLATE'].format(layer_idx=0)

    gpu_mask = torch.zeros(E, dtype=torch.bool)
    gpu_mask[:NUM_GPU] = True

    os.environ['KT_EXTERNAL_NPU_REPORT_SUBSCRIBER'] = '1'
    wrapper = KTMoEWrapper(
        layer_idx=0,
        num_experts=E,
        num_experts_per_tok=K_TOP,
        hidden_size=H,
        moe_intermediate_size=I,
        gpu_experts_mask=gpu_mask,
        cpuinfer_threads=96,
        threadpool_count=4,
        numa_nodes=None,
        weight_path=gguf_path,
        chunked_prefill_size=8192,
        method='LLAMAFILE',
        max_deferred_experts_per_token=0,
        swiglu_limit=10.0,
    )
    wrapper.load_weights(torch.arange(E, dtype=torch.int64))
    wrapper.set_capture_batch_sizes([1, 4])

    main_stream = torch.npu.Stream(device=device)
    side_stream = torch.npu.Stream(device=device)
    for st in (main_stream, side_stream):
        try:
            torch_npu.npu._subscribe_report(st)
        except RuntimeError as e:
            if '107011' not in str(e):
                raise

    torch.manual_seed(20261128)
    x1_src = (torch.randn((1, H), dtype=torch.bfloat16) * 0.1).to(device)
    w1_src = torch.tensor([[0.25, 0.20, 0.18, 0.15, 0.12, 0.10]], dtype=torch.float32, device=device)
    miss_cases = {}
    for m in range(7):
        ids = [i for i in range(6 - m)] + [32 + i * 7 for i in range(m)]
        miss_cases[m] = torch.tensor([ids], dtype=torch.int64, device=device)

    x1 = x1_src.clone()
    ids1 = miss_cases[4].clone()
    w1 = w1_src.clone()

    @torch.no_grad()
    def py_cb(args):
        w, hs, sh = args
        w.run_pinned_forward_sync(hs, sh)

    NL = 43
    g = torch.npu.NPUGraph()
    ev_keep = []
    out_dev = None
    torch.npu.synchronize()
    with torch.npu.graph(g, stream=main_stream):
        for _ in range(NL):
            fe, je = torch.npu.Event(), torch.npu.Event()
            ev_keep.append((fe, je))
            fe.record(main_stream)
            side_stream.wait_event(fe)
            with torch.npu.stream(side_stream):
                wrapper.copy_inputs_to_cpu_buffers(x1, ids1, w1)
                if arm == 'opt':
                    ok = wrapper.launch_pinned_forward_direct_ascend(x1, int(side_stream.npu_stream))
                    assert ok, 'Direct Ascend C++ callback not activated!'
                else:
                    torch_npu.npu._launch_host_func(
                        side_stream, py_cb, (wrapper, x1, int(side_stream.npu_stream))
                    )
            je.record(side_stream)
            main_stream.wait_event(je)
            out_dev = wrapper.copy_forward_output_to_device(x1)

    outputs = {}
    timings_ms = {}
    for m in range(7):
        ids1.copy_(miss_cases[m])
        torch.npu.synchronize()
        for _ in range(3):
            g.replay()
            torch.npu.synchronize()
        out_cpu = out_dev.cpu().clone()
        outputs[f'm{m}'] = out_cpu.view(torch.uint16).tolist()
        t0 = time.perf_counter()
        for _ in range(15):
            g.replay()
            torch.npu.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0 / 15.0
        timings_ms[f'm{m}'] = round(dt, 3)

    x4 = (torch.randn((4, H), dtype=torch.bfloat16) * 0.1).to(device)
    ids4 = torch.tensor([
        [0, 1, 35, 70, 120, 200],
        [33, 44, 55, 66, 77, 88],
        [0, 1, 2, 3, 4, 5],
        [10, 20, 30, 99, 150, 250],
    ], dtype=torch.int64, device=device)
    w4 = w1_src.repeat(4, 1).clone()
    g4 = torch.npu.NPUGraph()
    ev4 = []
    torch.npu.synchronize()
    with torch.npu.graph(g4, stream=main_stream):
        fe, je = torch.npu.Event(), torch.npu.Event()
        ev4.append((fe, je))
        fe.record(main_stream)
        side_stream.wait_event(fe)
        with torch.npu.stream(side_stream):
            wrapper.copy_inputs_to_cpu_buffers(x4, ids4, w4)
            if arm == 'opt':
                assert wrapper.launch_pinned_forward_direct_ascend(x4, int(side_stream.npu_stream))
            else:
                torch_npu.npu._launch_host_func(side_stream, py_cb, (wrapper, x4, int(side_stream.npu_stream)))
        je.record(side_stream)
        main_stream.wait_event(je)
        out4 = wrapper.copy_forward_output_to_device(x4)
    g4.replay()
    torch.npu.synchronize()
    outputs['qlen4'] = out4.cpu().view(torch.uint16).tolist()

    # DDR4-cold m=4 43L sweep (56 disjoint sets spanning all 224 CPU experts)
    cold_ids = []
    for L in range(56):
        e0 = 32 + (L * 4) % 224
        cold_ids.append(torch.tensor(
            [[0, 1, e0, 32 + (e0 - 32 + 1) % 224, 32 + (e0 - 32 + 2) % 224, 32 + (e0 - 32 + 3) % 224]],
            dtype=torch.int64, device=device,
        ))
    sh = int(torch.npu.current_stream().npu_stream)
    for _ in range(2):
        for cid in cold_ids:
            wrapper.copy_inputs_to_cpu_buffers(x1, cid, w1)
            torch.npu.synchronize()
            wrapper.run_pinned_forward_sync(x1, sh)
    t0 = time.perf_counter()
    for _ in range(8):
        for cid in cold_ids:
            wrapper.copy_inputs_to_cpu_buffers(x1, cid, w1)
            torch.npu.synchronize()
            wrapper.run_pinned_forward_sync(x1, sh)
    cold_us = (time.perf_counter() - t0) * 1e6 / (8 * len(cold_ids))
    cold_43L_ms = round(cold_us * 43.0 / 1000.0, 3)

    Path(out_path).write_text(json.dumps(dict(
        arm=arm, ext_sha256=ext_sha, timings_ms=timings_ms,
        cold_m4_43L_ms=cold_43L_ms, outputs=outputs,
    )))
    os._exit(0)


def main():
    if len(sys.argv) == 3 and sys.argv[1] in ('base', 'opt'):
        run_arm(sys.argv[1], sys.argv[2])
        return

    base_out = Path('/experiment/gate-base.json')
    opt_out = Path('/experiment/gate-opt.json')
    subprocess.run([sys.executable, __file__, 'base', str(base_out)], check=True)
    subprocess.run([sys.executable, __file__, 'opt', str(opt_out)], check=True)

    b = json.loads(base_out.read_text())
    o = json.loads(opt_out.read_text())
    bit_exact = {k: (b['outputs'][k] == o['outputs'][k]) for k in sorted(b['outputs'].keys())}
    all_eq = all(bit_exact.values())
    weights = [0.0048, 0.0214, 0.0889, 0.1975, 0.2819, 0.2621, 0.1433]
    wb = round(sum(w * b['timings_ms'][f'm{m}'] for m, w in enumerate(weights)), 3)
    wo = round(sum(w * o['timings_ms'][f'm{m}'] for m, w in enumerate(weights)), 3)
    summary = dict(
        passed=all_eq,
        bit_exact_cases=bit_exact,
        base_ext_sha256=b['ext_sha256'],
        opt_ext_sha256=o['ext_sha256'],
        base_43L_ms=b['timings_ms'],
        opt_43L_ms=o['timings_ms'],
        weighted_4k_base_ms=wb,
        weighted_4k_opt_ms=wo,
        weighted_4k_saved_ms=round(wb - wo, 3),
        weighted_4k_speedup=round(wb / wo, 3),
        cold_m4_base_43L_ms=b['cold_m4_43L_ms'],
        cold_m4_opt_43L_ms=o['cold_m4_43L_ms'],
        cold_m4_saved_43L_ms=round(b['cold_m4_43L_ms'] - o['cold_m4_43L_ms'], 3),
    )
    Path('/experiment/decode-d1-hardware-gate.json').write_text(json.dumps(summary, indent=2) + '\n')
    base_out.unlink(missing_ok=True)
    opt_out.unlink(missing_ok=True)
    print(json.dumps(summary, indent=2), flush=True)
    if not all_eq:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
