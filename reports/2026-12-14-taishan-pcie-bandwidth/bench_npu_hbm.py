"""NPU AI Core (AIV Vector + AIC Cube) HBM Compute Bandwidth Microbenchmark (STREAM-style).

Measures true AI Core compute HBM bandwidth (distinct from SDMA D2D memcpy) on both NPU 2 (dev 0)
and NPU 5 (dev 1) using torch.npu.Event(enable_timing=True) over multi-slot L2-cold rotations
(working set >= 1.0-2.0 GiB >> ~192 MiB on-chip L2 cache):
  1. AIV (Vector Core) Pure Read: torch.sum (FP32 / BF16), 64 MiB -> 1 GiB (L2-cold)
  2. AIV (Vector Core) STREAM Copy / Scale / Triad:
     - Copy  (mul(a, 1.0, out=b)):   2 * N bytes (1R + 1W)
     - Scale (mul(a, 2.5, out=b)):   2 * N bytes (1R + 1W)
     - Triad (add(a, b, alpha=2.5, out=c)): 3 * N bytes (2R + 1W)
  3. AIC (Cube Core) BF16 GEMV (x @ W.T, M=1, K=4096):
     - Sizes: 4 MiB, 16 MiB, 64 MiB, 128 MiB, 256 MiB, 505 MiB (exact TP2 LM Head), 1024 MiB
     - Both L2-cold (multi-slot) and L2-hot (single-slot for <= 256 MiB)
  4. AIC (Cube Core) W8A8 FRACTAL_NZ QuantBatchMatmul GEMV (M=1, K=4096):
     - Exact SGLang Ascend Decode kernel (torch.ops.npu.npu_quant_matmul)
     - Sizes: 4 MiB (TP2 w2), 8 MiB (TP2 w13), 32 MiB, 128 MiB, 512 MiB (L2-cold + L2-hot)
"""
import datetime as dt
import json
import math
import multiprocessing as mp
from pathlib import Path
import statistics
import sys


def _bw_stats(total_bytes_per_op: int, per_op_ms_list: list) -> dict:
    med_ms = statistics.median(per_op_ms_list)
    min_ms = min(per_op_ms_list)
    mean_ms = statistics.mean(per_op_ms_list)
    return dict(
        bytes_per_op=total_bytes_per_op,
        mib_per_op=round(total_bytes_per_op / (1024**2), 3),
        mb_per_op=round(total_bytes_per_op / 1e6, 3),
        trials=len(per_op_ms_list),
        median_us=round(med_ms * 1000.0, 3),
        min_us=round(min_ms * 1000.0, 3),
        median_gb_s=round((total_bytes_per_op / 1e9) / (med_ms * 1e-3), 2),
        peak_gb_s=round((total_bytes_per_op / 1e9) / (min_ms * 1e-3), 2),
        mean_gb_s=round((total_bytes_per_op / 1e9) / (mean_ms * 1e-3), 2),
        median_gib_s=round((total_bytes_per_op / (1024**3)) / (med_ms * 1e-3), 2),
        peak_gib_s=round((total_bytes_per_op / (1024**3)) / (min_ms * 1e-3), 2),
    )


def _time_burst(torch, fn, reps: int, warmup_bursts: int = 3, trials: int = 15) -> list:
    for _ in range(warmup_bursts):
        for i in range(reps):
            fn(i)
        torch.npu.synchronize()

    per_op_ms = []
    for _ in range(trials):
        ev0 = torch.npu.Event(enable_timing=True)
        ev1 = torch.npu.Event(enable_timing=True)
        ev0.record()
        for i in range(reps):
            fn(i)
        ev1.record()
        torch.npu.synchronize()
        per_op_ms.append(ev0.elapsed_time(ev1) / reps)
    return per_op_ms


def run_dev_suite(dev_id: int, out_q: mp.Queue):
    import torch
    import torch_npu  # noqa: F401

    torch.npu.config.allow_internal_format = True
    dev = torch.device(f'npu:{dev_id}')
    torch.npu.set_device(dev_id)

    res = dict(dev_id=dev_id, aiv_pure_read={}, aiv_stream={}, aic_bf16_gemv={}, aic_w8a8_gemv={})

    # 1. AIV (Vector Core) Pure Read: torch.sum (FP32 & BF16), L2-cold multi-slot rotation (>= 1.5 GiB)
    for dtype_name, dtype, esz in (('fp32', torch.float32, 4), ('bf16', torch.bfloat16, 2)):
        for mib in (64, 256, 512, 1024):
            nb = mib * 1024 * 1024
            slots = max(2, math.ceil((1536 * 1024 * 1024) / nb))
            bufs = [torch.ones((nb // esz,), dtype=dtype, device=dev) for _ in range(slots)]
            reps = max(slots, 16 if mib <= 256 else 8)
            ms = _time_burst(torch, lambda i, b=bufs, s=slots: torch.sum(b[i % s]), reps=reps)
            st = _bw_stats(nb, ms)
            st['slots'] = slots
            res['aiv_pure_read'][f'{dtype_name}_{mib}MiB'] = st
            print(f'[DEV {dev_id} AIV READ]  {dtype_name:4s} {mib:4d}MiB (x{slots:2d}) | med={st["median_gb_s"]:7.1f} peak={st["peak_gb_s"]:7.1f} GB/s ({st["median_us"]:7.1f} us)', flush=True)
            del bufs
            torch.npu.empty_cache()

    # 2. AIV (Vector Core) STREAM Copy (2N), Scale (2N), Triad (3N) — FP32 & BF16, 256 MiB & 512 MiB per array
    for dtype_name, dtype, esz in (('fp32', torch.float32, 4), ('bf16', torch.bfloat16, 2)):
        for mib in (256, 512):
            nb = mib * 1024 * 1024
            n = nb // esz
            # Triad uses 3 arrays = 768 MiB or 1.5 GiB; rotate 2 sets for 256 MiB so working set >= 1.5 GiB
            sets = 2 if mib == 256 else 1
            A = [torch.ones((n,), dtype=dtype, device=dev) for _ in range(sets)]
            B = [torch.ones((n,), dtype=dtype, device=dev) * 2.0 for _ in range(sets)]
            C = [torch.empty((n,), dtype=dtype, device=dev) for _ in range(sets)]
            reps = 10

            ms_copy = _time_burst(torch, lambda i: torch.mul(A[i % sets], 1.0, out=C[i % sets]), reps=reps)
            ms_scale = _time_burst(torch, lambda i: torch.mul(A[i % sets], 2.5, out=C[i % sets]), reps=reps)
            ms_triad = _time_burst(torch, lambda i: torch.add(A[i % sets], B[i % sets], alpha=2.5, out=C[i % sets]), reps=reps)

            st_copy = _bw_stats(2 * nb, ms_copy)
            st_scale = _bw_stats(2 * nb, ms_scale)
            st_triad = _bw_stats(3 * nb, ms_triad)
            res['aiv_stream'][f'{dtype_name}_{mib}MiB'] = dict(copy=st_copy, scale=st_scale, triad=st_triad)
            print(
                f'[DEV {dev_id} AIV STREAM] {dtype_name:4s} {mib:3d}MiB/arr | '
                f'Copy={st_copy["median_gb_s"]:7.1f} Scale={st_scale["median_gb_s"]:7.1f} '
                f'Triad={st_triad["median_gb_s"]:7.1f} (pk {st_triad["peak_gb_s"]:7.1f}) GB/s',
                flush=True,
            )
            del A, B, C
            torch.npu.empty_cache()

    # 3. AIC (Cube Core) BF16 GEMV: x[1, 4096] @ W[N, 4096].T
    K = 4096
    x_bf16 = torch.randn((1, K), dtype=torch.bfloat16, device=dev)
    bf16_cases = [
        ('4MiB_N512', 512),
        ('16MiB_N2048', 2048),
        ('64MiB_N8192', 8192),
        ('128MiB_N16384', 16384),
        ('256MiB_N32768', 32768),
        ('505MiB_TP2_LMHead', 64640),
        ('1024MiB_N131072', 131072),
    ]
    for cname, N in bf16_cases:
        w_bytes = N * K * 2
        slots = min(256, max(2, math.ceil((1536 * 1024 * 1024) / w_bytes)))
        Ws = [torch.randn((N, K), dtype=torch.bfloat16, device=dev) for _ in range(slots)]
        reps_cold = max(slots if slots <= 64 else 64, 10)
        ms_cold = _time_burst(torch, lambda i, w=Ws, s=slots: torch.nn.functional.linear(x_bf16, w[i % s]), reps=reps_cold)
        st_cold = _bw_stats(w_bytes, ms_cold)
        st_cold['slots'] = slots
        entry = dict(l2_cold=st_cold)

        if w_bytes <= 256 * 1024 * 1024:
            reps_hot = 40 if w_bytes <= 16 * 1024 * 1024 else 20
            ms_hot = _time_burst(torch, lambda i, w0=Ws[0]: torch.nn.functional.linear(x_bf16, w0), reps=reps_hot)
            entry['l2_hot'] = _bw_stats(w_bytes, ms_hot)

        res['aic_bf16_gemv'][cname] = entry
        hot_str = f' | L2-hot={entry["l2_hot"]["median_gb_s"]:7.1f}' if 'l2_hot' in entry else ''
        print(
            f'[DEV {dev_id} AIC BF16]  {cname:18s} (x{slots:3d}) | L2-cold={st_cold["median_gb_s"]:7.1f} '
            f'(pk {st_cold["peak_gb_s"]:7.1f}, {st_cold["median_us"]:6.1f} us){hot_str} GB/s',
            flush=True,
        )
        del Ws
        torch.npu.empty_cache()

    # 4. AIC (Cube Core) W8A8 FRACTAL_NZ QuantBatchMatmul GEMV (exact SGLang Decode path)
    # Note: aclnnQuantMatmulWeightNz requires last dim <= 65535, so vary (K, N) for 512 MiB.
    w8_cases = [
        ('4MiB_TP2_w2', 4096, 1024),
        ('8MiB_TP2_w13', 4096, 2048),
        ('32MiB_N8192', 4096, 8192),
        ('128MiB_N32768', 4096, 32768),
        ('253MiB_N64640', 4096, 64640),
        ('512MiB_K16K_N32K', 16384, 32768),
    ]
    for cname, K_w8, N in w8_cases:
        x_w8_bf16 = torch.randn((1, K_w8), dtype=torch.bfloat16, device=dev)
        x_q, dyn_s = torch.ops.npu.npu_dynamic_quant(x_w8_bf16)
        pertoken_s = dyn_s.flatten()
        w_bytes = N * K_w8 * 1 + N * 4  # INT8 weight + FP32 scale
        slots = min(256, max(2, math.ceil((1536 * 1024 * 1024) / w_bytes)))
        Ws = [
            torch_npu.npu_format_cast(torch.randint(-64, 64, (K_w8, N), dtype=torch.int8, device=dev), 29)
            for _ in range(slots)
        ]
        sc = torch.full((N,), 0.01, dtype=torch.float32, device=dev)
        reps_cold = max(slots if slots <= 64 else 64, 10)
        ms_cold = _time_burst(
            torch,
            lambda i, w=Ws, s=slots: torch.ops.npu.npu_quant_matmul(
                x_q, w[i % s], sc, pertoken_scale=pertoken_s, output_dtype=torch.bfloat16,
            ),
            reps=reps_cold,
        )
        st_cold = _bw_stats(w_bytes, ms_cold)
        st_cold['slots'] = slots
        entry = dict(l2_cold=st_cold)

        if w_bytes <= 128 * 1024 * 1024:
            reps_hot = 40 if w_bytes <= 16 * 1024 * 1024 else 20
            ms_hot = _time_burst(
                torch,
                lambda i, w0=Ws[0]: torch.ops.npu.npu_quant_matmul(
                    x_q, w0, sc, pertoken_scale=pertoken_s, output_dtype=torch.bfloat16,
                ),
                reps=reps_hot,
            )
            entry['l2_hot'] = _bw_stats(w_bytes, ms_hot)

        res['aic_w8a8_gemv'][cname] = entry
        hot_str = f' | L2-hot={entry["l2_hot"]["median_gb_s"]:7.1f}' if 'l2_hot' in entry else ''
        print(
            f'[DEV {dev_id} AIC W8A8]  {cname:18s} (x{slots:3d}) | L2-cold={st_cold["median_gb_s"]:7.1f} '
            f'(pk {st_cold["peak_gb_s"]:7.1f}, {st_cold["median_us"]:6.1f} us){hot_str} GB/s',
            flush=True,
        )
        del Ws, sc
        torch.npu.empty_cache()

    out_q.put(res)


def main():
    out_path = Path(sys.argv[1])
    mp.set_start_method('spawn', force=True)
    summary = dict(
        measured_at=dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(),
        cards={},
    )
    for dev_id, label in ((0, 'npu2_dev0'), (1, 'npu5_dev1')):
        q = mp.Queue()
        p = mp.Process(target=run_dev_suite, args=(dev_id, q))
        p.start()
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f'NPU HBM bench dev {dev_id} failed with {p.exitcode}')
        summary['cards'][label] = q.get()

    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[NPU HBM BENCH DONE] wrote {out_path}', flush=True)


if __name__ == '__main__':
    main()
