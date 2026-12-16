# Cut #1 Report: Pure-AIV Ascend C `HcPre` Kernel (`hc_pre_aiv`) on Single-Card TP1 Decode

- **Date**: 2026-12-17
- **Target Hardware**: TaiShan 200, Ascend 910B4-1 (20 AIC + 40 AIV, single-card TP1 on NPU 2 `/dev/davinci2`)
- **Model / Stack**: DeepSeek-V4-Flash-W8A8, KTransformers (`K=32`, `kt-cpuinfer=96`, Shared Overlap=1, NEON Small-Batch=1, Fast Graph Meta=1) + SGLang `NPUGraph` (0 HCCL, 0 MTP)
- **Deliverables**:
  - Kernel source: [`hc_pre_aiv.cpp`](./hc_pre_aiv.cpp) (prebuilt on TaiShan at `/data/deploy/hcpre-aiv-gate-20261217/libhc_pre_aiv.so`)
  - Python bridge & SGLang patcher: [`kt_hcpre_aiv.py`](./kt_hcpre_aiv.py), [`prepare_hcpre_sglang.py`](./prepare_hcpre_sglang.py)
  - Standalone gate: [`gate_hc_pre_aiv.py`](./gate_hc_pre_aiv.py)
  - Live TP1 A/B harness & results: [`run_ab.py`](./run_ab.py), [`result-summary.json`](./result-summary.json)

---

## 1. Motivation & Root Cause (From TP1 Baseline Pie)

In the single-card TP1 `NPUGraph` baseline ([`REVIEW.md`](../2026-12-16-taishan-tp1-decode-pie/REVIEW.md)), CANN's custom `HcPre` (`torch.ops.custom.npu_hc_pre`) runs **86 times per decode step** (2 per layer × 43 layers) and consumes **`2.62–2.68 ms/step`** (`30.5–31.1 μs/call`):
- It executes on **`MIX_AIC`** with **`aic_mte2 = 0.08`**, `aiv_mte2 = 0.14`, and only **496 KB** of data (`x [M,4,4096]` BF16 = 32 KB, `hc_fn [24,16384]` BF16 = 768 KB, `hc_norm [16384]` BF16 = 32 KB).
- At Ascend 910B4-1's calibrated `1,386 GB/s` HBM2e Roofline, `~832 KB` of reads has a theoretical memory floor of **`~0.60 μs`** — CANN's `MIX_AIC` implementation spends ~50× longer due to Cube/Vector cross-core dispatch overhead and serial scalar Sinkhorn.

---

## 2. Kernel Design & Iteration (`hc_pre_aiv.cpp`)

All variants compile natively with `bisheng -x asc --cce-aicore-arch=dav-c220` using `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)` so the task stays strictly on the AIV pipeline with zero AIC involvement:

1. **V1 (Baseline AIV, 32 blocks, `K_LOCAL=512`)**:
   - Each of the 32 AIV blocks owns a `512`-element slice of the `16384`-dim `x` vector, computes its local `sum(x^2)` and `24` dot-products (`x · hc_fn[r]`) via 8-row double-buffered DMA, reduces across 32 blocks via `SyncAll<true>()`, and runs 20-iteration Sinkhorn + `y = sum_k pre[k] * x[k]`.
   - **Fix applied**: Ascend 910B hardware `Rsqrt` has ~12-bit precision (`3.4e-4` error on `post`/`comb`). Adding 2 Newton-Raphson iterations (`r = r * (1.5 - 0.5 * var * r * r)`) brought accuracy to **`5.96e-8`** — ~250× closer to FP32 reference than CANN's `npu_hc_pre` (`2.99e-5`).
2. **V2 (Vector `Div` Sinkhorn — Rejected)**:
   - Replacing scalar Sinkhorn with 400 Ascend C Vector `Div` instructions regressed `bs=1` latency from `10.05 μs` to `23.58 μs` (2.3× slower) because `dav-c220` vector `Div` executes slow multi-cycle microcode. Abandoned.
3. **V3 (Selected — Parallel-M Scalar Sinkhorn, 32 AIV blocks)**:
   - For `M > 1`, block `t = 0..M-1` runs token `t`'s 20-iter scalar Sinkhorn in parallel (`~2 μs`, `O(1)` across `M=1..8`), followed by a single `SyncAll<true>()` and parallel `y` projection across all 32 blocks.

---

## 3. Standalone NPU 2 Gate Results (`gate_hc_pre_aiv.py`)

### Accuracy (vs FP32 PyTorch Reference)
| Batch (`bs`) | `npu_hc_pre` (CANN) max err (`post`) | `hc_pre_aiv` V3 max err (`post / comb / y`) |
|---:|---:|---:|
| 1 | `2.99e-5` | **`1.19e-7 / 5.96e-8 / 4.77e-7`** |
| 2 | `2.99e-5` | **`< 5e-7`** |
| 4 | `2.99e-5` | **`0.00 / 0.00 / 0.00`** (exact BF16) |
| 8 | `2.99e-5` | **`0.00 / 0.00 / 0.00`** (exact BF16) |

### 86-Layer HBM-Cold `NPUGraph` Microbenchmark (NPU 2)
| Batch (`bs`) | CANN `npu_hc_pre` (86L) | `hc_pre_aiv` V3 (86L) | Speedup | Saved / Step |
|---:|---:|---:|---:|---:|
| **1** | `2.663 ms` (`30.96 μs/call`) | **`1.113 ms` (`12.94 μs/call`, pure `10.05 μs`)** | **2.39×** (pure 3.10×) | **`−1.549 ms`** |
| **2** | `2.735 ms` (`31.80 μs/call`) | **`1.338 ms` (`15.56 μs/call`)** | **2.04×** | **`−1.396 ms`** |
| **4** | `2.761 ms` (`32.10 μs/call`) | **`1.669 ms` (`19.41 μs/call`)** | **1.65×** | **`−1.092 ms`** |
| **8** | `2.702 ms` (`31.42 μs/call`) | **`2.321 ms` (`26.99 μs/call`)** | **1.16×** | **`−0.382 ms`** |

---

## 4. Live Single-Card TP1 End-to-End A/B (`tp1-hcpre-ab-20261217-v1`)

Both arms ran on NPU 2 under identical TP1 `NPUGraph` settings (`KT_HCPRE_AIV=0` vs `KT_HCPRE_AIV=1`), with full `PipeUtilization` profiling and 400-token greedy decode on 3 frozen prompts (`b1_1k_r0`, `b1_1k_r1`, `b1_4k`).

| Metric | Base (`KT_HCPRE_AIV=0`) | Cut #1 (`KT_HCPRE_AIV=1`) | Delta |
|---|---:|---:|---:|
| **`HcPre` kernel time (86 calls/step)** | `2.623 ms` (`30.50 μs/call`, `MIX_AIC`) | **`1.843 ms` (`21.44 μs/call`, `MIX_AIV`)** | **`−0.780 ms` (−29.7%)** |
| **`clean_dev_ms` (median, `b1_1k`)** | `35.187 ms` | **`34.611 ms`** | **`−0.576 ms`** |
| **`4K → 400` TPOT / Decode TPS** | `39.260 ms` (`25.47 tok/s`) | **`38.692 ms` (`25.85 tok/s`)** | **`−0.568 ms` (+1.49%)** |
| **`1K → 400` r1 TPOT / steady TPOT** | `38.182 ms` / `38.267 ms` | **`38.093 ms` / `38.008 ms`** | `−0.089 ms` / `−0.259 ms` |
| **Greedy `first32_match`** | baseline | **`32/32` on all 3 prompts** (`1k_r0`, `1k_r1`, `4k`) | PASS |

### Live vs. Standalone Latency Diagnosis (`21.44 μs` vs `10.05 μs`)
Inspecting `prof_csv/b1_1k_opt/kernel_details.csv` for `hc_pre_aiv_kernel` explains the `~11 μs` gap between standalone microbenchmark and live 43-layer model execution:
- `aiv_vec_ratio = 0.110` (`2.35 μs`), `aiv_scalar_ratio = 0.227` (`4.84 μs`), `aiv_mte2_ratio = 0.177` (`3.77 μs`), `aiv_mte3_ratio = 0.014` (`0.30 μs`) → active pipes sum to **`11.26 μs` (52.8%)**, matching the standalone measurement!
- The remaining `~10 μs` comes from:
  1. **`aiv_icache_miss_rate = 0.065` (6.5%)** — in the 43-layer model, ~15 different large kernels flush AIV I-cache between `HcPre` calls, whereas the standalone loop kept I-cache hot.
  2. **Cold-HBM strided access + `SyncAll` barrier skew** — 32 blocks each read 24 strided 2 KB slices (`srcStride=1984`, 24 separate DRAM pages), amplifying cold-HBM tail latency at `SyncAll<true>()`.

**Verdict**: Cut #1 (`hc_pre_aiv` V3) is **verified on real hardware** — `32/32` greedy token match across all 3 long prompts, **`−0.780 ms/step`** kernel reduction, **`−0.576 ms`** `clean_dev_ms`, and **`−0.568 ms`** `4K` TPOT. Keeping V3 in the stacked configuration and proceeding immediately to higher-ROI Cut #2 (`RoPE Dedup + Fused QNorm/PartialRoPE AIV`) and Cut #3 (`W8A8 FRACTAL_NZ QuantGEMV`).
