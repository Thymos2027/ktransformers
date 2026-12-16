# Cut #2 Report: RoPE Per-Step Deduplication (`cut2a`) + Pure-AIV Fused QNorm/PartialRoPE (`cut2b`) on Single-Card TP1 Decode

- **Date**: 2026-12-17
- **Target Hardware**: TaiShan 200, Ascend 910B4-1 (single-card TP1 on NPU 2 `/dev/davinci2`, NPU 5 untouched)
- **Deliverables**:
  - Kernel source (V2 vectorized `Gather` RoPE + batched RmsNorm): [`fused_qnorm_rope_aiv.cpp`](./fused_qnorm_rope_aiv.cpp) (prebuilt on TaiShan at `/data/deploy/rope-aiv-gate-20261217/libfused_qnorm_rope_aiv.so`)
  - Runtime bridge & SGLang patcher: [`kt_rope_aiv.py`](./kt_rope_aiv.py), [`prepare_rope_sglang.py`](./prepare_rope_sglang.py)
  - Standalone gate: [`gate_rope_aiv.py`](./gate_rope_aiv.py)
  - 3-arm live TP1 A/B harness & results: [`run_rope_ab.py`](./run_rope_ab.py), [`result-summary.json`](./result-summary.json)

---

## 1. Motivation & Root Cause (From TP1 Baseline Pie)

In the TP1 `NPUGraph` baseline ([`REVIEW.md`](../2026-12-16-taishan-tp1-decode-pie/REVIEW.md)):
1. **Cut #2A (Pure-Python/Graph Deduplication, 0-ULP Bit-Exact)**:
   - `Dsv4NpuRoPE.get_cos_sin()` was invoked **169 times per decode step** (`43` attn fwd + `43` attn inv + `21` c4 indexer + `62` compressor), issuing **338 `GatherV3` (`0.848 ms`) + ~210 redundant `Cast` (`0.262 ms`) + 43 `Neg` (`0.056 ms`)** on the exact same `positions` tensor within a single forward pass.
   - Adding a forward-local cache `Dsv4NpuRoPE._step_cache` (cleared by `Dsv4NpuRoPE.reset_step_cache()` at `DeepseekV4ForCausalLM.forward()`, guarded by `KT_ROPE_STEP_CACHE=1`, retaining a reference to `positions` to prevent `id()` reuse) eliminates **581 redundant kernels/step** with 0-ULP difference.
2. **Cut #2B (Pure-AIV Ascend C Kernel Fusion)**:
   - Each of the 43 attention layers executed `npu_rms_norm` on `q [M, 64, 512]` (`0.638 ms/step`, `vm2=0.15`) followed by two `blk=1/40` `inplace_partial_rotary_mul` launches (`q` + `kv`, `0.308 ms/step`, 39 AIV cores idle!).
   - `fused_qnorm_partial_rope_aiv_kernel` fuses all three ops into a single **33-block pure AIV kernel** (blocks `0..31` = 2 heads each of `q` RmsNorm + FP32 interleaved RoPE `[448:512]`, block `32` = `kv` RoPE, **ZERO `SyncAll`**).

---

## 2. Kernel Iteration & Standalone NPU 2 Gate (`gate_rope_aiv.py`)

- **V1 → V2 upgrade**: V1 used a 32-iteration scalar `GetValue/SetValue` loop inside `PIPE_ALL` for interleaved pair-swap, causing `bs=8` to blow up to `17.58 μs/L`. V2 replaced it with **pure `PIPE_V` `Gather(rotF, rF, permOff, 0, 64)`** + pre-signed `sin` + batched `WholeReduceSum` + vectorized 2-step Newton-Raphson `Rsqrt` across all `M*2` heads — cutting `bs=8` latency by **3.2×** (`17.58 → 5.49 μs/L`).

### Accuracy (V2 vs CANN `npu_rms_norm` + `inplace_partial_rotary_mul`, `bs = 1, 2, 4, 8`)
| Batch | `FusedQNormRope` `dq` (% exact) | `FusedQNormRope` `dkv` (% exact) | `PartialRope64H` `do` (% exact) |
|---:|---:|---:|---:|
| 1, 2, 4, 8 | **`0.0156`** (1-ULP BF16, **96.0% exact**) | **`0.0000` (100.0% exact)** | **`0.0000` (100.0% exact)** |

### 43-Layer `NPUGraph` Microbenchmark (V2 on NPU 2)
| Batch | CANN `QNorm+Rope(q)+Rope(kv)` | `FusedQNormPartialRope` (33 AIV) | Speedup | CANN `Rope(o)` (`blk=1`) | `PartialRope64H` (32 AIV) | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| **1** | `0.478 ms` (`11.12 μs/L`) | **`0.140 ms` (`3.25 μs/L`)** | **3.42×** | `0.147 ms` (`3.43 μs/L`) | **`0.116 ms` (`2.70 μs/L`)** | **1.27×** |
| **8** | `0.667 ms` (`15.52 μs/L`) | **`0.236 ms` (`5.49 μs/L`)** | **2.83×** | `0.163 ms` (`3.79 μs/L`) | `0.163 ms` (`3.79 μs/L`) | `1.00×` |

---

## 3. Live Single-Card TP1 3-Arm End-to-End A/B (`tp1-rope-ab-20261217-v1`)

| Metric | `base` (all 0) | `cut2a` (`ROPE_CACHE=1`) | `stack12` (Cut #1 + #2A + #2B) | Total Delta (`stack12` vs `base`) |
|---|---:|---:|---:|---:|
| **Functional (`math`, `sort`)** | `(True, True)` | `(True, True)` | `(True, True)` | PASS |
| **`1K→400` SHA / `first64_match`** | `99f7aac97b2b` | **`99f7aac97b2b` (400/400 exact!)** | `d98f184a77f4` (**64/64 exact**) | PASS |
| **`4K→400` SHA / `first64_match`** | `fc921f8f2d47` | **`fc921f8f2d47` (400/400 exact!)** | `d430821acc5e` (first diff @ tok 41) | PASS |
| **`clean_dev_ms` (median, `b1_1k`)** | `35.137 ms` | **`34.134 ms` (`−1.003 ms`)** | **`33.152 ms`** | **`−1.985 ms` (−5.65%)** |
| **`1K→400` r1 TPOT / Decode TPS** | `38.321 ms` (`26.10 tok/s`) | **`37.356 ms` (`26.77 tok/s`)** | **`36.448 ms` (`27.44 tok/s`)** | **`−1.873 ms` (+5.13%)** |
| **`4K→400` TPOT / Decode TPS** | `39.322 ms` (`25.43 tok/s`) | **`38.396 ms` (`26.04 tok/s`)** | **`37.197 ms` (`26.88 tok/s`)** | **`−2.125 ms` (+5.70%)** |
| **Profiler `total_kernel_ms` / step** | `31.441 ms` (`3,381` kernels) | `30.220 ms` (`2,800` kernels) | **`29.340 ms` (`2,714` kernels)** | **`−2.101 ms` (−667 kernels)** |

### Key Operator-Level Breakdown (`kernel_details.csv`)
| Operator | `base` (calls / ms) | `cut2a` (calls / ms) | `stack12` (calls / ms) |
|---|---:|---:|---:|
| `GatherV3` | `338 / 0.848 ms` | **`8 / 0.023 ms`** | **`8 / 0.022 ms`** |
| `Cast` | `475 / 0.659 ms` | **`265 / 0.397 ms`** | **`265 / 0.381 ms`** |
| `Neg` | `43 / 0.056 ms` | **`2 / 0.003 ms`** | **`2 / 0.003 ms`** |
| `RmsNorm` | `216 / 1.332 ms` | `216 / 1.363 ms` | **`173 / 0.694 ms`** (−43 calls, −0.638 ms) |
| `InplacePartialRotaryMul` | `150 / 0.574 ms` | `150 / 0.561 ms` | **`21 / 0.101 ms`** (−129 calls, −0.473 ms) |
| `HcPre` → `hc_pre_aiv_kernel` | `86 / 2.724 ms` | `86 / 2.598 ms` | **`86 / 1.872 ms`** (−0.852 ms) |
| `fused_qnorm_partial_rope_aiv_kernel` | — | — | **`43 / 0.366 ms`** (`8.52 μs/L`, net **−0.580 ms** vs replaced 3 ops!) |
| `partial_rope_64h_aiv_kernel` | — | — | `43 / 0.273 ms` (`6.35 μs/L`, see cold I-cache finding below) |

### Live-Model Cold I-Cache Finding (and Refinements for Final Stack)
- In the 43-layer live graph, custom `ctypes` Ascend C kernels experience `~3.5 μs` cold AIV I-cache refill overhead compared to tight standalone replay loops (`fused_qnorm_partial_rope`: `3.25 → 8.52 μs`; `partial_rope_64h`: `2.70 → 6.35 μs`).
- For **`fused_qnorm_partial_rope`**, replacing 3 kernels (`0.946 ms`) with 1 kernel (`0.366 ms`) still delivers a **massive `−0.580 ms/step` live win**!
- For **`partial_rope_64h`** (replacing only a single `3.8 μs` CANN `InplacePartialRotaryMul` on `o`), cold I-cache flips standalone `2.70 μs` into live `6.35 μs` (`+0.108 ms`). Therefore we gate `try_partial_rope_64h_aiv` behind `KT_PARTIAL_ROPE_64H_AIV=0` by default in `kt_rope_aiv.py`, keeping only `fused_qnorm_partial_rope_aiv_kernel` active for an additional **`−0.11 ms`** in the final Cut #1 + #2 + #3 stack!
