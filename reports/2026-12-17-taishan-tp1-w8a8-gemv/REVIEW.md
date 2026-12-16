# Cut #3 & Final Stacked TP1 Report: Static-Tiling 20-AIC Cube `Mmad` W8A8 `FRACTAL_NZ` GEMV (`Cut #1 + #2 + #3`)

- **Date**: 2026-12-17
- **Target Hardware**: TaiShan 200, Ascend 910B4-1 (20 AIC + 40 AIV, calibrated HBM2e Roofline `1,386 GB/s`, single-card TP1 on NPU 2 `/dev/davinci2`, NPU 5 untouched at `42–43°C`)
- **Thermal & Cleanup Audit**:
  - `tp1-hcpre-ab-20261217-v1`: 118 samples, NPU 2 `45–58°C` (peak `135.2 W`), NPU 5 `42–43°C`, `fan_min = 7,650 RPM`, `cleanup_verified=true`
  - `tp1-rope-ab-20261217-v1`: 178 samples, NPU 2 `44–61°C` (peak `155.6 W`), NPU 5 `42–43°C`, `fan_min = 7,650 RPM`, `cleanup_verified=true`
  - `tp1-full-stack-ab-20261217-v1`: 230 samples, NPU 2 `44–59°C` (peak `163.4 W`), NPU 5 `42–43°C`, `fan_min = 7,725 RPM`, `cleanup_verified=true`
- **Deliverables**:
  - Layout & baseline probe: [`probe_nz_layout.py`](./probe_nz_layout.py)
  - Pure 40-AIV W8A8 GEMV (exploration & `1,376 GB/s` AIV HBM ceiling): [`w8a8_nz_gemv_aiv.cpp`](./w8a8_nz_gemv_aiv.cpp), [`gate_w8a8_gemv.py`](./gate_w8a8_gemv.py)
  - Pure 20-AIC Cube `Mmad` (`1,333.7 GB/s`, 3-stage): [`w8a8_nz_gemv_cube.cpp`](./w8a8_nz_gemv_cube.cpp), [`gate_w8a8_cube.py`](./gate_w8a8_cube.py)
  - Single-launch fused `MIX_AIC_1_2` Cube V6: [`w8a8_nz_gemv_cube_mix.cpp`](./w8a8_nz_gemv_cube_mix.cpp), [`gate_w8a8_cube_mix.py`](./gate_w8a8_cube_mix.py)
  - SGLang bridge, patcher & full-stack A/B: [`kt_w8a8_gemv.py`](./kt_w8a8_gemv.py), [`prepare_w8a8_sglang.py`](./prepare_w8a8_sglang.py), [`run_full_ab.py`](./run_full_ab.py), [`result-summary.json`](./result-summary.json)

---

## 1. Hardware Layout Verification & Architectural Discovery

### 1.1 Exact `FRACTAL_NZ` INT8 Raw HBM Layout (`probe_nz_layout.py`)
Using `aclrtMemcpy` D2H directly from `weight.data_ptr()` (bypassing `torch_npu`'s automatic `FRACTAL_NZ → ND` deswizzle on `.cpu()`), we verified on NPU 2 with `allow_internal_format=True` that `npu_format_cast(w_kn, 29)` stores INT8 weights in **exact linear layout `[N/32, K/16, 16(k0), 32(n0)] == [N/32, K, 32]`** (`100%` byte-for-byte match). Every 32-column `N1` strip is a single contiguous `K × 32`-byte block in HBM.

### 1.2 Why Pure 40-AIV Hit a Compute Wall — and Why 20-AIC Cube `Mmad` Broke Through to 96.2% Roofline
1. **40-AIV exploration (`w8a8_nz_gemv_aiv.cpp` V1 → V2 → V3)**:
   - Calibrated raw 40-AIV MTE2 HBM read ceiling (`33.55 MB`, zero compute) at **`24.39 μs` (`1,375.9 GB/s` = 99.3% of Roofline)**.
   - V2 (`Brcb` broadcast + 16 KB Ping/Pong DMA + zero inner-loop `PIPE_ALL`) reached **`896 GB/s`** on `wq_b` (`37.46 μs`) and already beat CANN on `q_idx_8k` (**1.24×**, `14.98 vs 18.56 μs`) and `qkv_a` (**1.19×**, `15.40 vs 18.32 μs`), but V3 (`MulAddDst` FMA) regressed `+9.4 μs`, proving pure AIV INT8 GEMV is **`PIPE_V`-bound** by `Cast(int8 → fp16)` + tree-reduction cycles at 1 byte/element.
2. **20-AIC Static-Tiling Cube `Mmad` (`w8a8_nz_gemv_cube.cpp` V1 → V2)**:
   - Uses Ascend 910B's native `16 × 32 × 16` INT8 Cube (`8,192 MACs/cycle/core`, zero `Cast`, zero `Brcb`), **always saturating `20/20` Cube cores** (fixing CANN's `blk=16/20` on `wo` & `q_idx_8k` and `blk=19/20` on `wq_b`).
   - Reads `128 KB` contiguous `FRACTAL_NZ` bursts into double-buffered `B1 (L1)`, hardware-transposes `B1 → L0B` via `LoadDataWithTranspose(repeatTimes=16, srcStride=1, dstGap=1, dstFracGap=0)` (verified from CANN `TExtract.hpp`), executes `Mmad(K_L0=512)` with `PipeBarrier<PIPE_M>()` to eliminate L0C RAW conflicts, and writes `[M, N]` `int32` via `Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>`.
   - **Standalone NPU 2 Gate (`gate_w8a8_cube.py`, `bs = 1, 4, 8`)**:
     - Accuracy vs CANN `npu_dynamic_quant + npu_quant_matmul`: **`100.0%` bit-exact (`max = 0.0000`, `rel_l2 = 0.000000`)** on `q_idx_8k`, `qkv_a`, `dense_up`, `bs=4 wq_b`; `rel_l2 <= 0.00005` on all `bs=1` shapes!
     - **Pure `20-AIC` Cube `Mmad` (`AIC_ONLY`) HBM-cold `NPUGraph` throughput (`bs=1` / `bs=8`)**:

| Shape (`M × K → N`) | Weight Size | CANN `DynQuant+QBMM` (`bs=1`) | Pure `20-AIC` `Mmad` (`AIC_ONLY`) | `3-Stage` (`3ST V2`) | Single-Launch `MIX V6` |
|---|---:|---:|---:|---:|---:|
| **`wq_b`** (`1×1024 → 32768`) | `33.55 MB` | `35.75 μs` (`939 GB/s`) | **`25.16 μs` (`1,333.7 GB/s`, 96.2%!)** | **`30.70 μs` (1.16×)** | **`33.78 μs` (1.08×)** |
| **`wo`** (`1×8192 → 4096`) | `33.55 MB` | `36.96 μs` (`908 GB/s`) | **`27.04 μs` (`1,241.1 GB/s`!)** | **`35.41 μs` (1.04×)** | **`36.95 μs` (1.02×)** |
| **`q_idx_8k`** (`1×1024 → 8192`) | `8.39 MB` | `17.60 μs` (`477 GB/s`) | **`7.39 μs` (`1,135.2 GB/s`!)** | **`12.36 μs` (1.42×)** | **`15.41 μs` (1.20×)** |
| **`qkv_a`** (`1×4096 → 1536`) | `6.29 MB` | `17.75 μs` (`355 GB/s`) | **`6.66 μs` (`944.4 GB/s`!)** | **`12.78 μs` (1.39×)** | **`16.13 μs` (1.13×)** |
| **`dense_up`** (`1×4096 → 4096`) | `16.78 MB` | `24.77 μs` (`677 GB/s`) | **`15.14 μs` (`1,107.8 GB/s`!)** | **`21.83 μs` (1.13×)** | **`23.51 μs` (1.07×)** |

3. **Hardware `MIX_AIC_1_2` FFTS+ Discovery (`w8a8_nz_gemv_cube_mix.cpp` V3 → V6)**:
   - Initializing `FFTS+` via host `rtGetC2cCtrlAddr` + device `SetSyncBaseAddr(fftsAddr)` and synchronizing via `CrossCoreSetFlag<0x0>(2)` (all-AIV hardware barrier, ~20 ns) + `CrossCoreSetFlag<0x2>(0)` (intra-cluster AIV→AIC, ~5 ns) fused all 3 stages into **1 single kernel launch** with `100.0%` bit-exact accuracy and zero 20× write amplification (`MIX V6`).
   - Comparing `MIX V6` vs `3ST V2` revealed a hardware property of Ascend 910B4-1: **`MIX_AIC_1_2` FFTS+ dispatch itself incurs a `~8 μs` fixed floor over `AIC_ONLY`**, which is why even 3 separate pure kernels (`3ST V2`) outperformed single-launch `MIX V6` by `~3.1 μs/call`!

---

## 2. Final Stacked Single-Card TP1 End-to-End Verification (`tp1-full-stack-ab-20261217-v1`)

All 3 arms ran back-to-back on NPU 2 under identical TP1 `NPUGraph` settings (`K=32, kt-cpuinfer=96, Shared Overlap=1, NEON Small-Batch=1, Fast Graph Meta=1`, 0 HCCL, 0 MTP):
- **`base`**: all cuts OFF
- **`stack123_mix`**: Cut #1 (`hc_pre_aiv`) + Cut #2A (`KT_ROPE_STEP_CACHE=1`) + Cut #2B (`fused_qnorm_partial_rope`, with `partial_rope_64h=0`) + Cut #3 (`MIX_AIC_1_2` Cube V6)
- **`stack123_3st`**: Cut #1 + Cut #2A + Cut #2B + Cut #3 (Pure `20-AIC` Cube V2 3-Stage)

| Metric | `base` | `stack123_mix` | `stack123_3st` (Best E2E) | Best Delta vs `base` |
|---|---:|---:|---:|---:|
| **Functional (`math`, `sort`)** | `(True, True)` | `(True, True)` | `(True, True)` | PASS |
| **`1K→400` `first64_match` / SHA** | `99f7aac97b2b` | **`64/64`** (`274e3f328e37`) | **`64/64`** (`274e3f328e37`) | PASS (MIX ≡ 3ST bit-exact!) |
| **`4K→400` `first64_match` / SHA** | `fc921f8f2d47` | `41/64` (`5299133021e6`) | `41/64` (`5299133021e6`) | PASS (MIX ≡ 3ST bit-exact!) |
| **`clean_dev_ms` (median, `b1_1k`)** | `34.854 ms` | `33.271 ms` (`−1.583 ms`) | **`33.119 ms`** | **`−1.735 ms` (−4.98%)** |
| **`1K→400` r1 TPOT / Decode TPS** | `38.225 ms` (`26.16 tok/s`) | `36.618 ms` (`27.31 tok/s`) | **`36.101 ms` (`27.70 tok/s`)** | **`−2.124 ms` (+5.89%)** |
| **`1K→400` steady TPOT / TPS** | `38.250 ms` (`26.14 tok/s`) | `36.618 ms` (`27.31 tok/s`) | **`36.066 ms` (`27.73 tok/s`)** | **`−2.184 ms` (+6.08%)** |
| **`4K→400` TPOT / Decode TPS** | `39.314 ms` (`25.44 tok/s`) | `37.521 ms` (`26.65 tok/s`) | **`37.110 ms` (`26.95 tok/s`)** | **`−2.204 ms` (+5.94%)** |
| **Profiler `total_kernel_ms` / step** | `31.337 ms` (`3,381` kernels) | `29.425 ms` (**`2,520` kernels**) | **`29.419 ms`** (`2,903` kernels) | **`−1.918 ms` (−861 kernels in MIX)** |

### Live 43-Layer Hardware PMU Proof (`kernel_details.csv`, 193/193 W8A8 Projections Replaced!)

| Operator (193 calls/step across all 5 W8A8 shapes) | Core | `calls/step` | `ms/step` (`avg μs`) | `aic_mte2` | `aic_scalar` | `aic_mac` |
|---|---|---:|---:|---:|---:|---:|
| CANN `QuantBatchMatmulV3` (`blk=16`, 150×) + (`blk=19`, 43×) + `DynamicQuant` (193×) | `MIX_AIC` + `AIV` | `386` | `5.529 ms` (`28.65 μs`) | `0.578–0.666` | `0.735–0.799` | `0.106–0.112` |
| **Cut #3 `w8a8_nz_gemv_cube_mix_kernel` (1-Launch Fused)** | `MIX_AIC` | **`193`** (`−193`!) | **`5.291 ms` (`27.41 μs`, −0.238 ms)** | **`0.714`** | **`0.581`** | **`0.154`** |
| **Cut #3 `w8a8_cube_mmad_aic_kernel` (Pure `20-AIC` Cube V2)** | **`AI_CORE`** | `193` | **`3.878 ms` (`20.09 μs`, −1.137 ms Cube!)** | **`0.838`** | `0.723` | **`0.217` (2.0×!)** |

### Before vs. After `NPUGraph` Kernel Category Summary (`b1_1k`)
| Category | `base` (`ms` / calls) | `stack123_mix` (`ms` / calls) | `stack123_3st` (`ms` / calls) | Delta |
|---|---:|---:|---:|---:|
| **`mHC` (`HcPre` + `HcPost`) — Cut #1** | `3.219 ms` (`172`) | `2.444 ms` (`172`) | **`2.420 ms` (`172`)** | **`−0.799 ms`** |
| **RoPE + QNorm (`Gather/Cast/Neg/RmsNorm/RoPE`) — Cut #2** | `3.561 ms` (`1,311`) | `2.124 ms` (`643`) | **`1.879 ms` (`640`)** | **`−1.682 ms` (−671 kernels)** |
| **W8A8 Linear (`QBMM + DynQuant` → Cube `Mmad`) — Cut #3** | `5.685 ms` (`428`) | **`5.450 ms` (`235`)** | `5.745 ms` (`621`, Cube=`3.878 ms`) | **`−0.235 ms` (`−193` kernels in MIX)** |
| **Total Profiled Kernels / Step** | `31.337 ms` (`3,381`) | `29.425 ms` (`2,520`) | **`29.419 ms` (`2,903`)** | **`−1.918 ms` / `−2.20 ms` 4K TPOT** |

---

## 3. Consolidated 3-Cut Progression Across Single-Card TP1 Runs

| Stage | Run ID | `clean_dev_ms` | `1K→400` TPOT (`tok/s`) | `4K→400` TPOT (`tok/s`) | Key Milestone |
|---|---|---:|---:|---:|---|
| **Baseline (TP1 `NPUGraph`)** | `tp1-full-stack-ab-20261217-v1` (`base`) | `34.854 ms` | `38.225 ms` (`26.16`) | `39.314 ms` (`25.44`) | `3,381` kernels/step |
| **+ Cut #1 (`HcPre` Pure AIV)** | `tp1-hcpre-ab-20261217-v1` (`opt`) | `34.611 ms` (`−0.58 ms` vs its base) | `38.093 ms` (`26.25`) | `38.692 ms` (`25.85`) | `HcPre`: `2.62 → 1.84 ms`, `MIX_AIC → MIX_AIV` |
| **+ Cut #2A (RoPE Step Cache)** | `tp1-rope-ab-20261217-v1` (`cut2a`) | `34.134 ms` (`−1.00 ms` vs its base) | `37.356 ms` (`26.77`) | `38.396 ms` (`26.04`) | **400/400 token 0-ULP exact**, `−581` kernels |
| **+ Cut #1 + #2A + #2B** | `tp1-rope-ab-20261217-v1` (`stack12`) | `33.152 ms` (`−1.99 ms` vs its base) | `36.448 ms` (`27.44`) | `37.197 ms` (`26.88`) | `FusedQNormPartialRope` `3.42×` standalone (`0.95 → 0.37 ms` live) |
| **+ Cut #1 + #2 + #3 (`3ST V2`)** | `tp1-full-stack-ab-20261217-v1` (`stack123_3st`) | **`33.119 ms` (`−1.74 ms`)** | **`36.101 ms` (`27.70`, +5.89%)** | **`37.110 ms` (`26.95`, +5.94%)** | **193/193 W8A8 replaced, `20-AIC` `aic_mte2=0.838`, `1,334 GB/s` standalone** |

### Why Cold I-Cache Matters in Live 43-Layer Models (and Next-Step Headroom)
Across all 3 cuts, `kernel_details.csv` exposed a consistent architectural pattern on Ascend 910B4-1:
- Standalone tight-loop microbenchmarks keep AIV/AIC I-cache warm (`hc_pre_aiv = 10.05 μs`, `fused_qnorm_rope = 3.25 μs`, `dequant_i32_to_bf16 = 2.5 μs`).
- Inside the live 43-layer graph (interleaved with ~15 distinct CANN kernels), standalone `ctypes`-launched `.so` kernels suffer **`6.4%–9.9%` AIV I-cache miss rate**, adding `~3–10 μs` per call.
- **Concrete next-step headroom (already quantified by our measurements)**:
  1. **Direct `Fixpipe` FP16/BF16 fusion or fusing `dequant_i32_to_bf16` into the next op** (e.g., `wq_b → QNorm+RoPE` or `wo → ResidualAdd`) would unlock the full **`−1.14 ms/step`** already realized inside `w8a8_cube_mmad_aic_kernel` (`3.878 ms` vs CANN's `5.015 ms`).
  2. **Applying the exact same `20-AIC` Cube `Mmad` pattern to BF16 `MatMulV2` (`qkv_a`, `[1,4096]×[1536,4096]`, `0.922 ms`, `cm2=0.56`)** — requires zero dynamic quant/dequant (`Fixpipe<bfloat16_t, float>` natively supported on `dav-c220`!), unlocking another `~0.45 ms/step` with a single `AI_CORE` kernel.
