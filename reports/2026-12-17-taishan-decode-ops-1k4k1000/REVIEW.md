# Standard `1K/4K → 1000` End-to-End Validation: NPU Decode Operator Stack (`Cut #1 + #2 + #3`) on Single-Card `TP1` & Dual-Card `TP2 / K=32 + MTP2`

- **Date**: 2026-12-17 (Asia/Shanghai)
- **Hardware**: TaiShan 200, Ascend 910B4-1 (20 AIC / 40 AIV, 64 GiB HBM2e)
- **Operator Stack Evaluated (`stack123_3st` vs `base`)**:
  - **Cut #1**: Pure-AIV Ascend C `HcPre` (`libhc_pre_aiv.so`)
  - **Cut #2A**: Per-forward `Dsv4NpuRoPE` step cache (`KT_ROPE_STEP_CACHE=1`, reset in both `DeepseekV4ForCausalLM.forward()` and `DeepseekV4NextN.forward()`)
  - **Cut #2B**: Pure-AIV `FusedQNormPartialRope` (`libfused_qnorm_rope_aiv_tp2.so`, supporting both TP1 `H=64` and TP2 `H=32`, verified **100.0% exact** vs FP32 reference across `M=1,2,3,4,8,12` on NPU 2)
  - **Cut #3**: Pure `20-AIC` Static-Tiling Cube `Mmad` W8A8 `FRACTAL_NZ` GEMV (`libw8a8_nz_gemv_cube.so`, `3stage`, `MAX_M=1` on TP1 / `MAX_M=12` on TP2+MTP2)
- **Zero-Profiler Clean Benchmark Protocol**: Frozen `prefill_1024` and `prefill_4096` prompts with `max_new_tokens=1000, ignore_eos=True, temperature=0.0`, reporting both full-1000 TPOT/TPS and last-400 steady `s400` TPS.

---

## 1. Single-Card `TP1` (NPU 2 Only, No HCCL, No MTP)

- **Run ID**: `tp1-1k4k1000-20261217-072325`
- **Thermal & Cleanup Audit**: 172 telemetry samples, NPU 2 `44–61°C`, fan min `7,650 RPM`, `cleanup_verified=true`

| Workload | `base` TPOT (`decode_tps` / `s400`) | `stack123_3st` TPOT (`decode_tps` / `s400`) | Delta (TPOT / TPS) | `first64_match` / `func` |
| :--- | :---: | :---: | :---: | :---: |
| **`1K → 1000` (r0)** | `38.339 ms` (`26.08` / `s400 25.97`) | **`36.479 ms` (`27.41` / `s400 27.29`)** | **`-1.860 ms` (+5.10%)** | `64/64` / `(True, True)` |
| **`1K → 1000` (r1)** | `38.307 ms` (`26.10` / `s400 26.00`) | **`36.534 ms` (`27.37` / `s400 27.35`)** | **`-1.773 ms` (+4.87% / `s400` +5.19%)** | `64/64` / `(True, True)` |
| **`4K → 1000` (r0)** | `39.265 ms` (`25.47` / `s400 25.34`) | **`37.575 ms` (`26.61` / `s400 26.47`)** | **`-1.690 ms` (+4.48% / `s400` +4.46%)** | `41/64` / `(True, True)` |

---

## 2. Dual-Card `TP2 / K=32 + MTP2 + Prefill v5` (NPU 2 + NPU 5)

- **Run ID**: `tp2-k32-mtp2-1k4k1000-20261217-074120`
- **Thermal & Cleanup Audit**: 216 telemetry samples, NPU 2 `45–53°C`, NPU 5 `42–49°C`, fan min `7,725 RPM`, `cleanup_verified=true`
- **Operator Activation Audit**: All 3 cuts verified `active=True` on both `TP0` and `TP1` (`KT_HCPRE_AIV`, `KT_FUSED_QNORM_ROPE_AIV H=32 M=3,6,9,12`, `KT_W8A8_NZ_GEMV 3stage` across all TP2-sharded shapes `1024→16384`, `4096→4096`, `4096→2048`, `1024→4096`, `4096→1536`).

| Workload | `base` TPOT (`decode_tps` / `s400`) | `stack123_3st` TPOT (`decode_tps` / `s400`) | End-to-End Delta | `base` Step (`accept_len`) | `opt` Step (`accept_len`) | **True Per-Step Speedup** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1K → 1000` (r0)** | `32.398 ms` (`30.87` / `31.41`) | **`31.369 ms` (`31.88` / `31.95`)** | **`-1.029 ms` (+3.27%)** | `73.04 ms` (`2.255`) | **`71.56 ms`** (`2.274`) | **`-1.48 ms/step` (-2.03%)** |
| **`1K → 1000` (r1)** | `32.533 ms` (`30.74` / `32.14`) | `34.091 ms` (`29.33` / `28.90`) | `+1.558 ms` (-4.59%*) | `72.36 ms` (`2.232`) | **`70.79 ms`** (`2.081`*) | **`-1.57 ms/step` (-2.17%)** |
| **`4K → 1000` (r0)** | `33.472 ms` (`29.88` / `31.44`) | **`32.623 ms` (`30.65` / `31.79`)** | **`-0.849 ms` (+2.58%)** | `74.52 ms` (`2.230`) | **`72.20 ms`** (`2.220`) | **`-2.32 ms/step` (-3.11%)** |

> \*Note on `1K → 1000 (r1)` under `MTP2`: Because BF16 rounding differences in custom kernels cause greedy token divergence after token 30, `r1` landed on a continuation with lower EAGLE draft acceptance (`accept_len = 2.081` vs `2.232`, `-6.8%` tokens/step). Normalizing by `accept_len` (`implied_step_ms = accept_len × 1000 / tps`) confirms that **actual per-step execution latency improved consistently across all three 1000-token runs by `-1.48 ms` to `-2.32 ms/step` (`-2.0%` to `-3.1%`)**.
