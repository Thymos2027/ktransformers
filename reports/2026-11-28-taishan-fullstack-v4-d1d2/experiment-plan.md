# Full-Stack Merge Guarded ABBA Plan: Prefill v4 + Decode D1+D2 + Native Route Counters & D3 Hardware Probe

- **Target**: DeepSeek-V4-Flash (`E=256, H=4096, I=2048, L=43`, TP1/K32/96t/4-NUMA, `TASK_QUEUE_ENABLE=1`, `KT_SIDE_STREAM=1`) on Taishan NPU 2.
- **Goals**:
  1. **Full-Stack Merge ABBA (`base0 -> opt0 -> opt1 -> base1`)**: Verify that stacking **Prefill v4** (Direct-Contiguous-`FRACTAL_NZ` AscendC kernel + `chunk=8` early Chunk-0 H2D + NUMA-separated ARM64 `STNP` prefetch) together with **Decode D1+D2** (Pure C++ `aclrtLaunchCallback` + lock-free Dekker `WorkerPool` + ARM64 NEON 4-row `MXFP4×Q8_0` microkernel + `m_block=8` atomic-quant `gateup` + roofline-prefetched `down` + lock-free 16-chunk parallel NEON `merge_results` + native C++ routing counters) delivers **both ~2.0× TTFT AND ~22–23+ tok/s steady decode AND ~1 GB HBM savings** with **zero interference** and **100% bit-exact output parity** across all 32 requests.
  2. **Direction 3 Hardware Gate & Primitive Calibration (`environment` phase)**:
     - Verify bit-exactness of the new `kt-kernel` native routing counter (`set_route_stats_enabled` / `consume_route_stats`) and stream-ordered atomic CPU mask publisher (`launch_ascend_cpu_mask_publish`) across 20 back-to-back zero-`synchronize()` `NPUGraph.replay()` calls.
     - Measure real 910B hardware timings for Direction 3's Strata async primitives:
       - Prefill Runner-Up full-duplex async D2H (`R=16`, `R=32`) overlapped with 6-layer Prefill v4 pipeline.
       - Tier 1 Async H2D (24 MiB/expert W8A8-NZ on dedicated ACL stream) concurrent with 43L decode `NPUGraph`.
       - Tier 2 Async MXFP4→NZ (`ec=1`, `BLOCKDIM=8/16/40`) bit-exactness, latency, and interference with 43L decode `NPUGraph`.
       - Phase 2 D2D Commit (`npu_staging -> resident[slot]`) + H2D mask/l2g + `launch_ascend_cpu_mask_publish` latency.
- **Arms**:
  - `base0`, `base1`: Untouched baseline Prefill (`KT_PREFILL_OPT=0`) + untouched baseline `kt_kernel` (`EXT_SHA=9b21e209...`, `KT_DECODE_FAST_CB=0`).
  - `opt0`, `opt1`: Full-Stack Prefill v4 (`KT_PREFILL_OPT=1`, `CHUNK=8`, `NUMA_PAIR=2,3`, `USE_NT=1`) + Decode D1+D2 (`KT_DECODE_FAST_CB=1`, isolated `/experiment/kt-kernel-opt`).
- **Workloads** (frozen `FROZEN_SHA=83584956...`):
  - `prefill_1024 -> 64`, `prefill_4096 -> 64`, `prefill_7168 -> 64` (1 warmup + 1 formal each)
  - `prefill_1024 -> 1000`, `prefill_4096 -> 1000` (1 formal each)
  - Total: 8 requests/phase × 4 phases = 32 requests + 8 short functional probes.
- **Pass Criteria**:
  1. All hardware gates pass (Decode 8/8 bit-exact, native route counter exact, zero-sync mask publish 20/20 bit-exact, Prefill v4 6.44 GB bit-exact + `gmm_max_abs <= 0.02`, D3 primitive probe completed).
  2. All 4 ABBA phases pass startup, capacity, 43/43 side-stream, 43/43 prefill streaming, and 43/43 fast-CB audit (`opt` only).
  3. 100% bit-exact `output_ids` parity across all 32 requests vs `base0`.
  4. Both forward (`opt0 vs base0`) and reverse (`opt1 vs base1`) pairs confirm simultaneous TTFT (~2×) and TPOT (~19–22%) gains with HBM savings and clean thermal/container exit.
