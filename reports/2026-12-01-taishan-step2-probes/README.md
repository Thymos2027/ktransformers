# TaiShan Step 2: Warm `[1, 7]` vs `[8]` Coalescing & Pinned-Buffer NUMA Audit (2A) + CPU MoE `qlen=1..16` Path Crossover (2B)

This experiment directory implements **Step 2** of [`reports/RESEARCH_PLAN.md`](../RESEARCH_PLAN.md) on `taishan` (`2× Ascend 910B4-1 64GB` + Dual Kunpeng 920 `4 NUMA × 32 cores`):

## Probe 2A — Same-Container Warm `[1, 7]` vs `[8]` Coalescing & Exact Pinned-Buffer NUMA Placement Audit
- **Baseline Container**: Identical to Step 1 `c96` (`TP2 / EP1 / DP1 / K=64 / kt-cpuinfer=96 / KT_SKIP_R1_ZERO_ADD=1 / mf=0.84 / max_total=147456 / max_req=8 / max_prefill=16384 / chunk_pf=8192 / bs=[1,2,4,8]`).
- **Exact Pinned-Buffer Physical Page Audit**:
  - Queries `pf['w13'][0/1]` and `pf['w2'][0/1]` exact virtual address ranges via both `/proc/self/maps` + `/proc/self/numa_maps` and Linux `SYS_move_pages` (`syscall 239`, read-only `nodes=NULL` query across 512 uniformly spaced pages per buffer) on both `rank 0` and `rank 1`, plus splitting `bg_copy` timings into even (`par=0`) vs odd (`par=1`) layers.
- **Same-Container Warm ABBA (`[1, 7]` vs `[8]`)**:
  - Pre-warms CANN Eager shapes `M = 1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192` so neither `[1, 7]` nor `[8]` pays one-time CANN Eager operator compilation.
  - Uses runtime-toggled `/experiment/coalesce_cfg.json` inside `request_receiver.py:_pull_raw_reqs` (`0 ms` = untouched baseline; `>0 ms` = idle-only ZMQ micro-coalescing up to `max_running_requests`, zero overhead during active decode).
  - Runs `split_a (0ms) -> coal20_a (20ms) -> coal20_b (20ms) -> split_b (0ms)` on `8 × 1024 -> 512` inside the same warm container, auditing `#new-seq` / `#new-token`, `[KT PREFILL AUDIT]` stream pass counts, `[KT COALESCE AUDIT]` exact ZMQ arrival spread, TTFT (`p50/max`), `e2e_tps`, `agg_dec_tps`, and output SHA-256.
  - Sweeps `coalesce_ms ∈ {0, 2, 5, 10, 20, 50}` on both `B=8 (8×1024->64)` and `B=1 (1024->64)` to quantify minimum effective coalescing window vs `B=1` idle TTFT cost.

## Probe 2B — `kt-kernel` `LLAMAFILE` CPU MoE `qlen = 1 / 2 / 3 / 4 / 8 / 12 / 16` Path Crossover
- **Controlled Variables**: Production `kt_kernel_ext` (`sha256: 84b10855408aad089914b97dd115d05358c261c848771212077cb84464079662`), real DeepSeek-V4-Flash MXFP4 GGUF weights (`L0..L7`, `27.36 GB` >> `128 MB` Kunpeng L3), `K=64` resident mask (`0..63` skipped), `96` threads (`4 NUMA × 24`).
- **Arms (ABBA subprocesses: `f_one_a -> f_many_a -> f_many_b -> f_one_b`)**:
  - `forward_one`: `moe_config.group_min_len = 1024` (per-token loop for all `qlen <= 16`).
  - `forward_many`: `moe_config.group_min_len = 1` (expert-grouped execution for all `qlen >= 1`).
- **Regimes & Cache States**:
  - 5 routing regimes: `r0_zero_miss`, `r1_low_overlap_uniform` (0% CPU expert overlap), `r2_realistic_conc_zipf` (calibrated `~53%` GPU hit + Zipf CPU tail), `r3_moderate_overlap_shared`, `r4_high_overlap_mtp` (adjacent/speculative tokens).
  - Measured under **8-layer DDR4-Cold cycling** (`L0..L7`), **Single-layer L3-Hot** (`L0`), and **43-layer `NPUGraph` direct callback replay** on `npu:0`, with full BF16 numerical equivalence checks (`bit_exact_pct`, `max_abs_diff`, `rel_l2`, `cosine_sim`).
