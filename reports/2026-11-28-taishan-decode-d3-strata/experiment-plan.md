# Direction 3 Guarded ABBA Plan: Strata Generic Online Hot-Expert Residency + Prefill Runner-Up Async D2H/H2D

- **Target**: DeepSeek-V4-Flash (`E=256, H=4096, I=2048, L=43`, TP1/K32/96t/4-NUMA, `TASK_QUEUE_ENABLE=1`, `KT_SIDE_STREAM=1`) on Taishan NPU 2, stacked directly on top of **Full-Stack Prefill v4 + Decode D1+D2**.
- **Design Principles (strictly adhering to `2026-11-27-taishan-generic-residency/README.md`)**:
  1. **Zero Offline Profiles**: No `placement-plan.json`, no prompt-length lookup, no pre-warmed historical cache. Cache starts 100% empty at server boot.
  2. **Zero-Overhead Native C++ Routing Counters**: `TP_MOE_Common::forward` records decode routes lock-free before NUMA fanout and before 0-miss short-circuit (0 Python GIL, <0.001 ms/tok).
  3. **Prefill Runner-Up Full-Duplex Async D2H**: During streaming prefill of layer `L`, top-`K` (32) populate resident slots while runner-ups rank `K..K+R` are asynchronously D2H'd into a bounded pinned LRU host cache (reusing the same NPU staging slots and overlapping Layer `L+1`'s H2D+convert on full-duplex PCIe).
  4. **2-Phase Race-Free Async Decode Swap (Zero `torch.npu.synchronize()`)**:
     - Phase 1 (`residency_stream`): Tier 1 pure async H2D from bounded pinned LRU cache OR Tier 2 fast single-expert `mxfp4_fused_blk_nz(ec=1)` direct-FRACTAL_NZ convert into NPU staging slots.
     - Phase 2 (`compute_stream` + `side_stream`): Non-blocking event poll -> 20 us/expert HBM D2D commit + async device mask/l2g H2D + stream-ordered atomic C++ CPU mask publish (`launch_ascend_cpu_mask_publish`). All captured NPU graph addresses remain strictly invariant.
- **Arms (ABBA: `base0 -> opt0 -> opt1 -> base1`)**:
  - `base0`, `base1`: Full-Stack Prefill v4 + Decode D1+D2 + native route counter observation only (`KT_STRATA_OBSERVE_ONLY=1`, zero swaps, zero runner-up D2H — reports exact baseline NPU hit rate & 0-miss % at zero overhead!).
  - `opt0`, `opt1`: Full-Stack Prefill v4 + Decode D1+D2 + full Strata online residency + Prefill Runner-Up async D2H + 2-phase async H2D/commit (`KT_STRATA_OBSERVE_ONLY=0`).
- **Workloads (frozen before run — mixing unseen multi-task + frozen apples-to-apples + long 2K decode)**:
  1. `unseen_code_1024 -> 1000` (**Cold Request 1**: 100% unseen C++20/ARM64 systems prompt, empty cache!)
  2. `prefill_1024 -> 1000` (**Natural Warm**: frozen 1K prompt, same length as #1 with completely different content!)
  3. `prefill_4096 -> 1000` (**Natural Warm**: frozen 4K prompt, apples-to-apples with Step 0 / D1 / D2 / Full-Stack!)
  4. `unseen_zh_analysis_2048 -> 1000` (**Natural Warm Topic Switch**: 100% unseen Chinese distributed financial + AI infra prompt!)
  5. `prefill_4096 -> 2000` (**Long Horizon 2K Decode**: steady-state converged hot-expert regime!)
- **Note on Output Divergence**: Moving experts between CPU MXFP4 and NPU W8A8 may diverge greedy text across arms; free-generation performance, native NPU hit rate, 0-miss %, promotions (Tier 1 vs Tier 2), TTFT, TPOT, steady TPOT (`tok 200+` & `tok 400+`), HBM, and host RAM are all reported transparently alongside short functional checks.
