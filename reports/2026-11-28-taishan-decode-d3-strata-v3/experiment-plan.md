# Direction 3 Strata v3 Guarded ABBA Plan: Zero-Stall Execution Engine + NUMA-Isolated Cache + Public Datasets (`dsv4-tp1-`)

- **Target**: DeepSeek-V4-Flash (`E=256, H=4096, I=2048, L=43`, **TP=1 / EP=1 / K=32 / 96t / 4-NUMA**, `TASK_QUEUE_ENABLE=1`, `KT_SIDE_STREAM=1`) on Taishan NPU 2.
- **Root-Cause Fixes over Strata v2 (`204200-v2-kv-fix`)**:
  1. **Zero TTFT regression (`NUMA Node 1` cache isolation)**: Move pre-allocated contiguous pinned LRU host pool (`768` experts = `18.4 GiB`, 0 bytes NPU HBM) from `NUMA Node 3` to **`NUMA Node 1`**, 100% disjoint from Prefill v4's `NUMA_PAIR=2,3` and NPU 2's `Node 0`.
  2. **Non-blocking background GGUF `memmove` pipeline**: Offload cold raw GGUF copies to a background worker `Future` on Step `k` (`< 0.05 ms` main-thread overhead) and enqueue raw ACL ops on Step `k+1` after the 40 ms decode step hides the copy completely.
  3. **128× faster numpy-view mask/l2g commit**: Replace 1,000+ per-commit PyTorch tensor scalar `__setitem__` calls with cached numpy views (`pmask_np`, `pl2g_np`) and cached device/host pointer tuples (`commit_enqueue_ms`: `~7.0 ms → < 0.5 ms`).
  4. **Batched `bf16` scale cast + low-interference `ASYNC_BLOCKDIM=16`**: Pack cold items contiguously into staging slots `0..n_cold-1`, emit a single 2-op slice `.to(bfloat16)` + `.copy_()` per batch, and run Tier 2 on 16/40 AI Cores to leave 24 AI Cores free for decode `NPUGraph`.
  5. **Real Public Datasets + Clean `dsv4-tp1-` Naming**: All remote directories & containers use `dsv4-tp1-<run_id>`; workloads use unedited prompts from `/data/ascendbench-datasets/` plus frozen `prefill_4096` for apples-to-apples comparison.
- **Ordered Workload Sequence per Phase (`base0 -> opt0 -> opt1 -> base1`)**:
  1. `arena_coding_17 -> 1000` (100% COLD Req 1, Arena-Hard v2.0 English coding, `uid=44cb950712cb49bd`)
  2. `longbench_qasper_3 -> 1000` (Natural Warm Req 2, LongBench QA scientific paper)
  3. `prefill_4096 -> 1000` (Natural Warm Req 3, frozen 4K apples-to-apples)
  4. `arena_zh_math_373 -> 1000` (Natural Warm Req 4, Arena-Hard v2.0 Chinese hard math switch, `uid=0d5106637bbb41b6`)
  5. `prefill_4096_out2000 -> 2000` (Long-Horizon 2K decode apples-to-apples)
