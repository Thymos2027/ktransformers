# Decode Direction 1 Guarded ABBA Plan: Pure C++ Ascend Graph Callback & Lock-Free WorkerPool

- **Target**: DeepSeek-V4-Flash (`E=256, H=4096, I=2048, L=43`, TP1/K32/96t/4-NUMA, `TASK_QUEUE_ENABLE=1`, `KT_SIDE_STREAM=1`) on Taishan NPU 2.
- **Hypothesis**: Replacing Python `torch_npu.npu._launch_host_func` with direct C++ `aclrtLaunchCallback` invoking `TP_MOE::forward` synchronously on the ACL report thread — combined with lock-free `WorkerPool`/`NumaJobDistributor` wakeup, stack-allocated `CPUInfer::sync`, 0-miss short-circuit, and inline ARM64 NEON `merge_results` — eliminates ~4.3–5.7 ms/token of callback bridge & synchronization overhead with 100% bit-exact BF16 output.
- **Design**: Guarded ABBA (`environment -> base0 -> opt0 -> opt1 -> base1`) on NPU 2 only (`>=90°C` sustained 10 s thermal guard, original `dsv4-kt-20261104` untouched, NPU 5 untouched).
- **Arms**:
  - `base0`, `base1`: Untouched baseline `kt_kernel` (`EXT_SHA=9b21e209...`), `KT_DECODE_FAST_CB=0` (Python `_launch_host_func`).
  - `opt0`, `opt1`: Isolated Direction 1 `kt_kernel` built in `/experiment/kt-kernel-opt`, `KT_DECODE_FAST_CB=1` (Pure C++ `aclrtLaunchCallback`).
- **Workloads** (frozen `FROZEN_SHA=83584956...`):
  - `prefill_1024 -> 64` (1 warmup + 2 formal)
  - `prefill_4096 -> 64` (1 warmup + 2 formal)
  - `prefill_1024 -> 1000` (1 formal — exact Step 0 parity)
  - `prefill_4096 -> 1000` (1 formal — exact Step 0 parity)
- **Pass Criteria**:
  1. Layer 0 43-layer `NPUGraph` hardware gate: 8/8 bit-exact (`m=0..6` + `qlen=4`).
  2. All 4 ABBA phases pass startup, capacity, side-stream (43/43), and fast-CB audit (43/43 in `opt`, 0 in `base`).
  3. 100% bit-exact `output_ids` parity across all 32 requests (every token of `1024->1000` and `4096->1000` matches `base0`).
  4. Both forward (`opt0 vs base0`) and reverse (`opt1 vs base1`) pairs show clear TPOT reduction.
