# Decode Direction 1+2 Guarded ABBA Plan: Pure C++ Callback + ARM64 NEON 4-Row MXFP4 Kernels & Roofline Prefetch

- **Target**: DeepSeek-V4-Flash (`E=256, H=4096, I=2048, L=43`, TP1/K32/96t/4-NUMA, `TASK_QUEUE_ENABLE=1`, `KT_SIDE_STREAM=1`) on Taishan NPU 2.
- **Hypothesis**: Stacking Direction 2 (ARM64 NEON 4-row bit-exact `MXFP4 × Q8_0` microkernel with 4× activation reuse, branchless 256-entry E8M0 LUT, fine-grained `gateup` `m_block=8` with lock-free atomic per-32-row Q8 quantization, `down` `m_block=32` full cache-line + cross-expert streaming prefetch hitting 99% of Kunpeng 920 DDR4 roofline, and lock-free 16-chunk parallel NEON `merge_results`) on top of Direction 1 (pure C++ `aclrtLaunchCallback` + lock-free `WorkerPool`) saves an additional **~2.7–3.5 ms/token** over Direction 1 (**~9–10 ms/token** total over untouched baseline) with **0-ULP bit-exact** output.
- **Design**: Guarded ABBA (`environment -> base0 -> opt0 -> opt1 -> base1`) on NPU 2 only (`>=90°C` sustained 10 s thermal guard, original `dsv4-kt-20261104` untouched, NPU 5 untouched).
- **Arms**:
  - `base0`, `base1`: Untouched baseline `kt_kernel` (`EXT_SHA=9b21e209...`), `KT_DECODE_FAST_CB=0`.
  - `opt0`, `opt1`: Isolated Direction 1+2 `kt_kernel` + `third_party/llamafile/tinyblas_cpu_sgemm.inc` built in `/experiment/kt-kernel-opt`, `KT_DECODE_FAST_CB=1`.
- **Workloads** (frozen `FROZEN_SHA=83584956...`):
  - `prefill_1024 -> 64` (1 warmup + 1 formal)
  - `prefill_4096 -> 64` (1 warmup + 1 formal)
  - `prefill_1024 -> 1000` (1 formal — exact Step 0 & D1 parity)
  - `prefill_4096 -> 1000` (1 formal — exact Step 0 & D1 parity)
- **Pass Criteria**:
  1. Layer 0 hardware gate: 8/8 bit-exact (`m=0..6` + `qlen=4`), L3-hot 43L speedup + DDR4-cold `m=4` speedup.
  2. All 4 ABBA phases pass startup, capacity, side-stream (43/43), and fast-CB audit (43/43 in `opt`, 0 in `base`).
  3. 100% bit-exact `output_ids` parity across all 24 requests (every token of `1024->1000` and `4096->1000` matches `base0`).
  4. Both forward (`opt0 vs base0`) and reverse (`opt1 vs base1`) pairs show consistent TPOT reduction beyond Direction 1.
