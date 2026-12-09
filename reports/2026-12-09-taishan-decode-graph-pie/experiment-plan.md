# TaiShan TP2 Decode NPUGraph 内部 27.6 ms 算子级饼图实测计划（2026-12-09）

- **目标**：在定版双卡候选 **`TP2 / EP1 / DP1 / K64 / kt-cpuinfer=96 / KT_SKIP_R1_ZERO_ADD=1`**（`kt_kernel_ext` SHA-256 `84b10855408aad089914b97dd115d05358c261c848771212077cb84464079662`）上，通过 `npu_cudagraph_backend.py:replay()` 短窗口同步触发 `torch_npu.profiler`（`ProfilerLevel.Level1` + `PipeUtilization` + `data_simplification=True`，双 rank 独立输出），拆出 Probe 2C 中 `NPUGraph` 内部 **`27.55 ms`（`B=1`）** 与 **`33.22 ms`（`B=8`）** 的确切算子级构成。
- **采集矩阵（单容器，预计 ~8–10 分钟）**：
  1. `b1_1k`：`B=1`，冻结 `prefill_1024 → 64`（预热后稳态步 `10..24` 零插桩 `dev_replay_ms`，步 `25..28` 采 4 步 `torch_npu.profiler`）。
  2. `b1_4k`：`B=1`，冻结 `prefill_4096 → 64`（同口径 4 步，对照 1K → 4K 的 Attention/Indexer 增长）。
  3. `b8_1k`：`B=8`，冻结 `8×1024 → 64`（稳态步 `21..23` 采 3 步，对照 `B=1 → B=8` 瓶颈转移）。
- **防 `107020` 安全策略**：
  - 每次 `prof.start()` 前与 `prof.stop()` 前及每个采集步后均显式执行 `torch.npu.synchronize()`，彻底排空流间重叠任务；仅采 3–4 步且开启 `data_simplification=True`。
- **温控与清理红线**：
  - 复用 `SustainedTemperature`（`>=90°C` 持续 10 秒中止）与 4 风扇 `>=4500 RPM` 3 秒遥测；结束后销毁容器、核验 NPU 2 & NPU 5 恢复空闲，原服务 `dsv4-kt-20261104` 保持停止。
