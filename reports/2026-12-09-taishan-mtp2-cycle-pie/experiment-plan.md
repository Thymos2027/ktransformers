# TaiShan `mtp2_opt` 完整投机解码周期（~75 ms）精细拆解计划（2026-12-09）

- **目标**：在刚验收达 `29.77 tok/s`（`B=1`）/ `42.38 tok/s`（`B=2`）的 **`TP2 / K64 / c96 + mtp2 + KT_OVERLAP_SHARED_EXPERTS=1`** 上，拆清每个完整投机解码周期（`~75.3 ms` @ `B=1`、`~110 ms` @ `B=2`）内：
  1. **零 Profiler 开销 15 周期阶段饼图**（`npu.Event` + wall）：`draft (2× mtp.0)`、`verify (43L qlen=3/6)`、`draft_extend (mtp.0)`、以及周期外/阶段间主机调度间隙；
  2. **4 周期 `torch_npu.profiler` (`Level1 + PipeUtilization`) 算子级明细**（双 rank）：拆清 `draft`、`verify`（Attention / mHC / HCCL / NPU K=64 + Shared Experts 重叠 / **CPU MoE `qlen=3/6` 暴露等待** / Tree Verify 后处理）与 `draft_extend` 内部各算子耗时，配合 `KT_MOE_PHASE_TIMING=1` 精确量出 CPU `qlen=3/6` 的 `quant / gateup / down / merge`；
  3. 据此锁定下一步将 `B=1` 推破 **`32+ tok/s`**（及修复 `B=4` MTP 退化）的第一目标（重点评估“面向 `qlen=2..6` 高重合 MTP 的共享权重多 Token NEON 核”的理论可省池）。
- **单容器采集矩阵（预计 ~9–10 分钟）**：
  1. `b1_1k`：`B=1`，冻结 `1024 → 128`（前 15 周期洁净 `npu.Event` 分段 + 4 周期 `torch_npu.profiler`）
  2. `b2_1k`：`B=2`，跨页预热后冻结 `2×1024 → 128`（前 15 周期洁净 `npu.Event` 分段 + 4 周期 `torch_npu.profiler`）
- **温控与清理红线**：3 秒周期 `SustainedTemperature`（`>=90°C/10s`）与 4 风扇 `>=4500 RPM`；结束自动销毁容器、核验 NPU 2 & NPU 5 恢复空闲，原容器 `dsv4-kt-20261104` 保持停止。
