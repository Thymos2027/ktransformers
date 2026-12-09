# TaiShan 原生 `mtp.0` (`num_steps=2`) 叠加 `Shared Experts` 并行重叠实机验收计划（2026-12-09）

- **目标**：将今天实机验收通过的 `KT_OVERLAP_SHARED_EXPERTS=1`（零额外流/零额外事件/零精度损失，`B=1` 非投机 `+6.5%` 到 `26.0 tok/s`）与 3A 原生 `mtp.0`（`num_steps=2, draft_tokens=3`）合体，实测 **`B=1` (`1K/4K → 1000`)** 与 **`B=2` (`2×1024 → 512`)** 的净提速、逐位等价性与显存边界。
- **机制预期**：
  - 在 `mtp2` 的目标校验步（`target_verify`）中，`B=1` 对应 `qlen=3`、`B=2` 对应 `qlen=6`，均满足 `0 < hidden_states.shape[0] <= 64`，43 层主模型自动触发 `_ascend_pre_dispatch` 内的 `Shared Experts` 重叠；
  - `mtp.0` 草案层 256 个专家全驻双卡 NPU（非 `KTEPWrapperMethod`），不受干扰；
  - 因 `qlen=3/6` 时 CPU MoE 耗时更长，`43/43` 层均有充裕等待空档，预期每校验步可稳定隐藏几乎全部 `Shared Experts`（`~2.7 ms/verify_step`），推高 `B=1` 冲向 **`~28–29+ tok/s`**、`B=2` 冲向 **`~40+ tok/s`**。
- **单变量对照矩阵（`mtp2_opt` [`1`] → `mtp2_base` [`0`]，预计 ~20 分钟）**：
  - 固定底座：`TP2 / EP1 / DP1 / K64 / kt-cpuinfer=96 / KT_SKIP_R1_ZERO_ADD=1 / mf=0.84 / max_total_tokens=73728 / max_running_requests=4 / cuda_graph_bs_decode=[1,2,4]` + `--speculative-algorithm EAGLE --speculative-num-steps 2 --speculative-eagle-topk 1 --speculative-num-draft-tokens 3`。
  - 唯一变量：`KT_OVERLAP_SHARED_EXPERTS ∈ {1 (mtp2_opt), 0 (mtp2_base)}`。
  - 每阶段运行：预热 `1K→32` → 冻结 `1K→1000`（1,000 token `output_ids` Bit-Exact + `accept_len` + `s400`）→ 冻结 `4K→1000`（同口径）→ 跨页预热 `B=2 2×1024→160` → 2 轮热态 `B=2 2×1024→512`。
- **温控与清理红线**：3 秒周期 `SustainedTemperature`（`>=90°C/10s`）与 4 风扇 `>=4500 RPM` 守卫；结束后销毁容器、核验 NPU 2 & NPU 5 恢复空闲，原容器 `dsv4-kt-20261104` 保持停止。
