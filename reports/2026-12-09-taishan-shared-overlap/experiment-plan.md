# TaiShan Shared Experts 移入 CPU MoE 等待空档并行优化验证计划（2026-12-09）

- **动机**：来自 [NPUGraph 算子级饼图实测](file:///e:/Coder/LLM/ktransformers/reports/2026-12-09-taishan-decode-graph-pie/REVIEW.md)——在定版 `TP2 / K64 / kt-cpuinfer=96` 上，`Shared Experts`（`2.67 ms/step` @ `B=1`，`2.88 ms/step` @ `B=8`）目前在 `deepseek_v2.py:forward_normal` 中串行跑在 `self.gate` 之前；而随后 `kt_ep_wrapper.py:apply` 触发 `side_stream` CPU MoE 并算完 NPU `K=64` MoE 后，主流行竟有 **`33/43` 层（`B=1`，合计 `5.77 ms`）** 与 **`43/43` 层（`B=8`，合计 `74.78 ms`）** 空闲干等 CPU MoE。
- **源码改动（零额外流、零额外事件、零张量拷贝、零精度损失）**：
  - 由环境变量 `KT_OVERLAP_SHARED_EXPERTS=1` 控制（默认 `0`）。
  - 当 `hidden_states.shape[0] <= 64`（Decode/小批量，不触及 `>=512` 流式预填）时，`forward_normal` 延后 `_forward_shared_experts`，改由 `kt_ep_wrapper.py:apply()` 在 **Step 1（`self._submit_cpu_npu_graph` 发起 `side_stream` CPU MoE）之后、Step 2（`self.gpu_method.apply` 可能原地写 `x`）之前**，直接在主流行上执行 `_forward_shared_experts(x)`。
  - 既避免 `inplace=True` 覆写输入 `x`，又无需第 3 条流与额外事件同步，与 NPU `K=64` MoE 无 AI Core 争抢，完全并行藏在 CPU MoE 等待窗口中；最终 `routed * scale + shared_output` 与 `AllReduce` 顺序逐位不变，保证 **100% Bit-Exact**。
- **上游查重**：已通过 `gh` 检索 `sgl-project/sglang`、`kvcache-ai/ktransformers` 与 `Pan-Boyi/sglang`，无重叠 PR/Issue。
- **最小单变量对照矩阵（预计 ~18–20 分钟）**：
  - 同一套代码与镜像，唯一变量 `KT_OVERLAP_SHARED_EXPERTS ∈ {0 (base0), 1 (opt0)}`：
    1. 冻结 `1K → 1000`（核对 1,000 token `output_ids` 100% Bit-Exact、TTFT、TPOT、`s400`）
    2. 冻结 `4K → 1000`（核对 1,000 token `output_ids` 100% Bit-Exact、TTFT、TPOT、`s400`）
    3. 热态并发 `B=8` `8×1024 → 512`（先跑 `B=8` 预热波消除冷形状编译，测 `agg_dec`、`e2e`、TPOT）
- **温控与清理红线**：3 秒周期 `SustainedTemperature`（`>=90°C/10s`）与 4 风扇 `>=4500 RPM` 守卫；每阶段结束销毁容器并核验 NPU 2 & NPU 5 恢复空闲，原容器 `dsv4-kt-20261104` 保持停止。
