# TaiShan 双卡 Attention TP2 + MoE EP2 全栈对照（同版本、同 `K=64`、同 `kt-cpuinfer=80`）

在与已冻结的双卡候选 `TP2 / EP1 / DP1 / K64 / kt-cpuinfer=80` 完全相同的全栈代码底座（`Prefill v4 + Decode D1+D2 + Fail-Fast`）上，评测 **Attention TP2 + MoE EP2**（每卡驻留 32 个互斥完整 `I=2048` 专家，合计 `K=64`；Rank 0 唯一 CPU 执行器跳过全部 64 个常驻专家并计算其余 192 个冷专家）：

1. **Stage 0（单层 EP2 数值门禁）**：验证 EP2 `E=128, I=2048` 掩码 `_streaming_fused_experts` + `AllReduce` 与单卡全 256 专家输出在 `M=64` 与 `M=16384` 下的一致性与无溢出性。
2. **Stage 1（`ep2k64_32k`，同 Step 2b `tp2k64_32k` 口径）**：`32K` 容量门禁（`full=73728 / swa=36864`）、4K 冷/热、4K 固定历史 4 位置 top-5 logprob、`15568→64`、`31540→64`、`31540→1000`、请求内 `0.5 s` 真实峰值 HBM，以及逐层 `ep2_share (32+32)` vs `global64_share` 覆盖率审计。
3. **Stage 2（`ep2k64_conc`，同 Step 2c `tp2k64_conc` 口径）**：`max_total_tokens=147456`（`c128=1152`）、`max_running_requests=8`、`cuda_graph_bs_decode=1 2 4 8`，8 条同款异构 `1024→512` 并发波次 `B = 1 / 2 / 4 / 8`。
