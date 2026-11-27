# Step 0 关键路径耗时拆解报告：Prefill 93% 耗在搬运与格式转换，Decode 拆清 CPU 核 / 桥接 / 非回调三块大头

2026-11-27，北京时间。`step0-20261127-210434-first` 于 21:04:34 启动、21:43:06 完整结束（总计 38.5 分钟，无重试、无中断）。`clean` 与 `profile` 两阶段共 12 条 1000 输出请求（8 正式 + 4 预热）及 4 条短功能观察全部通过；全部 6 对长请求的 **6,000 个原始输出 token IDs 逐位完全一致**，80 项远端证据与 4 项部署源码 SHA-256 核验通过，清理与温控全程正常（432 次遥测，NPU 2/5 最高 62°C/68°C）。

完整机器可读数据见 [result-summary.json](result-summary.json)，实验冻结配置见 [experiment-plan.md](experiment-plan.md)。本轮属于诊断性拆解，`profile` 阶段计时不作为正式性能成绩。

---

## 1. 基线与插桩开销对照（1000 输出，正式请求中位数）

两阶段模型加载后的 `sglang::scheduler` 进程 NUMA 分布几乎一致（Node 0–3 约 130.7 / 165.2 / 61.1 / 67.5 GiB，总计 424.5 GiB），排除了跨加载 NUMA 漂移干扰。

| 输入 | 阶段 | TTFT (s) | 服务端 Prefill (s) | TPOT (ms) | Decode (tok/s) | 总耗时 (s) | 输出 IDs 一致 |
|---:|---|---:|---:|---:|---:|---:|:---:|
| 1024 | `clean`（零插桩） | **19.309** | 19.297 | **56.481** | **17.705** | **75.733** | 参考 |
| 1024 | `profile`（诊断） | 19.635 | 19.626 | 60.234 | 16.602 | 79.809 | **1000/1000 一致** |
| 1024 | 插桩差值 (`profile - clean`) | **+0.326 s** | +0.329 s | **+3.753 ms** | −1.103 | +4.076 s | — |
| 4096 | `clean`（零插桩） | **19.943** | 19.931 | **58.168** | **17.192** | **78.054** | 参考 |
| 4096 | `profile`（诊断） | 20.351 | 20.342 | 62.256 | 16.063 | 82.546 | **1000/1000 一致** |
| 4096 | 插桩差值 (`profile - clean`) | **+0.408 s** | +0.411 s | **+4.088 ms** | −1.129 | +4.492 s | — |

- **Prefill 插桩误差极小（+0.33 / +0.41 s，占 <2.1%）**，分段饼图高度可信。
- **Decode 插桩差值（+3.75 / +4.09 ms）几乎完全可解释**：其中诊断回调自身的 Python observer（`t2 - t1`）实测占 **3.153 / 3.297 ms/token**，其余 ~0.6–0.8 ms 来自 `KT_MOE_PHASE_TIMING=1` 计时与轻微波动。这本身也直接印证：**在 43 次/token 的回调热路径里做任何 Python/NumPy 操作都非常昂贵**。

---

## 2. Streaming Prefill 耗时饼图（~19.6 / 20.3 s）

| 阶段 | 1024 耗时 (ms) | 1024 占比 | 4096 耗时 (ms) | 4096 占比 | 对应代码位置 |
|---|---:|---:|---:|---:|---|
| **`h2d_ms`** | **6,790.0** | **34.60%** | **7,009.8** | **34.46%** | `blk13.to(dev)` + `blk2.to(dev)`（当前在默认流上与转换串行） |
| **`ascendc_kernel_ms`** | **4,685.3** | **23.87%** | **4,681.4** | **23.01%** | `launch_mxfp4_fused_blk`（AscendC 解码+量化核） |
| **`post_rearrange_transpose_ms`** | **4,649.3** | **23.69%** | **4,668.7** | **22.95%** | `cat(lo, hi)` + `q.to(fp16).transpose(1,2).contiguous().to(int8)` |
| **`format_cast_nz_copy_ms`** | **2,258.4** | **11.51%** | **2,263.8** | **11.13%** | `npu_format_cast(FRACTAL_NZ)` + `out_nz[c:ce].copy_` + `oscale` |
| `resident_gather + mask` | 402.7 | 2.05% | 426.9 | 2.10% | `index_select` 提取 top-32 常驻槽 + 末尾 mask 更新 |
| `non_moe_prefill_ms` | 332.7 | 1.70% | 637.6 | 3.13% | Attention + Dense + Shared Expert + Embed + LM Head |
| **`gmm_compute_ms`** | **235.6** | **1.20%** | **380.9** | **1.87%** | `_streaming_fused_experts`（真正的 MoE 矩阵乘计算） |
| `prefetch_wait_ms` | 126.6 | 0.65% | 128.8 | 0.63% | `_prefetch_ensure`（GGUF mmap→pinned 拷贝几乎完全被隐藏） |
| `chunk_prep_ms` | 112.0 | 0.57% | 110.8 | 0.54% | chunk 切片与临时缓冲分配 |
| **合计（服务端 Prefill）** | **19,625.7** | **100%** | **20,341.9** | **100%** | — |

### Prefill 核心结论
1. **真正计算（`gmm_compute + non_moe`）只占 2.9%–5.0%（0.57–1.02 秒）**；**超过 93%（~18.4 秒）全花在权重 H2D 搬运和 MXFP4→W8A8 FRACTAL_NZ 转换上**。
2. **两大立即可打的高收益靶点**：
   - **独立流异步 H2D 流水线**（将下一层或下一 chunk 的 `blk13/blk2` H2D 与当前层转换/GMM 重叠）：理论上可隐藏绝大部分 **6.8–7.0 秒**的 H2D 耗时。
   - **将 `rearrange + transpose`（乃至直接写 `FRACTAL_NZ`）融合进 `mxfp4_fused_kernel.cpp`**：当前 PyTorch 后处理 `cat + to(fp16) + transpose + contiguous + to(int8)` 单独吃掉 **4.65–4.67 秒（23%–24%）**，`format_cast + copy_` 再吃掉 **2.26 秒（11%）**。两者合并优化后，Streaming Prefill TTFT 有望从 ~19.5 秒压向 **7–10 秒量级**。

---

## 3. Decode 关键路径饼图（`clean` 56.48 / 58.17 ms/token）

### 3.1 总体三段拆分（按每 token 43 层合计）

| 组成 | 1024 (ms/tok) | 占 `clean` TPOT | 4096 (ms/tok) | 占 `clean` TPOT | 来源与说明 |
|---|---:|---:|---:|---:|---|
| **① CPU MoE 纯计算（`kt-kernel` C++ `max_tp`）** | **15.14** | **26.8%** | **16.45** | **28.3%** | `KT_MOE_PHASE_TIMING` 实测：`gateup` **9.45 / 10.26 ms**、`down` **4.78 / 5.25 ms**、`quant` 仅 **0.39 / 0.39 ms**；NUMA 尾延迟 `tp2 − tp0` = **1.12 / 1.19 ms** |
| **② CPU 回调桥接与调度开销（`sync − max_tp`）** | **5.61** | **9.9%** | **5.77** | **9.9%** | `run_pinned_forward_sync`（Python wrapper / buffer 查表 / `forward_task`）+ `cpu_infer.submit/sync` + `do_numa_job` + `merge_results`（~130–134 μs/层） |
| **③ 非回调段（`clean TPOT − sync`）** | **35.73** | **63.3%** | **35.95** | **61.8%** | 其中跨 token 间隔（LM head + 采样 + 调度 + L0 Attn）**4.47 / 4.50 ms**（~7.8%）；其余 42 层层间约 **31.3–31.5 ms（~745 μs/层）** = NPU Attention + Shared Expert + Router + D2H/H2D + ACL 回调派发/GIL 进入 + `add_cpu` |
| **合计（`clean` TPOT）** | **56.48** | **100%** | **58.17** | **100%** | `profile` 额外 +3.75 / +4.09 ms 中 3.15 / 3.30 ms 为诊断 Python observer |

### 3.2 `kt-kernel` 原生 4 NUMA 分区拆解（每层均值，μs）

| 负载 | 分区 | `quant` (μs) | `gateup` (μs) | `down` (μs) | 单层合计 (μs) | 43 层合计 (ms/tok) |
|---|---|---:|---:|---:|---:|---:|
| 1024 | `tp0` (Socket 0) | 9.5 | 204.4 | 112.3 | 326.2 | 14.03 |
| 1024 | `tp1` (Socket 0) | 9.7 | 216.1 | 110.3 | 336.0 | 14.45 |
| 1024 | **`tp2` (Socket 1, 最慢)** | 8.5 | **231.7** | 112.0 | **352.2** | **15.14** |
| 1024 | `tp3` (Socket 1) | 8.2 | 226.9 | 110.0 | 345.1 | 14.84 |
| 4096 | `tp0` (Socket 0) | 9.5 | 222.3 | 123.2 | 354.9 | 15.26 |
| 4096 | `tp1` (Socket 0) | 9.7 | 234.7 | 121.9 | 366.3 | 15.75 |
| 4096 | **`tp2` (Socket 1, 最慢)** | 8.5 | **251.3** | 122.8 | **382.6** | **16.45** |
| 4096 | `tp3` (Socket 1) | 8.2 | 245.7 | 120.8 | 374.7 | 16.11 |

- **`quant` 仅 ~9 μs/层（0.39 ms/token）**，不是瓶颈（推翻了此前“去 4 NUMA 重复量化能省很多时间”的猜想）。
- **`gateup` 占 CPU 纯计算的 62%–63%（9.45–10.26 ms）**，`down` 占 32%（4.78–5.25 ms）；且 Socket 1（`tp2/tp3`）在 `gateup` 上稳定比 `tp0` 慢 **26–29 μs/层（~1.15 ms/token）**。

### 3.3 按每层 CPU Miss 专家数（`0..6`）分桶：验证 NPU 隐藏拐点与 Strata 定价公式

两档正式请求各统计 86,000 次回调（1024 命中率 **38.70%**，4096 命中率 **31.83%**，与前序 `baseline-hit-rate` 38.71% / 31.83% 完全吻合）：

| CPU Miss 数 `m` | 1024 占比 | 4096 占比 | CPU `sync` 均值 (μs) (1024 / 4096) | 整层壁钟周期 `layer_period` (μs) (1024 / 4096) | 回调外层间间隙 `gap` (μs) (1024 / 4096) |
|---:|---:|---:|---:|---:|---:|
| **0** | **1.03%** | **0.48%** | 150.8 / 172.4 | 960.8 / 990.8 | 810.0 / 818.4 |
| **1** | 5.14% | 2.14% | 241.8 / 265.0 | 1037.8 / 1068.8 | 795.9 / 803.6 |
| **2** | 13.64% | 8.89% | 348.7 / 358.1 | 1146.6 / 1158.1 | 798.4 / 800.1 |
| **3** | 23.73% | 19.75% | 417.5 / 430.9 | 1223.2 / 1239.4 | 807.6 / 808.6 |
| **4** | 27.33% | 28.19% | 516.7 / 513.6 | 1343.8 / 1344.5 | 829.1 / 832.6 |
| **5** | 19.95% | 26.21% | 606.0 / 597.4 | 1470.3 / 1460.5 | 869.2 / 868.0 |
| **6** | 9.19% | 14.33% | 652.2 / 640.4 | 1553.3 / 1553.6 | 913.8 / 924.1 |

### Decode 核心结论（直接纠正多个先验假设）
1. **CPU 从 `m = 1` 起就在关键路径上，NPU 几乎没有剩余隐藏窗口**：`m` 从 0→1→2→3→4，`sync` 每增 1 个 miss 涨 ~90–100 μs，`layer_period` 同步涨 **~95–100 μs**，`gap` 保持平坦（~800 μs）。这意味着**CPU 侧每省下 1 ms 几乎 1:1 转化为实打实的 TPOT 下降**。
2. **0-miss 全命中层目前极少（仅 0.48%–1.03%）**：基线下 0-miss 白耗仅 **0.035–0.067 ms/token**，单独做 0-miss 短路在基线收益微弱；真正的大头是**所有 43 层都要付的 5.6–5.8 ms/token 桥接/回调/调度/归约开销**（含每层 `m=0` 也要耗 151–172 μs！）以及**层间 43 次 Python GIL 进出成本**。
3. **精准标定了 Strata 成本准入公式**：
   - 每减少 1 次 CPU 专家 miss，直接节省 **~98 μs** 关键路径壁钟时间（反推 `residency-ablation` 中 `f` 组命中率 +19–21pp ≈ 少 1.15 miss/层 → `1.15 × 98 μs × 43 ≈ 4.8 ms`，与实测 `f` 提速 **4.56 ms** 误差 <6%，完全自洽！）。
   - 搬运 1 个已准备的 W8A8-NZ 专家（~25.2 MiB）若未异步隐藏，H2D 约需 **~1,250 μs**，同步换入至少需要 **≥13 次净额外命中**才回本；只有结合**异步流重叠 H2D + prefill runner-up 留存（避开 decode 期 NPU 转换）**，把未隐藏成本压到 100–200 μs 以内，在线准入门槛才能降到 **2–3 次净命中**。
4. **逐层命中率差异极大**：1024 各层命中率分布在 **17.8%–58.7%**（Layer 0 仅 17.8%），4096 分布在 **8.4%–49.3%**；后续在线驻留可优先保护/聚焦高收益层。

---

## 4. 根据 Step 0 实测更新的源码贡献优先级

| 排序 | 优化方向 | 实测目标池大小 | 源码落点 | 预期端到端收益 |
|---:|---|---:|---|---|
| **1（TTFT 最大红利）** | **Streaming Prefill：融合 `rearrange+transpose` 进 AscendC 核 + 独立流异步 H2D 流水线** | **11.5–13.9 s**（占 TTFT 59%–71%） | `kt-kernel/tools/ascendc_mxfp4/mxfp4_fused_kernel.cpp`、`mxfp4_fused_op.py`、SGLang `kt_stream_prefill.py` | TTFT 有望从 ~19.5s 压到 **8–11s**（**1.8×–2.4×** 提速） |
| **2（Decode 底座 + Strata 前置）** | **纯 C++ Ascend Graph Host Callback + 精简 `TP_MOE_Common` 调度/归约 + 原生路由计数** | **5.6–5.8 ms/tok** + 层间 Python GIL 进出 | `kt-kernel/cpu_backend/ascend_callback_worker.cpp`、`ext_bindings.cpp`、`moe-tp.hpp`、SGLang `kt_ep_wrapper.py` | Decode 直接省 **4–6+ ms/tok**（~7%–11%），同时为 Strata 提供 **0 ms** 原生观察 |
| **3（Decode 普适算力）** | **Kunpeng 920 ARM64 NEON MXFP4 多行点积（`nrc=2/4`）+ 融合 `gate`/`up` + 消除 `tp2` NUMA 尾延迟** | **15.1–16.5 ms/tok**（占 TPOT 27%–28%） | `kt-kernel/third_party_patches/llama.cpp/0001-ggml-mxfp4-type.patch`、`operators/llamafile/moe.hpp` | CPU 核提速 30%–50% 可直接省 **4.5–8 ms/tok**（~8%–14%），全场景通用 |
| **4（Strata 通用在线驻留）** | **基于 ~98 μs/miss 标定模型的时间成本准入 + prefill runner-up 留存 + 逐层事件异步 H2D** | 随命中率提升每 +10pp 约 **~2.5 ms/tok** | SGLang `kt_stream_prefill.py` / `kt_ep_wrapper.py` + 方向 2 原生计数器 | 在未知请求、多轮对话与长解码上再叠加 **3–6 ms/tok**，且避免冷转换拖慢 |

---

## 5. 核验与复算

- **证据完整性**：`artifact-manifest.json` 共 80 项文件 SHA-256 全部匹配（`bad=0`）；4 项实际部署源码与 `candidate.json` 逐一匹配。
- **功能与等价性**：`clean` 与 `profile` 各 2 条短功能观察（`arithmetic`、`sorting`）4/4 通过；6 对 1000 输出长请求 `output_ids` 逐位一致。
- **清理与资源**：本轮容器全部退出、NPU 2 空闲、18082 释放、原服务 `dsv4-kt-20261104` 保持停止、NPU 5 旁路容器（`spec36-20261127-1553-dspark-k7-a`）未被停止。
- **复算命令**：
  ```powershell
  python -X utf8 reports/2026-11-27-taishan-step0-critical-path/analyze_results.py reports/2026-11-27-taishan-step0-critical-path/runs/step0-20261127-210434-first
  ```
