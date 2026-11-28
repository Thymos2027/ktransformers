# DeepSeek-V4-Flash（KT-Kernel + SGLang / Ascend 910B + Kunpeng 920）源码级性能优化路线图

更新：2026-11-27（北京时间）。执行状态见[研究状态](RESEARCH_STATUS.md)，实验验收口径见[研究计划](RESEARCH_PLAN.md)，已核验成果见[阶段成果](RESEARCH_OUTCOMES.md)。

## 1. 目标与核心判断

目标是在不改变硬件条件（双路鲲鹏 920 / 128 核 / 4 NUMA / 502 GiB RAM + 2× Ascend 910B4-1 64 GiB）和正确性/可复现边界的前提下，通过**可向上游贡献的源码级改动**，系统性压低 DeepSeek-V4-Flash 的 **Decode TPOT** 与 **Streaming Prefill TTFT**。

既有实验（[驻留对照](2026-11-27-taishan-residency-ablation/REVIEW.md)、[Prefill 复用](2026-11-27-taishan-prefill-resident-reuse/REVIEW.md)、[教程基准](2026-11-26-taishan-tutorial-benchmark/REVIEW.md)）已给出两条关键约束：

1. **单靠单卡 `K=32` 的专家放置无法吃掉全部瓶颈**：同提示校准固定集合（`f`）把命中率从 38.71%/31.83% 提到 57.93%/52.78%（+19–21 个百分点，CPU 路由次数少约 31%），decode 提速约 8.5%（TPOT 降约 4.6 ms，从 ~57.3 ms 到 ~52.7 ms）。这意味着当前 ~57 ms/token 中仍有大量**固定每层往返开销**、**CPU 计算/同步效率开销**以及 **NPU 侧开销**。
2. **在 910B 上复现 Strata 式动态驻留必须先打通底座**：
   - CPU 权重是 `MXFP4` GGUF，NPU 常驻槽要 `W8A8 FRACTAL_NZ`；在线冷转换占用 NPU 算力，必须与有界主存缓存或 prefill 留存配合。
   - 当前每层即使 6 个专家全部命中 NPU（0-miss），CPU 路径仍会触发 Python GIL 回调、4 NUMA 重复量化输入、线程池清零和归约；不解决底座开销，提高命中率的边际收益会被严重稀释。

因此，后续源码贡献按 **Step 0 → 方向 1 → 方向 2 / 方向 3 → 方向 4** 推进，所有改动以实测关键路径数据驱动，不盲目堆开关。

---

## 2. 分阶段路线图

### Step 0：关键路径耗时饼图诊断（已完成并验收）

- **实验报告**：[2026-11-27-taishan-step0-critical-path/REVIEW.md](2026-11-27-taishan-step0-critical-path/REVIEW.md)（run：`step0-20261127-210434-first`，8 正式 + 4 预热，6,000 个输出 token IDs 与零插桩对照逐位一致，80 项证据和 4 源码 SHA 通过）
- **实测核心发现（直接修正原假设）**：
  - **Streaming Prefill（~19.3–19.9 s clean）**：真正计算（`gmm_compute` 1.2%–1.9% + `non_moe` 1.7%–3.1%）不足 **5%**；**超过 93% 耗在权重搬运与转换**：`h2d` **6.8–7.0 s (34.5%)**、`ascendc_kernel` **4.68 s (23.0%–23.9%)**、`post_rearrange_transpose`（`cat + to(fp16) + transpose + contiguous + to(int8)`）**4.65–4.67 s (23.0%–23.7%)**、`format_cast_nz_copy` **2.26 s (11.1%–11.5%)**。GGUF 预取已几乎完全隐藏（仅 0.6%）。
  - **Decode（56.48 / 58.17 ms clean）**：
    - **CPU MoE 纯计算（`kt-kernel` C++ `max_tp`）**：**15.14 / 16.45 ms (26.8% / 28.3%)**，其中 `gateup` 占 **9.45 / 10.26 ms**、`down` 占 **4.78 / 5.25 ms**、`quant` 仅 **0.39 ms**（不是瓶颈）；Socket 1 `tp2` 比 `tp0` 慢 **1.12 / 1.19 ms/token**（NUMA 尾延迟）。
    - **CPU 回调桥接与调度（`sync − max_tp`）**：**5.61 / 5.77 ms (9.9%)**，即使 `m=0` 层也耗 151–172 μs；且回调内纯 Python observer 自身就吃掉 **3.15–3.30 ms/token**。
    - **非回调段（`clean TPOT − sync`）**：**35.73 / 35.95 ms (63.3% / 61.8%)**，含跨 token 间隔 **4.47 / 4.50 ms** 及 42 层层间约 **31.3–31.5 ms（~745 μs/层）**。
    - **NPU 隐藏与 0-miss**：从 `m = 1` 起 CPU 即处于关键路径，每减少 1 次 CPU miss 直接省 **~98 μs**（与此前 `f` 组实测提速误差 <6%）；但基线 0-miss 层仅占 **0.48%–1.03%**（浪费仅 0.04–0.07 ms），并非基线主要瓶颈。
- **据此微调的执行优先级**：
  1. **Prefill 大红利（独立可并行推进）**：融合 `rearrange+transpose`（乃至 NZ）进 `mxfp4_fused_kernel.cpp` + 独立流异步 H2D 流水线（目标池 11.5–13.9 s）。
  2. **方向 1（Decode 底座）**：重心聚焦**纯 C++ NPU Graph 回调（消 GIL）+ 精简 `TP_MOE_Common` 提交/同步/归约 + 零开销原生路由计数**（目标池 5.6–5.8 ms + 层间 GIL 进出）；去重复量化（0.39 ms）与 0-miss 短路（0.05 ms）降为顺手清理项。
  3. **方向 2（Decode CPU 核）**：重心直打 **`gateup`（9.5–10.3 ms）+ `down`（4.8–5.3 ms）** 的 ARM64 NEON 多行点积 + 融合 gate/up + 消除 `tp2` NUMA straggler（目标池 15.1–16.5 ms）。
  4. **方向 3（Strata 通用在线驻留）**：采用实测 **~98 μs/miss** 成本模型，配合方向 1 原生计数、prefill runner-up 留存与异步 H2D，将换入回本门槛从同步 ≥13 次净命中压到异步 2–3 次净命中。

---

### 方向 1：CPU-NPU 桥接与快路径底座优化（高确定性、Strata 前置）

- **目标源码**：
  - `kt-kernel/cpu_backend/ascend_callback_worker.cpp`、`kt-kernel/ext_bindings.cpp`、`kt-kernel/python/experts_base.py`
  - `kt-kernel/operators/moe-tp.hpp`、`kt-kernel/operators/llamafile/moe.hpp`
  - SGLang `python/sglang/srt/layers/moe/kt_ep_wrapper.py`
- **具体改造**：
  1. **纯 C++ NPU Graph Host Callback**：将 decode graph 每层回调直接绑定到 C++ `forward` 入口，消除每 token 43 次 Python GIL 争抢、`KExpertsCPUBuffer.get_buffer` 字典查询与 pybind 对象构造。
  2. **0-miss 全命中层入口短路**：在 `TP_MOE_Common::forward` 逻辑入口先检查 `k` 个专家是否全部命中 `gpu_experts_mask`；若全命中，直接清零输出并返回，**跳过 `do_numa_job`、跳过 4 NUMA 输入量化、跳过线程池唤醒和 `merge_results`**。
  3. **消除 4 NUMA 重复输入量化**：在 `TP_MOE_Common::forward`（或统一准备阶段）只做一次 `bf16 → fp32 → Q8_0` 量化，共享给 4 个 NUMA 分片。
  4. **零开销原生路由计数器**：在 `TP_MOE_Common::forward` 逻辑入口（4 NUMA 分发前）做每层 256 槽原子/单线程累计，按窗口批量导出给 Python 策略层，彻底消除 [驻留对照](2026-11-27-taishan-residency-ablation/REVIEW.md) 中约 1 ms/token 的 Python 观察开销，同时避免 4 个 NUMA 池重复计数。
- **验收**：输出 IDs / 数值与基线一致（或严格可核对），端到端 TPOT 稳定下降，且为方向 3 提供零额外开销的观察和 0-miss 放大器。

---

### 方向 2：Kunpeng 920 ARM64 MXFP4 内核与并行调度优化（全负载普适收益）

- **目标源码**：
  - `kt-kernel/third_party_patches/llama.cpp/0001-ggml-mxfp4-type.patch`（`ggml_vec_dot_mxfp4_q8_0`）
  - `kt-kernel/operators/llamafile/moe.hpp`、`kt-kernel/operators/common.hpp`、`kt-kernel/cpu_backend/worker_pool.cpp`
- **具体改造（依据 Step 0 中 `quant`/`gateup`/`down` 占比微调）**：
  1. **多行 NEON MXFP4×Q8_0 点积（`nrc=2/4`）**：当前仅 `nrc=1` 逐行计算，每行重读 `Q8_0` 激活；改为多行并行加载激活并复用寄存器，配合无分支 E8M0 转 FP32（消除内循环 `if (x < 2)` 分支与冗余标量乘法）与更优预取距离。
  2. **融合 `gate`/`up` 激活访问与块大小调优**：当前 `m_block=4` 粒度偏细、任务数多，且 `gate_proj` 与 `up_proj` 各自独立调用 `llamafile_sgemm`；评估更大 `m_block`（如 8/16/32）和同块内复用输入向量，减少线程同步与调度开销。
  3. **NUMA 放置与线程数/池数对照**：结合 [教程基准](2026-11-26-taishan-tutorial-benchmark/REVIEW.md) 遗留假设，系统对照 32/1、64/2、96/4 与权重/进程 NUMA 绑定，消除跨 NUMA 带宽退化与运行间漂移。
- **优势**：不依赖特定 prompt、不占额外 HBM、冷启动即生效，对短/长/多轮全场景有效，属于 `kt-kernel` 核心上游 PR 级贡献。

---

### 方向 3：Strata 风格通用在线专家驻留（面向未知请求、长解码与多轮对话）

- **详细执行方案**：见 [2026-11-27-taishan-generic-residency/README.md](2026-11-27-taishan-generic-residency/README.md)
- **在方向 1 底座上的分步落地**：
  1. **去 profile 完整生命周期**：以当前请求 prefill top-K 初始化 decode，移除 `placement-plan.json`、长度查表和历史 42.73 GiB 预备缓存；短输入统一正常初始化。
  2. **时间成本准入闭环（同步安全版）**：读取方向 1 的原生窗口路由统计，基于 Step 0 标定的“单专家 CPU 关键路径节省时间 vs 准备/H2D/发布成本”决定是否换入；引入滞回、最短驻留期与冷却，允许整窗口 0 换入。
  3. **冷准备成本最小化与有界缓存**：利用 streaming prefill 已经转好全层 256 专家 W8A8-NZ 的机会，评估按字节有界地 D2H 留存 runner-up 候选（如 rank 33–64）或自然暖机 LRU 缓存，避免在 decode 阶段抢占 NPU 做 MXFP4→NZ 转换（所有额外 D2H 与 TTFT 均如实计入总耗时）。
  4. **安全异步化（借鉴 Strata + vLLM-Ascend PR #18604）**：同步闭环验证净收益后，引入独立传输流 + 逐层完成事件 + 槽版本保护，做到未就绪直接回退 CPU、旧读者读完再覆盖、复制完成再原子一致发布 CPU mask 与 NPU `logical_to_gpu_index`，且保持 NPU graph 捕获地址不变。
- **验收负载升级**：除冻结单轮长请求外，纳入**未参与调参的多任务请求、同长度不同内容请求、以及多轮/主题切换与 2K–4K 长输出**，分别报告首个请求冷成本与自然暖成本。

---

### 方向 4：Streaming Prefill 固定 ~20s 压缩（第一阶段已完成并验收）与双卡热专家扩展

- **Streaming Prefill v2 优化（已完成 ABBA 验收）**：见 [2026-11-27-taishan-prefill-opt/REVIEW.md](2026-11-27-taishan-prefill-opt/REVIEW.md)（run：`prefill-opt-20261127-225945-v2-nz`）。
  - 发现并消除原实现 `reserve_slot_depool`（ND 槽）与 `npu_format_cast(29) + copy_` 导致的 `ND → FRACTAL_NZ → ND` 无效往返；
  - 实现 Direct-Contiguous-`FRACTAL_NZ` 融合 AscendC 核（`mxfp4_fused_blk_nz`，4 KB 连续写直出 `FRACTAL_NZ` 槽位）+ 独立流 32-expert 双缓冲异步 H2D 流水线；
  - **硬件门禁**：Layer 0 全 256 专家 6.44 GB 100% 逐字节一致，`gmm_max_abs = 0.0`，单层 `454.6 → 298.1 ms`（**1.525×**）；
  - **ABBA 端到端实测**（全部 52 条请求输出 IDs 逐位一致，正反两次均改善）：1K/4K/7K TTFT 从 **19.70 / 20.12 / 20.55 s 降至 14.74 / 15.29 / 15.70 s（−23.6% 至 −25.2%，1.31–1.34×）**；顺带大幅缓解 streaming 后解码退化（64 输出 TPOT 降 7.6–10.1 ms，4096→1000 长解码 TPOT 降 **2.85 ms / +4.9%**，总耗时少 **7.44 s / −9.2%**），请求后 HBM 少 ~570 MB。
  - **后续可选（Prefill v3）**：精简 `mxfp4_fused_fast.cpp` 内循环冗余 `PipeBarrier<PIPE_V>()` 并增大条带，继续逼近 ~160 ms/层 PCIe H2D 下限（TTFT ~10–11 s），并补齐 1K–2K streaming 切换边界。
- **双卡 910B（128 GiB HBM）利用**：
  - 此前 TP2/K64 和静态 EP2/K32+32 均受限于静态 0–63 前缀专家或通信开销；若单卡优化见顶，再评估 **EP2 动态热专家（两卡各放 32 个不同的热专家，合计 64 热专家）**，将常驻覆盖率推向更高区间。

---

## 3. 共同工程与验收红线

1. **先证据后优化**：每次只改单一主要变量，保留独立对照、交替加载顺序、完整原始输出 IDs、源码 SHA-256 与远端清理核验。
2. **共享宿主机透明记录**：`taishan` NPU2 隔离运行、不触碰 NPU5 旁路任务与原服务停服状态；所有实验复用温控/风扇监控保护（≥90°C 持续 10 秒停止），不擅自修改既有温控服务。
3. **不夸大边界**：诊断轮（带计时/路由采集）结果不冒充正式性能成绩；自由生成对比同时记录输出分叉与短功能观察，独立任务质量另行验收。
