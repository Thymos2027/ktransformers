# 项目一第 3 条：双卡并行与 MTP 优化 —— 面试速通手册

> **先定心**：简历第 3 条写的**每一个词、每一个数字、每一个 PR 号**，在仓库里都有严丝合缝的实机报告和 C++/Python 源码支撑（详见 [PROJECT1_INTERVIEW_SOURCEBOOK.md](PROJECT1_INTERVIEW_SOURCEBOOK.md) 与 [RESEARCH_OUTCOMES.md](reports/RESEARCH_OUTCOMES.md)）。
> 第 3 条本质上只讲了**两件事**：**前半句解决「双卡怎么摆、高并发吞吐怎么拉满（`88.3 token/s`）」**；**后半句解决「单请求延迟怎么借双卡显存上 MTP 并连砍三刀瓶颈（`24.3 → 33.17 token/s, +36.5%`）」**。

---

## 一、1 分钟口述主线（面试官让你讲第 3 条时，直接按这三段说）

1. **为什么上双卡 & 拓扑选型（对应前半句 `88.3 token/s`）**：
   “前两条把单卡 PCIe 搬运和单核 DDR4 带宽都推到硬件屋顶线（90%+）后，单卡 64 GiB 显存成了死限制——每层 256 个专家只能常驻 28~32 个，且压缩 KV 池（`c128`）页数不够支撑高并发。上双卡（128 GiB）后，我们同底座横评了 **TP2、EP2 和双 Socket 硬隔离 DP2**，发现 **TP2 + 每层常驻 64 个专家** 全线最优；同时扫描鲲鹏 128 核 4-NUMA 线程预算，定位到吃满 128 核会触发忙等自旋屏障抢占雪崩，锁定 **96 线程（每 NUMA 算 24 核、留 8 核）** 为最优配置，最终在 **16 并发下激活批处理专家路径，聚合 Decode 吞吐达到 `88.3 token/s`**（比硬隔离 DP2 快 21.7%）。”
2. **借双卡显存适配原生 MTP（对应 `SGLang #54421`）**：
   “并发吞吐上去后，单请求（`B=1`）Decode 约 `24.3 token/s`（~41 ms/tok），Profiling 发现 CPU MoE 只占 28%，大头是固定的 NPU Attention 和 86 次跨 Socket PCIe AllReduce，单步串行很难再压，最适合用投机解码一次生成多个 token 摊薄。我们利用双卡多出来的显存余量，修复了 SGLang 误把草稿层卸载到 CPU 的作用域隔离问题（`#54421`），让原生 1 层 `mtp.0` 的 **256 个 W8A8 专家全量直驻双卡 NPU**（每卡仅增 ~3.8 GiB），选定 2 步投机（MTP2，平均接受长度 ~2.31），先把速度拉到 ~28.2 token/s。”
3. **算子饼图驱动的 Decode 三连发（对应 `#2317`、`#57063` 与 `33.17 token/s`）**：
   “接着我们抓取了 NPU 算子级时间线饼图，针对 MTP2 周期里暴露的前三大空洞连做三项零额外显存、100% Bit-Exact 的优化：① 把原本串行在 Router 前的**共享专家移入 CPU MoE 等待窗口并行执行**；② 针对 MTP 校验步一次算 3 个 token 且高度命中同一专家的特点，写了 **多 token 共享权重的 ARM NEON 微核（`KTransformers #2317`）**，避免重复从 DDR4 读权重；③ 消除了 SGLang 图回放间 1,422 个碎算子里的 **2 次隐式整卡同步与 128 倍过度索引（`SGLang #57063`）**。三项叠加把 `4K` 输入下的 Decode 速度从双卡非投机基线 **`24.3` 提升到 `33.17 token/s`（`+36.5%`）**，TPOT 压到 `30 ms` 以内。”

---

## 二、简历原文逐词拆解（7 个技术点全对应）

```mermaid
flowchart LR
    A["双卡 2x64 GiB + 128核 4-NUMA"] --> B["前半句：拓扑与并发吞吐"]
    A --> C["后半句：MTP 与单流极致加速"]
    B --> B1["1. TP2 vs EP2 vs DP2 横评"]
    B1 --> B2["2. NUMA 96线程调优 (避开128核抢占悬崖)"]
    B2 --> B3["3. K=64常驻 + B=16聚合吞吐 88.3 tok/s"]
    C --> C1["4. 显存余量全驻留 mtp.0 (SGLang #54421)"]
    C1 --> C2["5. 共享专家与 CPU 专家重叠"]
    C2 --> C3["6. 多 token 共享权重 NEON 核 (KT #2317)"]
    C3 --> C4["7. 图回放元数据零同步 (SGLang #57063)"]
    C4 --> C5["4K Decode: 24.3 -> 33.17 tok/s (+36.5%)"]
```

### 前半句：双卡并行拓扑与 16 并发 `88.3 token/s`

| 简历关键词 | 到底做了什么（人话原理） | 关键数据支撑 |
| :--- | :--- | :--- |
| **对比 TP2 / EP2 / DP2 部署拓扑** | 在同一套全栈底座上实机对比三种双卡方案：<br>• **TP2（最终采用）**：Attention TP2 + MoE TP2（常驻专家中间维 `I=2048→1024` 切半），Rank 0 算 CPU 专家并跳过 Rank 1 无效零加法，经 AllReduce 汇总。<br>• **EP2（淘汰）**：每卡放 32 个互斥完整专家（共 64 个）。无 AllToAll 时非本卡专家用 `weight=0` 占位，两卡仍按完整 `I=2048` 算全部 `M×6` 行，导致 NPU `dev_gmm` 反慢 `+490 ms`，Decode 全线慢 `2%~9%`。<br>• **DP2（淘汰）**：早期不隔离起双实例会因 CPU 抢占暴跌到 `0.18×`（`2.44 tok/s`）；改为双 Socket 绑核硬隔离后，`B=2` 虽快，但每卡只能放 `K=28` 个专家、Prefill 搬运量翻倍，且 `B=16` 时单卡仅分到 `qlen=8` 无法触发批处理核。 | `B=8` 聚合 Decode：<br>`TP2 (63.5)` > `EP2 (61.6)` > `DP2 (59.5)`（c80 同口径）；<br>`B=16` 聚合 Decode：<br>**`TP2 (88.30)` vs `DP2 (72.56)`（`+21.7%`）**（详见 [定版验收报告](reports/2026-12-01-taishan-tp2-c96-finalization/REVIEW.md)） |
| **调优 NUMA 线程配置** | 双路鲲鹏 920 共 **128 物理核 = 4 NUMA × 32 核**，CPU 专家按 4 个 NUMA 沿中间维切分（`I_local=512`）本地访存。单变量扫描 `--kt-cpuinfer` `80 / 96 / 112 / 128`：<br>• **`96`（每 NUMA 24 核计算 + 预留 8 核）达峰值**：`STREAM` 实测 24 核纯读已达 `66.5 GB/s/NUMA`（扩到 32 核仅 `+8%`，内存控制器已饱和）。<br>• **`128`（预留 0 核）发生雪崩**：`WorkerPool`（[worker_pool.cpp](kt-kernel/cpu_backend/worker_pool.cpp)）严格单核绑定且空闲 50 ms 内持续 `yield` 忙等自旋（Decode 层间隔仅 1~3 ms 永不休眠），0 预留核导致 SGLang/HCCL/ACL 回调线程抢占 worker，在全屏障 `wait()` 处引发护航延迟，吞吐暴跌 **6×~14×**。 | `kt-cpuinfer=96`：`1K/4K` 稳态 `23.5 tok/s`，CPU PSI 仅 `0.25%`；<br>`kt-cpuinfer=128`：暴跌至 **`1.69 / 1.72 tok/s`**，PSI 飙升 10 倍（详见 [线程扫描报告](reports/2026-11-30-taishan-tp2-cpuinfer-sweep/REVIEW.md)） |
| **每层 64 个常驻专家 & 16 并发 `88.3 token/s`** | 双卡 HBM 翻倍且 TP2 权重切半后，每层常驻专家从单卡 `K=28/32` 翻倍到 **`K=64`（覆盖 25% 专家）**；同时将 DeepSeek-V4 按 128 槽分页的 `c128` 压缩 KV 池配到 `2304` 槽（18 页 ≥ 16 并发），保证 `B=16` 全程 100% 命中 NPU Graph（`graphF=0`），且 `qlen=16 >= group_min_len(10)` 激活 CPU `forward_many` 批处理路径。 | `16×1024→512` 并发：<br>聚合 Decode **`88.30 token/s`**（服务端 `89.36`，端到端 `66.72`），每卡仍留 `~2.0 GiB` 余量；108 题质量门禁无精度退化 |

---

### 后半句：原生 MTP 适配 + Decode 三连发（`24.3 → 33.17 token/s, +36.5%`）

先看**这一串数字是怎么一步步涨上去的**（全部对齐 `B=1, 4K 输入 → 1000 输出` 同口径实测，全程 0 额外优化显存、MTP2 内 100% Bit-Exact）：

| 递进阶段 | `B=1 (4K→1000)` 全请求 Decode | 稳态 `s400` (`4K`) | `B=1 (1K→1000)` Decode / TPOT | 解决的核心瓶颈 |
| :--- | :---: | :---: | :---: | :--- |
| **0. 双卡非投机基线**（TP2 / K64 / c96 + D1+D2） | **`24.30 tok/s`** (`24.296`) | `24.22 tok/s` | `24.45 tok/s` (`40.91 ms`) | CPU MoE 仅占 28%，受限于 ~28 ms NPU+HCCL 固定开销 |
| **1. 适配原生 `mtp.0`（2 步投机 MTP2）**（`SGLang #54421`） | `28.20 tok/s` | `28.48 tok/s` | `28.76 tok/s` (`34.77 ms`) | 1 次校验平均接受 **`2.31` 个 token**，摊薄主模型固定开销 |
| **2. + 共享专家与 CPU 专家重叠**（[重叠报告](reports/2026-12-09-taishan-shared-overlap/REVIEW.md)） | `29.03 tok/s` *(单开非投机为 `25.88`)* | `29.58 tok/s` | `29.69 tok/s` (`33.68 ms`) | 消除 43 层 `Shared Experts` 在发 CPU 任务前的串行空转 |
| **3. + 多 token 共享权重 NEON 核**（`KT #2317`，[微核报告](reports/2026-12-09-taishan-neon-smallbatch-mxfp4/REVIEW.md)） | `31.10 tok/s` | `31.87 tok/s` | `31.50 tok/s` (`31.75 ms`) | 解决 MTP2 `verify (qlen=3)` 重复读 3 遍 DDR4 专家权重 |
| **4. + 图回放元数据零同步**（`SGLang #57063`，[元数据报告](reports/2026-12-09-taishan-dsv4-fast-graph-meta/REVIEW.md)） | **`33.17 tok/s`（`+36.5%`）** | **`33.94 tok/s`** | **`33.66 tok/s`（`29.71 ms`）** | 消除 `draft/verify` 间 2 次 `aclnnNonzeroV2` 整卡同步与死算子 |

*(算术校验：`(33.17 - 24.296) / 24.296 = +36.52%`，即简历上的 **由 24.3 提升至 33.17 token/s（+36.5%）**！)*

---

## 三、面试官必考的 7 道深挖追问（附标准高分回答）

### 追问 1：为什么原生 MTP 在单卡开不了，双卡就能开？`SGLang #54421` 修了什么？为什么选 2 步而不是 3 步？
- **显存账**：DeepSeek-V4-Flash 权重自带 1 层原生 `mtp.0` 草稿层（含 256 个路由专家）。单卡 64 GiB 连主模型 KV 池都很紧；双卡 TP2 下每卡有 ~11 GiB 余量，正好把 `mtp.0` 的 **全部 256 个 W8A8 专家直驻双卡 HBM**（每卡仅占 `3.6~3.9 GiB`，仍留 `~8 GiB/卡` 余量），这样草稿生成完全在 NPU 图内跑，单步 draft 只要 ~6 ms，不碰慢速 CPU。
- **`SGLang #54421` 修了什么**：SGLang 原版 `create_kt_config_from_server_args()` 只要检测到配了 `--kt-weight-path`，就会无脑给所有 MoE 层套上 KTransformers CPU 卸载包装器；构建 `mtp.0`（`layer_id=0`）时没检查 `in_speculative_scope`，误去加载主模型第 0 层 GGUF 导致冲突崩溃。我们在草稿作用域内直接返回 `None` 跳过 KT 卸载（本地同时补齐了 `deepseek_v4.py` 的 `mtp.0.*` 权重前缀映射避免 BF16 注意力被误量化）。
- **为什么选 `steps=2`（MTP2）**：只有 1 层原生 `mtp.0` 权重做自回归草稿。实测 `steps=1` 平均接受 `1.79~1.83` token；**`steps=2` 平均接受 `2.24~2.31` token，达到峰值甜点**；`steps=3` 第 3 步草稿准确率边际塌陷（`4K` 接受长度反降到 `2.27`），却多付 1 次 draft 和 33% 的 verify 开销，导致反慢 `-2.7%`。此外高并发（如 `B=8`）CPU MoE 成为瓶颈，通过 `--speculative-adaptive` 自动降回 `steps=0`。

### 追问 2：SGLang 这么成熟的开源框架，为什么 `#54421` 这种草稿层没隔离的 Bug 之前社区没人修？
- **三个正交条件的交叉盲区（Feature Interaction Bug）**（详见 [PR_DRAFT_SGLANG_KT_SPEC_GUARD.md](reports/2026-12-01-taishan-3a-mtp-acceptance/PR_DRAFT_SGLANG_KT_SPEC_GUARD.md)）：
  1. **模块独立演进未对齐**：开发投机解码 `draft_model_build_scope()` 的团队在全 GPU 集群测，不开 `--kt-weight-path`；早先接入 `kt_ep_wrapper.py` 的团队在单卡无投机下测，没去读后来新增的 `in_speculative_scope` 标记。
  2. **草稿层自身也是 MoE（`layer_id=0`）才触发**：普通稠密小草稿模型不初始化 `FusedMoE`；DeepSeek-V4-Flash 的 `mtp.0` 自身也是 256 专家 MoE 且独立从 `layer_id=0` 编号，才会被误绑到主模型第 0 层的 CPU GGUF 上。
  3. **硬件与收益的“真空地带”**：8 卡集群全放显存不用 KT；单卡 KT 用户既掏不出额外 ~4 GiB 显存全驻留 `mtp.0`，且没做多 token NEON 核优化前 CPU 校验 `qlen=3` 反而负收益。**只有打通双卡 TP2 释放出显存余量并压低 CPU 多 token 耗时后，“主模型异构卸载 + 草稿层全驻留 NPU”才首次具备正收益**，我们作为第一个打通该组合的人自然第一个踩到并给上游提了 `#54421`（主动讲时把它定位为打通链路的作用域隔离适配 Enabler，重头戏放在后面三项性能优化）。

### 追问 3：“共享专家与 CPU 专家重叠”具体是怎么重叠的？开了几个 Stream？会不会和常驻专家抢 NPU 算力？
```mermaid
flowchart LR
    subgraph Before["优化前：单层串行阻塞"]
        direction LR
        S1["主流: Shared Experts (63us)"] --> R1["主流: Router"] --> C1["侧流: 发起 CPU MoE"]
        R1 --> N1["主流: NPU K=64 MoE (117us)"] --> W1["主流: 空等 CPU 完成 (180us)"]
    end
    subgraph After["优化后：零额外流隐藏进等待窗"]
        direction LR
        R2["主流: Router"] --> C2["侧流: 立刻发起 CPU MoE"]
        R2 --> S2["主流: Shared Experts (63us)"] --> N2["主流: NPU K=64 MoE (117us)"] --> W2["主流: 等待大幅缩短"]
    end
```
- **标准回答**：“先抓 NPU Graph 算子时间线发现，`Shared Experts`（每层 `62.8 μs`，43 层 `2.67 ms`）和 Router 的输入都是同一个 `hidden_states`，原代码却先在主流行算完 `Shared Experts`，再算 Router、再往 `side_stream` 发 CPU MoE 任务，导致后面主流行算完 NPU 常驻专家后有 33/43 层在干等 CPU 返回。
- 我们只改了约 25 行代码：在 `deepseek_v2.py` 把 `_forward_shared_experts` 延后，挂成回调传进 `kt_ep_wrapper.py`，在**刚刚发起 `side_stream` CPU MoE 之后、NPU 专家原地修改张量之前**，直接在主流行上执行。
- 这样做有**四个零成本优势**：① **零新增 NPU Stream**；② **零新增 Event 同步**；③ **零 `.clone()` 显存拷贝**；④ **零 AI Core 争抢**（主流行内部依然是 Shared Experts → NPU K=64 MoE 顺序执行，并行的是鲲鹏 CPU 上的路由专家！），非投机直接省掉 `2.5 ms/tok`（接近理论上限 `2.67 ms`），且加法顺序不变，100% Bit-Exact。”

### 追问 4（必考联动题！）：第 3 条的“多 token 共享权重 NEON 内核（`#2317`）”和第 2 条的“四行 NEON 内核（`#2296`）”有什么区别？为什么还要再写一个？
- **痛点场景不同**：第 2 条针对的是非投机单请求 `qlen=1`（一次只来 1 个 token）；但上了 **MTP2 之后**，哪怕单请求 `B=1`，每次 `verify` 校验步也要同时算 **3 个 token（`qlen=3`）**，`B=2` 是 `qlen=6`，`B=4` 是 `qlen=12`。
- **旧路径为什么慢**：原代码 `qlen < group_min_len(10)` 会循环调 `qlen` 次单 token `forward_one`。但在 MTP 投机树下，这 3~6 个候选 token 语义紧邻，**高度命中同一批 CPU 专家**（复用度 2~4 倍），循环调 `forward_one` 会把**同一个专家的 MXFP4 权重从 DDR4 重复读入并查表解包 3 遍**！而旧的 `forward_many` 既没 ARM64 NEON 快核，又硬编码 `m_block=256` 导致任务太少、24 核饥饿，在 `qlen < 12` 反而更慢。
- **寄存器预算花法不同（最硬核加分点）**：AArch64 一共只有 **32 个 128-bit NEON 寄存器**，且为了保证 **0-ULP Bit-Exact**，每次展开 2 个 block 每组输出必须保留 `s_0, s_1` 两个累加器：
  - `qlen=1` 时（`#2296` `gemv4`）：激活只有 ~4 KB 全在 L1D，所以用 **4 行权重 × 1 个 token**（8 个累加器，常驻 16/32 寄存器）复用激活。
  - `qlen >= 2` 时（`#2317` [moe.hpp](kt-kernel/operators/llamafile/moe.hpp#L216-L315)）：读 DDR4 权重比读 L1D 激活贵得多！所以我们先在 `forward_small_batch_mxfp4_neon`（[moe.hpp](kt-kernel/operators/llamafile/moe.hpp#L1709-L1790)）里**按专家 ID 分组去重**，再把寄存器花在 Token 维度——`M=2..4` 用 **`2 行权重 × M 个 token`**（`gemm2x2 / 2x3 / 2x4`，峰值 ≤24/32 寄存器零溢出），`M=5..8` 用 **`1 行权重 × M 个 token`**（`gemm1xM`）。**MXFP4 权重只从 DDR4 读 1 次、`vqtbl1q_s8` 解包 1 次，直接和 M 个 token 的 `Q8_0` 激活做 `vdotq_s32` 点积**！
- **惊艳副产物**：不仅把 `B=1` 拉高了 `+2 tok/s`，还把 `B=4` 下 MTP2 的吞吐从退化态 `45.1` 暴拉 **+43.4%** 到 **`64.62 tok/s`**，把 MTP2 的正收益并发区间直接从 `B=2` 拓宽到了 `B=4`！

### 追问 5：既然已经开了 NPU Graph，为什么回放时还会有同步开销？“图回放元数据零同步（`SGLang #57063`）”改了什么？
- **为什么有开销**：NPU Graph 只固化了模型前向算子，但**每次 `replay()` 之前**，CPU 主机仍要在 Eager 模式下刷新图输入缓冲区里的序列长度、位置编码和混合注意力页表（`full / swa / c4 / c128`）。在 MTP2 下，一个周期要跑 `2 次 draft + 1 次 verify + 1 次 draft_extend` 共 4 次图回放准备！
- **抓出了什么**：我们在 `trace_view.json` 里发现两次 `verify` 之间 NPU 真正干活只有 `4.68 ms`，却发射了 **1,422 个 PyTorch CPU 碎算子**、空耗 `10~12 ms`，核心砍掉了 **6 类死算子与隐式同步**：
  1. **消除 2 次整卡同步（最关键）**：草稿层 `mtp.0` 根本不用 `c4/c128` 压缩注意力，但原代码每步 `draft` 仍对布尔掩码求索引，触发 2 次 **`aclnnNonzeroV2` 隐式 Device-to-Host 整卡同步**，直接把流水线打断；
  2. **消除 128 倍过度索引**：更新 `c128` 压缩页表和 SWA 页表时，原代码先索引全部 `max_len (4096)` 个位置再按 `[::128]` 取 1 个丢 127 个，改为前置步长切片 `0:max_len:128`；
  3. **砍掉死算子与冗余清零**：跳过图内根本不读的 24 个 `swa_mask` 和 18 个 `block_tables` 算子、跳过 `mtp.0` 死压缩刷新、把每步全量尾列 `fill_` 改为按行高水位线（HWM）脏列增量清理。
- **效果**：单这一项在 `mtp2 + Shared + NEON` 之上又白拿 **+7%~8%**，`B=1 (1K)` TPOT 从 `32.09 ms` 降到 **`29.71 ms`（首次破 30 ms）**，`4K` 升至 **`33.17 tok/s`（稳态 `33.94`）**。

### 追问 6：做过什么你以为有用、但实测负收益放弃了的尝试吗？（体现工程真实性与深度的杀手锏）
- 可以主动提 **MoE `HCCL AllReduce` 与 CPU MoE 重叠实验**（[moe-ar-overlap 报告](reports/2026-12-10-taishan-moe-ar-overlap/REVIEW.md)）：
  “饼图里 87 次跨 Socket HCCL AllReduce 占了 ~6.5 ms（其中 MoE 占一半 ~3.2 ms）。我们尝试把 43 层 MoE 的 AllReduce 提前和 CPU MoE 并行，用无锁 `/dev/shm` 把 Rank 0 的 CPU 输出传给 Rank 1 本地 H2D 相加。功能跑通了，但实测 A/B 发现新增的 43 次双卡回调 + Rank 1 跨 Socket `/dev/shm` 自旋缓存一致性开销刚好花掉 `3.0~3.5 ms`，完全抵消了隐藏掉的 `3.2 ms`（`B=1 +0.07%`、`B=8 -2.66%`）还破坏了 Bit-Exact，所以我们果断以负 ROI 结案，生产保持关闭。”

### 追问 7：为什么 `B=16` 高并发下 TP2 能打赢硬隔离 DP2？DP2 不是没有跨卡 AllReduce 通信吗？
- **两笔账算清楚**：
  1. **NPU 命中率与显存账**：双卡 TP2 每层能驻留 **`K=64`** 个专家，而 DP2 每张卡独立加载完整非专家权重，单卡显存只能驻留 **`K=28`** 个专家（CPU miss 更多），且 Prefill 阶段两卡各自做流式搬运，总 PCIe 搬运量是 TP2 的 2 倍。
  2. **CPU 批处理阈值账（决胜点）**：`B=16` 时，DP2 每张卡平均只分到 `qlen=8` 个 token（`< group_min_len=10`），在当时的定版底座上仍走单 token 路径；而 TP2 单实例汇聚了全部 `qlen=16` 个 token，跨过了 `qlen=12` 交叉点激活 `forward_many` 矩阵批处理，加上 `SYS` PCIe 上小张量 AllReduce 单次仅 ~50 μs，最终 TP2 以 **`88.30 vs 72.56 tok/s`（`+21.7%`）** 完胜 DP2。

---

## 四、防踩坑的 4 条诚实边界（被问到细节时千万别嘴瓢）

1. **`88.3 token/s` 与长上下文是分立池配置**：`B=16`（`88.3 tok/s`）开启了 `--max-total-tokens 294912` 以分配 18 页 `c128` 槽位支撑 16 并发进图（`16×1024→512`）；`32K` 长上下文用的是 `73728` 池配置，**不要说成“16 并发同时跑 32K 长上下文”**。
2. **为什么基线是 `24.3` 而不是早期定版报告里的 `23.31`？**：`24.30 tok/s`（`24.296`）是 12-09 三连发系列**同一容器环境、同一 `4K→1000` 负载下的零插桩单变量基线**（`shared-overlap` 轮 `base0`），和终点 `33.17 tok/s` 完全同口径对比（`+36.5%`），没有跨日期拿更低的 `23.31` 虚增涨幅。
3. **Bit-Exact 的精确范围**：在开启 MTP2 的前提下，叠加 **Shared Overlap → NEON Small-Batch → Fast Graph Meta** 这三步优化，2,000 个输出 token 与 `accept_len (2.3095)` **全程 100% 逐位一致（0-ULP Bit-Exact）**；而“开 MTP”与“关 MTP”之间因批大小引起 BF16 归约顺序细微差异，长贪心解码在近距候选词处会有正常分叉（固定历史 top-5 logprob 一致），不要把“跨 MTP 开关”说成逐位一模一样。
4. **上游 PR 状态实话实说**：`KTransformers #2317`、`SGLang #54421`、`SGLang #57063` 均是在双卡昇腾 910B 部署分支完成实机零插桩 A/B 验证后，将通用核心改动提炼提交给上游社区审核的开源 PR（其中 `SGLang` 上游 `main` PR 附带单元测试，实机跑分均产自 TaiShan 双卡 910B 部署环境）。
