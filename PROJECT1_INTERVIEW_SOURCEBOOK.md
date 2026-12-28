# Project 1 技术面试原始资料全书（Interview Sourcebook）

> **项目主题**：DeepSeek-V4-Flash 在国产异构平台（双路鲲鹏 920 ARM64 + 双卡昇腾 Ascend 910B4-1）上的 KTransformers + SGLang 全栈推理系统源码级性能优化与架构验证  
> **资料核查基准日**：2026-12-28（**项目交机收官核验终版**；完整覆盖 2026-11-04 至 2026-12-25 全部归档实机实验、源码快照、原始 JSON/JSONL 证据、12-25 结项复核 `CLOSEOUT.md`、12-25/27 离线归档快照与截至 2026-12-28 的 GitHub 上游 PR 实况，涵盖单卡/双卡基线、P0 补洞、12-09/10 全栈与 Prefill v5、12-11 `K=32` 64K 长上下文、12-14/15 裸金属屋顶线、12-16/17 Ascend C 五连刀与四并行 148 波次矩阵、12-20～22 Think High 64K 与 W4A8-SSZ/Prefill v6/TP1 释放，以及 12-23～25 NPU Oracle、CPU/NPU 异构均衡、TP1 RoPE 修复、P0-A/P0-C/P1-D 终验）
> **文档性质**：纯资料整理与证据核查底稿（零新增实验运行）。本文档专为后续交给 ChatGPT 开展**基础知识教学、源码逐行解读与连续五层技术面试深挖**而编写，所有数字、代码、Commit、PR 与结论边界均可回溯至本地仓库与实机归档。

---

## 0. 使用说明、全局硬件/模型底座与证据红线

### 0.1 给面试复盘 / ChatGPT 教学的证据红线（严禁越界）

在模拟面试回答或生成简历/技术分享时，**必须严守以下六条事实边界**：

1. **严禁跨轮次混写实验数据**：不同日期、不同容器镜像、不同 `mem_fraction_static` / `K` / NPU 5 旁路负载下的结果分属独立轮次，不得把不同轮次中的单点极值拼装成“同一次实验对比”。
2. **严禁将不同阶段的自适应配置或内存池配置混为一谈**：
   - 12-01 收官轮（`mtp3a-closing-180600`）仅验收了 `{"1": [2], "2": [0], "4": [0]}`；随后 **12-10 P0-4 补洞轮（`p0-3a-adaptive-final-20261210`）** 在单容器内实机闭环了 `{"1": [2], "2": [2], "3": [0], "4": [0]}` 并补齐 `B=3` 拐点实测；叠加 12-09 ARM64 NEON 小批量微核后，**12-10 全栈合体终版（`unified-v1-20261210`）** 实机验收了 `{"1": [2], "2": [2], "3": [2], "4": [2], "8": [0], "9": [0]}`（见第 11、13 章）。不同轮次的底座与吞吐不可跨轮拼装。
   - 双卡 `32K` 容量池（`--max-total-tokens 73728`）与 `B=16` 高并发池（`--max-total-tokens 294912`）仍是两套独立内存池配置，**不可外推为 `16 × 32K` 同跑**。
   - 12-09 三连发与 12-10 Priority 2/3 验收中，部分为单对零插桩 A/B（`opt → base`）而非完整 4 阶段 ABBA，且 **Prefill v5** 因保留 `K=64` 常驻原始 W8A8 权重与 `[0..191, 192..255]` 槽序存在 1 ULP 级近距分叉，**严禁宣称 Prefill v5 跨模式逐位 Bit-Exact**。
3. **严禁将未完成的 ABBA 说成完整 ABBA**：
   - 单卡全栈合体终测 `fullstack-v4-d1d2-20261128-175600-final` 仅完成了 `base0 → opt0 → opt1`（24/24 请求 100% Bit-Exact）；在 `opt1` 结束后、`base1` 启动前因宿主机 `Taishan-NpuCooling` 温控服务停止触发安全守卫而优雅中止，**缺少 `base1`**，属于**未完成 ABBA**（交叉锚点见第 5 章）。
4. **严禁将本地实验成果错误归属于上游 PR**：
   - 截至 2026-12-28（`gh` 实况核查），已有 **2 个上游 PR 合入**：① 纯文档 PR `kvcache-ai/ktransformers#2257`（2026-11-06 合并）；② **Decode D1+D2 核心性能优化 PR `kvcache-ai/ktransformers#2296`（2026-12-14 合并上游！）**。其余 **11 个 PR**（`ktransformers#2291/#2292/#2308/#2317/#2368`、`sglang#50675/#54303/#54421/#57063`、`Pan-Boyi/sglang#4/#5`；其中 `#54303` 与 `#57063` 已于 12-25 完成 rebase 并补齐审校修复）及 W4A8 RFC `ktransformers#2363` 处于 `OPEN` 状态（完整台账见 10.7 节）。
   - Prefill v4 NUMA-`STNP` 拷贝池（`libkthostcopy.so`）、Prefill v5/v6、TP2 `I=1024` 融合核、Strata v1–v3、`DeepseekV4ForCausalLM.hf_to_sglang_mapper` 修复、`KT_SKIP_R1_ZERO_ADD=1`、`KT_OVERLAP_SHARED_EXPERTS=1`、原生 `KT_DYNAMIC_RESIDENT_GUARD=1`、`KT_OVERLAP_MOE_AR`（负 ROI 结案）、EP2 紧凑路由、PP2 六项适配修复、Ascend C 五连刀（Cut #1–#4B）、W4A8-SSZ 部署实现及全部 12-23～25 系统建模验证均属于**本地部署分支实机成果，未包含在已合并上游 PR 中**。
   - `sgl-project/sglang:main` 上的 4 个 PR（`#50675`、`#54303`、`#54421`、`#57063`）均仅在官方 `main` 分支通过静态分析与 CPU/mock/gloo 单元测试，**未在官方 `main` 代码树上做过昇腾 910B 实机整机跑测**（所有实机数据产自部署分支 `Pan-Boyi/sglang@ff46d660` + 本地补丁）；经 12-24 `gh` 查重，SGLang W4A8 `_process_scale`（`#46270`）与 PP2 SWA/HCCL（`#30844` / `#44476` / `main`）上游已有对应修复，未提交重复 PR。
5. **严禁混淆 128 物理核、`kt-cpuinfer` 线程预算与 `c128` 压缩 KV 池**：TaiShan 宿主机经 `lscpu` 核实为 **128 物理核**（4 NUMA × 32 核）；`kt-cpuinfer=96/80` 是 KT CPU 推理线程预算；`c128` 是 DeepSeek-V4 按 128 槽分页分配的压缩 KV 池。
6. **严禁夸大跨模式等价性与子集评测范围**：
   - 原生 MTP 跨模式（`off` vs `mtp1/2/3`）贪心解码存在分叉（`1024@36`、`4096@9`），6 阶段固定历史 top-5 logprob 逐位一致且分叉均落在近距 top-3 候选，但**跨模式贪心分叉根因保留为待定，不宣称跨模式逐位等价**。
   - 108 题公开集质量门禁是确定性分层抽样子集（GSM8K-48 + GPQA-40 + LongBench-20），用于排除系统性精度退化，不等同于全量榜单评测。
   - 2026-11-25 DP0 792 输入 `17 tok/s` 记录的正文仅为 4 字符 `This`，已更正为**输出完整性异常**，严禁当作正常回答加速成绩引用。
7. **严禁混淆 W8A8 与 W4A8-SSZ 的精度验证范围、局部推断边界与归档恢复范围（对齐 12-25 `CLOSEOUT.md` 结项复核）**：
   - 2026-12-20 **Think High 64K 零掉点终评**（GPQA-Diamond `87.37%`、HMMT 闭合 `96.43%`）属于 **W8A8 (`K=64`) + CPU MXFP4**；2026-12-21～25 **W4A8-SSZ (`K=160`)** 已完成全口径官方精度与端到端一致性闭环：231 题 Non-Think（McNemar `p >= 0.59`）、**Arm 4 全栈 198 题 GPQA Non-Think（`147/198 = 74.24%`）**、**Arm 5-Full（叠加 Cut #4A/#4B）与 Arm 4 16/16 冻结 B1 100% Bit-Exact（B4 跨栈 `2/4`，与同栈重复 `2/4` 一致）+ 6/6 Sanity + 198 题 GPQA Non-Think（`143/198 = 72.22%`, McNemar `p = 0.3438`, 94.95% 一致率；差异未达显著，但不构成统计等效性证明）**、**198 题 GPQA-Diamond Think High 64K 合并（`176/198 = 88.89%`, McNemar `p = 0.6072`, 最长 `64,761` tok, `0/198` 复读）**以及 **33 题 HMMT Feb 2026 Think High 64K 合并（闭合 `28/28 = 100.0%`［严格 `\boxed{}` `27/28 = 96.43%`］, 全集 `28/33 = 84.85%`）**。注意 **Arm 5-Full** 与 **TP1 W4A8 (`K=72/80`)** 未另行重跑 64K 长思考全榜单（仅完成上述端到端 Bit-Exact / GPQA-NT / 64K 大海捞针 10/10 召回验收），严禁越界混述。
   - **五项收官实证边界严禁越界**：① `B=4` 自适应 MTP2 在 12 波热态中有 **`4/12` 波**出现 `>500 ms` 停顿（最长约 `21.64 s`），**分页/编译触发机制仍是推断**，对尾延迟敏感业务应优先 `Arm 5B-Full`（No-MTP）；② `P1-D` 图外 `load_batch` 约 `2.91 ms` **尚无移除该区段的对照实测，不得视同已兑现的提速**；③ `Σ p(m)·T(m)` 需依赖实测路由直方图，**不能直接预报任意未知新请求**；④ 强制分流最优点（`2:4 / 1:5 / 0:6`）随并发平移且改写路由语义，**不能直接换算为通用最优 `K`**，P0-C 五档并发稳态吞吐剔除了首次冷 JIT 编译采样点，**不能替代整波客户端墙钟吞吐**；⑤ 本地归档快照（含 `.validation/taishan-evidence-20261225.zip` 及被 Git 忽略的 `_taishan-deploy-gaps-20261225/27`）不含完整 17 GB 容器镜像、模型权重与 82 GiB 量化缓存，**不可宣称可在新机器从零离线一键还原**。
   - 12-17 `PP2` 两处上游 NPU 修复（`dsv4_memory_pool.py` / `scheduler_pp_mixin.py`）、Ascend C 五连刀（Cut #1–#4B）、W4A8-SSZ（`kt_resident_4bit.py` + `moe_methods.py._process_scale` 修复）及 **Prefill v6（W4A8 Split-Path）**均仅在 `taishan` 隔离目录实机验收，尚未向上游提交代码 PR（仅 `ktransformers#2363` RFC 与 `#2368` 文档 PR 已开放）。

---

### 0.2 全局硬件、软件栈与模型底座速查卡

| 维度 | 核实参数与细节 |
| :--- | :--- |
| **服务器与 CPU** | Huawei TaiShan 200 (2280)；双路鲲鹏 920 7260（`aarch64`，ARMv8.2-A + `fp16` + `dotprod`，**无 SVE / BF16 / I8MM，无原生 MXFP4 指令**）；**128 物理核**（单核单线程，CPU `0–127`）= **4 NUMA × 32 核**（Socket 0 = Node 0, 1；Socket 1 = Node 2, 3）；L3 Cache **32 MiB / NUMA**（共 128 MiB）；DDR4 单 NUMA **理论峰值 93.86 GB/s**（4 通道 × 2933 MT/s × 8 B），**2026-12-07 P0-1 同机独立 `STREAM` + 纯读实测（24 核/NUMA，对齐 `kt-cpuinfer=96`）**：`STREAM Triad = 54.71–55.27 GB/s`、**纯读 `Read-Only = 66.49–66.73 GB/s`（均值 `65.27–65.91 GB/s`）**（32 核仅升 `+8.0%` 至 `71.80 GB/s`，NUMA 2 `>=` NUMA 0 对称）。据此精确锚定 D2 冷态 `m=4` 有效权重读取带宽 **`60.5 GB/s`（`gateup`，占 24 核纯读屋顶线 `91.0%` / 均值 `92.7%` / 理论峰值 `64.5%`）** 与 **`57.5 GB/s`（`down`，占纯读屋顶线 `86.5%` / 均值 `88.1%` / 理论峰值 `61.3%`）**；物理内存 **512 GB**（OS 可见 ~502 GiB，Swap 8 GiB）。 |
| **加速卡与拓扑** | **2 × Ascend 910B4-1**（`dav-c220` 分离式 AIC/AIV 架构，单卡 **64 GiB / 65,536 MiB HBM**，**12-14 实测 AI Core L2-Cold HBM2e 读屋顶线 `1,440–1,445 GB/s`（峰 `1,459 GB/s`；AIV `1 GiB` 纯读 `1,440–1,442`、AIC W8A8 `512 MiB` `1,436–1,445`、BF16 LM Head `1,387–1,393`；Cut #3 门禁标定参考 `1,376–1,386 GB/s`）**、片上 L2-Hot **`2,154 GB/s`**（有效容量 `~128–192 MiB`）、裸 ACL HBM SDMA D2D `652–658 GB/s`［等效 `~1.31 TB/s` 读写］，**20 物理 AIC + 40 物理 AIV 核**，单 AIV 核 Unified Buffer **192 KB**；AIV UB 与 AIC L1/L0B 无片上直连，跨核交换必须经 GM［L2/HBM］；**无原生 FP4/MXFP4 或 FP8 矩阵算力**）。物理 **NPU 2**（`/dev/davinci2`, PCIe `0000:01:00.0`）挂 **Socket 0 / NUMA 0**；物理 **NPU 5**（`/dev/davinci5`, PCIe `0000:81:00.0`）挂 **Socket 1 / NUMA 2**；两卡跨 Socket `SYS` PCIe 互联。**12-14 裸 `acl.rt.memcpy_async` 实测**：单卡 PCIe Gen4 ×16 锁页 H2D 中位 **`25.67 GB/s`**（单层 `3.423 GB` 下限 **`133.35 ms`**，D2H **`28.13 GB/s`**）；双卡并发聚合 H2D **`50.21–50.60 GB/s`（`99.4%` 线性扩展）**、D2H **`54.88 GB/s`**。 |
| **系统与容器栈** | 宿主机 Ubuntu 24.04.4 `aarch64`，Ascend Driver `25.5.1`，宿主机 CANN `8.5.0`；容器内 **CANN 9.0.0**，Python `3.11.15`，`torch 2.10.0+cpu`，`torch_npu 2.10.0`，`transformers 5.12.1`。基础镜像 `quay.io/ascend/sglang@sha256:5ed0acf5...`；11-25 起全部实测固化镜像 `sha256:f03917b88b3696659b70e2e11c3190978af4732d87be05fc624245b9bb6f6b3e`。 |
| **基线代码提交** | KTransformers 基线 `c9873312643b615a717832946fba0346e69ab035`（`kt_kernel_ext` 基线 SHA-256 `9b21e209...f8c8`）；部署侧 SGLang 基线 `Pan-Boyi/sglang` 分支 `dsv4-cann9-no-patch` 提交 `ff46d660d16cbf11ef393c80cc6b3ab7f6259780`。 |
| **模型架构（DeepSeek-V4-Flash）** | **43 个 MoE 层**（`layer_idx = 0..42`），每层 **`E = 256`** 路由专家，每 token 激活 **`top_k = 6`**；`H = 4096`（`hidden_size`），`I = 2048`（`moe_intermediate_size`）；`w13`（gate+up）`[E, 4096, 4096]`，`w2`（down）`[E, 4096, 2048]`；另有 1 层原生 **`mtp.0`** 投机草稿层（含 256 个 W8A8 专家，1,572 个键）。混合 KV 架构含 `full`、`swa`、`c4` 及按 128 槽分页的压缩池 **`c128`**。 |
| **三套权重形态** | ① 原始混合精度 `deepseek-ai/DeepSeek-V4-Flash`（159.63 GB）；② 昇腾 NPU W8A8 权重 `sgl-npu/DeepSeek-V4-Flash-W8A8`（294.64 GB，`compressed-tensors`）；③ 派生逐层 CPU MXFP4 GGUF（43 文件，每层精确 **`3,422,552,640 B` ≈ 3.423 GB**，含 576 B GGUF 头；总计 `147,169,763,520 B` ≈ 147.17 GB；每 32 权重占 17 B = 1 B E8M0 scale + 16 B 4-bit codes，即 4.25 bit/weight）。按 `H=4096, I=2048` 精确核算：**单专家完整 MXFP4 权重**（Gate+Up+Down 共 `3×4096×2048 = 25,165,824` 参数）为 **`13,369,344 B` = `12.75 MiB`（`13.369 MB`）**（`256 × 13,369,344 = 3,422,552,064 B`）；按 4 NUMA 沿 `I` 切分（`I_local=512`）后，**单专家每 NUMA 分片为 `3,342,336 B` = `3.1875 MiB`（`3.342 MB`，每矩阵 `1.0625 MiB`）**，32 MiB L3 理想上限约可容纳 **~10 个**完整专家分片（未计激活、运行时缓冲与组相联冲突）。单层全 256 专家转换为 W8A8 `FRACTAL_NZ` + BF16 scale 后为 **`6,446,645,248 B` ≈ `6.447 GB`（`6.004 GiB`）**，其中**单专家精确为 `25,182,208 B` = `25.18 MB`（十进制）/ `24.016 MiB`（二进制）**。 |

---

### 0.3 全链路性能演进总览表（严格分轮次标注，严禁跨轮混算）

| 阶段与独立轮次（`run_id` / 日期） | 拓扑与核心配置 | 冻结 `4K → 1000` TTFT | `B=1` Decode（`1K / 4K`） | 并发吞吐（`B=2 / B=4 / B=8 / B=16`） | 正确性与关键边界 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **初始单卡普通预填基线**<br>`2026-11-08` & `prefill-20261125-224217-first` (`baseline`) | `TP1/K32`, `96t/4-NUMA`, 无流式预填 | `52.85 s`（`4K→64`） | `~15.6 tok/s`（`2026-11-08` 自然停） | 单请求 | 初始基线；7K TTFT 达 `91.85 s` |
| **初始流式预填基线**<br>`step0-20261127-210434-first` (`clean`) | `TP1/K32`, `96t`, `KT_PREFILL_STREAM=1`, `KT_SIDE_STREAM=1` | `19.94 s` | `17.71 / 17.19 tok/s`<br>(`56.48 / 58.17 ms`) | 单请求 | Step 0 诊断基线；93%+ Prefill 耗在搬运与格式转换 |
| **单卡 Prefill v2→v3→v4 迭代**<br>v2 `225945` / v3 `100400` / v4 `114530` (11-27~28) | Direct-`FRACTAL_NZ` + `chunk=8` 提前 H2D + NUMA `STNP` | v2 `15.28 s` → v3 `9.98 s` → v4 `10.27 s`（NPU5 有外载） | v4 顺带把 `4K→64` TPOT 压低 `14.9 ms` | 单请求 | 各轮均 52/52 Bit-Exact；单层达 PCIe 屋顶线 **95.8%**（`139.5 ms`）；HBM 省 `370–990 MB` |
| **单卡 Decode D1 → D1+D2 迭代**<br>D1 `134600` / D2 `152000` (11-28) | 纯 C++ ACL 回调 + Dekker 活跃态免锁线程池 + ARM64 NEON 4 行核 + 16 路 NEON 归约 | `19.62 / 20.10 s`（旧预填） | D1 `19.57 / 19.71`<br>D1+D2 `20.94 / 20.75`（稳态 `22.0–22.5`） | 单请求 | 32/32 & 24/24 Bit-Exact；冷态 `gateup`/`down` 有效权重带宽 **`60.5 / 57.5 GB/s/NUMA`**（达 12-07 P0-1 24 核实测纯读屋顶线 `91.0% / 86.5%`，理论峰值 `64.5% / 61.3%`） |
| **单卡全栈合体（未完成 ABBA）**<br>`fullstack-v4-d1d2-20261128-175600-final` | Prefill v4 + Decode D1+D2 + 原生路由计数/掩码发布（**缺 `base1`**） | **`9.69 s`**<br>(`20.10 → 9.69 s`, `2.07×`) | **`22.40 / 21.43 tok/s`**<br>(`44.64 / 46.67 ms`, 稳态 `22.2–23.2`) | 单卡 `TP1/K28`（Step 2c）：`B=8` `55.57 agg_dec` | `base0/opt0/opt1` 24/24 Bit-Exact；v4 NUMA 绑核 + `STNP` 提示组合释放 1+1>2 协同（L2/L3 污染缓解推断待 PMU 验证）；HBM 省 `370 MB` |
| **单卡 Strata v2 / v3 动态驻留**<br>v2 `204200` / v3 `220000` (11-28) | 零 Profile 锁页主存 LRU 池 + 异步双阶段提交（在全栈基线上） | v2 `12.53 s` (`+0.74 s`)<br>v3 `8.56 s` (`+0.09 s`) | v2 `4K→2K`: `23.53`（`1K+` `24.61`, 非换入 **`25.29`**）<br>v3 公开集：`+0.4%~+0.8%` / 中文数学 **`-1.9%`** | 单请求 | **正负分明**：冻结/长解码有效，异构公开集 Tier 1 命中骤降至 `6%–17%`；单卡仅作 **`opt-in`** |
| **双卡最终定版候选**<br>`tp2-c96-final-20261201-v1` + `step2-probes-20261201-v1` | **`TP2 / EP1 / DP1 / K64 / kt-cpuinfer=96 / KT_SKIP_R1_ZERO_ADD=1`** | `5.70–5.97 s`（32K `11.40 s`） | `23.45 / 23.31 tok/s`（32K `s400` **`22.95`**） | `B=4 52.4` / `B=8` **`71.1`**（20ms 攒批 TTFT `6.79s`, `e2e 63.51`）/ **`B=16 88.3 agg_dec`** (`66.72 e2e`) | 108 题质量门禁通过（GSM8K `95.8%`, GPQA `82.5%`, LongBench `59.7%`）；32K 余量 `4.6 GiB/卡`；`B=16` 与 `32K` 属分立池配置 |
| **双卡 + 原生 `mtp.0` 自适应投机（首版收官）**<br>`mtp3a-formal-135030` & `mtp3a-closing-180600` (12-01) | 实测 `{"1":[2],"2":[0],"4":[0]}`；推荐待验 `{"1":[2],"2":[2],"4":[0]}` | `5.53–6.06 s` | **`26.73 / 26.91 tok/s`**（`4K s400` **`27.56–27.58`** `+18.0%`） | 同容器 `B=2 31.10`（独立 `mtp2` 热轮 **`38.18`**）/ **`B=4 47.84`**（自动回退 `S=0`） | 同模式 100% Bit-Exact；跨模式贪心存在分叉（根因待定）；峰值余量 `~8.2 GiB/卡` |
| **双卡 P0 收官补洞（STREAM / 2A / 3C / 3A 单实例）**<br>`p0-*-20261210` & `prefill-crossover-20261209` (12-07~10) | `{"1":[2],"2":[2],"3":[0],"4":[0]}`；`dyn_protect`；Prefill 拐点 $M^*\approx 613$ | `5.69–6.25 s`（`B=4/8` 20ms 攒批 `5.84 / 6.28–6.51 s`） | **`28.57 / 27.81 tok/s`**（`s400 28.27 / 28.15`） | 单实例实测 **`B=2 41.50` / `B=3 43.29` / `B=4 51.68`**（`B=3` 热态 `S=1/2` 另测 `47.9/48.1`） | 4/4 全绿，`graphF=0`，`B=1` 100% Bit-Exact；实锤 `STREAM` 纯读 `66.5–66.7 GB/s` 与 3C `~11–12%` 缓存驱逐因果 |
| **双卡 12-09 算子饼图三连发（Decode 引擎跃升）**<br>`shared-overlap` + `neon-sb-e2e` + `dsv4-fastmeta` (12-09) | `KT_OVERLAP_SHARED_EXPERTS=1` + `KT_MOE_SMALL_BATCH_NEON=1` (`qlen=2..16`) + `KT_DSV4_FAST_GRAPH_META=1` | `~5.5–6.2 s`（沿用 Prefill v4） | **`33.66 / 33.17 tok/s`**（`s400` **`33.72 / 33.94`**，TPOT **`29.71 / 30.15 ms`**） | `B=2 r1` **`50.88 agg_dec`** (`37.18 ms`)；`B=4`（仅叠加 NEON SB）**`64.62 agg_dec`** (`54.78 ms`) | 全部 100% Bit-Exact、0 额外 HBM、`graphF=0`；`B=1` TPOT 首次破 30 ms，MTP2 正收益边界由 `B=2` 拓宽至 `B=4` |
| **双卡全栈终版 + Prefill v5（Priority 1–3）**<br>`unified-v1` + `moe-ar-overlap` + `prefill-v5` (12-10) | 全栈合体 + 原生 `dyn_guard` + `30ms` 攒批 + `thresh=640` + `{"1..4":[2],"8":[0]}` + **Prefill v5** (`Skip-K64` + 裸 ACL D2D + `Ring4`) | **`4.60 s`**（`1K 4.39 s / r1 4.15 s`；`M=512` CPU **`2.82 s`**；`7K 5.18 s`） | **`32.87 / 32.69 tok/s`**（`4K s400 33.46`，`unified-v1`） | `B=2 50.94` / `B=3 63.76` / **`B=4 71.45–73.20`** (`e2e 60.43`) / **`B=8 77.08–79.09`** (`e2e 66.26–66.50`, TTFT **`5.07 s`**) | `unified-v1` 与 `prefill-v5` 为独立验证轮次；Decode 栈 100% Bit-Exact、`graphF=0`；MoE AR 重叠负 ROI 结案保持 `0`；Prefill v5 存在 1 ULP 近距分叉（不宣称跨模式逐位一致） |
| **双卡 W8A8 长上下文档（`K=32 + MTP2` 通吃 `1K–64K`）**<br>`tp2-k32-longctx-20261211-192524` (12-11) | `TP2 / K=32 + MTP2` + 全栈终版 + Prefill v5（`ctx=131072, chunk=65536, max_total=147456`，空载 `38.5 GiB` 省 `15.98 GiB/卡`） | `4K 5.33 s` / `16K 7.58 s` / `32K 11.84 s` / `48K 16.02 s` / **`64K 21.45 s`** | `31.76 / 30.24 tok/s`（**`32K 30.85` / `48K 30.24` / `64K 31.70 tok/s`**） | `B=4 63.06` / `B=8 67.01` (`e2e 58.39`) / **`B=4×8K` 稳态 `srv_dec 63.20`**（TTFT `10.46 s`） | 单容器通吃 `1K–64K`，`graphF=0`，`48K/64K`（`ALPHA-48291`/`OMEGA-64937`）与 `B=4×8K`（`4/4`）口令 100% 召回，`64K` 余 `1.4 GiB/卡` |
| **单卡/双卡 Ascend C 三连刀 + 四并行 148 波次矩阵**<br>`tp1-full-stack-ab` / `tp2-k32-mtp2` / `dual-4way-matrix` (12-17) | `HcPre AIV` + `RoPE Cache & Fused QNorm/RoPE` + `20-AIC Cube GEMV`；无 MTP `TP2/EP2/DP2/PP2` 同代全矩阵 | 无 MTP `TP2` `4K 5.29 s` / `16K 11.64 s`；`PP2 16K 11.83 s` | 单卡 `TP1`: `26.16→27.70` (+5.9%)；`TP2` 无 MTP `26.51` | 无 MTP `TP2`: `B=2 42.8` / `B=4 63.3` / `B=8 85.0–92.5` (`e2e 76.18`, 峰值 HBM `56.5 GiB`) | `TP2` 包揽 94.4% 聚合解码与 100% 长输出 E2E；`PP2` 证实双 Socket 异构气泡致 Decode 慢 `-31%~-39%` |
| **双卡 W4A8-SSZ 常驻专家（无 MTP，官方精度终评）**<br>`dsv4-4bit-resident-20261220` (12-20~21) | `TP2 / K=160 (pc_ssz)` & `K=144 (g128_ssz)` + 无偏频率排布（命中率 **`87.87%`** / `K=176 91.11%`）+ 流式预填（**关闭 MTP**） | `in384_b1 1.63 s` / `in1024_b4 9.85 s` *(target_bs=1)* | `28.25 tok/s` (`35.4 ms`) | `B=4 93.27–97.14` / **`B=8 153.34–160.83`** (`K=176 163.09`)；真实评测 GPQA `100.49` (`2.06×`) / HMMT `130.13` (`2.34×`) | **231 题 Non-Think 官方终评无显著掉点**（`pc_ssz` GPQA `72.22% p=0.864` / `g128_ssz` **`75.25% p=0.597`** vs W8A8 `73.23%`）；峰值 HBM `61.9 GiB` |
| **双卡 W4A8-SSZ 终极全栈（磁盘缓存 + Prefill v6 + MTP2 + Ascend C 五连刀 Cut #1–#4）**<br>`dsv4-w4a8-speed-20261221` Arm 4 / Arm 5-Full / Arm 5B-Full (12-21~22) | `K=160 pc_ssz` 磁盘缓存（`86/86`, `82 GiB`）+ **Prefill v6**（仅搬 96 冷专家，省 `2.01 GB/卡`）+ **`adaptive_b4_s2`** + **Ascend C 五连刀（含 Cut #4A BF16 Cube `1,030 GB/s` + Cut #4B 路由掩码融合 `8.8×`）** | **`4K 2.63–2.93 s`**（`1K 2.39–2.63 s`，`B=4 2.64–3.03 s`，`B=8 2.35–5.58 s`） | **`46.35 tok/s`** (`1K`, `21.57 ms`) / **`40.09 tok/s`** (`4K→512`, `24.95 ms`) | **`B=2 83.9–86.1`** / **`B=4 138.4–144.4`** / **MTP `B=8 158.2–162.2` (`e2e 114.3`)** / **无 MTP `B=8 182.69` (`e2e 129.29`)** | **长 CoT 64K 彻底闭环**：GPQA Think High **`176/198 = 88.89%`**（超官方 `87.4%`）、HMMT 闭合 **`28/28 = 100%`**（严格 `96.43%`）、Arm 4 全栈 GPQA-NT **`74.24%`**；Cut #4A/#4B 双 0-ULP；`graphF=0` |
| **单卡 TP1 W4A8-SSZ 极致释放（NPU 2 单卡 64 GiB）**<br>`dsv4-w4a8-speed-20261221` `tp1_w4a8_k72 / k80` (12-22) | `TP1 / K=72 (60.08%命中)` & `K=80 (63.46%命中)` + `43/43` TP1 磁盘缓存（冷启 `217 s`），NPU 5 零占用 | `in384 3.09–3.21 s` / `in1024 8.02–8.40 s` *(CPU prefill)* | **`28.33 / 28.15 tok/s`** (`K=80`, `35.3 ms`) / **`30.5K 27.66 tok/s`** | `B=4 81.4–85.0` / **`B=8 124.9–132.4`** *(r0 峰值 **`147.9`**)* | `K=72` 享 **`899,328` KV tokens (`27.4× 32K`)**、`6/6` Sanity；`K=80` 享 `499,200` KV tokens、30.5K 实测余 **`844 MiB`**（对比历史 W8A8 `K=28` 仅余 `26 MiB`） |
| **单卡 TP1 W4A8 满血终版（Prefill v6 + Cut #1–#4B + RoPE `M=9..12` 修复）**<br>`tp1-w4a8-20261224-213555-ropefix` (12-24) | `TP1 / K=72` + Prefill v6 + Cut #1–#4B + 统一 `libfused_qnorm_rope_aiv_tp2.so` (`MAX_M=12, H=64`) | **`4K 6.535 s`**（较 CPU 预填 `30.39 s` **`4.65×`**；`1K 6.657 s`） | **`30.44 / 30.12 tok/s`**（`1K / 4K→1000`，`4K` 总耗时 `39.68 s`, `-40.9%`） | 单流满血终版 | 根治 `M=9..12` 短输入复读（0 复读、17/18 top-1 精确、6/6 Sanity、3/3 重复 Bit-Exact）；TP1 无空间装 `MTP2`（`K=64+v6` 草稿转换 OOM） |
| **双卡 Arm 5-Full 四轮 ABBA 复现 + `4K–64K` 满血长上下文收官**<br>`tp2-w4a8-20261224-235344-p0a` + `p1d-longctx-oob-20261225-094327` (12-24~25) | `Arm 5A-Full` (`MTP2`) vs `Arm 5B-Full` (`No-MTP`)，`K=160 + Prefill v6 + Cut #1–#4B`；长文档 `CTX=65536, MAX_TOTAL=147456, CHUNK=8192` | **`4K 2.61 s` / `16K 7.04 s` / `32K 15.92 s` / `48K 23.32 s` / `64K 34.00 s`** | **ABBA `B=1`：`42.0–44.9` (MTP2) vs `30.7–31.1` (No-MTP)**；**`64K 41.25 tok/s`** (`+30.1%` vs 12-11 `K=32`) | **ABBA `B=4`**：MTP2 稳态 `126–132` 但 4/12 波 >500ms 停顿（最长 21.64s）vs No-MTP `100` 零停顿；**`B=8`**：**No-MTP `168–171` 稳胜 MTP2 `149–153`**（KV 池 `2.87×`） | A1 **B1 16/16 100% Bit-Exact**（B4 跨栈 `2/4`）+ 6/6 Sanity；A2 GPQA-NT **`143/198 = 72.22%`** (`p=0.3438`)；64K 5 档 **10/10 口令召回 & 5/5 Bit-Exact**、0 卡顿、`graphF=0` |

---

## 第 1 章：单卡基础部署与 Step 0 性能拆解

### 1.1 实验动机和初始假设
- **动机**：在 2× Ascend 910B4-1 + 双路鲲鹏 920 上首先建立可复现的单卡 DeepSeek-V4-Flash（NPU W8A8 + CPU MXFP4 GGUF 异构部署）基线，依次测清普通预填、流式预填（Streaming Prefill）及 32K 长上下文的端到端行为；随后在启动大规模源码级优化之前，按“先证据后优化”原则执行 **Step 0 关键路径耗时拆解**，精确量化 Streaming Prefill 与 Decode 每毫秒的真实去向，避免凭直觉盲目优化。
- **初始假设（后续被 Step 0 实测大幅修正）**：
  1. 原先推测 Decode 中 4 个 NUMA 分片重复量化输入（`quant`）与 `0-miss` 层的无效 CPU 往返可能是重要开销；
  2. 原先推测 Streaming Prefill 的 ~20 s 固定耗时中，主机侧 GGUF 读取/拷贝与 NPU 计算各占相当比例；
  3. 原先推测仅靠提升单卡 `K=32` 专家驻留命中率即可大幅突破单卡 Decode 天花板。

### 1.2 修改前的执行路径
- **普通预填路径（`KT_PREFILL_STREAM=0`，2026-11-08 基线）**：所有 224 个非驻留专家在 Prefill 阶段直接走 CPU `LLAMAFILE` 计算，TTFT 随输入长度呈线性增长（`149 → 2066 → 6170` tokens，TTFT `2.47 → 28.61 → 83.84 s`，约 `13.5 ms/input-tok`；11-25 冻结 `4K/7K` 达 `52.85 / 91.85 s`）。
- **初始流式预填路径（`KT_PREFILL_STREAM=1, KT_MXFP4_DEPOOL=1, KT_MXFP4_GGUF_DEDUP=1, KT_BLK_KERNEL=1`，Step 0 诊断对象）**：
  1. 后台 32 线程 Python `_prefetch_ensure` 从 GGUF `memmap` 拷贝至双缓冲锁页主机缓冲 `_MX_PP`；
  2. 主线程默认流同步拷贝整层 `blk13 + blk2`（3.423 GB）到设备（`h2d`）；
  3. `convert_proj_blk` 按 `_NZ_CHUNK=32` 专家分块，调用旧版 `mxfp4_fused_blk` 产出双平面 `[lo|hi]` int8 → PyTorch `torch.cat` 交错重排 → `.to(float16).transpose(1,2).contiguous().to(int8)` → `npu_format_cast(nd, 29)` → 拷贝到预留槽 `out_nz[c:ce].copy_(nz)`（**此处潜伏严重缺陷：`reserve_slot_depool` 分配的是普通 `ND` 槽，导致 `copy_` 在内部立刻执行 `FRACTAL_NZ → ND` 反向去格式化**）；
  4. 调用 `_streaming_fused_experts`（GMM 计算）与 `_apply_resident_layer_depool`（在线挑选 Top-K 驻留专家）。
- **基线 Decode 路径（Step 0 诊断对象）**：NPU Graph 捕获每层 CPU MoE 回调，通过 `torch_npu.npu._launch_host_func` 触发 Python `_kt_npu_graph_host_forward` → 抢占 **Python GIL** → `run_pinned_forward_sync` → `KExpertsCPUBuffer.get_buffer` → `cpu_infer.submit`（经 `TaskQueue` 互斥锁跳线程）→ `NumaJobDistributor`（4 次加锁唤醒）→ `InNumaPool`（每层 96 核多次加锁唤醒）→ `LLAMA_MOE_TP::forward_one`（逐行调用 `ggml_vec_dot_mxfp4_q8_0`）→ `merge_results` → `cpu_infer.sync`（持有 GIL 等待条件变量）。

### 1.3 核心源码文件和函数
- **Step 0 探针与插桩补丁**：
  - `reports/2026-11-27-taishan-step0-critical-path/kt_step0_profile.py`：`RequestProfile.record_callback`、`RequestProfile.record_prefill_layer`、`_convert_proj_blk_profiled`、`Runtime.host_forward`、`Runtime.streaming_forward`。
  - `reports/2026-11-27-taishan-step0-critical-path/prepare_candidate.py`：在 SGLang 的 `kt_stream_prefill.py`、`kt_ep_wrapper.py`、`model_runner.py` 注入 5 处非侵入式钩子（`KT_STEP0_PROFILE != '1'` 时零开销短路）。
  - `reports/2026-11-27-taishan-step0-critical-path/analyze_results.py` & `prefill_gate.py`：`compute_kt_phase_delta`、`parse_kt_phase_lines` 及三级拆解统计。
- **C++ 原生分阶段计时**：
  - `kt-kernel/operators/llamafile/moe.hpp`：`kt_phase_timing_on()`、`kt_phase_report_interval()`、`KtPhaseAcc g_kt_phase_acc[16]`、`LLAMA_MOE_TP::forward_one` 内 `KT_MOE_PHASE_TIMING=1` 埋点。

### 1.4 关键代码片段及逐段解释（重点保留：Profiling 计时代码）

#### 片段 1A：Step 0 Decode 零同步回调计时与 Miss 桶归因（`kt_step0_profile.py:99-139, 307-324`）
```python
    def host_forward(self, wrapper, hidden_states, stream_handle):
        if not self.active or self.current is None or hidden_states.shape[0] != 1:
            wrapper.run_pinned_forward_sync(hidden_states, stream_handle)
            return
        t0 = time.perf_counter_ns()
        wrapper.run_pinned_forward_sync(hidden_states, stream_handle)
        t1 = time.perf_counter_ns()
        from kt_kernel.experts_base import KExpertsCPUBuffer

        buffers = KExpertsCPUBuffer.get_buffer(hidden_states, wrapper.num_experts_per_tok)
        slot = wrapper.layer_idx % KExpertsCPUBuffer.buffer_depth
        ids = buffers[1][slot].numpy().reshape(-1)
        mask_np = self.current._masks.get(wrapper.layer_idx)
        if mask_np is None:
            mask_np = wrapper.gpu_experts_mask.numpy().copy()
            self.current._masks[wrapper.layer_idx] = mask_np
        self.current.record_callback(wrapper.layer_idx, t0, t1, ids, mask_np)

    def record_callback(self, layer_idx, t0, t1, ids, mask_np):
        t_obs_start = t1
        top_k = int(ids.shape[0])
        hits = int(mask_np[ids].sum())
        misses = top_k - hits
        sync_ns = t1 - t0
        self.callbacks += 1
        self.total_routes += top_k
        self.total_hits += hits
        _add_stat(self.sync_by_misses[str(misses)], sync_ns)
        ...
        if self._prev_layer is not None:
            if layer_idx == self._prev_layer + 1:
                period_ns = t0 - self._prev_t0   # 上一层回调起点 -> 当前层回调起点（完整层周期）
                gap_ns = t0 - self._prev_t1      # 上一层回调结束 -> 当前层回调起点（非回调段）
                _add_stat(self.period_by_misses[str(self._prev_misses)], period_ns)
                _add_stat(self.gap_by_misses[str(self._prev_misses)], gap_ns)
            elif layer_idx == 0 and self._prev_layer == self.num_layers - 1:
                _add_stat(self.inter_token_gap, t0 - self._prev_t1)
                if self._token_start_t0 is not None:
                    _add_stat(self.token_period, t0 - self._token_start_t0)
        ...
        self.observer_ns += time.perf_counter_ns() - t_obs_start
```
- **逐段解释**：
  1. **零设备同步原则**：Decode 阶段严禁插 `torch.npu.synchronize()` 或做 D2H 标量读取，而是直接复用 CPU 已经 D2H 好的锁页 `buffers[1][slot]`（`immediate_experts_ids_cpu`）与缓存好的 `mask_np` 统计 `hits / misses`。
  2. **定位 NPU 隐藏拐点（Hiding Knee）**：通过记录相邻层 `period_ns = t0 - prev_t0` 和 `gap_ns = t0 - prev_t1` 并按上一层的 `prev_misses (0..6)` 分桶，直接观察 CPU 计算是否被 NPU 侧流隐藏——若 `period_ns` 随 `m` 线性增长而 `gap_ns` 恒定，说明 CPU 就在关键路径上。
  3. **自测量观测者开销**：用 `observer_ns` 单独计出 Python 统计自身吃掉的 `3.15–3.30 ms/tok`，防止把插桩开销误判为业务耗时。

#### 片段 1B：Step 0 Streaming Prefill 逐阶段精确同步拆解（`kt_step0_profile.py:179-246, 343-418`）
```python
def _convert_proj_blk_profiled(op, blocks_dev, IN, blockdim=40, out_nz=None, stages=None):
    ...
    for c in range(0, E, op._NZ_CHUNK):
        t_prep0 = time.perf_counter_ns()
        bd = blocks_dev[c:ce].reshape(Rc, NB17).contiguous()
        out = torch.empty((Rc, IN), dtype=torch.int8, device=dev)
        osc = torch.empty((Rp,), dtype=torch.float32, device=dev)
        torch.npu.synchronize()
        t_kern0 = time.perf_counter_ns()
        stages['chunk_prep_ns'] += t_kern0 - t_prep0

        lib.launch_mxfp4_fused_blk(ctypes.c_void_p(st), blockdim, P(bd), P(out), P(osc),
                                   P(lutLo), P(lutHi), P(lutE8), P(scOff), P(codeOff), P(scaleOff),
                                   Rc, HALF, nb, IN)
        torch.npu.synchronize()
        t_post0 = time.perf_counter_ns()
        stages['ascendc_kernel_ns'] += t_post0 - t_kern0

        lo, hi = out[:, :HALFp], out[:, HALFp:]
        q = torch.cat([lo.reshape(Rc, nbb, 16), hi.reshape(Rc, nbb, 16)], dim=2).reshape(Ec, OUT, IN)
        nd = q.to(torch.float16).transpose(1, 2).contiguous().to(torch.int8)
        torch.npu.synchronize()
        t_nz0 = time.perf_counter_ns()
        stages['post_rearrange_transpose_ns'] += t_nz0 - t_post0

        nz = torch_npu.npu_format_cast(nd, op._NZ)
        if out_nz is None:
            out_nz = torch.empty((E,) + tuple(nz.shape[1:]), dtype=torch.int8, device=dev)
        out_nz[c:ce].copy_(nz)
        oscale[c:ce] = osc[:Rc].reshape(Ec, OUT).to(torch.bfloat16)
        torch.npu.synchronize()
        t_nz1 = time.perf_counter_ns()
        stages['format_cast_nz_copy_ns'] += t_nz1 - t_nz0
```
- **逐段解释**：
  1. 在 `TASK_QUEUE_ENABLE=1` 下，原始 `convert_proj_blk` 本身在每块已包含同步点，因此额外插入的 `torch.npu.synchronize()` 仅带来 `<2.1%`（`+0.33~0.41 s`）开销，却首次把 19.6 s 的黑盒拆出了 `h2d`、`ascendc_kernel`、`post_rearrange_transpose`、`format_cast_nz_copy`、`gmm_compute` 等 10 个阶段。
  2. 注意第 239 行暴露了原版 `mxfp4_fused_op.py` 的潜在 Bug：`out_nz is None` 时 `torch.empty(...)` 分配的是 `ND` 而不是 `FRACTAL_NZ`，使 `out_nz[c:ce].copy_(nz)` 白白做了一次 `NZ→ND` 反向转换。

#### 片段 1C：C++ 侧零侵入分阶段计时器 `KT_MOE_PHASE_TIMING`（`kt-kernel/operators/llamafile/moe.hpp:216-235, 775-790, 1332-1342`）
```cpp
static inline bool kt_phase_timing_on() {
  static const bool on = std::getenv("KT_MOE_PHASE_TIMING") != nullptr;
  return on;
}
struct KtPhaseAcc {
  uint64_t calls = 0;
  uint64_t quant_ns = 0, gateup_ns = 0, down_ns = 0;
};
inline KtPhaseAcc g_kt_phase_acc[16];
// 在 forward_one() 内：
// kt_pt0 -> [0-miss扫描 + 输入量化] -> kt_pt1 -> [gateup + SwiGLU + Q8_0] -> kt_pt2 -> [down] -> kt_pt3
// 每个 tp_part_idx 写独立槽位 g_kt_phase_acc[tp_part_idx & 15]，无需原子操作；
// 槽位 15 专用于 merge_results()：
// fprintf(stderr, "[KT_PHASE tp%d] n=%llu avg/layer-call: quant=%.1fus gateup=%.1fus down=%.1fus\n", ...);
```
- **逐段解释**：未设环境变量时仅一次静态 `bool` 分支判断，无扰动；开启后按 `tp_part_idx`（0..3 对应 4 个 NUMA 池）无锁累加 `quant / gateup / down` 纳秒耗时，每 `KT_MOE_PHASE_TIMING_INTERVAL`（Step 0 设为 `430`，即每 10 token）打印一次，精确暴露了 Socket 1 `tp2` 的 NUMA 尾延迟。

### 1.5 实验硬件、配置和测试负载
- **四轮递进实验严格分列**：
  1. **初始部署验收（2026-11-04）**：NPU 2，`TP1/K32/96t/4-NUMA`，`context=8192, chunk=512, mf=0.81`，3 条短对话验收（`巴黎` / `42` / `READY`），不作吞吐成绩。
  2. **首轮固定单卡基线（2026-11-08）**：同容器，合成文本 `149 / 2066 / 6170` tokens，`max_tokens=256`，`temperature=0`，自然停止（输出 `249 / 111 / 157`），每档 1 预热 + 3 正式。
  3. **单卡流式预填 A/B（2026-11-25，`prefill-20261125-224217-first`）**：冻结 `144 / 1024 / 4096 / 7168 → 64`（`ignore_eos=True`），三阶段 `baseline` / `stream` / `bundle`（`stream + DYN_RESIDENT + SIDE_STREAM`），36 正式 + 12 预热 + 6 短功能。
  4. **教程 32K 容量基准（2026-11-26，分两批）**：短批 `table12`（`118–7823`, `K=32, mf=0.81, 32t/1-pool, cpuset 0-39`, NPU5 有 vLLM）；长批 `hardwarelong`（`15568 / 31540 → 1000`, `K=28, mf=0.775, swa_ratio=0.5, max_total_tokens=73728`, `full=73728 / SWA=36864`, NPU5 空闲）。
  5. **Step 0 关键路径拆解（2026-11-27，`step0-20261127-210434-first`）**：NPU 2，`TP1/K32/96t/4-NUMA`，`mf=0.81, max_total_tokens=16384, chunk=8192`，流式全开，两阶段 `clean` vs `profile`，冻结 `1024 / 4096 → 1000`（8 正式 + 4 预热 = 12 条长请求）。

### 1.6 原始数据与指标计算口径
- **统一计算口径**：
  - 客户端 `TTFT = token_events[0].seconds`（首输出 token 到达时刻）；`TPOT = (t_last - t_first) / (N_out - 1)`；`Decode tok/s = 1 / TPOT`。
  - 服务端 `server_prefill_s = prefill_finished_time - forward_entry_time`（含墙钟调度，与客户端 TTFT 差 ~8–12 ms）。
  - Step 0 Decode 三段拆解公式：`① CPU 纯计算 = max_tp * 43 / 1000`；`② 回调桥接与调度 = callback_sync_per_token - max_tp`；`③ 非回调段 = clean_TPOT - callback_sync_per_token`。

#### 表 1-1：早期单卡基线演进数据（分轮次独立记录）
| 轮次与负载 | `baseline` TTFT | `stream` / `bundle` TTFT | `baseline` Decode | `stream` / `bundle` Decode | 备注 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 11-08 普通预填 `149 / 2066 / 6170` | `2.469 / 28.609 / 83.844 s` | — | `15.67 / 15.64 / 15.65 tok/s` | — | 自然停（249/111/157 out） |
| 11-25 冻结 `1024 / 4096 / 7168 → 64` | `13.73 / 52.85 / 91.85 s` | `stream`: `19.57 / 19.75 / 20.11 s`<br>`bundle`: `20.00 / 20.08 / 21.11 s` | `15.06 / 14.88 / 14.81 tok/s` | `stream`: `12.53 / 11.77 / 12.02`<br>`bundle`: `14.65 / 13.55 / 13.38` | `4K/7K` TTFT `2.68×/4.57×`，但 `1K` 反慢 +42.5%，纯 stream decode 跌 17%–21%，HBM `48.7 → 59.7 GiB` |
| 11-26 教程 `15568 / 31540 → 1000` (`K=28, 32t/1-pool`) | — | `21.35 / 24.26 s`（A3 表 `17.5 / 20.4 s`） | — | `9.34 / 8.49 tok/s`（A3 表 `20.48 / 19.84`） | 32K 请求后 HBM `59.98 GiB`（非峰值）；单池 32 核制约 decode |

#### 表 1-2：Step 0 Streaming Prefill 耗时饼图（`step0-20261127-210434-first`，1024 / 4096）
| 阶段 | 1024 (ms) | 1024 占比 | 4096 (ms) | 4096 占比 | 归属代码 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`h2d_ms`** | **`6,789.96`** | **`34.60%`** | **`7,009.83`** | **`34.46%`** | `blk13/blk2.to(dev)`（默认流串行 H2D） |
| **`ascendc_kernel_ms`** | **`4,685.34`** | **`23.87%`** | **`4,681.36`** | **`23.01%`** | `launch_mxfp4_fused_blk` |
| **`post_rearrange_transpose_ms`** | **`4,649.27`** | **`23.69%`** | **`4,668.67`** | **`22.95%`** | `cat + to(fp16) + transpose + contiguous + to(int8)` |
| **`format_cast_nz_copy_ms`** | **`2,258.41`** | **`11.51%`** | **`2,263.84`** | **`11.13%`** | `npu_format_cast(29) + copy_`（ND↔NZ 往返） |
| `resident_gather + mask_update` | `402.65` | `2.05%` | `426.93` | `2.10%` | `_apply_resident_layer_depool` |
| `non_moe_prefill_ms` | `332.67` | `1.70%` | `637.63` | `3.13%` | Attention + Dense + Shared + Embed/LM Head |
| **`gmm_compute_ms`** | **`235.63`** | **`1.20%`** | **`380.91`** | **`1.87%`** | `_streaming_fused_experts` |
| `prefetch_wait_ms` | `126.62` | `0.65%` | `128.81` | `0.63%` | `_prefetch_ensure`（已被掩盖） |
| `chunk_prep_ms` | `112.03` | `0.57%` | `110.82` | `0.54%` | 切片与临时缓冲分配 |
| **合计 (`server_prefill_ms`)** | **`19,625.72`** | **100%** | **`20,341.88`** | **100%** | `clean` TTFT = `19.309 / 19.943 s`（插桩仅 `+1.7%–2.1%`） |

#### 表 1-3：Step 0 Decode 三段拆解与 4-NUMA / Miss 分桶（`clean` `56.481 / 58.168 ms`）
- **三段构成（43 层/token）**：
  - **① CPU MoE 纯计算（`max_tp` = 最慢 `tp2`）**：**`15.14 ms (26.8%)`** / **`16.45 ms (28.3%)`**。其中 `gateup` 占 `9.45 / 10.26 ms`（62%–63%），`down` 占 `4.78 / 5.25 ms`（32%），`quant` 仅 `0.39 / 0.39 ms`；4 池单层均值（4096）：`tp0 354.9 μs (15.26 ms)`、`tp1 366.3 μs`、**`tp2 382.6 μs (16.45 ms)`**、`tp3 374.7 μs`，`tp2 − tp0` 尾延迟达 **`1.12 / 1.19 ms/tok`**。
  - **② CPU 回调桥接与调度（`sync − max_tp`）**：**`5.61 ms (9.9%)`** / **`5.77 ms (9.9%)`**（`sync` 共 `20.753 / 22.215 ms`，每层 ~130–134 μs；且 `profile` 中纯 Python observer 自身就耗 **`3.153 / 3.297 ms/tok`**）。
  - **③ 非回调段（`clean TPOT − sync`）**：**`35.73 ms (63.3%)`** / **`35.95 ms (61.8%)`**（含 `inter_token_gap` `4.465 / 4.495 ms` + 42 层层间 ~`31.3–31.5 ms` = ~`745 μs/层`）。
- **Miss 桶关键拐点（1024 / 4096，各 86,000 次回调，基线命中率 `38.70% / 31.83%`）**：
  - `m=0`（占比仅 `1.03% / 0.48%`）：`sync = 150.8 / 172.4 μs`，`layer_period = 960.8 / 990.8 μs`，`gap = 810.0 / 818.4 μs`。
  - `m=1..6`：`layer_period` 从 `1037.8 / 1068.8 μs` 线性涨至 `1553.3 / 1553.6 μs`（每增加 1 次 miss 净增 **~95–100 μs**，即 **`~98 μs/miss`**），而 `m=0..4` 的 `gap` 稳定在 `796–833 μs`。

### 1.7 正负结果及原因分析
- **推翻三个旧假设**：① `quant` 仅 `0.39 ms` 不是瓶颈；② `0-miss` 层基线仅占 `0.48%–1.03%`（总浪费仅 `0.035–0.067 ms`），但 `m=0` 单层本身仍耗 `151–172 μs` 暴露出巨大的固定桥接成本；③ Prefill 真正计算（`gmm + non_moe`）不足 **5%**，**>93%（~18.4 s）全在权重搬运与格式转换**。
- **直接确立四条优化主线**：Prefill 融合转置/NZ + 异步 H2D（目标池 `11.5–13.9 s`）；Decode 方向 1 纯 C++ 回调 + 活跃态免锁自旋线程池（目标池 `5.6–5.8 ms` + 层间 GIL）；Decode 方向 2 ARM64 NEON 多行核打 `gateup/down`（目标池 `15.1–16.5 ms`）；方向 3 Strata 用实测 `~98 μs/miss` 成本模型做准入。

### 1.8 已证实结论与尚未证实的推断
- **已证实**：Prefill 93%+ 搬运/转换占比；Decode 三段耗时分布；CPU 从 `m=1` 起即在关键路径；`11-26` 32K 单请求 `31540+1000` 可在 `K=28/mf=0.775/SWA=0.5/73728` 通过。
- **尚未证实/建模推断**：`~98 μs/miss` 推导的 Strata 异步 2–3 次净命中回本门槛属成本模型（须靠后续实机验证）；`11-26` 相对 A3 的速度差距受 CPU/NUMA/1-pool 32t/软件差异混杂，不能归因于纯 NPU 代际差距。

### 1.9 实验局限与正确性验证
- Step 0 `clean` 与 `profile` 6 对长请求 **6,000 / 6,000 输出 token IDs 逐位一致**，4/4 短功能通过，80/80 远端证据 SHA 与 4/4 部署源码 SHA 通过；两阶段调度器进程 NUMA 分布完全一致（Node 0–3 `130.7 / 165.2 / 61.1 / 67.5 GiB`）。局限：诊断轮成绩不作正式性能成绩；11-04/08/25/26/27 均未做独立全量任务准确率评测；优雅退出阶段存在已知 `CancelledError` / 退出码 137（`OOMKilled=false`）。

### 1.10 对应 Git Commit、PR 及本地证据路径
- **Commits**：`6b2753a`（11-04 部署）、`964019c`（ModelScope 发布与社区审核）、`acb034d`（11-08 基线）、`d86910a`（11-25 单卡流式）、`831d1b3`（11-26 教程 32K）、`c233d3e`（11-27 Step 0 拆解与路线图）。
- **PR**：`kvcache-ai/ktransformers#2257`（**MERGED** 2026-11-06，仅社区 MXFP4 GGUF 权重链接文档，不含任何性能代码）。
- **本地证据路径**：
  - `reports/2026-11-04-taishan-deepseek-v4-flash/README.md`
  - `reports/2026-11-08-taishan-single-card-baseline/REVIEW.md`
  - `reports/2026-11-25-taishan-prefill-streaming/REVIEW.md`
  - `reports/2026-11-26-taishan-tutorial-benchmark/REVIEW.md`
  - `reports/2026-11-27-taishan-step0-critical-path/{REVIEW.md, kt_step0_profile.py, result-summary.json}`

---

## 第 2 章：Prefill v1～v4 的完整迭代过程

### 2.1 实验动机和初始假设
- **动机**：Step 0 揭示 Streaming Prefill 中 `h2d (6.8–7.0 s) + ascendc_kernel (4.68 s) + post_rearrange_transpose (4.66 s) + format_cast_nz_copy (2.26 s)` 合计占 93%+，而单层 3.423 GB MXFP4 权重在 PCIe Gen4（`25.60 GB/s`）上的物理搬运下限仅 **`133.68 ms/层`（43 层 5.75 s）**。
- **核心假设**：将 MXFP4 解码、per-channel INT8 量化、halfblock 交错重排、转置与 `FRACTAL_NZ` 分形打包全部融进单个 AscendC 核，并在独立 ACL 流上用双缓冲异步 H2D 将核执行完全掩盖在 PCIe 搬运之后，单层延迟应逼近 `133.68 ms` 物理屋顶线，端到端 TTFT 可压缩至 `~10 s`（2× 加速）。

### 2.2 修改前的执行路径
- 同步整层 H2D `blk13 + blk2`（3.423 GB）→ 8 轮 `chunk=32` 串行执行 `mxfp4_fused_blk`（产出 `[Rc, IN]` 两平面 int8）→ 5 个 PyTorch 算子（`cat → to(fp16) → transpose → contiguous → to(int8)`）→ `npu_format_cast(29)` → `copy_` 进 ND 槽触发 `NZ→ND` 反向去格式化。单层耗时 `402–455 ms`，且峰值多占整层输入 + 中间缓冲约 `~1 GB` HBM。

### 2.3 核心源码文件和函数
- **上游化算子库（v2/v3 + chunk=8 提前 H2D）**：
  - `kt-kernel/tools/ascendc_mxfp4/mxfp4_fused_kernel.cpp`：`mxfp4_fused_blk`（旧）、`mxfp4_fused_blk_nz`（Direct-`FRACTAL_NZ` v3 融合核）、`launch_mxfp4_fused_blk_nz`。
  - `kt-kernel/tools/ascendc_mxfp4/mxfp4_fused_op.py`：`_ensure_async_state`、`_can_use_blk_nz`、`convert_proj_blk`、`mxfp4_layer_to_nz_slots_blk_async`（跨 `w13→w2` 统一作业队列、Chunk-0 提前 H2D）。
- **v1/v2/v3/v4 演进与本地拷贝池**：
  - `reports/2026-11-27-taishan-prefill-opt/runs/prefill-opt-20261127-225331-first/mxfp4_fused_fast.cpp`（v1 中止版 `mxfp4_fused_blk_nd_t`）。
  - `reports/2026-11-28-taishan-prefill-v4-numa/{kt_host_copy.cpp, kt_prefill_opt.py}`（v4 NUMA 绑核拷贝池 + ARM64 `STNP` 提示拷贝实现）。
  - `reports/2026-11-30-taishan-dual-card-tp2-step0b/mxfp4_fused_fast.cpp`（TP2 模板化 `mxfp4_fused_blk_nz_impl<S_HALF_T>` 支持 `IN=1024/2048/4096`）。

### 2.4 关键代码片段及逐段解释（重点保留：MXFP4 融合算子与异步 H2D 流水线）

#### 片段 2A：Direct-Contiguous-`FRACTAL_NZ` 融合核（`kt-kernel/tools/ascendc_mxfp4/mxfp4_fused_kernel.cpp:360-636`）
```cpp
// UB 总占用 181.1 KB < 192 KB (dav-c220)：Phase 1 与 Phase 2 非重叠复用 tRowF32 (16 KB) + tScratch12K (12 KB)
constexpr int32_t NZ_S_HALF = 1024;         // 每 strip 1024 编码字节 = 2048 权重 = 64 MXFP4 块
constexpr int32_t NZ_S_NB = 64;             // 每 strip 64 个 E8M0 scale
constexpr int32_t NZ_S_IN = 2048;           // w13 (IN=4096) 仅需 2 strips；w2 (IN=2048) 仅 1 strip
constexpr int32_t NZ_S_BLK_BYTES = 1088;    // 64 * 17 = 34 * 32B（精确 32B 对齐）
constexpr int32_t NZ_STRIP_ROWS = 32;       // FRACTAL_NZ N0=32，一次处理 32 个输出通道行
constexpr int32_t NZ_OUT_BATCH_PAIRS = 4;   // 4 对 = 128 列 = 8 个 16x16 分形块 = 4,096 B 连续突发写

// 硬件 16x16 批量转置配置：单条指令完成 8 个 16x16 half 块转置（取代 v2 的 16 次单块调用 + cpSplit16）
TransDataTo5HDParams transParams8;
transParams8.dstHighHalf = false;
transParams8.srcHighHalf = false;
transParams8.repeatTimes = 8;               // 一次转置 128 列 = 8 tiles
transParams8.srcRepStride = 1;              // 沿 128 列行步进 16 halves (32B)
transParams8.dstRepStride = 16;             // 每个输出 16x16 tile 占 16 个 32B 块

for (uint32_t strip = blkid; strip < totalStrips; strip += nblk) {
    // Phase 1: 解码 + scale + 求整行 amax + INT8 量化 + halfblock 交错，写入 UB 内 qRows[32, IN] (128 KB)
    for (uint32_t k = 0; k < NZ_STRIP_ROWS; k++) {
        for (uint32_t si = 0; si < numStripsIn; si++) {
            DataCopy(bu, gBlocks[(uint64_t)r * nb17 + (uint64_t)si * NZ_S_BLK_BYTES], NZ_S_BLK_BYTES);
            ...
            Gather(offH, blkH, codeOff, 0, NZ_S_HALF);   // UB 内直接解交错 17B/块，主机零重排
            Gather(vlo, lutLo, offU, 0, NZ_S_HALF);      // FP4 E2M1 低/高 4-bit 查表解码
            Gather(vhi, lutHi, offU, 0, NZ_S_HALF);
            Gather(scF, lutE8, scI.ReinterpretCast<uint32_t>(), 0, NZ_S_NB);
            Gather(scHalf, scF, scOff, 0, NZ_S_HALF);
            Mul(vlo, vlo, scHalf, NZ_S_HALF); Mul(vhi, vhi, scHalf, NZ_S_HALF);
            // 累加当前 strip 的绝对值最大值至 rowMax（每行仅做 1 次规约与 1 次 PIPE_ALL）
        }
        // 单次规约求 rowAmax -> acc[k] = rowAmax / 127.0f, inv = 127.0f / rowAmax
        // 缩放裁剪 -> Cast(fp16) -> cpHalfInterleave (dstStride=1 拼出 [lo0..15|hi0..15]) -> Cast(int8) 入 qRows
    }
    DataCopy(gOscale[r0], acc, NZ_STRIP_ROWS);           // 一次性 128B 写回 32 个 oscale

    // Phase 2: 按 128 列（8 个 16x16 分形块）批量转置，直接 4,096 B 连续写入 FRACTAL_NZ [Ec, OUT/32, IN/16, 16, 32]
    const uint64_t nzStripBase = (uint64_t)(e * n1Count + n1) * m1Count * 512;
    for (uint32_t pBase = 0; pBase < nPairs; pBase += NZ_OUT_BATCH_PAIRS) {
        DataCopy(b128A, qRows[pBase * 32], cpGather128);             // 前 16 行 x 128 列
        DataCopy(b128B, qRows[16 * IN + pBase * 32], cpGather128);   // 后 16 行 x 128 列
        Cast(h128A, b128A, RoundMode::CAST_NONE, 2048);
        Cast(h128B, b128B, RoundMode::CAST_NONE, 2048);
        TransDataTo5HD<half>(dstListA, srcListA, transParams8);      // 8x (16x16) 硬件转置
        TransDataTo5HD<half>(dstListB, srcListB, transParams8);
        DataCopy(combH[0], trA, cpMerge128);                         // 交错合并成 16x32 half (8 tiles)
        DataCopy(combH[16], trB, cpMerge128);
        Cast(outBatch, combH, RoundMode::CAST_NONE, 4096);           // 压回 4,096 B int8
        DataCopy(gOut[nzStripBase + (uint64_t)pBase * 1024], outReady, 4096); // dstStride=0 满突发写 HBM!
    }
}
```
- **逐段解释**：
  1. **为什么 v1 失败、v2/v3 成功**：v1 写普通 `ND` 布局（`[Ec, IN, OUT]`）时，每次转置完 32 列必须以 `dstStride=(OUT-32)/32` 做 **32 字节跨步写 HBM**，导致 HBM 写带宽雪崩（仅 `1.054×`）。v2/v3 直接面向昇腾 Cube 核原生消费的 `FRACTAL_NZ` 布局 `[Ec, OUT/32, IN/16, 16, 32]`：同一个 `n1`（32 输出行）的连续 8 个 `m1` 分形块在物理 HBM 中**完全连续（4,096 B, `dstStride=0`）**，既彻底消灭了 PyTorch 转置与 `npu_format_cast`，又打满了 HBM 写带宽。
  2. **v3 相对 v2 翻倍（`284 → 131 ms`）的三大关键**：① `NZ_S_HALF` 从 `512` 翻倍到 `1024`，把 Phase 1 strip 数和内循环 `PipeBarrier` 减半；② Phase 2 用 `TransDataTo5HD<half>(repeatTimes=8)` 批量转置 128 列，彻底删掉 `cpSplit16`，调用数减少 8×；③ 精确规划 UB 复用（Phase 2 复用 Phase 1 失效的 `tRowF32 + tScratch12K`）把总 UB 压在 `181.1 KB < 192 KB` 内，并设置 `blockdim=40` 精确对齐 910B4-1 的 40 个物理 AIV 核（避免 `48/64` 触发尾波调度 ~1.6× 惩罚）。

#### 片段 2B：跨 `w13→w2` 无缝双缓冲异步 H2D + 提前 Chunk-0 掩盖（`kt-kernel/tools/ascendc_mxfp4/mxfp4_fused_op.py:587-662`）
```python
    # 1) 将 w13 与 w2 拼成统一作业队列，彻底消除 w13->w2 边界流水线气泡
    jobs = []
    for host, dst, osc, out_dim, in_dim in ((host_b13, out_w13, osc13, 2 * I, H), (host_b2, out_w2, osc2, H, I)):
        ...
        for c in range(0, E, chunk):  # 默认 chunk=8 -> 共 64 个小块，双缓冲 HBM 仅 2 x 70.25 MiB = 140.5 MiB
            jobs.append((host_base + c * row_bytes, ec * row_bytes, dst_base + c * out_expert_bytes, ...))

    # 2) 在 current_stream.synchronize() 之前就向空闲 dev_bufs[0] 发射 Chunk 0 异步 H2D，
    #    让首块 PCIe 搬运与上一层的 Attention + GMM + resident gather 完全重叠！
    used_kern = [False, False]
    h_ptr0, nbytes0, _, _, _, _, _ = jobs[0]
    acl.rt.memcpy_async(int(dev_bufs[0].data_ptr()), nbytes0, h_ptr0, nbytes0, 1, h2d_stream)
    acl.rt.record_event(h2d_done[0], h2d_stream)

    # 3) 刷新 PyTorch 任务队列，确保上一层 GMM 读完 out_w13/out_w2 后才允许新核覆写
    torch.npu.current_stream(dev).synchronize()
    compute_stream = int(torch.npu.current_stream(dev).npu_stream)

    for idx, (_, _, dst_ptr, osc_ptr, ec, out_dim, in_dim) in enumerate(jobs):
        p = idx & 1
        nxt = idx + 1
        if nxt < len(jobs):
            np_idx = nxt & 1
            if used_kern[np_idx]:
                acl.rt.stream_wait_event(h2d_stream, kern_done[np_idx])  # 等核用完另一块缓冲
            acl.rt.memcpy_async(int(dev_bufs[np_idx].data_ptr()), nnbytes, nh_ptr, nnbytes, 1, h2d_stream)
            acl.rt.record_event(h2d_done[np_idx], h2d_stream)
        acl.rt.stream_wait_event(compute_stream, h2d_done[p])            # 等当前块 H2D 到位
        lib.launch_mxfp4_fused_blk_nz(ctypes.c_void_p(compute_stream), blockdim, P(dev_bufs[p].data_ptr()), ...)
        acl.rt.record_event(kern_done[p], compute_stream)
        used_kern[p] = True
```
- **逐段解释**：
  1. `chunk` 从 v2 的 `32` → v3 的 `16` → v4/`bbb1e18` 的 **`8`**，将双缓冲 HBM 临时占存从 `~562 MiB` 压至 `~140.5 MiB`（同时取消全层 `blk13/blk2` 设备缓冲），流水线启动/收尾气泡同步减半。
  2. **提前 Chunk-0 H2D 的安全性证明**：上一层末尾已对 `compute_stream` 同步，因此 `dev_bufs[0]` 必定空闲；此时先在 `h2d_stream` 发射 Chunk 0 的 `memcpy_async`，再做 `current_stream.synchronize()` 等待上一层 GMM 释放 `out_w13/out_w2`，无任何数据竞争，将孤立单层再从 `142.08 ms` 压至 **`139.53 ms`（PCIe Gen4 屋顶线 95.8%）**。

### 2.5 实验硬件、配置和测试负载
- 全部四代门禁与三轮正式 ABBA（v2 / v3 / v4）均在 TaiShan NPU 2、`TP1/EP1/DP1/K32/96t/4-NUMA`、`mf=0.81, max_total_tokens=16384, chunk=8192` 下运行标准 4 阶段 **`base0 → opt0 → opt1 → base1`**，负载均为冻结 `1024/4096/7168 → 64`（每档 1 预热 + 3 正式）+ `4096 → 1000`（1 正式）= **52 条长请求 + 8 条短功能**。
- **宿主机并发负载区别（严格标注）**：v2 ABBA 与 v3 ABBA 期间 NPU 5 完全空闲；**v4 ABBA 期间宿主机 NPU 5（Socket 1 / Node 2）有外部 vLLM 任务并发运行**（242/729 次采样 `>90 W`，峰值 `212.1 W / 68°C`），恰好与 v4 的 `NUMA_PAIR=2,3` 共享 Node 2 内存控制器。

### 2.6 原始数据与指标计算口径（严格分轮次，绝不混写）

#### 表 2-1：单层微基准与 PCIe Gen4 屋顶线演进（Layer 0，全 256 专家 = 6.44 GB 输出）
| 版本 | 独立 `run_id` | 对照基准 (`ref`) | 优化实测 (`opt`) | 倍数 | 占 PCIe 下限 (`133.68 ms`) | 说明 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **v1 (中止)** | `prefill-opt-20261127-225331-first` | `407.74 ms` | `386.79 ms` | `1.054×` | `34.6%` | 32B 跨步写 ND，优雅中止 |
| **v2 (Direct-NZ)** | `prefill-opt-20261127-225945-v2-nz` | `454.6 ms` | `298.1 ms`（稳态 `297.64`） | `1.525×` | `44.9%` | 核纯耗 `284.32 ms`，仍慢于 PCIe |
| **v3 (Wide-Batched)** | `prefill-opt-20261128-100400-v3-nz` | `404.28 ms` | `146.61 ms`（热稳 `142.08`） | `2.832×` | **`94.1%`** | 核纯耗 **`131.45 ms`** 低于 PCIe！ |
| **v4 (NUMA-STNP+c8)** | `prefill-v4-20261128-114530-numa-stnp` | `405.99 ms` | **`139.53 ms`**（孤立）<br>`145.1 ms`（NPU5 闲 8L 流水） | **`2.910×`** | **`95.8%`**<br>(`92.1%` 流水) | 6L 有 NPU5 干扰稳态 `195.17 ms`；全栈门禁 NPU5 闲 `139.15 ms` |

#### 表 2-2：三轮独立完整 ABBA 端到端实测对比（每轮与本轮 `base0/base1` 对比）
| 独立轮次 | 负载 | 本轮 `base` TTFT | 本轮 `opt` TTFT (`o0 / o1`) | TTFT 提速 | 本轮 `base → opt` TPOT | 本轮总耗时变化 | 请求后 HBM 变化 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Round A: v2**<br>(`225945-v2-nz`) | `1024→64` | `19.704 s` | **`14.739 s`** (`15.00/14.48`) | `1.337×` (−25.2%) | `76.14 → 66.07 ms` (−10.07) | `24.47 → 18.89 s` (−22.8%) | `60,718 → 60,147 MB` (**−570 MB**) |
| | `4096→64` | `20.121 s` | **`15.291 s`** (`15.45/15.13`) | `1.316×` (−24.0%) | `79.08 → 70.60 ms` (−8.48) | `24.95 → 19.69 s` (−21.1%) | |
| | `7168→64` | `20.548 s` | **`15.701 s`** (`15.77/15.63`) | `1.309×` (−23.6%) | `80.66 → 73.02 ms` (−7.64) | `25.58 → 20.28 s` (−20.8%) | |
| | `4096→1000` | `19.864 s` | **`15.280 s`** (`15.46/15.10`) | `1.300×` (−23.1%) | `61.32 → 58.47 ms` (−2.85) | `81.13 → 73.69 s` (−9.2%) | |
| **Round B: v3**<br>(`100400-v3-nz`) | `1024→64` | `19.742 s` | **`11.134 s`** (`11.66/10.60`) | `1.774×` (−43.6%) | `59.21 → 66.86 ms` (+7.65) | `23.50 → 15.26 s` (−35.0%) | `60,718 → 59,868 MB` (**−850 MB**) |
| | `4096→64` | `20.132 s` | **`11.118 s`** (`11.54/10.70`) | `1.812×` (−44.8%) | `78.12 → 71.31 ms` (−6.82) | `25.05 → 15.51 s` (−38.1%) | |
| | `7168→64` | `20.521 s` | **`10.225 s`** (`9.52/10.93`) | `2.008×` (−50.2%) | `80.72 → 71.47 ms` (−9.25) | `25.60 → 14.72 s` (−42.5%) | |
| | `4096→1000` | `20.103 s` | **`9.983 s`** (`9.06/10.90`) | `2.015×` (−50.3%) | `58.53 → 59.69 ms` (+1.17) | `78.57 → 69.62 s` (−11.4%) | |
| **Round C: v4**<br>(`114530-numa-stnp`,<br>⚠️NPU5有外载) | `1024→64` | `19.647 s` | **`9.837 s`** (`9.91/9.77`) | **`1.998×`** (−49.9%) | `70.44 → 56.74 ms` (**−13.69**) | `24.14 → 13.41 s` (−44.4%) | `60,717 → 59,727 MB` (**−990 MB**;<br>峰值 **−370 MB**) |
| | `4096→64` | `19.773 s` | **`10.405 s`** (`10.41/10.40`) | `1.901×` (−47.4%) | `77.37 → 62.46 ms` (**−14.91**) | `24.65 → 14.07 s` (−42.9%) | |
| | `7168→64` | `20.419 s` | **`10.835 s`** (`10.65/11.02`) | `1.886×` (−46.9%) | `80.46 → 71.59 ms` (**−8.87**) | `25.29 → 15.36 s` (−39.3%) | |
| | `4096→1000` | `19.904 s` | **`10.266 s`** (`9.97/10.56`) | `1.940×` (−48.4%) | `60.78 → 59.67 ms` (−1.11) | `80.63 → 69.88 s` (−13.3%) | |

### 2.7 正负结果及原因分析
- **负结果 1（v1 中止）**：写 ND 的 32B 跨步访存导致有效写带宽崩溃（仅 `1.054×`），成为转向 Direct-`FRACTAL_NZ` 的决定性转折。
- **负结果/瓶颈暴露 2（v3 主机拷贝争用与方差）**：v3 虽然把纯核压到 `131.45 ms` 低于 PCIe 下限，但端到端仍滞留在 `10–11 s` 且 `opt0/opt1` 波动 `1–1.8 s`，拆解证实原 32 线程无绑核 Python `torch.copy_` 并发写与 H2D 争抢同节点内存控制器，把每层从 `143.9 ms` 拖慢至 `189–198 ms`（+2.2 s），且写分配污染 L2/L3。
- **正结果（v4 稳定性 + 短解码红利 + HBM 节余）**：即使在 NPU 5 跑满 212 W 外载的逆风下，v4 仍把 `opt0/opt1` 跨加载方差压至 `0.01–0.14 s`，在 `1024/4096→64` 顺带把 TPOT 砍掉 **`13.7–14.9 ms`（+24%）**，并再省 `140 MB` HBM（累计省 `990 MB` 请求后 HBM / `370 MB` 峰值 HBM）。

### 2.8 已证实结论与尚未证实的推断
- **已证实**：v2/v3/v4 Layer 0 全 256 专家 `6,446,645,248 B` 100% 逐字节一致、`gmm_max_abs = 0.0`；孤立单层达 PCIe Gen4 屋顶线 95.8%；三轮 ABBA 正反配对全胜。
- **未证实/边界**：v4 正式 ABBA 因 NPU 5 外载干扰未能测出“空载 43L 8.0–8.5 s”理论极值（后在全栈合体 NPU 5 空载轮测得 `9.45 / 9.69 s`）；`1024` 阈值在 2× 加速后是否需要微调 `KT_PREFILL_STREAM_THRESHOLD` 未单独扫描。

### 2.9 实验局限与正确性验证
- v2 / v3 / v4 三轮各自 `52/52` 长请求 `output_ids` 100% Bit-Exact、`8/8` 短功能全过、全部远端产物与源码 SHA-256 0 失配。局限：仅测单卡 `IN ∈ {2048, 4096}`（双卡 TP2 `IN=1024` 在 11-30 Step 0b 扩展）。

### 2.10 对应 Git Commit、PR 及本地证据路径
- **Commits**：`96bfc72`（v2 ABBA + v1 中止归档）、`04930f3`（v3 ABBA）、`ef767d6`（`kt-kernel` Direct-`FRACTAL_NZ` + 异步 H2D）、`72b25d1`（v4 NUMA-STNP ABBA）、`bbb1e18`（`kt-kernel` `chunk=8` + 提前 Chunk-0 H2D）。
- **PR**：
  - `kvcache-ai/ktransformers#2291`（**OPEN**，2026-11-28，commit `3a7973c`，含 Direct-`FRACTAL_NZ` 核与异步 H2D 流水线，**不含 v4 NUMA-STNP 拷贝池与 TP2 `I=1024`**）。
  - `kvcache-ai/ktransformers#2292`（**OPEN**，2026-11-28，commit `c50ece7`，叠在 `#2291` 之上，仅默认 `chunk=8` 与提前 Chunk-0 H2D）。
- **本地证据路径**：
  - `reports/2026-11-27-taishan-prefill-opt/{REVIEW.md, result-summary.json}`
  - `reports/2026-11-28-taishan-prefill-v4-numa/{REVIEW.md, kt_host_copy.cpp, kt_prefill_opt.py, result-summary.json}`
  - `kt-kernel/tools/ascendc_mxfp4/{mxfp4_fused_kernel.cpp, mxfp4_fused_op.py, test_mxfp4_fused_op.py}`

---

## 第 3 章：`mmap`、`aclrtHostRegister`、COW、NUMA 与 ARM64 `STNP` 实验

### 3.1 实验动机和初始假设
- **动机**：Prefill v3 将孤立单层压缩至 `142.08 ms`（43 层理论 `6.11 s`），但端到端仍需 `10.0–11.1 s`，中间存在 **`~2.2–2.4 s`** 主机拷贝放大效应。自然产生两个递进问题：
  1. **零拷贝假设**：能否通过 `aclrtHostRegister` 把只读 GGUF `mmap` 物理页直接钉住做零拷贝 PCIe DMA，彻底跳过 `mmap → 锁页缓冲` 的 3.423 GB/层 主机拷贝？
  2. **低争用、低缓存污染拷贝假设**：若零拷贝受驱动阻断，能否通过 NUMA 节点拷贝线程绑定 + ARM64 非临时存储提示指令 `STNP`（Store Pair with Non-temporal Hint）降低大块流式拷贝对 DDR4 写分配（RFO）与 L2/L3 缓存的干扰？
  3. **后期双卡 NUMA 追问（12 月 1 日 Step 2A）**：Step 2b 观测到 Rank 1 匿名大页 98% 落在 Socket 0，是否应对锁页缓冲调用 `mbind()` 强制绑到本地 Socket？

### 3.2 修改前的执行路径
1. **Prefill 主机搬运旧路径**：`kt_stream_prefill.py` 的 `_fill_stage` 使用 32 个未绑核 Python 线程执行跨步 `TensorIterator` `torch.copy_`（`b13[:, :I].copy_(gate)`），以常规写分配（Write-Allocate / RFO）模式将 `3.423 GB/层 × 43 = 147.2 GB` 写入同一 NUMA 节点的锁页缓冲——既抢占同节点 DDR4 控制器，又把 32 MB/NUMA 的 L3 缓存彻底冲刷干净。
2. **CPU MoE 权重加载路径（`moe.hpp:479-559`）**：单 NUMA（`tp_count == 1`）时 `LLAMA_MOE_TP::load_weights` 直接别名复用只读 GGUF `mmap`（`m_weights_aliased_ = true`，省去 ~138 GB `RssAnon`）并调用 `madvise(..., MADV_WILLNEED)` 异步预读；而在 TaiShan 4-NUMA（`tp_count == 4`）下因 `I_local = 512` 跨步切分，无法别名，须并发 `memcpy` 到各 NUMA 本地堆内存。

### 3.3 核心源码文件和函数
- **ARM64 `STNP` 常驻拷贝池（单卡与双卡 TP2 跨步版）**：
  - `reports/2026-11-28-taishan-prefill-v4-numa/kt_host_copy.cpp`：`copy_bytes`、`worker_main`、`kt_copy_pool_create`、`kt_copy_pool_copy_layer`、`kt_copy_pool_destroy`。
  - `reports/2026-11-30-taishan-dual-card-tp2-step0b/kt_host_copy.cpp`：`copy_bytes_nobarrier`（16B 剩余尾循环适配 TP2 544 B `down` 行）、`nt_store_barrier`、`kt_copy_pool_copy_layer_tp`。
- **锁页缓冲分配与物理落页内核审计**：
  - `reports/2026-11-28-taishan-prefill-v4-numa/kt_prefill_opt.py`：`_alloc_pinned_on_node`、`_ensure_numa_prefetch`、`fill_stage_numa`。
  - `reports/2026-12-01-taishan-step2-probes/kt_prefill_opt.py`：`_audit_pinned_buffers_numa`（解析 `/proc/self/maps`、`/proc/self/numa_maps` 与 aarch64 `SYS_move_pages` syscall 239）。
- **CPU MoE `mmap` 别名与 `MADV_WILLNEED`**：`kt-kernel/operators/llamafile/moe.hpp:479-511`。

### 3.4 关键代码片段及逐段解释（重点保留：`STNP` 汇编、Pinned 分配与 `SYS_move_pages` 审计）

#### 片段 3A：ARM64 `LDP + STNP` 非临时存储拷贝核（`reports/2026-11-28-taishan-prefill-v4-numa/kt_host_copy.cpp:12-53`）
```cpp
static inline void copy_bytes(uint8_t *dst, const uint8_t *src, size_t n, int use_nt) {
#if defined(__aarch64__)
    if (use_nt && n >= 64) {
        // 1) 先把 dst 对齐到 16 字节边界（STNP 要求对齐，避免未对齐惩罚）
        size_t i = 0;
        size_t mis = reinterpret_cast<uintptr_t>(dst) & 15ULL;
        if (mis) {
            size_t head = 16 - mis;
            if (head > n) head = n;
            std::memcpy(dst, src, head);
            i += head;
        }
        // 2) 以 64 字节（1 条完整 Cache Line）为粒度流式拷贝：4x ldp 读 + 4x stnp 非临时存储提示写
        //    [编注] STNP 为 ARM64 架构级非临时提示（hint），提示微架构数据近期不会被 CPU 重读，以期降低写分配（RFO）与缓存污染；
        //    其是否绕过缓存/免除 RFO 取决于鲲鹏 920 微架构实现与目标页内存属性，非架构强制保证。
        for (; i + 64 <= n; i += 64) {
            uint64_t a0, a1, a2, a3, a4, a5, a6, a7;
            const uint8_t *s = src + i;
            uint8_t *d = dst + i;
            __asm__ volatile(
                "ldp %0, %1, [%8, #0]\n"
                "ldp %2, %3, [%8, #16]\n"
                "ldp %4, %5, [%8, #32]\n"
                "ldp %6, %7, [%8, #48]\n"
                "stnp %0, %1, [%9, #0]\n"
                "stnp %2, %3, [%9, #16]\n"
                "stnp %4, %5, [%9, #32]\n"
                "stnp %6, %7, [%9, #48]\n"
                : "=&r"(a0), "=&r"(a1), "=&r"(a2), "=&r"(a3),
                  "=&r"(a4), "=&r"(a5), "=&r"(a6), "=&r"(a7)
                : "r"(s), "r"(d)
                : "memory"
            );
        }
        if (i < n) std::memcpy(dst + i, src + i, n - i);
        // 3) Inner Shareable Store-Store 内存序屏障（dmb ishst，非缓存刷回指令 DC CVAC）：
        //    确保此前存储（含弱序 STNP）在顺序上先于拷贝池同步完成标志与后续触发的 acl.rt.memcpy_async
        __asm__ volatile("dmb ishst" ::: "memory");
        return;
    }
#endif
    std::memcpy(dst, src, n);
}
```
- **逐段解释（严格区分架构规范、微架构行为与实机证据）**：
  1. **常规写分配（RFO）问题**：普通存储指令（如 `stp`）写入一个不在缓存中的 64B Normal Write-Back 缓存行时，常规写分配策略需先从 DDR 读回旧 64B（Read-For-Ownership, RFO），修改后再逐出写回，从而放大 DDR 流量并容易把 32 MiB L3 中的热点数据挤出。
  2. **`STNP` 与 `dmb ishst` 的精确语义边界**：
     - `STNP`（Store Pair with Non-temporal Hint）在 ARMv8 架构规范中是**缓存非临时提示（hint）**，而非架构级强制保证绕过所有缓存层或必然彻底消除 RFO；实际走写合并缓冲直写还是仅降低缓存分配/替换优先级，取决于鲲鹏 920 具体微架构实现与目标页的内存属性。
     - `dmb ishst` 是 Inner Shareable 域内的 **Store-Store 内存序屏障**，保证所有先前的写操作（含允许乱序的 `STNP`）对同域观察者先于后续“拷贝完成”状态发布及主线程发起的 `acl.rt.memcpy_async` 提交生效。**`dmb ishst` 本身不是缓存刷回指令（如 `DC CVAC`）**，不单独负责非一致性 DMA 的缓存一致性；端到端 DMA 可见性依赖硬件 I/O 一致性 / 昇腾驱动 DMA 一致性机制与 `dmb ishst` 顺序保障共同成立（并由 6.447 GB 逐字节校验实证）。TP2 版 `kt_copy_pool_copy_layer_tp` 将 `dmb ishst` 上提到每线程每层末尾发一次，并加入 16B 尾循环无损覆盖 `544 B`（`34×16B`）的 TP2 `down` 跨步切片。

#### 片段 3B：Pinned Buffer 分配与精确物理落页审计（`kt_prefill_opt.py:198-219` & `step2-probes/kt_prefill_opt.py:300-369`）
```python
def _alloc_pinned_on_node(shape, node_id: int):
    import torch
    cpus = _node_cpus(node_id) if node_id >= 0 else []
    old_aff = None
    if cpus and hasattr(os, 'sched_getaffinity'):
        old_aff = os.sched_getaffinity(0)
        os.sched_setaffinity(0, set(cpus))          # 尝试通过亲和性 + zero_() first-touch 控制落页
    try:
        t = torch.empty(shape, dtype=torch.uint8, pin_memory=True)
        t.zero_()
        return t
    finally:
        if old_aff is not None:
            os.sched_setaffinity(0, old_aff)

# 12 月 1 日 Step 2A 精确虚拟地址物理落页审计（Linux aarch64 SYS_move_pages = syscall 239）：
nr_move_pages = 239 if platform.machine() == 'aarch64' else None
# 对 pf['w13'][0/1] (1088 MB) 与 pf['w2'][0/1] (544 MB) 各自等距采样 512 个 4 KiB 页：
rc = libc.syscall(
    ctypes.c_long(nr_move_pages),
    ctypes.c_int(0),              # pid = 0 (当前进程)
    ctypes.c_ulong(n_sample),     # 512 页
    ctypes.byref(pages_arr),      # 精确页对齐 VA 数组
    ctypes.c_void_p(0),           # nodes = NULL -> 只读查询当前物理 NUMA 节点，不做迁移
    ctypes.byref(status_arr),     # 返回节点号或负 errno
    ctypes.c_int(0),
)
```
- **逐段解释**：
  1. 在 v4 与 Strata v2/v3 开发时，先采用了 `_alloc_pinned_on_node`（设亲和性 + `zero_()`）的常规 Linux 首次接触（first-touch）做法；
  2. 随后 12 月 1 日 Step 2A 通过精确 VA 查询 `/proc/self/maps` + `/proc/self/numa_maps` + `SYS_move_pages(nodes=NULL)` 实锤：`torch.empty(..., pin_memory=True)` 底层经 `aclrtMallocHost` 映射的是 `/dev/davinci_manager` 的 `8 TiB` `rw-s` 驱动共享 SVM VMA，**512/512 页全部返回 `-14 (-EFAULT)`**（`VM_IO | VM_PFNMAP`），不受 Linux 常规 `sched_setaffinity` first-touch 或用户态 `mbind()` 控制！

### 3.5 实验硬件、配置和测试负载
- **5 轮单卡 `HostRegister` / `mmap` 探针**：NPU 2，读取 1 GB / 单层 3.423 GB GGUF `memmap`，测试 `MAP_SHARED|PROT_READ`、`MAP_PRIVATE|PROT_READ`、`MAP_PRIVATE|PROT_READ|PROT_WRITE` 与未锁页 `np.memmap` 直传。
- **Prefill v4 NUMA-STNP 门禁与 ABBA**：`prefill-v4-20261128-114530-numa-stnp`（`NUMA_PAIR=2,3`, `COPY_THREADS=24`, `USE_NT=1`, `CHUNK=8`）+ NPU 5 空载 8 层流水探针 + Step 0b TP2 跨步 STNP（`COPY_THREADS=20/24`）。
- **Step 2A 锁页物理落页审计**：`step2-probes-20261201-v1` 双卡 `TP2/K64/c96`（Rank 0 PID 181, Rank 1 PID 182）。

### 3.6 原始数据与指标计算口径

#### 表 3-1：`mmap` / `aclrtHostRegister` / COW 实机探针汇总
| 探针方案 | 返回码 | 实测带宽 / 耗时 | 内存与内核行为 | 结论 |
| :--- | :---: | :--- | :--- | :--- |
| `MAP_SHARED \| PROT_READ` + `aclrtHostRegister` | **`107017`** | 失败 | 昇腾驱动直接拒绝只读共享映射 | 物理阻断 |
| `MAP_PRIVATE \| PROT_READ` + `aclrtHostRegister` | **`107017`** | 失败 | 昇腾驱动直接拒绝只读私有映射 | 物理阻断 |
| `MAP_PRIVATE \| PROT_READ \| PROT_WRITE` + `aclrtHostRegister` | **`0`** | 注册 **`2,531 ms/GB`** (~0.4 GB/s) | 驱动 `devmm_svm` 强制 `FOLL_WRITE` → **100% COW** (`dRssAnon = +1024 MB/GB`) | 不可用（翻倍吃 RAM 且极慢） |
| 未锁页 `np.memmap` 直接 `acl.rt.memcpy_async` | `0` | **`16.19 GB/s`** (`211 ms/层`, 单 `w2` `125.8 ms`) | 驱动内部做额外暂存拷贝 | 劣于双缓冲锁页方案 |

#### 表 3-2：拷贝池带宽、NUMA 落页与 `SYS_move_pages` 实证
- **主机拷贝带宽对照**：未锁页 `np.memmap` 直传 `16.19 GB/s` → 旧 32 线程 Python `_fill_stage` 孤立 `35–41 GB/s`（`83–96 ms`），并发争用下暴跌至 `~17.6 GB/s`（拖累每层 `+50 ms` 至 `189–198 ms`）→ 单卡 STNP 24 线程（Step 0b `NUMA 0,1`）`100.97 ms`（`~33.9 GB/s`）且 **NPU 5 空载 8 层流水稳态达 `145.1 ms/层`（奇层 `139.2–140.7 ms`，92.1% PCIe 屋顶线）** → TP2 跨步 STNP（每卡 `1.711 GB`）：24 线程 `68.54 ms`（`1.47×`），20 线程 `84.13 ms`。
- **Step 2A 锁页审计（`pinned_numa_rank0.json` / `pinned_numa_rank1.json`）**：Rank 0（`0x137fc0000000..0x138122000000`）与 Rank 1（`0x135d40000000..0x135ea2000000`）全部 8 个张量均落在 `0x100000000000–0x180000000000`（`8 TiB` `rw-s` `/dev/davinci_manager`），`numa_policy=default`，`SYS_move_pages` **512/512 返回 `-14 (-EFAULT)`**；热态 `[8]` 批（中位 TTFT `6.79 s`，两轮分别为 `6.756 / 6.815 s`）下 Rank 1 奇层拷贝慢 ~54%（`2646/2435 ms` vs 偶层 `1783/1656 ms`，约 `119 ms/层`），但大部分被 `~155 ms/层` 设备流水掩盖：43 层 **Rank 1 总 `prefetch_wait` 为 `112.04–120.82 ms`（占 `6.79 s` TTFT 的 `1.65%–1.78%`）**，而 Rank 0 总 `prefetch_wait` 为 `57.08–92.35 ms`，因此 **Rank 1 相对 Rank 0 的额外等待差值仅为 `28.47–54.96 ms`（占 `6.79 s` TTFT 的 `0.42%–0.81%`，即 `<0.9%`）**。

### 3.7 正负结果及原因分析
- **负结果（零拷贝失败 & `mbind` 不适用）**：① 昇腾 `devmm_svm` 强制 `FOLL_WRITE` 阻断了文件映射零拷贝，必须保留双缓冲锁页 staging；② `aclrtMallocHost` 走驱动 SVM `VM_PFNMAP`，用户态 `mbind()` 与 `sched_setaffinity` first-touch 均无法直接验证/控制其物理落页，但因设备流水掩盖，Rank 1 相对 Rank 0 的额外等待差值仅 `28.5–55.0 ms`（占 `6.79 s` TTFT `0.42%–0.81%`，即 `<0.9%`；Rank 1 总 `prefetch_wait` 为 `112.0–120.8 ms`，占 `1.65%–1.78%`），故及时止损避免无效驱动层折腾。
- **正结果（NUMA 绑核拷贝池 + `STNP` 提示组合释放 Decode 协同红利）**：Prefill v4 组合不仅稳住了 Prefill 跨加载方差，还把紧随 Prefill 之后的短解码（`1024/4096→64`）TPOT 压低 `13.7–14.9 ms`（+24%），并在全栈合体中让长解码比单独 D1+D2（配旧 `memcpy` 预填）再额外快 `1.5–3.1 ms/tok`。

### 3.8 已证实结论与尚未证实的推断
- **已证实**：
  1. `aclrtHostRegister` 在只读映射报 `107017`、在 `MAP_PRIVATE|RW` 触发 100% COW；
  2. `aclrtMallocHost` 属 `/dev/davinci_manager` `VM_PFNMAP`（`SYS_move_pages` 512/512 返回 `-EFAULT`）；
  3. 热态 `[8]` 批下 Rank 1 总 `prefetch_wait` 为 `112.0–120.8 ms`（占 TTFT **`1.65%–1.78%`**），相对 Rank 0 的额外差值为 `28.5–55.0 ms`（占 TTFT **`0.42%–0.81%` / `<0.9%`**）；
  4. `kt_host_copy.cpp` 的 C++ 拷贝工作线程经 `pthread_setaffinity_np` 严格绑定至目标 NUMA 核，且 v4 组合（绑核拷贝池 + `STNP` + `chunk=8` 提前 H2D）在单卡与 TP2 上均通过逐字节正确性校验并实测提速。
- **未证实/证据边界**：
  1. **Pinned Buffer 物理 NUMA 落页未证实**：`_alloc_pinned_on_node` 虽尝试 `sched_setaffinity` + `zero_()` first-touch，但因 `aclrtMallocHost` 属驱动 `/dev/davinci_manager` `VM_PFNMAP` 黑盒（`move_pages` 返回 `-EFAULT`），用户态**无法证实乒乓锁页缓冲物理页确实分离落在各自请求的 NUMA 节点上**；已证实的“NUMA 隔离”是 **CPU 拷贝线程亲和性绑定**，而非锁页物理内存落页。
  2. **缓存/RFO 机制归因未挂硬件 PMU 直测**：`STNP` 组合带来的 `1.5–3.1 ms` 额外 Decode 加速归因于降低写分配（RFO）与 L2/L3 缓存污染，系基于跨轮次与短解码一致性证据推断，尚未直接挂 Kunpeng 硬件 PMU L2/L3 miss / DDR 读写计数器验证（且 `STNP` 本身为架构级 hint，非强制绕过保证）。
  3. 5 轮 `HostRegister` 探针数字归档于 `2026-11-28-taishan-prefill-v4-numa/REVIEW.md`，原始探针脚本未单独留存在 `runs/` 下。

### 3.9 实验局限与正确性验证
- v4 门禁 `host_b13/host_b2/w13/w2/s13/s2/resident_gather` 全 `True`（`6.44 GB` 逐字节一致）；Step 0b TP2 跨步 STNP `w13/s13` 4/4 逐字节一致。局限：单卡宿主机若 NPU 5（Node 2）存在外部并发负载，`NUMA_PAIR=2,3` 会与 NPU 5 争抢 Node 2 内存控制器，生产单卡在 NPU 5 有载时应改配 `NUMA_PAIR=0,1`（双卡 TP2 配 `NUMA_PAIRS="0,1;2,3"`）。

### 3.10 对应 Git Commit、PR 及本地证据路径
- **Commits**：`72b25d1`（v4 NUMA-STNP）、`ccabae4`（TP2 Step 0b 跨步 STNP）、`5cbc670`（Step 2A 物理落页审计）。
- **PR**：**无上游 PR**（`kt_host_copy.cpp`、`NUMA_PAIR`、`_audit_pinned_buffers_numa` 均为纯本地实验归档）。
- **本地证据路径**：
  - `reports/2026-11-28-taishan-prefill-v4-numa/{REVIEW.md, kt_host_copy.cpp, kt_prefill_opt.py}`
  - `reports/2026-11-30-taishan-dual-card-tp2-step0b/{README.md, kt_host_copy.cpp, runs/dual-tp2-20261130-step0b-v1/summary.json}`
  - `reports/2026-12-01-taishan-step2-probes/{REVIEW.md, kt_prefill_opt.py, runs/step2-probes-20261201-v1/pinned_numa_rank0.json, pinned_numa_rank1.json}`

---

## 第 4 章：Decode D1/D2 的原生回调、WorkerPool、NEON 和归约优化

### 4.1 实验动机和初始假设
- **动机**：Step 0 拆解证明 Decode `56.5 / 58.2 ms` 中，CPU 侧可控池高达 **`~21–22 ms` + 43 次层间 Python GIL 进出**：
  - **方向 1（D1 底座）**：回调桥接与调度 `5.61–5.77 ms`（含 `m=0` 层仍耗 `151–172 μs`）+ 43 次 Python GIL 争抢 + `TaskQueue` 跨线程跳变 + 每 token ~9,116 次 `mutex/cv` 锁唤醒；
  - **方向 2（D2 核与并行）**：CPU 纯计算 `15.14–16.45 ms`（`gateup 9.45–10.26 ms` + `down 4.78–5.25 ms`）因为 `tinyblas_cpu_sgemm.inc` 对 `MXFP4` 无专用多行微内核，退化为逐行跨编译单元调用 `ggml_vec_dot_mxfp4_q8_0`，且 `m_block=32` 在 24 核/NUMA 下存在严重尾波不均、`InNumaPool::curr_` 与 `end_` 存在伪共享、单核内联 `merge_results` 的 BF16 转换反耗 `17–20 μs/层`。
- **初始假设**：
  - D1 用纯 C++ `aclrtLaunchCallback` 绕开 43 层 GIL 与 `TaskQueue` + Dekker 活跃态免锁（mutex-free）自旋快路径 `WorkerPool` + 0-miss 入口短路，可省去 `~4–7 ms/tok`；
  - D2 用 ARM64 NEON 4 行 `MXFP4 × Q8_0` 微内核 + `m_block=8` 原子量化 `gateup` + 软件预取 `down` + 16 路无竞争并行 NEON `merge_results`，可将 CPU 核推向 Kunpeng 920 单 NUMA DDR4 实测带宽高区间（目标逼近 ~60 GB/s/NUMA；理论峰值 93.86 GB/s，独立 STREAM 基线待测），实现 **0-ULP Bit-Exact** 下再降 `~3–4 ms/tok`。

### 4.2 修改前的执行路径
- 每层 NPU Graph 重放时：`torch_npu.npu._launch_host_func` → ACL 报告线程抢占 **Python GIL** → `run_pinned_forward_sync` → `KExpertsCPUBuffer.get_buffer` → `forward_task`（堆分配 `Args`）→ `cpu_infer.submit` → `TaskQueue::enqueue`（`new Node` + `mutex` + `cv.notify_one` 唤醒 `TaskQueue::worker`）→ `cpu_infer.sync`（每层泄漏 `new SyncArgs`，**持 GIL** 阻塞在 `cv.wait`）→ `NumaJobDistributor::do_numa_job`（4× 加锁唤醒）→ `InNumaPool`（每层 96 线程加锁唤醒）→ `LLAMA_MOE_TP::forward_one`（先量化再查活跃专家，逐行调 `ggml_vec_dot_mxfp4_q8_0`，`down` 内层线性查找 `expert_weight`）→ `merge_results`。

### 4.3 核心源码文件和函数
- **D1 底座（Commit `a50ee95` + 原生观测 `a02523f`）**：
  - `kt-kernel/ext_bindings.cpp`：`AscendGraphDirectContext`、`ascend_direct_cb`、`launch_ascend_graph_forward`、`launch_ascend_cpu_mask_publish`、`CPUInfer::sync`（加 `gil_scoped_release`）。
  - `kt-kernel/cpu_backend/cpuinfer.h`：`CPUInfer::sync` 栈分配 `SyncArgs` 修复每层内存泄漏。
  - `kt-kernel/cpu_backend/worker_pool.{h,cpp}`：`ThreadState`（`alignas(64)` + `atomic<bool> sleeping`）、`InNumaPool::do_work_stealing_job_async` / `worker_thread` / `wait`、`NumaJobDistributor::do_numa_job` / `worker_thread`。
  - `kt-kernel/python/experts_base.py`：`KExpertsCPUBuffer.get_buffer`（含 `_qlen_cache`）、`BaseMoEWrapper.launch_pinned_forward_direct_ascend`（含 `_ascend_graph_pinned_refs`）。
  - `kt-kernel/operators/moe-tp.hpp`：`TP_MOE_Common::forward`、`record_decode_route`、`maybe_zero_empty_output`、`consume_route_stats`。
  - SGLang 侧（`sglang-pr-ascend-decode` Commit `63f0d6b`）：`npu_cudagraph_backend.py`（`kt_graph_callback_owners` 生命周期托管）、`kt_ep_wrapper.py`（`_submit_npu_graph_callback` 刷新队列后直挂 C++ 回调）。
- **D2 核与并行（Commit `6295a84`）**：
  - `third_party/llamafile/tinyblas_cpu_sgemm.inc:268-377`：通用 4 行 ARM64 NEON `MXFP4 × Q8_0` 微内核。
  - `kt-kernel/operators/llamafile/moe.hpp`：`kt_e8m0_half_lut`、`kt_fp16_to_fp32_fast`、`kt_mxfp4_q8_0_gemv4_neon`、`kt_mxfp4_q8_0_gemv4_short_neon`、`LLAMA_MOE_TP::forward_one`（lines 586–793）、`TP_MOE<LLAMA_MOE_TP>::maybe_zero_empty_output`（lines 1268–1281）、`TP_MOE<LLAMA_MOE_TP>::merge_results`（lines 1285–1343）。
  - `kt-kernel/cpu_backend/worker_pool.{h,cpp}`：`alignas(64) std::atomic<int> curr_` 消除伪共享，`process_tasks` 单条 `fetch_add(1, relaxed)`。

### 4.4 关键代码片段及逐段解释（重点保留：Pinned Buffer、原生回调、WorkerPool、`forward_one`、`merge_results`）

#### 片段 4A：Decode 双缓冲 Pinned Buffer 分配与原生回调指针保活（`kt-kernel/python/experts_base.py:216-293, 739-791`）
```python
class KExpertsCPUBuffer:
    buffer_depth: int = 2
    # 原生任务与图回调持有裸指针，qlen 标量不受 DMA 流事件保护，必须按 (batch_size, depth) 永久缓存防悬空
    _qlen_cache: Dict[Tuple[int, int], List[torch.Tensor]] = {}

    @classmethod
    def get_buffer(cls, hidden_states: torch.Tensor, num_experts_per_tok):
        hidden_size, batch_size = hidden_states.shape[-1], hidden_states.shape[0]
        if batch_size in cls.capture_buffers:
            return cls.capture_buffers[batch_size]
        if batch_size == cls.temp_bs:
            return cls.temp_buffer
        input_tensor_cpu = [torch.zeros((batch_size, hidden_size), device="cpu", pin_memory=True, dtype=torch.bfloat16) for _ in range(cls.buffer_depth)]
        immediate_experts_ids_cpu = [torch.zeros((batch_size, num_experts_per_tok), device="cpu", dtype=torch.long, pin_memory=True) for _ in range(cls.buffer_depth)]
        deferred_experts_ids_cpu = [torch.full((batch_size, num_experts_per_tok), -1, device="cpu", dtype=torch.long, pin_memory=True) for _ in range(cls.buffer_depth)]
        weights_cpu = [torch.zeros((batch_size, num_experts_per_tok), device="cpu", dtype=torch.float32, pin_memory=True) for _ in range(cls.buffer_depth)]
        output_cpu = [torch.zeros((batch_size, hidden_size), device="cpu", pin_memory=True, dtype=torch.bfloat16) for _ in range(cls.buffer_depth)]
        qlen_key = (batch_size, cls.buffer_depth)
        if qlen_key not in cls._qlen_cache:
            cls._qlen_cache[qlen_key] = [torch.full((1,), batch_size, device="cpu", dtype=torch.int32, pin_memory=True) for _ in range(cls.buffer_depth)]
        bsz_tensor_cpu = cls._qlen_cache[qlen_key]
        output_gpu = [torch.zeros((batch_size, hidden_size), device=hidden_states.device, dtype=hidden_states.dtype) for _ in range(cls.buffer_depth)]
        cur_buffer = (input_tensor_cpu, immediate_experts_ids_cpu, deferred_experts_ids_cpu, weights_cpu, output_cpu, bsz_tensor_cpu, output_gpu)
        if batch_size in cls.capture_bs:
            cls.capture_buffers[batch_size] = cur_buffer
        cls.temp_bs, cls.temp_buffer = batch_size, cur_buffer
        return cur_buffer

# 在 BaseMoEWrapper.launch_pinned_forward_direct_ascend() 中：
    current_slot = self.layer_idx % KExpertsCPUBuffer.buffer_depth
    # 将 5 个锁页张量引用挂到 _ascend_graph_pinned_refs（上游 PR #2296 中挂入 graph owners），
    # 确保即使 temp_buffer 轮转，AscendGraphDirectContext 持有的裸指针永不悬空！
    refs.append((bsz_slot_tensor, ids_slot, weights_slot, input_slot, output_slot))
    self.moe.launch_ascend_graph_forward(
        int(cuda_stream), bsz_slot_tensor.data_ptr(), ids_slot.size(-1),
        ids_slot.data_ptr(), weights_slot.data_ptr(), input_slot.data_ptr(), output_slot.data_ptr(), False,
    )
```

#### 片段 4B：纯 C++ NPU Graph 回调与零同步流序 CPU 掩码发布（`kt-kernel/ext_bindings.cpp:496-540, 717-753`）
```cpp
struct AscendGraphDirectContext {
  std::shared_ptr<MoeClass> moe;
  int* qlen_ptr; int k; const int64_t* expert_ids; const float* weights;
  const void* input; void* output; bool incremental;
};
// ACL 报告线程回调入口：零 Python GIL、零 TaskQueue 跳线程、零堆分配，直接跑 TP_MOE::forward()
auto ascend_direct_cb = +[](void* user_data) {
  auto* ctx = static_cast<AscendGraphDirectContext*>(user_data);
  ctx->moe->forward(ctx->qlen_ptr, ctx->k, ctx->expert_ids, ctx->weights, ctx->input, ctx->output, ctx->incremental);
};
// 图捕获期只执行一次：将上下文压入流节点，ACL_CALLBACK_BLOCK 保证后续 H2D 等待 CPU MoE 完成
aclError err = aclrtLaunchCallback(ascend_direct_cb, raw, ACL_CALLBACK_BLOCK, reinterpret_cast<aclrtStream>(stream_handle));

// 原生流序 CPU 掩码发布（commit a02523f，服务 Strata 零同步提交）：
auto cb = +[](void* user_data) {
  std::unique_ptr<AscendCpuMaskBatch> b(static_cast<AscendCpuMaskBatch*>(user_data));
  for (size_t i = 0; i < b->dsts.size(); ++i)
    if (b->dsts[i] && !b->data[i].empty()) std::memcpy(b->dsts[i], b->data[i].data(), b->data[i].size());
  std::atomic_thread_fence(std::memory_order_release);
};
aclrtLaunchCallback(cb, raw, ACL_CALLBACK_BLOCK, reinterpret_cast<aclrtStream>(stream_handle));
```
- **关键陷阱点（SGLang 侧调用顺序）**：在 `kt_ep_wrapper.py` 中，必须先调用 `copy_inputs_to_cpu_buffers(...)`，**之后再读取 `int(stream.npu_stream)`**，利用 `torch_npu` 属性读取自动 flush `TASK_QUEUE_ENABLE=1` 的异步任务队列，确保 D2H 拷贝先于 raw `aclrtLaunchCallback` 进入捕获流！

#### 片段 4C：Dekker 活跃态免锁自旋快路径（保留空闲 `mutex/cv` 休眠）与无伪共享 `WorkerPool`（`kt-kernel/cpu_backend/worker_pool.{h,cpp}`）
```cpp
// worker_pool.h: 各自独占 64B Cache Line，消除多核原子抢任务伪共享
struct alignas(64) ThreadState {
  std::atomic<ThreadStatus> status;
  std::atomic<bool> sleeping{false};
  std::mutex mutex;
  std::condition_variable cv;
};
int end_;
alignas(64) std::atomic<int> curr_;

// worker_pool.cpp: InNumaPool::do_work_stealing_job_async (lines 181-190)
// Dekker 协议快路径：活跃 decode 期间 worker 在 50ms 窗口内自旋，sleeping == false -> 零 mutex/cv！
for (int i = 1; i < worker_count; i++) {  // 跳过 i=0（主调线程自身执行 process_tasks(0)）
  thread_state_[i].status.store(ThreadStatus::WORKING, std::memory_order_seq_cst);
  if (thread_state_[i].sleeping.load(std::memory_order_seq_cst)) [[unlikely]] {
    std::lock_guard<std::mutex> lock(thread_state_[i].mutex);
    thread_state_[i].cv.notify_one();
  }
}
process_tasks(0);

// worker_thread (lines 228-252): 每 4096 次 yield 才读时钟，超 50ms 才按 Dekker 顺序休眠防丢唤醒
if ((++spin_count & 4095u) == 0) {
  if (duration > 50) {
    std::unique_lock<std::mutex> lock(thread_state_[thread_id].mutex);
    thread_state_[thread_id].sleeping.store(true, std::memory_order_seq_cst);
    if (thread_state_[thread_id].status.load(std::memory_order_seq_cst) == ThreadStatus::WAITING) {
      thread_state_[thread_id].cv.wait(lock, [&] {
        return thread_state_[thread_id].status.load(std::memory_order_acquire) != ThreadStatus::WAITING;
      });
    }
    thread_state_[thread_id].sleeping.store(false, std::memory_order_relaxed);
    spin_count = 0;
  }
}
```
- **逐段解释**：`status.store(WORKING, seq_cst)` + `sleeping.load(seq_cst)` 与 worker 侧 `sleeping.store(true, seq_cst)` + `status.load(seq_cst)` 构成经典 **Dekker 双向全序防丢唤醒协议**：两者不可能同时观察到旧值。**必须准确表述其同步设计**：`WorkerPool` **并非全局无锁（lock-free）结构**，其在 `ThreadState` 与 `NumaJobDistributor` 中**仍保留了 `std::mutex` 与 `std::condition_variable` 用于空闲超时（>50 ms）休眠与冷唤醒**；而在活跃解码期间，层间隔仅 `<1–3 ms << 50 ms`，worker 始终处于自旋等待态（`sleeping == false`），从而在热路径上走**免锁（mutex-free）快路径**，绕开了原先每 token ~9,116 次 `mutex/cv` 操作——这也同时埋下了第 7 章 `kt-cpuinfer=128` 零预留核时“永不休眠自旋抢占悬崖”的物理机制（面试高频追问点！）。

#### 片段 4D：CPU MoE `forward_one` — ARM64 NEON 4 行核、`m_block=8` 原子量化 `gateup` 与屋顶线预取 `down`（`kt-kernel/operators/llamafile/moe.hpp:65-200, 586-792`）
```cpp
// 1) ARM64 NEON 4 行 MXFP4 x Q8_0 微内核（0-ULP Bit-Exact）：激活 y0/y1 一次加载复用给 4 行权重 r0..r3
inline void kt_mxfp4_q8_0_gemv4_neon(int nb, const block_mxfp4* __restrict r0, ..., const block_q8_0* __restrict y,
                                     const float* __restrict y_d, float* __restrict out) {
  static constexpr int8_t kMxfp4Vals[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
  const float* __restrict e_lut = kt_e8m0_half_lut();  // 256 项 64B 对齐无分支 E8M0->FP32/2 查表
  const int8x16_t values = vld1q_s8(kMxfp4Vals);
  const uint8x16_t m4b = vdupq_n_u8(0x0f);
  ...
  for (; ib + 1 < nb; ib += 2) {  // 严格保留 ggml_vec_dot_mxfp4_q8_0 的 2-block (s_0 + s_1) 累加序保 0-ULP!
    if (pf_blocks && ib + pf_blocks < nb) {  // 长行 gate/up (nb=128) 提前 16 块软件预取
      __builtin_prefetch(r0 + ib + pf_blocks, 0, 0); ...
    }
    const int8x16_t y0_lo = vld1q_s8(y[ib + 0].qs), y0_hi = vld1q_s8(y[ib + 0].qs + 16);
    const int8x16_t y1_lo = vld1q_s8(y[ib + 1].qs), y1_hi = vld1q_s8(y[ib + 1].qs + 16);
    // 4 行复用 y0/y1：vqtbl1q_s8 查表解码 4-bit -> vdotq_s32 (ARMv8.2 dotprod) -> vfmaq_n_f32 乘 scale 累加
    const int8x16_t q0_lo = vqtbl1q_s8(values, vandq_u8(b0, m4b));
    const int8x16_t q0_hi = vqtbl1q_s8(values, vshrq_n_u8(b0, 4));
    const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), q0_lo, y0_lo), q0_hi, y0_hi);
    S0 = vfmaq_n_f32(S0, vcvtq_f32_s32(p0), e_lut[RP[ib + 0].e] * dy0);
  }
  out[0] = vaddvq_f32(vaddq_f32(s0_0, s0_1)); ...
}

// 2) LLAMA_MOE_TP::forward_one() 核心执行流：
// [A] 入口 0-miss 短路：先于输入量化扫描活跃 CPU 专家并缓存 act_weights_stack[32]
for (int i = 0; i < k; i++) {
  if (config_.should_skip_expert(expert_ids[i])) continue;
  m_expert_id_map_[activated_expert] = expert_ids[i];
  act_weights[activated_expert++] = weights[i];
}
if (activated_expert == 0) { std::memset(output, 0, sizeof(float) * config_.hidden_size); return; }

// [B] 单次输入量化：gate 与 up 的有效 vec_dot_type 同为 Q8_0 时共享 s_gate_input_，并将 FP16 scale 预转 FP32 进 y_gu_d[]
// [C] gate+up 细粒度并行：kGuBlock=8 -> 512/8 = 64 任务/专家（64*m 任务喂饱 24 核，消灭 m_block=32 的 11–33% 尾波）
//     每 4 个 8 行子块 = 32 行 = 1 个 Q8_0 块，用原子计数器 q32_done[g].fetch_add(1, acq_rel) == 3 触发零屏障并行量化！
constexpr int kGuBlock = 8;
pool->do_work_stealing_job(nth_gu * activated_expert, nullptr, [&](int task_id) {
  ...
  kt_mxfp4_q8_0_gemv4_neon(nb_h, g_ptr + 0 * nb_h, ..., y_gu, y_gu_d, g_out);
  kt_mxfp4_q8_0_gemv4_neon(nb_h, g_ptr + 4 * nb_h, ..., y_gu, y_gu_d, g_out + 4);
  kt_mxfp4_q8_0_gemv4_neon(nb_h, u_ptr + 0 * nb_h, ..., y_gu, y_gu_d, u_out);
  kt_mxfp4_q8_0_gemv4_neon(nb_h, u_ptr + 4 * nb_h, ..., y_gu, y_gu_d, u_out + 4);
  for (int j = 0; j < 8; ++j) dst_inter[j] = act_fn(g_out[j], u_out[j], slim);
  const int grp = ith >> 2;  // 4 x 8 = 32 rows
  if (q32_done[act_idx * groups_per_exp + grp].fetch_add(1, std::memory_order_acq_rel) == 3) {
    from_float(s_intermediate_fp32_[act_idx] + grp * QK_MXFP4,
               reinterpret_cast<block_q8_0*>(s_down_input_[act_idx]) + grp, QK_MXFP4, GGML_TYPE_Q8_0);
  }
}, nullptr);

// [D] down 投影（32 行/任务 = 128 任务喂 24 核）：短连续 4 行块（nb_i=16 -> 1,088 B）逐缓存行预取下一 4 行块或下一专家
//     直接累加到栈上 float acc[32]，消除对 s_down_output_ 的全部写流量！
pool->do_work_stealing_job(nth_down, nullptr, [&](int task_id) {
  const int r0 = task_id * eff_down_blk;
  float acc[32] = {};
  for (int expert_idx = 0; expert_idx < activated_expert; ++expert_idx) {
    const block_mxfp4* d_ptr = down_all + (static_cast<size_t>(expert_id) * H + r0) * nb_i;
    const block_mxfp4* next_exp_ptr = /* 下一个激活专家的同 r0 起始地址 */;
    for (int rr = 0; rr < eff_down_blk; rr += 4) {
      const block_mxfp4* pf = (rr + 4 < eff_down_blk) ? (d_ptr + (rr + 4) * nb_i) : next_exp_ptr;
      float tmp4[4];
      kt_mxfp4_q8_0_gemv4_short_neon(nb_i, d_ptr + rr * nb_i, pf, y_d_blk, y_d_sc, tmp4);
      acc[rr + 0] += tmp4[0] * ew; acc[rr + 1] += tmp4[1] * ew;
      acc[rr + 2] += tmp4[2] * ew; acc[rr + 3] += tmp4[3] * ew;
    }
  }
  std::memcpy(output + r0, acc, sizeof(float) * eff_down_blk);
}, nullptr);
```

#### 片段 4E：NUMA 0 子池 16 路并行 NEON `merge_results`（`kt-kernel/operators/llamafile/moe.hpp:1285-1343`）
```cpp
void merge_results(int qlen, void* output, bool incremental) {
  auto pool = this->config.pool;
  const int H = config.hidden_size;            // 4096
  int num_chunks = (hblck == 1) ? std::clamp(H / 256, 1, 32) : 1; // H=4096 -> 16 块 x 256 元素
  const int chunk = (H + num_chunks - 1) / num_chunks;
  // 借助活跃态免锁自旋快路径（~1.5 us），在 NUMA 0 子池 16 路并行做 4-NUMA FP32 累加 + BF16 转换（区间互斥无需加锁）
  pool->do_work_stealing_job(
      qlen * num_chunks, nullptr,
      [this, output, incremental, H, htype, hsz, hblck, num_chunks, chunk](int task_id) {
        const int token_nth = task_id / num_chunks;
        const int c = task_id % num_chunks;
        const int e0 = c * chunk, e1 = std::min(H, e0 + chunk);
        float* base0 = local_output_numa[0] + token_nth * H;
        if (incremental) {
          to_float((uint8_t*)output + (size_t)(token_nth * H + e0) * hsz / hblck,
                   local_output + token_nth * H + e0, e1 - e0, htype);
          for (int e = e0; e < e1; e++) base0[e] += local_output[token_nth * H + e];
        }
        for (int i = 1; i < this->tp_count; i++) {
          const float* basei = local_output_numa[i] + token_nth * H;
          int e = e0;
#if defined(__aarch64__)
          for (; e + 4 <= e1; e += 4)
            vst1q_f32(base0 + e, vaddq_f32(vld1q_f32(base0 + e), vld1q_f32(basei + e)));
#endif
          for (; e < e1; e++) base0[e] += basei[e];
        }
        from_float(base0 + e0, (uint8_t*)output + (size_t)(token_nth * H + e0) * hsz / hblck, e1 - e0, htype);
      },
      nullptr);
}
```
- **逐段解释**：D1 最初尝试在回调线程上单核内联做 NEON `vaddq_f32 + from_float(BF16)`，但实测单核转 4,096 个 BF16 耗时高达 `17.0–20.4 μs/层`；D2 将其改为在 **NUMA 0 子线程池**上按 `4096 / 256 = 16` 个互不重叠输出区间并行归约（无需对输出元素加锁），借助活跃态免锁自旋快路径唤醒把 `merge_results` 压到 **`6.5–7.4 μs/层`（2.75× 提速）**。

### 4.5 实验硬件、配置和测试负载
- 均在 TaiShan NPU 2（NPU 5 完全空闲 `45–47°C`）、`TP1/EP1/DP1/K32/96t/4-NUMA`、**关闭 Prefill v4（`KT_PREFILL_OPT=0`，沿用旧流式预填以严格隔离 Decode 净收益）**下执行标准 4 阶段 ABBA（`base0 → opt0 → opt1 → base1`）：
  - **Round 1（仅 D1）**：`decode-d1-20261128-134600-cpp-cb`（32 请求 + 8 短功能）。
  - **Round 2（D1+D2）**：`decode-d2-20261128-152000-neon-mxfp4`（24 请求 + 8 短功能）。

### 4.6 原始数据与指标计算口径（严格分轮次）

#### 表 4-1：微基准与冷态 DDR4 带宽核验
- **Layer 0 43 层 `NPUGraph` 门禁（L3 热态，4K 真实 Miss 分布加权，8/8 Bit-Exact）**：
  - D1 轮：`16.863 → 12.786 ms`（**−4.077 ms / `1.319×`**，`m=0` 从 `8.034 → 2.264 ms` `3.55×`）。
  - D1+D2 轮：`17.091 → 10.498 ms`（**−6.593 ms / `1.628×`**，`m=4` 从 `16.710 → 10.340 ms` `1.62×`）。
  - 全栈轮（叠原生计数）：`17.216 → 10.040 ms`（**−7.176 ms / `1.715×`**；原生路由计数仅增 **`+0.061 ms/tok`**，较 Step 0 Python observer `3.15–3.30 ms` 快 **>50×**）。
- **DDR4 冷态 `m=4` 带宽门禁（56 组不重合集合扫满全部 224 CPU 专家；按 `H=4096, I=2048, 4-NUMA` 精确核算为 `224 × 3.1875 MiB = 714.0 MiB ≈ 748.7 MB/NUMA >> 32 MiB L3`；注：原 `hardware_gate.py` / `REVIEW.md` 注释误写为 `144 MB/NUMA`，实际冷态工作集更大，仍彻底超出 L3）**：
  - 43 层墙钟：`24.872 → 21.161 ms`（`−3.711 ms/tok`）。
  - `KT_MOE_PHASE_TIMING`（D1 → D2）：`gateup` `174.1 → 143.6–149.6 μs/层`（按 `4×2×4096×512×17/32 = 8,912,896 B/NUMA` 折算有效权重读取带宽 **`~60.5 GB/s/NUMA`**，占单 NUMA DDR4 理论峰值 `93.86 GB/s` 的 **`64.5%`**）；`down` `105.0 → 77.1–78.9 μs/层`（按 `4×4096×512×17/32 = 4,456,448 B/NUMA` 折算 **`~57.5 GB/s/NUMA`**，占理论峰值 **`61.3%`**，4 NUMA 偏斜收窄至 `1.8 μs` 内）；`merge` `20.4 → 7.4 μs/层`（**`2.75×`**）；纯 C++ 43 层合计 `13.31 → 10.55 ms/tok`（增量 `−2.76 ms`）。
  - **屋顶线口径说明**：原 D2 归档报告曾称 `~60.5 / 57.5 GB/s/NUMA` 达 “DDR4 屋顶线 96%–100%”，系对照未实测的 ~60 GB/s 工程经验估测值；截至 2026-12-06 时尚未补测独立 `STREAM` 基线，**该缺口已于 2026-12-07 P0-1 补齐（见第 11.1 节）**：同机 24 核/NUMA 实测纯读屋顶线 `66.49–66.73 GB/s`（`STREAM Triad 54.71–55.27 GB/s`），据此精确标定 `gateup / down` 分别为实测纯读屋顶线的 **`91.0% / 86.5%`**（理论峰值 `93.86 GB/s` 的 `64.5% / 61.3%`）。

#### 表 4-2：两轮独立完整 ABBA 端到端实测（严格隔离，均 `KT_PREFILL_OPT=0`）
| 轮次 (`run_id`) | 负载 | `base` TPOT (`b0/b1`) | `opt` TPOT (`o0/o1`) | TPOT 变化 (`fwd/rev`) | Decode (`base → opt`) | 稳态 `tok 200..1000` | TTFT (`base → opt`) | 总耗时变化 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Round 1: D1**<br>(`134600-cpp-cb`) | `1024→1000` | `57.236 ms` (`57.48/57.00`) | **`51.107 ms`** (`51.29/50.93`) | **`−6.129 ms` (−10.71%)**<br>(`−6.19 / −6.07`) | `17.47 → 19.57` (`1.120×`) | `54.45 → 48.03 ms` (`20.82`) | `20.48 → 22.64 s` (+2.17s*) | `77.66 → 73.70 s` (−5.09%) |
| | `4096→1000` | `57.788 ms` (`57.85/57.73`) | **`50.732 ms`** (`51.10/50.36`) | **`−7.055 ms` (−12.21%)**<br>(`−6.75 / −7.37`) | `17.31 → 19.71` (`1.139×`) | `55.51 → 48.46 ms` (`20.63`) | `20.80 → 23.47 s` (+2.67s*) | `78.53 → 74.15 s` (−5.58%) |
| **Round 2: D1+D2**<br>(`152000-neon`) | `1024→1000` | `58.427 ms` (`57.00/59.86`) | **`47.765 ms`** (`48.03/47.50`) | **`−10.661 ms` (−18.25%)**<br>(`−8.97 / −12.35`) | `17.13 → 20.94` (`1.223×`) | `55.49 → 44.79 ms` (**`22.33`**, 峰 `22.51`) | `19.90 → 19.62 s` (−0.27s) | `78.26 → 67.34 s` (**−13.96%**) |
| | `4096→1000` | `59.563 ms` (`58.12/61.01`) | **`48.184 ms`** (`48.37/48.00`) | **`−11.379 ms` (−19.10%)**<br>(`−9.75 / −13.01`) | `16.80 → 20.75` (`1.236×`) | `56.92 → 45.47 ms` (**`21.99`**, 峰 `22.13`) | `20.08 → 20.10 s` (+0.02s) | `79.59 → 68.24 s` (**−14.27%**) |
| | `4096→64` | `81.692 ms` (`79.51/83.87`) | **`71.015 ms`** (`70.52/71.51`) | `−10.677 ms` (−13.07%) | `12.25 → 14.08` (`1.150×`) | — | `20.20 → 20.07 s` | `25.35 → 24.55 s` (−3.17%) |

*\*D1 轮旧预填 TTFT 出现 `+2.17~3.24 s` 异常，经 `/proc/self/task/*/stat` 2 秒空闲检查证实 96 个 `numa_*` 线程 0 ticks 正常休眠，且在 D1+D2 轮彻底消失（`−0.27 / +0.02 s`）。*

### 4.7 正负结果及原因分析
- **超预期正结果**：D1 端到端收益（`−6.13 ~ −7.06 ms`）大于孤立门禁（`−4.08 ms`），原因在于消除 43 次/token Python GIL 进出后，同时消除了 ACL 回调线程与 SGLang 调度线程之间的 GIL 争抢；D2 在 DDR4 冷态将 `gateup/down` 有效权重读取带宽推至 **`60.5 / 57.5 GB/s/NUMA`**（占理论峰值 `93.86 GB/s` 的 `64.5% / 61.3%`），已进入高度内存带宽受限区间（精确物理持续带宽占比待独立 `STREAM` 补测标定）。
- **负结果与迭代修正**：① D1 最初把 `merge_results` 改成单核内联 NEON，反而因单核 BF16 转换耗 `20.4 μs` 变慢，D2 改 NUMA 0 子池 16 路并行 NEON 才获 `2.75×`；② D2 轮未开 Prefill v4 时，`1024→64` 短解码受旧 `memcpy` 预填干扰抖动极大（`base0 51.30 ms` vs `base1 79.91 ms`），直至第 5 章全栈合体才收敛。

### 4.8 已证实结论与尚未证实的推断
- **已证实**：D1 43/43 层零 Python GIL 直通；D2 0-ULP Bit-Exact 且冷态 `m=4` 有效权重带宽达 `60.5 / 57.5 GB/s/NUMA`（`93.86 GB/s` 理论峰值的 `64.5% / 61.3%`）；两轮独立完整 ABBA 正反配对全胜，零额外 HBM 占用（`60,287–60,718 MB` 持平）。
- **未证实/适用边界**：① 独立 `STREAM` 可持续 DDR4 内存带宽基线尚未实机补测，故不直接断言 `60.5 GB/s` 即等于 100% 物理内存带宽极限；② D2 的 NEON 快核仅覆盖 `LLAMA_MOE_TP::forward_one`（`qlen < group_min_len = 10`），`forward_many` 仍走通用 `llamafile_sgemm` 且硬编码 `m_block = QK_K = 256`（由第 8 章探针 2B 实锤）；③ `launch_pinned_forward_direct_ascend` 在开启 `max_deferred_experts_per_token > 0` 时主动回退 Python 回调。

### 4.9 实验局限与正确性验证
- D1 `32/32`（>8,500 tok）与 D1+D2 `24/24` 长请求 `output_ids` 100% Bit-Exact，`8/8` 短功能全过，`43/43` `[KT FAST CB AUDIT]` 与 `[KT SIDE AUDIT]` 命中，门禁 `8/8`（`m=0..6` + `qlen=4`）0-ULP 一致。局限：冻结提示逐位一致不替代独立任务准确率评测。

### 4.10 对应 Git Commit、PR 及本地证据路径
- **Commits**：`a50ee95`（D1 核心）、`b874b49`（D1 报告）、`6295a84`（D2 核心）、`5940eb9`（D1+D2 报告）、`a02523f`（原生路由计数与零同步 CPU 掩码发布）。
- **PR**：
  - `kvcache-ai/ktransformers#2296`（**MERGED，2026-12-14 合并上游！** 创建于 2026-11-29，分支 `perf/ascend-decode-d1-d2`，含 commits `adf639d`, `ea3f6a8`, `9bbf4c3`，覆盖 D1+D2 核心与单测；**不含 `a02523f` 原生路由计数/掩码发布与 Strata**）。
  - `Pan-Boyi/sglang#5`（**OPEN**，2026-11-29，commit `63f0d6b`，SGLang 侧 `KT_DECODE_FAST_CB=1` 与图生命周期托管配套改动）。
- **本地证据路径**：
  - `reports/2026-11-28-taishan-decode-d1-cpp-callback/{REVIEW.md, result-summary.json}`
  - `reports/2026-11-28-taishan-decode-d2-neon-mxfp4/{REVIEW.md, result-summary.json}`
  - `kt-kernel/{ext_bindings.cpp, python/experts_base.py, cpu_backend/worker_pool.{h,cpp}, operators/moe-tp.hpp, operators/llamafile/moe.hpp}`
  - `third_party/llamafile/tinyblas_cpu_sgemm.inc`

---

## 第 5 章：全栈合体实验（Prefill v4 + Decode D1+D2）及未完成 `base1` 的原因

### 5.1 实验动机和初始假设
- **动机**：Prefill v4（TTFT ~2.0×，省 370 MB 峰值 HBM）与 Decode D1+D2（TPOT −19%，稳态 22.0–22.5 tok/s）各自通过了独立 ABBA，但在合并部署时需验证：① 两者叠加是否存在资源/流/线程池干扰；② 是否同时兑现 `2× TTFT + 22–23 tok/s Decode + −370 MB HBM` 且 100% Bit-Exact；③ 同步在同容器门禁中标定方向 3（Strata）的原生 C++ 基元（路由计数、零同步掩码发布、Tier 1/2 异步换入与 Prefill Runner-Up 留存代价）。
- **初始假设**：合并后至少保持两者收益叠加（“1+1=2”），且若 Prefill v4 的 ARM64 `STNP` 消除 L2/L3 污染，Decode TPOT 有望进一步释放协同红利（“1+1>2”）。

### 5.2 修改前的执行路径
- 此前独立轮次中，Prefill v4 轮运行在旧版 Python 回调 + 逐行 `ggml_vec_dot` Decode 底座上；而 Decode D1+D2 轮特意关闭了 `KT_PREFILL_OPT=0`，运行在旧版 `memcpy` + PyTorch 转置流式预填上（存在严重的预填后 L3 污染与 20 s 长 TTFT）。

### 5.3 核心源码文件和函数
- **合体组件**：
  1. Prefill v4：`mxfp4_fused_fast.cpp`、`kt_host_copy.cpp`、`kt_prefill_opt.py`（`KT_PREFILL_OPT=1, CHUNK=8, NUMA_PAIR=2,3, COPY_THREADS=24, USE_NT=1`）。
  2. Decode D1+D2：`kt_kernel_ext`（合入 `a50ee95 + 6295a84 + a02523f`，SHA-256 `84b10855...662`）+ SGLang `KT_DECODE_FAST_CB=1`。
  3. 方向 3 原生 C++ 基元（Commit `a02523f`）：`TP_MOE_Common::record_decode_route`（`moe-tp.hpp:59-79`，单归属入口无锁计数，位于 `maybe_zero_empty_output` 与 `do_numa_job` 之前）与 `launch_ascend_cpu_mask_publish`（`ext_bindings.cpp:717-753`）。

### 5.4 关键代码片段及逐段解释

#### 片段 5A：无锁单归属入口路由计数（`kt-kernel/operators/moe-tp.hpp:59-79, 249-262`）
```cpp
inline void record_decode_route(int k, const int64_t* expert_ids) {
  const int n_exp = config.expert_num;
  uint64_t hits = 0;
  for (int i = 0; i < k; ++i) {
    const int64_t eid = expert_ids[i];
    if (eid >= 0 && eid < n_exp) {
      route_counts_[eid].fetch_add(1, std::memory_order_relaxed);
      if (config.should_skip_expert(eid)) hits += 1;
    }
  }
  route_steps_.fetch_add(1, std::memory_order_relaxed);
  route_choices_.fetch_add(static_cast<uint64_t>(k), std::memory_order_relaxed);
  if (hits) route_hits_.fetch_add(hits, std::memory_order_relaxed);
  if (hits == static_cast<uint64_t>(k)) route_zero_miss_steps_.fetch_add(1, std::memory_order_relaxed);
}

void forward(int* qlen_ptr, int k, const int64_t* expert_ids, const float* weights, const void* input, void* output, bool incremental) {
  int qlen = *qlen_ptr;
  // 1) 在 0-miss 短路与 4-NUMA 扇出之前计数：零 GIL、不重复计 4 次、不漏计 0-miss 层！
  if (qlen == 1 && route_stats_enabled_.load(std::memory_order_relaxed)) [[unlikely]] {
    record_decode_route(k, expert_ids);
  }
  // 2) 0-miss 入口短路：全部命中 NPU 时直接 memset 0 (<0.5 us) 返回，跳过 4-NUMA 唤醒与 merge
  if (maybe_zero_empty_output(qlen, k, expert_ids, output, incremental)) return;
  config.pool->dispense_backend()->do_numa_job([&](int numa_id) {
    tps[numa_id]->forward(qlen, k, expert_ids, weights, input, this->local_output_numa[numa_id]);
  });
  merge_results(qlen, output, incremental);
}
```
- **逐段解释**：
  1. 计数挂在 `TP_MOE_Common::forward` 逻辑入口（单线程执行），彻底避免 4 个 NUMA 分片重复计数，且能在 `0-miss` 短路前完整记录 `route_zero_miss_steps_`；
  2. Python 侧在窗口边界调 `consume_route_stats()` 用 `exchange(0, acq_rel)` 原子取走并清零，支持 Overlap 调度下零锁消费，实测仅增 **`+0.061 ms/tok`**（较 Step 0 Python observer `3.15–3.30 ms` 快 >50×）。

### 5.5 实验硬件、配置和测试负载
- **运行 ID**：`fullstack-v4-d1d2-20261128-175600-final`（TaiShan NPU 2，NPU 5 全程空闲 `44–45°C / 72.8–74.3 W`），`TP1/EP1/DP1/K32/96t/4-NUMA`，`mf=0.81, max_total_tokens=16384, chunk=8192`。
- **计划阶段**：`base0 → opt0 → opt1 → base1`；每阶段覆盖 `1024/4096 → 1000` 与 `1024/4096/7168 → 64`。
- **实际完成阶段**：完整通过 **`base0`、`opt0`、`opt1`**（3 次独立加载，**24/24 请求** = 15 正式 + 9 预热，6/6 短功能），**未启动 `base1`**。

### 5.6 原始数据与指标计算口径

#### 表 5-1：硬件门禁与方向 3 原语标定（`fullstack-hardware-gate.json` & `d3-primitive-probe.json`）
- **Decode D1+D2 门禁**：8/8 Bit-Exact（`m=0..6` + `qlen=4`）；4K 加权 43 层 `NPUGraph` 重放 **`17.216 → 10.040 ms`（−7.176 ms / `1.715×`）**；`route_counter_exact = True`（`+0.061 ms/tok`）；`zero_sync_mask_publish_20steps_exact = True`（20/20 连续翻掩码零同步逐位一致）。
- **Prefill v4 门禁**：Layer 0 全 256 专家 `6.44 GB` `gmm_max_abs = 0.0`，单层 **`401.75 → 139.15 ms`（`2.887×`）**。
- **D3 硬件原语实测**：Tier 1 锁页 H2D `1,141 μs`（1 exp）/ `8,109 μs`（8 exp, `~21.5 GB/s`）；Tier 2 在线 MXFP4→NZ（`ec=1`）`bd8=3,189 μs / bd16=1,899 μs / bd40=1,275 μs`（较旧转换快 ~12×）；Phase 2 D2D commit `52.8 μs`（1 exp）/ `341.2 μs`（8 exp）；**致命陷阱暴露**：对 `FRACTAL_NZ` 调 `torch.index_select` 做 Prefill Runner-Up D2H 会触发全张量隐式 `NZ→ND→NZ` 转换，把单层从 `151.41 ms` 暴增至 **`195.14 ms`（`+43.73 ms/层`）**，迫使 D3 禁用 `index_select` 并默认 `KT_STRATA_RUNNER_UP=0`。

#### 表 5-2：全栈合体端到端实测数据（`fullstack-v4-d1d2-20261128-175600-final`，⚠️ 未完成 ABBA：缺 `base1`）
| 负载 | 指标 | `base0` | `opt0` | `opt1` | `opt` 均值 vs `base0` | 稳态 `tok 200..1000` |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`1024→1000`** | TTFT | `19.669 s` | `9.749 s` | `9.144 s` | **`9.447 s` (−52.0%, `2.082×`)** | — |
| | TPOT | `57.386 ms` (`17.43`) | `44.310 ms` (`22.57`) | `44.969 ms` (`22.24`) | **`44.640 ms` (−12.75 ms, −22.2%, `22.40 tok/s`)** | `54.76 →` **`43.12 / 43.61 ms`** (`23.19 / 22.93`) |
| | Total | `76.999 s` | `54.016 s` | `54.069 s` | **`54.045 s` (−29.81%)** | — |
| **`4096→1000`** | TTFT | `20.095 s` | `9.941 s` | `9.445 s` | **`9.693 s` (−51.8%, `2.073×`)** | — |
| | TPOT | `58.946 ms` (`16.96`) | `46.308 ms` (`21.59`) | `47.022 ms` (`21.27`) | **`46.665 ms` (−12.28 ms, −20.8%, `21.43 tok/s`)** | `56.42 →` **`44.51 / 45.00 ms`** (`22.46 / 22.22`) |
| | Total | `78.983 s` | `56.203 s` | `56.421 s` | **`56.310 s` (−28.70%)** | — |
| `1024→64` | TTFT / TPOT | `19.78s / 66.26ms` | `9.25s / 50.02ms` | `9.08s / 50.91ms` | TTFT **`9.16 s`** (`2.16×`), TPOT **`50.46 ms`** (−15.80) | Total `23.95 → 12.34 s` (−48.5%) |
| `4096→64` | TTFT / TPOT | `20.13s / 79.36ms` | `9.34s / 51.82ms` | `9.96s / 53.75ms` | TTFT **`9.65 s`** (`2.09×`), TPOT **`52.78 ms`** (−26.57) | Total `25.13 → 12.98 s` (−48.4%) |
| `7168→64` | TTFT / TPOT | `20.45s / 82.40ms` | `9.99s / 53.15ms` | `9.88s / 53.46ms` | TTFT **`9.94 s`** (`2.06×`), TPOT **`53.31 ms`** (−29.10) | Total `25.64 → 13.29 s` (−48.2%) |

- **HBM 节余**：`4096→1000` 后 NPU 2 HBM 从 `base0` **`61,120 MB`** 降至 `opt0/opt1` 均为 **`60,750 MB`**（确定性省 **`−370 MB`**）。

### 5.7 正负结果及原因分析（重点：未完成 `base1` 的精确时间线与 1+1>2 协同）
- **为什么 `base1` 未完成（精确到毫秒的事故与守卫时间线，2026-11-28 北京时间）**：
  - `18:28:02.598`：`opt1` 圆满完成最后一条正式请求 `4096→1000`（NPU 2 仅 `54°C / 81.6 W`，无任何高温或模型异常）。
  - `18:28:08.641`：宿主机风扇温控守护进程 `Taishan-NpuCooling`（PID 9420）最后一次采样状态为 `running`。
  - `18:28:13`：宿主机温控服务 **`Taishan-NpuCooling` 进入 `state=stopped`**（外部宿主机维保/重启窗口暂停）。
  - `18:28:18.982`：本地温控安全守卫（`alarm.json`）在连续两次采样确认温控服务停止后触发强制保护停机（`"Two actual cooling telemetry reads failed: Cooling service invalid: state=stopped, valid=True"`）。
  - `18:28:42–18:29:02`：远端控制器收到停机信号，优雅回收 `opt1` 容器（ExitCode 137, `OOMKilled=false`），**`base1` 从未启动（`null`）**，`cleanup.json` 验明 `npu_idle=true, port_open=false, cleanup_verified=true`，`remote/status.json` 标为 `aborted_thermal_or_telemetry`。
- **正结果（“1 + 1 > 2”协同）**：单独 D1+D2（配旧 `memcpy` 预填）`1K/4K→1000` TPOT 为 `47.77 / 48.18 ms`；合体叠加 Prefill v4 后，TPOT 进一步降至 **`44.64 / 46.67 ms`**（**再多快 `1.52–3.13 ms/tok`**，`4096→64` 更比单独 D1+D2 多快 `18.2 ms`！），推测源于 Prefill v4 的 NUMA 绑核拷贝池 + `STNP` 非临时提示组合缓解了 147 GB 流式预填对 Kunpeng 920 L2/L3 缓存的污染（尚待硬件 PMU 直测确认）。

### 5.8 已证实结论与尚未证实的推断
- **已证实**：Prefill v4 与 Decode D1+D2 零冲突稳定合体；`base0/opt0/opt1` 24/24 请求 100% Bit-Exact；确定性省 370 MB HBM；`index_select` 作用于 `FRACTAL_NZ` 会引发 `+43.7 ms/层` 隐式去格式化陷阱。
- **统计边界与未证实点**：① 本轮因缺 `base1` 属**未完成 ABBA**，单靠本轮自身不能在轮内用逆向配对消除时间漂移；但跨轮锚点高度收敛：`base0`（`57.39/58.95 ms`）与 D2 轮 `base0`（`57.00/58.12 ms`）及 Step 0（`56.48/58.17 ms`）吻合，且后续 Strata v2 完整 4 阶段 ABBA 直接复用本全栈底座作 `base0/base1`，在两次独立加载中精确复现 **`44.80 / 46.18 ms`**（v1 轮 `44.67 / 46.47 ms`，误差 `<0.2 ms`）。② “L2/L3 洁净”机制由跨轮与短解码证据推断，未做 PMU 硬件计数直测。

### 5.9 实验局限与正确性验证
- `base0/opt0/opt1` 24/24 Bit-Exact、6/6 短功能全过、98/98 远端文件 SHA 与 5/5 源码 SHA 0 失配、367 次温控采样 NPU 2 最高 `64°C`、`cleanup_verified=true`。此前两轮因脚本打包漏文件/快照顺序失败的 `164800-merge`、`174900-import-fix` 均原样保留归档。

### 5.10 对应 Git Commit、PR 及本地证据路径
- **Commits**：`a02523f`、`01ff447`。
- **PR**：**无整体合体 PR**（其中 Prefill v2/v3+c8 拆入 `ktransformers#2291/#2292`，Decode D1+D2 拆入 `ktransformers#2296` + `Pan-Boyi/sglang#5`，v4 STNP 与 `a02523f` 原语未入上游 PR）。
- **本地证据路径**：`reports/2026-11-28-taishan-fullstack-v4-d1d2/{REVIEW.md, experiment-plan.md, result-summary.json}` 及 `runs/fullstack-v4-d1d2-20261128-175600-final/{alarm.json, cooling-service-samples.jsonl, remote/{status.json, cleanup.json, fullstack-hardware-gate.json, d3-primitive-probe.json}}`。

---

## 第 6 章：Strata 动态专家驻留的全部正负结果（完整演进弧线）

### 6.1 实验动机和初始假设
- **动机**：在单卡 `K=32`（每层仅 32/256 = 12.5% 专家驻留 NPU）下，基线按 Prefill 热度静态放置，Decode 阶段 NPU 命中率仅 **`38.7%`（1K）/ `31.8%`（4K）/ `28.8%`（4K→2K）**，意味着每 token 仍有 60%–71% 的专家路由落回 CPU。能否借鉴 Strata 思想，在**零离线 Profile**（无 `placement-plan.json`、无长度查表、无预热轨迹）前提下，在 Decode 期间在线把热专家异步换入 NPU，突破单卡 25+ tok/s？
- **初始假设**：单卡把命中率从 ~32% 拉到 ~55%（每层减少 ~1.4 次 CPU miss × ~98 μs/miss × 43 ≈ ~5.9 ms），若能用原生 C++ 观测 + 有界锁页主存 LRU 池 + 异步流双阶段零同步提交把换入开销掩盖掉，就能在各类负载上获得稳定净加速。

### 6.2 修改前的执行路径（从早期负结果到 Strata v1 → v2 → v3 的七阶段演进）
1. **阶段 1 — 离线命中率与 H2D 微基准（`2026-11-07-taishan-expert-cache-study`）**：20 条短请求离线回放证明，固定前 32 个仅 `12.87%` 命中，历史热度固定 32 个 `39.65%`；动态 LRU/EWMA 虽达 `66.1% / 67.7%`，但 1,322 步需 **`81,276 / 86,950` 次换入（~1.86–1.99 TiB 搬运）**！单专家（`24.03 MiB` W8A8，FP32 scale 口径；BF16 scale 为 `24.016 MiB / 25.18 MB`）H2D 微基准：普通内存 **`3.661 ms`**，锁页内存 **`1.206 ms`**。
2. **阶段 2 — 首次在线换入（`2026-11-26-taishan-decode-residency`，负结果）**：1 GiB 冷缓存 + 每 32 步同步换入（248 次/请求，全冷转换 `update_ms = 3.943 s`），导致 Decode **暴跌 −13.31%（1K: `54.52→62.90 ms`）与 −11.25%（4K: `56.09→63.21 ms`）**！
3. **阶段 3 — 四臂机制消融（`2026-11-27-taishan-residency-ablation`，负结果精确定位）**：四组对齐预备 `42.73 GiB`（1,822 专家）缓存：
   - `o`（仅 Python 观测）：开销 `+0.95 / +1.20 ms/tok`；
   - `f`（同提示前 256 步校准固定集）：命中 `38.7/31.8% → 57.9/52.8%`，Decode 快 **`+8.65% / +8.43%`**，但预填末尾额外 H2D `30.35 / 30.77 GiB` 拖慢 TTFT，总耗时正反反转；
   - `u`（0 冷失配的在线同步换入）：虽把 `update_ms` 从 `3.94 s` 压到 `0.44 s`，但 **仍比 `a` 慢 +4.70% / +1.74%**，并在每 32 步边界打出 **`82–84 ms` 同步尖峰**！
4. **阶段 4 — Prefill 驻留复用（`2026-11-27-taishan-prefill-resident-reuse`）**：验证流式预填直接填目标集可免除 `30.35 / 30.77 GiB` 二次 H2D，省 TTFT `1.69 / 2.54 s`。随后按战略纠偏（`2026-11-27-taishan-generic-residency`）停止同提示 `f/r`，转向彻底**零 Profile 通用在线驻留**。
5. **阶段 5 — Strata v1（`decode-d3-strata-20261128-190630-run`，严重失败诊断轮）**：按需懒分配每专家锁页（`PinnedSlab`，最多 4,096–5,120 次运行期 `aclrtMallocHost`）+ 宽松准入（`dwell=2, cooldown=2, ratio=1.25`）→ 引发 **Cold Req 1 SMMU 锁页灾难（TTFT 暴涨 `+46.97 s` 至 `76.15 s`）+ 100% 稳态抖动（`zsw=0/125`，2K 换入 2,976 次）+ 中文主题切换反慢 `+0.42 ms`**。
6. **阶段 6 — Strata v2（`decode-d3-strata-20261128-204200-v2-kv-fix`，工程大胜）**：加载期一次性分配 **4 张量 24 GiB（1,024 专家）连续锁页主机 LRU 池（0 字节 HBM 预占，保住 `KV=16384`）** + 真实成本防抖动准入（`dwell=5, cooldown=5, ratio=1.5, margin=1.5`）+ 懒分配 NPU staging + 纯原生 ACL 零同步两阶段提交。
7. **阶段 7 — Strata v3（`strata-v3-20261128-220000-public-zero-stall`，工程极致化 + 真实公开数据集边界暴露）**：主机池迁至 NUMA Node 1（768 专家 = 18.4 GiB，避开 Prefill v4 的 `NUMA_PAIR=2,3`）+ 后台 `Future` 两阶段异步 GGUF 拷贝 + 连续冷前置合并 `bf16` 切片 + `ASYNC_BLOCKDIM=16` + 向量化 numpy 视图提交（`commit_enqueue_ms` 暴降 **6.7×**）。

### 6.3 核心源码文件和函数
- `reports/2026-11-28-taishan-decode-d3-strata-v3/kt_strata_residency.py`：`BoundedPinnedLRU`（`configure`, `get_ready`, `acquire_for_write`, `mark_ready`）、`StrataRuntime`（`register`, `_prealloc_host_cache`, `_ensure_npu`, 两阶段异步准备与零同步提交）。
- `reports/2026-11-28-taishan-decode-d3-strata/strata_policy.py`：`StrataPolicy.plan`（真实成本准入公式：`rate_hot > 1.5 * rate_cold` 且 `delta_hits * 70 - cost_us * 1.5 > 0`，允许 `0-swap` 窗口）。
- `kt-kernel/operators/moe-tp.hpp` + `kt-kernel/ext_bindings.cpp`：`record_decode_route`、`consume_route_stats`、`launch_ascend_cpu_mask_publish`。

### 6.4 关键代码片段及逐段解释（重点保留：Pinned Buffer 分配——4 张量连续锁页主机 LRU 池）

#### 片段 6A：Strata v2/v3 加载期 4 张量连续锁页主机 LRU 池（0 字节 HBM 预占）（`reports/2026-11-28-taishan-decode-d3-strata-v3/kt_strata_residency.py:79-154, 242-299`）
```python
class BoundedPinnedLRU:
    """Strictly bounded contiguous pinned host LRU cache (4 allocations total, zero runtime malloc)."""
    def configure(self, sizes: Tuple[int, int, int, int]) -> None:
        self.sizes = sizes
        from .kt_prefill_opt import _alloc_pinned_on_node
        sz13, szs13, sz2, szs2 = sizes
        M = self.max_experts  # v2: 1024 (24 GiB, NUMA 3); v3: 768 (18.4 GiB, NUMA 1)
        # 加载期一次性完成全部 4 次锁页分配（消除 v1 运行期数千次 aclrtMallocHost SMMU 锁页毛刺！）
        self.pool_w13 = _alloc_pinned_on_node((M, sz13), self.numa_node)
        self.pool_s13 = _alloc_pinned_on_node((M, szs13), self.numa_node)
        self.pool_w2  = _alloc_pinned_on_node((M, sz2), self.numa_node)
        self.pool_s2  = _alloc_pinned_on_node((M, szs2), self.numa_node)
        b13, bs13 = int(self.pool_w13.data_ptr()), int(self.pool_s13.data_ptr())
        b2,  bs2  = int(self.pool_w2.data_ptr()),  int(self.pool_s2.data_ptr())
        eb = sum(sizes)
        self.free_slabs = [
            SlabView(i, (b13 + i * sz13, bs13 + i * szs13, b2 + i * sz2, bs2 + i * szs2), eb)
            for i in range(M - 1, -1, -1)
        ]

    # 在 StrataRuntime.register() 中：43 层注册完毕即预分配主机锁页池（0 字节 HBM 预占，防止挤爆 SGLang KV 预算！）
    # 在 StrataRuntime._ensure_npu() 中：首次 decode 才懒分配 S=24 槽 FRACTAL_NZ NPU staging（576 MiB）：
        self.stg_w13 = torch_npu.npu_format_cast(
            torch.empty((S, *layer.w13_weight.shape[1:]), dtype=layer.w13_weight.dtype, device=self.device), 29
        )
        self.stg_w2 = torch_npu.npu_format_cast(
            torch.empty((S, *layer.w2_weight.shape[1:]), dtype=layer.w2_weight.dtype, device=self.device), 29
        )
```
- **逐段解释**：
  1. **为什么 v1 会触发 `+46.97 s` 首请求灾难**：v1 在首次推理时按专家懒调用 `aclrtMallocHost`（每次触发 SMMU/IOMMU 锁页约 50–70 ms × 数百个专家）；v2/v3 改为加载期仅做 **4 次大块连续锁页分配**，运行期用 `SlabView` 指针切片 O(1) 分配，彻底消除运行时 SMMU 锁页。
  2. **为什么 NPU staging 必须懒分配（`v2-kv-fix` 教训）**：在 `20261128-201800-v2-zero-thrash` 轮中，如果在模型加载期提前分配 576 MiB NPU staging，会直接压低 SGLang KV 池容量（`max_total_num_tokens` 从 `16384` 跌至 `8832`）触发容量门禁失败；改为加载期 **0 字节 HBM 预占**、首次 decode 再懒分配，完整保住了 `16384` KV 容量。

### 6.5 实验硬件、配置和测试负载
- Strata v1 / v2 / v3 均在 TaiShan NPU 2（NPU 5 全程空闲 `45°C`）、**全栈合体基线（Prefill v4 + Decode D1+D2 + `OBSERVE_ONLY=1`）**上执行完整 4 阶段 ABBA（`base0 → opt0 → opt1 → base1`，20 正式长请求 + 8 短功能）：
  - **v1 & v2 负载**：5 条有序异构序列（`unseen_code_1024→1000` [Cold Req 1] → `prefill_1024→1000` → `prefill_4096→1000` → `unseen_zh_analysis_2048→1000` [跨语言切换] → `prefill_4096_out2000→2000`）。
  - **v3 公开数据集负载**：直接采自 `/data/ascendbench-datasets/` 未编辑真实样本——① `arena_coding_17`（Arena-Hard v2.0 英文编程，Cold Req 1）、② `longbench_qasper_3`（LongBench 论文 QA）、③ `prefill_4096`（冻结对照）、④ `arena_zh_math_373`（Arena-Hard v2.0 中文数学）、⑤ `prefill_4096_out2000`。

### 6.6 原始数据与指标计算口径（完整保留正负全部轮次）

#### 表 6-1：Strata v1 失败 vs v2 正结果（完整 4 阶段 ABBA，基线 = 全栈合体）
| 负载（序号/角色） | v1 (`190630`, 失败轮) 关键现象 | v2 (`204200`) TTFT `Base→v2` | v2 TPOT `Base→v2` (`fwd/rev`) | v2 稳态 `400+` / `1000+` | v2 总耗时 `Base→v2` | v2 命中率 & 0-miss | v2 换入 `pr` (T1 / T2) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| 1. `unseen_code_1024` (**Cold Req 1**) | TTFT **`+46.97 s`** (`76.15s`), Total **`+58.89s`** ❌ | `14.70 → 17.46 s` (+2.76s, −94% vs v1) | `41.36 → 42.14 ms` (+0.77, `+1.05/+0.50`) | `41.18 →` **`40.67 ms`** (`24.59 tok/s`) | `56.02 → 59.55 s` (+3.53s) | `44.7 → 53.8%`, `1.8×` 0-miss | `621–625` (T1: 1–2, T2: 620–623) |
| 2. `prefill_1024` (Warm) | `opt0` TTFT 仍达 `48.89s`, `pr=1456` | `11.78 → 12.19 s` (+0.41s) | **`44.80 → 43.72 ms`** (`−1.09/−1.07`) | `43.03 →` **`41.08 ms`** (`24.34 tok/s`) | **`56.53 → 55.87 s` (−0.67s)** | `38.7 → 55.0%`, `5.1×` 0-miss | `792–811` (T1: 135–161) |
| 3. `prefill_4096` (Warm) | `pr=1488`, `zsw=0/62` | `11.79 → 12.53 s` (+0.74s) | **`46.18 → 44.08 ms`** (`−2.50/−1.71`) | `44.22 →` **`41.64 ms`** (`24.02 tok/s`) | **`57.93 → 56.57 s` (−1.36s)** | `31.8 → 53.5%`, `10.6×` 0-miss | `922–987` (T1: **68.6%**) |
| 4. `unseen_zh_analysis_2048` (ZH 切换) | TPOT 反慢 **`+0.42 ms`** ❌ | `8.65 → 9.22 s` (+0.57s) | **`43.58 → 42.72 ms`** (`−1.09/−0.64`) | `41.64 →` **`40.88 ms`** (`24.46 tok/s`) | **`52.19 → 51.90 s` (−0.29s)** | `53.2 → 62.0%`, `1.4×` 0-miss | `715–727` (T1: 237–314) |
| 5. `prefill_4096_out2000` (2K 长解码) | `pr=2976`, `zsw=0/125`, `ce_ms=1564ms` | `9.15 → 9.60 s` (+0.45s) | **`45.17 → 42.51 ms`** (`−2.70/−2.62`) | `1000+`: **`40.63 ms` (`24.61`)**; 非换入 **`24.85–25.29`** | **`99.44 → 94.57 s` (−4.87s)** | `28.8 → 54.6%`, **`16.8×`** 0-miss | `1397–1415` (−53% vs v1) |

#### 表 6-2：Strata v3 在真实异构公开数据集上的完整 ABBA 实测（`strata-v3-20261128-220000-public-zero-stall`）
| 负载（数据集/角色） | TTFT `Base→v3` | Decode `Base→v3` (%) | TPOT Δ (`fwd / rev`) | 稳态 `Base→v3` | 总耗时 `Base→v3` | 命中率 `Base→v3` | 换入 `pr` (T1 占比) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| 1. `arena_coding_17` (EN 编程, Cold) | `12.44 → 16.02 s` (`o1 12.77s`) | `22.76 → 22.94` (**+0.8%**) | `−0.36 ms` (`−1.29 / +0.56`) | `23.26 → 23.87` (+2.6%) | `56.34 → 59.56 s` (+3.22s) | `37.8 → 49.6%` (+11.8pp) | `605–666` (T1 **`0–1.7%`**) |
| 2. `longbench_qasper_3` (论文 QA) | `13.88 → 14.00 s` (+0.12s) | `22.13 → 22.22` (**+0.4%**) | `−0.19 ms` (`−1.16 / +0.79`) | `22.59 → 23.10` (+2.3%) | `59.02 → 58.95 s` (−0.07s) | `37.7 → 50.3%` (+12.6pp) | `722–743` (T1 **`16%`**) |
| 3. `prefill_4096` (冻结对照) | `8.47 → 8.56 s` (+0.09s) | **`21.46 → 22.17` (+3.3%)** | **`−1.50 ms`** (`−1.88 / −1.12`) | `22.39 → 23.65` (+5.6%) | **`55.03 → 53.62 s` (−1.41s)** | `31.8 → 54.1%` (+22.3pp) | `817–917` (T1 **`16–17%`**) |
| 4. `arena_zh_math_373` (**中文数学 ❌**) | `8.02 → 8.23 s` (+0.21s) | **`22.43 → 22.00` (−1.9% ❌)** | **`+0.87 ms`** (`+0.55 / +1.20` ❌) | `23.73 → 23.56` (−0.7% ❌) | **`52.55 → 53.63 s` (+1.08s ❌)** | `45.2 → 49.8%` (仅 +4.6pp) | `704–707` (T1 **`8%`**) |
| 5. `prefill_4096_out2000` (2K 长解码) | `8.41 → 8.59 s` (+0.18s) | **`21.84 → 23.07` (+5.6%)** | **`−2.43 ms`** (`−2.58 / −2.29`) | `22.30 → 24.00` (+7.6%) | **`99.94 → 95.25 s` (−4.69s)** | `28.8 → 54.9%` (+26.1pp) | `1206–1209` (T1 **`6–8%`**) |

- **v3 工程指标跃升**：`commit_enqueue_ms` 暴降 **6.7×**（`807–870 → 120.4–137.1 ms`，~1.0 ms/commit），主线程开销减半（`1.24–1.50 → 0.60–0.71 ms/tok`），`tok%16==0` 边界毛刺压至 `41.0–41.6 ms`，Req 2–5 TTFT 代价压至 `+0.09~+0.21 s`，HBM 仅 `+582 MB`（KV `16384` 完整保留），主机内存总占用 ~24.5 GiB。

### 6.7 正负结果及原因分析
- **为什么 Strata 呈现出极端清晰的“工程大胜、系统 ROI 有界”双面性**：
  1. **正结果区间**：在 Prefill 与 Decode 专家分布重合度差（基线仅 29%–32% 命中）或 ≥2K 长解码、窄领域请求上，Strata v2/v3 能把命中率拉高 +22–26 pp，将 2K 长解码稳定提速 **+5.6%（非换入步 25.29 tok/s，总耗时省 4.69–4.87 s）**。
  2. **真实异构公开数据集负结果根因**：跨任务（英文编程 → 论文 QA → 冻结 4K → 中文数学）切换时，**Tier 1 主存 LRU 缓存命中率从 v2 同源序列的 `68.6%` 骤降至 `6%–17%`**，迫使 **83%–94%** 的换入走 Tier 2 冷转换（`605–1,137` 次/请求）；当中文数学任务基线 Prefill Top-32 命中率本身已达 **45.2%** 时，Strata 仅多挤出 `+4.6 pp`（省 ~0.8 ms/tok），却付出了 ~650 次冷转换与提交开销（耗 ~1.6 ms/tok），导致**正反两次配对均净慢 −1.9%（+1.08 s）**。
- **架构定位决策**：单卡生产默认坚持 **Prefill v4 + Decode D1+D2 全栈合体**（零额外主存、省 370 MB HBM、100% Bit-Exact）；单卡 `K=32` Strata 仅作 **`opt-in` 特性**（面向 ≥2K 长输出或窄领域场景）。

### 6.8 已证实结论与尚未证实的推断
- **已证实**：同步在线换入必降速；懒锁页必致 SMMU 毛刺；加载期预分配 NPU staging 会压垮 KV 池；v2/v3 零 Profile 4 张量锁页 + 原生 ACL 零同步提交工程可行且在长解码/低基线命中场景稳定净提速；在真实异构公开集 1K 输出上存在 `Tier 1` 命中坍塌与高基线负载净负收益。
- **技术修正边界**：Strata v3 把 `CACHE_NUMA` 从 `3` 改为 `1` 且将池从 `24 GiB` 缩到 `18.4 GiB` 后，实测 Req 2–5 TTFT 拖累从 `+0.41~0.74 s` 降至 `+0.09~0.21 s`；但结合 12-01 Step 2A 的 `/dev/davinci_manager` `SYS_move_pages=-EFAULT` 审计可知，`_alloc_pinned_on_node` 并不真正按 Linux 匿名页机制控制 `aclrtMallocHost` 落页，因此该 TTFT 改善应归因为池体缩小与分配时机/亲和性组合效应，而非“标准 Linux NUMA 物理页迁移”。

### 6.9 实验局限与正确性验证
- v1 / v2 / v3 均通过硬件门禁（Tier 1/2 4/4 Bit-Exact、未触及槽位与图捕获地址不变）、8/8 短功能、111/111 远端 SHA、8/8 源码 SHA 与 `cleanup_verified=true`。局限：动态把专家在 CPU MXFP4 与 NPU W8A8 之间迁移会带来预期的贪心文本分叉，Strata 各臂未单独做 108 题准确率评测（`quality_accepted=false`）。

### 6.10 对应 Git Commit、PR 及本地证据路径
- **Commits**：`f45f253`（11-07 离线缓存）、`337f384`（基线命中率）、`05e0d00`（ablation）、`2da4371`（prefill reuse & 通用方案）、`01ff447`（Strata v1/v2）、`0e21acb`（Strata v3 与公开集边界）。
- **PR**：**无上游 PR**（Strata v1–v3 及 `a02523f` 均属本地实验归档）。
- **本地证据路径**：
  - `reports/2026-11-07-taishan-expert-cache-study/README.md`
  - `reports/2026-11-27-taishan-residency-ablation/REVIEW.md`
  - `reports/2026-11-27-taishan-prefill-resident-reuse/REVIEW.md`
  - `reports/2026-11-28-taishan-decode-d3-strata/{REVIEW.md, strata_policy.py, kt_strata_residency.py, result-summary.json}`
  - `reports/2026-11-28-taishan-decode-d3-strata-v3/{REVIEW.md, kt_strata_residency.py, public-workloads.json, result-summary.json}`

---

## 第 7 章：TP2 / EP2 / DP2 对照、CPU 线程数扫描及自旋抢占问题

### 7.1 实验动机和初始假设
- **动机**：在单卡将 PCIe Gen4 H2D 推至实测屋顶线 `95.8%`、并将 CPU Decode 有效权重读取带宽推至 `60.5 / 57.5 GB/s/NUMA`（DDR4 理论峰值 `93.86 GB/s` 的 `64.5% / 61.3%`；当时独立 STREAM 待测，后经 12-07 P0-1 补测锚定为 24 核实测纯读屋顶线 `91.0% / 86.5%`）之后，双卡 2× Ascend 910B4-1（总计 128 GiB HBM，跨 Socket `SYS` 互联）的扩展面临三个核心架构抉择：
  1. **早期双实例 `0.180×` 崩塌之谜（11-08）**：为什么两张卡各自起 1 个单卡实例并发跑时，总吞吐反而从 `13.55` 暴跌至 `2.44 tok/s`（−82%）？
  2. **全栈双卡拓扑选型（11-29~30）**：在同源全栈底座（Prefill v4 + Decode D1+D2）上，**Attention TP2 + MoE TP2（`K=64` 切分 `I=1024`）**、**Attention TP2 + MoE EP2（`K=64` 每卡 32 互斥完整 `I=2048` 专家）** 与 **硬隔离双 Socket DP2 双副本（每卡 `K=28`）** 三者在 32K 容量、`B=1/2/4/8/16` 并发和精度上究竟谁胜出？
  3. **CPU 线程预算拐点与自旋抢占（11-30 晚）**：TaiShan 宿主机实为 **128 物理核**（4 NUMA × 32 核），`--kt-cpuinfer` 从 `80 → 96 → 112 → 128` 是否线性加速？吃满 128 核（预留 0 核）会发生什么？

### 7.2 修改前的执行路径
1. **早期双实例无隔离部署（11-08）**：两个独立 SGLang 进程均默认 `--kt-cpuinfer 96`（总预算 `192 > 128` 物理核），且未通过 `--cpuset-cpus` 与 `KT_NUMA_NODES` 隔离物理核与 NUMA 内存，两套 `WorkerPool` 在相同核心上以 `HWLOC_CPUBIND_STRICT` 重叠绑核并进入 50 ms 忙等自旋，触发灾难性 CPU 抢占。
2. **早期 SGLang NPU + KT 限制（11-10 前）**：上游 `kt_ep_wrapper.py` 硬拒绝 `tp_size != 1 or ep_size != 1`；且默认自动 KV 池预算在 TP2 下触发 HBM OOM。
3. **双卡流式预填缺口（11-29 前）**：`mxfp4_fused_blk_nz` 仅支持 `IN ∈ {2048, 4096}`，不支持 TP2 `w2` 的 `IN=1024`；`kt_stream_prefill.py` 仅允许 `tp_rank == 0` 且出错时会静默单 rank 回退 hybrid（在 TP2 集合通信下会导致死锁或跨 rank 驻留分叉）；`kt_ep_wrapper.py` 在 Rank 1 无 CPU 专家时仍执行无效零张量同步与加法。

### 7.3 核心源码文件和函数
- **TP2 `I=1024` 融合核与跨步 `STNP`**：
  - `reports/2026-11-30-taishan-dual-card-tp2-step0b/mxfp4_fused_fast.cpp`：`mxfp4_fused_blk_nz_impl<S_HALF_T>`（`S_HALF_T=512, S_BLK_BYTES=544=17×32B`）与 `mxfp4_fused_blk_nz_v3_in1024`。
  - `reports/2026-11-30-taishan-dual-card-tp2-step0b/kt_host_copy.cpp`：`kt_copy_pool_copy_layer_tp`（16B 对齐跨步 STNP，`down` `1088 B → 544 B`）。
- **TP2 Fail-Fast 加固与 `KT_SKIP_R1_ZERO_ADD=1`**：
  - `reports/2026-12-01-taishan-step2-probes/prepare_probe2a_sglang.py`（补丁 `kt_ep_wrapper.py` & `kt_stream_prefill.py`）：Rank 1 跳过零加法、`tp_size > 1` 禁静默回退、Rank 0 广播 Top-K 驻留掩码与 43 层 `resident_digest` SHA-256 强制门禁。
- **自旋抢占根因源码**：`kt-kernel/cpu_backend/worker_pool.cpp`（`InNumaPool` L92–110 严格绑核、L136–143 `wait()` 自旋屏障、L228–256 50 ms `yield` 自旋；`NumaJobDistributor` L319–342 & L383–448）。

### 7.4 关键代码片段及逐段解释

#### 片段 7A：TP2 `I=1024` 模板化 Direct-`FRACTAL_NZ` 融合核（`reports/2026-11-30-taishan-dual-card-tp2-step0b/mxfp4_fused_fast.cpp:17-36, 287-305`）
```cpp
template <int32_t S_HALF_T>
__aicore__ inline void mxfp4_fused_blk_nz_impl(
    GM_ADDR blocks, GM_ADDR outg, GM_ADDR oscaleg, ..., uint32_t Ec, uint32_t OUT, uint32_t IN) {
    constexpr int32_t S_HALF = S_HALF_T;       // 1024 (IN=2048/4096) 或 512 (TP2 w2 IN=1024)
    constexpr int32_t S_NB = S_HALF / 16;      // 64 或 32
    constexpr int32_t S_IN = S_HALF * 2;       // 2048 或 1024
    constexpr int32_t S_BLK_BYTES = S_NB * 17; // 1088 (34*32B) 或 544 (17*32B，精确 32B 对齐!)
    // Phase 2 复用固定 16 KB (tRowF32) + 12 KB (tScratch12K)，保持 128 列批量转置与 4 KB 连续突发写完全一致！
}
extern "C" __global__ __aicore__ void mxfp4_fused_blk_nz_v3(...)        { mxfp4_fused_blk_nz_impl<1024>(...); }
extern "C" __global__ __aicore__ void mxfp4_fused_blk_nz_v3_in1024(...) { mxfp4_fused_blk_nz_impl<512>(...); }
```
- **逐段解释**：TP2 对 `I=2048` 切半后，每卡 `w2` 输入维降为 `I_local=1024`（每行 `32×17 = 544 B = 17×32B` 恰好 32B 对齐）；通过编译期模板参数 `S_HALF_T=512` 复用全部 Phase 1/2 流水线，使单卡每层 H2D 搬运减半至 **`1.711 GB`**、转换槽位减半至 **`3.22 GB`**。

#### 片段 7B：`WorkerPool` 50 ms 忙等自旋与全屏障抢占机制（`kt-kernel/cpu_backend/worker_pool.cpp:107, 136-143, 228-243`）
```cpp
// 1) 严格单核绑定：InNumaPool 绑 core_obj(i + start)，NumaJobDistributor 绑 core_obj(start)
hwloc_set_thread_cpubind(topology, native_handle, cpuset, HWLOC_CPUBIND_STRICT);
// 2) 主线程在每个 gateup / down / merge 阶段结束处死循环自旋等待所有 worker 离开 WORKING：
void InNumaPool::wait() {
  for (int i = 1; i < worker_count; i++) {
    while (thread_state_[i].status.load(std::memory_order_acquire) == ThreadStatus::WORKING) {
      asm volatile("yield" ::: "memory");
    }
  }
}
// 3) worker 线程处于 WAITING 时同样持续 yield，超过 50 ms 才进入 cv.wait 休眠：
//    活跃 Decode 期间层间隔仅 <1-3 ms << 50 ms -> 全部 128 核永不休眠！
```
- **逐段解释**：当 `--kt-cpuinfer 128` 占满 4×32 全部 128 物理核、每节点预留 **0 核**时，SGLang scheduler、HCCL 通信线程、ACL 回调线程及 OS 守护线程被迫与 128 个永不休眠的严格绑核自旋 worker 抢核；一旦某 worker 被 Linux CFS 调度器换出，整池在 `wait()`/`do_numa_job()` 陷入 **Barrier Preemption Convoy（屏障护航效应）**，43 层/token 逐层放大，引发 6×–14× 解码雪崩！

### 7.5 实验硬件、配置和测试负载
- **五大演进序列严格分列**：
  1. **11-08 早期双实例崩塌与诊断**：无隔离 `96+96` 与 `96+32`（`149→249` / `149→64`）。
  2. **11-10~25 早期 TP2 / K64 / EP2 / DP-Attention**：无流式预填 / 旧底座探索对照（含 11-25 DP0 异常更正）。
  3. **11-29~30 双卡 TP2 全栈里程碑（Step 0 → 0b → 1 → 2a → 2b → 2c）**：全栈底座 `TP2/K64/kt-cpuinfer=80`（`COPY_THREADS=20, CHUNK=16, mf=0.84`）对比同版本单卡 `TP1/K28/kt-cpuinfer=96`，覆盖 32K 容量（`31540→1000`）与 `B=1/2/4/8` 异构 `1024→512` 并发。
  4. **11-30 晚全栈 EP2 与硬隔离 DP2 横评**：同底座 `EP2/K64/c80`（`--moe-a2a-backend none`）与硬隔离双 Socket `DP2`（`r0`: NPU 2 + `--cpuset-cpus=0-63` + `KT_NUMA_NODES=0,1`；`r1`: NPU 5 + `--cpuset-cpus=64-127` + `KT_NUMA_NODES=2,3`，每卡 `K=28`、`48t`）。
  5. **11-30 晚 `kt-cpuinfer` 单变量线程扫描**：固定 `TP2/K64/mf=0.84/max_total_tokens=147456`，单变量扫 `80 / 96 / 112 / 128`。

### 7.6 原始数据与指标计算口径

#### 表 7-1：11-08 早期双实例崩塌与诊断（无物理核隔离）
| 实验阶段 | 配置 | 合计 / 单卡 Decode | 并发 CPU PSI (`some`) | 机制发现 |
| :--- | :--- | :--- | :---: | :--- |
| `11-08` 双实例对照 (`149→249` ×2) | 单实例排队 vs 双实例 `96+96` | `13.55` vs **`2.44 tok/s` (`0.180×`)** | — | 墙钟 `36.75 → 203.95 s` (`5.55×`) |
| `11-08` A–E 分层诊断 (`149→64`) | A 原单独 / B 二加载闲 / C 二单独 / **D 并发** / E 停二 | `15.57 / 15.57 / 15.88 /` **`1.25+1.25`** `/ 15.69` | **`90.1%`**（A/B/C/E `<0.5%`） | 0 活跃换页，锁死 CPU 线程争用 |
| `11-08` `96+32` 干预 (`149→64`) | 原 96t + 第二 32t (`158 + 94` 线程) | 并发合计 `2.35` vs `96+96` `2.26 tok/s` (+3.9%) | `90.1% →` **`30.0%`** | 仍消耗 `91.5 核`；**无硬隔离单降线程无法根治** |

#### 表 7-2：11-24~25 早期双卡探索与 DP0 异常更正（旧底座，无全栈优化）
- `11-11` ABBA（`K=32`, `144/792→512`）：TP2 `15.845 / 15.724` vs TP1 `15.329 / 15.381 tok/s`（`+3.37% / +2.23%`），HBM `26.5 vs 46.6 GiB`。
- `11-24` TP2/K64 vs TP2/K32：TTFT 缩 `7.5%–9.3%`，但 decode 反降 `1.2%–1.5%`（`15.76/15.58` vs `15.95/15.83`），HBM 多占 `16.16 GiB/卡`。
- `11-25` DP-Attention vs TP2/EP2（`144/792→512`）：DP-attn graph `11.37 / 11.45 tok/s` 慢于 TP2/EP2 `15.53 / 15.47 tok/s`（−26%）；无流式预填下两拓扑 7K TTFT 均 `~83 s`，DP 每卡多占 `3.2–3.4 GiB` HBM。**⚠️ 更正**：792 输入 DP0 曾录得 `17.01 tok/s`（SHA `86e1de7482`），但正文仅有 4 字符 `This`（512 token 计数异常，DP1 正常正文 2401 字符仅 `11.45 tok/s`），标为输出完整性异常，严禁作为加速成果。

#### 表 7-3：11-30 全栈双卡全拓扑横评（同源底座 `Prefill v4 + Decode D1+D2`）
| 拓扑与配置（独立轮次） | 32K 总耗时 / `s400` / HBM 余量 | `B=1` `e2e / agg_dec` | `B=2` `e2e / agg_dec` / TTFT | `B=4` `e2e / agg_dec` | `B=8` `e2e / agg_dec / srv_dec` | `B=16` `e2e / agg_dec / srv_dec` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **单卡 `TP1 / K28 / c96`** (Step 2b/2c) | `60.83s / 22.23` / **`26 MiB`** ❌ | `16.73 / 22.81` | `19.57 / 30.17` / `19.84s` | `27.56 / 43.84` | `40.01 / 55.57 / 59.55` (余 4.6G) | 不支持 |
| **双卡 `TP2 / K64 / c80`** (Step 2b/2c) | `57.81s / 22.27` / **`4.6 GiB`** | `18.52 / 24.03` | `21.48 / 31.10` / `16.20s` | `30.57 / 47.25` | `46.49 / 63.54 / 67.80` (余 9.2G) | 未测（12-01 在 `c96` 补齐） |
| **双卡 `Attn TP2 + MoE EP2 / K64 / c80`** | `61.40s / 21.41` / `4.6 GiB` | `17.70 / 22.38` | `20.30 / 28.39` / `15.43s` | `29.75 / 45.15` | `45.42 / 61.60 / 65.58` | 未测 |
| **硬隔离双 Socket `DP2` (`2×K28`, `48+48t`)** | — | `14.45 / 19.84` | **`24.63 / 33.40` / `10.58s`** ⭐ | `28.96 / 44.37` | `40.45 / 59.54 / 65.75` | `55.79 / 72.56 / 78.43` (余 4.6G) |
| **定版 `TP2 / K64 / c96 / R1_SKIP`** (12-01 终验) | **`56.41s / 22.95`** / **`4.6 GiB`** | `23.45 / 23.31` (1K/4K→1K) | `31.10` (`mtp2`热轮 **`38.18`**) | `41.20 / 52.44` (3A `off`) | **`63.51 / 71.12 / 71.33`** (2A 攒批) | **`66.72 / 88.30 / 89.36`** (余 2.0G) ⭐ |

#### 表 7-4：同拓扑 `kt-cpuinfer` 80 / 96 / 112 / 128 扫描与自旋抢占悬崖（`tp2-cpuinfer-sweep-20261130-v1`）
| 指标（4 档 `1K/4K→1000` 100% Bit-Exact，0 绑核告警） | `80` (20/NUMA, 留12) | **`96` (24/NUMA, 留8) 峰值** | `112` (28/NUMA, 留4) | **`128` (32/NUMA, 留0) 悬崖** |
| :--- | ---: | ---: | ---: | ---: |
| `1K→1000` TTFT / TPOT / `s400` | `5.69s / 43.38ms / 22.93` | `5.31s /` **`42.37ms / 23.47`** | `5.20s / 42.86ms / 23.15` | `5.59s /` **`573.17ms / 1.69`** (**−13.9×**) |
| `4K→1000` TTFT / TPOT / `s400` | `8.98s / 43.42ms / 23.15` | `9.33s /` **`42.75ms / 23.55`** | `8.67s / 43.16ms / 23.23` | `9.23s /` **`577.38ms / 1.72`** (**−13.7×**) |
| `B=4` `e2e / agg_dec / srv_dec` | `30.22 / 46.61 / 51.47` | `30.57 / 47.76 /` **`53.88`** | **`31.57 / 48.12`** `/ 53.33` | **`5.83 / 6.19 / 6.20`** (**−7.7×**) |
| `B=8` `e2e / agg_dec / srv_dec` | `39.25* / 61.60 / 65.99` | **`47.81 / 65.34 / 69.85`** | `47.13 / 65.24 / 69.60` | **`10.62 / 11.25 / 11.40`** (**−5.8×**) |
| `B=8` CPU PSI `some%` | `0.27%` | **`0.25%`** | `0.37%` | **`2.60%`**（暴涨 **10×**） |

### 7.7 正负结果及原因分析
1. **为什么 `TP2/K64` 全面击败 `EP2/K64`**：EP2 单层数值确实更贴近单卡（L2 差 `0.28%` vs TP2 `1.53%`），且 32K 下 `convert_exec` 快 `450 ms`（`3,058 vs 3,508 ms`）；但在 `--moe-a2a-backend none` 路径下，非本卡专家以 `weight=0` 占位映射到局部专家 0，两卡仍用完整 `I=2048` 算全部 `M×6` 行，使 `dev_gmm` 反慢 **`+490 ms`**（`1,252 vs 763 ms`），彻底抵消转换优势，且 Decode 全线慢 `2.3%–8.7%`。
2. **硬隔离 `DP2` 彻底根治 `0.18×` 崩塌与关键部署坑**：用 `--cpuset-cpus=0-63 / 64-127` + `KT_NUMA_NODES=0,1 / 2,3` 实现 0 CPU 核重叠（`99.998% / 95.3%` 私有权重落本地 Socket），但**严禁给 `r1` 加 Docker `--cpuset-mems=2-3`**（会导致 `hwloc` 拓扑裁剪报 `NUMA node 2/3 not found` 绑核失效）。DP2 在 `B=2` 靠双卡并行无排队预填取胜，但在 `B=4/8/16` 受限于单卡 `K=28` 与 2× 预填搬运量（`12.88 GB`）及 `qlen=8 < 10` 无法触发 `forward_many` 而被 `TP2/K64` 全面反超。
3. **`c128` 128 槽分页准入实锤（Step 2c）**：DeepSeek-V4 `c128` 压缩 KV 池按 128 槽分页，每条并发请求至少独占 1 页；`c128=192`（1 页）在 `B=2` 立即耗尽，调至 `c128=1152`（9 页 ≥ 8）与 `c128=2304`（18 页 ≥ 16）后 `B=8/16` 100% 命中 NPU Graph（`graphF=0`）。
4. **`kt-cpuinfer=128` 悬崖实锤**：`96`（24 核/NUMA，留 8 核/节点）为实测峰值；`128`（留 0 核）虽不影响 Prefill（50 ms 后 worker 休眠），但 Decode 期间永不休眠引发全屏障抢占，暴跌 **6×–14×**。

### 7.8 已证实结论与尚未证实的推断
- **已证实**：`TP2/K64` 在 32K 保住 `4.6 GiB/卡` 余量（单卡 `K=28` 仅剩 `26 MiB`）；`c128` 分页准入规则；`kt-cpuinfer=96` 峰值与 `128` 自旋悬崖；硬隔离 DP2 零核重叠机制。
- **尚未证实**：EP2 未测试带 `AllToAll` 真正丢弃非本卡 token 的通信路径（本地仅测 `--moe-a2a-backend none` 及第 9 章 3B 紧凑路由）。

### 7.9 实验局限与正确性验证
- Step 0b TP2 `w13/s13` 4/4 逐字节一致，GMM 两 rank 归约逐字节一致（相对 FP32 误差 `2.87%` 优于单卡 `2.98%`）；Step 2a 三组单变量 4/4 100% Bit-Exact；`kt-cpuinfer` 4 档扫 `1K/4K→1000` 100% Bit-Exact；`80 vs 96` 随后在 12-01 完成 4 阶段 ABBA 复验。

### 7.10 对应 Git Commit、PR 及本地证据路径
- **Commits**：`6217b4c`（双实例）、`511abdf`（早期 TP2）、`a051ed6`（早期 TP2 PR 归档）、`43919af` / `268d9b0` / `38ad480` / `099dd37`（11-24~25）、`6665167` / `ccabae4` / `a463ca7` / `39c858b` / `f9b664d` / `d330ec2` / `845bc1c`（TP2 里程碑）、`ae7cc31`（EP2）、`ddf8f03`（DP2）、`0bedfcb`（线程扫描）、`b813215`。
- **PR**：仅早期 `KT_NPU_EXPERIMENTAL_TP2=1` 守卫对应 `Pan-Boyi/sglang#4`（**OPEN**）与 `sgl-project/sglang#50675`（**OPEN**，仅 CPU/mock 验证）；全栈 TP2 `I=1024` / 跨步 STNP / `KT_SKIP_R1_ZERO_ADD` / EP2 / DP2 均**无上游 PR**。
- **本地证据路径**：
  - `reports/2026-11-08-taishan-dual-instance*/{REVIEW.md, RESULT.md, CLOSEOUT.md}`
  - `reports/2026-11-30-taishan-dual-card-tp2-milestone/REVIEW.md`
  - `reports/2026-11-30-taishan-dual-card-{ep2,dp2}/REVIEW.md`
  - `reports/2026-11-30-taishan-tp2-cpuinfer-sweep/REVIEW.md`

---

## 第 8 章：2026-12-01 Step 2A / 2B / 2C 轻量机制探针

### 8.1 实验动机和初始假设
在定版 `TP2 / K64 / kt-cpuinfer=96 / KT_SKIP_R1_ZERO_ADD=1` 之后，为精准锁定下一阶段最高 ROI 方向，12 月 1 日连续执行了三项高信噪比机制探针：
1. **探针 2A-合批（ZMQ 空闲微攒批）**：12-01 凌晨终验发现 `B=8` 突发请求每次均随机拆成 `[1, 7]` / `[2, 6]` / `[3, 5]` 跑 2 轮 86 层流式预填（纯热态 TTFT 仍达 `11.55–12.38 s`）。假设：拆批并非 chunk 限制，而是单 Tokenizer 经 ZMQ 投递的毫秒级到达抖动所致；在调度器空闲态加短时 ZMQ 微攒批窗口即可把 2 轮流转压成 1 轮 `[8: 8192]`，直接砍半 `B=8` TTFT。
2. **探针 2A-锁页落页（结案 `mbind` 假设）**：核查 `aclrtMallocHost` 锁页缓冲的真实物理页归属，判断是否有必要做用户态 `mbind`。
3. **探针 2B（CPU MoE `qlen=1..16` 交叉点）**：实测真实 8 层 GGUF 下 `forward_one` vs `forward_many` 的真实交叉点，检验是否应将 `group_min_len = 10` 下调至 `4` 或 `8` 以加速并发与 MTP 校验步。
4. **微探针 2C（TP2 Decode Graph 内外细粒度打点 & `sglang #40673` 定界）**：精确拆分 `NPUGraph` Replay 总时长（含图内 43L 阻塞式 CPU 回调）、Graph 外主机间隙与元数据刷新 6 个子阶段，定量定界上游 `sglang #40673` 元数据融合的真实收益上限。

### 8.2 修改前的执行路径
- **2A（SGLang 请求接收）**：`SchedulerRequestReceiver._pull_raw_reqs()` 仅执行一次非阻塞 `while True: sock_recv(..., zmq.NOBLOCK)` 排空循环，拿到首批到达的 1–3 条请求就立刻广播并启动 43 层流式预填；原生 `PrefillDelayer` 因 `queue_condition` 要求 `global_running_batch_max > 0` 且首轮 `skip_first_delayer=True`，在引擎空闲突发到达时完全不拦截。
- **2B（CPU MoE 路由阈值）**：`LLAMA_MOE_TP::forward()` 以 `qlen < config_.group_min_len`（现网默认 `10`）切分 `forward_one` 与 `forward_many`；但 `forward_one` 拥有方向 2 ARM64 NEON 快核 + `m_block=8/32`，而 `forward_many` 仍走通用 `llamafile_sgemm` 且在 `moe.hpp:1078` 硬编码 `int m_block = QK_K (= 256)`。
- **2C（Decode 图重放）**：仅有端到端 TPOT 与 C++ `KT_MOE_PHASE_TIMING`，缺乏对 `ascend_dsv4_backend._apply_dsv4_graph_metadata` 6 个阶段与 `NPUGraph.replay()` 设备/主机边界的独立拆解。

### 8.3 核心源码文件和函数
- **2A 请求聚合（严格区分实机探针代码与上游 PR `#54303` 代码）**：
  - **TaiShan 实机探针**：`reports/2026-12-01-taishan-step2-probes/prepare_probe2a_sglang.py:371-453`（`_kt_maybe_coalesce_idle_zmq`，运行时读取 `/experiment/coalesce_cfg.json`）。
  - **上游 PR `#54303` 正式实现（`E:\Coder\LLM\sglang` Commit `d489665366c`）**：`python/sglang/srt/managers/scheduler.py`（`Scheduler._can_coalesce_idle_ingress`）与 `python/sglang/srt/managers/scheduler_components/request_receiver.py`（`SchedulerRequestReceiver._maybe_coalesce_idle_reqs`、`resolve_idle_coalesce_target_bs`、`_inspect_single_coalesce_req`），CLI `--idle-prefill-coalesce-ms`。
- **2A 锁页审计**：`reports/2026-12-01-taishan-step2-probes/kt_prefill_opt.py:256-390`（`_audit_pinned_buffers_numa`，见第 3 章片段 3B）。
- **2B CPU MoE 对照**：`kt-kernel/operators/llamafile/moe.hpp:1078-1178`（`forward_many` 硬编码 `m_block = QK_K = 256`）与 `L1227-1244`（`forward` 分发阈值）。
- **2C 细粒度打点**：`reports/2026-12-01-taishan-step3-probes/prepare_step3_sglang.py:384-540`（`patch_2c` 挂钩 `ascend_dsv4_backend._apply_dsv4_graph_metadata` 与 `npu_cudagraph_backend.replay`）。

### 8.4 关键代码片段及逐段解释（重点保留：SGLang 请求聚合 + 2C Profiling 计时代码）

#### 片段 8A：SGLang 请求聚合——Step 2A 实机探针与上游 PR `#54303` 加固版对比
```python
# (1) Step 2A TaiShan 实机运行版 (prepare_probe2a_sglang.py:387-420)：运行时读 JSON 配置切换 0/2/5/10/20/50 ms
def _kt_maybe_coalesce_idle_zmq(receiver, recv_reqs) -> None:
    if not recv_reqs:
        return
    last_b = receiver.get_last_batch()
    if last_b is not None and (not hasattr(last_b, "is_empty") or not last_b.is_empty()):
        return  # 非空闲态直接返回，活跃 Decode 零开销！
    ...
    deadline_ns = t0_ns + int(coal_ms * 1_000_000)
    while _kt_count_gen_reqs(recv_reqs) < target_bs and not receiver.recv_limit_reached(len(recv_reqs)):
        rem_ns = deadline_ns - _kt_time.perf_counter_ns()
        if rem_ns <= 0:
            break
        wait_ms = max(1, int((rem_ns + 999_999) // 1_000_000))
        if not receiver.recv_from_tokenizer.poll(timeout=wait_ms, flags=zmq.POLLIN):
            break
        while not receiver.recv_limit_reached(len(recv_reqs)):
            try:
                recv_reqs.append(sock_recv(receiver.recv_from_tokenizer, zmq.NOBLOCK))
            except zmq.ZMQError:
                break

# (2) 上游 PR #54303 工程加固版 (sglang/python/sglang/srt/managers/scheduler.py & request_receiver.py):
def _can_coalesce_idle_ingress(self) -> bool:
    """严格本地、无副作用空闲检查：不能调 is_fully_idle()/wait_fenced_writes()，
    因为此时对端 TP rank 已经在 _broadcast_reqs_across_ranks 处阻塞等待 rank 0 广播，调任何跨 rank 同步必死锁！"""
    if self.pause_state.paused or not self.running_batch.is_empty():
        return False
    if self.last_batch is not None and not self.last_batch.is_empty():
        return False
    if get_schedule().launches_before_result and self._pending_results(ignore_idle_batches=True) != 0:
        return False
    if not self._pp_microbatches_drained() or self.request_receiver.has_pending():
        return False
    lists = self.request_lists()
    busy_lists = lists.keys() - {ListKind.DECODING, ListKind.PREFILL_LAUNCHED, ListKind.DLLM,
                                 ListKind.PD_HELD, ListKind.UOCR_PARKED, ListKind.UOCR_RELEASED, ListKind.DEFERRED}
    return not any(lists.get(name) for name in busy_lists)

# 在 SchedulerRequestReceiver._maybe_coalesce_idle_reqs() 中新增三项生产安全护栏：
# ① 遇健康检查 (is_health_check_request) 或控制/非生成消息立即 stop_now 退出，绝不延迟控制面；
# ② 内层 NOBLOCK 排空循环也检查 time.monotonic_ns() >= deadline_ns 与 gen_count >= target_bs；
# ③ target_bs = min(prefill_max_requests, max_running_requests) 并受 max_recv_per_poll 约束。
```
- **逐段解释**：面试中如果被追问“为什么不直接复用 `Scheduler.is_fully_idle()`？”，这里是最硬核的分布式系统答案——`_pull_raw_reqs()` 只在 `tp_rank == 0` 执行，此时 `tp_rank >= 1` 已经阻塞在 Gloo/SHM 广播点上；`is_fully_idle()` 可能触发跨 rank 屏障导致 TP 死锁，因此必须编写纯本地、零副作用的 `_can_coalesce_idle_ingress()`！

#### 片段 8B：探针 2C TP2 Decode Graph 内外细粒度计时代码（`reports/2026-12-01-taishan-step3-probes/prepare_step3_sglang.py:433-466, 512-532`）
```python
# 1) ascend_dsv4_backend._apply_dsv4_graph_metadata (精准对准 sglang #40673 目标池 6 子阶段):
_t0 = time.perf_counter_ns(); ctx = self._build_dsv4_graph_replay_ctx(forward_batch)
_t1 = time.perf_counter_ns(); self._refresh_graph_seq_metadata(ctx)
_t2 = time.perf_counter_ns(); self._refresh_graph_compress_page_tables_direct(ctx)   # cpt_us
_t3 = time.perf_counter_ns()
if ctx.graph_mode.is_decode():
    self._refresh_graph_decode_compress_1d_direct(ctx)                               # dc1d_us (含 Overlap 首次同步等待)
_t4 = time.perf_counter_ns(); self._refresh_graph_swa_metadata_direct(ctx)           # swa_us
_t5 = time.perf_counter_ns(); self._refresh_graph_kernel_metadata(ctx)               # kmeta_us
_t6 = time.perf_counter_ns()
# 累加到 builtins._KT_2C_META_STEP（无文件 I/O，零干扰）

# 2) npu_cudagraph_backend.replay (区分整个 Graph Replay 设备流总墙钟 dev_replay_ms 与 Graph 外主机间隙 non_graph_gap_ms):
_now = time.perf_counter_ns()
_step_ms = ((_now - _st["last_t"]) / 1e6) if (_st["last_t"] > 0 and (_now - _st["last_t"]) < 2e9) else None
_e0, _e1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
_e0.record(); _t0 = time.perf_counter_ns()
self._graphs[shape_key].replay()
_t1 = time.perf_counter_ns(); _e1.record()
_st["recs"].append((_bs, _step_ms, (_t1 - _t0) / 1e6, _e0, _e1, _meta_snap))
if len(_st["recs"]) >= 32:  # 每 32 步才批量 sync 落盘一次，避免单步打断 Overlap 流水！
    torch.npu.synchronize()
    for _rbs, _sms, _hms, _ev0, _ev1, _msnap in _st["recs"]:
        _dms = float(_ev0.elapsed_time(_ev1))  # 整个 NPU Graph Replay 在设备流上的总执行时间（含图内 43 层阻塞式 CPU MoE 回调！）
```
- **逐段解释（严格厘清 `dev_replay_ms` 与残差定义）**：
  1. 用每 32 步才批量 `synchronize()` 的 `torch.npu.Event` 架构，在不破坏 SGLang Overlap Scheduler 流水线的前提下，首次精确分离出“被 Overlap 掩盖掉的主机同步等待（`dc1d`）”与“真正暴露在关键路径外的 Graph 外主机间隙（`non_graph_gap_ms = step_ms - dev_replay_ms`）”。
  2. **关键定义边界**：由于全部 43 层 CPU MoE 通过**阻塞式 ACL 主机回调（`ACL_CALLBACK_BLOCK`）**捕获在 NPU Graph 内部，因此 `_ev0.elapsed_time(_ev1)` 测得的 **`dev_replay_ms` 是整个 NPU Graph Replay 在设备流上的总墙钟执行时间——内部已同时包含 NPU 算子、86 次跨 PCIe `SYS` HCCL AllReduce、D2H/H2D 搬运以及全部 43 层阻塞式 CPU MoE 回调（含侧流重叠）**，绝不是“纯 NPU 计算时间”。
  3. 相应地，`cpu_moe`（`KT_MOE_PHASE_TIMING` 独立累加的 43 层 `max_tp + merge`）与 `dev_replay_ms` 并非同一计时器切分出的互斥段，因此 **`dev_replay_ms - cpu_moe` 属于工程近似残差**：反映 Graph Replay 内除 CPU MoE 纯计算外的其余开销（NPU Attention/mHC/Shared Expert/Router/驻留 NPU MoE + 86× `SYS` HCCL + D2H/H2D + ACL 回调派发开销，**并已扣减** CPU 与 NPU 侧流并行重叠的净额），而非孤立的纯 NPU kernel 计时。

### 8.5 实验硬件、配置和测试负载
- **2A（`step2-probes-20261201-v1`）**：定版 `TP2/K64/kt-cpuinfer=96/KT_SKIP_R1_ZERO_ADD=1`，同热态容器保持 `--chunked-prefill-size 8192` 不变，做 `split_a (0ms) → coal20_a (20ms) → coal20_b (20ms) → split_b (0ms)` 四轮 ABBA（`8×1024→512`），另加 `0/2/5/10/20/50 ms` 窗口扫描（`8×1024→64` & `B=1 1024→64`）。
- **2B（`step2-probes-20261201-v1`）**：8 层真实 MXFP4 GGUF（`L0..L7`, `27.36 GB >> 128 MB L3`），`K=64`、`96` 线程，ABBA 独立子进程测 5 种路由模式 × 7 档 `qlen ∈ {1,2,3,4,8,12,16}`（共 35 组合），并加测 43 层 `NPUGraph` 侧流直接回调验证。
- **2C（`step3-probes-20261201-131800`）**：定版 `TP2/K64/c96`，`B=1/4/8` 各跑 `160` 步（取稳态 `263–281` 步中位数）。

### 8.6 原始数据与指标计算口径

#### 表 8-1：探针 2A-合批同热态 ABBA（`8 × 1024 → 512`，`chunked_prefill_size=8192`）
| 轮次 | 窗口 | 实测分批 | 轮数 | ZMQ 实测等待 | 中位 TTFT | 总墙钟 | `e2e` | `agg_dec` | `srv_dec` |
| :--- | :---: | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `split_a` | `0 ms` | `[1:1024, 7:7168 (+1 run)]`* | 2 | — | `18.521 s`* | `77.65 s` | `52.75` | `70.10` | `70.53` |
| **`coal20_a`** | **`20 ms`** | **`[8: 8192]`** | **1** | **`1.528 ms`** | **`6.756 s`** | **`64.01 s`** | **`63.99`** | **`71.41`** | **`71.59`** |
| **`coal20_b`** | **`20 ms`** | **`[8: 8192]`** | **1** | **`1.808 ms`** | **`6.815 s`** | **`65.00 s`** | **`63.02`** | **`70.84`** | **`71.06`** |
| `split_b` (纯热态) | `0 ms` | `[1:1024, 7:7168 (+1 run)]` | 2 | — | `12.382 s` | `72.35 s` | `56.61` | `69.03` | `70.18` |
| **纯热态对比** | `20 vs 0` | `[8]` vs `[1, 7]` | `1 vs 2` | `1.67 ms` | **`6.79 vs 12.38 s` (−45.2%)** | `64.51 vs 72.35 s` | **`63.51 vs 56.61` (+12.2%)** | **`71.12 vs 69.03`** | `71.33 vs 70.18` |

*\*`split_a` 第二拍遇首次混合形 `M=7169` 编译（+6.1 s）；`split_b` 复用热形 `M=7169`，为 100% 纯热态基线。另：窗口扫描短输出 `8×1024→64` 中 `20 ms` 达 `e2e 34.67 vs 24.54 (+41.3%)` 单列报告不与 512-tok 混淆；`B=1` 服务端实测空闲入口等待 **`20.15 ms`**（客户端 `n=2` 为 `5.763 vs 5.845 s`，方差大于 20 ms）。*

#### 表 8-2：探针 2B CPU MoE `forward_one` vs `forward_many` 交叉点（8 层真实 GGUF 折算 43 层 `ms`，35/35 100% Bit-Exact）
| `qlen` | `r1` 均匀无重合 | `r2` 真实并发 Zipf (`reuse 1.0→1.24`) | `r3` 中重合 (`1.0→1.84`) | `r4` 高重合 MTP (`1.0→4.07`) |
| :---: | --- | --- | --- | --- |
| `1` | **`11.62`** vs `22.24` (`0.52×`) | **`8.21`** vs `19.66` (`f_one` 快 **`2.39×`**) | **`9.16`** vs `20.06` | **`9.25`** vs `20.31` (**`2.20×`**) |
| `2` | **`22.49`** vs `28.71` | **`15.55`** vs `24.32` (`1.56×`) | **`17.63`** vs `27.61` | **`17.80`** vs `34.83` (`1.96×`) |
| `4` | **`43.24`** vs `54.74` | **`31.51`** vs `38.78` (`1.23×`) | **`34.61`** vs `43.90` | **`33.45`** vs `56.92` (`1.70×`) |
| `8` | **`85.00`** vs `88.70` | **`64.34` vs `64.11`**（**打平** `1.004×`） | **`68.33`** vs `71.17` | **`63.02`** vs `88.86` (**`1.41×`**) |
| **`12`** | `127.21` vs **`125.84`** (`1.011×`) | `95.11` vs **`90.24`** (**`1.054×`**, −4.87 ms) | `101.38` vs **`100.52`** | **`89.54`** vs `132.66` (`1.48×`) |
| **`16`** | **`167.82`** vs `170.84` | `126.77` vs **`112.72`** (**`1.125×`**, **−14.04 ms**) | `132.39` vs **`122.95`** | **`116.71`** vs `166.01` (`1.42×`) |
| **交叉点** | **`qlen = 12`** | **`qlen = 12`**（43L Graph 验证同为 **`12`**） | **`qlen = 16`** | **无（`f_one` 全程胜 `1.41×–2.20×`）** |

#### 表 8-3：微探针 2C TP2 Decode Graph 内外细粒度拆解（Rank 0 中位数，`263–281` 稳态步）
| 并发 `B` | 服务端 `step_ms` | `dev_replay_ms`（Graph 总执行，含图内 43L CPU 回调） | Graph 外主机间隙 `non_graph_gap_ms` (占比) | 独立测得 43L CPU MoE (占 `step`) | 近似工程残差 (`dev_replay − cpu_moe`)* | 主机非阻塞元数据 (`ctx+seq+cpt+swa+kmeta`) | `meta_dc1d` (含 Overlap 等待) |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`B=1`** | `43.183 ms` | **`39.712 ms` (92.0%)** | **`3.471 ms` (8.0%)** | `12.16 ms` (28.2%) | **`27.55 ms`** (63.8%) | `2.543 ms` (`cpt 1.16, kmeta 0.83`) | `27.068 ms` |
| **`B=4`** | `75.751 ms` | **`72.185 ms` (95.3%)** | **`3.566 ms` (4.7%)** | `38.61 ms` (51.0%) | **`33.58 ms`** (44.3%) | `3.088 ms` (`cpt 1.60, kmeta 0.82`) | `51.590 ms` |
| **`B=8`** | `118.316 ms` | **`114.659 ms` (96.9%)** | **`3.657 ms` (3.1%)** | **`81.44 ms` (68.8%)** | **`33.22 ms`** (28.1%) | `3.686 ms` (`cpt 2.14, kmeta 0.83`) | `85.865 ms` |

*\*口径说明：`dev_replay_ms` 包含图内全部 NPU 算子、86× `SYS` HCCL、D2H/H2D 与 43 层阻塞式 CPU MoE 回调；`dev_replay − cpu_moe` 是扣除独立 C++ `KT_MOE_PHASE_TIMING` 后的工程近似残差（含侧流重叠净额与 ACL 回调派发开销），不是孤立的纯 NPU 算子计时。*

### 8.7 正负结果及原因分析
1. **2A-合批大胜**：`1.5–14.3 ms` ZMQ 投递抖动是 `B=8` 拆批元凶；空闲 `20 ms` 窗口 100% 合出 `[8]`，纯热态 TTFT 直降 **−45.2%（`12.38 → 6.79 s`）**、`e2e +12.2%`。
2. **2A-`mbind` 及时止损**：`/dev/davinci_manager` SVM 映射返回 `-EFAULT`，且 Rank 1 奇层拷贝大部分被设备流水掩盖——Rank 1 总 `prefetch_wait` 为 `112.0–120.8 ms`（占 `6.79 s` TTFT **`1.65%–1.78%`**），相对 Rank 0（`57.1–92.4 ms`）的额外等待差值仅 `28.5–55.0 ms`（占 TTFT **`0.42%–0.81%` / `<0.9%`**），避免无用功。
3. **2B 证伪“下调 `group_min_len` 加速 MTP/B=8”假设**：两大深层原因——① 单专家 MXFP4 按 4 NUMA 沿 `I` 切分（`I_local=512`）精确为 **`3.1875 MiB / NUMA`**（`3×4096×512×17/32 = 3,342,336 B`；注：原 12-01 归档报告误将整层 256 专家 `3.423 GB` 写成单专家 `3.42 MB` 再除 4，误得 `855 KB / NUMA` 与 `~37 个专家分片`，此处已依据模型参数与 GGUF 文件字节数纠偏），**32 MiB L3 理想容纳上限约 ~10 个完整专家分片**（未计激活、运行时缓冲与组相联冲突），依然足以覆盖高重合 MTP（`r4`）每层仅激活 **3–9 个唯一专家**的工作集，使 `forward_one` 层内重复路由直接受益于 L3 缓存复用（`r4` 单层 `1465 μs` vs `r1` `1977 μs`）；② `forward_many` 缺方向 2 NEON 快核且硬编码 `m_block = 256`，每专家 `up_gate` 仅 `512/256 = 2` 个任务，高重合 MTP（仅 3–9 激活专家）仅 6–18 个任务，导致 **24 物理核严重饥饿**！确认保留 `group_min_len = 10` 不动（精准保住 `B=1..8` 走 `forward_one`、`B=16` 走快 12.5% 省 14 ms 的 `forward_many`）。
4. **2C 精准定界 `sglang #40673` 与全链路架构分工**：Graph 外主机间隙仅 `3.47–3.66 ms`（Rank 1 仅 `2.92–2.99 ms`），定界 `#40673` 元数据融合理论上限仅 **`~1.5–2.5 ms`（`B=8` 约 `1.5%–2.2%`）**；真正大头是 `B=1` 下 **`~27.6–33.6 ms`** 的 Graph 内扣除 CPU MoE 后的近似工程残差（NPU 算子 + 86× `SYS` HCCL + 通信/回调框架净开销，靠第 9 章 MTP 摊薄）与 `B=8` 下占 **`68.8%`（`81.4 ms`）** 的 CPU MoE（未来靠重构 `forward_many` 方向 2 NEON + `m_block=32` 突破）。

### 8.8 已证实结论与尚未证实的推断
- **已证实**：ZMQ 空闲 `20 ms` 合批收益；`aclrtMallocHost` 属 `VM_PFNMAP`；`qlen=12` 交叉点与 `r4` `forward_one` 全胜；`dev_replay_ms`（整个 Graph Replay 设备流总时长，含图内 43L 阻塞式 CPU MoE 回调）占 `step_ms` 的 `92.0%–96.9%`，Graph 外主机间隙仅 `3.47–3.66 ms` 与 `#40673` 理论天花板。
- **未证实边界**：① 2A 仅作用于空闲态触发，在途解码期间新请求交错合批未测试；② `B=8` 在 Ascend NPU 上因批归约浮点非结合律存在跨轮长文本分叉（同配置 `0 ms` 两轮中位前 `50.0` tok 一致，`20 ms` 两轮中位前 `35.0` tok 一致）；③ 2C 因开启 `KT_MOE_PHASE_TIMING=1`，`B=8` 步长 `118.3 ms` 略高于洁净态 `~112 ms`，且 `dev_replay − cpu_moe` 是跨计时器相减的工程近似残差（含侧流重叠净额），不能直接等同于纯 NPU kernel 耗时。

### 8.9 实验局限与正确性验证
- 2B `35/35` `(regime, qlen)` 组合 **100.0% Bit-Exact（`max_abs_diff = 0.0`）**；2A 全部波次 `graphF = 0`；259 + 134 次温控遥测正常，全部容器清理通过。

### 8.10 对应 Git Commit、PR 及本地证据路径
- **Commits**：`5cbc670`（Step 2A/2B）、`56d9dbe`（含 2C 探针）；SGLang PR 分支 `d489665366c`。
- **PR**：**`sgl-project/sglang#54303`**（**OPEN**，2026-12-01，`[Perf] scheduler: Add opt-in idle ingress coalescing for high-cost prefill`，含 7 文件与 CPU/gloo TP2 单测；**未在官方 `main` 上做过 910B 实机跑测**）。
- **本地证据路径**：
  - `reports/2026-12-01-taishan-step2-probes/{REVIEW.md, prepare_probe2a_sglang.py, kt_prefill_opt.py, runs/step2-probes-20261201-v1/{probe2a-summary.json, probe2b-summary.json, pinned_numa_rank0.json, pinned_numa_rank1.json}}`
  - `reports/2026-12-01-taishan-step3-probes/{REVIEW.md, prepare_step3_sglang.py, bench_2c_timing.py, runs/step3-probes-20261201-131800/probe2c-summary.json}`
  - `E:\Coder\LLM\sglang\python\sglang\srt\managers\{scheduler.py, scheduler_components\request_receiver.py}`

---

## 第 9 章：原生 MTP、自适应投机解码与混合流量实验（Step 3A / 3B / 3C）

### 9.1 实验动机和初始假设
1. **3A 原生 `mtp.0` 投机解码与自适应收官**：探针 2C 表明 `B=1` 下 `TP2/K64/c96` 的 Graph Replay 扣除 43 层 CPU MoE 纯计算后仍有 **`~27.6 ms`（63.8%）** 的近似非 CPU 残差（NPU 算子 + 86× `SYS` HCCL + 通信/回调框架净开销），而 DeepSeek-V4-Flash 权重原生自带 1 层 `mtp.0` 草稿层（256 个 W8A8 专家）。假设：让 `mtp.0` 全部 256 专家直驻双卡 NPU（`~+3.6–3.9 GiB/卡`），可在 `B=1`（乃至 `B=2`）靠一次校验接受 `~1.8–2.3` token 摊薄该段固定开销；而在 `B=4` 下 CPU MoE 已占 51%，投机校验会把 `qlen` 翻倍至 `8–16`，预期必退化，须靠 `--speculative-adaptive` 自动降回 `steps=0` 单实例通吃高低并发。
2. **3C 混合流量干扰（`1P1D` 架构边界门禁）**：在单机混部 `TP2/K64/c96` 上，验证 `B=4/8` 稳态解码在途注入单条 `1K/4K/8K` 流式预填请求究竟造成多大 ITL 尾延迟停顿，为是否立项双 Socket `1P1D` 分离提供量化判据。
3. **（附）3B EP2 32K 紧凑路由**：验证用 `npu_moe_init_routing_v2(active_expert_range)` 消去第 7 章发现的 `weight=0` 占位 GMM（`+490 ms`）后，是否足以逆转 EP2 与 TP2 的选型结论。

### 9.2 修改前的执行路径
- **原生 MTP 阻断的两处上游缺陷**：
  1. `python/sglang/srt/layers/moe/kt_ep_wrapper.py`：`create_kt_config_from_server_args()` 未检查 `get_flags().moe.in_speculative_scope`，导致在 `draft_model_build_scope()` 内构建 `mtp.0`（`layer_id=0`）时误将其套上 `KTEPWrapperMethod(layer_idx=0)`，直接与主模型第 0 层 CPU GGUF 专家冲突崩溃（43 个 GGUF 中并无 `mtp.0` 层）。
  2. `python/sglang/srt/models/deepseek_v4.py`：`DeepseekV4ForCausalLM.hf_to_sglang_mapper` 的 `orig_to_new_prefix` 仅包含 `"layers.": "model.layers."` 与 `"head": "lm_head"`，遗漏了 `"mtp.0.head": "model.shared_head.head"` 与 `"mtp.0.": "model.decoder."`，导致 `compressed-tensors` 忽略列表匹配失败，将 BF16 的 `mtp.0.attn.{wq_a,wkv,wo_a}` 误实例化为 INT8。
- **3C 混部路径**：新到达 `>=512` token 请求在主推理循环中触发 43 层全专家 PCIe 流式预填，所有在途解码请求必须等待该 prefill pass 全部完成才能继续下一个 decode step。

### 9.3 核心源码文件和函数
- **Bug 1（上游 PR `#54421`）**：`E:\Coder\LLM\sglang-pr-kt-spec-guard\python\sglang\srt\layers\moe\kt_ep_wrapper.py`（`create_kt_config_from_server_args` 增加 `in_speculative_scope` 保护）。
- **Bug 2（⚠️ 仅本地部署补丁，未入 `#54421`）**：`reports/2026-12-01-taishan-step3-probes/prepare_step3_sglang.py:59-77, 173-199`（补丁 `deepseek_v4.py` `hf_to_sglang_mapper`）及 `reports/2026-12-01-taishan-3a-mtp-acceptance/prepare_3a_sglang.py`。
- **3A 计时探针**：`prepare_step3_sglang.py:79-171`（`eagle_worker_v2.py` 拆 `draft / verify / draft_extend` 耗时）。
- **3B EP2 紧凑路由**：`prepare_step3_sglang.py:223-320`（`_streaming_fused_experts_ep2_compact` 调 `torch.ops.npu.npu_moe_init_routing_v2(..., active_expert_range=[ep_start, ep_end], ...)`）。

### 9.4 关键代码片段及逐段解释

#### 片段 9A：上游缺陷 1 修复（PR `#54421`）与缺陷 2 本地补丁（`prepare_step3_sglang.py:41-75, 178-197`）
```python
# 1) kt_ep_wrapper.py: create_kt_config_from_server_args() —— 已提上游 PR sgl-project/sglang#54421
if server_args.kt_weight_path is None:
    return None
try:
    from sglang.srt.runtime_context import get_flags
    if getattr(get_flags().moe, "in_speculative_scope", False):
        return None  # 跳过 KT CPU 卸载，让 mtp.0 全部 256 个 W8A8 专家直驻双卡 NPU HBM (+3.6~3.9 GiB/卡)
except Exception:
    pass

# 2) deepseek_v4.py: DeepseekV4ForCausalLM.hf_to_sglang_mapper —— 仅本地部署树补丁（未在 #54421 中）
orig_to_new_prefix = {
    "layers.": "model.layers.",
    "mtp.0.head": "model.shared_head.head",  # 修复 compressed-tensors ignore 列表匹配
    "mtp.0.": "model.decoder.",              # 修复 mtp.0.attn.{wq_a,wkv,wo_a} 被误量化为 INT8
    "head": "lm_head",
}
```
- **逐段解释**：修复两处缺陷后，按 `deepseek_v4_hook.py` 规范启动 `--speculative-algorithm EAGLE --speculative-eagle-topk 1 --speculative-num-steps S --speculative-num-draft-tokens (S+1)`，一次性通过全量加载、KV/位置提交与 `NPUGraph` 捕获（`npu graph: True`）。

### 9.5 实验硬件、配置和测试负载
均基于定版 `TP2 / EP1 / DP1 / K64 / kt-cpuinfer=96 / KT_SKIP_R1_ZERO_ADD=1 / mf=0.84`：
1. **3A 可行性门禁（`step3-probes-20261201-124200 / 131800`）**：2 条短功能 + 256-tok 热轮验证盈亏平衡线。
2. **3A 7 阶段零插桩正式验收（`mtp3a-formal-20261201-135030`）**：`off_a → mtp1_a → mtp1_b → off_b`（单步完整 ABBA）+ `mtp1_w → mtp2_a → mtp3_a`（多步扫描，`bs=[1,2,4]`，`max_total_tokens=73728`），冻结 `1K/4K→1000` + `B=4 4×1024→512`（160-tok 跨页预热）+ 6 阶段固定历史 top-5 logprob 复查。
3. **3A 收官 `B=2` 交叉点与 `--speculative-adaptive`（`mtp3a-closing-20261201-180600`）**：固定 `b2_mtp2`（`2×1024→512` 两轮）+ 单容器 `--speculative-adaptive` + `SGLANG_SPEC_SKIP_ZERO_STEP_DRAFT_EXTEND=1` 实测 `{"1":[2], "2":[0], "4":[0]}`。
4. **3C 混合流量干扰（`mixed3c-20261201-153500`）**：全 6 种混合形状 `(B=4, B=8) × (1K, 4K, 8K)` 预热后，背景 `B` 并发稳态解码 256 tok（`>=64` tok 时注入 1 条 `1K/4K/8K→64`），`bs=[1,2,4,5,8,9]`，`max_total_tokens=147456`，每档 2 轮正式。

### 9.6 原始数据与指标计算口径

#### 盈亏平衡公式（3A 门禁推导）
- 非投机 `B=1` 单步耗时 = `42.7 ms`；`S=1` 投机全步（`draft + verify + draft_extend`）≈ **`70–74 ms/step`**（中值 `72 ms`）→ 盈亏平衡平均接受长度 `accept_len_break_even = 72 / 42.7 = 1.69 tok/step`（即 1 步接受率 `>= 69%` 即净提速）。

#### 表 9-1：3A 7 阶段零插桩正式验收（`mtp3a-formal-20261201-135030`，`B=1` 冻结 `1K/4K→1000`）
| 阶段 / 模式 | 负载 | TTFT (s) | 总耗时 (s) | TPOT (ms) | Decode (tok/s) | 稳态 `s400` | vs `OFF` | `accept_len` (`verify_ct`) | 峰值 HBM NPU2/5 (MiB) | `output_ids` SHA[:12] |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :---: | :---: | :--- |
| `off` ABBA 均 (`a/b`) | `1K→1000` | `5.522` | `48.120` | `42.640` | `23.452` | `23.224` | 基线 | — | `52,804 / 52,744` | `668432abe33c` (2/2 一致) |
| **`mtp1` ABBA 均** (`a/b`) | `1K→1000` | `5.510` | **`42.588`** (`-11.5%`) | **`37.115`** | **`26.945`** | **`27.108`** (`+16.7%`) | **`-12.96% / +14.89%`** | `1.8315` (`546`) | `56,513 / 56,452` (`+3.62G`) | `ca49e30141ed` (3/3 一致) |
| **`mtp2_a` (甜点)** | `1K→1000` | `5.527` | **`42.569`** | **`37.078`** | **`26.970`** | `26.743` | **`-13.04% / +15.00%`** | **`2.2173`** (`451`) | `56,767 / 56,706` (`+3.87G`) | `3c8dfc487096` |
| `mtp3_a` (过拐点) | `1K→1000` | `5.136` | `45.829` | `40.733` | `24.550` | `25.621` | `-4.47% / +4.68%` | `2.3641` (`423`) | `56,788 / 56,725` | `2c28fe3bc861` |
| `off` ABBA 均 (`a/b`) | `4K→1000` | `5.834` | `48.696` | `42.904` | `23.309` | `23.363` | 基线 | — | `52,804 / 52,744` | `4c311eea3742` (2/2 一致) |
| **`mtp1` ABBA 均** (`a/b`) | `4K→1000` | `5.994` | **`44.602`** (`-8.4%`) | **`38.647`** | **`25.877`** | **`26.053`** (`+11.5%`) | **`-9.92% / +11.02%`** | `1.7921` (`558`) | `56,513 / 56,452` | `cb62cb6b3050` (3/3 一致) |
| **`mtp2_a` (甜点)** | `4K→1000` | `6.193` | **`43.469`** (`-10.7%`) | **`37.313`** | **`26.800`** | **`27.577` (`+18.04%`)** | **`-13.03% / +14.98%`** | **`2.3095`** (`433`) | `56,767 / 56,706` | `7d9672317a67` |
| **`mtp3_a` (净退化 ❌)** | `4K→1000` | `5.814` | `49.880` | `44.109` | `22.671` | `22.795` | **`+2.81% / -2.74%` ❌** | `2.2676` (`441`) | `56,789 / 56,725` | `a5a0eb41b2bb` |

#### 表 9-2：3A `B=4` 退化、`B=2` 交叉点与 `--speculative-adaptive` 收官（分轮次严格标注）
- **`B=4` 并发退化（`mtp3a-formal-135030`，`4×1024→512`，经 160-tok 跨页预热）**：
  - `off` ABBA 均：`agg_dec` **`52.44 tok/s`**（`e2e 41.20`，TPOT `76.27 ms`）
  - `mtp1_w`：`33.70 tok/s`（**−35.7%**，`accept_len 1.911`）；`mtp2_a`：`33.78 tok/s`（**−35.6%**，`2.463`）；`mtp3_a`：`31.06 tok/s`（**−40.8%**，`2.658`）。
  - *(注：未跨页 64-tok 预热的 `mtp1_a/b` 退化更剧，达 `18.99 tok/s` / −63.8%。)*
- **`B=2` 交叉点与单实例自适应（`mtp3a-closing-20261201-180600`）**：
  - 独立 `b2_mtp2`（`S=2, 2×1024→512`）：首轮 `r0` 含 1-of-2 跨页编译 `24.24 tok/s`；**纯热轮 `r1` 达 `38.177 tok/s`（TPOT `51.882 ms`, `e2e 26.24`, `accept_len 2.393`）**，较 `steps=0`（`31.104 tok/s`, `64.28 ms`）快 **`+22.7%`** 并反超硬隔离 DP2（`33.40 tok/s`）！*(注：独立 `b2_off` 阶段在 160-tok 预热波触发 `AssertionError: Truncated B=2` 中止，因此 `steps=0` 参照取自同容器自适应 `B=2→[0]`，且与 Step 2c `31.10 tok/s` 一致。)*
  - **单实例 `--speculative-adaptive` + `SGLANG_SPEC_SKIP_ZERO_STEP_DRAFT_EXTEND=1`（⚠️ 实际仅验收 `{"1":[2], "2":[0], "4":[0]}`；峰值 HBM `57,287/57,222 MiB`，余 `~8.2 GiB/卡`）**：
    - `B=1 1K/4K→1000`：**`26.728 / 26.910 tok/s`**（`4K s400 27.564`，与 `mtp2_a` 逐位一致）；
    - `B=2`（实际跑 `steps=0`）：`31.104 tok/s`（`accept_len 1.002`）；
    - `B=4`（自动回退 `steps=0`）：**`47.837 tok/s`**（较固定 `mtp2` `33.78` 恢复 **`+41.6%`**，保住非投机 `91.2%` 吞吐）。

#### 表 9-3：3C 混合流量干扰实测（`mixed3c-20261201-153500`，在途 `B=4/8` 解码注入 `1K/4K/8K`）
| 场景 | 在途 `P50` | 表观 `P95` | 表观 `P99` | **最大硬冻结 `max_stall` (`r0 / r1`)** | `pre_p50 → post_p50` | 注入请求 TTFT | 整体 TPOT |
| :--- | ---: | ---: | ---: | :---: | :---: | ---: | ---: |
| **`B=4` 对照** | `76.4 ms` | `106.2 ms` | `118.7 ms` | **`240.6 ms`** | `87.0 → 73.8 ms` | — | `79.9 ms` |
| `B=4 + 1K / 4K / 8K` | `84.1 / 86.6 / 84.9` | `111.4 / 115.5 / 114.8` | `174.4 / 204.1 / 161.2` | **`5.59 / 6.12 / 6.71 s`** (`23×–28×`) | `+0.3% / -1.3% / +7.7%` | `5.65 / 6.20 / 6.79 s` | `103.3 / 108.5 / 108.1` |
| **`B=8` 对照** | `114.1 ms` | `129.4 ms` | `154.4 ms` | **`201.3 ms`** | `115.3 → 114.0 ms` | — | `115.4 ms` |
| `B=8 + 1K / 4K / 8K` | `130.0 / 132.2 / 130.8` | `156.2 / 167.0 / 157.6` | `235.0 / 296.2 / 209.5` | **`5.62 / 6.01 / 6.63 s`** (`28×–33×`) | **`+13.4% / +10.2% / +18.0%`** | `5.75 / 6.11 / 6.73 s` | `150.7 / 155.1 / 155.5` |

- **（附）3B EP2 32K 紧凑路由（`step3-probes-20261201-124200`）**：Stage 0 单层 `M=31540` GMM `39.73 → 34.15 ms`（−14.0%，`r0_r1_byte_exact=True, cos=0.999995`）；Stage 1 32K ABBA TTFT **`11.821 → 11.632 s`（−188.8 ms / −1.60%）**，16K `−173.1 ms`，不改 TP2 首选结论。

### 9.7 正负结果及原因分析
- **3A 正负规律极度清晰**：① 仅有 1 层原生 `mtp.0`，`mtp2`（`S=2`）在 `B=1` 达到最佳甜点（`4K s400 = 27.58 tok/s`, `+18.04%`），`mtp3` 边际接受率塌陷导致 `4K` 反慢 `−2.74%`；② `B=1..2` 处于恒定 NPU/HCCL 瓶颈区，投机净赚（`B=2` 达 `38.18 tok/s` `+22.7%`）；`B=4` 进入 CPU MoE 瓶颈区，校验 `qlen` 翻倍致 `agg_dec` 暴跌 `−35.6%~−40.8%`，`--speculative-adaptive` 自动降 `steps=0` 成功挽回 `+41.6%`。
- **3C 硬冻结机制与架构结论**：任何 `>=512` token 新请求触发 43 层 PCIe 流式预填，必然让所有在途解码请求**集体硬冻结 `5.59–6.71 s`（几乎等于新请求 TTFT）**。若在线多租户交互硬要求 ITL `< 1 s`，双 Socket `1P1D` 是清晰物理隔离候选（代价是 `1D` 退回 `K=32` + 跨 `SYS` KV 传输工程）；单机本地部署保持混部 `TP2/K64/c96` 即可。

### 9.8 已证实结论与尚未证实的推断（严守四条红线）
- **已证实**：`mtp1` ABBA 净提速 `+14.9% / +11.0%`；`mtp2` 为 `B=1` 最佳甜点；`B=2` 独立热轮 `mtp2` 达 `38.18 tok/s`；`B=4` 固定投机必退化；`--speculative-adaptive` 在 **`{"1":[2],"2":[0],"4":[0]}`** 下已实机验收通过；3C 单次注入必然引发 `5.59–6.71 s` 全体硬冻结。
- **尚未证实/严格保留边界**：
  1. **截至 12-01 收官轮**：`{"1":[2], "2":[2], "4":[0]}` 为推荐配置，尚未在 `--speculative-adaptive` 单实例内实机验收，`B=3` 未测；**上述两项随后已于 12-10 P0-4 实机闭环（见第 11.3 节），并在叠加 12-09 NEON 小批量微核后由 12-10 全栈终版进一步拓宽至 `{"1..4":[2], "8":[0]}`（见第 13.1 节）**。
  2. **MTP 跨模式贪心分叉根因待定**：同模式跨加载 100% Bit-Exact；跨模式分叉点在 `1024@36`（`off 343` vs `mtp1/2 305`）、`1024@37`（`off 11657` vs `mtp3 5356`）、`4096@9`（`off 15890` vs `mtp1/2/3 2619`）。6 阶段固定历史 top-5 logprob 逐位一致且均落在近距 top-3（`4096@9` 上 `mtp` 命中全 W8A8 预填 top-1），排除了 KV/位置索引破坏，但**跨模式分叉根因暂保留为待定，严禁宣称跨模式逐位等价**。
  3. **3C 表观 P99 与注入后降速归因均未实证**：单次注入 256-tok 窗口中 1 个冻结 token 仅占 `0.39%`（P99.6），高频连续到达流量的真实 P99 需连续流量实测；`B=8` 注入后 `post_p50` 升 `+10%–18%`（脚本切片混入 ~24 tok `B=9`，日志纯 `B=8` 亦从 `~72.8` 降至 `~61.4 tok/s`），提示 `KT_DYNAMIC_RESIDENT=1` 覆写可能是主因，但**归因待开关 `KT_DYNAMIC_RESIDENT` 对照实验确认**。

### 9.9 实验局限与正确性验证
- 3A 门禁短功能 `2/2` 通过；7 阶段零插桩验收 791 次温控采样最高 `64°C/60°C`，同模式 100% Bit-Exact；收官轮 261 次采样最高 `59°C/55°C`；3C 194 次采样最高 `66°C/62°C`，全程 `graphF=0`，容器全部清理验证通过。

### 9.10 对应 Git Commit、PR 及本地证据路径
- **Commits**：`56d9dbe`（Step 3 探针 3A/3B/2C）、`061759b`（3A 7 阶段正式验收）、`14acce5`（3C 混合流量）、`5b296ccc`（3A 收官 `B=2`/自适应 & PR 草案）、`d531cad`（收紧指标与边界）。
- **PR**：**`sgl-project/sglang#54421`**（**OPEN**，2026-12-01，commit `fdc09d692dc`，**仅包含 `kt_ep_wrapper.py` 的 `in_speculative_scope` 保护与单元测试；不含 `deepseek_v4.py` `hf_to_sglang_mapper` 补丁、不含自适应验证，且未在官方 `main` 上做过 910B 实机整机跑测**）。
- **本地证据路径**：
  - `reports/2026-12-01-taishan-step3-probes/{REVIEW.md, prepare_step3_sglang.py}`
  - `reports/2026-12-01-taishan-3a-mtp-acceptance/{REVIEW.md, PR_DRAFT_SGLANG_KT_SPEC_GUARD.md, runs/mtp3a-formal-20261201-135030/, runs/mtp3a-closing-20261201-180600/}`
  - `reports/2026-12-01-taishan-3c-mixed-traffic/{REVIEW.md, runs/mixed3c-20261201-153500/probe3c-summary.json}`

---

## 第 10 章：双卡最终性能结果、108 题质量验证与上游 PR 归属总审计

### 10.1 实验动机和初始假设
- **动机**：在 11-30 晚完成全拓扑与线程扫描后，须通过一次严苛的 **4 合 1 定版终验**（`tp2-c96-final-20261201-v1`）闭环以下四个遗留项，正式将双卡默认候选升级为 **`TP2 / EP1 / DP1 / K64 / kt-cpuinfer=96 / KT_SKIP_R1_ZERO_ADD=1`**：
  1. `kt-cpuinfer=80 vs 96` 的 4 阶段独立加载 ABBA 交错复验（消除单次波动）；
  2. `B=16` 高并发正面对决硬隔离 `DP2`（`55.79 e2e / 72.56 agg_dec`）；
  3. `kt-cpuinfer=96` 下的 32K 容量回归复验；
  4. 跨 TP（`TP2/K64/c96` vs `TP1/K32/c96`）的 **108 题公开集确定性任务质量门禁**（GSM8K + GPQA-Diamond + LongBench QA），补齐此前始终缺失的任务级准确率证据。
- **同步目标**：结合截至 2026-12-28 的本地仓库与 GitHub 实况，完成全部上游 PR 与本地实验成果的**零误归属总审计**。

### 10.2 修改前的执行路径
- 11-30 里程碑冻结的双卡候选仍为 `TP2 / K64 / kt-cpuinfer=80`（未开 `KT_SKIP_R1_ZERO_ADD=1`、`B=16` 未测、完整任务质量未验、`B=8` 单波次因冷编译 TTFT 达 `~26 s`）。

### 10.3 核心源码文件和函数
- **部署栈**：全栈底座（Prefill v4 TP2 `I=1024` `mxfp4_fused_blk_nz_v3_in1024` + 16B 跨步 STNP `kt_copy_pool_copy_layer_tp` + Decode D1+D2 `kt_kernel_ext` SHA `84b10855...662` + `KT_SKIP_R1_ZERO_ADD=1` + TP2 fail-fast & `resident_digest` 校验）。
- **验收套件**：`reports/2026-12-01-taishan-tp2-c96-finalization/` 全部脚本与 `quality-108-frozen.json`（采自 `/data/ascendbench-datasets/`，冻结逐字节一致 token IDs，`temperature=0`）。

### 10.4 关键代码片段及逐段解释

#### 片段 10A：`KT_SKIP_R1_ZERO_ADD=1` 跳过 Rank 1 无效零同步与加法（`prepare_probe2a_sglang.py:81-94`）
```python
# 在 KTEPWrapperMethod (kt_ep_wrapper.py) 合并 NPU 与 CPU MoE 输出处：
# TP2/EP1 架构下 CPU 专家仅由 Rank 0 唯一持有（self.tp_rank == 0），Rank 1 的 cpu_output 恒为全零；
# 开启 KT_SKIP_R1_ZERO_ADD=1 后，Rank 1 直接跳过 sync() 与 hidden_states + 0 张量加法，省去每层无用核与同步：
if _KT_SKIP_R1_ZERO_ADD and (self.tp_rank != 0 or self.wrapper is None) and pending_join is None:
    self._ascend_pending_hidden_states = None
    self._ascend_pending_graph = False
    return hidden_states
cpu_output = self.sync(original, cpu_already_synced=self._ascend_pending_graph)
return hidden_states + cpu_output
```
- **逐段解释**：在 TP2 下，Rank 0 算完所有 192 个 CPU 专家并在 `hidden_states + cpu_output` 合并后，经随后的 `tensor_model_parallel_all_reduce` 自动汇总给双卡；Rank 1 原先仍会走一次 `sync()` + 加全零张量，跳过后在 43 层上零精度损失（100% Bit-Exact）实测省 `−0.31~−0.49 ms/tok`。

### 10.5 实验硬件、配置和测试负载
- **7 个独立容器阶段全绿（`tp2-c96-final-20261201-v1`，`7/7 PASSED=True`，840 次温控最高 `70°C/60°C`，风扇最低 `9,675 RPM`）**：
  - 阶段 1–4（ABBA）：`c80_a → c96_a → c96_b → c80_b`（`mf=0.84, max_total_tokens=147456, c128=1152, bs=[1,2,4,8]`）。
  - 阶段 5（`B=16` 对决）：`tp2_c96_b16`（`mf=0.84, max_total_tokens=294912 [c128=2304=18页>=16], chunk=16384, max_running=16, bs=[1,2,4,8,16]`）。
  - 阶段 6（32K 回归）：`tp2_c96_32k`（`context=65536, chunk=32768, swa_ratio=0.5, max_total_tokens=73728 [full=73728, swa=36864]`）。
  - 阶段 7（108 题质量对照）：`TP2/K64/c96` vs 单卡参考 `TP1/K32/c96`，冻结 token IDs 跑 GSM8K-48 + GPQA-Diamond-40 + LongBench-QA-20（`multifieldqa_en` 10 + `qasper` 10，1K–6K 触发流式预填）。

### 10.6 原始数据与指标计算口径

#### 表 10-1：4 阶段 `c80 vs c96` ABBA 与冷/热 `[1, 7]` 形状机制（`tp2-c96-final-20261201-v1`）
| 阶段 | `1K→1000` TTFT / TPOT / `s400` | `4K→1000` TTFT / TPOT / `s400` | `B=8` 预热 TTFT (分批) | `B=8` 正式 TTFT (分批) | `B=8` `e2e / agg_dec / srv_dec` | PSI |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| `c80_a` | `5.14s / 42.66ms / 23.14` | `8.79s / 43.00ms / 23.35` | `38.53s ([2,6])` | `17.23s ([1,7])` | `51.52 / 66.69 / 68.05` | `0.23%` |
| **`c96_a`** | `5.65s / 42.42ms / 23.41` | `9.10s / 42.76ms / 23.47` | `26.76s ([1,7])` | `23.47s ([3,5] 新形)` | `48.11 / 66.81 / 68.28` | `0.26%` |
| **`c96_b`** | `5.59s / 42.28ms / 23.34` | `8.64s / 43.00ms / 23.39` | `25.79s ([1,7])` | **`11.55s ([1,7] 热命中!)`** | **`57.84 / 68.95 / 70.13`** | `0.22%` |
| `c80_b` | `5.20s / 42.25ms / 23.37` | `9.02s / 43.20ms / 23.18` | `26.32s ([1,7])` | `29.32s ([2,6] 新形)` | `44.79 / 65.84 / 67.28` | `0.25%` |
| **ABBA 均值** | `c96 s400` **`23.38 vs 23.26`** | `c96 s400` **`23.43 vs 23.27`** | — | 热命中省 **`14.24 s`** 编译! | `c96 agg_dec` **`67.88 vs 66.27`** (`+2.4%`) | — |

#### 表 10-2：`B=16` 反超硬隔离 `DP2` 与 32K 容量回归（两套独立内存池配置）
- **`B=16`（`tp2_c96_b16`, `16×1024→512`, `graphF=0`, 峰值 HBM `63,522 / 63,465 MiB` 余 `~2.0 GiB/卡`）**：
  - `TP2/K64/c96`：**`66.72 e2e / 88.30 agg_dec / 89.36 srv_dec tok/s`**，中位 TTFT **`30.11 s`**（分批 `[2, 14]`，总墙 `122.79 s`，PSI `0.21%`）。
  - vs 硬隔离 `DP2`（`55.79 / 72.56 / 78.43 tok/s`，TTFT `36.03 s`）：全面反超 **`+19.6% e2e / +21.7% agg_dec / +13.9% srv_dec / −16.4% TTFT`**！核心机理：`TP2` 在 `B=16` 达到 `qlen=16 >= group_min_len(10)` 激活了 `forward_many` 批处理专家路径，而 `DP2` 单卡 `qlen=8 < 10` 仍串行跑 `forward_one`。
- **32K 容量回归（`tp2_c96_32k`, `31540→1000`, 单块 43 层流式零回退）**：
  - TTFT **`11.40 s`**、TPOT **`44.72 ms`**、稳态 `s400` **`22.95 tok/s`**（优于 Step 2b `c80` `22.27` 与单卡 `TP1/K28` `22.23`）、总耗时 **`56.41 s`**（vs `c80 57.81 s` / `TP1 60.83 s`）、峰值在途 HBM **`60,847 / 60,783 MiB`**（余量 **`~4.6 GiB/卡`** vs 单卡 `26 MiB`）、4K 跨 TP 固定历史 `4/4` top-1 一致。

#### 表 10-3：108 题公开集跨 TP 质量门禁（`TP2/K64/c96` vs `TP1/K32/c96`，`temperature=0`）
| 评测集 | 抽样规模 | `TP2 / K64 / c96` | `TP1 / K32 / c96` | 差值 (`TP2 - TP1`) | 跨 TP 一致率 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **GSM8K** | `48` 题（分层 `idx=27k`） | **`95.83%`** (`46/48`) | **`97.92%`** (`47/48`) | `-2.09 pp`（仅差 1 题） | **`47/48` (`97.9%`)** 答案一致 |
| **GPQA-Diamond** | `40` 题（分层 `idx=4k`） | **`82.50%`** (`33/40`) | **`77.50%`** (`31/40`) | **`+5.00 pp`**（均高于昇腾官方参考 `73.23%`） | **`33/40` (`82.5%`)** 选项一致 |
| **LongBench QA** | `20` 题（`multifieldqa_en` 10 + `qasper` 10，1K–6K 流式） | **`59.66%` F1** | **`61.59%` F1** | `-1.93 pp` | **`15/20` (`75%`)** `output_ids` 逐位一致 |
| **总墙钟耗时** | `108` 题全跑 | **`683.5 s`** (`11.4 min`) | `1,206.9 s` (`20.1 min`) | **`1.77×` 加速** | — |

---

### 10.7 全部上游 PR 归属总审计（2026-12-28 `gh` 实况核查，严禁误归属！）

#### 表 10-4：已合并 & 开放中的上游 / Fork PR 精确台账（共 13 个 PR + 1 个 RFC + 1 条社区评论）
| 仓库与编号 | 实况状态 (2026-12-28) | 创建 / 合并日期 | 分支 & 精确改动范围 | 实机验证边界与严禁混写声明 |
| :--- | :---: | :--- | :--- | :--- |
| **`kvcache-ai/ktransformers#2257`** | **MERGED** | 11-04 / **11-06 合并** | `docs/dsv4-ascend-community-mxfp4-20261104`（1 个文档文件） | **纯文档与 ModelScope MXFP4 权重链接**（43 GGUF, 147.17 GB 审计），**零代码、零性能声明**。 |
| **`kvcache-ai/ktransformers#2296`** | **MERGED** | 11-29 / **12-14 合并** | `perf/ascend-decode-d1-d2`（9 文件，`adf639d/ea3f6a8/9bbf4c3`） | **已合入上游的核心性能代码**：Decode D1（纯 C++ ACL 回调、Dekker 活跃态免锁快路径 `WorkerPool` + 保留空闲 `mutex/cv` 休眠、0-miss 短路）+ D2（ARM64 NEON 4 行核、软件预取、NUMA 0 子池 16 路并行 NEON 归约）+ CPU 单测。**不含 `a02523f` 路由计数/掩码发布、不含 Strata 与小批量多 Token 微核**。 |
| **`kvcache-ai/ktransformers#2291`** | **OPEN** | 11-28 | `feat/ascendc-mxfp4-direct-nz`（`kt-kernel/tools/ascendc_mxfp4/` 4 文件） | 单卡 `I=2048/4096` Direct-`FRACTAL_NZ` 核与异步 H2D（Prefill v2/v3）。**不含 v4 NUMA-STNP 拷贝池、v5/v6 与 TP2 `I=1024`**。 |
| **`kvcache-ai/ktransformers#2292`** | **OPEN** | 11-28 | `perf/ascendc-mxfp4-early-h2d-chunk8`（叠在 `#2291` 上） | 仅默认 `KT_MXFP4_ASYNC_CHUNK=8` + 提前 Chunk-0 H2D 掩盖。 |
| **`kvcache-ai/ktransformers#2308`** | **OPEN** | 12-07 | `fix/ascend-dsv4-verify-chat-stdin` | 修复 `ascend_dsv4/verify.sh` chat 模式 `stdin` 保留问题（工具脚本修复）。 |
| **`kvcache-ai/ktransformers#2317`** | **OPEN** | 12-09 | `perf/arm-neon-smallbatch-mxfp4`（`moe.hpp` + 报告/验证，`27b0aae`） | ARM64 NEON 共享权重多 Token MXFP4×Q8_0 微核（`gemm2x2/2x3/2x4`、`gemm1xM`）+ `qlen=2..16` 专家分组融合路径（`KT_MOE_SMALL_BATCH_NEON=1`，0-ULP Bit-Exact）。 |
| **`kvcache-ai/ktransformers#2368`** | **OPEN** | 12-22 | `docs/ascend-dsv4-w4a8-note`（配套 RFC `#2363`） | 昇腾实验性 W4A8-SSZ 4-bit 常驻专家教程文档与社区 RFC 讨论（W4A8 代码实现暂留本地隔离部署分支，未合入上游）。 |
| **`sgl-project/sglang#50675`** | **OPEN** | 11-16 | `feat/ascend-kt-cpu-offload-tp2`（4 文件，改编自 `Pan-Boyi@ff46d660`） | 向官方 `sglang:main` 移植 Ascend KT CPU 卸载与 TP2/EP1 试验开关。**仅在官方 `main` 通过 CPU/mock 单测（7 测试 / 108 组合），未在官方 `main` 上做过 910B 实机跑测**。 |
| **`sgl-project/sglang#54303`** | **OPEN** | 12-01 *(12-25 rebase)* | `feat/idle-ingress-coalesce`（7 文件，commit `76148bf80dd`） | 提炼自 Step 2A 的 `--idle-prefill-coalesce-ms` 空闲态 ZMQ 微攒批 + 本地无副作用 `_can_coalesce_idle_ingress` + CPU/gloo TP2 单测（评审截止时间意见已修复复测，并获 `@JohnZhao01` GPU DP+CP+EAGLE `1.24s→0.68s` 独立社区印证）。**未在官方 `main` 上做过 910B 实机跑测**。 |
| **`sgl-project/sglang#54421`** | **OPEN** | 12-01 | `fix/kt-skip-speculative-draft-scope`（2 文件，commit `fdc09d692dc`） | 仅在 `kt_ep_wrapper.py:create_kt_config_from_server_args` 加 `in_speculative_scope` 保护 + 单测。**不含 `deepseek_v4.py` `hf_to_sglang_mapper` 修复；未在官方 `main` 上做过 910B 实机跑测**。 |
| **`sgl-project/sglang#57063`** | **OPEN** | 12-10 *(12-25 rebase)* | `perf/ascend-dsv4-fast-graph-meta`（commits `1a481f3100f` + `4c1233cdfa0`） | 提炼自 12-09 零同步图回放元数据优化（已采纳 `@pachi-33` 审校意见在 `_init_dsv4_graph_buffers` 重置 HWM 缓存并补地址复用回归单测）。**未在官方 `main` 上做过 910B 实机跑测**。 |
| **`Pan-Boyi/sglang#4`** *(Fork)* | **OPEN** | 11-16 | `feat/ascend-kt-experimental-tp2`（2 文件） | Fork 侧早期 `KT_NPU_EXPERIMENTAL_TP2=1` 守卫（基于 11-11 K32 TP2 数据，披露跨 TP 数值差）。 |
| **`Pan-Boyi/sglang#5`** *(Fork)* | **OPEN** | 11-29 | `perf/ascend-decode-native-callback`（3 文件，commit `63f0d6b`） | Fork 侧配套 `ktransformers#2296` 的 `KT_DECODE_FAST_CB=1` 与图生命周期托管。 |
| *RFC / 评论* `ktransformers#2363` & `#2157` | *Issue/Comment* | 12-22 / 11-12 | W4A8-SSZ 社区 RFC 与早期 TP2 经验分享 | 社区交流记录；经 12-24 查重，SGLang W4A8 `_process_scale`（`#46270`）与 PP2 SWA/HCCL（`#30844`/`#44476`/`main`）上游已有对应修复，故不另提重复 PR。 |

#### 严格属于“纯本地实验成果”清单（未进入任何上游 PR，面试绝不可误归属！）
1. Prefill v4 NUMA 绑核拷贝池 + ARM64 `STNP` 提示拷贝（`kt_host_copy.cpp` / `libkthostcopy.so`）、**Prefill v5**（`kt_host_copy_v5.cpp` Skip-K64 + 裸 ACL D2D 直拷 + `KT_PREFILL_RING_DEPTH=4`）与 **Prefill v6**（`prepare_w4a8_prefill_v6.py` W4A8 Split-Path 仅搬 96 冷专家、实省 `2.01 GB/卡` HBM）；
2. TP2 `I=1024` 融合核（`mxfp4_fused_blk_nz_v3_in1024`）、16B 跨步 STNP（`kt_copy_pool_copy_layer_tp`）、TP2 fail-fast 异常加固、跨 rank 43 层 `resident_digest` 校验与 `KT_SKIP_R1_ZERO_ADD=1`；
3. Direction 3 **Strata v1 / v2 / v3** 动态热专家驻留引擎及本地 `a02523f` 原生路由计数 / 流序 CPU 掩码发布；
4. `DeepseekV4ForCausalLM.hf_to_sglang_mapper` 的 `mtp.0.*` 补丁、**`KT_OVERLAP_SHARED_EXPERTS=1`**、**原生 `KT_DYNAMIC_RESIDENT_GUARD=1`**、以及负 ROI 结案的 **`KT_OVERLAP_MOE_AR`**（`kt_shm_bridge.cpp`）；
5. **Ascend C 五连刀自研算子库**：Cut #1（纯 AIV `hc_pre_aiv.cpp`）、Cut #2（RoPE Step Cache + 统一 `MAX_M=12` `fused_qnorm_rope_aiv.cpp`）、Cut #3（20-AIC 静态 Tiling Cube W8A8 `FRACTAL_NZ` GEMV `w8a8_nz_gemv_cube.cpp` 与 `MIX_AIC_1_2` V6）、Cut #4A（20-AIC BF16 Cube `bf16_qkv_cube.cpp`）与 Cut #4B（1-Block AIV 融合路由掩码 `fused_mask_route_aiv.cpp`）；
6. **W4A8-SSZ 4-bit 常驻专家全栈**：`kt_resident_4bit.py`（2-stage 解析 SSZ、NPU 分块量化、82 GiB 磁盘缓存）、`mxfp4_fused_active.cpp`（Scheme 2 淘汰对照）、`moe_methods.diff`（`_process_scale` 修复，上游已有 `#46270`）及 144 条无偏路由频率表 `dsv4_routing_freq.pt`；
7. **昇腾 NPU `PP2` 六项适配与修复**：`prepare_4way_sglang.py`（KT 阶段层边界感知、双 Socket 硬隔离 `KT_PP_NUMA_MAP`、`EP2` `SKIP_RESIDENT` 偏移修复，以及 `dsv4_memory_pool.py` SWA 局部层号与 `scheduler_pp_mixin.py` HCCL 奇偶交错排序——后两处上游 `main` 已有对应修复）；
8. Probe 3B EP2 紧凑路由（`npu_moe_init_routing_v2(active_expert_range)`）、硬隔离双 Socket `DP2`、Step 0 / 2A / 2B / 2C / 3C / P0 补洞 / Prefill 拐点 / 裸金属 PCIe & HBM 带宽 / 算子饼图 / 108 题 & 231 题 & Think High 64K 评测，以及 12-23～25 的 **All-Resident Oracle、CPU/NPU 均衡分流、P0-A、P0-C 与 P1-D 诊断套件**。

### 10.8 已证实结论与尚未证实的推断
- **已证实**：`TP2 / EP1 / DP1 / K64 / kt-cpuinfer=96 / KT_SKIP_R1_ZERO_ADD=1` 是 TaiShan 双卡证据最完整的生产定版候选（在 `B=1, 4, 8, 16` 与 `32K` 上全面胜出，108 题无系统性精度退化）；`B=8` 冷/热 `[1, 7]` 差 14.24 s 源于首次 Eager 形状编译。
- **尚未证实/边界**：① 108 题分层子集不等同于全量榜单评测；② `32K` 与 `B=16` 分属不同 KV 池预算，不支持 `16×32K`；③ 所有 `sgl-project/sglang:main` 上游 PR 尚未在官方 `main` 代码树跑过昇腾 910B 实机整机验证。

### 10.9 实验局限与正确性验证
- `tp2-c96-final-20261201-v1` 7/7 阶段全绿，`c80 vs c96` 四次独立加载 `1K/4K→1000` 100% Bit-Exact（`output_ids` 与 43 层 `resident_digest` 全零差异），4K 跨 TP 固定历史 `4/4` top-1 一致，108 题质量门禁通过，所有容器与双卡清理核验通过。

### 10.10 对应 Git Commit、PR 及本地证据路径
- **Commits**：`e4eceb4`（双卡 `c96` 定版终验）、`5b296ccc`（PR 草案）、`d531cad`（成果边界最终校准）。
- **本地证据路径**：
  - `reports/2026-12-01-taishan-tp2-c96-finalization/{REVIEW.md, README.md, runs/tp2-c96-final-20261201-v1/summary.json}`
  - `reports/2026-11-10-taishan-tp2/{PR_SUBMISSION.md, official-pr-body.md, pr-body.md}`
  - `reports/2026-12-01-taishan-3a-mtp-acceptance/PR_DRAFT_SGLANG_KT_SPEC_GUARD.md`
  - `reports/RESEARCH_OUTCOMES.md`、`reports/OPTIMIZATION_ROADMAP.md`、`reports/RESEARCH_STATUS.md`

---

## 第 11 章：2026-12-07～12-10 P0 收官补洞与 Prefill 拐点扫描

> 本章系统关闭了截至 2026-12-06 遗留的四项关键证据缺口（独立 `STREAM` 屋顶线、2A 不满额/交错到达敏感性、3C 注入后降速归因、3A `B=3` 与 `{"1":[2],"2":[2],"3":[0],"4":[0]}` 单实例验收）以及双卡 Prefill Hybrid CPU vs Streaming 精确拐点。

### 11.1 P0-1：鲲鹏 920 `STREAM` + 纯读 DDR4 可持续带宽锚定（Commit `391bf31`）
- **实测条件**：宿主机 `/tmp/stream_kunpeng`（`STREAM_ARRAY_SIZE=40000000`，单数组 `320 MB × 3 >> 32 MiB L3`），按 `numactl` 对齐 `kt-cpuinfer=96` 的 24 核/NUMA 与满核 32 核。
- **核心结果**（`reports/2026-12-07-taishan-p0-closing/stream-result.txt`）：
  | 配置 | `STREAM Copy` Best/Avg | `STREAM Triad` Best/Avg | **纯读 `Read-Only` Best/Avg** | 占理论峰值 (`93.86 GB/s`) |
  | :--- | :---: | :---: | :---: | :---: |
  | **NUMA 0, 24 核**（对齐 `kt-cpuinfer=96`） | `50.57 / 50.25 GB/s` | **`54.71 / 54.52 GB/s`** | **`66.49 / 65.27 GB/s`** | 纯读 `70.8%` / Triad `58.3%` |
  | **NUMA 2, 24 核**（Socket 1 对称核查） | `51.21 / 51.08 GB/s` | **`55.27 / 55.18 GB/s`** | **`66.73 / 65.91 GB/s`** | 纯读 `71.1%` / Triad `58.9%` |
  | **NUMA 0, 32 核**（单 NUMA 满核） | `60.18 / 59.88 GB/s` | `61.87 / 61.53 GB/s` | `71.80 / 70.75 GB/s` | 纯读 `76.5%` / Triad `65.9%` |
- **三大定案结论**：
  1. **精确锚定 D2 屋顶线**：Decode D2 `gateup = 60.5 GB/s/NUMA`、`down = 57.5 GB/s/NUMA` 分别达到同绑核 24 核实测纯读屋顶线的 **`91.0%`（均值 `92.7%`）** 与 **`86.5%`（均值 `88.1%`）**（占理论峰值的 `64.5% / 61.3%`）。
  2. **解释 `kt-cpuinfer=96 → 112/128` 零收益与自旋悬崖**：核数从 24 增至 32（`+33%`）纯读带宽仅增 **`+8.0%`**，说明 DDR4 控制器在 24 核/NUMA 已逼近饱和。
  3. **排除 Socket 1 通道硬件劣化**：NUMA 2 (`66.73 GB/s`) `>=` NUMA 0 (`66.49 GB/s`)，推翻早期关于 `tp2` 尾延迟源于内存通道故障的猜测。

### 11.2 P0-2 & P0-3：2A ZMQ 敏感性边界与 3C 混合流量降速因果实锤（Commit `992e509`）
- **P0-3（`p0-3c-dyn-ab-20261210`）：同一热态容器三态 A/B/C，严格切分 `pre (tok 20..60)` vs 纯 `B=8` `post_pure_b8 (tok 150..310)`**：
  - `dyn_off`（全程静态 `0..63`）：无注入 `59.67 → 59.54 tok/s`，`+1K/+4K` 注入后 `59.59 / 59.55 tok/s`（`−0.18% ~ −0.36%`，零退化但基线低 25%）；
  - `dyn_always`（原 `KT_DYNAMIC_RESIDENT=1`）：无注入 CTRL 自然路由漂移 `74.26 → 71.22 tok/s`（**`−4.09%`**）；`+1K/+4K` 注入覆写 `resident_digest` 后跌至 **`63.80 / 62.66 tok/s`**（`−14.66% / −16.07%`）；
  - **`dyn_protect`（活跃并发解码期间禁止单条新 prefill 覆写全局常驻槽）**：`+1K/+4K` 注入后完整恢复至 **`71.65 / 71.56 tok/s`**（与无注入 CTRL 持平），彻底消除 **`~11–12%`** 的缓存驱逐负外部性，且因跳过 43 层 gather/broadcast，顺带把 `4K` 注入停顿从 `6,086 ms` 压至 **`5,415 ms`（−671 ms）**。
- **P0-2（`p0-2a-zmq-sens-20261210`）：锁定 `target_bs = 16`（强制等满窗口）与 `2/5 ms` 交错到达**：
  - `B=1` 最坏白等 `20.13 ms`，仅占 ~5.5 s TTFT 的 **`0.37%`**；
  - `B=4`（`5/10/20 ms`）与 `B=8` 同时突发及 `2 ms` 交错到达（跨度 `14 ms < 20 ms`）在 `20 ms` 下均 **100% 合批**，TTFT 降 **`−43.8% ~ −47.7%`**（`11.1–11.6 → 5.8–6.5 s`）、`e2e` 升 **`+15.8% ~ +25.0%`**；
  - **诚实边界与 P0-2/P0-3 耦合发现**：在 `5 ms` 交错到达（跨度 `35 ms > 20 ms`）时仅部分合批（`[5,3]`），无法减半 TTFT；且在所有 2 轮拆批中，尾批越小（`7 → 5 → 3 → 2 → 1`），`agg_dec` 单调跌落 `71.98 → 70.80 → 68.09 → 67.74 → 64.47 tok/s`，原因同源为尾批覆写全局常驻槽，故生产须将 `20–30 ms` 攒批与 `dyn_guard` 联合部署。

### 11.3 P0-4：3A `B=3` 拐点探测与 `{"1":[2],"2":[2],"3":[0],"4":[0]}` 单实例闭环（Commit `992e509`）
- **`B=3` 拐点实测（`3×1024 → 512`）**：`S=0` `42.76 tok/s`（零跨页编译）；`S=1/2` 纯热态 `r1` 达 **`47.90 / 48.06 tok/s`（+12.0% / +12.4%）** 但首轮 `r0` 因异步跨 C128 页触发一次性 CANN Eager 编译降至 `22.1–22.3 tok/s`。
- **单实例全档位闭环（`p0-3a-adaptive-final-20261210`，`bs=[1,2,3,4]`，`graphF=0`，峰值 HBM `57,340 MiB` 余 `~8.0 GiB/卡`）**：
  - `B=1 1K/4K→1000`：**`28.57 / 27.81 tok/s`**（`s400 28.27 / 28.15`，100% Bit-Exact）；
  - `B=2`：**`41.50 tok/s`**（+33.5% vs OFF）；`B=3`：**`43.29 tok/s`**；`B=4`：**`51.68 tok/s`**（保住 98.6% 非投机性能）。

### 11.4 Prefill Hybrid CPU vs Forced Streaming 拐点扫描（Commit `61f80a8`）
- **Run ID**：`prefill-crossover-20261209-120322`（`TP2/K64/kt-cpuinfer=96`，冻结前缀切片 $M \in \{256, 512, 768, 1024, 1536, 4096\}$）。
- **精确线性拟合与拐点**：
  - Hybrid CPU（$R^2 = 0.99997$）：$\text{TTFT}_{\text{cpu}}(M) = 0.7150\text{ s} + 8.9446\text{ ms/tok} \times M$（`M=256/512/768/1024/1536` 热态均值 `2.97 / 5.31 / 7.60 / 9.90 / 14.43 s`）；
  - Forced Streaming（$R^2 = 0.97575$）：$\text{TTFT}_{\text{stream}}(M) = 6.1044\text{ s} + 0.1502\text{ ms/tok} \times M$（热态均值 `6.17 / 6.15 / 6.25 / 6.28 / 6.28 / 6.73 s`）；
  - **实测交点 $M^* = 612.8$ tokens** → 原默认阈值 `512` 偏低（`M=512` CPU 仍快 `0.84 s`），生产上调至 **`KT_PREFILL_STREAM_THRESHOLD=640`**。
- **Streaming Roofline 定界**：43 层 `dev_gmm_sum_ms` 从 `M=256` 的 **`70.0 ms`** 仅增至 `M=4096` 的 **`168.7 ms`**（增量有效算力 `~252.6 TFLOPS/卡`），而 `convert_exec_sum_ms` 均值高达 **`4,801 ms`**；按临界公式估算单 chunk 需高达 **`~18.6 万 tokens`** 才会追平流式准备墙，证实工程可用长度内 Streaming Prefill 始终为搬运/转换受限。
- **对应 Commit 与证据路径**：`391bf31`、`992e509`、`61f80a8`；`reports/2026-12-07-taishan-p0-closing/{REVIEW.md, stream-result.txt}`、`reports/2026-12-09-taishan-prefill-crossover-sweep/REVIEW.md`。

---

## 第 12 章：2026-12-09 算子级饼图驱动的三连发优化（Decode 突破 `33.7–33.9 tok/s`）

> 通过两套硬件算子级 Profiler 饼图（非投机 `NPUGraph` 与 `mtp2_opt` 完整投机周期）彻底打开了 Probe 2C 的 `27.6 ms` 黑盒，并按瓶颈权重连续落地三项 100% Bit-Exact、0 额外 HBM 的源码级优化，把 `B=1` Decode 从 `24.45`（非投机）/ `28.76`（MTP2）一路推至 **`33.66 tok/s`（`4K s400 33.94`, TPOT 破 30 ms 至 `29.71 ms`）**，并将 MTP2 正收益边界从 `B=2` 拓宽到 **`B=4`**。

### 12.1 算子级双饼图拆解（Commit `5d40088`）
1. **非投机 `NPUGraph` 100% 墙钟拆解（`decode-graph-pie-20261209-151853`）**：
   - 彻底打开 Probe 2C 的 `27.6 ms` 非 CPU 残差（Profiled `b1_1k = 41.39 ms`，对应洁净 `36.48 ms`，时间线闭合度 `99.2%–100.1%`）：
     - **Attention 全链路 `14.49 ms` (35.0%)**（投影/BMM `6.67` + C128 压缩/稀疏 `4.19`［1K→4K 仅涨 `+0.14 ms`］+ RoPE/KV 碎核 `3.63 ms / 1,132 核`）；
     - **MoE 双流并行区间 `11.03 ms` (26.6%)**（其中 NPU `K=64` `5.00 ms` 100% 隐藏，**主流行干等 CPU `5.77 ms`，`33/43` 层等待 `>50 μs`**；`B=8` 时暴涨至 `84.19 ms / 71.1%`，`43/43` 层全等 `74.78 ms`）；
     - **TP2 HCCL AllReduce (87 次) `6.55 ms` (15.8%)**（纯执行 `4.37 ms` + 跨流同步 gap `2.18 ms`）；
     - **`mHC` `3.13 ms` (7.6%)**；**`Shared Experts`（串行在 Router 前）`2.67 ms` (6.4%)**；其余 Router / LM Head / 发射间隙 `~3.2 ms`。
   - **直接定位免费大头 #1**：`Shared Experts`（`62.8 μs/层`）与 Router 输入相同，却串行在触发 `side_stream` CPU MoE 之前，导致主流行随后空等 `179.5 μs`。
2. **`mtp2_opt` 完整投机周期饼图（`mtp2-cycle-pie-20261209-203939`）**：
   - `B=1 / B=2` 整周期 `73.81 / 102.05 ms` 中，**`verify`（`qlen=3 / 6`）独占 `57.44 ms (77.8%)` / `86.43 ms (84.7%)`**；`draft` (`6.65 / 6.81 ms`)、`draft_extend` (`6.11 / 5.98 ms`)、`inter_cycle_gap` (`3.56 / 2.77 ms`) 合计仅占 15%–22%。
   - **`verify` 内部压倒性第一瓶颈**：主流纯等 CPU MoE 占 **`21.2–23.9 ms`（~37.5%，`B=1 qlen=3`）** 与 **`41.9–46.6 ms`（~51.2%，`B=2 qlen=6`）**——因为 `qlen < group_min_len(10)` 退化为串行跑 `qlen` 次 `forward_one`，MXFP4 权重被重复读入解包 `qlen` 次！
   - **第二瓶颈**：`draft + draft_extend + verify prep` 窗口中 NPU 实际有核执行并集仅 `4.68 ms`，其余 `~10–12 ms` 全是 1,422 个 Python/Ascend Eager 碎算子与 2 次 `aclnnNonzeroV2` 隐式整卡同步空洞。

### 12.2 三连发源码优化与逐项零插桩实机验收（全部 100% Bit-Exact、0 额外 HBM）

| 序号与优化 | Commit / PR | 核心机制与关键代码 | 零插桩单变量实机增益（vs 对应基线） |
| :--- | :--- | :--- | :--- |
| **1. `Shared Experts` 并行重叠**<br>`KT_OVERLAP_SHARED_EXPERTS=1` | `fa9f6a9`<br>*(本地补丁)* | 仅 ~25 行 Python：在 `deepseek_v2.py` 延后 `_forward_shared_experts`（`0 < bs <= 64`），在 `kt_ep_wrapper.py:_ascend_pre_dispatch` 发起 `side_stream` CPU MoE 之后、NPU 专家路由前于主流行直接执行（零额外 Stream / Event / Clone / AI Core 争抢） | 非投机 `B=1 1K/4K`: `24.45→26.00` / `24.30→25.88 tok/s` (**`−2.44 / −2.52 ms`**)，`B=8`: `68.99→73.14 tok/s`；<br>叠加 `mtp2`: `B=1 1K/4K`: `28.76→29.69` (`s400 29.77`) / `28.20→29.03` (`s400 29.58`，`−1.093 ms` 与 `2.441/2.2371=1.091` 理论误差 `0.002 ms`)，`B=2 r1`: `41.07→42.38 tok/s` |
| **2. ARM64 NEON 共享权重小批量 MXFP4 微核**<br>`KT_MOE_SMALL_BATCH_NEON=1` | `27b0aae`<br>**PR `ktransformers#2317`** | 在 `kt-kernel/operators/llamafile/moe.hpp` 实现 `kt_mxfp4_q8_0_gemm2x2/2x3/2x4_neon`（`m_tok=2..4`）与 `gemm1xM_neon<M>`（`m_tok=5..8`）单次加载解包权重、零寄存器溢出、严格保留双块 `(s_0+s_1)` 0-ULP 序；新增 `forward_small_batch_mxfp4_neon`（`qlen=2..16` 专家分组去重 + 并行输入量化 + 原子并行 `down` 量化 + 路由序栈规约） | 8L DDR4-Cold 门禁 40/40 0-ULP PASS，高复用 `r4_mtp` 提速 **`1.25×–2.29×`**（`qlen=12: 126.2→55.2 ms`）；<br>端到端叠加 `mtp2+Shared`：`B=1 1K/4K` **`29.59→31.50` / `28.83→31.10 tok/s`**（`−2.05 / −2.54 ms`）；`B=2 r1` **`41.69→47.89 tok/s` (+14.9%)**；**`B=4 r1` `45.06→64.62 tok/s` (+43.4%, TPOT `86.6→54.8 ms` −36.8%，彻底改写 `B=4` 投机拐点！)** |
| **3. Ascend DSV4 图回放元数据零同步**<br>`KT_DSV4_FAST_GRAPH_META=1` | `a0456a3`<br>**PR `sglang#57063`** | 消除 6 类死算子/同步：① `draft` 跳过 `c4/c128` 消除 2 次 `aclnnNonzeroV2` 整卡同步；② `block_tables_swa` 与 4 张压缩页表前置步长切片消除 128× 过度索引；③ 跳过死 `swa_mask`（24 核）与死 `block_tables`（18 核）；④ `mtp.0` 跳过压缩元数据路径；⑤ 去重 `translate_loc` + 按行 HWM 尾列消除无效 `fill_`；⑥ 消除 `clone()` 与 97.7% 空零化 | 叠加 `mtp2 + Shared + NEON SB` 之上再获净增益：<br>**`B=1 1K` `31.17→33.66 tok/s` (`s400 33.72`, TPOT `32.09→29.71 ms`, −5.31 ms/cycle 首次破 30 ms)**；<br>**`B=1 4K` `31.02→33.17 tok/s` (`s400 33.94`, TPOT `30.15 ms`)**；<br>**`B=2 r1` `47.65→50.88 tok/s` (+6.8%，破 50 tok/s)** |

#### 表 12-1：NEON 小批量微核 8 层真实 GGUF（27.36 GB DDR4-Cold）40/40 0-ULP 门禁实测（ms/43L 等效，`neon-sb-gate-20261209-213654`）
| 路由分布 Regime | `qlen=2` | `qlen=3` (`B=1 mtp2`) | `qlen=4` (`mtp3/B=4`) | `qlen=6` (`B=2 mtp2`) | `qlen=8` (`B=8`) | `qlen=12` (`B=4 mtp2`) | `qlen=16` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`r0_zero_miss`** | `2.66→0.95` (**2.81×**) | `2.51→0.97` (**2.59×**) | `2.81→0.72` (**3.92×**) | `2.55→0.73` (**3.49×**) | `2.82→0.76` (**3.72×**) | `3.49→0.82` (**4.23×**) | `3.77→0.87` (**4.33×**) |
| **`r1_disjoint`** | `19.01→18.41` (1.03×) | `27.48→26.09` (1.05×) | `35.75→33.51` (1.07×) | `52.50→48.04` (1.09×) | `70.30→62.73` (1.12×) | `98.60→91.61` (1.08×) | `128.4→120.6` (1.07×) |
| **`r2_zipf`** | `17.25→16.38` (1.05×) | `25.28→23.23` (1.09×) | `33.84→29.80` (1.14×) | `50.22→43.04` (1.17×) | `66.94→54.77` (1.22×) | `91.19→76.34` (1.19×) | `118.9→96.25` (1.24×) |
| **`r3_shared`** | `19.89→17.26` (1.15×) | `28.89→23.44` (1.23×) | `37.82→29.06` (1.30×) | `54.77→41.39` (1.32×) | `71.79→52.70` (1.36×) | `94.75→71.99` (1.32×) | `126.9→91.34` (1.39×) |
| **`r4_mtp` (高复用)** | `19.67→15.70` (**1.25×**) | `27.71→20.27` (**1.37×**) | `35.34→25.07` (**1.41×**) | `51.00→32.81` (**1.55×**) | `64.95→39.99` (**1.62×**) | **`126.2→55.22` (2.29×)** | `155.4→70.48` (**2.20×**) |

- **累计演进与边界**：在 12-09 系列中，`B=1 1K/4K` 稳态较非投机 D1+D2 基线（`24.17 / 24.22 tok/s`）累计提升 **`+39.5% / +40.1%`**，全程 100% Bit-Exact（`cbfb88d01d68` / `7d9672317a67`）、0 额外显存；同时验证 `mtp3_opt` 在 `B=1` 仍回落至 `28.54 / 26.46 tok/s`，再次坐实单层 `mtp.0` 的严格最优点为 **`S=2`**。
- **证据路径**：`reports/2026-12-09-taishan-{decode-graph-pie, mtp2-cycle-pie, shared-overlap, mtp2-shared-overlap, neon-smallbatch-mxfp4, dsv4-fast-graph-meta}/REVIEW.md`。

---

## 第 13 章：2026-12-10～12-11 全栈合体终版、MoE AllReduce 重叠负 ROI 结案、Prefill v5 与 `K=32` 64K 长上下文验收

> 对应提交 `a91fd96`（12-10 Priority 1–3，984 次遥测最高 `69°C/64°C`，`graphF=0`）与 `tp2-k32-longctx-20261211-192524`（12-11 64K 长上下文，211 次遥测最高 `79°C/73°C`，`graphF=0`）。

### 13.1 Priority 1：单一容器全栈合体终版（`unified-v1-20261210`）
- **合体配置**：`TP2 / K64 / kt-cpuinfer=96 / KT_SKIP_R1_ZERO_ADD=1 / mf=0.84 / max_total_tokens=147456 / max_running_requests=9 / bs=[1,2,3,4,8,9]` + `KT_OVERLAP_SHARED_EXPERTS=1` + `KT_MOE_SMALL_BATCH_NEON=1` + `KT_DSV4_FAST_GRAPH_META=1` + **原生 `KT_DYNAMIC_RESIDENT_GUARD=1`**（`running_req==0 or new_seq>=running_req` 才允许覆写常驻槽）+ **`30 ms` ZMQ 空闲攒批** + **`KT_PREFILL_STREAM_THRESHOLD=640`** + 自适应 MTP **`{"1":[2],"2":[2],"3":[2],"4":[2],"8":[0],"9":[0]}`**；峰值 HBM `61,578 / 61,480 MiB`（余量 `~4.0 GiB/卡`）。
- **单容器全档位成绩**：
  - `M=512` 阈值门禁：走 CPU 零流式预填（`stream_passes=0`），TTFT **`2.820 s`**（较旧 Streaming `6.15 s` 快 `2.18×`）；
  - `B=1 1K / 4K → 1000`：**`32.87 / 32.69 tok/s`**（`4K s400 33.46`, TPOT `30.43 / 30.60 ms`，100% Bit-Exact）；
  - `B=2 / B=3 / B=4`（全开 `S=2`）：**`50.94 / 63.76 / 71.45 tok/s`**（`e2e 39.74 / 51.21 / 59.32`，`B=4` TPOT `52.69 ms`；在随后 `moe-ar` 基线臂 `ar_base r1` 复测达 **`73.20 / e2e 60.43 tok/s`**）；
  - `B=8`（自动切 `S=0`，`qlen=8` 命中 NEON Small-Batch）：**`77.08 tok/s` / `e2e 64.85 tok/s`**（`ar_base r1` 复测达 **`79.09 / e2e 66.22 tok/s`**）；
  - `B=8 + 4K` 混部原生守卫实锤：`allow=False` 零覆写常驻槽（单 digest），热态纯 `B=8` 稳住 `75.54 tok/s`。

### 13.2 Priority 2：Decode MoE `HCCL AllReduce` 与 CPU MoE 重叠（诚实负 ROI 结案）
- **Run ID**：`moe-ar-overlap-20261210`（`kt_shm_bridge.cpp` + `prepare_moe_ar_overlap.py`）。
- **机制**：将 43 层 MoE 的 `HCCL AllReduce(NPU_MoE + Shared)` 提前到 `wait_event(side_stream)` 之前与 CPU MoE 并行执行；Rank 0 `side_stream` 通过纯 C++ `aclrtLaunchCallback` 把 `24–64 KB` CPU MoE 输出写入无锁 `/dev/shm`，Rank 1 `side_stream` 回调自旋读取后本地 PCIe H2D 并在 AllReduce 后本地相加（双 rank `43/43` 层激活、短功能 `2/2` 通过、`graphF=0`）。
- **单变量 A/B 实测与负 ROI 根因**：`B=1 1K` `32.71→31.79` (`−2.80%`，BF16 结合序改变致 tok 36 分叉 `acc` 略降)、`B=1 4K` `32.74→32.77` (`+0.07%`)、`B=2` `51.87→51.97` (`+0.19%`)、`B=4` `67.56→66.96` (`−0.88%`)、`B=8` **`78.53→76.44` (`−2.66%`)**。虽成功隐藏了 `~3.0–3.2 ms` 的 43 次 AllReduce，但新增的 43 次 Rank 0 第二段回调 + 43 次 Rank 1 `side_stream` 回调 + Rank 1 跨 Socket `/dev/shm` 自旋争抢缓存一致性 + Rank 1 H2D 合计消耗 `~3.0–3.5 ms` 彻底抵消收益且破坏 Bit-Exact → **生产明确保持 `KT_OVERLAP_MOE_AR=0`**。

### 13.3 Priority 3：Prefill v5（Skip-K64 + 裸 ACL D2D 直拷 + 4-Chunk 预排 H2D）
- **Run ID**：`prefill-v5-20261210`（`kt_host_copy_v5.cpp` + `prepare_prefill_v5.py`）。
- **三项核心优化**：
  1. **`KT_PREFILL_SKIP_RESIDENT=1`**：每层已有 `K=64`（25%）转换好的 W8A8 `FRACTAL_NZ` 专家常驻 HBM，新增 `kt_copy_pool_copy_layer_tp_indexed` 仅搬运、PCIe 传输并反量化**缺失的 192 个专家**（直接砍掉 25% Host 拷贝、PCIe 字节与 AscendC 计算）；
  2. **裸 `acl.rt.memcpy_async(..., ACL_MEMCPY_DEVICE_TO_DEVICE)` 直拷常驻专家**：初版 v1 用 PyTorch `w13[192:256].copy_(layer.w13_weight.data)` 在 `FRACTAL_NZ` 切片上触发 **`+700 ms`** 额外开销（`host_enqueue_sum_ms: 333 → 1,026 ms`）；v2 替换为裸 ACL D2D 以 `~1,200 GB/s` 在 HBM 内直拷字节，把 `host_enqueue_sum_ms` 完整压回基线（`329.7 vs 332.7 ms`），零额外 HBM，配 256 项 `topk_ids` LUT 无缝对接 GMM；
  3. **`KT_PREFILL_RING_DEPTH=4`**：在 `convert_pre_sync` 同步 `compute_stream` 前提前预排 4 个 H2D chunk（64 专家），打满 `Attention/GMM` 等待窗内的 PCIe 链路。
- **单变量 A/B 实测成绩（`pf5_base` [Prefill v4] → `pf5_opt v2`）**：
  - `1K` TTFT：**`5.814 → 4.392 s`**（`r1` **`4.152 s`**，**−24.45%，1.32×**）；
  - `4K` TTFT：**`5.901 → 4.599 s`**（**−22.07%，1.28×**）；
  - `7K` TTFT：**`6.493 → 5.180 s`**（**−20.22%，1.25×**）；
  - `B=4` TTFT：**`5.916 → 4.583 s`**（**−22.53%，1.29×**）；
  - `B=8` TTFT：**`6.639 → 5.075 s`**（**−23.56%，1.31×**），`B=8 e2e` 刷新至 **`66.26 tok/s`（`r1 66.50`）**；
  - 43 层 `convert_exec_sum_ms` 从 `3,667–3,750 ms` 压至 **`2,604–2,868 ms`**，`wall_l0_to_l42_ms` 压至 **`3,993 / 4,424 / 5,003 ms`**。
- **数值一致性边界**：因初始常驻专家保留更高精度的原始 W8A8 权重（未降采样为 MXFP4）且 `[0..191 miss, 192..255 resident]` 槽序微调 `npu_moe_finalize_routing` 的 BF16 累加次序（1 ULP 级），不宣称跨模式逐位 Bit-Exact（前 9–28 token 一致且分叉落在既有近距 top-3 候选）。

### 13.4 2026-12-11 双卡 W8A8 长上下文档实机闭环（`TP2 / K=32 + MTP2` 通吃 `1K–64K`）
- **动机与显存账本**：`K=64 + MTP2` 空载余量仅 `~4 GiB/卡`（限 `≤24K` 上下文）；仅将 `--kt-num-gpu-experts` 从 `64` 下调至 **`32`**（模型权重 `25.10 GiB` + `mtp.0` `4.16 GiB` = `29.26 GiB/卡`，**净省 `15.98 GiB/卡`**），保留全部 Dec 9–10 优化栈 + Prefill v5（`mf=0.72, ctx=131072, chunk=65536, swa_ratio=0.5, max_total_tokens=147456`），空载 HBM 降至 **`38.5 GiB`（留出 `25.5 GiB/卡` 运行空间）**。
- **Run ID & 证据**：`tp2-k32-longctx-20261211-192524`（`reports/2026-12-11-taishan-tp2-k32-longctx/REVIEW.md`），211 次遥测最高 `79°C/73°C`，风扇最低 `7,650 RPM`，全程 `graphF=0`。

#### 表 13-1：`TP2 / K=32 + MTP2` 长上下文阶梯（`16K–64K`, `Out=512`）与 `K=64` 短/并发对照
| 档位 / 负载 | 实际输入 Token | 热态 TTFT (`s`) *(冷态)* | 全程 Decode / `s400` (`tok/s`) | TPOT (`ms`) | `accept_len` | 峰值 HBM (`GiB`) / 余量 | 口令召回 & 对比 |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`B=1 1K→1000`** | `1,024` | `4.74` | `31.76 / 32.01` | `31.49` | — | `43.7` / `20.3 GiB` | 仅比 `K=64` (`32.87`) 慢 `−3.4%` |
| **`B=1 4K→1000`** | `4,096` | `5.33` | `30.24 / 31.55` | `33.07` | — | `43.7` / `20.3 GiB` | `s400` 仅比 `K=64` (`33.46`) 慢 `−5.7%` |
| **`B=4 / B=8 (1K)`** | `4K / 8K` | `5.13 / 5.76` | **`63.06 / 67.01`** (`e2e 54.54/58.39`) | `59.4 / —` | `S=2 / S=0` | `43.7–43.9` | 较 `K=64` 仅慢 `−11.7% / −13.1%` |
| **`B=4 × 8K`** | `32,768` | **`10.46`** *(单轮合批)* | **稳态 `srv_dec 63.20`** *(见注)* | — | `S=2` | `52.5` / `11.5 GiB` | 口令 **`TS8K-101..104` 4/4 ✅** |
| **`16K → 512`** | `15,568` | **`7.58`** *(25.90)* | **`32.39`** (`s400 34.82`) | `30.87` | `2.560` | `52.5` / **`11.5 GiB`** | 冻结文 |
| **`32K → 512`** | `31,540` | **`11.84`** *(15.33)* | **`30.85`** (`s400 32.21`) | `32.41` | `2.498` | `52.5` / **`11.5 GiB`** | 比无 MTP `K=64` (`22.95`) 快 **`+34%`** 且余量 `2.5×` |
| **`48K → 512`** | `48,000` | **`16.02`** *(16.05)* | **`30.24`** (`s400 31.09`) | `33.06` | `2.246` | `58.4` / **`5.6 GiB`** | 口令 **`ALPHA-48291` ✅** |
| **`64K → 512`** | `63,500` | **`21.45`** *(21.51)* | **`31.70`** (`s400 29.94`) | `31.55` | `2.338` | `62.6` / **`1.4 GiB`** | 口令 **`OMEGA-64937` ✅**（SWA 解码期仅占 `256` 槽 ≈ 0%） |

- *注：`B=4 × 8K` 客户端表观 `agg_dec` 为 `23.40 tok/s`，源于首 2 条请求完成后 `B=4→2` 在 `~17K` 触发一次性 CANN 编译停顿；日志核实全 `B=4` 稳态区服务端解码中位数为 `63.20 tok/s`。*
- **证据路径**：`reports/2026-12-10-taishan-{unified-stack-v1, moe-ar-overlap, prefill-v5}/REVIEW.md`、`reports/2026-12-11-taishan-tp2-k32-longctx/REVIEW.md`。

---

## 第 14 章：2026-12-14～12-17 裸金属屋顶线标定与单卡/双卡 Ascend C 三连刀

### 14.1 裸金属 PCIe Gen4 ×16 / HBM D2D / AI Core 屋顶线与复核实验（12-14 ~ 12-15）
- **PCIe 与 HBM 实测屋顶线**（`reports/2026-12-14-taishan-pcie-bandwidth/REVIEW.md`，`pcie-bench-20261214-092021` & `npu-hbm-bench-20261214-093819`）：
  - **PCIe Gen4 ×16**（`lspci` 核实 `16 GT/s ×16`, `MPS=256B / MRRS=512B`）：单卡裸 `acl.rt.memcpy_async`（`3,423 MB` 整层 MXFP4）锁页 H2D 中位 **`25.67 GB/s`**（峰 `26.03 GB/s`，单层物理下限 **`133.35 ms`**，证实单卡 Prefill v4 `139.53 ms` 达实测屋顶线 **`95.6%`**）；D2H **`28.13 GB/s`**（`+9.6%`，因 D2H 为 Posted Write、H2D 为受 `MRRS=512B` 约束的 Non-Posted Read）；双流双向并发 **`48.34–50.10 GB/s`**；双卡并发聚合 H2D **`50.60 GB/s`**（峰 `51.15 GB/s`，`99.4%` 线性扩展，TP2 半层 `68.17 ms/层`）、D2H **`54.88 GB/s`**；锁页跨 Socket 损失 `<1%–3%`，非锁页跨 NUMA 暴跌 `50%–70%`。
  - **NPU HBM & L2 Cache 屋顶线（双卡对称误差 `<0.6%`）**：裸 ACL SDMA D2D **`652.4–657.9 GB/s`**（等效读写 `~1.31 TB/s`）；AI Core 计算侧 L2-Cold 实测持续读屋顶线——AIV 纯读 (`1 GiB`) **`1,440–1,442 GB/s`**、AIV STREAM Copy/Triad **`1,231–1,235` / `1,141–1,147 GB/s`**、AIC Cube W8A8 (`512 MiB`) **`1,436–1,445 GB/s`（峰 `1,459 GB/s`）**、BF16 `TP2 LM Head (505 MiB)` **`1,387–1,393 GB/s`（`380 μs`）**；`64 MiB` L2-Hot 达 **`2,154 GB/s`**（有效片上 L2 约 `128–192 MiB`）。
- **12-15 双专项复核**：
  - `2026-12-15-taishan-prefill-overlap`：在独立预热、关分层计时口径下采集双 rank Level1 设备时间线，复核 Prefill v5 在 `1K / 4K` 缩短 `6.52% / 9.55%`（`5.86→5.48 s`、`6.02→5.45 s`），确认 H2D 字节从 `73.59 → 55.19 GB/rank`、转换核忙时降 `~823 ms`，并如实披露跨日幅度差异与第 4 token 分叉边界；
  - `2026-12-15-taishan-tutorial-numa`：官方教程负载 `801 / 3944 → 1000` 单池 32 核（绑 `0–31`）vs 4 池 96 核（`0–127`）实测 **`2.42 vs 18.94 tok/s`** 与 **`2.33 vs 18.01 tok/s`**，实锤单池占满全部绑定核时的调度争用退化。

### 14.2 单卡 TP1 算子饼图与 Ascend C 三连刀（Commits `faf246fc`, `7ea50e9f`, `d528c382`, `de8af23d`）
- **12-16 纯净单卡 TP1 Decode 饼图**（`reports/2026-12-16-taishan-tp1-decode-pie/REVIEW.md`，99.7% 闭合，`clean_dev_ms = 34.97 ms`）：
  - 剥离 HCCL 与 MTP 后，Attention 占 **`16.56 ms (45.6%)`**、MoE 并行段 `13.53 ms (37.2%)`、`mHC` `3.25 ms (8.9%)`；精准捕获三大可手写算子目标：① `HcPre`（86 次 `MIX_AIC`，`2.68 ms`，`cm2=0.08` 90% 耗在跨核同步）；② RoPE 重复查表 `338` 次 `GatherV3` + `235` 次 `Cast` + `blk=1/40` 的 `InplacePartialRotaryMul`；③ `QuantBatchMatmulV3` 在 `wo`/`q_idx_8k` 仅派 **`16/20`** AIC 核且 `aic_scalar=0.64–0.87`。
- **核心源码文件与三连刀机制**：
  1. **Cut #1（纯 AIV `hc_pre_aiv.cpp`）**：`--cce-aicore-arch=dav-c220-vec` 真 `AI_VECTOR_CORE`（消除 `MIX_AIV` 开销）、32 AIV 块（UB 仅 `~108 KB < 192 KB`）+ 2 轮 Newton-Raphson 修正 12-bit 硬件 `Rsqrt`（误差压至 `5.96e-8`）+ 跨核并行标量 `4×4` Sinkhorn（`~2 μs`，淘汰慢 `8×` 的 400 次向量 `Div`），独立门禁 `3.10×`（`31.0 → 10.05 μs`），实网 `2.62 → 1.84 ms`。
  2. **Cut #2（`prepare_rope_sglang.py` + `fused_qnorm_rope_aiv.cpp`）**：Cut #2A 每前向只查 1 次 RoPE 表（400/400 token **0-ULP 精确**、`-581` 核）；Cut #2B 融合 `Q-RmsNorm + Partial RoPE` 支持 TP1 `H=64` 与 TP2 `H=32`，独立 `3.42×`（实网 `0.95 → 0.37 ms`）。
  3. **Cut #3（`w8a8_nz_gemv_cube.cpp` + `w8a8_nz_gemv_cube_mix.cpp`）**：先用 `probe_nz_layout.py` 实锤 INT8 `FRACTAL_NZ` 物理布局精确为 `[N/32, K, 32]`；再证 40-AIV INT8 GEMV（`w8a8_nz_gemv_aiv.cpp`）虽可触及 `1,375.9 GB/s` 裸读天花板但受 `Cast(int8→fp16)` 撞 `PIPE_V` 墙止步 `896 GB/s`；最终手写 **Pure 20-AIC Static-Tiling Cube `Mmad`** 彻底打穿天花板，并对比 `MIX_AIC_1_2` FFTS+ V6 揭示硬件派发地板。

#### 片段 14A：Cut #3 Pure 20-AIC Cube `Mmad` 静态 Tiling 核心路径（`reports/2026-12-17-taishan-tp1-w8a8-gemv/w8a8_nz_gemv_cube.cpp:176-254`）
```cpp
// 20/20 AIC 满核切分 N1 = N/32，L1 双缓冲 B1 (2 × 128 KB) 连续突发读 FRACTAL_NZ [N/32, K, 32]
// K == 1024 快路径（wq_b, q_idx_8k）：将整条激活 A (512+512) 一次性常驻 L0A (qA2)，全 52 条 strip 零重载 A！
for (uint32_t s = 0; s < cnt; ++s) {
    const uint32_t stripOff = s * 1024u * (uint32_t)N0;
    LocalTensor<int32_t> cLoc = qC1.AllocTensor<int32_t>();

    // Half 0 (k=0..511): 单条 LoadDataWithTranspose(repeatTimes=16) 完成 B1->L0B 硬件转置，单条 Mmad(k=512)
    LocalTensor<int8_t> b2_0 = qB2.AllocTensor<int8_t>();
    LoadData2dTransposeParams ldB0{0, 16, 1, 1, 0};
    LoadDataWithTranspose(b2_0, b1[stripOff], ldB0);
    qB2.EnQue(b2_0);
    // 预取 Half 1 (k=512..1023) 至另一槽 B2，与 Half 0 Mmad 重叠
    LocalTensor<int8_t> b2_1 = qB2.AllocTensor<int8_t>();
    LoadDataWithTranspose(b2_1, b1[stripOff + 512u * (uint32_t)N0], ldB0);
    qB2.EnQue(b2_1);

    b2_0 = qB2.DeQue<int8_t>();
    MmadParams mm0{M_PAD, N0, K_L0, /*cmatrixInitVal=*/true};
    Mmad(cLoc, a2_0, b2_0, mm0);
    PipeBarrier<PIPE_M>();               // 消除 L0C RAW 冲突
    qB2.FreeTensor(b2_0);

    b2_1 = qB2.DeQue<int8_t>();
    MmadParams mm1{M_PAD, N0, K_L0, /*cmatrixInitVal=*/false};
    Mmad(cLoc, a2_1, b2_1, mm1);
    PipeBarrier<PIPE_M>();
    qB2.FreeTensor(b2_1);

    qC1.EnQue(cLoc); cLoc = qC1.DeQue<int32_t>();
    FixpipeParamsV220 fxP{N0, (uint16_t)M, M_PAD, N, QuantMode_t::NoQuant};
    Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(gC[(s0 + s) * N0], cLoc, fxP);
    qC1.FreeTensor(cLoc);
}
```
- **逐段解释**：
  1. `K_L0 = 512`（16 个 `k0=32` 分形块）把 `LoadDataWithTranspose` 发射数削减 **16×**、`Mmad` 发射数削减 **4×**，配合 `128 KB` Ping/Pong `B1` 突发读，直接把 CANN 的 `16/20` 核不足与 `aic_scalar` 标量瓶颈彻底消除；
  2. `MIX_AIC_1_2` 单发射版（`w8a8_nz_gemv_cube_mix.cpp` V6，经 `rtGetC2cCtrlAddr` + `CrossCoreSetFlag<0x0>/<0x2>` FFTS+ 同步）虽 100% Bit-Exact 且砍掉 `193` 次核发射，但实测暴露 `dav-c220` **`MIX_AIC_1_2` FFTS+ 派发自带 `~8 μs` 硬件固定地板**，因此 3 阶段纯核 `3ST V2` 反比单发射 `MIX V6` 快 `~3.1 μs/call`。

#### 表 14-1：Cut #3 独立 NPU 2 门禁（`bs=1` HBM-Cold `NPUGraph`）与实网 43 层全栈叠加收益
| 形状 (`M×K→N`) | 权重体量 | CANN `DynQuant+QBMM` | Pure `20-AIC` `Mmad` (`AIC_ONLY`) | `3-Stage` (`3ST V2`) | Single-Launch `MIX V6` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`wq_b`** (`1×1024→32768`) | `33.55 MB` | `35.75 μs` (`939 GB/s`) | **`25.16 μs` (`1,333.7 GB/s`, 96.2%!)** | **`30.70 μs` (1.16×)** | `33.78 μs` (1.08×) |
| **`wo`** (`1×8192→4096`) | `33.55 MB` | `36.96 μs` (`908 GB/s`) | **`27.04 μs` (`1,241.1 GB/s`)** | **`35.41 μs` (1.04×)** | `36.95 μs` (1.02×) |
| **`q_idx_8k`** (`1×1024→8192`) | `8.39 MB` | `17.60 μs` (`477 GB/s`) | **`7.39 μs` (`1,135.2 GB/s`)** | **`12.36 μs` (1.42×)** | `15.41 μs` (1.20×) |
| **`qkv_a`** (`1×4096→1536`) | `6.29 MB` | `17.75 μs` (`355 GB/s`) | **`6.66 μs` (`944.4 GB/s`)** | **`12.78 μs` (1.39×)** | `16.13 μs` (1.13×) |
| **`dense_up`** (`1×4096→4096`) | `16.78 MB` | `24.77 μs` (`677 GB/s`) | **`15.14 μs` (`1,107.8 GB/s`)** | **`21.83 μs` (1.13×)** | `23.51 μs` (1.07×) |

- **端到端叠加收益与 I-Cache 诊断**：
  - 单卡 TP1（`tp1-full-stack-ab-20261217-v1`，193/193 处 W8A8 全替换，PMU 实证 `aic_mte2: 0.58–0.67 → 0.838`, `aic_mac: 0.11 → 0.217 [2.0×]`）：`1K / 4K → 400` TPOT 从 `38.23 / 39.31 ms` 降至 **`36.10 / 37.11 ms`**（**`26.16→27.70` / `25.44→26.95 tok/s`，`+5.89% / +5.94%`**，核数 `3,381 → 2,520 [MIX] / 2,903 [3ST]`，且 `MIX ≡ 3ST` 100% Bit-Exact）；
  - 双卡 `TP2/K=32 + MTP2`（`1K/4K→1000`，`de8af23d`）：按 `accept_len` 归一化单步真实耗时稳定降低 **`−1.48 ~ −2.32 ms/step`（`−2.0% ~ −3.1%`）**；
  - **I-Cache 关键诊断**：PMU 实锤独立 `.so` 在 43 层交错混跑中遭遇 **`6.4%–9.9%` AIV I-cache miss**（加耗 `~3–10 μs/call`），解释了独立门禁与实网差异，也直接指引了 12-22 无需量化/反量化纯单发射 BF16 Cube（Cut #4A）的方向。
- **证据路径**：`reports/2026-12-14-taishan-pcie-bandwidth/REVIEW.md`、`reports/2026-12-16-taishan-tp1-decode-pie/REVIEW.md`、`reports/2026-12-17-taishan-{tp1-hcpre-aiv, tp1-rope-aiv, tp1-w8a8-gemv, decode-ops-1k4k1000}/REVIEW.md`。

---

## 第 15 章：2026-12-17 双卡四并行（`TP2 / EP2 / DP2 / PP2`）148 波次同代全矩阵

> 对应提交 `606e30b1`，报告 `reports/2026-12-17-taishan-dual-card-4way-matrix/REVIEW.md`。在统一 Unified Full-Stack + Prefill v5（全程关闭 MTP 剥离接收率混杂）下完成 `4 × 37 = 148` 正式波次（`graphF=0`、983 次遥测最高 `69°C/66°C`，`cleanup_verified=true`）。

### 15.1 打通昇腾 NPU + KTransformers `PP2` 的 5 项核心改造（[prepare_4way_sglang.py](reports/2026-12-17-taishan-dual-card-4way-matrix/prepare_4way_sglang.py)）
1. **KT 阶段层边界感知**（`kt_stream_prefill.py` / `kt_prefill_opt.py`）：用 `_stage_first_layer() = min(_REGISTRY)` / `_stage_last_layer() = max(_REGISTRY)` 替代硬编码 `0 / num_layers-1`，限制 NUMA 预取在 `nxt in _REGISTRY`；
2. **KT 双 Socket 硬隔离与防死锁**（`kt_ep_wrapper.py` / `kt_prefill_opt.py`）：`pp_size > 1` 强制 `layer_max_deferred = 0`，按 `KT_PP_NUMA_MAP="0,1;2,3"` 将 `PP0` 绑 `NUMA 0,1 (48t)`、`PP1` 绑 `NUMA 2,3 (48t)`（Stage 0 门禁实证 `zero_worker_cpu_overlap=True`）；
3. **上游 NPU Bug #1（`dsv4_memory_pool.py:483, 508, 554`）**：`swa_kv_pool.kv_buffer` 按单阶段层数分配（21/22 层）却用全局 `layer_id` 索引致 `PP1` `IndexError` 崩溃，修复为 `_swa_local_layer_id(layer_id)`（12-24 查重确认上游 `main` 已修）；
4. **上游 NPU Bug #2（`scheduler_pp_mixin.py:1241, 1264`）**：双向微批时 NPU 两 stage 同序 `isend` 触发 HCCL P2P 180s 环形死锁（`EI0002 / 507048`），将 `device == "npu"` 纳入奇偶交错 `send/recv` 排序（12-24 查重确认上游 `#30844`/`main` 已修）；
5. **同步修复 `EP2` `SKIP_RESIDENT` 偏移 Bug**（`moe_tp_rank = tp_rank if tp_size > 1 else 0`），并经 Stage 0 实测消融（`B=2`: `mb=2 [2+0]` 比 `mb=1 [1+1]` **TTFT Max `-33.4%`、聚合解码 `+44.1%` [`29.02 vs 20.14`]**）锁定最优微批策略 **`default4`（`B=1/2/4` 单微批合批省一半流式搬运，`B=8` `4+4` 双微批满流水）**。

### 15.2 四拓扑全矩阵核心对照与推翻纯卡直觉的异构规律

#### 表 15-1：四拓扑架构特性、36 波次胜负总览与代表性 `Out=512` / `16K` 实测（`dual-4way-matrix-20261217-122311`，无 MTP）
| 维度 / 负载 | **`TP2`** (`K=64, I=1024`) | **`EP2`** (`K=32+32, I=2048`) | **`DP2`** (`2×K=28`, 双路隔离) | **`PP2`** (`L0..20 / L21..42, K=64`) |
| :--- | :---: | :---: | :---: | :---: |
| **峰值 HBM (`MiB`) / 跨卡通信** | **`56,583`** / `86× AllReduce` | **`56,544`** / `86× AllReduce` | `61,328` / **0 跨卡通信** | `57,933 / 59,956` / **仅 1× P2P** |
| **36 波次夺冠 (`TTFT / agg_dec / e2e`)** | `7` (+16K) / **`34 (94.4%)`** / **`20 (12/12 Out=512)`** | **`20`** / `0` / `11` (短输出) | `6` / `2` / `5` | `3` / `0` / `0` |
| **`In=1024, B=1 → 512`** (`TTFT / dec / e2e`) | `5.03s` / **`26.51`** / **`20.59`** | **`4.55s`** / `24.24` / `19.61` | `6.79s` / `21.75` / `16.61` | `6.58s` / `18.17` (`-31.5%`) / `14.76` |
| **`In=1024, B=4 → 512`** (`TTFT / dec / e2e`) | `5.50s` / **`62.83`** / **`53.84`** | **`4.96s`** / `59.88` / `51.20` | `9.04s` / `53.70` / `43.26` | `7.05s` / `38.57` (`-38.6%`) / `34.10` |
| **`In=1024, B=8 → 512`** (`TTFT / dec / e2e`) | **`5.67s`** / **`82.77`** / **`74.39`** | `5.75s` / `80.79` / `72.55` | `8.95s` / `68.90` / `60.01` | `9.22s` / `59.40` (`4+4`) / `53.45` |
| **`In=384, B=8 → 64/512`** 峰值 `agg_dec / e2e` | **`92.48 / 76.18`** | `88.84 / 74.80` | `69.80 / 61.48` | `61.46 / 55.67` |
| **`In=4096, B=8 → 512`** (`TTFT / dec / e2e`) | `19.71s` / **`84.17`** / **`66.87`** | `18.77s` / `82.32` / `66.05` | `18.81s` / `83.21` / `60.31` | **`14.11s`** / `62.53` / `55.60` |
| **`16K (15568) → 128`** (`TTFT / dec` / SHA) | **`11.643s`** / **`24.75`** / `f84468720fd4` | `11.858s` / `22.96` / `f84468720fd4` | `16.035s` / `19.01` / `f84468720fd4` | **`11.831s` (`+1.6%`)** / `16.78` / `05ee0e1f7b42` |

- **核心物理规律**：
  - **为何 `PP2` Decode 慢 `-31% ~ -39%`**：纯卡推理小批受 AllReduce 拖累，但异构卸载下关键路径是 CPU DDR4；单微批（`B=1/2/4`）在双 Socket 硬隔离的 `PP0/PP1` 间串行流转时**任意时刻只有 1 颗 Socket（48 核、一半 DDR4 带宽）干活**；即便 `B=8` `4+4` 填满两级流水线（`59.40 tok/s`），仍因专家批大小减半（`bs=4` vs `TP2 bs=8` 权重复用减半）落后 `TP2`（`82.77 tok/s`, `+39.3%`）。
  - **为何 `PP2` 单块 TTFT 慢 `+31%` 却在 `16K` 追平（`+1.6%`）**：单块流式时两条 PCIe 串行接力（先 `PP0` 前 21 层、再 `PP1` 后 22 层）；进入 `16K`（`Chunk 0 + Chunk 1`）多块预填后，`PP1` 跑 `Chunk 0` 后 22 层与 `PP0` 跑 `Chunk 1` 前 21 层实现双 PCIe 真并行，**`11.831 s` 追平 `TP2 11.643 s`**！
  - **跨拓扑一致性**：`16K→128` 实测 **`TP2 / EP2 / DP2` 128 个输出 token 逐位 100% 一致**（SHA `f84468720fd4`）。
- **证据路径**：`reports/2026-12-17-taishan-dual-card-4way-matrix/{REVIEW.md, prepare_4way_sglang.py, result-summary.json}`。

---

## 第 16 章：2026-12-20 官方高敏榜单（Think High 64K）零掉点终评

> 对应提交 `dfa37ff9`，报告 `reports/2026-12-20-taishan-think-high-eval/REVIEW.md`。在 `TP2 / K64 / kt-cpuinfer=96`（昇腾 W8A8 + CPU 原生无损 MXFP4，关闭 MTP）下严格按官方采样（`temperature=1.0, top_p=1.0`，同 `seed_base=20261220`）评测全量 **GPQA-Diamond（198 题）** 与 **HMMT Feb 2026（33 题）**，并对初轮全部 37 道截断题放宽至 **64K（`max_new_tokens=65536`）**同配置补跑（7,226 次遥测最高 `61°C/56°C`，64K 补跑峰值 HBM `62,582 MiB`）。

| 评测集 | 模式与预算 | 官方原版 (FP4+FP8) | 昇腾 W8A8 整体得分 | 未截断闭合得分 | 截断数 / 尾段复读 | 结论 |
| :--- | :--- | ---: | ---: | ---: | :---: | :--- |
| **GPQA-Diamond (198 题)** | Non-Think (`2K`) | `71.2%` | **`73.23%`** (`145/198`) | `73.60%` (`145/197`) | `1` / — | 吻合昇腾教程均值 |
| **GPQA-Diamond (198 题)** | **Think High 64K 合并终评** | **`87.4%`** | **`87.37%` (`173/198`)** | **`88.27%` (`173/196`)** | `2` / **`0/2`** | **差 `-0.03 pp`，精确持平（最长闭合 54,263 tok）** |
| **HMMT 2026 Feb (33 题)** | **Think High 64K 合并终评** | `91.9%` | `81.82%` (`27/33`)* | **`96.43%` (`27/28`)*** | `5` / **`0/5`** | 严格 `\boxed{}` `26/28=92.86%`；最长闭合 59,238 tok，零复读崩坏 |

- **黄金精度锚点确立**：在最高信噪比的研究生科学推理榜单 GPQA-Diamond（198 题全量）上，昇腾 W8A8 + CPU MXFP4 在 Think High 64K 下精确持平官方原版 FP4+FP8（`87.37% vs 87.4%`），并在 59K–65K 超长思考链上零复读、零崩坏，未观测到昇腾 W8A8 量化导致精度下降；此基线为第 17 章 W4A8-SSZ 提供了逐题配对（McNemar 检验）的黄金锚点。

---

## 第 17 章：2026-12-20～12-22 4-bit 常驻专家（W4A8-SSZ）、Prefill v6、Cut #4A/#4B 与单卡 TP1 极限释放

> 对应提交 `4a152b42`, `7c5054dc`, `5b59b9c7`, `d84c4289`, `2b4925f6`。完整覆盖两份核心实机报告：`reports/2026-12-21-taishan-4bit-resident-w4a8/REVIEW.md`（方案决胜 + 231 题官方精度终评）与 `reports/2026-12-21-taishan-w4a8-speed/REVIEW.md`（磁盘缓存 + Prefill v6 + 自适应 MTP2 + 64K 长 CoT + Ascend C 五连刀 + 单卡 TP1）。

### 17.1 物理边界、Scheme 1 vs Scheme 2 决胜与核心源码
- **为什么必须 CPU-NPU 混合卸载**：核验原生 `155.42 GiB` safetensors header 证实 DeepSeek-V4-Flash（~285B，含 3 层 MTP ~305B）的 256 个路由专家原生即存为 MXFP4，全量 4-bit 权重即需 **`138–142 GiB`**（不含 MTP）/ `148–152 GiB`（含 MTP），物理上无法全装进双卡 `128 GiB` HBM。正确方向是在 128 GiB HBM 内用 4-bit 常驻把 NPU 命中率推到极限。
- **Scheme 2（原生 MXFP4 常驻 + 手写 AscendC 增量反量化 `libmxfp4active.so`）淘汰**：单层几乎无损（`e2e cos = 0.99957`），通过 ACLGraph 动态激活集验证，但 43 层 AIV LUT 反量化耗 `41.4–315.0 ms`，TP2 端到端 `b1` 仅 `10.72 tok/s` / `b8` `38.1–48.6 tok/s`，证实 **910B4 Decode 必须走硬件 Cube W4A8 通路**。
- **Scheme 1（硬件 W4A8 INT4 `npu_grouped_matmul` + 非旋转 2-stage 解析 SSZ + 无偏热点排布）完胜**：
  - **为什么不用 ModelSlim QuaRot**：残差流旋转需同步旋转全部 256 专家（含 CPU MXFP4 冷专家）与 Attention/Shared，与混合卸载冲突；逐专家独立 **2-stage 解析 SSZ** 零耦合 CPU 冷专家，单层 `cos` 从 `pc_mse` `0.97896`（sanity `math_1` 算错）跳升至 **`0.98825`（`pc_ssz`）**与 **`0.99109`（`g128_ssz`）**；
  - **修复上游 SGLang Bug**（`moe_methods.diff`, `moe_methods.py:515`）：`NPUW4A8Int8MoEMethod._process_scale` 在 `transpose(1,2)` 前误解包为 `(group_num, k, n)`，修正为 `(group_num, n_half, k)`（12-24 查重确认上游 `#46270` 已有相同修复）；
  - **三级混合精度与容量→命中率相变**：Attention/Shared/Prefill 保留 W8A8、NPU 常驻热点路由专家用 W4A8-SSZ、CPU 冷专家保留 MXFP4。常驻专家从 `K=64` 推至 **`K=160`（极限 `176`）**，基于 144 条无偏隔离语料采得的 `dsv4_routing_freq.pt`，NPU 命中率从 `24.74%`（W8A8 prefix）/ `56.47%`（W8A8 freq）跃升至 **`87.87%`（`K=160`）/ `91.11%`（`K=176`）**，CPU 卸载量压降 **`6.2×–8.5×`**！（同步离线仿真验证非均匀按层 $K_l$ 仅 `+0.32 pp`，已科学剪枝。）

#### 片段 17A：非旋转 2-Stage 解析 SSZ 与昇腾 W4A8 `scale_bias` 契约（`reports/2026-12-21-taishan-4bit-resident-w4a8/code/kt_resident_4bit.py:322-358`）
```python
# Stage 1: 细网格 MSE 初搜（11 档截断比 0.64..1.00），替代朴素 minmax/粗网格 mse
for ratio in (0.64, 0.68, 0.72, 0.76, 0.80, 0.84, 0.88, 0.91, 0.94, 0.97, 1.00):
    sc = (amax * ratio) / float(qmax)
    q = torch.clamp(torch.round(w_f32 / sc), qmin, qmax)
    err = (w_f32 - q * sc).square().mean(dim=-1, keepdim=True)
    better = err < best_err
    best_err, best_scale = torch.where(better, err, best_err), torch.where(better, sc, best_scale)
# Stage 2: 6 轮交替最小二乘解析闭式解 s_LS = sum(W * q) / sum(q^2)（零耦合 CPU 冷专家）
for _ in range(6):
    q = torch.clamp(torch.round(w_f32 / best_scale), qmin, qmax)
    sc_ls = ((w_f32 * q).sum(dim=-1, keepdim=True) / q.square().sum(dim=-1, keepdim=True).clamp_min(1.0)).clamp_min(eps)
    q2 = torch.clamp(torch.round(w_f32 / sc_ls), qmin, qmax)
    err2 = (w_f32 - q2 * sc_ls).square().mean(dim=-1, keepdim=True)
    better = err2 < best_err
    best_err, best_scale = torch.where(better, err2, best_err), torch.where(better, sc_ls, best_scale)
w_int4 = torch.clamp(torch.round(w_f32 / best_scale), qmin, qmax).to(torch.int8)
# 昇腾硬件 W4A8_DYNAMIC 精确偏移补偿（pack_int4_along_n 后转 [E, K, N//2] -> FRACTAL_NZ -> .view(int32)）
scale_bias = (8.0 * w_int4.to(torch.float32).sum(dim=-1, keepdim=True) * best_scale).to(torch.float32)
```
- **逐段解释**：通过在 NPU 上按 `chunk_size=16..32` 逐专家解析解耦求解，单层仅需 `4–8 s`（峰值临时显存 `<0.6 GiB`），并固化为 `86/86` 分片（`82 GiB`）磁盘缓存使后续重启直读省去 ~3 分钟；`scale_bias = 8 * sum_k(w_int4 * eff_scale)` 精确满足 910B4 硬件 `npu_grouped_matmul` 的无符号 INT4 偏置移位契约。

### 17.2 231 题 Non-Think 与 64K 长 CoT 官方精度终评（全口径 McNemar 闭环）
| 评测集与模式 | W8A8 (`K=64`) 基线 | **W4A8 `pc_ssz` (`K=160`, 主力档)** | **W4A8 `g128_ssz` (`K=144`) / Arm 4 全栈** | 统计检验与加速 |
| :--- | ---: | ---: | ---: | :--- |
| **GPQA-Diamond Non-Think (198 题, c=16)** | `145/198 = 73.23%`<br>(`1672.9s / 48.83 tok/s`) | **`143/198 = 72.22%`**<br>(**`840.7s / 100.49 tok/s [2.06×]`**) | `g128_ssz`: **`149/198 = 75.25%`** (`89.53 tok/s [1.83×]`)<br>**Arm 4 全栈 (`c=4, MTP2`)**: **`147/198 = 74.24%`** | `pc_ssz p=0.8642` / `g128 p=0.5966`；无统计显著差异 |
| **HMMT Feb 2026 Non-Think (33 题, c=12)** | `8/33 = 24.24%` *(等价 9/33)*<br>(`1012.6s / 55.51 tok/s`) | **`7/33 = 21.21%`** *(等价 8/33)*<br>(**`433.6s / 130.13 tok/s [2.34×]`**) | `g128_ssz`: `6/33 = 18.18%` *(等价 7/33, `110.53 tok/s [1.99×]`)* | `p=1.0000 / 0.6250`；231 题总耗时 **`44.8m → 21.2m (2.11×)`**，HBM 低 `~2.9 GiB` |
| **GPQA-Diamond Think High (198 题, 24K + 64K 合并)** | 24K: `158/198 = 79.80%` (`5.51 h`)<br>**64K 合并: `173/198 = 87.37%`**<br>*(官方卡 `87.4%`)* | 24K: **`159/198 = 80.30%`** (**`2.53 h / 178.62 tok/s [2.15×]`**)<br>**64K 合并: `176/198 = 88.89%`** *(25 题补跑挽回 `17/25`，最长 `64,761` tok)* | — | 64K 合并 **`+1.52 pp` vs W8A8 / `+1.49 pp` vs 官方**（`both1=167, w4=9, w8=6`, McNemar **`p=0.6072`**，`0/198` 复读） |
| **HMMT Feb 2026 Think High (33 题, 32K + 64K 合并)** | 闭合 `27/28 = 96.43%`<br>全集 `27/33 = 81.82%` | **闭合 `28/28 = 100.00%`** *(严格 `\boxed{}` `27/28 = 96.43%`)*<br>**全集 `28/33 = 84.85%`** *(最长 `57,365` tok)* | — | 全部 28 道未截断题零错题（5 题解析等价核实，`hmmt_27` 显式给出 `∠APC=74°` 仅漏 `\boxed{}`；余 5 题 64K 截断与 W8A8 一致） |

### 17.3 全栈极限提速（Prefill v6 + 自适应 MTP2 + Ascend C 五连刀 Cut #4A/#4B）与单卡 TP1 释放
- **Prefill v6（W4A8 Split-Path，`prepare_w4a8_prefill_v6.py`）**：
  - 将流式 HBM 槽从 `256` 专家（`3.22 GB/卡`）缩至 **`E_cold = 96` 冷专家（`1.21 GB/卡`，实省 `2.01 GB/卡` HBM）**，PCIe/AscendC 搬运削减 **62.5%**；
  - **Path A（常驻 160 W4A8 专家）** 在调用 `stream_layer_weights()` **之前**即排入 `compute_stream` 与前 4 个冷 chunk H2D 硬件重叠；**Path B（仅 ~12% 冷路由）** 经 `torch.nonzero(~mask_dev[topk_ids])` 稀疏索引后跑 `top_k=1` W8A8 GMM 并 `index_add_` 汇回 Path A；单层 NPU 2 门禁实证 `all_cold cos = 0.999996`、`realistic_freq cos = 0.990249`、0 NaN。
  - 省出的 `2.01 GB/卡` 使 `K=160 + mtp.0 (4.17 GB)` 在 `MF=0.90` 下仍保有 **`255K–256K` KV 池**与 **`4.30–4.53 GB/卡`**余量（无 MTP 池暴增 `1.76×` 至 `647,808`）。
- **W4A8 饼图重采 + Cut #4A & Cut #4B 源码实作（`cut4/`）**：
  - `K=160` 将 CPU 卸载削减 `6.2×` 后，NPU 成为绝对关键路径，饼图新捕获 `MatMulV2 wqkv_a [M,4096]×[1536,4096]`（`0.90 ms/step`, `aic_mte2=0.56`）与 `mask_cpu_expert_routing_npu`（每层 4–5 个 PyTorch AIV 碎核，`172+ launches/step`, `0.71–1.13 ms/step`）。
  - **Cut #4A（`cut4/bf16_qkv_cube.cpp`）**：Pure 20-AIC 单发射 BF16 Cube `Mmad`（零 AIV、零 FFTS+、零中间 GM，`BF_K_L0=512` 双缓冲流水，`LoadData` 直读预打包 `[N/16, K/16, 16, 16]`，`Fixpipe<bfloat16_t, float, F322BF16>` 直写行主序 GM）。NPU 2 43 层门禁 **`M=1..12` 全 0-ULP（`cos=1.000000, max_abs=0.0`）**，实测 **`1,029.6 GB/s`（`12.22 μs/call`, `1.39×`）**。
  - **Cut #4B（`cut4/fused_mask_route_aiv.cpp`）**：Pure 1-Block AIV 模板融合核（支持 `i32/i64 topk_ids × i32/i64 LUT × 16/32-bit weights` 全 16 组合 **0-ULP Bit-Exact**，`DataCopyPad` 精确写回），43 层实测 `0.69–0.76 → 0.087–0.168 ms`（**`4.5–8.8×`，净省 `0.55–0.65 ms/step`，0 额外显存**）。

#### 表 17-1：双卡 W4A8-SSZ 五连刀端到端消融（`dsv4-w4a8-speed-20261221`，`graphF=0`）
| 压测波次 *(实际 `in1024=1,172`, `in4096=4,672`)* | Arm 1A (`nomtp_v6`) | Arm 5B (`+ops1234a`) | **Arm 5B-Full (`+ops1234ab`)** | Arm 4 (`mtp + ops123`) | **Arm 5-Full (`mtp + ops1234ab`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`in384_b1_out128`** | `35.50ms / 28.17` | `32.45ms / 30.81` | **`31.92ms / 31.33`** (`-3.58ms`) | `25.33ms / 39.48` | **`24.61ms / 40.63`** |
| **`in1024_b1_out128`** | `35.52ms / 28.15` | `32.76ms / 30.52` | **`32.03ms / 31.22`** (`-3.49ms`) | `21.84ms / 45.79` | **`21.57ms / 46.35`** *(全项目单流新高)* |
| **`in1024_b2_out128`** | `38.77ms / 51.59` | `36.23ms / 55.20` | **`35.59ms / 56.20`** (`-3.18ms`) | `23.93ms / 83.61` | **`23.86ms / 83.85`** *(r0 `84.82`)* |
| **`in384_b4_out128`** | `42.12ms / 94.96` | `38.89ms / 102.85` | **`38.55ms / 103.77`** (`-3.57ms`) | `27.95ms / 144.01` | **`27.92ms / 144.35`** |
| **`in384_b8_out128`** | `47.12ms / 169.77` | **`43.79ms / 182.69`** (`e2e 129.29`) | **`44.17ms / 181.10`** (`e2e 127.78`) | `50.12ms / 159.60` | **`49.31ms / 162.24`** |
| **`in1024_b8_out128`** | `46.61ms / 171.72` | **`45.05ms / 177.75`** | `45.33ms / 176.63` *(r0 `178.28`)* | `51.55ms / 155.40` | **`50.64ms / 158.22`** |
| **`in4096_b1_out512`** | `35.85ms / 27.89` | `33.01ms / 30.30` | **`32.43ms / 30.84`** (`-3.42ms`) | `25.27ms / 39.58` | **`24.95ms / 40.09`** *(4K 首破 40!)* |

- **单卡 `TP=1`（仅 NPU 2 64 GiB）W4A8-SSZ 极致释放（Track 3）**：
  - **`TP1 W4A8 K=72`**（43/43 磁盘缓存冷启 `217 s`、`6/6` Sanity）：命中率从历史 W8A8 `K=32` 的 `12.86%` 暴涨 `5.3×` 至 **`60.08%`**，同时享 **`899,328` KV tokens（`27.4× 32K`）+ `3.29 GB` 余量**；原生算子 `B=1 27.80 / B=8 124.9 (r0 141.9)`、`30.5K 26.71 tok/s`（余 `689 MiB`）；叠加 Prefill v6 + Cut #1–#4B 满血终版见 18.2 节（`4K TTFT 6.54 s`, `Decode 30.12–30.44 tok/s`）；
  - **`TP1 W4A8 K=80`**（命中 **`63.46%`**, `499,200` KV tokens, NPU 5 `40°C` 零占用）：`B=1 28.33 / 28.15 tok/s`、`B=8 132.4 / 126.5`（r0 **`147.9`**）、**`30,552` tok 长文 `27.66 tok/s`（零衰减，余 `844 MiB` vs 历史 W8A8 `K=28` 仅余 `26 MiB`）**。

---

## 第 18 章：2026-12-23～12-25 异构推理系统理论建模与交机前全量收官闭环

> 对应提交 `6cc4c302`, `627e4fc3`, `acfee062`。汇总交机前完成的 6 项深度机制与收尾闭环实验，将整个项目从“把模型跑快”升华为“定量解释 CPU/NPU 异构分工、容量-命中率-吞吐因果链与端到端最后 3 ms 延迟去向”，全部严格对齐 `reports/2026-12-25-taishan-p1d-longctx-oob/.validation/CLOSEOUT.md` 结项复核边界。

### 18.1 受控全命中 NPU Oracle（12-23）与 CPU/NPU 协同均衡曲线（12-23～24）
- **受控全命中 NPU Oracle 基线**（`reports/2026-12-23-taishan-all-resident-oracle/REVIEW.md`，`prepare_oracle_sglang.py`，6/6 组全部 `npu graph: True`）：
  - 在不改动 256 维 Router 计算的前提下，加载期确定性将 L0..L2 `HashTopK.tid2eid` 与 L3..L42 `gate.e_score_correction_bias[K:] = -1e6` 约束至 `[0..K-1]` 内 6 个互异槽，并彻底剥离 `KTMoEWrapper`、侧流回调与 `mask_cpu_expert_routing_npu`（`KT_OVERLAP_SHARED_EXPERTS=0`）；同时用 `gate_gmm_e_sweep.py` 标定 `E=K→256` 空组开销 $\Delta$（`+0.10 ~ +1.23 ms`）。
  - **6 组实测（`B=1`, 无 MTP，`1K = 1,093 tok / 4K = 4,333 tok`）**：
    - `TP1 W8A8 (K=32)` `32.58 ms` 图内 / `27.36 tok/s`；`TP1 W4A8 (K=72)` `31.08 ms` / `28.55 tok/s`；**`TP1 W4A8 + Cut #1–#4A`** **`28.34 ms` / `31.28 tok/s`**；
    - `TP2 W8A8 (K=64)` `31.62 ms` / `28.08 tok/s`；`TP2 W4A8 (K=160)` `32.46 ms` / `27.98 tok/s`；**`TP2 W4A8 + Cut #1–#4A`** **`28.86 ms` / `30.31 tok/s`**。
  - **强交叉验证**：`Attention (16.501) + mHC (3.216) + Router/LM Head (3.000) = 22.717 ms` 与 12-16 异构饼图 `22.719 ms` 仅差 `0.002 ms`；TP2 跨 Socket `SYS` 87 次 AllReduce 通信及同步耗 `6.32–6.38 ms`（纯 HCCL `4.11–4.21 ms`），基本抵消 TP2 在 `B=1` 上的计算收益。
- **V 型异构均衡曲线与硬件波次跃变**（`2026-12-23-taishan-cpu-npu-balance/REVIEW.md` & `2026-12-24-taishan-w4a8-balance/REVIEW-R3.md`）：
  - **单卡 W8A8（`K=32`, 3 容器 × 15 控制点）**：`ov0 (Shared Overlap=0)` 最优点在 **`1:5`**（`33.366 ms` 图内 / `27.54 tok/s`，`cpuW = 0.14 ms`）；`ov1 (Shared Overlap=1)` 将 `3.07 ms` Shared Experts 移入并行段后，最优点精确左移 1 个专家至 **`2:4`（`31.696 ms` 图内 / `28.58 tok/s`，`cpuW = 0.20 ms`）**——不仅比 `0:6-KT`（`33.899 ms`）快 `2.20 ms`（`+7.2%`），甚至比完全移除卸载框架的串行纯 NPU `0:6-Oracle`（`32.581 ms / 27.66 tok/s`）还快 **`0.885 ms`（`+3.3%`）**！
  - 捕获 910B4 W8A8 `GroupedMatmul` 在 `m_npu = 4 → 5` 处的 **`+1.83 ms` 硬件波次跃变**（`4.67 → 6.50 ms`；注：12-24 后续实验亦发现单层跳变位置会随零权重占位方式移动，故不写为普适硬件常数），并精确剥离 **KT 异构框架固定税 = `1.11 ms`（图内）/ `1.63 ms`（端到端）**（`npu_moe_other` 多出 `1.05 ms`）。
  - **W4A8 15/15 组多并发右移规律（TP1 `K=80` & TP2 `K=160`，每点两波均值，TPOT 单位 `ms`）**：

#### 表 18-1：W4A8 强制分流并发右移实测（`REVIEW-R3.md`，TPOT `ms`，越小越快）
| 拓扑与并发 | `CPU 0:6` | `CPU 1:5` | `CPU 2:4` | `CPU 3:3` | `CPU 4:2` | `CPU 5:1` | `CPU 6:0` | 最优分流点与说明 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`TP1 K=80, B=1`** | `36.083` | `34.873` | **`34.222`** | `36.429` | `38.964` | `41.533` | `43.927` | **`2:4`**（`1..2` 为平台区） |
| **`TP1 K=80, B=4`** | `39.116` | **`37.917`** | `43.360` | `47.985` | `53.247` | `59.423` | `65.428` | **`1:5`**（省 `1.20 ms`） |
| **`TP1 K=80, B=8`** | **`41.685`** | `44.082` | `54.533` | `63.553` | `73.470` | `85.172` | `95.057` | **`0:6`**（沿用 `2:4` 反慢 `+30.8%`） |
| **`TP2 K=160, B=1`** | `36.947` | `35.611` | **`35.432`** | `37.630` | `40.273` | `43.005` | `45.706` | **`2:4`**（比 `1:5` 仅快 `0.179 ms`） |
| **`TP2 K=160, B=4`** | `40.748` | **`39.324`** | `44.570` | `49.684` | `55.545` | `61.164` | `67.163` | **`1:5`**（省 `1.42 ms`） |
| **`TP2 K=160, B=8`** | **`42.878`** | `46.191` | `56.673` | `66.006` | `76.374` | `87.921` | `96.830` | **`0:6`**（沿用 `2:4` 反慢 `+32.2%`） |

- *边界声明*：强制分流改写路由语义且让同批请求在后 40 层共享相同 6 专家，不能直接换算为通用最优 `K`；若计入非流式 Prefill（`B=4, 553 tok` 下 `CPU 0` TTFT `0.67 s` vs `CPU 1` `26.36 s`），四组并发的总请求耗时均在 `CPU 0` 最短。

### 18.2 单卡 TP1 W4A8 满血终版与短输入 `M=9..12` RoPE 复读根因闭环（12-24）
- 报告 `reports/2026-12-24-taishan-tp1-rope-fix/REVIEW.md`（`tp1-w4a8-20261224-213555-ropefix`，14/14 SHA-256 校验，峰值 `68°C` / `60,592 MiB`，`graphF=0`）：
  - **根因实锤**：TP1 `prepare.py` 将 `KT_ROPE_AIV_SO` 误指向 12-17 旧版 `libfused_qnorm_rope_aiv.so`（硬编码 `if (M == 0 || M > 8) return;`），而 Python 桥接 `kt_rope_aiv.py` 已放行 `M <= 12`，导致 `9 <= M <= 12` 的短输入静默跳过全部 43 层 `Q-RmsNorm + Q/K-RoPE` 引发复读；双卡一直使用统一新版 `libfused_qnorm_rope_aiv_tp2.so`（`MAX_M=12`, 同时导出 `H=64/H=32`），未受影响。
  - **修复与满血终版验收**：NPU 2 单核门禁实证 `tp2.so` 在 `H=64, M=1..12` 全量 `100.0% exact`；端到端 `fixed_v6_k72`（`TP1 W4A8 K=72 + Prefill v6 + Cut #1–#4B`，无 MTP）实现 **0 复读**、`17/18` 固定前缀首词精确（唯一 `probe12 len=9` 为 BF16 精确平票 `-2.33381` 差值 `0.0`）、**6/6 Chat Sanity PASS**、`3/3` 重复 Bit-Exact；单卡 **`1K / 4K → 1000` TTFT 达 `6.657 / 6.535 s`（较 CPU 预填 `30.39 s` 提速 `4.65×`）、Decode 达 `30.44 / 30.12 tok/s`（`+10.7%`）、总耗时 `39.68 s`（`-40.9%`）**（同步确认单卡 `K=64 + v6` 无法容纳 `MTP2` 草稿转换）。

### 18.3 P0-A：双卡 `Arm 5-Full` 端到端确定性、GPQA-198 质量与四轮 ABBA 复现（12-24～25）
- 报告 `reports/2026-12-24-taishan-tp2-p0a-final/REVIEW.md`（`tp2-w4a8-20261224-235344-p0a`，7/7 容器通过，35/35 SHA-256，`graphF=0`，峰值 `65°C/60°C`）：
  - **A1（`Arm 4` vs `Arm 5-Full`，单变量翻转 `ENABLE_CUT4=0/1`）**：**16/16 冻结 B1 100% Bit-Exact**、`4/4` 重复一致、**6/6 Chat Sanity PASS 且 token 数全一致（`64, 148, 2, 2, 3, 2`，解释此前 `math_2` 在 128-tok 截断纯因自然答案长 148 tok）**；冻结 `B=4` 跨栈一致 **`2/4`**（与两栈各自同栈重复 `2/4` 一致，源于并发线程入队序批归约浮点非结合律）。
  - **A2（`Arm 5-Full` 198 题 GPQA-Diamond Non-Think，`c=4, temp=1.0`）**：**`143 / 198 = 72.22%`**（vs Arm 4 `147/198 = 74.24%`，配对 `both1=140, both0=48, arm4_only=7, arm5_only=3`，94.95% 得分一致率，精确 McNemar `p = 0.3438`；差异未达显著，但不构成统计等效证明），有效吞吐 `67.23 tok/s`（vs `65.62`），`866/866` 图重放。
  - **A3（四轮独立加载 ABBA：`nomtp_a → mtp_a → mtp_b → nomtp_b`，`4,728` 条 Decode 日志零图回退）**：

#### 表 18-2：P0-A 四轮独立加载 ABBA 热态 3 波次中位数（`agg_dec / wave_e2e / med_ttft`）
| 形状（冻结输入 ID） | `ab_nomtp_a / b` (`No-MTP`, KV `732K`) | `ab_mtp_a / b` (`MTP2`, KV `255K`) | MTP `acc_len` | `max_gap` (`No-MTP / MTP`) | 方向一致胜出者 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`b1_1k_128`** | `30.93 / 31.14` (`e2e 20.2 / 19.1`) | **`44.80 / 44.92`** (`e2e 24.9 / 25.3`) | `2.33` | `48 / 80 ms` | **MTP2 (`+44.5% dec / +27.7% e2e`)** |
| **`b1_1k_1000`** | `30.87 / 31.02` (`e2e 28.7 / 28.6`) | **`42.52 / 42.93`** (`e2e 38.8 / 38.8`) | `2.27` | `68 / 85 ms` | **MTP2 (`+38.1% dec / +35.4% e2e`)** |
| **`b1_4k_1000`** | `30.66 / 30.75` (`e2e 28.5 / 28.5`) | **`42.73 / 42.78`** (`e2e 38.5 / 38.5`) | `2.20` | `66 / 75 ms` | **MTP2 (`+39.3% dec / +35.3% e2e`)** |
| **`b4_1k_128`** | `99.82 / 100.14` (`e2e 67.4 / 65.6`) | **`132.05 / 130.86`** (`e2e 74.9 / 74.8`) | `2.25` | `58 / 21,645 ms†` | 稳态 MTP2 (`+31.5%`)；**4/12 波 `>500ms` 停顿** |
| **`b4_1k_256`** | `99.78 / 99.51` (`e2e 79.8 / 79.6`) | `84.56† / 125.91` (`e2e 68.2† / 92.1`) | `2.20` | `79 / 12,570 ms†` | 无尖刺 MTP2 快 `+26%`；尾延迟敏感选 No-MTP |
| **`b8_1k_256`** | **`169.95 / 168.34`** (**`e2e 134.9 / 133.4`**) | `148.94 / 148.84` (`e2e 120.8 / 120.7`) | `1.00` | `89 / 104 ms` | **No-MTP (`+13.6% dec / +11.1% e2e`)** |

- **终版选型与停顿澄清**：① `B=1` 全长（`128→1000`）零停顿（`max_gap ≤ 85 ms`），澄清 12-21 `1,172→512` 的 `32.25 tok/s` 并非长输出接收率衰减；② `B=4` 自适应 MTP2 在 12 波热态中有 **`4/12` 波**出现 `>500 ms` 停顿（最长约 `21.64 s`），落点与 `#full/#swa token` 跨 `c128` 边界高度吻合（分页/编译触发机制仍保留为推断），而 `No-MTP` 全程 `0/72` 波停顿（`max_gap ≤ 94 ms`）且 `B=8` 稳胜 `+11%–14%`、KV 池大 `2.87×`。

### 18.4 P0-C：4 域未见热点泛化、零重拟合 `Σ p(m)·T(m)` 模型与 W8→W4 五档因果拆解（12-25）
- 报告 `reports/2026-12-25-taishan-p0c-generalization-ablation/REVIEW.md`（`p0c-gen-20261225-070112`，6/6 组完成，34/34 SHA-256，`5,078/5,078` 图重放，B1 双轮重复性中位 `0.073 ms`）：
  1. **40 条 0% 重叠真实请求（`LiveCodeBench` 代码 / `AIME 2025` 数学 / `MT-Bench` 对话 / `C-Eval` 中文长文）泛化**：
     - `TP2 W4A8 K=160` 域中位命中率 **`code 89.66% (28.14 tok/s)` / `math 86.62% (28.14)` / `chat 83.50% (28.01)` / `zh_long 77.89% (27.62)`**（早/中/晚漂移 `84.1/84.7/84.3%`，最难中文长文仅降 `-1.8%`）；`TP1 K=72` 域差扩至 `15.8 pp`（`63.55% → 47.76%`），降 `-4.5%`，证实 **`K=160` 本身是域外鲁棒缓冲垫**。逐层分析显示中间层 `L5–37` 高度共享（`85.5%`），语言分化集中在后段深层（`L35/L39/L42` 差达 `+27–38 pp` @ K160、`+51.9 pp` @ K72）。
  2. **零重拟合异构延迟模型 `Σ p(m)·T(m)`（基于 Jensen 不等式）**：
     - 直接沿用 12-24 单提示标定的 `T(m)`（0 参数重拟合），在 `TP2` 全 5 组 **`N=104` 次未见提示运行（命中率 `22%–92%`）** 上：均值插值 `MAE = 0.643 ms (r=0.9612)` → 直方图加权 `Σ p(m)·T(m)` 砍半至 **`MAE = 0.346 ms (RMSE=0.528 ms, r=0.9807, R²=0.962)`**（`zh_long` 降 `3.85×` 至 `0.146 ms`；`TP1 K=72` 降 `2.76×` 至 `0.465 ms`）。*注：该模型需要路由直方图统计，不能直接预报未知路由分布的任意新请求。*

#### 表 18-3：W8→W4 五档因果消融总表（严格同 16 条 B1 + 同 `b4_mix / b8_mix` 稳态并发）
| 档位与配置 | B1 命中率 | B1 中位 (`tok/s`) | B1 增量 | 稳态 B4 (`tok/s`) | B4 增量 | 稳态 B8 (`tok/s`) | B8 增量 | 因果归因 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **A: `W8 K=64 prefix`** | `25.13%` | `23.80` | 基线 | `51.15` | 基线 | `67.95` | 基线 | 原始默认顺序 |
| **B: `W8 K=64 freq`** | `51.68%` | `25.85` | **`+8.6%`** | `62.10` | **`+21.4%`** | `84.37` | **`+24.2%`** | ① 热点排布 |
| **C: `W4 K=64 freq`** | `51.89%` | `26.03` | **`+0.7%`** | `62.34` | **`+0.4%`** | `85.05` | **`+0.8%`** | ② **纯 W4A8 算子 ≈ 0%!** |
| **D: `W4 K=128 freq`** | `75.39%` | `27.77` | **`+6.7%`** | `79.04` | **`+26.8%`** | `118.72` | **`+39.6%`** | ③ HBM 扩容 `2×` |
| **E: `W4 K=160 freq`** | `84.01%` | `28.05` | **`+1.0%`** | `87.80` | **`+11.1%`** | `141.88` | **`+19.5%`** | ③ HBM 扩容至 `2.5×` |
| **A → E 累计** | **`+58.9 pp`** | **`1.18×`** | — | **`1.72×`** | *(`C→E +40.8%`)* | **`2.09×`** | *(`C→E +66.8%`)* | **W4A8 = HBM 容量倍增器** |

- *并发复用洞察与边界*：真实混合并发 `b4_mix / b8_mix` 每层激活高达 `21.9/24` 与 `37.4/48` 个去重专家，放大了 `K=128→160` 扩容红利；而同域 `b8_zh_long` 因批内复用达 `1.99×`（仅 `24.19/48` 去重）抵消了 `77.4%` 低命中率，稳态速度（`135.96`）追平 `b8_chat`（`136.04`）。表 18-3 稳态 B4/B8 剔除了未预热档位的首次冷 JIT 停顿采样点，不能替代整波客户端墙钟吞吐。

### 18.5 P1-D：单请求图外 `3 ms` 黑盒彻底拆解 + `Arm 5A-Full` 满血 `4K–64K` 长上下文收官（12-25）
- 报告 `reports/2026-12-25-taishan-p1d-longctx-oob/REVIEW.md`（`p1d-longctx-oob-20261225-094327`，15/15 SHA-256，`graphF=0`，峰值 `68°C/65°C`）：
  1. **图外 `3 ms` 黑盒 100% 闭环拆解（残差 `0.001 ms`，探针净扰动仅 `+0.19 ms`）**：
     - `Arm 5B-Full`（`B=1, 1K→256`）`client TPOT 32.518 ms` = 图内 `ACLGraph` **`29.527 ms (90.9%)`** + **`NPUGraphRunner.load_batch()` `2.913 ms (9.0%，占全部图外开销 98.4%！)`** + `sample 0.020` + `pre_load 0.016` + `publish 0.012` + 步间流空泡 `0.0002` + HTTP SSE/Detokenizer `+0.031 ms`（`4K` 与 `B=4` 下 `load_batch` 同稳于 `2.92–3.09 ms`）。
     - **源码级定位与边界**：Host 侧 `h_load_batch_ms` 达 **`22.32 ms`**（`h_copy_wait_ms` 仅 `0.010 ms`），实锤 `ascend_dsv4_backend.py:1371` 中 `positions_last[should_compress]` 触发布尔掩码 `nonzero` 强制 D2H 同步破坏 `event_loop_overlap`，同时在主 `forward_stream` 串行发射 ~25 个图外 eager 页表/压缩元数据算子。**注意：因尚未实施移除该区段的实机对照实验，此 `~2.9 ms` 仅作为已定位的未来工程优化靶点上限，不可视同已兑现的提速。**
  2. **`Arm 5A-Full` 满血终版一镜到底通吃 `4K → 64K`**（`CTX=65536, MEM_FRAC=0.90, MAX_TOTAL=147456, SWA_RATIO=0.15, CHUNK=8192`，空载 `59.3 GiB/卡`）：

#### 表 18-4：`Arm 5A-Full` 满血终版 `4K–64K` 阶梯实测（`Out=512`，每档冷/热 2 轮，10/10 召回 & 5/5 Bit-Exact）
| 档位 | 实际输入 Token | 冷 / 热态 TTFT (`s`) | Decode `r0 / r1` (`tok/s`) | TPOT (`ms`) | `accept_len` | `max_gap` (`ms`) | 峰值 HBM (`GiB`) / 余量 | 口令召回 & 重复 Bit-Exact |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`4K`** | `4,096` | `5.67` / **`2.61`** | `44.08` / **`43.99`** | `22.73` | `2.547` | `84.7` | `60.9` / `3.1 GiB` | `DELTA-04129` ✅ / Exact ✅ |
| **`16K`** | `16,000` | `16.01` / **`7.04`** | `42.44` / **`42.30`** | `23.64` | `2.404` | `93.3` | `62.5` / `1.5 GiB` | `BETA-16482` ✅ / Exact ✅ |
| **`32K`** | `32,000` | `24.93` / **`15.92`** | `39.93` / **`40.48`** | `24.70` | `2.276` | `95.0` | `62.5` / `1.5 GiB` | `GAMMA-32719` ✅ / Exact ✅ |
| **`48K`** | `48,000` | `23.80` / **`23.32`** | `40.72` / **`41.09`** | `24.34` | `2.349` | `90.1` | `62.6` / `1.4 GiB` | `ALPHA-48291` ✅ / Exact ✅ |
| **`64K`** | `63,500` | `39.84` / **`34.00`** | `40.98` / **`41.25`** | **`24.24`** | `2.438` | `92.6` | `62.6` / `1.4 GiB` | **`OMEGA-64937` ✅ / Exact ✅** (`+30.1%` vs 12-11 `K=32`) |

- **架构权衡收官**：相对 12-11 `W8A8 K=32`（`chunk=65536`, `64K TTFT 21.45 s / Decode 31.70 tok/s`），`Arm 5A-Full`（`W4A8 K=160`, `chunk=8192`）在 `4K/16K` TTFT 更快且全段 Decode 暴涨 `+30%–36%`，而在 `32K–64K` 上以 `8K` 分块（8 轮冷专家流式搬运）换取峰值 HBM 稳压在 `62.6 GiB` 兼容 `K=160` 常驻权重——把**常驻容量 vs 分块粒度**的权衡实机量化到了最后 1 GiB。

---

## 附录 A：供 ChatGPT 开展基础知识教学与“连续五层深挖”面试训练的索引（全 18 章终版）

可将本文档直接发给 ChatGPT，并按以下五层递进维度逐章开展教学与高压追问：
1. **Layer 1（宏观指标、物理屋顶线与全链路演进）**：
   - 从 Step 0 饼图、12-09 算子级双饼图、Prefill 拐点（$M^* \approx 613$）、12-14 裸金属带宽屋顶线（PCIe Gen4 H2D `25.67` / D2H `28.13` / 双卡 `50.60 GB/s`；鲲鹏 920 P0-1 24 核纯读 DDR4 `66.49–66.73 GB/s` vs D2 `60.5 / 57.5 GB/s/NUMA`［`91.0% / 86.5%`］；910B4 AI Core L2-Cold HBM `1,440–1,445 GB/s` / Cut #3 `1,333.7 GB/s`）与 12-23 All-Resident Oracle（`~22.72 ms` 非路由固定路径）出发，串联整条从 `52.85 s → 2.61 s`（TTFT）与 `15.6 → 46.35 tok/s`（`B=1`）/ `182.69 tok/s`（`B=8`）的系统演进账本。
2. **Layer 2（系统架构、并行选型与科学剪枝）**：
   - **负结果与剪枝**：为什么放弃 `aclrtHostRegister`（`107017` / `FOLL_WRITE` 100% COW）、`mbind`（`VM_PFNMAP` `-EFAULT`）、MoE AllReduce 重叠（`KT_OVERLAP_MOE_AR` 净负 ROI）、单卡默认 Strata（异构公开集 Tier 1 跌至 `6%–17%`）、Scheme 2 MXFP4 在线反量化（AIV 耗 `41–315 ms`）以及非均匀 $K_l$（仅 `+0.32 pp`）？
   - **架构权衡**：为什么四并行 148 波次中 `TP2` 统治 94.4% 聚合解码，而 `PP2` 在 Decode 慢 `-31%–39%` 却在 `16K` TTFT 追平 `+1.6%`？为什么 W4A8 五档消融证明“纯算子 ≈ 0%，核心是 HBM 容量倍增器”？为什么 `B=1` 推荐 `Arm 5A-Full`（MTP2）而 `B=4/8`（或尾延迟敏感）推荐 `Arm 5B-Full`（No-MTP）？
3. **Layer 3（微架构与底层算子源码：Ascend C + ARM64 NEON）**：
   - **Ascend C**：`mxfp4_fused_blk_nz` 的 181.1 KB UB 复用 + `TransDataTo5HD(rep=8)`；Prefill v5 裸 ACL D2D 与 Prefill v6 Split-Path（省 `2.01 GB/卡`）；Cut #1 纯 AIV `HcPre`（标量并行 Sinkhorn）；Cut #2 统一 `MAX_M=12` RoPE 修复；Cut #3 20-AIC `K_L0=512` `LoadDataWithTranspose + Mmad + Fixpipe` 与 `MIX_AIC_1_2` FFTS+ `~8 μs` 硬件地板 + 实网 `6.4%–9.9%` AIV I-cache miss；Cut #4A 单发射 BF16 Cube（`1,030 GB/s`, 0-ULP）与 Cut #4B 1-Block 融合路由掩码（`8.8×`, 0-ULP）。
   - **ARM64 & Quant**：`kt_host_copy.cpp` 的 `ldp/stnp` + `dmb ishst`；`gemv4` 为何选 4 行不选 8 行；`gemm2x2/2x3/2x4 / 1xM` 多 Token 共享权重微核；为何不用 QuaRot 而用逐专家 2-stage 解析 SSZ + `scale_bias = 8*sum(w*s)`；`KT_OVERLAP_SHARED_EXPERTS` 与 `KT_DSV4_FAST_GRAPH_META`。
4. **Layer 4（并发、操作系统、分布式死锁与异构建模）**：
   - Dekker `seq_cst` 活跃态免锁 `WorkerPool` + 50 ms 自旋导致 `kt-cpuinfer=128` 零预留核悬崖；`sglang#54303` 空闲合批为何绝不在 `tp_rank==0` 调 `is_fully_idle()`；`PP2` 双向微批 HCCL P2P 奇偶交错防死锁与 `SWA` 局部层号修复；`c128` 128 槽分页准入与 `B=4` MTP2 异步跨页停顿；P1-D 锁定 `ascend_dsv4_backend.py:1371` 布尔掩码 `nonzero` D2H 同步致 `load_batch` 占 `2.91 ms`；用 **Jensen 不等式**推导 `Σ p(m)·T(m)` 为何把预测误差砍半，以及 `Shared Overlap` 如何让 `2:4` 异构并行反超纯 NPU Oracle 并随并发右移 `2:4 → 1:5 → 0:6`。
5. **Layer 5（工程科学方法论、统计学与诚实边界）**：
   - 独立加载 ABBA 交错对照、McNemar 精确双侧检验（231 题 Non-Think & 198 题 GPQA Think High 64K & Arm 5-Full GPQA-NT）、零重叠 4 域泛化验证；清晰区分「已实机证实」「仅推断/未消融靶点」（如 `load_batch` `2.91 ms`、`B=4` 编译触发机制、离线备份不含镜像权重缓存）与「13 个上游/Fork PR（2 已合入 / 11 OPEN）vs 纯本地实验成果」的零误归属红线。

---

## 附录 B：高频深度架构追问与微内核设计论证（专题 Q&A）

### Q1：Prefill 写出 INT8 `FRACTAL_NZ` 权重到全局显存有必要吗？能否改成「分块转换 → 立刻消费」或单 Kernel Mix（AIV+AIC）融合？

- **一句话结论**：在 Ascend 910B（`dav-c220`）上，**无法跳过全局显存实现 UB 直喂 Cube**；退一步做「分块转换 → 立刻消费（Producer-Consumer）」在**技术上可行**，但**对降低 TTFT 性价比极低（瓶颈在 PCIe Gen4 物理墙而非 HBM 写/读或 GMM）**，其真正的工程价值在于**大幅压缩流式权重槽 HBM 占用（每卡可省 `2.6–5.6 GiB`）**，从而换取更大的常驻专家数 `K` 或 KV Cache（后续 Prefill v6 通过 Split-Path 仅分配 `96` 冷专家槽已实省 `2.01 GB/卡`）。
- **四层深度论证（全部对齐本仓源码与实测数据）**：
  1. **硬件通路硬约束**：910B 是物理分离式 AIC（Cube）+ AIV（Vector）架构（910B4-1 为 20 AIC + 40 AIV），AIV 私有 UB（192 KB）与 AIC 私有 L1/L0A/L0B 之间**无片上直连通路**；即使写成单个 Mix（AIV+AIC）AscendC 核并用 `CrossCoreSetFlag/WaitFlag` 细粒度同步，跨核数据交接仍必须经过 Global Memory（L2/HBM），只是靠小 workspace 争取在 L2 Cache 命中。
  2. **L2 Cache 行为的定量纠正**：在当前“整层转完再调 GMM”模式下，单层写出的 NZ 权重体量为 **TP1 `6.44 GB` / TP2 `3.22 GB`**，远超 910B 实测有效片上 L2 Cache（`~128–192 MiB`，16–33 倍），因此**当前整层模式几乎全部必然被驱逐到 HBM 再重读**；只有将消费粒度压到单 chunk `< ~80–100 MB`，L2 直传驻留才真正成立。
  3. **源码级算法依赖（阻止 K 维子块流水）**：查看 [mxfp4_fused_kernel.cpp](kt-kernel/tools/ascendc_mxfp4/mxfp4_fused_kernel.cpp) Phase 1，当前为了产出与常驻槽一致的 **W8A8 per-output-channel** 量化权重，必须扫完整条 `IN` 维（4096/2048）归约出整行 `rowAmax` 后才能计算 `inv = 127.0f / rowAmax` 并量化出首个 INT8 权重。因此**无法沿 K 维做 tile 级边转边算**，只能按 **Expert Chunk（或 N-strip）** 粒度流水（除非放弃 W8A8 改走 W4A16 在线反量化，但这会失去与常驻 W8A8 槽的格式统一）。
  4. **ROI 拆账（为何对 TTFT 几乎无提速价值）**：
     - **HBM 带宽 vs PCIe 带宽差 ~55×**：910B4 实测 HBM 读屋顶线 `1,440 GB/s` vs PCIe Gen4 `25.67 GB/s`。单层 NZ 权重一写一读在 HBM 上仅约 `4 ms`（TP2 192 专家）~ `10 ms`（TP1 256 专家），相对 PCIe H2D 下限（TP1 `133.35 ms` / TP2 192 专家 `~50 ms`）微不足道；
     - **GMM 占比极小且已被预排掩盖**：43 层 `dev_gmm_sum_ms` 在 TP2 `M=256..4096` 下仅 **`70.0–168.7 ms`**（Step 0 单卡 `235.6–380.9 ms`），而 Prefill v5 的 `KT_PREFILL_RING_DEPTH=4` 与 Prefill v6 的 Path A/B 重叠已打满等待窗；
     - **并发反向风险**：`mxfp4_fused_blk_nz` 用满全部 40 个 AIV 核时耗时 `131.45 ms`，仅比 PCIe 下限（`133.35 ms`）快 `1.4%`；若让 `npu_grouped_matmul` 与转换核同卡并发，极易因 AIV 争抢拖慢转换核反而变慢。

### Q2：Decode 优化中，ARM64 NEON MXFP4 微核为什么一次性读取 4 行权重（`gemv4`）而不用 8 行一块算？

- **一句话结论**：在单 token（`qlen=1`）Decode 下，**4 行**刚好落在 **“AArch64 32 寄存器零溢出 + 4 流硬件预取器甜点 + 打满鲲鹏 920 DDR4 实测屋顶线”** 的全局最优点；扩到 **8 行** 既无法减少任何 1 字节 DDR4 权重读取，又会触发寄存器溢出和 8 流访存争抢。
- **四层硬核依据（对齐 [moe.hpp](kt-kernel/operators/llamafile/moe.hpp) 源码与 P0-1 `STREAM` 实测）**：
  1. **AArch64 32 个 NEON 寄存器精确账本（硬上限）**：在 `kt_mxfp4_q8_0_gemv4_neon` 主循环中，为保证与 `ggml_vec_dot_mxfp4_q8_0` **0-ULP Bit-Exact**，每次循环展开 2 个 block，每行须保留 `s_0` 和 `s_1` **2 个** `float32x4_t` 累加器：
     - 常驻常量 `2` 个（`values` LUT + `m4b` 掩码）+ 复用激活 `6` 个（`y0_lo/hi`, `y1_lo/hi` + `dy0, dy1`）= 固定占 `8` 个；
     - **4 行**：累加器占 `4 × 2 = 8` 个 → 常驻共 **`16/32`**，留 **`16` 个**空闲寄存器给解包（`b0/b1`, `q_lo/hi`, `p0/p1`）与跨行指令重排（ILP），**零寄存器溢出**；
     - **8 行**：累加器占 `8 × 2 = 16` 个 → 常驻暴涨至 **`24/32`**（且触及 callee-saved `v8..v15` 压栈），仅剩 **`8` 个**临时寄存器，极易触发 **register spill 到栈内存**。
  2. **DDR4 带宽已经饱和（扩到 8 行对冷权重 0 带宽收益）**：单 token 激活 `Q8_0` 在 `H=4096` 仅 `~4.3 KB`早已 100% 驻留 64 KB L1D；P0-1 实测鲲鹏 920 24 核/NUMA 纯读屋顶线为 **`66.49–66.73 GB/s`**，而 4 行微核冷态已达 **`60.5 / 57.5 GB/s/NUMA`（91.0% / 86.5%）**。
  3. **8 条并发跨步流对硬件预取器、MSHR 与前端不友好**：8 条跨步权重流（`2,176 B/行`）+ 1 条激活流易超出鲲鹏 920（TSV110）硬件流预取器槽位与 L1D MSHR 上限。
  4. **寄存器预算的正确花法：向 Token 维扩展**：第 12 章共享权重微核（PR `ktransformers#2317`）在同样 32 寄存器预算内选择**压缩行数、扩展 Token 数**——`m_tok=2..4` 用 `gemm2x2/2x3/2x4`，`m_tok=5..8` 用 `gemm1xM`，跨 Token 复用同一份已加载/解包权重，直接削减 DDR4 读取总量（`r4_mtp` 提速 `1.25×–2.29×`、`B=4` 跃升 `+43.4%`）。

### Q3：为什么手写 Ascend C GEMV（Cut #3 / #4A）能打到 `96.2%` HBM 屋顶线，而单发射 `MIX_AIC_1_2` V6 反比 3 阶段纯核 `3ST V2` 慢？

- **三层硬件微架构答案（对齐第 14、17 章源码与实测）**：
  1. **为何 40-AIV 撞墙而 20-AIC Cube 打穿屋顶线**：虽然 40-AIV 裸 MTE2 读可达 `1,375.9 GB/s`（99.3%），但做 INT8 GEMV 时每字节都需 `Cast(int8→fp16)` + 向量归约，撞上 `PIPE_V` 计算墙止步 `896 GB/s`；改用 **Pure 20-AIC Cube `Mmad`** 后，利用 910B4 原生 `16×32×16` INT8 Cube（`8,192 MACs/cycle/core`，零 `Cast`），配合静态 20/20 满核切分（修复 CANN `16/20` 核不足）与 `K_L0=512`（16× 减少 `LoadDataWithTranspose`、4× 减少 `Mmad`），在 `wq_b` 上实测达到 **`1,333.7 GB/s`（96.2% Roofline）**。
  2. **为何单发射 `MIX_AIC_1_2` V6 比 3 个独立纯核 `3ST V2` 慢 `~3.1 μs/call`**：在 `w8a8_nz_gemv_cube_mix.cpp` 中即便把 AIV 动态量化 + AIC Cube + AIV 反量化融成 1 次内核发射并通过硬件 `FFTS+`（`CrossCoreSetFlag<0x0>/<0x2>`，同步仅 `~5–20 ns`）消除写放大，实测暴露 **`dav-c220` 的 `MIX_AIC_1_2` FFTS+ 硬件派发本身自带 `~8 μs` 固定地板**；因此小权重 GEMV 中纯核 3 阶段反更快。
  3. **如何进一步绕开两头代价（Cut #4A 的优雅解法）**：对于 BF16 `wqkv_a`，`dav-c220` 原生支持 `Fixpipe<bfloat16_t, float, F322BF16>`，可直接写成 **Pure 20-AIC 单发射核**（零 AIV、零 FFTS+、零中间 GM），实测 `1,029.6 GB/s` 且 0-ULP；而实网 43 层混跑时独立 `.so` 遭遇 `6.4%–9.9%` AIV I-cache miss 是独立门禁与实网增益差的主要来源。

### Q4：为什么不能直接套用 ModelSlim QuaRot 做 W4A8？五档消融为何证明 W4A8 是“HBM 容量倍增器”而非“算子加速器”？

- **原因一（为何淘汰 QuaRot 改用 2-Stage 解析 SSZ）**：QuaRot 依赖对残差流施加 Hadamard 旋转，要求**全部 256 个专家 + Attention + Shared Experts + Embed/LM Head 同步旋转**；在 CPU-NPU 异构卸载下，CPU 侧冷专家存为原生未旋转的 MXFP4 GGUF，无法与旋转后的激活对接。而逐专家独立的 **2-stage 解析 SSZ**（11 档细网格 MSE + 6 轮闭式最小二乘迭代 $s_{\text{LS}} = \sum W q / \sum q^2$）零耦合 CPU 冷专家与 W8A8 层，单层 `cos` 从 `0.97896` 提至 `0.98825`（`g128` 达 `0.99109`），最终在 GPQA Think High 64K 拿下 `176/198 = 88.89%`（McNemar `p=0.6072`）。
- **原因二（五档消融定量实锤“容量倍增器”）**：固定 `K=64` 从 `W8 freq` 切到 `W4 freq`（`B → C`），端到端收益仅 **B1 `+0.7%` / 稳态 B4 `+0.4%` / 稳态 B8 `+0.8%`**（单层 `bs=1` W4A8 GMM `4.32 ms` 甚至略慢于 W8A8 `3.93 ms`）；真正的跃升全部来自 W4A8 减半单专家显存后把常驻容量从 `K=64` 扩至 `K=160`（`C → E`，命中率 `51.9% → 84.0%–87.9%`），叠加热点排布（`A → B`）带来 **B1 `1.18×` / 稳态 B4 `1.72×` / 稳态 B8 `2.09×`**（真实混合并发 `b8_mix` 每层激活 `37.4/48` 个去重专家，故 `K=128→160` 仍能榨出 `+19.5%` 强收益）。

### Q5：为什么单流 `B=1` 下 CPU/NPU `2:4` 异构并行能反超纯 NPU Oracle（`+3.3%`），但并发升至 `B=4/8` 时最优点却右移至 `1:5 → 0:6`？

- **单流反超机制（`Shared Overlap=1`）**：在 `B=1` 下，串行纯 NPU Oracle 必须串行执行 `Shared Experts (3.00 ms) + 6 个 NPU 专家 (6.81 ms)`；而开启 `KT_OVERLAP_SHARED_EXPERTS=1` 后，NPU 主流把 `Shared Experts (3.07 ms) + 4 个 NPU 专家 (4.67 ms)` 打包放进并行段，与双路鲲鹏 96 核 DDR4 上运行的 `2 个 CPU 专家` 完全并行重叠（`cpu_exposed_wait` 仅 `0.20 ms`），同时还巧妙避开了 `m_npu = 4 → 5` 的 `+1.83 ms` GMM 阶跃，最终图内耗时 `31.696 ms` 反超串行纯 NPU Oracle `32.581 ms`（`+3.3%` 端到端）。
- **多并发右移机制（`2:4 → 1:5 → 0:6`）**：当并发从 `B=1 → B=4 → B=8` 增加时，给每 token 分担 `m` 个 CPU 专家意味着 CPU 每层实际要处理 `B × m` 次专家分配（真实混合并发下去重专家数接近线性膨胀），双路 DDR4 迅速饱和而 NPU Cube 算力随 `B` 摊薄启动开销；因此 W4A8 15 组实测证实最优 CPU 分担数严格右移：**`B=1 (2:4) → B=4 (1:5) → B=8 (0:6)`**（`B=8` 若沿用 `2:4` 反慢 `+31%–32%`）。

### Q6：为什么零重拟合 `Σ p(m)·T(m)` 模型能把延迟预测误差砍半，以及为什么双卡 `PP2` 在异构卸载下 Decode 慢于 `TP2` 却在 `16K` TTFT 追平？

- **Jensen 不等式解释 `Σ p(m)·T(m)`**：因为 CPU∥NPU 并行曲线 `T(m)` 在 `m=2` 处呈**下凸（convex）V 型谷底**（`m=0..2` 平坦、`m≥3` 陡升），按 Jensen 不等式 $\mathbb{E}[T(m)] = \sum_{m=0}^{6} p(m) T(m) > T(\mathbb{E}[m])$。仅用平均命中率查表会系统性低估落入高惩罚尾部 `m ≥ 3` 的层步（如 `TP1 K=72` 均值偏置达 `-1.275 ms`）；改用实测直方图加权后，在跨领域/跨 K/跨精度的 `N=104` 次运行上零重拟合即把 MAE 从 `0.643 ms` 砍半至 **`0.346 ms`（`r=0.9807`）**（注：使用该模型需输入路由直方图，不能直接盲测未知新请求）。
- **异构 `PP2` vs `TP2` 反直觉规律**：纯卡推理小批受 86 次 AllReduce 拖累，但异构卸载下关键路径是双路 CPU DDR4；`PP2` 为防自旋线程池抢核必须将 `PP0/PP1` 硬隔离在 `Socket 0 / Socket 1`（各 48 核），导致单微批（`B=1/2/4`）任意时刻**只有半台 CPU 与一半 DDR4 通道干活**（Decode 慢 `-31%–39%`），`B=8 (4+4)` 虽填满两级流水线仍因专家批大小减半（复用减半）慢于 `TP2`；而到 **`16K` 多块预填（`Chunk 0 + Chunk 1`）**时，`PP1` 跑 `Chunk 0` 后 22 层与 `PP0` 跑 `Chunk 1` 前 21 层实现双 PCIe 真并行，TTFT（`11.83 s`）追平 `TP2`（`11.64 s`, `+1.6%`）。

### Q7：P1-D 拆出的图外 `2.91 ms`（`load_batch`）根因是什么？为什么说它还不能算“已兑现提速”？

- **源码级根因**：P1-D 在 `Arm 5B-Full`（`B=1`）上以 `0.001 ms` 残差闭环证明：图外全部 `2.96 ms` 中 **`NPUGraphRunner.load_batch()` 独占 `2.913 ms`（`98.4%`）**，采样（`0.020 ms`）与 HTTP/SSE（`+0.031 ms`）可忽略。根本症结在于 `ascend_dsv4_backend.py:1371` 的 `positions_last[should_compress]` 触发了布尔掩码 `nonzero` 强制 D2H 同步，把 Host 线程拖停 `22.3 ms` 彻底打断 `event_loop_overlap`，随后在主 `forward_stream` 串行发射约 25 个图外 eager 页表/压缩元数据算子。
- **诚实工程边界**：虽然理论上将 `nonzero` 替换为无同步静态掩码或把页表更新并入静态图/独立异步流具备回收 `~2.5–2.9 ms/tok` 的清晰空间，但交机前未实施移除该区段的实机消融实验，因此在面试中必须明确表述为**“已精确定位到源码行的下一阶段高确定性优化靶点，而非已兑现收益”**。
