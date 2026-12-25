# taishan 阶段成果与证据边界

更新：2026-12-25（北京时间，**TaiShan 项目收官终版**）。本页汇总已产生的结果，供研究复盘和上游沟通使用；计划中的基准与优化不列为成果。当前执行状态见[研究状态](RESEARCH_STATUS.md)，全量资料汇编见[面试原始资料全书](../PROJECT1_INTERVIEW_SOURCEBOOK.md)。

## 硬件物理屋顶线实测锚点（TaiShan：双路鲲鹏 920 + 2× Ascend 910B4-1）

- **主机 DDR4 屋顶线（[P0-1 STREAM](2026-12-07-taishan-p0-closing/stream-result.txt)）**：单 NUMA 24 核 `STREAM Triad = 54.7–55.3 GB/s`、纯读 **`66.5–66.7 GB/s`**（4 NUMA 合计 `~266 GB/s`），Decode D2 `gateup / down` 达实测纯读屋顶线的 **`91.0% / 86.5%`**。
- **PCIe Gen4 ×16 & NPU HBM 屋顶线（[裸金属 PCIe & HBM 基准](2026-12-14-taishan-pcie-bandwidth/REVIEW.md)）**：`lspci` 核实 `16 GT/s ×16`（`MPS=256 B / MRRS=512 B`）；单卡锁页大块 H2D **`25.67 GB/s`**（峰 `26.03`）、D2H **`28.13 GB/s`**、双向 **`48.3–50.1 GB/s`**；双卡并发 H2D **`50.60 GB/s`**（`99.4%` 线性扩展，TP2 半层 `68.2 ms`）、D2H **`54.88 GB/s`**；NPU AI Core 计算侧 L2-Cold HBM 纯读 **`1,440–1,445 GB/s`**（峰 `1,459 GB/s`，AIC W8A8 `512 MiB` 与 AIV `1 GiB` 一致，双卡 `~2.89 TB/s`）、AIV STREAM Triad **`1,141–1,147 GB/s`**、SDMA D2D `655 GB/s`（`1.31 TB/s` 读写）、片上 L2-Hot **`2,154 GB/s`**；据此实锤单卡 Prefill v4 达实测裸 PCIe H2D 屋顶线的 **`95.6%`**。

## 总览：TaiShan 单机（2× Ascend 910B4-1 64 GiB + 双路鲲鹏 920 128 核）全链路性能演进表

| 阶段与配置 | 冻结 `4K → 1000` TTFT | `B=1` Decode（`1K / 4K`） | 并发吞吐（`B=2 / B=3 / B=4 / B=8 / B=16`） | 正确性与关键边界 |
| :--- | :---: | :---: | :---: | :--- |
| **初始单卡基线**（2026-11-08，`TP1/K32`） | `~52.9 s`（流式前）/ `~20.1 s`（初始流式） | `~15.6 tok/s` | 未支持并发 | 初始部署基线（`8192` 上下文） |
| **单卡全栈合体**（Prefill v4 + Decode D1+D2，`TP1/K32`） | **`9.69 s`（`20.10→9.69 s`, −51.8%）** | **`1K/4K` `22.40 / 21.43 tok/s`**（`4K` TPOT `58.95→46.67 ms` −20.8%；稳态 `22.2–23.2`） | `B=8 (K28)` `55.6 agg_dec` | 24/24 请求 **100% Bit-Exact**；微基准：Layer 0 搬运达 PCIe Gen4 95.8%、CPU 核冷态达 24 核实测纯读 DDR4 屋顶线 **91.0% / 86.5%**（`66.5 GB/s/NUMA`，理论峰值 `64.5% / 61.3%`）；HBM 省 370 MB |
| **双卡定版候选**（`TP2 / K64 / kt-cpuinfer=96 / KT_SKIP_R1_ZERO_ADD=1`） | **`5.70–5.97 s`（3.4×）** | **`23.45 / 23.31 tok/s`**（32K `22.95`） | `B=4 52.4` / `B=8 71.1–72.9`（`20ms` 攒批 TTFT `6.28–6.79s`）/ **`B=16 88.3 agg_dec`** | 108 题公开集质量通过（`GSM8K 95.8%`, `GPQA 82.5%`, `LongBench 59.7%`）；32K 余量 `4.6 GiB/卡` |
| **双卡 + 原生 `mtp.0` 自适应投机解码（P0-4 单实例闭环）**（`{"1":[2], "2":[2], "3":[0], "4":[0]}`，`bs=[1,2,3,4]`） | `5.69–6.25 s` | **`28.57 / 27.81 tok/s`**（`s400 28.27 / 28.15`，`+19%–22%` vs OFF） | 同实例实测：**`B=2 41.50`**（+33.5% vs OFF）/ **`B=3 43.29`**（热态 `S=1/2` 另测 `47.9/48.1`）/ **`B=4 51.68`**（`S=0` 保住 `98.6%` OFF） | 单容器全程 **`graphF=0`**，`B=1 1K/4K` 100% Bit-Exact 复现 `mtp2_a`；跨模式贪心分叉保留说明；峰值 HBM `57,340 MiB`（余量 `~8.0 GiB/卡`） |
| **双卡极速终版（`K=64 + MTP2` + 12-09 三连发 + `dyn_guard` + Prefill v5）**（`{"1..4":[2], "8":[0]}`, `thresh=640`, `skip_K64+Ring4`） | **`4.60 s`**（`1K 4.39 s / r1 4.15 s`，`M=512 CPU 2.82 s`；较初版 **11.5×**） | **`32.87 / 32.69 tok/s`**（**`4K s400 33.46–33.94`**，TPOT `29.7–30.6 ms`） | **`B=2 50.94`** / **`B=3 63.76`** / **`B=4 71.45–73.20`**（TPOT `51.9 ms`, `e2e 60.4`）/ **`B=8 77.1–79.3`**（`e2e 66.50`, TTFT `5.07 s`） | Decode 栈全程 100% Bit-Exact、0 额外 HBM、`graphF=0`；上下文适用 `≤24K`；原生 `dyn_guard` 彻底消除混部缓存驱逐 |
| **双卡长上下文终版（`TP2 / K=32 + MTP2` + 全栈 + Prefill v5）**（`ctx=131072, chunk=65536, max_total=147456`） | **`5.33 s`**（`1K 4.74 s`, `16K 7.58 s`, `32K 11.84 s`, `48K 16.02 s`, **`64K 21.45 s`**） | **`31.76 / 30.24 tok/s`**（`s400 32.01 / 31.55`；**`32K 30.85` / `48K 30.24` / `64K 31.70`**） | **`B=4 63.06`**（TPOT `59.4 ms`）/ **`B=8 67.01`**（`e2e 58.39`）/ **`B=4×8K` 稳态 `srv_dec 63.20`**（TTFT `10.46 s`） | **实机打通 `64K` + `MTP2`**，全程 `graphF=0`；`48K` 余 `5.6 GiB/卡`、`64K` 余 `1.4 GiB/卡`；`B=4×8K`（`4/4`）与 `48K / 64K` 大海捞针口令 **100% 精准召回** |
| **双卡 W4A8-SSZ 终极全栈（`Arm 5A/5B-Full`：磁盘缓存 + Prefill v6 + Ascend C 五连刀 Cut #1–#4B + MTP2）**（12-21～25 终验） | **`4K 2.61–2.93 s`**（`16K 7.04 s` / `32K 15.92 s` / `48K 23.32 s` / **`64K 34.00 s`**） | **ABBA `B=1`：`42.0–44.9 tok/s`**（短输出峰 **`46.35`**，`64K` **`41.25 tok/s`**）；No-MTP **`30.7–31.1 tok/s`** | `B=2 83.9–86.1` / `B=4`（No-MTP **`100` 零停顿**；MTP2 稳态 `126–144` 有跨页编译停顿）/ **`B=8` No-MTP `168–182.7` (`e2e 129–135`)** | **全量质量与精度闭环**：GPQA Think High 64K **`176/198 = 88.89%`**（超官方 `87.4%`）、HMMT 闭合 **`28/28 = 100%`**；Arm 5-Full vs Arm 4 `16/16` Bit-Exact、GPQA-NT `143/198 = 72.22%` (`p=0.3438`)；`4K–64K` `10/10` 口令召回 & `5/5` Bit-Exact；`graphF=0` |
| **单卡 TP1 W4A8-SSZ 满血终版（`K=72` + Prefill v6 + Cut #1–#4B + RoPE `M=9..12` 修复）**（12-22 & 12-24） | **`4K 6.535 s`**（`4.65×` vs CPU 预填 `30.39 s`；`1K 6.657 s`） | **`30.44 / 30.12 tok/s`**（`1K / 4K→1000`；`K=80` 原生算子 `30.5K` 稳态 `27.66`） | `K=80` 原生算子：`B=4 81–85` / **`B=8 125–132`**（r0 峰 `147.9`） | 根治短输入 `M=9..12` 复读（0 复读、17/18 top-1 精确、6/6 Sanity、3/3 Bit-Exact）；`K=72` 享 `899K` KV 池，NPU 5 全程零占用 |

## 2026-12-16 至 2026-12-25 收官阶段成果总览（Ascend C 五连刀 + 四并行 148 波次 + W4A8-SSZ + 异构建模 + 全部 P0/P1-D 闭环）

1. **开源贡献核实（截至 2026-12-25）**：共提交 13 个 PR + 1 个 RFC，其中 **2 个已合并上游**——[KT #2257](https://github.com/kvcache-ai/ktransformers/pull/2257)（11-06，147 GB 社区 MXFP4 权重文档）与 **[KT #2296](https://github.com/kvcache-ai/ktransformers/pull/2296)（12-14 合并，Decode D1+D2 原生 ACL 回调与 ARM64 NEON MXFP4 核心代码）**；其余 11 个 PR（`ktransformers#2291/#2292/#2308/#2317/#2368`、`sglang#50675/#54303/#54421/#57063`、`Pan-Boyi/sglang#4/#5`）保持 `OPEN`。经 12-24 查重，SGLang W4A8 `_process_scale`（`#46270`）及 PP2 SWA/HCCL（`#30844`/`#44476`/`main`）上游已有对应修复，未提重复 PR。
2. **Ascend C 五连刀与四并行 148 波次矩阵（12-16～17 & 12-22）**：自研 Cut #1（`HcPre AIV` `3.10×`）、Cut #2（`RoPE` 去重 + 融合 AIV `3.42×`）、Cut #3（20-AIC Cube W8A8 GEMV **`1,333.7 GB/s`, 96.2% Roofline**）、Cut #4A（20-AIC BF16 Cube `wqkv_a` `1,030 GB/s`, 0-ULP）、Cut #4B（1-Block 融合路由掩码 AIV `8.8×`, 0-ULP）；[双卡四并行 148 波次矩阵](2026-12-17-taishan-dual-card-4way-matrix/REVIEW.md)实证 `TP2` 包揽 94.4% 聚合解码与 100% 长输出 E2E，`PP2` 仅在 `>=16K` 多块预填追平 TTFT（`+1.6%`）但 Decode 因单 Socket 气泡慢 `-31%–39%`。
3. **官方高敏长思考精度闭环（12-20～22）**：[W8A8 Think High 64K 终评](2026-12-20-taishan-think-high-eval/REVIEW.md) GPQA-Diamond `173/198 = 87.37%` 精确持平官方 `87.4%`；[W4A8-SSZ 方案与 231 题评测](2026-12-21-taishan-4bit-resident-w4a8/REVIEW.md) + [W4A8 极限加速与 64K 长 CoT 评测](2026-12-21-taishan-w4a8-speed/REVIEW.md)实现 GPQA Think High 64K **`176/198 = 88.89%`**（McNemar `p=0.6072`，总耗时减半 `5.51h → 2.53h`）、HMMT 闭合 **`28/28 = 100%`**（严格 `\boxed{}` `96.43%`），零尾部复读。
4. **受控 NPU Oracle 与 CPU/NPU 异构均衡规律（12-23～24）**：[All-Resident Oracle](2026-12-23-taishan-all-resident-oracle/REVIEW.md) 确立无 MTP 纯 NPU 基线 `27.4–28.6 tok/s`（+Ascend C `30.3–31.3 tok/s`）；[单卡 W8A8 均衡曲线](2026-12-23-taishan-cpu-npu-balance/REVIEW.md) 发现 `Shared Overlap=1` 下 **`2:4` 异构并行（`28.58 tok/s`）反超纯 NPU Oracle（`27.66 tok/s`）`+3.3%`**、910B4 `GroupedMatmul` `4→5` 存在 `+1.83 ms` 硬件波次跃变、KT 框架税精确为 `1.11 ms` 图内；[W4A8 15 组并发分流](2026-12-24-taishan-w4a8-balance/REVIEW-R3.md) 证实最优点随并发右移：`B1 (2:4) → B4 (1:5) → B8 (0:6)`。
5. **交机前全部 P0 + P1-D 收尾闭环（12-24～25）**：
   - [TP1 W4A8 RoPE `M=9..12` 修复](2026-12-24-taishan-tp1-rope-fix/REVIEW.md)：定位旧 `.so` `MAX_M=8` 契约失配，切统一 `tp2.so` 后 0 复读、`4K→1000` TTFT `30.39 → 6.54 s`（`4.65×`）、Decode `30.12–30.44 tok/s`。
   - [P0-A 双卡终版确定性与四轮 ABBA](2026-12-24-taishan-tp2-p0a-final/REVIEW.md)：`Arm 5-Full` vs `Arm 4` `16/16` Bit-Exact、GPQA-NT `143/198 = 72.22%`（`p=0.3438`）；四轮 ABBA 明确 `B=1` 选 MTP2（`42–45 tok/s`, `+36%–45%`, 0 卡顿）、`B=4/8` 选 No-MTP（零停顿、`B=8 168–171` 胜 `149–153`、KV 池 `2.87×`）。
   - [P0-C 4 域热点泛化与五档因果消融](2026-12-25-taishan-p0c-generalization-ablation/REVIEW.md)：40 条 0% 重叠真实请求（`code/math/chat/zh_long`）验证 `K=160` 鲁棒泛化（`89.7/86.6/83.5/77.9%`）；零重拟合 `Σ p(m)·T(m)` 在 `N=104` 次运行（`22%–92%` 命中）上将 MAE 从 `0.643` 砍半至 **`0.346 ms`（`r=0.9807`）**；五档消融实锤 **纯 W4A8 算子 ≈ 0%（`+0.4%–0.8%`）**，W4A8 核心价值是 HBM 容量倍增（`K64→160` 带来 B1 `+7.8%` / B4 `+40.8%` / B8 `+66.8%`）。
   - [P1-D 图外 3ms 拆解 + `Arm 5A-Full` 4K–64K](2026-12-25-taishan-p1d-longctx-oob/REVIEW.md)：残差 `0.001 ms` 锁定 `NPUGraphRunner.load_batch()` 独占 **`2.91 ms`（`98.4%` 图外开销）** 与 `ascend_dsv4_backend.py:1371` 同步 `nonzero` D2H；`Arm 5A-Full` 单容器通吃 `4K–64K`（**`64K 41.25 tok/s`, `+30.1%` vs 12-11 `K=32`**，10/10 口令召回、5/5 Bit-Exact、0 卡顿、峰值 HBM `62.6 GiB`）。

## 2026-12-11 晚间：双卡长上下文档实机闭环（`TP2 / K=32 + MTP2` 通吃 `1K–64K`）

完整数据见 [TP2/K=32 长上下文报告](2026-12-11-taishan-tp2-k32-longctx/REVIEW.md)（`tp2-k32-longctx-20261211-192524`）：将 `--kt-num-gpu-experts` 从 `64` 调整为 `32` 后释放 **`15.98 GiB/卡`** HBM（空载 `38.5 GiB`、留出 `25.5 GiB/卡` 运行余量），在保留 `MTP2` 与全套 Dec 9–10 优化栈前提下，实机跑通 `16K / 32K / 48K / 64K` 全阶梯（`64K` 解码 `31.70 tok/s`、TTFT `21.45 s`、HBM `62.6 GiB` 余 `1.4 GiB/卡`、`48K/64K` 嵌入式口令 `ALPHA-48291` / `OMEGA-64937` 均 100% 精准命中）以及 `B=4 × 8K`（单轮 `32K` 合批 TTFT `10.46 s`、稳态 `srv_dec 63.20 tok/s`、`4/4` 口令命中），而 `B=1` 短文仅较 `K=64` 慢 `3.4%–5.7%`（`31.76 / s400 31.55 tok/s`）。

## 2026-12-10 晚间：Priority 1–3 全栈终版集成、MoE AllReduce 重叠边界与 Prefill v5（Skip-K64 + 裸 ACL D2D + Ring4）

1. **全栈合体终版（[Priority 1 报告](2026-12-10-taishan-unified-stack-v1/REVIEW.md)）**：合体 `Shared Overlap + NEON Small-Batch MXFP4 + Fast Graph Meta + 原生 dyn_guard + 30ms ZMQ 攒批 + Prefill 阈值 640`，单一容器内 `B=1` 稳态 `32.87 / 33.46 tok/s`（Bit-Exact）、`B=2/3/4` 全开 MTP2 达 **`50.94 / 63.76 / 71.45–73.20 tok/s`**、`B=8` 自动切 `S=0` 达 **`77.08–79.09 tok/s`**、`M=512` CPU 预填 **`2.82 s`**，`B=8+4K` 混部零常驻覆写。
2. **MoE `HCCL AllReduce` 与 CPU MoE 重叠（[Priority 2 报告](2026-12-10-taishan-moe-ar-overlap/REVIEW.md)）**：实机验证无锁 `/dev/shm` 双 rank 回调重叠 43 层 AllReduce 机制可行，但新增回调 + Rank 1 跨 Socket 自旋与 H2D 开销抵消约 3 ms 收益（`B=1 4K +0.07%`、`B=8 −2.66%`），明确生产保持 `KT_OVERLAP_MOE_AR=0`。
3. **Prefill v5（[Priority 3 报告](2026-12-10-taishan-prefill-v5/REVIEW.md)）**：跳过已常驻的 `K=64` 专家（`kt_copy_pool_copy_layer_tp_indexed` 仅搬运/反量化 192 专家）+ 裸 `acl.rt.memcpy_async(D2D)` HBM 直拷（消除 PyTorch `FRACTAL_NZ` 切片 `+700 ms` 开销）+ `RING_DEPTH=4` 预排 H2D，将 `1K / 4K / 7K / B=4 / B=8` TTFT 全线再压 **`−20.2% ~ −24.5%`**（**`4.39 / 4.60 / 5.18 / 4.58 / 5.07 s`**），`B=8 e2e` 刷新至 **`66.26 tok/s`（`r1 66.50`）**。

## 2026-12-07 至 2026-12-10：4 项 P0 收官补洞全量实机闭环

完整数据、原始日志与温控审计见 [P0 收官补洞报告](2026-12-07-taishan-p0-closing/REVIEW.md)：

1. **鲲鹏 920 `STREAM` + 纯读 DDR4 屋顶线锚定（P0-1，[`stream-result.txt`](2026-12-07-taishan-p0-closing/stream-result.txt)）**：单 NUMA 24 核（对齐 `kt-cpuinfer=96`）实测 `STREAM Triad = 54.71–55.27 GB/s`、纯读 `Read-Only = 66.49–66.73 GB/s`（理论 DDR4-2933×4 通道 `93.86 GB/s`）；据此修正并精确锚定 Decode D2 `gateup / down`（`60.5 / 57.5 GB/s/NUMA`）为实测纯读屋顶线的 **`91.0% / 86.5%`**（均值 `92.7% / 88.1%`），且 24→32 核纯读仅升 `+8.0%`、NUMA 2 `>=` NUMA 0 排除通道硬件劣化。
2. **3C 混合流量注入后降速因果实锤（P0-3，`p0-3c-dyn-ab-20261210`）**：同热态容器、严格非重叠 `post_pure_b8`（`tok 150..310`）三态对比证实：`dyn_off`（静态 `0..63`）注入前后持平 `59.7 → 59.6 tok/s`；`dyn_always`（`KT_DYNAMIC_RESIDENT=1`）无注入自然漂移 `74.3 → 71.2 tok/s`（`−4.1%`），`+1K/+4K` 注入覆写 `resident_digest` 后跌至 `63.8 / 62.7 tok/s`（`−14.7% / −16.1%`）；`dyn_protect`（高并发解码期间禁止单条新 prefill 覆写全局常驻槽）恢复至 **`71.65 / 71.56 tok/s`**，实锤 **`~11–12%`** 的多并发缓存驱逐负外部性并可零硬件成本消除（同时降低 `4K` 注入停顿 `−671 ms`）。
3. **2A ZMQ 微攒批 `B < target_bs=16` 与交错到达边界（P0-2，`p0-2a-zmq-sens-20261210`）**：锁定 `target_bs=16`（强制等满窗口），`B=1` 最坏白等 `20.13 ms`（占 TTFT `0.37%`）；`B=4`（`5/10/20 ms`）与 `B=8` 同时突发及 `2 ms` 交错（跨度 `14 ms < 20 ms`）在 `20 ms` 下均 100% 合批，TTFT 降 **`−43.8% ~ −47.7%`**、`e2e` 升 **`+15.8% ~ +25.0%`**；`5 ms` 交错（跨度 `35 ms > 20 ms`）明确标定窗口不足边界，并发现拆批尾批越小常驻槽覆写退化越重（`72.0 → 64.5 tok/s`），需与 P0-3 守卫联合部署。
4. **3A 自适应推荐配置 `B=1..4` 单实例实机闭环（P0-4，`p0-3a-adaptive-final-20261210`）**：实测 `B=3` 拐点（`S=0: 42.76` vs 热态 `S=1/2: 47.90 / 48.06 tok/s`，异步跨 C128 页存在首轮编译毛刺），并在单容器内 100% 实机验收 `{"1":[2], "2":[2], "3":[0], "4":[0]}`：全档 `B=1..4` 实测 `28.57/27.81`、`41.50`、`43.29`、`51.68 tok/s`，全程 `graphF=0`、`B=1` 100% Bit-Exact。

## 2026-12-01 下午至傍晚：Step 3 全部四项架构门禁闭环（3A 原生 `mtp.0` 正式验收 + 3B EP2 紧凑路由 + 2C 非 CPU 拆解 + 3C 混合流量干扰）

完整证据见 [Step 3 探针报告](2026-12-01-taishan-step3-probes/REVIEW.md)（`step3-probes-20261201-124200 / 131800`）、[3A 正式验收报告](2026-12-01-taishan-3a-mtp-acceptance/REVIEW.md)（`mtp3a-formal-20261201-135030`）与 [3C 混合流量报告](2026-12-01-taishan-3c-mixed-traffic/REVIEW.md)（`mixed3c-20261201-153500`）：

1. **3A 原生 `mtp.0` 投机解码正式验收（7 阶段零插桩：`off_a → mtp1_a → mtp1_b → off_b` + `mtp1_w → mtp2_a → mtp3_a`）**：
   - **上游缺陷定位与修复**：在 `create_kt_config_from_server_args` 增加 `in_speculative_scope` 保护（使 1 层 `mtp.0` 全部 256 个 W8A8 专家直驻双卡 NPU，`+3.62–3.87 GiB/卡`），并修复 `DeepseekV4ForCausalLM.hf_to_sglang_mapper` 遗漏 `mtp.0.* → model.decoder.*` 与 `mtp.0.head → model.shared_head.head` 的 `compressed-tensors` 忽略列表缺陷。
   - **同口径 `B=1` 冻结 `1K/4K→1000` 净收益**：单步 `mtp1` ABBA 稳定提速 **`+14.89% / +11.02%`**（TPOT `42.64/42.90 → 37.12/38.65 ms`，Decode `26.95 / 25.88 tok/s`，`accept_len 1.832 / 1.792`）；**`mtp2`（`num_steps=2`）为 `B=1` 最佳甜点**（`1K/4K` Decode **`26.97 / 26.80 tok/s`**，**`4K s400 = 27.58 tok/s` `+18.04%`**，`accept_len 2.217 / 2.310`）；`mtp3` 跨过拐点回落（`4K` 反慢 `−2.74%`）。
   - **等价性与 `B=4` 边界**：同模式跨独立加载 100% Bit-Exact；跨模式在冻结 `1K/4K` 贪心解码中存在分叉（首个分叉位于 `1024@36`、`4096@9`，6 阶段固定历史 top-5 logprob 逐位一致且均落在近距 top-3 候选，跨模式贪心分叉根因暂保留为待定，不宣称跨模式逐位等价）；`B=4 4×1024→512` 下即使经过 160-token 跨页预热，`mtp1/2/3` 聚合解码仍退化至 `33.7–31.1 vs 52.44 tok/s`（−35.6% 至 −40.8%），明确高并发需自动回退至 `steps=0`。
2. **3B EP2 32K 本地紧凑路由**：Stage 0 单层 `M=31540` 下 `npu_moe_init_routing_v2(active_expert_range)` 将 GMM 从 `39.73` 压至 `34.15 ms`（−14.0%，`r0_r1_byte_exact=True, cos=0.999995`）；Stage 1 同热态 32K ABBA 将 TTFT 从 `11.821` 降至 **`11.632 s`（−188.8 ms / −1.60%）**，16K 降 `173.1 ms`。因不改变 EP2 解码弱于 TP2 的结论，仅作机制归档。
3. **2C TP2 Decode 非 CPU 段细粒度打点与 `sglang #40673` 定界**：`B=1/4/8` 下 `NPUGraph` 设备耗时 `dev_replay_ms` 占 TPOT 的 **`92.0% / 95.3% / 96.9%`**，Graph 外主机间隙仅 **`3.47 / 3.57 / 3.66 ms`**，定界上游 `#40673` 元数据融合理论上限约 **`1.5–2.5 ms`**（`B=8` 约 `1.5%–2.2%`）；Graph 内非 CPU 残差恒定在 **`~27.6–33.6 ms`**，CPU MoE 随 `B` 线性增至 **`81.4 ms`（`B=8` 占 `68.8%`）**。
4. **3C 混合流量干扰实测（`B=4/8` 稳态解码注入 `1K/4K/8K`）**：全混合形状预热后，无注入最大 ITL 仅 `201–241 ms`，注入单条 `1K / 4K / 8K` 请求即引发所有在途解码请求 **`5.59–6.71 s` 硬冻结**（`23×–33×`，几乎等于新请求 TTFT）。单次注入 256-tok 窗口表观 P95/P99 为 `111–167 ms / 161–296 ms`（连续到达流量的真实 P99 与注入后降速归因均保留为待对照边界）。

## 2026-12-01 上午：Step 2 轻量机制探针闭环——`B=8` 单轮 `[8]` 合批（TTFT 6.79 s / e2e 63.51 tok/s）、锁页 SVM 落页实锤与 CPU MoE `qlen=12` 交叉点

完整证据见[第二步探针报告](2026-12-01-taishan-step2-probes/REVIEW.md)（`step2-probes-20261201-v1`）：

1. **同热态容器 `[1, 7]` vs `[8]` 合批与窗口扫描（探针 2A）**：在保持 `--chunked-prefill-size 8192` 不变的同一热态 `TP2/K64/kt-cpuinfer=96` 容器内，通过空闲态 `20 ms` ZMQ 微攒批（凑齐目标即退）两轮均合出单次 `#new-seq: 8, #new-token: 8192`（流转轮数 `2 → 1`，实际入口等待 `1.53–1.81 ms`）：`8×1024→512` 中位 TTFT 从纯热态 `[1, 7]` **`12.38 s` 降至 `6.79 s`（−45.2%，首轮关闭窗口含 `M=7169` 首次编译为 `18.52 s`）**，`e2e` 从 `56.61` 升至 **`63.51 tok/s`（+12.2%）**；服务端实测 `B=1` 空闲入口等待约 `20.15 ms`（客户端 `n=2` 为 `5.845 s vs 5.763 s`，不足以分辨 `20 ms` 端到端差值；`+41.3%` 来自 `64`-token 短输出窗口扫描，单列报告）。
2. **锁页缓冲精确物理落页审计（探针 2A）**：按 `pf['w13'][0/1]`、`pf['w2'][0/1]` 精确虚拟地址核查 `maps`/`numa_maps` 与 `SYS_move_pages`（`syscall 239`），证实 `aclrtMallocHost` 映射自 `/dev/davinci_manager`（`rw-s` 驱动共享 VMA，`512/512` 页返回 `-14 = -EFAULT`），用户态 `mbind()` 不适用；Rank 1 奇层拷贝（`~119 ms/层`）被设备侧流水线掩盖，43 层 `prefetch_wait` 总和仅 `112–121 ms`（较 Rank 0 多 `28–55 ms`），正式结案 `mbind` 假设。
3. **`kt-kernel` CPU MoE `qlen=1..16` 交叉点（探针 2B，`qlen` 指单次 MoE 调用的 token 行数，投机校验步亦会增加行数）**：8 层真实 MXFP4 GGUF（`27.36 GB`）ABBA 独立子进程对测 35/35 组合 **100.0% Bit-Exact**；真实并发 Zipf（`r2`）与均匀路由（`r1`）交叉点均为 **`qlen = 12`**（`qlen=8` 打平 `64.34 vs 64.11 ms`；`qlen=1..4` `forward_one` 快 `1.23×–2.39×`；`qlen=16` `forward_many` 快 `1.125×` 省 `14.04 ms`），高重合 MTP（`r4`）因单专家仅 `855 KB/NUMA << 32 MB L3`（已命中 L3）且 `forward_many` 缺方向 2 NEON 快核 + 硬编码 `m_block=256`（`up_gate` 仅 2 任务/专家），全程 `forward_one` 快 `1.41×–2.20×`。确认现网 `group_min_len = 10` 无需下调。
4. **边界声明**：`20 ms` ZMQ 微攒批基于空闲态触发（`last_batch` 为空），在途解码期间新到达请求的交错合批策略仍需在第三步混合流量下单独评估；并发 `B=8` 在 Ascend NPU 上因批归约浮点非结合律存在跨轮长文本分叉（相同配置 `0 ms` 两轮中位前 `50` token 一致）。

## 2026-12-01 凌晨：双卡候选正式升级至 `TP2 / K64 / kt-cpuinfer=96 / KT_SKIP_R1_ZERO_ADD=1`（ABBA + `B=16` 88.3 tok/s + 32K 回归 + 108 题质量闭环）

完整证据见[定版验收报告](2026-12-01-taishan-tp2-c96-finalization/REVIEW.md)（`tp2-c96-final-20261201-v1`，7 个容器阶段全绿）：

1. **ABBA 交错复验与冷/热形状机制实锤**：固定 `KT_SKIP_R1_ZERO_ADD=1`，`c80_a → c96_a → c96_b → c80_b` 四次加载 `1K/4K→1000` 100% Bit-Exact，`c96` 正反配对均快于 `c80`（`B=8 agg_dec` 均值 `67.88 vs 66.27 tok/s`，`srv_dec` `69.21 vs 67.67 tok/s`）。`c96_b` 次波复现相同 `[1, 7]` 热形状时，`B=8` 中位 TTFT 从首波 `25.79 s` 直降至 **`11.55 s`**（`e2e` 升至 **`57.84 tok/s`**），证实此前单波次 ~26 s TTFT 中约 14 s 来自首次 Eager 新形状编译。
2. **`B=16` 反超硬隔离 `DP2`**：在同 `mf=0.84` 下设置 `max_total_tokens=294912`（`c128=2304 >= 16` 页）并捕获 `bs=[1,2,4,8,16]`（`graphF=0`），同 16 条异构 `1024→512` 波次达到 **`66.72 e2e / 88.30 agg_dec / 89.36 srv_dec tok/s`**（峰值 HBM `63,522/63,465 MiB`，留 `~2.0 GiB/卡` 余量），全面击败硬隔离 `DP2`（`55.79 / 72.56 / 78.43 tok/s`，`+19.6% / +21.7%`）。
3. **32K 容量回归与 108 题公开集质量门禁**：`31540→1000` 总耗时降至 **`56.41 s`**、稳态 `s400` 升至 **`22.95 tok/s`**（峰值 HBM `60,847/60,783 MiB`）；108 题确定性评测（`GSM8K-48` `95.83%` vs 单卡 `97.92%`、`GPQA-Diamond-40` `82.50%` vs `77.50%`、`LongBench-QA-20` F1 `59.66%` vs `61.59%` 且 `15/20` 逐位一致）确认无系统性精度退化。
4. **边界声明**：公开集质量门禁为 108 题固定分层抽样子集，不等同于全量榜单评测；`32K` 容量池与 `B=16` 高并发池分属不同 `--max-total-tokens` 预算，不可外推为 `16×32K` 同跑。

## 2026-11-30 晚：双卡全拓扑实机横评（TP2 / EP2 / 硬隔离 DP2）与 `kt-cpuinfer` 80–128 拐点结论

在同源全栈底座（`Prefill v4 + Decode D1+D2`）上完成双卡备选拓扑与 CPU 线程预算的单变量补齐：

1. **Attention TP2 + MoE EP2（[报告](2026-11-30-taishan-dual-card-ep2/REVIEW.md)）**：同 `K=64`（每卡 32 互斥完整专家）、`kt-cpuinfer=80`、`--moe-a2a-backend none`。Stage 0 单层 `M=64/16384` 相对单卡 L2 仅 `0.28%`（优于 TP2 的 `1.53%`），4K 固定历史相对 TP1/TP2 均 `4/4` top-1 一致；但 32K 总耗时 `61.40 vs 57.81 s`、`s400 21.41 vs 22.27 tok/s`，`B=1/2/4/8` 解码全线小幅慢于 `TP2/K64`（`B=8` `e2e 45.42 vs 46.49`、`agg_dec 61.60 vs 63.54`）。实测证实 32K 下 `weight=0` 占位路由带来 `dev_gmm +490 ms` 抵消了 `convert_exec -450 ms` 优势。
2. **硬隔离双 Socket DP2 双副本（[报告](2026-11-30-taishan-dual-card-dp2/REVIEW.md)）**：`r0`（NPU 2 + `--cpuset-cpus=0-63` + `KT_NUMA_NODES=0,1`）与 `r1`（NPU 5 + `--cpuset-cpus=64-127` + `KT_NUMA_NODES=2,3`）经内核审计零 CPU 核重叠、`99.998%/95.3%` 私有权重落本地 Socket，彻底消除 2026-11-08 `0.18×` 双实例崩塌。在 `B=2` 击败全部拓扑（`e2e 24.63 vs TP2 21.48` `+14.7%`，TTFT `10.58 vs 16.20 s` `-34.7%`）；在 `B=4/8` 仍不及 `TP2/K64`（`B=8` `40.45 / 59.54` vs `46.49 / 63.54`，受限于每卡 `K=28` 与 2× 预填总搬运）；探索性 **`B=16`** 达到 **`55.79 e2e / 72.56 agg_dec / 78.43 srv_sum tok/s`**（4.6 GiB/卡余量）。
3. **同拓扑 `kt-cpuinfer` 80 / 96 / 112 / 128 扫描（[报告](2026-11-30-taishan-tp2-cpuinfer-sweep/REVIEW.md)）**：固定 `TP2/K64/mf=0.84`，四档 `1K & 4K→1000` 100% Bit-Exact、0 绑核告警。**`kt-cpuinfer=96`（每池 24 核、留 8 核/节点）为实测峰值**（`1K/4K s400 = 23.47/23.55 tok/s`，`B=8` `47.81 e2e / 65.34 agg_dec / 69.85 srv_dec tok/s`，`psi=0.25%`）；`112` 轻度回落；**`128`（0 预留核）触发自旋抢占悬崖**，`1K/4K s400` 跌至 `1.69/1.72 tok/s`（`-92.8%`）、`B=8` 跌至 `11.25 tok/s`（`psi=2.60%`）。
4. **边界声明**：以上三项均每档单次独立启动/单轮波次；EP2 未测试 `AllToAll` 丢弃非本卡 token 路径；`TP2/K64` 尚未测试 `B=16` 与 `kt-cpuinfer=96` 下的 32K 复验；完整任务质量仍未独立验收。

## 2026-11-30：双卡 TP2 全栈阶段性验收（Step 0–2c）与 `TP2/K64/kt-cpuinfer=80` 候选归档

完整复核见[双卡 TP2 阶段性验收报告](2026-11-30-taishan-dual-card-tp2-milestone/REVIEW.md)。本阶段在 TaiShan（128 物理核 = 4 NUMA × 32 核 + 2× 910B4-1 64 GiB）上完成 Step 0 → Step 0b → Step 1 → Step 2a → Step 2b → Step 2c 全链路实测，将 **`TP2 / EP1 / DP1 / K64 / kt-cpuinfer=80`**（`COPY_THREADS=20, CHUNK=16, mem_frac=0.84`）冻结为当前证据最完整的双卡部署候选（生产默认仍需按目标负载验收）：

1. **算子与单层门禁（[Step 0](2026-11-29-taishan-dual-card-prefill/runs/dual-prefill-20261129-221723-step0-hccl-timeout-fix/summary.json) / [Step 0b](2026-11-30-taishan-dual-card-tp2-step0b/runs/dual-tp2-20261130-step0b-v1/summary.json)）**：
   - 新增 TP2 `I=1024` 融合 AscendC 核（`mxfp4_fused_blk_nz_v3_in1024`）与 16B 对齐跨步 STNP 拷贝（`kt_copy_pool_copy_layer_tp`）；`I=2048` 零回归 8/8 逐字节一致，TP2 `w13/s13` 4/4 逐字节一致，GMM 两 rank 归约后逐字节一致（相对单卡 L2 差 `1.53%`，相对 FP32 误差 `2.87%` 略优于单卡 `2.98%`）。
   - 单层转换耗时：`COPY_THREADS=24` 为 `241.32 → 148.46 ms`（`1.63×`），`COPY_THREADS=20` 为 `163.89 ms`（staging `84.13 ms` + convert `81.41 ms`）；隔离 SYS HCCL `[1,4096]` ×90 Graph 为 `4.57 ms`（`50.8 μs/次`）。
2. **单请求短/中长度与可观测性（[Step 1](2026-11-30-taishan-dual-card-tp2-step1/runs/dual-tp2-20261130-step1-v2/tp2k64-summary.json) / [Step 2a](2026-11-30-taishan-dual-card-tp2-step2a/runs/dual-tp2-20261130-step2a-v1/summary.json)）**：
   - 加固 TP2 fail-fast 异常处理（禁止集合通信前后静默单 rank 回退），固定 `TP2/K64/mf=0.84` 下三组单变量对照（`kt-cpuinfer=80`、`kt-cpuinfer=88`、跳过 rank 1 零加法）4/4 流式请求 **100% Bit-Exact**（`output_ids`、43 层 `resident_digest` 与 20-tok `logprob` 全零差异）。
   - 三次独立启动热态 1K/4K TTFT 为 `5.34–7.97 s` / `5.86–8.00 s`（`5.34/5.86 s` 为实测快点，复现性受权重搬运/转换跨启动波动影响）；末层掩码发布实测仅 `44–53 ms`。单次启动单变量对照显示 `kt-cpuinfer 80→88` 降 TPOT `−0.567~−0.984 ms`（`s400` 达 `23.41 tok/s`）。Step 1 探索性 `K80 (mf=0.88)` 热态 `1024/4096→1000` 稳态 `steady_200` 为 `23.83/23.43 tok/s`（首条冷预热为 `35.33 s`，因 `mem_frac` 不同且单次加载，不单独归因于 `K`）。
3. **32K 单请求容量与同版本对照（[Step 2b](2026-11-30-taishan-dual-card-tp2-step2b/runs/dual-tp2-20261130-step2b-v1/summary.json)）**：
   - `TP2/K64/kt-cpuinfer=80` 与 `TP1/K28/kt-cpuinfer=96` 均通过 `full=73728 / swa=36864` 池门禁与单块 43 层 streaming；`31540→1000` 总耗时 **`57.81 vs 60.83 s`（1.05×）**、稳态 `s400` **`22.27 vs 22.23 tok/s`**（基本持平）。
   - 双卡核心价值在于保住 `K=64` 且 32K 在途峰值 HBM 每卡保留约 **`4.6 GiB`** 余量（`60,849/60,785 MiB`），而单卡 `K=28` 最紧一次在途采样已达 `65,510 MiB`（仅剩 **`26 MiB`**）。
   - 4K 跨 TP 固定历史 4 位置 **`4/4` top-1 一致**，但 top-5 重合 `4–5/5`、logprob 差 `0.0024–0.2744`；带外 NUMA 采样发现 Rank 1 匿名大页约 98% 落在 Socket 0（`N0/N1`）。
4. **1K 输入 `B=8` 并发与 `c128` 准入证据（[Step 2c v2](2026-11-30-taishan-dual-card-tp2-step2c/runs/dual-tp2-20261130-step2c-v2/tp2k64_conc.container.log) / [v3](2026-11-30-taishan-dual-card-tp2-step2c/runs/dual-tp2-20261130-step2c-v3/summary.json)）**：
   - 证实 DeepSeek-V4 `c128` 压缩 KV 池按 128 槽分页分配：`c128=192`（1 页）在 `B=2` 耗尽，调至 `c128=1152`（9 页 ≥ 8）后 `B=1/2/4/8` 全部 100% 命中 NPU Graph；单卡默认 `K=32` 仅 2 页（`c128=281`）无法承载 `B>=4`，须退至 `K=28`。
   - `B=8`（每条 `1024→512`，单轮正式波次）双卡 `K=64` vs 单卡 `K=28`：端到端 **`46.49 vs 40.01 tok/s`（+16.2%）**、客户端聚合解码 **`63.54 vs 55.57 tok/s`（+14.3%）**、服务端解码日志中位数 **`67.80 vs 59.55 tok/s`**（单列）、中位 TTFT **`26.67 vs 30.84 s`**、在途每卡余量约 **`9.2 GiB`** vs `4.6 GiB`。
5. **证据边界声明**：
   - 32K 单请求与 1K `B=8` 并发严格分开；**`32K + B=8` 同时运行、`B=16`、DDR4 是否唯一瓶颈、双卡是否存在固定吞吐上限、`kt-cpuinfer=128` 同拓扑净效应以及完整任务质量基准均缺少实测**。
   - 归档统一写作 `kt-cpuinfer=96 / 80`（非 `c96 / c80`），明确区分 TaiShan 的 **128 物理核**、KT 推理线程预算与 DeepSeek-V4 的 `c128` 压缩 KV 池。

## 2026-11-28：Prefill v4 + Decode D1+D2 全栈合体与方向 3 Strata v2 通用在线驻留（TTFT 2.08×，长解码稳态 24.6 tok/s / 非换入步 25.0–25.3 tok/s）

1. **Prefill v4（[报告](2026-11-28-taishan-prefill-v4-numa/REVIEW.md)）**：Direct-Contiguous-`FRACTAL_NZ` AscendC 核 + `chunk=8` 提前 H2D + NUMA 分离 ARM64 `STNP` 常驻拷贝线程池。52/52 请求 100% Bit-Exact，单层 `406.0 → 139.5 ms`（PCIe Gen4 屋顶线 95.8%），1K/4K/7K TTFT `~20.1s → 9.84–10.84s`（~2.0×），HBM 少 `370–990 MB`。
2. **Decode D1+D2（[D2 报告](2026-11-28-taishan-decode-d2-neon-mxfp4/REVIEW.md)）**：纯 C++ `aclrtLaunchCallback` NPU Graph 回调（43/43 层零 GIL）+ ARM64 NEON 4 行 `MXFP4×Q8_0` 微内核 + `m_block=8` 原子量化 `gateup` + 屋顶线预取 `down`（达 Kunpeng 920 DDR4 屋顶线 96%–100%）+ 无锁 16 路并行 NEON `merge`。24/24 请求 100% Bit-Exact，`1024/4096→1000` TPOT `58.43/59.56 → 47.77/48.18 ms`（稳态 `22.0–22.5 tok/s`）。
3. **全栈合体终测（[合体报告](2026-11-28-taishan-fullstack-v4-d1d2/REVIEW.md)）**：`base0/opt0/opt1` 24/24 请求 100% Bit-Exact（`base1` 因温控服务暂停按规则优雅中止），`STNP` 消除预填 L2/L3 污染释放「1+1>2」协同：`1024/4096→1000` TTFT **`9.45 / 9.69 s`（2.08× / 2.07×）**、TPOT **`44.64 / 46.67 ms`（稳态 `22.2–23.2 tok/s`）**、总耗时 **−29.8% / −28.7%**、HBM 省 **370 MB**。
4. **方向 3 Strata v2 通用在线热专家驻留（[D3 报告](2026-11-28-taishan-decode-d3-strata/REVIEW.md)）**：基于 `kt-kernel` 原生无锁路由计数（`+0.061 ms/tok`）与流序零同步原子 CPU mask 发布 + 加载期 24 GiB 连续锁页主机 LRU 池（0 字节 HBM 预占）+ 防抖动真实成本准入，完成 4 阶段 ABBA（20 正式请求 + 8/8 短功能，111/111 证据 SHA、8/8 源码 SHA）。在全栈合体之上零 Profile 泛化：
   - Cold Req 1（未知英文代码 `unseen_code_1024`）TTFT 仅增 `+2.76 s`（一次性建 staging），`tok 400+` 已反超基线（`40.67 ms / 24.59 tok/s`）；
   - 所有 Natural Warm 负载（冻结 1K、冻结 4K、未知中文长分析主题切换、4K→2K 长解码）正反配对全线净提速且总耗时净减少；
   - `4096→2000` NPU 命中率 **`28.83% → 54.55%`（+25.7 pp）**，0-miss 层 **16.8×**，全请求 TPOT **`45.17 → 42.51 ms`（`23.53 tok/s`）**，`tok 1000..2000` **`40.63 ms`（`24.61 tok/s`）**，非换入步突破 **`39.55–40.25 ms`（`24.85–25.29 tok/s`）**，总耗时再省 **−4.87 s**。
   - **边界透明与公开数据集核验（[Strata v3 报告](2026-11-28-taishan-decode-d3-strata-v3/REVIEW.md)）**：v3 通过 NUMA Node 1 锁页隔离与 numpy 视图提交将 Req 2–5 TTFT 差值压至 `+0.09~+0.21 s`、`commit_enqueue_ms` 压低 6.7×；但在真实异构公开数据集（`Arena-Hard v2.0` 英文编程 / 中文数学、`LongBench qasper`）1K 输出上，跨任务 Tier 1 命中率降至 `6%–17%`（83%–94% 走冷转换），仅与基线打平（`+0.4%~+0.8%`）或在基线高命中负载（45.2%）上净慢 `−1.9%`。因此单卡生产默认推荐 **Prefill v4 + Decode D1+D2 全栈合体**，单卡 `K=32` Strata 定位为长解码（≥2K）/ 窄领域 `opt-in` 选项。

## 2026-11-26：单卡32K容量及公开负载比较

[结果报告](2026-11-26-taishan-tutorial-benchmark/REVIEW.md)核验两批18正式/6预热、18000逐token事件、149项远端文件及4项部署源码SHA。短输入至8K沿用公开主要参数；16K/32K用K28、mf0.775、SWA0.5、总池73728解决本机SWA准入不足，实际full73728/SWA36864，31540输入+1000输出单请求通过。16K/32K首正文约21.35/24.26秒、decode9.34/8.49 token/s，32K请求后HBM约59.98GiB，非峰值。

本机801至31540输入的首正文比公开A3表高19%–23%，decode为约43%–53%。软件、CPU/NUMA、同机负载和长档参数差异保留，不能解释为纯NPU代际差距或全表相同参数复现；不证明65536最大上下文或独立任务质量。各长请求43层streaming成功，无运行期回退，清理通过。失败轮次、静态预算复算和两次检查脚本误报均单独归档，未启动新实验。

## 2026-11-25：单卡streaming prefill同机收益与代价

[单卡结果报告](2026-11-25-taishan-prefill-streaming/REVIEW.md)完成36正式+12预热的独立核验。相同TP1/EP1/K32、冻结输入与64输出，4K TTFT从52.85降至19.75秒、7K从91.85降至20.11秒，分别2.68/4.57倍；1K从13.73增至19.57秒。实际逐层streaming而非静默回退得到确认，这为长提示加速提供了同硬件证据。

纯streaming后的长输入decode比普通路径低约17%–21%，动态驻留+侧流仅部分恢复；请求后整卡HBM约48.7→59.7GiB。不能将该路径当作所有长度、所有输出预算的默认优化，也不构成更大模型容量成绩。原始输出IDs、3072事件、66项远端证据与2个部署源码SHA通过；无正文异常，六条短功能均正确，完整质量未验收。实验已清理，原服务保持停止，没有启动后续实验。

## 2026-11-25：双卡性能与7168输入容量点

追加更正：下述DP0约17 tok/s记录的正文只有 `This`，512 token计数与正常展开回答不相称，现标为输出完整性异常，不作为可用回答的加速成果。原始计数和汇总保留；具体token生成或输出原因尚未确定，见[报告更正](2026-11-25-taishan-performance/REVIEW.md)。

[性能回读](2026-11-25-taishan-performance/REVIEW.md)完成48条请求核验，其中36条正式。注意力TP2/MoE EP2短负载约15.5 tok/s，TPOT约64.4–64.6ms；注意力TP1/DP2/MoE EP2 graph中位约11.4 tok/s、87–88ms，相对eager约4.2倍。792输入的DP0存在约17 tok/s记录，同时输出与DP1不同，不能用合并中位数掩盖，也不将其认定为稳定峰值。

两种拓扑在1024/4096/7168输入、固定64输出下均约83–87 prefill tok/s，7k TTFT约83秒；DP没有明显prefill收益且每卡多占约3.2–3.4GiB HBM。资源为请求后快照，不能当作峰值或更大模型容量上限。实际输入IDs、每token事件及服务端prefill区间、81项远端证据和4个部署源码哈希通过独立核验。先完成的16条请求跨profiler失败复用，每提示3次、每配置单次加载，结论为探索性性能。

本轮补上了服务端prefill墙钟区间和7168输入+64输出的有界证据；仍未测纯NPU prefill核时间、最大上下文、并发、持续吞吐或更大模型。Profiler停止触发107020后暂缓，未完成算子时间线。实验容器全部清理、原服务保持停止，没有自动开始下一轮。

以下章节保留各自日期的历史证据边界；较早“未测prefill”等描述只代表当时。

## 2026-11-24：TP2/K64 已跑通，扩容未改善 decode

[本轮结果](2026-11-24-taishan-tp2-expert64/REVIEW.md)验证了 43 层、两个 rank 的 K64 实际专家驻留、CPU executor 仅 rank 0、eager 和 decode 图短功能，以及 18 条同输入/固定 512 输出的正式请求。客户端 decode 中位数：TP1/K32 为 15.041/15.021、TP2/K32 为 15.948/15.827、TP2/K64 为 15.760/15.582 token/s（对应实际输入 144/792 token）。K64 相对 TP2/K32 的 TTFT 缩短 7.5%–9.3%，但 decode 慢 1.2%–1.5%，每卡 HBM 约 42.8 GiB，比 K32 多 16.16 GiB。

证据贡献是 K64 的兼容性、驻留和短负载对照，不是扩大专家数的普遍加速证明。TP1 基线跨中断复用，三次重复不能替代独立启动；跨配置文本及路由不同，完整数值/独立质量仍未验收。61 项当前与 21 项来源证据哈希核验通过，原始逐次结果可复算；所有实验容器已停止，原服务保持停服，退出码 137 的优雅关闭限制仍存在。

## 1. 可复现的单卡部署与短请求验收

[2026-11-04 部署报告](2026-11-04-taishan-deepseek-v4-flash/README.md)记录了双路鲲鹏 920、单张 910B4-1、KT CPU MXFP4 专家与 SGLang NPU W8A8 路径的固定提交、镜像摘要、模型来源、启动参数和验收记录。服务在单请求、8192 token 配置下完成图捕获、健康检查、结构化聊天与 SSE `[DONE]`。客户端三条短请求的耗时是功能验收观察值，不能当作 TTFT、tokens/s、稳定吞吐或模型准确率成绩。报告没有覆盖并发或长上下文。

## 2. 逐层 MXFP4 CPU 专家权重与上游文档

[社区发布记录](2026-11-04-taishan-deepseek-v4-flash/community-release/README.md)确认 43 个 GGUF 合计 147,169,763,520 字节，完成所有层、专家和投影的打包字节/缩放比较及上游 bit-exact 验证；发布文件的远端大小与 SHA-256 已核对。权重在 [ModelScope](https://modelscope.cn/models/kmon03f/DeepSeek-V4-Flash-KT-MXFP4-CPU-Experts) 提供，对应 [KT 文档 PR #2257](https://github.com/kvcache-ai/ktransformers/pull/2257) 于 2026-11-06 合并。贡献是可验证的专家权重发布、来源记录与文档入口；不声称新量化算法，也不代表 W8A8 检查点、长上下文或性能已获普遍验证。

## 3. 专家路由覆盖与搬运成本的有界证据

[2026-11-07 专家缓存研究](2026-11-07-taishan-expert-cache-study/README.md)在第二张卡的独立 SGLang 进程上采集 20 条受控请求，离线比较每层 32 个常驻专家的放置策略。测试段中，固定前 32 个的路由覆盖率为 12.87%，按历史热度固定 32 个为 39.65%；动态 LRU/EWMA 更高，但各需约 8 万次换入。单专家约 24 MiB 的主存到 NPU 搬运微基准，普通内存中位 3.661 ms，锁页内存中位 1.206 ms。

这组结果只证明所采请求的路由分布和独立搬运成本。请求数少、输出多在 96 token 上限截断；动态策略只做离线回放，未包含完整服务换入成本，也没有任何候选策略的端到端 decode 加速数据。它提供后续静态放置 A/B 的假设，尚不足以修改默认参数。

## 4. 一个模型跨两张 910B 的 TP=2 短时运行

2026-11-11 的[TP=2/EP=1 隔离候选](2026-11-10-taishan-tp2/REVIEW.md)通过了两 rank 的 HCCL 求和、eager 三条短请求、两 rank 的 decode 图捕获及图模式三条短请求。现有 SGLang 分支原本显式拒绝 NPU + KT 的 TP≠1；候选只显式放行本配置并增加分片诊断，沿用已有 rank 0 CPU wrapper 和 NPU 中间维度分片路径。自动 KV/indexer 容量曾触发 OOM，设置 `--max-total-tokens 16384` 后加载与短请求通过；图模式每卡设备 HBM 约 26.5 GiB。

贡献是固定环境下的兼容性验证、运行参数与失败复现，未证明新 TP 算法、数值等价或端到端加速。三项输出仅为 `巴黎`、`42`、`READY`，不足以代表系统准确率。实验已停止，原单卡服务恢复及短请求通过；退出阶段仍有信号处理堆栈与退出码 137。小体积[验收摘要](2026-11-10-taishan-tp2/acceptance-summary.json)保留门槛、身份和原始证据哈希。

## 其他已有结果与尚未取得的结果

2026-11-11 的[TP=1/TP=2 速度对照](2026-11-11-taishan-tp-speed/REVIEW.md)固定 32 个 NPU 常驻专家、96 CPU 线程、总缓存上限 16384，采用 ABBA 四次独立启动、144/792 输入和固定 512 输出，完成 24 条正式请求及 20 项短任务检查。TP2 的 decode 中位数分别为 15.845/15.724 tok/s，较 TP1 的 15.329/15.381 高 3.37%/2.23%；请求总时长减少 2.87%/1.55%，TTFT 无改善。12 个请求配对均较快，但跨 TP 的生成文本不同，且两组启动的收益幅度不同；因此只记录这组同输入同长度负载的小幅观察提升，不声称数值等价或普遍加速。原服务已恢复，全部实验容器停止。

2026-11-08 的[首轮单卡基线](2026-11-08-taishan-single-card-baseline/REVIEW.md)补上了现有配置下三种合成输入长度的客户端 TTFT、请求级 decode 速度、短时资源快照与正确性门槛：正式九次请求全部正常结束；TTFT 随输入长度显著增长，decode 速度在三组约 15.6 tok/s。该结果是短时顺序请求观察，不是持续吞吐或服务端 prefill 分项。

[双卡双实例对照](2026-11-08-taishan-dual-instance/REVIEW.md)用同一条 149-token、249-token 输出请求比较两条同时到达的服务容量。单实例排队三对的合计吞吐中位 13.55 tok/s；两张卡各一实例三对的合计吞吐中位 2.44 tok/s，降至 0.180 倍。所有输出一致，两卡图捕获路径可用；第二实例已停止，原服务健康。该负结果提示共享 CPU/内存或运行时资源争用，但没有细粒度数据确定根因，也不代表 TP/EP 性能。

[分层诊断](2026-11-08-taishan-dual-instance-diagnosis/REVIEW.md)补充了机制证据：第二实例仅加载时原实例保持约 15.57 tok/s，第二实例单独约 15.88 tok/s，只有两者同时执行才均降至约 1.25 tok/s；停止后原实例恢复约 15.69 tok/s。并发阶段 CPU PSI 约 90%，主机没有观察到活跃换页。KT 的绑核和自旋等待实现与 CPU 线程争用推断一致，但尚未通过改变线程预算的对照独立验证。

[第二实例 32 线程干预](2026-11-08-taishan-dual-instance-thread-budget/RESULT.md)形成了负结果：两实例并发时 CPU PSI 从 96+96 配置的约 90% 降至 96+32 配置的约 30%，但同协议的 128-token 合计吞吐只从 2.26 升到 2.35 tok/s，严重退化仍在。两次均只有一对正式并发请求，且跨日期、重启，3.9% 差异不构成稳定性能收益。两实例实际线程数为 158 和 94，尚需验证重叠绑核与 NUMA/内存带宽。热保护期间两卡最高 61°C/60°C，未复现高温故障，但高温根因尚未查明。双实例系列已[结项](2026-11-08-taishan-dual-instance-thread-budget/CLOSEOUT.md)，不继续排队实验。

仍没有服务端单独 prefill 时间和持续吞吐；没有单实例内部多请求执行或长上下文验收；TP=2/EP=1 有本轮有限负载的功能与速度观察，尚无数值等价、普遍性能或其他 TP/EP 配置结论。线程预算干预没有确认双实例退化的具体机制，也没有 NUMA 或专家放置参数的端到端配对收益；没有新版 SGLang 在这套 910B 环境下的回归结论。这些缺口的实验门槛见[研究计划](RESEARCH_PLAN.md)。
