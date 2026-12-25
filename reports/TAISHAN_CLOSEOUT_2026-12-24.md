# TaiShan 上的 KTransformers 项目复盘与交机前实验安排

> **2026-12-25 收官更新**：下文建议的全部 P0 及轻量 P1-D 实机实验已 **100% 完成并通过本地 SHA-256 校验**，NPU 2 & 5 已清理空闲。新增终验报告：
> - [W4A8 15/15 并发分流终验 REVIEW-R3.md](2026-12-24-taishan-w4a8-balance/REVIEW-R3.md)
> - [单卡 TP1 W4A8 满血终版与 RoPE `M=9..12` 修复 REVIEW.md](2026-12-24-taishan-tp1-rope-fix/REVIEW.md)
> - [P0-A 双卡 Arm 5-Full 确定性、GPQA-198 质量与四轮 ABBA REVIEW.md](2026-12-24-taishan-tp2-p0a-final/REVIEW.md)
> - [P0-C 4 域未见热点泛化、零重拟合 `Σ p(m)·T(m)` 模型与五档因果消融 REVIEW.md](2026-12-25-taishan-p0c-generalization-ablation/REVIEW.md)
> - [P1-D 单请求图外 3ms 黑盒拆解 + `Arm 5A-Full` 4K–64K 长上下文收官 REVIEW.md](2026-12-25-taishan-p1d-longctx-oob/REVIEW.md)
> - 总文档 [PROJECT1_INTERVIEW_SOURCEBOOK.md](../PROJECT1_INTERVIEW_SOURCEBOOK.md)、[RESEARCH_OUTCOMES.md](RESEARCH_OUTCOMES.md)、[RESEARCH_STATUS.md](RESEARCH_STATUS.md) 均已同步更新至 2026-12-25 收官终版。

**截至 2026-12-24，北京时间。建议结束新功能开发，把剩余机时留给最终配置的复现、质量和并发验证。** 按 12 月 31 日失去访问权安排，12 月 29 日前跑完关键测量，30 日只复核、备份和处理失败。下文的排期和验收标准是建议，尚未启动新实验。

这一阶段最值得保留的结论是，双路鲲鹏可以分担部分专家计算。单流中，把更多专家搬到 NPU 的收益会变小。多请求并发时，4 位常驻专家能释放更多容量，减少 CPU 工作量。**应同时报告等待首字的时间、生成阶段的速度和整个任务的完成时间。** 三种指标选出的配置可能不同。

## 一、三个月的工作脉络

按本机材料区分两个阶段。9 月至 10 月是整机和推理平台建设，DeepSeek-V4-Flash 与 KT 专项可追溯至 10 月 31 日。当前仓库 `main` 截至 `2b4925f6`，第一父链中 `jss-tobeo` 的提交从 11 月 4 日开始，11 月 50 个、12 月 34 个。`reports/` 有 74 个日期目录，包括 12 月 23–24 日尚未提交的三组资料。目录数不等于成功实验数。

| 时间 | 做了什么 | 哪个结果改变了下一步 |
| --- | --- | --- |
| 9 月至 10 月 | 在 310P 上做 Qwen、RAG 端到端验证与部署整理。10 月迁移到双 910B4，复查内存、驱动与双卡可用性 | 后续基线固定在 TaiShan 200、双路鲲鹏 920、128 物理核、4 NUMA、512 GB 内存、两张 64 GiB 910B4-1。前期平台材料单列于文末 |
| 10/31–11/04 | [固定来源下载、转换与单卡验收](2026-11-04-taishan-deepseek-v4-flash/README.md)，打通 SGLang 图推理和流式接口 | 每层 256 位专家中 32 个在 NPU，余下 224 个由 CPU 承载。[发布并核验](2026-11-04-taishan-deepseek-v4-flash/community-release/README.md) 43 个 MXFP4 GGUF，合计 147.17 GB，发布包 59 个文件大小和哈希一致 |
| 11/07–11/25 | 专家热点、双实例干扰、[恢复与温控](2026-11-10-taishan-recovery/README.md)、TP2、EP2 与数值定位 | [固定历史探针](2026-11-12-taishan-tp-correctness/REVIEW.md)同 TP 下 eager 和 graph 各 72 个位置一致，跨 TP 有 5 个 top-1 分歧。[早期 DP0](2026-11-25-taishan-performance/REVIEW.md) 有计数 512、正文仅一个词的异常，不能当成有效吞吐 |
| 11/25–11/28 | [流式预填](2026-11-25-taishan-prefill-streaming/REVIEW.md)把单卡 4K 首字从 52.85 s 降到 19.75 s。[Step 0](2026-11-27-taishan-step0-critical-path/REVIEW.md)发现该阶段 93% 以上耗在传输和格式转换，解码则有独立的 CPU 计算和回调成本 | Prefill 走 Direct-NZ、异步 H2D、NUMA 拷贝。Decode 走原生 C++ 回调、线程池与 Arm NEON。两条线各自做正反序对照 |
| 11/29–12/01 | 双卡拓扑、[线程预算](2026-11-30-taishan-tp2-cpuinfer-sweep/REVIEW.md)、[108 题与容量回归](2026-12-01-taishan-tp2-c96-finalization/REVIEW.md) | TP2 K64 在 96 线程时 4K 稳态 23.55 tok/s，开满 128 线程时仅 1.72。需给调度、通信、回调留核。B16 和 32K 通过的是两套内存配置 |
| 12/01–12/11 | [MTP 接受率和并发](2026-12-01-taishan-3a-mtp-acceptance/REVIEW.md)、[混合流量](2026-12-01-taishan-3c-mixed-traffic/REVIEW.md)、共享专家重叠、小批 NEON、图元数据、[统一栈](2026-12-10-taishan-unified-stack-v1/REVIEW.md)和 [Prefill v5](2026-12-10-taishan-prefill-v5/REVIEW.md) | 早期 B4 投机显著退化，优化后 B4 热态可到 71.45 聚合 tok/s。W8 TP2 K64 单流 1K/4K→1000 为 32.87/32.69 tok/s。另一个 [K32 长上下文配置](2026-12-11-taishan-tp2-k32-longctx/REVIEW.md)跑通 63,500→512，首字 21.45 s，解码 31.70 tok/s |
| 12/14–12/17 | [总线与显存带宽](2026-12-14-taishan-pcie-bandwidth/REVIEW.md)、[预填时间线](2026-12-15-taishan-prefill-timeline/REVIEW.md)、Ascend C 的 HcPre、RoPE、GEMV 和[四种并行方式](2026-12-17-taishan-dual-card-4way-matrix/REVIEW.md) | W8、无 MTP，148 个正式波次。36 个常规形状中 TP2 有 34 个聚合解码第一，12 个长输出形状端到端均第一。EP2 赢了 20 个首字。DP2 适合隔离，PP2 的单微批会让一侧 CPU 空等。这个排序仅适用于该轮 |
| 12/20–12/22 | [W8 质量基线](2026-12-20-taishan-think-high-eval/REVIEW.md)、[W4A8-SSZ 常驻专家](2026-12-21-taishan-4bit-resident-w4a8/REVIEW.md)、[Prefill v6、MTP2 与 Cut #4A/#4B](2026-12-21-taishan-w4a8-speed/REVIEW.md) | 双卡常驻 K64 扩至 K160。单卡 K80 也跑通 30,552 输入，解码 27.66 tok/s。W4 只描述常驻专家权重，CPU 和预填冷专家路径仍有不同精度 |
| 12/23–12/24 | [强制全命中](2026-12-23-taishan-all-resident-oracle/REVIEW.md)、[W8 分流](2026-12-23-taishan-cpu-npu-balance/REVIEW.md)、[W4 分流与自然路由](2026-12-24-taishan-w4a8-balance/REVIEW-R2.md) | 确认在当前重叠方式下，单流最快的测点仍有 CPU 参与。今天完成了 13/15 组，两个并发组待处理 |

## 二、哪些结果值得作为项目结论

### 1. 两条证据最完整的单卡优化

两轮都采用基线、优化、优化、基线四次独立加载，比较各自轮内数据。输入、输出均为 token 数。

| 4,096→1,000 | 同轮基线 | 优化后 | 正确性证据 |
| --- | ---: | ---: | --- |
| [Prefill v4](2026-11-28-taishan-prefill-v4-numa/REVIEW.md) 首字 | 19.904 s | **10.266 s，下降 48.4%** | 52/52 条长请求输出 ID 一致 |
| [Decode D1+D2](2026-11-28-taishan-decode-d2-neon-mxfp4/REVIEW.md) 每输出 token 耗时 | 59.563 ms | **48.184 ms，下降 19.1%** | 24/24 条请求输出 ID 一致，解码 16.80→20.75 tok/s |

[早期合体测试](2026-11-28-taishan-fullstack-v4-d1d2/REVIEW.md)缺末轮基线，保留为工程记录。不能将各轮百分比相乘，或把后来双卡、量化、提示变化和投机收益全部归给一个优化。

### 2. 最能回答用户实际等多久的是完整任务

- [231 题非思考模式](2026-12-21-taishan-4bit-resident-w4a8/REVIEW.md)中，W8 K64 到 W4 K160 从 153 到 155 题正确，评测从 44.8 到 23.2 分钟。
- [GPQA-Diamond 198 题，Think High，24K 上限](2026-12-21-taishan-w4a8-speed/REVIEW.md)中，两边均关闭 MTP、流式预填和自定义算子，并发 16。W8 K64 到 W4 K160 从 **5.51 小时缩至 2.53 小时**，有效吞吐 82.95→178.62 tok/s，正确 158→159。配对中 W8 独对 8 题、W4 独对 9 题。它支持组合配置的实际收益，无法单独归因于位宽。
- 把各自截断题补到 64K 后，GPQA 为 173/198 与 176/198，精确 McNemar p≈0.607。HMMT 33 题 W4 严格 boxed 为 27/33，人工识别未装框正确答案后为 28/33，仍有 5 题截断。这是分段合并结果。分数接近并不构成等效性证明。
- 目前全栈质量证据到 **Arm 4**，含 v6、MTP2、Cut #1–3，GPQA 非思考模式 147/198。**最快的 Arm 5-Full 多了 #4A、#4B**。其微基准和有限检查不能替代同栈任务评分。4A/4B 几组短检查均有 `math_2` 在 128 token 时未命中答案，需记录完整文本和结束原因再归因。

### 3. 速度纪录与可推荐配置

从 [MTP 服务 JSON](2026-12-21-taishan-w4a8-speed/logs/bench_w4a8_k160_mtp_b4_v6_ops1234ab.json)、[无 MTP 服务 JSON](2026-12-21-taishan-w4a8-speed/logs/bench_w4a8_k160_nomtp_v6_ops1234ab.json) 回读。均为 TP2 K160、v6、Cut #1–4B。每格依次为 **解码 / 端到端 tok/s**，B8 解码为客户端各请求速率之和，端到端为整波输出除以墙钟。

| 实际输入 × 并发 → 每请求输出 | 无 MTP 服务 | 自适应 MTP 服务 | 对选择的影响 |
| --- | ---: | ---: | --- |
| 1,172 × 1 → 128 | 31.22 / 19.83 | **46.35 / 22.08** | 解码快约 48%，计入首字只快约 11% |
| 1,172 × 1 → 512 | 31.01 / **27.45** | 32.25 / 27.23 | 整条 18.652 s 与 18.804 s，单轮接近持平 |
| 4,672 × 1 → 512 | 30.84 / 26.66 | **40.09 / 31.79** | 整条 19.206 s 与 16.104 s |
| 1,172 × 8 → 128 | **176.63 / 92.64** | 158.22 / 78.35 | 自适应服务在 B8 已切到零步，和未加载投机模块仍有差距 |

吞吐最高点来自另一个[无 MTP、止于 #4A 的配置](2026-12-21-taishan-w4a8-speed/logs/bench_w4a8_k160_nomtp_v6_ops1234a.json)，447 × 8 → 128 为 **182.69 聚合解码 / 129.29 端到端**，不能和单流 46.35 拼成同一配置。

这里有三个直接影响结论的细节。

1. [客户端](2026-12-21-taishan-w4a8-speed/scripts/bench_w4a8_speed.py)重复同一段英文，批内主要改编号，强制输出固定长度。128 输出先热身，512 长输出只测一轮。`in1024` 等是生成参数。12 月 24 日的 `in1024` 实际为 1,093，不可直接与这里的 1,172 混算。
2. 回读 MTP 服务端日志，1,172→512 中途有一个采样窗从 40.59 降到 5.92 再回到 40.39 tok/s，接受长度仍为 2.20，图重放为真。对应容器 UTC 12 月 21 日 23:32:41–45。**不能把 32.25 直接解释成长输出导致接受率下降**，也没有证据确认这次停顿一定来自编译。原始客户端 JSON 的接受长度样本数为 0，应从服务端按波次重新对齐。
3. [两套启动参数](2026-12-21-taishan-w4a8-speed/scripts/run_final_cut4ab_and_k72.sh)的静态显存比例分别为 0.90 和 0.88，实际 KV 池为 255,104 和 732,288。上表是两种部署方案的实测，无法单独估计投机开关的因果效应。

### 4. 近期最有研究价值的结果

在有限槽位内强制命中并移除卸载路径的 Oracle 改写了路由，不具备语义等价性。它保留串行共享专家，不代表装得下 256 个专家的真机，也不构成无条件速度上限。

[今天的 W4 结果](2026-12-24-taishan-w4a8-balance/REVIEW-R2.md)里，单卡 K80 强制 CPU 2、NPU 4 时为 29.22 tok/s，0、6 保留 KT 时为 27.71。自然路由下，TP1 K72/K80 为 28.07/28.14，TP2 K128/K160 为 28.16/28.08。只有一条合成提示。双卡较高 K 的价值需重点看多并发，不能拿 B1 的微小差距选出赢家。

用各层落到 CPU 的专家数直方图对强制分流耗时加权，单卡五个 K 的图内平均绝对误差从 0.743 降到 0.152 ms，双卡从 0.276 降到 0.221 ms。这给出了一个能用新样本验证的解释。另一个发现是 W8 单层 GMM 的耗时跳变会随零权重占位方式移动，不能把「第 5 个专家一定触发硬件台阶」写成普遍规律。

## 三、最后几天值得占机的实验

**12/24 下午修订。** 已有任务继续执行。新增机时优先给双卡最终配置和单卡真实路由。若时间紧，保留 A、B 和 C 的四域核心样本，先删扩展组和 D。日期为安排窗口，未排队或启动新任务。

**续跑进度。** [r2 复核](2026-12-24-taishan-w4a8-balance/REVIEW-R2.md)的 13/15 是历史快照。[r3](2026-12-24-taishan-w4a8-balance/RUN.md) 14:56:54 启动，PID 1956703。15:03 只读检查见 TP1 K80 的 c128 已达 1152 槽，B4/B8 自然路由短测通过，开始 B4 强制分流。保持 K 不变，将批量总 token 上限由 32768 **提高**至 147456。每 128 槽一页，由两页增至九页。无需重复启动或降低上限。

验收时检查两组各 14 点、每点两轮、实际批大小、图回退、全部请求输出、路由计数与清理。记录两个拓扑各自的最低延迟区间，不预设一定为 0:6 或 1:5。B1 和 B4/B8 的提示、KV 预算、采样方法不同，后 40 层强制分流还会让同批请求复用专家。自然并发需另测。

### A · 12/24–25，双卡最终配置的正确性和复现

1. TP2 K160、v6、同一 MTP2 策略与批形状，Arm 4 对 Arm 5-Full 只切 #4A/#4B。16 条冻结请求，涵盖中英文、代码、数学、短长输入以及 B1/B4。先做同栈重复，再比跨栈原始输出 ID、首个分叉位置和结束原因。核对算子实际激活与图回退。单独延长 `math_2`。若分叉，在固定前缀比较目标端 logits、top-1/2 差值与路由。全过只说明这些请求输出 ID 相同。
2. 保留 GPQA 非思考 198 题的 Arm 5-Full 验收。以同脚本、并发 4、同预算与种子复核 Arm 4 的逐题记录，配置有差异时重跑对照。分别列得分、截断与分歧。不能外推 TP1 或 64K 长思考成绩。
3. 单独比较 **Arm 5B-Full 无 MTP 与 Arm 5-Full 自适应 MTP**，按 ABBA 独立加载。固定输入 ID，1K→128/512/1000、4K→512/1000，B4/B8 加 1K→256。先保留首次实测，再完整预热各长度，至少 3 个热态波次。记录分段接受长度、最长 token 间隙、拆批、图回退、首字、TPOT、整波墙钟、KV 与 HBM。独立加载方向一致且端到端差异超出波动才改推荐。单独解释此前 1,172→512 的停顿。

### B · 12/25–26，单卡真实路由，优先降低首字时间

单卡 W8A8 K32 开启 [Prefill v4](2026-11-28-taishan-prefill-v4-numa/REVIEW.md) 已在实际 4,096 token 输入下测得 **10.266 s** 首字。12 月 22 日的 [TP1 W4A8 K72](2026-12-21-taishan-w4a8-speed/logs/tp1_w4a8_k72_32k.json) 与 [K80](2026-12-21-taishan-w4a8-speed/logs/tp1_w4a8_k80_32k.json) 在[启动时关闭流式预填](2026-12-21-taishan-w4a8-speed/scripts/run_tp1_w4a8.sh#L78-L81)，标为 `in4096` 的请求实际为 5,010 token，首字分别为 **39.998 s 和 38.802 s**。这两项只作为 W4A8 非流式基线。比较新旧方案时另加同一条冻结的 4,096 token 输入，保留 5,010 token 样本做 W4A8 轮内对照。

| 步骤 | 保持不变与唯一变化 | 通过条件 |
| --- | --- | --- |
| B0→B1 | K72、无 MTP、CPU 预填，对比原生与 #1–4B | 核对 TP1 算子库、形状与日志，使用同一组冻结请求检验输出 ID。TP1 单独设对照，不要求与 TP2 逐位一致 |
| B1→B2 | 保持 Decode 算子，仅切到 v6 | 先用单卡实际 I=2048、184 个冷专家核对冷热混合、全冷、全热，再测真实请求。预填计算精度路径变化，需看固定历史数值与任务正确性。先做 1,248 和 5,010 输入，核对首字、整条耗时与峰值显存，再延长输入 |
| B2→B3，条件项 | 只在资源允许时加 MTP2，从 B1 并发、较短上下文起步 | 按实际 KV、图捕获与长请求峰值决定是否扩展。K72 放不下时最多再试 K64，并补同 K 的无 MTP 对照。若 v6 与 MTP 不能共存，保留预填优化的有效配置及容量边界 |

[TP1 启动器](2026-12-21-taishan-w4a8-speed/scripts/launch_tp1_w4a8.sh)有流式开关，未集成全部算子与 MTP 启动路径。在取回的部署源码中，`kt_stream_prefill.py` 按 `E−K` 预留 NZ 槽。K72 单卡仅 INT8 两组权重槽估算为 `184 × 4096 × 2048 × 3 = 4.3125 GiB`，另有格式转换、图和草稿模型开销。加载期会重算 KV 池，旧的 899,328 token 池与瞬态余量不能同时沿用。原 30,552 输入峰值只余 689 MiB。能否共存待实测，Oracle 改写了路由，也不能据此预报真实速度。

### C · 12/26–28，静态热点跨域验证与容量消融

- 优先固定现有 [144 条混合校准集得到的热度表](2026-12-21-taishan-4bit-resident-w4a8/REVIEW.md)，排除校准重合，中文长文、代码、数学、对话各 8–12 条。记录实际长度，分别统计预填和解码。先在 TP2 K160、TP1 K72 采集自然 B1，再在 TP2 做异质 B4/B8。按请求报告命中率中位数、分布、最差样本、CPU 专家数直方图、每批互异专家数、TTFT 与整波吞吐。域间长度差异单列。
- 验证原有 B1 耗时预测时，复用 12/24 的无 MTP、无 Cut、相同共享专家重叠配置，按新请求比较两种估计的误差。不能拿旧曲线直接解释打开新算子的服务。自然多并发与强制分流结果单列。
- 有余力再做 TP2 无 MTP 的 W8 K64 prefix → W8 K64 freq → W4 K64 freq → W4 K160 freq，对齐预填、KV 与算子。可选增补 K128。配置无法对齐时报告组合差异。

### D · 12/28–29，剩余机时按顺序投入

1. Arm 5-Full 先做 4K、16K、接近 32K，留足输出预算并核验有效输入。现有上下文上限 32768。64K 需改变启动配置、重新验收 KV 与预填峰值，降 K 后独立命名。保留检索正确性及各段速度。已有 W8 K32 的 63,500 输入成绩和 W4 的 64K 输出补跑均不覆盖此项。
2. 在无 MTP、B1 同请求同一段 token 上对齐设备 Event、调度、采样、发包与客户端到达。带插桩结果和干净对照分列，明确重叠和未解释余量。MTP 则按每周期实际产出换算。资源不足时仅留下对齐的原始时间戳，离机再分析。
3. 若面向持续服务，选定配置做 1–2 小时错峰、取消、重发和长短混合，记录异常、最长中断、p50/p95 与 KV 回落。跨 MTP 模式贪心分叉仅在复现时留首个分叉的输入、目标端 logits 和算子形状。单层数值差无法证明整模型首次分叉由累加序导致。

**共同要求。** 首先冻结部署脚本、启动参数、输入 ID 和权重清单。用公共集前核对已有快照版本、split、SHA-256，与原评测保持一致。无插桩性能请求和路由、profiler 诊断分开。小样本给原值与范围，按请求或波次配对，不拿逐 token 数充当独立样本。新增运行用北京时间精确到秒的统一 ID，保留失败、温控和清理证据。

**可以结案。** [Strata v3](2026-11-28-taishan-decode-d3-strata-v3/REVIEW.md) 在固定 4K→2K 有收益，切到中文数学反而慢 1.9%。[MoE AllReduce 重叠](2026-12-10-taishan-moe-ar-overlap/REVIEW.md)引入的同步成本抵消了大部分收益。非均匀 K 在 K160 离线仅增 0.32 个百分点。无需重扫全部并行矩阵、重做旧栈缺失的一次基线、追更大 K 或再做一轮全量长思考补分。

## 四、上游归属与交机清单

12 月 24 日通过 GitHub API 按作者与仓库复核。状态为当日快照，实机数字均对应本项目记录的部署树。

- KT 合并了 [#2257 社区权重链接](https://github.com/kvcache-ai/ktransformers/pull/2257)（11/06）和 [#2296 原生回调与 Arm MXFP4 解码](https://github.com/kvcache-ai/ktransformers/pull/2296)（12/14）。后者更新了旧资料中 OPEN 的记录。相关 SGLang 接线有独立归属。
- KT 仍开放 [#2291](https://github.com/kvcache-ai/ktransformers/pull/2291)、[#2292](https://github.com/kvcache-ai/ktransformers/pull/2292)、[#2308](https://github.com/kvcache-ai/ktransformers/pull/2308)、[#2317](https://github.com/kvcache-ai/ktransformers/pull/2317)、[#2368](https://github.com/kvcache-ai/ktransformers/pull/2368)。W4 公开工作为 [#2363 RFC 与实测](https://github.com/kvcache-ai/ktransformers/issues/2363)和 #2368 文档，不能算作完整实现已合并。
- SGLang 主仓的 [#50675](https://github.com/sgl-project/sglang/pull/50675)、[#54303](https://github.com/sgl-project/sglang/pull/54303)、[#54421](https://github.com/sgl-project/sglang/pull/54421)、[#57063](https://github.com/sgl-project/sglang/pull/57063) 及 Pan-Boyi 分支的 [#4](https://github.com/Pan-Boyi/sglang/pull/4)、[#5](https://github.com/Pan-Boyi/sglang/pull/5) 均开放。部署分支的成绩不能替代这些 PR 当前提交或上游 main 的硬件验收。
- 12/24 查重后不安排三个独立新 PR。SGLang 当前 [SWA 缓冲访问](https://github.com/sgl-project/sglang/blob/a1ac3315b61791b9b472976ce21ad1e46a11d1c4/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L865-L1025)已转局部层号，[PP 收发](https://github.com/sgl-project/sglang/blob/a1ac3315b61791b9b472976ce21ad1e46a11d1c4/python/sglang/srt/managers/scheduler_pp_mixin.py#L2206)已按奇偶排序，相关 [#30844](https://github.com/sgl-project/sglang/pull/30844) 已合并，另有 [#44476](https://github.com/sgl-project/sglang/pull/44476) 讨论其他挂起场景。以上只核对了源码，未在该 main 实机复测，也未排除其他同步问题。W4A8 分组量化的 [#46270](https://github.com/sgl-project/sglang/pull/46270/files) 已含相同维度纠正。若另做实机协助，需触发 per-group 分支并固定该 PR 提交，当前 per-channel K160 不覆盖它。
- [#54303 截止时间反馈](https://github.com/sgl-project/sglang/pull/54303#discussion_r4890943369)已复核通过，[#57063 缓冲重建反馈](https://github.com/sgl-project/sglang/pull/57063#issuecomment-7738609650)已有修复回复。此次查看的公开评审中未见要求立即补做 910B 实验的明确请求。

| 资料 | 12 月 24 日本地状态 | 交机前还需处理 |
| --- | --- | --- |
| 主线报告与证据 | [原始资料索引](../PROJECT1_INTERVIEW_SOURCEBOOK.md)可用于追源码。`reports/README.md` 旧正文和阶段报告各有截止日。12/23–24 资料还在工作区 | 将新报告、脚本、精简数据纳入版本管理，另存被忽略的原始证据。保留未完成状态与失败原因 |
| 最新 W4 运行材料 | `reports/2026-12-21-taishan-w4a8-speed/.source-cache/20261224/taishan-w4a8-runtime.tar.gz`。15,103,532 字节，远端流和本地 SHA-256 均为 `95c47a5b7a78ffb0f2e1750b73c3e1c6a2fce2185b28542845523d7295e019c8`。包含部署的 SGLang Python 包、KT 小批扩展与源码、算子库、热度文件、启动脚本及 #4 系列日志。两份最终配置的 JSON 与库中原件逐字节相同 | 这是交机前时点的文件快照。没有打包模型、量化缓存、环境变量文件和容器镜像。恢复时按清单重建环境，在干净目录做一次启动与短请求验证 |
| 12/24 分流运行 | `reports/2026-12-24-taishan-w4a8-balance/runs/w4a8-balance-20261224-081116-r2/` 含 85 项核验材料。[精简数据](2026-12-24-taishan-w4a8-balance/r2-points.jsonl)可离线重算 | 两处 `.source-cache/` 与 `runs/` 均被 Git 忽略。应有独立于本工作站的第二份副本，复制后重验哈希。未对外传输 |
| 启动环境 | 远端镜像 `dsv4-tp2-trial:20261111-kv-cap`，本次查得镜像 ID `sha256:f03917b88b3696659b70e2e11c3190978af4732d87be05fc624245b9bb6f6b3e`，约 17.03 GB | 优先确认镜像可重建或可取回。若是唯一私有构建，交机前保留合规的镜像副本或完整构建输入。另存脱敏参数、驱动和固件版本。镜像 ID 不能用于还原全部内容 |

平台阶段本机出处为 `E:\Coder\LLM\taishan-ascend-llm-platform\research\` 的 9 月记录，以及 `E:\Coder\vibe-coding\taishan\SERVER.md` 的 10 月硬件记录。只在本机查阅。其余证据链接均相对本仓库，或指向公开上游。
