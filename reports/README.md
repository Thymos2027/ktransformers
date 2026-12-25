# taishan 研究与实验报告

**2026-12-24～25 收尾闭环（P0 + P1-D 全量完成）**　[项目时间线与交机安排](TAISHAN_CLOSEOUT_2026-12-24.md) · [P1-D：图外 3ms 黑盒拆解 + Arm 5A-Full 4K–64K 长上下文](2026-12-25-taishan-p1d-longctx-oob/REVIEW.md) · [P0-C：4 域热点泛化、零重拟合模型与 W8→W4 五档因果拆解](2026-12-25-taishan-p0c-generalization-ablation/REVIEW.md) · [P0-A：双卡 Arm 5-Full 确定性、GPQA-198 质量与四轮 ABBA](2026-12-24-taishan-tp2-p0a-final/REVIEW.md) · [TP1 W4A8 短输入复读根因与修复验证](2026-12-24-taishan-tp1-rope-fix/REVIEW.md) · [W4A8 并发分流（15/15 组完成）](2026-12-24-taishan-w4a8-balance/REVIEW-R3.md)

## 2026-11-27 阶段记录

更新：2026-11-27（北京时间）。本目录记录鲲鹏 920 + Ascend 910B 上的 KTransformers（KT）与 SGLang 联合验证。各报告中的“当前”只代表记录时的状态；服务是否仍在运行需要另行核查。

当前主线已更新为**面向 DeepSeek-V4-Flash 的源码级性能优化路线**（[源码级性能优化路线图](OPTIMIZATION_ROADMAP.md)）：已完成 **Step 0 关键路径耗时饼图诊断**（[REVIEW.md](2026-11-27-taishan-step0-critical-path/REVIEW.md)），实测拆清 Prefill（93%+ 耗在 H2D/AscendC/转置/NZ）与 Decode（CPU 纯计算 15.1–16.5 ms、回调桥接 5.6–5.8 ms、非回调 35.7–36.0 ms、每 miss 关键路径 ~98 μs）；下一步按数据推进 Prefill 流水线+融合转置、Decode C++ 回调底座、ARM64 MXFP4 多行核与[通用请求在线专家驻留（Strata 风格）](2026-11-27-taishan-generic-residency/README.md)。固定 f/r 仅归档为机制证据，不再作为优化主线。

已完成[prefill驻留权重复用回读](2026-11-27-taishan-prefill-resident-reuse/REVIEW.md)：36正式/12预热及12诊断，280项证据和7源码SHA通过。相同固定集合直接复用prefill转换权重，省去30.35/30.77GiB末尾H2D；相对旧固定上传，TTFT少1.69/2.54秒，总耗时少3.62%/4.26%，两次加载均改善。8次全固定集合物理字节检查及输出IDs一致；NPU5任务和NUMA变化单列，清理通过，原生统计尚未启动。

11月27日完成[驻留维护开销对照回读](2026-11-27-taishan-residency-ablation/REVIEW.md)：48正式/16预热及8诊断，334项证据和6源码SHA通过。固定校准集合decode快8.65%/8.43%，但端到端差值分次反转；只统计TPOT增加0.95/1.20ms，准备后在线组仍未稳定胜出。缓存对齐基线为本轮新测，30正式跨中断复用、共享负载及NUMA变化单列；清理通过，未启动下一轮。

11月27日完成[基线完整decode专家命中率补测](2026-11-27-taishan-baseline-hit-rate/REVIEW.md)：6正式/2预热、全部输出IDs与此前基线一致；1024/4096输入的完整999步命中率38.71%/31.83%。对齐前992步后，基线38.78%/31.83%，上轮动态驻留43.65%/42.02%，观察差4.86/10.19个百分点，跨配置生成历史不同。原任务因Docker退出状态延迟在清理时标为failed，随后退出及数据复核通过；本地修复25项检查通过，未重跑模型。

11月26日完成[教程负载及硬件适配长输入回读](2026-11-26-taishan-tutorial-benchmark/REVIEW.md)：两批共18正式/6预热、18000逐token事件和149项远端证据通过；16K/32K首正文约21.35/24.26秒、decode9.34/8.49 token/s，已验证31540输入+1000输出。长档K28/mf0.775/SWA0.5，非教程全表同参数复现；本机1K至32K首正文比公开A3高19%–23%，decode为43%–53%，不能单独归因于NPU代际。清理通过，未启动下一轮。

23:30完成[单卡streaming prefill回读](2026-11-25-taishan-prefill-streaming/REVIEW.md)：36正式+12预热，4K TTFT约52.85→19.75秒、7K约91.85→20.11秒；1K退化，长输入后decode下降、请求后HBM约48.7→59.7GiB。真实streaming、原始输出IDs和清理通过；完整质量与decode退化原因未验收，没有启动下一轮。此前双卡结果保留于下文。

追加更正：[11月25日报告](2026-11-25-taishan-performance/REVIEW.md)中的DP0/792输入高速记录，512个输出token计数对应的正文实际仅为 `This`。17 tok/s不能当作正常回答速度，原始记录保留为输出完整性异常；原因需区分特殊token生成和输出链路问题。

按用户性能目标完成[双卡TTFT/TPOT与prefill扩展](2026-11-25-taishan-performance/REVIEW.md)：36条正式请求回读通过；TP2/EP2短负载decode约15.5 tok/s，DP-attention graph中位数约11.4 tok/s，另有DP0/792输入约17 tok/s的分组差异。两种拓扑1k/4k/7k prefill均约83–87 tok/s，7k首token约83秒。profiler因首轮107020暂缓，容器清理通过；未启动后续实验。

[EP2不同专家实验](2026-11-24-taishan-ep2-expert64/REVIEW.md)已完成回读：NPU2放0–31、NPU5放32–63的完整专家，CPU计算64–255，注意力保留TP2。驻留、图重放、短题及6条正式请求通过；相对此前TP2/K64，decode低1.2%–2.0%，HBM基本一致，未观察到加速；数值与任务质量待验收。

11 月 24 日的 [TP2 / K64 常驻专家扩容实验](2026-11-24-taishan-tp2-expert64/REVIEW.md)已完成回读：驻留、eager/图模式短功能及 18 条正式请求通过；K64 相对 TP2/K32 的 TTFT 缩短 7.5%–9.3%，decode 慢 1.2%–1.5%，每卡额外约 16.16 GiB HBM。TP1 来源阶段跨中断复用，数值与独立任务质量仍未验收。容器已停止，原服务保持停服。

## 阅读入口

具体运行目录采用 `runs/<实验名>-YYYYMMDD-HHMMSS-<阶段或重试说明>/`，时间为北京时间、精确到秒，例如 `ep2-expert64-20261124-200221-graph-resume`。启动器会为缺少时分秒的 `--run-id` 自动补入启动时间，本地目录、远端目录和容器名统一使用生成后的标识。顶层报告目录保留日期与主题；已有历史运行及正在执行的运行保留原名，避免破坏证据引用与后台写入。

1. [源码级性能优化路线图](OPTIMIZATION_ROADMAP.md)：Step 0 诊断与方向 1–4 源码级贡献蓝图（含 `kt-kernel` / SGLang 落点）。
2. [研究计划](RESEARCH_PLAN.md)：当前阶段顺序、实验范围与验收门槛。
3. [研究状态](RESEARCH_STATUS.md)：已完成、待验证及当前下一步；不代表服务器实时状态。
4. [阶段成果](RESEARCH_OUTCOMES.md)：可核对的发布、部署和离线研究结果及其限制。

## 原始报告

| 日期 | 报告 | 已验证的范围 |
| --- | --- | --- |
| 2026-11-27 | [Streaming Prefill 融合 Direct-NZ 核与异步 H2D](2026-11-27-taishan-prefill-opt/REVIEW.md) | ABBA 四次独立加载、52 条请求输出 IDs 100% 逐位一致、6.44 GB 硬件门禁 `gmm_max_abs=0.0`；1K/4K/7K TTFT 降 23.6%–25.2%（19.7–20.5→14.7–15.7s），4096→1000 TPOT 降 2.85ms、总耗时少 7.44s（−9.2%）；115 项证据及清理通过 |
| 2026-11-27 | [Step 0 关键路径耗时拆解](2026-11-27-taishan-step0-critical-path/REVIEW.md) | 8 正式/4 预热、6 对输出 IDs 逐位一致；Prefill 93%+ 耗在 H2D(34.5%)+AscendC(23%–24%)+转置(23%–24%)+NZ(11%)；Decode CPU 核 15.1–16.5ms、桥接 5.6–5.8ms、非回调 35.7–36.0ms，每 miss ~98μs；80 项证据及清理通过 |
| 2026-11-27 | [prefill驻留权重复用](2026-11-27-taishan-prefill-resident-reuse/REVIEW.md) | 三组36正式/12预热；相同固定集合下省去30GiB末尾H2D，TTFT少1.69/2.54秒，总耗时少3.62%/4.26%；全固定权重/输出合同及清理通过 |
| 2026-11-27 | [驻留维护开销对照](2026-11-27-taishan-residency-ablation/REVIEW.md) | 48正式/16预热、8诊断；固定集合decode快约8%–9%，总耗时收益不稳定；准备后在线未稳定胜出，334项证据及清理通过 |
| 2026-11-27 | [基线decode命中率与退出复盘](2026-11-27-taishan-baseline-hit-rate/REVIEW.md) | 6正式/2预热；完整999步命中率38.71%/31.83%，原始路由复算通过；清理失败证据保留，后续退出核验通过 |
| 2026-11-26 | [教程负载与单卡32K硬件适配](2026-11-26-taishan-tutorial-benchmark/REVIEW.md) | 两批18正式/6预热；31540输入+1000输出通过，32K约24.26秒首正文/8.49 token/s；SWA容量调整后通过，非纯硬件比较 |
| 2026-11-25 | [单卡streaming prefill对照](2026-11-25-taishan-prefill-streaming/REVIEW.md) | 36正式请求；同机4K/7K TTFT快2.68/4.57倍，1K及decode有代价，HBM约59.7GiB；真实streaming及清理通过 |
| 2026-11-25 | [双卡性能与prefill容量扩展](2026-11-25-taishan-performance/REVIEW.md) | 36条正式请求回读；TP2/EP2约15.5、DP graph中位约11.4 tok/s；prefill约83–87 tok/s，7168输入+64输出通过；trace暂缓 |
| 2026-11-24 | [注意力TP1与MoE EP2/TP1诊断](2026-11-24-taishan-attn-tp1-ep2/REVIEW_DIAGNOSTIC.md) | 部署通过；原JSON题在eager/graph、DP0/1均稳定失败，控制题16/16通过，质量未验收、未采集性能 |
| 2026-11-24 | [EP2每卡32个不同完整专家](2026-11-24-taishan-ep2-expert64/REVIEW.md) | 驻留、图重放、短题及6条正式请求通过；相对TP2/K64，decode低1.2%–2.0%，HBM基本一致；数值/质量待验收 |
| 2026-11-24 | [TP2 / K64 部署与同负载对照](2026-11-24-taishan-tp2-expert64/REVIEW.md) | 18 条正式请求通过；相对 TP2/K32，K64 首 token 快 7.5%–9.3%、decode 慢 1.2%–1.5%，每卡多约 16.16 GiB；数值/质量待验收 |
| 2026-11-04 | [DeepSeek-V4-Flash 部署与验收](2026-11-04-taishan-deepseek-v4-flash/README.md) | 单张 910B4-1、单请求、8192 token；图捕获、健康检查、短聊天与流式结束通过 |
| 2026-11-04 | [逐层 MXFP4 CPU 专家发布与审计](2026-11-04-taishan-deepseek-v4-flash/community-release/README.md) | 43 个 GGUF 完整审计、ModelScope 发布和远端大小/哈希核对；KT 文档 PR #2257 后续已合并 |
| 2026-11-07 | [专家路由与缓存策略研究](2026-11-07-taishan-expert-cache-study/README.md) | 20 条受控请求的路由采集、离线策略回放和单专家搬运微基准；未实测策略端到端加速 |
| 2026-11-08 | [固定单卡基线首轮实验](2026-11-08-taishan-single-card-baseline/REVIEW.md) | 三条正确性探针和九条正式顺序请求通过；记录 TTFT、decode 速度和资源快照，未测持续吞吐或并发 |
| 2026-11-08 | [双卡双实例对照](2026-11-08-taishan-dual-instance/REVIEW.md) | 两条同时到达请求：单实例 13.55、双实例 2.44 tok/s；第二实例已停止，退化根因未定 |
| 2026-11-08 | [双实例退化分层诊断](2026-11-08-taishan-dual-instance-diagnosis/REVIEW.md) | 仅两实例同时执行时均降至约 1.25 tok/s；CPU 压力高、无活跃换页；已清理第二实例 |
| 2026-11-08–10 | [双实例线程预算与结项](2026-11-08-taishan-dual-instance-thread-budget/CLOSEOUT.md) | 96+32 受控重跑完成，未解决并发退化；系列结项，原单卡服务已恢复 |
| 2026-11-10 | [重启后恢复与高温核查](2026-11-10-taishan-recovery/README.md) | 高温及掉卡原因未明；恢复后受保护重跑最高 61°C/60°C，21:25 原单卡服务健康，第二实例停止 |
| 2026-11-10–11 | [单模型双 NPU TP=2 验证](2026-11-10-taishan-tp2/REVIEW.md) | 限制缓存容量后，HCCL、eager 和 decode 图模式短测通过；原单卡服务已恢复。未测 TP 性能或完整数值等价 |
| 2026-11-11 | [TP=1 / TP=2 速度对照](2026-11-11-taishan-tp-speed/REVIEW.md) | ABBA 24 条正式请求通过；TP2 decode 高 3.37%/2.23%，总时长少 2.87%/1.55%。跨 TP 输出不同，结论限同输入同长度负载；原服务恢复 |
| 2026-11-12 | [TP2 数值与代表性任务验证方案](2026-11-12-taishan-tp-correctness/experiment-plan.md) | 本地方案，未运行：固定 token 历史、TP/eager/图模式对照、首个分歧定位及独立任务质量门槛 |

Git默认保留脚本、测试、计划、固定环境说明、必要的小型请求fixture，以及带来源和哈希的结果摘要。权重、构建产物、完整`runs/`、逐token轨迹、资源采样和大体积日志留在本机或实验主机，并通过各实验的`.gitignore`排除；不因忽略而删除。原始证据仍用于独立复核，摘要和SHA不能替代原文件。已有被跟踪的历史材料按原样保留。

新实验按运行开始日建独立目录，保留失败记录及结果报告；根目录三份研究文档只维护当前判断和证据入口。
