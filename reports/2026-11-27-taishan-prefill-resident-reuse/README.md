# Prefill驻留权重复用

本轮归档为同提示固定集合的机制诊断，不再继续围绕 f/r 推进。用户要求的主线已调整为[通用请求下的在线驻留](../2026-11-27-taishan-generic-residency/README.md)，原始实验和结果保留。

`prefill-reuse-20261127-160543-first`于18:43完整结束并已回读，36正式/12预热和12诊断齐全；280项证据、7部署源码SHA和六次加载/清理记录通过。相对旧固定上传，直接复用的1024/4096输入TTFT减少1.69/2.54秒，总耗时减少2.66/3.25秒，两次加载方向一致。详见[结果报告](REVIEW.md)与[可核验摘要](result-summary.json)。

本轮落实[上轮建议](../2026-11-27-taishan-residency-ablation/next-experiment-design.md)的第一项：固定集合直接复用每层prefill已转换权重，末尾额外专家上传从30.35/30.77GiB变成0；设备内gather及prefill自身流送仍存在，三组诊断用共同42.73GiB主存缓存仍保留。方案见[实验计划](experiment-plan.md)。

三组正反向六次独立加载，没有跨运行复用。f/r的8次完整检查各1376个固定专家物理字节和scale全部一致，所有正式1000输出IDs与既有同集合参考一致。原生计数、成本准入和异步未混入本轮。固定集合仍为同提示校准，后台NPU5任务及NUMA分布变化限制性能归因，完整任务质量仍未验收。

`run_guarded.py`复用上一轮已审计的保护观察器及公共脚本，通过别名将其冻结到新run；`source-manifest.json`记录所有上传载荷的LF规范化SHA。`placement-plan.json`、冻结长输入、权重引用和请求fixture均从上一轮读取，`output-reference.json`冻结其诊断输出IDs及来源SHA。继承代码不是运行期从远端旧目录导入。

启动入口：`python -X utf8 run_guarded.py --run-id prefill-reuse-YYYYMMDD-HHMMSS-label`。本地隐藏进程和远端目录使用相同北京时间run ID；前缀为`/data/deploy/dsv4-tp2-`。`background-launch.json`记录PID和日志，`runs/<run-id>/status.json`为本地状态；自动回收的`remote/requests.jsonl`和`weight-check-requests.jsonl`分别保存性能和权重诊断，`audits/`为逐请求合同。

历史启动时间16:05:43，本地保护观察器PID24816，实际工作流157.75分钟，含六次模型加载、独立权重读回和清理。按用户偏好后台执行、不持续轮询；本次用户叫回后回读。原始runs、源码缓存和日志留在本机并忽略，默认服务未替换。19:41只读回查NPU2空闲、端口释放，原服务保持停止，NPU5旁路任务仍在。

本地复核：`python -X utf8 verify_results.py runs/prefill-reuse-20261127-160543-first`，随后`python -X utf8 analyze_results.py runs/prefill-reuse-20261127-160543-first`。远端文件/清理状态核验复用上一轮`attest_results.py`，具体记录在本机run下的`remote-review-snapshot.json`。原拟固定复用集合计数对照已取消，后续按通用方案推进。
