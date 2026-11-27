# 910B 驻留维护开销实验

2026-11-27已完成并回读：48正式、16预热、8条独立路由诊断；334项证据和6源码SHA通过。固定校准集合使decode速度提高8.65%/8.43%，但总耗时收益分次反转；准备后在线组未稳定优于基线。只统计使TPOT增加约0.95/1.20ms。详见[结果分析](REVIEW.md)和[可核验摘要](result-summary.json)。

a组是本轮新测的缓存对齐基线：沿用旧计算配置及prefill热集合，关闭decode统计/换入，各组预备相同42.73GiB锁页缓存，并保留共同入口和prefill末尾同步。没有复用旧计时，不等同于旧版原样服务。固定组使用相同提示的既有前256步轨迹校准，第257至1000输出区间单列；尚未完成未知请求泛化、完整质量或Strata异步实现验收。

| run ID | 结果 |
| --- | --- |
| `residency-ablation-20261127-114305-first` | 环境探针期间遥测中断，0性能请求；保留失败 |
| `residency-ablation-20261127-115632-telemetry-retry` | 控制器启动前SSH超时，0性能请求；保留失败 |
| `residency-ablation-20261127-115824-ssh-input-fix` | a0/o0/f0/u0/u1完整，f1期间Windows状态替换失败而停止；260项证据及清理核验通过 |
| `residency-ablation-20261127-140037-status-io-resume` | 14:59完成；复用前五次完整加载，排除半次f1后重跑f1/o1/a1；完整矩阵回读通过 |

最终比较包含跨中断复用的30正式/10预热及8诊断，核心模型源码、输入和配置身份均核验，不能称为一次连续完整运行。只使用NPU2，未停止NPU5任务；NPU5旁路任务在首轮期间自行正常退出，共享宿主机及NUMA变化是解释限制。15:27只读回查，实验容器已停、NPU2和18082释放，原服务保持停止。

## 文件与复核

- [实验计划](experiment-plan.md)保留冻结条件、执行安排及历史修复记录。
- [后续设计](next-experiment-design.md)提出复用prefill转换结果、原生计数和成本准入，再验证异步；尚未部署。
- `placement-plan.json`冻结校准集合、共同准备专家和来源SHA；`inputs-manifest.json`记录本机必需输入身份。
- `.gitattributes`将固定计划检出为原始CRLF字节，以保持manifest的文件大小及SHA；暂存区检出已验证。
- 完整`runs/`、日志、冻结长输入和权重引用留在本机并忽略，Git仅保留脚本、固定计划、必要请求fixture和摘要；从干净检出重跑前须按manifest恢复输入，不能临时重生成替代。

最终本机目录为`runs/residency-ablation-20261127-140037-status-io-resume/`，远端为`/data/deploy/dsv4-tp2-residency-ablation-20261127-140037-status-io-resume`。

在本目录执行：

```powershell
python -X utf8 verify_results.py runs/residency-ablation-20261127-140037-status-io-resume
python -X utf8 analyze_results.py runs/residency-ablation-20261127-140037-status-io-resume
python -X utf8 attest_results.py runs/residency-ablation-20261127-140037-status-io-resume
```

前两条重算本地原始计时、驻留与成本，第三条通过SSH只读核验当前远端文件和资源状态。`reviewed-results.json`、`cost-and-performance-analysis.json`、`remote-review-snapshot.json`及前驱`resume-checkpoint.json`保留具体复核记录。

后台执行入口为`python -X utf8 run_guarded.py --run-id residency-ablation-YYYYMMDD-HHMMSS-label`，断点续跑另接`--resume-from /data/deploy/dsv4-tp2-<predecessor-run-id>`。新实验仍须遵守设备授权和隔离范围，本次没有启动后续实验。
