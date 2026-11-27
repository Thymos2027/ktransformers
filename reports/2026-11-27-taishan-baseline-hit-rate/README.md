# 基线完整 decode 专家命中率

北京时间2026年11月27日10:14完成独立回读：8条请求全部采集完成，基线完整decode命中率为1024输入38.71%、4096输入31.83%。原任务因Docker退出状态延迟在清理阶段标为failed；容器随后退出，NPU2与端口均已释放，NPU5任务保留。65项证据及5个源码SHA核验通过。原始status.json保持failed，后续核验见[结果与故障复盘](REVIEW.md)和运行目录中的reviewed-results.json。

运行编号为 `baseline-hit-20261127-094849-first`，09:48:49启动，本地观察PID8044、远端控制器PID894767，现均已结束。清理修复保存于本地后续运行脚本，25项检查通过；本次没有重跑模型。

补测1024和4096输入、各1000输出下，prefill选出的每层32个热专家在完整decode中的路由覆盖率。采集期间不替换专家；保存输入token历史与全部逐层路由，包含末尾不足32步的窗口。

本轮属于路由诊断。Python观察、输入标量读取及收尾同步会影响耗时，性能比较继续使用此前的正式结果。

后台入口为 `run_guarded.py --run-id baseline-hit-YYYYMMDD-HHMMSS-first`。`background-launch.json`记录运行编号、隐藏观察进程和日志位置。进度见`runs/<run-id>/status.json`及`remote-status.json`；结束后证据自动取回`remote/`，其中`summary.json`、`requests.jsonl`及`routes/*.json.gz`供独立回读。

配置、统计口径及退出条件见[实验计划](experiment-plan.md)。后台启动不代表采集或结果验收完成。

## Git 归档范围

Git保留采集和校验脚本、测试、实验计划、结果报告、[精简结果](results-summary.json)及[输入清单](inputs-manifest.json)。`requests.json`是固定请求fixture，随脚本保留。

`runs/`包含本轮116个文件、约9.4 MB的完整轨迹、请求、资源采样、部署副本及取回压缩包，留在本机和taishan实验目录，不纳入Git。根目录的观察日志、启动PID记录，以及从历史运行提取的`frozen-workloads.json`、`reference-output-ids.json`、`weight-reference.json`同样忽略；它们均继续保留，未删除。SHA用于定位和检查证据，不能代替原始文件。

启动新采集需要先准备上述三个本地输入文件，按`inputs-manifest.json`核对来源、大小与SHA；本机已有匹配文件。完整离线复核需要本轮`runs/`证据。只检出Git仓库可以审阅摘要、运行CPU检查，不能凭摘要重新验证所有路由。
