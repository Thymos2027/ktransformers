# W4A8 CPU/NPU 补跑

**已完成。** 2026-12-24 16:09:51，r3 完成 TP1 K80 和 TP2 K160 两组并发测量，累计通过 15/15 组。[最终验收与并发结果](REVIEW-R3.md)保留两轮计时、路由核查和解释边界。

远端目录为 `taishan:/data/deploy/dsv4-w4a8-balance-20261224`。以下时间均为北京时间，容器内部日志使用 UTC。

2026-12-24 08:04 启动首轮，PID 1111128。08:06:57 在第一层 W4A8 SSZ 量化的 `err2` 计算中，NPU 剩余 1.34 GiB，申请 2.00 GiB 失败。未进入 KV 分配或 decode。原始失败日志和脚本保存在 `attempts/try1/`。该失败不能用于推断 K80 常驻是否可行。

08:11:16 以 `dsv4-w4a8-balance-20261224-r2.service` 重启，PID 1125826。TP1 恢复 12 月 21 日 K80 已跑通的配置 `KT_W4A8_QUANT_CHUNK=16`，TP2 继续使用 32。未修改 K、KV 容量、图形状和并发。08:13:30 首层完成量化并落盘。

10:24:45 r2 停在 `batch_tp1_k80_b4_c6` 首个探测请求。前 13 组通过，详见 [r2 复核](REVIEW-R2.md)。原配置的 c128 池只有两页，四个并发请求各需一页，导致 Prefill 分配失败。

14:56:54 用 `dsv4-w4a8-balance-20261224-r3.service` 续跑，PID 1956703。只补 TP1 K80 与 TP2 K160 的 B4、B8。批量配置改用 `--max-total-tokens 147456`，保留 page size 128 和 SWA 比例 0.5。加载时保留自然路由，每个拓扑先确认各 rank 的 c128 池有 1152 槽，再用 B4、B8 各生成 32 token，要求实际合批并走图。短请求结果在 `logs/batch_*.smoke.jsonl`，不计入正式测点。通过后再切换强制分流，合批窗口上限从 100 调至 250 ms，凑齐目标并发即结束等待。与 r2 比较时要区分两轮不同的 KV 预算、并发和请求长度。

r2 的服务脚本、日志和已通过组的校验清单在远端 `attempts/r2-source/`，首个 B4 失败日志另存于 `attempts/pid1125826/`。r3 的 `inputs.sha256` 对应当前工作目录，恢复后 13 组原有结果的 SHA-256 均保持一致。控制器日志从 r3 重新开始，温度与路由记录跨轮追加。

15:02 复核 TP1 K80 启动。日志记录 c128 实际 1152 槽，分配后剩余显存 5.15 GB。自然 B4 和 B8 的 12 个请求均为 553 输入、32 输出，每波各有 3 条目标并发的图重放记录。原来失败的 B4 强制探测已完成，16 个记录步均为 43 层、每 token 6 个 CPU 专家。此时已进入正式测量，TP2 批量组尚未启动。

```powershell
ssh taishan 'cd /data/deploy/dsv4-w4a8-balance-20261224 && python3 scripts/inspect_run.py'
```

恢复时，在同一远端目录使用新的 systemd 单元、追加日志配置并运行 `python3 -u scripts/suite.py --resume`。控制器检查失败状态、旧进程已退出、容器字段为空、设备空闲及计划匹配，跳过已通过组，把中断组的日志和结果移动到 `attempts/pid<旧PID>/`。路由和性能采样按带有新 PID 的 tag 区分。

- 先跑 TP1 K80 和 TP2 K160 的 B1 强制分流，各 7 点。每个点预热及路由诊断后各跑 128 输出 token 的普通请求和 Event 请求，另开短请求采集 3 步 CANN。
- GMM 单卡对照采用 W8A8 K32、W4A8 K80 及 W4A8 K160 单个 TP2 rank 的矩阵形状，比较 3 至 6 个专家。区分紧凑输入、6 行补到 0 号槽、6 行补到已命中 0 号槽。计时含动态量化、两次 GMM 和 SwiGLU。TP2 形状不含通信。
- 自然路由 B1 使用 TP1 K80/72/64/48/32 和 TP2 K160/144/128/96/64。路由来自同一提示的单独短请求，统计 43 层，覆盖范围限于该样本。按热度常驻，固定 96 CPU 线程，关闭 MTP、streaming prefill 和动态常驻，开启 shared overlap。仅用于分析 decode。
- 再跑 TP1 K80 和 TP2 K160 的 B4/B8 强制分流，各 7 点。B1 提示生成参数为 1024，B4/B8 为 512，实际长度见每条请求。后 40 层的强制路由在同批请求间复用专家，不能直接代表自然并发流量。
- `status.json` 为总状态，`point.json` 为最近一个测点，`thermal.jsonl` 为设备采样。各组服务日志及测量结果在 `logs/`，原始路由在 `routes.jsonl`，事件在 `prof_events_rank*.jsonl`，CANN 数据在 `prof_out/`。终止或异常时只清理本次容器。验收时以每组校验和原始日志为准。

本地 scripts 中的 client 和 kernels 复用 12 月 23 日两组实验工具。prepare.py 用于在空实验目录从当天已有远端 SGLang 副本生成独立工作副本。check_routes.py 用随机常驻掩码在 CPU 上检查两个 K 的所有分流组合。远端 inputs.sha256 记录本次脚本、改动的两个 SGLang 文件和热度文件的校验值。
