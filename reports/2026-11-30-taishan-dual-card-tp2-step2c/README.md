# TaiShan 双卡 TP2 Step 2c：多并发吞吐对照（`B = 1 / 2 / 4 / 8`，同版本 `TP2/K64` vs `TP1/K28`）

在同一套全栈代码树（`Prefill v4 + Decode D1+D2 + Fail-Fast TP2`）上，统一开启 `--max-running-requests 8 --cuda-graph-bs-decode 1 2 4 8 --max-total-tokens 147456 --swa-full-tokens-ratio 0.5 --chunked-prefill-size 8192`（确保 DeepSeek-V4 `c128` 压缩 KV 池达到 `1152` 槽 = 9 页 ≥ 8，避免 `v2` 中 `--max-total-tokens 24576 / c128=192` 在 `B=2` 耗尽，且单卡 `K=32` 仅 2 页无法承载 `B>=4`），对标：
1. **`tp2k64_conc`**：`TP2 / K=64 / kt-cpuinfer=80 / COPY_THREADS=20 / CHUNK=16 / mem_frac=0.84`
2. **`tp1k28_conc`**：同版本单卡 `TP1 / K=28 / kt-cpuinfer=96 / COPY_THREADS=24 / CHUNK=8 / mem_frac=0.81`

工作负载：8 条内容完全不同的异质 `1024-token` 冻结请求（3 条公开数据集 `Arena-Hard v2.0` + `LongBench qasper` + 5 条不同技术/学科长文），分别以并发度 **`B = 1, 2, 4, 8`** 同时发射、每条生成 `512` tokens（每档一轮正式波次），同步审计 NPU Graph 命中（`bs=1,2,4,8`）、请求内 `0.5 s` 真实峰值 HBM、端到端输出吞吐、客户端聚合解码吞吐、服务端解码日志中位数与单请求延迟。
