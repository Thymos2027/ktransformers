# TaiShan 双卡 TP2 Step 2b：32K 容量门禁 + 同版本单/双卡 32K 对照 + NUMA/长历史复核

本轮在同一套全栈代码树（`Prefill v4 + Decode D1+D2 + Fail-Fast TP2`）上依次执行两套 32K 可运行配置：
1. **`tp2k64_32k`**：`TP2 / K=64 / kt-cpuinfer=80 / COPY_THREADS=20 / CHUNK=16 / mem_frac=0.84 / R1 原路径`（`context=65536, chunk=32768, swa_ratio=0.5, max_total_tokens=73728`）
2. **`tp1k28_32k`**：同版本单卡 `TP1 / K=28 / kt-cpuinfer=96 / COPY_THREADS=24 / CHUNK=8 / mem_frac=0.775`（同 `context=65536, chunk=32768, swa_ratio=0.5, max_total_tokens=73728`）

每套配置按完全相同顺序采集：
- 逐 rank 池容量门禁（`full >= 33768`, `swa >= 32768`, `c4/c128/state_pool` 与 `server_info` 一致）；
- 功能强门禁（`func_math` / `func_json_sort`）；
- 固定 4K 冷首条 + 热态 4K（积累跨启动 TTFT 复现样本）+ 计时窗外 NUMA 证据（`numa_maps` / `numastat` / 线程亲和性）+ **4K 长提示固定历史跨 TP top-5 logprob 探针**；
- 复用历史冻结 `15568` 与 `31540` `token_ids`（本机由 `2026-11-26-taishan-tutorial-benchmark` 生成并保留于忽略的 `frozen-cases.json`）：`15568→64` → `31540→64` → `31540→1000`，每条请求内以 `0.5 s` 高频采样真实峰值 HBM 并审计每个 prefill chunk 的执行路径。
