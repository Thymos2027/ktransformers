# TaiShan 同拓扑单变量扫描：`TP2 / EP1 / DP1 / K64` 下 `kt-cpuinfer` 线程预算（`80 / 96 / 112 / 128`）

在 TaiShan 128 物理核（4 NUMA × 32 核，单核单线程）上，严格固定已冻结的双卡候选拓扑与全部其他参数（`TP2 / EP1 / DP1 / K64 / mem_frac=0.84 / COPY_THREADS=20 / CHUNK=16 / max_total_tokens=147456 / cuda_graph_bs_decode=1 2 4 8 / KT_PREFILL_OPT_NUMA_PAIRS="0,1;2,3"`），**仅改变 `--kt-cpuinfer` ∈ `{80, 96, 112, 128}`**（对应每 NUMA 池 `20 / 24 / 28 / 32` 线程，每节点预留 `12 / 8 / 4 / 0` 核给调度器/HCCL/ACL/OS）。

每档依次测试相同序列：
1. 启动审计（验证 `WorkerPool [0:N][1:N][2:N][3:N]`、43/43 侧流与 D1 回调、`c128=1152`、`bs=[1,2,4,8]` NPU Graph）；
2. 功能门禁（`func_math` / `func_json_sort`）；
3. 单请求长解码（`cold_1k_64` → `warm_1k_1000` → `warm_4k_1000`，报告 TTFT、全请求 TPOT、`s200`/`s400` 稳态速度，并校验四档 100% Bit-Exact `output_ids` 与 `resident_digest`）；
4. 高并发解码波次（同款 8 条异构 `1024→512` 提示，跑 `B=4` 与 `B=8`，检验高 CPU MoE 负载下线程扩容与自旋争用的真实拐点）。
