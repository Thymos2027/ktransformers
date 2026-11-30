# TaiShan 硬隔离双 Socket DP2 双副本并发对照（同版本全栈 `Prefill v4 + Decode D1+D2`）

在双路鲲鹏 920（128 物理核 = Socket 0 NUMA 0,1 [CPU 0–63] + Socket 1 NUMA 2,3 [CPU 64–127]）+ 2× 910B4-1（NPU 2 挂 Socket 0、NPU 5 挂 Socket 1）上，启动两套**物理核与 NUMA 完全零重叠**的独立单卡实例：

1. **Replica 0（`dp2_r0`, `127.0.0.1:18082`）**：NPU 2 + `--cpuset-cpus=0-63` + `KT_NUMA_NODES=0,1` + `--kt-threadpool-count 2 --kt-cpuinfer 48` + `KT_PREFILL_OPT_NUMA_PAIR=0,1` + `K=28 / mem_frac=0.81 / max_total_tokens=147456`
2. **Replica 1（`dp2_r1`, `127.0.0.1:18083`）**：NPU 5 + `--cpuset-cpus=64-127` + `KT_NUMA_NODES=2,3` + `--kt-threadpool-count 2 --kt-cpuinfer 48` + `KT_PREFILL_OPT_NUMA_PAIR=2,3` + `K=28 / mem_frac=0.81 / max_total_tokens=147456`

工作负载：复用 Step 2c 完全相同的 8 条异构 `1024-token` 冻结提示，测量 `B = 1 / 2 / 4 / 8`（另加探索性 `B = 16`）并发输出 `512` tokens，同步审计零 CPU 核重叠、双 Socket `numa_maps` 内存分布、NPU Graph 100% 命中与请求内 `0.5 s` 真实峰值 HBM，并与 Step 2c `TP2/K64`、`TP1/K28` 及 `EP2/K64` 同口径对照。
