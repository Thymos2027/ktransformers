# Step 1：TaiShan 双卡候选定版验收（`kt-cpuinfer=80 vs 96` ABBA + `B=16` 对决 + 32K 回归 + 公开数据集任务质量门禁）

- **立项日期**：2026-12-01（北京时间）
- **所属总计划**：[RESEARCH_PLAN.md](../RESEARCH_PLAN.md) 第一步（双卡部署候选定版验收）
- **目标宿主机**：`taishan`（双路鲲鹏 920，128 物理核 = 4 NUMA × 32 核，502 GiB RAM + 2× Ascend 910B4-1 64 GiB，物理卡 NPU 2 & NPU 5）
- **固定软件身份**：
  - 容器镜像：`sha256:f03917b88b3696659b70e2e11c3190978af4732d87be05fc624245b9bb6f6b3e`
  - `kt_kernel_ext` SHA-256：`84b10855408aad089914b97dd115d05358c261c848771212077cb84464079662`
  - 复用算子库：Step 0b `libmxfp4fast.so` + `libkthostcopy.so`
  - 双卡固定开关：`KT_NPU_EXPERIMENTAL_TP2=1`、`KT_PREFILL_STREAM=1`、`KT_PREFILL_OPT=1`、`KT_PREFILL_OPT_CHUNK=16`、`KT_PREFILL_OPT_COPY_THREADS=20`、`KT_PREFILL_OPT_NUMA_PAIRS="0,1;2,3"`、`KT_DYNAMIC_RESIDENT=1`、`KT_SIDE_STREAM=1`、`KT_DECODE_FAST_CB=1`、`KT_SKIP_R1_ZERO_ADD=1`

## 实验矩阵（7 个独立容器阶段）

1. **1A 同拓扑 ABBA 交错复验（`c80_a → c96_a → c96_b → c80_b`）**
   - 严格固定 `TP2 / EP1 / DP1 / K64 / KT_SKIP_R1_ZERO_ADD=1 / mf=0.84 / max_total_tokens=147456 / bs=[1,2,4,8]`，唯一变量 `--kt-cpuinfer ∈ {80, 96}`。
   - 每阶段验证：启动与 `43/43` 侧流/快回调/`r1_skip_zero` 审计 → 短功能门禁 → 冻结 `1K/4K→1000`（跨 4 阶段 100% Bit-Exact）→ 异构 `B=8`（先跑 `warmup_b8` `8×1024→64` 吸收新形状首次编译冷开销，再跑 `formal_b8` `8×1024→512` 记录热态吞吐与 TTFT）。
2. **1B 扩容 `B=16` 与 `DP2` 同口径对决 + 双卡代表性质量评测（`tp2_c96_b16`）**
   - `TP2 / K64 / kt-cpuinfer=96 / KT_SKIP_R1_ZERO_ADD=1 / mf=0.84 / max_total_tokens=294912 (c128=2304 >= 16 页) / max_running_requests=16 / chunked_prefill_size=16384 / cuda_graph_bs_decode=1 2 4 8 16`。
   - 复用 `/data/deploy/dual-dp2-20261130-v2/frozen-conc-8x1024.json` 异构提示（`B=16` 按 `prompts[i % 8]` 构造 `16×1024→512`），先跑 `warmup_b2` 与 `warmup_b16` 预热形状，再跑 `formal_b8` 与 `formal_b16`。
   - 同容器内完成 **108 题公开数据集确定性评测**（`GSM8K` 48 题、`GPQA-Diamond` 40 题、`LongBench QA` `1K–6.5K` 长文 20 题），并冻结 `quality-108-frozen.json`。
3. **1C 32K 容量回归（`tp2_c96_32k`）**
   - `TP2 / K64 / kt-cpuinfer=96 / KT_SKIP_R1_ZERO_ADD=1 / mf=0.84 / context=65536 / chunk=32768 / swa_ratio=0.5 / max_total_tokens=73728`，复跑 Step 2b 冻结 `4K / 15568 / 31540→1000` 与 4K 跨 TP 固定历史 logprob 探针。
4. **1D 单卡生产基线同题质量对照（`tp1_k32_c96_qual`）**
   - `TP1 / K32 / kt-cpuinfer=96 / mf=0.81`（物理 NPU 2），使用字节级完全一致的 `quality-108-frozen.json` 输入 IDs 跑完 108 题，输出双卡相对单卡的准确率/F1 差值与逐题一致率。
