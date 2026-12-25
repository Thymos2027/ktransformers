# P0-C：静态热点四域跨域泛化、异构性能定量模型验证与 W8→W4 因果消融

- **运行 ID**：`p0c-gen-20261225-070112`（2026-12-25 07:01:12 CST 启动）
- **远端目录**：`taishan:/data/deploy/p0c-gen-20261225-070112`
- **本地快照**：`runs/p0c-gen-20261225-070112/`（4 项输入经 `inputs.sha256` 校验，镜像固定 `sha256:f03917b88b3696659b70e2e11c3190978af4732d87be05fc624245b9bb6f6b3e`）
- **复用引擎与对齐口径**：只读挂载 `/data/deploy/dsv4-w4a8-balance-20261224/sglang`（原生 `probe.json` 路由探针 + `prof_arm.json` 同请求 `npu.Event` 图内计时），全 6 组统一 `MF=0.90, MAX_TOTAL=147456, CTX=8192, SWA_RATIO=0.5, PREFILL_STREAM=0, SHARED_OVERLAP=1, 无 MTP, 无 Cut #1–#4, 96 CPU 线程`——**与 12-24 强制分流曲线 `T(m)` 100% 同栈对齐**，实现零参数重拟合的跨提示模型外推检验。

## 40 条零重合域外真实测试集（`p0c_prompts.json`）

与构建 `dsv4_routing_freq.pt` 的 144 条校准语料（`mix_calib + gsm8k[0:32] + mbpp[0:32] + alpaca[0:32]`）**100% 零重合**：

| 领域 | 数量 | 数据源（已录 SHA-256） | 字符长度（min / med / max） |
| :--- | :---: | :--- | :---: |
| **`code`** | 10 | `LiveCodeBench release_v5` | `924 / 1,368 / 2,222` |
| **`math`** | 10 | `AIME 2025`（竞赛数学） | `173 / 421 / 729` |
| **`chat`** | 10 | `MT-Bench`（写作/角色/推理/人文/STEM） | `121 / 223 / 1,028` |
| **`zh_long`** | 10 | `C-Eval val` 10 个学科中文长文题库聚合 | `1,450 / 1,846 / 1,918` |

## 6 组串行实验矩阵（预计总耗时 ~1.2–1.5 小时）

| 序号 | 组名 | 配置 | 测量范围 |
| :---: | :--- | :--- | :--- |
| 1 | **`tp2_w4_k160_freq`** | `TP2 / W4A8 / K=160 / frequency` *(读缓存)* | **40 条 B1**（洁净 `r1` + 同请求 `dev_ms` + 60 步路由探针含早/中/晚段漂移与零拟合 `T(m)` 误差）+ **12 组自然并发**（4 域单域 + 2 混合 `B4`/`B8`，含批内互异专家数） |
| 2 | **`tp1_w4_k72_freq`** | `TP1 / W4A8 / K=72 / frequency` *(读缓存)* | **40 条 B1**（同上，验证单卡热点泛化与 TP1 `T(m)` 预测模型）+ **4 组混合 `B4`/`B8`** |
| 3 | **`abl_w8_k64_prefix`** | `TP2 / W8A8 / K=64 / prefix` | **因果消融 Arm A**：16 条 4 域对齐 B1 + 4 组混合 `B4`/`B8` |
| 4 | **`abl_w8_k64_freq`** | `TP2 / W8A8 / K=64 / frequency` | **因果消融 Arm B（纯热点排布增益 `A→B`）**：同上 |
| 5 | **`abl_w4_k64_freq`** | `TP2 / W4A8 / K=64 / frequency` | **因果消融 Arm C（纯 W4A8 算子效应 `B→C`）**：同上 |
| 6 | **`abl_w4_k128_freq`** | `TP2 / W4A8 / K=128 / frequency` | **因果消融 Arm D（容量扩张中点 `C→D→E`）**：同上（Arm E 复用组 1 严格对齐子集） |

## 进度查看命令

```powershell
ssh taishan 'cd /data/deploy/p0c-gen-20261225-070112 && cat status.json && cat point.json 2>/dev/null; tail -12 stdout.log'
```
