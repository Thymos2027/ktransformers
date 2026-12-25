# 单卡 `TP1 W4A8 K=72` 短输入复读根因定位与修复验证复核报告

> - **运行 ID**：`tp1-w4a8-20261224-213555-ropefix`（2026-12-24 21:35:55 – 21:58:51 CST，总耗时 **22 分 56 秒**）
> - **远端隔离目录**：`taishan:/data/deploy/tp1-w4a8-20261224-213555-ropefix`
> - **本地证据归档**：`runs/tp1-w4a8-20261224-213555-ropefix/`（14 项结果文件远端与本地 SHA-256 逐文件一致，6 项输入通过 `inputs.sha256` 校验）
> - **硬件与清理审计**：仅挂载单卡物理 NPU 2（Ascend 910B4-1，64 GiB），全程 232 次温控采样最高 **`68°C`**、峰值 HBM **`60,592 MiB`**；容器全部清理，NPU 2 / NPU 5 均 `No running processes found`；3 组服务全部 `Decode batch, npu graph: True`（零图回退）。

---

## 一、根因实锤：`.so` 版本错配导致 `9 <= M <= 12` 静默跳过 `Q-RmsNorm + RoPE`

此前 [2026-12-24-taishan-tp1-w4a8-fullstack/REVIEW.md](../2026-12-24-taishan-tp1-w4a8-fullstack/REVIEW.md) 中 `prepare.py` 将 `KT_ROPE_AIV_SO` 指向了 12-17 早期单卡库 `libfused_qnorm_rope_aiv.so`（编译自 `MAX_M = 8` 源码，入口检查 `if (M == 0 || M > 8) return;`），而部署侧 Python 桥接 `kt_rope_aiv.py` 已将生效上限放宽至 `M <= 12`。导致 `9 <= M <= 12` 时桥接层返回 `True` 跳过了原生 PyTorch 路径，而底层 Ascend C 核直接静默空转，43 层 Prefill 丢失 `Q-RmsNorm` 与 `Q/K-RoPE`。

双卡生产脚本（[launch_w4a8_speed.sh](../2026-12-21-taishan-w4a8-speed/scripts/launch_w4a8_speed.sh)）一直使用统一新版 `libfused_qnorm_rope_aiv_tp2.so`（`MAX_M = 12`，同时导出 `H=64` 与 `H=32` 两个核），未受此问题影响。

---

## 二、Stage 1：NPU 2 单层内核门禁（`H=64`, `M = 1..12`）

原始证据：`runs/tp1-w4a8-20261224-213555-ropefix/logs/gate_rope_h64.json`

| 算子库 | `M = 1, 2, 4, 8` (`H=64`) | **`M = 9, 10, 11, 12` (`H=64`)** | 结论 |
| :--- | :---: | :---: | :--- |
| 旧版 `libfused_qnorm_rope_aiv.so` | `dq_max <= 0.00391`, `dkv_max = 0.0`, `noop=(False, False)` | **`noop=(True, True)`（全静默空转，`dq_max = 6.47–8.28`, `dkv_max = 3.84–4.45`）** | 实锤 `M=9..12` 静默失效 |
| **新版 `libfused_qnorm_rope_aiv_tp2.so`** | `dq_max <= 0.00391`, `dkv_max = 0.0`, `noop=(False, False)` | **`100.0% exact`（`dkv_max = 0.00000`, `dq_max <= 0.01562`, `noop=(False, False)`）** | **PASS（全 `M=1..12` 精确通过）** |

---

## 三、Stage 2：端到端 3 组对照验证（严格复现 → 修复消除 → 全栈闭环）

| 验证组（`TP1 W4A8 K=72`, 全开 Cut #1–4B） | RoPE 算子库 | 复读数<br>(`14 原始 / 4 反序 / 4 EOS / 4 Chat`) | `pos0` 分叉<br>(`vs 原生 base_k72`) | 18 组固定前缀首词命中<br>(`len=9..12` / `len=13`) | 6 题 Chat Sanity |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`old_full_k72`** *(旧库复现)* | `libfused_qnorm_rope_aiv.so` | **`4 / 4 / 4 / 0`**<br>(`probe6/11/12/13`) | **`6/14`**<br>*(精确全部 `len=9..12`)* | **`0/14`** / `4/4` | — |
| **`fixed_full_k72`** *(换新库)* | `libfused_qnorm_rope_aiv_tp2.so` | **`0 / 0 / 0 / 0`** | `1/14` *(仅 `probe12` 精确平票)* | **`13/14`** / `4/4` (`17/18`) | — |
| **`fixed_v6_k72`** *(新库 + Prefill v6)* | `libfused_qnorm_rope_aiv_tp2.so` | **`0 / 0 / 0 / 0`** | `1/14` *(仅 `probe12` 精确平票)* | **`13/14`** / `4/4` (`17/18`) | **`6 / 6` PASS** |

- **唯一剩余的 `probe12 (len=9)` 首词差异已查清为 BF16 精确平票**：在 `fixed_full_k72` 与 `fixed_v6_k72` 上，`prefix_probe12_9` 的 top-1 与 top-2 logprob 完全相等（`id=1999: -2.3338098526000977` vs `base_tok=7492: -2.3338098526000977`，差值 **`0.0`**），且生成文本正常（`unique=38, longest=1, loop=False`）；其余 13/14 条 `len=9..12` 固定前缀 100% 命中 `base_k72` 首词，`probe13` 更是 64/64 逐 token 一致。
- **`fixed_full_k72` 与 `fixed_v6_k72` 短输入 100% 逐位一致**：全部 14 条短输入与 18 组固定前缀 logprobs 完全一致。

---

## 四、单卡 `TP1 W4A8 K=72` 修复后终版全栈性能（`fixed_v6_k72`，`Cut #1–4B + Prefill v6`，无 MTP）

| 负载口径 | 首字 TTFT | Decode 吞吐 | TPOT | 整请求总耗时 (`e2e`) | 3 次重复输出 ID 一致 |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **`1,024 → 1,000`** *(3 次热态中位数)* | **`6.657 s`** *(冷 `6.824 s`)* | **`30.44 tok/s`** | `32.85 ms` | `39.48 s` (`25.33 tok/s`) | **True (3/3)** |
| **`4,096 → 1,000`** *(3 次热态中位数)* | **`6.535 s`** *(冷 `9.228 s`)* | **`30.12 tok/s`** | `33.20 ms` | `39.68 s` (`25.20 tok/s`) | **True (3/3)** |
| **旧版聊天 `5,010 → 256`** *(首轮 / 次轮)* | `12.129 s` / **`6.688 s`** | `30.19` / **`30.22 tok/s`** | — | — | `2/2` 非空正常 |

- **单卡 `TP1 W4A8 K=72` 全栈正式验收闭环**：相对同轮 `B0`（原生算子 + CPU Prefill，`4K TTFT 30.39 s`、`Decode 27.22 tok/s`、总耗时 `67.10 s`），修复后的单卡全栈实现 **4K TTFT `4.65×` 加速（`30.39 → 6.54 s`）**、**Decode `+10.7%`（`27.22 → 30.12 tok/s`）**、**端到端总耗时下降 `40.9%`（`67.10 → 39.68 s`）**，且彻底消除了此前短输入复读异常，全部 6/6 聊天检查与 17/18 固定前缀（余 1 项 0-diff 平票）通过。
