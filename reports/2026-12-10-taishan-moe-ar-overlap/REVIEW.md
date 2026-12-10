# TaiShan Decode MoE `HCCL AllReduce` 与 CPU MoE 重叠单变量 A/B 报告（Priority 2）

- **实验日期**：2026-12-10（北京时间）
- **Run ID**：[`moe-ar-overlap-20261210`](runs/moe-ar-overlap-20261210/)（双臂全绿通过，`cleanup_verified=true`）
- **机制实现**：[kt_shm_bridge.cpp](kt_shm_bridge.cpp) + [prepare_moe_ar_overlap.py](prepare_moe_ar_overlap.py)。在 `KT_OVERLAP_MOE_AR=1` 下，将 43 层 MoE 的 `HCCL AllReduce(NPU_MoE + Shared)` 提前到 `wait_event(side_stream)` 之前与 CPU MoE 并行执行；Rank 0 `side_stream` 通过纯 C++ `aclrtLaunchCallback` 将 `24–64 KB` CPU MoE 输出写入无锁 `/dev/shm`，Rank 1 `side_stream` 回调自旋读取后本地 PCIe H2D 并在 AllReduce 之后本地相加。
- **温控与审计**：365 次 3 秒遥测，NPU 2 / 5 最高 **`68°C / 64°C`**，风扇最低 **`7,650 RPM`**，`ar_opt` 实测 `43/43` 层双 rank 全激活、短功能 `2/2` 通过、全程 `graphF = 0`。

---

## 一、单变量 A/B 实测结果（`ar_opt (1)` vs `ar_base (0)`）

| 场景 | `ar_base` (`KT_OVERLAP_MOE_AR=0`) | `ar_opt` (`KT_OVERLAP_MOE_AR=1`) | 变化幅度 | 备注 |
| :--- | :---: | :---: | :---: | :--- |
| **`B=1 1K → 1000`** | `32.71 tok/s` (`30.57 ms`, `s400 32.38`, `acc 2.217`) | `31.79 tok/s` (`31.45 ms`, `s400 32.17`, `acc 2.151`) | `−2.80%` (`+0.88 ms`) | BF16 结合序舍入在 tok 36 分叉致 `acc` 略降 |
| **`B=1 4K → 1000`** | `32.74 tok/s` (`30.54 ms`, `s400 33.47`, `acc 2.310`) | `32.77 tok/s` (`30.52 ms`, **`s400 33.88`**, `acc 2.310`) | `+0.07%` (`s400 +1.2%`) | 同接受长度下基本打平 |
| **`B=2 2×1024 → 512`**（2 轮均） | `51.87 tok/s` (`36.65 ms`) | `51.97 tok/s` (`37.28 ms`) | `+0.19%` | 基本打平 |
| **`B=4 4×1024 → 512`**（2 轮均 / `r1`） | **`67.56 tok/s`**（热态 `r1` **`73.20 / e2e 60.43`**） | `66.96 tok/s`（`r1 70.49`） | `−0.88%` | `ar_base r1` 刷新 `B=4` 纪录 |
| **`B=8 8×1024 → 320`**（2 轮均 / `r1`） | **`78.53 tok/s`**（`r1` **`79.09 / e2e 66.22`**） | `76.44 tok/s`（`104.64 ms`） | **`−2.66%`** (`+2.77 ms`) | 跨 Socket 自旋竞争 CPU 核与缓存一致性 |

---

## 二、结论与工程定性（诚实负 ROI 结案）

1. **机制可行但净 ROI 为零/负**：虽然成功把 43 次 MoE `HCCL AllReduce`（`~3.0–3.2 ms`）100% 隐藏在 CPU MoE 等待空洞内，但额外引入的 **43 次 Rank 0 第二段 `aclrtLaunchCallback` 往返 + 43 次 Rank 1 新增 `side_stream` 回调 + Rank 1 跨 Socket `/dev/shm` 自旋等待（在重 CPU 负载 `B=8` 下争抢 Kunpeng 920 缓存一致性）+ Rank 1 本地 H2D** 合计消耗约 `~3.0–3.5 ms`，几乎完全抵消了 AllReduce 收益，且因 `(NPU0+NPU1)+CPU` 改变 BF16 加法结合序不再保持 100% Bit-Exact。
2. **生产决策**：明确**保持 `KT_OVERLAP_MOE_AR=0`**（零额外回调、100% Bit-Exact，同时 `ar_base` 再次复现全栈合体 `B=4 r1 = 73.20 tok/s`、`B=8 r1 = 79.09 tok/s` 峰值成绩）。
