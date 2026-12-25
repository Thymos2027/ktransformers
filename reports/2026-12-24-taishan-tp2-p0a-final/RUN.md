# 双卡 `TP2 W4A8 K=160` P0-A 终版一致性、GPQA-198 验收与 ABBA 复现实验

- **运行 ID**：`tp2-w4a8-20261224-235344-p0a`（2026-12-24 23:53:44 CST 启动）
- **远端目录**：`taishan:/data/deploy/tp2-w4a8-20261224-235344-p0a`
- **本地输入快照**：`runs/tp2-w4a8-20261224-235344-p0a/`（7 项输入均经 `inputs.sha256` 校验，镜像固定 `sha256:f03917b88b3696659b70e2e11c3190978af4732d87be05fc624245b9bb6f6b3e`）
- **复用缓存与只读挂载**：`w4a8_cache`（86/86 TP2 `K=160 pc_ssz` 分片，只读挂载）、`libfused_qnorm_rope_aiv_tp2.so`（`MAX_M=12`）、`cut4`（`libbf16_qkv_cube.so` + `libfused_mask_route_aiv.so` v2）。

## 7 组串行实验计划（全自动运行，每组独立启停与双卡温控守卫 `< 88°C`）

| 阶段 | Arm | 配置要点 | 验证内容 |
| :--- | :--- | :--- | :--- |
| **A1** | `arm4_a1` | `Cut #1–#3`, `ENABLE_CUT4=0`, `MTP2 (B<=4)`, `MF=0.90`, `COALESCE=8@30ms` | 16 条冻结 B1 + 4 条同栈重复 + B4 冻结并发（2 轮）+ 6 题 Sanity（含 `math_2` 延长至 512 tok） |
| **A1** | `arm5_a1` | **仅切换 `ENABLE_CUT4=1`**（叠加 Cut #4A/#4B） | 同上，并自动逐条比对 `arm4_a1` 输出 ID；若存在任意分叉，立即对首个分叉前缀采集 top-5 logprobs 诊断 |
| **A2** | `arm5_gpqa` | `Arm 5-Full`, `MF=0.90`, `COALESCE=1@30ms`（与 Arm 4 GPQA 100% 同参数） | 全量 **198 题 GPQA-Diamond Non-Think**（`eval_think_high.py`, `c=4`, `temp=1.0`, `top_p=1.0`, `max_new=2048`, `seed_base=20261220`） |
| **A3** | `ab_nomtp_a` | `Arm 5B-Full`（无 MTP, `MF=0.88`, `COALESCE=8@30ms`, `Cut #1–#4B`） | 9 形状（`B1 1K→128/512/1000`, `4K→512/1000`, `B4/B8 1K→128/256`）×（1 冷 + 3 热波次），采集逐波 TTFT/TPOT/E2E/最大停顿/拆批/图回退 |
| **A3** | `ab_mtp_a` | `Arm 5-Full`（自适应 MTP2, `MF=0.90`, `COALESCE=8@30ms`, `Cut #1–#4B`） | 同上，额外 UTC 对齐解析服务端每波 `accept len`、`accept rate` 与异常停顿窗 |
| **A3** | `ab_mtp_b` | 同 `ab_mtp_a`（独立冷启复现） | ABBA 第 3 组 |
| **A3** | `ab_nomtp_b` | 同 `ab_nomtp_a`（独立冷启复现） | ABBA 第 4 组 |

## 进度查看命令

```powershell
ssh taishan 'cd /data/deploy/tp2-w4a8-20261224-235344-p0a && cat status.json && cat point.json 2>/dev/null; tail -12 stdout.log'
```
