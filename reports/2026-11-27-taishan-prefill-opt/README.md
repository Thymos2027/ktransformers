# Streaming Prefill 源码级优化与 A/B 实测：融合 Direct-NZ AscendC 核 + 异步 H2D 流水线

更新：2026-11-27（北京时间）。本实验直接落实 [Step 0 关键路径拆解](../2026-11-27-taishan-step0-critical-path/REVIEW.md) 指出的最大 TTFT 瓶颈：Streaming Prefill（~19.3–19.9 s）中 93%+ 耗在 H2D（34.5%）、AscendC 核（23%–24%）、PyTorch 后处理重排+转置（23%–24%）及 `FRACTAL_NZ` 格式转换+拷贝（11%）。

## 源码级优化内容

1. **Direct-to-FRACTAL_NZ 融合 AscendC 核（`mxfp4_fused_blk_nz`）**：
   - 一次读取原始 GGUF `block_mxfp4`，在 AI Core UB 内完成解交织、MXFP4 反量化、逐行 absmax 量化、**halfblock 重排 + 32×IN→[IN/16, 16, 32] 硬件 `TransDataTo5HD` 转置**，并直接写出最终 `FRACTAL_NZ` 物理字节与 `bf16` scale 到预留槽位。
   - 彻底删除 PyTorch 端的 `torch.cat`、`to(fp16)`、`transpose().contiguous()`、`to(int8)`、`npu_format_cast(29)` 以及 `out_nz[c:ce].copy_`（目标池 **~6.92 s**），并消除每 chunk 临时 HBM 分配。
2. **独立流分块双缓冲异步 H2D 流水线（`h2d_stream` + raw ACL events）**：
   - 取消先将整层 ~3.38 GiB `blk13/blk2` 一次性拷上 HBM 的做法；改为在独立 `h2d_stream` 上以 32 专家为块、双缓冲设备暂存区 + ACL 事件（`h2d_done`/`kern_done`）与 `mxfp4_fused_blk_nz` 重叠执行，同时跨 `w13 → w2` 无缝衔接。
   - 目标隐藏 ~90%+ 的 **6.8–7.0 s** H2D 耗时，消除 `TASK_QUEUE_ENABLE=1` 下每 chunk 的主机同步停顿，并**额外节省 ~2.8 GiB 峰值 HBM**。

## 严格正确性与 A/B 对照口径

- **硬件逐字节门禁（`hardware_gate.py`）**：在真实 910B4-1 上使用 DeepSeek-V4-Flash 第 0 层真实 256 专家 GGUF 数据，逐字节比对优化路径与原始 `mxfp4_layer_to_nz_slots_blk` 输出的全部 `w13`（4.29 GB）、`w2`（2.15 GB）、`s13`、`s2` 物理字节。
- **ABBA 交替独立加载对照**：`base0 → opt0 → opt1 → base1` 四次独立加载，固定冻结 `1024`、`4096` 与 `7168`（长输入）档，验证 TTFT、服务端 prefill、decode TPOT、HBM 占用与全部输出 token IDs 一致性。
