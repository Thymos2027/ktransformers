# TaiShan 双卡 TP2 全栈合体 Step 1（Prefill v4 `I=1024` + Decode D1+D2）

在 Step 0（HCCL 与双卡独立 PCIe）与 Step 0b（TP2 `I=1024` AscendC 核、strided STNP copy 与数值精度门禁）全部通过后，本轮完成双卡 **「TP2 + 双卡分片 Prefill v4 (`CHUNK=16`) + Inline Top-K (`K=64` → `K=80`) + Decode D1+D2 + `KT_SIDE_STREAM=1` + CPU 核隔离 (`--kt-cpuinfer 80`, `COPY_THREADS=20`)」** 端到端上线与验收。

对标基线：
- 单卡默认生产全栈（`TP1 + K=32 + Prefill v4 + Decode D1+D2`）：冻结 `1K/4K→1K`（`TTFT 9.45/9.69 s`，稳态 Decode `22.2–23.2 tok/s`）及真实公开数据集 `Arena-Hard v2.0` + `LongBench qasper`（`21.5–22.9 tok/s`）。
