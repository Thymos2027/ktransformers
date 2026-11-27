# Step 0 实验计划：关键路径耗时拆解诊断

更新：2026-11-27（北京时间）。

## 1. 目标与问题定义

在固定单卡基线（TP1/EP1/DP1、K32、96 CPU 线程 / 4 池、streaming prefill + depool + GGUF dedup + dynamic resident + side stream + decode graph）上，回答以下量化问题，作为[源码级性能优化路线图](../OPTIMIZATION_ROADMAP.md)方向 1–4 排期的直接依据：

1. Decode ~57 ms/token 中：
   - 4 个 NUMA 池的原生 CPU `quant` / `gateup` / `down` 各占多少？是否存在 NUMA straggler？
   - 每次回调总耗时（`run_pinned_forward_sync`）与原生内部计算之和的差值（pybind / `do_numa_job` / `merge_results` / 调度）是多少？
   - 0-miss（全命中 NPU）层占比是多少？0-miss 层当前浪费多少回调耗时？
   - 按 `misses = 0..6` 分桶的 `layer_period` 在哪一档出现拐点（CPU 开始超出 NPU 侧流隐藏窗口）？
2. Streaming prefill ~20 s 中：
   - `prefetch_wait`、`h2d`、`chunk_prep`、`ascendc_kernel`、`post_rearrange_transpose`、`format_cast_nz_copy`、`gmm_compute`、`resident_gather` 与非 MoE 部分各占多少秒和百分比？

## 2. 冻结身份与配置

- **设备**：`taishan` NPU2 隔离（`davinci2`），保留 NPU5 并发任务与原服务 `dsv4-kt-20261104` 停服状态。
- **镜像**：`sha256:f03917b88b3696659b70e2e11c3190978af4732d87be05fc624245b9bb6f6b3e`
- **KT 扩展**：`9b21e209ff3cfd63fe1068b18516b686962f69b7f4f8342a4bcef366931ef8c8`（含原生 `KT_MOE_PHASE_TIMING`）
- **SGLang 基线**：`ff46d660d16cbf11ef393c80cc6b3ab7f6259780`（隔离拷贝 + `prepare_candidate.py` 固定 SHA 校验补丁）
- **模型参数**：`--kt-method LLAMAFILE --kt-num-gpu-experts 32 --kt-threadpool-count 4 --kt-cpuinfer 96 --context-length 8192 --chunked-prefill-size 8192 --max-total-tokens 16384 --swa-full-tokens-ratio 0.5 --max-running-requests 1 --mem-fraction-static 0.81 --disable-radix-cache`
- **输入负载**：复用已核验冻结负载 `frozen-workloads.json`（SHA `83584956389bd4d179c2ac78d8f6ff36fba3fb0adc736673c483e19d269de52f`）的 `1024` 与 `4096` 档，固定输出 `1000` token（`temperature=0`, `sampling_seed=20261111`, `ignore_eos=True`）。

## 3. 最小两阶段矩阵

| 阶段 | `KT_STEP0_PROFILE` | `KT_MOE_PHASE_TIMING` | 请求矩阵 | 用途 |
| --- | :---: | :---: | --- | --- |
| `environment` | 0 | 关 | 环境与 AscendC 核探针 | 冻结镜像/扩展/核身份 |
| `clean` | 0 | 关 | 2 短功能 + (1024, 4096) × (1 预热 + 2 正式) × 1000 输出 | 无插桩基线与输出参考 |
| `profile` | 1 | `1`（interval `430`） | 同上 + 每长请求后 1 短 flush | 采集 Decode/Prefill 拆解与原生相位计时 |

- 预计总耗时：约 25–35 分钟（单次模型加载 ~4 分钟，每阶段 6 条 1000 输出请求 ~8 分钟）。
- 不引入任何历史轨迹预备缓存（0 额外 RAM 缓存），还原最真实的通用基线状态。

## 4. 验收门槛与停止条件

1. **输出一致性**：`profile` 阶段全部 6 条长请求的 1000 个 `output_ids` 必须与 `clean` 阶段对应请求逐位一致，证明分段计时与同步未改变数值结果。
2. **执行路径完整**：每条长请求 43 层 streaming prefill 全部命中、无 hybrid 回退、43 层侧流捕获、decode graph 启用；`profile` 阶段每条长请求至少记录 `999 × 43 = 42,957` 次回调（另排除或单独标出调度器预跑的额外 1 步），并产出有效 `[KT_PHASE tp0..tp3]` 原生日志。
3. **温控与清理**：遵循既有 `Taishan-NpuCooling` 只读监控及 ≥90°C 持续 10 秒停止规则；结束后本轮容器全部退出、NPU2 空闲、18082 释放、原服务保持停止、NPU5 旁路任务保留。
4. **边界声明**：`profile` 阶段的 `torch.npu.synchronize()` 仅在 streaming prefill 分段间插入，decode 期间**零设备同步、零标量 D2H**；但插桩自身仍会带来小幅开销，因此所有占比分析均与 `clean` 阶段对照并明示差值。
