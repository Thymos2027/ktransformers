# Step 0：单卡 TP1/K32 Decode 与 Streaming Prefill 关键路径耗时拆解

更新：2026-11-27（北京时间）。本目录对应[源码级性能优化路线图](../OPTIMIZATION_ROADMAP.md)的 **Step 0**：在修改 `kt-kernel` 算子、C++ 回调或实现通用在线专家驻留之前，先对当前基线拆出毫秒级关键路径饼图。

## 诊断回答的问题

1. **Decode（~57 ms/token）拆解**：
   - `kt-kernel` 原生 `KT_MOE_PHASE_TIMING=1` 拆出 4 个 NUMA 分区（`tp0..tp3`）各自的 `quant` / `gateup` / `down` 微秒耗时与 NUMA 尾延迟（straggler）差异。
   - 按每层实际 CPU miss 专家数（`0, 1, 2, 3, 4, 5, 6`）分桶统计：
     - **0-miss 全命中层占比**及其当前白白消耗的 CPU 回调时间；
     - `run_pinned_forward_sync`（CPU 提交+计算+等待）随 miss 数的斜率与截距；
     - 相邻层回调起点间隔 `layer_period = t0[L+1] - t0[L]` 随 miss 数的变化，直接定位 **NPU 侧流隐藏拐点**（多少个 CPU miss 起由 CPU 主导关键路径）与端到端敏感度；
     - 跨 token 间隙（LM head + 采样 + 调度 + 下步 Layer 0 Attention/Router）。
2. **Streaming Prefill（~20 s）拆解**：
   - 逐层拆分 `prefetch_wait`（GGUF mmap→pinned 多线程拷贝）、`h2d`、`chunk_prep`、`ascendc_kernel`（`mxfp4_fused_blk`）、`post_rearrange_transpose`（`cat + int8→fp16→transpose→int8`）、`format_cast_nz_copy`（`FRACTAL_NZ` 转换与写入）、`gmm_compute`（`npu_grouped_matmul`）与 `resident_gather`（动态驻留提取与 mask 更新），以及非 MoE prefill 剩余时间。
3. **插桩开销与等价性核验**：
   - 同机同配置设 `clean`（零插桩）与 `profile`（轻量分段 + `KT_MOE_PHASE_TIMING=1`）两组，核对全部 1000 输出 token IDs 逐位一致，并单独报告插桩本身引入的 TTFT/TPOT 差值。

## 文件入口

- [experiment-plan.md](experiment-plan.md)：冻结配置、阶段矩阵、验收门槛与边界。
- [kt_step0_profile.py](kt_step0_profile.py)：隔离注入 SGLang 的轻量诊断模块（`KT_STEP0_PROFILE=0` 时零操作）。
- [prepare_candidate.py](prepare_candidate.py)：校验固定 SGLang 源码 SHA-256 并打补丁。
- [launch.sh](launch.sh) / [remote_controller.py](remote_controller.py) / [run_guarded.py](run_guarded.py)：沿用既有 NPU2 隔离、温控保护和清理核验的远端受控运行器。
- [analyze_results.py](analyze_results.py)：离线重算并生成 Decode/Prefill 耗时饼图与 `result-summary.json`。
- [test_step0.py](test_step0.py)：本地与远端执行前的单元契约测试。

## 本地验证与运行命令

```powershell
python -X utf8 -m unittest discover -s reports/2026-11-27-taishan-step0-critical-path -p "test_*.py" -v
python -X utf8 reports/2026-11-27-taishan-step0-critical-path/run_guarded.py --run-id step0-first
python -X utf8 reports/2026-11-27-taishan-step0-critical-path/analyze_results.py reports/2026-11-27-taishan-step0-critical-path/runs/<run-id>
```

> 诊断轮（`profile`）结果只用于定位瓶颈占比，不作为正式性能成绩；运行前须确保 `Taishan-NpuCooling` 温控服务正常运行、NPU2 空闲且不触碰 NPU5 旁路任务与原服务停服状态。
