# Prefill v4 Experiment Plan: NUMA-Separated ARM64 STNP Prefetch + Direct-FRACTAL_NZ v3 (`chunk=8`)

- **Goal**: Eliminate the `+55 ms/layer` DDR4/PCIe contention caused by concurrent `_fill_stage(L+1)` against v3 H2D (`143 ms -> 195 ms/layer`) without adding any extra pinned host RAM (0 GB RAM overhead vs GGUF dedup baseline, 0 decode pin tax).
- **Mechanism**:
  1. Place ping-pong pinned host buffers (`w13`, `w2`) on **NUMA Nodes 2 & 3** (Socket 1's two independent DDR4 controllers, completely off NPU 2's Socket 0 / Node 0 PCIe Root Complex).
  2. Replace 32 unpinned Python `torch.copy_` threads (non-contiguous `b13[:, :I]` TensorIterator) with persistent C++ NUMA-pinned pthread pools (`24` threads/node) using ARM64 `STNP` non-temporal stores (zero GIL, zero write-allocate RFO DDR traffic, zero L2/L3 cache pollution).
  3. Use `chunk=8` (`KT_PREFILL_OPT_CHUNK=8`) and kick off Chunk 0 H2D into `dev_bufs[0]` before `current_stream.synchronize()` so Chunk 0 H2D overlaps Layer `L-1`'s Attention + GMM + resident gather.
- **Protocol**: Exact same guarded ABBA (`environment` -> `base0 -> opt0 -> opt1 -> base1`, TP1/K32/96t/4-pool on NPU 2, `1024/4096/7168 -> 64` + `4096 -> 1000`, 52/52 bit-exact parity, `Taishan-NpuCooling` read-only 90°C/10s guard).
