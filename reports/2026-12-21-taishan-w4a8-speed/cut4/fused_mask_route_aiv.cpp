// SPDX-License-Identifier: Apache-2.0
// Cut #4B v2: Pure-AIV 1-Block Fused Expert Routing Mask Kernel (0-ULP Bit-Exact!)
// Supports int32/int64 topk_ids x int32/int64 logical_to_gpu_index x 16-bit/32-bit topk_weights.

#include "kernel_operator.h"
using namespace AscendC;

constexpr int32_t MAX_E = 512;
constexpr int32_t MAX_N = 1024;

template <typename IdT, typename LutT, typename WT>
__aicore__ inline void fused_mask_routing_impl(
    GM_ADDR topk_ids_gm,
    GM_ADDR topk_weights_gm,
    GM_ADDR mask_gm,
    GM_ADDR lut_gm,
    GM_ADDR safe_ids_gm,
    GM_ADDR safe_weights_gm,
    uint32_t N,
    uint32_t E)
{
    if (GetBlockIdx() != 0 || N == 0 || N > (uint32_t)MAX_N || E == 0 || E > (uint32_t)MAX_E) {
        return;
    }

    const uint32_t nPadIds = ((N * (uint32_t)sizeof(IdT) + 31u) & ~31u) / (uint32_t)sizeof(IdT);
    const uint32_t nPadW   = ((N * (uint32_t)sizeof(WT) + 31u) & ~31u) / (uint32_t)sizeof(WT);
    const uint32_t ePadM   = (E + 31u) & ~31u;
    const uint32_t ePadLut = ((E * (uint32_t)sizeof(LutT) + 31u) & ~31u) / (uint32_t)sizeof(LutT);

    GlobalTensor<IdT>     gIds, gOutIds;
    GlobalTensor<LutT>    gLut;
    GlobalTensor<WT>      gW, gOutW;
    GlobalTensor<uint8_t> gMask;
    gIds.SetGlobalBuffer((__gm__ IdT *)topk_ids_gm);
    gW.SetGlobalBuffer((__gm__ WT *)topk_weights_gm);
    gMask.SetGlobalBuffer((__gm__ uint8_t *)mask_gm);
    gLut.SetGlobalBuffer((__gm__ LutT *)lut_gm);
    gOutIds.SetGlobalBuffer((__gm__ IdT *)safe_ids_gm);
    gOutW.SetGlobalBuffer((__gm__ WT *)safe_weights_gm);

    TPipe pipe;
    TBuf<TPosition::VECCALC> tIds, tW, tMask, tLut, tOutIds, tOutW;
    pipe.InitBuffer(tIds,    MAX_N * sizeof(IdT));
    pipe.InitBuffer(tW,      MAX_N * sizeof(WT));
    pipe.InitBuffer(tMask,   MAX_E * sizeof(uint8_t));
    pipe.InitBuffer(tLut,    MAX_E * sizeof(LutT));
    pipe.InitBuffer(tOutIds, MAX_N * sizeof(IdT));
    pipe.InitBuffer(tOutW,   MAX_N * sizeof(WT));

    LocalTensor<IdT>     ids  = tIds.Get<IdT>();
    LocalTensor<WT>      w    = tW.Get<WT>();
    LocalTensor<uint8_t> mask = tMask.Get<uint8_t>();
    LocalTensor<LutT>    lut  = tLut.Get<LutT>();
    LocalTensor<IdT>     oIds = tOutIds.Get<IdT>();
    LocalTensor<WT>      oW   = tOutW.Get<WT>();

    DataCopy(ids,  gIds,  nPadIds);
    DataCopy(w,    gW,    nPadW);
    DataCopy(mask, gMask, ePadM);
    DataCopy(lut,  gLut,  ePadLut);
    PipeBarrier<PIPE_ALL>();

    for (uint32_t i = 0; i < N; ++i) {
        const IdT eid = ids.GetValue(i);
        const uint8_t keep = (eid >= 0 && (uint64_t)eid < (uint64_t)E) ? mask.GetValue((uint32_t)eid) : (uint8_t)0;
        if (keep) {
            oIds.SetValue(i, (IdT)lut.GetValue((uint32_t)eid));
            oW.SetValue(i, w.GetValue(i));
        } else {
            oIds.SetValue(i, (IdT)0);
            oW.SetValue(i, (WT)0);
        }
    }
    PipeBarrier<PIPE_ALL>();

    DataCopyExtParams pIds{1, N * (uint32_t)sizeof(IdT), 0, 0, 0};
    DataCopyExtParams pW{1, N * (uint32_t)sizeof(WT), 0, 0, 0};
    DataCopyPad(gOutIds, oIds, pIds);
    DataCopyPad(gOutW,   oW,   pW);
}

#define DEFINE_FMR_KERNEL(NAME, IDT, LUTT, WT) \
extern "C" __global__ __aicore__ void fmr_##NAME##_kernel( \
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d, GM_ADDR e, GM_ADDR f, uint32_t N, uint32_t E) { \
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY); \
    fused_mask_routing_impl<IDT, LUTT, WT>(a, b, c, d, e, f, N, E); \
} \
extern "C" void launch_fmr_##NAME( \
    void *stream, void *a, void *b, void *c, void *d, void *e, void *f, uint32_t N, uint32_t E) { \
    fmr_##NAME##_kernel<<<1, nullptr, stream>>>( \
        (GM_ADDR)a, (GM_ADDR)b, (GM_ADDR)c, (GM_ADDR)d, (GM_ADDR)e, (GM_ADDR)f, N, E); \
}

DEFINE_FMR_KERNEL(i32_l32_w16, int32_t, int32_t, uint16_t)
DEFINE_FMR_KERNEL(i32_l32_w32, int32_t, int32_t, uint32_t)
DEFINE_FMR_KERNEL(i32_l64_w16, int32_t, int64_t, uint16_t)
DEFINE_FMR_KERNEL(i32_l64_w32, int32_t, int64_t, uint32_t)
DEFINE_FMR_KERNEL(i64_l64_w16, int64_t, int64_t, uint16_t)
DEFINE_FMR_KERNEL(i64_l64_w32, int64_t, int64_t, uint32_t)

// Legacy aliases for gate_cut4.py compatibility
extern "C" void launch_fused_mask_routing_bf16(
    void *stream, void *a, void *b, void *c, void *d, void *e, void *f, uint32_t N, uint32_t E) {
    launch_fmr_i32_l32_w16(stream, a, b, c, d, e, f, N, E);
}
extern "C" void launch_fused_mask_routing_f32(
    void *stream, void *a, void *b, void *c, void *d, void *e, void *f, uint32_t N, uint32_t E) {
    launch_fmr_i32_l32_w32(stream, a, b, c, d, e, f, N, E);
}
