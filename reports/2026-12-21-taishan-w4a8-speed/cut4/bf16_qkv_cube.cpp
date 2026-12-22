// SPDX-License-Identifier: Apache-2.0
// Cut #4A: Pure 20-AIC Single-Launch BF16 Cube Mmad GEMV (Fixpipe<bfloat16_t, float>)
//
// Targets MatMulV2 qkv_a ([M, 4096] x [1536, 4096] BF16, 43 calls/step = 0.893-0.903 ms/step
// in W4A8 K=160 TP2 pie chart, CANN aic_mte2=0.56, aic_scalar=0.72).
//   - Zero AIV involvement, zero FFTS+ MIX overhead, zero intermediate GM workspace!
//   - 20/20 AIC cores saturated; 128 KB Ping/Pong B1 bursts (1 full N0=16 strip of K=4096).
//   - Weight layout in GM: [N/16, K/16, 16(k0), 16(n0)] BF16 (contiguous 128 KB per N1 strip).
//   - Activation x[M, K] BF16 is strided-loaded by AIC MTE2 straight into L1 A1 [K/16, 16(m0), 16(k0)].
//   - Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR> writes exact [M, N] BF16 directly to GM.

#include "kernel_operator.h"
using namespace AscendC;

constexpr int32_t BF_NUM_AIC = 20;
constexpr int32_t BF_M_PAD   = 16;
constexpr int32_t BF_N0      = 16;
constexpr int32_t BF_K0      = 16;
constexpr int32_t BF_K_L0    = 512;          // 32 fractals of k0=16 -> A2=16KB, B2=16KB (2x pingpong = 32KB)
constexpr int32_t BF_MAX_K   = 4096;
constexpr int32_t BF_B1_ELEMS = 4096 * 16;   // 128 KB per Ping/Pong B1 slot (2 x 128 KB = 256 KB)

extern "C" __global__ __aicore__ void bf16_cube_gemv_aic_kernel(
    GM_ADDR x_gm,    // [M, K] BF16 row-major
    GM_ADDR w_gm,    // [N/16, K/16, 16(k0), 16(n0)] BF16
    GM_ADDR y_gm,    // [M, N] BF16 row-major
    uint32_t M,
    uint32_t K,
    uint32_t N)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    const uint32_t aic = (uint32_t)GetBlockIdx();
    if (aic >= (uint32_t)BF_NUM_AIC || M == 0 || M > (uint32_t)BF_M_PAD ||
        (K & 511u) != 0 || K > (uint32_t)BF_MAX_K || (N & 15u) != 0) {
        return;
    }

    const uint32_t N1        = N / (uint32_t)BF_N0;
    const uint32_t baseN1    = N1 / (uint32_t)BF_NUM_AIC;
    const uint32_t remN1     = N1 % (uint32_t)BF_NUM_AIC;
    const uint32_t myN1Start = aic * baseN1 + (aic < remN1 ? aic : remN1);
    const uint32_t myN1Cnt   = baseN1 + (aic < remN1 ? 1u : 0u);
    if (myN1Cnt == 0) return;

    GlobalTensor<bfloat16_t> gX, gW, gY;
    gX.SetGlobalBuffer((__gm__ bfloat16_t *)x_gm);
    gW.SetGlobalBuffer((__gm__ bfloat16_t *)w_gm);
    gY.SetGlobalBuffer((__gm__ bfloat16_t *)y_gm);

    TPipe pipe;
    TQue<QuePosition::A1, 1>  qA1;
    TQue<QuePosition::B1, 2>  qB1;
    TQue<QuePosition::A2, 2>  qA2;
    TQue<QuePosition::B2, 2>  qB2;
    TQue<QuePosition::CO1, 2> qC1;

    pipe.InitBuffer(qA1, 1, BF_M_PAD * BF_MAX_K * sizeof(bfloat16_t));  // 128 KB L1
    pipe.InitBuffer(qB1, 2, BF_B1_ELEMS * sizeof(bfloat16_t));          // 256 KB L1 (2 x 128 KB)
    pipe.InitBuffer(qA2, 2, BF_M_PAD * BF_K_L0 * sizeof(bfloat16_t));   //  16 KB L0A
    pipe.InitBuffer(qB2, 2, BF_K_L0 * BF_N0 * sizeof(bfloat16_t));      //  16 KB L0B
    pipe.InitBuffer(qC1, 2, BF_M_PAD * BF_N0 * sizeof(float));          //   2 KB L0C

    // Pack x[0..M-1, K] directly into L1 A1 [K/16, 16(m0), 16(k0)] via strided MTE2 DataCopy!
    LocalTensor<bfloat16_t> a1 = qA1.AllocTensor<bfloat16_t>();
    DataCopyParams cpA;
    cpA.blockCount = (uint16_t)(K / (uint32_t)BF_K0);  // 256
    cpA.blockLen   = 1;                                 // 16 bf16 = 32B
    cpA.srcStride  = 0;
    cpA.dstStride  = BF_M_PAD - 1;                      // 15 * 32B = 480B
    for (uint32_t m = 0; m < M; ++m) {
        DataCopy(a1[m * (uint32_t)BF_K0], gX[(uint64_t)m * K], cpA);
    }
    qA1.EnQue(a1);
    a1 = qA1.DeQue<bfloat16_t>();

    const uint64_t stripElems = (uint64_t)K * (uint64_t)BF_N0;
    const uint32_t nKSteps    = K / (uint32_t)BF_K_L0;  // 8 for K=4096

    #define ISSUE_BF_B1(IDX) do { \
        LocalTensor<bfloat16_t> _b1 = qB1.AllocTensor<bfloat16_t>(); \
        DataCopy(_b1, gW[(uint64_t)(myN1Start + (IDX)) * stripElems], (uint32_t)stripElems); \
        qB1.EnQue(_b1); \
    } while (0)

    #define ISSUE_BF_AB2(KS_IDX, B1_TENS) do { \
        LocalTensor<bfloat16_t> _a2 = qA2.AllocTensor<bfloat16_t>(); \
        LoadData2DParams _ldA; \
        _ldA.startIndex  = (uint16_t)((KS_IDX) * (uint32_t)(BF_K_L0 / BF_K0)); \
        _ldA.repeatTimes = (uint8_t)(BF_K_L0 / BF_K0); \
        _ldA.srcStride   = 1; \
        _ldA.dstGap      = 0; \
        _ldA.ifTranspose = false; \
        LoadData(_a2, a1, _ldA); \
        qA2.EnQue(_a2); \
        LocalTensor<bfloat16_t> _b2 = qB2.AllocTensor<bfloat16_t>(); \
        LoadData2DParams _ldB; \
        _ldB.startIndex  = (uint16_t)((KS_IDX) * (uint32_t)(BF_K_L0 / BF_K0)); \
        _ldB.repeatTimes = (uint8_t)(BF_K_L0 / BF_K0); \
        _ldB.srcStride   = 1; \
        _ldB.dstGap      = 0; \
        _ldB.ifTranspose = false; \
        LoadData(_b2, (B1_TENS), _ldB); \
        qB2.EnQue(_b2); \
    } while (0)

    ISSUE_BF_B1(0);
    if (myN1Cnt > 1) ISSUE_BF_B1(1);

    for (uint32_t s = 0; s < myN1Cnt; ++s) {
        LocalTensor<float> cLoc = qC1.AllocTensor<float>();
        LocalTensor<bfloat16_t> b1 = qB1.DeQue<bfloat16_t>();

        ISSUE_BF_AB2(0, b1);
        for (uint32_t ks = 0; ks < nKSteps; ++ks) {
            if (ks + 1 < nKSteps) {
                ISSUE_BF_AB2(ks + 1, b1);
            }
            LocalTensor<bfloat16_t> a2 = qA2.DeQue<bfloat16_t>();
            LocalTensor<bfloat16_t> b2 = qB2.DeQue<bfloat16_t>();
            MmadParams mmP;
            mmP.m = BF_M_PAD;
            mmP.n = BF_N0;
            mmP.k = BF_K_L0;
            mmP.cmatrixInitVal = (ks == 0);
            Mmad(cLoc, a2, b2, mmP);
            PipeBarrier<PIPE_M>();
            qA2.FreeTensor(a2);
            qB2.FreeTensor(b2);
        }

        qB1.FreeTensor(b1);
        if (s + 2 < myN1Cnt) ISSUE_BF_B1(s + 2);

        qC1.EnQue(cLoc);
        cLoc = qC1.DeQue<float>();
        FixpipeParamsV220 fxP;
        fxP.nSize     = BF_N0;
        fxP.mSize     = (uint16_t)M;
        fxP.srcStride = BF_M_PAD;
        fxP.dstStride = N;
        fxP.quantPre  = QuantMode_t::F322BF16;
        Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(gY[(myN1Start + s) * BF_N0], cLoc, fxP);
        qC1.FreeTensor(cLoc);
    }

    #undef ISSUE_BF_AB2
    #undef ISSUE_BF_B1
    qA1.FreeTensor(a1);
}

extern "C" void launch_bf16_cube_gemv(
    void *stream, void *x_gm, void *w_gm, void *y_gm,
    uint32_t M, uint32_t K, uint32_t N)
{
    bf16_cube_gemv_aic_kernel<<<BF_NUM_AIC, nullptr, stream>>>(
        (GM_ADDR)x_gm, (GM_ADDR)w_gm, (GM_ADDR)y_gm, M, K, N);
}
