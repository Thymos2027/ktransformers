// SPDX-License-Identifier: Apache-2.0
// Cut #3 Cube V2: Static-Tiling 20-AIC Cube Mmad (K_L0=512, 16x fewer Mmad & LoadDataWithTranspose calls!)
//   - For K=1024 (wq_b, q_idx_8k): B1 loads 4 contiguous strips (128 KB burst!), A stays resident in L0A
//     for ALL 52 strips (ZERO A reloads!), each strip executes just 2 Mmad(k=512) + 2 LoadDataWithTranspose(rep=16)!
//   - For K=4096/8192 (wo, dense_up, qkv_a): B1 loads 128 KB bursts, K_L0=512 cuts Mmad calls by 4x and
//     LoadDataWithTranspose calls by 16x (1,792 -> 112)!
//   - Also parallelizes dynquant_pack_l0a_aiv_kernel across M blocks (<<<M>>>) for bs=1..16.

#include "kernel_operator.h"
using namespace AscendC;

constexpr int32_t NUM_AIC = 20;
constexpr int32_t NUM_AIV = 40;
constexpr int32_t M_PAD = 16;
constexpr int32_t N0 = 32;
constexpr int32_t K0 = 32;
constexpr int32_t K_L0 = 512;              // 16 fractals of k0=32 -> A2=8KB (2x8=16KB), B2=16KB (2x16=32KB)!
constexpr int32_t MAX_K = 8192;
constexpr int32_t B1_BYTES = 128 * 1024;   // 128 KB per Ping/Pong L1 weight slot (2 * 128 KB = 256 KB)

// 1. Pure AIV (<<<M>>> blocks, 1 block per token): DynamicQuant x[m, K] -> L0A-ready [K/32, 16, 32]
extern "C" __global__ __aicore__ void dynquant_pack_l0a_aiv_kernel(
    GM_ADDR x_gm,      // [M, K] BF16
    GM_ADDR x_l0a_gm,  // [K/32, 16, 32] INT8 (pre-zeroed or overwritten for m < M)
    GM_ADDR x_sc_gm,   // [16] FP32
    uint32_t M,
    uint32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t m = (uint32_t)GetBlockIdx();
    if (m >= M || M > (uint32_t)M_PAD || (K & 1023u) != 0 || K > (uint32_t)MAX_K) return;

    GlobalTensor<bfloat16_t> gX;
    GlobalTensor<int8_t> gOut;
    GlobalTensor<float> gSc;
    gX.SetGlobalBuffer((__gm__ bfloat16_t *)x_gm);
    gOut.SetGlobalBuffer((__gm__ int8_t *)x_l0a_gm);
    gSc.SetGlobalBuffer((__gm__ float *)x_sc_gm);

    TPipe pipe;
    constexpr int32_t K_CHUNK = 1024;
    TBuf<TPosition::VECCALC> tXbf, tXf, tXabs, tRed, tXi32, tXh, tXi8, tXsc;
    pipe.InitBuffer(tXbf,  MAX_K * sizeof(bfloat16_t));
    pipe.InitBuffer(tXf,   K_CHUNK * sizeof(float));
    pipe.InitBuffer(tXabs, K_CHUNK * sizeof(float));
    pipe.InitBuffer(tRed,  256 * sizeof(float));
    pipe.InitBuffer(tXi32, K_CHUNK * sizeof(int32_t));
    pipe.InitBuffer(tXh,   K_CHUNK * sizeof(half));
    pipe.InitBuffer(tXi8,  K_CHUNK * sizeof(int8_t));
    pipe.InitBuffer(tXsc,  16 * sizeof(float));

    LocalTensor<bfloat16_t> xBf  = tXbf.Get<bfloat16_t>();
    LocalTensor<float>      xF   = tXf.Get<float>();
    LocalTensor<float>      xAbs = tXabs.Get<float>();
    LocalTensor<float>      red  = tRed.Get<float>();
    LocalTensor<int32_t>    xI32 = tXi32.Get<int32_t>();
    LocalTensor<half>       xH   = tXh.Get<half>();
    LocalTensor<int8_t>     xI8  = tXi8.Get<int8_t>();
    LocalTensor<float>      xSc  = tXsc.Get<float>();

    DataCopy(xBf, gX[(uint64_t)m * K], K);
    PipeBarrier<PIPE_ALL>();

    const uint32_t nChunks = K / (uint32_t)K_CHUNK;
    for (uint32_t c = 0; c < nChunks; ++c) {
        Cast(xF, xBf[c * K_CHUNK], RoundMode::CAST_NONE, K_CHUNK);
        PipeBarrier<PIPE_V>();
        Abs(xAbs, xF, K_CHUNK);
        PipeBarrier<PIPE_V>();
        WholeReduceMax(red[c * 16], xAbs, 64, 16, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
    }
    const uint32_t nRed = nChunks * 16;
    float maxAbs = 0.0f;
    if (nRed <= 64) {
        WholeReduceMax(red[128], red, nRed, 1, 1, 1, 1, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_ALL>();
        maxAbs = red.GetValue(128);
    } else {
        WholeReduceMax(red[128], red, 64, 2, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_ALL>();
        float a0 = red.GetValue(128);
        float a1 = red.GetValue(129);
        maxAbs = (a0 > a1) ? a0 : a1;
    }

    const float sc    = (maxAbs > 0.0f) ? (maxAbs / 127.0f) : 1.0f;
    const float invSc = (maxAbs > 0.0f) ? (127.0f / maxAbs) : 0.0f;
    // Write xSc[m] (each block writes its own 32B-aligned slot m*8 floats to avoid cross-block overwrite!)
    xSc.SetValue(0, sc);
    PipeBarrier<PIPE_ALL>();
    DataCopy(gSc[m * 8u], xSc, 8);

    // Quantize each K_CHUNK=1024 and scatter directly to row m of [K/32, 16(m0), 32(k0)] in GM!
    for (uint32_t c = 0; c < nChunks; ++c) {
        if (nChunks > 1) {
            Cast(xF, xBf[c * K_CHUNK], RoundMode::CAST_NONE, K_CHUNK);
            PipeBarrier<PIPE_V>();
        }
        Muls(xF, xF, invSc, K_CHUNK);
        PipeBarrier<PIPE_V>();
        Cast(xI32, xF, RoundMode::CAST_RINT, K_CHUNK);
        PipeBarrier<PIPE_V>();
        Cast(xF, xI32, RoundMode::CAST_NONE, K_CHUNK);
        PipeBarrier<PIPE_V>();
        Cast(xH, xF, RoundMode::CAST_NONE, K_CHUNK);
        PipeBarrier<PIPE_V>();
        Cast(xI8, xH, RoundMode::CAST_RINT, K_CHUNK);
        PipeBarrier<PIPE_ALL>();

        DataCopyParams scP;
        scP.blockCount = K_CHUNK / K0; // 32
        scP.blockLen   = 1;            // 32 bytes
        scP.srcStride  = 0;
        scP.dstStride  = M_PAD - 1;    // 15 * 32B = 480B between k32 fractals
        DataCopy(gOut[(uint64_t)c * M_PAD * K_CHUNK + m * K0], xI8, scP);
        PipeBarrier<PIPE_ALL>();
    }
}

// 2. Pure 20-AIC Static-Tiling Cube Mmad (V2: K_L0=512, repeatTimes=16, 128 KB B1 Ping/Pong bursts!)
extern "C" __global__ __aicore__ void w8a8_cube_mmad_aic_kernel(
    GM_ADDR x_l0a_gm,  // [K/32, 16, 32] INT8
    GM_ADDR w_gm,      // [N/32, K/16, 16(k0), 32(n0)] INT8 (FRACTAL_NZ format=29)
    GM_ADDR c_i32_gm,  // [M, N] INT32
    uint32_t M,
    uint32_t K,
    uint32_t N)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    const uint32_t aic = (uint32_t)GetBlockIdx();
    if (aic >= (uint32_t)NUM_AIC || M == 0 || M > (uint32_t)M_PAD || (K & 1023u) != 0 || K > (uint32_t)MAX_K || (N & 31u) != 0) return;

    const uint32_t N1        = N / (uint32_t)N0;
    const uint32_t baseN1    = N1 / (uint32_t)NUM_AIC;
    const uint32_t remN1     = N1 % (uint32_t)NUM_AIC;
    const uint32_t myN1Start = aic * baseN1 + (aic < remN1 ? aic : remN1);
    const uint32_t myN1Cnt   = baseN1 + (aic < remN1 ? 1u : 0u);
    if (myN1Cnt == 0) return;

    GlobalTensor<int8_t> gX, gW;
    GlobalTensor<int32_t> gC;
    gX.SetGlobalBuffer((__gm__ int8_t *)x_l0a_gm);
    gW.SetGlobalBuffer((__gm__ int8_t *)w_gm);
    gC.SetGlobalBuffer((__gm__ int32_t *)c_i32_gm);

    TPipe pipe;
    TQue<QuePosition::A1, 1>  qA1;
    TQue<QuePosition::B1, 2>  qB1;
    TQue<QuePosition::A2, 2>  qA2;
    TQue<QuePosition::B2, 2>  qB2;
    TQue<QuePosition::CO1, 2> qC1;

    pipe.InitBuffer(qA1, 1, M_PAD * MAX_K * sizeof(int8_t));    // 128 KB L1
    pipe.InitBuffer(qB1, 2, B1_BYTES);                          // 256 KB L1 (2 x 128 KB)
    pipe.InitBuffer(qA2, 2, M_PAD * K_L0 * sizeof(int8_t));     //  16 KB L0A (2 x 8 KB)
    pipe.InitBuffer(qB2, 2, K_L0 * N0 * sizeof(int8_t));        //  32 KB L0B (2 x 16 KB)
    pipe.InitBuffer(qC1, 2, M_PAD * N0 * sizeof(int32_t));      //   4 KB L0C (2 x 2 KB)

    LocalTensor<int8_t> a1 = qA1.AllocTensor<int8_t>();
    DataCopy(a1, gX, M_PAD * K);
    qA1.EnQue(a1);
    a1 = qA1.DeQue<int8_t>();

    const uint32_t maxBatchN1 = (K == 1024u) ? 4u : 1u;
    const uint32_t K_L1 = (K <= 4096u) ? K : 4096u;
    const uint32_t nKParts = K / K_L1;
    const uint32_t nGroups = (myN1Cnt + maxBatchN1 - 1u) / maxBatchN1;
    const uint32_t totalB1Jobs = nGroups * nKParts;
    const uint64_t n1StrideBytes = (uint64_t)K * (uint64_t)N0;

    #define ISSUE_B1(JOB_IDX) do { \
        const uint32_t _grp = (JOB_IDX) / nKParts; \
        const uint32_t _kp  = (JOB_IDX) % nKParts; \
        const uint32_t _s0  = myN1Start + _grp * maxBatchN1; \
        const uint32_t _cnt = (myN1Start + myN1Cnt - _s0 < maxBatchN1) ? (myN1Start + myN1Cnt - _s0) : maxBatchN1; \
        LocalTensor<int8_t> _b1 = qB1.AllocTensor<int8_t>(); \
        const uint64_t _gOff = (uint64_t)_s0 * n1StrideBytes + (uint64_t)_kp * (uint64_t)K_L1 * (uint64_t)N0; \
        DataCopy(_b1, gW[_gOff], _cnt * K_L1 * (uint32_t)N0); \
        qB1.EnQue(_b1); \
    } while (0)

    ISSUE_B1(0);
    if (totalB1Jobs > 1) ISSUE_B1(1);

    // Fast path for K == 1024: keep BOTH halves of A (512 + 512) resident in L0A (qA2) ONCE!
    if (K == 1024u) {
        LocalTensor<int8_t> a2_0 = qA2.AllocTensor<int8_t>();
        LoadData2DParams ldA0;
        ldA0.startIndex = 0; ldA0.repeatTimes = 16; ldA0.srcStride = 1; ldA0.dstGap = 0; ldA0.ifTranspose = false;
        LoadData(a2_0, a1, ldA0);
        qA2.EnQue(a2_0);
        a2_0 = qA2.DeQue<int8_t>();

        LocalTensor<int8_t> a2_1 = qA2.AllocTensor<int8_t>();
        LoadData2DParams ldA1;
        ldA1.startIndex = 16; ldA1.repeatTimes = 16; ldA1.srcStride = 1; ldA1.dstGap = 0; ldA1.ifTranspose = false;
        LoadData(a2_1, a1, ldA1);
        qA2.EnQue(a2_1);
        a2_1 = qA2.DeQue<int8_t>();

        for (uint32_t job = 0; job < totalB1Jobs; ++job) {
            const uint32_t s0  = myN1Start + job * maxBatchN1;
            const uint32_t cnt = (myN1Start + myN1Cnt - s0 < maxBatchN1) ? (myN1Start + myN1Cnt - s0) : maxBatchN1;
            LocalTensor<int8_t> b1 = qB1.DeQue<int8_t>();

            for (uint32_t s = 0; s < cnt; ++s) {
                const uint32_t stripOff = s * 1024u * (uint32_t)N0;
                LocalTensor<int32_t> cLoc = qC1.AllocTensor<int32_t>();

                // Half 0 (k = 0..511): 1 LoadDataWithTranspose(repeatTimes=16, srcStride=1, dstGap=1) + 1 Mmad(k=512)!
                LocalTensor<int8_t> b2_0 = qB2.AllocTensor<int8_t>();
                LoadData2dTransposeParams ldB0;
                ldB0.startIndex = 0; ldB0.repeatTimes = 16; ldB0.srcStride = 1; ldB0.dstGap = 1; ldB0.dstFracGap = 0;
                LoadDataWithTranspose(b2_0, b1[stripOff], ldB0);
                qB2.EnQue(b2_0);

                // Prefetch Half 1 (k = 512..1023) into other B2 slot!
                LocalTensor<int8_t> b2_1 = qB2.AllocTensor<int8_t>();
                LoadDataWithTranspose(b2_1, b1[stripOff + 512u * (uint32_t)N0], ldB0);
                qB2.EnQue(b2_1);

                b2_0 = qB2.DeQue<int8_t>();
                MmadParams mm0;
                mm0.m = M_PAD; mm0.n = N0; mm0.k = K_L0; mm0.cmatrixInitVal = true;
                Mmad(cLoc, a2_0, b2_0, mm0);
                PipeBarrier<PIPE_M>();
                qB2.FreeTensor(b2_0);

                b2_1 = qB2.DeQue<int8_t>();
                MmadParams mm1;
                mm1.m = M_PAD; mm1.n = N0; mm1.k = K_L0; mm1.cmatrixInitVal = false;
                Mmad(cLoc, a2_1, b2_1, mm1);
                PipeBarrier<PIPE_M>();
                qB2.FreeTensor(b2_1);

                qC1.EnQue(cLoc);
                cLoc = qC1.DeQue<int32_t>();
                FixpipeParamsV220 fxP;
                fxP.nSize = N0; fxP.mSize = (uint16_t)M; fxP.srcStride = M_PAD; fxP.dstStride = N; fxP.quantPre = QuantMode_t::NoQuant;
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(gC[(s0 + s) * N0], cLoc, fxP);
                qC1.FreeTensor(cLoc);
            }

            qB1.FreeTensor(b1);
            if (job + 2 < totalB1Jobs) ISSUE_B1(job + 2);
        }
        qA2.FreeTensor(a2_0);
        qA2.FreeTensor(a2_1);
        qA1.FreeTensor(a1);
        return;
    }

    // General path for K = 4096 / 8192 (cnt = 1, K_L1 = 4096, K_L0 = 512 -> 8 Mmad/LoadData per 128 KB burst!)
    LocalTensor<int32_t> cLoc;
    for (uint32_t job = 0; job < totalB1Jobs; ++job) {
        const uint32_t grp = job / nKParts;
        const uint32_t kp  = job % nKParts;
        const uint32_t s0  = myN1Start + grp;

        if (kp == 0) {
            cLoc = qC1.AllocTensor<int32_t>();
        }

        LocalTensor<int8_t> b1 = qB1.DeQue<int8_t>();
        const uint32_t nKSteps = K_L1 / (uint32_t)K_L0; // 8

        for (uint32_t ks = 0; ks < nKSteps; ++ks) {
            const uint32_t kGlobal = kp * K_L1 + ks * (uint32_t)K_L0;

            LocalTensor<int8_t> a2 = qA2.AllocTensor<int8_t>();
            LoadData2DParams ldA;
            ldA.startIndex = (uint16_t)(kGlobal / (uint32_t)K0);
            ldA.repeatTimes = (uint8_t)(K_L0 / K0); // 16
            ldA.srcStride = 1; ldA.dstGap = 0; ldA.ifTranspose = false;
            LoadData(a2, a1, ldA);
            qA2.EnQue(a2);

            LocalTensor<int8_t> b2 = qB2.AllocTensor<int8_t>();
            LoadData2dTransposeParams ldB;
            ldB.startIndex = 0; ldB.repeatTimes = (uint8_t)(K_L0 / K0); // 16
            ldB.srcStride = 1; ldB.dstGap = 1; ldB.dstFracGap = 0;
            LoadDataWithTranspose(b2, b1[ks * (uint32_t)K_L0 * (uint32_t)N0], ldB);
            qB2.EnQue(b2);

            a2 = qA2.DeQue<int8_t>();
            b2 = qB2.DeQue<int8_t>();
            MmadParams mmP;
            mmP.m = M_PAD; mmP.n = N0; mmP.k = K_L0; mmP.cmatrixInitVal = (kGlobal == 0);
            Mmad(cLoc, a2, b2, mmP);
            PipeBarrier<PIPE_M>();
            qA2.FreeTensor(a2);
            qB2.FreeTensor(b2);
        }

        qB1.FreeTensor(b1);
        if (job + 2 < totalB1Jobs) ISSUE_B1(job + 2);

        if (kp + 1 == nKParts) {
            qC1.EnQue(cLoc);
            cLoc = qC1.DeQue<int32_t>();
            FixpipeParamsV220 fxP;
            fxP.nSize = N0; fxP.mSize = (uint16_t)M; fxP.srcStride = M_PAD; fxP.dstStride = N; fxP.quantPre = QuantMode_t::NoQuant;
            Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(gC[s0 * N0], cLoc, fxP);
            qC1.FreeTensor(cLoc);
        }
    }
    #undef ISSUE_B1
    qA1.FreeTensor(a1);
}

// 3. Pure 40-AIV Dequant Epilogue: c_i32 [M, N] * x_sc [m*8] * w_sc [N] -> y [M, N] BF16
extern "C" __global__ __aicore__ void dequant_i32_to_bf16_aiv_kernel(
    GM_ADDR c_i32_gm,
    GM_ADDR x_sc_gm,
    GM_ADDR w_sc_gm,
    GM_ADDR y_gm,
    uint32_t M,
    uint32_t N)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t b = (uint32_t)GetBlockIdx();
    if (b >= (uint32_t)NUM_AIV || M == 0 || M > (uint32_t)M_PAD || (N & 31u) != 0) return;

    const uint32_t N1 = N / (uint32_t)N0;
    const uint32_t base = N1 / (uint32_t)NUM_AIV;
    const uint32_t rem  = N1 % (uint32_t)NUM_AIV;
    const uint32_t s0   = b * base + (b < rem ? b : rem);
    const uint32_t cnt  = base + (b < rem ? 1u : 0u);
    if (cnt == 0) return;

    const uint32_t colOff = s0 * (uint32_t)N0;
    const uint32_t nElems = cnt * (uint32_t)N0;

    GlobalTensor<int32_t> gC;
    GlobalTensor<float> gXsc, gWsc;
    GlobalTensor<bfloat16_t> gY;
    gC.SetGlobalBuffer((__gm__ int32_t *)c_i32_gm);
    gXsc.SetGlobalBuffer((__gm__ float *)x_sc_gm);
    gWsc.SetGlobalBuffer((__gm__ float *)w_sc_gm);
    gY.SetGlobalBuffer((__gm__ bfloat16_t *)y_gm);

    TPipe pipe;
    constexpr int32_t MAX_E = 1024;
    TBuf<TPosition::VECCALC> tXsc, tWsc, tCi32, tCf, tYbf;
    pipe.InitBuffer(tXsc,  128 * sizeof(float));
    pipe.InitBuffer(tWsc,  MAX_E * sizeof(float));
    pipe.InitBuffer(tCi32, MAX_E * sizeof(int32_t));
    pipe.InitBuffer(tCf,   MAX_E * sizeof(float));
    pipe.InitBuffer(tYbf,  MAX_E * sizeof(bfloat16_t));

    LocalTensor<float>      xSc  = tXsc.Get<float>();
    LocalTensor<float>      wSc  = tWsc.Get<float>();
    LocalTensor<int32_t>    cI32 = tCi32.Get<int32_t>();
    LocalTensor<float>      cF   = tCf.Get<float>();
    LocalTensor<bfloat16_t> yBf  = tYbf.Get<bfloat16_t>();

    DataCopy(xSc, gXsc, M * 8u);
    DataCopy(wSc, gWsc[colOff], nElems);
    PipeBarrier<PIPE_ALL>();

    for (uint32_t m = 0; m < M; ++m) {
        const float sc = xSc.GetValue(m * 8u);
        DataCopy(cI32, gC[(uint64_t)m * N + colOff], nElems);
        PipeBarrier<PIPE_ALL>();
        Cast(cF, cI32, RoundMode::CAST_NONE, nElems);
        PipeBarrier<PIPE_V>();
        Muls(cF, cF, sc, nElems);
        PipeBarrier<PIPE_V>();
        Mul(cF, cF, wSc, nElems);
        PipeBarrier<PIPE_V>();
        Cast(yBf, cF, RoundMode::CAST_RINT, nElems);
        PipeBarrier<PIPE_ALL>();
        DataCopy(gY[(uint64_t)m * N + colOff], yBf, nElems);
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" void launch_w8a8_nz_gemv_cube_3stage(
    void *stream, void *x_gm, void *w_gm, void *wscale_gm, void *y_gm,
    void *ws_x_gm, void *ws_xsc_gm, void *ws_c_gm,
    uint32_t M, uint32_t K, uint32_t N)
{
    dynquant_pack_l0a_aiv_kernel<<<M, nullptr, stream>>>(
        (GM_ADDR)x_gm, (GM_ADDR)ws_x_gm, (GM_ADDR)ws_xsc_gm, M, K);
    w8a8_cube_mmad_aic_kernel<<<NUM_AIC, nullptr, stream>>>(
        (GM_ADDR)ws_x_gm, (GM_ADDR)w_gm, (GM_ADDR)ws_c_gm, M, K, N);
    dequant_i32_to_bf16_aiv_kernel<<<NUM_AIV, nullptr, stream>>>(
        (GM_ADDR)ws_c_gm, (GM_ADDR)ws_xsc_gm, (GM_ADDR)wscale_gm, (GM_ADDR)y_gm, M, N);
}

extern "C" void launch_w8a8_cube_only(
    void *stream, void *x_l0a_gm, void *w_gm, void *c_i32_gm,
    uint32_t M, uint32_t K, uint32_t N)
{
    w8a8_cube_mmad_aic_kernel<<<NUM_AIC, nullptr, stream>>>(
        (GM_ADDR)x_l0a_gm, (GM_ADDR)w_gm, (GM_ADDR)c_i32_gm, M, K, N);
}
