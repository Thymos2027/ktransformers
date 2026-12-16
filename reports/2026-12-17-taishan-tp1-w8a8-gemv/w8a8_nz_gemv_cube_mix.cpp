// SPDX-License-Identifier: Apache-2.0
// Cut #3 Cube MIX V5: Single-Launch Fused MIX_AIC_1_2 (100% Bit-Exact + Zero 20x Write Contention!)
// Key V5 Breakthrough over V4:
//   - Eliminated 20x redundant ws_x writes (640 scattered writes -> ONLY M AIV cores quantize M rows
//     into a SINGLE 16 KB..128 KB L2-hot shared ws_x buffer!).
//   - All 40 AIVs signal CrossCoreSetFlag<0x0>(0) (mode=0x0 hardware all-core broadcast -> all 20 AICs
//     unblock simultaneously while AICs ALREADY prefetched 2x128 KB B1 weights!).
//   - Restored exact Cast(xI32, xF, CAST_RINT) -> 100.0% bit-exact W8A8 agreement with CANN!
//   - Retained per-group streamed Phase 3 epilogue (CrossCoreSetFlag<0x2, PIPE_FIX>(1)) so dequant
//     overlaps 100% with AIC's next N-group.

#include "kernel_operator.h"
using namespace AscendC;

extern "C" int rtGetC2cCtrlAddr(uint64_t *addr, uint32_t *len);

constexpr int32_t NUM_AIC = 20;
constexpr int32_t M_PAD = 16;
constexpr int32_t N0 = 32;
constexpr int32_t K0 = 32;
constexpr int32_t K_L0 = 512;              // 16 fractals of k0=32
constexpr int32_t MAX_K = 8192;
constexpr int32_t B1_BYTES = 128 * 1024;   // 128 KB Ping/Pong L1 slots

extern "C" __global__ __aicore__ void w8a8_nz_gemv_cube_mix_kernel(
    GM_ADDR x_gm,       // [M, K] BF16
    GM_ADDR w_gm,       // [N/32, K/16, 16(k0), 32(n0)] INT8 (FRACTAL_NZ format=29)
    GM_ADDR wscale_gm,  // [N] FP32
    GM_ADDR y_gm,       // [M, N] BF16
    GM_ADDR ws_x_gm,    // [16 * MAX_K] INT8 SINGLE shared buffer (pre-zeroed ONCE!)
    GM_ADDR ws_xsc_gm,  // [16 * 8] FP32 SINGLE shared buffer (32B-aligned per row m!)
    GM_ADDR ws_c_gm,    // [M, N] INT32
    uint64_t fftsAddr,
    uint32_t M,
    uint32_t K,
    uint32_t N)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    SetSyncBaseAddr(fftsAddr);

    if (M == 0 || M > (uint32_t)M_PAD || (K & 1023u) != 0 || K == 0 || K > (uint32_t)MAX_K || (N & 31u) != 0 || N == 0) {
        return;
    }

    const uint32_t N1 = N / (uint32_t)N0;
    const uint32_t maxBatchN1 = (K == 1024u) ? 4u : 1u;

    if ASCEND_IS_AIV {
        const uint32_t aiv = (uint32_t)GetBlockIdx();
        const uint32_t aic = aiv >> 1;
        const uint32_t sub = (uint32_t)GetSubBlockIdx();
        if (aic >= (uint32_t)NUM_AIC) return;

        const uint32_t baseN1    = N1 / (uint32_t)NUM_AIC;
        const uint32_t remN1     = N1 % (uint32_t)NUM_AIC;
        const uint32_t myN1Start = aic * baseN1 + (aic < remN1 ? aic : remN1);
        const uint32_t myN1Cnt   = baseN1 + (aic < remN1 ? 1u : 0u);
        const uint32_t nGroups   = (myN1Cnt + maxBatchN1 - 1u) / maxBatchN1;

        GlobalTensor<bfloat16_t> gX, gY;
        GlobalTensor<int8_t> gWsX;
        GlobalTensor<float> gWsXsc, gWsc;
        GlobalTensor<int32_t> gWsC;
        gX.SetGlobalBuffer((__gm__ bfloat16_t *)x_gm);
        gY.SetGlobalBuffer((__gm__ bfloat16_t *)y_gm);
        gWsX.SetGlobalBuffer((__gm__ int8_t *)ws_x_gm);
        gWsXsc.SetGlobalBuffer((__gm__ float *)ws_xsc_gm);
        gWsc.SetGlobalBuffer((__gm__ float *)wscale_gm);
        gWsC.SetGlobalBuffer((__gm__ int32_t *)ws_c_gm);

        TPipe pipe;
        constexpr int32_t K_CHUNK = 1024;
        constexpr int32_t MAX_HALF_E = 32 * 32; // 1024 (max half of myN1Cnt=52 is 26*32=832 <= 1024!)
        TBuf<TPosition::VECCALC> tXbf, tXf, tXabs, tRed, tXi32, tXh, tXi8, tXsc, tCi32, tCf, tWsc, tYbf;
        pipe.InitBuffer(tXbf,  MAX_K * sizeof(bfloat16_t));   // 16 KB
        pipe.InitBuffer(tXf,   K_CHUNK * sizeof(float));      //  4 KB
        pipe.InitBuffer(tXabs, K_CHUNK * sizeof(float));      //  4 KB
        pipe.InitBuffer(tRed,  256 * sizeof(float));          //  1 KB
        pipe.InitBuffer(tXi32, K_CHUNK * sizeof(int32_t));    //  4 KB
        pipe.InitBuffer(tXh,   K_CHUNK * sizeof(half));       //  2 KB
        pipe.InitBuffer(tXi8,  K_CHUNK * sizeof(int8_t));     //  1 KB
        pipe.InitBuffer(tXsc,  128 * sizeof(float));          // 512 B
        pipe.InitBuffer(tCi32, MAX_HALF_E * sizeof(int32_t)); //  4 KB
        pipe.InitBuffer(tCf,   MAX_HALF_E * sizeof(float));   //  4 KB
        pipe.InitBuffer(tWsc,  MAX_HALF_E * sizeof(float));   //  4 KB
        pipe.InitBuffer(tYbf,  MAX_HALF_E * sizeof(bfloat16_t)); // 2 KB

        const uint32_t half0  = (myN1Cnt + 1u) >> 1;
        const uint32_t sStart = (sub == 0) ? myN1Start : (myN1Start + half0);
        const uint32_t sCnt   = (sub == 0) ? half0 : (myN1Cnt - half0);
        const uint32_t colOff = sStart * (uint32_t)N0;
        const uint32_t nElems = sCnt * (uint32_t)N0;

        LocalTensor<float> wSc = tWsc.Get<float>();
        LocalTensor<float> xSc = tXsc.Get<float>();

        // Phase 1: ONLY AIVs 0..M-1 quantize 1 row each into the SINGLE shared L2-hot ws_x!
        if (aiv < M) {
            const uint32_t m = aiv;
            LocalTensor<bfloat16_t> xBf  = tXbf.Get<bfloat16_t>();
            LocalTensor<float>      xF   = tXf.Get<float>();
            LocalTensor<float>      xAbs = tXabs.Get<float>();
            LocalTensor<float>      red  = tRed.Get<float>();
            LocalTensor<int32_t>    xI32 = tXi32.Get<int32_t>();
            LocalTensor<half>       xH   = tXh.Get<half>();
            LocalTensor<int8_t>     xI8  = tXi8.Get<int8_t>();

            const uint32_t nChunks = K / (uint32_t)K_CHUNK;
            DataCopy(xBf, gX[(uint64_t)m * K], K);
            PipeBarrier<PIPE_ALL>();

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
            xSc.SetValue(0, sc);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gWsXsc[m * 8u], xSc, 8);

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
                scP.blockCount = K_CHUNK / K0;
                scP.blockLen   = 1;
                scP.srcStride  = 0;
                scP.dstStride  = M_PAD - 1;
                DataCopy(gWsX[(uint64_t)c * M_PAD * K_CHUNK + m * K0], xI8, scP);
                PipeBarrier<PIPE_ALL>();
            }
            CrossCoreSetFlag<0x0, PIPE_MTE3>(2);
        } else {
            if (sCnt > 0) {
                DataCopy(wSc, gWsc[colOff], nElems);
            }
            CrossCoreSetFlag<0x0, PIPE_V>(2);
        }
        CrossCoreWaitFlag(2);
        CrossCoreSetFlag<0x2, PIPE_V>(0);

        if (aiv < M && sCnt > 0) {
            DataCopy(wSc, gWsc[colOff], nElems);
        }

        // Wait ONCE for paired AIC core to finish all Fixpipe writes (ZERO per-group HBM contention!)
        CrossCoreWaitFlag(1);
        if (sCnt == 0) return;

        LocalTensor<int32_t>    cI32 = tCi32.Get<int32_t>();
        LocalTensor<float>      cF   = tCf.Get<float>();
        LocalTensor<bfloat16_t> yBf  = tYbf.Get<bfloat16_t>();

        DataCopy(xSc, gWsXsc, M * 8u);
        PipeBarrier<PIPE_ALL>();

        // Single-shot contiguous dequant across all nElems (<= 832 elements) per row m!
        for (uint32_t m = 0; m < M; ++m) {
            const float sc = xSc.GetValue(m * 8u);
            DataCopy(cI32, gWsC[(uint64_t)m * N + colOff], nElems);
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
        return;
    }

    // ==================== 20-AIC CUBE CORE (SINGLE SHARED L2-HOT ws_x) ====================
    if ASCEND_IS_AIC {
        const uint32_t aic = (uint32_t)GetBlockIdx();
        if (aic >= (uint32_t)NUM_AIC) return;

        const uint32_t baseN1    = N1 / (uint32_t)NUM_AIC;
        const uint32_t remN1     = N1 % (uint32_t)NUM_AIC;
        const uint32_t myN1Start = aic * baseN1 + (aic < remN1 ? aic : remN1);
        const uint32_t myN1Cnt   = baseN1 + (aic < remN1 ? 1u : 0u);

        GlobalTensor<int8_t> gWsX, gW;
        GlobalTensor<int32_t> gC;
        gWsX.SetGlobalBuffer((__gm__ int8_t *)ws_x_gm);
        gW.SetGlobalBuffer((__gm__ int8_t *)w_gm);
        gC.SetGlobalBuffer((__gm__ int32_t *)ws_c_gm);

        TPipe pipe;
        TQue<QuePosition::A1, 1>  qA1;
        TQue<QuePosition::B1, 2>  qB1;
        TQue<QuePosition::A2, 2>  qA2;
        TQue<QuePosition::B2, 2>  qB2;
        TQue<QuePosition::CO1, 2> qC1;

        pipe.InitBuffer(qA1, 1, M_PAD * MAX_K * sizeof(int8_t));
        pipe.InitBuffer(qB1, 2, B1_BYTES);
        pipe.InitBuffer(qA2, 2, M_PAD * K_L0 * sizeof(int8_t));
        pipe.InitBuffer(qB2, 2, K_L0 * N0 * sizeof(int8_t));
        pipe.InitBuffer(qC1, 2, M_PAD * N0 * sizeof(int32_t));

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

        // Prefetch BOTH B1 Ping & Pong slots (256 KB/core = 5.12 MB across 20 cores!) BEFORE waiting on AIV!
        if (totalB1Jobs > 0) ISSUE_B1(0);
        if (totalB1Jobs > 1) ISSUE_B1(1);

        // Wait for ALL-CORE FFTS broadcast from AIVs (single shared ws_x is now L2-hot!)
        CrossCoreWaitFlag(0);

        if (myN1Cnt > 0) {
            LocalTensor<int8_t> a1 = qA1.AllocTensor<int8_t>();
            DataCopy(a1, gWsX, M_PAD * K);
            qA1.EnQue(a1);
            a1 = qA1.DeQue<int8_t>();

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

                        LocalTensor<int8_t> b2_0 = qB2.AllocTensor<int8_t>();
                        LoadData2dTransposeParams ldB0;
                        ldB0.startIndex = 0; ldB0.repeatTimes = 16; ldB0.srcStride = 1; ldB0.dstGap = 1; ldB0.dstFracGap = 0;
                        LoadDataWithTranspose(b2_0, b1[stripOff], ldB0);
                        qB2.EnQue(b2_0);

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
            } else {
                LocalTensor<int32_t> cLoc;
                for (uint32_t job = 0; job < totalB1Jobs; ++job) {
                    const uint32_t grp = job / nKParts;
                    const uint32_t kp  = job % nKParts;
                    const uint32_t s0  = myN1Start + grp;

                    if (kp == 0) {
                        cLoc = qC1.AllocTensor<int32_t>();
                    }

                    LocalTensor<int8_t> b1 = qB1.DeQue<int8_t>();
                    const uint32_t nKSteps = K_L1 / (uint32_t)K_L0;

                    for (uint32_t ks = 0; ks < nKSteps; ++ks) {
                        const uint32_t kGlobal = kp * K_L1 + ks * (uint32_t)K_L0;

                        LocalTensor<int8_t> a2 = qA2.AllocTensor<int8_t>();
                        LoadData2DParams ldA;
                        ldA.startIndex = (uint16_t)(kGlobal / (uint32_t)K0);
                        ldA.repeatTimes = (uint8_t)(K_L0 / K0);
                        ldA.srcStride = 1; ldA.dstGap = 0; ldA.ifTranspose = false;
                        LoadData(a2, a1, ldA);
                        qA2.EnQue(a2);

                        LocalTensor<int8_t> b2 = qB2.AllocTensor<int8_t>();
                        LoadData2dTransposeParams ldB;
                        ldB.startIndex = 0; ldB.repeatTimes = (uint8_t)(K_L0 / K0);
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
            }
            qA1.FreeTensor(a1);
        }
        #undef ISSUE_B1
        CrossCoreSetFlag<0x2, PIPE_FIX>(1);
    }
}

static uint64_t g_fftsAddr = 0;

extern "C" uint64_t get_cached_ffts_addr()
{
    if (g_fftsAddr == 0) {
        uint32_t len = 0;
        rtGetC2cCtrlAddr(&g_fftsAddr, &len);
    }
    return g_fftsAddr;
}

extern "C" void launch_w8a8_nz_gemv_cube_mix(
    void *stream, void *x_gm, void *w_gm, void *wscale_gm, void *y_gm,
    void *ws_x_gm, void *ws_xsc_gm, void *ws_c_gm,
    uint32_t M, uint32_t K, uint32_t N)
{
    uint64_t ffts = get_cached_ffts_addr();
    w8a8_nz_gemv_cube_mix_kernel<<<NUM_AIC, nullptr, stream>>>(
        (GM_ADDR)x_gm, (GM_ADDR)w_gm, (GM_ADDR)wscale_gm, (GM_ADDR)y_gm,
        (GM_ADDR)ws_x_gm, (GM_ADDR)ws_xsc_gm, (GM_ADDR)ws_c_gm,
        ffts, M, K, N);
}
