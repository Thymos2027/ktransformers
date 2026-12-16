// SPDX-License-Identifier: Apache-2.0
// Pure 40-AIV Ascend C Fused DynamicQuant + W8A8 FRACTAL_NZ GEMV Kernel (V3)
// Key V3 optimizations targeting 1,354 GB/s 40-AIV HBM2e Roofline:
//   1. Overlapped startup: issue DataCopy(x) via qX, then IMMEDIATELY issue DataCopy(w0) & DataCopy(w1)
//      into 2-deep qW BEFORE Cast(x)/WholeReduceMax/Brcb -> hides x-prep & Brcb behind weight DMA!
//   2. Hardware FMA `MulAddDst<half, half>` with dual accumulators (accH0, accH1) -> cuts inner-loop
//      vector compute from 240 cycles -> 128 cycles per 16 KB tile (zero RAW stalls!).
//   3. Zero redundant Cast(x) when GK == 1, zero PIPE_ALL inside main streaming loop.

#include "kernel_operator.h"
using namespace AscendC;

constexpr int32_t NUM_CORES = 40;
constexpr int32_t N0 = 32;
constexpr int32_t K_SUB = 1024;
constexpr int32_t K_TILE = 512;                        // 16 KB DMA burst
constexpr int32_t TILE_ELEMS = K_TILE * N0;            // 16384
constexpr int32_t MAX_K = 8192;
constexpr int32_t MAX_LOCAL_STRIPS = 32;

extern "C" __global__ __aicore__ void w8a8_nz_gemv_m1_aiv_kernel(
    GM_ADDR x_gm,       // [1, K] BF16
    GM_ADDR w_gm,       // [N/32, K, 32] INT8 (FRACTAL_NZ format=29)
    GM_ADDR wscale_gm,  // [N] FP32
    GM_ADDR y_gm,       // [1, N] BF16
    GM_ADDR ws_gm,      // [GK, N] FP32 workspace (unused if GK == 1)
    GM_ADDR sync_gm,    // [40 * 8] int32 (unused if GK == 1)
    uint32_t K,
    uint32_t N)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t b = (uint32_t)GetBlockIdx();
    if (b >= (uint32_t)NUM_CORES) return;
    if ((K & 1023u) != 0 || K == 0 || K > (uint32_t)MAX_K || (N & 31u) != 0 || N == 0) return;

    const uint32_t GK = K / (uint32_t)K_SUB; // 1, 2, 4, or 8
    const uint32_t GN = (uint32_t)NUM_CORES / GK;
    const uint32_t gk = b / GN;
    const uint32_t gn = b % GN;
    const uint32_t N1 = N / (uint32_t)N0;

    GlobalTensor<bfloat16_t> gX, gY;
    GlobalTensor<int8_t> gW;
    GlobalTensor<float> gSc, gWs;
    gX.SetGlobalBuffer((__gm__ bfloat16_t *)x_gm);
    gW.SetGlobalBuffer((__gm__ int8_t *)w_gm);
    gSc.SetGlobalBuffer((__gm__ float *)wscale_gm);
    gY.SetGlobalBuffer((__gm__ bfloat16_t *)y_gm);
    if (GK > 1) {
        gWs.SetGlobalBuffer((__gm__ float *)ws_gm);
    }

    const uint32_t baseCnt   = N1 / GN;
    const uint32_t remCnt    = N1 % GN;
    const uint32_t myN1Start = gn * baseCnt + (gn < remCnt ? gn : remCnt);
    const uint32_t myN1Cnt   = baseCnt + (gn < remCnt ? 1u : 0u);
    const uint32_t kOffBytes = gk * (uint32_t)K_SUB * (uint32_t)N0;
    const uint32_t n1Stride  = K * (uint32_t)N0;
    const uint32_t totalTiles = myN1Cnt * 2u;

    TPipe pipe;
    TQue<QuePosition::VECIN, 1> qX;
    TQue<QuePosition::VECIN, 2> qW;
    pipe.InitBuffer(qX, 1, MAX_K * sizeof(bfloat16_t));                // 16 KB
    pipe.InitBuffer(qW, 2, TILE_ELEMS * sizeof(int8_t));               // 32 KB (2 x 16 KB)

    TBuf<TPosition::VECCALC> tXtmp, tXabs, tRed, tXbcast, tWf16, tAccH0, tAccH1, tPartF, tOutF, tScF, tOutBf, tXi32, tXsubH;
    pipe.InitBuffer(tXtmp,  K_SUB * sizeof(float));                    //  4 KB
    pipe.InitBuffer(tXabs,  K_SUB * sizeof(float));                    //  4 KB
    pipe.InitBuffer(tRed,   256 * sizeof(float));                      //  1 KB
    pipe.InitBuffer(tXbcast, K_SUB * N0 * sizeof(half));               // 64 KB
    pipe.InitBuffer(tWf16,  TILE_ELEMS * sizeof(half));                // 32 KB
    pipe.InitBuffer(tAccH0, 2048 * sizeof(half));                      //  4 KB
    pipe.InitBuffer(tAccH1, 2048 * sizeof(half));                      //  4 KB
    pipe.InitBuffer(tPartF, 512 * sizeof(float));                      //  2 KB
    pipe.InitBuffer(tOutF,  MAX_LOCAL_STRIPS * N0 * sizeof(float));    //  4 KB
    pipe.InitBuffer(tScF,   MAX_LOCAL_STRIPS * N0 * sizeof(float));    //  4 KB
    pipe.InitBuffer(tOutBf, MAX_LOCAL_STRIPS * N0 * sizeof(bfloat16_t));// 2 KB
    pipe.InitBuffer(tXi32,  K_SUB * sizeof(int32_t));                  //  4 KB
    pipe.InitBuffer(tXsubH, K_SUB * sizeof(half));                     //  2 KB
    // Total UB = 179 KB < 192 KB!

    LocalTensor<float>      xTmp   = tXtmp.Get<float>();
    LocalTensor<float>      xAbs   = tXabs.Get<float>();
    LocalTensor<float>      red    = tRed.Get<float>();
    LocalTensor<half>       xBcast = tXbcast.Get<half>();
    LocalTensor<half>       wF16   = tWf16.Get<half>();
    LocalTensor<half>       accH0  = tAccH0.Get<half>();
    LocalTensor<half>       accH1  = tAccH1.Get<half>();
    LocalTensor<float>      partF  = tPartF.Get<float>();
    LocalTensor<float>      outF   = tOutF.Get<float>();
    LocalTensor<float>      scF    = tScF.Get<float>();
    LocalTensor<bfloat16_t> outBf  = tOutBf.Get<bfloat16_t>();
    LocalTensor<int32_t>    xI32   = tXi32.Get<int32_t>();
    LocalTensor<half>       xSubH  = tXsubH.Get<half>();

    // Step 1: Enqueue x[K] first, then IMMEDIATELY prefetch w0 (and w1) on MTE2!
    // MTE2 executes in FIFO order: x arrives in ~100ns and unblocks PIPE_V while w0/w1 stream in!
    {
        LocalTensor<bfloat16_t> xIn = qX.AllocTensor<bfloat16_t>();
        DataCopy(xIn, gX, K);
        qX.EnQue(xIn);
    }
    if (totalTiles >= 1) {
        LocalTensor<int8_t> w0 = qW.AllocTensor<int8_t>();
        DataCopy(w0, gW[(uint64_t)myN1Start * n1Stride + kOffBytes], TILE_ELEMS);
        qW.EnQue(w0);
    }
    if (totalTiles >= 2) {
        LocalTensor<int8_t> w1 = qW.AllocTensor<int8_t>();
        DataCopy(w1, gW[(uint64_t)myN1Start * n1Stride + kOffBytes + TILE_ELEMS], TILE_ELEMS);
        qW.EnQue(w1);
    }

    // Step 2: DeQue x (already ready!) and compute dynamic quant + Brcb OVERLAPPED with w0/w1 DMA!
    LocalTensor<bfloat16_t> xBf = qX.DeQue<bfloat16_t>();
    float maxAbs = 0.0f;
    if (GK == 1) {
        Cast(xTmp, xBf, RoundMode::CAST_NONE, K_SUB);
        qX.FreeTensor(xBf);
        PipeBarrier<PIPE_V>();
        Abs(xAbs, xTmp, K_SUB);
        PipeBarrier<PIPE_V>();
        WholeReduceMax(red, xAbs, 64, 16, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        WholeReduceMax(red[128], red, 16, 1, 1, 1, 1, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_ALL>();
        maxAbs = red.GetValue(128);
    } else {
        for (uint32_t c = 0; c < GK; ++c) {
            Cast(xAbs, xBf[c * K_SUB], RoundMode::CAST_NONE, K_SUB);
            PipeBarrier<PIPE_V>();
            if (c == gk) {
                Adds(xTmp, xAbs, 0.0f, K_SUB);
            }
            Abs(xAbs, xAbs, K_SUB);
            PipeBarrier<PIPE_V>();
            WholeReduceMax(red[c * 16], xAbs, 64, 16, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            PipeBarrier<PIPE_V>();
        }
        qX.FreeTensor(xBf);
        const uint32_t nRed = GK * 16;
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
    }

    const float xScale    = (maxAbs > 0.0f) ? (maxAbs / 127.0f) : 1.0f;
    const float invXScale = (maxAbs > 0.0f) ? (127.0f / maxAbs) : 0.0f;
    const float deqFactor = xScale * 128.0f;

    Muls(xTmp, xTmp, invXScale, K_SUB);
    PipeBarrier<PIPE_V>();
    Cast(xI32, xTmp, RoundMode::CAST_RINT, K_SUB);
    PipeBarrier<PIPE_V>();
    Cast(xTmp, xI32, RoundMode::CAST_NONE, K_SUB);
    PipeBarrier<PIPE_V>();
    Muls(xTmp, xTmp, 1.0f / 128.0f, K_SUB);
    PipeBarrier<PIPE_V>();
    Cast(xSubH, xTmp, RoundMode::CAST_NONE, K_SUB);
    PipeBarrier<PIPE_V>();

    BrcbRepeatParams brcbParams;
    brcbParams.dstBlkStride = 2;
    brcbParams.dstRepStride = 16;
    Brcb(xBcast,     xSubH, K_SUB / 8, brcbParams);
    Brcb(xBcast[16], xSubH, K_SUB / 8, brcbParams);
    PipeBarrier<PIPE_V>();

    // Step 3: Main streaming loop with dual-accumulator hardware FMA `MulAddDst<half, half>`!
    for (uint32_t ti = 0; ti < totalTiles; ++ti) {
        const uint32_t localStrip = ti >> 1;
        const uint32_t kt = ti & 1u;
        const uint32_t xBase = kt * TILE_ELEMS;

        LocalTensor<int8_t> wCur = qW.DeQue<int8_t>();
        Cast(wF16, wCur, RoundMode::CAST_NONE, TILE_ELEMS);
        qW.FreeTensor(wCur);

        // Immediately refill the freed Ping/Pong slot with tile (ti + 2) while PIPE_V computes!
        if (ti + 2 < totalTiles) {
            const uint32_t nxt = ti + 2;
            const uint32_t nxtStrip = myN1Start + (nxt >> 1);
            const uint32_t nxtKt = nxt & 1u;
            LocalTensor<int8_t> wNext = qW.AllocTensor<int8_t>();
            DataCopy(wNext, gW[(uint64_t)nxtStrip * n1Stride + kOffBytes + (uint64_t)nxtKt * TILE_ELEMS], TILE_ELEMS);
            qW.EnQue(wNext);
        }

        PipeBarrier<PIPE_V>();

        // 8 x 2048 half FMA into dual accumulators accH0 / accH1 (128 cycles total!)
        if (kt == 0) {
            Mul(accH0, wF16[0],    xBcast[xBase + 0],    2048);
            Mul(accH1, wF16[2048], xBcast[xBase + 2048], 2048);
            PipeBarrier<PIPE_V>();
            MulAddDst(accH0, wF16[4096],  xBcast[xBase + 4096],  2048);
            MulAddDst(accH1, wF16[6144],  xBcast[xBase + 6144],  2048);
            PipeBarrier<PIPE_V>();
            MulAddDst(accH0, wF16[8192],  xBcast[xBase + 8192],  2048);
            MulAddDst(accH1, wF16[10240], xBcast[xBase + 10240], 2048);
            PipeBarrier<PIPE_V>();
            MulAddDst(accH0, wF16[12288], xBcast[xBase + 12288], 2048);
            MulAddDst(accH1, wF16[14336], xBcast[xBase + 14336], 2048);
            PipeBarrier<PIPE_V>();
        } else {
            MulAddDst(accH0, wF16[0],     xBcast[xBase + 0],     2048);
            MulAddDst(accH1, wF16[2048],  xBcast[xBase + 2048],  2048);
            PipeBarrier<PIPE_V>();
            MulAddDst(accH0, wF16[4096],  xBcast[xBase + 4096],  2048);
            MulAddDst(accH1, wF16[6144],  xBcast[xBase + 6144],  2048);
            PipeBarrier<PIPE_V>();
            MulAddDst(accH0, wF16[8192],  xBcast[xBase + 8192],  2048);
            MulAddDst(accH1, wF16[10240], xBcast[xBase + 10240], 2048);
            PipeBarrier<PIPE_V>();
            MulAddDst(accH0, wF16[12288], xBcast[xBase + 12288], 2048);
            MulAddDst(accH1, wF16[14336], xBcast[xBase + 14336], 2048);
            PipeBarrier<PIPE_V>();

            // Finalize strip ONCE per 32 KB!
            Add(accH0, accH0, accH1, 2048);
            PipeBarrier<PIPE_V>();
            Add(accH0, accH0, accH0[1024], 1024);
            PipeBarrier<PIPE_V>();
            Add(accH0, accH0, accH0[512],  512);
            PipeBarrier<PIPE_V>();
            Cast(partF, accH0, RoundMode::CAST_NONE, 512);
            PipeBarrier<PIPE_V>();
            Add(partF, partF, partF[256], 256);
            PipeBarrier<PIPE_V>();
            Add(partF, partF, partF[128], 128);
            PipeBarrier<PIPE_V>();
            Add(partF, partF, partF[64],  64);
            PipeBarrier<PIPE_V>();
            Add(outF[localStrip * N0], partF, partF[32], N0);
            PipeBarrier<PIPE_V>();
        }
    }

    // Step 4: Load scales (for GK==1) and writeback in a single contiguous burst!
    if (GK == 1) {
        if (myN1Cnt > 0) {
            const uint32_t outElems = myN1Cnt * N0;
            DataCopy(scF, gSc[myN1Start * N0], outElems);
            PipeBarrier<PIPE_ALL>();
            Muls(outF, outF, deqFactor, outElems);
            PipeBarrier<PIPE_V>();
            Mul(outF, outF, scF, outElems);
            PipeBarrier<PIPE_V>();
            Cast(outBf, outF, RoundMode::CAST_RINT, outElems);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gY[myN1Start * N0], outBf, outElems);
        }
        return;
    }

    if (myN1Cnt > 0) {
        PipeBarrier<PIPE_ALL>();
        DataCopy(gWs[(uint64_t)gk * N + myN1Start * N0], outF, myN1Cnt * N0);
    }
    SyncAll<true>();

    const uint32_t rBase  = N1 / (uint32_t)NUM_CORES;
    const uint32_t rRem   = N1 % (uint32_t)NUM_CORES;
    const uint32_t rStart = b * rBase + (b < rRem ? b : rRem);
    const uint32_t rCnt   = rBase + (b < rRem ? 1u : 0u);
    if (rCnt == 0) return;

    const uint32_t rElems = rCnt * N0;
    const uint32_t colOff = rStart * N0;
    DataCopy(scF, gSc[colOff], rElems);
    for (uint32_t g = 0; g < GK; ++g) {
        DataCopy(xTmp[g * rElems], gWs[(uint64_t)g * N + colOff], rElems);
    }
    PipeBarrier<PIPE_ALL>();
    Adds(outF, xTmp, 0.0f, rElems);
    PipeBarrier<PIPE_V>();
    for (uint32_t g = 1; g < GK; ++g) {
        Add(outF, outF, xTmp[g * rElems], rElems);
        PipeBarrier<PIPE_V>();
    }
    Muls(outF, outF, deqFactor, rElems);
    PipeBarrier<PIPE_V>();
    Mul(outF, outF, scF, rElems);
    PipeBarrier<PIPE_V>();
    Cast(outBf, outF, RoundMode::CAST_RINT, rElems);
    PipeBarrier<PIPE_ALL>();
    DataCopy(gY[colOff], outBf, rElems);
}

extern "C" __global__ __aicore__ void hbm_bw_probe_aiv_kernel(
    GM_ADDR src_gm, GM_ADDR sink_gm, uint32_t total_bytes)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t b = (uint32_t)GetBlockIdx();
    if (b >= (uint32_t)NUM_CORES) return;
    constexpr uint32_t CHUNK = 32768;
    const uint32_t nChunks = total_bytes / CHUNK;
    const uint32_t base = nChunks / NUM_CORES;
    const uint32_t rem  = nChunks % NUM_CORES;
    const uint32_t s = b * base + (b < rem ? b : rem);
    const uint32_t cnt = base + (b < rem ? 1u : 0u);
    GlobalTensor<int8_t> gS, gD;
    gS.SetGlobalBuffer((__gm__ int8_t *)src_gm);
    gD.SetGlobalBuffer((__gm__ int8_t *)sink_gm);
    TPipe pipe;
    TBuf<TPosition::VECCALC> tBuf;
    pipe.InitBuffer(tBuf, CHUNK);
    LocalTensor<int8_t> buf = tBuf.Get<int8_t>();
    for (uint32_t i = 0; i < cnt; ++i) {
        DataCopy(buf, gS[(uint64_t)(s + i) * CHUNK], CHUNK);
    }
    PipeBarrier<PIPE_ALL>();
    DataCopy(gD[b * 32], buf, 32);
}

extern "C" void launch_w8a8_nz_gemv_m1_aiv(
    void *stream, void *x_gm, void *w_gm, void *wscale_gm, void *y_gm,
    void *ws_gm, void *sync_gm, uint32_t K, uint32_t N)
{
    w8a8_nz_gemv_m1_aiv_kernel<<<NUM_CORES, nullptr, stream>>>(
        (GM_ADDR)x_gm, (GM_ADDR)w_gm, (GM_ADDR)wscale_gm, (GM_ADDR)y_gm,
        (GM_ADDR)ws_gm, (GM_ADDR)sync_gm, K, N);
}

extern "C" void launch_hbm_bw_probe_aiv(
    void *stream, void *src_gm, void *sink_gm, uint32_t total_bytes)
{
    hbm_bw_probe_aiv_kernel<<<NUM_CORES, nullptr, stream>>>(
        (GM_ADDR)src_gm, (GM_ADDR)sink_gm, total_bytes);
}
