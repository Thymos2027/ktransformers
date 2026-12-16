// SPDX-License-Identifier: Apache-2.0
// Pure AI_VECTOR_CORE (dav-c220-vec) Ascend C Kernel V3 for DeepSeek-V4 mHC HcPre (+ Fused RmsNorm)
// Target: Ascend 910B4-1 (40 AIV cores), Decode Small-Batch M in [1, 8], HC=4, H=4096, K=16384, R=24.
//
// V3 Combines the Best of V1 + V2:
//   1. Compiled with --cce-aicore-arch=dav-c220-vec -> true AI_VECTOR_CORE (no MIX_AIV overhead).
//   2. V2's zero-scalar Phase 1 (direct 32B WholeReduceSum -> wsRow, immediate chunk-0 HBM prefetch,
//      batched M-token x load & ws write).
//   3. V1's ultra-fast scalar 4x4 Sinkhorn (~2 us/token, 8x faster than 400 Vector Div ops!),
//      PARALLELIZED across blocks b < M for M > 1 so Sinkhorn stays O(1) (~2 us) from M=1 to M=8!
//   4. Batched Phase 3 M-token x4 load (overlapped with Phase 2 ws load) + fused optional RmsNorm.

#include "kernel_operator.h"
using namespace AscendC;

constexpr int32_t HC_MULT = 4;
constexpr int32_t HC_HIDDEN = 4096;
constexpr int32_t HC_K = HC_MULT * HC_HIDDEN;        // 16384
constexpr int32_t HC_R = (2 + HC_MULT) * HC_MULT;    // 24
constexpr int32_t N_BLKS = 32;                       // 32 AIV cores (1 wave on 40-AIV 910B4-1)
constexpr int32_t K_LOCAL = HC_K / N_BLKS;           // 512 floats = 2048 B
constexpr int32_t H_LOCAL = HC_HIDDEN / N_BLKS;      // 128 elements = 256 B BF16
constexpr int32_t ROWS_PER_CHUNK = 8;
constexpr int32_t NUM_CHUNKS = HC_R / ROWS_PER_CHUNK; // 3
constexpr int32_t WS_STRIDE = 32;                    // 32 floats (128 B) per block per token
constexpr int32_t M_PAD = 8;

template <bool FUSE_RMSNORM>
__aicore__ inline void hc_pre_aiv_v3_impl(
    GM_ADDR x_gm,           // [M, 4, 4096] BF16
    GM_ADDR fn_gm,          // [24, 16384] FP32
    GM_ADDR scale_gm,       // [3] FP32
    GM_ADDR base_gm,        // [24] FP32
    GM_ADDR norm_w_gm,      // [4096] BF16 (unused if !FUSE_RMSNORM)
    GM_ADDR ws_gm,          // [M_PAD*32*32 + M_PAD*32*8 + M_PAD*8] FP32 workspace
    GM_ADDR y_gm,           // [M, 4096] BF16
    GM_ADDR post_gm,        // [M, 4] FP32
    GM_ADDR comb_gm,        // [M, 4, 4] FP32
    uint32_t M,
    uint32_t sinkhorn_iters,
    float rms_eps,
    float hc_eps,
    float norm_eps)
{
    const uint32_t b = (uint32_t)GetBlockIdx();
    if (b >= (uint32_t)N_BLKS || M == 0 || M > (uint32_t)M_PAD) {
        return;
    }

    GlobalTensor<bfloat16_t> gX, gY, gNormW;
    GlobalTensor<float> gFn, gScale, gBase, gWs, gPost, gComb;
    gX.SetGlobalBuffer((__gm__ bfloat16_t *)x_gm);
    gFn.SetGlobalBuffer((__gm__ float *)fn_gm);
    gScale.SetGlobalBuffer((__gm__ float *)scale_gm);
    gBase.SetGlobalBuffer((__gm__ float *)base_gm);
    if constexpr (FUSE_RMSNORM) {
        gNormW.SetGlobalBuffer((__gm__ bfloat16_t *)norm_w_gm);
    }
    gWs.SetGlobalBuffer((__gm__ float *)ws_gm);
    gY.SetGlobalBuffer((__gm__ bfloat16_t *)y_gm);
    gPost.SetGlobalBuffer((__gm__ float *)post_gm);
    gComb.SetGlobalBuffer((__gm__ float *)comb_gm);

    // Workspace layout (total < 100 KB):
    //   ws1 [0 .. M_PAD*1024-1]:       partial dot[0..23] + sqrsum[24] per token per block
    //   wsPre [M_PAD*1024 .. +M_PAD*8-1]: broadcast pre[t, 0..3] (8 floats/token) when M > 1
    //   ws2 [M_PAD*1032 .. +M_PAD*256-1]: per-block y_sqrsum when FUSE_RMSNORM
    constexpr uint32_t WS_PRE_BASE = M_PAD * N_BLKS * WS_STRIDE;
    constexpr uint32_t WS2_BASE    = WS_PRE_BASE + M_PAD * 8;

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> qW;
    pipe.InitBuffer(qW, 2, ROWS_PER_CHUNK * K_LOCAL * sizeof(float));        // 32 KB

    TBuf<TPosition::VECCALC> tXbf, tXf, tProd, tRed1, tWsRow, tWsAll, tSmall;
    TBuf<TPosition::VECCALC> tX4bf, tX4f, tYf, tYbf, tNwbf, tNwf;
    pipe.InitBuffer(tXbf, M_PAD * K_LOCAL * sizeof(bfloat16_t));             // 8 KB
    pipe.InitBuffer(tXf, M_PAD * K_LOCAL * sizeof(float));                   // 16 KB
    pipe.InitBuffer(tProd, ROWS_PER_CHUNK * K_LOCAL * sizeof(float));        // 16 KB
    pipe.InitBuffer(tRed1, 64 * sizeof(float));                              // 256 B
    pipe.InitBuffer(tWsRow, M_PAD * WS_STRIDE * sizeof(float));              // 1 KB
    pipe.InitBuffer(tWsAll, 2048 * sizeof(float));                           // 8 KB (1 token ws1=1024 or M<=8 ws2=2048)
    pipe.InitBuffer(tSmall, 192 * sizeof(float));                            // 768 B
    pipe.InitBuffer(tX4bf, M_PAD * HC_MULT * H_LOCAL * sizeof(bfloat16_t));  // 8 KB
    pipe.InitBuffer(tX4f, M_PAD * HC_MULT * H_LOCAL * sizeof(float));        // 16 KB
    pipe.InitBuffer(tYf, M_PAD * H_LOCAL * sizeof(float));                   // 4 KB
    pipe.InitBuffer(tYbf, M_PAD * H_LOCAL * sizeof(bfloat16_t));             // 2 KB
    if constexpr (FUSE_RMSNORM) {
        pipe.InitBuffer(tNwbf, H_LOCAL * sizeof(bfloat16_t));                // 256 B
        pipe.InitBuffer(tNwf, H_LOCAL * sizeof(float));                      // 512 B
    }
    // Total UB: ~108 KB << 192 KB!

    LocalTensor<bfloat16_t> xBf = tXbf.Get<bfloat16_t>();
    LocalTensor<float> xF = tXf.Get<float>();
    LocalTensor<float> prod = tProd.Get<float>();
    LocalTensor<float> red1 = tRed1.Get<float>();
    LocalTensor<float> wsRow = tWsRow.Get<float>();
    LocalTensor<float> wsAll = tWsAll.Get<float>();
    LocalTensor<float> smallBuf = tSmall.Get<float>();
    LocalTensor<bfloat16_t> x4Bf = tX4bf.Get<bfloat16_t>();
    LocalTensor<float> x4F = tX4f.Get<float>();
    LocalTensor<float> yF = tYf.Get<float>();
    LocalTensor<bfloat16_t> yBf = tYbf.Get<bfloat16_t>();

    LocalTensor<float> scaleUb  = smallBuf[0];    // [0..7]
    LocalTensor<float> baseUb   = smallBuf[8];    // [8..31]
    LocalTensor<float> vecTmp   = smallBuf[32];   // [32..63]
    LocalTensor<float> vecExp   = smallBuf[64];   // [64..95]
    LocalTensor<float> outSmall = smallBuf[96];   // [96..127]
    LocalTensor<float> preUb    = smallBuf[128];  // [128..191] (M_PAD x 8 floats)

    // =========================================================================
    // PHASE 1: Immediate HBM prefetch of hc_fn chunk 0 + batched x/scale/base
    // =========================================================================
    const uint32_t kOff = b * K_LOCAL;
    DataCopyParams cpWChunk;
    cpWChunk.blockCount = ROWS_PER_CHUNK;
    cpWChunk.blockLen = (K_LOCAL * sizeof(float)) / 32;              // 64
    cpWChunk.srcStride = ((HC_K - K_LOCAL) * sizeof(float)) / 32;    // 1984
    cpWChunk.dstStride = 0;

    {
        LocalTensor<float> wIn = qW.AllocTensor<float>();
        DataCopy(wIn, gFn[0 * HC_K + kOff], cpWChunk);
        qW.EnQue(wIn);
    }

    if (M == 1) {
        DataCopy(xBf, gX[kOff], K_LOCAL);
    } else {
        DataCopyParams cpX;
        cpX.blockCount = M;
        cpX.blockLen = (K_LOCAL * sizeof(bfloat16_t)) / 32;
        cpX.srcStride = ((HC_K - K_LOCAL) * sizeof(bfloat16_t)) / 32;
        cpX.dstStride = 0;
        DataCopy(xBf, gX[kOff], cpX);
    }

    // Only blocks that will run Sinkhorn need scale & base (all blocks for M==1, blocks < M for M>1)
    if (M == 1 || b < M) {
        DataCopyPadExtParams<float> padExt{false, 0, 0, 0.0f};
        DataCopyExtParams cpScale{1, 3 * sizeof(float), 0, 0, 0};
        DataCopyPad(scaleUb, gScale, cpScale, padExt);
        DataCopy(baseUb, gBase, 24);
    }
    if constexpr (FUSE_RMSNORM) {
        LocalTensor<bfloat16_t> nwBf = tNwbf.Get<bfloat16_t>();
        DataCopy(nwBf, gNormW[b * H_LOCAL], H_LOCAL);
    }

    PipeBarrier<PIPE_ALL>();
    Cast(xF, xBf, RoundMode::CAST_NONE, M * K_LOCAL);
    Duplicate(wsRow, 0.0f, M * WS_STRIDE);
    PipeBarrier<PIPE_V>();

    // Partial sqrsum for all M tokens in one shot
    Mul(prod, xF, xF, M * K_LOCAL);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(red1, prod, 64, M * 8, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(vecTmp, red1, 8, M, 1, 1, 1);
    PipeBarrier<PIPE_ALL>();
    for (uint32_t t = 0; t < M; ++t) {
        wsRow.SetValue(t * WS_STRIDE + 24, vecTmp.GetValue(t));
    }

    // Stream 3 chunks x 8 rows of hc_fn
    for (uint32_t c = 0; c < NUM_CHUNKS; ++c) {
        if (c + 1 < NUM_CHUNKS) {
            LocalTensor<float> wNext = qW.AllocTensor<float>();
            DataCopy(wNext, gFn[(c + 1) * ROWS_PER_CHUNK * HC_K + kOff], cpWChunk);
            qW.EnQue(wNext);
        }
        LocalTensor<float> wCur = qW.DeQue<float>();
        const uint32_t rBase = c * ROWS_PER_CHUNK;

        for (uint32_t t = 0; t < M; ++t) {
            LocalTensor<float> xt = xF[t * K_LOCAL];
            for (uint32_t r = 0; r < ROWS_PER_CHUNK; ++r) {
                Mul(prod[r * K_LOCAL], xt, wCur[r * K_LOCAL], K_LOCAL);
            }
            PipeBarrier<PIPE_V>();
            WholeReduceSum(red1, prod, 64, 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(wsRow[t * WS_STRIDE + rBase], red1, 8, 8, 1, 1, 1);
        }
        PipeBarrier<PIPE_V>();
        qW.FreeTensor(wCur);
    }

    // Write partial sums to GM ws1 + simultaneously preload Phase 3 x4Bf (ZERO wait for Phase 3!)
    const uint32_t hOff = b * H_LOCAL;
    PipeBarrier<PIPE_ALL>();
    if (M == 1) {
        DataCopy(gWs[b * WS_STRIDE], wsRow, WS_STRIDE);
    } else {
        DataCopyParams cpWsOut;
        cpWsOut.blockCount = M;
        cpWsOut.blockLen = (WS_STRIDE * sizeof(float)) / 32;
        cpWsOut.srcStride = 0;
        cpWsOut.dstStride = ((N_BLKS - 1) * WS_STRIDE * sizeof(float)) / 32;
        DataCopy(gWs[b * WS_STRIDE], wsRow, cpWsOut);
    }
    // Preload Phase 3 x4Bf while wsRow flushes!
    for (uint32_t t = 0; t < M; ++t) {
        DataCopyParams cpX4;
        cpX4.blockCount = HC_MULT;
        cpX4.blockLen = (H_LOCAL * sizeof(bfloat16_t)) / 32;
        cpX4.srcStride = ((HC_HIDDEN - H_LOCAL) * sizeof(bfloat16_t)) / 32;
        cpX4.dstStride = 0;
        DataCopy(x4Bf[t * HC_MULT * H_LOCAL], gX[t * HC_K + hOff], cpX4);
    }
    PipeBarrier<PIPE_ALL>();

    SyncAll<true>();

    // =========================================================================
    // PHASE 2: Ultra-fast Scalar Sinkhorn!
    //   - M == 1: All 32 blocks run token 0 -> ZERO 2nd SyncAll!
    //   - M >  1: Only block t = b (b < M) runs token t IN PARALLEL (~2 us O(1)!),
    //             writes pre[t, 0..3] to wsPre, 1 SyncAll broadcasts pre to all 32 blocks!
    // =========================================================================
    float preLocal[4];

    if (M == 1 || b < M) {
        const uint32_t myTok = (M == 1) ? 0u : b;
        DataCopy(wsAll, gWs[myTok * N_BLKS * WS_STRIDE], N_BLKS * WS_STRIDE);
        PipeBarrier<PIPE_ALL>();

        // 5-step vector tree reduce across 32 blocks
        Add(wsAll[0], wsAll[0], wsAll[16 * WS_STRIDE], 16 * WS_STRIDE);
        PipeBarrier<PIPE_V>();
        Add(wsAll[0], wsAll[0], wsAll[8 * WS_STRIDE], 8 * WS_STRIDE);
        PipeBarrier<PIPE_V>();
        Add(wsAll[0], wsAll[0], wsAll[4 * WS_STRIDE], 4 * WS_STRIDE);
        PipeBarrier<PIPE_V>();
        Add(wsAll[0], wsAll[0], wsAll[2 * WS_STRIDE], 2 * WS_STRIDE);
        PipeBarrier<PIPE_V>();
        Add(wsAll[0], wsAll[0], wsAll[1 * WS_STRIDE], 1 * WS_STRIDE);
        PipeBarrier<PIPE_ALL>();

        const float sqrsum = wsAll.GetValue(24);
        const float rms_var = sqrsum * (1.0f / (float)HC_K) + rms_eps;
        vecTmp.SetValue(0, rms_var);
        PipeBarrier<PIPE_ALL>();
        Rsqrt(vecExp, vecTmp, 8);
        PipeBarrier<PIPE_V>();
        float rsqrt_val = vecExp.GetValue(0);
        rsqrt_val = rsqrt_val * (1.5f - 0.5f * rms_var * rsqrt_val * rsqrt_val);
        rsqrt_val = rsqrt_val * (1.5f - 0.5f * rms_var * rsqrt_val * rsqrt_val);

        const float sc0 = scaleUb.GetValue(0);
        const float sc1 = scaleUb.GetValue(1);
        const float sc2 = scaleUb.GetValue(2);
        const float k0 = -rsqrt_val * sc0;
        const float k1 = -rsqrt_val * sc1;
        const float k2 =  rsqrt_val * sc2;

        float combLogit[16];
        float cMax[4];
        for (int i = 0; i < 4; ++i) {
            vecTmp.SetValue(i, wsAll.GetValue(i) * k0 - baseUb.GetValue(i));
            vecTmp.SetValue(4 + i, wsAll.GetValue(4 + i) * k1 - baseUb.GetValue(4 + i));
        }
        for (int r = 0; r < 4; ++r) {
            float mx = -1e30f;
            for (int c = 0; c < 4; ++c) {
                float v = wsAll.GetValue(8 + r * 4 + c) * k2 + baseUb.GetValue(8 + r * 4 + c);
                combLogit[r * 4 + c] = v;
                if (v > mx) mx = v;
            }
            cMax[r] = mx;
        }
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                vecTmp.SetValue(8 + r * 4 + c, combLogit[r * 4 + c] - cMax[r]);
            }
        }
        PipeBarrier<PIPE_ALL>();
        Exp(vecExp, vecTmp, 32);
        PipeBarrier<PIPE_ALL>();

        float postLocal[4];
        for (int i = 0; i < 4; ++i) {
            preLocal[i] = 1.0f / (1.0f + vecExp.GetValue(i)) + hc_eps;
            postLocal[i] = 2.0f / (1.0f + vecExp.GetValue(4 + i));
        }

        float cm[16];
        for (int i = 0; i < 16; ++i) cm[i] = vecExp.GetValue(8 + i);

        // Iter 0
        for (int r = 0; r < 4; ++r) {
            float rs = cm[r * 4] + cm[r * 4 + 1] + cm[r * 4 + 2] + cm[r * 4 + 3];
            float inv = 1.0f / rs;
            cm[r * 4]     = cm[r * 4]     * inv + hc_eps;
            cm[r * 4 + 1] = cm[r * 4 + 1] * inv + hc_eps;
            cm[r * 4 + 2] = cm[r * 4 + 2] * inv + hc_eps;
            cm[r * 4 + 3] = cm[r * 4 + 3] * inv + hc_eps;
        }
        for (int c = 0; c < 4; ++c) {
            float cs = cm[c] + cm[4 + c] + cm[8 + c] + cm[12 + c];
            float inv = 1.0f / (cs + hc_eps);
            cm[c]      *= inv;
            cm[4 + c]  *= inv;
            cm[8 + c]  *= inv;
            cm[12 + c] *= inv;
        }
        // Remaining iters
        for (uint32_t it = 1; it < sinkhorn_iters; ++it) {
            for (int r = 0; r < 4; ++r) {
                float rs = cm[r * 4] + cm[r * 4 + 1] + cm[r * 4 + 2] + cm[r * 4 + 3];
                float inv = 1.0f / (rs + hc_eps);
                cm[r * 4]     *= inv;
                cm[r * 4 + 1] *= inv;
                cm[r * 4 + 2] *= inv;
                cm[r * 4 + 3] *= inv;
            }
            for (int c = 0; c < 4; ++c) {
                float cs = cm[c] + cm[4 + c] + cm[8 + c] + cm[12 + c];
                float inv = 1.0f / (cs + hc_eps);
                cm[c]      *= inv;
                cm[4 + c]  *= inv;
                cm[8 + c]  *= inv;
                cm[12 + c] *= inv;
            }
        }

        // Write post & comb (for M==1 only block 0 writes; for M>1 block myTok writes its own token!)
        if ((M == 1 && b == 0) || M > 1) {
            for (int i = 0; i < 4; ++i) outSmall.SetValue(i, postLocal[i]);
            for (int i = 0; i < 16; ++i) outSmall.SetValue(8 + i, cm[i]);
            if (M > 1) {
                for (int i = 0; i < 4; ++i) outSmall.SetValue(24 + i, preLocal[i]);
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams cpPost{1, 4 * sizeof(float), 0, 0, 0};
            DataCopyPad(gPost[myTok * 4], outSmall[0], cpPost);
            DataCopy(gComb[myTok * 16], outSmall[8], 16);
            if (M > 1) {
                DataCopy(gWs[WS_PRE_BASE + myTok * 8], outSmall[24], 8);
            }
        }
    }

    // Cast already-preloaded x4Bf to FP32! (For M > 1, blocks >= M do this WHILE blocks < M run Sinkhorn!)
    Cast(x4F, x4Bf, RoundMode::CAST_NONE, M * HC_MULT * H_LOCAL);
    PipeBarrier<PIPE_ALL>();

    if (M > 1) {
        SyncAll<true>();
        DataCopy(preUb, gWs[WS_PRE_BASE], M * 8);
        PipeBarrier<PIPE_ALL>();
    }

    // =========================================================================
    // PHASE 3: Parallel 32-core hidden_size=4096 combination (+ optional RmsNorm)
    // =========================================================================
    for (uint32_t t = 0; t < M; ++t) {
        const float p0 = (M == 1) ? preLocal[0] : preUb.GetValue(t * 8 + 0);
        const float p1 = (M == 1) ? preLocal[1] : preUb.GetValue(t * 8 + 1);
        const float p2 = (M == 1) ? preLocal[2] : preUb.GetValue(t * 8 + 2);
        const float p3 = (M == 1) ? preLocal[3] : preUb.GetValue(t * 8 + 3);
        LocalTensor<float> x4t = x4F[t * HC_MULT * H_LOCAL];
        LocalTensor<float> yt = yF[t * H_LOCAL];
        Muls(yt, x4t[0 * H_LOCAL], p0, H_LOCAL);
        PipeBarrier<PIPE_V>();
        Axpy(yt, x4t[1 * H_LOCAL], p1, H_LOCAL);
        PipeBarrier<PIPE_V>();
        Axpy(yt, x4t[2 * H_LOCAL], p2, H_LOCAL);
        PipeBarrier<PIPE_V>();
        Axpy(yt, x4t[3 * H_LOCAL], p3, H_LOCAL);
    }
    PipeBarrier<PIPE_V>();

    if constexpr (!FUSE_RMSNORM) {
        Cast(yBf, yF, RoundMode::CAST_RINT, M * H_LOCAL);
        PipeBarrier<PIPE_ALL>();
        if (M == 1) {
            DataCopy(gY[hOff], yBf, H_LOCAL);
        } else {
            DataCopyParams cpY;
            cpY.blockCount = M;
            cpY.blockLen = (H_LOCAL * sizeof(bfloat16_t)) / 32;
            cpY.srcStride = 0;
            cpY.dstStride = ((HC_HIDDEN - H_LOCAL) * sizeof(bfloat16_t)) / 32;
            DataCopy(gY[hOff], yBf, cpY);
        }
    } else {
        Mul(prod, yF, yF, M * H_LOCAL);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(red1, prod, 64, M * 2, 1, 1, 8);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t t = 0; t < M; ++t) {
            wsRow.SetValue(t * 8, red1.GetValue(2 * t) + red1.GetValue(2 * t + 1));
        }
        PipeBarrier<PIPE_ALL>();
        if (M == 1) {
            DataCopy(gWs[WS2_BASE + b * 8], wsRow, 8);
        } else {
            DataCopyParams cpS;
            cpS.blockCount = M;
            cpS.blockLen = 1;
            cpS.srcStride = 0;
            cpS.dstStride = N_BLKS - 1;
            DataCopy(gWs[WS2_BASE + b * 8], wsRow, cpS);
        }
        PipeBarrier<PIPE_ALL>();
        SyncAll<true>();

        LocalTensor<bfloat16_t> nwBf = tNwbf.Get<bfloat16_t>();
        LocalTensor<float> nwF = tNwf.Get<float>();
        Cast(nwF, nwBf, RoundMode::CAST_NONE, H_LOCAL);
        DataCopy(wsAll, gWs[WS2_BASE], M * N_BLKS * 8);
        PipeBarrier<PIPE_ALL>();

        const float invH = 1.0f / (float)HC_HIDDEN;
        for (uint32_t t = 0; t < M; ++t) {
            LocalTensor<float> st = wsAll[t * N_BLKS * 8];
            Add(st[0], st[0], st[16 * 8], 16 * 8);
            PipeBarrier<PIPE_V>();
            Add(st[0], st[0], st[8 * 8], 8 * 8);
            PipeBarrier<PIPE_V>();
            Add(st[0], st[0], st[4 * 8], 4 * 8);
            PipeBarrier<PIPE_V>();
            Add(st[0], st[0], st[2 * 8], 2 * 8);
            PipeBarrier<PIPE_V>();
            Add(st[0], st[0], st[1 * 8], 1 * 8);
            PipeBarrier<PIPE_ALL>();
            const float y_var = st.GetValue(0) * invH + norm_eps;
            vecTmp.SetValue(t, y_var);
        }
        PipeBarrier<PIPE_ALL>();
        Rsqrt(vecExp, vecTmp, 8);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t t = 0; t < M; ++t) {
            const float y_var = vecTmp.GetValue(t);
            float yr = vecExp.GetValue(t);
            yr = yr * (1.5f - 0.5f * y_var * yr * yr);
            yr = yr * (1.5f - 0.5f * y_var * yr * yr);
            LocalTensor<float> yt = yF[t * H_LOCAL];
            Muls(yt, yt, yr, H_LOCAL);
            PipeBarrier<PIPE_V>();
            Mul(yt, yt, nwF, H_LOCAL);
        }
        PipeBarrier<PIPE_V>();
        Cast(yBf, yF, RoundMode::CAST_RINT, M * H_LOCAL);
        PipeBarrier<PIPE_ALL>();
        if (M == 1) {
            DataCopy(gY[hOff], yBf, H_LOCAL);
        } else {
            DataCopyParams cpY;
            cpY.blockCount = M;
            cpY.blockLen = (H_LOCAL * sizeof(bfloat16_t)) / 32;
            cpY.srcStride = 0;
            cpY.dstStride = ((HC_HIDDEN - H_LOCAL) * sizeof(bfloat16_t)) / 32;
            DataCopy(gY[hOff], yBf, cpY);
        }
    }
}

extern "C" __global__ __aicore__ void hc_pre_aiv_kernel(
    GM_ADDR x_gm, GM_ADDR fn_gm, GM_ADDR scale_gm, GM_ADDR base_gm,
    GM_ADDR ws_gm, GM_ADDR y_gm, GM_ADDR post_gm, GM_ADDR comb_gm,
    uint32_t M, uint32_t sinkhorn_iters, float rms_eps, float hc_eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    hc_pre_aiv_v3_impl<false>(
        x_gm, fn_gm, scale_gm, base_gm, nullptr,
        ws_gm, y_gm, post_gm, comb_gm,
        M, sinkhorn_iters, rms_eps, hc_eps, 0.0f);
}

extern "C" __global__ __aicore__ void hc_pre_rmsnorm_aiv_kernel(
    GM_ADDR x_gm, GM_ADDR fn_gm, GM_ADDR scale_gm, GM_ADDR base_gm, GM_ADDR norm_w_gm,
    GM_ADDR ws_gm, GM_ADDR y_gm, GM_ADDR post_gm, GM_ADDR comb_gm,
    uint32_t M, uint32_t sinkhorn_iters, float rms_eps, float hc_eps, float norm_eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    hc_pre_aiv_v3_impl<true>(
        x_gm, fn_gm, scale_gm, base_gm, norm_w_gm,
        ws_gm, y_gm, post_gm, comb_gm,
        M, sinkhorn_iters, rms_eps, hc_eps, norm_eps);
}

extern "C" void launch_hc_pre_aiv(
    void *stream,
    void *x_gm, void *fn_gm, void *scale_gm, void *base_gm,
    void *ws_gm, void *y_gm, void *post_gm, void *comb_gm,
    uint32_t M, uint32_t sinkhorn_iters, float rms_eps, float hc_eps)
{
    hc_pre_aiv_kernel<<<N_BLKS, nullptr, stream>>>(
        (GM_ADDR)x_gm, (GM_ADDR)fn_gm, (GM_ADDR)scale_gm, (GM_ADDR)base_gm,
        (GM_ADDR)ws_gm, (GM_ADDR)y_gm, (GM_ADDR)post_gm, (GM_ADDR)comb_gm,
        M, sinkhorn_iters, rms_eps, hc_eps);
}

extern "C" void launch_hc_pre_rmsnorm_aiv(
    void *stream,
    void *x_gm, void *fn_gm, void *scale_gm, void *base_gm, void *norm_w_gm,
    void *ws_gm, void *y_gm, void *post_gm, void *comb_gm,
    uint32_t M, uint32_t sinkhorn_iters, float rms_eps, float hc_eps, float norm_eps)
{
    hc_pre_rmsnorm_aiv_kernel<<<N_BLKS, nullptr, stream>>>(
        (GM_ADDR)x_gm, (GM_ADDR)fn_gm, (GM_ADDR)scale_gm, (GM_ADDR)base_gm, (GM_ADDR)norm_w_gm,
        (GM_ADDR)ws_gm, (GM_ADDR)y_gm, (GM_ADDR)post_gm, (GM_ADDR)comb_gm,
        M, sinkhorn_iters, rms_eps, hc_eps, norm_eps);
}
