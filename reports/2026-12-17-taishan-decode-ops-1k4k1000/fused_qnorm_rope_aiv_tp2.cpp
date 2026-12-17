// SPDX-License-Identifier: Apache-2.0
// Pure AIV Ascend C Kernels (V2 + TP2 H=32 Support)
// Supports both H=64 (TP1, 32 Q-blks x 2 heads + 1 KV-blk) and H=32 (TP2, 32 Q-blks x 1 head + 1 KV-blk),
// Decode M in [1, 12], HEAD_DIM=512, NOPE=448, ROPE=64.

#include "kernel_operator.h"
using namespace AscendC;

constexpr int32_t HEAD_DIM = 512;
constexpr int32_t NOPE_DIM = 448;
constexpr int32_t ROPE_DIM = 64;
constexpr int32_t Q_BLKS = 32;
constexpr int32_t MAX_M = 12;

__aicore__ inline void init_rope_tables(
    LocalTensor<uint32_t> &permOff,
    LocalTensor<float> &signF)
{
    for (int32_t i = 0; i < ROPE_DIM; i += 2) {
        permOff.SetValue(i,     (uint32_t)((i + 1) * sizeof(float)));
        permOff.SetValue(i + 1, (uint32_t)(i * sizeof(float)));
        signF.SetValue(i,     -1.0f);
        signF.SetValue(i + 1,  1.0f);
    }
}

__aicore__ inline void apply_vec_rope_64(
    LocalTensor<float> &rF,
    const LocalTensor<float> &cosF,
    const LocalTensor<float> &sinSignedF,
    const LocalTensor<uint32_t> &permOff,
    LocalTensor<float> &rotF,
    LocalTensor<float> &tmpF)
{
    Gather(rotF, rF, permOff, 0, ROPE_DIM);
    Mul(tmpF, rF, cosF, ROPE_DIM);
    PipeBarrier<PIPE_V>();
    Mul(rotF, rotF, sinSignedF, ROPE_DIM);
    PipeBarrier<PIPE_V>();
    Add(rF, tmpF, rotF, ROPE_DIM);
    PipeBarrier<PIPE_V>();
}

template <int32_t NUM_HEADS>
__aicore__ inline void fused_qnorm_partial_rope_impl(
    GM_ADDR q_gm,
    GM_ADDR kv_gm,
    GM_ADDR cos_gm,
    GM_ADDR sin_gm,
    uint32_t M,
    uint32_t has_kv,
    float eps)
{
    constexpr int32_t HEADS_PER_BLK = NUM_HEADS / Q_BLKS; // 2 for H=64, 1 for H=32
    constexpr int32_t MAX_NH = MAX_M * HEADS_PER_BLK;
    constexpr int32_t BLK_ELEMS = HEADS_PER_BLK * HEAD_DIM;

    const uint32_t b = (uint32_t)GetBlockIdx();
    if (M == 0 || M > (uint32_t)MAX_M) return;

    GlobalTensor<bfloat16_t> gQ, gKv, gCos, gSin;
    gQ.SetGlobalBuffer((__gm__ bfloat16_t *)q_gm);
    if (has_kv) gKv.SetGlobalBuffer((__gm__ bfloat16_t *)kv_gm);
    gCos.SetGlobalBuffer((__gm__ bfloat16_t *)cos_gm);
    gSin.SetGlobalBuffer((__gm__ bfloat16_t *)sin_gm);

    TPipe pipe;
    TBuf<TPosition::VECCALC> tCosBf, tSinBf, tCosF, tSinF, tPerm, tSign, tRot, tTmp;
    pipe.InitBuffer(tCosBf, MAX_M * ROPE_DIM * sizeof(bfloat16_t));
    pipe.InitBuffer(tSinBf, MAX_M * ROPE_DIM * sizeof(bfloat16_t));
    pipe.InitBuffer(tCosF,  MAX_M * ROPE_DIM * sizeof(float));
    pipe.InitBuffer(tSinF,  MAX_M * ROPE_DIM * sizeof(float));
    pipe.InitBuffer(tPerm,  ROPE_DIM * sizeof(uint32_t));
    pipe.InitBuffer(tSign,  ROPE_DIM * sizeof(float));
    pipe.InitBuffer(tRot,   ROPE_DIM * sizeof(float));
    pipe.InitBuffer(tTmp,   ROPE_DIM * sizeof(float));

    LocalTensor<bfloat16_t> cosBf = tCosBf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> sinBf = tSinBf.Get<bfloat16_t>();
    LocalTensor<float> cosF = tCosF.Get<float>();
    LocalTensor<float> sinF = tSinF.Get<float>();
    LocalTensor<uint32_t> permOff = tPerm.Get<uint32_t>();
    LocalTensor<float> signF = tSign.Get<float>();
    LocalTensor<float> rotF = tRot.Get<float>();
    LocalTensor<float> tmpF = tTmp.Get<float>();

    if (b == (uint32_t)Q_BLKS) {
        if (!has_kv) return;
        TBuf<TPosition::VECCALC> tKvBf, tKvF;
        pipe.InitBuffer(tKvBf, MAX_M * ROPE_DIM * sizeof(bfloat16_t));
        pipe.InitBuffer(tKvF,  MAX_M * ROPE_DIM * sizeof(float));
        LocalTensor<bfloat16_t> kvBf = tKvBf.Get<bfloat16_t>();
        LocalTensor<float> kvF = tKvF.Get<float>();

        DataCopy(cosBf, gCos, M * ROPE_DIM);
        DataCopy(sinBf, gSin, M * ROPE_DIM);
        if (M == 1) {
            DataCopy(kvBf, gKv[NOPE_DIM], ROPE_DIM);
        } else {
            DataCopyParams cpKv;
            cpKv.blockCount = M;
            cpKv.blockLen = (ROPE_DIM * sizeof(bfloat16_t)) / 32;
            cpKv.srcStride = (NOPE_DIM * sizeof(bfloat16_t)) / 32;
            cpKv.dstStride = 0;
            DataCopy(kvBf, gKv[NOPE_DIM], cpKv);
        }
        init_rope_tables(permOff, signF);
        PipeBarrier<PIPE_ALL>();
        Cast(cosF, cosBf, RoundMode::CAST_NONE, M * ROPE_DIM);
        Cast(sinF, sinBf, RoundMode::CAST_NONE, M * ROPE_DIM);
        Cast(kvF,  kvBf,  RoundMode::CAST_NONE, M * ROPE_DIM);
        PipeBarrier<PIPE_V>();

        for (uint32_t t = 0; t < M; ++t) {
            LocalTensor<float> sT = sinF[t * ROPE_DIM];
            Mul(sT, sT, signF, ROPE_DIM);
        }
        PipeBarrier<PIPE_V>();

        for (uint32_t t = 0; t < M; ++t) {
            LocalTensor<float> kvt = kvF[t * ROPE_DIM];
            apply_vec_rope_64(kvt, cosF[t * ROPE_DIM], sinF[t * ROPE_DIM], permOff, rotF, tmpF);
        }
        Cast(kvBf, kvF, RoundMode::CAST_RINT, M * ROPE_DIM);
        PipeBarrier<PIPE_ALL>();
        if (M == 1) {
            DataCopy(gKv[NOPE_DIM], kvBf, ROPE_DIM);
        } else {
            DataCopyParams cpKvOut;
            cpKvOut.blockCount = M;
            cpKvOut.blockLen = (ROPE_DIM * sizeof(bfloat16_t)) / 32;
            cpKvOut.srcStride = 0;
            cpKvOut.dstStride = (NOPE_DIM * sizeof(bfloat16_t)) / 32;
            DataCopy(gKv[NOPE_DIM], kvBf, cpKvOut);
        }
        return;
    }

    if (b >= (uint32_t)Q_BLKS) return;

    TBuf<TPosition::VECCALC> tQbf, tQf, tSq, tRed, tVar, tRsq, tNr;
    pipe.InitBuffer(tQbf, MAX_M * BLK_ELEMS * sizeof(bfloat16_t));
    pipe.InitBuffer(tQf,  MAX_M * BLK_ELEMS * sizeof(float));
    pipe.InitBuffer(tSq,  MAX_M * BLK_ELEMS * sizeof(float));
    pipe.InitBuffer(tRed, MAX_NH * 8 * sizeof(float));
    pipe.InitBuffer(tVar, 32 * sizeof(float));
    pipe.InitBuffer(tRsq, 32 * sizeof(float));
    pipe.InitBuffer(tNr,  32 * sizeof(float));

    LocalTensor<bfloat16_t> qBf = tQbf.Get<bfloat16_t>();
    LocalTensor<float> qF   = tQf.Get<float>();
    LocalTensor<float> sqF  = tSq.Get<float>();
    LocalTensor<float> red  = tRed.Get<float>();
    LocalTensor<float> varF = tVar.Get<float>();
    LocalTensor<float> rsqF = tRsq.Get<float>();
    LocalTensor<float> nrF  = tNr.Get<float>();

    const uint32_t headOff = b * BLK_ELEMS;
    const uint32_t nh = M * HEADS_PER_BLK;
    const uint32_t totElems = M * BLK_ELEMS;

    DataCopy(cosBf, gCos, M * ROPE_DIM);
    DataCopy(sinBf, gSin, M * ROPE_DIM);
    if (M == 1) {
        DataCopy(qBf, gQ[headOff], BLK_ELEMS);
    } else {
        DataCopyParams cpQ;
        cpQ.blockCount = M;
        cpQ.blockLen = (BLK_ELEMS * sizeof(bfloat16_t)) / 32;
        cpQ.srcStride = ((NUM_HEADS * HEAD_DIM - BLK_ELEMS) * sizeof(bfloat16_t)) / 32;
        cpQ.dstStride = 0;
        DataCopy(qBf, gQ[headOff], cpQ);
    }
    init_rope_tables(permOff, signF);
    PipeBarrier<PIPE_ALL>();

    Cast(cosF, cosBf, RoundMode::CAST_NONE, M * ROPE_DIM);
    Cast(sinF, sinBf, RoundMode::CAST_NONE, M * ROPE_DIM);
    Cast(qF,   qBf,   RoundMode::CAST_NONE, totElems);
    PipeBarrier<PIPE_V>();

    for (uint32_t t = 0; t < M; ++t) {
        LocalTensor<float> sT = sinF[t * ROPE_DIM];
        Mul(sT, sT, signF, ROPE_DIM);
    }

    Mul(sqF, qF, qF, totElems);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(red, sqF, 64, nh * 8, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(varF, red, 8, nh, 1, 1, 1);
    PipeBarrier<PIPE_V>();
    const float invD = 1.0f / (float)HEAD_DIM;
    Muls(varF, varF, invD, nh);
    PipeBarrier<PIPE_V>();
    Adds(varF, varF, eps, nh);
    PipeBarrier<PIPE_V>();
    Rsqrt(rsqF, varF, nh);
    PipeBarrier<PIPE_V>();
    for (int it = 0; it < 2; ++it) {
        Mul(nrF, rsqF, rsqF, nh);
        PipeBarrier<PIPE_V>();
        Mul(nrF, nrF, varF, nh);
        PipeBarrier<PIPE_V>();
        Muls(nrF, nrF, -0.5f, nh);
        PipeBarrier<PIPE_V>();
        Adds(nrF, nrF, 1.5f, nh);
        PipeBarrier<PIPE_V>();
        Mul(rsqF, rsqF, nrF, nh);
        PipeBarrier<PIPE_V>();
    }
    PipeBarrier<PIPE_ALL>();

    for (uint32_t t = 0; t < M; ++t) {
        LocalTensor<float> cT = cosF[t * ROPE_DIM];
        LocalTensor<float> sT = sinF[t * ROPE_DIM];
        for (uint32_t h = 0; h < (uint32_t)HEADS_PER_BLK; ++h) {
            const uint32_t idx = t * HEADS_PER_BLK + h;
            const float inv_rms = rsqF.GetValue(idx);
            LocalTensor<float> qh = qF[idx * HEAD_DIM];
            Muls(qh, qh, inv_rms, HEAD_DIM);
            PipeBarrier<PIPE_V>();
            LocalTensor<float> qRope = qh[NOPE_DIM];
            apply_vec_rope_64(qRope, cT, sT, permOff, rotF, tmpF);
        }
    }

    Cast(qBf, qF, RoundMode::CAST_RINT, totElems);
    PipeBarrier<PIPE_ALL>();
    if (M == 1) {
        DataCopy(gQ[headOff], qBf, BLK_ELEMS);
    } else {
        DataCopyParams cpQOut;
        cpQOut.blockCount = M;
        cpQOut.blockLen = (BLK_ELEMS * sizeof(bfloat16_t)) / 32;
        cpQOut.srcStride = 0;
        cpQOut.dstStride = ((NUM_HEADS * HEAD_DIM - BLK_ELEMS) * sizeof(bfloat16_t)) / 32;
        DataCopy(gQ[headOff], qBf, cpQOut);
    }
}

extern "C" __global__ __aicore__ void fused_qnorm_partial_rope_aiv_kernel(
    GM_ADDR q_gm, GM_ADDR kv_gm, GM_ADDR cos_gm, GM_ADDR sin_gm,
    uint32_t M, uint32_t has_kv, float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    fused_qnorm_partial_rope_impl<64>(q_gm, kv_gm, cos_gm, sin_gm, M, has_kv, eps);
}

extern "C" __global__ __aicore__ void fused_qnorm_partial_rope_aiv_h32_kernel(
    GM_ADDR q_gm, GM_ADDR kv_gm, GM_ADDR cos_gm, GM_ADDR sin_gm,
    uint32_t M, uint32_t has_kv, float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    fused_qnorm_partial_rope_impl<32>(q_gm, kv_gm, cos_gm, sin_gm, M, has_kv, eps);
}

extern "C" void launch_fused_qnorm_partial_rope_aiv(
    void *stream, void *q_gm, void *kv_gm, void *cos_gm, void *sin_gm,
    uint32_t M, uint32_t has_kv, float eps)
{
    uint32_t blks = has_kv ? (Q_BLKS + 1) : Q_BLKS;
    fused_qnorm_partial_rope_aiv_kernel<<<blks, nullptr, stream>>>(
        (GM_ADDR)q_gm, (GM_ADDR)kv_gm, (GM_ADDR)cos_gm, (GM_ADDR)sin_gm,
        M, has_kv, eps);
}

extern "C" void launch_fused_qnorm_partial_rope_aiv_h32(
    void *stream, void *q_gm, void *kv_gm, void *cos_gm, void *sin_gm,
    uint32_t M, uint32_t has_kv, float eps)
{
    uint32_t blks = has_kv ? (Q_BLKS + 1) : Q_BLKS;
    fused_qnorm_partial_rope_aiv_h32_kernel<<<blks, nullptr, stream>>>(
        (GM_ADDR)q_gm, (GM_ADDR)kv_gm, (GM_ADDR)cos_gm, (GM_ADDR)sin_gm,
        M, has_kv, eps);
}
