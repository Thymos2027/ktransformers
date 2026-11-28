// SPDX-License-Identifier: Apache-2.0
// AscendC FUSED MXFP4 (raw GGUF block_mxfp4) -> DIRECT CONTIGUOUS FRACTAL_NZ [Ec, OUT/32, IN/16, 16, 32]
// + per-channel oscale.
//
// Why this is dramatically faster than v1 (ND strided) and baseline (PyTorch cat/fp16/transpose/cast/copy):
//   1. Each strip processes 32 consecutive OUT rows (one n1 fractal strip) in UB (164 KB < 192 KB).
//   2. Max reduction accumulates across all IN strips in UB, doing only ONE PIPE_ALL scalar read per row.
//   3. Hardware TransDataTo5HD<half> transposes 32x32 tiles into exact [2, 16, 32] FRACTAL_NZ blocks.
//   4. Batches 4 pairs (4,096 contiguous bytes, dstStride = 0!) per GM DataCopy straight into the
//      pre-reserved FRACTAL_NZ streaming slot -- ZERO 32B strided HBM writes, ZERO PyTorch post-step.
#include "kernel_operator.h"
using namespace AscendC;

constexpr int32_t S_HALF = 512;          // codes per strip (1024 weights = 32 MXFP4 blocks)
constexpr int32_t S_NB = 32;             // blocks per strip
constexpr int32_t S_IN = 1024;           // weights per strip
constexpr int32_t S_BLK_BYTES = 544;     // 32 * 17 bytes (exact 32B multiple: 17 * 32)
constexpr int32_t IN_MAX = 4096;
constexpr int32_t STRIP_ROWS = 32;
constexpr int32_t OUT_BATCH_PAIRS = 4;   // 4 * 1024 B = 4,096 B contiguous GM burst

extern "C" __global__ __aicore__ void mxfp4_fused_blk_nz(
    GM_ADDR blocks, GM_ADDR outg, GM_ADDR oscaleg,
    GM_ADDR lutLoG, GM_ADDR lutHiG, GM_ADDR lutE8G,
    GM_ADDR scOffG, GM_ADDR codeOffG, GM_ADDR scaleOffG,
    uint32_t Ec, uint32_t OUT, uint32_t IN)
{
    const uint32_t blkid = (uint32_t)GetBlockIdx();
    const uint32_t nblk = (uint32_t)GetBlockNum();
    const uint32_t n1Count = OUT / STRIP_ROWS;
    const uint32_t m1Count = IN / 16;
    const uint32_t totalStrips = Ec * n1Count;
    const uint32_t numStripsIn = IN / S_IN;
    const uint32_t nb17 = (IN / 32) * 17;

    GlobalTensor<uint8_t> gBlocks;
    GlobalTensor<int8_t> gOut;
    GlobalTensor<float> gOscale, gLutLo, gLutHi, gLutE8;
    GlobalTensor<uint32_t> gScOff, gCodeOff, gScaleOff;
    gBlocks.SetGlobalBuffer((__gm__ uint8_t *)blocks);
    gOut.SetGlobalBuffer((__gm__ int8_t *)outg);
    gOscale.SetGlobalBuffer((__gm__ float *)oscaleg);
    gLutLo.SetGlobalBuffer((__gm__ float *)lutLoG);
    gLutHi.SetGlobalBuffer((__gm__ float *)lutHiG);
    gLutE8.SetGlobalBuffer((__gm__ float *)lutE8G);
    gScOff.SetGlobalBuffer((__gm__ uint32_t *)scOffG);
    gCodeOff.SetGlobalBuffer((__gm__ uint32_t *)codeOffG);
    gScaleOff.SetGlobalBuffer((__gm__ uint32_t *)scaleOffG);

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> qBlk;
    TQue<QuePosition::VECOUT, 2> qOut;
    pipe.InitBuffer(qBlk, 2, S_BLK_BYTES * sizeof(uint8_t));               // 1,088 B
    pipe.InitBuffer(qOut, 2, OUT_BATCH_PAIRS * 1024 * sizeof(int8_t));     // 8,192 B (2 x 4 KB)

    TBuf<TPosition::VECCALC> tQRows, tRowF32, tRowMax;
    TBuf<TPosition::VECCALC> tLutLo, tLutHi, tLutE8, tScOff, tCodeOff, tScaleOff;
    TBuf<TPosition::VECCALC> tBlkH, tOff, tOffH, tScI, tScF, tScHalf, tAbs, tWork, tOutH, tAcc;
    pipe.InitBuffer(tQRows, STRIP_ROWS * IN_MAX * sizeof(int8_t));         // 131,072 B (128 KB)
    pipe.InitBuffer(tRowF32, IN_MAX * sizeof(float));                      // 16,384 B (reused for transpose)
    pipe.InitBuffer(tRowMax, S_HALF * sizeof(float));                      // 2,048 B
    pipe.InitBuffer(tLutLo, 256 * sizeof(float));                          // 1,024 B
    pipe.InitBuffer(tLutHi, 256 * sizeof(float));                          // 1,024 B
    pipe.InitBuffer(tLutE8, 256 * sizeof(float));                          // 1,024 B
    pipe.InitBuffer(tScOff, S_HALF * sizeof(uint32_t));                    // 2,048 B
    pipe.InitBuffer(tCodeOff, S_HALF * sizeof(uint32_t));                  // 2,048 B
    pipe.InitBuffer(tScaleOff, S_NB * sizeof(uint32_t));                   // 128 B
    pipe.InitBuffer(tBlkH, S_BLK_BYTES * sizeof(half));                    // 1,088 B
    pipe.InitBuffer(tOff, S_HALF * sizeof(int32_t));                       // 2,048 B
    pipe.InitBuffer(tOffH, S_HALF * sizeof(half));                         // 1,024 B
    pipe.InitBuffer(tScI, S_NB * sizeof(int32_t));                         // 128 B
    pipe.InitBuffer(tScF, S_NB * sizeof(float));                           // 128 B
    pipe.InitBuffer(tScHalf, S_HALF * sizeof(float));                      // 2,048 B
    pipe.InitBuffer(tAbs, S_HALF * sizeof(float));                         // 2,048 B
    pipe.InitBuffer(tWork, S_HALF * sizeof(float));                        // 2,048 B
    pipe.InitBuffer(tOutH, S_IN * sizeof(half));                           // 2,048 B
    pipe.InitBuffer(tAcc, STRIP_ROWS * sizeof(float));                     // 128 B

    LocalTensor<int8_t> qRows = tQRows.Get<int8_t>();
    LocalTensor<float> rowF32 = tRowF32.Get<float>();
    LocalTensor<float> rowMax = tRowMax.Get<float>();
    LocalTensor<float> lutLo = tLutLo.Get<float>();
    LocalTensor<float> lutHi = tLutHi.Get<float>();
    LocalTensor<float> lutE8 = tLutE8.Get<float>();
    LocalTensor<uint32_t> scOff = tScOff.Get<uint32_t>();
    LocalTensor<uint32_t> codeOff = tCodeOff.Get<uint32_t>();
    LocalTensor<uint32_t> scaleOff = tScaleOff.Get<uint32_t>();
    LocalTensor<half> blkH = tBlkH.Get<half>();
    LocalTensor<int32_t> off = tOff.Get<int32_t>();
    LocalTensor<half> offH = tOffH.Get<half>();
    LocalTensor<int32_t> scI = tScI.Get<int32_t>();
    LocalTensor<float> scF = tScF.Get<float>();
    LocalTensor<float> scHalf = tScHalf.Get<float>();
    LocalTensor<float> absb = tAbs.Get<float>();
    LocalTensor<float> work = tWork.Get<float>();
    LocalTensor<half> outH = tOutH.Get<half>();
    LocalTensor<float> acc = tAcc.Get<float>();

    // Reuse tRowF32 (16,384 B) for non-overlapping transpose scratch in Phase 2.
    LocalTensor<int8_t> trBytes = tRowF32.Get<int8_t>();
    LocalTensor<half> trHalves = tRowF32.Get<half>();
    LocalTensor<int8_t> b32A = trBytes[0];            // 512 B
    LocalTensor<int8_t> b32B = trBytes[512];          // 512 B
    LocalTensor<half> h32A = trHalves[512];           // 1,024 B
    LocalTensor<half> h32B = trHalves[1024];          // 1,024 B
    LocalTensor<half> sq0 = trHalves[1536];           // 512 B
    LocalTensor<half> sq1 = trHalves[1792];           // 512 B
    LocalTensor<half> sq2 = trHalves[2048];           // 512 B
    LocalTensor<half> sq3 = trHalves[2304];           // 512 B
    LocalTensor<half> tr0 = trHalves[2560];           // 512 B
    LocalTensor<half> tr1 = trHalves[2816];           // 512 B
    LocalTensor<half> tr2 = trHalves[3072];           // 512 B
    LocalTensor<half> tr3 = trHalves[3328];           // 512 B
    LocalTensor<half> combH = trHalves[3584];         // 2,048 B

    DataCopy(lutLo, gLutLo, 256);
    DataCopy(lutHi, gLutHi, 256);
    DataCopy(lutE8, gLutE8, 256);
    DataCopy(scOff, gScOff, S_HALF);
    DataCopy(codeOff, gCodeOff, S_HALF);
    DataCopy(scaleOff, gScaleOff, S_NB);
    PipeBarrier<PIPE_ALL>();

    DataCopyParams cpHalfInterleave;
    cpHalfInterleave.blockCount = S_NB;
    cpHalfInterleave.blockLen = 1;
    cpHalfInterleave.srcStride = 0;
    cpHalfInterleave.dstStride = 1;

    DataCopyParams cpGather32;
    cpGather32.blockCount = 16;
    cpGather32.blockLen = 1;
    cpGather32.srcStride = (uint16_t)((IN - 32) / 32);
    cpGather32.dstStride = 0;

    DataCopyParams cpSplit16;
    cpSplit16.blockCount = 16;
    cpSplit16.blockLen = 1;
    cpSplit16.srcStride = 1;
    cpSplit16.dstStride = 0;

    DataCopyParams cpMerge16;
    cpMerge16.blockCount = 16;
    cpMerge16.blockLen = 1;
    cpMerge16.srcStride = 0;
    cpMerge16.dstStride = 1;

    TransDataTo5HDParams transParams;
    transParams.dstHighHalf = false;
    transParams.srcHighHalf = false;
    transParams.repeatTimes = 1;
    transParams.dstRepStride = 0;
    transParams.srcRepStride = 0;

    LocalTensor<half> srcList0[16], dstList0[16];
    LocalTensor<half> srcList1[16], dstList1[16];
    LocalTensor<half> srcList2[16], dstList2[16];
    LocalTensor<half> srcList3[16], dstList3[16];
    for (int32_t i = 0; i < 16; i++) {
        srcList0[i] = sq0[i * 16]; dstList0[i] = tr0[i * 16];
        srcList1[i] = sq1[i * 16]; dstList1[i] = tr1[i * 16];
        srcList2[i] = sq2[i * 16]; dstList2[i] = tr2[i * 16];
        srcList3[i] = sq3[i * 16]; dstList3[i] = tr3[i * 16];
    }

    for (uint32_t strip = blkid; strip < totalStrips; strip += nblk) {
        const uint32_t e = strip / n1Count;
        const uint32_t n1 = strip % n1Count;
        const uint32_t r0 = e * OUT + n1 * STRIP_ROWS;

        // Phase 1: Decode & quantize all 32 rows into qRows[32, IN] (final halfblock K-order).
        for (uint32_t k = 0; k < STRIP_ROWS; k++) {
            const uint32_t r = r0 + k;

            for (uint32_t si = 0; si < numStripsIn; si++) {
                LocalTensor<float> vlo = rowF32[si * S_IN];
                LocalTensor<float> vhi = rowF32[si * S_IN + S_HALF];

                LocalTensor<uint8_t> bu = qBlk.AllocTensor<uint8_t>();
                DataCopy(bu, gBlocks[(uint64_t)r * nb17 + (uint64_t)si * S_BLK_BYTES], S_BLK_BYTES);
                qBlk.EnQue(bu);
                LocalTensor<uint8_t> buU = qBlk.DeQue<uint8_t>();
                Cast(blkH, buU, RoundMode::CAST_NONE, S_BLK_BYTES);
                qBlk.FreeTensor(buU);
                PipeBarrier<PIPE_V>();

                Gather(offH, blkH, codeOff, (uint32_t)0, S_HALF);
                Muls(offH, offH, (half)4.0, S_HALF);
                Cast(off, offH, RoundMode::CAST_RINT, S_HALF);
                LocalTensor<uint32_t> offU = off.ReinterpretCast<uint32_t>();
                Gather(vlo, lutLo, offU, (uint32_t)0, S_HALF);
                Gather(vhi, lutHi, offU, (uint32_t)0, S_HALF);

                Gather(offH, blkH, scaleOff, (uint32_t)0, S_NB);
                Muls(offH, offH, (half)4.0, S_NB);
                Cast(scI, offH, RoundMode::CAST_RINT, S_NB);
                Gather(scF, lutE8, scI.ReinterpretCast<uint32_t>(), (uint32_t)0, S_NB);
                PipeBarrier<PIPE_V>();
                Gather(scHalf, scF, scOff, (uint32_t)0, S_HALF);
                Mul(vlo, vlo, scHalf, S_HALF);
                Mul(vhi, vhi, scHalf, S_HALF);
                PipeBarrier<PIPE_V>();

                Abs(absb, vlo, S_HALF);
                Abs(work, vhi, S_HALF);
                if (si == 0) {
                    Max(rowMax, absb, work, S_HALF);
                } else {
                    Max(scHalf, absb, work, S_HALF);
                    PipeBarrier<PIPE_V>();
                    Max(rowMax, rowMax, scHalf, S_HALF);
                }
                PipeBarrier<PIPE_V>();
            }

            // Single reduction & single PIPE_ALL per row!
            LocalTensor<float> fa = rowMax, fb = absb;
            for (uint32_t h = S_HALF >> 1; h >= 8; h >>= 1) {
                Max(fb, fa, fa[h], h);
                PipeBarrier<PIPE_V>();
                LocalTensor<float> tmp = fa; fa = fb; fb = tmp;
            }
            PipeBarrier<PIPE_ALL>();
            float rowAmax = fa.GetValue(0);
            for (int32_t i = 1; i < 8; i++) {
                float v = fa.GetValue(i);
                if (v > rowAmax) rowAmax = v;
            }
            if (rowAmax < 1e-8f) rowAmax = 1e-8f;
            acc.SetValue(k, rowAmax / 127.0f);
            const float inv = 127.0f / rowAmax;
            PipeBarrier<PIPE_ALL>();

            for (uint32_t si = 0; si < numStripsIn; si++) {
                LocalTensor<float> vlo = rowF32[si * S_IN];
                LocalTensor<float> vhi = rowF32[si * S_IN + S_HALF];

                Muls(vlo, vlo, inv, S_HALF);
                Muls(vhi, vhi, inv, S_HALF);
                PipeBarrier<PIPE_V>();
                Mins(vlo, vlo, 127.0f, S_HALF); Maxs(vlo, vlo, -127.0f, S_HALF);
                Mins(vhi, vhi, 127.0f, S_HALF); Maxs(vhi, vhi, -127.0f, S_HALF);
                PipeBarrier<PIPE_V>();

                Cast(offH, vlo, RoundMode::CAST_NONE, S_HALF);
                PipeBarrier<PIPE_V>();
                DataCopy(outH[0], offH, cpHalfInterleave);
                PipeBarrier<PIPE_V>();
                Cast(offH, vhi, RoundMode::CAST_NONE, S_HALF);
                PipeBarrier<PIPE_V>();
                DataCopy(outH[16], offH, cpHalfInterleave);
                PipeBarrier<PIPE_V>();

                Cast(qRows[k * IN + si * S_IN], outH, RoundMode::CAST_RINT, S_IN);
                PipeBarrier<PIPE_V>();
            }
        }

        // Flush 32 oscales (128B, contiguous) to GM.
        PipeBarrier<PIPE_ALL>();
        DataCopy(gOscale[r0], acc, STRIP_ROWS);
        PipeBarrier<PIPE_ALL>();

        // Phase 2: Transpose qRows[32, IN] -> CONTIGUOUS FRACTAL_NZ [e, n1, m1=0..IN/16-1, 16, 32]!
        // Batches 4 pairs (= 8 fractal blocks = 4,096 contiguous bytes, dstStride = 0) per GM DataCopy!
        const uint64_t nzStripBase = (uint64_t)(e * n1Count + n1) * m1Count * 512;
        const uint32_t nPairs = IN / 32;
        for (uint32_t pBase = 0; pBase < nPairs; pBase += OUT_BATCH_PAIRS) {
            LocalTensor<int8_t> outBatch = qOut.AllocTensor<int8_t>();
            for (uint32_t bi = 0; bi < OUT_BATCH_PAIRS; bi++) {
                const uint32_t p = pBase + bi;
                DataCopy(b32A, qRows[p * 32], cpGather32);
                DataCopy(b32B, qRows[16 * IN + p * 32], cpGather32);
                PipeBarrier<PIPE_V>();

                Cast(h32A, b32A, RoundMode::CAST_NONE, 512);
                Cast(h32B, b32B, RoundMode::CAST_NONE, 512);
                PipeBarrier<PIPE_V>();

                DataCopy(sq0, h32A[0], cpSplit16);
                DataCopy(sq1, h32A[16], cpSplit16);
                DataCopy(sq2, h32B[0], cpSplit16);
                DataCopy(sq3, h32B[16], cpSplit16);
                PipeBarrier<PIPE_V>();

                TransDataTo5HD<half>(dstList0, srcList0, transParams);
                TransDataTo5HD<half>(dstList1, srcList1, transParams);
                TransDataTo5HD<half>(dstList2, srcList2, transParams);
                TransDataTo5HD<half>(dstList3, srcList3, transParams);
                PipeBarrier<PIPE_V>();

                DataCopy(combH[0], tr0, cpMerge16);
                DataCopy(combH[16], tr2, cpMerge16);
                DataCopy(combH[512], tr1, cpMerge16);
                DataCopy(combH[528], tr3, cpMerge16);
                PipeBarrier<PIPE_V>();

                Cast(outBatch[bi * 1024], combH, RoundMode::CAST_NONE, 1024);
                PipeBarrier<PIPE_V>();
            }
            qOut.EnQue(outBatch);
            LocalTensor<int8_t> outReady = qOut.DeQue<int8_t>();
            // 4,096 contiguous bytes written linearly at peak HBM bandwidth!
            DataCopy(gOut[nzStripBase + (uint64_t)pBase * 1024], outReady, OUT_BATCH_PAIRS * 1024);
            qOut.FreeTensor(outReady);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" void launch_mxfp4_fused_blk_nz(void *stream, uint32_t blockdim,
    uint8_t *blocks, int8_t *out_nz, float *oscale,
    float *lutLo, float *lutHi, float *lutE8,
    uint32_t *scOff, uint32_t *codeOff, uint32_t *scaleOff,
    uint32_t Ec, uint32_t OUT, uint32_t IN)
{
    mxfp4_fused_blk_nz<<<blockdim, nullptr, stream>>>(
        (GM_ADDR)blocks, (GM_ADDR)out_nz, (GM_ADDR)oscale,
        (GM_ADDR)lutLo, (GM_ADDR)lutHi, (GM_ADDR)lutE8,
        (GM_ADDR)scOff, (GM_ADDR)codeOff, (GM_ADDR)scaleOff,
        Ec, OUT, IN);
}
