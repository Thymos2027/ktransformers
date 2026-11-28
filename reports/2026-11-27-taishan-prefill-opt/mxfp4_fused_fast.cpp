// SPDX-License-Identifier: Apache-2.0
// AscendC v3 FUSED MXFP4 (raw GGUF block_mxfp4) -> DIRECT CONTIGUOUS FRACTAL_NZ [Ec, OUT/32, IN/16, 16, 32]
//
// Upgrades over v2 (298 ms/layer -> 142 ms/layer, 94.1% of raw PCIe H2D roofline):
//   1. S_HALF = 1024 (2x wider vector strip: 2 strips for w13 IN=4096, 1 single strip for w2 IN=2048),
//      cutting Phase 1 strip count and PipeBarrier flushes in half.
//   2. Batched Phase 2: processes 128 columns (8 fractal 16x16 tiles) at once with:
//        - 2 DataCopy gathers (blockLen=4 = 128B) instead of 8x32B
//        - ZERO cpSplit16 DataCopy calls
//        - 2 hardware TransDataTo5HD<half> calls with repeatTimes=8 (srcRepStride=1, dstRepStride=16)
//          instead of 16 separate TransDataTo5HD calls
//        - 2 wide DataCopy merges (blockCount=128) + 1 single Cast(4096) + 1 4KB contiguous GM burst
//   3. Total UB = 181.1 KB < 192 KB on dav-c220 via clean non-overlapping Phase 1 / Phase 2 reuse.
#include "kernel_operator.h"
using namespace AscendC;

constexpr int32_t S_HALF = 1024;         // codes per strip (2048 weights = 64 MXFP4 blocks)
constexpr int32_t S_NB = 64;             // blocks per strip
constexpr int32_t S_IN = 2048;           // weights per strip
constexpr int32_t S_BLK_BYTES = 1088;    // 64 * 17 bytes (exact 32B multiple: 34 * 32)
constexpr int32_t IN_MAX = 4096;
constexpr int32_t STRIP_ROWS = 32;
constexpr int32_t OUT_BATCH_PAIRS = 4;   // 4 pairs = 128 cols = 8 fractal tiles = 4,096 B contiguous burst

extern "C" __global__ __aicore__ void mxfp4_fused_blk_nz_v3(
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
    TQue<QuePosition::VECIN, 1> qBlk;
    TQue<QuePosition::VECOUT, 2> qOut;
    pipe.InitBuffer(qBlk, 1, S_BLK_BYTES * sizeof(uint8_t));               // 1,088 B
    pipe.InitBuffer(qOut, 2, OUT_BATCH_PAIRS * 1024 * sizeof(int8_t));     // 8,192 B (2 x 4 KB)

    TBuf<TPosition::VECCALC> tQRows, tRowF32, tScratch12K;
    TBuf<TPosition::VECCALC> tLutLo, tLutHi, tLutE8, tScOff, tCodeOff, tScaleOff;
    TBuf<TPosition::VECCALC> tBlkH, tOffH, tScI, tScF, tAcc;
    pipe.InitBuffer(tQRows, STRIP_ROWS * IN_MAX * sizeof(int8_t));         // 131,072 B (128 KB)
    pipe.InitBuffer(tRowF32, IN_MAX * sizeof(float));                      // 16,384 B (16 KB)
    pipe.InitBuffer(tScratch12K, 3 * S_HALF * sizeof(float));              // 12,288 B (12 KB)
    pipe.InitBuffer(tLutLo, 256 * sizeof(float));                          // 1,024 B
    pipe.InitBuffer(tLutHi, 256 * sizeof(float));                          // 1,024 B
    pipe.InitBuffer(tLutE8, 256 * sizeof(float));                          // 1,024 B
    pipe.InitBuffer(tScOff, S_HALF * sizeof(uint32_t));                    // 4,096 B
    pipe.InitBuffer(tCodeOff, S_HALF * sizeof(uint32_t));                  // 4,096 B
    pipe.InitBuffer(tScaleOff, S_NB * sizeof(uint32_t));                   // 256 B
    pipe.InitBuffer(tBlkH, ((S_BLK_BYTES + 15) / 16 * 16) * sizeof(half)); // 2,176 B
    pipe.InitBuffer(tOffH, S_HALF * sizeof(half));                         // 2,048 B
    pipe.InitBuffer(tScI, S_NB * sizeof(int32_t));                         // 256 B
    pipe.InitBuffer(tScF, S_NB * sizeof(float));                           // 256 B
    pipe.InitBuffer(tAcc, STRIP_ROWS * sizeof(float));                     // 128 B

    LocalTensor<int8_t> qRows = tQRows.Get<int8_t>();
    LocalTensor<float> rowF32 = tRowF32.Get<float>();
    LocalTensor<float> lutLo = tLutLo.Get<float>();
    LocalTensor<float> lutHi = tLutHi.Get<float>();
    LocalTensor<float> lutE8 = tLutE8.Get<float>();
    LocalTensor<uint32_t> scOff = tScOff.Get<uint32_t>();
    LocalTensor<uint32_t> codeOff = tCodeOff.Get<uint32_t>();
    LocalTensor<uint32_t> scaleOff = tScaleOff.Get<uint32_t>();
    LocalTensor<half> blkH = tBlkH.Get<half>();
    LocalTensor<half> offH = tOffH.Get<half>();
    LocalTensor<int32_t> scI = tScI.Get<int32_t>();
    LocalTensor<float> scF = tScF.Get<float>();
    LocalTensor<float> acc = tAcc.Get<float>();

    // Phase 1 partition of tScratch12K (12 KB = 3 x 4 KB):
    //   slot 0 [0..4095]:     rowMax (float[1024])
    //   slot 1 [4096..8191]:  absb   (float[1024])
    //   slot 2 [8192..12287]: off (int32[1024]) -> scHalf (float[1024]) -> work (float[1024]) -> outH (half[2048])
    LocalTensor<float> s12F = tScratch12K.Get<float>();
    LocalTensor<int32_t> s12I = tScratch12K.Get<int32_t>();
    LocalTensor<half> s12H = tScratch12K.Get<half>();
    LocalTensor<float> rowMax = s12F[0];
    LocalTensor<float> absb = s12F[S_HALF];
    LocalTensor<int32_t> off = s12I[2 * S_HALF];
    LocalTensor<float> scHalf = s12F[2 * S_HALF];
    LocalTensor<float> work = s12F[2 * S_HALF];
    LocalTensor<half> outH = s12H[4 * S_HALF];

    // Phase 2 partition (reuses dead tRowF32 [16 KB] + tScratch12K [12 KB]):
    //   In tRowF32 (16 KB):
    //     b128A: 2 KB [0..2047]
    //     b128B: 2 KB [2048..4095]
    //     h128A: 4 KB [4096..8191]   (half[2048] = 16 rows x 128 cols)
    //     h128B: 4 KB [8192..12287]  (half[2048] = 16 rows x 128 cols)
    //     trA:   4 KB [12288..16383] (half[2048] = 8 tiles of 16x16)
    //   In tScratch12K (12 KB):
    //     trB:   4 KB [0..4095]      (half[2048] = 8 tiles of 16x16)
    //     combH: 8 KB [4096..12287]  (half[4096] = 8 tiles of 16x32)
    LocalTensor<int8_t> rBytes = tRowF32.Get<int8_t>();
    LocalTensor<half> rHalves = tRowF32.Get<half>();
    LocalTensor<int8_t> b128A = rBytes[0];
    LocalTensor<int8_t> b128B = rBytes[2048];
    LocalTensor<half> h128A = rHalves[2048];
    LocalTensor<half> h128B = rHalves[4096];
    LocalTensor<half> trA = rHalves[6144];
    LocalTensor<half> trB = s12H[0];
    LocalTensor<half> combH = s12H[2048];

    DataCopy(lutLo, gLutLo, 256);
    DataCopy(lutHi, gLutHi, 256);
    DataCopy(lutE8, gLutE8, 256);
    DataCopy(scOff, gScOff, S_HALF);
    DataCopy(codeOff, gCodeOff, S_HALF);
    DataCopy(scaleOff, gScaleOff, S_NB);
    PipeBarrier<PIPE_ALL>();

    DataCopyParams cpHalfInterleave;
    cpHalfInterleave.blockCount = S_NB;   // 64 groups of 16 halves (32B)
    cpHalfInterleave.blockLen = 1;
    cpHalfInterleave.srcStride = 0;
    cpHalfInterleave.dstStride = 1;

    DataCopyParams cpGather128;
    cpGather128.blockCount = 16;          // 16 rows
    cpGather128.blockLen = 4;             // 128 int8 = 4 x 32B
    cpGather128.srcStride = (uint16_t)((IN - 128) / 32);
    cpGather128.dstStride = 0;

    DataCopyParams cpMerge128;
    cpMerge128.blockCount = 128;          // 8 tiles x 16 rows of 16 halves (32B)
    cpMerge128.blockLen = 1;
    cpMerge128.srcStride = 0;
    cpMerge128.dstStride = 1;             // leave 32B slot for trB

    TransDataTo5HDParams transParams8;
    transParams8.dstHighHalf = false;
    transParams8.srcHighHalf = false;
    transParams8.repeatTimes = 8;         // 8 tiles of 16x16 in ONE hardware instruction!
    transParams8.srcRepStride = 1;        // advance 16 halves (1 block) along 128-col row
    transParams8.dstRepStride = 16;       // advance 16x16 halves (16 blocks) per output tile

    LocalTensor<half> srcListA[16], dstListA[16];
    LocalTensor<half> srcListB[16], dstListB[16];
    for (int32_t i = 0; i < 16; i++) {
        srcListA[i] = h128A[i * 128];
        dstListA[i] = trA[i * 16];
        srcListB[i] = h128B[i * 128];
        dstListB[i] = trB[i * 16];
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
                PipeBarrier<PIPE_V>();
                if (si == 0) {
                    Max(rowMax, absb, work, S_HALF);
                } else {
                    Max(absb, absb, work, S_HALF);
                    PipeBarrier<PIPE_V>();
                    Max(rowMax, rowMax, absb, S_HALF);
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

        // Flush 32 oscales (128B) to GM.
        PipeBarrier<PIPE_ALL>();
        DataCopy(gOscale[r0], acc, STRIP_ROWS);
        PipeBarrier<PIPE_ALL>();

        // Phase 2: Batched 128-column transpose -> 4,096 B contiguous FRACTAL_NZ bursts!
        const uint64_t nzStripBase = (uint64_t)(e * n1Count + n1) * m1Count * 512;
        const uint32_t nPairs = IN / 32;
        for (uint32_t pBase = 0; pBase < nPairs; pBase += OUT_BATCH_PAIRS) {
            DataCopy(b128A, qRows[pBase * 32], cpGather128);
            DataCopy(b128B, qRows[16 * IN + pBase * 32], cpGather128);
            PipeBarrier<PIPE_V>();

            Cast(h128A, b128A, RoundMode::CAST_NONE, 2048);
            Cast(h128B, b128B, RoundMode::CAST_NONE, 2048);
            PipeBarrier<PIPE_V>();

            TransDataTo5HD<half>(dstListA, srcListA, transParams8);
            TransDataTo5HD<half>(dstListB, srcListB, transParams8);
            PipeBarrier<PIPE_V>();

            DataCopy(combH[0], trA, cpMerge128);
            DataCopy(combH[16], trB, cpMerge128);
            PipeBarrier<PIPE_V>();

            LocalTensor<int8_t> outBatch = qOut.AllocTensor<int8_t>();
            Cast(outBatch, combH, RoundMode::CAST_NONE, 4096);
            PipeBarrier<PIPE_V>();
            qOut.EnQue(outBatch);
            LocalTensor<int8_t> outReady = qOut.DeQue<int8_t>();
            DataCopy(gOut[nzStripBase + (uint64_t)pBase * 1024], outReady, 4096);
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
    mxfp4_fused_blk_nz_v3<<<blockdim, nullptr, stream>>>(
        (GM_ADDR)blocks, (GM_ADDR)out_nz, (GM_ADDR)oscale,
        (GM_ADDR)lutLo, (GM_ADDR)lutHi, (GM_ADDR)lutE8,
        (GM_ADDR)scOff, (GM_ADDR)codeOff, (GM_ADDR)scaleOff,
        Ec, OUT, IN);
}
