/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file causal_conv1d_update_fused.h
 * \brief Arch35 dual-buffered causal Conv1d + SiLU update over packed QKV rows.
 *
 * Adapted from vllm-ascend-kimi-k31
 * csrc/attention/kda_packed_conv/packed_conv1d.asc (Apache-2.0, commit
 * eefd7029f62e294ade8b269ad5f038504ed882df). The local port replaces the
 * runtime flag word with typed optional pointers, derives the UB layout from
 * the tiling payload and tightens the speculative state write to the rows
 * that fit the state slot.
 */

#pragma once

#include "kernel_operator.h"
#include "flashinfer_ascend/causal_conv1d_update_fused_tiling.h"

using namespace AscendC;

namespace {

constexpr int32_t kConvWidth = 4;
constexpr int32_t kHistory = kConvWidth - 1;
constexpr uint32_t kUbBytes = 224u * 1024u;

template <HardEvent kEvent>
__aicore__ inline void SetFlagBuf(int32_t buf)
{
    if (buf == 0) {
        SetFlag<kEvent>(EVENT_ID0);
    } else {
        SetFlag<kEvent>(EVENT_ID1);
    }
}

template <HardEvent kEvent>
__aicore__ inline void WaitFlagBuf(int32_t buf)
{
    if (buf == 0) {
        WaitFlag<kEvent>(EVENT_ID0);
    } else {
        WaitFlag<kEvent>(EVENT_ID1);
    }
}

#if !defined(__NPU_ARCH__) || (__NPU_ARCH__ != 3510)
#error "causal_conv1d_update_fused requires regbase __NPU_ARCH__ == 3510"
#endif

using namespace AscendC::MicroAPI;

constexpr uint16_t kRegbaseVl = VECTOR_REG_WIDTH / sizeof(float);
constexpr CastTrait CAST_B16_TO_B32 = {
    RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr CastTrait CAST_B32_TO_B16 = {
    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

template <int32_t kFixedLen, bool kUseSilu>
__aicore__ inline void ComputeConv1dRegbase(
    __ubuf__ bfloat16_t *seqAddr,
    __ubuf__ bfloat16_t *wAddr,
    __ubuf__ bfloat16_t *outAddr,
    int32_t curDim,
    int32_t ubStride,
    int32_t runtimeLen)
{
    const int32_t len = (kFixedLen > 0) ? kFixedLen : runtimeLen;
    const uint16_t colLoopTimes = static_cast<uint16_t>((curDim + kRegbaseVl - 1) / kRegbaseVl);

    __VEC_SCOPE__
    {
        RegTensor<bfloat16_t> rawT0, rawT1;
        RegTensor<float> w0, w1, w2, w3;
        RegTensor<float> s0, s1, s2, x0, x1;
        RegTensor<float> acc0, acc1, tmp0, tmp1;
        MaskReg preg;
        uint32_t remCount = static_cast<uint32_t>(curDim);

        for (uint16_t j = 0; j < colLoopTimes; ++j) {
            preg = UpdateMask<float>(remCount);
            const uint32_t colOff = static_cast<uint32_t>(j) * kRegbaseVl;

            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(rawT0, wAddr + 0 * ubStride + colOff);
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(rawT1, wAddr + 1 * ubStride + colOff);
            Cast<float, bfloat16_t, CAST_B16_TO_B32>(w0, rawT0, preg);
            Cast<float, bfloat16_t, CAST_B16_TO_B32>(w1, rawT1, preg);

            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(rawT0, wAddr + 2 * ubStride + colOff);
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(rawT1, wAddr + 3 * ubStride + colOff);
            Cast<float, bfloat16_t, CAST_B16_TO_B32>(w2, rawT0, preg);
            Cast<float, bfloat16_t, CAST_B16_TO_B32>(w3, rawT1, preg);

            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(rawT0, seqAddr + 0 * ubStride + colOff);
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(rawT1, seqAddr + 1 * ubStride + colOff);
            Cast<float, bfloat16_t, CAST_B16_TO_B32>(s0, rawT0, preg);
            Cast<float, bfloat16_t, CAST_B16_TO_B32>(s1, rawT1, preg);
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(rawT0, seqAddr + 2 * ubStride + colOff);
            Cast<float, bfloat16_t, CAST_B16_TO_B32>(s2, rawT0, preg);

            if constexpr (kFixedLen == 8 || kFixedLen == 4) {
#define PACKED_CONV_STEP2(a0, a1, a2, a3, a4, tIdx)                                                                    \
    do {                                                                                                               \
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(rawT0, seqAddr + (3 + (tIdx)) * ubStride + colOff);           \
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(rawT1, seqAddr + (4 + (tIdx)) * ubStride + colOff);           \
        Cast<float, bfloat16_t, CAST_B16_TO_B32>((a3), rawT0, preg);                                                   \
        Cast<float, bfloat16_t, CAST_B16_TO_B32>((a4), rawT1, preg);                                                   \
        Mul(acc0, (a0), w0, preg);                                                                                     \
        Mul(acc1, (a1), w0, preg);                                                                                     \
        MulAddDst(acc0, (a1), w1, preg);                                                                               \
        MulAddDst(acc1, (a2), w1, preg);                                                                               \
        MulAddDst(acc0, (a2), w2, preg);                                                                               \
        MulAddDst(acc1, (a3), w2, preg);                                                                               \
        MulAddDst(acc0, (a3), w3, preg);                                                                               \
        MulAddDst(acc1, (a4), w3, preg);                                                                               \
        if constexpr (kUseSilu) {                                                                                      \
            Neg(tmp0, acc0, preg);                                                                                     \
            Neg(tmp1, acc1, preg);                                                                                     \
            Exp(tmp0, tmp0, preg);                                                                                     \
            Exp(tmp1, tmp1, preg);                                                                                     \
            Adds(tmp0, tmp0, 1.0f, preg);                                                                              \
            Adds(tmp1, tmp1, 1.0f, preg);                                                                              \
            Div(acc0, acc0, tmp0, preg);                                                                               \
            Div(acc1, acc1, tmp1, preg);                                                                               \
        }                                                                                                              \
        Cast<bfloat16_t, float, CAST_B32_TO_B16>(rawT0, acc0, preg);                                                   \
        Cast<bfloat16_t, float, CAST_B32_TO_B16>(rawT1, acc1, preg);                                                   \
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(outAddr + (tIdx) * ubStride + colOff, rawT0, preg);           \
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(outAddr + ((tIdx) + 1) * ubStride + colOff, rawT1, preg);     \
    } while (0)
                PACKED_CONV_STEP2(s0, s1, s2, x0, x1, 0);
                PACKED_CONV_STEP2(s2, x0, x1, s0, s1, 2);
                if constexpr (kFixedLen == 8) {
                    PACKED_CONV_STEP2(x1, s0, s1, s2, x0, 4);
                    PACKED_CONV_STEP2(s1, s2, x0, x1, s0, 6);
                }
#undef PACKED_CONV_STEP2
            } else {
                for (uint16_t t = 0; t < static_cast<uint16_t>(len); ++t) {
                    LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(
                        rawT0, seqAddr + (3 + t) * ubStride + colOff);
                    Cast<float, bfloat16_t, CAST_B16_TO_B32>(x0, rawT0, preg);
                    Mul(acc0, s0, w0, preg);
                    MulAddDst(acc0, s1, w1, preg);
                    MulAddDst(acc0, s2, w2, preg);
                    MulAddDst(acc0, x0, w3, preg);
                    if constexpr (kUseSilu) {
                        Neg(tmp0, acc0, preg);
                        Exp(tmp0, tmp0, preg);
                        Adds(tmp0, tmp0, 1.0f, preg);
                        Div(acc0, acc0, tmp0, preg);
                    }
                    Cast<bfloat16_t, float, CAST_B32_TO_B16>(rawT0, acc0, preg);
                    StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(
                        outAddr + t * ubStride + colOff, rawT0, preg);
                    s0 = s1;
                    s1 = s2;
                    s2 = x0;
                }
            }
        }
    }
}

template <int32_t kHintLen>
__aicore__ inline void ProcessCausalConv1dUpdateFused(
    GM_ADDR packedAddr,
    GM_ADDR stateAddr,
    GM_ADDR weightAddr,
    GM_ADDR qslAddr,
    GM_ADDR indicesAddr,
    GM_ADDR acceptedAddr,
    GM_ADDR yAddr,
    GM_ADDR betaAddr,
    GM_ADDR tilingAddr)
{
    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, kUbBytes);
    LocalTensor<bfloat16_t> ubAll = ubBuf.Get<bfloat16_t>();
    __ubuf__ bfloat16_t *const ubPhysBase = (__ubuf__ bfloat16_t *)ubAll.GetPhyAddr();

    // One 96-byte MTE2 copy replaces 19 serial GM scalar loads of the tiling
    // struct; the query_start_loc cache flush overlaps the copy.
    constexpr int32_t kTilingStageBytes = 96;
    LocalTensor<uint8_t> ubBytes = ubBuf.Get<uint8_t>();
    LocalTensor<uint8_t> tilingStage = ubBytes[kUbBytes - kTilingStageBytes];
    GlobalTensor<uint8_t> tilingGm;
    tilingGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(tilingAddr));
    const DataCopyParams tilingParams{1, static_cast<uint16_t>(kTilingStageBytes >> 5), 0, 0};
    DataCopy(tilingStage, tilingGm, tilingParams);

    SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
    FiCausalConv1dUpdateFusedTilingData t;
    const __ubuf__ uint32_t *tilingSrc =
        reinterpret_cast<const __ubuf__ uint32_t *>(tilingStage.GetPhyAddr());
    uint32_t *tilingDst = reinterpret_cast<uint32_t *>(&t);
#pragma unroll
    for (int32_t i = 0; i < static_cast<int32_t>(sizeof(t) / sizeof(uint32_t)); ++i) {
        tilingDst[i] = tilingSrc[i];
    }
    if (t.version != 1) {
        return;
    }

    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t coreNum = GetBlockNum();
    const int32_t totalSubTiles = static_cast<int32_t>(t.batch * t.sub_tiles_per_seq);
    const int32_t basePerCore = totalSubTiles / static_cast<int32_t>(coreNum);
    const int32_t remCores = totalSubTiles - basePerCore * static_cast<int32_t>(coreNum);
    const int32_t gStart = static_cast<int32_t>(coreIdx) * basePerCore +
                           ((static_cast<int32_t>(coreIdx) < remCores) ? static_cast<int32_t>(coreIdx) : remCores);
    const int32_t gCount = basePerCore + ((static_cast<int32_t>(coreIdx) < remCores) ? 1 : 0);
    if (gCount <= 0) {
        return;
    }
    const int32_t gEnd = gStart + gCount;

    GlobalTensor<bfloat16_t> recvGm, csGm, wGm, yGm, betaGm;
    recvGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(packedAddr));
    csGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(stateAddr));
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weightAddr));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(yAddr));
    betaGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(betaAddr));

    const int32_t subTileDim = static_cast<int32_t>(t.sub_tile_dim);
    const int32_t ubStride = static_cast<int32_t>(t.ub_stride);
    const int32_t dim = static_cast<int32_t>(t.dim);
    const int32_t capacity = static_cast<int32_t>(t.capacity);
    const int32_t packedWidth = static_cast<int32_t>(t.packed_width);
    const int32_t rankWidth = static_cast<int32_t>(t.rank_width);
    const int32_t rankHeads = static_cast<int32_t>(t.rank_heads);
    const int32_t tpSize = static_cast<int32_t>(t.tp_size);
    const int32_t stateSlots = static_cast<int32_t>(t.state_slots);
    const int32_t totalHeads = static_cast<int32_t>(t.beta_out_width);
    const int32_t betaRow = static_cast<int32_t>(t.beta_row_elems);
    const int32_t betaUbBase = static_cast<int32_t>(t.beta_ub_base);
    const int32_t subTilesPerSeq = static_cast<int32_t>(t.sub_tiles_per_seq);
    const int32_t nullBlockId = static_cast<int32_t>(t.null_block_id);
    const bool useSilu = t.use_silu != 0;
    const bool hasNacc = acceptedAddr != nullptr;

    const uint16_t blkLen = static_cast<uint16_t>(subTileDim >> 4);
    const uint16_t ubGapBlk = static_cast<uint16_t>((ubStride - subTileDim) >> 4);
    const uint16_t dimGapBlk = static_cast<uint16_t>((dim - subTileDim) >> 4);
    const uint16_t csGapBlk = dimGapBlk;
    const DataCopyParams wParams{static_cast<uint16_t>(kConvWidth), blkLen, dimGapBlk, ubGapBlk};

    const int32_t betaStartCol = 3 * rankWidth;
    const int32_t qkvPlaneWidth = tpSize * rankWidth;

    int32_t cur = gStart;
    int32_t seq = cur / subTilesPerSeq;
    int32_t subInSeq = cur - seq * subTilesPerSeq;
    while (cur < gEnd) {
        if (cur > gStart) {
            PipeBarrier<PIPE_ALL>();
        }
        const int32_t seqEnd = (seq + 1) * subTilesPerSeq;
        const int32_t chunkEnd = (gEnd < seqEnd) ? gEnd : seqEnd;
        const int32_t numSubTiles = chunkEnd - cur;
        const int32_t chTileStart = subInSeq * subTileDim;

        DataCopy(ubAll[0], wGm[chTileStart], wParams);

        const __gm__ int32_t *qslPtr = reinterpret_cast<const __gm__ int32_t *>(qslAddr);
        const int32_t start = qslPtr[seq];
        const int32_t len = qslPtr[seq + 1] - start;
        if (len <= 0) {
            PipeBarrier<PIPE_MTE2>();
            cur = chunkEnd;
            continue;
        }

        // Beta is independent of the conv; only the core owning sub-tile 0
        // stages and writes it, exactly once per sequence.
        const bool doBeta = (subInSeq == 0);
        if (doBeta) {
            const DataCopyExtParams betaRdParams{
                static_cast<uint16_t>(len), static_cast<uint32_t>(rankHeads * 2),
                static_cast<uint32_t>((packedWidth - rankHeads) * 2), 0, 0};
            const DataCopyPadExtParams<bfloat16_t> betaPadCfg{
                false, 0, 0, static_cast<bfloat16_t>(0)};
            for (int32_t r = 0; r < tpSize; ++r) {
                const int64_t rOff =
                    (static_cast<int64_t>(r) * capacity + start) * packedWidth + betaStartCol;
                DataCopyPad(ubAll[betaUbBase + r * len * betaRow], recvGm[rOff],
                            betaRdParams, betaPadCfg);
            }
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID2);
        }

        int32_t cacheIdx = seq;
        bool skipConv = false;
        if (indicesAddr != nullptr) {
            cacheIdx = reinterpret_cast<const __gm__ int32_t *>(indicesAddr)[seq];
            skipConv = nullBlockId >= 0 && cacheIdx == nullBlockId;
        }

        if (!skipConv) {
            int32_t stateTokenOffset = 0;
            if (hasNacc) {
                const int32_t acc = reinterpret_cast<const __gm__ int32_t *>(acceptedAddr)[seq];
                stateTokenOffset = acc - 1;
                const int32_t maxOff = stateSlots - kHistory;
                if (stateTokenOffset < 0) {
                    stateTokenOffset = 0;
                } else if (stateTokenOffset > maxOff) {
                    stateTokenOffset = maxOff;
                }
            }
            const bool specStateWrite = hasNacc && (2 + len <= stateSlots);
            const int64_t csBlockBase = static_cast<int64_t>(cacheIdx) * stateSlots * dim;
            const int64_t csReadBase = csBlockBase + static_cast<int64_t>(stateTokenOffset) * dim;
            const int64_t yWriteBase = static_cast<int64_t>(start) * dim;

            const int32_t rowsPerSlot = kConvWidth + (kHistory + len) + len;
            const int32_t slotElems = rowsPerSlot * ubStride;
            const int32_t seqOff = kConvWidth * ubStride;
            const int32_t seqXOff = seqOff + kHistory * ubStride;
            const int32_t stWrRows = specStateWrite ? (2 + len) : kHistory;
            const int32_t stSrcOff = seqOff + (specStateWrite ? ubStride : (len * ubStride));
            const int32_t outOff = seqOff + (kHistory + len) * ubStride;

            const DataCopyParams csRdParams{
                static_cast<uint16_t>(kHistory), blkLen, csGapBlk, ubGapBlk};
            const DataCopyParams csWrParams{
                static_cast<uint16_t>(stWrRows), blkLen, ubGapBlk, csGapBlk};
            const DataCopyParams yWrParams{
                static_cast<uint16_t>(len), blkLen, ubGapBlk, dimGapBlk};
            const DataCopyExtParams xPadParams{
                static_cast<uint16_t>(len), static_cast<uint32_t>(subTileDim * 2),
                static_cast<uint32_t>((packedWidth - subTileDim) * 2),
                static_cast<uint32_t>(ubGapBlk), 0};
            const DataCopyPadExtParams<bfloat16_t> padCfg{
                false, 0, 0, static_cast<bfloat16_t>(0)};

            const int32_t p0 = chTileStart / qkvPlaneWidth;
            const int32_t rem0 = chTileStart - p0 * qkvPlaneWidth;
            const int32_t rank0 = rem0 / rankWidth;
            const int32_t inner0 = rem0 - rank0 * rankWidth;
            const int64_t recvOff0 =
                (static_cast<int64_t>(rank0) * capacity + start) * packedWidth +
                static_cast<int64_t>(p0) * rankWidth + inner0;

            DataCopy(ubAll[seqOff], csGm[csReadBase + chTileStart], csRdParams);
            DataCopyPad(ubAll[seqXOff], recvGm[recvOff0], xPadParams, padCfg);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);

            int32_t chStart = chTileStart;

            for (int32_t subIdx = 0; subIdx < numSubTiles; ++subIdx, chStart += subTileDim) {
                const int32_t buf = subIdx & 1;
                const int32_t nextBuf = buf ^ 1;
                const int32_t base = (buf == 0) ? 0 : slotElems;

                if (subIdx + 1 < numSubTiles) {
                    if (subIdx + 1 >= 2) {
                        WaitFlagBuf<HardEvent::V_MTE2>(nextBuf);
                        WaitFlagBuf<HardEvent::MTE3_MTE2>(nextBuf);
                    }
                    const int32_t nextBase = (nextBuf == 0) ? 0 : slotElems;
                    const int32_t chNext = chStart + subTileDim;
                    const int32_t pN = chNext / qkvPlaneWidth;
                    const int32_t remN = chNext - pN * qkvPlaneWidth;
                    const int32_t rankN = remN / rankWidth;
                    const int32_t innerN = remN - rankN * rankWidth;
                    const int64_t recvOffN =
                        (static_cast<int64_t>(rankN) * capacity + start) * packedWidth +
                        static_cast<int64_t>(pN) * rankWidth + innerN;

                    DataCopy(ubAll[nextBase], wGm[chNext], wParams);
                    DataCopy(ubAll[nextBase + seqOff], csGm[csReadBase + chNext], csRdParams);
                    DataCopyPad(ubAll[nextBase + seqXOff], recvGm[recvOffN], xPadParams, padCfg);
                    SetFlagBuf<HardEvent::MTE2_V>(nextBuf);
                    SetFlagBuf<HardEvent::MTE2_MTE3>(nextBuf);
                }

                WaitFlagBuf<HardEvent::MTE2_MTE3>(buf);
                DataCopy(csGm[csBlockBase + chStart], ubAll[base + stSrcOff], csWrParams);
                if (subIdx + 2 < numSubTiles) {
                    SetFlagBuf<HardEvent::MTE3_MTE2>(buf);
                }

                WaitFlagBuf<HardEvent::MTE2_V>(buf);
                if (subIdx >= 2) {
                    WaitFlagBuf<HardEvent::MTE3_V>(buf);
                }
                __ubuf__ bfloat16_t *ubPtr = ubPhysBase + base;
                if (len == kHintLen && useSilu) {
                    ComputeConv1dRegbase<kHintLen, true>(
                        ubPtr + seqOff, ubPtr, ubPtr + outOff, subTileDim, ubStride, kHintLen);
                } else if (useSilu) {
                    ComputeConv1dRegbase<0, true>(
                        ubPtr + seqOff, ubPtr, ubPtr + outOff, subTileDim, ubStride, len);
                } else {
                    ComputeConv1dRegbase<0, false>(
                        ubPtr + seqOff, ubPtr, ubPtr + outOff, subTileDim, ubStride, len);
                }
                if (subIdx + 2 < numSubTiles) {
                    SetFlagBuf<HardEvent::V_MTE2>(buf);
                }
                SetFlagBuf<HardEvent::V_MTE3>(buf);

                WaitFlagBuf<HardEvent::V_MTE3>(buf);
                DataCopy(yGm[yWriteBase + chStart], ubAll[base + outOff], yWrParams);
                if (subIdx + 2 < numSubTiles) {
                    SetFlagBuf<HardEvent::MTE3_V>(buf);
                }
            }
        } else {
            PipeBarrier<PIPE_MTE2>();
        }

        // Each rank's beta panel is written straight to its slot in the packed
        // [len, tp * heads] output; no UB repack is needed.
        if (doBeta) {
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID2);
            const DataCopyExtParams betaWrParams{
                static_cast<uint16_t>(len), static_cast<uint32_t>(rankHeads * 2),
                0, static_cast<uint32_t>((totalHeads - rankHeads) * 2), 0};
            for (int32_t r = 0; r < tpSize; ++r) {
                DataCopyPad(betaGm[static_cast<int64_t>(start) * totalHeads + r * rankHeads],
                            ubAll[betaUbBase + r * len * betaRow], betaWrParams);
            }
        }

        cur = chunkEnd;
        ++seq;
        subInSeq = 0;
    }
}

}  // namespace
