/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * Modified by Minghua Shen, 2026.
 */

/**
 * @brief matmul implementation for single p&v base tile
 * This implementation is designed for the following senario:
 * A full p base tile is loaded to L1 from UB, no workspace transit
 * A full v base tile is loaded to L1 from GM，relavent instructions launched before p base tile crossCore wait
 * A full p*v base tile is loaded to UB from l0C, no workspace transit
 */
#ifndef GEMM_BLOCK_BLOCK_MMAD_FLASH_ATTENTION_PV_HPP_T
#define GEMM_BLOCK_BLOCK_MMAD_FLASH_ATTENTION_PV_HPP_T

#include "fused_task.h"
#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/helper.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "fwd_resource_plan.h"
#include "fused_copy.hpp"

////////////////////////////////////////////////////////////////////
#ifndef KERNEL_COMMON
#define KERNEL_COMMON

constexpr int32_t NUM1 = 1;
constexpr int32_t NUM4 = 4;
constexpr int32_t NUM64 = 64;
constexpr int32_t NUM512 = 512;
constexpr int32_t NUM576 = 576;
constexpr int32_t BASIC_BLOCK_SIZE = 256;
constexpr int32_t Q_BLK = 256;
constexpr int32_t MAX_STACK_LEN = 512;
constexpr uint32_t FLOAT_VECTOR_SIZE = 64;
constexpr uint32_t UNIT_BLOCK_STACK_NUM = 4;

struct PFAKernelParams {
    // Data members
    GM_ADDR q;
    GM_ADDR k;
    GM_ADDR v;
    GM_ADDR mask;
    GM_ADDR blockTables;
    GM_ADDR actualQseqlen;
    GM_ADDR actualKvseqlen;
    GM_ADDR o;
    GM_ADDR lse;
    GM_ADDR workSpace;
    GM_ADDR tiling;

    // Methods
    __aicore__ inline PFAKernelParams() {}

    __aicore__ inline PFAKernelParams(GM_ADDR q_, GM_ADDR k_, GM_ADDR v_, GM_ADDR mask_, GM_ADDR blockTables_,
                                      GM_ADDR actualQseqlen_, GM_ADDR actualKvseqlen_, GM_ADDR o_, GM_ADDR lse_,
                                      GM_ADDR workSpace_, GM_ADDR tiling_)
        : q(q_), k(k_), v(v_), mask(mask_), blockTables(blockTables_), actualQseqlen(actualQseqlen_),
          actualKvseqlen(actualKvseqlen_), o(o_), lse(lse_), workSpace(workSpace_), tiling(tiling_)
    {}
};

enum class Format {
    TND = 0,
    BSND = 1
};

enum class CacheMode {
    normalCache = 0,
    pagedCache = 1,
};

enum class PageShape {
    BnBsND = 0,
    BnNBsD = 1,
    normalShape = 2,
};

enum class MaskCategory {
    NO_MASK = 0,
    MASK_CAUSAL = 1,
    MASK_SWA = 4,
};

enum class CacheLayout : uint8_t {
    nd = 0,
    nz = 1,
};

#endif
////////////////////////////////////////////////////////////////////
namespace Catlass::Gemm::Block {
struct BlockMmadPVTileHelper {
    uint32_t pvL1TileM;
    uint32_t pvL1TileN;
    uint32_t pvL1TileKLeft;
    uint32_t pvL1TileKRight;
    uint32_t pL1BufNum;
    uint32_t vL1BufNum;

    __aicore__ inline BlockMmadPVTileHelper() {}

    __aicore__ inline BlockMmadPVTileHelper(uint32_t m, uint32_t n, uint32_t kl, uint32_t kr, uint32_t pbn,
                                            uint32_t vbn)
        : pvL1TileM(m), pvL1TileN(n), pvL1TileKLeft(kl), pvL1TileKRight(kr), pL1BufNum(pbn), vL1BufNum(vbn)
    {}
};

template <class ArchTag_, bool PAGED_CACHE_FLAG_, bool NZ_LAYOUT_FLAG_, bool PA_BNNBSD_FLAG_, bool ENABLE_DN_,
          class L1TileShape_, class L0TileShape_, class ElementA_, class ElementB_, class ElementC_, class ElementBias_,
          class TileCopy_, class TileMmad_>
struct BlockMmadTla<MmadFlashAttentionPV<ArchTag_, PAGED_CACHE_FLAG_, NZ_LAYOUT_FLAG_, PA_BNNBSD_FLAG_, ENABLE_DN_>,
                    L1TileShape_, L0TileShape_, ElementA_, ElementB_, ElementC_, ElementBias_, TileCopy_, TileMmad_> {
  public:
    using DispatchPolicy = MmadFlashAttentionPV<ArchTag_>;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using TileCopy = TileCopy_;
    using ElementA = ElementA_;
    using ElementB = ElementB_;
    using ElementC = ElementC_;

    using TileMmad = TileMmad_;

    using CopyL1ToL0A = typename TileCopy::CopyL1ToL0A;
    using CopyL1ToL0B = typename TileCopy::CopyL1ToL0B;

    using ElementAccumulator = typename TileCopy::ElementAccumulator;

    using LayoutTagL1A = typename TileCopy::LayoutTagL1A;
    using LayoutTagL1B = typename TileCopy::LayoutTagL1B;
    using LayoutTagL0A = typename TileCopy::LayoutTagL0A;
    using LayoutTagL0B = typename TileCopy::LayoutTagL0B;

    static constexpr uint32_t L0_STAGES = DispatchPolicy::L0_STAGES;
    static constexpr uint32_t L0_TILE_M = tla::get<0>(L0TileShape_{});
    static constexpr uint32_t L0_TILE_N = tla::get<1>(L0TileShape_{});
    static constexpr uint32_t L0_TILE_K = tla::get<2>(L0TileShape_{});
    static constexpr uint32_t L0A_PINGPONG_BUF_SIZE = ArchTag::L0A_SIZE / L0_STAGES;
    static constexpr uint32_t L0B_PINGPONG_BUF_SIZE = ArchTag::L0B_SIZE / L0_STAGES;
    static constexpr uint32_t L0C_PINGPONG_BUF_SIZE = ArchTag::L0C_SIZE / (L0_STAGES * 2);

    static constexpr uint32_t MAX_L1_STAGES = 3; // 编译期常量，为静态L1Tensor数组开辟准备。取一个buffer份数的极大值
    static constexpr uint32_t V0_V1_FLAG_ID_OFFSET = 16; // 核间同步mode4，AIC侧需要两个flagId分别对应两个AIV
    static constexpr uint32_t STRIDE_LIMIT = 65535;
    static constexpr bool FULL_QUANT_FP8 = std::is_same_v<ElementA, float8_e4m3_t>;
    static constexpr uint32_t C0_ELEMS = 32 / sizeof(ElementA);

    template <AscendC::TPosition Position, uint32_t PoolBytes, class Element>
    __aicore__ static inline AscendC::LocalTensor<Element> MakeBufTensor(const uint32_t offset)
    {
        AscendC::TBuffAddr addr{};
        addr.dataLen = PoolBytes - offset;
        addr.bufferAddr = offset;
        addr.bufferHandle = nullptr;
        addr.logicPos = static_cast<uint8_t>(Position);
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
        addr.absAddr = AscendC::GetBaseAddrCpu(static_cast<int8_t>(Position)) + offset;
#endif
        AscendC::LocalTensor<Element> tensor;
        tensor.SetAddr(addr);
        return tensor;
    }

    __aicore__ inline AscendC::LocalTensor<ElementA> GetL1ATensor(uint32_t bufId, uint32_t elemOffset = 0U) const
    {
        return MakeBufTensor<AscendC::TPosition::A1, ArchTag::L1_SIZE, ElementA>(l1Plan_.off[2][bufId] +
                                                                                 elemOffset * sizeof(ElementA));
    }
    __aicore__ inline AscendC::LocalTensor<ElementB> GetL1BTensor(uint32_t bufId) const
    {
        return MakeBufTensor<AscendC::TPosition::A1, ArchTag::L1_SIZE, ElementB>(l1Plan_.off[3][bufId]);
    }
    __aicore__ inline AscendC::LocalTensor<ElementA> GetL0ATensor(uint32_t bufId) const
    {
        return MakeBufTensor<AscendC::TPosition::A2, ArchTag::L0A_SIZE, ElementA>(L0A_PINGPONG_BUF_SIZE * bufId);
    }
    __aicore__ inline AscendC::LocalTensor<ElementB> GetL0BTensor(uint32_t bufId) const
    {
        return MakeBufTensor<AscendC::TPosition::B2, ArchTag::L0B_SIZE, ElementB>(L0B_PINGPONG_BUF_SIZE * bufId);
    }
    __aicore__ inline AscendC::LocalTensor<ElementAccumulator> GetL0CTensor(uint32_t bufId) const
    {
        return MakeBufTensor<AscendC::TPosition::CO1, ArchTag::L0C_SIZE, ElementAccumulator>(L0C_PINGPONG_BUF_SIZE *
                                                                                             (bufId + 2U));
    }

    template <class Resource>
    __aicore__ inline BlockMmadTla(Resource& resource, BlockMmadPVTileHelper& pvL1TileHelper,
                                   const fa950_plan::L1Plan& l1Plan)
    {
        (void)resource;
        l1ATileM = pvL1TileHelper.pvL1TileM;
        l1BTileN = pvL1TileHelper.pvL1TileN;
        l1ATileK = pvL1TileHelper.pvL1TileKLeft;
        l1BTileK = pvL1TileHelper.pvL1TileKRight;
        l1ABufNum = pvL1TileHelper.pL1BufNum;
        l1BBufNum = pvL1TileHelper.vL1BufNum;
        l1Plan_ = l1Plan;
    }

    /// Destructor
    __aicore__ inline ~BlockMmadTla() {}

    template <uint32_t MODE, pipe_t PIPE>
    __aicore__ inline void SetCrossCoreSync(Arch::CrossCoreFlag& crossCoreFlag)
    {
        // in mode 4, AIC set for 2 AIVs seperately
        if constexpr (MODE == 4U) {
            uint16_t flagIdV0 = crossCoreFlag.id;
            uint16_t flagIdV1 = flagIdV0 + V0_V1_FLAG_ID_OFFSET;
            Arch::CrossCoreFlag crossCoreFlagV1(flagIdV1);
            Arch::CrossCoreSetFlag<MODE, PIPE>(crossCoreFlag);
            Arch::CrossCoreSetFlag<MODE, PIPE>(crossCoreFlagV1);
        }
    }

    template <uint32_t MODE, pipe_t PIPE>
    __aicore__ inline void WaitCrossCoreSync(Arch::CrossCoreFlag& crossCoreFlag)
    {
        // in mode 4, AIC wait for 2 AIVs seperately
        if constexpr (MODE == 4U) {
            uint16_t flagIdV0 = crossCoreFlag.id;
            uint16_t flagIdV1 = flagIdV0 + V0_V1_FLAG_ID_OFFSET;
            Arch::CrossCoreFlag crossCoreFlagV1(flagIdV1);
            Arch::CrossCoreWaitFlag<MODE, PIPE>(crossCoreFlag);
            Arch::CrossCoreWaitFlag<MODE, PIPE>(crossCoreFlagV1);
        }
    }

    __aicore__ inline uint32_t GetCurLoopCounter(uint32_t outterLoopItr, uint32_t curLoopNum, uint32_t curLoopItr)
    {
        return outterLoopItr * curLoopNum + curLoopItr;
    }

    uint64_t pageStride = 0;

    __aicore__ inline void SetPageStride(uint64_t stride)
    {
        pageStride = stride;
    }

    template <class TensorB, class L1BTile>
    __aicore__ inline void CopyGmToL1BwithNZ(TensorB& gBTile, L1BTile& l1BTile, uint32_t blockIdx, uint32_t blockOffset,
                                             uint32_t len, uint32_t embed, uint32_t blockSize, uint32_t kvHeads,
                                             uint32_t curBaseTileSize)
    {
        const uint32_t blockCount = embed / 16;
        const uint32_t blockLen = len;

        AscendC::DataCopyParams repeatParams;
        repeatParams.blockCount = blockCount;
        repeatParams.blockLen = blockLen;
        repeatParams.srcStride = blockSize - blockLen;
        repeatParams.dstStride = RoundUp(curBaseTileSize, 16) - blockLen;

        auto dstOffset = l1BTile.layout()(l1BTile.coord());
        auto srcOffset = (blockIdx * blockSize) * kvHeads * embed + blockOffset * 16;
        AscendC::DataCopy(l1BTile.data()[dstOffset], gBTile.data()[srcOffset], repeatParams);
    }

    // Segmented == false compiles to the plain single-tile PV pipeline.
    // FusedDn == true merges several KV heads of one DN unit into a single PV
    // tile: each segment loads its own V into a rotating L1 slot and
    // accumulates [segmentRows, embedV] into its own L0C row range; the whole
    // [rowNum, embedV] tile is FixPiped once (the DN dualDstCtl path needs
    // n % 32 == 0, so per-segment FixPipe is not usable here).
    template <bool Segmented = false, bool FusedDn = false, class TensorB, class TensorC>
    __aicore__ inline void
    operator()(TensorB& gBTensorArg, TensorC& ubCTensor, AscendC::GlobalTensor<int32_t> gBlockTable,
               GemmCoord actualOriShape, uint32_t blockSize, uint32_t kvSTileIdx, uint32_t pipelineTileSeq,
               uint32_t kvSeqlenTriDown, uint32_t kvHeads, uint32_t kvNumTokens, uint32_t kvSBaseTile,
               uint32_t isShrink, uint32_t globalWindowSize, uint32_t localWindowSize,
               Arch::CrossCoreFlag softmaxReadyFlag, Arch::CrossCoreFlag pvReadyFlag, uint64_t prefixSumL0AStages,
               uint64_t prefixSumL0BStages, bool d512PieceDelivery = false, uint32_t pL1Offset = 0U,
               uint32_t rowOffset = 0U, uint32_t totalRows = 0U, bool firstSegment = true, bool lastSegment = true,
               uint32_t segIdx = 0U, uint32_t segTotal = 1U, uint32_t segmentRows = 0U, int64_t kHeadStride = 0,
               uint64_t l0AStageStride = 0U, uint64_t l0BStageStride = 0U)
    {
        using CopyL0CToDst = typename TileCopy_::template CopyL0CToDst<TensorC>;
        CopyL0CToDst copyL0CToDst;

        using CopyGmToL1B = typename TileCopy_::template CopyGmToL1B<TensorB>;
        CopyGmToL1B copyGmToL1B;
        uint32_t rowNum = actualOriShape[0];
        uint32_t embed = actualOriShape[1];
        uint32_t embedPhysical = RoundUp(embed, C0_ELEMS);
        uint32_t curBaseTileSize = actualOriShape[2];
        uint32_t kvTileStart = kvSTileIdx * kvSBaseTile;
        const uint32_t segTotalAct = FusedDn ? segTotal : 1U;
        const uint32_t rowsPerSeg = FusedDn ? segmentRows : rowNum;
        auto gBTensor = gBTensorArg;
        // Rotate V buffers across segments without changing the single-tile path.
        uint32_t l1BBufId = Segmented ? (pipelineTileSeq * segTotal + segIdx) % l1BBufNum : pipelineTileSeq % l1BBufNum;
        uint32_t l1BEventId = l1BBufId + 3;
        uint32_t l1ABufId = pipelineTileSeq % l1ABufNum;

        auto l1BLayoutTla = tla::MakeLayout<ElementB, LayoutTagL1B>(curBaseTileSize, embedPhysical);
        auto l1BTensorTla = tla::MakeTensor(GetL1BTensor(l1BBufId), l1BLayoutTla, Arch::PositionL1{});
        uint32_t pKvStride = curBaseTileSize;
        if constexpr (FULL_QUANT_FP8) {
            // FP8 P is stored in complete 64-KV stripes; each C0 contains 32 elements.
            pKvStride = RoundUp(curBaseTileSize, 2 * C0_ELEMS);
        }
        auto l1ALayoutTla = tla::MakeLayout<ElementA, LayoutTagL1A>(rowNum, pKvStride);
        auto l1ATensorTla = tla::MakeTensor(GetL1ATensor(l1ABufId, pL1Offset), l1ALayoutTla, Arch::PositionL1{});
        // Load one V tile into the current l1BTensorTla slot. Kept as a local
        // helper so the fused DN path can rebind gBTensor/l1BTensorTla per
        // segment without duplicating the paged/NZ load variants.
        auto issueLoadVTile = [&]() __aicore__ {
            auto l1BTensorTlaTile = GetTile(l1BTensorTla, tla::MakeCoord(0, 0), tla::MakeShape(curBaseTileSize, embed));
            if constexpr (FULL_QUANT_FP8 && PAGED_CACHE_FLAG_) {
                // A 256-KV tile can span two independently mapped 128-token pages.
                uint32_t l1RowOffset = 0;
                while (l1RowOffset < curBaseTileSize) {
                    uint32_t kvRowOffset = kvTileStart + l1RowOffset;
                    uint32_t logicalPageIndex = kvRowOffset / blockSize;
                    uint32_t pageOffset = kvRowOffset % blockSize;
                    uint32_t copyRows = min(curBaseTileSize - l1RowOffset, blockSize - pageOffset);
                    auto physicalPageIndex = gBlockTable.GetValue(logicalPageIndex);
                    auto gBTensorTlaTile =
                        GetTile(gBTensor, tla::MakeCoord(physicalPageIndex * blockSize + pageOffset, 0),
                                tla::MakeShape(copyRows, embed));
                    auto l1BTensorTlaPart =
                        GetTile(l1BTensorTla, tla::MakeCoord(l1RowOffset, 0), tla::MakeShape(copyRows, embed));
                    copyGmToL1B(l1BTensorTlaPart, gBTensorTlaTile);
                    l1RowOffset += copyRows;
                }
            } else if constexpr (PAGED_CACHE_FLAG_) {
                if constexpr (!PA_BNNBSD_FLAG_) {
                    uint32_t blockTableIdx = kvTileStart / blockSize;
                    uint32_t blockOffset = kvTileStart % blockSize;
                    auto blockIdx = gBlockTable.GetValue(blockTableIdx);
                    auto gPageTensor = tla::MakeTensor(gBTensor.data()[static_cast<uint64_t>(blockIdx) * pageStride],
                                                       gBTensor.layout(), Arch::PositionGM{});
                    auto gBTensorTlaTile =
                        GetTile(gPageTensor, tla::MakeCoord(blockOffset, 0), tla::MakeShape(curBaseTileSize, embed));
                    copyGmToL1B(l1BTensorTlaTile, gBTensorTlaTile);
                } else {
                    if (isShrink == 1) {
                        uint32_t globalRemain = 0;
                        if (kvSTileIdx == 0) {
                            globalRemain = globalWindowSize;
                            uint32_t blockTableIdx = kvTileStart / blockSize;
                            uint32_t blockOffset = kvTileStart % blockSize;
                            auto blockIdx = gBlockTable.GetValue(blockTableIdx);
                            auto gBTensorTlaTile =
                                GetTile(gBTensor, tla::MakeCoord((blockIdx * blockSize) * kvHeads + blockOffset, 0),
                                        tla::MakeShape(globalRemain, embed));
                            auto l1BTensorTlaTile0 =
                                GetTile(l1BTensorTlaTile, tla::MakeCoord(0, 0), tla::MakeShape(globalRemain, embed));
                            if constexpr (NZ_LAYOUT_FLAG_) {
                                CopyGmToL1BwithNZ(gBTensorTlaTile, l1BTensorTlaTile0, blockIdx, blockOffset,
                                                  globalRemain, embed, blockSize, kvHeads, curBaseTileSize);
                            } else {
                                copyGmToL1B(l1BTensorTlaTile0, gBTensorTlaTile);
                            }
                        }
                        uint32_t curKvSeqlenStart = kvSeqlenTriDown - rowNum + 1 - localWindowSize + kvTileStart -
                                                    globalWindowSize * !(kvSTileIdx == 0);
                        uint32_t blockTableIdx = curKvSeqlenStart / blockSize;
                        uint32_t blockOffset = curKvSeqlenStart % blockSize;
                        uint32_t preRemain = (blockSize - blockOffset);
                        preRemain = min(128 - globalRemain, preRemain);
                        preRemain = min(curBaseTileSize, preRemain);
                        if (preRemain > 0) {
                            auto blockIdx = gBlockTable.GetValue(blockTableIdx);
                            auto gBTensorTlaTile =
                                GetTile(gBTensor, tla::MakeCoord((blockIdx * blockSize) * kvHeads + blockOffset, 0),
                                        tla::MakeShape(preRemain, embed));
                            auto l1BTensorTlaTile1 = GetTile(l1BTensorTlaTile, tla::MakeCoord(globalRemain, 0),
                                                             tla::MakeShape(preRemain, embed));
                            if constexpr (NZ_LAYOUT_FLAG_) {
                                CopyGmToL1BwithNZ(gBTensorTlaTile, l1BTensorTlaTile1, blockIdx, blockOffset, preRemain,
                                                  embed, blockSize, kvHeads, curBaseTileSize);
                            } else {
                                copyGmToL1B(l1BTensorTlaTile1, gBTensorTlaTile);
                            }
                        }
                        if (preRemain + globalRemain < 128 && preRemain + globalRemain < curBaseTileSize) {
                            uint32_t lastRemain = curBaseTileSize - preRemain - globalRemain;
                            blockTableIdx += 1;
                            blockOffset = 0;
                            auto blockIdx = gBlockTable.GetValue(blockTableIdx);
                            auto gBTensorTlaTile =
                                GetTile(gBTensor, tla::MakeCoord((blockIdx * blockSize) * kvHeads + blockOffset, 0),
                                        tla::MakeShape(lastRemain, embed));
                            auto l1BTensorTlaTile2 =
                                GetTile(l1BTensorTlaTile, tla::MakeCoord(preRemain + globalRemain, 0),
                                        tla::MakeShape(preRemain, embed));
                            const uint32_t blockCount = embed / 16; // headdim / 16
                            const uint32_t blockLen = lastRemain;
                            if constexpr (NZ_LAYOUT_FLAG_) {
                                CopyGmToL1BwithNZ(gBTensorTlaTile, l1BTensorTlaTile2, blockIdx, blockOffset, lastRemain,
                                                  embed, blockSize, kvHeads, curBaseTileSize);
                            } else {
                                copyGmToL1B(l1BTensorTlaTile2, gBTensorTlaTile);
                            }
                        }
                    } else {
                        uint32_t blockTableIdx = kvTileStart / blockSize;
                        uint32_t blockOffset = kvTileStart % blockSize;
                        auto blockIdx = gBlockTable.GetValue(blockTableIdx);
                        auto gBTensorTlaTile =
                            GetTile(gBTensor, tla::MakeCoord((blockIdx * blockSize) * kvHeads + blockOffset, 0),
                                    tla::MakeShape(curBaseTileSize, embed));
                        if constexpr (NZ_LAYOUT_FLAG_) {
                            CopyGmToL1BwithNZ(gBTensorTlaTile, l1BTensorTlaTile, blockIdx, blockOffset, curBaseTileSize,
                                              embed, blockSize, kvHeads, curBaseTileSize);
                        } else {
                            copyGmToL1B(l1BTensorTlaTile, gBTensorTlaTile);
                        }
                    }
                }
            } else {
                if constexpr (NZ_LAYOUT_FLAG_) {
                    auto gBTensorTlaTile =
                        GetTile(gBTensor, tla::MakeCoord(kvTileStart, 0), tla::MakeShape(curBaseTileSize, embed));

                    const uint32_t blockCount = embed / 16; // headdim / 16
                    const uint32_t blockLen = curBaseTileSize;
                    const uint32_t srcStride = kvNumTokens - blockLen;

                    AscendC::DataCopyParams repeatParams;

                    if (srcStride < STRIDE_LIMIT) {
                        repeatParams.blockCount = blockCount;
                        repeatParams.blockLen = blockLen;
                        repeatParams.srcStride = srcStride; // num tokens - blockLen
                        repeatParams.dstStride = RoundUp(blockLen, 16) - curBaseTileSize;
                        auto dstOffset = 0;
                        auto srcOffset = kvTileStart * 16;

                        AscendC::DataCopy(l1BTensorTlaTile.data()[dstOffset], gBTensorTlaTile.data()[srcOffset],
                                          repeatParams);
                    } else {
                        repeatParams.blockCount = 1;
                        repeatParams.blockLen = blockLen;
                        repeatParams.srcStride = 0;
                        repeatParams.dstStride = 0;
                        for (uint32_t i = 0; i < blockCount; ++i) {
                            auto dstOffset = i * RoundUp(blockLen, 16) * 16;
                            auto srcOffset = kvTileStart * 16 + kvNumTokens * i * 16;
                            AscendC::DataCopy(l1BTensorTlaTile.data()[dstOffset], gBTensorTlaTile.data()[srcOffset],
                                              repeatParams);
                        }
                    }
                } else {
                    auto gBTensorTlaTile =
                        GetTile(gBTensor, tla::MakeCoord(kvTileStart, 0), tla::MakeShape(curBaseTileSize, embed));
                    copyGmToL1B(l1BTensorTlaTile, gBTensorTlaTile);
                }
            }
        };

        if constexpr (!FusedDn) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventId);
            issueLoadVTile();
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventId);
        }
        // fwd crossCoreSync from online sm to pv
        if constexpr (!FusedDn) {
            if (Segmented) {
                if (firstSegment) {
                    WaitCrossCoreSync<4, PIPE_MTE1>(softmaxReadyFlag);
                }
            } else {
                WaitCrossCoreSync<4, PIPE_MTE1>(softmaxReadyFlag);
            }
        }
        // P full base tile already on L1
        constexpr bool singleTile = std::is_same_v<ElementA, half> || std::is_same_v<ElementA, bfloat16_t>;
        static_assert(!singleTile || (L0_TILE_M >= fa950_task::MAX_Q_ROWS && L0_TILE_K >= fa950_task::KV_TILE));
        const uint32_t mL0LoopNum = singleTile ? 1U : CeilDiv(rowsPerSeg, L0_TILE_M);
        uint32_t nL0LoopNum = CeilDiv(embed, L0_TILE_N);
        const uint32_t l0TileNStep = RoundUp(CeilDiv(embed, nL0LoopNum), C0_ELEMS);
        const uint32_t kL0LoopNum = singleTile ? 1U : CeilDiv(curBaseTileSize, L0_TILE_K);
        // while splitting the base tile OTmp to 2 AIVs,
        // the order of the elements in each column is expected to be preserved,
        // which means a column in l0C cannot be chunked and processed by dualMode FixPipe seperately.
        // therefore, FixPipe won't launch until each portion(chunked only by columns, based on nbuffer strategy)
        // of the base tile is ready on l0C
        for (uint32_t nL0Itr = 0; nL0Itr < nL0LoopNum; nL0Itr++) {
            uint32_t l0TileNAct = (nL0Itr == nL0LoopNum - 1) ? (embed - nL0Itr * l0TileNStep) : l0TileNStep;
            uint32_t l0TileNPhysical = RoundUp(l0TileNAct, C0_ELEMS);
            uint32_t nLoopCounter = GetCurLoopCounter(nL0Itr, nL0LoopNum, nL0Itr);
            // l0C nbuffer chunked only in n loop
            uint32_t l0CLoopCounter = pipelineTileSeq;
            uint32_t l0CBufId = (l0CLoopCounter + nL0Itr) % L0_STAGES;
            uint32_t l0CEventId = l0CBufId + 2;
            auto l0CLayoutTla = tla::MakeLayoutL0C(rowNum, l0TileNPhysical);
            auto l0CTensorTla = tla::MakeTensor(GetL0CTensor(l0CBufId), l0CLayoutTla, Arch::PositionL0C{});
            // FusedDn loops over the KV-head segments inside each nL0 chunk so
            // the whole [rowNum, embedV] L0C tile can be FixPiped once.
            for (uint32_t seg = 0; seg < segTotalAct; ++seg) {
                const uint32_t segBase = seg * rowsPerSeg;
                if constexpr (FusedDn) {
                    l1BBufId = (pipelineTileSeq * segTotalAct + seg) % l1BBufNum;
                    l1BEventId = l1BBufId + 3;
                    gBTensor = tla::MakeTensor(gBTensorArg.data()[static_cast<uint64_t>(seg) * kHeadStride],
                                               gBTensorArg.layout(), Arch::PositionGM{});
                    l1BTensorTla = tla::MakeTensor(GetL1BTensor(l1BBufId), l1BLayoutTla, Arch::PositionL1{});
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventId);
                    issueLoadVTile();
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventId);
                    if (seg == 0U && nL0Itr == 0U) {
                        WaitCrossCoreSync<4, PIPE_MTE1>(softmaxReadyFlag);
                    }
                }
                for (uint32_t mL0Itr = 0; mL0Itr < mL0LoopNum; mL0Itr++) {
                    uint32_t l0TileMAct = (mL0Itr == mL0LoopNum - 1) ? (rowsPerSeg - mL0Itr * L0_TILE_M) : L0_TILE_M;
                    // different m chunks will be concated in the same piece of l0C buffer
                    auto l0CTensorTlaTile = GetTile(l0CTensorTla, tla::MakeCoord(segBase + mL0Itr * L0_TILE_M, 0),
                                                    tla::MakeShape(l0TileMAct, l0TileNAct));
                    for (uint32_t kL0Itr = 0; kL0Itr < kL0LoopNum; kL0Itr++) {
                        uint32_t kvL0Offset = kL0Itr * L0_TILE_K;
                        uint32_t l0ALoopCounter = prefixSumL0AStages + static_cast<uint64_t>(seg) * l0AStageStride +
                                                  GetCurLoopCounter(mL0Itr, kL0LoopNum, kL0Itr);
                        uint32_t l0BLoopCounter = prefixSumL0BStages + static_cast<uint64_t>(seg) * l0BStageStride +
                                                  GetCurLoopCounter(nLoopCounter, kL0LoopNum, kL0Itr);
                        uint32_t l0TileKAct = (kL0Itr == kL0LoopNum - 1) ? (curBaseTileSize - kvL0Offset) : L0_TILE_K;
                        uint32_t l0TileKPhysical = l0TileKAct;
                        if constexpr (FULL_QUANT_FP8) {
                            l0TileKPhysical = RoundUp(l0TileKAct, C0_ELEMS);
                        }
                        uint32_t l0ABufId = l0ALoopCounter % L0_STAGES;
                        uint32_t l0BBufId = l0BLoopCounter % L0_STAGES;
                        uint32_t l0AEventId = l0ABufId;
                        uint32_t l0BEventId = l0BBufId + 2;
                        // when L0B buffers wouldn't be reused across the k loop
                        // redundant L0B load caused by m loop can be avoided
                        // P (L1->L0A) does not depend on the in-flight V DMA and is the critical path
                        // of the MMAD, so fill L0A first, then consume the V / L0B readiness flags.
                        auto l1ATensorTlaTile =
                            GetTile(l1ATensorTla, tla::MakeCoord(segBase + mL0Itr * L0_TILE_M, kvL0Offset),
                                    tla::MakeShape(l0TileMAct, l0TileKPhysical));
                        auto l0ALayoutTla = tla::MakeLayout<ElementA, LayoutTagL0A>(l0TileMAct, l0TileKPhysical);
                        auto l0ACur = GetL0ATensor(l0ABufId);
                        auto l0ATensorTla = tla::MakeTensor(l0ACur, l0ALayoutTla, Arch::PositionL0A{});

                        if (!singleTile || nL0Itr == 0 || FusedDn) {
                            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventId);
                            if constexpr (!ENABLE_DN_ || FULL_QUANT_FP8) {
                                copyL1ToL0A(l0ATensorTla, l1ATensorTlaTile);
                            } else {
                                AscendC::LoadData2DParamsV2 loadData2DParamsA;
                                loadData2DParamsA.mStartPosition = 0;
                                loadData2DParamsA.kStartPosition = 0;
                                loadData2DParamsA.ifTranspose = 1;
                                loadData2DParamsA.mStep = RoundUp(l0TileKAct, 16) / 16;
                                loadData2DParamsA.kStep = RoundUp(l0TileMAct, 16) / 16;
                                loadData2DParamsA.srcStride = RoundUp(l0TileKAct, 16) / 16;
                                loadData2DParamsA.dstStride = RoundUp(l0TileMAct, 16) / 16;
                                AscendC::LoadData(l0ACur, l1ATensorTla.data(), loadData2DParamsA);
                            }
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0AEventId);
                        }
                        // reverse crossCoreSync for P
                        if ((mL0Itr == mL0LoopNum - 1) && (nL0Itr == nL0LoopNum - 1) && (kL0Itr == kL0LoopNum - 1)) {
                            if ((!FusedDn || seg + 1U == segTotalAct) && (!Segmented || lastSegment)) {
                                SetCrossCoreSync<4, PIPE_MTE1>(softmaxReadyFlag);
                            }
                        }

                        auto l1BTensorTlaTile = GetTile(l1BTensorTla, tla::MakeCoord(kvL0Offset, nL0Itr * l0TileNStep),
                                                        tla::MakeShape(l0TileKPhysical, l0TileNAct));
                        auto l0BLayoutTla = tla::MakeLayout<ElementB, LayoutTagL0B>(l0TileKPhysical, l0TileNAct);
                        auto l0BTensorTla = tla::MakeTensor(GetL0BTensor(l0BBufId), l0BLayoutTla, Arch::PositionL0B{});

                        // V only has to be resident before the first L0B read of this tile.
                        if ((mL0Itr == 0) && (kL0Itr == 0) && (FusedDn || nL0Itr == 0)) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventId);
                        }
                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventId);
                        copyL1ToL0B(l0BTensorTla, l1BTensorTlaTile);
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0BEventId);

                        if ((mL0Itr == mL0LoopNum - 1) && (kL0Itr == kL0LoopNum - 1) &&
                            (FusedDn || nL0Itr == nL0LoopNum - 1)) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventId);
                        }
                        if (singleTile && nL0Itr > 0 && !FusedDn) {
                            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventId);
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0AEventId);
                        }
                        bool initMmad = (kL0Itr == 0);
                        uint32_t l0TileMAligned = RoundUp(l0TileMAct, 16);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0AEventId);

                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0BEventId);

                        if (seg == 0 && mL0Itr == 0 && kL0Itr == 0) {
                            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CEventId);
                        }
                        tileMmad(l0CTensorTlaTile, l0ATensorTla, l0BTensorTla, l0TileMAligned, l0TileNAct, l0TileKAct,
                                 initMmad);
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventId);
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventId);
                    }
                }
            } // end of segment loop
            // fixpipe
            // D512 reuses one LO slot per 128-column piece; segmented PV
            // waits only before the first segment's first FixPipe.
            if (d512PieceDelivery || ((!Segmented || firstSegment) && nL0Itr == 0)) {
                WaitCrossCoreSync<4, PIPE_FIX>(pvReadyFlag);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(l0CEventId);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(l0CEventId);
            // 需要kernel传输ubCTensor的时候确保其shape的m，n是满足32B（8个32位元素）对齐的
            // rounded up by 8 and splited in half to each AIV
            // valid rows in AIV0: [0, mFixPAligned8 / 2 - 1]
            // valid rows in AIV1: [mFixPAligned8 / 2, rowNum - 1]
            if constexpr (Segmented && !FusedDn) {
                CopyFusedSegmentToUB(ubCTensor, l0CTensorTla, rowOffset, rowNum, totalRows, nL0Itr * l0TileNStep,
                                     l0TileNPhysical);
            } else if constexpr (!ENABLE_DN_) {
                uint32_t mFixPAligned8 = RoundUp(rowNum, 8);
                // D512 LO column offset is always 0; legacy buffers append
                // pieces side by side in one embedV-wide LO.
                auto ubCTensorTlaTile =
                    GetTile(ubCTensor, tla::MakeCoord(0, d512PieceDelivery ? 0U : nL0Itr * l0TileNStep),
                            tla::MakeShape(mFixPAligned8, l0TileNPhysical));
                copyL0CToDst(ubCTensorTlaTile, l0CTensorTla);
            } else {
                uint32_t mFixPAligned32 = RoundUp(rowNum, 32);
                auto ubCTensorTlaTile = GetTile(ubCTensor, tla::MakeCoord(0, nL0Itr * l0TileNStep),
                                                tla::MakeShape(mFixPAligned32, l0TileNPhysical));
                auto l0CTensorTlaTile =
                    GetTile(l0CTensorTla, tla::MakeCoord(0, 0), tla::MakeShape(mFixPAligned32, l0TileNPhysical));
                copyL0CToDst(ubCTensorTlaTile, l0CTensorTlaTile);
            }
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CEventId);
            if (d512PieceDelivery) {
                // One ready per delivered piece; the whole-block ready must
                // not be re-emitted after the loop.
                SetCrossCoreSync<4, PIPE_FIX>(pvReadyFlag);
            }
        }
        // crossCoreSync after all fixPipe move
        if (!d512PieceDelivery && (!Segmented || lastSegment)) {
            SetCrossCoreSync<4, PIPE_FIX>(pvReadyFlag);
        }
    }

  protected:
    /// Data members
    TileMmad tileMmad;
    CopyL1ToL0A copyL1ToL0A;
    CopyL1ToL0B copyL1ToL0B;

    uint32_t l1ATileM;
    uint32_t l1BTileN;
    uint32_t l1ATileK;
    uint32_t l1BTileK;
    uint32_t l1ABufNum;
    uint32_t l1BBufNum;
    fa950_plan::L1Plan l1Plan_{};
};
////////////////////////////////////////////////////////////////////

} // namespace Catlass::Gemm::Block
#endif // GEMM_BLOCK_BLOCK_MMAD_FLASH_ATTENTION_PV_HPP_T
