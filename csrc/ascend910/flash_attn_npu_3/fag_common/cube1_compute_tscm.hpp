/*!
 * Cube1 TSCM MM1 for D=128 (dyv and qk).
 * L1 A/B reuse, L0A/B/C ping-pong, Fixpipe ND with stride s2CvExtendAlign.
 * Only Aligned128 enters. D=64 and D>128 stay on Catlass.
 * Included inside FlashAttentionScoreGrad.
 */
#ifndef FAG_COMMON_CUBE1_COMPUTE_TSCM_HPP
#define FAG_COMMON_CUBE1_COMPUTE_TSCM_HPP

__aicore__ inline void Cube1CopyGmToL1(const AscendC::LocalTensor<ElementA>& l1Tensor,
                                       const AscendC::GlobalTensor<ElementA>& gmSrcTensor, uint32_t srcN, uint32_t srcD,
                                       uint32_t srcDstride)
{
    AscendC::Nd2NzParams nd2nzPara;
    nd2nzPara.ndNum = 1;
    nd2nzPara.nValue = srcN;
    nd2nzPara.dValue = srcD;
    nd2nzPara.srcDValue = srcDstride;
    nd2nzPara.dstNzC0Stride = CeilDiv(srcN, static_cast<uint32_t>(C0_SIZE)) * C0_SIZE;
    nd2nzPara.dstNzNStride = 1;
    nd2nzPara.srcNdMatrixStride = 0;
    nd2nzPara.dstNzMatrixStride = 0;
    AscendC::DataCopy(l1Tensor, gmSrcTensor, nd2nzPara);
}

// Scoped Cube1Compute: left[M,K] * right[N,K]^T → out[M,N] float ND.
// ping-pong flags are shared across qk then dyv within one ComputeMM1.
__aicore__ inline void
Cube1ComputeTscm(const AscendC::GlobalTensor<ElementA>& left, const AscendC::GlobalTensor<ElementA>& right,
                 const AscendC::GlobalTensor<float>& out, const int32_t headDim, DBParams& dbParam,
                 const FagTensorStrides& leftStrides, const FagTensorStrides& rightStrides,
                 AscendC::LocalTensor<ElementA>& aL1Tensor, AscendC::LocalTensor<ElementA>& bL1Tensor,
                 AscendC::LocalTensor<ElementA>& l0_a_ping_tensor, AscendC::LocalTensor<ElementA>& l0_a_pong_tensor,
                 AscendC::LocalTensor<ElementA>& l0_b_ping_tensor, AscendC::LocalTensor<ElementA>& l0_b_pong_tensor,
                 AscendC::LocalTensor<float>& l0_c_ping_tensor, AscendC::LocalTensor<float>& l0_c_pong_tensor,
                 AscendC::LoadData2dParams& commonLoadData2dParamsNoTranspose, AscendC::MmadParams& commonMadParams,
                 AscendC::FixpipeParamsV220& commonFixpipeParamsV220, uint32_t& ping_pong_flag_l0_a_,
                 uint32_t& ping_pong_flag_l0_b_, uint32_t& ping_pong_flag_l0_c_, const event_t eventIdMte1AToM,
                 const event_t eventIdMte1BToM, bool residentKey = false)
{
    constexpr uint32_t SIZE_256 = 256;
    const int64_t aTensorOffset = InputOffset(leftStrides, dbParam, true);
    const int64_t bTensorOffset = InputOffset(rightStrides, dbParam, false);
    const int64_t s1Stride = leftStrides.sequence;
    const int64_t s2Stride = rightStrides.sequence;

    uint32_t mSplitSize = MMAD_BASE_SIZE;
    uint32_t mLoops = PAIRED_KV ? 2 : (dbParam.s1CvExtend + mSplitSize - 1) / mSplitSize;
    uint32_t mTail = dbParam.s1CvExtend - (mLoops - 1) * mSplitSize;
    uint32_t subMSizeAct = mSplitSize;

    uint32_t nSplitSize = MMAD_BASE_SIZE;
    uint32_t nLoops = PAIRED_KV ? 4 : (dbParam.s2CvExtend + nSplitSize - 1) / nSplitSize;
    uint32_t nTail = dbParam.s2CvExtend - (nLoops - 1) * nSplitSize;
    uint32_t subNSizeAct = nSplitSize;

    const uint32_t headDimAlign = (static_cast<uint32_t>(headDim) + static_cast<uint32_t>(C0_SIZE) - 1) /
                                  static_cast<uint32_t>(C0_SIZE) * static_cast<uint32_t>(C0_SIZE);
    const uint32_t outRowStride = static_cast<uint32_t>(dbParam.s2CvExtendAlign);
    // Vec epilogue expects ND (row stride s2CvExtendAlign).
    const bool mmOutNz = false;

    for (uint32_t m = 0; m < mLoops; m++) {
        subMSizeAct = PAIRED_KV ? 128 : m == (mLoops - 1) ? mTail : mSplitSize;
        const uint32_t subMSizeActAlign = CeilDiv(subMSizeAct, static_cast<uint32_t>(C0_SIZE)) * C0_SIZE;
        const uint64_t aL1Offset = static_cast<uint64_t>(m) * mSplitSize * headDimAlign;

        Cube1CopyGmToL1(aL1Tensor[aL1Offset], left[aTensorOffset + static_cast<int64_t>(m) * mSplitSize * s1Stride],
                        subMSizeAct, static_cast<uint32_t>(headDim), static_cast<uint32_t>(s1Stride));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(ping_pong_flag_l0_a_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ping_pong_flag_l0_a_);

        // D=128 loads full-K A once and reuses it across n.
        AscendC::LocalTensor<ElementA>* l0_a_tensor = ping_pong_flag_l0_a_ ? &l0_a_pong_tensor : &l0_a_ping_tensor;
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(3 + ping_pong_flag_l0_a_);
        commonLoadData2dParamsNoTranspose.repeatTimes = static_cast<uint16_t>(headDim / static_cast<int32_t>(C0_SIZE));
        commonLoadData2dParamsNoTranspose.srcStride = static_cast<uint16_t>(subMSizeActAlign / C0_SIZE);
        for (int32_t i = 0; i < static_cast<int32_t>(subMSizeActAlign / C0_SIZE); i++) {
            AscendC::LoadData((*l0_a_tensor)[i * headDim * static_cast<int32_t>(C0_SIZE)],
                              aL1Tensor[aL1Offset + static_cast<uint64_t>(i) * SIZE_256],
                              commonLoadData2dParamsNoTranspose);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(eventIdMte1AToM);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(eventIdMte1AToM);

        for (uint32_t n = 0; n < nLoops; n++) {
            subNSizeAct = PAIRED_KV ? 128 : n == (nLoops - 1) ? nTail : nSplitSize;
            const uint32_t subNSizeActAlign = CeilDiv(subNSizeAct, static_cast<uint32_t>(C0_SIZE)) * C0_SIZE;
            const uint64_t bL1Offset = static_cast<uint64_t>(n) * nSplitSize * (residentKey ? C0_SIZE : headDimAlign);
            const uint32_t bFeatureStride = (residentKey ? dbParam.s2CvExtendAlign : subNSizeActAlign) * C0_SIZE;
            AscendC::LocalTensor<ElementA>* l0_b_tensor = ping_pong_flag_l0_b_ ? &l0_b_pong_tensor : &l0_b_ping_tensor;
            AscendC::LocalTensor<float>* l0_c_tensor = ping_pong_flag_l0_c_ ? &l0_c_pong_tensor : &l0_c_ping_tensor;

            if (m == 0 && !residentKey) {
                Cube1CopyGmToL1(bL1Tensor[bL1Offset],
                                right[bTensorOffset + static_cast<int64_t>(n) * nSplitSize * s2Stride], subNSizeAct,
                                static_cast<uint32_t>(headDim), static_cast<uint32_t>(s2Stride));
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(ping_pong_flag_l0_b_ + 2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ping_pong_flag_l0_b_ + 2);
            }

            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(3 + ping_pong_flag_l0_b_ + 2);
            commonLoadData2dParamsNoTranspose.repeatTimes = static_cast<uint16_t>(subNSizeActAlign / C0_SIZE);
            commonLoadData2dParamsNoTranspose.srcStride = 1;
            for (int32_t i = 0; i < static_cast<int32_t>(headDim / static_cast<int32_t>(C0_SIZE)); i++) {
                AscendC::LoadData(
                    (*l0_b_tensor)[i * static_cast<int32_t>(subNSizeActAlign) * static_cast<int32_t>(C0_SIZE)],
                    bL1Tensor[bL1Offset + static_cast<uint64_t>(i) * bFeatureStride],
                    commonLoadData2dParamsNoTranspose);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(eventIdMte1BToM);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(eventIdMte1BToM);

            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(ping_pong_flag_l0_c_);
            {
                const uint16_t m_modify = (subMSizeAct == 1) ? 2 : static_cast<uint16_t>(subMSizeAct);
                commonMadParams.m = m_modify;
                commonMadParams.n = static_cast<uint16_t>(subNSizeAct);
                commonMadParams.k = static_cast<uint16_t>(headDim);
                commonMadParams.unitFlag = 3;
                commonMadParams.cmatrixInitVal = true;
                AscendC::Mmad(*l0_c_tensor, *l0_a_tensor, *l0_b_tensor, commonMadParams);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ping_pong_flag_l0_b_ + 3 + 2);

            {
                // sab Cube1CopyOut NZ: m*128*C0 + n*128*s1CvExtendAlign,
                // nSize=Align16(n), dstStride=s1CvExtendAlign*2.
                const int64_t gmOffset =
                    mmOutNz ? (static_cast<int64_t>(pingpongIdx) * cubeBaseMN +
                               static_cast<int64_t>(m) * mSplitSize * static_cast<int64_t>(C0_SIZE) +
                               static_cast<int64_t>(n) * nSplitSize * static_cast<int64_t>(dbParam.s1CvExtendAlign))
                            : (static_cast<int64_t>(pingpongIdx) * cubeBaseMN +
                               static_cast<int64_t>(m) * mSplitSize * static_cast<int64_t>(outRowStride) +
                               static_cast<int64_t>(n) * nSplitSize);
                commonFixpipeParamsV220.mSize = subMSizeAct;
                commonFixpipeParamsV220.nSize = mmOutNz ? subNSizeActAlign : subNSizeAct;
                commonFixpipeParamsV220.srcStride = subMSizeActAlign;
                commonFixpipeParamsV220.dstStride =
                    mmOutNz ? (static_cast<uint32_t>(dbParam.s1CvExtendAlign) * 2) : outRowStride;
                commonFixpipeParamsV220.quantPre = QuantMode_t::NoQuant;
                commonFixpipeParamsV220.unitFlag = 3;
                if (mmOutNz) {
                    AscendC::Fixpipe<float, float, AscendC::CFG_NZ>(out[gmOffset], *l0_c_tensor,
                                                                    commonFixpipeParamsV220);
                } else {
                    AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(out[gmOffset], *l0_c_tensor,
                                                                           commonFixpipeParamsV220);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(ping_pong_flag_l0_c_);
            ping_pong_flag_l0_b_ = 1 - ping_pong_flag_l0_b_;
            ping_pong_flag_l0_c_ = 1 - ping_pong_flag_l0_c_;
        }
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ping_pong_flag_l0_a_ + 3);
        ping_pong_flag_l0_a_ = 1 - ping_pong_flag_l0_a_;
    }
}

// D=128 MM1. ComputeMM1 enters only for Aligned128.
__aicore__ inline void ComputeMM1Cube1Tscm(DBParams& dbParam)
{
    static_assert(DTEMPLATETYPE == DTemplateType::Aligned128, "Cube1 TSCM is the D=128 path");
    constexpr uint32_t SIZE_32 = 32;
    constexpr uint32_t SIZE_64 = 64;
    constexpr uint32_t SIZE_ONE_K = 1024;
    // L1 A/B: 512 * 128 * sizeof(ElementA); fits s1/s2CvExtend <= 512.
    constexpr uint32_t HEAD_DIM_ALIGN = 128u;
    constexpr uint32_t L1_A_BYTES = 512 * HEAD_DIM_ALIGN * 2;
    constexpr uint32_t L1_B_BYTES = 512 * HEAD_DIM_ALIGN * 2;
    static_assert(L1_A_BYTES + L1_B_BYTES <= 512 * 1024, "Cube1 TSCM L1 A+B must fit 512KB L1");

    AscendC::LocalTensor<ElementA> aL1Tensor = resource.l1Buf.template GetBufferByByte<ElementA>(0);
    AscendC::LocalTensor<ElementA> bL1Tensor = resource.l1Buf.template GetBufferByByte<ElementA>(L1_A_BYTES);

    AscendC::LocalTensor<ElementA> l0_a_ping_tensor = resource.l0ABuf.template GetBufferByByte<ElementA>(0);
    AscendC::LocalTensor<ElementA> l0_a_pong_tensor =
        resource.l0ABuf.template GetBufferByByte<ElementA>(SIZE_32 * SIZE_ONE_K);
    AscendC::LocalTensor<ElementA> l0_b_ping_tensor = resource.l0BBuf.template GetBufferByByte<ElementA>(0);
    AscendC::LocalTensor<ElementA> l0_b_pong_tensor =
        resource.l0BBuf.template GetBufferByByte<ElementA>(SIZE_32 * SIZE_ONE_K);
    AscendC::LocalTensor<float> l0_c_ping_tensor = resource.l0CBuf.template GetBufferByByte<float>(0);
    AscendC::LocalTensor<float> l0_c_pong_tensor =
        resource.l0CBuf.template GetBufferByByte<float>(SIZE_64 * SIZE_ONE_K);

    AscendC::LoadData2dParams commonLoadData2dParamsNoTranspose{0, MMAD_BASE_SIZE, MMAD_BASE_SIZE, 0, 0, false, 0};
    AscendC::MmadParams commonMadParams{MMAD_BASE_SIZE, MMAD_BASE_SIZE, MMAD_BASE_SIZE, 3, false, true};
    AscendC::FixpipeParamsV220 commonFixpipeParamsV220{MMAD_BASE_SIZE, MMAD_BASE_SIZE, MMAD_BASE_SIZE, MMAD_BASE_SIZE,
                                                       false};

    uint32_t ping_pong_flag_l0_a_ = 0;
    uint32_t ping_pong_flag_l0_b_ = 0;
    uint32_t ping_pong_flag_l0_c_ = 0;

    constexpr event_t eventIdMte1AToM = static_cast<event_t>(0);
    constexpr event_t eventIdMte1BToM = static_cast<event_t>(1);
    constexpr event_t eventIdMte1ToMte2 = static_cast<event_t>(0);

    AscendC::SetLoadDataPaddingValue(static_cast<ElementA>(0));
    if (!reuseScoreSlots) {
        // Arm M_MTE1{3..6} + FIX_M{0,1} before Cube1Compute (sameAB Aligned128 protocol)
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(3);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(4);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(5);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(6);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(1);
    }
    // Reuse the retained K tile when the batch, KV head and tile match. Cube1 reads
    // 128 rows at a time using the full 512-row feature stride.
    const bool residentKey = dbParam.bIdx == ownedKBatch && dbParam.n2Idx == ownedKHead && dbParam.s2oIdx == ownedKTile;
    auto keyL1 = residentKey ? resource.l1Buf.template GetBufferByByte<ElementA>(384 * 1024) : bL1Tensor;
    // Drain the QK L1 reads before computing dO × Vᵀ.
    Cube1ComputeTscm(queryGm, keyGm, mm2WorkspaceGm, PAIRED_KV ? 128 : static_cast<int32_t>(d), dbParam, inputStrides.q,
                     inputStrides.k, aL1Tensor, keyL1, l0_a_ping_tensor, l0_a_pong_tensor, l0_b_ping_tensor,
                     l0_b_pong_tensor, l0_c_ping_tensor, l0_c_pong_tensor, commonLoadData2dParamsNoTranspose,
                     commonMadParams, commonFixpipeParamsV220, ping_pong_flag_l0_a_, ping_pong_flag_l0_b_,
                     ping_pong_flag_l0_c_, eventIdMte1AToM, eventIdMte1BToM, residentKey);

    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(eventIdMte1ToMte2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(eventIdMte1ToMte2);

    Cube1ComputeTscm(dxGm, valueGm, mm1WorkspaceGm, PAIRED_KV ? 128 : static_cast<int32_t>(value_d), dbParam,
                     inputStrides.dout, inputStrides.v, aL1Tensor, bL1Tensor, l0_a_ping_tensor, l0_a_pong_tensor,
                     l0_b_ping_tensor, l0_b_pong_tensor, l0_c_ping_tensor, l0_c_pong_tensor,
                     commonLoadData2dParamsNoTranspose, commonMadParams, commonFixpipeParamsV220, ping_pong_flag_l0_a_,
                     ping_pong_flag_l0_b_, ping_pong_flag_l0_c_, eventIdMte1AToM, eventIdMte1BToM);

    if (!retainScoreSlots) {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(1);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(3);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(4);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(5);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(6);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(eventIdMte1ToMte2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(eventIdMte1ToMte2);

    (void)L1_B_BYTES;
}

#endif // FAG_COMMON_CUBE1_COMPUTE_TSCM_HPP
