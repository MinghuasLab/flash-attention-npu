# Copyright (c) 2026, Huawei Technologies Co., Ltd.
# Pure CATLASS Python DSL GQA-packed MXFP8 FlashDecode forward kernel (Ascend 950 / DAV_3510).
#
# Architecture (S^T = K @ Q^T, O^T = V^T @ P^T):
# - GQA head packing: packs M = (Hq // Hkv) * Sq query rows into compact BM=32 tiles
#   with large BN=256 KV tiles for all head dims Dqk, Dv in {64, 128, 192, 256}.
# - Transposed S^T [BN=256, BM=32] makes each 64-lane SIMD vector hold 2 keys x all 32 Q-rows,
#   eliminating ALL horizontal reduce(MAX)/reduce(ADD) instructions and scalar broadcast loops.
# - Dynamic group32 E8M0 scale quantization packs directly into L1 nNMxScale via BlockStoreParams,
#   and FP8 P^T [256, 32] copies linearly into L1 zN (256, 32) (hardware-transposed on MTE1 to L0B nZ).
# - Native hardware RNE FP8 quantization (tla.params.RoundMode.CAST_RINT) -> ZERO @tla.extern.
# - L0C2UBMode.NO_SPLIT_VEC_0 eliminates idle AIV1 spin.
# - Double-buffered L1 K/V prefetch pipelined with online softmax + PV GEMM.
# - Balanced FlashDecode Split-KV (reuses flash_decode_combine_kernel).

import catlass.tla as tla

from .common import chunk_offsets, head_dim_chunks

__all__ = ["flash_decode_mxfp8_kernel"]

_SCALE_PACK_ROUND = getattr(tla.params.RoundMode, "CAST_NONE", tla.params.RoundMode.CAST_TRUNC)


@tla.jit
def _mx_ks_gm_a(ptr, rows, pitch, groups: tla.Constexpr):
    """GM RowMajor K_scale [rows, groups] -> L1 zZMxScale (A operand of K @ Q^T)."""
    z = tla.arch.block_idx() - tla.arch.block_idx()
    return tla.make_tensor(
        tla.recast_ptr(ptr, dtype=tla.Float8E8M0),
        tla.make_layout(
            tla.make_shape((1, rows), (2, groups // 2)),
            tla.make_stride((z, pitch), (1, 2)),
            origin_shape=tla.make_shape(rows, groups),
            layoutTag=tla.arch.RowMajorMxScaleA,
        ),
    )


@tla.jit
def _mx_vs_gm_a(ptr, groups: tla.Constexpr, pair_pitch, width: tla.Constexpr):
    """GM V_scale [groups//2, width, 2] -> L1 zZMxScale (A operand of V^T @ P^T)."""
    z = tla.arch.block_idx() - tla.arch.block_idx()
    return tla.make_tensor(
        tla.recast_ptr(ptr, dtype=tla.Float8E8M0),
        tla.make_layout(
            tla.make_shape((1, width), (2, groups // 2)),
            tla.make_stride((z, 2), (1, pair_pitch)),
            origin_shape=tla.make_shape(width, groups),
            layoutTag=tla.arch.ColMajorMxScaleA,
        ),
    )


@tla.jit
def _mx_zero_ub_u8(ub_ptr, n_bytes: tla.Constexpr):
    ub = tla.make_tensor(
        tla.recast_ptr(ub_ptr, dtype=tla.Int8),
        tla.make_layout(tla.make_shape(n_bytes), tla.make_stride(1)),
    )
    with tla.vec.func(mode="simd"):
        mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int8)
        z = tla.full(0, dtype=tla.Int8)
        for vi in tla.range(n_bytes // 256):
            tla.tile_view(ub, tla.make_shape(256), tla.make_coord(vi)).store(z, mask=mask)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _mx_fill_ub_u8(ub_ptr, n_bytes: tla.Constexpr, val: tla.Constexpr):
    ub = tla.make_tensor(
        tla.recast_ptr(ub_ptr, dtype=tla.Int8),
        tla.make_layout(tla.make_shape(n_bytes), tla.make_stride(1)),
    )
    with tla.vec.func(mode="simd"):
        mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int8)
        c = tla.full(val, dtype=tla.Int8)
        for vi in tla.range_constexpr(n_bytes // 256):
            tla.tile_view(ub, tla.make_shape(256), tla.make_coord(vi)).store(c, mask=mask)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _mx_stage_q_to_l1_t(
    q,
    qs,
    qbase,
    qsbase,
    q_seq_stride,
    q_head_stride,
    qs_seq_stride,
    qs_head_stride,
    m_start,
    valid_m,
    sq,
    ustage_ptr,
    uqs_raw_ptr,
    uqs_nn_ptr,
    lq_ptr,
    lqs_ptr,
    bm: tla.Constexpr,
    qk_dim: tla.Constexpr,
    seq_major_q: tla.Constexpr,
):
    """Vector0 stages valid_m rows of FP8 Q -> L1 nZ(cols, bm) and E8M0 Q_scale -> L1 nNMxScale(grps, bm)."""
    chunks = head_dim_chunks(qk_dim)
    offs = chunk_offsets(chunks)
    qs_grps = qk_dim // 32

    # Load all Q_scale rows once per task (1 single contiguous MTE2 copy when sq == 1 or BNSD)
    if valid_m > 0:
        if sq == 1:
            gm_qs_all = tla.make_tensor(
                qs.ptr + qsbase + m_start * qs_grps,
                tla.make_layout(tla.make_shape(valid_m * qs_grps), tla.make_stride(1)),
            )
            ub_qs_all = tla.make_tensor(
                uqs_raw_ptr,
                tla.make_layout(tla.make_shape(valid_m * qs_grps), tla.make_stride(1)),
            )
            tla.copy(ub_qs_all, gm_qs_all)
        else:
            if tla.const_expr(not seq_major_q):
                gm_qs_all = tla.make_tensor(
                    qs.ptr + qsbase + m_start * qs_grps,
                    tla.make_layout(tla.make_shape(valid_m * qs_grps), tla.make_stride(1)),
                )
                ub_qs_all = tla.make_tensor(
                    uqs_raw_ptr,
                    tla.make_layout(tla.make_shape(valid_m * qs_grps), tla.make_stride(1)),
                )
                tla.copy(ub_qs_all, gm_qs_all)
            else:
                for rr_s in tla.range(valid_m):
                    pidx_s = m_start + rr_s
                    g_idx_s = pidx_s // sq
                    s_idx_s = pidx_s % sq
                    qs_off = qsbase + s_idx_s * qs_seq_stride + g_idx_s * qs_head_stride
                    gm_qs_row = tla.make_tensor(
                        qs.ptr + qs_off,
                        tla.make_layout(tla.make_shape(qs_grps), tla.make_stride(1)),
                    )
                    ub_qs_row = tla.make_tensor(
                        uqs_raw_ptr + rr_s * 32,
                        tla.make_layout(tla.make_shape(qs_grps), tla.make_stride(1)),
                    )
                    tla.copy(ub_qs_row, gm_qs_row)

    for c_idx in tla.range_constexpr(len(chunks)):
        cols = chunks[c_idx]
        off = offs[c_idx]
        grps = cols // 32
        grp_off = off // 32
        _mx_zero_ub_u8(ustage_ptr, bm * cols)
        _mx_fill_ub_u8(uqs_nn_ptr, 512, 127)
        tla.pipe_barrier(tla.pipes.ALL)

        if valid_m > 0:
            ub_q_u8 = tla.make_tensor(
                ustage_ptr, tla.make_layout(tla.make_shape(bm, cols), tla.make_stride(cols, 1))
            )
            if sq == 1:
                gm_q = tla.make_tensor(
                    tla.recast_ptr(q.ptr + qbase + m_start * q_head_stride + off, dtype=tla.UInt8),
                    tla.make_layout(tla.make_shape(valid_m, cols), tla.make_stride(q_head_stride, 1)),
                )
                tla.copy(tla.tile_view(ub_q_u8, tla.make_shape(valid_m, cols), tla.make_coord(0, 0)), gm_q)
            else:
                if tla.const_expr(not seq_major_q):
                    gm_q = tla.make_tensor(
                        tla.recast_ptr(q.ptr + qbase + m_start * qk_dim + off, dtype=tla.UInt8),
                        tla.make_layout(tla.make_shape(valid_m, cols), tla.make_stride(qk_dim, 1)),
                    )
                    tla.copy(
                        tla.tile_view(ub_q_u8, tla.make_shape(valid_m, cols), tla.make_coord(0, 0)),
                        gm_q,
                    )
                else:
                    for rr_q in tla.range(valid_m):
                        pidx = m_start + rr_q
                        g_idx = pidx // sq
                        s_idx = pidx % sq
                        gm_row = tla.make_tensor(
                            tla.recast_ptr(
                                q.ptr + qbase + s_idx * q_seq_stride + g_idx * q_head_stride + off,
                                dtype=tla.UInt8,
                            ),
                            tla.make_layout(tla.make_shape(1, cols), tla.make_stride(cols, 1)),
                        )
                        tla.copy(
                            tla.tile_view(ub_q_u8, tla.make_shape(1, cols), tla.make_coord(rr_q, 0)),
                            gm_row,
                        )

        tla.pipe_barrier(tla.pipes.ALL)
        # Scatter raw Q_scale into exact nNMxScale(grps, 32) byte order:
        # (row // 16) * (grps * 16) + pair * 32 + (row % 16) * 2 + half
        uqs_nn_flat = tla.make_tensor(uqs_nn_ptr, tla.make_layout(tla.make_shape(512), tla.make_stride(1)))
        uqs_raw_flat = tla.make_tensor(
            uqs_raw_ptr, tla.make_layout(tla.make_shape(1024), tla.make_stride(1))
        )
        if valid_m > 0:
            raw_row_stride = tla.Int32(qs_grps)
            if tla.const_expr(seq_major_q):
                if sq > 1:
                    raw_row_stride = tla.Int32(32)
            for rr_p in tla.range(valid_m):
                blk_off = (rr_p // 16) * (grps * 16) + (rr_p % 16) * 2
                raw_base = rr_p * raw_row_stride + grp_off
                for gp in tla.range_constexpr(grps // 2):
                    uqs_nn_flat[blk_off + gp * 32] = uqs_raw_flat[raw_base + gp * 2]
                    uqs_nn_flat[blk_off + gp * 32 + 1] = uqs_raw_flat[raw_base + gp * 2 + 1]
        tla.pipe_barrier(tla.pipes.ALL)

        # FP8 Q [bm, cols] zN == FP8 Q^T [cols, bm] nZ! Copy via Float16 [bm, cols//2] -> zN
        ub_q_f16 = tla.make_tensor(
            tla.recast_ptr(ustage_ptr, dtype=tla.Float16),
            tla.make_layout(tla.make_shape(bm, cols // 2), tla.make_stride(cols // 2, 1)),
        )
        l1_q_f16 = tla.make_tensor(
            tla.recast_ptr(lq_ptr + off * bm, dtype=tla.Float16),
            tla.make_layout_with_tag((bm, cols // 2), tla.Float16, tla.arch.zN),
        )
        tla.copy(l1_q_f16, ub_q_f16)

        # Linear 512B copy of E8M0 Q_scale into L1 nNMxScale
        ub_qs_f16 = tla.make_tensor(
            tla.recast_ptr(uqs_nn_ptr, dtype=tla.Float16),
            tla.make_layout(tla.make_shape(16, 16), tla.make_stride(16, 1)),
        )
        l1_qs_f16 = tla.make_tensor(
            tla.recast_ptr(lqs_ptr + c_idx * 512, dtype=tla.Float16),
            tla.make_layout_with_tag((16, 16), tla.Float16, tla.arch.zN),
        )
        tla.copy(l1_qs_f16, ub_qs_f16)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _mx_load_k_t(
    k, ks, kbase, ksbase, k_stride, ks_stride, lk_ptr, lks_ptr, bn: tla.Constexpr, qk_dim: tla.Constexpr
):
    """Load K [BN, cols] RowMajor -> L1 zN and K_scale [BN, grps] -> L1 zZMxScale."""
    fp8 = tla.Float8E4M3FN
    e8m0 = tla.Float8E8M0
    chunks = head_dim_chunks(qk_dim)
    offs = chunk_offsets(chunks)
    for c_idx in tla.range_constexpr(len(chunks)):
        cols = chunks[c_idx]
        off = offs[c_idx]
        grps = cols // 32
        gm_k = tla.make_tensor(
            k.ptr + kbase + off,
            tla.make_layout(tla.make_shape(bn, cols), tla.make_stride(k_stride, 1)),
        )
        l1_k = tla.make_tensor(
            lk_ptr + off * bn, tla.make_layout_with_tag((bn, cols), fp8, tla.arch.zN)
        )
        tla.copy(l1_k, gm_k)
        l1_ks = tla.make_tensor(
            lks_ptr + c_idx * (bn * 4),
            tla.make_layout_with_tag((bn, grps), e8m0, tla.arch.zZMxScale),
        )
        tla.copy(l1_ks, _mx_ks_gm_a(ks.ptr + ksbase + off // 32, bn, ks_stride, grps))


@tla.jit
def _mx_load_v_t(
    v, vs, vbase, vsbase, v_stride, vs_pair_pitch, lv_ptr, lvs_ptr, bn: tla.Constexpr, v_dim: tla.Constexpr
):
    """Load V [BN, cols] RowMajor -> L1 zN (viewed as nZ(cols, BN)) and V_scale -> L1 zZMxScale."""
    fp8 = tla.Float8E4M3FN
    e8m0 = tla.Float8E8M0
    chunks = head_dim_chunks(v_dim)
    offs = chunk_offsets(chunks)
    grps = bn // 32
    for c_idx in tla.range_constexpr(len(chunks)):
        cols = chunks[c_idx]
        off = offs[c_idx]
        gm_v = tla.make_tensor(
            v.ptr + vbase + off,
            tla.make_layout(tla.make_shape(bn, cols), tla.make_stride(v_stride, 1)),
        )
        l1_v = tla.make_tensor(
            lv_ptr + off * bn, tla.make_layout_with_tag((bn, cols), fp8, tla.arch.zN)
        )
        tla.copy(l1_v, gm_v)
        l1_vs = tla.make_tensor(
            lvs_ptr + c_idx * (grps * 128),
            tla.make_layout_with_tag((cols, grps), e8m0, tla.arch.zZMxScale),
        )
        tla.copy(l1_vs, _mx_vs_gm_a(vs.ptr + vsbase + off * 2, grps, vs_pair_pitch, cols))


@tla.jit
def _mx_kq_mmad_t(
    lk_ptr,
    lks_ptr,
    lq_ptr,
    lqs_ptr,
    la0_ptr,
    la1_ptr,
    lb0_ptr,
    lb1_ptr,
    ls_ptr,
    abfree0,
    abfree1,
    abload0,
    abload1,
    bm: tla.Constexpr,
    bn: tla.Constexpr,
    qk_dim: tla.Constexpr,
):
    """Compute S^T = K [BN, D] @ Q^T [D, BM] -> L0C [BN, BM]."""
    fp8 = tla.Float8E4M3FN
    e8m0 = tla.Float8E8M0
    chunks = head_dim_chunks(qk_dim)
    offs = chunk_offsets(chunks)
    l0_s = tla.make_tensor(
        ls_ptr, tla.make_layout_with_tag((bn, bm), tla.Float32, tla.arch.L0Clayout)
    )
    for c_idx in tla.range_constexpr(len(chunks)):
        cols = chunks[c_idx]
        off = offs[c_idx]
        grps = cols // 32
        l1_k = tla.make_tensor(
            lk_ptr + off * bn, tla.make_layout_with_tag((bn, cols), fp8, tla.arch.zN)
        )
        l1_ks = tla.make_tensor(
            lks_ptr + c_idx * (bn * 4),
            tla.make_layout_with_tag((bn, grps), e8m0, tla.arch.zZMxScale),
        )
        l1_q = tla.make_tensor(
            lq_ptr + off * bm, tla.make_layout_with_tag((cols, bm), fp8, tla.arch.nZ)
        )
        l1_qs = tla.make_tensor(
            lqs_ptr + c_idx * 512, tla.make_layout_with_tag((grps, bm), e8m0, tla.arch.nNMxScale)
        )
        if tla.const_expr(c_idx % 2 == 0):
            tla.wait_flag(abfree0)
            l0_a = tla.make_tensor(la0_ptr, tla.make_layout_with_tag((bn, cols), fp8, tla.arch.zN))
            l0_b = tla.make_tensor(lb0_ptr, tla.make_layout_with_tag((cols, bm), fp8, tla.arch.nZ))
            tla.copy(l0_a, l1_k, scale=l1_ks)
            tla.copy(l0_b, l1_q, scale=l1_qs)
            tla.set_flag(abload0)
            tla.wait_flag(abload0)
            tla.mmad_mx(l0_s, l0_a, l0_b, init_c=(c_idx == 0))
            tla.set_flag(abfree0)
        else:
            tla.wait_flag(abfree1)
            l0_a = tla.make_tensor(la1_ptr, tla.make_layout_with_tag((bn, cols), fp8, tla.arch.zN))
            l0_b = tla.make_tensor(lb1_ptr, tla.make_layout_with_tag((cols, bm), fp8, tla.arch.nZ))
            tla.copy(l0_a, l1_k, scale=l1_ks)
            tla.copy(l0_b, l1_q, scale=l1_qs)
            tla.set_flag(abload1)
            tla.wait_flag(abload1)
            tla.mmad_mx(l0_s, l0_a, l0_b, init_c=(c_idx == 0))
            tla.set_flag(abfree1)


@tla.jit
def _mx_vp_mmad_chunk_t(
    lv_ptr,
    lvs_ptr,
    lp_ptr,
    lps_ptr,
    la_ptr,
    lb_ptr,
    lo_ptr,
    abfree,
    abload,
    bm: tla.Constexpr,
    bn: tla.Constexpr,
    v_cols: tla.Constexpr,
    v_off: tla.Constexpr,
    vc_idx: tla.Constexpr,
):
    """Compute O^T_chunk = V^T [v_cols, BN] @ P^T [BN, BM] -> L0C [v_cols, BM]."""
    fp8 = tla.Float8E4M3FN
    e8m0 = tla.Float8E8M0
    grps = bn // 32
    l1_vt = tla.make_tensor(
        lv_ptr + v_off * bn, tla.make_layout_with_tag((v_cols, bn), fp8, tla.arch.nZ)
    )
    l1_vs = tla.make_tensor(
        lvs_ptr + vc_idx * (grps * 128),
        tla.make_layout_with_tag((v_cols, grps), e8m0, tla.arch.zZMxScale),
    )
    l1_p = tla.make_tensor(lp_ptr, tla.make_layout_with_tag((bn, bm), fp8, tla.arch.zN))
    l1_ps = tla.make_tensor(lps_ptr, tla.make_layout_with_tag((grps, bm), e8m0, tla.arch.nNMxScale))
    l0_o = tla.make_tensor(
        lo_ptr, tla.make_layout_with_tag((v_cols, bm), tla.Float32, tla.arch.L0Clayout)
    )
    tla.wait_flag(abfree)
    l0_a = tla.make_tensor(la_ptr, tla.make_layout_with_tag((v_cols, bn), fp8, tla.arch.zN))
    l0_b = tla.make_tensor(lb_ptr, tla.make_layout_with_tag((bn, bm), fp8, tla.arch.nZ))
    tla.copy(l0_a, l1_vt, scale=l1_vs)
    tla.copy(l0_b, l1_p, scale=l1_ps)
    tla.set_flag(abload)
    tla.wait_flag(abload)
    tla.mmad_mx(l0_o, l0_a, l0_b, init_c=True)
    tla.set_flag(abfree)


@tla.jit
def _mx_dec_softmax_quant_t(
    us_ptr,
    up_ptr,
    ups_ptr,
    up_tmp_ptr,
    um_ptr,
    ul_ptr,
    ualpha_ptr,
    utmp_ptr,
    ucenter_ptr,
    scale,
    kv_start,
    bm: tla.Constexpr,
    bn: tla.Constexpr,
    implicit_window: tla.Constexpr,
):
    """Fully vertical SIMD online softmax + group32 MXFP8 RNE quantization on S^T [BN=256, BM=32].

    Every 64-lane FP32 vector holds 2 consecutive keys x all 32 Q-rows.
    Zero horizontal reductions, zero unaligned scalar stores, zero broadcast loops!
    """
    fp8 = tla.Float8E4M3FN
    n_vecs = (bn * bm) // 64  # 128 vectors of 64 floats
    vecs_per_grp = (32 * bm) // 64  # 16 vectors per group32 (32 keys x 32 Q-rows)
    n_grps = bn // 32  # 8 groups

    us = tla.make_tensor(us_ptr, tla.make_layout(tla.make_shape(bn * bm), tla.make_stride(1)))
    up = tla.make_tensor(up_ptr, tla.make_layout(tla.make_shape(bn * bm), tla.make_stride(1)))
    up_tmp = tla.make_tensor(
        up_tmp_ptr, tla.make_layout(tla.make_shape(32 * bm), tla.make_stride(1))
    )
    um = tla.make_tensor(
        um_ptr, tla.make_layout(tla.make_shape(64), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
    )
    ul = tla.make_tensor(
        ul_ptr, tla.make_layout(tla.make_shape(64), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
    )
    ualpha = tla.make_tensor(
        ualpha_ptr,
        tla.make_layout(tla.make_shape(64), tla.make_stride(1), layoutTag=tla.arch.VectorLayout),
    )
    utmp = tla.make_tensor(utmp_ptr, tla.make_layout(tla.make_shape(128), tla.make_stride(1)))
    utmp_hi = tla.make_tensor(
        utmp_ptr + 32,
        tla.make_layout(tla.make_shape(64), tla.make_stride(1), layoutTag=tla.arch.VectorLayout),
    )
    ph0 = tla.make_tensor(
        tla.recast_ptr(ups_ptr, dtype=tla.Int16),
        tla.make_layout(tla.make_shape(128), tla.make_stride(1), layoutTag=tla.arch.VectorLayout),
    )
    ph1 = tla.make_tensor(
        tla.recast_ptr(ups_ptr + 32, dtype=tla.Int16),
        tla.make_layout(tla.make_shape(128), tla.make_stride(1), layoutTag=tla.arch.VectorLayout),
    )
    ph2 = tla.make_tensor(
        tla.recast_ptr(ups_ptr + 64, dtype=tla.Int16),
        tla.make_layout(tla.make_shape(128), tla.make_stride(1), layoutTag=tla.arch.VectorLayout),
    )
    ph3 = tla.make_tensor(
        tla.recast_ptr(ups_ptr + 96, dtype=tla.Int16),
        tla.make_layout(tla.make_shape(128), tla.make_stride(1), layoutTag=tla.arch.VectorLayout),
    )
    ph_pairs = (ph0, ph1, ph2, ph3)

    has_window = len(implicit_window) > 0
    if tla.const_expr(has_window):
        win_left, win_right, _bottom_right = implicit_window
        ucenter_v = tla.make_tensor(
            ucenter_ptr,
            tla.make_layout(tla.make_shape(64), tla.make_stride(1), layoutTag=tla.arch.VectorLayout),
        )

    with tla.vec.func(mode="simd"):
        mask_f8 = tla.create_mask(pattern=tla.mask.ALL, dtype=fp8)
        mask_i16_vl32 = tla.create_mask(pattern=tla.mask.VL32, dtype=tla.Int16)
        neginf = tla.full(float("-inf"), dtype=tla.Float32)
        zero = tla.full(0.0, dtype=tla.Float32)
        c_carry = tla.full(0x1FFFFF, dtype=tla.Int32)
        c_zero_i = tla.full(0, dtype=tla.Int32)
        c_127 = tla.full(127, dtype=tla.Int32)
        c_254 = tla.full(254, dtype=tla.Int32)

        # Precompute per-lane Q window bounds once for all 64 lanes ([0..31, 0..31])
        k0 = c_zero_i
        if tla.const_expr(has_window):
            lane = tla.arange(0, dtype=tla.Int32)
            is_hi = tla.shift_right(lane, 5)  # 0 for lanes 0..31, 1 for lanes 32..63
            center = ucenter_v.load()
            lo_bound = center - win_left
            hi_bound = center + win_right
            k0 = is_hi + kv_start
            c_2 = tla.full(2, dtype=tla.Int32)
            c_4 = tla.full(4, dtype=tla.Int32)
            c_6 = tla.full(6, dtype=tla.Int32)
            c_8 = tla.full(8, dtype=tla.Int32)

        # Pass 1: 4-way unrolled vertical max over all 128 vectors (256 keys x 32 Q-rows)
        m0 = neginf
        m1 = neginf
        m2 = neginf
        m3 = neginf
        for vi1 in tla.range(n_vecs // 4):
            base1 = vi1 * 4
            sv0 = tla.tile_view(us, tla.make_shape(64), tla.make_coord(base1)).load() * scale
            sv1 = tla.tile_view(us, tla.make_shape(64), tla.make_coord(base1 + 1)).load() * scale
            sv2 = tla.tile_view(us, tla.make_shape(64), tla.make_coord(base1 + 2)).load() * scale
            sv3 = tla.tile_view(us, tla.make_shape(64), tla.make_coord(base1 + 3)).load() * scale
            if tla.const_expr(has_window):
                k1 = k0 + c_2
                k2 = k0 + c_4
                k3 = k0 + c_6
                if tla.const_expr(win_left >= 0):
                    sv0 = tla.where(tla.cmp(k0, lo_bound, mode="ge"), sv0, neginf)
                    sv1 = tla.where(tla.cmp(k1, lo_bound, mode="ge"), sv1, neginf)
                    sv2 = tla.where(tla.cmp(k2, lo_bound, mode="ge"), sv2, neginf)
                    sv3 = tla.where(tla.cmp(k3, lo_bound, mode="ge"), sv3, neginf)
                if tla.const_expr(win_right >= 0):
                    sv0 = tla.where(tla.cmp(k0, hi_bound, mode="le"), sv0, neginf)
                    sv1 = tla.where(tla.cmp(k1, hi_bound, mode="le"), sv1, neginf)
                    sv2 = tla.where(tla.cmp(k2, hi_bound, mode="le"), sv2, neginf)
                    sv3 = tla.where(tla.cmp(k3, hi_bound, mode="le"), sv3, neginf)
                k0 = k0 + c_8
                tla.tile_view(us, tla.make_shape(64), tla.make_coord(base1)).store(sv0)
                tla.tile_view(us, tla.make_shape(64), tla.make_coord(base1 + 1)).store(sv1)
                tla.tile_view(us, tla.make_shape(64), tla.make_coord(base1 + 2)).store(sv2)
                tla.tile_view(us, tla.make_shape(64), tla.make_coord(base1 + 3)).store(sv3)
            m0 = tla.max(m0, sv0)
            m1 = tla.max(m1, sv1)
            m2 = tla.max(m2, sv2)
            m3 = tla.max(m3, sv3)
        max64 = tla.max(tla.max(m0, m1), tla.max(m2, m3))

        # Fold [a0..31, b0..31] -> [max(a,b)0..31, max(a,b)0..31] via 128B shifted reload!
        tla.tile_view(utmp, tla.make_shape(64), tla.make_coord(0)).store(max64)
        tla.tile_view(utmp, tla.make_shape(64), tla.make_coord(1)).store(max64)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        blk_m = tla.max(
            tla.tile_view(utmp, tla.make_shape(64), tla.make_coord(0)).load(),
            utmp_hi.load(),
        )
        tla.local_mem_bar(tla.params.MemType.VEC_LOAD, tla.params.MemType.VEC_STORE)

        # Online m, safe_m, alpha (all 64-lane [v0..31, v0..31]!)
        old_m = um.load()
        old_l = ul.load()
        new_m = tla.max(old_m, blk_m)
        safe_m = tla.where(tla.cmp(new_m, neginf, mode="eq"), zero, new_m)
        alpha = tla.where(tla.cmp(old_l, zero, mode="gt"), tla.exp(old_m - safe_m), zero)
        um.store(new_m)
        ualpha.store(alpha)

        # Pass 2: 8 groups of 32 keys (= 16 vectors each) -> exp, group32 max, E8M0 scale, FP8 RNE
        s0 = zero
        s1 = zero
        s2 = zero
        s3 = zero
        prev_enc = c_zero_i
        for grp in tla.range_constexpr(n_grps):
            g_base = grp * vecs_per_grp
            gm0 = zero
            gm1 = zero
            gm2 = zero
            gm3 = zero
            for tv in tla.range(vecs_per_grp // 4):
                t_off = tv * 4
                src_v0 = tla.tile_view(us, tla.make_shape(64), tla.make_coord(g_base + t_off)).load()
                src_v1 = tla.tile_view(us, tla.make_shape(64), tla.make_coord(g_base + t_off + 1)).load()
                src_v2 = tla.tile_view(us, tla.make_shape(64), tla.make_coord(g_base + t_off + 2)).load()
                src_v3 = tla.tile_view(us, tla.make_shape(64), tla.make_coord(g_base + t_off + 3)).load()
                if tla.const_expr(not has_window):
                    src_v0 = src_v0 * scale
                    src_v1 = src_v1 * scale
                    src_v2 = src_v2 * scale
                    src_v3 = src_v3 * scale
                pv0 = tla.exp(src_v0 - safe_m)
                pv1 = tla.exp(src_v1 - safe_m)
                pv2 = tla.exp(src_v2 - safe_m)
                pv3 = tla.exp(src_v3 - safe_m)
                tla.tile_view(up_tmp, tla.make_shape(64), tla.make_coord(t_off)).store(pv0)
                tla.tile_view(up_tmp, tla.make_shape(64), tla.make_coord(t_off + 1)).store(pv1)
                tla.tile_view(up_tmp, tla.make_shape(64), tla.make_coord(t_off + 2)).store(pv2)
                tla.tile_view(up_tmp, tla.make_shape(64), tla.make_coord(t_off + 3)).store(pv3)
                s0 = s0 + pv0
                s1 = s1 + pv1
                s2 = s2 + pv2
                s3 = s3 + pv3
                gm0 = tla.max(gm0, pv0)
                gm1 = tla.max(gm1, pv1)
                gm2 = tla.max(gm2, pv2)
                gm3 = tla.max(gm3, pv3)
            gmax64 = tla.max(tla.max(gm0, gm1), tla.max(gm2, gm3))
            tla.tile_view(utmp, tla.make_shape(64), tla.make_coord(0)).store(gmax64)
            tla.tile_view(utmp, tla.make_shape(64), tla.make_coord(1)).store(gmax64)
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
            gm_v = tla.max(
                tla.tile_view(utmp, tla.make_shape(64), tla.make_coord(0)).load(),
                utmp_hi.load(),
            )
            bits = gm_v.bitcast(tla.Int32)
            enc = tla.shift_right(bits + c_carry, 23) - 8
            enc = tla.max(enc, c_zero_i)
            enc = tla.where(tla.cmp(gm_v, zero, mode="eq"), c_127, enc)
            inv_v = tla.shift_left(c_254 - enc, 23).bitcast(tla.Float32)

            if tla.const_expr(grp % 2 == 1):
                joined = tla.bitwise_or(prev_enc, tla.shift_left(enc, 8))
                words = joined.to(
                    tla.Int16,
                    tla.params.CastParams(
                        sat_mode=tla.params.SatMode.SAT,
                        round_mode=_SCALE_PACK_ROUND,
                        reg_slot=tla.params.RegSlot.ZERO,
                    ),
                )
                packed, _unused = tla.deinterleave(words, words)
                # Store col 0..15 (32B) to pair*32 and col 16..31 (32B) to pair*32 + 128!
                ph_pairs[grp // 2].store(
                    packed, tla.params.BlockStoreParams(block_stride=4), mask=mask_i16_vl32
                )
            else:
                prev_enc = enc

            # Scale up_tmp by inv_v (already [inv0..31, inv0..31]!) and RNE cast to FP8!
            for qv in tla.range(vecs_per_grp // 4):
                q_off = qv * 4
                for qi in tla.range_constexpr(4):
                    pv_q = (
                        tla.tile_view(up_tmp, tla.make_shape(64), tla.make_coord(q_off + qi)).load()
                        * inv_v
                    )
                    pf8 = pv_q.to(
                        fp8,
                        tla.params.CastParams(
                            sat_mode=tla.params.SatMode.NOSAT,
                            round_mode=tla.params.RoundMode.CAST_RINT,
                            reg_slot=tla.params.RegSlot.ZERO,
                        ),
                    )
                    tla.tile_view(up, tla.make_shape(64), tla.make_coord(g_base + q_off + qi)).store(
                        pf8,
                        tla.params.NormalStoreParams(
                            store_dist=tla.params.StoreDist.DIST_PACK4_B32
                        ),
                        mask=mask_f8,
                    )
            tla.local_mem_bar(tla.params.MemType.VEC_LOAD, tla.params.MemType.VEC_STORE)

        sum64 = (s0 + s1) + (s2 + s3)
        tla.tile_view(utmp, tla.make_shape(64), tla.make_coord(0)).store(sum64)
        tla.tile_view(utmp, tla.make_shape(64), tla.make_coord(1)).store(sum64)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        blk_l = (
            tla.tile_view(utmp, tla.make_shape(64), tla.make_coord(0)).load()
            + utmp_hi.load()
        )
        ul.store(old_l * alpha + blk_l)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.kernel
def flash_decode_mxfp8_kernel(
    q: tla.Tensor,
    k: tla.Tensor,
    v: tla.Tensor,
    qs: tla.Tensor,
    ks: tla.Tensor,
    vs: tla.Tensor,
    out: tla.Tensor,
    lse: tla.Tensor,
    batch: tla.Int32,
    q_heads: tla.Int32,
    kv_heads: tla.Int32,
    sq: tla.Int32,
    sk: tla.Int32,
    num_splits: tla.Int32,
    scale: tla.Float32,
    seq_major_q: tla.Constexpr = True,
    seq_major_k: tla.Constexpr = True,
    qk_dim: tla.Constexpr = 128,
    v_dim: tla.Constexpr = 128,
    split_kv: tla.Constexpr = False,
    implicit_window: tla.Constexpr = (),
):
    """Pure-DSL transposed GQA-packed MXFP8 FlashDecode forward kernel (BM=32, BN=256)."""
    bm = 32
    bn = 256
    fp8 = tla.Float8E4M3FN
    e8m0 = tla.Float8E8M0
    out_dtype = tla.BFloat16
    l0c_mode = tla.params.L0C2UBMode.NO_SPLIT_VEC_0

    qk_chunks = head_dim_chunks(qk_dim)
    v_chunks = head_dim_chunks(v_dim)
    v_chunk_offs = chunk_offsets(v_chunks)
    max_qk_chunk = max(qk_chunks)
    max_v_chunk = max(v_chunks)
    n_qk_chunks = len(qk_chunks)
    n_v_chunks = len(v_chunks)

    # L1 allocations (<= 290 KiB << 512 KiB)
    lq_ptr = tla.allocate(bm * qk_dim, fp8, tla.AddressSpace.l1, 512)
    lqs_ptr = tla.allocate(n_qk_chunks * 512, e8m0, tla.AddressSpace.l1, 512)
    lk0_ptr = tla.allocate(bn * qk_dim, fp8, tla.AddressSpace.l1, 512)
    lk1_ptr = tla.allocate(bn * qk_dim, fp8, tla.AddressSpace.l1, 512)
    lks0_ptr = tla.allocate(n_qk_chunks * bn * 4, e8m0, tla.AddressSpace.l1, 512)
    lks1_ptr = tla.allocate(n_qk_chunks * bn * 4, e8m0, tla.AddressSpace.l1, 512)
    lv0_ptr = tla.allocate(bn * v_dim, fp8, tla.AddressSpace.l1, 512)
    lv1_ptr = tla.allocate(bn * v_dim, fp8, tla.AddressSpace.l1, 512)
    lvs0_ptr = tla.allocate(n_v_chunks * (bn // 32) * 128, e8m0, tla.AddressSpace.l1, 512)
    lvs1_ptr = tla.allocate(n_v_chunks * (bn // 32) * 128, e8m0, tla.AddressSpace.l1, 512)
    lp0_ptr = tla.allocate(bn * bm, fp8, tla.AddressSpace.l1, 512)
    lp1_ptr = tla.allocate(bn * bm, fp8, tla.AddressSpace.l1, 512)
    lps0_ptr = tla.allocate(512, e8m0, tla.AddressSpace.l1, 512)
    lps1_ptr = tla.allocate(512, e8m0, tla.AddressSpace.l1, 512)

    # L0A (64 KiB), L0B (16 KiB), L0C (96 KiB)
    la0_ptr = tla.allocate(bn * max(max_qk_chunk, max_v_chunk), fp8, tla.AddressSpace.l0a, 1024)
    la1_ptr = tla.allocate(bn * max(max_qk_chunk, max_v_chunk), fp8, tla.AddressSpace.l0a, 1024)
    lb0_ptr = tla.allocate(bn * bm, fp8, tla.AddressSpace.l0b, 1024)
    lb1_ptr = tla.allocate(bn * bm, fp8, tla.AddressSpace.l0b, 1024)
    ls0_ptr = tla.allocate(bn * bm, tla.Float32, tla.AddressSpace.l0c, 1024)
    ls1_ptr = tla.allocate(bn * bm, tla.Float32, tla.AddressSpace.l0c, 1024)
    lo0_ptr = tla.allocate(max_v_chunk * bm, tla.Float32, tla.AddressSpace.l0c, 1024)
    lo1_ptr = tla.allocate(max_v_chunk * bm, tla.Float32, tla.AddressSpace.l0c, 1024)

    # UB on vector0 (~134 KiB << 252 KiB)
    us0_ptr = tla.allocate(bn * bm, tla.Float32, tla.AddressSpace.ub, 256)
    us1_ptr = tla.allocate(bn * bm, tla.Float32, tla.AddressSpace.ub, 256)
    up_ptr = tla.allocate(bn * bm, fp8, tla.AddressSpace.ub, 256)
    ups_ptr = tla.allocate(512, tla.UInt8, tla.AddressSpace.ub, 256)
    up_tmp_ptr = tla.allocate(32 * bm, tla.Float32, tla.AddressSpace.ub, 256)
    uo_ptr = tla.allocate(max_v_chunk * bm, tla.Float32, tla.AddressSpace.ub, 256)
    uacc_ptr = tla.allocate(v_dim * bm, tla.Float32, tla.AddressSpace.ub, 256)
    um_ptr = tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256)
    ul_ptr = tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256)
    ualpha_ptr = tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256)
    utmp_ptr = tla.allocate(128, tla.Float32, tla.AddressSpace.ub, 256)
    ustage_ptr = tla.allocate(bm * max_qk_chunk, tla.UInt8, tla.AddressSpace.ub, 256)
    uqs_raw_ptr = tla.allocate(1024, tla.UInt8, tla.AddressSpace.ub, 256)
    uqs_nn_ptr = tla.allocate(512, tla.UInt8, tla.AddressSpace.ub, 256)
    ucenter_ptr = tla.allocate(64, tla.Int32, tla.AddressSpace.ub, 256)
    ulse_ptr = tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256)

    # Cross-core flags (14 total <= 16 hardware limit)
    q_req = tla.cross_flag("mxt_q_req", mode=4)
    q_done = tla.cross_flag("mxt_q_done", mode=4)
    s_ready0 = tla.cross_flag("mxt_s_rdy0", mode=4)
    s_ready1 = tla.cross_flag("mxt_s_rdy1", mode=4)
    s_free0 = tla.cross_flag("mxt_s_fre0", mode=4)
    s_free1 = tla.cross_flag("mxt_s_fre1", mode=4)
    p_ready0 = tla.cross_flag("mxt_p_rdy0", mode=4)
    p_ready1 = tla.cross_flag("mxt_p_rdy1", mode=4)
    p_free0 = tla.cross_flag("mxt_p_fre0", mode=4)
    p_free1 = tla.cross_flag("mxt_p_fre1", mode=4)
    o_ready0 = tla.cross_flag("mxt_o_rdy0", mode=4)
    o_ready1 = tla.cross_flag("mxt_o_rdy1", mode=4)
    o_free0 = tla.cross_flag("mxt_o_fre0", mode=4)
    o_free1 = tla.cross_flag("mxt_o_fre1", mode=4)

    g = q_heads // kv_heads
    m_total = g * sq
    m_blocks = (m_total + bm - 1) // bm
    total_kv_blocks = sk // bn
    total_tasks = batch * kv_heads * m_blocks * num_splits

    q_seq_stride = q_heads * qk_dim if tla.const_expr(seq_major_q) else qk_dim
    q_head_stride = qk_dim if tla.const_expr(seq_major_q) else sq * qk_dim
    qs_grps = qk_dim // 32
    qs_seq_stride = q_heads * qs_grps if tla.const_expr(seq_major_q) else qs_grps
    qs_head_stride = qs_grps if tla.const_expr(seq_major_q) else sq * qs_grps

    k_seq_stride = kv_heads * qk_dim if tla.const_expr(seq_major_k) else qk_dim
    k_head_stride = qk_dim if tla.const_expr(seq_major_k) else sk * qk_dim
    ks_seq_stride = kv_heads * qs_grps if tla.const_expr(seq_major_k) else qs_grps
    ks_head_stride = qs_grps if tla.const_expr(seq_major_k) else sk * qs_grps

    v_seq_stride = kv_heads * v_dim if tla.const_expr(seq_major_k) else v_dim
    v_head_stride = v_dim if tla.const_expr(seq_major_k) else sk * v_dim
    vs_pairs = (sk + 63) // 64
    vs_pair_pitch = kv_heads * v_dim * 2 if tla.const_expr(seq_major_k) else v_dim * 2
    vs_head_stride = v_dim * 2 if tla.const_expr(seq_major_k) else vs_pairs * v_dim * 2

    out_seq_stride = q_heads * v_dim if tla.const_expr(seq_major_q) else v_dim
    out_head_stride = v_dim if tla.const_expr(seq_major_q) else sq * v_dim

    has_window = len(implicit_window) > 0
    if tla.const_expr(has_window):
        win_left, win_right, bottom_right = implicit_window

    core_id = tla.arch.block_idx()
    core_num = tla.arch.block_num()

    with tla.cube():
        kload0 = tla.flag("mxt_kld0", tla.pipes.MTE2, tla.pipes.MTE1)
        kload1 = tla.flag("mxt_kld1", tla.pipes.MTE2, tla.pipes.MTE1)
        kfree0 = tla.flag("mxt_kfr0", tla.pipes.MTE1, tla.pipes.MTE2)
        kfree1 = tla.flag("mxt_kfr1", tla.pipes.MTE1, tla.pipes.MTE2)
        vload0 = tla.flag("mxt_vld0", tla.pipes.MTE2, tla.pipes.MTE1)
        vload1 = tla.flag("mxt_vld1", tla.pipes.MTE2, tla.pipes.MTE1)
        vfree0 = tla.flag("mxt_vfr0", tla.pipes.MTE1, tla.pipes.MTE2)
        vfree1 = tla.flag("mxt_vfr1", tla.pipes.MTE1, tla.pipes.MTE2)
        abload0 = tla.flag("mxt_abld0", tla.pipes.MTE1, tla.pipes.CUBE)
        abload1 = tla.flag("mxt_abld1", tla.pipes.MTE1, tla.pipes.CUBE)
        abfree0 = tla.flag("mxt_abfr0", tla.pipes.CUBE, tla.pipes.MTE1)
        abfree1 = tla.flag("mxt_abfr1", tla.pipes.CUBE, tla.pipes.MTE1)
        sready_l0c0 = tla.flag("mxt_sr0", tla.pipes.CUBE, tla.pipes.FIX)
        sready_l0c1 = tla.flag("mxt_sr1", tla.pipes.CUBE, tla.pipes.FIX)
        sfree_l0c0 = tla.flag("mxt_sf0", tla.pipes.FIX, tla.pipes.CUBE)
        sfree_l0c1 = tla.flag("mxt_sf1", tla.pipes.FIX, tla.pipes.CUBE)
        oready_l0c0 = tla.flag("mxt_or0", tla.pipes.CUBE, tla.pipes.FIX)
        oready_l0c1 = tla.flag("mxt_or1", tla.pipes.CUBE, tla.pipes.FIX)
        ofree_l0c0 = tla.flag("mxt_of0", tla.pipes.FIX, tla.pipes.CUBE)
        ofree_l0c1 = tla.flag("mxt_of1", tla.pipes.FIX, tla.pipes.CUBE)

        tla.set_flag(kfree0)
        tla.set_flag(kfree1)
        tla.set_flag(vfree0)
        tla.set_flag(vfree1)
        tla.set_flag(abfree0)
        tla.set_flag(abfree1)
        tla.set_flag(sfree_l0c0)
        tla.set_flag(sfree_l0c1)
        tla.set_flag(ofree_l0c0)
        tla.set_flag(ofree_l0c1)
        tla.cross_core_set_flag(p_free0, tla.pipes.MTE1, aiv_id=0)
        tla.cross_core_set_flag(p_free1, tla.pipes.MTE1, aiv_id=0)

        for task in tla.range(core_id, total_tasks, core_num):
            split_idx = task % num_splits
            rem0 = task // num_splits
            mb_idx = rem0 % m_blocks
            rem1 = rem0 // m_blocks
            kv_h = rem1 % kv_heads
            b_idx = rem1 // kv_heads

            kb_begin = (split_idx * total_kv_blocks) // num_splits
            kb_end = ((split_idx + 1) * total_kv_blocks) // num_splits

            if tla.const_expr(has_window):
                q_min_pos = tla.Int32(0)
                q_max_pos = sq - 1
                if sq > 1:
                    m_s0 = mb_idx * bm
                    m_e0 = m_s0 + bm - 1
                    if m_e0 >= m_total:
                        m_e0 = m_total - 1
                    if m_s0 // sq == m_e0 // sq:
                        q_min_pos = m_s0 % sq
                        q_max_pos = m_e0 % sq
                if tla.const_expr(win_left >= 0):
                    min_c = q_min_pos + sk - sq if tla.const_expr(bottom_right) else q_min_pos
                    lo_kb = (min_c - win_left) // bn
                    if lo_kb > kb_begin:
                        kb_begin = lo_kb
                if tla.const_expr(win_right >= 0):
                    max_c = q_max_pos + sk - sq if tla.const_expr(bottom_right) else q_max_pos
                    hi_kb = (max_c + win_right) // bn + 1
                    if hi_kb < kb_end:
                        kb_end = hi_kb

            if kb_begin < kb_end:
                tla.cross_core_set_flag(q_req, tla.pipes.MTE1, aiv_id=0)
                tla.cross_core_wait_flag(q_done, tla.pipes.MTE1, aiv_id=0)

                k_head_base = b_idx * kv_heads * sk * qk_dim + kv_h * k_head_stride
                ks_head_base = b_idx * kv_heads * sk * qs_grps + kv_h * ks_head_stride
                v_head_base = b_idx * kv_heads * sk * v_dim + kv_h * v_head_stride
                vs_head_base = b_idx * kv_heads * vs_pairs * v_dim * 2 + kv_h * vs_head_stride

                # Prefetch K[kb_begin] and V[kb_begin]
                tla.wait_flag(kfree0)
                _mx_load_k_t(
                    k,
                    ks,
                    k_head_base + kb_begin * bn * k_seq_stride,
                    ks_head_base + kb_begin * bn * ks_seq_stride,
                    k_seq_stride,
                    ks_seq_stride,
                    lk0_ptr,
                    lks0_ptr,
                    bn,
                    qk_dim,
                )
                tla.set_flag(kload0)

                tla.wait_flag(vfree0)
                _mx_load_v_t(
                    v,
                    vs,
                    v_head_base + kb_begin * bn * v_seq_stride,
                    vs_head_base + (kb_begin * (bn // 64)) * vs_pair_pitch,
                    v_seq_stride,
                    vs_pair_pitch,
                    lv0_ptr,
                    lvs0_ptr,
                    bn,
                    v_dim,
                )
                tla.set_flag(vload0)

                n_iters = kb_end - kb_begin
                for it in tla.range(n_iters):
                    kb = kb_begin + it
                    slot = it % 2

                    # 1. S^T = K[kb] @ Q^T -> L0C -> UB
                    if slot == 0:
                        tla.wait_flag(kload0)
                        tla.wait_flag(sfree_l0c0)
                        _mx_kq_mmad_t(
                            lk0_ptr,
                            lks0_ptr,
                            lq_ptr,
                            lqs_ptr,
                            la0_ptr,
                            la1_ptr,
                            lb0_ptr,
                            lb1_ptr,
                            ls0_ptr,
                            abfree0,
                            abfree1,
                            abload0,
                            abload1,
                            bm,
                            bn,
                            qk_dim,
                        )
                        tla.set_flag(kfree0)
                        tla.set_flag(sready_l0c0)
                    else:
                        tla.wait_flag(kload1)
                        tla.wait_flag(sfree_l0c1)
                        _mx_kq_mmad_t(
                            lk1_ptr,
                            lks1_ptr,
                            lq_ptr,
                            lqs_ptr,
                            la0_ptr,
                            la1_ptr,
                            lb0_ptr,
                            lb1_ptr,
                            ls1_ptr,
                            abfree0,
                            abfree1,
                            abload0,
                            abload1,
                            bm,
                            bn,
                            qk_dim,
                        )
                        tla.set_flag(kfree1)
                        tla.set_flag(sready_l0c1)

                    # Prefetch K[kb + 1] immediately
                    if it + 1 < n_iters:
                        nkb = kb + 1
                        if slot == 0:
                            tla.wait_flag(kfree1)
                            _mx_load_k_t(
                                k,
                                ks,
                                k_head_base + nkb * bn * k_seq_stride,
                                ks_head_base + nkb * bn * ks_seq_stride,
                                k_seq_stride,
                                ks_seq_stride,
                                lk1_ptr,
                                lks1_ptr,
                                bn,
                                qk_dim,
                            )
                            tla.set_flag(kload1)
                        else:
                            tla.wait_flag(kfree0)
                            _mx_load_k_t(
                                k,
                                ks,
                                k_head_base + nkb * bn * k_seq_stride,
                                ks_head_base + nkb * bn * ks_seq_stride,
                                k_seq_stride,
                                ks_seq_stride,
                                lk0_ptr,
                                lks0_ptr,
                                bn,
                                qk_dim,
                            )
                            tla.set_flag(kload0)

                    # Copy S^T L0C -> UB (NO_SPLIT_VEC_0)
                    if slot == 0:
                        tla.wait_flag(sready_l0c0)
                        tla.cross_core_wait_flag(s_free0, tla.pipes.FIX, aiv_id=0)
                        l0_s0 = tla.make_tensor(
                            ls0_ptr,
                            tla.make_layout_with_tag((bn, bm), tla.Float32, tla.arch.L0Clayout),
                        )
                        ub_s0 = tla.make_tensor(
                            us0_ptr, tla.make_layout(tla.make_shape(bn, bm), tla.make_stride(bm, 1))
                        )
                        tla.copy(ub_s0, l0_s0, tla.params.CopyL0C2DstParams(l0c2ub_mode=l0c_mode))
                        tla.set_flag(sfree_l0c0)
                        tla.cross_core_set_flag(s_ready0, tla.pipes.FIX, aiv_id=0)
                    else:
                        tla.wait_flag(sready_l0c1)
                        tla.cross_core_wait_flag(s_free1, tla.pipes.FIX, aiv_id=0)
                        l0_s1 = tla.make_tensor(
                            ls1_ptr,
                            tla.make_layout_with_tag((bn, bm), tla.Float32, tla.arch.L0Clayout),
                        )
                        ub_s1 = tla.make_tensor(
                            us1_ptr, tla.make_layout(tla.make_shape(bn, bm), tla.make_stride(bm, 1))
                        )
                        tla.copy(ub_s1, l0_s1, tla.params.CopyL0C2DstParams(l0c2ub_mode=l0c_mode))
                        tla.set_flag(sfree_l0c1)
                        tla.cross_core_set_flag(s_ready1, tla.pipes.FIX, aiv_id=0)

                    # 2. Wait P^T[kb] + V[kb], compute O^T = V^T @ P^T
                    if slot == 0:
                        tla.wait_flag(vload0)
                        tla.cross_core_wait_flag(p_ready0, tla.pipes.MTE1, aiv_id=0)
                    else:
                        tla.wait_flag(vload1)
                        tla.cross_core_wait_flag(p_ready1, tla.pipes.MTE1, aiv_id=0)

                    for vc_idx in tla.range_constexpr(n_v_chunks):
                        v_cols = v_chunks[vc_idx]
                        v_off = v_chunk_offs[vc_idx]
                        if tla.const_expr(vc_idx % 2 == 0):
                            tla.wait_flag(ofree_l0c0)
                            if slot == 0:
                                _mx_vp_mmad_chunk_t(
                                    lv0_ptr,
                                    lvs0_ptr,
                                    lp0_ptr,
                                    lps0_ptr,
                                    la0_ptr,
                                    lb0_ptr,
                                    lo0_ptr,
                                    abfree0,
                                    abload0,
                                    bm,
                                    bn,
                                    v_cols,
                                    v_off,
                                    vc_idx,
                                )
                            else:
                                _mx_vp_mmad_chunk_t(
                                    lv1_ptr,
                                    lvs1_ptr,
                                    lp1_ptr,
                                    lps1_ptr,
                                    la0_ptr,
                                    lb0_ptr,
                                    lo0_ptr,
                                    abfree0,
                                    abload0,
                                    bm,
                                    bn,
                                    v_cols,
                                    v_off,
                                    vc_idx,
                                )
                            tla.set_flag(oready_l0c0)
                        else:
                            tla.wait_flag(ofree_l0c1)
                            if slot == 0:
                                _mx_vp_mmad_chunk_t(
                                    lv0_ptr,
                                    lvs0_ptr,
                                    lp0_ptr,
                                    lps0_ptr,
                                    la1_ptr,
                                    lb1_ptr,
                                    lo1_ptr,
                                    abfree1,
                                    abload1,
                                    bm,
                                    bn,
                                    v_cols,
                                    v_off,
                                    vc_idx,
                                )
                            else:
                                _mx_vp_mmad_chunk_t(
                                    lv1_ptr,
                                    lvs1_ptr,
                                    lp1_ptr,
                                    lps1_ptr,
                                    la1_ptr,
                                    lb1_ptr,
                                    lo1_ptr,
                                    abfree1,
                                    abload1,
                                    bm,
                                    bn,
                                    v_cols,
                                    v_off,
                                    vc_idx,
                                )
                            tla.set_flag(oready_l0c1)

                    if slot == 0:
                        tla.set_flag(vfree0)
                        tla.cross_core_set_flag(p_free0, tla.pipes.MTE1, aiv_id=0)
                    else:
                        tla.set_flag(vfree1)
                        tla.cross_core_set_flag(p_free1, tla.pipes.MTE1, aiv_id=0)

                    # Prefetch V[kb + 1] BEFORE FIX(O) so MTE2 overlaps with Vector accumulation
                    if it + 1 < n_iters:
                        nkb_v = kb + 1
                        if slot == 0:
                            tla.wait_flag(vfree1)
                            _mx_load_v_t(
                                v,
                                vs,
                                v_head_base + nkb_v * bn * v_seq_stride,
                                vs_head_base + (nkb_v * (bn // 64)) * vs_pair_pitch,
                                v_seq_stride,
                                vs_pair_pitch,
                                lv1_ptr,
                                lvs1_ptr,
                                bn,
                                v_dim,
                            )
                            tla.set_flag(vload1)
                        else:
                            tla.wait_flag(vfree0)
                            _mx_load_v_t(
                                v,
                                vs,
                                v_head_base + nkb_v * bn * v_seq_stride,
                                vs_head_base + (nkb_v * (bn // 64)) * vs_pair_pitch,
                                v_seq_stride,
                                vs_pair_pitch,
                                lv0_ptr,
                                lvs0_ptr,
                                bn,
                                v_dim,
                            )
                            tla.set_flag(vload0)

                    # Copy O^T chunks L0C -> UB
                    for vc_idx2 in tla.range_constexpr(n_v_chunks):
                        v_cols2 = v_chunks[vc_idx2]
                        if tla.const_expr(vc_idx2 % 2 == 0):
                            tla.wait_flag(oready_l0c0)
                            tla.cross_core_wait_flag(o_free0, tla.pipes.FIX, aiv_id=0)
                            l0_o0 = tla.make_tensor(
                                lo0_ptr,
                                tla.make_layout_with_tag(
                                    (v_cols2, bm), tla.Float32, tla.arch.L0Clayout
                                ),
                            )
                            ub_o0 = tla.make_tensor(
                                uo_ptr,
                                tla.make_layout(
                                    tla.make_shape(v_cols2, bm), tla.make_stride(bm, 1)
                                ),
                            )
                            tla.copy(
                                ub_o0, l0_o0, tla.params.CopyL0C2DstParams(l0c2ub_mode=l0c_mode)
                            )
                            tla.set_flag(ofree_l0c0)
                            tla.cross_core_set_flag(o_ready0, tla.pipes.FIX, aiv_id=0)
                        else:
                            tla.wait_flag(oready_l0c1)
                            tla.cross_core_wait_flag(o_free1, tla.pipes.FIX, aiv_id=0)
                            l0_o1 = tla.make_tensor(
                                lo1_ptr,
                                tla.make_layout_with_tag(
                                    (v_cols2, bm), tla.Float32, tla.arch.L0Clayout
                                ),
                            )
                            ub_o1 = tla.make_tensor(
                                uo_ptr,
                                tla.make_layout(
                                    tla.make_shape(v_cols2, bm), tla.make_stride(bm, 1)
                                ),
                            )
                            tla.copy(
                                ub_o1, l0_o1, tla.params.CopyL0C2DstParams(l0c2ub_mode=l0c_mode)
                            )
                            tla.set_flag(ofree_l0c1)
                            tla.cross_core_set_flag(o_ready1, tla.pipes.FIX, aiv_id=0)

        tla.wait_flag(kfree0)
        tla.wait_flag(kfree1)
        tla.wait_flag(vfree0)
        tla.wait_flag(vfree1)
        tla.wait_flag(abfree0)
        tla.wait_flag(abfree1)
        tla.wait_flag(sfree_l0c0)
        tla.wait_flag(sfree_l0c1)
        tla.wait_flag(ofree_l0c0)
        tla.wait_flag(ofree_l0c1)
        tla.cross_core_wait_flag(s_free0, tla.pipes.FIX, aiv_id=0)
        tla.cross_core_wait_flag(s_free1, tla.pipes.FIX, aiv_id=0)
        tla.cross_core_wait_flag(o_free0, tla.pipes.FIX, aiv_id=0)
        tla.cross_core_wait_flag(o_free1, tla.pipes.FIX, aiv_id=0)
        tla.pipe_barrier(tla.pipes.ALL)

    with tla.vector():
        if tla.arch.sub_block_idx() == 0:
            v_to_mte3 = tla.flag("mxt_vm3", tla.pipes.VECTOR, tla.pipes.MTE3)
            mte3_to_v = tla.flag("mxt_m3v", tla.pipes.MTE3, tla.pipes.VECTOR)
            tla.set_flag(mte3_to_v)
            tla.cross_core_set_flag(s_free0, tla.pipes.VECTOR, aiv_id=0)
            tla.cross_core_set_flag(s_free1, tla.pipes.VECTOR, aiv_id=0)
            tla.cross_core_set_flag(o_free0, tla.pipes.VECTOR, aiv_id=0)
            tla.cross_core_set_flag(o_free1, tla.pipes.VECTOR, aiv_id=0)

            for task in tla.range(core_id, total_tasks, core_num):
                split_idx = task % num_splits
                rem0 = task // num_splits
                mb_idx = rem0 % m_blocks
                rem1 = rem0 // m_blocks
                kv_h = rem1 % kv_heads
                b_idx = rem1 // kv_heads

                m_start = mb_idx * bm
                valid_m = m_total - m_start
                if valid_m > bm:
                    valid_m = bm

                kb_begin = (split_idx * total_kv_blocks) // num_splits
                kb_end = ((split_idx + 1) * total_kv_blocks) // num_splits

                if tla.const_expr(has_window):
                    q_min_pos = tla.Int32(0)
                    q_max_pos = sq - 1
                    if sq > 1:
                        m_e0 = m_start + valid_m - 1
                        if m_start // sq == m_e0 // sq:
                            q_min_pos = m_start % sq
                            q_max_pos = m_e0 % sq
                    if tla.const_expr(win_left >= 0):
                        min_c = q_min_pos + sk - sq if tla.const_expr(bottom_right) else q_min_pos
                        lo_kb = (min_c - win_left) // bn
                        if lo_kb > kb_begin:
                            kb_begin = lo_kb
                    if tla.const_expr(win_right >= 0):
                        max_c = q_max_pos + sk - sq if tla.const_expr(bottom_right) else q_max_pos
                        hi_kb = (max_c + win_right) // bn + 1
                        if hi_kb < kb_end:
                            kb_end = hi_kb

                if kb_begin >= kb_end:
                    # Empty range: zero output and -inf LSE
                    uacc_z = tla.make_tensor(
                        uacc_ptr, tla.make_layout(tla.make_shape(v_dim * bm), tla.make_stride(1))
                    )
                    um_z = tla.make_tensor(
                        um_ptr,
                        tla.make_layout(
                            tla.make_shape(64), tla.make_stride(1), layoutTag=tla.arch.VectorLayout
                        ),
                    )
                    ul_z = tla.make_tensor(
                        ul_ptr,
                        tla.make_layout(
                            tla.make_shape(64), tla.make_stride(1), layoutTag=tla.arch.VectorLayout
                        ),
                    )
                    with tla.vec.func(mode="simd"):
                        zf = tla.full(0.0, dtype=tla.Float32)
                        nf = tla.full(float("-inf"), dtype=tla.Float32)
                        um_z.store(nf)
                        ul_z.store(zf)
                        for zv in tla.range((v_dim * bm) // 64):
                            tla.tile_view(uacc_z, tla.make_shape(64), tla.make_coord(zv)).store(zf)
                        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
                else:
                    # Stage Q & Q_scale into L1
                    tla.cross_core_wait_flag(q_req, tla.pipes.MTE3, aiv_id=0)
                    q_base = b_idx * q_heads * sq * qk_dim + kv_h * g * q_head_stride
                    qs_base = b_idx * q_heads * sq * qs_grps + kv_h * g * qs_head_stride
                    _mx_stage_q_to_l1_t(
                        q,
                        qs,
                        q_base,
                        qs_base,
                        q_seq_stride,
                        q_head_stride,
                        qs_seq_stride,
                        qs_head_stride,
                        m_start,
                        valid_m,
                        sq,
                        ustage_ptr,
                        uqs_raw_ptr,
                        uqs_nn_ptr,
                        lq_ptr,
                        lqs_ptr,
                        bm,
                        qk_dim,
                        seq_major_q,
                    )
                    tla.cross_core_set_flag(q_done, tla.pipes.MTE3, aiv_id=0)
                    _mx_fill_ub_u8(ups_ptr, 512, 127)
                    if tla.const_expr(has_window):
                        ucenter_flat = tla.make_tensor(
                            ucenter_ptr, tla.make_layout(tla.make_shape(64), tla.make_stride(1))
                        )
                        for wc in tla.range(32):
                            s_w = (m_start + wc) % sq
                            c_w = s_w + sk - sq if tla.const_expr(bottom_right) else s_w
                            ucenter_flat[wc] = c_w
                            ucenter_flat[32 + wc] = c_w
                    tla.pipe_barrier(tla.pipes.ALL)

                    um_init = tla.make_tensor(
                        um_ptr,
                        tla.make_layout(
                            tla.make_shape(64), tla.make_stride(1), layoutTag=tla.arch.VectorLayout
                        ),
                    )
                    ul_init = tla.make_tensor(
                        ul_ptr,
                        tla.make_layout(
                            tla.make_shape(64), tla.make_stride(1), layoutTag=tla.arch.VectorLayout
                        ),
                    )
                    with tla.vec.func(mode="simd"):
                        um_init.store(tla.full(float("-inf"), dtype=tla.Float32))
                        ul_init.store(tla.full(0.0, dtype=tla.Float32))
                        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)

                    n_iters = kb_end - kb_begin
                    for it in tla.range(n_iters):
                        kb = kb_begin + it
                        slot = it % 2
                        kv_start = kb * bn
                        first_blk = it == 0

                        if slot == 0:
                            tla.cross_core_wait_flag(s_ready0, tla.pipes.VECTOR, aiv_id=0)
                            tla.wait_flag(mte3_to_v)
                            _mx_dec_softmax_quant_t(
                                us0_ptr,
                                up_ptr,
                                ups_ptr,
                                up_tmp_ptr,
                                um_ptr,
                                ul_ptr,
                                ualpha_ptr,
                                utmp_ptr,
                                ucenter_ptr,
                                scale,
                                kv_start,
                                bm,
                                bn,
                                implicit_window,
                            )
                            tla.set_flag(v_to_mte3)
                            tla.cross_core_set_flag(s_free0, tla.pipes.VECTOR, aiv_id=0)

                            tla.cross_core_wait_flag(p_free0, tla.pipes.MTE3, aiv_id=0)
                            tla.wait_flag(v_to_mte3)
                            # Single linear copy of FP8 P^T [256, 32] -> L1 zN (256, 32)
                            tla.copy(
                                tla.make_tensor(
                                    tla.recast_ptr(lp0_ptr, dtype=tla.Float16),
                                    tla.make_layout_with_tag((bn, bm // 2), tla.Float16, tla.arch.zN),
                                ),
                                tla.make_tensor(
                                    tla.recast_ptr(up_ptr, dtype=tla.Float16),
                                    tla.make_layout(
                                        tla.make_shape(bn, bm // 2), tla.make_stride(bm // 2, 1)
                                    ),
                                ),
                            )
                            tla.copy(
                                tla.make_tensor(
                                    tla.recast_ptr(lps0_ptr, dtype=tla.Float16),
                                    tla.make_layout_with_tag((16, 16), tla.Float16, tla.arch.zN),
                                ),
                                tla.make_tensor(
                                    tla.recast_ptr(ups_ptr, dtype=tla.Float16),
                                    tla.make_layout(tla.make_shape(16, 16), tla.make_stride(16, 1)),
                                ),
                            )
                            tla.set_flag(mte3_to_v)
                            tla.cross_core_set_flag(p_ready0, tla.pipes.MTE3, aiv_id=0)
                        else:
                            tla.cross_core_wait_flag(s_ready1, tla.pipes.VECTOR, aiv_id=0)
                            tla.wait_flag(mte3_to_v)
                            _mx_dec_softmax_quant_t(
                                us1_ptr,
                                up_ptr,
                                ups_ptr,
                                up_tmp_ptr,
                                um_ptr,
                                ul_ptr,
                                ualpha_ptr,
                                utmp_ptr,
                                ucenter_ptr,
                                scale,
                                kv_start,
                                bm,
                                bn,
                                implicit_window,
                            )
                            tla.set_flag(v_to_mte3)
                            tla.cross_core_set_flag(s_free1, tla.pipes.VECTOR, aiv_id=0)

                            tla.cross_core_wait_flag(p_free1, tla.pipes.MTE3, aiv_id=0)
                            tla.wait_flag(v_to_mte3)
                            tla.copy(
                                tla.make_tensor(
                                    tla.recast_ptr(lp1_ptr, dtype=tla.Float16),
                                    tla.make_layout_with_tag((bn, bm // 2), tla.Float16, tla.arch.zN),
                                ),
                                tla.make_tensor(
                                    tla.recast_ptr(up_ptr, dtype=tla.Float16),
                                    tla.make_layout(
                                        tla.make_shape(bn, bm // 2), tla.make_stride(bm // 2, 1)
                                    ),
                                ),
                            )
                            tla.copy(
                                tla.make_tensor(
                                    tla.recast_ptr(lps1_ptr, dtype=tla.Float16),
                                    tla.make_layout_with_tag((16, 16), tla.Float16, tla.arch.zN),
                                ),
                                tla.make_tensor(
                                    tla.recast_ptr(ups_ptr, dtype=tla.Float16),
                                    tla.make_layout(tla.make_shape(16, 16), tla.make_stride(16, 1)),
                                ),
                            )
                            tla.set_flag(mte3_to_v)
                            tla.cross_core_set_flag(p_ready1, tla.pipes.MTE3, aiv_id=0)

                        # Accumulate O^T chunks [v_cols, 32] (100% vectorized, zero broadcasts!)
                        for vc_idx3 in tla.range_constexpr(n_v_chunks):
                            v_cols3 = v_chunks[vc_idx3]
                            v_off3 = v_chunk_offs[vc_idx3]
                            if tla.const_expr(vc_idx3 % 2 == 0):
                                tla.cross_core_wait_flag(o_ready0, tla.pipes.VECTOR, aiv_id=0)
                            else:
                                tla.cross_core_wait_flag(o_ready1, tla.pipes.VECTOR, aiv_id=0)

                            uacc_c = tla.make_tensor(
                                uacc_ptr + v_off3 * bm,
                                tla.make_layout(tla.make_shape(v_cols3 * bm), tla.make_stride(1)),
                            )
                            uo_c = tla.make_tensor(
                                uo_ptr,
                                tla.make_layout(tla.make_shape(v_cols3 * bm), tla.make_stride(1)),
                            )
                            ualpha_v = tla.make_tensor(
                                ualpha_ptr,
                                tla.make_layout(
                                    tla.make_shape(64),
                                    tla.make_stride(1),
                                    layoutTag=tla.arch.VectorLayout,
                                ),
                            )
                            with tla.vec.func(mode="simd"):
                                av = ualpha_v.load()
                                if first_blk:
                                    for oi1 in tla.range((v_cols3 * bm) // 64):
                                        ov1 = tla.tile_view(
                                            uo_c, tla.make_shape(64), tla.make_coord(oi1)
                                        ).load()
                                        tla.tile_view(
                                            uacc_c, tla.make_shape(64), tla.make_coord(oi1)
                                        ).store(ov1)
                                else:
                                    for oi2 in tla.range((v_cols3 * bm) // 64):
                                        ov2 = tla.tile_view(
                                            uo_c, tla.make_shape(64), tla.make_coord(oi2)
                                        ).load()
                                        ac2 = tla.tile_view(
                                            uacc_c, tla.make_shape(64), tla.make_coord(oi2)
                                        ).load()
                                        tla.tile_view(
                                            uacc_c, tla.make_shape(64), tla.make_coord(oi2)
                                        ).store(ac2 * av + ov2)
                                tla.local_mem_bar(
                                    tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD
                                )

                            if tla.const_expr(vc_idx3 % 2 == 0):
                                tla.cross_core_set_flag(o_free0, tla.pipes.VECTOR, aiv_id=0)
                            else:
                                tla.cross_core_set_flag(o_free1, tla.pipes.VECTOR, aiv_id=0)

                # Epilogue (once per task): normalize O^T [v_dim, 32], compute LSE,
                # SIMD-gather transpose into us0_ptr [bm, v_dim], and bulk-store to GM!
                # Wait for cube to finish draining before reusing us0_ptr (cube only touches us0 after q_req).
                um_e = tla.make_tensor(
                    um_ptr,
                    tla.make_layout(
                        tla.make_shape(64), tla.make_stride(1), layoutTag=tla.arch.VectorLayout
                    ),
                )
                ul_e = tla.make_tensor(
                    ul_ptr,
                    tla.make_layout(
                        tla.make_shape(64), tla.make_stride(1), layoutTag=tla.arch.VectorLayout
                    ),
                )
                ulse_e = tla.make_tensor(
                    ulse_ptr,
                    tla.make_layout(
                        tla.make_shape(64), tla.make_stride(1), layoutTag=tla.arch.VectorLayout
                    ),
                )
                uacc_all = tla.make_tensor(
                    uacc_ptr, tla.make_layout(tla.make_shape(v_dim * bm), tla.make_stride(1))
                )
                uacc_g0 = tla.make_tensor(
                    uacc_ptr, tla.make_layout(tla.make_shape(64), tla.make_stride(1))
                )
                uacc_g1 = tla.make_tensor(
                    uacc_ptr + 64 * bm, tla.make_layout(tla.make_shape(64), tla.make_stride(1))
                )
                uacc_g2 = tla.make_tensor(
                    uacc_ptr + 128 * bm, tla.make_layout(tla.make_shape(64), tla.make_stride(1))
                )
                uacc_g3 = tla.make_tensor(
                    uacc_ptr + 192 * bm, tla.make_layout(tla.make_shape(64), tla.make_stride(1))
                )
                uacc_chunks = (uacc_g0, uacc_g1, uacc_g2, uacc_g3)
                uout_all_f32 = tla.make_tensor(
                    us0_ptr, tla.make_layout(tla.make_shape(bm, v_dim), tla.make_stride(v_dim, 1))
                )
                uout_all_bf16 = tla.make_tensor(
                    tla.recast_ptr(us0_ptr, dtype=out_dtype),
                    tla.make_layout(tla.make_shape(bm, v_dim), tla.make_stride(v_dim, 1)),
                )
                n_v_vecs = v_dim // 64
                with tla.vec.func(mode="simd"):
                    mv = um_e.load()
                    lv = ul_e.load()
                    zf_e = tla.full(0.0, dtype=tla.Float32)
                    nf_e = tla.full(float("-inf"), dtype=tla.Float32)
                    one_e = tla.full(1.0, dtype=tla.Float32)
                    valid_l = tla.cmp(lv, zf_e, mode="gt")
                    inv_l = tla.where(valid_l, one_e / tla.where(valid_l, lv, one_e), zf_e)
                    lse_v = tla.where(valid_l, mv + tla.log(tla.where(valid_l, lv, one_e)), nf_e)
                    ulse_e.store(lse_v)
                    for ne_i in tla.range((v_dim * bm) // 64):
                        av_e = tla.tile_view(uacc_all, tla.make_shape(64), tla.make_coord(ne_i)).load()
                        tla.tile_view(uacc_all, tla.make_shape(64), tla.make_coord(ne_i)).store(
                            av_e * inv_l
                        )
                    tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)

                    # Vectorized transpose O^T [v_dim, 32] -> O [valid_m, v_dim] via tla.gather!
                    base_idx = tla.arange(0, dtype=tla.Int32) * tla.full(bm, dtype=tla.Int32)
                    mask_bf = tla.create_mask(pattern=tla.mask.ALL, dtype=out_dtype)
                    for rr_w in tla.range(valid_m):
                        idx_r = base_idx + rr_w
                        for ci in tla.range_constexpr(n_v_vecs):
                            vf = tla.gather(uacc_chunks[ci], idx_r)
                            if tla.const_expr(split_kv):
                                tla.tile_view(
                                    uout_all_f32, tla.make_shape(1, 64), tla.make_coord(rr_w, ci)
                                ).store(vf)
                            else:
                                vb = vf.to(
                                    out_dtype,
                                    tla.params.CastParams(
                                        sat_mode=tla.params.SatMode.NOSAT,
                                        round_mode=tla.params.RoundMode.CAST_ROUND,
                                        reg_slot=tla.params.RegSlot.ZERO,
                                    ),
                                )
                                tla.tile_view(
                                    uout_all_bf16, tla.make_shape(1, 64), tla.make_coord(rr_w, ci)
                                ).store(
                                    vb,
                                    tla.params.NormalStoreParams(
                                        store_dist=tla.params.StoreDist.DIST_PACK_B32
                                    ),
                                    mask=mask_bf,
                                )
                    tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)

                tla.set_flag(v_to_mte3)
                tla.wait_flag(v_to_mte3)

                if valid_m > 0:
                    ulse_1d = tla.make_tensor(
                        ulse_ptr, tla.make_layout(tla.make_shape(64), tla.make_stride(1))
                    )
                    if tla.const_expr(split_kv):
                        # o_part: [B, num_splits, Hq, Sq, v_dim], lse_part: [B, num_splits, Hq, Sq]
                        p_base = ((b_idx * num_splits + split_idx) * q_heads + kv_h * g) * sq + m_start
                        gm_o_sp = tla.make_tensor(
                            out.ptr + p_base * v_dim,
                            tla.make_layout(tla.make_shape(valid_m, v_dim), tla.make_stride(v_dim, 1)),
                        )
                        tla.copy(
                            gm_o_sp,
                            tla.tile_view(
                                uout_all_f32, tla.make_shape(valid_m, v_dim), tla.make_coord(0, 0)
                            ),
                        )
                        gm_l_sp = tla.make_tensor(
                            lse.ptr + p_base,
                            tla.make_layout(tla.make_shape(valid_m), tla.make_stride(1)),
                        )
                        tla.copy(
                            gm_l_sp,
                            tla.tile_view(ulse_1d, tla.make_shape(valid_m), tla.make_coord(0)),
                        )
                    else:
                        # lse: [B, Hq, Sq] is always contiguous across m_start..m_start+valid_m-1
                        l_base = (b_idx * q_heads + kv_h * g) * sq + m_start
                        gm_l = tla.make_tensor(
                            lse.ptr + l_base,
                            tla.make_layout(tla.make_shape(valid_m), tla.make_stride(1)),
                        )
                        tla.copy(
                            gm_l,
                            tla.tile_view(ulse_1d, tla.make_shape(valid_m), tla.make_coord(0)),
                        )
                        if sq == 1:
                            o_base = b_idx * q_heads * v_dim + (kv_h * g + m_start) * out_head_stride
                            gm_o = tla.make_tensor(
                                out.ptr + o_base,
                                tla.make_layout(
                                    tla.make_shape(valid_m, v_dim), tla.make_stride(out_head_stride, 1)
                                ),
                            )
                            tla.copy(
                                gm_o,
                                tla.tile_view(
                                    uout_all_bf16, tla.make_shape(valid_m, v_dim), tla.make_coord(0, 0)
                                ),
                            )
                        else:
                            if tla.const_expr(not seq_major_q):
                                o_base = (b_idx * q_heads * sq + kv_h * g * sq + m_start) * v_dim
                                gm_o = tla.make_tensor(
                                    out.ptr + o_base,
                                    tla.make_layout(
                                        tla.make_shape(valid_m, v_dim), tla.make_stride(v_dim, 1)
                                    ),
                                )
                                tla.copy(
                                    gm_o,
                                    tla.tile_view(
                                        uout_all_bf16,
                                        tla.make_shape(valid_m, v_dim),
                                        tla.make_coord(0, 0),
                                    ),
                                )
                            else:
                                for rr_w in tla.range(valid_m):
                                    pidx_w = m_start + rr_w
                                    g_idx_w = pidx_w // sq
                                    s_idx_w = pidx_w % sq
                                    h_idx_w = kv_h * g + g_idx_w
                                    o_off_f = (
                                        b_idx * q_heads * sq * v_dim
                                        + s_idx_w * out_seq_stride
                                        + h_idx_w * out_head_stride
                                    )
                                    gm_o_f = tla.make_tensor(
                                        out.ptr + o_off_f,
                                        tla.make_layout(
                                            tla.make_shape(1, v_dim), tla.make_stride(v_dim, 1)
                                        ),
                                    )
                                    tla.copy(
                                        gm_o_f,
                                        tla.tile_view(
                                            uout_all_bf16,
                                            tla.make_shape(1, v_dim),
                                            tla.make_coord(rr_w, 0),
                                        ),
                                    )
                tla.pipe_barrier(tla.pipes.ALL)

            tla.wait_flag(mte3_to_v)
            tla.cross_core_wait_flag(p_free0, tla.pipes.MTE3, aiv_id=0)
            tla.cross_core_wait_flag(p_free1, tla.pipes.MTE3, aiv_id=0)
            tla.pipe_barrier(tla.pipes.ALL)
