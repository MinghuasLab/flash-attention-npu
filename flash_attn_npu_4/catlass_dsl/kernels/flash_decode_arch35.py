# Copyright (c) 2026, Huawei Technologies Co., Ltd.

"""Dedicated Decode / small-Sq FlashAttention kernels for Ascend 950 (arch35).

Designed per CATLASS DSL template-partition guidelines:
- Packs GQA query heads sharing the same KV head (M = G * Sq) into a compact
  BM tile (16 or 32) so K/V are streamed once from HBM instead of G times.
- Uses large BN (256 for D <= 128, 128 for D > 128) with L1 double-buffered
  K/V prefetching overlapped with QK/Softmax/PV/Rescale.
- Uses NO_SPLIT_VEC_0 when BM=16 (zero wasted work on AIV1) and SPLIT_M when
  BM=32 (16 rows per AIV).
- Supports FlashDecode Split-KV with a lightweight vector combine kernel to
  saturate all 28 Cube cores and eliminate wave quantization tails.
"""

import catlass.tla as tla
from .common import chunk_offsets, head_dim_chunks


@tla.jit
def _dec_cset(flag, pipe: tla.Constexpr, split_m: tla.Constexpr):
    tla.cross_core_set_flag(flag, pipe, aiv_id=0)
    if tla.const_expr(split_m):
        tla.cross_core_set_flag(flag, pipe, aiv_id=1)


@tla.jit
def _dec_cwait(flag, pipe: tla.Constexpr, split_m: tla.Constexpr):
    tla.cross_core_wait_flag(flag, pipe, aiv_id=0)
    if tla.const_expr(split_m):
        tla.cross_core_wait_flag(flag, pipe, aiv_id=1)


@tla.jit
def _dec_vset(flag, pipe: tla.Constexpr, split_m: tla.Constexpr):
    if tla.const_expr(split_m):
        if tla.arch.sub_block_idx() == 0:
            tla.cross_core_set_flag(flag, pipe, aiv_id=0)
        else:
            tla.cross_core_set_flag(flag, pipe, aiv_id=1)
    else:
        tla.cross_core_set_flag(flag, pipe, aiv_id=0)


@tla.jit
def _dec_vwait(flag, pipe: tla.Constexpr, split_m: tla.Constexpr):
    if tla.const_expr(split_m):
        if tla.arch.sub_block_idx() == 0:
            tla.cross_core_wait_flag(flag, pipe, aiv_id=0)
        else:
            tla.cross_core_wait_flag(flag, pipe, aiv_id=1)
    else:
        tla.cross_core_wait_flag(flag, pipe, aiv_id=0)


@tla.jit
def _dec_stage_q_to_l1(
    q,
    qbase,
    q_seq_stride,
    q_head_stride,
    q_heads_per_kv,
    m_start,
    valid_m,
    sq,
    ustage_ptr,
    lq_ptr,
    bm: tla.Constexpr,
    qk_dim: tla.Constexpr,
    seq_major_q: tla.Constexpr,
    zero_flag,
    load_flag,
    store_flag,
):
    """Stage packed [valid_m, qk_dim] query rows into zero-padded [bm, qk_dim] L1 zN.

    Row index r in [0, valid_m) maps to logical (g_idx, s_idx) where:
      packed_idx = m_start + r
      g_idx = packed_idx // sq   (relative head inside KV group)
      s_idx = packed_idx % sq    (query sequence position)
    When sq == 1, rows are contiguous in both BSND and BNSD layouts.
    """
    dtype = q.ptr.dtype
    chunks = head_dim_chunks(qk_dim)
    offs = chunk_offsets(chunks)
    for c_idx in tla.range_constexpr(len(chunks)):
        cols = chunks[c_idx]
        off = offs[c_idx]
        zero_vecs = (bm * cols) // 128
        ub_zero = tla.make_tensor(
            ustage_ptr,
            tla.make_layout(tla.make_shape(zero_vecs, 128), tla.make_stride(128, 1)),
        )
        with tla.vec.func(mode="simd"):
            z = tla.full(0.0, dtype=dtype)
            for rr_z in tla.range(zero_vecs):
                tla.tile_view(ub_zero, tla.make_shape(1, 128), tla.make_coord(rr_z, 0)).store(z)
        tla.set_flag(zero_flag)
        tla.wait_flag(zero_flag)
        ub = tla.make_tensor(
            ustage_ptr, tla.make_layout(tla.make_shape(bm, cols), tla.make_stride(cols, 1))
        )
        if valid_m > 0:
            if sq == 1:
                gm = tla.make_tensor(
                    q.ptr + qbase + m_start * q_head_stride + off,
                    tla.make_layout(
                        tla.make_shape(valid_m, cols), tla.make_stride(q_head_stride, 1)
                    ),
                )
                ub_v = tla.tile_view(ub, tla.make_shape(valid_m, cols), tla.make_coord(0, 0))
                tla.copy(ub_v, gm)
            else:
                if tla.const_expr(not seq_major_q):
                    # BNSD: (g, s) is contiguous with stride qk_dim
                    gm = tla.make_tensor(
                        q.ptr + qbase + m_start * qk_dim + off,
                        tla.make_layout(
                            tla.make_shape(valid_m, cols), tla.make_stride(qk_dim, 1)
                        ),
                    )
                    ub_v = tla.tile_view(ub, tla.make_shape(valid_m, cols), tla.make_coord(0, 0))
                    tla.copy(ub_v, gm)
                else:
                    # BSND with sq > 1: copy row by row (valid_m <= 32, once per task)
                    for rr_q in tla.range(valid_m):
                        pidx = m_start + rr_q
                        g_idx = pidx // sq
                        s_idx = pidx % sq
                        gm_row = tla.make_tensor(
                            q.ptr + qbase + s_idx * q_seq_stride + g_idx * q_head_stride + off,
                            tla.make_layout(tla.make_shape(1, cols), tla.make_stride(cols, 1)),
                        )
                        ub_row = tla.tile_view(ub, tla.make_shape(1, cols), tla.make_coord(rr_q, 0))
                        tla.copy(ub_row, gm_row)
        tla.set_flag(load_flag)
        tla.wait_flag(load_flag)
        tla.set_flag(store_flag)
        tla.wait_flag(store_flag)
        l1_ref = tla.make_tensor(
            lq_ptr + off * bm,
            tla.make_layout(tla.make_shape(bm, cols), tla.make_stride(cols, 1)),
        )
        l1_dst = tla.make_tensor_like(lq_ptr + off * bm, l1_ref, tla.arch.zN)
        tla.copy(l1_dst, ub)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _dec_stage_kv_tail_to_l1(
    mem,
    base,
    stride,
    valid_rows,
    ustage_ptr,
    l1_ptr,
    bn: tla.Constexpr,
    dim: tla.Constexpr,
    zero_flag,
    load_flag,
    store_flag,
):
    """Stage tail KV block (< bn rows) in 64-row slices into zero-padded [bn, dim] L1 zN."""
    dtype = mem.ptr.dtype
    chunks = head_dim_chunks(dim)
    offs = chunk_offsets(chunks)
    for c_idx in tla.range_constexpr(len(chunks)):
        cols = chunks[c_idx]
        off = offs[c_idx]
        l1_chunk_ptr = l1_ptr + off * bn
        l1_ref = tla.make_tensor(
            l1_chunk_ptr,
            tla.make_layout(tla.make_shape(bn, cols), tla.make_stride(cols, 1)),
        )
        l1_full = tla.make_tensor_like(l1_chunk_ptr, l1_ref, tla.arch.zN)
        zero_vecs = (64 * cols) // 128
        ub_zero = tla.make_tensor(
            ustage_ptr,
            tla.make_layout(tla.make_shape(zero_vecs, 128), tla.make_stride(128, 1)),
        )
        ub_64 = tla.make_tensor(
            ustage_ptr, tla.make_layout(tla.make_shape(64, cols), tla.make_stride(cols, 1))
        )
        for seg in tla.range_constexpr(bn // 64):
            with tla.vec.func(mode="simd"):
                z = tla.full(0.0, dtype=dtype)
                for rr in tla.range(zero_vecs):
                    tla.tile_view(ub_zero, tla.make_shape(1, 128), tla.make_coord(rr, 0)).store(z)
            tla.set_flag(zero_flag)
            tla.wait_flag(zero_flag)
            seg_start = seg * 64
            rem = valid_rows - seg_start
            cnt = 64 if rem > 64 else (rem if rem > 0 else 0)
            if cnt > 0:
                gm = tla.make_tensor(
                    mem.ptr + base + seg_start * stride + off,
                    tla.make_layout(tla.make_shape(cnt, cols), tla.make_stride(stride, 1)),
                )
                ub_v = tla.tile_view(ub_64, tla.make_shape(cnt, cols), tla.make_coord(0, 0))
                tla.copy(ub_v, gm)
            tla.set_flag(load_flag)
            tla.wait_flag(load_flag)
            tla.set_flag(store_flag)
            tla.wait_flag(store_flag)
            l1_seg = tla.tile_view(l1_full, tla.make_shape(64, cols), tla.make_coord(seg, 0))
            tla.copy(l1_seg, ub_64)
            tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _dec_load_kv_full(
    mem,
    base,
    stride,
    l1_ptr,
    bn: tla.Constexpr,
    dim: tla.Constexpr,
    transpose: tla.Constexpr,
):
    """Direct AIC MTE2 full-block GM -> L1 copy (chunked along dim <= 128)."""
    chunks = head_dim_chunks(dim)
    offs = chunk_offsets(chunks)
    for c_idx in tla.range_constexpr(len(chunks)):
        cols = chunks[c_idx]
        off = offs[c_idx]
        dst_ptr = l1_ptr + off * bn
        if tla.const_expr(transpose):
            gm = tla.make_tensor(
                mem.ptr + base + off,
                tla.make_layout(
                    tla.make_shape(cols, bn),
                    tla.make_stride(1, stride),
                    layoutTag=tla.arch.ColumnMajor,
                ),
            )
            ref = tla.make_tensor(
                dst_ptr,
                tla.make_layout(
                    tla.make_shape(cols, bn),
                    tla.make_stride(1, cols),
                    layoutTag=tla.arch.ColumnMajor,
                ),
            )
            l1_t = tla.make_tensor_like(dst_ptr, ref, tla.arch.nZ)
        else:
            gm = tla.make_tensor(
                mem.ptr + base + off,
                tla.make_layout(tla.make_shape(bn, cols), tla.make_stride(stride, 1)),
            )
            ref = tla.make_tensor(
                dst_ptr,
                tla.make_layout(tla.make_shape(bn, cols), tla.make_stride(cols, 1)),
            )
            l1_t = tla.make_tensor_like(dst_ptr, ref, tla.arch.zN)
        tla.copy(l1_t, gm)


@tla.jit
def _dec_qk_mmad(
    lq_ptr,
    lk_ptr,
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
    """Compute S[bm, bn] = Q[bm, qk_dim] @ K^T[qk_dim, bn] in L0C FP32."""
    # Choose sub-K so L0B slot (sk * bn * 2B) <= 32 KiB (double-buffered <= 64 KiB)
    sk = 64 if tla.const_expr(bn == 256) else 128
    chunks = head_dim_chunks(qk_dim)
    offs = chunk_offsets(chunks)
    s_ref = tla.make_tensor(
        ls_ptr, tla.make_layout(tla.make_shape(bm, bn), tla.make_stride(bn, 1))
    )
    l0_s = tla.make_tensor_like(ls_ptr, s_ref, tla.arch.L0Clayout)
    step = 0
    for c_idx in tla.range_constexpr(len(chunks)):
        cols = chunks[c_idx]
        off = offs[c_idx]
        q_ref = tla.make_tensor(
            lq_ptr + off * bm,
            tla.make_layout(tla.make_shape(bm, cols), tla.make_stride(cols, 1)),
        )
        l1_q = tla.make_tensor_like(lq_ptr + off * bm, q_ref, tla.arch.zN)
        k_ref = tla.make_tensor(
            lk_ptr + off * bn,
            tla.make_layout(
                tla.make_shape(cols, bn),
                tla.make_stride(1, cols),
                layoutTag=tla.arch.ColumnMajor,
            ),
        )
        l1_k = tla.make_tensor_like(lk_ptr + off * bn, k_ref, tla.arch.nZ)
        sub_k = sk if tla.const_expr(cols > sk) else cols
        n_sub = cols // sub_k
        for kk in tla.range_constexpr(n_sub):
            q_sub = tla.tile_view(l1_q, tla.make_shape(bm, sub_k), tla.make_coord(0, kk))
            k_sub = tla.tile_view(l1_k, tla.make_shape(sub_k, bn), tla.make_coord(kk, 0))
            if tla.const_expr(step % 2 == 0):
                tla.wait_flag(abfree0)
                l0_a = tla.make_tensor_like(la0_ptr, q_sub, tla.arch.zN)
                l0_b = tla.make_tensor_like(lb0_ptr, k_sub, tla.arch.nZ)
                tla.copy(l0_a, q_sub)
                tla.copy(l0_b, k_sub)
                tla.set_flag(abload0)
                tla.wait_flag(abload0)
                tla.mmad(l0_s, l0_a, l0_b, init_c=(step == 0))
                tla.set_flag(abfree0)
            else:
                tla.wait_flag(abfree1)
                l0_a = tla.make_tensor_like(la1_ptr, q_sub, tla.arch.zN)
                l0_b = tla.make_tensor_like(lb1_ptr, k_sub, tla.arch.nZ)
                tla.copy(l0_a, q_sub)
                tla.copy(l0_b, k_sub)
                tla.set_flag(abload1)
                tla.wait_flag(abload1)
                tla.mmad(l0_s, l0_a, l0_b, init_c=(step == 0))
                tla.set_flag(abfree1)
            step = step + 1
    return l0_s


@tla.jit
def _dec_pv_mmad(
    lp_ptr,
    lv_ptr,
    la0_ptr,
    la1_ptr,
    lb0_ptr,
    lb1_ptr,
    lo_ptr,
    abfree0,
    abfree1,
    abload0,
    abload1,
    bm: tla.Constexpr,
    bn: tla.Constexpr,
    v_cols: tla.Constexpr,
    v_off: tla.Constexpr,
):
    """Compute O_chunk[bm, v_cols] = P[bm, bn] @ V_chunk[bn, v_cols] in L0C FP32."""
    p_ref = tla.make_tensor(
        lp_ptr, tla.make_layout(tla.make_shape(bm, bn), tla.make_stride(bn, 1))
    )
    l1_p = tla.make_tensor_like(lp_ptr, p_ref, tla.arch.zN)
    v_ref = tla.make_tensor(
        lv_ptr + v_off * bn,
        tla.make_layout(tla.make_shape(bn, v_cols), tla.make_stride(v_cols, 1)),
    )
    l1_v = tla.make_tensor_like(lv_ptr + v_off * bn, v_ref, tla.arch.zN)
    o_ref = tla.make_tensor(
        lo_ptr, tla.make_layout(tla.make_shape(bm, v_cols), tla.make_stride(v_cols, 1))
    )
    l0_o = tla.make_tensor_like(lo_ptr, o_ref, tla.arch.L0Clayout)
    n_sub = bn // 128
    for kk in tla.range_constexpr(n_sub):
        p_sub = tla.tile_view(l1_p, tla.make_shape(bm, 128), tla.make_coord(0, kk))
        v_sub = tla.tile_view(l1_v, tla.make_shape(128, v_cols), tla.make_coord(kk, 0))
        if tla.const_expr(kk % 2 == 0):
            tla.wait_flag(abfree0)
            l0_a = tla.make_tensor_like(la0_ptr, p_sub, tla.arch.zN)
            l0_b = tla.make_tensor_like(lb0_ptr, v_sub, tla.arch.nZ)
            tla.copy(l0_a, p_sub)
            tla.copy(l0_b, v_sub)
            tla.set_flag(abload0)
            tla.wait_flag(abload0)
            tla.mmad(l0_o, l0_a, l0_b, init_c=(kk == 0))
            tla.set_flag(abfree0)
        else:
            tla.wait_flag(abfree1)
            l0_a = tla.make_tensor_like(la1_ptr, p_sub, tla.arch.zN)
            l0_b = tla.make_tensor_like(lb1_ptr, v_sub, tla.arch.nZ)
            tla.copy(l0_a, p_sub)
            tla.copy(l0_b, v_sub)
            tla.set_flag(abload1)
            tla.wait_flag(abload1)
            tla.mmad(l0_o, l0_a, l0_b, init_c=(kk == 0))
            tla.set_flag(abfree1)
    return l0_o


@tla.jit
def _dec_softmax_block(
    us_ptr,
    up_ptr,
    um_ptr,
    ul_ptr,
    ualpha_ptr,
    usafem_ptr,
    ublkmax_ptr,
    ublksum_ptr,
    scale,
    kv_start,
    valid_k,
    m_start,
    sq,
    sk,
    first_blk,
    dtype: tla.Constexpr,
    sub_bm: tla.Constexpr,
    bn: tla.Constexpr,
    implicit_window: tla.Constexpr,
):
    """Online softmax on [sub_bm, bn] RowMajor FP32 scores -> [sub_bm, bn] io_dtype P."""
    us = tla.make_tensor(
        us_ptr, tla.make_layout(tla.make_shape(sub_bm, bn), tla.make_stride(bn, 1))
    )
    up = tla.make_tensor(
        up_ptr, tla.make_layout(tla.make_shape(sub_bm, bn), tla.make_stride(bn, 1))
    )
    um = tla.make_tensor(um_ptr, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    ul = tla.make_tensor(ul_ptr, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    ualpha = tla.make_tensor(ualpha_ptr, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    usafem = tla.make_tensor(usafem_ptr, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    ublkmax = tla.make_tensor(ublkmax_ptr, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    ublksum = tla.make_tensor(ublksum_ptr, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    n_vecs = bn // 64
    has_window = len(implicit_window) > 0
    if tla.const_expr(has_window):
        win_left, win_right, bottom_right = implicit_window

    with tla.vec.func(mode="simd"):
        mask_f32 = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        mask_io = tla.create_mask(pattern=tla.mask.ALL, dtype=dtype)
        neginf = tla.full(float("-inf"), dtype=tla.Float32)
        zero = tla.full(0.0, dtype=tla.Float32)
        if first_blk:
            um.store(neginf)
            ul.store(zero)
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)

        # Pass 1: scale scores, apply tail/window mask, compute per-row block max
        for rr1 in tla.range(sub_bm):
            row_max_vec = neginf
            if tla.const_expr(has_window):
                s_idx = (m_start + rr1) % sq
                center = s_idx + sk - sq if tla.const_expr(bottom_right) else s_idx
            for jj1 in tla.range_constexpr(n_vecs):
                s_tile1 = tla.tile_view(us, tla.make_shape(1, 64), tla.make_coord(rr1, jj1))
                sv = s_tile1.load() * scale
                if valid_k < bn:
                    kv_col = tla.arange(jj1 * 64, dtype=tla.Int32)
                    sv = tla.where(tla.cmp(kv_col, valid_k, mode="lt"), sv, neginf)
                if tla.const_expr(has_window):
                    kv_abs = tla.arange(kv_start + jj1 * 64, dtype=tla.Int32)
                    if tla.const_expr(win_left >= 0):
                        sv = tla.where(tla.cmp(kv_abs, center - win_left, mode="ge"), sv, neginf)
                    if tla.const_expr(win_right >= 0):
                        sv = tla.where(tla.cmp(kv_abs, center + win_right, mode="le"), sv, neginf)
                s_tile1.store(sv)
                row_max_vec = tla.max(row_max_vec, sv)
            rmax = row_max_vec.reduce(tla.ReductionOp.MAX, mask=mask_f32)
            tla.tile_view(ublkmax, tla.make_shape(1), tla.make_coord(rr1)).store(
                rmax, params=tla.params.UnalignStoreParams()
            )

        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)

        # Vectorized online m & alpha update for all sub_bm rows in one SIMD op
        old_m = um.load()
        old_l = ul.load()
        blk_m = ublkmax.load()
        new_m = tla.max(old_m, blk_m)
        safe_m = tla.where(tla.cmp(new_m, neginf, mode="eq"), zero, new_m)
        alpha = tla.where(tla.cmp(old_l, zero, mode="gt"), tla.exp(old_m - safe_m), zero)
        um.store(new_m)
        usafem.store(safe_m)
        ualpha.store(alpha)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)

        # Pass 2: exp(s - safe_m), row sum, cast to io_dtype and pack-store to up
        for rr2 in tla.range(sub_bm):
            m_brc = tla.tile_view(usafem, tla.make_shape(1), tla.make_coord(rr2)).load(
                tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
            )
            row_sum_vec = zero
            for jj2 in tla.range_constexpr(n_vecs):
                s_tile2 = tla.tile_view(us, tla.make_shape(1, 64), tla.make_coord(rr2, jj2))
                p_tile2 = tla.tile_view(up, tla.make_shape(1, 64), tla.make_coord(rr2, jj2))
                pv = tla.exp(s_tile2.load() - m_brc)
                row_sum_vec = row_sum_vec + pv
                p_cast = pv.to(
                    dtype,
                    tla.params.CastParams(
                        sat_mode=tla.params.SatMode.NOSAT,
                        round_mode=tla.params.RoundMode.CAST_ROUND,
                        reg_slot=tla.params.RegSlot.ZERO,
                    ),
                )
                p_tile2.store(
                    p_cast,
                    tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32),
                    mask=mask_io,
                )
            rsum = row_sum_vec.reduce(tla.ReductionOp.ADD, mask=mask_f32)
            tla.tile_view(ublksum, tla.make_shape(1), tla.make_coord(rr2)).store(
                rsum, params=tla.params.UnalignStoreParams()
            )

        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        new_l = old_l * alpha + ublksum.load()
        ul.store(new_l)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _dec_acc_o_chunk(
    uo_ptr,
    uacc_ptr,
    ualpha_ptr,
    first_blk,
    sub_bm: tla.Constexpr,
    v_cols: tla.Constexpr,
    v_off: tla.Constexpr,
    v_dim: tla.Constexpr,
):
    """Accumulate O_acc[r, v_off:v_off+v_cols] = O_acc * alpha[r] + O_tile."""
    uo = tla.make_tensor(
        uo_ptr, tla.make_layout(tla.make_shape(sub_bm, v_cols), tla.make_stride(v_cols, 1))
    )
    uacc = tla.make_tensor(
        uacc_ptr, tla.make_layout(tla.make_shape(sub_bm, v_dim), tla.make_stride(v_dim, 1))
    )
    ualpha = tla.make_tensor(ualpha_ptr, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    n_vecs = v_cols // 64
    col_vec_base = v_off // 64
    with tla.vec.func(mode="simd"):
        for rr in tla.range(sub_bm):
            if first_blk:
                for cc in tla.range_constexpr(n_vecs):
                    cur = tla.tile_view(uo, tla.make_shape(1, 64), tla.make_coord(rr, cc)).load()
                    tla.tile_view(
                        uacc, tla.make_shape(1, 64), tla.make_coord(rr, col_vec_base + cc)
                    ).store(cur)
            else:
                ar = tla.tile_view(ualpha, tla.make_shape(1), tla.make_coord(rr)).load(
                    tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                )
                for cc in tla.range_constexpr(n_vecs):
                    cur = tla.tile_view(uo, tla.make_shape(1, 64), tla.make_coord(rr, cc)).load()
                    acc_tile = tla.tile_view(
                        uacc, tla.make_shape(1, 64), tla.make_coord(rr, col_vec_base + cc)
                    )
                    acc_tile.store(acc_tile.load() * ar + cur)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _dec_finalize_and_store(
    out,
    lse,
    uacc_ptr,
    uout_ptr,
    um_ptr,
    ul_ptr,
    ulse_ptr,
    b,
    kh,
    split_idx,
    num_splits,
    q_heads,
    q_heads_per_kv,
    sq,
    m_start,
    valid_rows,
    empty_task,
    out_dtype: tla.Constexpr,
    sub_bm: tla.Constexpr,
    v_dim: tla.Constexpr,
    seq_major_q: tla.Constexpr,
    split_kv: tla.Constexpr,
    store_flag,
):
    """Normalize O_acc by 1/l, compute LSE = m + log(l), and write to GM."""
    uacc = tla.make_tensor(
        uacc_ptr, tla.make_layout(tla.make_shape(sub_bm, v_dim), tla.make_stride(v_dim, 1))
    )
    um = tla.make_tensor(um_ptr, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    ul = tla.make_tensor(ul_ptr, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    ulse = tla.make_tensor(ulse_ptr, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    n_vecs = v_dim // 64
    with tla.vec.func(mode="simd"):
        zero = tla.full(0.0, dtype=tla.Float32)
        one = tla.full(1.0, dtype=tla.Float32)
        neginf = tla.full(float("-inf"), dtype=tla.Float32)
        if empty_task:
            ulse.store(neginf)
            ul.store(zero)
        else:
            m_val = um.load()
            l_val = ul.load()
            valid_l = tla.cmp(l_val, zero, mode="gt")
            safe_l = tla.where(valid_l, l_val, one)
            inv_l = tla.where(valid_l, tla.div(one, safe_l), zero)
            lse_val = tla.where(valid_l, m_val + tla.log(safe_l), neginf)
            ul.store(inv_l)
            ulse.store(lse_val)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)

        if tla.const_expr(split_kv):
            uout_f32 = tla.make_tensor(
                uout_ptr,
                tla.make_layout(tla.make_shape(sub_bm, v_dim), tla.make_stride(v_dim, 1)),
            )
            for rr_s in tla.range(sub_bm):
                if empty_task:
                    for cc_e in tla.range_constexpr(n_vecs):
                        tla.tile_view(uout_f32, tla.make_shape(1, 64), tla.make_coord(rr_s, cc_e)).store(
                            zero
                        )
                else:
                    inv_r = tla.tile_view(ul, tla.make_shape(1), tla.make_coord(rr_s)).load(
                        tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                    )
                    for cc_v in tla.range_constexpr(n_vecs):
                        val = (
                            tla.tile_view(uacc, tla.make_shape(1, 64), tla.make_coord(rr_s, cc_v)).load()
                            * inv_r
                        )
                        tla.tile_view(uout_f32, tla.make_shape(1, 64), tla.make_coord(rr_s, cc_v)).store(
                            val
                        )
        else:
            uout_io = tla.make_tensor(
                tla.recast_ptr(uout_ptr, dtype=out_dtype),
                tla.make_layout(tla.make_shape(sub_bm, v_dim), tla.make_stride(v_dim, 1)),
            )
            mask_io = tla.create_mask(pattern=tla.mask.ALL, dtype=out_dtype)
            for rr_s in tla.range(sub_bm):
                if empty_task:
                    for cc_e in tla.range_constexpr(n_vecs):
                        val_io = zero.to(
                            out_dtype,
                            tla.params.CastParams(
                                sat_mode=tla.params.SatMode.NOSAT,
                                round_mode=tla.params.RoundMode.CAST_ROUND,
                                reg_slot=tla.params.RegSlot.ZERO,
                            ),
                        )
                        tla.tile_view(uout_io, tla.make_shape(1, 64), tla.make_coord(rr_s, cc_e)).store(
                            val_io,
                            tla.params.NormalStoreParams(
                                store_dist=tla.params.StoreDist.DIST_PACK_B32
                            ),
                            mask=mask_io,
                        )
                else:
                    inv_r = tla.tile_view(ul, tla.make_shape(1), tla.make_coord(rr_s)).load(
                        tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                    )
                    for cc_v in tla.range_constexpr(n_vecs):
                        val = (
                            tla.tile_view(uacc, tla.make_shape(1, 64), tla.make_coord(rr_s, cc_v)).load()
                            * inv_r
                        )
                        val_io = val.to(
                            out_dtype,
                            tla.params.CastParams(
                                sat_mode=tla.params.SatMode.NOSAT,
                                round_mode=tla.params.RoundMode.CAST_ROUND,
                                reg_slot=tla.params.RegSlot.ZERO,
                            ),
                        )
                        tla.tile_view(uout_io, tla.make_shape(1, 64), tla.make_coord(rr_s, cc_v)).store(
                            val_io,
                            tla.params.NormalStoreParams(
                                store_dist=tla.params.StoreDist.DIST_PACK_B32
                            ),
                            mask=mask_io,
                        )

    tla.set_flag(store_flag)
    tla.wait_flag(store_flag)

    if valid_rows > 0:
        head_base = kh * q_heads_per_kv
        if tla.const_expr(split_kv):
            # o_part layout: [B, num_splits, Hq, Sq, Dv] FP32
            # lse_part layout: [B, num_splits, Hq, Sq] FP32
            uout_f32 = tla.make_tensor(
                uout_ptr,
                tla.make_layout(tla.make_shape(sub_bm, v_dim), tla.make_stride(v_dim, 1)),
            )
            if sq == 1:
                o_base = ((b * num_splits + split_idx) * q_heads + head_base + m_start) * v_dim
                gm_o = tla.make_tensor(
                    out.ptr + o_base,
                    tla.make_layout(tla.make_shape(valid_rows, v_dim), tla.make_stride(v_dim, 1)),
                )
                tla.copy(
                    gm_o,
                    tla.tile_view(uout_f32, tla.make_shape(valid_rows, v_dim), tla.make_coord(0, 0)),
                )
                l_base = (b * num_splits + split_idx) * q_heads + head_base + m_start
                gm_l = tla.make_tensor(
                    lse.ptr + l_base,
                    tla.make_layout(tla.make_shape(valid_rows), tla.make_stride(1)),
                )
                tla.copy(gm_l, tla.tile_view(ulse, tla.make_shape(valid_rows), tla.make_coord(0)))
            else:
                tla.pipe_barrier(tla.pipes.ALL)
                for rr_g in tla.range(valid_rows):
                    pidx = m_start + rr_g
                    g_idx = pidx // sq
                    s_idx = pidx % sq
                    h_abs = head_base + g_idx
                    o_off = (((b * num_splits + split_idx) * q_heads + h_abs) * sq + s_idx) * v_dim
                    l_off = ((b * num_splits + split_idx) * q_heads + h_abs) * sq + s_idx
                    gm_o = tla.make_tensor(
                        out.ptr + o_off,
                        tla.make_layout(tla.make_shape(1, v_dim), tla.make_stride(v_dim, 1)),
                    )
                    tla.copy(
                        gm_o,
                        tla.tile_view(uout_f32, tla.make_shape(1, v_dim), tla.make_coord(rr_g, 0)),
                    )
                    um[0] = ulse[rr_g]
                    tla.pipe_barrier(tla.pipes.ALL)
                    gm_l = tla.make_tensor(
                        lse.ptr + l_off,
                        tla.make_layout(tla.make_shape(1), tla.make_stride(1)),
                    )
                    tla.copy(gm_l, tla.tile_view(um, tla.make_shape(1), tla.make_coord(0)))
                    tla.pipe_barrier(tla.pipes.ALL)
        else:
            uout_io = tla.make_tensor(
                tla.recast_ptr(uout_ptr, dtype=out_dtype),
                tla.make_layout(tla.make_shape(sub_bm, v_dim), tla.make_stride(v_dim, 1)),
            )
            if sq == 1:
                # Contiguous [valid_rows, v_dim] write for both BSND and BNSD!
                o_base = (b * q_heads + head_base + m_start) * v_dim
                gm_o = tla.make_tensor(
                    out.ptr + o_base,
                    tla.make_layout(tla.make_shape(valid_rows, v_dim), tla.make_stride(v_dim, 1)),
                )
                tla.copy(
                    gm_o,
                    tla.tile_view(uout_io, tla.make_shape(valid_rows, v_dim), tla.make_coord(0, 0)),
                )
                l_base = b * q_heads + head_base + m_start
                gm_l = tla.make_tensor(
                    lse.ptr + l_base,
                    tla.make_layout(tla.make_shape(valid_rows), tla.make_stride(1)),
                )
                tla.copy(gm_l, tla.tile_view(ulse, tla.make_shape(valid_rows), tla.make_coord(0)))
            else:
                tla.pipe_barrier(tla.pipes.ALL)
                out_seq_stride = q_heads * v_dim if tla.const_expr(seq_major_q) else v_dim
                out_head_stride = v_dim if tla.const_expr(seq_major_q) else sq * v_dim
                for rr_g in tla.range(valid_rows):
                    pidx = m_start + rr_g
                    g_idx = pidx // sq
                    s_idx = pidx % sq
                    h_abs = head_base + g_idx
                    o_off = b * q_heads * sq * v_dim + s_idx * out_seq_stride + h_abs * out_head_stride
                    gm_o = tla.make_tensor(
                        out.ptr + o_off,
                        tla.make_layout(tla.make_shape(1, v_dim), tla.make_stride(v_dim, 1)),
                    )
                    tla.copy(
                        gm_o,
                        tla.tile_view(uout_io, tla.make_shape(1, v_dim), tla.make_coord(rr_g, 0)),
                    )
                    um[0] = ulse[rr_g]
                    tla.pipe_barrier(tla.pipes.ALL)
                    l_off = (b * q_heads + h_abs) * sq + s_idx
                    gm_l = tla.make_tensor(
                        lse.ptr + l_off,
                        tla.make_layout(tla.make_shape(1), tla.make_stride(1)),
                    )
                    tla.copy(gm_l, tla.tile_view(um, tla.make_shape(1), tla.make_coord(0)))
                    tla.pipe_barrier(tla.pipes.ALL)
    tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def flash_decode_kernel(
    q: tla.Tensor,
    k: tla.Tensor,
    v: tla.Tensor,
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
    bm: tla.Constexpr = 16,
    bn: tla.Constexpr = 256,
    split_kv: tla.Constexpr = False,
    implicit_window: tla.Constexpr = (),
):
    """GQA-packed, double-buffered FlashDecode forward kernel (BF16/FP16)."""
    dtype = q.ptr.dtype
    split_m = bm >= 32
    sub_bm = bm // 2 if tla.const_expr(split_m) else bm
    l0c_mode = (
        tla.params.L0C2UBMode.SPLIT_M
        if tla.const_expr(split_m)
        else tla.params.L0C2UBMode.NO_SPLIT_VEC_0
    )
    v_chunks = head_dim_chunks(v_dim)
    v_chunk_offs = chunk_offsets(v_chunks)
    max_v_chunk = max(v_chunks)

    # On-chip allocations (all verified well within DAV_3510 limits)
    lq_ptr = tla.allocate(bm * qk_dim, dtype, tla.AddressSpace.l1, 512)
    lk0_ptr = tla.allocate(bn * qk_dim, dtype, tla.AddressSpace.l1, 512)
    lk1_ptr = tla.allocate(bn * qk_dim, dtype, tla.AddressSpace.l1, 512)
    lv0_ptr = tla.allocate(bn * v_dim, dtype, tla.AddressSpace.l1, 512)
    lv1_ptr = tla.allocate(bn * v_dim, dtype, tla.AddressSpace.l1, 512)
    lp0_ptr = tla.allocate(bm * bn, dtype, tla.AddressSpace.l1, 512)
    lp1_ptr = tla.allocate(bm * bn, dtype, tla.AddressSpace.l1, 512)

    la0_ptr = tla.allocate(bm * 128, dtype, tla.AddressSpace.l0a, 512)
    la1_ptr = tla.allocate(bm * 128, dtype, tla.AddressSpace.l0a, 512)
    lb0_ptr = tla.allocate(16384, dtype, tla.AddressSpace.l0b, 512)
    lb1_ptr = tla.allocate(16384, dtype, tla.AddressSpace.l0b, 512)
    ls0_ptr = tla.allocate(bm * bn, tla.Float32, tla.AddressSpace.l0c, 1024)
    ls1_ptr = tla.allocate(bm * bn, tla.Float32, tla.AddressSpace.l0c, 1024)
    lo0_ptr = tla.allocate(bm * max_v_chunk, tla.Float32, tla.AddressSpace.l0c, 1024)
    lo1_ptr = tla.allocate(bm * max_v_chunk, tla.Float32, tla.AddressSpace.l0c, 1024)

    us0_ptr = tla.allocate(sub_bm * bn, tla.Float32, tla.AddressSpace.ub, 256)
    us1_ptr = tla.allocate(sub_bm * bn, tla.Float32, tla.AddressSpace.ub, 256)
    up0_ptr = tla.allocate(sub_bm * bn, dtype, tla.AddressSpace.ub, 256)
    up1_ptr = tla.allocate(sub_bm * bn, dtype, tla.AddressSpace.ub, 256)
    uo0_ptr = tla.allocate(sub_bm * max_v_chunk, tla.Float32, tla.AddressSpace.ub, 256)
    uo1_ptr = tla.allocate(sub_bm * max_v_chunk, tla.Float32, tla.AddressSpace.ub, 256)
    uacc_ptr = tla.allocate(sub_bm * v_dim, tla.Float32, tla.AddressSpace.ub, 256)
    uout_ptr = tla.allocate(sub_bm * v_dim, tla.Float32, tla.AddressSpace.ub, 256)
    ustage_ptr = tla.allocate(64 * 128, dtype, tla.AddressSpace.ub, 256)

    um_ptr = tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256)
    ul_ptr = tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256)
    ualpha_ptr = tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256)
    usafem_ptr = tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256)
    ublkmax_ptr = tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256)
    ublksum_ptr = tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256)
    ulse_ptr = tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256)

    # Local pipeline flags
    qfree = tla.flag("dec_qfree", tla.pipes.MTE1, tla.pipes.MTE2)
    qready = tla.flag("dec_qready", tla.pipes.MTE2, tla.pipes.MTE1)
    kfree0 = tla.flag("dec_kfree0", tla.pipes.MTE1, tla.pipes.MTE2)
    kfree1 = tla.flag("dec_kfree1", tla.pipes.MTE1, tla.pipes.MTE2)
    kready0 = tla.flag("dec_kready0", tla.pipes.MTE2, tla.pipes.MTE1)
    kready1 = tla.flag("dec_kready1", tla.pipes.MTE2, tla.pipes.MTE1)
    vfree0 = tla.flag("dec_vfree0", tla.pipes.MTE1, tla.pipes.MTE2)
    vfree1 = tla.flag("dec_vfree1", tla.pipes.MTE1, tla.pipes.MTE2)
    vready0 = tla.flag("dec_vready0", tla.pipes.MTE2, tla.pipes.MTE1)
    vready1 = tla.flag("dec_vready1", tla.pipes.MTE2, tla.pipes.MTE1)
    abfree0 = tla.flag("dec_abfree0", tla.pipes.CUBE, tla.pipes.MTE1)
    abfree1 = tla.flag("dec_abfree1", tla.pipes.CUBE, tla.pipes.MTE1)
    abload0 = tla.flag("dec_abload0", tla.pipes.MTE1, tla.pipes.CUBE)
    abload1 = tla.flag("dec_abload1", tla.pipes.MTE1, tla.pipes.CUBE)
    sdone0 = tla.flag("dec_sdone0", tla.pipes.CUBE, tla.pipes.FIX)
    sdone1 = tla.flag("dec_sdone1", tla.pipes.CUBE, tla.pipes.FIX)
    sfree_l0c0 = tla.flag("dec_sfree_l0c0", tla.pipes.FIX, tla.pipes.CUBE)
    sfree_l0c1 = tla.flag("dec_sfree_l0c1", tla.pipes.FIX, tla.pipes.CUBE)
    odone0 = tla.flag("dec_odone0", tla.pipes.CUBE, tla.pipes.FIX)
    odone1 = tla.flag("dec_odone1", tla.pipes.CUBE, tla.pipes.FIX)
    ofree_l0c0 = tla.flag("dec_ofree_l0c0", tla.pipes.FIX, tla.pipes.CUBE)
    ofree_l0c1 = tla.flag("dec_ofree_l0c1", tla.pipes.FIX, tla.pipes.CUBE)

    p_v2mte3 = tla.flag("dec_p_v2mte3", tla.pipes.VECTOR, tla.pipes.MTE3)
    out_v2mte3 = tla.flag("dec_out_v2mte3", tla.pipes.VECTOR, tla.pipes.MTE3)
    st_zero = tla.flag("dec_st_zero", tla.pipes.VECTOR, tla.pipes.MTE2)
    st_load = tla.flag("dec_st_load", tla.pipes.MTE2, tla.pipes.VECTOR)
    st_store = tla.flag("dec_st_store", tla.pipes.VECTOR, tla.pipes.MTE3)

    # Cross-core handoff flags (14 total <= hardware limit 16)
    stage_req = tla.cross_flag("dec_stage_req", mode=4)
    stage_done = tla.cross_flag("dec_stage_done", mode=4)
    s_ready0 = tla.cross_flag("dec_s_ready0", mode=4)
    s_ready1 = tla.cross_flag("dec_s_ready1", mode=4)
    s_free0 = tla.cross_flag("dec_s_free0", mode=4)
    s_free1 = tla.cross_flag("dec_s_free1", mode=4)
    p_ready0 = tla.cross_flag("dec_p_ready0", mode=4)
    p_ready1 = tla.cross_flag("dec_p_ready1", mode=4)
    p_free0 = tla.cross_flag("dec_p_free0", mode=4)
    p_free1 = tla.cross_flag("dec_p_free1", mode=4)
    o_ready0 = tla.cross_flag("dec_o_ready0", mode=4)
    o_ready1 = tla.cross_flag("dec_o_ready1", mode=4)
    o_free0 = tla.cross_flag("dec_o_free0", mode=4)
    o_free1 = tla.cross_flag("dec_o_free1", mode=4)

    with tla.cube():
        tla.set_flag(qfree)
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
        _dec_cset(p_free0, tla.pipes.MTE1, split_m)
        _dec_cset(p_free1, tla.pipes.MTE1, split_m)
    with tla.vector():
        vi = tla.arch.sub_block_idx() if tla.const_expr(split_m) else tla.Int32(0)
        active_vec = tla.const_expr(split_m) or (vi == 0)
        if active_vec:
            _dec_vset(s_free0, tla.pipes.VECTOR, split_m)
            _dec_vset(s_free1, tla.pipes.VECTOR, split_m)
            _dec_vset(o_free0, tla.pipes.VECTOR, split_m)
            _dec_vset(o_free1, tla.pipes.VECTOR, split_m)

    q_heads_per_kv = q_heads // kv_heads
    m_total = q_heads_per_kv * sq
    m_blocks = (m_total + bm - 1) // bm
    total_kv_blocks = (sk + bn - 1) // bn
    total_tasks = batch * kv_heads * m_blocks * num_splits

    q_seq_stride = q_heads * qk_dim if tla.const_expr(seq_major_q) else qk_dim
    q_head_stride = qk_dim if tla.const_expr(seq_major_q) else sq * qk_dim
    k_stride = kv_heads * qk_dim if tla.const_expr(seq_major_k) else qk_dim
    v_stride = kv_heads * v_dim if tla.const_expr(seq_major_k) else v_dim
    k_head_stride = qk_dim if tla.const_expr(seq_major_k) else sk * qk_dim
    v_head_stride = v_dim if tla.const_expr(seq_major_k) else sk * v_dim

    for task in tla.range(tla.arch.block_idx(), total_tasks, tla.arch.block_num()):
        split_idx = task % num_splits
        rem0 = task // num_splits
        mb = rem0 % m_blocks
        rem1 = rem0 // m_blocks
        kh = rem1 % kv_heads
        b = rem1 // kv_heads

        m_start = mb * bm
        valid_m = bm if m_total - m_start > bm else (m_total - m_start)
        kb_begin = (split_idx * total_kv_blocks) // num_splits
        kb_end = ((split_idx + 1) * total_kv_blocks) // num_splits
        num_kb = kb_end - kb_begin if kb_end > kb_begin else 0

        head_base = kh * q_heads_per_kv
        qbase = b * q_heads * sq * qk_dim + head_base * q_head_stride
        kbase = b * kv_heads * sk * qk_dim + kh * k_head_stride
        vbase = b * kv_heads * sk * v_dim + kh * v_head_stride

        if num_kb > 0:
            # 1. Load Q[bm, qk_dim] once into L1 (direct MTE2 if aligned contiguous, else AIV0 stage)
            direct_q = (valid_m == bm) and ((sq == 1) or (not seq_major_q))
            if direct_q:
                with tla.cube():
                    tla.wait_flag(qfree)
                    q_row_stride = q_head_stride if sq == 1 else qk_dim
                    _dec_load_kv_full(
                        q,
                        qbase + m_start * q_row_stride,
                        q_row_stride,
                        lq_ptr,
                        bm,
                        qk_dim,
                        False,
                    )
                    tla.set_flag(qready)
                    tla.wait_flag(qready)
            else:
                with tla.cube():
                    tla.wait_flag(qfree)
                    tla.cross_core_set_flag(stage_req, tla.pipes.MTE2, aiv_id=0)
                with tla.vector():
                    if tla.arch.sub_block_idx() == 0:
                        tla.cross_core_wait_flag(stage_req, tla.pipes.MTE2, aiv_id=0)
                        _dec_stage_q_to_l1(
                            q,
                            qbase,
                            q_seq_stride,
                            q_head_stride,
                            q_heads_per_kv,
                            m_start,
                            valid_m,
                            sq,
                            ustage_ptr,
                            lq_ptr,
                            bm,
                            qk_dim,
                            seq_major_q,
                            st_zero,
                            st_load,
                            st_store,
                        )
                        tla.cross_core_set_flag(stage_done, tla.pipes.MTE3, aiv_id=0)
                with tla.cube():
                    tla.cross_core_wait_flag(stage_done, tla.pipes.MTE1, aiv_id=0)

            # 2. Prologue: prefetch K[0] and V[0] into slot 0
            k0_start = kb_begin * bn
            k0_valid = bn if sk - k0_start > bn else (sk - k0_start)
            if k0_valid == bn:
                with tla.cube():
                    tla.wait_flag(kfree0)
                    _dec_load_kv_full(k, kbase + k0_start * k_stride, k_stride, lk0_ptr, bn, qk_dim, True)
                    tla.set_flag(kready0)
                    tla.wait_flag(vfree0)
                    _dec_load_kv_full(v, vbase + k0_start * v_stride, v_stride, lv0_ptr, bn, v_dim, False)
                    tla.set_flag(vready0)
            else:
                with tla.cube():
                    tla.wait_flag(kfree0)
                    tla.cross_core_set_flag(stage_req, tla.pipes.MTE2, aiv_id=0)
                with tla.vector():
                    if tla.arch.sub_block_idx() == 0:
                        tla.cross_core_wait_flag(stage_req, tla.pipes.MTE2, aiv_id=0)
                        _dec_stage_kv_tail_to_l1(
                            k, kbase + k0_start * k_stride, k_stride, k0_valid,
                            ustage_ptr, lk0_ptr, bn, qk_dim, st_zero, st_load, st_store,
                        )
                        tla.cross_core_set_flag(stage_done, tla.pipes.MTE3, aiv_id=0)
                with tla.cube():
                    tla.cross_core_wait_flag(stage_done, tla.pipes.MTE1, aiv_id=0)
                    tla.set_flag(kready0)
                    tla.wait_flag(vfree0)
                    tla.cross_core_set_flag(stage_req, tla.pipes.MTE2, aiv_id=0)
                with tla.vector():
                    if tla.arch.sub_block_idx() == 0:
                        tla.cross_core_wait_flag(stage_req, tla.pipes.MTE2, aiv_id=0)
                        _dec_stage_kv_tail_to_l1(
                            v, vbase + k0_start * v_stride, v_stride, k0_valid,
                            ustage_ptr, lv0_ptr, bn, v_dim, st_zero, st_load, st_store,
                        )
                        tla.cross_core_set_flag(stage_done, tla.pipes.MTE3, aiv_id=0)
                with tla.cube():
                    tla.cross_core_wait_flag(stage_done, tla.pipes.MTE1, aiv_id=0)
                    tla.set_flag(vready0)

            # 3. Main KV loop with L1 double-buffered prefetch
            for step_kb in tla.range(0, num_kb, 1):
                kb = kb_begin + step_kb
                cur = step_kb & 1
                kv_start = kb * bn
                valid_k = bn if sk - kv_start > bn else (sk - kv_start)
                has_next = step_kb + 1 < num_kb
                nxt_start = (kb + 1) * bn
                nxt_valid = bn if sk - nxt_start > bn else (sk - nxt_start)

                # --- Stage A (Cube): QK matmul -> FIX S to UB, and prefetch K[kb+1] ---
                with tla.cube():
                    if cur == 0:
                        tla.wait_flag(kready0)
                        tla.wait_flag(sfree_l0c0)
                        _dec_qk_mmad(
                            lq_ptr, lk0_ptr, la0_ptr, la1_ptr, lb0_ptr, lb1_ptr, ls0_ptr,
                            abfree0, abfree1, abload0, abload1, bm, bn, qk_dim,
                        )
                        tla.set_flag(sdone0)
                        tla.set_flag(kfree0)
                    else:
                        tla.wait_flag(kready1)
                        tla.wait_flag(sfree_l0c1)
                        _dec_qk_mmad(
                            lq_ptr, lk1_ptr, la0_ptr, la1_ptr, lb0_ptr, lb1_ptr, ls1_ptr,
                            abfree0, abfree1, abload0, abload1, bm, bn, qk_dim,
                        )
                        tla.set_flag(sdone1)
                        tla.set_flag(kfree1)

                # Prefetch K[kb+1] into opposite slot while FIX/Softmax/PV execute
                if has_next:
                    if nxt_valid == bn:
                        with tla.cube():
                            if cur == 0:
                                tla.wait_flag(kfree1)
                                _dec_load_kv_full(k, kbase + nxt_start * k_stride, k_stride, lk1_ptr, bn, qk_dim, True)
                                tla.set_flag(kready1)
                            else:
                                tla.wait_flag(kfree0)
                                _dec_load_kv_full(k, kbase + nxt_start * k_stride, k_stride, lk0_ptr, bn, qk_dim, True)
                                tla.set_flag(kready0)
                    else:
                        with tla.cube():
                            if cur == 0:
                                tla.wait_flag(kfree1)
                            else:
                                tla.wait_flag(kfree0)
                            tla.cross_core_set_flag(stage_req, tla.pipes.MTE2, aiv_id=0)
                        with tla.vector():
                            if tla.arch.sub_block_idx() == 0:
                                tla.cross_core_wait_flag(stage_req, tla.pipes.MTE2, aiv_id=0)
                                _dec_stage_kv_tail_to_l1(
                                    k, kbase + nxt_start * k_stride, k_stride, nxt_valid,
                                    ustage_ptr, lk1_ptr if cur == 0 else lk0_ptr,
                                    bn, qk_dim, st_zero, st_load, st_store,
                                )
                                tla.cross_core_set_flag(stage_done, tla.pipes.MTE3, aiv_id=0)
                        with tla.cube():
                            tla.cross_core_wait_flag(stage_done, tla.pipes.MTE1, aiv_id=0)
                            if cur == 0:
                                tla.set_flag(kready1)
                            else:
                                tla.set_flag(kready0)

                # FIX L0C(S) -> UB(us[cur])
                with tla.cube():
                    if cur == 0:
                        tla.wait_flag(sdone0)
                        _dec_cwait(s_free0, tla.pipes.FIX, split_m)
                        s0_ref = tla.make_tensor(
                            ls0_ptr, tla.make_layout(tla.make_shape(bm, bn), tla.make_stride(bn, 1))
                        )
                        l0_s0 = tla.make_tensor_like(ls0_ptr, s0_ref, tla.arch.L0Clayout)
                        ub_s = tla.make_tensor(
                            us0_ptr, tla.make_layout(tla.make_shape(bm, bn), tla.make_stride(bn, 1))
                        )
                        tla.copy(ub_s, l0_s0, tla.params.CopyL0C2DstParams(l0c2ub_mode=l0c_mode))
                        tla.set_flag(sfree_l0c0)
                        _dec_cset(s_ready0, tla.pipes.FIX, split_m)
                    else:
                        tla.wait_flag(sdone1)
                        _dec_cwait(s_free1, tla.pipes.FIX, split_m)
                        s1_ref = tla.make_tensor(
                            ls1_ptr, tla.make_layout(tla.make_shape(bm, bn), tla.make_stride(bn, 1))
                        )
                        l0_s1 = tla.make_tensor_like(ls1_ptr, s1_ref, tla.arch.L0Clayout)
                        ub_s = tla.make_tensor(
                            us1_ptr, tla.make_layout(tla.make_shape(bm, bn), tla.make_stride(bn, 1))
                        )
                        tla.copy(ub_s, l0_s1, tla.params.CopyL0C2DstParams(l0c2ub_mode=l0c_mode))
                        tla.set_flag(sfree_l0c1)
                        _dec_cset(s_ready1, tla.pipes.FIX, split_m)

                # --- Stage B (Vector): Online Softmax + MTE3 P -> L1 ---
                with tla.vector():
                    vi_b = tla.arch.sub_block_idx() if tla.const_expr(split_m) else tla.Int32(0)
                    if tla.const_expr(split_m) or tla.arch.sub_block_idx() == 0:
                        if cur == 0:
                            _dec_vwait(s_ready0, tla.pipes.VECTOR, split_m)
                            _dec_softmax_block(
                                us0_ptr, up0_ptr, um_ptr, ul_ptr, ualpha_ptr, usafem_ptr,
                                ublkmax_ptr, ublksum_ptr, scale, kv_start, valid_k,
                                m_start + vi_b * sub_bm, sq, sk, step_kb == 0,
                                dtype, sub_bm, bn, implicit_window,
                            )
                            _dec_vset(s_free0, tla.pipes.VECTOR, split_m)
                            tla.set_flag(p_v2mte3)
                            tla.wait_flag(p_v2mte3)
                            _dec_vwait(p_free0, tla.pipes.MTE3, split_m)
                            ub_p = tla.make_tensor(
                                up0_ptr, tla.make_layout(tla.make_shape(sub_bm, bn), tla.make_stride(bn, 1))
                            )
                            p_ref = tla.make_tensor(
                                lp0_ptr, tla.make_layout(tla.make_shape(bm, bn), tla.make_stride(bn, 1))
                            )
                            l1_p = tla.make_tensor_like(lp0_ptr, p_ref, tla.arch.zN)
                            if tla.const_expr(split_m):
                                l1_p = tla.tile_view(l1_p, tla.make_shape(sub_bm, bn), tla.make_coord(vi_b, 0))
                            tla.copy(l1_p, ub_p)
                            _dec_vset(p_ready0, tla.pipes.MTE3, split_m)
                        else:
                            _dec_vwait(s_ready1, tla.pipes.VECTOR, split_m)
                            _dec_softmax_block(
                                us1_ptr, up1_ptr, um_ptr, ul_ptr, ualpha_ptr, usafem_ptr,
                                ublkmax_ptr, ublksum_ptr, scale, kv_start, valid_k,
                                m_start + vi_b * sub_bm, sq, sk, step_kb == 0,
                                dtype, sub_bm, bn, implicit_window,
                            )
                            _dec_vset(s_free1, tla.pipes.VECTOR, split_m)
                            tla.set_flag(p_v2mte3)
                            tla.wait_flag(p_v2mte3)
                            _dec_vwait(p_free1, tla.pipes.MTE3, split_m)
                            ub_p = tla.make_tensor(
                                up1_ptr, tla.make_layout(tla.make_shape(sub_bm, bn), tla.make_stride(bn, 1))
                            )
                            p_ref = tla.make_tensor(
                                lp1_ptr, tla.make_layout(tla.make_shape(bm, bn), tla.make_stride(bn, 1))
                            )
                            l1_p = tla.make_tensor_like(lp1_ptr, p_ref, tla.arch.zN)
                            if tla.const_expr(split_m):
                                l1_p = tla.tile_view(l1_p, tla.make_shape(sub_bm, bn), tla.make_coord(vi_b, 0))
                            tla.copy(l1_p, ub_p)
                            _dec_vset(p_ready1, tla.pipes.MTE3, split_m)

                # --- Stage C (Cube + Vector): PV matmul -> immediate V prefetch -> FIX O -> Vector acc ---
                with tla.cube():
                    if cur == 0:
                        _dec_cwait(p_ready0, tla.pipes.MTE1, split_m)
                        tla.wait_flag(vready0)
                    else:
                        _dec_cwait(p_ready1, tla.pipes.MTE1, split_m)
                        tla.wait_flag(vready1)

                # Launch all PV mmads first so V[cur] & P[cur] can be freed before FIX(O)
                for vc_idx in tla.range_constexpr(len(v_chunks)):
                    v_cols = v_chunks[vc_idx]
                    v_off = v_chunk_offs[vc_idx]
                    oslot = (step_kb + vc_idx) & 1
                    with tla.cube():
                        lp_cur = lp0_ptr if cur == 0 else lp1_ptr
                        lv_cur = lv0_ptr if cur == 0 else lv1_ptr
                        if oslot == 0:
                            tla.wait_flag(ofree_l0c0)
                            _dec_pv_mmad(
                                lp_cur, lv_cur, la0_ptr, la1_ptr, lb0_ptr, lb1_ptr, lo0_ptr,
                                abfree0, abfree1, abload0, abload1, bm, bn, v_cols, v_off,
                            )
                            tla.set_flag(odone0)
                        else:
                            tla.wait_flag(ofree_l0c1)
                            _dec_pv_mmad(
                                lp_cur, lv_cur, la0_ptr, la1_ptr, lb0_ptr, lb1_ptr, lo1_ptr,
                                abfree0, abfree1, abload0, abload1, bm, bn, v_cols, v_off,
                            )
                            tla.set_flag(odone1)

                # Release P[cur] & V[cur] and IMMEDIATELY issue MTE2 prefetch for V[kb+1]!
                with tla.cube():
                    if cur == 0:
                        _dec_cset(p_free0, tla.pipes.MTE1, split_m)
                        tla.set_flag(vfree0)
                    else:
                        _dec_cset(p_free1, tla.pipes.MTE1, split_m)
                        tla.set_flag(vfree1)

                if has_next:
                    if nxt_valid == bn:
                        with tla.cube():
                            if cur == 0:
                                tla.wait_flag(vfree1)
                                _dec_load_kv_full(v, vbase + nxt_start * v_stride, v_stride, lv1_ptr, bn, v_dim, False)
                                tla.set_flag(vready1)
                            else:
                                tla.wait_flag(vfree0)
                                _dec_load_kv_full(v, vbase + nxt_start * v_stride, v_stride, lv0_ptr, bn, v_dim, False)
                                tla.set_flag(vready0)
                    else:
                        with tla.cube():
                            if cur == 0:
                                tla.wait_flag(vfree1)
                            else:
                                tla.wait_flag(vfree0)
                            tla.cross_core_set_flag(stage_req, tla.pipes.MTE2, aiv_id=0)
                        with tla.vector():
                            if tla.arch.sub_block_idx() == 0:
                                tla.cross_core_wait_flag(stage_req, tla.pipes.MTE2, aiv_id=0)
                                _dec_stage_kv_tail_to_l1(
                                    v, vbase + nxt_start * v_stride, v_stride, nxt_valid,
                                    ustage_ptr, lv1_ptr if cur == 0 else lv0_ptr,
                                    bn, v_dim, st_zero, st_load, st_store,
                                )
                                tla.cross_core_set_flag(stage_done, tla.pipes.MTE3, aiv_id=0)
                        with tla.cube():
                            tla.cross_core_wait_flag(stage_done, tla.pipes.MTE1, aiv_id=0)
                            if cur == 0:
                                tla.set_flag(vready1)
                            else:
                                tla.set_flag(vready0)

                # Now FIX O chunks to UB and accumulate on Vector (overlapped with MTE2 V[kb+1])
                for vc_idx2 in tla.range_constexpr(len(v_chunks)):
                    v_cols2 = v_chunks[vc_idx2]
                    v_off2 = v_chunk_offs[vc_idx2]
                    oslot2 = (step_kb + vc_idx2) & 1
                    with tla.cube():
                        if oslot2 == 0:
                            tla.wait_flag(odone0)
                            _dec_cwait(o_free0, tla.pipes.FIX, split_m)
                            o0_ref = tla.make_tensor(
                                lo0_ptr,
                                tla.make_layout(tla.make_shape(bm, v_cols2), tla.make_stride(v_cols2, 1)),
                            )
                            l0_o0 = tla.make_tensor_like(lo0_ptr, o0_ref, tla.arch.L0Clayout)
                            ub_o0 = tla.make_tensor(
                                uo0_ptr,
                                tla.make_layout(tla.make_shape(bm, v_cols2), tla.make_stride(v_cols2, 1)),
                            )
                            tla.copy(ub_o0, l0_o0, tla.params.CopyL0C2DstParams(l0c2ub_mode=l0c_mode))
                            tla.set_flag(ofree_l0c0)
                            _dec_cset(o_ready0, tla.pipes.FIX, split_m)
                        else:
                            tla.wait_flag(odone1)
                            _dec_cwait(o_free1, tla.pipes.FIX, split_m)
                            o1_ref = tla.make_tensor(
                                lo1_ptr,
                                tla.make_layout(tla.make_shape(bm, v_cols2), tla.make_stride(v_cols2, 1)),
                            )
                            l0_o1 = tla.make_tensor_like(lo1_ptr, o1_ref, tla.arch.L0Clayout)
                            ub_o1 = tla.make_tensor(
                                uo1_ptr,
                                tla.make_layout(tla.make_shape(bm, v_cols2), tla.make_stride(v_cols2, 1)),
                            )
                            tla.copy(ub_o1, l0_o1, tla.params.CopyL0C2DstParams(l0c2ub_mode=l0c_mode))
                            tla.set_flag(ofree_l0c1)
                            _dec_cset(o_ready1, tla.pipes.FIX, split_m)

                    with tla.vector():
                        if tla.const_expr(split_m) or tla.arch.sub_block_idx() == 0:
                            if oslot2 == 0:
                                _dec_vwait(o_ready0, tla.pipes.VECTOR, split_m)
                                _dec_acc_o_chunk(
                                    uo0_ptr, uacc_ptr, ualpha_ptr, step_kb == 0,
                                    sub_bm, v_cols2, v_off2, v_dim,
                                )
                                _dec_vset(o_free0, tla.pipes.VECTOR, split_m)
                            else:
                                _dec_vwait(o_ready1, tla.pipes.VECTOR, split_m)
                                _dec_acc_o_chunk(
                                    uo1_ptr, uacc_ptr, ualpha_ptr, step_kb == 0,
                                    sub_bm, v_cols2, v_off2, v_dim,
                                )
                                _dec_vset(o_free1, tla.pipes.VECTOR, split_m)

            with tla.cube():
                tla.set_flag(qfree)

        # 4. Finalize & store output / LSE for this task
        with tla.vector():
            vi_f = tla.arch.sub_block_idx() if tla.const_expr(split_m) else tla.Int32(0)
            if tla.const_expr(split_m) or tla.arch.sub_block_idx() == 0:
                sub_start = vi_f * sub_bm
                sub_valid = (
                    sub_bm
                    if valid_m - sub_start > sub_bm
                    else (valid_m - sub_start if valid_m > sub_start else 0)
                )
                _dec_finalize_and_store(
                    out,
                    lse,
                    uacc_ptr,
                    uout_ptr,
                    um_ptr,
                    ul_ptr,
                    ulse_ptr,
                    b,
                    kh,
                    split_idx,
                    num_splits,
                    q_heads,
                    q_heads_per_kv,
                    sq,
                    m_start + sub_start,
                    sub_valid,
                    num_kb == 0,
                    dtype,
                    sub_bm,
                    v_dim,
                    seq_major_q,
                    split_kv,
                    out_v2mte3,
                )

    # Drain persistent initial tokens cleanly at kernel exit
    with tla.cube():
        tla.wait_flag(qfree)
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
        _dec_cwait(s_free0, tla.pipes.FIX, split_m)
        _dec_cwait(s_free1, tla.pipes.FIX, split_m)
        _dec_cwait(o_free0, tla.pipes.FIX, split_m)
        _dec_cwait(o_free1, tla.pipes.FIX, split_m)
        tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        if tla.const_expr(split_m) or tla.arch.sub_block_idx() == 0:
            _dec_vwait(p_free0, tla.pipes.MTE3, split_m)
            _dec_vwait(p_free1, tla.pipes.MTE3, split_m)
            tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def flash_decode_combine_kernel(
    o_part: tla.Tensor,
    lse_part: tla.Tensor,
    out: tla.Tensor,
    lse: tla.Tensor,
    batch: tla.Int32,
    q_heads: tla.Int32,
    sq: tla.Int32,
    num_splits: tla.Int32,
    v_dim: tla.Constexpr = 128,
    seq_major_q: tla.Constexpr = True,
):
    """Lightweight pure-Vector combine kernel merging Split-KV partial outputs."""
    out_dtype = out.ptr.dtype
    n_vecs = v_dim // 64
    u_acc = tla.allocate(v_dim, tla.Float32, tla.AddressSpace.ub, 256)
    u_cur = tla.allocate(v_dim, tla.Float32, tla.AddressSpace.ub, 256)
    u_out = tla.allocate(v_dim, out_dtype, tla.AddressSpace.ub, 256)
    u_lse = tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256)
    u_m = tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256)
    u_l = tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256)
    u_w = tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256)
    u_out_lse = tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256)

    mte2_v = tla.flag("comb_mte2_v", tla.pipes.MTE2, tla.pipes.VECTOR)
    v_mte2 = tla.flag("comb_v_mte2", tla.pipes.VECTOR, tla.pipes.MTE2)
    v_mte3 = tla.flag("comb_v_mte3", tla.pipes.VECTOR, tla.pipes.MTE3)
    mte3_v = tla.flag("comb_mte3_v", tla.pipes.MTE3, tla.pipes.VECTOR)

    acc_t = tla.make_tensor(u_acc, tla.make_layout(tla.make_shape(v_dim), tla.make_stride(1)))
    cur_t = tla.make_tensor(u_cur, tla.make_layout(tla.make_shape(v_dim), tla.make_stride(1)))
    out_t = tla.make_tensor(u_out, tla.make_layout(tla.make_shape(v_dim), tla.make_stride(1)))
    lse_t = tla.make_tensor(u_lse, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    m_t = tla.make_tensor(u_m, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    l_t = tla.make_tensor(u_l, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    w_t = tla.make_tensor(u_w, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    out_lse_t = tla.make_tensor(u_out_lse, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))

    total_rows = batch * q_heads * sq
    out_seq_stride = q_heads * v_dim if tla.const_expr(seq_major_q) else v_dim
    out_head_stride = v_dim if tla.const_expr(seq_major_q) else sq * v_dim

    with tla.vector():
        tla.set_flag(v_mte2)
        tla.set_flag(mte3_v)
        for row in tla.range(tla.arch.block_idx(), total_rows, tla.arch.block_num()):
            s_idx = row % sq
            rem = row // sq
            h = rem % q_heads
            b = rem // q_heads

            # Online combine across splits in FP32
            tla.wait_flag(mte3_v)
            with tla.vec.func(mode="simd"):
                zero0 = tla.full(0.0, dtype=tla.Float32)
                neginf0 = tla.full(float("-inf"), dtype=tla.Float32)
                m_t.store(neginf0)
                l_t.store(zero0)
                for cc0 in tla.range_constexpr(n_vecs):
                    tla.tile_view(acc_t, tla.make_shape(64), tla.make_coord(cc0)).store(zero0)
                tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)

            for sp in tla.range(0, num_splits, 1):
                tla.wait_flag(v_mte2)
                part_l_off = ((b * num_splits + sp) * q_heads + h) * sq + s_idx
                part_o_off = part_l_off * v_dim
                gm_lp = tla.make_tensor(
                    lse_part.ptr + part_l_off,
                    tla.make_layout(tla.make_shape(1), tla.make_stride(1)),
                )
                gm_op = tla.make_tensor(
                    o_part.ptr + part_o_off,
                    tla.make_layout(tla.make_shape(v_dim), tla.make_stride(1)),
                )
                tla.copy(tla.tile_view(lse_t, tla.make_shape(1), tla.make_coord(0)), gm_lp)
                tla.copy(cur_t, gm_op)
                tla.set_flag(mte2_v)
                tla.wait_flag(mte2_v)

                with tla.vec.func(mode="simd"):
                    zero1 = tla.full(0.0, dtype=tla.Float32)
                    neginf1 = tla.full(float("-inf"), dtype=tla.Float32)
                    cur_lse = tla.tile_view(lse_t, tla.make_shape(1), tla.make_coord(0)).load(
                        tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                    )
                    old_m = m_t.load()
                    old_l = l_t.load()
                    new_m = tla.max(old_m, cur_lse)
                    safe_m = tla.where(tla.cmp(new_m, neginf1, mode="eq"), zero1, new_m)
                    alpha = tla.where(tla.cmp(old_l, zero1, mode="gt"), tla.exp(old_m - safe_m), zero1)
                    beta = tla.where(tla.cmp(cur_lse, neginf1, mode="gt"), tla.exp(cur_lse - safe_m), zero1)
                    new_l = old_l * alpha + beta
                    m_t.store(new_m)
                    l_t.store(new_l)
                    for cc1 in tla.range_constexpr(n_vecs):
                        a_tile = tla.tile_view(acc_t, tla.make_shape(64), tla.make_coord(cc1))
                        c_tile = tla.tile_view(cur_t, tla.make_shape(64), tla.make_coord(cc1))
                        a_tile.store(a_tile.load() * alpha + c_tile.load() * beta)
                    tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
                tla.set_flag(v_mte2)

            # Normalize and cast to out_dtype
            with tla.vec.func(mode="simd"):
                zero2 = tla.full(0.0, dtype=tla.Float32)
                one2 = tla.full(1.0, dtype=tla.Float32)
                neginf2 = tla.full(float("-inf"), dtype=tla.Float32)
                mask_io = tla.create_mask(pattern=tla.mask.ALL, dtype=out_dtype)
                m_val = m_t.load()
                l_val = l_t.load()
                valid_l = tla.cmp(l_val, zero2, mode="gt")
                safe_l = tla.where(valid_l, l_val, one2)
                inv_l = tla.where(valid_l, tla.div(one2, safe_l), zero2)
                final_lse = tla.where(valid_l, m_val + tla.log(safe_l), neginf2)
                out_lse_t.store(final_lse)
                for cc2 in tla.range_constexpr(n_vecs):
                    val = tla.tile_view(acc_t, tla.make_shape(64), tla.make_coord(cc2)).load() * inv_l
                    val_io = val.to(
                        out_dtype,
                        tla.params.CastParams(
                            sat_mode=tla.params.SatMode.NOSAT,
                            round_mode=tla.params.RoundMode.CAST_ROUND,
                            reg_slot=tla.params.RegSlot.ZERO,
                        ),
                    )
                    tla.tile_view(out_t, tla.make_shape(64), tla.make_coord(cc2)).store(
                        val_io,
                        tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32),
                        mask=mask_io,
                    )
            tla.set_flag(v_mte3)
            tla.wait_flag(v_mte3)

            o_off = b * q_heads * sq * v_dim + s_idx * out_seq_stride + h * out_head_stride
            l_off = (b * q_heads + h) * sq + s_idx
            gm_o = tla.make_tensor(
                out.ptr + o_off,
                tla.make_layout(tla.make_shape(v_dim), tla.make_stride(1)),
            )
            gm_l = tla.make_tensor(
                lse.ptr + l_off,
                tla.make_layout(tla.make_shape(1), tla.make_stride(1)),
            )
            tla.copy(gm_o, out_t)
            tla.copy(gm_l, tla.tile_view(out_lse_t, tla.make_shape(1), tla.make_coord(0)))
            tla.set_flag(mte3_v)

        tla.wait_flag(v_mte2)
        tla.wait_flag(mte3_v)
        tla.pipe_barrier(tla.pipes.ALL)
