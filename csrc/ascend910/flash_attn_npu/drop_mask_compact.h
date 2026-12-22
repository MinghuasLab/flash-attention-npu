// Copyright (c) 2026, Minghua Shen.

#ifndef DROP_MASK_COMPACT_H
#define DROP_MASK_COMPACT_H

#include <cstdint>

// Per-batch metadata for the compact (ragged TND) dropout mask layout.
// Sample b stores Hq * Q_b rows, each row packed into ceil(K_b / 8) bytes.
// Shared by Host builders and device kernels (plain-old-data layout).
struct DropMaskBatchMeta {
    uint64_t baseBytes;
    uint32_t rowBytes;
    uint32_t qSeqlen;
};

static_assert(sizeof(DropMaskBatchMeta) == 16, "DropMaskBatchMeta must stay 16 bytes");

#endif
