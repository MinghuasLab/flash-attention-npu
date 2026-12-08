#pragma once

#include <cstdint>

#include <catlass/detail/macros.hpp>

// Align cut boundaries to K panels if that does not increase the maximum number of K tiles per cube.
CATLASS_HOST_DEVICE constexpr uint64_t FagV2DenseCutAlignment(uint64_t totalKTiles, uint64_t kTilesPerHead,
                                                              uint32_t cubeCount)
{
    const uint64_t maxKTilesPerCube = (totalKTiles + cubeCount - 1) / cubeCount;
    if (kTilesPerHead % 4 == 0 && maxKTilesPerCube % 4 == 0) {
        return 4;
    }
    return kTilesPerHead % 2 == 0 && maxKTilesPerCube % 2 == 0 ? 2 : 1;
}

// Partition uniform packed attention into contiguous ranges of K tiles per head.
// Each partition owns its K tiles and writes its dQ contribution to a separate plane.
class UniformKvPartition {
  public:
    struct Rectangle {
        uint32_t batch;
        uint32_t head;
        uint32_t qTile;
        uint32_t kTile;
        uint32_t qCount;
        uint32_t kCount;
        uint32_t firstK;
        bool causal;

        __aicore__ int32_t Columns(int32_t rowOffset, int32_t rows) const
        {
            const int32_t visible = static_cast<int32_t>(qTile) + rowOffset + rows - static_cast<int32_t>(kTile);
            const auto columns = static_cast<int32_t>(kCount);
            return causal && visible < columns ? visible : columns;
        }

        __aicore__ bool IsRectangular(int32_t rowOffset, int32_t rows, int32_t columns) const
        {
            return !causal || rows == 1 || kTile + columns < qTile + rowOffset + rows;
        }
    };

    __aicore__ void Init(uint32_t batch, uint32_t heads, uint32_t qTiles, uint32_t kTiles, uint32_t cubeIndex,
                         uint32_t cubes, bool causal, bool tall, bool exclusiveColumns = false,
                         bool partitionColumns = false, __gm__ const uint64_t* causalCuts = nullptr)
    {
        // Causal columns beyond the last query tile have no visible work.
        kTiles = causal && kTiles > qTiles ? qTiles : kTiles;
        heads_ = heads;
        qTiles_ = qTiles;
        kTiles_ = kTiles;
        causal_ = causal;
        tall_ = tall;
        exclusiveColumns_ = exclusiveColumns;
        partitionColumns_ = partitionColumns;
        if (exclusiveColumns_) {
            cursor_ = static_cast<uint64_t>(cubeIndex) * kTiles;
            end_ = static_cast<uint64_t>(batch) * heads * kTiles;
            headStep_ = static_cast<uint64_t>(cubes) * kTiles;
            return;
        }
        const uint64_t headWeight = CausalPrefix(kTiles);
        if (headWeight == 0) {
            cursor_ = 0;
            end_ = 0;
            return;
        }
        const uint64_t total = static_cast<uint64_t>(batch) * heads * headWeight;
        if (causalCuts != nullptr) {
            cursor_ = causalCuts[cubeIndex];
            end_ = causalCuts[cubeIndex + 1];
        } else if (!causal_ && qTiles >= 16) {
            const uint64_t alignment = FagV2DenseCutAlignment(total, kTiles, cubes);
            const uint64_t panels = total / alignment;
            cursor_ = panels * cubeIndex / cubes * alignment;
            end_ = panels * (cubeIndex + 1) / cubes * alignment;
        } else {
            cursor_ = TileBoundary(total * cubeIndex / cubes, headWeight);
            end_ = TileBoundary(total * (cubeIndex + 1) / cubes, headWeight);
        }
        if (cursor_ < end_) {
            StartHead();
        }
    }

    __aicore__ bool Next(Rectangle& rectangle)
    {
        if (cursor_ >= end_) {
            return false;
        }
        const uint64_t head = cursor_ / kTiles_;
        const uint32_t remainingQ = qTiles_ - qCursor_;
        const uint32_t qCount = tall_ && remainingQ >= 4 ? 4 : remainingQ >= 2 ? 2 : 1;
        if (exclusiveColumns_) {
            constexpr uint32_t columnWidth = 4;
            const uint32_t remaining = kTiles_ - kCursor_;
            const uint32_t columns = remaining < columnWidth ? remaining : columnWidth;
            rectangle = {static_cast<uint32_t>(head / heads_),
                         static_cast<uint32_t>(head % heads_),
                         qCursor_,
                         kCursor_,
                         qCount,
                         columns,
                         0,
                         false};
            qCursor_ += qCount;
            if (qCursor_ == qTiles_) {
                qCursor_ = 0;
                kCursor_ += columns;
                if (kCursor_ == kTiles_) {
                    kCursor_ = 0;
                    cursor_ += headStep_;
                }
            }
            return true;
        }
        if (partitionColumns_) {
            constexpr uint32_t columnWidth = 4;
            const uint32_t remaining = kEnd_ - kCursor_;
            const uint32_t columns = remaining < columnWidth ? remaining : columnWidth;
            const uint32_t visible = causal_ ? qCursor_ + qCount - kCursor_ : columns;
            const uint32_t visibleColumns = causal_ && visible < columns ? visible : columns;
            rectangle = {static_cast<uint32_t>(head / heads_),
                         static_cast<uint32_t>(head % heads_),
                         qCursor_,
                         kCursor_,
                         qCount,
                         visibleColumns,
                         firstK_,
                         causal_};
            qCursor_ += qCount;
            if (qCursor_ == qTiles_) {
                kCursor_ += columns;
                qCursor_ = causal_ ? kCursor_ : 0;
                if (kCursor_ == kEnd_) {
                    cursor_ += kEnd_ - firstK_;
                    if (cursor_ < end_) {
                        StartHead();
                    }
                }
            }
            return true;
        }
        const uint32_t maxK = 16 / qCount;
        const uint32_t qEnd = qCursor_ + qCount;
        const uint32_t visibleEnd = causal_ && qEnd < kEnd_ ? qEnd : kEnd_;
        const uint32_t remaining = visibleEnd - kCursor_;
        const uint32_t kCount = remaining < maxK ? remaining : maxK;
        rectangle = {static_cast<uint32_t>(head / heads_),
                     static_cast<uint32_t>(head % heads_),
                     qCursor_,
                     kCursor_,
                     qCount,
                     kCount,
                     firstK_,
                     causal_};
        kCursor_ += kCount;
        if (kCursor_ == visibleEnd) {
            qCursor_ += qCount;
            kCursor_ = firstK_;
            if (qCursor_ == qTiles_) {
                cursor_ += kEnd_ - firstK_;
                if (cursor_ < end_) {
                    StartHead();
                }
            }
        }
        return true;
    }

  private:
    __aicore__ uint64_t CausalPrefix(uint32_t tiles) const
    {
        return causal_ ? static_cast<uint64_t>(tiles) * (2ULL * qTiles_ + 1 - tiles) / 2 : tiles;
    }

    __aicore__ uint64_t TileBoundary(uint64_t weight, uint64_t headWeight) const
    {
        const uint64_t head = weight / headWeight;
        const uint64_t localWeight = weight % headWeight;
        if (!causal_) {
            return head * kTiles_ + localWeight;
        }
        uint32_t low = 0;
        uint32_t high = kTiles_;
        while (low < high) {
            const uint32_t mid = (low + high) / 2;
            if (CausalPrefix(mid) < localWeight) {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        return head * kTiles_ + low;
    }

    __aicore__ void StartHead()
    {
        firstK_ = cursor_ % kTiles_;
        const uint64_t maxCount = kTiles_ - firstK_;
        const uint64_t count = end_ - cursor_ < maxCount ? end_ - cursor_ : maxCount;
        kEnd_ = firstK_ + count;
        qCursor_ = causal_ ? firstK_ : 0;
        kCursor_ = firstK_;
    }

    bool causal_ = false;
    bool tall_ = false;
    bool exclusiveColumns_ = false;
    bool partitionColumns_ = false;
    uint64_t headStep_ = 0;
    uint64_t cursor_ = 0;
    uint64_t end_ = 0;
    uint32_t heads_ = 0;
    uint32_t qTiles_ = 0;
    uint32_t kTiles_ = 0;
    uint32_t qCursor_ = 0;
    uint32_t kCursor_ = 0;
    uint32_t firstK_ = 0;
    uint32_t kEnd_ = 0;
};
