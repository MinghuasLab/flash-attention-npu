#pragma once

// Rank packed batches by estimated work and pair heavier groups with lighter groups
// when the launch needs a partial second wave. Each group has one owner.
class PackedHeadOwner {
  public:
    __aicore__ void Init(int32_t batches, int32_t groupsPerBatch, int32_t cores, bool causal,
                         __gm__ const int32_t* qEnds, __gm__ const int32_t* kEnds)
    {
        const int64_t groups = static_cast<int64_t>(batches) * groupsPerBatch;
        if (batches < 2 || batches > MaxBatches || groups <= cores || groups >= 2 * cores ||
            qEnds[batches - 1] / batches < 512) {
            return;
        }
        int64_t work[MaxBatches];
        int32_t previousQ = 0;
        int32_t previousK = 0;
        bool variable = false;
        for (int32_t i = 0; i < batches; ++i) {
            const int32_t endQ = qEnds[i];
            const int32_t endK = kEnds[i];
            const int64_t qTiles = (endQ - previousQ + 127) / 128;
            const int64_t kTiles = (endK - previousK + 127) / 128;
            work[i] = causal ? qTiles * (qTiles + 1) / 2 : qTiles * kTiles;
            variable = variable || (i > 0 && work[i] != work[0]);
            previousQ = endQ;
            previousK = endK;
        }
        if (!variable) {
            return;
        }
        // Break ties by batch index so cube and vector cores agree on ownership.
        for (int32_t i = 0; i < batches; ++i) {
            int32_t rank = 0;
            for (int32_t j = 0; j < batches; ++j) {
                rank += work[j] > work[i] || (work[j] == work[i] && j < i);
            }
            batchRank_[i] = rank;
        }
        balance_ = true;
    }

    __aicore__ int32_t Get(int32_t batch, int32_t group, int32_t groupsPerBatch, int32_t cores) const
    {
        if (!balance_) {
            return (static_cast<int64_t>(batch) * groupsPerBatch + group) % cores;
        }
        const int32_t rank = batchRank_[batch] * groupsPerBatch + group;
        return rank < cores ? rank : 2 * cores - 1 - rank;
    }

  private:
    static constexpr int32_t MaxBatches = 16;
    int32_t batchRank_[MaxBatches];
    bool balance_ = false;
};
