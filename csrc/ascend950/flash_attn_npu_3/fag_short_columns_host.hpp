#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace fag_short_columns {

// A column owns four row groups. Assign contiguous groups to each lane, then
// edge-color (KV column, group time) to select a distinct query row per writer.
inline std::vector<uint32_t> Make(int heads, int kvHeads, int groups, int cores)
{
    constexpr int rows = 4;
    const int units = heads * rows * rows;
    if (cores <= 0)
        return {};
    const int steps = (units + cores - 1) / cores;
    if (steps < rows || steps > 16)
        return {};
    const int side = std::max(rows, steps);
    std::vector<int> jobs(steps * cores, -1);
    int cursor = 0;
    for (int lane = 0; lane < cores; ++lane) {
        const int count = units / cores + (lane < units % cores);
        for (int t = 0; t < count; ++t)
            jobs[t * cores + lane] = cursor++ / rows;
    }
    std::vector<uint32_t> entries(steps * groups * cores);
    for (int head = 0; head < heads; ++head) {
        std::vector<std::vector<int>> edges(side, std::vector<int>(side));
        std::vector<std::vector<int>> laneFor(rows, std::vector<int>(steps, -1));
        std::vector<int> colCount(side), timeCount(side);
        for (int t = 0; t < steps; ++t) {
            for (int lane = 0; lane < cores; ++lane) {
                const int job = jobs[t * cores + lane];
                if (job < 0 || job / rows != head)
                    continue;
                const int col = job % rows;
                if (laneFor[col][t] != -1)
                    return {};
                laneFor[col][t] = lane;
                ++edges[col][t];
                ++colCount[col];
                ++timeCount[t];
            }
        }
        // Complete the graph to a regular square multigraph. Removing one
        // perfect matching leaves another regular graph until all rows are used.
        int time = 0;
        for (int col = 0; col < side; ++col) {
            while (colCount[col] < rows) {
                while (time < side && timeCount[time] == rows)
                    ++time;
                if (time == side)
                    return {};
                ++edges[col][time];
                ++colCount[col];
                ++timeCount[time];
            }
        }
        for (int row = 0; row < rows; ++row) {
            std::vector<int> matched(side, -1);
            auto match = [&](auto&& self, int col, std::vector<bool>& seen) -> bool {
                for (int t = 0; t < side; ++t) {
                    if (edges[col][t] == 0 || seen[t])
                        continue;
                    seen[t] = true;
                    if (matched[t] < 0 || self(self, matched[t], seen)) {
                        matched[t] = col;
                        return true;
                    }
                }
                return false;
            };
            for (int col = 0; col < side; ++col) {
                std::vector<bool> seen(side);
                if (!match(match, col, seen))
                    return {};
            }
            for (int t = 0; t < side; ++t) {
                const int col = matched[t];
                --edges[col][t];
                if (col >= rows || t >= steps || laneFor[col][t] < 0)
                    continue;
                const int lane = laneFor[col][t];
                for (int g = 0; g < groups; ++g) {
                    entries[(t * groups + g) * cores + lane] =
                        (1U << 24) | ((head / kvHeads) << 16) | ((head % kvHeads) << 12) | (g << 8) | (col << 4) | row;
                }
            }
        }
    }
    return entries;
}
// Seven lanes handle the ten triangular (key column, query row) pairs of
// each of two KV heads. Each four-step phase traverses all four query heads.
inline std::vector<uint32_t> MakeCausalPairs(int heads, int kvHeads, int cores)
{
    struct Job {
        int head, col, row;
    };
    static constexpr Job phase[7][3] = {{{0, 0, 1}, {0, 0, 0}, {0, 0, 2}}, {{0, 1, 2}, {0, 1, 3}, {0, 1, 1}},
                                        {{0, 2, 3}, {0, 2, 2}, {0, 3, 3}}, {{1, 0, 2}, {1, 0, 0}, {1, 0, 3}},
                                        {{1, 1, 3}, {1, 1, 2}, {1, 1, 1}}, {{1, 3, 3}, {1, 2, 3}, {1, 2, 2}},
                                        {{0, 0, 3}, {1, 0, 1}, {-1, 0, 0}}};
    if (kvHeads <= 0 || heads % 2 || cores != 7 * (heads / 2))
        return {};
    std::vector<uint32_t> entries(12 * cores);
    for (int step = 0; step < 12; ++step) {
        for (int lane = 0; lane < cores; ++lane) {
            const auto job = phase[lane % 7][step / 4];
            if (job.head < 0)
                continue;
            const uint32_t head = 2 * (lane / 7) + job.head;
            const uint32_t group = (step + job.col) % 4;
            entries[step * cores + lane] = (1U << 24) | ((head / kvHeads) << 16) | ((head % kvHeads) << 12) |
                                           (group << 8) | (job.col << 4) | job.row;
        }
    }
    return entries;
}
// Two KV heads contain 128 tiles. Seven lanes finish them in 19 rounds.
// Keep each lane on a contiguous run of KV columns. A column-specific
// permutation of the sixteen query tiles separates simultaneous dQ writers.
inline std::vector<uint32_t> MakeNineteenRoundPairs(int heads, int kvHeads, int cores)
{
    constexpr int begin[] = {0, 18, 37, 56, 74, 93, 112, 128};
    constexpr int rotation[] = {0, 10, 15, 0, 13, 15, 0, 1};
    if (kvHeads <= 0 || heads % 2 || cores != 7 * (heads / 2))
        return {};
    std::vector<uint32_t> entries(19 * cores);
    for (int lane = 0; lane < cores; ++lane) {
        const int local = lane % 7;
        for (int ordinal = begin[local]; ordinal < begin[local + 1]; ++ordinal) {
            const int step = ordinal - begin[local];
            const int column = ordinal / 16;
            const int head = (lane / 7) * 2 + column / 4;
            const int query = (ordinal + rotation[column]) % 16;
            entries[step * cores + lane] = (1U << 24) | ((head / kvHeads) << 16) | ((head % kvHeads) << 12) |
                                           ((query % 4) << 8) | ((column % 4) << 4) | (query / 4);
        }
    }
    return entries;
}

} // namespace fag_short_columns
