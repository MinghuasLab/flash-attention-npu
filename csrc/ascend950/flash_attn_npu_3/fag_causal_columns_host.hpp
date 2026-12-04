// Copyright (c) 2026, Minghua Shen.
#pragma once
#include <algorithm>
#include <vector>
#include <cstdint>

namespace fag_causal_columns {

struct Column {
    int head, col, tiles;
    int start = 0;
    uint32_t firstRows = 0;
};

struct Plan {
    int steps = 0;
    std::vector<std::vector<Column>> lanes;
};

// A column visits increasing query rows on one lane. At absolute step t it
// writes row t + col - start. Distinct phases keep simultaneous writers apart.
inline Plan Make(const std::vector<int>& tiles, int cores, bool fillGaps = false)
{
    std::vector<Column> columns;
    for (int h = 0; h < static_cast<int>(tiles.size()); ++h) {
        for (int col = 0; col < tiles[h]; ++col)
            columns.push_back({h, col, tiles[h]});
    }
    std::stable_sort(columns.begin(), columns.end(),
                     [](const Column& a, const Column& b) { return a.tiles - a.col > b.tiles - b.col; });
    Plan plan;
    plan.lanes.resize(cores);
    std::vector<std::vector<int>> phases(tiles.size());
    std::vector<int> freeAt(cores);
    for (size_t i = 0; i < columns.size(); ++i) {
        int bestLane = 0, bestStart = 0x7fffffff;
        if (fillGaps) {
            // Keep the first free lane busy. Among columns with an unused dQ phase
            // at this step, take the longest one remaining in the sorted queue.
            size_t next = i;
            bestLane = std::min_element(freeAt.begin(), freeAt.end()) - freeAt.begin();
            bestStart = freeAt[bestLane];
            for (;;) {
                for (next = i; next < columns.size(); ++next) {
                    const auto& candidate = columns[next];
                    const auto& used = phases[candidate.head];
                    if (std::find(used.begin(), used.end(), candidate.col - bestStart) == used.end())
                        break;
                }
                if (next < columns.size())
                    break;
                ++bestStart;
            }
            std::rotate(columns.begin() + i, columns.begin() + next, columns.begin() + next + 1);
        } else {
            const Column& task = columns[i];
            const auto& used = phases[task.head];
            for (int lane = 0; lane < cores; ++lane) {
                int start = freeAt[lane];
                while (start < bestStart && std::find(used.begin(), used.end(), task.col - start) != used.end())
                    ++start;
                if (start < bestStart) {
                    bestLane = lane;
                    bestStart = start;
                }
            }
        }
        Column task = columns[i];
        task.start = bestStart;
        phases[task.head].push_back(task.col - bestStart);
        freeAt[bestLane] = bestStart + task.tiles - task.col;
        plan.lanes[bestLane].push_back(task);
    }
    plan.steps = *std::max_element(freeAt.begin(), freeAt.end());
    std::vector<std::vector<int>> earliest(tiles.size());
    for (size_t h = 0; h < tiles.size(); ++h)
        earliest[h].assign(tiles[h], plan.steps);
    for (const auto& lane : plan.lanes) {
        for (const Column& task : lane) {
            for (int row = task.col; row < task.tiles; ++row) {
                auto& first = earliest[task.head][row];
                first = std::min(first, task.start + row - task.col);
            }
        }
    }
    for (auto& lane : plan.lanes) {
        for (Column& task : lane) {
            for (int row = task.col; row < task.tiles; ++row) {
                if (task.start + row - task.col == earliest[task.head][row])
                    task.firstRows |= uint32_t{1} << row;
            }
        }
    }
    return plan;
}
} // namespace fag_causal_columns
