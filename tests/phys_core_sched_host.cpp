// SPDX-License-Identifier: Apache-2.0
#include "phys_core_sched.hpp"

#include <array>
#include <cassert>
#include <cstdio>
#include <limits>

using namespace fa4_phys_sched;

int main()
{
    // Exercise compact input arrays with non-contiguous, high physical IDs.
    const uint32_t ids[] = {31, 3};
    const double weights[] = {0.8, 1.2};
    std::array<uint8_t, kCtrlTailBytes + 2> buffer;
    buffer.fill(0xAB);
    auto* ptr = buffer.data() + 1;
    auto build = [&](uint32_t full, uint32_t tail, const double* w = nullptr, uint32_t mode = kModePhysTable) {
        return BuildDeficitWeightedJobTable(ptr, 2, ids, w ? w : weights, full, tail, 0.5, mode);
    };

    assert(!build(UINT32_MAX, 2));
    assert(!build(512, 1));
    assert(!build(0, 0));
    assert(build(1, 1, nullptr, kModeUniform));
    assert(ptr[0] == kModeUniform);
    assert(build(1, 1, nullptr, kModeCalUniform));
    assert(ptr[0] == kModeCalUniform);
    assert(!build(512, 1, nullptr, kModeCalPhysTable));
    assert(ptr[0] == kModeCalUniform);
    const double invalid[] = {std::numeric_limits<double>::infinity(), 1.0};
    assert(!build(1, 0, invalid));
    const uint32_t repeatedIds[] = {31, 31};
    assert(!BuildDeficitWeightedJobTable(ptr, 2, repeatedIds, weights, 4, 1, 0.5, kModePhysTable));
    const uint32_t invalidIds[] = {32, 3};
    assert(!BuildDeficitWeightedJobTable(ptr, 2, invalidIds, weights, 4, 1, 0.5, kModePhysTable));
    assert(ptr[0] == kModeUniform);
    const double tiny[] = {1e-310, 1e-310};
    assert(build(512, 0, tiny, kModeCalPhysTable));
    assert(ptr[0] == kModeCalPhysTable);
    assert(buffer.front() == 0xAB && buffer.back() == 0xAB);
    assert(build(200, 11));
    assert(buffer.front() == 0xAB && buffer.back() == 0xAB);
    return std::fwrite(ptr, 1, kCtrlTailBytes, stdout) == kCtrlTailBytes ? 0 : 1;
}
