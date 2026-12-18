# Copyright (c) 2026, Minghua Shen.

"""Ascend 950 host scheduling regressions. No torch or NPU required."""

from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.fixture(scope="module")
def schedule(tmp_path_factory):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("a C++ compiler is required for the 950 host tiling test")
    root = Path(__file__).resolve().parents[1]
    work = tmp_path_factory.mktemp("tiling950")
    source = work / "schedule.cpp"
    source.write_text(r"""
#include <cstdlib>
#include "fused_task.h"
#include "tiling.cpp"

int main(int argc, char **argv) {
    if (argc != 6) return 1;
    const int32_t cuQ[] = {0, 1, 2};
    const int32_t kv[] = {std::atoi(argv[4]), std::atoi(argv[5])};
    optiling::FAInferContext ctx{};
    ctx.embeddingSize = ctx.embeddingSizeV = std::atoi(argv[1]);
    ctx.numSplits = std::atoi(argv[2]);
    ctx.hasCustomMask = std::atoi(argv[3]) != 0;
    ctx.maskType = optiling::MaskType::NO_MASK;
    ctx.layout = FwdLayout::TND;
    ctx.pagedCacheFlag = true;
    ctx.lseFlag = true;
    ctx.batch = 2;
    ctx.numHeads = ctx.kvHeads = 1;
    ctx.blockSize = 128;
    ctx.numBlocks = 32;
    ctx.maxNumBlocksPerBatch = 16;
    ctx.qSeqlenList = cuQ;
    ctx.kvSeqlenList = kv;
    ctx.maxQSeqlen = 1;
    ctx.maxKvSeqlen = std::max(kv[0], kv[1]);
    ctx.flashDecodeFlag = true;

    optiling::FAInferTiling tiler(ctx);
    tiler.SetCoreNum(24);
    FAInferTilingData t{};
    tiler.DoTiling(t);
    // One base task per request. Count which cores actually visit each request.
    if (t.fdBaseTaskNum != 2 || t.fdActiveCoreNum > MAX_FD_ACTIVE_CORE_NUM) return 2;
    int visits[2] = {};
    for (uint32_t i = 0; i < t.fdActiveCoreNum; ++i) {
        const auto& s = t.fdDecodeSchedules[i];
        if (s.baseTaskStart < 0 || s.baseTaskEnd > 2) return 3;
        for (int b = s.baseTaskStart; b < s.baseTaskEnd; ++b) ++visits[b];
    }
    std::cout << t.flashDecodeFlag << ' ' << visits[0] << ' ' << visits[1];
}
""")
    binary = work / "schedule.exe"
    include = root / "csrc/ascend950/flash_attn_npu_3"
    subprocess.run(
        [compiler, "-std=c++17", "-I", str(include), str(source), "-o", str(binary)], check=True
    )

    def run(dim, splits, custom, lengths):
        args = [dim, splits, int(custom), *lengths]
        result = subprocess.check_output([str(binary), *map(str, args)], text=True)
        return tuple(map(int, result.split()))

    return run


@pytest.mark.parametrize("empty", [0, 1])
@pytest.mark.parametrize("dim", [64, 128])
def test_fixed_split_empty_kv_mask_isolation(schedule, dim, empty):
    lengths = [2048, 2048]
    lengths[empty] = 0
    # Upstream falls back to ordinary FA with two candidates for two requests.
    assert schedule(dim, 2, False, lengths) == (0, 0, 0)
    # With three splits upstream only schedules the non-empty request.
    upstream_visits = [3, 3]
    upstream_visits[empty] = 0
    assert schedule(dim, 3, False, lengths) == (1, *upstream_visits)
    for splits in (2, 3):
        visits = [splits, splits]
        visits[empty] = 1
        assert schedule(dim, splits, True, lengths) == (1, *visits)


def test_empty_kv_other_schedules_unchanged(schedule):
    # D512 already keeps the empty task without a custom mask.
    assert schedule(512, 2, False, [0, 2048]) == (1, 1, 2)
    for custom in (False, True):
        assert schedule(128, 0, custom, [0, 2048]) == (1, 1, 16)
        assert schedule(128, 3, custom, [1024, 2048]) == (1, 3, 3)
