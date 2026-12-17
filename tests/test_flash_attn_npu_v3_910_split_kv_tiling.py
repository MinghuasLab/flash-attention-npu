# Copyright (c) 2026, Minghua Shen.

"""Run the 910 Split-KV scheduler and tree-mask batch traversal on the host."""

from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.fixture(scope="module")
def schedule(tmp_path_factory):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("a C++ compiler is required for the 910 host tiling test")
    root = Path(__file__).resolve().parents[1]
    work = tmp_path_factory.mktemp("tiling910")
    source = work / "schedule.cpp"
    source.write_text(r"""
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <vector>
#include "ascend910/flash_attn_npu_3/fa_split.h"
#include "custom_mask/ascend910/tree_mask_split.h"

int main(int argc, char **argv) {
    if (argc < 5 || (argc - 3) % 2 != 0) return 5;
    const int batch = (argc - 3) / 2;
    std::vector<int32_t> q(batch), kv(batch);
    for (int b = 0; b < batch; ++b) {
        q[b] = std::atoi(argv[b + 3]);
        kv[b] = std::atoi(argv[b + 3 + batch]);
    }
    fa_split::SplitContext ctx{};
    ctx.batch_size = batch;
    ctx.num_heads = 4;
    ctx.num_heads_k = std::atoi(argv[2]);
    ctx.head_size_v = 64;
    ctx.seqlen_q = *std::max_element(q.begin(), q.end());
    ctx.seqlens_q_cpu = q.data();
    ctx.seqlens_k_cpu = kv.data();
    ctx.blockDim = 24;
    ctx.num_splits = std::atoi(argv[1]);
    FAInferTilingData t{};
    t.batch = batch;
    fa_split::splitBN2S1GS2(&t, ctx);
    if (!t.needCoreNum || t.needCoreNum > ctx.blockDim) return 1;

    // Count cores visiting each batch, including cores that share a split request.
    std::vector<int> original(batch), tree(batch);
    for (uint32_t i = 0; i < t.needCoreNum; ++i) {
        const auto& task = t.coreInfo[i];
        if (task.startBIdx < 0 || task.endBIdx >= batch) return 2;
        for (int b = task.startBIdx; b <= task.endBIdx; ++b) ++original[b];
        auto range = fa_tree_mask::IncludeEmptyBatches(&t, i, task.startBIdx, task.endBIdx);
        if (range.first > range.last || range.last >= t.batch) return 3;
        for (uint32_t b = range.first; b <= range.last; ++b) ++tree[b];
    }
    for (uint32_t i = 0; i < t.totalSplitNodeNum; ++i) {
        if (!kv.at(t.splitInfo[i].batchIdx)) return 4;
    }
    std::cout << t.needCoreNum << ' ' << t.totalSplitNodeNum;
    for (auto count : original) std::cout << ' ' << count;
    for (auto count : tree) std::cout << ' ' << count;
}
""")
    binary = work / "schedule.exe"
    include = root / "csrc"
    subprocess.run(
        [compiler, "-std=c++17", "-I", str(include), str(source), "-o", str(binary)], check=True
    )

    def run(splits, lengths, kv_heads=1, q_lengths=None):
        q_lengths = q_lengths or (1,) * len(lengths)
        assert len(q_lengths) == len(lengths)
        args = [str(binary), str(splits), str(kv_heads), *map(str, q_lengths), *map(str, lengths)]
        result = subprocess.check_output(args, text=True)
        cores, merges, *counts = map(int, result.split())
        return cores, merges, counts[: len(lengths)], counts[len(lengths) :]

    return run


@pytest.mark.parametrize("splits,parts", [(1, 1), (2, 2), (3, 2)])
@pytest.mark.parametrize("lengths", [(0, 2048), (2048, 0), (0, 2048, 0, 0, 2048, 0)])
def test_fixed_split_keeps_upstream_schedule(schedule, splits, parts, lengths):
    # Four 512-token blocks with a budget of three yield two actual segments.
    cores, merges, original, tree = schedule(splits, lengths)
    live = sum(n != 0 for n in lengths)
    assert cores == parts * live
    assert merges == (live if parts > 1 else 0)
    assert original == [parts if n else 0 for n in lengths]
    assert tree == [parts if n else 1 for n in lengths]


def test_three_way_split_with_moving_empty_batches(schedule):
    for lengths in ((0, 1536, 1536, 0), (1536, 0, 0, 1536)):
        cores, merges, original, tree = schedule(3, lengths, kv_heads=2, q_lengths=(1, 2, 3, 1))
        # Two live requests, each with two KV heads and three splits per head.
        assert (cores, merges) == (12, 4)
        assert original == [6 if n else 0 for n in lengths]
        assert tree == [6 if n else 1 for n in lengths]


@pytest.mark.parametrize("splits", [0, 1, 3, 8])
def test_no_duplicate_empty_visits(schedule, splits):
    # Eight requested splits on four long requests exceed the 24-core budget
    # and fall back to automatic scheduling, which already visits empty requests.
    for lengths in ((0, 16384, 0, 16384, 16384, 16384, 0), (1537, 2048)):
        _, _, original, tree = schedule(splits, lengths)
        assert tree == [count if n else 1 for n, count in zip(lengths, original)]
        if splits in (0, 8):
            assert tree == original
