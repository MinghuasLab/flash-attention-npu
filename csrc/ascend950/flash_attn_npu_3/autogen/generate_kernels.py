# Copyright (c) 2026, Minghua Shen.

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

# Split Ascend 950 kernel template instantiations across compiler jobs.
# FA3 and FA4 share the generic, column and MLA backward objects.
# The planned TND launches belong to FA3 only.

# dtype key -> C++ type token
DTYPE_MAP = {
    "fp16": "half",
    "bf16": "bfloat16_t",
    "fp8": "float8_e4m3_t",
}

# layout key -> (display name, Format token)
LAYOUTS = [
    ("bsnd", "BSND", "Format::BSND"),
    ("tnd", "TND", "Format::TND"),
    ("bnsd", "BNSD", "Format::BNSD"),
]

PRELUDE = "// Copyright (c) 2026, Minghua Shen.\n"


@dataclass
class Kernel:
    dtype: str
    layout: str
    filename: str
    content: str


def fwd_kernel(dtype_key: str, layout: tuple) -> Kernel:
    ctype = DTYPE_MAP[dtype_key]
    layout_key, display, fmt = layout
    content = (
        PRELUDE + f"// v3 (950) forward FAInfer dispatch, {dtype_key} x {display} variant.\n"
        "// One explicit instantiation per translation unit so the FAInfer / FAInferDn\n"
        "// kernel templates compile in parallel across cores; head_dim is a runtime\n"
        "// tiling axis (not a template parameter), so it is not a generation axis.\n\n"
        + '#include "fwd_dispatch_impl.hpp"\n\n'
        + f"template void launch_fwd_impl<{ctype}, {fmt}>(\n"
        "    const FwdLaunchArgs &a);\n"
    )
    return Kernel(
        dtype=dtype_key,
        layout=layout_key,
        filename=f"fwd_dispatch_{dtype_key}_{layout_key}.cpp",
        content=content,
    )


def backward_kernels(dtype_key: str, layout: tuple) -> List[Kernel]:
    """Bound the number of device instantiations seen by a single compiler process."""
    key, display, _ = layout
    ctype = DTYPE_MAP[dtype_key]
    token = f"fag_bwd::Layout::{display}"
    prefix = f"bwd_dispatch_{dtype_key}_{key}"
    kernels = []

    def emit(suffix, header, function, args="const fag_bwd::LaunchArgs&"):
        kernels.append(
            Kernel(
                dtype_key,
                key,
                f"{prefix}_{suffix}.cpp",
                PRELUDE + f'#include "{header}.hpp"\n\n'
                f"template void fag_bwd::{function}({args});\n",
            )
        )

    # Mask stays a runtime switch within a pair. Deterministic single-vector
    # launches exist only for BF16 head-owned TND, handled separately below.
    generic = "fag_bwd_dispatch_impl"
    for mode, det, single in (
        ("dual", "false", "false"),
        ("single", "false", "true"),
        ("det", "true", "false"),
    ):
        for suffix, softcap in (("", "false"), ("_softcap", "true")):
            emit(
                mode + suffix,
                generic,
                f"LaunchGenericPair<{ctype}, {token}, {det}, {single}, {softcap}>",
            )
    if key == "tnd" and dtype_key == "bf16":
        emit("head_owned", generic, f"LaunchHeadOwned<{ctype}>", "const fag_bwd::LaunchArgs&, bool")

    emit("mla", "fag_bwd_mla_dispatch_impl", f"LaunchMla<{ctype}, {token}>")
    if key == "bnsd":
        return kernels

    columns = "fag_bwd_column_dispatch"

    def column(suffix, params):
        emit("columns" + suffix, columns, f"LaunchColumnPair<{ctype}, {token}, {params}>")

    column("", "false")
    column("_softcap", "true")
    if key == "tnd":
        column("_short_pair", "false, 0, 0, 4")
    if dtype_key == "bf16":
        emit("columns_specialized", columns, f"LaunchBf16Special<{token}>")
        for group in (1, 4):
            column(f"_group{group}", f"false, 0, {group}")
        for dim in (128, 256):
            column(f"_d{dim}", f"false, {dim}")
    return kernels


def bwd_planned_kernel(dtype_key: str) -> Kernel:
    ctype = DTYPE_MAP[dtype_key]
    content = (
        PRELUDE + '#include "fag_bwd_dispatch_impl.hpp"\n\n'
        f"template void fag_bwd::LaunchPlanned<{ctype}>(const fag_bwd::LaunchArgs&, bool);\n"
    )
    return Kernel(dtype_key, "tnd", f"fag_bwd_planned_{dtype_key}.cpp", content)


def get_all_kernels() -> List[Kernel]:
    bwd_dtypes = ("fp16", "bf16")
    return (
        [fwd_kernel(dtype, layout) for dtype in DTYPE_MAP for layout in LAYOUTS]
        + [
            kernel
            for dtype in bwd_dtypes
            for layout in LAYOUTS
            for kernel in backward_kernels(dtype, layout)
        ]
        + [bwd_planned_kernel(dtype) for dtype in bwd_dtypes]
    )


def main(output_dir: Optional[str]) -> None:
    output_dir = Path(output_dir or "build/generated/ascend950/flash_attn_npu_3/autogen")
    output_dir.mkdir(parents=True, exist_ok=True)
    for kernel in get_all_kernels():
        (output_dir / kernel.filename).write_text(kernel.content)
    print(f"Generated {len(get_all_kernels())} dispatch TUs in {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="generate_kernels",
        description="Generate v3 (950) forward and backward dispatch template instantiations.",
    )
    parser.add_argument(
        "-o",
        "--output_dir",
        help="Output directory for dispatch files (under build/generated by default).",
    )
    args = parser.parse_args()
    main(args.output_dir)
