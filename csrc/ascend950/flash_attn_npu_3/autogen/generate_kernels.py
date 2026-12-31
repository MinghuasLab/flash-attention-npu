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


def bwd_kernel(dtype_key: str, layout: tuple, deterministic: bool) -> Kernel:
    ctype = DTYPE_MAP[dtype_key]
    layout_key, display, _ = layout
    det = "true" if deterministic else "false"
    suffix = "_det" if deterministic else ""
    # Only non-deterministic BNSD can split a BAND column across cores.
    band = (
        "#define FAG_BAND_SCHEDULE_KERNEL\n" if layout_key == "bnsd" and not deterministic else ""
    )
    content = (
        PRELUDE + f"// v3 (950) backward dispatch, {dtype_key} x {display} variant.\n\n"
        f'{band}#include "fag_bwd_dispatch_impl.hpp"\n\n'
        f"template void fag_bwd::LaunchGeneric<{ctype}, fag_bwd::Layout::{display}, {det}>(\n"
        "    const fag_bwd::LaunchArgs&, bool);\n"
    )
    return Kernel(
        dtype_key, layout_key, f"bwd_dispatch_{dtype_key}_{layout_key}{suffix}.cpp", content
    )


def bwd_dense_kernel(dtype_key: str) -> Kernel:
    ctype = DTYPE_MAP[dtype_key]
    content = (
        PRELUDE + f"// v3 (950) fixed-dimension backward kernels, {dtype_key} variant.\n"
        '#include "fag_bwd_dense_dispatch.hpp"\n\n'
        + "".join(
            f"template void fag_bwd::LaunchDense<{ctype}, fag_bwd::Layout::{layout}, {dim}>(const fag_bwd::LaunchArgs&);\n"
            for layout in ("BSND", "TND")
            for dim in (128, 256)
        )
    )
    return Kernel(dtype_key, "bsnd", f"bwd_dispatch_dense_{dtype_key}.cpp", content)


def bwd_planned_kernel(dtype_key: str) -> Kernel:
    ctype = DTYPE_MAP[dtype_key]
    content = (
        PRELUDE + '#include "fag_bwd_dispatch_impl.hpp"\n\n'
        f"template void fag_bwd::LaunchPlanned<{ctype}>(const fag_bwd::LaunchArgs&, bool);\n"
    )
    return Kernel(dtype_key, "tnd", f"fag_bwd_planned_{dtype_key}.cpp", content)


def bwd_column_kernel(dtype_key: str, layout: tuple, specialized: bool) -> Kernel:
    layout_key, display, _ = layout
    ctype = DTYPE_MAP[dtype_key]
    signature = (
        f"bool fag_bwd::TryLaunchBf16Columns<fag_bwd::Layout::{display}>"
        if specialized
        else f"void fag_bwd::LaunchDetColumns<{ctype}, fag_bwd::Layout::{display}>"
    )
    suffix = "_specialized" if specialized else ""
    content = (
        PRELUDE + '#include "fag_bwd_column_dispatch.hpp"\n'
        f"template {signature}(const fag_bwd::LaunchArgs&);\n"
    )
    return Kernel(
        dtype_key, layout_key, f"bwd_dispatch_columns_{dtype_key}_{layout_key}{suffix}.cpp", content
    )


def bwd_mla_kernel(dtype_key: str) -> Kernel:
    ctype = DTYPE_MAP[dtype_key]
    content = (
        PRELUDE + f"// v3 (950) MLA backward dispatch, {dtype_key} variant.\n\n"
        '#include "fag_bwd_mla_dispatch_impl.hpp"\n\n'
        f"template void fag_bwd::LaunchMla<{ctype}>(const fag_bwd::LaunchArgs&);\n"
    )
    return Kernel(dtype_key, "mla", f"bwd_dispatch_{dtype_key}_mla.cpp", content)


def bwd_wide_det_kernel() -> Kernel:
    content = (
        PRELUDE
        + "// v3/v4 (950) dedicated D=256 uniform packed BF16 TND deterministic dispatch.\n\n"
        '#include "fag_bwd_wide_det_dispatch.hpp"\n'
    )
    return Kernel("bf16", "tnd", "bwd_dispatch_wide_det_bf16_tnd.cpp", content)


def get_all_kernels() -> List[Kernel]:
    bwd_dtypes = ("fp16", "bf16")
    return (
        [fwd_kernel(dtype, layout) for dtype in DTYPE_MAP for layout in LAYOUTS]
        + [
            bwd_kernel(dtype, layout, deterministic)
            for dtype in bwd_dtypes
            for layout in LAYOUTS
            for deterministic in (False, True)
        ]
        + [
            bwd_column_kernel(dtype, layout, specialized)
            for dtype in bwd_dtypes
            for layout in LAYOUTS
            if layout[0] != "bnsd"
            for specialized in (False, True)
            if not specialized or dtype == "bf16"
        ]
        + [bwd_dense_kernel(dtype) for dtype in bwd_dtypes]
        + [bwd_mla_kernel(dtype) for dtype in bwd_dtypes]
        + [bwd_wide_det_kernel()]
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
