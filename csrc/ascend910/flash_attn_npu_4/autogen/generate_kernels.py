# Copyright (c) 2026, Minghua Shen.

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

# FA4 uses the FA3 backward dispatch sources on Ascend 910.
# Generate the private forward specializations here.

# dtype key -> C++ type token
DTYPE_MAP = {
    "fp16": "half",
    "bf16": "bfloat16_t",
}

# layout key -> (display name, fwd layout enum token)
LAYOUTS = [
    ("bsnd", "BSND", "FaiKenel::inputLayout::BSND"),
    ("tnd", "TND", "FaiKenel::inputLayout::TND"),
    ("bnsd", "BNSD", "FaiKenel::inputLayout::BNSD"),
]

PRELUDE = "// Copyright (c) 2026, Minghua Shen.\n"


def _header(family_desc: str, layout_display: str) -> str:
    return (
        PRELUDE + f"// v4 {family_desc}, {layout_display} variant. One explicit instantiation per\n"
        "// translation unit so the kernel templates compile in parallel across\n"
        "// cores; head_dim is a runtime axis (switch/tiling inside the impl), not a\n"
        "// template parameter, so it is not a generation axis.\n\n"
    )


def fwd_kernel(dtype_key: str, layout: tuple) -> "Kernel":
    ctype = DTYPE_MAP[dtype_key]
    layout_key, display, layout_token = layout
    body = (
        _header("forward FAInfer dispatch", display)
        + '#include "../fwd_dispatch_impl.hpp"\n\n'
        + f"template void launch_fwd_dtype<{ctype}, {layout_token}>(const FwdLaunchArgs &);"
        f"  // {display}\n"
    )
    return Kernel(
        family="fwd",
        dtype=dtype_key,
        layout=layout_key,
        filename=f"fwd_dispatch_{dtype_key}_{layout_key}.cpp",
        content=body,
    )


@dataclass
class Kernel:
    family: str
    dtype: str
    layout: str
    filename: str
    content: str


def get_all_kernels() -> List[Kernel]:
    return [fwd_kernel(dtype, layout) for dtype in DTYPE_MAP for layout in LAYOUTS]


def write_kernel(kernel: Kernel, output_dir: Path) -> None:
    path = output_dir / kernel.filename
    if not path.exists() or path.read_text() != kernel.content:
        path.write_text(kernel.content)


def main(output_dir: Optional[str]) -> None:
    output_dir = Path(output_dir) if output_dir is not None else Path(__file__).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    for kernel in get_all_kernels():
        write_kernel(kernel, output_dir)
    print(f"Generated {len(get_all_kernels())} dispatch TUs in {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="generate_kernels",
        description="Generate the Ascend 910 FA4 forward dispatch files.",
    )
    parser.add_argument(
        "-o",
        "--output_dir",
        required=False,
        help="Where to generate the dispatch .cpp stubs; "
        "defaults to this script's directory (csrc/flash_attn_npu_4/autogen).",
    )
    args = parser.parse_args()
    main(args.output_dir)
