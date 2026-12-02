# Copyright (c) 2026, Minghua Shen.

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

# Split v3 forward by dtype/layout and backward by dtype/layout/softcap.
# The backward head-dim selection stays inside each softcap specialization.

# dtype key -> C++ type token
DTYPE_MAP = {
    "fp16": "half",
    "bf16": "bfloat16_t",
}

# Forward layout key -> (display name, FaiKenel::inputLayout token).
FWD_LAYOUTS = [
    ("bsnd", "BSND", "FaiKenel::inputLayout::BSND"),
    ("tnd", "TND", "FaiKenel::inputLayout::TND"),
    ("bnsd", "BNSD", "FaiKenel::inputLayout::BNSD"),
]

# Backward layout key -> (display name, FAG layout constant token). The backward
# uses the FAG-side BSND/TND constants (see fag_kernel_common.hpp), not the
# kernel inputLayout enum.
BWD_LAYOUTS = [
    ("bsnd", "BSND", "BSND"),
    ("tnd", "TND", "TND"),
    ("bnsd", "BNSD", "BNSD"),
]

PRELUDE = "// Copyright (c) 2026, Minghua Shen.\n"


def _header(family_desc: str, layout_display: str) -> str:
    return (
        PRELUDE + f"// v3 {family_desc}, {layout_display} variant. One explicit instantiation per\n"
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


def bwd_kernel(dtype_key: str, layout: tuple, softcap: bool) -> "Kernel":
    ctype = DTYPE_MAP[dtype_key]
    layout_key, display, layout_token = layout
    softcap_token = "true" if softcap else "false"
    suffix = "_softcap" if softcap else ""
    body = (
        PRELUDE
        + f"// v3 backward FAGGeneral dispatch for {display} with softcap={softcap_token}.\n\n"
        + '#include "../bwd_dispatch_common.hpp"\n\n'
        + f"template void bwd_dispatch_run<{ctype}, {layout_token}, {softcap_token}>"
        "(const BwdLaunchArgs &);\n"
    )
    return Kernel(
        family="bwd",
        dtype=dtype_key,
        layout=layout_key,
        filename=f"bwd_dispatch_{dtype_key}_{layout_key}{suffix}.cpp",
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
    kernels: List[Kernel] = []
    for dtype in DTYPE_MAP:
        for layout in FWD_LAYOUTS:
            kernels.append(fwd_kernel(dtype, layout))
        for layout in BWD_LAYOUTS:
            for softcap in (False, True):
                kernels.append(bwd_kernel(dtype, layout, softcap))
    return kernels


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
        description="Generate the Ascend 910 FA3 forward and backward dispatch files.",
    )
    parser.add_argument(
        "-o",
        "--output_dir",
        required=False,
        help="Where to generate the dispatch .cpp stubs; "
        "defaults to this script's directory (csrc/flash_attn_npu_3/autogen).",
    )
    args = parser.parse_args()
    main(args.output_dir)
