"""Exercise callback class creation without importing the NPU backend."""

import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("flags", [(), ("-OO",)], ids=["default", "no-docstrings"])
def test_callback_module_loads(flags):
    source = Path(__file__).resolve().parents[1] / "flash_attn_npu_4/catlass_dsl/decorators.py"
    subprocess.run([sys.executable, "-I", "-S", *flags, source], check=True)
