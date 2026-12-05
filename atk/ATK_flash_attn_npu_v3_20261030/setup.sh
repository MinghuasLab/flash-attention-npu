#!/usr/bin/env bash
# Optional installation for a new machine. The current conda environment already includes ATK.
# After setup, set ATK_PYTHON and ATK_EXECUTABLE to .venv/bin/python and .venv/bin/atk.
set -eo pipefail
atk_project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$atk_project_root/ascend_env.sh"
set -u
"${PYTHON:-python3}" -c 'import torch, torch_npu; print("PyTorch:", torch.__version__, "torch_npu:", torch_npu.__version__)'
"${PYTHON:-python3}" -m venv --system-site-packages "$atk_project_root/.venv"
"$atk_project_root/.venv/bin/python" -m pip install "$atk_project_root"/wheels/atk-*.whl
"$atk_project_root/.venv/bin/atk" --help
