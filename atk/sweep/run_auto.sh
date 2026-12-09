#!/usr/bin/env bash
# Copyright (c) 2026, Minghua Shen.

set -eo pipefail
sweep_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
atk_root="$(cd -- "$sweep_root/.." && pwd)"
# shellcheck disable=SC1091
source "$sweep_root/env.sh"
set -u
atk_project_python="${ATK_PYTHON:-$(command -v python)}"
if [[ ! -x "$atk_project_python" ]]; then echo '找不到 Python；请激活对应的 conda 环境 或设置 ATK_PYTHON。' >&2; exit 2; fi
atk_has_repo=0
atk_help=0
for atk_arg in "$@"; do
  case "$atk_arg" in --repo|--repo=*) atk_has_repo=1;; -h|--help) atk_help=1;; esac
done
if (( ! atk_has_repo && ! atk_help )); then echo '请通过 --repo /path/to/flash-attention-npu 指定本机算子目录。' >&2; exit 2; fi
version="${ATK_VERSION:-fa3}"
ver="$atk_root/$version"
export PYTHONPATH="$ver/cases:$ver/runner:$ver/reference:$atk_root/report${PYTHONPATH:+:$PYTHONPATH}"
exec "$atk_project_python" "$ver/runner/auto_run.py" "$@"
