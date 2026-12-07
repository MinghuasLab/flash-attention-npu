#!/usr/bin/env bash
# Copyright (c) 2026, Minghua Shen.

# Build and validate one release-matrix combination inside its CANN image.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
MODE="${RELEASE_BUILD_MODE:-wheel}"

log() { printf '[release-build] %s\n' "$*"; }
die() { printf '[release-build][ERROR] %s\n' "$*" >&2; exit 1; }
require() { [ -n "${!1:-}" ] || die "$1 is required"; }

for variable in MATRIX_NAME MATRIX_PY_TAG MATRIX_TORCH_VERSION MATRIX_TORCH_NPU_VERSION \
  MATRIX_CANN_VERSION MATRIX_CANN_INSTALL_VERSION MATRIX_CONDA_ENV MATRIX_NPU \
  MATRIX_BUILD_VERSION MATRIX_ABI MATRIX_ARCH; do
  require "$variable"
done

conda_script="/opt/conda/etc/profile.d/conda.sh"
[ -f "$conda_script" ] || die "Conda activation script not found: $conda_script"
# shellcheck disable=SC1090
source "$conda_script"
conda activate "$MATRIX_CONDA_ENV"
command -v python3 >/dev/null 2>&1 || die "python3 not found in $MATRIX_CONDA_ENV"
actual_py_tag="$(python3 -c 'import sys; print(f"cp{sys.version_info.major}{sys.version_info.minor}")')"
[ "$actual_py_tag" = "$MATRIX_PY_TAG" ] || die "Python $actual_py_tag does not match $MATRIX_PY_TAG"

cann_home="/usr/local/Ascend/cann-$MATRIX_CANN_INSTALL_VERSION"
[ -d "$cann_home" ] || die "CANN installation not found: $cann_home"
cann_set_env="$cann_home/set_env.sh"
[ -f "$cann_set_env" ] || die "CANN environment script not found: $cann_set_env"
export PYTHONPATH="${PYTHONPATH:-}"
export CMAKE_PREFIX_PATH="${CMAKE_PREFIX_PATH:-}"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
# shellcheck disable=SC1090
source "$cann_set_env"
command -v bisheng >/dev/null 2>&1 || die "bisheng not found after loading $cann_set_env"
actual_arch="$(uname -m)"
[ "$actual_arch" = "$MATRIX_ARCH" ] || die "Container architecture $actual_arch does not match $MATRIX_ARCH"
python3 - "$MATRIX_TORCH_VERSION" "$MATRIX_TORCH_NPU_VERSION" <<'PY'
import sys
import torch
import torch_npu

expected_torch, expected_torch_npu = sys.argv[1:]
if torch.__version__.split("+", 1)[0] != expected_torch:
    raise SystemExit(f"PyTorch {torch.__version__} does not match {expected_torch}")
if torch_npu.__version__.split("+", 1)[0] != expected_torch_npu:
    raise SystemExit(f"torch_npu {torch_npu.__version__} does not match {expected_torch_npu}")
PY

cd "$REPO_ROOT"
if [ "${FLASH_ATTN_SKIP_SUBMODULE_INIT:-0}" != "1" ]; then
  git submodule update --init --recursive csrc/catlass
fi
[ -f csrc/catlass/include/catlass/catlass.hpp ] || die "CATLASS headers are missing"

export FLASH_ATTN_FORCE_BUILD=TRUE
export FLASH_ATTN_BUILD_NPU="$MATRIX_NPU"
export FLASH_ATTN_BUILD_VERSION="$MATRIX_BUILD_VERSION"
export FLASH_ATTN_WHEEL_VARIANT="$MATRIX_BUILD_VERSION"
export FLASH_ATTN_CANN_VERSION="$MATRIX_CANN_VERSION"
export FLASH_ATTN_TORCH_VERSION="$MATRIX_TORCH_VERSION"
export FLASH_ATTN_TORCH_NPU_VERSION="$MATRIX_TORCH_NPU_VERSION"
export FLASH_ATTN_PYTHON_TAG="$MATRIX_PY_TAG"
export FLASH_ATTN_PYTHON_ABI_TAG="$MATRIX_PY_TAG"
export FLASH_ATTN_PLATFORM_TAG="linux_${MATRIX_ARCH}"
if [ "${MATRIX_ABI^^}" = "DETECTED" ]; then
  unset FLASH_ATTN_FORCE_CXX11_ABI || true
else
  export FLASH_ATTN_FORCE_CXX11_ABI="${MATRIX_ABI^^}"
fi

detected_abi="$(python3 -c 'import torch; print(str(bool(torch._C._GLIBCXX_USE_CXX11_ABI)).upper())')"
if [ "${MATRIX_ABI^^}" != "DETECTED" ] && [ "${MATRIX_ABI^^}" != "$detected_abi" ]; then
  die "requested ABI ${MATRIX_ABI^^} does not match the image ABI $detected_abi"
fi
export FLASH_ATTN_FORCE_CXX11_ABI="$detected_abi"

log "[build-config] name=$MATRIX_NAME npu=$MATRIX_NPU api=$MATRIX_BUILD_VERSION cann=$MATRIX_CANN_VERSION torch=$MATRIX_TORCH_VERSION torch_npu=$MATRIX_TORCH_NPU_VERSION abi=$detected_abi jobs=${FLASH_ATTN_BUILD_JOBS:-auto}"

if [ "$MODE" = "build-only" ]; then
  python3 setup.py build --build-base="${RELEASE_BUILD_BASE:-/tmp/flash-attn-build-$MATRIX_NAME}"
  exit 0
fi
[ "$MODE" = "wheel" ] || die "unsupported RELEASE_BUILD_MODE=$MODE"

dist_dir="${RELEASE_DIST_DIR:-$REPO_ROOT/dist/$MATRIX_NAME}"
install_dir=""
# The object files are root-owned build intermediates with no use beyond this
# wheel, so they are removed on every normal exit; if a kill skips the trap,
# the next job's prepare step removes the leftovers.
trap 'rm -rf ${install_dir:+"$install_dir"} "$REPO_ROOT/build"' EXIT
mkdir -p "$dist_dir"
find "$dist_dir" -maxdepth 1 -type f -name '*.whl' -delete
python3 setup.py bdist_wheel --dist-dir="$dist_dir"

mapfile -t wheels < <(find "$dist_dir" -maxdepth 1 -type f -name '*.whl' -print)
[ "${#wheels[@]}" -eq 1 ] || die "expected one wheel in $dist_dir, found ${#wheels[@]}"
wheel_path="${wheels[0]}"
public_wheel_name="$(basename "$wheel_path")"
wheel_path="$(python3 ci/validate_wheel.py --rename "$wheel_path")"
install_dir="$(mktemp -d)"
ln -s "$wheel_path" "$install_dir/$public_wheel_name"
python3 -m pip install --no-deps --no-index --target "$install_dir/site" "$install_dir/$public_wheel_name"
PYTHONPATH="$install_dir/site" python3 -c \
  'import importlib.metadata; print(importlib.metadata.version("flash-attn-npu"))'
wheel_sha256="$(sha256sum "$wheel_path" | awk '{print $1}')"
log "wheel=$wheel_path"
log "sha256=$wheel_sha256"

if [ -n "${GITHUB_OUTPUT:-}" ]; then
  printf 'wheel_path=%s\nwheel_name=%s\nwheel_sha256=%s\n' \
    "$wheel_path" "$(basename "$wheel_path")" "$wheel_sha256" >> "$GITHUB_OUTPUT"
fi
