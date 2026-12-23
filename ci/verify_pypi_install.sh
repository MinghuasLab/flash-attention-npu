#!/usr/bin/env bash
# Copyright (c) 2026, Minghua Shen.

# Install a flash-attn-npu sdist from a local file, TestPyPI, or PyPI, force a
# source build in a pre-provisioned Ascend/CANN environment, then import the
# native extensions selected by the release matrix. The archive must hash to
# EXPECTED_SDIST_SHA256; pip enforces this in hash-checking mode.

set -euo pipefail

log() { printf '[pypi-verify] %s\n' "$*"; }
die() { printf '[pypi-verify][ERROR] %s\n' "$*" >&2; exit 1; }
require() { [ -n "${!1:-}" ] || die "$1 is required"; }

for variable in PACKAGE_VERSION PACKAGE_INDEX EXPECTED_SDIST_SHA256 MATRIX_NAME MATRIX_PY_TAG \
  MATRIX_TORCH_VERSION MATRIX_TORCH_NPU_VERSION MATRIX_CANN_VERSION MATRIX_CANN_INSTALL_VERSION \
  MATRIX_CONDA_ENV MATRIX_NPU MATRIX_BUILD_VERSION MATRIX_ABI MATRIX_ARCH; do
  require "$variable"
done
[[ "$EXPECTED_SDIST_SHA256" =~ ^[0-9a-f]{64}$ ]] ||
  die "EXPECTED_SDIST_SHA256 must be 64 lowercase hex digits"

case "$PACKAGE_INDEX" in
  local)
    # Pre-upload gate: install the built sdist file mounted at /tmp/sdist.
    SDIST_FILE="/tmp/sdist/flash_attn_npu-${PACKAGE_VERSION}.tar.gz"
    [ -f "$SDIST_FILE" ] || die "local sdist not found: $SDIST_FILE"
    ;;
  testpypi)
    INDEX_URL="https://test.pypi.org/simple/"
    JSON_URL="https://test.pypi.org/pypi/flash-attn-npu/${PACKAGE_VERSION}/json"
    ;;
  pypi)
    INDEX_URL="https://pypi.org/simple/"
    JSON_URL="https://pypi.org/pypi/flash-attn-npu/${PACKAGE_VERSION}/json"
    ;;
  *) die "PACKAGE_INDEX must be local, testpypi, or pypi (got '$PACKAGE_INDEX')" ;;
esac

conda_script="/opt/conda/etc/profile.d/conda.sh"
[ -f "$conda_script" ] || die "Conda activation script not found: $conda_script"
# shellcheck disable=SC1090
source "$conda_script"
conda activate "$MATRIX_CONDA_ENV"

cann_home="/usr/local/Ascend/cann-${MATRIX_CANN_INSTALL_VERSION}"
[ -d "$cann_home" ] || die "CANN installation not found: $cann_home"
cann_set_env="$cann_home/set_env.sh"
[ -f "$cann_set_env" ] || die "CANN environment script not found: $cann_set_env"
# shellcheck disable=SC1090
source "$cann_set_env"
command -v bisheng >/dev/null 2>&1 || die "bisheng not found after loading $cann_set_env"

actual_arch="$(uname -m)"
[ "$actual_arch" = "$MATRIX_ARCH" ] || die "container architecture $actual_arch does not match matrix architecture $MATRIX_ARCH"
actual_py_tag="$(python3 -c 'import sys; print(f"cp{sys.version_info.major}{sys.version_info.minor}")')"
[ "$actual_py_tag" = "$MATRIX_PY_TAG" ] || die "Python $actual_py_tag does not match $MATRIX_PY_TAG"

python3 - "$MATRIX_TORCH_VERSION" "$MATRIX_TORCH_NPU_VERSION" <<'PY'
import sys
import torch
import torch_npu
import setuptools
import packaging
import psutil
from packaging.version import Version

expected_torch, expected_torch_npu = sys.argv[1:]
actual_torch = torch.__version__.split('+', 1)[0]
actual_torch_npu = torch_npu.__version__.split('+', 1)[0]
if actual_torch != expected_torch:
    raise SystemExit(f'PyTorch {torch.__version__} does not match {expected_torch}')
if actual_torch_npu != expected_torch_npu:
    raise SystemExit(f'torch_npu {torch_npu.__version__} does not match {expected_torch_npu}')
if Version(setuptools.__version__) < Version('70.1'):
    raise SystemExit(f'setuptools {setuptools.__version__} is older than required 70.1')
print(f'[pypi-verify] torch={torch.__version__} torch_npu={torch_npu.__version__}')
print(f'[pypi-verify] setuptools={setuptools.__version__} packaging={packaging.__version__} psutil={psutil.__version__}')
PY

# Mirror the existing release build configuration, but force setup.py to
# compile locally instead of downloading a prebuilt GitHub Release wheel.
export FLASH_ATTN_BUILD_NPU="$MATRIX_NPU"
export FLASH_ATTN_BUILD_VERSION="$MATRIX_BUILD_VERSION"
export FLASH_ATTN_WHEEL_VARIANT="$MATRIX_BUILD_VERSION"
export FLASH_ATTN_CANN_VERSION="$MATRIX_CANN_VERSION"
export FLASH_ATTN_TORCH_VERSION="$MATRIX_TORCH_VERSION"
export FLASH_ATTN_TORCH_NPU_VERSION="$MATRIX_TORCH_NPU_VERSION"
export FLASH_ATTN_PYTHON_TAG="$MATRIX_PY_TAG"
export FLASH_ATTN_PYTHON_ABI_TAG="$MATRIX_PY_TAG"
export FLASH_ATTN_PLATFORM_TAG="linux_${MATRIX_ARCH}"
export FLASH_ATTN_SKIP_SUBMODULE_INIT=1
export FLASH_ATTN_FORCE_BUILD=TRUE
unset FLASH_ATTN_SKIP_NPU_BUILD FLASH_ATTN_LOCAL_VERSION PIP_NO_INDEX PIP_FIND_LINKS \
  PIP_INDEX_URL PIP_EXTRA_INDEX_URL || true

actual_abi="$(python3 -c 'import torch; print(str(bool(torch._C._GLIBCXX_USE_CXX11_ABI)).upper())')"
if [ "${MATRIX_ABI^^}" != "DETECTED" ] && [ "${MATRIX_ABI^^}" != "$actual_abi" ]; then
  die "requested ABI ${MATRIX_ABI^^} does not match image ABI $actual_abi"
fi
export FLASH_ATTN_FORCE_CXX11_ABI="$actual_abi"

log "repository=$PACKAGE_INDEX package=flash-attn-npu==$PACKAGE_VERSION matrix=$MATRIX_NAME npu=$MATRIX_NPU arch=$MATRIX_ARCH cann=$MATRIX_CANN_VERSION torch=$MATRIX_TORCH_VERSION"
log "expected sdist sha256=$EXPECTED_SDIST_SHA256"

# Wait for the release metadata to become visible. Only index visibility is
# retried; compiler and installation failures fail immediately.
if [ "$PACKAGE_INDEX" != "local" ]; then
python3 - "$JSON_URL" <<'PY'
import json
import os
import sys
import time
import urllib.error
import urllib.request

url = sys.argv[1]
expected_sha256 = os.environ.get('EXPECTED_SDIST_SHA256', '').strip().lower()
last_error = None
for attempt in range(1, 19):
    try:
        request = urllib.request.Request(
            url, headers={'User-Agent': 'flash-attention-npu-release-verification'}
        )
        with urllib.request.urlopen(request, timeout=20) as response:
            payload = json.load(response)
        sdists = [item for item in payload.get('urls', []) if item.get('packagetype') == 'sdist']
        # Incomplete metadata is treated like a 404: keep waiting.
        if len(sdists) == 0:
            last_error = 'package metadata is visible, but no sdist is listed yet'
        elif len(sdists) > 1:
            raise SystemExit(f'Expected exactly one sdist for this version, found {len(sdists)}: {url}')
        else:
            sdist = sdists[0]
            published_sha256 = sdist.get('digests', {}).get('sha256', '').lower()
            if not published_sha256:
                last_error = 'sdist is listed without a SHA256 digest yet'
            elif published_sha256 != expected_sha256:
                raise SystemExit(
                    f'sdist SHA256 mismatch: index={published_sha256}, '
                    f'expected build artifact={expected_sha256}'
                )
            else:
                print(f"Found sdist: {sdist.get('filename')} (sha256={published_sha256})")
                print('[pypi-verify] Registry sdist SHA256 matches the current build artifact')
                break
    except urllib.error.HTTPError as error:
        last_error = f'HTTP {error.code}: {error.reason}'
        if error.code not in (404, 429, 500, 502, 503, 504):
            raise
    except (urllib.error.URLError, TimeoutError) as error:
        last_error = str(error)
    if attempt < 18:
        print(f'Waiting for package index visibility ({attempt}/18): {last_error}')
        time.sleep(10)
else:
    raise SystemExit(f'Package version did not become visible: {last_error}')
PY
fi

# Install from the selected source: the local sdist file for the pre-upload
# gate, otherwise the index. pip runs in hash-checking mode, so it refuses any
# archive whose SHA256 differs from EXPECTED_SDIST_SHA256.
python3 -m pip uninstall -y flash-attn-npu >/dev/null 2>&1 || true
index_args=()
if [ "$PACKAGE_INDEX" = "local" ]; then
  log "Pre-upload gate: installing the local sdist $SDIST_FILE"
  requirement="flash-attn-npu @ file://${SDIST_FILE}"
else
  log "Installing sdist from $INDEX_URL (binary distributions disabled)"
  requirement="flash-attn-npu==${PACKAGE_VERSION}"
  index_args=(--index-url "$INDEX_URL" --no-binary=flash-attn-npu)
fi
python3 -m pip install \
  --disable-pip-version-check \
  --no-deps \
  --no-build-isolation \
  --no-cache-dir \
  --retries "${PIP_RETRIES:-5}" \
  --timeout "${PIP_TIMEOUT:-30}" \
  --require-hashes \
  "${index_args[@]}" \
  --verbose \
  -r <(printf '%s --hash=sha256:%s\n' "$requirement" "$EXPECTED_SDIST_SHA256")

python3 - "$PACKAGE_VERSION" "$MATRIX_NPU" "$MATRIX_BUILD_VERSION" <<'PY'
import importlib
import importlib.metadata
import importlib.machinery
import sys

expected_version, npu, build_version = sys.argv[1:]
installed_version = importlib.metadata.version('flash-attn-npu')
if installed_version != expected_version:
    raise SystemExit(f'Installed version {installed_version!r} does not match {expected_version!r}')

extensions = []
if npu in ('910', 'all'):
    if build_version in ('v2', 'all'):
        extensions.append('flash_attn_npu.flash_attn_npu')
    if build_version in ('v3', 'all'):
        extensions.append('flash_attn_npu_3.flash_attn_npu_3')
    if build_version in ('v4', 'all'):
        extensions.append('flash_attn_npu_4.flash_attn_npu_4')
if npu in ('950', 'all'):
    if build_version in ('v3', 'all'):
        extensions.append('flash_attn_npu_3_950')
    if build_version in ('v4', 'all'):
        extensions.append('flash_attn_npu_4_950')
if not extensions:
    raise SystemExit(f'No native extensions selected for npu={npu}, build_version={build_version}')

suffixes = tuple(importlib.machinery.EXTENSION_SUFFIXES)
for name in extensions:
    module = importlib.import_module(name)
    origin = getattr(module, '__file__', None)
    if not origin or not origin.endswith(suffixes):
        raise SystemExit(f'{name} did not resolve to a compiled extension: {origin!r}')
    print(f'Imported native extension: {name} -> {origin}')
print(f'Verified flash-attn-npu=={installed_version}; imported {len(extensions)} native extensions')
PY

log "$PACKAGE_INDEX source installation and native-extension import verification passed"
