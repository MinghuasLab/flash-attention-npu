#!/usr/bin/env bash
# Copyright (c) 2026, Minghua Shen.

# Host-side launcher for the existing pre-provisioned release matrix images.
#

set -euo pipefail

: "${CI_DOCKER_IMAGE:?CI_DOCKER_IMAGE is required}"
: "${PACKAGE_VERSION:?PACKAGE_VERSION is required}"
: "${PACKAGE_INDEX:?PACKAGE_INDEX is required}"

local_sdist_args=()
if [ "$PACKAGE_INDEX" = "local" ]; then
  : "${LOCAL_SDIST_DIR:?LOCAL_SDIST_DIR is required when PACKAGE_INDEX=local}"
  [ -f "$LOCAL_SDIST_DIR/flash_attn_npu-${PACKAGE_VERSION}.tar.gz" ] || {
    echo "local sdist not found: $LOCAL_SDIST_DIR/flash_attn_npu-${PACKAGE_VERSION}.tar.gz" >&2
    exit 1
  }
  local_sdist_args=(-v "$LOCAL_SDIST_DIR:/tmp/sdist:ro")
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
script_path="$script_dir/verify_pypi_install.sh"
[ -f "$script_path" ] || { echo "Missing verifier: $script_path" >&2; exit 1; }

docker image inspect "$CI_DOCKER_IMAGE" >/dev/null 2>&1 || {
  echo "Required preloaded image not found: $CI_DOCKER_IMAGE" >&2
  exit 1
}

cpu_args=()
if [ -n "${CI_DOCKER_CPUS:-}" ]; then
  cpu_args+=(--cpus="$CI_DOCKER_CPUS")
fi

proxy_args=()
if [ -n "${CI_PIP_PROXY:-}" ]; then
  proxy_args=(
    -e HTTP_PROXY="$CI_PIP_PROXY" -e HTTPS_PROXY="$CI_PIP_PROXY"
    -e http_proxy="$CI_PIP_PROXY" -e https_proxy="$CI_PIP_PROXY"
  )
  echo "index proxy: enabled (CI_PIP_PROXY)"
else
  echo "index proxy: none; connecting directly"
fi

log_scope="${CI_CONTAINER_SCOPE:-pypi-verify-$$}"
cleanup() {
  docker ps -aq --filter "label=com.flash-attention-npu.ci.scope=$log_scope" | xargs -r docker rm -f >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

# The release build images contain the exact CANN/PyTorch/torch_npu/Conda
# environment. Driver files are mounted read-only from the self-hosted host.
docker run --rm \
  "${cpu_args[@]}" \
  --label "com.flash-attention-npu.ci.scope=$log_scope" \
  --privileged \
  --ipc host \
  --network host \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v "$script_path:/tmp/verify_pypi_install.sh:ro" \
  "${local_sdist_args[@]}" \
  -w /tmp \
  -e PACKAGE_VERSION -e PACKAGE_INDEX -e EXPECTED_SDIST_SHA256 \
  -e MATRIX_NAME -e MATRIX_PY_TAG -e MATRIX_TORCH_VERSION \
  -e MATRIX_TORCH_NPU_VERSION -e MATRIX_CANN_VERSION \
  -e MATRIX_CANN_INSTALL_VERSION -e MATRIX_CONDA_ENV -e MATRIX_NPU \
  -e MATRIX_BUILD_VERSION -e MATRIX_ABI -e MATRIX_ARCH \
  -e PIP_RETRIES -e PIP_TIMEOUT \
  "${proxy_args[@]}" \
  "$CI_DOCKER_IMAGE" bash /tmp/verify_pypi_install.sh
