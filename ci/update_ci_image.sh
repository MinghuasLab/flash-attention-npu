#!/usr/bin/env bash
# Copyright (c) 2026, Minghua Shen.

# Update one Docker daemon's existing CI tag. Never build directly on that tag.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

: "${CI_DOCKER_IMAGE:?}" "${CI_CONTAINER_SCOPE:?}" "${CI_TEST_LOG_DIR_HOST:?}"
live=$CI_DOCKER_IMAGE
previous="$live-previous"
candidate="$live-candidate-$CI_CONTAINER_SCOPE"
mode=${1:-validate}

case "$(uname -m):$live" in
  aarch64:fa-npu-ci:910b-cann9.1-torch2.9) chip=910b; npu=910 ;;
  x86_64:fa-npu-ci:950-cann9.1-torch2.9) chip=950; npu=950 ;;
  *) echo "Unexpected runner architecture or CI image: $live" >&2; exit 1 ;;
esac
case "$mode" in
  validate|update|rollback) ;;
  *) echo "Unknown mode: $mode" >&2; exit 1 ;;
esac

image_id() {
  docker image inspect --format '{{.Id}}' "$1"
}

report() {
  echo "$*"
  if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
    printf '%s\n\n' "$*" >> "$GITHUB_STEP_SUMMARY"
  fi
}

# The workflow also serializes dispatches. Check the live ID again just before
# promotion in case an operator has replaced the image during a long test.
old=$(image_id "$live")
report "Runner $(hostname) · $mode · $live · current $old"
if [[ "$mode" == rollback ]]; then
  restore=$(image_id "$previous")
  docker tag "$restore" "$live"
  report "Restored $live to $restore"
  exit 0
fi

labels=$(docker image inspect --format '{{json .Config.Labels}}' "$old")
plan=$(python3 ci/resolve_ci_image.py "$chip" --labels "$labels")
if [[ "$plan" == skip ]]; then
  report "Already current. No build or tag change."
  exit 0
fi
IFS=$'\t' read -r fingerprint base tag torch torch_npu torch_url npu_url <<< "$plan"
report "Candidate $tag ($base), torch $torch+cpu, torch_npu $torch_npu"

# Leave headroom for jobs sharing the Docker data partition.
root=$(docker info --format '{{.DockerRootDir}}')
while [[ ! -x "$root" && "$root" != / ]]; do root=$(dirname "$root"); done
free_kb=$(df -Pk "$root" | awk 'END {print $4}')
if (( free_kb < 50 * 1024 * 1024 )); then
  echo "Less than 50 GiB free near the Docker data root, keeping $live" >&2
  exit 1
fi

# The existing CI tag is local. Pull only the digest-pinned CANN image.
trap 'docker image rm "$candidate" >/dev/null 2>&1 || true' EXIT
docker build --pull=false -t "$candidate" \
  --build-arg CURRENT_IMAGE="$live" --build-arg BASE_IMAGE="$base" \
  --build-arg TORCH_URL="$torch_url" --build-arg TORCH_NPU_URL="$npu_url" \
  --label "fa.ci.inputs=$fingerprint" --label "fa.ci.cann=$tag" \
  --label "fa.ci.base=$base" --label "fa.ci.torch=$torch" --label "fa.ci.torch_npu=$torch_npu" \
  - < ci/Dockerfile.weekly
new=$(image_id "$candidate")

# Check the installed pair and exercise the real ATK generator without an NPU.
docker run --rm --network none --label "com.flash-attention-npu.ci.scope=$CI_CONTAINER_SCOPE" \
  -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -v "$PWD/atk/fa3/cases:/cases:ro" \
  "$new" bash -lec '
    python3 -c "from importlib.metadata import version; import sys
assert version(\"torch\") == sys.argv[1] + \"+cpu\"
assert version(\"torch-npu\") == sys.argv[2]" "$1" "$2"
    cp -r /cases /tmp/cases
    cd /tmp/cases
    export PYTHONPATH="/tmp/cases:${PYTHONPATH:-}"
    python generate.py --cores 20 --count 10 --seed 1 --replace-manifests
  ' bash "$torch" "$torch_npu"

# Use the production build and test entrypoints, with a private log directory,
# an idle device and no reads or writes to the normal Golden cache.
CI_DOCKER_IMAGE="$new" CI_MODE=full CI_TASK=test CI_RUN_EXAMPLE_ST=true \
  CI_DOCKER_CPUS=16 CI_SKIP_BUILD=false FLASH_ATTN_BUILD_NPU="$npu" FLASH_ATTN_BUILD_VERSION=all \
  GOLDEN_CACHE_MODE=off CI_NPU_MAX_TASKS=1 CI_TEST_WORKERS=2 \
  bash ci/run_ci_container.sh

summary="$CI_TEST_LOG_DIR_HOST/summary.txt"
groups='v3_group v4_group TOTAL'
if [[ "$chip" == 910b ]]; then groups="v2_group $groups"; fi
for group in $groups; do
  awk -v group="$group" '$1 == group && $2 ~ /^[1-9][0-9]*$/ && $3 ~ /^0$/ {ok=1} END {exit !ok}' "$summary" || {
    echo "Missing successful NPU tests for $group" >&2
    exit 1
  }
done
report "Validated $new on $chip"
if [[ "$mode" == validate ]]; then exit 0; fi
if [[ $(image_id "$live") != "$old" ]]; then
  echo "$live changed during validation. Aborting promotion." >&2
  exit 1
fi
docker tag "$old" "$previous"
docker tag "$new" "$live"
report "Promoted $live to $new. Rollback tag $previous points to $old."
