#!/usr/bin/env bash
# Stable CI entry point: the operator-repo workflow only ever calls this script.
# Adding a new flavor (910v4, new flows) means adding one case below plus its
# directory in this repo — the main-repo workflow never changes.
#
#   bash ci.sh [flavor] [atk_ci args...]
#
#   flavor  910v3 (default)
set -eo pipefail
flavor="910v3"
if [ $# -gt 0 ]; then flavor="$1"; shift; fi
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
case "$flavor" in
    910v3) exec bash "$root/ATK_flash_attn_npu_v3_20261030/atk_ci.sh" "$@" ;;
    *) echo "ci.sh: unknown flavor '$flavor' (available: 910v3)" >&2; exit 2 ;;
esac
