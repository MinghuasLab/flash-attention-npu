#!/usr/bin/env bash
# Copyright (c) 2026, Minghua Shen.

# Stable CI entry point: the operator-repo workflow only ever calls this script.
# Adding a new flavor (fa4, new flows) means adding one case below plus its
# directory in this repo — the main-repo workflow never changes.
#
#   bash ci.sh [flavor] [atk_ci args...]
#
#   flavor  fa2 | fa3 (default) | fa4
set -eo pipefail
flavor="fa3"
if [ $# -gt 0 ]; then flavor="$1"; shift; fi
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
case "$flavor" in
    fa2|fa3|fa4) ;;
    *) echo "ci.sh: unknown flavor '$flavor' (available: fa2 fa3 fa4)" >&2; exit 2 ;;
esac
export ATK_FLAVOR="$flavor"
exec bash "$root/sweep/ci.sh" "$@"
