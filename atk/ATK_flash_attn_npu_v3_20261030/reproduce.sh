#!/usr/bin/env bash
set -euo pipefail
atk_project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
atk_api="${1:?Usage: reproduce.sh fixed|varlen|kvcache CASE_ID --repo PATH --device ID}"
atk_case_id="${2:?Missing CASE_ID}"
shift 2
exec "$atk_project_root/run.sh" --api "$atk_api" --case-id "$atk_case_id" "$@"
