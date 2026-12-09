#!/usr/bin/env bash
# Copyright (c) 2026, Minghua Shen.

# Source from setup.sh/run.sh before enabling nounset.
if [[ -n "${ASCEND_ENV_FILE:-}" ]]; then
  # shellcheck disable=SC1090
  source "$ASCEND_ENV_FILE"
else
  for atk_ascend_env in /usr/local/Ascend/cann-9.1.0/set_env.sh /usr/local/Ascend/ascend-toolkit/set_env.sh /usr/local/Ascend/ascend-toolkit/latest/set_env.sh; do
    if [[ -f "$atk_ascend_env" ]]; then
      # shellcheck disable=SC1090
      source "$atk_ascend_env"
      break
    fi
  done
fi
