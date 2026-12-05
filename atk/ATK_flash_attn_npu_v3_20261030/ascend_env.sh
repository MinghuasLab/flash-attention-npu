# Source from setup.sh/run.sh before enabling nounset.
if [[ -n "${ASCEND_ENV_FILE:-}" ]]; then
  source "$ASCEND_ENV_FILE"
else
  for atk_ascend_env in /usr/local/Ascend/cann-9.1.0/set_env.sh /usr/local/Ascend/ascend-toolkit/set_env.sh /usr/local/Ascend/ascend-toolkit/latest/set_env.sh; do
    if [[ -f "$atk_ascend_env" ]]; then source "$atk_ascend_env"; break; fi
  done
fi
