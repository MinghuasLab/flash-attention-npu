#!/usr/bin/env bash
# Copyright (c) 2026, Minghua Shen.

# ATK random-seed accuracy sweep — self-contained deliverable for CI.
#
# One docker (existing fa-npu-ci image, or the derived atk image) + this script.
# The script pulls the operator repo and the ATK harness itself, builds the selected flavor,
# generates a random-seed case list, runs it, and archives everything needed to
# reproduce. Frozen manifests are snapshotted and restored when the harness is
# a local checkout, so local debugging never clobbers the 2335-case frozen list.
#
# Interface for the CI runner:
#   bash atk_ci.sh --out <DIR> [--seed N] [--count N] [--ref REF] [--device N]
#
#   --out        output directory (required in CI; default under harness runs/)
#   --seed       master seed; default random. Recorded in $OUT/seed and $OUT/seed.log
#   --count      total cases, evened out per API (omit to use sampling.json)
#   --ref        operator ref to test (default main)
#   --repo-url   operator repo to clone (default upstream MinghuasLab/flash-attention-npu)
#   --repo       use a local operator repo instead of cloning (skips the pull)
#   --harness    local ATK harness dir (default: the copy this script lives in)
#   --device     single physical NPU id; omit to auto-pick idle cards
#   --no-build   skip the flavor build (local debug with a prebuilt .so)
#   ATK_WHEEL_SITE can point to an installed wheel with --no-build.
#   --seed-log   append one summary line per run to this file
#                (default <harness>/runs/seed_history.log)
#
# Nightly sets FLASH_ATTN_CT_RECHECK=1 to rerun each numerical failure with
# 30 seeds on its original worker. CT evaluates only initially failed outputs.
# ATK_NPU_WAIT_SECONDS bounds the automatic idle-card wait (default 30 minutes).
# Exit code: 0 iff every case passed (and at least one ran).
set -eo pipefail

DEFAULT_REPO_URL=https://github.com/MinghuasLab/flash-attention-npu.git

HARNESS_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export HARNESS_ROOT
SEED=""; COUNT=""; REF=main; REPO=""; REPO_URL="$DEFAULT_REPO_URL"
DEVICE=""; OUT=""; NO_BUILD=0; SEED_LOG=""

while [ $# -gt 0 ]; do
  case "$1" in
    --seed) SEED="$2"; shift 2 ;;
    --count) COUNT="$2"; shift 2 ;;
    --ref) REF="$2"; shift 2 ;;
    --repo-url) REPO_URL="$2"; shift 2 ;;
    --repo) REPO="$2"; shift 2 ;;
    --harness) HARNESS_ROOT="$(cd -- "$2" && pwd)"; export HARNESS_ROOT; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --no-build) NO_BUILD=1; shift ;;
    --seed-log) SEED_LOG="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -n ${ATK_PREPARED_DIR:-} ]]; then
  # Use the same random draw as this job's CPU preparation container.
  prepared_seed=$(<"$ATK_PREPARED_DIR/${ATK_FLAVOR:-fa3}/seed")
  [[ $prepared_seed =~ ^[0-9]+$ && ( -z $SEED || $SEED == "$prepared_seed" ) ]] || {
    echo 'Invalid or mismatched pre-generated seed' >&2; exit 2;
  }
  SEED=$prepared_seed
fi
[ -n "$SEED" ] || SEED=$(( $(date +%s) % 1000000000 ))
[ -n "$OUT" ] || OUT="$HARNESS_ROOT/runs/atk_ci_$(date +%Y%m%d_%H%M%S)_seed${SEED}"
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
[ -n "$SEED_LOG" ] || SEED_LOG="$HARNESS_ROOT/runs/seed_history.log"
echo "$SEED" > "$OUT/seed"
echo "ATK-CI out=$OUT seed=$SEED count=${COUNT:-full} ref=$REF device=${DEVICE:-auto}"

# shellcheck disable=SC1090
source "${ASCEND_ENV_FILE:-/usr/local/Ascend/ascend-toolkit/set_env.sh}" 2>/dev/null || true
ATK_PYTHON="${ATK_PYTHON:-$(command -v python || command -v python3 || true)}"
ATK_EXECUTABLE="${ATK_EXECUTABLE:-$(command -v atk || true)}"
export ATK_PYTHON ATK_EXECUTABLE
atk_bin_dir="$(dirname "$ATK_EXECUTABLE")"
export PATH="$atk_bin_dir:$PATH"
if ! command -v atk >/dev/null; then
  echo "atk not found; installing from harness wheels/"
  "$ATK_PYTHON" -m pip install --quiet "$HARNESS_ROOT"/wheels/atk-*.whl     || { echo "atk wheel install failed" >&2; exit 2; }
  atk_python_dir="$(dirname "$ATK_PYTHON")"
  export PATH="$atk_python_dir:$PATH"
  ATK_EXECUTABLE="$(command -v atk || true)"; export ATK_EXECUTABLE
  command -v atk >/dev/null || { echo "atk still unavailable" >&2; exit 2; }
fi
PYTHONPATH="$HARNESS_ROOT/../report${PYTHONPATH:+:$PYTHONPATH}" "$ATK_PYTHON" -c 'from standard_accuracy import require_standard; require_standard()'
command -v npu-smi >/dev/null || echo "warning: npu-smi not on PATH (containers without driver tools); auto card-pick may need --device"

# --- operator repo: clone/fetch the requested ref, or use a local checkout ---
if [ -z "$REPO" ]; then
  if [ ! -d "$OUT/repo/.git" ]; then
    git clone "$REPO_URL" "$OUT/repo" 2>&1 | tee "$OUT/clone.log"
  fi
  REPO="$OUT/repo"
  git -C "$REPO" fetch origin 2>&1 | tee -a "$OUT/clone.log"
  git -C "$REPO" checkout -B atk-sweep "origin/$REF" 2>&1 | tee -a "$OUT/clone.log"
else
  REPO="$(cd "$REPO" && pwd)"
fi

# Flavor is the public generation: fa2, fa3, or fa4.
FLAVOR="${ATK_FLAVOR:-fa3}"
NPU="${FLASH_ATTN_BUILD_NPU:-910}"
case "$FLAVOR" in
  fa2) ATK_VERSION=fa2; BUILD_VERSION=fa2; SO_PREFIX="flash_attn_npu/flash_attn_npu" ;;
  fa3) ATK_VERSION=fa3; BUILD_VERSION=fa3; SO_PREFIX="flash_attn_npu_3/flash_attn_npu_3" ;;
  fa4) ATK_VERSION=fa4; BUILD_VERSION=fa4; SO_PREFIX="flash_attn_npu_4/flash_attn_npu_4" ;;
  *) echo "unknown flavor '$FLAVOR' (available: fa2 fa3 fa4)" >&2; exit 2 ;;
esac
if [ "$NPU" = 950 ]; then
  case "$ATK_VERSION" in
    fa2) echo "fa2 has no 950 backend" >&2; exit 2 ;;
    fa3) SO_PREFIX="flash_attn_npu_3_950" ;;
    fa4) SO_PREFIX="flash_attn_npu_4_950" ;;
  esac
fi
export ATK_VERSION
echo "ATK-CI flavor=$FLAVOR version=$ATK_VERSION build=$BUILD_VERSION npu=$NPU"
echo "ATK-CI accuracy=${ATK_ACCURACY_LEVEL:-L2} parallel_reference=${ATK_PARALLEL_REFERENCE:-0}"

# --- build the selected generation ---
OPERATOR_PATH="$REPO"
if [ -n "${ATK_WHEEL_SITE:-}" ]; then
  [ "$NO_BUILD" -eq 1 ] || { echo "ATK_WHEEL_SITE requires --no-build" >&2; exit 2; }
  OPERATOR_PATH="$(cd "$ATK_WHEEL_SITE" && pwd)"
  export ATK_WHEEL_SITE="$OPERATOR_PATH"
fi
if [ "$NO_BUILD" -eq 0 ]; then
  (cd "$REPO" && FLASH_ATTN_BUILD_VERSION="$BUILD_VERSION" FLASH_ATTN_BUILD_NPU="$NPU" \
    "$ATK_PYTHON" setup.py build_ext --inplace) 2>&1 | tee "$OUT/build.log"
fi
shopt -s nullglob
SO=""
for candidate in "$OPERATOR_PATH/$SO_PREFIX"*.so; do
  SO="$candidate"
  break
done
shopt -u nullglob
[ -n "$SO" ] || { echo "no built .so matching $OPERATOR_PATH/${SO_PREFIX}*.so" >&2; exit 2; }
if [ -n "${ATK_WHEEL_SITE:-}" ]; then
  package="${SO_PREFIX%%/*}"
  package="${package%_950}"
  [ -f "$OPERATOR_PATH/$package/__init__.py" ] || {
    echo "installed wheel is missing package $package" >&2
    exit 2
  }
  echo "ATK extension from installed wheel: $SO"
fi

AUDIT="$(cd -- "$HARNESS_ROOT/../$ATK_VERSION/cases" && pwd)"
{
  echo "{\"repo\": \"$REPO\""
  echo ", \"git\": \"$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)\""
  echo ", \"git_ref\": \"$(git -C "$REPO" rev-parse --abbrev-ref HEAD 2>/dev/null || echo detached)\""
  echo ", \"harness_git\": \"$(git -C "$HARNESS_ROOT" rev-parse HEAD 2>/dev/null || echo unversioned)\""
  echo ", \"so_sha256\": \"$(sha256sum "$SO" | cut -d' ' -f1)\""
  if [ -n "$COUNT" ]; then count_json="$COUNT"; else count_json=null; fi
  echo ", \"seed\": $SEED, \"count\": $count_json"
  echo ", \"device\": \"${DEVICE:-auto}\"}"
} > "$OUT/build_info.json"
cat "$OUT/build_info.json"

# --- snapshot frozen manifests + ATK case JSONs, restore on exit ---
# A random sweep regenerates both. Snapshot only files that are already present.
FROZEN="$OUT/manifests_frozen"; mkdir -p "$FROZEN"
shopt -s nullglob
for src in "$AUDIT"/manifests/*.json "$AUDIT"/result/*/json/all_*.json; do
  cp "$src" "$FROZEN/"
done
# Called by the EXIT trap below.
# shellcheck disable=SC2317
restore_frozen() {
  for src in "$FROZEN"/*.json; do
    [ -f "$src" ] || continue
    base="$(basename "$src")"
    case "$base" in
      all_*.json)
        api="${base#all_}"; api="${api%.json}"
        mkdir -p "$AUDIT/result/${api}/json"
        cp "$src" "$AUDIT/result/${api}/json/"
        ;;
      coverage.json) ;;
      *)
        mkdir -p "$AUDIT/manifests"
        cp "$src" "$AUDIT/manifests/"
        ;;
    esac
  done
}
trap restore_frozen EXIT

# --- generate the random list (manifests + ATK case JSONs) ---
gen_args=(--cores 20 --replace-manifests --seed "$SEED")
if [ -n "$COUNT" ]; then
  gen_args+=(--count "$COUNT")
fi
if [[ -n ${ATK_PREPARED_DIR:-} ]]; then gen_args+=(--freeze-only); fi
"$ATK_PYTHON" "$AUDIT/generate.py" "${gen_args[@]}" 2>&1 | tee "$OUT/generate.log"
if [[ -n ${ATK_PREPARED_DIR:-} ]]; then
  "$ATK_PYTHON" "$HARNESS_ROOT/nightly_cases.py" restore "$ATK_PREPARED_DIR" "$FLAVOR"
fi
mkdir -p "$OUT/manifests"
# Only archive the APIs selected by this run's generator.
"$ATK_PYTHON" - "$AUDIT/manifests" "$OUT/manifests" <<'PYEOF'
import json
from pathlib import Path
import shutil
import sys

source, target = map(Path, sys.argv[1:])
coverage = source / "coverage.json"
for api in json.loads(coverage.read_text())["interfaces"]:
    shutil.copyfile(source / f"{api}.json", target / f"{api}.json")
shutil.copyfile(coverage, target / coverage.name)
PYEOF

# --- run ---
if [ -n "$DEVICE" ]; then
  RUNNER=(bash "$HARNESS_ROOT/run.sh" --repo "$REPO" --device "$DEVICE" --api all)
else
  RUNNER=(bash "$HARNESS_ROOT/run_auto.sh" --repo "$REPO" --api all
          --wait-seconds "${ATK_NPU_WAIT_SECONDS:-1800}")
fi
if [[ $FLAVOR == fa3 && -n ${ATK_FA3_BATCH_SIZE:-} ]]; then
  [[ $ATK_FA3_BATCH_SIZE =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid ATK_FA3_BATCH_SIZE' >&2; exit 2; }
  RUNNER+=(--batch-size "$ATK_FA3_BATCH_SIZE")
fi
runner_status=0
"${RUNNER[@]}" --run-dir "$OUT/run" 2>&1 | tee "$OUT/run.log" || runner_status=$?

# --- summarize, classify failures, write seed logs ---
summary_status=0
"$ATK_PYTHON" - "$OUT" "$runner_status" <<'PYEOF' || summary_status=$?
import glob, json, os, sys, collections
out = sys.argv[1]
rows = []
for f in glob.glob(f'{out}/run/results/*.json'):
    r = json.load(open(f))
    if isinstance(r, dict) and 'id' in r:
        rows.append(r)
groups = collections.Counter(); examples = {}
for r in rows:
    if r['status'] == 'passed':
        continue
    m = r.get('metrics') or {}
    outs = ','.join(sorted(k for k, v in m.items() if isinstance(v, dict) and not v.get('passed', True)))
    key = (r['api'], outs, (r.get('error') or {}).get('stage', 'comparison'))
    groups[key] += 1
    examples.setdefault(key, []).append(r['id'])
cls = {'total': len(rows), 'passed': sum(1 for r in rows if r['status'] == 'passed'),
       'failed_groups': [{'api': k[0], 'fail_outputs': k[1], 'stage': k[2], 'count': v,
                          'case_ids': sorted(examples[k])[:20]} for k, v in groups.most_common()]}
rechecks = [dict(api=r['api'], id=r['id'], **r['ct_recheck']) for r in rows if 'ct_recheck' in r]
if rechecks:
    cls['ct_rechecks'] = rechecks
json.dump(cls, open(f'{out}/classify.json', 'w'), indent=2, ensure_ascii=False)
bi = json.load(open(f'{out}/build_info.json'))
seed = open(f'{out}/seed').read().strip()
coverage = json.load(open(f'{out}/manifests/coverage.json'))
expected = coverage['total_cases']
expected_ids = {(api, case['id']) for api in coverage['interfaces']
                for case in json.load(open(f'{out}/manifests/{api}.json'))}
actual_ids = {(row['api'], row['id']) for row in rows}
summary_path = f'{out}/run/summary.json'
summary = json.load(open(summary_path)) if os.path.isfile(summary_path) else {}
complete = (expected > 0 and cls['total'] == cls['passed'] == expected
            and actual_ids == expected_ids and len(expected_ids) == expected
            and summary.get('totals', {}).get('not_executed') == 0
            and summary.get('expected') == summary.get('totals', {}).get('passed') == expected)
verdict = 'PASS' if sys.argv[2] == '0' and complete else 'FAIL'
with open(f'{out}/report.txt', 'w') as rpt:
    rpt.write(f'ATK random sweep  seed={seed}  {verdict}\n')
    rpt.write(f"repo={bi['git_ref']}@{bi['git'][:12]} so={bi['so_sha256'][:16]} device={bi['device']}\n")
    rpt.write(f"total={cls['total']} passed={cls['passed']} failed={cls['total']-cls['passed']}\n\n")
    if not complete or sys.argv[2] != '0':
        rpt.write(f"expected={expected} runner_exit={sys.argv[2]} summary={summary.get('totals')}\n")
    for check in rechecks:
        rpt.write(f"CT {check['api']} id={check['id']} rounds={check['rounds']} "
                  f"status={check['status']} outputs={','.join(check.get('checked_outputs', []))} "
                  f"details={check['directory']}\n")
        if check.get('message'):
            rpt.write(f"  {check['message']}\n")
    for g in cls['failed_groups']:
        rpt.write(f"[{g['count']}] {g['api']} fail={g['fail_outputs']} stage={g['stage']}\n")
        for cid in g['case_ids']:
            rpt.write(f"    reproduce: bash $HARNESS_ROOT/run.sh --repo <REPO> --device <DEV>"
                      f" --api {g['api']} --case-id {cid}\n")
line = (f"{seed} {verdict} total={cls['total']} passed={cls['passed']}"
        f" ref={bi['git_ref']}@{bi['git'][:12]} so={bi['so_sha256'][:12]} count={bi['count']}")
open(f'{out}/seed.log', 'w').write(line + '\n')
print(open(f'{out}/report.txt').read())
sys.exit(0 if verdict == 'PASS' else 1)
PYEOF

[ -f "$OUT/run/summary.json" ] && cp "$OUT/run/summary.json" "$OUT/"
mkdir -p "$(dirname "$SEED_LOG")"
cat "$OUT/seed.log" >> "$SEED_LOG"

echo "ATK-CI done (seed log: $SEED_LOG)"
exit "$summary_status"
