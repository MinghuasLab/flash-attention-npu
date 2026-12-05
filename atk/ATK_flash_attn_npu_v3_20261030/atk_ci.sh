#!/usr/bin/env bash
# ATK random-seed accuracy sweep — self-contained deliverable for CI.
#
# One docker (existing fa-npu-ci image, or the derived atk image) + this script.
# The script pulls the operator repo and the ATK harness itself, builds v3/910,
# generates a random-seed case list, runs it, and archives everything needed to
# reproduce. Frozen manifests are snapshotted and restored when the harness is
# a local checkout, so local debugging never clobbers the 2335-case frozen list.
#
# Interface for the CI runner:
#   bash atk_ci.sh --out <DIR> [--seed N] [--count N] [--ref REF] [--device N]
#
#   --out        output directory (required in CI; default under harness runs/)
#   --seed       master seed; default random. Recorded in $OUT/seed and $OUT/seed.log
#   --count      total cases, evened out per API (default 2000)
#   --ref        operator ref to test (default main)
#   --repo-url   operator repo to clone (default upstream MinghuasLab/flash-attention-npu)
#   --repo       use a local operator repo instead of cloning (skips the pull)
#   --harness    local ATK harness dir (default: the copy this script lives in)
#   --device     single physical NPU id; omit to auto-pick idle cards
#   --no-build   skip the v3/910 build (local debug with a prebuilt .so)
#   --seed-log   append one summary line per run to this file
#                (default <harness>/runs/seed_history.log)
#
# Exit code: 0 iff every case passed (and at least one ran).
set -eo pipefail

DEFAULT_REPO_URL=https://github.com/MinghuasLab/flash-attention-npu.git

HARNESS_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export HARNESS_ROOT
SEED=""; COUNT=2000; REF=main; REPO=""; REPO_URL="$DEFAULT_REPO_URL"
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

[ -n "$SEED" ] || SEED=$(( $(date +%s) % 1000000000 ))
[ -n "$OUT" ] || OUT="$HARNESS_ROOT/runs/atk_ci_$(date +%Y%m%d_%H%M%S)_seed${SEED}"
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
[ -n "$SEED_LOG" ] || SEED_LOG="$HARNESS_ROOT/runs/seed_history.log"
echo "$SEED" > "$OUT/seed"
echo "ATK-CI out=$OUT seed=$SEED count=$COUNT ref=$REF device=${DEVICE:-auto}"

source "${ASCEND_ENV_FILE:-/usr/local/Ascend/ascend-toolkit/set_env.sh}" 2>/dev/null || true
ATK_PYTHON="${ATK_PYTHON:-$(command -v python || command -v python3 || true)}"
ATK_EXECUTABLE="${ATK_EXECUTABLE:-$(command -v atk || true)}"
export ATK_PYTHON ATK_EXECUTABLE
export PATH="$(dirname "$ATK_EXECUTABLE"):$PATH"
if ! command -v atk >/dev/null; then
  echo "atk not found; installing from harness wheels/"
  "$ATK_PYTHON" -m pip install --quiet "$HARNESS_ROOT"/wheels/atk-*.whl     || { echo "atk wheel install failed" >&2; exit 2; }
  export PATH="$(dirname "$ATK_PYTHON"):$PATH"
  ATK_EXECUTABLE="$(command -v atk || true)"; export ATK_EXECUTABLE
  command -v atk >/dev/null || { echo "atk still unavailable" >&2; exit 2; }
fi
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

# --- build v3/910 ---
if [ "$NO_BUILD" -eq 0 ]; then
  (cd "$REPO" && FLASH_ATTN_BUILD_VERSION=v3 FLASH_ATTN_BUILD_NPU=910 \
    "$ATK_PYTHON" setup.py build_ext --inplace) 2>&1 | tee "$OUT/build.log"
fi
SO="$(ls "$REPO"/flash_attn_npu_3/flash_attn_npu_3*.so 2>/dev/null | head -1)"
[ -n "$SO" ] || { echo "no built .so under $REPO/flash_attn_npu_3" >&2; exit 2; }

AUDIT="$HARNESS_ROOT/host_only_audit_20261029"
{
  echo "{\"repo\": \"$REPO\""
  echo ", \"git\": \"$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)\""
  echo ", \"git_ref\": \"$(git -C "$REPO" rev-parse --abbrev-ref HEAD 2>/dev/null || echo detached)\""
  echo ", \"harness_git\": \"$(git -C "$HARNESS_ROOT" rev-parse HEAD 2>/dev/null || echo unversioned)\""
  echo ", \"so_sha256\": \"$(sha256sum "$SO" | cut -d' ' -f1)\""
  echo ", \"seed\": $SEED, \"count\": $COUNT"
  echo ", \"device\": \"${DEVICE:-auto}\"}"
} > "$OUT/build_info.json"
cat "$OUT/build_info.json"

# --- snapshot frozen manifests + ATK case JSONs, restore on exit ---
# A random sweep regenerates both. Snapshot only files that are already present.
FROZEN="$OUT/manifests_frozen"; mkdir -p "$FROZEN"
for api in fixed varlen kvcache; do
  [ -f "$AUDIT/manifests/${api}.json" ] && cp "$AUDIT/manifests/${api}.json" "$FROZEN/"
  [ -f "$AUDIT/result/${api}/json/all_${api}.json" ] && cp "$AUDIT/result/${api}/json/all_${api}.json" "$FROZEN/"
done
restore_frozen() {
  for api in fixed varlen kvcache; do
    [ -f "$FROZEN/${api}.json" ] && cp "$FROZEN/${api}.json" "$AUDIT/manifests/"
    if [ -f "$FROZEN/all_${api}.json" ]; then
      mkdir -p "$AUDIT/result/${api}/json"
      cp "$FROZEN/all_${api}.json" "$AUDIT/result/${api}/json/"
    fi
  done
}
trap restore_frozen EXIT

# --- generate the random list (manifests + ATK case JSONs) ---
"$ATK_PYTHON" "$AUDIT/generate.py" --cores 20 --replace-manifests \
  --seed "$SEED" --count "$COUNT" 2>&1 | tee "$OUT/generate.log"
mkdir -p "$OUT/manifests"
cp "$AUDIT"/manifests/{fixed,varlen,kvcache}.json "$OUT/manifests/"

# --- run ---
if [ -n "$DEVICE" ]; then
  RUNNER=(bash "$HARNESS_ROOT/run.sh" --repo "$REPO" --device "$DEVICE" --api all)
else
  RUNNER=(bash "$HARNESS_ROOT/run_auto.sh" --repo "$REPO" --api all)
fi
"${RUNNER[@]}" --run-dir "$OUT/run" 2>&1 | tee "$OUT/run.log" || true

# --- summarize, classify failures, write seed logs ---
"$ATK_PYTHON" - "$OUT" <<'PYEOF'
import glob, json, os, sys, collections, datetime
out = sys.argv[1]
rows = []
for f in glob.glob(f'{out}/run/**/results/*.json', recursive=True):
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
json.dump(cls, open(f'{out}/classify.json', 'w'), indent=2, ensure_ascii=False)
bi = json.load(open(f'{out}/build_info.json'))
seed = open(f'{out}/seed').read().strip()
verdict = 'PASS' if cls['total'] == cls['passed'] and cls['total'] else 'FAIL'
with open(f'{out}/report.txt', 'w') as rpt:
    rpt.write(f'ATK random sweep  seed={seed}  {verdict}\n')
    rpt.write(f"repo={bi['git_ref']}@{bi['git'][:12]} so={bi['so_sha256'][:16]} device={bi['device']}\n")
    rpt.write(f"total={cls['total']} passed={cls['passed']} failed={cls['total']-cls['passed']}\n\n")
    for g in cls['failed_groups']:
        rpt.write(f"[{g['count']}] {g['api']} fail={g['fail_outputs']} stage={g['stage']}\n")
        for cid in g['case_ids']:
            rpt.write(f"    reproduce: bash $HARNESS_ROOT/run.sh --repo <REPO> --device <DEV>"
                      f" --api {g['api']} --case-id {cid}\n")
line = (f"{seed} {verdict} total={cls['total']} passed={cls['passed']}"
        f" ref={bi['git_ref']}@{bi['git'][:12]} so={bi['so_sha256'][:12]} count={bi['count']}")
open(f'{out}/seed.log', 'w').write(line + '\n')
print(open(f'{out}/report.txt').read())
PYEOF

summary=$(find "$OUT/run" -maxdepth 2 -name summary.json | head -1)
[ -n "$summary" ] && cp "$summary" "$OUT/"
mkdir -p "$(dirname "$SEED_LOG")"
cat "$OUT/seed.log" >> "$SEED_LOG"

read -r total passed _ < <("$ATK_PYTHON" -c "import json;s=json.load(open('$OUT/summary.json'));t=s['totals'];print(t['passed']+t['failed']+t['error'], t['passed'])" 2>/dev/null || echo "0 0")
echo "ATK-CI done: total=$total passed=$passed  (seed log: $SEED_LOG)"
[ "$total" = "$passed" ] && [ "$total" != "0" ]
