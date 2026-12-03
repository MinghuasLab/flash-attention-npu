#!/usr/bin/env bash
# Copyright (c) 2026, Minghua Shen.

# Audit the conda environments of a matrix image against the build gate:
# torch/torch_npu importability, plus their declared dependencies being
# present at compliant versions. Read-only; prints a pip install command per
# environment. Global `pip check` is intentionally not used: it also audits
# unrelated CANN toolchain packages.
#
# Usage:
#   bash ci/audit_matrix_envs.sh [env ...]
#   docker run --rm -v "$PWD:/workspace:ro" fa-npu-matrix:aarch64 \
#     bash /workspace/ci/audit_matrix_envs.sh
#   CONDA_BASE=/opt/miniconda3 bash ci/audit_matrix_envs.sh base
#
# Exit codes: 0 all envs clean; 1 at least one env needs attention;
# 2 audit could not run.

set -euo pipefail

conda_base="${CONDA_BASE:-/opt/conda}"
conda_script="$conda_base/etc/profile.d/conda.sh"
[ -f "$conda_script" ] || { echo "[env-audit][ERROR] conda not found: $conda_script" >&2; exit 2; }

if [ "$#" -gt 0 ]; then
  envs=("$@")
else
  mapfile -t envs < <(find "$conda_base/envs" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' 2>/dev/null | sort)
fi
[ "${#envs[@]}" -gt 0 ] || { echo "[env-audit][ERROR] no conda envs under $conda_base/envs" >&2; exit 2; }

# shellcheck disable=SC1090
source "$conda_script"

log() { printf '[env-audit] %s\n' "$*"; }
bad_envs=0

for env in "${envs[@]}"; do
  log "==== $env"
  if ! conda activate "$env" 2>/dev/null; then
    log "cannot activate this environment; skipped"
    bad_envs=$((bad_envs + 1))
    continue
  fi
  set +e
  timeout 120 python3 - <<'PY'
import re
import importlib.metadata as md

try:
    from packaging.markers import Marker
    from packaging.specifiers import SpecifierSet
except ImportError:  # fall back to the copy vendored in pip
    from pip._vendor.packaging.markers import Marker
    from pip._vendor.packaging.specifiers import SpecifierSet


def canon(name):
    return re.sub(r"[-_.]+", "-", name).strip().lower()


installed = {}
for dist in md.distributions():
    installed.setdefault(canon(dist.metadata["Name"] or ""), dist.version)

missing = {}     # name -> requirement string with version pin, for pip install
conflicts = []   # installed but violating the declared version constraint
unresolved = []  # marker evaluation failed, needs manual review
not_installed = 0
for dist_name in ("torch", "torch_npu"):
    try:
        requires = md.requires(dist_name) or []
    except md.PackageNotFoundError:
        print(f"[env-audit] {dist_name}: NOT INSTALLED")
        not_installed += 1
        continue
    for req in requires:
        parts = req.split(";", 1)
        base = parts[0].strip()
        match = re.match(r"[A-Za-z0-9._-]+", base)
        if match is None:
            continue
        name = match.group(0)
        marker = parts[1].strip() if len(parts) > 1 else ""
        if "extra ==" in marker:
            continue  # extras are not used by the FA build
        if marker:
            try:
                if not Marker(marker).evaluate():
                    continue
            except Exception:
                unresolved.append(req)
                continue
        spec = base[len(name):].strip()
        version = installed.get(canon(name))
        if version is None:
            missing.setdefault(canon(name), base)
        elif spec:
            try:
                satisfied = SpecifierSet(spec).contains(version)
            except Exception:
                satisfied = True
            if not satisfied:
                conflicts.append(f"{name}{spec} (required by {dist_name}), installed {version}")
                missing.setdefault(canon(name), base)

for mod in ("torch", "torch_npu"):
    if canon(mod) not in installed:
        continue  # already reported as NOT INSTALLED
    try:
        __import__(mod)
        print(f"[env-audit] import {mod}: OK")
    except Exception as exc:
        tail = str(exc).strip().splitlines()[-1][:160] if str(exc).strip() else ""
        print(f"[env-audit] import {mod}: FAIL {type(exc).__name__}: {tail}")

if missing:
    specs = sorted(missing.values())
    print("[env-audit] missing/non-compliant: " + " ".join(sorted(missing)))
    print("[env-audit] pip install " + " ".join(f"'{s}'" for s in specs))
else:
    print("[env-audit] missing/non-compliant: none")
if conflicts:
    print("[env-audit] version conflicts:")
    for line in sorted(set(conflicts)):
        print(f"[env-audit]   {line}")
if unresolved:
    print("[env-audit] unresolved markers (review manually):")
    for line in sorted(set(unresolved)):
        print(f"[env-audit]   {line}")
raise SystemExit(3 if missing or unresolved or not_installed else 0)
PY
  audit_rc=$?
  set -e
  conda deactivate
  if [ "$audit_rc" -ne 0 ]; then
    if [ "$audit_rc" -ne 3 ]; then
      log "audit could not complete (rc=$audit_rc)"
    fi
    bad_envs=$((bad_envs + 1))
  fi
done

if [ "$bad_envs" -gt 0 ]; then
  echo "[env-audit][ERROR] $bad_envs env(s) need attention; hand the lists above to the image maintainer" >&2
  exit 1
fi
log "all envs clean"
