#!/usr/bin/env bash
# I0 launcher (Claude 2026-11-30).  Run INSIDE a clean worktree of the reviewed commit (branch exp/I0).
# Usage: bash scripts/launch_i0.sh <i0smoke|i0run>
#   i0smoke : uv B C A report, all with --smoke (200 V2 issues per farm); must complete (smoke_passed) before i0run.
#   i0run   : the same chain on the formal data; needs the passed smoke chain of THIS commit (checked by i0_probe.py).
# Smoke exits on first failure. In the formal chain the three criteria are independent: a failed or over-budget mode stops only itself
# (failed.json kept, never rerun); B is skipped when uv did not complete; report always runs last and records each
# mode's status ("超预算未完成" for over budget).  uv runs with the gfs_g0 python (xarray), the rest with timedart.
# Env: I0_WORKERS (uv reader processes, default 8), I0_PYTHON, I0_GFS_PYTHON, I0_DATA_ROOT.
# Never reuses an output directory: fix -> new commit -> new worktree -> new base.
set -euo pipefail
DATA=${I0_DATA_ROOT:-/home/XT/nuist/pythoncode/TimeDARTFirst}
LOGS=$DATA/outputs/logs
PY=${I0_PYTHON:-/home/XT/miniconda3/envs/timedart/bin/python}
GPY=${I0_GFS_PYTHON:-/home/XT/miniconda3/envs/gfs_g0/bin/python}
HERE=$(cd "$(dirname "$0")/.." && pwd)
MODE=${1:?usage: launch_i0.sh <i0smoke|i0run>}

if [ "$MODE" = "__chain" ]; then
  # internal: bash scripts/launch_i0.sh __chain <base> <protocol sha> <flag or ->
  BASE=$2; SHA=$3; FLAG=$4; [ "$FLAG" = "-" ] && FLAG=""
  cd "$HERE"
  step() {   # step <mode> <python>
    echo "[I0] start $1 $(date -u +%FT%TZ)"
    "$2" scripts/i0_probe.py --mode "$1" --logs "$LOGS" --base "$BASE" --protocol-sha256 "$SHA" $FLAG \
      --workers "${I0_WORKERS:-8}"
  }
  if [ "$FLAG" = "--smoke" ]; then
    step uv "$GPY"
    for mode in B C A; do step "$mode" "$PY"; done
  else
    if step uv "$GPY"; then
      step B "$PY" || echo "[I0] B failed or over budget (see failed.json)"
    else
      echo "[I0] uv failed or over budget: B skipped"
    fi
    step C "$PY" || echo "[I0] C failed or over budget (see failed.json)"
    step A "$PY" || echo "[I0] A failed or over budget (see failed.json)"
  fi
  step report "$PY"
  echo "[I0] chain done $(date -u +%FT%TZ)"
  exit 0
fi

if [ -n "$(git -C "$HERE" status --porcelain --untracked-files=no)" ]; then
  echo "worktree not clean: $HERE"; exit 1
fi
COMMIT=$(git -C "$HERE" rev-parse --short=7 HEAD)
SHA=$(sha256sum "$HERE/configs/i0_protocol.json" | cut -d' ' -f1)
BASE=$LOGS/I0/i0_${COMMIT}
case "$MODE" in
  i0smoke) FLAG="--smoke" ;;
  i0run)   FLAG="-" ;;
  *) echo "unknown mode $MODE"; exit 1 ;;
esac
mkdir -p "$BASE"
# Persistent atomic claim: duplicate clicks must not replace the log or PID.
if ! mkdir "$BASE/.$MODE.launch"; then echo "launch already claimed: $MODE (do not retry)"; exit 1; fi
nohup bash "$HERE/scripts/launch_i0.sh" __chain "$BASE" "$SHA" "$FLAG" > "$BASE/$MODE.log" 2>&1 &
echo $! > "$BASE/$MODE.pid"
echo "started I0 chain $MODE pid=$(cat "$BASE/$MODE.pid") commit=$COMMIT protocol=$SHA"
echo "base=$BASE log=$BASE/$MODE.log summary=$BASE/$( [ "$MODE" = i0smoke ] && echo smoke_report || echo report )/SUMMARY.md"
