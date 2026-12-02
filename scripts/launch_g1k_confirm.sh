#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:?expected smoke or train}
case "$mode" in smoke|train) ;; *) exit 2 ;; esac
test -z "$(git status --porcelain --untracked-files=no)"
data=${G1K_DATA_ROOT:-/home/XT/nuist/pythoncode/TimeDARTFirst}
python=${G1K_PYTHON:-/home/XT/miniconda3/envs/timedart/bin/python}
commit=$(git rev-parse --short=7 HEAD)
base="$data/outputs/logs/G1K-confirm/g1k_confirm_$commit"
exec "$python" -u scripts/run_g1k_confirm.py "$mode" --base "$base" --data-root "$data"
