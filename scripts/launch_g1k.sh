#!/usr/bin/env bash
# Run in a dedicated worktree. The Python runner verifies same-commit smoke before training.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:?expected smoke, train, report or all}
case "$mode" in smoke|train|report|all) ;; *) exit 2 ;; esac
test -z "$(git status --porcelain --untracked-files=no)"
data=${G1K_DATA_ROOT:-/home/XT/nuist/pythoncode/TimeDARTFirst}
python=${G1K_PYTHON:-/home/XT/miniconda3/envs/timedart/bin/python}
commit=$(git rev-parse --short=7 HEAD)
base="$data/outputs/logs/G1K/g1k_$commit"
run() {
    "$python" -u scripts/run_g1k.py "$1" --base "$base" --data-root "$data"
}
if [[ "$mode" == all ]]; then
    run smoke
    run train
    run report
else
    run "$mode"
fi
