#!/usr/bin/env bash
# Default: synthetic, temporary, no network. Explicit runs use a caller-provided backend.
set -euo pipefail
python_bin="${PYTHON:-python3}"
python_bin="$(command -v "$python_bin")"
if [[ "$python_bin" != /* ]]; then python_bin="$PWD/$python_bin"; fi
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"

usage() {
    echo "Usage: bash script/reproduce.sh [demo | {train|evaluate|run|all} DATA_DIR WEIGHTS_DIR BACKEND]" >&2
    exit 2
}

if [[ "${1:-demo}" == demo ]]; then
    [[ $# -le 1 ]] || usage
    cd "$root"
    if ! "$python_bin" -c 'import numpy, torch' 2>/dev/null; then
        echo "Install the ACP dependencies with: $python_bin -m pip install -e '.[acp]'" >&2
        exit 2
    fi
    exec "$python_bin" -m examples.offline
fi
[[ $# == 4 ]] || usage
stage="$1"
case "$stage" in train|evaluate|run|all) ;; *) usage ;; esac
# Resolve arguments before switching to the repository for module imports.
data="$(realpath -m -- "$2")"
weights="$(realpath -m -- "$3")"
backend="$4"
[[ -n "$backend" && -n "$2" && -n "$3" ]] || usage
cd "$root"

check_run() {
    local d="$1" w="$2"
    if [[ "$stage" != evaluate ]]; then
        [[ -r "$d/train.jsonl" ]] || { echo "Missing $d/train.jsonl" >&2; exit 2; }
        [[ ! -e "$w" ]] || { echo "Choose a new weights path: $w" >&2; exit 2; }
    fi
    if [[ "$stage" != train ]]; then
        [[ -r "$d/test.jsonl" ]] || { echo "Missing $d/test.jsonl" >&2; exit 2; }
    fi
}

run_one() {
    local d="$1" w="$2"
    if [[ "$stage" != evaluate ]]; then
        echo "Training ACP from $d" >&2
        "$python_bin" -m examples.reproduce train "$d/train.jsonl" "$w" --backend "$backend"
    fi
    if [[ "$stage" != train ]]; then
        echo "Evaluating $d" >&2
        "$python_bin" -m examples.reproduce evaluate "$d/test.jsonl" "$w" --backend "$backend"
    fi
}

if [[ "$stage" == all ]]; then
    datasets=(metaqa webqsp cwq)
    for name in "${datasets[@]}"; do check_run "$data/$name" "$weights/$name"; done
    for name in "${datasets[@]}"; do run_one "$data/$name" "$weights/$name"; done
else
    check_run "$data" "$weights"
    run_one "$data" "$weights"
fi
