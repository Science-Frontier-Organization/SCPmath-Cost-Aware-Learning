#!/usr/bin/env bash
set -eu
umask 077
cd "$(dirname "$0")"
export CTX_LIMIT="$(cat ../deadline)"
export CTX_OUT="$HOME/mm26context/v1/results"
export CTX_BACKUP="$PWD/stable"
export CTX_CORES="12,13,10,11,8,9,6,7"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
if [[ "$1" == "stream" ]]; then
    exec python -B -u stream.py
fi
mkdir -p "$HOME/mm26context/v1"
exec python -B -u driver.py "$@" >> "$HOME/mm26context/v1/run.log" 2>&1
