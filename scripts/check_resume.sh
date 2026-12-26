#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp -a results/check/. "$tmp/"
rm "$tmp/17/"{finished.json,E4-E6.done,matched-controls.done,matched-controls.offsets}
printf 'partial record' >> "$tmp/17/scores.jsonl"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 PLOT_PY=${PLOT_PY:-$HOME/miniconda3/bin/python} MPLBACKEND=Agg
"${PY:-$HOME/miniconda3/envs/nanovllm/bin/python}" -m spc.main check "$tmp"
for p in summary.csv risk.csv oracle.csv 17/scores.jsonl; do cmp "results/check/$p" "$tmp/$p"; done
echo 'Resume verified'
