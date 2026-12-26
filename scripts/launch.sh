#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-all}
case "$mode" in all|core|pilot|smoke|gated) ;; *) exit 2;; esac
session=soft-prompt-$mode
out=${SPC_OUT:-results/$mode}
if tmux has-session -t "=$session" 2>/dev/null; then
  active=$(tmux show-environment -t "$session" SPC_OUT 2>/dev/null || true)
  if [[ "$active" != SPC_OUT=* ]]; then
    echo "Existing $session has no recorded SPC_OUT. Inspect with tmux attach -t $session." >&2
    exit 1
  fi
  out=${active#SPC_OUT=}
  echo "Already running in $session"
else
  mkdir -p "$out"
  out=$(realpath "$out")
  opts=(-e "SPC_OUT=$out")
  for name in PY PLOT_PY MANTA_PY MANTA_DIR CUDA_VISIBLE_DEVICES; do
    if [[ -n ${!name:-} ]]; then opts+=(-e "$name=${!name}"); fi
  done
  tmux new-session -d -s "$session" -c "$PWD" "${opts[@]}" "bash ./run.sh $mode"
fi
echo "tmux attach -t $session"
echo "tail -f $(realpath "$out")/run.log"
echo "Report $(realpath "$out")/index.html"
