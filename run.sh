#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
m=${1:-all}
# Do not inherit another project’s experiment output directory.
unset OUT
export PY=${PY:-$HOME/miniconda3/envs/nanovllm/bin/python} PLOT_PY=${PLOT_PY:-$HOME/miniconda3/bin/python}
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 MPLBACKEND=Agg
case "$m" in
 audit)
   bash run.sh prepare
   SPC_OUT=results/check bash run.sh check
   bash scripts/check_resume.sh
   CUDA_VISIBLE_DEVICES='' exec "$PY" -m scripts.check_bench;;
 export) exec "$PY" -m scripts.export;;
 import) shift; "$PY" -m spc.external "$@"; exec "$PLOT_PY" -m spc.report "$1";;
 report) exec "$PLOT_PY" -m spc.report "${2:-results/all}";;
 check|verify|prepare) export CUDA_VISIBLE_DEVICES='';;
 pilot|core|all|smoke|gated|ask|manta|manta-train|icae|dast) ;;
 *) exit 2;;
esac
out=${SPC_OUT:-results/$m}
mkdir -p "$out"
exec 9>>"$out/.lock"
flock -n 9 || exit 1
exec > >(tee -a "$out/run.log") 2>&1
"$PY" scripts/verify_0.py
"$PY" scripts/verify_1.py
"$PY" -m unittest discover -s tests -v
if [[ $m == verify ]]; then exit 0; fi
if [[ $m == prepare ]]; then
  "$PY" scripts/qa.py
  "$PY" -m scripts.benchdata
  "$PY" -m scripts.preflight
  "$PLOT_PY" -c "import matplotlib, numpy"
  exit 0
fi
if [[ $m != ask && ( ! -s data/bench.jsonl || ! -f data/vendor/manta/model/elastic_allocator.py ) ]]; then
  "$PY" -m scripts.benchdata
fi
if [[ $m == all ]]; then bash scripts/papers.sh prepare "$out"; fi
if [[ $m != check ]]; then
  for lock in ../KVQuota/results/joint/pipeline.lock ../GESC/results/joint/pipeline.lock ../URTC/artifacts/.llama-suite.lock "/tmp/gesc-$UID.lock"; do
    if [[ -d $(dirname "$lock") ]]; then
      exec {fd}>"$lock"
      echo "Waiting for $lock"
      flock "$fd"
    fi
  done
  if [[ ! -s data/qa.jsonl ]]; then "$PY" scripts/qa.py; fi
fi
case "$m" in
  manta|manta-train|icae|dast) exec bash scripts/native.sh "$m" "${2:-results/all}";;
esac
if [[ $m == ask ]]; then shift; exec "$PY" -m spc.deploy "$@"; fi
trap '"$PLOT_PY" -m spc.report "$out"' EXIT
"$PY" -u -m spc.main "$m" "$out"
if [[ $m == all ]]; then
  bash scripts/papers.sh all "$out"
elif [[ $m == core ]]; then
  bash scripts/papers.sh core "$out"
elif [[ $m == check ]]; then
  bash scripts/papers.sh check "$out"
fi
echo "Review $PWD/$out/index.html"
