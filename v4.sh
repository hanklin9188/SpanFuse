#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
export V4_MODE=${1:-full} OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 MPLBACKEND=Agg TOKENIZERS_PARALLELISM=false
[[ $V4_MODE == full || $V4_MODE == quick ]] || exit 2
py=${PY:-$HOME/miniconda3/envs/nanovllm/bin/python}
plot=${PLOT_PY:-$HOME/miniconda3/bin/python}
[[ -x $py ]] || py=python3
[[ -x $plot ]] || plot=$py
out=$root/results/v4/$V4_MODE
mkdir -p "$out"
if [[ -f v3/config.json ]]; then
  export PYTHONPATH="$root/v2:$root"
  cd v2
else
  export PYTHONPATH="$root"
fi
if [[ ${2:-} == report ]];then exec "$plot" -m v4.report "$out";fi
exec 9>"$out/.lock"
flock -n 9 || { echo "Already running $out"; exit 1; }
exec > >(tee -a "$out/run.log") 2>&1
if [[ ${2:-} != prepared ]];then
CUDA_VISIBLE_DEVICES='' "$py" -m v4.test
CUDA_VISIBLE_DEVICES='' "$py" -m v4.run prepare
"$plot" -c 'import matplotlib,numpy,scipy'
CUDA_VISIBLE_DEVICES="" "$py" -m v4.audit
if [[ ${2:-} == verify ]];then exit;fi
fi
echo "Waiting for GPU lock"
exec 8>"/tmp/gesc-$UID.lock"
flock 8
if [[ -f $root/v3/config.json ]];then
  "$py" -u -m v4.run quality
  "$plot" -m v4.report "$out"
  "$py" -u -m v4.run speed
else
  "$py" -u -m v4.run study
fi
"$plot" -m v4.report "$out"
