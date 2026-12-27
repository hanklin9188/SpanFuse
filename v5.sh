#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
export V5_MODE=${1:-full} OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 MPLBACKEND=Agg TOKENIZERS_PARALLELISM=false
[[ $V5_MODE == full || $V5_MODE == quick ]] || exit 2
py=${PY:-$HOME/miniconda3/envs/nanovllm/bin/python}
plot=${PLOT_PY:-$HOME/miniconda3/bin/python}
[[ -x $py ]] || py=python3
[[ -x $plot ]] || plot=$py
out=$root/results/v5/$V5_MODE
mkdir -p "$out"
export PYTHONPATH="$root"
if [[ -f v3/config.json ]]; then export PYTHONPATH="$root/v2:$root"; cd v2; fi
if [[ ${2:-} == report ]];then exec "$plot" "$root/review5.py" "$out";fi
exec 9>"$out/.lock"
flock -n 9 || exit 1
exec > >(tee -a "$out/run.log") 2>&1
CUDA_VISIBLE_DEVICES='' "$py" -m v5.test
CUDA_VISIBLE_DEVICES='' "$py" -m v5.run prepare
"$plot" -c 'import matplotlib,numpy,scipy'
if [[ ${2:-} == verify ]];then exit;fi
exec 8>"/tmp/gesc-$UID.lock"
flock -n 8 || { echo "GPU busy"; exit 1; }
if [[ -f $root/v3/config.json ]];then
  for phase in calibrate quality speed;do "$py" -u -m v5.run "$phase";done
else
  "$py" -u -m v5.run study
fi
"$plot" "$root/review5.py" "$out"
