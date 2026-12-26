#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=$1
out=$(realpath "$2")
export PY=${PY:-$HOME/miniconda3/envs/nanovllm/bin/python}
export PLOT_PY=${PLOT_PY:-$HOME/miniconda3/bin/python}
export MANTA_ROOT="$PWD/data/vendor/manta"
export MANTA_PY=${MANTA_PY:-$PWD/.envs/manta/bin/python}
export EXP_ROOT="$out/papers/training" LOG_DIR="$out/papers/logs" EXP_TAG=manta_3b
export MANTA_DIR=${MANTA_DIR:-$EXP_ROOT/manta_3b_stage2}
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 MPLBACKEND=Agg
mkdir -p "$out/papers"
if [[ "$mode" == prepare ]]; then
  export CUDA_VISIBLE_DEVICES=''
  if ! "$MANTA_PY" -c "import torch,transformers,pyarrow,datasets;assert transformers.__version__=='4.43.1'" 2>/dev/null; then
    bash scripts/envs.sh
  fi
  "$MANTA_PY" data/vendor/manta/tests/test_manta.py
  "$MANTA_PY" -m scripts.test_manta_bridge
  if [[ ! -s "$MANTA_DIR/output/instruction_adapter.pt" || -e "$EXP_ROOT/manta_3b_stage1" ]]; then
    "$PY" -m scripts.corpora
  fi
  exit 0
fi
if [[ $mode == check ]]; then
  export CUDA_VISIBLE_DEVICES=''
  "$PY" -u -m baselines.papers "$out" --check
  "$PLOT_PY" -m spc.report "$out"
  exit 0
fi
[[ "$mode" == all || "$mode" == core ]]
echo 'Evaluating SPC, Uniform, MANTA allocator and FlexComp'
"$PY" -u -m baselines.papers "$out"
"$PLOT_PY" -m spc.report "$out"
if [[ "$mode" == core ]]; then
  echo "Core comparisons complete"
  exit 0
fi
if [[ "$MANTA_DIR" == "$EXP_ROOT/manta_3b_stage2" && ! -e "$MANTA_DIR/.STAGE_DONE" ]]; then
  echo 'Training upstream MANTA on PG19 and MRQA'
  export MODEL_ID=$("$PY" -c 'import json;print(json.load(open("configs/all.json"))["model"])')
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"
  export PATH="$(dirname "$MANTA_PY"):$PATH" WANDB_MODE=disabled
  export S1_EXTRA="--set data_config.output_dir='$out/papers/tokens/pg19'"
  export S2_EXTRA="--set data_config.output_dir='$out/papers/tokens/mrqa'"
  export SPC_WORKER="$PWD/baselines/manta_worker.py"
  sed 's|"$REPO/train/matryoshka_trainer.py"|"$SPC_WORKER"|' "$MANTA_ROOT/scripts/train.sh" > "$out/papers/train.sh"
  grep -q 'python "$SPC_WORKER"' "$out/papers/train.sh"
  bash "$out/papers/train.sh"
fi
test -s "$MANTA_DIR/output/instruction_adapter.pt"
"$MANTA_PY" -m baselines.manta_qa "$out/papers" "$MANTA_DIR"
"$PY" -m scripts.score_native "$out/papers"
"$PLOT_PY" -m spc.report "$out"
echo 'Both paper comparisons complete'
