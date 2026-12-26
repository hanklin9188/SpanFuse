#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "$1" in
 manta-train)
   export MODEL_ID=$("$PY" -c 'import json;print(json.load(open("configs/all.json"))["model"])')
   export EXP_TAG=manta_3b CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=0 WANDB_MODE=disabled
   export PATH="$(dirname "${MANTA_PY:?Set MANTA_PY to a Python executable in the isolated upstream environment}"):$PATH"
   cd data/vendor/manta
   exec bash scripts/train.sh;;
 manta)
   export MANTA_DIR=${MANTA_DIR:-$PWD/data/vendor/manta/experiment/manta_3b_stage2}
   test -s "$MANTA_DIR/output/instruction_adapter.pt" || { echo "Missing MANTA stage-2 checkpoint in $MANTA_DIR"; exit 2; }
   "$PY" -m scripts.export
   "${MANTA_PY:?Set MANTA_PY}" -m scripts.native_manta "$2"
   "$PY" -m spc.external "$2" MANTA "$2/manta_predictions.json"
   exec "$PLOT_PY" -m spc.report "$2";;
 icae)
   export PATH="$(dirname "${ICAE_PY:?Set ICAE_PY}"):$PATH"
   model=$(realpath "${ICAE_WEIGHTS:?Set ICAE_WEIGHTS to the compatible Mistral 7B adapter}")
   cd data/vendor/icae/code/icae_v2
   exec bash fine_tuned_inference_script.sh "$model";;
 dast)
   export PATH="$(dirname "${DAST_PY:?Set DAST_PY}"):$PATH"
   ckpt=$(realpath "${DAST_CHECKPOINT:?Set DAST_CHECKPOINT to the Llama2 7B checkpoint}")
   cd data/vendor/dast
   exec torchrun --nproc_per_node 1 --master_port 29520 -m main.eval_longbench --model_name_or_path "$ckpt" --enable_ultragist --ultragist_ratio 0 2 4 8 16 32 --ultragist_ratio_mix adapt-1024;;
 *) exit 2;;
esac
