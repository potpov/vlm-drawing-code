#!/usr/bin/env bash
#SBATCH --job-name=wbai-sft
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out
#
# Supervised fine-tuning: QLoRA (4-bit NF4 base, LoRA r=16 alpha=16 on all linear layers) over
# the 82,791-sample mixture. This is stage 1 of two; stage 2 is slurm/02_distill.sbatch.
#
#   source env/cluster.sh
#   sbatch $(sbatch_common_args "$GRES_SFT") --output="$LOGDIR/%x-%j.out" slurm/01_sft.sbatch
#
# MEASURED COST for the 32B backbone on 4x H100-80GB: about 18 h for 2 epochs. A smaller
# backbone is proportionally cheaper. Four GPUs of >= 80 GB is the tested configuration; three
# will not hold the optimizer state for the 32B model.
#
# BEFORE YOU SUBMIT, the tokenized tree must exist for this MODEL_PATH's family -- either
# `sbatch slurm/00_generate_data.sbatch` with CONFIG=configs/data/train_mixture.yaml, or
# `python scripts/prepare_data.py --dataset sketchingsquad/vlm-drawing-data --model_class <family>`.
# A missing index file fails immediately rather than part-way through, so a dry run is cheap.
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
# Site settings first, defaults second: both use ${VAR:-...}, so precedence runs
# submit-time environment > env/cluster.local.sh > env/cluster.sh defaults.
[[ -f env/cluster.local.sh ]] && source env/cluster.local.sh
source env/cluster.sh

source "$CONDA_SH" && conda activate "$WBAI_ENV"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-VL-32B-Instruct}"
MODEL_CLASS="${MODEL_CLASS:-Qwen3-VL-Instruct}"
DATA="${DATA:-configs/manifests/sft_mixture.yaml}"
RUN_NAME="${RUN_NAME:-sft_$(date +%m%d_%H%M)}"
EPOCHS="${EPOCHS:-2}"
# QLoRA is the paper's recipe, but --use_lora defaults to False in the parser, so a launcher
# that stays silent runs a FULL fine-tune: different method, and far more memory than the
# walltime and GPU counts quoted above assume. Pass it explicitly.
USE_LORA="${USE_LORA:-true}"
LORA_RANK="${LORA_RANK:-16}"
LORA_ALPHA="${LORA_ALPHA:-16}"
LR="${LR:-1e-4}"
BATCH="${BATCH:-4}"
GRAD_ACC="${GRAD_ACC:-4}"

wbai_autoprobe_nccl_p2p

NPROC="${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L | wc -l)}"
echo "model   : $MODEL_PATH ($MODEL_CLASS)"
echo "data    : $DATA"
echo "run     : $RUN_NAME on $NPROC GPU(s)"
echo "outputs : $WBAI_OUTPUT_ROOT"

# Pick the accelerate config from the GPU count. ZeRO-3 is deliberately NOT the default: it
# pulls in DeepSpeed, which wants a CUDA toolkit (CUDA_HOME and nvcc) that the conda environment
# does not ship, so it fails before training starts. Sharding parameters is also not what QLoRA
# needs -- the 4-bit base is frozen and only the LoRA adapter and its optimizer state train, and
# those are small. Set ACCEL_CONFIG to override.
if [[ -z "${ACCEL_CONFIG:-}" ]]; then
    if (( NPROC > 1 )); then
        ACCEL_CONFIG=configs/accelerate/accelerate_ddp.yaml
    else
        ACCEL_CONFIG=configs/accelerate/accelerate_single.yaml
    fi
fi
echo "accel   : $ACCEL_CONFIG"

$(wbai_launcher) accelerate launch \
    --config_file "$ACCEL_CONFIG" \
    --num_processes "$NPROC" \
    -m vlm_drawing.cli.sft \
        --model_path "$MODEL_PATH" \
        --model_class "$MODEL_CLASS" \
        --data_path "$DATA" \
        --run_name "$RUN_NAME" \
        --save_dir "$WBAI_OUTPUT_ROOT" \
        --num_train_epochs "$EPOCHS" \
        --learning_rate "$LR" \
        --per_device_train_batch_size "$BATCH" \
        --gradient_accumulation_steps "$GRAD_ACC" \
        --use_lora "$USE_LORA" \
        --lora_ranking "$LORA_RANK" \
        --lora_alpha "$LORA_ALPHA" \
        "$@"
