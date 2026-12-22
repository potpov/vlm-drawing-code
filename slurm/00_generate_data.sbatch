#!/usr/bin/env bash
#SBATCH --job-name=wbai-generate
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
#
# Generate a dataset tree from scratch. CPU ONLY -- no GPU is involved; the tokenizer runs on
# the CPU and rendering is cairo. Submit with the partition and account your site needs:
#
#   source env/cluster.sh
#   sbatch $(sbatch_common_args "$GRES_CPU") --output="$LOGDIR/%x-%j.out" slurm/00_generate_data.sbatch
#
# Choose what to build with CONFIG (default: the benchmark, which is small and quick):
#   CONFIG=configs/data/benchmark.yaml       697 records, ~10 min, ~11 MB raw
#   CONFIG=configs/data/train_mixture.yaml   82,791 records, several hours, ~1.7 GB raw
#                                            + a LARGE tokenized layer, see docs/DATA.md
#
# Reproducing the paper's numbers does not need this script at all -- take the published
# dataset instead (scripts/prepare_data.py). Use this to build data for a new backbone, or to
# extend the benchmark with a task of your own.
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
# Site settings first, defaults second: both use ${VAR:-...}, so precedence runs
# submit-time environment > env/cluster.local.sh > env/cluster.sh defaults.
[[ -f env/cluster.local.sh ]] && source env/cluster.local.sh
source env/cluster.sh

source "$CONDA_SH" && conda activate "$WBAI_ENV"

CONFIG="${CONFIG:-configs/data/benchmark.yaml}"
MODEL_CLASS="${MODEL_CLASS:-Qwen3-VL-Instruct}"

# The training mixture needs all three, and they are NOT defaults; see the header of
# configs/data/train_mixture.yaml for what each one does.
EXTRA_ARGS="${EXTRA_ARGS:-}"
if [[ "$CONFIG" == *train_mixture* && -z "$EXTRA_ARGS" ]]; then
    EXTRA_ARGS="--augment_prompts --reasoning_text --augmented_bank v3"
fi

echo "config      : $CONFIG"
echo "model class : $MODEL_CLASS"
echo "output      : $WBAI_DATA_ROOT"
echo "extra       : ${EXTRA_ARGS:-<none>}"

srun whiteboard-generate \
    --model_class "$MODEL_CLASS" \
    --data_config "$CONFIG" \
    --output_dir "$WBAI_DATA_ROOT" \
    --workers "${SLURM_CPUS_PER_TASK:-16}" \
    $EXTRA_ARGS
