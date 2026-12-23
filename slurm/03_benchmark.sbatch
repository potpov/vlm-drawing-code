#!/usr/bin/env bash
#SBATCH --job-name=wbai-benchmark
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=10:00:00
#SBATCH --output=%x-%j.out
#
# Run the nine-column benchmark on any model: one of ours, a raw open-weights backbone, or a
# commercial API model. This is the script you want if you are comparing against the paper.
#
#   source env/cluster.sh
#   MODEL_PATH=sketchingsquad/drawing-qwen3-vl-32b \
#     sbatch $(sbatch_common_args "$GRES_BENCH") \
#            $(sbatch_container_args "$BENCH_IMAGE" sketch-vllm-v4) \
#            --output="$LOGDIR/%x-%j.out" slurm/03_benchmark.sbatch
#
#   The image is docker://potpov/sketch-vllm:v4, the one the paper's benchmark runs used. Drop
#   the sbatch_container_args line to run in a venv with vLLM instead.
#
# WHAT IT NEEDS ON DISK: the raw benchmark layer only, which is a few MB.
#   python scripts/prepare_data.py --dataset sketchingsquad/vlm-drawing-data \
#       --model_class Qwen3-VL-Instruct --out data/benchmark --raw_only
#
# EVAL_SAMPLES defaults to 114, which is the whole benchmark. A smaller value TRUNCATES five of
# the nine columns (the cap can only lower a per-task count, never raise it), so numbers from a
# smaller value are not comparable with the paper. Lower it only for a smoke test.
#
# OUR CHECKPOINTS NEED BENCH_IS_THINKING=1. All three released checkpoints were distilled on
# thinking prompts. Their names carry neither "thinking" nor "instruct", and the family specs
# leave the question open, so the default resolves to INSTRUCT -- in which about half the outputs
# never close </answer> and the scores mean nothing.
#
# TWO COLUMNS CALL A PAID API. text_instructed_shapes and functions are graded by a VLM judge
# over OPENAI_API_KEY -- roughly 150 judged samples per run, on your account. Set
# SKIP_JUDGE_TASKS=1 to run the seven free columns only.
#
# WITHOUT WANDB (the default) results land in
#   $WBAI_OUTPUT_ROOT/<project>/<run_name>/predictions/<mode>__<task>.jsonl   per-sample
#   $WBAI_OUTPUT_ROOT/<project>/<run_name>/metrics.json                       per-task scores
# Set WANDB_MODE=online in env/cluster.local.sh to log there instead, with rendered images.
#
# MEASURED COST: 1-7 h at TP4 on H100 for a 32B model over all nine columns.
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
# Site settings first, defaults second: both use ${VAR:-...}, so precedence runs
# submit-time environment > env/cluster.local.sh > env/cluster.sh defaults.
[[ -f env/cluster.local.sh ]] && source env/cluster.local.sh
source env/cluster.sh

# Must run before anything imports vLLM: on a recent driver the forward-compat libcuda that
# vLLM's images prepend to LD_LIBRARY_PATH kills every worker with CUDA Error 803.
wbai_autoprobe_cuda_compat

# As in 02_distill.sbatch: keep the current interpreter if it already has vLLM (the container
# case), otherwise activate the eval environment.
if ! python -c "import vllm" 2>/dev/null; then
    VENV="${WBAI_EVAL_VENV:-$WBAI_VENV}"
    [[ -f "$VENV/bin/activate" ]] && source "$VENV/bin/activate"
fi

# The benchmark serves the model with vLLM, which lives in the EVAL environment
# (requirements/eval.txt) or in the benchmark container -- not in the training venv, whose
# torch version vLLM cannot share. Fail now rather than after the data loads.
if ! python -c "import vllm" 2>/dev/null; then
    echo "ERROR: vLLM is not importable in $(python -c 'import sys;print(sys.executable)')." >&2
    echo "       Create it with: python3.12 -m venv .venv-eval" >&2
    echo "                       .venv-eval/bin/pip install -r requirements/eval.txt" >&2
    echo "       then set WBAI_EVAL_VENV to it, or run the benchmark container." >&2
    exit 1
fi

MODEL_PATH="${MODEL_PATH:?set MODEL_PATH: a HF repo id, a local checkpoint, or a commercial model name}"
MODEL_CLASS="${MODEL_CLASS:-Qwen3-VL-Instruct}"
DATA="${DATA:-configs/manifests/table1.yaml}"
if [[ "${SKIP_JUDGE_TASKS:-0}" == "1" && "$DATA" == "configs/manifests/table1.yaml" ]]; then
    DATA=configs/manifests/table1_no_judge.yaml
fi
RUN_NAME="${RUN_NAME:-bench_$(basename "$MODEL_PATH")_$(date +%m%d_%H%M)}"
EVAL_SAMPLES="${EVAL_SAMPLES:-114}"
TP="${TP:-$(nvidia-smi -L | wc -l)}"

if [[ "$EVAL_SAMPLES" -lt 114 ]]; then
    echo "WARNING: EVAL_SAMPLES=$EVAL_SAMPLES truncates five of the nine columns;" >&2
    echo "         these numbers are NOT comparable with the paper (needs >= 114)." >&2
fi

echo "model : $MODEL_PATH ($MODEL_CLASS)"
echo "data  : $DATA"
echo "run   : $RUN_NAME   eval_samples=$EVAL_SAMPLES   tensor_parallel=$TP"
echo "out   : $WBAI_OUTPUT_ROOT"

# The package can be on PYTHONPATH without being pip-installed (that is the case inside the
# published image), so the console script is not guaranteed to exist.
if command -v whiteboard-benchmark >/dev/null 2>&1; then
    CLI=(whiteboard-benchmark)
else
    CLI=(python -m whiteboard.cli.benchmark)
fi

$(wbai_launcher) "${CLI[@]}" \
    --model_path "$MODEL_PATH" \
    --model_class "$MODEL_CLASS" \
    --data_path "$DATA" \
    --run_name "$RUN_NAME" \
    --save_dir "$WBAI_OUTPUT_ROOT" \
    --eval_samples "$EVAL_SAMPLES" \
    --use_vllm_offline true \
    --vllm_tensor_parallel_size "$TP" \
    "$@"
