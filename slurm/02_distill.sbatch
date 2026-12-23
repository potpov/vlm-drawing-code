#!/usr/bin/env bash
#SBATCH --job-name=wbai-distill
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out
#
# Stage 2: on-policy distillation of an SFT adapter. The student generates, the frozen teacher
# scores those generations, and the student is trained toward the teacher's distribution --
# forward KL only (--beta 0), top-16 logprobs.
#
#   source env/cluster.sh
#   PEFT_PATH=runs/DomainAdaptationVLM/<sft_run>/checkpoint-<N> \
#     sbatch $(sbatch_common_args "$GRES_DISTILL") --output="$LOGDIR/%x-%j.out" slurm/02_distill.sbatch
#
# EXACTLY THREE GPUs ON ONE NODE, one process each:
#   GPU 0  teacher   `trl vllm-serve`, the RAW base model, frozen
#   GPU 1  student   `trl vllm-serve`, receives LoRA weights over NCCL after every step
#   GPU 2  trainer   the training loop itself
# Teacher and student are the SAME base model; the only difference is the adapter. The run
# therefore distills the base model's general reasoning back INTO the SFT adapter, which is why
# it recovers the reasoning that SFT erodes without losing the drawing skill.
#
# THE DATA IS ALPACA, NOT DRAWINGS. --draw_samples 0 means no drawing prompts at all: the
# prompts are 19,944 general reasoning instructions. Drawing ability is preserved by the frozen
# adapter, not by continued drawing practice. This is the paper's configuration; changing it
# changes the result.
#
# CONTAINER. Needs trl's experimental distillation trainer, which ships in the published image
#   docker://potpov/sketch-vllm:v5-trl-deepspeed  ($DISTILL_IMAGE in env/cluster.sh)
# to the commit the paper used. A newer trl will run but is NOT the published recipe -- see
# the README. If your site runs this image under Enroot/pyxis, add the usual
# --container-image / --container-mounts flags to the submit line.
#
# MEASURED COST: ~14 h for 155 steps / 5 checkpoints on 3x H100-80GB with the 32B backbone.
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
# Site settings first, defaults second: both use ${VAR:-...}, so precedence runs
# submit-time environment > env/cluster.local.sh > env/cluster.sh defaults.
[[ -f env/cluster.local.sh ]] && source env/cluster.local.sh
source env/cluster.sh

# Use the interpreter we are already running under if it can do the job -- inside the training
# image it can -- and fall back to activating the conda env otherwise. Probing beats a flag: it
# needs nothing on the submit line, and in particular no `--export=ALL,VAR=...`, which on some
# Slurm sites silently requeue-holds the job.
if ! python -c "import trl.experimental.distillation" 2>/dev/null; then
    [[ -f "$CONDA_SH" ]] && source "$CONDA_SH" && conda activate "$WBAI_ENV"
fi

# PREFLIGHT. Distillation needs two things the training conda env does NOT have: trl's
# experimental distillation trainer (absent from every tagged trl release we pin for SFT) and
# vLLM (which cannot share an env with the training torch). Checking here turns a 20-minute
# failure deep inside the run into an immediate, explanatory one.
missing=""
python -c "import trl.experimental.distillation" 2>/dev/null || missing="$missing trl.experimental.distillation"
python -c "import vllm"                          2>/dev/null || missing="$missing vllm"
if [[ -n "$missing" ]]; then
    cat >&2 <<EOF
ERROR: this interpreter cannot run on-policy distillation. Missing:$missing
       ($(python -c "import sys;print(sys.executable)"))

Distillation does NOT run in the training conda environment, by design:
  * the trl we pin for SFT ships no experimental.distillation
  * vLLM requires torch 2.11 while the training stack is torch 2.8

Run it in the training image instead (containers/Dockerfile.train), which pins the exact trl
commit the paper used:

    docker run --gpus all -v "\$PWD:/opt/whiteboardai" whiteboardai-train \
        bash slurm/02_distill.sbatch

On a Slurm site with pyxis/Enroot, add the image to the submit line and nothing else -- the
script detects the container by probing the interpreter, so it needs no extra variable (and in
particular no --export=ALL,VAR=..., which on some sites silently requeue-holds the job):

    source env/cluster.sh
    sbatch $(sbatch_common_args "$GRES_DISTILL") \
           $(sbatch_container_args "$DISTILL_IMAGE" sketch-vllm-v5) slurm/02_distill.sbatch

--container-name makes the image unpack once and be reused; without it some sites re-unpack a
multi-GB image for every job, costing ~20 minutes before anything starts.

See the README for the pin and why it matters.
EOF
    exit 1
fi

MODEL="${MODEL:-Qwen/Qwen3-VL-32B-Instruct}"
PEFT_PATH="${PEFT_PATH:?set PEFT_PATH to the SFT checkpoint to distill, e.g. runs/DomainAdaptationVLM/<run>/checkpoint-320}"
RUN_NAME="${RUN_NAME:-distill_$(date +%m%d_%H%M)}"
EPOCHS="${EPOCHS:-1}"
LR="${LR:-4e-5}"
BATCH_SIZE="${BATCH_SIZE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"

# Distinct ports so two jobs on one node do not collide.
BASE_PORT=$(( 8000 + (${SLURM_JOB_ID:-0} % 500) * 4 ))
TEACHER_PORT=$BASE_PORT
STUDENT_PORT=$((BASE_PORT + 1))
GROUP_PORT=$((BASE_PORT + 2))
ACCEL_PORT=$((BASE_PORT + 3))

wbai_autoprobe_nccl_p2p
wbai_autoprobe_cuda_compat

NGPU=$(nvidia-smi -L | wc -l)
if [[ "$NGPU" -lt 3 ]]; then
    echo "ERROR: need 3 GPUs on one node, found $NGPU. Submit with --gres=gpu:3." >&2
    exit 1
fi

LOGS="${LOGDIR}/${SLURM_JOB_ID:-local}"
mkdir -p "$LOGS"

serve() {   # $1 = gpu, $2 = port, $3 = logfile
    CUDA_VISIBLE_DEVICES="$1" trl vllm-serve \
        --model "$MODEL" \
        --host 127.0.0.1 --port "$2" \
        --tensor_parallel_size 1 \
        --gpu_memory_utilization 0.90 \
        --max_model_len "${MAX_MODEL_LEN:-4096}" \
        --dtype bfloat16 --enforce_eager --trust_remote_code \
        > "$3" 2>&1 &
}

wait_healthy() {  # $1 = name, $2 = port, $3 = pid, $4 = logfile
    for _ in $(seq 1 150); do
        curl -fsS "http://127.0.0.1:$2/health" >/dev/null 2>&1 && { echo "[launch] $1 ready (:$2)"; return 0; }
        kill -0 "$3" 2>/dev/null || { echo "[launch] $1 died during startup"; tail -n 60 "$4"; return 1; }
        sleep 10
    done
    echo "[launch] $1 never became healthy"; tail -n 60 "$4"; return 1
}

# Kill the servers on ANY exit. Without this a wedged vLLM server holds the allocation until the
# walltime runs out, which turns a crashed 20-minute run into a lost 24-hour one.
cleanup() {
    for pid in "${TEACHER_PID:-}" "${STUDENT_PID:-}"; do
        [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true
    done
    sleep 5
    for pid in "${TEACHER_PID:-}" "${STUDENT_PID:-}"; do
        [[ -n "$pid" ]] && kill -9 "$pid" 2>/dev/null || true
    done
}
trap cleanup EXIT

echo "[launch] teacher GPU0::$TEACHER_PORT   student GPU1::$STUDENT_PORT   trainer GPU2"
serve 0 "$TEACHER_PORT" "$LOGS/vllm_teacher.log"; TEACHER_PID=$!
serve 1 "$STUDENT_PORT" "$LOGS/vllm_student.log"; STUDENT_PID=$!
wait_healthy TEACHER "$TEACHER_PORT" "$TEACHER_PID" "$LOGS/vllm_teacher.log" || exit 1
wait_healthy STUDENT "$STUDENT_PORT" "$STUDENT_PID" "$LOGS/vllm_student.log" || exit 1

# Single-GPU trainer, NO DeepSpeed on purpose: with one training process ZeRO-3 shards nothing
# and breaks gradient checkpointing (it frees gathered params, so the recompute sees empty
# tensors). Plain single-GPU keeps checkpointing working and the frozen base plus activations
# fit in 80 GB.
CUDA_VISIBLE_DEVICES=2 accelerate launch \
    --config_file configs/accelerate/accelerate_single.yaml \
    --num_processes=1 --main_process_port="$ACCEL_PORT" \
    -m vlm_drawing.cli.distill \
        --model "$MODEL" \
        --peft_path "$PEFT_PATH" \
        --teacher_url "http://127.0.0.1:${TEACHER_PORT}" \
        --vllm_host 127.0.0.1 --vllm_port "$STUDENT_PORT" --vllm_group_port "$GROUP_PORT" \
        --run_name "$RUN_NAME" --save_dir "$WBAI_OUTPUT_ROOT" --project OnPolicyDistillation \
        --draw_samples 0 \
        --beta 0 --loss_top_k 16 \
        --num_train_epochs "$EPOCHS" --learning_rate "$LR" \
        --per_device_train_batch_size "$BATCH_SIZE" --gradient_accumulation_steps "$GRAD_ACCUM" \
        --save_steps 25 --log_completions_steps 2 --num_completions_to_print 8 \
        "$@"
