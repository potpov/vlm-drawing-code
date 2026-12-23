#!/usr/bin/env bash
# Site configuration — every SLURM script sources this, nothing hardcodes a cluster.
#
#   cp env/cluster.local.sh.example env/cluster.local.sh   # edit that, it is gitignored
#
# Each value can also be overridden per-job from the environment:
#   PARTITION=gpu ACCOUNT=myproj sbatch slurm/01_sft.sbatch
#
# The defaults below are deliberately generic and will NOT match your cluster. Set at least
# PARTITION, ACCOUNT and GRES_* before the first submit; `sbatch --test-only slurm/01_sft.sbatch`
# validates them without queueing anything.

# --- SLURM -------------------------------------------------------------------------------
export PARTITION="${PARTITION:-gpu}"
export ACCOUNT="${ACCOUNT:-}"                 # many sites require one; leave empty if yours does not
export GRES_SFT="${GRES_SFT:-gpu:4}"          # SFT: 4 GPUs, >= 80 GB each for the 32B backbone
export GRES_DISTILL="${GRES_DISTILL:-gpu:3}"  # distillation: exactly 3 (teacher / student / trainer)
export GRES_BENCH="${GRES_BENCH:-gpu:4}"      # benchmark: tensor-parallel vLLM
export GRES_CPU="${GRES_CPU:-}"               # data generation is CPU-only
export CONSTRAINT="${CONSTRAINT:-}"           # e.g. "GPU_SKU:H100"; empty means no constraint
export EXCLUDE_NODES="${EXCLUDE_NODES:-}"     # comma-separated node list, or empty
export LOGDIR="${LOGDIR:-$HOME/whiteboardai-logs}"

# --- Repo and environment ------------------------------------------------------------------
export REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export CONDA_SH="${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
export WBAI_ENV="${WBAI_ENV:-whiteboardai}"            # environment.yml   — generate data, SFT
export WBAI_EVAL_ENV="${WBAI_EVAL_ENV:-whiteboardai}"  # environment-eval.yml — benchmark (vLLM)
# These are two environments on purpose: vLLM requires torch 2.11 and the training stack is on
# torch 2.8, so one env cannot hold both. Set WBAI_EVAL_ENV=whiteboardai-eval once you have
# created it; the benchmark launcher checks for vLLM and says so if it is missing.

# --- Data and outputs ----------------------------------------------------------------------
# Read by whiteboard/paths.py; every config path uses the {data_root} placeholder.
export WBAI_DATA_ROOT="${WBAI_DATA_ROOT:-$REPO_ROOT/data}"
export WBAI_OUTPUT_ROOT="${WBAI_OUTPUT_ROOT:-$REPO_ROOT/runs}"

# Keep the model cache off your home quota if it is small: the 32B backbone is ~64 GB.
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

# --- Logging ---------------------------------------------------------------------------------
# Off by default so a first run needs no account. Set WANDB_MODE=online and WANDB_ENTITY to log.
export WANDB_MODE="${WANDB_MODE:-disabled}"

# --- Containers --------------------------------------------------------------------------------
# The images the paper's runs used, published on Docker Hub. Distillation needs its image; the
# benchmark can use its own or a conda env with vLLM. containers/ holds the Dockerfiles if you
# would rather rebuild.
export BENCH_IMAGE="${BENCH_IMAGE:-docker://potpov/sketch-vllm:v4}"
export DISTILL_IMAGE="${DISTILL_IMAGE:-docker://potpov/sketch-vllm:v5-trl-deepspeed}"
export CONTAINER_MOUNTS="${CONTAINER_MOUNTS:-}"   # e.g. "/scratch:/scratch"; the repo is mounted anyway

mkdir -p "$LOGDIR"

# `sbatch` fragments the scripts below reuse.
# How to start the job step. Inside a container there is no Slurm client at all, and under
# `srun ... <script>` the step already exists -- in both cases srun must not be called again.
# Prints nothing when the caller should run the command directly.
wbai_launcher() {
    if command -v srun >/dev/null 2>&1 && [[ -z "${SLURM_STEP_ID:-}" ]]; then
        echo srun
    fi
}

# pyxis/Enroot flags for one of the images above. $1 = image, $2 = a name to unpack under.
# Passing a name matters: without it some sites re-unpack a multi-GB image for every job,
# which costs ~20 minutes before anything starts.
sbatch_container_args() {
    [[ -z "${1:-}" ]] && return 0
    local args=(--container-image="$1" --container-workdir="$REPO_ROOT")
    [[ -n "${2:-}"              ]] && args+=(--container-name="$2")
    [[ -n "$CONTAINER_MOUNTS"   ]] && args+=(--container-mounts="$CONTAINER_MOUNTS")
    printf '%s\n' "${args[@]}"
}

sbatch_common_args() {
    local gres="$1"
    local args=(--partition="$PARTITION" --nodes=1)
    [[ -n "$ACCOUNT"        ]] && args+=(--account="$ACCOUNT")
    [[ -n "$gres"           ]] && args+=(--gres="$gres")
    [[ -n "$CONSTRAINT"     ]] && args+=(--constraint="$CONSTRAINT")
    [[ -n "$EXCLUDE_NODES"  ]] && args+=(--exclude="$EXCLUDE_NODES")
    printf '%s\n' "${args[@]}"
}

# Call this INSIDE a job, never at submit time: it probes the GPUs of the machine it runs on.
#
# On RTX PRO 6000 nodes PCIe P2P hangs the first NCCL collective -- a bare 2-rank all-reduce
# times out at 100 s with P2P on and finishes 64M floats in 0.24 s with NCCL_P2P_DISABLE=1.
# It bites distillation hardest, where it is least visible: both vLLM servers run
# tensor_parallel_size 1 and the trainer is single-process, yet the trainer still pushes LoRA
# weights to the student server over a 2-rank NCCL group, and that wedges with the log silent
# for hours. H100 has NVLink and is unaffected, so probe instead of hard-coding. The weight
# sync is a few LoRA tensors per save, so the shared-memory path costs nothing that matters.
# An explicit NCCL_P2P_DISABLE in the environment always wins.
wbai_autoprobe_nccl_p2p() {
    if [[ -n "${NCCL_P2P_DISABLE:-}" ]]; then
        echo "[nccl] NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE} (from the environment)"
        return
    fi
    if nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | grep -q "RTX PRO 6000"; then
        export NCCL_P2P_DISABLE=1
        echo "[nccl] RTX PRO 6000 detected -> NCCL_P2P_DISABLE=1 (PCIe P2P hangs this topology)"
    else
        export NCCL_P2P_DISABLE=0
    fi
}

# --- CUDA forward-compat: decide per NODE, never hard-code -------------------------------
# vLLM's official images bake VLLM_ENABLE_CUDA_COMPATIBILITY=1 into the image environment. On
# `import vllm`, vllm/env_override.py::_maybe_set_cuda_compatibility_path() then PREPENDS
# /usr/local/cuda-<ver>/compat to LD_LIBRARY_PATH *before* torch is imported. That directory
# ships a forward-compat libcuda for pre-r580 drivers.
#
# Forward-compat user-space must not be older than the kernel driver. On a host running r580 or
# newer the bundled libcuda shadows the working host driver and every vLLM worker dies in
# init_device with CUDA Error 803, "unsupported display driver / cuda driver combination". On an
# older host the shim is REQUIRED, because a CUDA 13 runtime needs >= r580 user-space. So the
# correct value depends on the node you land on, which a queued job cannot know in advance.
#
# vLLM's own docstring also warns that forward-compat is unsupported on consumer/RTX GPUs, which
# fail the same way; those ship with recent drivers, so the >= 580 test covers them.
#
# MASK_CUDA_COMPAT=1 forces compat OFF, =0 forces it ON, unset = auto.
wbai_autoprobe_cuda_compat() {
    local mode="${MASK_CUDA_COMPAT:-auto}" drv major
    if [[ "$mode" == "auto" ]]; then
        drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n1)
        major="${drv%%.*}"
        if [[ -n "$major" ]] && [[ "$major" -ge 580 ]] 2>/dev/null; then
            mode=1
            echo "[cuda] host driver ${drv} >= 580 -> CUDA forward-compat OFF (auto)"
        else
            mode=0
            echo "[cuda] host driver ${drv:-unknown} < 580 -> CUDA forward-compat ON (auto)"
        fi
    else
        echo "[cuda] MASK_CUDA_COMPAT=${MASK_CUDA_COMPAT} (from the environment)"
    fi
    if [[ "$mode" == "1" ]]; then
        export VLLM_ENABLE_CUDA_COMPATIBILITY=0
    else
        export VLLM_ENABLE_CUDA_COMPATIBILITY=1
    fi
}
