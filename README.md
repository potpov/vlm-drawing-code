# Measuring and Improving Drawing Abilities in Vision-Language Models through the Lens of Human Cognition

Marco Cipriano, Hannah Gao, Idan Shenfeld, Gerard de Melo, Antonio Torralba, Yael Vinker

[Project page](https://potpov.github.io/vlm-drawing/) · [Models and data](https://huggingface.co/sketchingsquad)

This repository holds the two-stage training recipe (supervised fine-tuning followed by on-policy
distillation), the generators for the training and benchmark data, the nine-task drawing
benchmark, and the three released checkpoints.

| | |
|---|---|
| [1. Installation](#1-installation) | environments and dependencies |
| [2. Data](#2-data) | download or generate |
| [3. Usage](#3-usage) | SFT, distillation, benchmark, SLURM |
| [4. Checkpoints](#4-checkpoints) | the released models |
| [5. Adding a task](#5-adding-a-task) | |

---

## 1. Installation

SFT runs on 4 GPUs and takes about 4 h for the 4B backbone, about 19 h for the 27B one.
On-policy distillation runs on 3 GPUs and takes about 6 h and about 24 h respectively. Data
generation and scoring run on CPU. The data is on the Hugging Face Hub and has to be tokenized
for one model family before SFT.

We used a Python environment for data generation and SFT, and vLLM inside a Docker container for
the benchmark and for distillation.

| stage | environment |
|---|---|
| data generation, SFT | conda env `whiteboardai` |
| benchmark | `potpov/sketch-vllm:v4` |
| on-policy distillation | `potpov/sketch-vllm:v5-trl-deepspeed` |

### Python environment — data generation and SFT

```bash
git clone https://github.com/potpov/vlm-drawing-code.git
cd vlm-drawing-code

conda env create -f environment.yml
conda activate whiteboardai && pip install -e .
```

With pip instead of conda:

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 \
    --index-url https://download.pytorch.org/whl/cu128     # match your CUDA
pip install -r requirements/datagen.txt                     # generators and scorers (CPU)
pip install -r requirements/train.txt                       # adds SFT
pip install -e .
```

`flash-attn` is not installed by the requirements files, because it compiles against the torch
already present: `pip install flash-attn==2.8.3 --no-build-isolation`. It is optional; without it
the code uses sdpa.

### Docker images

The images the paper's runs used are published:

```bash
docker pull potpov/sketch-vllm:v4                 # benchmark
docker pull potpov/sketch-vllm:v5-trl-deepspeed   # distillation
```

Both carry vLLM 0.20.1 on torch 2.11; the distillation image also carries the `trl` commit the
distillation trainer needs. `containers/` holds the Dockerfiles for both, if you want to rebuild
rather than pull.

### API keys (optional)

```bash
cp .env.example .env
```

Two of the nine benchmark columns are graded by a VLM judge and require an API key
(~150 calls per run). Everything else runs without an account.

### Verify

```bash
python -c "import whiteboard; print('ok')"
python -c "import torch, vllm; print(torch.__version__, vllm.__version__)"   # benchmark env
# expected: 2.11.0+cu130 (or another cu13 build) and 0.20.1
```

Run the pipeline on a small model to confirm generation, rendering and scoring work. One GPU, a
few minutes, no API key:

```bash
whiteboard-benchmark \
    --model_path Qwen/Qwen3-VL-2B-Instruct --model_class Qwen3-VL-Instruct \
    --data_path configs/manifests/table1_no_judge.yaml \
    --eval_samples 8 --run_name smoke \
    --use_vllm_offline true --vllm_tensor_parallel_size 1
```

Results are written to `runs/SketchBenchmark/smoke/metrics.json`.

---

## 2. Data

### Download

```bash
# benchmark: 697 samples, ~5 MB
BENCH=tu_sketch_completion,sketch_completion_with_points,complete_polygons_randomCenter,draw_common_objects,shape_arrangements,text_instructed_shapes,plot_functions,trace_complex_osterrieth,trace_complex_bender

python scripts/prepare_data.py --dataset sketchingsquad/whiteboard-bench \
    --model_class Qwen3-VL-Instruct --out data/benchmark --raw_only --tasks "$BENCH"

# training mixture: 82,791 samples, 419 MB
python scripts/prepare_data.py --dataset sketchingsquad/whiteboard-bench \
    --model_class Qwen3-VL-Instruct --out data/training_tasks --workers 32
```

Without `--tasks` the first command downloads the training mixture too, since both live in one
dataset repo.

`--raw_only` skips the tokenized layer, which the benchmark does not need. The tree is keyed by
`--model_class`, so prepare it for the family you are going to benchmark: the raw records are the
same for every family, but `Gemma4` will not read a `Qwen3-VL-Instruct` tree.

Scripts read `WBAI_DATA_ROOT` (default `./data`). Config paths use a `{data_root}` placeholder, so
no path needs editing.

### Layout

```
data/<tree>/<model_class>/<task>/
    test.json               raw records, model-agnostic
    images/                 input images
    tokenised_test/*.pt     token ids and pixel tensors, specific to one tokenizer
    test_indexes.json       read by the training dataloader
```

The published dataset contains the **raw layer only**. The tokenized layer is rebuilt locally by
`prepare_data.py`.

| | raw | tokenized, per model family |
|---|---|---|
| training mixture | 1.7 GB | ~985 GB |
| benchmark | ~11 MB | ~5 GB |

### Generate

All data is procedurally generated. Use this path to support a new backbone, change task
difficulty, or add a task.

```bash
# benchmark: 697 records, ~10 minutes
whiteboard-generate --model_class Qwen3-VL-Instruct \
    --data_config configs/data/benchmark.yaml

# training mixture: 82,791 records (these three flags are not defaults)
whiteboard-generate --model_class Qwen3-VL-Instruct \
    --data_config configs/data/train_mixture.yaml \
    --augment_prompts --reasoning_text --augmented_bank v3
```

A data config sets the output folder and gives each task its per-split sample counts and
task-specific parameters. `configs/data/benchmark.yaml` is commented task by task. Generation is
deterministic given a seed.

`--model_class` selects the tokenizer, and generation writes the tokenized layer that SFT reads,
so generate with the backbone you intend to train: `Qwen3-VL-Instruct`, `Qwen2.5-VL-Instruct`,
`Qwen3.8` or `Gemma4`. To convert an existing tree to another family without regenerating, use
`whiteboard/data/retokenize.py`.

---

## 3. Usage

### SFT

Run in the Python environment.

```bash
whiteboard-sft \
    --model_path Qwen/Qwen3-VL-32B-Instruct \
    --model_class Qwen3-VL-Instruct \
    --data_path configs/manifests/sft_mixture.yaml \
    --run_name my_sft --num_train_epochs 2 --learning_rate 1e-4
```

QLoRA: 4-bit NF4 base, LoRA r=16, α=16 on all linear layers. Approximately 18 h on 4×H100-80GB for
the 32B backbone.

### Distillation

Run in the distillation container. Requires exactly 3 GPUs on one node.

```bash
PEFT_PATH=runs/DomainAdaptationVLM/my_sft/checkpoint-320 \
    bash slurm/02_distill.sbatch
```

The prompts are general reasoning instructions, not drawing tasks (`--draw_samples 0`). This is
the configuration used in the paper.

### Benchmark

Run in the benchmark container. Works with the released checkpoints, open-weights backbones and
commercial APIs.

```bash
whiteboard-benchmark \
    --model_path sketchingsquad/whiteboard-qwen3-vl-32b \
    --model_class Qwen3-VL-Instruct \
    --data_path configs/manifests/table1.yaml \
    --eval_samples 114 \
    --use_vllm_offline true --vllm_tensor_parallel_size 4
```

Output goes to `runs/<project>/<run_name>/`: `predictions/<mode>__<task>.jsonl` per sample and
`metrics.json` per task. Set `WANDB_MODE=online` to log to Weights & Biases with rendered images.

- `--eval_samples` must be at least 114. It is a per-task cap, so a lower value truncates five of
  the nine columns and the results are not comparable with the paper.
- `text_instructed_shapes` and `functions` call a paid API. Use
  `configs/manifests/table1_no_judge.yaml` to run the seven free columns.

### SLURM

Each stage can be run as a SLURM job with the scripts in `slurm/`. Set your partition, account and
GPU resources in `env/cluster.local.sh`, then submit.

```bash
cp env/cluster.local.sh.example env/cluster.local.sh
source env/cluster.sh

sbatch $(sbatch_common_args "$GRES_CPU")  slurm/00_generate_data.sbatch
sbatch $(sbatch_common_args "$GRES_SFT")  slurm/01_sft.sbatch

sbatch $(sbatch_common_args "$GRES_DISTILL") \
       $(sbatch_container_args "$DISTILL_IMAGE" sketch-vllm-v5) slurm/02_distill.sbatch

sbatch $(sbatch_common_args "$GRES_BENCH") \
       $(sbatch_container_args "$BENCH_IMAGE" sketch-vllm-v4) slurm/03_benchmark.sbatch
```

`sbatch_container_args` emits the pyxis flags for one of the published images. The name it takes
is where the image unpacks: passing one makes it unpack once and be reused, instead of costing
~20 minutes on every job.

| script | GPUs | measured walltime |
|---|---|---|
| `00_generate_data.sbatch` | none | ~10 min benchmark; hours for the mixture |
| `01_sft.sbatch` | 4 × ≥80 GB | ~18 h, 32B, 2 epochs |
| `02_distill.sbatch` | exactly 3 | ~14 h, 155 steps |
| `03_benchmark.sbatch` | 4 (tensor parallel) | 1–7 h |

Each script documents its variables in its header. `sbatch --test-only` validates a submission
without queueing it.

---

## 4. Checkpoints

We publish our three final distilled models, one per backbone, merged from their LoRA adapters.
All other checkpoints in the paper can be reproduced with `01_sft.sbatch` followed by
`02_distill.sbatch`.

| backbone | checkpoint | dtype | size |
|---|---|---|---|
| Qwen3-VL-32B-Instruct | `sketchingsquad/whiteboard-qwen3-vl-32b` | float16 | 63 GB |
| Qwen3.5-27B | `sketchingsquad/whiteboard-qwen35-27b` | bfloat16 | 51 GB |
| Gemma-4-E4B-it | `sketchingsquad/whiteboard-gemma4-e4b` | bfloat16 | 15 GB |

```python
from transformers import AutoModelForImageTextToText, AutoProcessor

model = AutoModelForImageTextToText.from_pretrained(
    "sketchingsquad/whiteboard-qwen3-vl-32b", torch_dtype="auto", device_map="auto")
processor = AutoProcessor.from_pretrained("sketchingsquad/whiteboard-qwen3-vl-32b")
```

The models emit a series of polyline drawing commands as SVG `<path>` elements inside an
`<answer>` block. `whiteboard.utils.parse_markup` extracts them;
`whiteboard.evaluation.rendering_fn` rasterizes them.

All three are distillation checkpoints, trained on thinking prompts, so benchmark them with
thinking enabled:

```bash
MODEL_PATH=sketchingsquad/whiteboard-gemma4-e4b BENCH_IS_THINKING=1 \
    sbatch ... slurm/03_benchmark.sbatch
```

Without it they run in instruct mode, where about half the outputs never close `</answer>` and
the scores mean nothing.

To benchmark your own checkpoints, set `whiteboard_model_family` in their `config.json` to one of
the keys in `_MODEL_SPECS`, for example `"qwen3-vl"`. Without it the loader infers the family from
the model name and may silently pick the wrong dtype or thinking mode.

---

## 5. Adding a task

We encourage extensions to the benchmark.

A task is a single class in `whiteboard/data/tasks/`;
`whiteboard/data/tasks/trace_complex_bender.py` is a short complete example. Register it in
`whiteboard/data/generate.py` and add a block to a data config, and it generates, scores and
reports alongside the existing tasks.

| scorer | use when | reports |
|---|---|---|
| `gt_compare` | there is one correct drawing | chamfer distance |
| `gt_compare_with_bg` | the stimulus is part of the answer and must be redrawn | chamfer + match accuracy |
| `Classify_shape_and_position` | tailored for shape arrangement | arrangement accuracy |
| `CLIPScore` | many drawings are correct, e.g. "draw a cat" | top-1 / top-5 retrieval |
| `VLM_as_judge` | more complex cases | judged accuracy (paid API) |

`whiteboard-generate --write_examples` renders a few samples per task, input and ground truth side
by side, into `<output_dir>/examples`. Use it to check the reference drawing before submitting.

Open a pull request with the task module, its config block and a rendered example.

---

## Citation

```bibtex
@misc{cipriano2026drawing,
  title         = {Measuring and Improving Drawing Abilities in Vision-Language Models
                   through the Lens of Human Cognition},
  author        = {Cipriano, Marco and Gao, Hannah and Shenfeld, Idan and
                   de Melo, Gerard and Torralba, Antonio and Vinker, Yael},
  year          = {2026},
  eprint        = {2612.37223},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.37223}
}
```
