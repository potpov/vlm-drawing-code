# WhiteboardAI

Official repository for the paper **Measuring and Improving Drawing Abilities in Vision-Language
Models through the Lens of Human Cognition**.

[Project page](https://potpov.github.io/vlm-drawing/) · [Models and data](https://huggingface.co/sketchingsquad)

It contains the two-stage training recipe (supervised fine-tuning followed by on-policy
distillation), the procedural generators for the training and benchmark data, the nine-task
drawing benchmark, and the three released checkpoints.

| | |
|---|---|
| [1. Installation](#1-installation) | environments and dependencies |
| [2. Data](#2-data) | download or generate |
| [3. Usage](#3-usage) | benchmark, SFT, distillation |
| [4. SLURM](#4-slurm) | cluster scripts |
| [5. Checkpoints](#5-checkpoints) | the released models |
| [6. Reproducing the paper](#6-reproducing-the-paper) | |
| [7. Adding a task](#7-adding-a-task) | |
| [Troubleshooting](#troubleshooting) · [Citation](#citation) · [Data sources](#data-sources-and-licensing) | |

---

## 1. Installation

Training and inference require GPUs. Data generation and scoring run on CPU.

We used a Python environment for data generation and SFT, and vLLM inside a Docker container for
the benchmark and for distillation.

| stage | environment |
|---|---|
| data generation, SFT | conda env `whiteboardai` |
| benchmark | `containers/Dockerfile.eval` |
| on-policy distillation | `containers/Dockerfile.train` |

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
the code uses sdpa. Gemma 4 always uses sdpa, because its head_dim of 512 exceeds FlashAttention
2's limit.

### Docker — benchmark and distillation

```bash
docker build -f containers/Dockerfile.eval  -t whiteboardai-eval  .
docker build -f containers/Dockerfile.train -t whiteboardai-train .
```

Both images carry vLLM 0.20.1 on torch 2.11. `Dockerfile.train` also pins the exact `trl` commit
used for distillation, installed last with `--no-deps` so that pip does not replace it with a
released version. `trl.experimental.distillation` has changed since our runs, so the pin is
required.

### Benchmark without Docker

A conda environment for the benchmark is also provided. It cannot be merged with the training
environment: vLLM requires torch 2.11 and SFT requires torch 2.8.

```bash
conda env create -f environment-eval.yml
conda activate whiteboardai-eval && pip install -e .
```

`requirements/eval.txt` is the pip equivalent. It is standalone and installs its own torch through
vLLM, so do not install it on top of the training environment.

### System packages

Scoring rasterizes predictions with cairo. A font must be installed, otherwise tasks that render
SVG `<text>` produce blank images and score zero.

```bash
sudo apt-get install libcairo2 libpango-1.0-0 libpangocairo-1.0-0 \
                     libgdk-pixbuf-2.0-0 fonts-dejavu-core
```

Both conda environments install these from conda-forge. Skip this step when using conda.

### API keys (optional)

```bash
cp .env.example .env
```

Two of the nine benchmark columns are graded by a VLM judge and require an API key
(~150 calls per run). Everything else runs without an account. Weights & Biases is disabled by
default; results are written to disk.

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
# benchmark: 697 samples
python scripts/prepare_data.py --dataset sketchingsquad/whiteboard-bench \
    --model_class Qwen3-VL-Instruct --out data/benchmark --raw_only

# training mixture: 82,791 samples
python scripts/prepare_data.py --dataset sketchingsquad/whiteboard-bench \
    --model_class Qwen3-VL-Instruct --out data/training_tasks --workers 32
```

Scripts read `WBAI_DATA_ROOT` (default `./data`). Config paths use a `{data_root}` placeholder, so
no path needs editing. Either environment can run this step.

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

Tokenization is a function of six fields — `system_prompt`, `user_preamble`, `user_task`, `image`,
`gt`, `reasoning` — plus the model family and the `add_reasoning` flag. Round-tripping a tree
through the published format reproduces the generator's `.pt` files bit-for-bit. The benchmark
reads the raw layer directly, so `--raw_only` is sufficient for it.

Each model family needs its own tokenized tree. A `.pt` file holds ids from one processor, and
mixing families raises no error. The `{model_class}` placeholder keeps the trees separate.
Supported families are listed in `whiteboard/data/model_families.py`: `Qwen3-VL-Instruct`,
`Qwen2.5-VL-Instruct`, `Qwen3.8`, `Gemma4`.

A record has 17 fields, identical for every task. Images are 504×504, or 256×256 for the sketch
tasks; `draw_common_objects` is text-only and its `image` field is null. `scoring_meta` is a
per-task dictionary used by the digit and placement tasks, stored as a JSON string.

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

Regenerating `benchmark.yaml` from a clean checkout reproduces all 697 benchmark records exactly:
identical ground truth, identical prompts, pixel-identical images.

The training mixture regenerates as equivalent data, not identical bytes. The generators changed
after the 2026-08-19 build, mainly in the wording of digit-task derivations. Use the published
dataset to reproduce the paper's training runs.

Two tasks fetch source data from public Hugging Face datasets at generation time:
`sketch_completion` and `sketch_completion_with_points` from `sketchingsquad/TU_partial`, and
`draw_common_objects` from `sketchingsquad/QuickdrawHDexamples`. Both are ungated. On an offline
node, pre-fetch them into `HF_HOME`. All other tasks generate from code and `assets/`.

### Benchmark contents

697 samples across nine columns:

| column | n | metric |
|---|---:|---|
| bender | 8 | chamfer distance |
| osterrieth | 11 | chamfer distance |
| complete_easy_shapes | 100 | `chamfer_match_acc` |
| draw_common_objects | 100 | `clipscore_top1_acc` |
| shape_arrangements | 100 | `shape_arrangement_acc` |
| sketch_completion | 114 | `clipscore_top1_acc` |
| sketch_completion_with_points | 114 | `clipscore_top1_acc` |
| text_instructed_shapes | 100 | `vlm_judge_acc` (paid) |
| functions | 50 | `vlm_judge_acc` (paid) |

`complete_easy_shapes` reports an accuracy rather than a distance because the task is whether the
shape closed.

The training mixture is 82,791 samples across three families: Visual Reproduction (25,000),
Attention and Tracing (47,818) and Numerical Reasoning (9,973).

---

## 3. Usage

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

The student generates, the frozen teacher scores those generations, and the student is trained
toward the teacher's distribution. Teacher and student share the same base model and differ only
by the adapter, so the run restores the base model's general reasoning in the fine-tuned adapter.

The prompts are general reasoning instructions, not drawing tasks (`--draw_samples 0`). This is
the configuration used in the paper.

---

## 4. SLURM

Four scripts, one per stage. Site settings (partition, account, GPU resources) live in
`env/cluster.sh`; no script hardcodes them.

```bash
cp env/cluster.local.sh.example env/cluster.local.sh   # edit this file; it is gitignored
source env/cluster.sh

sbatch $(sbatch_common_args "$GRES_CPU")     slurm/00_generate_data.sbatch
sbatch $(sbatch_common_args "$GRES_SFT")     slurm/01_sft.sbatch
sbatch $(sbatch_common_args "$GRES_DISTILL") slurm/02_distill.sbatch
sbatch $(sbatch_common_args "$GRES_BENCH")   slurm/03_benchmark.sbatch
```

| script | GPUs | measured walltime |
|---|---|---|
| `00_generate_data.sbatch` | none | ~10 min benchmark; hours for the mixture |
| `01_sft.sbatch` | 4 × ≥80 GB | ~18 h, 32B, 2 epochs |
| `02_distill.sbatch` | exactly 3 | ~14 h, 155 steps |
| `03_benchmark.sbatch` | 4 (tensor parallel) | 1–7 h |

Each script documents its variables in its header. `sbatch --test-only` validates a submission
without queueing it.

---

## 5. Checkpoints

Three distilled models, one per backbone, merged from their LoRA adapters. Each is the final
distillation checkpoint of its run. All other checkpoints in the paper can be reproduced with
`01_sft.sbatch` followed by `02_distill.sbatch`.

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

The models emit SVG `<path>` elements inside an `<answer>` block. `whiteboard.utils.parse_markup`
extracts them; `whiteboard.evaluation.rendering_fn` rasterizes them.

Notes:

- The Qwen3-VL checkpoint is merged in float16; the other two are bfloat16. It is released in the
  precision it was evaluated in. Re-merging in bfloat16 may shift the numbers slightly.
- Gemma 4 must be benchmarked with thinking enabled. Its distillation checkpoints were trained on
  thinking prompts.
- Checkpoint selection used render error, not eval loss. The best checkpoint of a distillation run
  is the one with the fewest unrenderable outputs.

`commercials_inference.py` selects dtype, thinking mode and prompt delimiters by substring-matching
the model name. Released checkpoints declare their family explicitly in `config.json`, and that
declaration takes precedence:

```json
{ "whiteboard_model_family": "qwen3-vl" }
```

The value must match one of the keys in `_MODEL_SPECS`. This is why the repository names keep the
hyphen: the key is `qwen3-vl`, and a name such as `whiteboard-qwen3vl-32b` would not match. For
your own checkpoints, keep the key in the path and set the field.

---

## 6. Reproducing the paper

```bash
python scripts/prepare_data.py --dataset sketchingsquad/whiteboard-bench \
    --model_class Qwen3-VL-Instruct --out data/benchmark --raw_only

whiteboard-benchmark --model_path sketchingsquad/whiteboard-qwen3-vl-32b \
    --model_class Qwen3-VL-Instruct --data_path configs/manifests/table1.yaml \
    --eval_samples 114 --use_vllm_offline true --vllm_tensor_parallel_size 4
```

To retrain rather than download, run `01_sft.sbatch` then `02_distill.sbatch`. Budget ~18 h and
~14 h for the 32B backbone.

### Reproducibility notes

Benchmark reruns are not bit-reproducible. vLLM's sampler varies across versions, tensor-parallel
degrees and GPU architectures, and the same checkpoint re-run on different hardware moves by one
or two points on the accuracy columns. Compare numbers within a single configuration.

Distillation requires the pinned `trl`. The released `trl==1.6.0` also ships
`experimental/distillation` and will run, but it is not the same code: `VLLMGeneration` lost its
`is_fsdp_enabled` argument, the Liger JSD path was reworked around `_ForwardRedirection`, and
`batchmean` gained a nan guard. The paper's settings (`--beta 0 --loss_top_k 16`) do not use the
Liger path, so 1.6.0 is a valid base for new work, but the pin is required to reproduce published
numbers.

### The `<answer>`-tag repair

Qwen-VL-3.5 27B closes `</think>` and then writes its drawing as bare `<path>` lines without an
`<answer>` wrapper. The strict parser returns nothing and the sample is scored as a miss, which
deflates the result even though the drawing is usually correct.

The repair is part of the parser and is enabled by default. It applies only when a prediction
contains `</think>`, nothing after it opens an `<answer>`, and at least one `<path>` tag follows.
On well-formed output it is a no-op. The number of repaired samples is reported next to each
task's score. Set `WBAI_REPAIR_ANSWER_TAGS=0` to disable it.

For the two judge columns, the paper reused the judge verdicts from 2026-10-13 rather than
re-judging the repaired predictions. Re-running those columns calls the judge again and may give
slightly different results.

### Reporting results

For the chamfer tasks, report the distance together with the renderable count, for example
`14.4 (6/8)`. The mean is taken over the samples that rendered.

For a single-number summary, report tasks won against a named comparator on a named task set, for
example "7 of 9 tasks (7/0/2)". Do not average across columns: chamfer distances, accuracies and
judge verdicts do not share a scale.

---

## 7. Adding a task

A task is a single class. It generates its own samples, produces its own reference drawing, and
declares the scorer it needs. The harness reads the scorer from the data, so no central registry
has to change.

```python
from whiteboard.data.dataset_utils import SketchBenchmark

class MyTask(SketchBenchmark):
    def getSaveName(self): return "my_task"           # output folder name

    def create_single_random_sample(self, seed): ...  # one item, deterministic in seed
    def create_gt(self, sample): ...                  # reference drawing, as SVG paths
    def create_user_task(self, sample): ...           # the prompt
    def create_grid_image(self, sample, verbose=False): ...   # input image, or None
    def create_fewshot_payload(self, image_dir, seed): ...    # (query, answer, image_path)
    def create_dataset_split(self, seed, splits, num_samples): ...

    def get_scoring_fn(self): return "gt_compare"     # optional, see below
    def get_scoring_meta(self, sample): ...           # optional, digit and placement tasks only
```

`whiteboard/data/tasks/trace_complex_bender.py` is a short complete example (~120 lines). Register
the class in `whiteboard/data/generate.py` and add a block to a data config.

| scorer | use when | reports |
|---|---|---|
| `gt_compare` | there is one correct drawing | chamfer distance |
| `gt_compare_with_bg` | the stimulus is part of the answer and must be redrawn | chamfer + match accuracy |
| `Classify_shape_and_position` | the answer is an arrangement of shapes | arrangement accuracy |
| `CLIPScore` | many drawings are correct, e.g. "draw a cat" | top-1 / top-5 retrieval |
| `VLM_as_judge` | correctness requires a reader, e.g. "label the axes" | judged accuracy (paid API) |

Use a free scorer where possible; judge columns call a paid API on every run.

Before submitting, verify the ground truth is reachable. `whiteboard-generate --write_examples`
renders a few samples per task, input and ground truth side by side, into `<output_dir>/examples`.
Then benchmark a strong model: a score near zero where a human reading the prompt would succeed
usually means the task is underspecified rather than hard.

Two further points:

- Check what the metric rewards. On a trail-following task a straight line scored well because the
  metric rewarded a convention of the ground truth rather than the intended behaviour.
- Retrieval scorers need a baseline. On sketch completion the context strokes alone retrieved the
  correct class 36.7% of the time, before any prediction.

Open a pull request with the task module, its config block and a rendered example. Describe what
the task measures and what the ground-truth convention is.

---

## Troubleshooting

| symptom | cause | fix |
|---|---|---|
| vLLM workers fail at `init_device` with CUDA Error 803 | vLLM images prepend a forward-compatibility `libcuda` built for pre-r580 drivers, which shadows a newer host driver | `export VLLM_ENABLE_CUDA_COMPATIBILITY=0`, or `=1` on drivers older than r580 |
| training hangs with no log output and no GPU activity | NCCL P2P transport hangs on PCIe-only multi-GPU topologies | `export NCCL_P2P_DISABLE=1` |
| `Trainer` init fails importing DeepSpeed | accelerate imports DeepSpeed whenever it is installed, and it requires a CUDA toolchain | uninstall `deepspeed` unless using ZeRO-3 |
| tasks with SVG `<text>` score zero | no font installed | install `fonts-dejavu-core` |
| conda cannot resolve `environment-eval.yml` | CUDA version conflict | use `containers/Dockerfile.eval` |

The SLURM scripts handle the first three automatically.

---

## Repository layout

```
whiteboard/           the package
    data/             generators, tokenization, model families
    data/tasks/       one module per task
    evaluation/       scoring, rendering, judges, result writer
    experiments/      sft.py, distill.py, benchmark.py
    cli/              console entry points
configs/
    data/             generation configs
    manifests/        training and evaluation manifests
    accelerate/       accelerate and deepspeed configs
assets/               digit glyph bank, complex-figure stroke data
scripts/              Hugging Face export, data preparation, LoRA merging
slurm/                cluster scripts
containers/           Dockerfile.eval, Dockerfile.train
```

---

## Citation

```bibtex
@article{whiteboardai,
  title   = {Measuring and Improving Drawing Abilities in Vision-Language Models
             through the Lens of Human Cognition},
  author  = {<authors>},
  journal = {<venue>},
  year    = {2026}
}
```

## Data sources and licensing

All samples are generated by the code in `whiteboard/data/tasks/`. Nothing is scraped or
human-annotated. Four task families derive from external sources.

**Sketch completion** (`sketch_completion`, `sketch_completion_with_points`; 228 of the 697
benchmark samples). Human sketch strokes from Eitz, Hays and Alexa, [*How Do Humans Sketch
Objects?*](https://cybertron.cg.tu-bs.de/eitz/projects/classifysketch/) (SIGGRAPH 2012), used as
the stimulus and the reference completion. Fetched from `sketchingsquad/TU_partial`, a
stroke-split derivative we published. The project page states CC BY 4.0; some third-party mirrors
tag the same data non-commercial. Verify the terms before redistributing.

**Object sketching** (`draw_common_objects`). Category list and CLIP gallery from
[QuickDraw](https://github.com/googlecreativelab/quickdraw-dataset), CC BY 4.0, fetched from
`sketchingsquad/QuickdrawHDexamples`.

**Digit tasks** (`digit_task_mixed`, `place_one_digit`, `place_next_digit`). The glyph bank in
`assets/digits/` is our own vector tracing, following the pen-trajectory conventions of the UCI
[Pen-Based Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/81/) dataset.
That dataset is not redistributed here.

**Complex figures** (`bender`, `osterrieth`). The stroke data in `assets/complex_figures/` is our
own vector drawing, following the published geometry of the Bender-Gestalt and Rey-Osterrieth
figures. No clinical materials, norms or scoring manuals are distributed. These tasks are a
drawing benchmark and not a clinical instrument; the scores have no diagnostic meaning.

**Checkpoints.** The released models are fine-tuned from third-party base models, each governed by
its own licence: Qwen3-VL-32B-Instruct and Qwen3.5-27B under their model cards, and Gemma-4-E4B-it
under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).

The code licence is to be confirmed. The generated data is our own and is released with the code.
