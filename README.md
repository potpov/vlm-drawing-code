# WhiteboardAI

### Measuring and Improving Drawing Abilities in Vision-Language Models through the Lens of Human Cognition

[Project page](https://potpov.github.io/vlm-drawing/) · [Code](https://github.com/potpov/vlm-drawing-code) · [Models and data](https://huggingface.co/sketchingsquad)

A VLM that can describe a drawing usually cannot produce one. It knows what a hexagon is and
still cannot place six vertices that close. This repository holds the two-stage recipe we use to
fix that — supervised fine-tuning on procedurally generated drawing tasks, then on-policy
distillation to recover the general reasoning that fine-tuning erodes — together with the
nine-task benchmark we measure it on.

Everything here reproduces the paper: three released checkpoints, the exact benchmark data, and
the generators that built the training set.

| | |
|---|---|
| [1. Install](#1-install) | two environments, and why |
| [2. The data](#2-the-data) | download it, or generate it |
| [3. Run something](#3-run-something) | benchmark, SFT, distillation |
| [4. On a cluster](#4-on-a-cluster) | the four SLURM scripts |
| [5. The checkpoints](#5-the-checkpoints) | what we released and how to load it |
| [6. Reproducing the paper](#6-reproducing-the-paper) | and what will not match |
| [7. Adding a task](#7-adding-a-task) | contributions welcome |

---

## 1. Install

Python 3.10–3.12. A GPU is needed for training and for running a model; generating data and
scoring predictions are CPU-only.

**You need two environments, and that is not tidiness — it is what the machines had.** vLLM
0.20.1 hard-pins `torch==2.11.0`, and SFT ran on torch 2.8.0. Put them together and pip reports
`ResolutionImpossible`.

| you want to | environment |
|---|---|
| generate data, run SFT | `whiteboardai` — python 3.10, torch 2.8 |
| run the benchmark | `whiteboardai-eval` — python 3.12, torch 2.11, vLLM |
| run distillation | the container (see below) |

### conda

```bash
git clone https://github.com/potpov/vlm-drawing-code.git
cd vlm-drawing-code

conda env create -f environment.yml       # data + SFT
conda activate whiteboardai && pip install -e .

conda env create -f environment-eval.yml  # the benchmark
conda activate whiteboardai-eval && pip install -e .
```

### pip

The requirements are split by subsystem, because most people need only one.

```bash
# data + SFT, torch 2.8
python -m pip install torch==2.8.0 torchvision==0.23.0 \
    --index-url https://download.pytorch.org/whl/cu128   # match your CUDA
pip install -r requirements/datagen.txt   # the factory and the scorers (CPU-only)
pip install -r requirements/train.txt     # + SFT
pip install -e .

# the benchmark, in a SEPARATE environment. eval.txt is standalone and pulls its own
# torch through vLLM — do not install it on top of the one above.
pip install -r requirements/eval.txt && pip install -e .
```

Two things pip will not do for you. **flash-attn** compiles against the torch already present, so
it cannot go in a `-r` pass: `pip install flash-attn==2.8.3 --no-build-isolation`. It is optional
— without it the code falls back to sdpa and says so, and Gemma 4 uses sdpa regardless, its
head_dim of 512 being past what FlashAttention 2 supports. And **the pinned trl for
distillation**, which has to be installed last and with `--no-deps` or pip's resolver puts a
released trl back in its place.

### containers

```bash
docker build -f containers/Dockerfile.eval  -t whiteboardai-eval  .   # benchmark
docker build -f containers/Dockerfile.train -t whiteboardai-train .   # distillation
```

**Distillation really does want the container.** It imports `trl.experimental.distillation`,
which is experimental and has changed since our runs. The paper's image installed trl from the
main branch and recorded no commit; we recovered it by comparing the distillation sources in that
image byte-for-byte against trl's history, and `Dockerfile.train` pins the commit it matched.

### system packages

Scoring rasterizes every prediction through cairo, so the native libraries are not optional — and
**a font must be installed**. Without one, any task that renders SVG `<text>` draws nothing and
scores zero for a reason that looks exactly like a model failure.

```bash
sudo apt-get install libcairo2 libpango-1.0-0 libpangocairo-1.0-0 \
                     libgdk-pixbuf-2.0-0 fonts-dejavu-core
```

Both conda environments pull these from conda-forge, so on conda you can skip this.

### API keys

```bash
cp .env.example .env
```

Only two of the nine benchmark columns need a key — a VLM judge grades them, ~150 calls per run.
Everything else, the whole factory and SFT and distillation and the other seven columns, runs
with no account anywhere. Weights & Biases is off by default; results go to disk.

### check it

```bash
python -c "import whiteboard; print('ok')"
python -c "import torch, vllm; print(torch.__version__, vllm.__version__)"  # eval env
# expect 2.11.0+cu130 (or another cu13 build) and 0.20.1
```

If torch prints 2.8.0 in the eval environment, something installed `datagen.txt` into it; rebuild
from `environment-eval.yml` alone.

Then run the pipeline on something tiny — one GPU, a few minutes, no API key:

```bash
whiteboard-benchmark \
    --model_path Qwen/Qwen3-VL-2B-Instruct --model_class Qwen3-VL-Instruct \
    --data_path configs/manifests/table1_no_judge.yaml \
    --eval_samples 8 --run_name smoke \
    --use_vllm_offline true --vllm_tensor_parallel_size 1
```

The numbers will be meaningless. What it proves is that generation, rendering and scoring all
work. It writes `runs/SketchBenchmark/smoke/metrics.json`.

### if it breaks

Four failures are common enough to name. The SLURM scripts handle the first three for you, so you
only meet them running by hand.

| symptom | cause | fix |
|---|---|---|
| vLLM workers die at `init_device`, **CUDA Error 803** | vLLM's images prepend a forward-compat `libcuda` built for pre-r580 drivers, which shadows a newer host driver | `export VLLM_ENABLE_CUDA_COMPATIBILITY=0` (and `=1` on a driver older than r580) |
| training hangs, no log output, no GPU activity | NCCL's P2P transport hangs on PCIe-only multi-GPU topologies | `export NCCL_P2P_DISABLE=1` |
| `Trainer` init fails importing DeepSpeed | accelerate imports it whenever it is installed, and it needs a CUDA toolchain | uninstall `deepspeed` unless you want ZeRO-3 |
| a conda resolve fights your CUDA | the paper's benchmark numbers came from the image, not the conda path | use `Dockerfile.eval` |

---

## 2. The data

### download it

```bash
# benchmark: 697 samples, a few MB, seconds
python scripts/prepare_data.py --dataset sketchingsquad/whiteboard-bench \
    --model_class Qwen3-VL-Instruct --out data/benchmark --raw_only

# training mixture: 82,791 samples
python scripts/prepare_data.py --dataset sketchingsquad/whiteboard-bench \
    --model_class Qwen3-VL-Instruct --out data/training_tasks --workers 32
```

That is the whole setup. Scripts read `WBAI_DATA_ROOT` (default `./data`), and every config path
goes through a `{data_root}` placeholder, so nothing needs editing. Either environment can do
this; it is CPU work.

### how it is laid out

A dataset tree has two layers:

```
data/<tree>/<model_class>/<task>/
    test.json               raw records — model-agnostic
    images/                 the input images
    tokenised_test/*.pt     token ids + pixel tensors — tied to ONE tokenizer
    test_indexes.json       what the training dataloader reads
```

**We publish the raw layer only.** It is the source of truth, and it is small; the tokenized
layer is derived, and it is enormous, because every sample stores its image as a pixel tensor:

| | raw | tokenized, per model family |
|---|---|---|
| training mixture | 1.7 GB | ~985 GB |
| benchmark | ~11 MB | ~5 GB |

`prepare_data.py` rebuilds the tokenized layer locally. Nothing is lost doing it that way:
tokenization is a pure function of six fields — `system_prompt`, `user_preamble`, `user_task`,
`image`, `gt`, `reasoning` — plus the model family and the `add_reasoning` switch. We verified it
rather than assuming it: round-tripping a tree through the published format reproduces the
generator's own `.pt` files bit-for-bit. The benchmark reads the raw layer directly, which is why
`--raw_only` is enough for it.

**One tokenized tree per model family.** A `.pt` file holds token ids from one specific processor.
Mixing families raises no error; the loss just trains on noise. The `{model_class}` placeholder
keeps them apart. Families live in `whiteboard/data/model_families.py`: `Qwen3-VL-Instruct`,
`Qwen2.5-VL-Instruct`, `Qwen3.8`, `Gemma4`.

A record is a flat 17-field struct, the same seventeen for every task, so adding a task needs no
schema change. Images are 504×504 for most tasks and 256×256 for the sketch tasks;
`draw_common_objects` is text-only, so `image` is nullable. `scoring_meta` is the one free-form
field — a per-task dict only the digit and placement families use, stored as a JSON string
because Arrow cannot express its varying shape as a struct.

### generate it yourself

Everything is procedurally generated — no scraping, no annotation. You need this path to train a
backbone we have not covered, to change a task's difficulty, or to add a task.

```bash
# the benchmark: 697 records, ~10 minutes
whiteboard-generate --model_class Qwen3-VL-Instruct \
    --data_config configs/data/benchmark.yaml

# the training mixture: 82,791 records (the three flags are NOT defaults)
whiteboard-generate --model_class Qwen3-VL-Instruct \
    --data_config configs/data/train_mixture.yaml \
    --augment_prompts --reasoning_text --augmented_bank v3
```

A data config names the output folder, then gives each task its per-split sample counts and its
task-specific knobs — how many vertices, which digit operations, which sketch categories.
`configs/data/benchmark.yaml` is commented task by task. The generator is deterministic given a
seed.

**The benchmark regenerates exactly.** Generating `benchmark.yaml` from a clean checkout
reproduces all 697 of the paper's records: identical ground truth, identical prompts,
pixel-identical images. You can rebuild it rather than download it and get the same numbers.

**The training mixture does not, quite.** It produces data *equivalent to* what the paper's models
trained on, not the identical bytes — the generators drifted after the 2026-08-19 build, mostly in
how digit-task derivations are worded. Use the factory to make new data; use the published dataset
to reproduce the training run.

Two tasks pull their raw material from public Hugging Face datasets at generation time:
`sketch_completion` and `sketch_completion_with_points` from `sketchingsquad/TU_partial`, and
`draw_common_objects` from `sketchingsquad/QuickdrawHDexamples`. Both are ungated, so no token is
needed — but on an offline node, pre-fetch them into `HF_HOME` first. Everything else generates
from code and `assets/`, with no network at all.

### what is in the benchmark

697 samples, nine columns:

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

`complete_easy_shapes` keeps an accuracy rather than a distance on purpose: the question is
whether the shape closed, and a distance cannot answer that.

The training mixture is 82,791 samples over three families — Visual Reproduction (25,000),
Attention and Tracing (47,818) and Numerical Reasoning (9,973).

---

## 3. Run something

### benchmark a model

Any model: ours, a raw open-weights backbone, or a commercial API. In the **eval** environment.

```bash
whiteboard-benchmark \
    --model_path sketchingsquad/whiteboard-qwen3-vl-32b \
    --model_class Qwen3-VL-Instruct \
    --data_path configs/manifests/table1.yaml \
    --eval_samples 114 \
    --use_vllm_offline true --vllm_tensor_parallel_size 4
```

Results land in `runs/<project>/<run_name>/`: `predictions/<mode>__<task>.jsonl` per sample and
`metrics.json` per task. Set `WANDB_MODE=online` to log there instead, with rendered images.

Two notes that change the numbers:

- **`--eval_samples` must be ≥ 114.** A per-task cap can only lower a count, never raise it, so a
  smaller value silently truncates five of the nine columns and the result is not comparable with
  the paper.
- **Two columns call a paid API.** Use `configs/manifests/table1_no_judge.yaml` for the seven free
  ones.

### stage 1 — SFT

In the **training** environment.

```bash
whiteboard-sft \
    --model_path Qwen/Qwen3-VL-32B-Instruct \
    --model_class Qwen3-VL-Instruct \
    --data_path configs/manifests/sft_mixture.yaml \
    --run_name my_sft --num_train_epochs 2 --learning_rate 1e-4
```

QLoRA: 4-bit NF4 base, LoRA r=16 α=16 on all linear layers. About 18 h on 4×H100-80GB for the 32B
backbone.

### stage 2 — on-policy distillation

In the **distillation container**.

```bash
# needs exactly 3 GPUs on one node
PEFT_PATH=runs/DomainAdaptationVLM/my_sft/checkpoint-320 \
    bash slurm/02_distill.sbatch
```

The student generates, the frozen teacher scores those generations, and the student is trained
toward the teacher's distribution. Teacher and student are the **same base model** — the only
difference is the adapter — so the run distills the base model's general reasoning back into the
fine-tuned adapter.

The prompts are **general reasoning instructions, not drawings** (`--draw_samples 0`). Drawing
ability is held by the frozen adapter; practice is not what preserves it. That is the paper's
configuration, and changing it changes the result.

---

## 4. On a cluster

Four SLURM scripts, one per stage. None hardcodes a site: they all source `env/cluster.sh`, which
is where your partition, account and GPU resources go.

```bash
cp env/cluster.local.sh.example env/cluster.local.sh   # edit this one; it is gitignored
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
| `03_benchmark.sbatch` | 4 (TP) | 1–7 h |

Each script's header documents its variables and what it costs. `sbatch --test-only` validates a
submission without queueing it.

---

## 5. The checkpoints

Three distilled models, one per backbone, merged from their LoRA adapters and ready to load. Each
is the final distillation checkpoint of its run; every other checkpoint in the paper is
reproducible with `01_sft.sbatch` followed by `02_distill.sbatch`.

| backbone | checkpoint | dtype | size |
|---|---|---|---|
| Qwen3-VL-32B-Instruct | `sketchingsquad/whiteboard-qwen3-vl-32b` | **float16** | 63 GB |
| Qwen3.5-27B | `sketchingsquad/whiteboard-qwen35-27b` | bfloat16 | 51 GB |
| Gemma-4-E4B-it | `sketchingsquad/whiteboard-gemma4-e4b` | bfloat16 | 15 GB |

```python
from transformers import AutoModelForImageTextToText, AutoProcessor

model = AutoModelForImageTextToText.from_pretrained(
    "sketchingsquad/whiteboard-qwen3-vl-32b", torch_dtype="auto", device_map="auto")
processor = AutoProcessor.from_pretrained("sketchingsquad/whiteboard-qwen3-vl-32b")
```

They emit SVG `<path>` elements inside an `<answer>` block. `whiteboard.utils.parse_markup`
extracts them and `whiteboard.evaluation.rendering_fn` rasterizes them.

Three things that will bite you:

- **The Qwen3-VL merge is fp16, not bf16.** The other two are bf16. That is a property of how the
  merge was written rather than a choice, and we release it as it was evaluated rather than
  re-merging and publishing numbers we did not measure. If you re-merge in bf16, say so.
- **Gemma-4 must be benchmarked with thinking enabled.** Its distillation checkpoints were trained
  on thinking prompts; benchmarking one as an instruct model measures the wrong thing.
- **Checkpoint selection used render error, not loss.** The best checkpoint of a distillation run
  is the one with the fewest unrenderable outputs — a more reliable signal than eval loss here.

`commercials_inference.py` picks dtype, thinking mode and prompt delimiters by substring-matching
the model name, a habit from the lab repo where run names encoded all of this. It is fragile, so
released checkpoints declare their family in `config.json` and that wins over the name:

```json
{ "whiteboard_model_family": "qwen3-vl" }
```

This is also why the repository names keep the hyphen — the needle is `qwen3-vl`, and
`whiteboard-qwen3vl-32b` would match nothing and fall through to the defaults. Keep the needle in
the path for any checkpoint of your own, and set the field as well.

---

## 6. Reproducing the paper

```bash
python scripts/prepare_data.py --dataset sketchingsquad/whiteboard-bench \
    --model_class Qwen3-VL-Instruct --out data/benchmark --raw_only

whiteboard-benchmark --model_path sketchingsquad/whiteboard-qwen3-vl-32b \
    --model_class Qwen3-VL-Instruct --data_path configs/manifests/table1.yaml \
    --eval_samples 114 --use_vllm_offline true --vllm_tensor_parallel_size 4
```

To rebuild a model rather than download it, run `01_sft.sbatch` then `02_distill.sbatch`. Budget
~18 h and ~14 h for the 32B backbone.

### what will not match exactly

**Benchmark reruns are not bit-reproducible.** vLLM's sampler varies across versions, tensor-
parallel degrees and GPU architectures. The same checkpoint re-run on different hardware moves by
a point or two on the accuracy columns. Compare numbers within one configuration; do not read a
small difference from the paper's table as an effect.

**Distillation needs the pinned trl.** The tagged `trl==1.6.0` also ships
`experimental/distillation` and will run, but it is not the same code: `VLLMGeneration` lost its
`is_fsdp_enabled` argument, the Liger JSD path was reworked around `_ForwardRedirection`, and
`batchmean` gained a nan guard. The paper's settings (`--beta 0 --loss_top_k 16`) never take the
Liger path, so 1.6.0 is a reasonable base for new work — but use the pin to reproduce published
numbers.

### the `<answer>`-tag repair

One model in the paper — Qwen-VL-3.5 27B — closes `</think>` and then writes its drawing as bare
`<path>` lines with no `<answer>` wrapper. The strict parser finds no answer, returns nothing, and
the sample scores as a miss over the full denominator. The drawing itself is usually correct, so
the bias is always deflation.

The repair is in the parser, on by default. It is deterministic and not model-specific: it fires
only when a prediction has a `</think>`, nothing after it opens an `<answer>`, and there is at
least one `<path>` tag after it. On well-formed output it is a strict no-op, so it cannot move the
number of a model that tags correctly. The count of repaired samples is reported next to each
task's score, and `WBAI_REPAIR_ANSWER_TAGS=0` turns it off.

One caveat we cannot paper over: for the two judge columns the paper reused the judge's verdicts
from 2026-10-13 rather than re-judging the repaired predictions, so re-running those two columns
calls the judge afresh and may differ slightly.

### reporting results

Two conventions, because the alternative misleads.

**For the chamfer tasks, report the distance with the renderable count beside it.** The mean is
taken over the samples that rendered, so `14.4 (6/8)` is the number and `14.4` alone is not. A
model that renders two of eight samples beautifully is not better than one that renders all eight
well.

**For a one-line summary, count tasks won — never average across columns.** The nine metrics are
not commensurable: chamfer distances, accuracies and judge verdicts do not share a scale, and a
mean over them is arithmetic without meaning. Report wins/ties/losses against a named comparator
on a named task set: *"beats the raw backbone on 7 of 9 tasks (7/0/2)"*.

---

## 7. Adding a task

**New tasks are the contribution we most want.** The benchmark covers nine; the interesting gaps
are the ones we did not think of.

A task is one class. It makes its own stimulus, makes its own reference answer, and names the
scorer it wants — the harness reads the scorer from the *data*, so nothing central has to learn
about your task.

```python
from whiteboard.data.dataset_utils import SketchBenchmark

class MyTask(SketchBenchmark):
    def getSaveName(self): return "my_task"          # the output folder name

    def create_single_random_sample(self, seed): ...  # one item, deterministic in seed
    def create_gt(self, sample): ...                  # the reference drawing, as SVG paths
    def create_user_task(self, sample): ...           # what the model is asked
    def create_grid_image(self, sample, verbose=False): ...   # the input image, or None
    def create_fewshot_payload(self, image_dir, seed): ...    # (query, answer, image_path)
    def create_dataset_split(self, seed, splits, num_samples): ...

    def get_scoring_fn(self): return "gt_compare"     # optional; see the table below
    def get_scoring_meta(self, sample): ...           # optional; digits and placement only
```

`whiteboard/data/tasks/trace_complex_bender.py` is the shortest real example — about 120 lines,
all seven methods, nothing clever. Register the class in `whiteboard/data/generate.py`, give it a
block in a data config, and it generates, scores and reports alongside everything else.

| scorer | use when | reports |
|---|---|---|
| `gt_compare` | there is one correct drawing | chamfer distance |
| `gt_compare_with_bg` | the stimulus is part of the answer and must be redrawn | chamfer + match accuracy |
| `Classify_shape_and_position` | the answer is an arrangement of shapes | arrangement accuracy |
| `CLIPScore` | many drawings are correct — "draw a cat" | top-1 / top-5 retrieval |
| `VLM_as_judge` | correctness needs a reader, e.g. "label the axes" | judged accuracy (paid API) |

Prefer a free scorer. A judge column costs money every time anyone benchmarks anything.

**Then draw your ground truth and look at it.** The most common defect in a new task is a
reference drawing no model could reasonably produce — ambiguous phrasing, an unstated convention,
a target that depends on information the prompt never gives. It looks like a hard task; it is a
broken one. `whiteboard-generate --write_examples` renders a few samples per task, input and
ground truth side by side, into `<output_dir>/examples`. Then benchmark a strong model: if it
scores near zero where a human reading the prompt would succeed, the task is underspecified.

Two more, both learned the hard way:

- **Watch what the metric rewards.** On a trail-following task a perfectly straight line scored
  well, because the metric rewarded a convention of the ground truth rather than the behaviour we
  meant to measure. Ask what the cheapest output that scores well looks like.
- **Beware context leakage in retrieval scoring.** On sketch completion the context strokes alone
  retrieved the right class 36.7% of the time, before the model drew anything. A retrieval score
  needs a baseline measured on the stimulus with no prediction at all.

Open a PR with the task module, its config block and a rendered example or two. Say what the task
is meant to measure and what the ground-truth convention is — that is the part a reader cannot
recover from the code.

---

## Repository layout

```
whiteboard/           the package
    data/             generators, tokenization, model families
    data/tasks/       one module per task
    evaluation/       scoring, rendering, judges, offline result writer
    experiments/      sft.py, distill.py, benchmark.py
    cli/              console entry points
configs/
    data/             what to generate
    manifests/        what to train or evaluate on
    accelerate/       accelerate + deepspeed
assets/               digit glyph bank, complex-figure stroke data
scripts/              HF export, data preparation, LoRA merging
slurm/                the four launchers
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

## Data sources and terms

Every sample here is generated by the code in `whiteboard/data/tasks/`. Nothing is scraped and
nothing is human-annotated. Four task families are nevertheless *derived from* external work.

**Sketch completion** — `sketch_completion`, `sketch_completion_with_points`, 228 of the 697
benchmark samples. Human strokes from Eitz, Hays and Alexa, [*How Do Humans Sketch
Objects?*](https://cybertron.cg.tu-bs.de/eitz/projects/classifysketch/) (SIGGRAPH 2012), used as
both the stimulus and the reference completion. Generation fetches them from
`sketchingsquad/TU_partial`, a stroke-split derivative we published, not the original archive.
Their project page states CC BY 4.0; some third-party mirrors tag the same data non-commercial,
and we have not resolved that discrepancy. **Check it before redistributing.**

**Object sketching** — `draw_common_objects`. Category list and CLIP gallery from
[QuickDraw](https://github.com/googlecreativelab/quickdraw-dataset), CC BY 4.0, fetched at
generation time from `sketchingsquad/QuickdrawHDexamples`.

**Digit tasks** — `digit_task_mixed`, `place_one_digit`, `place_next_digit`. The glyph bank in
`assets/digits/` is our own vector tracing, following the pen-trajectory conventions of the UCI
[Pen-Based Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/81/) set. None
of that set is redistributed here.

**Complex figures** — `bender` (8 samples), `osterrieth` (11). The stroke data in
`assets/complex_figures/` is our own vector drawing, following the published geometry of the
Bender-Gestalt and Rey-Osterrieth figures. We distribute no clinical materials, norms or scoring
manuals, and make no claim over the underlying figures. **These tasks are a drawing benchmark, not
a clinical instrument; the scores this repository produces have no diagnostic meaning.**

**The checkpoints** are fine-tuned from third-party base models, each under its own licence, which
continues to govern the derived weights: Qwen3-VL-32B-Instruct and Qwen3.5-27B under their model
cards, and Gemma-4-E4B-it under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms), whose
use restrictions carry over to anything derived from it.

The code licence is still to be decided. The generated data is our own creation and is released
with the code.
