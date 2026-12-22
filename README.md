# WhiteboardAI

Code, data factory and weights for **Measuring and Improving Drawing Abilities in
Vision-Language Models through the Lens of Human Cognition**.

[**Project page**](https://potpov.github.io/vlm-drawing/)

A VLM that can describe a drawing usually cannot produce one. It knows what a hexagon is and
still cannot place six vertices that close. This repository contains the two-stage recipe we use
to fix that — supervised fine-tuning on procedurally generated drawing tasks, then on-policy
distillation to recover the general reasoning that fine-tuning erodes — together with the
nine-task benchmark we measure it on.

Everything here reproduces the paper: three released checkpoints, the exact benchmark data, and
the generators that built the training set.

---

## Contents

| | |
|---|---|
| [1. Install](#1-install) | environment, dependencies, containers |
| [2. Get the data](#2-get-the-data) | the published dataset, or build your own |
| [3. Run something](#3-run-something) | benchmark, SFT, distillation |
| [4. On a cluster](#4-on-a-cluster) | the four SLURM scripts |
| [5. Extend the benchmark](#5-extend-the-benchmark) | adding a task — contributions welcome |
| [Models](#models) · [Reporting results](#reporting-results) · [Citation](#citation) | |

---

## 1. Install

Python 3.10–3.12. A GPU is needed for training and for running a model; generating data and
scoring predictions are CPU-only.

### Option A — conda (host environment)

```bash
git clone https://github.com/<org>/whiteboardai.git
cd whiteboardai
conda env create -f environment.yml
conda activate whiteboardai
pip install -e .
```

`environment.yml` pins the versions the paper's runs used. It covers data generation and SFT.

**The benchmark needs a second environment**, and that is not a packaging quirk — it is how the
project ran. vLLM 0.20.1 hard-pins `torch==2.11.0`; SFT ran on `torch 2.8.0`. One env cannot hold
both (pip reports `ResolutionImpossible`). So:

```bash
conda env create -f environment-eval.yml      # python 3.12, vLLM, torch 2.11
conda activate whiteboardai-eval
pip install -e .
```

[`docs/INSTALL.md`](docs/INSTALL.md) has the full picture, including which environment each of the
three stages actually ran in.

### Option B — pip, picking only what you need

The dependencies are split by subsystem, because most people need only one of them.

```bash
# data generation and SFT — one environment, torch 2.8
python -m pip install torch==2.8.0 torchvision==0.23.0 \
    --index-url https://download.pytorch.org/whl/cu128   # match your CUDA
pip install -r requirements/datagen.txt   # generate data, score predictions  (CPU-only)
pip install -r requirements/train.txt     # + SFT
pip install -e .

# the benchmark — a SEPARATE environment. eval.txt is standalone and pulls its own torch
# (2.11, via vLLM); do not install it on top of the one above.
pip install -r requirements/eval.txt
pip install -e .
```

Two things are deliberately **not** in those files, with the reasons in
[`requirements/train.txt`](requirements/train.txt): `flash-attn` (optional, needs a CUDA
toolchain — `pip install flash-attn==2.8.3 --no-build-isolation`, or pass
`--attn_implementation sdpa` and skip it), and the pinned `trl` that on-policy distillation
needs, which conflicts with the `trl` that SFT uses.

### Option C — containers (recommended for distillation)

```bash
docker build -f containers/Dockerfile.train -t whiteboardai-train .   # distillation
docker build -f containers/Dockerfile.eval  -t whiteboardai-eval  .   # benchmark
```

**Distillation really does want the container.** It depends on `trl.experimental.distillation`,
which is experimental and has changed since our runs. The paper's image installed trl from the
main branch without recording a commit; we recovered it by comparing the distillation sources in
that image byte-for-byte against trl's history, and
[`containers/Dockerfile.train`](containers/Dockerfile.train) pins the commit it matched.

### System packages

Scoring rasterizes SVG, so cairo must be present:

```bash
sudo apt-get install libcairo2 libpango-1.0-0 libpangocairo-1.0-0 libgdk-pixbuf2.0-0
```

### Optional: API keys

```bash
cp .env.example .env
```

Only two of the nine benchmark columns need a key (a VLM judge grades them, ~150 calls per run).
Everything else — the whole data factory, SFT, distillation, and the other seven columns — runs
with no account anywhere. Weights & Biases is off by default; results are written to disk.

### Check it

```bash
python -c "import whiteboard; print('ok')"
whiteboard-benchmark --help
```

For an end-to-end check that does not cost a cluster allocation, benchmark a small model on a
few samples — one GPU, a few minutes, no API key:

```bash
whiteboard-benchmark \
    --model_path Qwen/Qwen3-VL-2B-Instruct --model_class Qwen3-VL-Instruct \
    --data_path configs/manifests/table1_no_judge.yaml \
    --eval_samples 8 --run_name smoke \
    --use_vllm_offline true --vllm_tensor_parallel_size 1
```

The numbers will be meaningless; what it proves is that generation, rendering and scoring all
work. It writes `runs/SketchBenchmark/smoke/metrics.json`.

### If it breaks

Three failures are common enough to name, and all three are handled for you by the SLURM scripts
in [`slurm/`](slurm/) — you only meet them running by hand.

| symptom | cause | fix |
|---|---|---|
| vLLM workers die at `init_device`, **CUDA Error 803** | vLLM's images prepend a forward-compat `libcuda` built for pre-r580 drivers, which shadows a newer host driver | `export VLLM_ENABLE_CUDA_COMPATIBILITY=0` (and `=1` on a driver older than r580) |
| training hangs with no log output, no GPU activity | NCCL's P2P transport hangs on PCIe-only multi-GPU topologies (RTX PRO 6000) | `export NCCL_P2P_DISABLE=1` |
| `Trainer` init fails importing DeepSpeed | accelerate imports it whenever it is installed, and it needs a CUDA toolchain | uninstall `deepspeed` unless you are using ZeRO-3 |

[`docs/INSTALL.md`](docs/INSTALL.md) has the rest.

---

## 2. Get the data

### The fast path: use the published dataset

Either environment can do this; it is CPU work. The dataset is public, so no login is needed —
`huggingface-cli login` only if you are pulling it before it is released.

```bash
# benchmark: 697 samples, a few MB, seconds
python scripts/prepare_data.py --dataset sketchingsquad/whiteboard-bench \
    --model_class Qwen3-VL-Instruct --out data/benchmark --raw_only

# training mixture: 82,791 samples
python scripts/prepare_data.py --dataset sketchingsquad/whiteboard-bench \
    --model_class Qwen3-VL-Instruct --out data/training_tasks --workers 32
```

That is the whole setup. Scripts read `WBAI_DATA_ROOT` (default `./data`), and every config path
goes through a `{data_root}` placeholder, so nothing needs editing.

<details>
<summary><b>How the data is laid out, and why `--raw_only` exists</b></summary>

A dataset tree has two layers:

```
data/benchmark/Qwen3-VL-Instruct/<task>/
    test.json               raw records — model-agnostic
    images/                 the input images
    tokenised_test/*.pt     token ids + pixel tensors — tied to ONE tokenizer
    test_indexes.json       what the training dataloader reads
```

The raw layer is the ground truth and it is small. The tokenized layer is derived, and it is
enormous — for the training mixture, roughly **1.7 GB of raw data becomes several hundred GB of
tensors per model family**, because every sample stores its image as a pixel tensor.

So we publish the raw layer only, and `prepare_data.py` rebuilds the rest. That is lossless:
tokenization reads just six fields of each record, and we verified it by round-tripping a tree
through the published format and comparing every resulting `.pt` file against the generator's own
output — bit-identical.

The benchmark reads the raw layer directly, which is why `--raw_only` is enough for it.

**One tree per model family.** A `.pt` file holds token ids from one specific processor. Mixing
families raises no error; it just trains on nonsense. The `{model_class}` placeholder keeps them
apart. Families live in [`whiteboard/data/model_families.py`](whiteboard/data/model_families.py):
`Qwen3-VL-Instruct`, `Qwen2.5-VL-Instruct`, `Qwen3.8`, `Gemma4`.
</details>

### The other path: generate it yourself

Everything in the dataset is procedurally generated — no scraping, no annotation. You need this
path to train a backbone we have not covered, to change a task's difficulty, or to add a task.

Either environment works; generation is CPU-only.

```bash
# the full benchmark: 697 records, ~10 minutes
whiteboard-generate --model_class Qwen3-VL-Instruct \
    --data_config configs/data/benchmark.yaml

# the training mixture: 82,791 records (the three flags are NOT defaults)
whiteboard-generate --model_class Qwen3-VL-Instruct \
    --data_config configs/data/train_mixture.yaml \
    --augment_prompts --reasoning_text --augmented_bank v3
```

**What a config controls** — see [`configs/data/benchmark.yaml`](configs/data/benchmark.yaml),
which is commented task by task. A data config names the output folder, then gives each task its
per-split sample counts and its task-specific knobs (how many vertices, which digit operations,
which sketch categories). The generator is deterministic given a seed.

**The benchmark regenerates exactly.** We checked: generating `benchmark.yaml` from a clean
checkout reproduces all 697 of the paper's benchmark records — identical ground truth, identical
prompts, pixel-identical images. So you can rebuild the benchmark rather than download it, and
get the same numbers.

**The training mixture does not, quite.** Running `train_mixture.yaml` today produces data
*equivalent to* what the paper's models trained on, not the identical bytes: the generators
drifted after the 2026-08-19 build, mostly in how digit-task derivations are worded. The
published dataset carries the actual samples. Use the factory to make new data; use the dataset
to reproduce the training run.

More detail in [`docs/DATA.md`](docs/DATA.md).

---

## 3. Run something

### Benchmark a model

Any model: ours, a raw open-weights backbone, or a commercial API.

Run this in the **eval** environment (`whiteboardai-eval`) — it serves the model with vLLM.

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
- **Two columns call a paid API.** `text_instructed_shapes` and `functions` are graded by a VLM
  judge. Use `configs/manifests/table1_no_judge.yaml` for the seven free columns.

### Stage 1 — SFT

Run this in the **training** environment (`whiteboardai`).

```bash
whiteboard-sft \
    --model_path Qwen/Qwen3-VL-32B-Instruct \
    --model_class Qwen3-VL-Instruct \
    --data_path configs/manifests/sft_mixture.yaml \
    --run_name my_sft --num_train_epochs 2 --learning_rate 1e-4
```

QLoRA: 4-bit NF4 base, LoRA r=16 α=16 on all linear layers. About 18 h on 4×H100-80GB for the
32B backbone.

### Stage 2 — on-policy distillation

Needs the **distillation container**, not either conda environment: it imports
`trl.experimental.distillation`, whose trl conflicts with the one SFT uses.

```bash
# needs exactly 3 GPUs on one node; see slurm/02_distill.sbatch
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

Four SLURM scripts, one per stage. None of them hardcodes a site: they all source
[`env/cluster.sh`](env/cluster.sh), which is where your partition, account and GPU resources go.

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

## 5. Extend the benchmark

**Contributions are welcome, and new tasks especially.** The benchmark covers nine tasks across
three families; the interesting gaps are the ones we did not think of.

A task is one class. It generates its own samples, renders its own ground truth, and names the
scorer it wants — the harness picks the scorer from the *data*, so nothing central needs to know
your task exists.

```python
class MyTask(SketchBenchmark):
    def getSaveName(self):          return "my_task"
    def create_single_random_sample(self, seed): ...   # the stimulus
    def create_gt(self, sample):    ...                # the reference drawing, as SVG paths
    def create_prompt(self, sample): ...               # what the model is asked
```

Register it in [`whiteboard/data/generate.py`](whiteboard/data/generate.py), add a block to a data
config, and it generates, scores and reports alongside the rest.

[`docs/CONTRIBUTING_TASKS.md`](docs/CONTRIBUTING_TASKS.md) walks through a real task end to end,
including how to choose a scorer and how to check that your ground truth is actually reachable —
the most common defect in a new task is a reference drawing no model could produce, which looks
like a hard task and is really a broken one.

---

## Models

Three distilled checkpoints, one per backbone, merged and ready to load.

| backbone | checkpoint | size |
|---|---|---|
| Qwen3-VL-32B-Instruct | `sketchingsquad/whiteboard-qwen3-vl-32b` | 63 GB (fp16) |
| Qwen3.5-27B | `sketchingsquad/whiteboard-qwen35-27b` | 51 GB (bf16) |
| Gemma-4-E4B-it | `sketchingsquad/whiteboard-gemma4-e4b` | 15 GB (bf16) |

Every other checkpoint in the paper is reproducible from the pipeline here. Model cards carry the
per-model details, including which ones were trained on thinking prompts and must be benchmarked
that way.

---

## Reporting results

Two conventions, because the alternative misleads:

**For the chamfer tasks, report the distance, with the renderable count beside it.** The mean is
taken over the samples that rendered, so `14.4 (6/8)` is the number and `14.4` alone is not. A
model that renders two of eight samples beautifully is not better than one that renders all eight
well.

**For a one-line summary, count tasks won — never average across columns.** The nine metrics are
not commensurable: chamfer distances, accuracies and judge verdicts do not share a scale, and a
mean over them is arithmetic without meaning. Report wins/ties/losses against a named comparator
on a named task set: *"beats the raw backbone on 7 of 9 tasks (7/0/2)"*.

Also: benchmark reruns are not bit-reproducible — vLLM's sampler varies across versions and
hardware. Compare numbers within a configuration, and expect small differences from the paper's
table rather than reading them as an effect.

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
containers/           Dockerfile.train, Dockerfile.eval
docs/                 INSTALL, DATA, MODELS, REPRODUCE, CONTRIBUTING_TASKS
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
nothing is human-annotated. Four task families are nevertheless *derived from* external work, and
this is what came from where.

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
manuals, and make no claim over the underlying figures. **These tasks are a drawing benchmark,
not a clinical instrument; the scores this repository produces have no diagnostic meaning.**

**The checkpoints** are fine-tuned from third-party base models, each under its own licence, which
continues to govern the derived weights: Qwen3-VL-32B-Instruct and Qwen3.5-27B under their model
cards, and Gemma-4-E4B-it under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms), whose
use restrictions carry over to anything derived from it.

The code licence is still to be decided. The generated data is our own creation and is released
with the code.
