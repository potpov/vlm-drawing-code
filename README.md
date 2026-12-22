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
| [3. Usage](#3-usage) | SFT, distillation, benchmark, SLURM |
| [4. Checkpoints](#4-checkpoints) | the released models |
| [5. Adding a task](#5-adding-a-task) | |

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

### Docker images

```bash
docker build -f containers/Dockerfile.eval  -t whiteboardai-eval  .
docker build -f containers/Dockerfile.train -t whiteboardai-train .
```

Both carry vLLM 0.20.1 on torch 2.11. `Dockerfile.train` pins the `trl` commit used for
distillation.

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

The student generates, the frozen teacher scores those generations, and the student is trained
toward the teacher's distribution. Teacher and student share the same base model and differ only
by the adapter, so the run restores the base model's general reasoning in the fine-tuned adapter.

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

## 4. Checkpoints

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

## 5. Adding a task

We encourage extensions to the benchmark: new tasks are the contribution we most want.

A task is a single class in `whiteboard/data/tasks/`;
`whiteboard/data/tasks/trace_complex_bender.py` is a short complete example. Register it in
`whiteboard/data/generate.py` and add a block to a data config, and it generates, scores and
reports alongside the existing tasks.

| scorer | use when | reports |
|---|---|---|
| `gt_compare` | there is one correct drawing | chamfer distance |
| `gt_compare_with_bg` | the stimulus is part of the answer and must be redrawn | chamfer + match accuracy |
| `Classify_shape_and_position` | the answer is an arrangement of shapes | arrangement accuracy |
| `CLIPScore` | many drawings are correct, e.g. "draw a cat" | top-1 / top-5 retrieval |
| `VLM_as_judge` | correctness requires a reader, e.g. "label the axes" | judged accuracy (paid API) |

`whiteboard-generate --write_examples` renders a few samples per task, input and ground truth side
by side, into `<output_dir>/examples`. Use it to check the reference drawing before submitting.

Open a pull request with the task module, its config block and a rendered example.

---

## Citation

```bibtex
@article{cipriano2026drawing,
  title   = {Measuring and Improving Drawing Abilities in Vision-Language Models
             through the Lens of Human Cognition},
  author  = {Cipriano, Marco and Gao, Hannah and Shenfeld, Idan and
             de Melo, Gerard and Torralba, Antonio and Vinker, Yael},
  year    = {2026}
}
```
