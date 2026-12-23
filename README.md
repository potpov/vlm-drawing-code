<div align="left">

## Measuring and Improving Drawing Abilities in Vision-Language Models through the Lens of Human Cognition

<p align="left">
  Marco&nbsp;Cipriano<sup>1</sup>,
  Hannah&nbsp;Gao<sup>2</sup>,
  Idan&nbsp;Shenfeld<sup>2</sup>,
  Gerard&nbsp;de&nbsp;Melo<sup>1</sup>,
  Antonio&nbsp;Torralba<sup>2</sup>,
  Yael&nbsp;Vinker<sup>2,3</sup>
</p>
<p align="left">
  <sup>1</sup>Hasso Plattner Institute, <sup>2</sup>MIT CSAIL, <sup>3</sup>Weizmann Institute of Science
</p>

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.10+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.8-ee4c2c.svg" alt="PyTorch">
  <img src="https://img.shields.io/badge/vLLM-0.20.1-76b900.svg" alt="vLLM">
  <img src="https://img.shields.io/badge/Models%20%26%20Data-🤗-yellow.svg" alt="Hugging Face">
</p>

<p align="left">
  <a href="https://arxiv.org/abs/2612.37223">📄 Paper</a> •
  <a href="https://potpov.github.io/vlm-drawing/">🌐 Project Page</a> •
  <a href="https://huggingface.co/sketchingsquad">🤗 Models &amp; Data</a>
</p>

<p align="left">
  <a href="https://github.com/potpov/vlm-drawing-code#-1-installation">Installation</a> •
  <a href="https://github.com/potpov/vlm-drawing-code#-2-data">Data</a> •
  <a href="https://github.com/potpov/vlm-drawing-code#-3-usage">Usage</a> •
  <a href="https://github.com/potpov/vlm-drawing-code#-4-checkpoints">Checkpoints</a> •
  <a href="https://github.com/potpov/vlm-drawing-code#-5-adding-a-task">Contribute</a>
</p>

---

Our work studies drawing as a general-purpose capability of vision-language models, through a new
task space grounded in human cognition and a benchmark of 8 initial drawing tasks across it. We
fine-tune on simple synthetic drawing tasks, teaching models to place strokes more precisely, with
improvements also transferring to unseen tasks without any human drawing demonstrations.

This repository contains the two-stage training recipe used in our work (supervised fine-tuning
and on-policy distillation) and the generators for the training and benchmark data.

<p align="left">
<img src="figures/teaser.png" alt="Eight drawing tasks, the original VLM above and ours below" width="100%">
</p>

</div>

---

## 🔧 1. Installation

We used a Python environment for data generation and SFT, and vLLM inside a Docker container for
the benchmark and for distillation.

| stage | environment |
|---|---|
| data generation, SFT | conda env `vlm-drawing` |
| benchmark | `potpov/sketch-vllm:v4` |
| on-policy distillation | `potpov/sketch-vllm:v5-trl-deepspeed` |

### Local Python environment — data generation and SFT

```bash
git clone https://github.com/potpov/vlm-drawing-code.git
cd vlm-drawing-code

conda env create -f environment.yml
conda activate vlm-drawing && pip install -e .
```

We recommend also installing flash attention:

```bash
pip install flash-attn==2.8.3 --no-build-isolation
```

### Docker images

```bash
docker pull potpov/sketch-vllm:v4                 # benchmark
docker pull potpov/sketch-vllm:v5-trl-deepspeed   # distillation
```

### API keys (optional)

Two of eight benchmark columns are graded by a VLM judge and require API keys. API keys are also
required to evaluate commercial models.

```bash
cp .env.example .env
```

### Verify

```bash
python -c "import vlm_drawing; print('ok')"
python -c "import torch, vllm; print(torch.__version__, vllm.__version__)"   # benchmark env
# expected: 2.11.0+cu130 (or another cu13 build) and 0.20.1
```

You can run the pipeline on a small model to confirm generation, rendering and scoring work:

```bash
drawing-benchmark \
    --model_path Qwen/Qwen3-VL-2B-Instruct --model_class Qwen3-VL-Instruct \
    --data_path configs/manifests/table1_no_judge.yaml \
    --eval_samples 8 --run_name smoke \
    --use_vllm_offline true --vllm_tensor_parallel_size 1
```

Results are written to `runs/SketchBenchmark/smoke/metrics.json`.

---

## 📦 2. Data

### Download

```bash
# benchmark: 697 samples, ~5 MB
BENCH=tu_sketch_completion,sketch_completion_with_points,complete_polygons_randomCenter,draw_common_objects,shape_arrangements,text_instructed_shapes,plot_functions,trace_complex_osterrieth,trace_complex_bender

python scripts/prepare_data.py --dataset sketchingsquad/vlm-drawing-data \
    --model_class Qwen3-VL-Instruct --out data/benchmark --raw_only --tasks "$BENCH"

# training mixture: 82,791 samples, 419 MB
python scripts/prepare_data.py --dataset sketchingsquad/vlm-drawing-data \
    --model_class Qwen3-VL-Instruct --out data/training_tasks --workers 32
```

`--tasks` selects what to download between the benchmark and the training mixture (default is
both). `--raw_only` skips tokenization (needed by the SFT stage).

After download, you can tokenize the data using:

```bash
python scripts/prepare_data.py --dataset sketchingsquad/vlm-drawing-data \
    --model_class Gemma4 --out data/training_tasks --workers 32
```

The data is downloaded to `WBAI_DATA_ROOT` (default `./data`). `--model_class` switches the
tokenizer.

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

### Create data from scratch

We host the dataset directly on Hugging Face. We also include the scripts to generate it
yourself.

```bash
# benchmark: 697 records, ~10 minutes
drawing-generate --model_class Qwen3-VL-Instruct \
    --data_config configs/data/benchmark.yaml

# training mixture: 82,791 records (these three flags are not defaults)
drawing-generate --model_class Qwen3-VL-Instruct \
    --data_config configs/data/train_mixture.yaml \
    --augment_prompts --reasoning_text --augmented_bank v3
```

Each dataset is generated according to a configuration file. See `configs/data/benchmark.yaml`
for an example.

---

## 🚀 3. Usage

### SFT

Run in the Python environment.

```bash
drawing-sft \
    --model_path Qwen/Qwen3-VL-32B-Instruct \
    --model_class Qwen3-VL-Instruct \
    --data_path configs/manifests/sft_mixture.yaml \
    --run_name my_sft --num_train_epochs 2 --learning_rate 1e-4
```

QLoRA: 4-bit NF4 base, LoRA r=16, α=16 on all linear layers. Approximately 18 h on 4×H100-80GB for
the 32B backbone.

### Distillation

Run in the distillation container. Requires exactly 3 GPUs of 80 GB or more on one node.

```bash
PEFT_PATH=runs/DomainAdaptationVLM/my_sft/checkpoint-320 \
    bash slurm/02_distill.sbatch
```

The prompts are general reasoning instructions, not drawing tasks.

### Benchmark

Run in the benchmark container. Tested with the released checkpoints, open-weights backbones and
commercial APIs.

```bash
drawing-benchmark \
    --model_path sketchingsquad/drawing-qwen3-vl-32b \
    --model_class Qwen3-VL-Instruct \
    --data_path configs/manifests/table1.yaml \
    --eval_samples 114 \
    --use_vllm_offline true --vllm_tensor_parallel_size 4
```

Results are written to `runs/<project>/<run_name>/`. Set `WANDB_MODE=online` to log to Weights &
Biases with rendered images.

`text_instructed_shapes` and `functions` call a paid API.

Our checkpoints were distilled on thinking prompts, so benchmark them with `BENCH_IS_THINKING=1`.

### SLURM

Each stage can be run as a SLURM job with the scripts in `slurm/`. Set your partition, account and
GPU resources in `env/cluster.local.sh` before submitting.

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

---

## 🤗 4. Checkpoints

We provide our three final distilled models, merged from their LoRA adapters.

| backbone | checkpoint | dtype | size |
|---|---|---|---|
| Qwen3-VL-32B-Instruct | `sketchingsquad/drawing-qwen3-vl-32b` | float16 | 63 GB |
| Qwen3.5-27B | `sketchingsquad/drawing-qwen35-27b` | bfloat16 | 51 GB |
| Gemma-4-E4B-it | `sketchingsquad/drawing-gemma4-e4b` | bfloat16 | 15 GB |

```python
from transformers import AutoModelForImageTextToText, AutoProcessor

model = AutoModelForImageTextToText.from_pretrained(
    "sketchingsquad/drawing-qwen3-vl-32b", torch_dtype="auto", device_map="auto")
processor = AutoProcessor.from_pretrained("sketchingsquad/drawing-qwen3-vl-32b")
```

The models output polyline drawing commands as SVG `<path>` elements inside an `<answer>` block.
`vlm_drawing.utils.parse_markup` is responsible for extraction,
`vlm_drawing.evaluation.rendering_fn` for rasterization.

To benchmark your own checkpoints, set `drawing_model_family` in their `config.json` to one of
the keys in `_MODEL_SPECS`, for example `"qwen3-vl"`. Without it the loader infers the family from
the model name and may silently pick the wrong dtype or thinking mode.

---

## ✨ 5. Adding a task

We encourage extensions to the benchmark.

A task is a single class in `vlm_drawing/data/tasks/`;
`vlm_drawing/data/tasks/trace_complex_bender.py` is a short complete example. Register it in
`vlm_drawing/data/generate.py` and add a block to a data config, and it generates, scores and
reports alongside the existing tasks.

---

## 📜 Citation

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
