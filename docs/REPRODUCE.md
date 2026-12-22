# Reproducing the paper

## The short version

```bash
# 1. data (a few MB, seconds)
python scripts/prepare_data.py --dataset sketchingsquad/whiteboard-bench \
    --model_class Qwen3-VL-Instruct --out data/benchmark --raw_only

# 2. the numbers
whiteboard-benchmark --model_path sketchingsquad/whiteboard-qwen3-vl-32b \
    --model_class Qwen3-VL-Instruct --data_path configs/manifests/table1.yaml \
    --eval_samples 114 --use_vllm_offline true --vllm_tensor_parallel_size 4
```

To rebuild a model rather than download it, run `slurm/01_sft.sbatch` then
`slurm/02_distill.sbatch`. Budget ~18 h and ~14 h respectively for the 32B backbone.

## What will not match exactly, and why

**Benchmark reruns are not bit-reproducible.** vLLM's sampler varies across versions, tensor-
parallel degrees and GPU architectures. The same checkpoint re-run on different hardware moves by
a point or two on the accuracy columns. Compare numbers within one configuration; do not read a
small difference from the paper's table as an effect.

**The training mixture regenerates as equivalent data, not identical bytes.** The generators
drifted after the 2026-08-19 build. The published dataset carries the samples the models actually
trained on.

**Distillation needs a pinned trl.** It uses `trl.experimental.distillation`, which is
experimental and has changed. The paper's container installed trl from the main branch on
2026-05-30 and recorded no commit; we recovered it by comparing the three distillation source
files in that image byte-for-byte against trl's history, and they are identical to
`e8389e51870287a206b79c8df3dfc5a9c7d5289d` (2026-05-29). That commit is pinned in
`containers/Dockerfile.train`.

The tagged `trl==1.6.0` also ships `experimental/distillation` and will run, but it is not the
same code: `VLLMGeneration` lost its `is_fsdp_enabled` argument, the Liger JSD path was reworked
around `_ForwardRedirection`, and `batchmean` gained a nan guard. The paper's settings
(`--beta 0 --loss_top_k 16`) never take the Liger path, so 1.6.0 is a reasonable base for new
work — but use the pin to reproduce published numbers.

## The `<answer>`-tag repair

One model in the paper — Qwen-VL-3.5 27B — closes `</think>` and then writes its drawing as bare
`<path>` lines with no `<answer>` wrapper. The strict parser finds no answer, returns nothing, and
the sample scores as a miss over the full denominator. The drawing itself is usually correct, so
the bias is always deflation. Three columns of that row are reported repaired; strict values were
0.0 / 16.7 / 16.0 for Draw Objects, Text-Instructed Shapes and Functions.

The repair is now in the parser, on by default. It is deterministic and not model-specific: it
fires only when the prediction has a `</think>`, nothing after it opens an `<answer>`, and there
is at least one `<path>` tag after it. On well-formed output it is a strict no-op, so it cannot
move the number of a model that tags correctly. The count of repaired samples is reported next to
each task's score, and `WBAI_REPAIR_ANSWER_TAGS=0` turns it off.

One caveat we cannot paper over: for the two judge columns the paper reused the VLM judge's
verdicts from 2026-10-13 rather than re-judging the repaired predictions. Re-running those two
columns calls the judge afresh, so they may differ slightly.

## Reporting

Use chamfer **distance** with the renderable count for the chamfer tasks, and **count tasks won**
against a named comparator for a one-line summary. Never average across the nine columns — they
do not share a scale. The reasoning is in the README.
