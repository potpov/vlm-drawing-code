# The released checkpoints

Three distilled models, one per backbone, merged from their LoRA adapters and ready to load.

| backbone | checkpoint | dtype | size |
|---|---|---|---|
| Qwen3-VL-32B-Instruct | `sketchingsquad/whiteboard-qwen3-vl-32b` | **float16** | 63 GB |
| Qwen3.5-27B | `sketchingsquad/whiteboard-qwen35-27b` | bfloat16 | 51 GB |
| Gemma-4-E4B-it | `sketchingsquad/whiteboard-gemma4-e4b` | bfloat16 | 15 GB |

Each is the final distillation checkpoint of its run. Every other checkpoint in the paper is
reproducible with `slurm/01_sft.sbatch` followed by `slurm/02_distill.sbatch`.

## Things that will bite you

**The Qwen3-VL merge is fp16, not bf16.** The other two are bf16. This is a property of how that
merge was written, not a deliberate choice, and we release it as it was evaluated rather than
re-merging and publishing numbers we did not measure. If you re-merge in bf16, say so: small
differences from the paper's row are expected.

**Gemma-4 must be benchmarked with thinking enabled.** Its distillation checkpoints were trained
on thinking prompts. Benchmarking one as an instruct model measures the wrong thing. Gemma-4 also
cannot use FlashAttention 2 — its head_dim of 512 is unsupported — so it runs with sdpa.

**Checkpoint selection used render error, not loss.** The best checkpoint of a distillation run is
the one with the fewest unrenderable outputs, which is a more reliable signal than eval loss on
this task.

## How a backbone is identified

`whiteboard/evaluation/commercials_inference.py` picks dtype, thinking mode and prompt delimiters
by substring-matching the model name — a habit from the lab repo, where run names encoded all of
this. It is fragile: a checkpoint whose directory name lacks the expected substring falls through
to a wrong default silently.

Released checkpoints declare their family explicitly, and that declaration wins over the name:

```json
{ "whiteboard_model_family": "qwen3-vl", ... }
```

The value must be one of the needles in `_MODEL_SPECS`. If it names something unknown the loader
warns and falls back to matching the name, so a typo is loud rather than silent.

This also explains the repository names. `whiteboard-qwen3-vl-32b` keeps the hyphen because the
needle is `qwen3-vl`; a name like `whiteboard-qwen3vl-32b` matches nothing and would have fallen
through to the defaults. Keep the needle in the path for any checkpoint of your own, and set the
field as well.

## Loading one directly

```python
from transformers import AutoModelForImageTextToText, AutoProcessor

model = AutoModelForImageTextToText.from_pretrained("sketchingsquad/whiteboard-qwen3-vl-32b",
                                                    torch_dtype="auto", device_map="auto")
processor = AutoProcessor.from_pretrained("sketchingsquad/whiteboard-qwen3-vl-32b")
```

The models emit SVG `<path>` elements inside an `<answer>` block. `whiteboard.utils.parse_markup`
extracts them, and `whiteboard.evaluation.rendering_fn` rasterizes them.
