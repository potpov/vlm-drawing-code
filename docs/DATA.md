# The data

Everything in this benchmark is procedurally generated. There is no scraping and no human
annotation: a task is a Python class that draws its own stimulus, draws its own reference answer,
and says how it wants to be scored.

## The two layers

```
data/<tree>/<model_class>/<task>/
    train.json  validation.json  test.json     raw records      model-agnostic
    images/                                    input images
    tokenised_<split>/<id>.pt                  token + pixel tensors   ONE tokenizer
    <split>_indexes.json                       what the dataloader reads
    stats.txt                                  sequence-length distribution
```

**Raw is the source of truth.** A record is a flat 17-field struct, the same seventeen fields for
every task, so adding a task needs no schema change. Tokenization is a pure function of six of
those fields — `system_prompt`, `user_preamble`, `user_task`, `image`, `gt`, `reasoning` — plus the
model family and the `add_reasoning` switch. That is why we publish only the raw layer: nothing is
lost, and it is three orders of magnitude smaller.

| | raw | tokenized, per family |
|---|---|---|
| training mixture | 1.7 GB | ~985 GB |
| benchmark | ~11 MB | ~5 GB |

Images are 504×504 RGB for most tasks and 256×256 for the sketch tasks. `draw_common_objects` has
no image at all — it is text-only — so the `image` field is nullable.

**One tokenized tree per model family.** A `.pt` file holds token ids produced by one specific
processor. Two families' ids denote different tokens, and mixing them raises no error; the loss
simply trains on noise. The `{model_class}` placeholder in every config keeps them apart.

`scoring_meta` is the only free-form field — a per-task dict that only the digit and placement
families use. In the published dataset it is a JSON string, because its inner shape differs by
task and Arrow cannot express that as one struct. `prepare_data.py` decodes it back.

## Publishing and preparing

`scripts/export_hf_dataset.py` turns a local tree into a Hugging Face dataset, one config per
task, with the image bytes inlined. `scripts/prepare_data.py` is the inverse and also rebuilds the
tokenized layer.

The round trip is verified, not assumed: exporting a tree and preparing it again reproduces the
generator's own `.pt` files bit-for-bit, and every raw field unchanged.

```bash
python scripts/export_hf_dataset.py --tree data/benchmark \
    --model_class Qwen3-VL-Instruct --push_to_hub sketchingsquad/whiteboard-bench
```

## The training mixture

82,791 samples over three families:

| family | tasks | samples |
|---|---|---|
| Visual Reproduction | trace_polygon, colored_polygon_copy, colored_curves_copy | 25,000 |
| Spatially Guided Drawing | connect_the_dots, place_one_digit, place_next_digit | 47,818 |
| Symbolic-to-Visual | digit arithmetic / mirror / append-next | 9,973 |

Three generation flags are not defaults and matter:

- `--augment_prompts` paraphrases each **train** prompt; validation and test stay canonical so
  evaluation remains comparable.
- `--reasoning_text` puts a plain-text derivation before the answer, at one of three detail levels
  sampled per train sample. This is **not** `--add_reasoning`, which wraps targets in `<think>`
  tags; these targets have no think block.
- `--augmented_bank v3` selects the audited paraphrase bank.

**The paper's exact tree is not re-derivable from today's code.** The generators drifted after the
2026-08-19 build, mostly in how digit derivations are worded. Regenerating gives equivalent data,
not identical bytes. The published dataset carries the actual samples.

## Two tasks fetch their source at generation time

Most tasks need nothing but the repo. Two pull their raw material from public Hugging Face
datasets when you generate them:

| task | dataset | what it provides |
|---|---|---|
| `sketch_completion`, `sketch_completion_with_points` | `sketchingsquad/TU_partial` | TU-Berlin human sketch strokes, split into context and continuation |
| `draw_common_objects` | `sketchingsquad/QuickdrawHDexamples` | the QuickDraw category list and CLIP gallery |

Both are public and ungated, so generation needs no token — only network access. If you generate
on an offline node, pre-fetch them into `HF_HOME` from a node that has network.

Everything else — polygons, curves, trails, digits, the complex figures — is generated from code
and the assets in `assets/`, with no network at all.

## The benchmark

697 samples, nine columns, in [`configs/data/benchmark.yaml`](../configs/data/benchmark.yaml).

| column | n | metric |
|---|---|---|
| bender | 8 | chamfer distance |
| osterrieth | 11 | chamfer distance |
| complete_easy_shapes | 100 | `chamfer_match_acc` |
| draw_common_objects | 100 | `clipscore_top1_acc` |
| shape_arrangements | 100 | `shape_arrangement_acc` |
| sketch_completion | 114 | `clipscore_top1_acc` |
| sketch_completion_with_points | 114 | `clipscore_top1_acc` |
| text_instructed_shapes | 100 | `vlm_judge_acc` (paid) |
| functions | 50 | `vlm_judge_acc` (paid) |

The paper's numbers came from four separate trees built at different times; this one config
reproduces all nine at their published sizes — and byte-for-byte: regenerating from a clean
checkout gives the same ground truth, the same prompts and pixel-identical images for all 697
records. (A record the older trees wrote without a `reasoning` key comes back with `reasoning:
""`, which is the dataclass default and tokenizes identically; nothing else differs.)

`complete_easy_shapes` keeps an accuracy rather than a distance on purpose: the question is
whether the shape closed, and a distance cannot answer that.
