#!/usr/bin/env python3
"""Export a generated tree as a Hugging Face dataset: one config per task, images inlined.

WHY THIS EXISTS. A generated tree has two layers. The raw layer (``<split>.json`` + ``images/``)
is model-agnostic; the ``tokenised_<split>/*.pt`` layer is tied to one tokenizer and is enormous
-- for the training mixture it is ~985 GB per model family against ~1.7 GB of raw. Tokenization
is a pure function of the raw record: ``dataset_utils.format_data`` reads exactly six of its
seventeen fields (``system_prompt``, ``user_preamble``, ``user_task``, ``image``, ``gt``,
``reasoning``) plus the model family and the ``add_reasoning`` switch. So the raw layer is a
complete, lossless, model-agnostic source, and it is what we publish. ``scripts/prepare_data.py``
rebuilds the tokenized tree from it.

WHAT CHANGES IN THE EXPORT. Three things, all of them to make a record portable:

* ``image`` / ``fewshot_image`` hold absolute paths on the machine that generated them. They
  become proper ``datasets.Image`` features, so the PNG bytes travel inside the parquet.
* ``scoring_meta`` is a free-form dict whose inner schema differs per task (only the digit and
  placement families use it), which Arrow cannot represent as one struct. It is stored as a JSON
  string; ``scripts/prepare_data.py`` and the loader decode it back.
* Older folders were written before two fields existed, so records come in 15-, 16- and 17-key
  shapes. Every record is normalized to the full 17 with the dataclass's own defaults. That is
  why a round-trip can show a field the source omitted -- ``reasoning`` is absent from the
  pre-v3 benchmark folders and comes back as ``""``. The two are the same thing:
  ``SketchBenchmarkSample.reasoning`` defaults to ``""``, and records tokenize identically
  either way (verified on the paper's benchmark data).

Everything else is carried through byte-for-byte.

USAGE

    # one task, to disk, to look at it first
    python scripts/export_hf_dataset.py --tree data/benchmark --model_class Qwen3-VL-Instruct \
        --out /tmp/wb-bench

    # the whole benchmark, pushed
    python scripts/export_hf_dataset.py --tree data/benchmark --model_class Qwen3-VL-Instruct \
        --push_to_hub sketchingsquad/whiteboard-bench
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from datasets import Dataset, DatasetDict, Features, Image, Sequence, Value

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SPLITS = ("train", "validation", "test")

# The full union of SketchBenchmarkSample fields, with the default each missing one takes.
# Order is the dataclass order, so an exported table reads like the source record.
DEFAULTS: dict[str, object] = {
    "id": 0,
    "system_prompt": "",
    "user_preamble": "",
    "user_task": "",
    "fewshot_query": "",
    "fewshot_answer": "",
    "image": None,
    "gt": "",
    "benchmark_name": "",
    "scoring_fn": "",
    "class_name": "",
    "all_classes": ["NO_CLASS"],
    "example": "",
    "fewshot_image": None,
    "canvas_size": None,
    "scoring_meta": None,
    "reasoning": "",
}

FEATURES = Features({
    "id": Value("int32"),
    "system_prompt": Value("string"),
    "user_preamble": Value("string"),
    "user_task": Value("string"),
    "fewshot_query": Value("string"),
    "fewshot_answer": Value("string"),
    "image": Image(),                      # None for the text-only tasks
    "gt": Value("string"),
    "benchmark_name": Value("string"),
    "scoring_fn": Value("string"),         # the scorer is chosen from the data, not from config
    "class_name": Value("string"),
    "all_classes": Sequence(Value("string")),
    "example": Value("string"),
    "fewshot_image": Image(),
    "canvas_size": Value("int32"),         # None for tasks with no reference image
    "scoring_meta": Value("string"),       # JSON; see module docstring
    "reasoning": Value("string"),
    "task": Value("string"),               # added: the source folder name
})


def _normalize(record: dict, task: str) -> dict:
    """One raw record -> one export row."""
    row = {k: record.get(k, default) for k, default in DEFAULTS.items()}

    # Absolute paths -> bytes. A missing file is a hard error: silently dropping an image would
    # turn an image task into a text task without anyone noticing.
    for key in ("image", "fewshot_image"):
        path = row[key]
        if path in (None, ""):
            row[key] = None
            continue
        if not os.path.exists(path):
            raise FileNotFoundError(f"{task}: record {row['id']} references a missing {key}: {path}")
        row[key] = {"path": path, "bytes": Path(path).read_bytes()}

    meta = row["scoring_meta"]
    row["scoring_meta"] = None if meta in (None, "") else json.dumps(meta, sort_keys=True)

    classes = row["all_classes"] or ["NO_CLASS"]
    row["all_classes"] = [str(c) for c in classes]
    row["class_name"] = "" if row["class_name"] is None else str(row["class_name"])
    row["task"] = task
    return row


def _load_split(task_dir: Path, split: str) -> list[dict] | None:
    path = task_dir / f"{split}.json"
    if not path.exists():
        return None
    with open(path) as fh:
        records = json.load(fh)
    return records or None


def export_task(task_dir: Path) -> DatasetDict | None:
    """Every non-empty split of one task folder."""
    task = task_dir.name
    splits = {}
    for split in SPLITS:
        records = _load_split(task_dir, split)
        if not records:
            continue
        rows = [_normalize(r, task) for r in records]
        splits[split] = Dataset.from_list(rows, features=FEATURES)
    if not splits:
        return None
    return DatasetDict(splits)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tree", required=True,
                    help="generated tree root, e.g. data/benchmark or data/training_tasks")
    ap.add_argument("--model_class", required=True,
                    help="which family's subfolder holds the raw samples; any of them will do, "
                         "the raw layer is identical across families")
    ap.add_argument("--tasks", default=None,
                    help="comma-separated task folders (default: every folder in the tree)")
    ap.add_argument("--out", default=None, help="save_to_disk under this directory")
    ap.add_argument("--push_to_hub", default=None, help="repo id to push each task config to")
    ap.add_argument("--private", action="store_true", help="push as a private dataset")
    args = ap.parse_args()

    if not args.out and not args.push_to_hub:
        ap.error("give --out, --push_to_hub, or both")

    root = Path(args.tree) / args.model_class
    if not root.is_dir():
        ap.error(f"no such tree: {root}")

    names = ([t.strip() for t in args.tasks.split(",")] if args.tasks
             else sorted(p.name for p in root.iterdir() if p.is_dir()))

    total = 0
    for name in names:
        task_dir = root / name
        if not task_dir.is_dir():
            print(f"  skip {name}: not a directory")
            continue
        dsd = export_task(task_dir)
        if dsd is None:
            print(f"  skip {name}: no non-empty split")
            continue
        counts = ", ".join(f"{s}={len(d)}" for s, d in dsd.items())
        n = sum(len(d) for d in dsd.values())
        total += n
        print(f"  {name:35s} {counts}")

        if args.out:
            dsd.save_to_disk(str(Path(args.out) / name))
        if args.push_to_hub:
            dsd.push_to_hub(args.push_to_hub, config_name=name, private=args.private)

    print(f"\n{len(names)} task(s), {total} records")
    if args.out:
        print(f"saved to {args.out}")
    if args.push_to_hub:
        print(f"pushed to https://huggingface.co/datasets/{args.push_to_hub}")


if __name__ == "__main__":
    main()
