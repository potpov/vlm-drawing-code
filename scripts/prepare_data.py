#!/usr/bin/env python3
"""Turn the published Hugging Face dataset into a local tree the trainer can read.

This is the inverse of ``scripts/export_hf_dataset.py`` and the step between "I downloaded the
data" and "I can train". It writes the layout every config in ``configs/manifests/`` expects:

    <out>/<model_class>/<task>/
        <split>.json              raw records, image paths rewritten to the local copies
        images/<split>_<id>.png
        tokenised_<split>/<id>.pt pre-tokenized samples for ONE model family
        <split>_indexes.json      what vlm_drawing/data/dataloader.py:PTDataset reads
        stats.txt                 sequence-length distribution, handy for --max_seq_length

WHICH MODEL FAMILY, AND WHY IT MATTERS. A ``.pt`` sample holds token ids and pixel tensors
produced by one specific processor. Two families' ids mean different tokens and nothing raises if
you mix them -- the loss simply trains on nonsense. So one tree per ``--model_class``, and the
manifest's ``{model_class}`` placeholder selects it. ``vlm_drawing/data/model_families.py`` lists
the families and explains how to add one.

DISK. The tokenized layer is large: budget roughly 500x the raw size for the training mixture
(the published raw data is ~1.7 GB; a full tokenized tree is several hundred GB per family,
because every sample stores its image as a pixel tensor). For the benchmark it is a few GB. If
you only want the raw samples -- to look at them, to score an existing set of predictions, or to
run the benchmark, which reads the raw layer directly -- pass ``--raw_only`` and skip all of it.

USAGE

    # benchmark: raw only, seconds, a few MB
    python scripts/prepare_data.py --dataset sketchingsquad/vlm-drawing-data \
        --model_class Qwen3-VL-Instruct --out data/benchmark --raw_only

    # training mixture, tokenized for one backbone
    python scripts/prepare_data.py --dataset sketchingsquad/vlm-drawing-data \
        --model_class Qwen3-VL-Instruct --out data/training_tasks --workers 32
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from datasets import get_dataset_config_names, load_dataset, load_from_disk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vlm_drawing.data.dataset_utils import (  # noqa: E402
    SketchBenchmarkSample,
    format_data,
    pre_tokenize_as_chat,
)
from vlm_drawing.data.model_families import get_model_family  # noqa: E402

SAMPLE_FIELDS = {f for f in SketchBenchmarkSample.__dataclass_fields__}
SPLITS = ("train", "validation", "test")

_PROCESSORS: dict[str, object] = {}


def _processor(model_class: str):
    if model_class not in _PROCESSORS:
        from transformers import AutoProcessor
        family = get_model_family(model_class)
        _PROCESSORS[model_class] = AutoProcessor.from_pretrained(
            family.processor, **family.processor_kwargs
        )
    return _PROCESSORS[model_class]


def _init_worker(model_class: str) -> None:
    torch.set_num_threads(1)
    _processor(model_class)


def _tokenize_one(task, model_class: str, add_reasoning: bool) -> int:
    """Worker: one record -> one .pt file. Returns its sequence length."""
    record, pt_path = task
    kwargs = {k: v for k, v in record.items() if k in SAMPLE_FIELDS}
    sample = SketchBenchmarkSample(**kwargs)
    family = get_model_family(model_class)
    messages = format_data(sample, model_class, add_reasoning=add_reasoning)["messages"]
    data = pre_tokenize_as_chat(messages, _processor(model_class),
                                dict(family.template_kwargs), family)
    torch.save(data, pt_path)
    return int(data["input_ids"].shape[0])


def _write_raw(rows, task_dir: Path, split: str) -> list[dict]:
    """Write images and <split>.json; return the records with local image paths."""
    image_dir = task_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for i, row in enumerate(rows):
        record = dict(row)
        record.pop("task", None)

        # Images come back as PIL objects from the Image() feature. Write them where the raw
        # layer expects them and point the record at the local copy.
        for key, stem in (("image", f"{split}_{i}"), ("fewshot_image", "fewshot_example")):
            img = record.get(key)
            if img is None:
                record[key] = None
                continue
            path = image_dir / f"{stem}.png"
            if not path.exists():          # the few-shot image repeats on every row
                img.save(path)
            record[key] = str(path)

        meta = record.get("scoring_meta")
        record["scoring_meta"] = json.loads(meta) if isinstance(meta, str) and meta else None
        records.append(record)

    with open(task_dir / f"{split}.json", "w") as fh:
        json.dump(records, fh, indent=2)
    return records


def _stats_line(split: str, lengths: list[int]) -> str:
    p90, p95, p99 = (int(np.percentile(lengths, q)) for q in (90, 95, 99))
    over = sum(1 for x in lengths if x > 2048)
    return (f"{split}: mean={np.mean(lengths):.2f}, median={np.median(lengths):.2f}, "
            f"p90={p90}, p95={p95}, p99={p99}, max={max(lengths)}, min={min(lengths)}, "
            f"over_2048={over}/{len(lengths)} ({100 * over / len(lengths):.1f}%)\n")


def prepare_task(dsd, task: str, out_root: Path, model_class: str, args, pool) -> None:
    task_dir = out_root / model_class / task
    task_dir.mkdir(parents=True, exist_ok=True)
    stats = []

    for split in SPLITS:
        if split not in dsd:
            continue
        rows = dsd[split]
        if len(rows) == 0:
            continue

        records = _write_raw(rows, task_dir, split)
        print(f"  {task}/{split}: {len(records)} raw samples", flush=True)
        if args.raw_only:
            continue

        pt_dir = task_dir / f"tokenised_{split}"
        pt_dir.mkdir(exist_ok=True)
        tasks = [(r, str(pt_dir / f"{r['id']}.pt")) for r in records]

        worker = partial(_tokenize_one, model_class=model_class, add_reasoning=args.add_reasoning)
        lengths = (pool.map(worker, tasks) if pool
                   else [worker(t) for t in tasks])

        # Relative paths, so a prepared tree survives being moved or mounted elsewhere. PTDataset
        # resolves them against the index file's own directory.
        with open(task_dir / f"{split}_indexes.json", "w") as fh:
            json.dump({"sample_paths": [os.path.relpath(p, task_dir) for _, p in tasks]}, fh, indent=2)
        stats.append(_stats_line(split, lengths))
        print(f"  {task}/{split}: tokenized -> {pt_dir}", flush=True)

    if stats:
        (task_dir / "stats.txt").write_text("".join(stats))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset", help="Hugging Face dataset repo id")
    src.add_argument("--from_disk", help="directory written by export_hf_dataset.py --out")
    ap.add_argument("--model_class", required=True,
                    help="model family to tokenize for (vlm_drawing/data/model_families.py)")
    ap.add_argument("--out", required=True, help="tree root to write, e.g. data/training_tasks")
    ap.add_argument("--tasks", default=None, help="comma-separated subset of configs")
    ap.add_argument("--raw_only", action="store_true",
                    help="write only the raw layer: no .pt files, no index, seconds instead of hours")
    ap.add_argument("--add_reasoning", action="store_true",
                    help="wrap each assistant target in an empty <think></think> block. Only for "
                         "backbones whose chat template emits a think prefix; the published "
                         "mixture does NOT use it.")
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    args = ap.parse_args()

    out_root = Path(args.out)

    if args.from_disk:
        root = Path(args.from_disk)
        names = sorted(p.name for p in root.iterdir() if p.is_dir())
        loader = lambda name: load_from_disk(str(root / name))  # noqa: E731
    else:
        names = get_dataset_config_names(args.dataset)
        loader = lambda name: load_dataset(args.dataset, name)  # noqa: E731

    if args.tasks:
        wanted = {t.strip() for t in args.tasks.split(",")}
        missing = wanted - set(names)
        if missing:
            ap.error(f"not in the dataset: {sorted(missing)}. Available: {sorted(names)}")
        names = [n for n in names if n in wanted]

    pool = None
    if not args.raw_only and args.workers > 1:
        pool = Pool(args.workers, initializer=_init_worker, initargs=(args.model_class,))
    elif not args.raw_only:
        _init_worker(args.model_class)

    try:
        for name in names:
            prepare_task(loader(name), name, out_root, args.model_class, args, pool)
    finally:
        if pool:
            pool.close()
            pool.join()

    print(f"\nprepared {len(names)} task(s) under {out_root / args.model_class}")
    if args.raw_only:
        print("raw layer only: the benchmark can run on this; SFT needs the tokenized layer "
              "(re-run without --raw_only)")
    else:
        print("point a manifest's {data_root} at", out_root.parent.resolve(),
              f"(or export WBAI_DATA_ROOT={out_root.parent.resolve()})")


if __name__ == "__main__":
    main()
