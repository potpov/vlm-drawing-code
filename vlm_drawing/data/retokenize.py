"""Build a pre-tokenized training tree for one model family from another family's tree.

The raw samples of a tree (<split>.json + images/) are model-agnostic; only the
tokenised_<split>/*.pt files are tied to a tokenizer. This script re-tokenizes the raw samples of
<root>/<src_class>/<folder>/ for <dst_class> (an entry of vlm_drawing/data/model_families.py) and writes a
complete, self-contained tree under <root>/<dst_class>/<folder>/, with the SAME folder names, so a
training yaml just swaps {model_class}:

    <split>.json  images/  tokenised_<split>/<id>.pt  <split>_indexes.json  stats.txt
    RETOKENIZED_FROM.json   (provenance: source tree, processor, template kwargs, counts)

Why re-tokenize instead of regenerating with vlm_drawing/data/generate.py: the generators are not frozen.
reasoning_prompts.py changed after the 08-19 V3 build, so a fresh run produces different digit
derivations than the data our Qwen3-VL arms trained on. Re-tokenizing keeps the exact samples.

Before writing, --verify_src N rebuilds N samples per split with the SOURCE family and requires
them to match the source .pt files exactly (ids, labels, pixels). That proves the json -> sample ->
tokens path reproduces the original build, so the new tree carries the same content.

    # re-tokenize the Qwen3-VL training tree for Gemma 4
    python vlm_drawing/data/retokenize.py --src_class Qwen3-VL-Instruct --dst_class Gemma4 \
        --manifest configs/manifests/sft_mixture.yaml --workers 32
"""
import argparse
import datetime
import json
import os
import shutil
import sys
from dataclasses import asdict, fields
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import AutoProcessor

from vlm_drawing.data.dataset_utils import SketchBenchmarkSample, format_data, pre_tokenize_as_chat  # noqa: E402
from vlm_drawing.data.model_families import get_model_family  # noqa: E402

SAMPLE_FIELDS = {f.name for f in fields(SketchBenchmarkSample)}


def manifest_folders(manifest: str):
    """(root, [folder, ...]) of every Train/Validation/Test path in a training yaml."""
    with open(manifest) as f:
        config = yaml.safe_load(f)
    roots, folders = set(), []
    for section in ("Train", "Validation", "Test"):
        for path in (config.get(section) or {}).values():
            if "/{model_class}/" not in path:
                raise ValueError(f"{manifest}: path without /{{model_class}}/: {path}")
            root, rest = path.split("/{model_class}/", 1)
            roots.add(root)
            folder = rest.split("/", 1)[0]
            if folder not in folders:
                folders.append(folder)
    if len(roots) != 1:
        raise ValueError(f"{manifest}: expected one tree root, got {sorted(roots)}")
    return roots.pop(), folders


def _resolve_image(path, src_folder: Path):
    """The source image of a sample. Prefer <src_folder>/images/<basename>: json paths can be
    stale after a folder rename (the *_v3_aug1 jsons still say .../digit_task_mixed_v3/images/)."""
    if not path or path == "None":
        return None
    local = src_folder / "images" / Path(path).name
    if local.exists():
        return local
    if Path(path).exists():
        return Path(path)
    raise FileNotFoundError(f"image not found: {path} (also tried {local})")


def _to_sample(record: dict, image) -> SketchBenchmarkSample:
    kwargs = {k: v for k, v in record.items() if k in SAMPLE_FIELDS}
    kwargs["image"] = str(image) if image is not None else None
    return SketchBenchmarkSample(**kwargs)


# ---- worker ------------------------------------------------------------------------------------
_PROCESSORS = {}


def _processor(model_class: str):
    if model_class not in _PROCESSORS:
        family = get_model_family(model_class)
        _PROCESSORS[model_class] = AutoProcessor.from_pretrained(family.processor, **family.processor_kwargs)
    return _PROCESSORS[model_class]


def _init_worker(model_class: str):
    torch.set_num_threads(1)
    _processor(model_class)


def _tokenize(record, image, model_class):
    family = get_model_family(model_class)
    messages = format_data(_to_sample(record, image), model_class)["messages"]
    return pre_tokenize_as_chat(messages, _processor(model_class), dict(family.template_kwargs), family)


def _work(task):
    record, image, model_class, pt_path = task
    data = _tokenize(record, image, model_class)
    torch.save(data, pt_path)
    return int(data["input_ids"].shape[0])


# ---- verification ------------------------------------------------------------------------------
def verify_against_source(src_folder: Path, split: str, records, src_class: str, n: int):
    """Rebuild the first n samples with the SOURCE family; they must equal the source .pt files."""
    for record in records[:n]:
        src_pt = src_folder / f"tokenised_{split}" / f"{record['id']}.pt"
        ref = torch.load(src_pt, map_location="cpu")
        new = _tokenize(record, _resolve_image(record.get("image"), src_folder), src_class)
        for key in ("input_ids", "labels", "attention_mask"):
            if not torch.equal(ref[key], new[key]):
                raise SystemExit(f"[verify] {src_pt}: {key} differs from the source build")
        ref_px, new_px = ref["pixel_values"], new["pixel_values"]
        if ref_px.numel() or new_px.numel():
            if ref_px.shape != new_px.shape or not torch.equal(ref_px, new_px.to(ref_px.dtype)):
                raise SystemExit(f"[verify] {src_pt}: pixel_values differ from the source build")
    print(f"[verify] {src_folder.name}/{split}: first {min(n, len(records))} samples reproduce "
          f"the {src_class} build exactly", flush=True)


def check_targets(dst_folder: Path, split: str, records, dst_class: str, n: int = 3):
    """The supervised span of a written sample must contain its gt answer."""
    tokenizer = _processor(dst_class).tokenizer
    for record in records[:n]:
        data = torch.load(dst_folder / f"tokenised_{split}" / f"{record['id']}.pt", map_location="cpu")
        supervised = data["labels"][data["labels"] != -100]
        text = tokenizer.decode(supervised, skip_special_tokens=False)
        if record["gt"].strip() not in text:
            raise SystemExit(f"[check] {dst_folder.name}/{split}/{record['id']}: gt not in the supervised span")


# ---- main --------------------------------------------------------------------------------------
def stats_line(split, lengths):
    p90, p95, p99 = (int(np.percentile(lengths, q)) for q in (90, 95, 99))
    over = sum(1 for x in lengths if x > 2048)
    return (f"{split}: mean={np.mean(lengths):.2f}, median={np.median(lengths):.2f}, "
            f"p90={p90}, p95={p95}, p99={p99}, max={max(lengths)}, min={min(lengths)}, "
            f"over_2048={over}/{len(lengths)} ({100 * over / len(lengths):.1f}%)\n")


def retokenize_folder(root: Path, folder: str, args, pool):
    src_folder, dst_folder = root / args.src_class, Path(args.dst_root or root) / args.dst_class
    src_folder, dst_folder = src_folder / folder, dst_folder / folder
    (dst_folder / "images").mkdir(parents=True, exist_ok=True)
    stats, counts = [], {}
    for split in args.splits:
        src_json = src_folder / f"{split}.json"
        if not src_json.exists():
            continue
        records = json.loads(src_json.read_text())
        if args.limit:
            records = records[: args.limit]
        if args.verify_src:
            verify_against_source(src_folder, split, records, args.src_class, args.verify_src)

        token_dir = dst_folder / f"tokenised_{split}"
        token_dir.mkdir(exist_ok=True)
        tasks, out_records = [], []
        for record in records:
            image = _resolve_image(record.get("image"), src_folder)
            if image is not None:
                dst_image = dst_folder / "images" / image.name
                if not dst_image.exists():
                    shutil.copy2(image, dst_image)
                image = dst_image
            out = dict(record, image=str(image) if image is not None else None)
            fewshot = record.get("fewshot_image")
            if fewshot and fewshot != "None" and (src_folder / "images" / Path(fewshot).name).exists():
                dst_fewshot = dst_folder / "images" / Path(fewshot).name
                if not dst_fewshot.exists():
                    shutil.copy2(src_folder / "images" / Path(fewshot).name, dst_fewshot)
                out["fewshot_image"] = str(dst_fewshot)
            out_records.append(out)
            tasks.append((out, image, args.dst_class, str(token_dir / f"{record['id']}.pt")))

        lengths = list(pool.imap(_work, tasks, chunksize=8))
        (dst_folder / f"{split}.json").write_text(json.dumps(out_records, indent=2))
        (dst_folder / f"{split}_indexes.json").write_text(
            json.dumps({"sample_paths": [t[3] for t in tasks]}, indent=2))
        check_targets(dst_folder, split, out_records, args.dst_class)
        stats.append(stats_line(split, lengths))
        counts[split] = len(records)
        print(f"[retokenize] {folder}/{split}: {len(records)} samples -> {token_dir}", flush=True)

    family = get_model_family(args.dst_class)
    (dst_folder / "stats.txt").write_text("".join(stats))
    (dst_folder / "RETOKENIZED_FROM.json").write_text(json.dumps({
        "source": str(src_folder),
        "src_model_class": args.src_class,
        "dst_model_class": args.dst_class,
        "processor": family.processor,
        "processor_kwargs": family.processor_kwargs,
        "template_kwargs": family.template_kwargs,
        "pixel_dtype": str(family.pixel_dtype),
        "extra_keys": list(family.extra_keys),
        "samples": counts,
        "limit": args.limit,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "script": "vlm_drawing/data/retokenize.py",
    }, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src_class", required=True, help="model_class whose tree holds the raw samples")
    ap.add_argument("--dst_class", required=True, help="model_class to build (vlm_drawing/data/model_families.py)")
    ap.add_argument("--manifest", help="training yaml whose {model_class} folders to rebuild")
    ap.add_argument("--folders", help="comma-separated folder names (instead of --manifest)")
    ap.add_argument("--root", help="tree root (default: from --manifest)")
    ap.add_argument("--dst_root", help="write the new tree under this root instead (tests)")
    ap.add_argument("--splits", default="train,validation,test")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--verify_src", type=int, default=8, help="samples per split checked against the source build (0 = skip)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N samples per split (tests)")
    args = ap.parse_args()
    args.splits = args.splits.split(",")

    if args.manifest:
        root, folders = manifest_folders(args.manifest)
    else:
        root, folders = args.root, args.folders.split(",")
    if args.root:
        root = args.root
    if not root or not folders:
        raise SystemExit("need --manifest, or --root and --folders")
    if args.src_class == args.dst_class:
        raise SystemExit("src and dst model_class are the same")
    get_model_family(args.dst_class)  # fail early on an unknown family

    print(f"[retokenize] {args.src_class} -> {args.dst_class} under {args.dst_root or root}: {folders}", flush=True)
    with Pool(args.workers, initializer=_init_worker, initargs=(args.dst_class,)) as pool:
        for folder in folders:
            retokenize_folder(Path(root), folder, args, pool)
    print("[retokenize] done", flush=True)


if __name__ == "__main__":
    main()
