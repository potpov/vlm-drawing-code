#!/usr/bin/env python
"""
Merge LoRA adapters from a training run into the base Qwen3-VL model so the
resulting checkpoints can be loaded directly by vLLM (which doesn't support
LoRA on the vision tower).

Folder layout expected:
    <run_dir>/
        checkpoint-48/      # contains adapter_config.json + adapter_model.safetensors
        checkpoint-72/
        ...

Output (created next to the checkpoints):
    <run_dir>/merged/
        checkpoint-1/      # was checkpoint-48 (lowest step)
        checkpoint-2/      # was checkpoint-72
        ...
Merged checkpoints are renumbered 1..N in ascending order of training step,
so downstream scripts can iterate them without parsing step counts.

Usage
-----
    # Single run, all checkpoints, GPU sharding:
    python merge_lora_adapters.py \
        --run_dir runs/DomainAdaptationVLM/<run_name>

    # Only one checkpoint, force CPU merge (slow but VRAM-safe):
    python merge_lora_adapters.py \
        --run_dir .../DA_Qwen3_32B_LoRA_05_09 \
        --only checkpoint-48 \
        --device_map cpu

    # Resume / re-run without redoing finished ones:
    python merge_lora_adapters.py --run_dir ... --skip_existing

    # Also record samples_seen.txt (needs --gpus; batch/grad_accum
    # auto-read from training_args.bin if not provided):
    python merge_lora_adapters.py --run_dir ... --gpus 4

Each merged checkpoint additionally gets:
    original_step.txt   # the source training step (e.g. 78)
    samples_seen.txt    # original_step * gpus * per_device_bs * grad_accum
                        # (only written when all four are known)
"""

import argparse
import gc
import os
import re
import shutil
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoProcessor

from vlm_drawing.gemma4_utils import backfill_kv_shared_tensors, carry_image_budget

# The model class is resolved from the BASE MODEL'S OWN CONFIG, not from what happens to
# be importable. The previous logic was an ImportError chain that pinned
# Qwen3VLForConditionalGeneration whenever transformers exposed it -- which it always does
# on our stack -- so a non-Qwen3-VL base silently took the wrong class and died inside
# from_pretrained: Qwen3VLForConditionalGeneration will NOT accept a Qwen3_5Config
# (Qwen/Qwen3.8-27B, arch Qwen3_5ForConditionalGeneration, vocab 248,320).
#
# This mirrors the fallback already used by utils.load_start_model. Qwen3-VL bases keep
# resolving to Qwen3VLForConditionalGeneration exactly as before, so every historical
# merge is unchanged.
from transformers import AutoConfig, AutoModelForImageTextToText


def _resolve_model_class(base_model_id: str):
    """Return (class, name) for base_model_id, preferring its config's own architecture."""
    try:
        cfg = AutoConfig.from_pretrained(base_model_id, trust_remote_code=True)
        arch = (getattr(cfg, "architectures", None) or [None])[0]
    except Exception as exc:  # offline/no config -> fall through to the Auto class
        print(f"[merge] could not read config for {base_model_id} ({exc}); using Auto class")
        arch = None

    if arch:
        import transformers
        cls = getattr(transformers, arch, None)
        if cls is not None:
            return cls, arch
        print(f"[merge] transformers has no '{arch}'; using AutoModelForImageTextToText")

    return AutoModelForImageTextToText, "AutoModelForImageTextToText"


CKPT_RE = re.compile(r"^checkpoint-(\d+)$")


def find_adapter_dirs(run_dir: Path):
    """Return [(step, name, path), ...] for every checkpoint-* dir with an adapter_config.json."""
    ckpts = []
    for child in run_dir.iterdir():
        m = CKPT_RE.match(child.name)
        if m and child.is_dir() and (child / "adapter_config.json").exists():
            ckpts.append((int(m.group(1)), child))
    ckpts.sort(key=lambda x: x[0])
    return [(step, c.name, c) for step, c in ckpts]


def _read_training_args(adapter_dir: Path):
    """Best-effort load of (per_device_train_batch_size, gradient_accumulation_steps)
    from the training_args.bin that HF Trainer saves next to the adapter. Either
    value may be None if the file is missing or unreadable. world_size is not
    stored persistently by Trainer, so it has to come from --gpus."""
    ta_path = adapter_dir / "training_args.bin"
    if not ta_path.exists():
        return None, None
    try:
        ta = torch.load(str(ta_path), weights_only=False, map_location="cpu")
    except Exception as e:
        print(f"  (could not read training_args.bin: {e})")
        return None, None
    return (
        getattr(ta, "per_device_train_batch_size", None),
        getattr(ta, "gradient_accumulation_steps", None),
    )


def merge_one(base_model_id: str, adapter_dir: Path, out_dir: Path,
              processor, dtype: torch.dtype, device_map,
              original_step, gpus, per_device_batch_size, grad_accum_steps):
    print(f"\n=== Merging {adapter_dir.name} -> {out_dir} ===")

    model_cls, model_cls_name = _resolve_model_class(base_model_id)
    print(f"Loading base with {model_cls_name}")
    base = model_cls.from_pretrained(
        base_model_id,
        torch_dtype=dtype,
        device_map=device_map,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )

    # Attach LoRA, then bake the deltas into the base weights.
    # `merge_and_unload` walks every PEFT-wrapped layer (LM + vision tower)
    # and replaces it with a vanilla nn.Linear holding W + B@A*scale.
    # model = PeftModel.from_pretrained(base, str(adapter_dir))
    model = PeftModel.from_pretrained(base, str(adapter_dir), torch_device="cpu")
    model = model.merge_and_unload()

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(
        str(out_dir),
        safe_serialization=True,
        max_shard_size="5GB",
    )
    # Gemma 4 only (no-op otherwise): keep the image-token budget the checkpoint was trained at,
    # which the benchmark reads back from the merged processor_config.json.
    image_budget = carry_image_budget(processor, adapter_dir)
    if image_budget:
        print(f"  image budget max_soft_tokens={image_budget} (from {adapter_dir.name}/processor_config.json)")
    processor.save_pretrained(str(out_dir))
    # Models with KV-shared layers (Gemma 4) lose base tensors on save that vLLM still requires.
    # Returns 0 and changes nothing for every other family.
    n_backfilled = backfill_kv_shared_tensors(base_model_id, out_dir, dtype)
    if n_backfilled:
        print(f"  backfilled {n_backfilled} KV-shared-layer tensors from {base_model_id}")

    # Keep the original adapter_config.json next to the merged weights so we
    # can always trace which adapter produced this checkpoint.
    src_cfg = adapter_dir / "adapter_config.json"
    if src_cfg.exists():
        shutil.copy2(src_cfg, out_dir / "source_adapter_config.json")

    # The renumbering in main() loses the original step; persist it here so
    # the merged folder is self-describing even if moved away from the run.
    (out_dir / "original_step.txt").write_text(f"{original_step}\n")

    if per_device_batch_size is None or grad_accum_steps is None:
        pd_auto, ga_auto = _read_training_args(adapter_dir)
        if per_device_batch_size is None:
            per_device_batch_size = pd_auto
        if grad_accum_steps is None:
            grad_accum_steps = ga_auto

    if gpus and per_device_batch_size and grad_accum_steps:
        samples_seen = original_step * gpus * per_device_batch_size * grad_accum_steps
        (out_dir / "samples_seen.txt").write_text(f"{samples_seen}\n")
        print(
            f"  samples_seen = step({original_step}) * gpus({gpus}) * "
            f"batch({per_device_batch_size}) * grad_accum({grad_accum_steps}) "
            f"= {samples_seen}"
        )
    else:
        missing = []
        if not gpus:
            missing.append("--gpus")
        if not per_device_batch_size:
            missing.append("per_device_batch_size")
        if not grad_accum_steps:
            missing.append("grad_accum_steps")
        print(f"  samples_seen.txt skipped (missing: {', '.join(missing)})")

    # Free everything before the next iteration; otherwise a 32B model leaks
    # very fast across multiple checkpoints.
    del model, base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter,
                                 description=__doc__)
    ap.add_argument(
        "--run_dir", required=True,
        help="Folder containing checkpoint-* subfolders.",
    )
    ap.add_argument(
        "--base_model", default="Qwen/Qwen3-VL-32B-Instruct",
        help="HF id or local path of the base model.",
    )
    ap.add_argument(
        "--out_subdir", default="merged",
        help="Name of the subfolder created under run_dir for outputs.",
    )
    ap.add_argument(
        "--dtype", default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
    )
    ap.add_argument(
        "--device_map", default="auto",
        help="'auto' to shard across visible GPUs, 'cpu' to merge on CPU "
             "(slow but VRAM-safe), or a JSON-like string for custom maps.",
    )
    ap.add_argument(
        "--only", default=None,
        help="Comma-separated list of adapter names to merge "
             "(e.g. 'checkpoint-48,checkpoint-96'). Default: all.",
    )
    ap.add_argument(
        "--skip_existing", action="store_true",
        help="Skip an adapter if its output dir already has a config.json.",
    )
    ap.add_argument(
        "--gpus", type=int, default=None,
        help="Number of GPUs (world size) used during training. Required to "
             "compute samples_seen.txt; if omitted, only original_step.txt is written.",
    )
    ap.add_argument(
        "--per_device_batch_size", type=int, default=None,
        help="Per-device train batch size. Auto-read from training_args.bin "
             "in the source checkpoint if not provided.",
    )
    ap.add_argument(
        "--grad_accum_steps", type=int, default=None,
        help="Gradient accumulation steps. Auto-read from training_args.bin "
             "in the source checkpoint if not provided.",
    )
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    if not run_dir.is_dir():
        raise SystemExit(f"run_dir not found: {run_dir}")

    out_root = run_dir / args.out_subdir
    out_root.mkdir(parents=True, exist_ok=True)

    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.dtype]

    device_map = args.device_map
    # Allow plain "cpu" / "auto" strings; anything else is passed through.
    if device_map not in {"auto", "cpu", "balanced", "balanced_low_0", "sequential"}:
        # Could be a JSON dict like '{"":"cuda:0"}'
        try:
            import json
            device_map = json.loads(device_map)
        except Exception:
            pass

    adapters = find_adapter_dirs(run_dir)
    if not adapters:
        raise SystemExit(f"No checkpoint-* adapters found under {run_dir}")

    if args.only:
        wanted = {s.strip() for s in args.only.split(",")}
        all_names = [n for _, n, _ in adapters]
        adapters = [(s, n, p) for s, n, p in adapters if n in wanted]
        if not adapters:
            raise SystemExit(
                f"--only filter matched nothing. Available: {all_names}"
            )

    print(f"Model class : {_resolve_model_class(args.base_model)[1]}")
    print(f"Base model  : {args.base_model}")
    print(f"Run dir     : {run_dir}")
    print(f"Output root : {out_root}")
    print(f"dtype       : {args.dtype}")
    print(f"device_map  : {device_map}")
    print("Adapters    :")
    for i, (step, n, p) in enumerate(adapters, start=1):
        print(f"  - {n:20s} (step {step:>6d}) -> checkpoint-{i:<3d}  {p}")

    # Processor only needs to be loaded once; same for every checkpoint.
    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)

    for i, (original_step, name, adir) in enumerate(adapters, start=1):
        out_name = f"checkpoint-{i}"
        out_dir = out_root / out_name
        if args.skip_existing and (out_dir / "config.json").exists():
            print(f"Skipping {name} -> {out_name} (already merged at {out_dir})")
            continue
        merge_one(args.base_model, adir, out_dir, processor, dtype, device_map,
                  original_step=original_step,
                  gpus=args.gpus,
                  per_device_batch_size=args.per_device_batch_size,
                  grad_accum_steps=args.grad_accum_steps)

    print("\nAll done.")
    print(f"Load any of these directly in vLLM, e.g.:")
    print(f"  vllm serve {out_root}/<name>  --trust-remote-code")


if __name__ == "__main__":
    main()