"""Gemma 4 support: the pieces of the pipeline that exist ONLY because of Gemma 4.

The rest of the stack stays family-agnostic and calls in here at a few hooks. Every hook is a
no-op for any other model family, so importing this module never changes a Qwen run.

  SFT    vlm_drawing/experiments/sft.py
           qlora_skip_modules()          keep the vision/audio towers out of 4-bit quantization
           check_vision_not_quantized()  fail fast if the patch embedder got quantized anyway
           set_tree_image_budget()       record the tree's image-token budget in the saved processor
  Merge  scripts/merge_lora_adapters.py
           backfill_kv_shared_tensors()  restore the KV-shared-layer tensors save_pretrained drops
           carry_image_budget()          keep that budget in every merged SFT checkpoint
  Benchmark vlm_drawing/evaluation/commercials_inference.py
           vllm_mm_processor_kwargs()    run vLLM at the budget the checkpoint was trained at
  Reasoning format (benchmark + distillation metrics)
           REASONING_DELIMITERS, REASONING_LABEL, reasoning_content()

Where the rest of the Gemma 4 support lives:
  datagen      the "Gemma4" entry in vlm_drawing/data/model_families.py (tree training_tasks_*/Gemma4/)
  collator     vlm_drawing/data/dataloader.py carries image_position_ids, which only Gemma 4 stores
  benchmark    the "gemma-4-" and "gemma4" rows of vlm_drawing/evaluation/commercials_inference.py::_MODEL_SPECS
  distillation the generic --enable_thinking flag of vlm_drawing/experiments/distill.py
  launchers    slurm/01_sft.sbatch (SFT; needs --attn_implementation sdpa because
               the global-attention layers have head_dim 512, above flash-attention-2's 256)

Heavy imports (transformers, safetensors, huggingface_hub) happen inside the functions, so the
module imports cleanly in every environment we run (host env, distill and benchmark containers).
"""
import json
import re
from pathlib import Path

MODEL_TYPE = "gemma4"

# ---- reasoning format --------------------------------------------------------------------------
# Gemma 4 reasons only when the chat template is rendered with enable_thinking=True, which puts
# <|think|> at the top of the system turn. The model then answers as
#     <|channel>thought\n ...reasoning... <channel|>final answer
# Both delimiters are single SPECIAL tokens (ids 100 / 101 in google/gemma-4-E4B-it), so any decode
# that should keep the boundary must use skip_special_tokens=False. "thought" is a role label,
# not reasoning; vLLM's own Gemma4ReasoningParser strips it too.
REASONING_DELIMITERS = ("<|channel>", "<channel|>")
REASONING_LABEL = "thought"


def reasoning_content(text: str) -> str | None:
    """The reasoning inside a Gemma 4 completion, or None when it never opened a thought channel.

    `text` must be decoded with special tokens kept. A completion cut off mid-thought (no closing
    delimiter) counts as all-reasoning, the same convention the <think> parsers use.
    """
    start, end = REASONING_DELIMITERS
    if start not in text:
        return None
    body = text.split(start, 1)[1].split(end, 1)[0]
    if body.startswith(REASONING_LABEL):
        body = body[len(REASONING_LABEL):]
    return body.strip()


# ---- family detection --------------------------------------------------------------------------
def _model_type(model_or_id) -> str:
    """model_type of a model, a config, or an HF id / local dir ("" if it cannot be read)."""
    config = getattr(model_or_id, "config", model_or_id)
    model_type = getattr(config, "model_type", None)
    if model_type is not None:
        return model_type
    try:
        from transformers import AutoConfig
        return AutoConfig.from_pretrained(str(model_or_id), trust_remote_code=True).model_type
    except Exception:
        return ""


def is_gemma4(model_or_id) -> bool:
    return _model_type(model_or_id) == MODEL_TYPE


# ---- image-token budget ------------------------------------------------------------------------
# Gemma4ImageProcessor resizes an image so it yields at most `max_soft_tokens` soft tokens, one per
# 3x3 block of 16-px patches (allowed: 70 / 140 / 280 / 560 / 1120; default 280). A 504-px canvas
# becomes 768 px and 256 tokens at 280 (~32 px of canvas per token), 1104 px and 529 tokens at 560,
# 1584 px and 1089 tokens at 1120 (~15 px per token). The pixels are stored pre-tokenized, padded to
# max_soft_tokens * 9 patches, so a tree carries its budget in every image sample's shape.
# A model must run at the budget it was trained at, so the budget travels with the checkpoint, in the
# processor_config.json saved next to the weights:
#   datagen    vlm_drawing/data/model_families.py: a Gemma4 variant with processor_kwargs={"max_soft_tokens": N}
#   SFT        set_tree_image_budget()     every checkpoint-N the trainer saves records N
#   merge      carry_image_budget()        every merged/checkpoint-N records N
#   benchmark  vllm_mm_processor_kwargs()  reads N back and passes it to vLLM
# Every checkpoint at the default 280 (all runs before 2026-10-17) passes through these unchanged.
# NOT YET CARRIED THROUGH DISTILLATION: vlm_drawing/experiments/distill.py saves only the tokenizer in its
# checkpoints and starts its vLLM servers at the default, so distilling a non-280 SFT and merging it
# yields merged checkpoints that record 280. Carry the budget through the distillation stack first.
DEFAULT_SOFT_TOKENS = 280
SUPPORTED_SOFT_TOKENS = (70, 140, 280, 560, 1120)
PROCESSOR_CLASS = "Gemma4Processor"


def _is_gemma4_processor(processor) -> bool:
    return type(processor).__name__ == PROCESSOR_CLASS


def image_budget(checkpoint_dir) -> int | None:
    """max_soft_tokens recorded in a local Gemma 4 checkpoint's processor_config.json.

    None when `checkpoint_dir` is not a local dir holding one (e.g. a hub id) or its processor is
    not Gemma 4's.
    """
    try:
        config = json.loads((Path(str(checkpoint_dir)) / "processor_config.json").read_text())
    except (OSError, ValueError):
        return None
    if config.get("processor_class") != PROCESSOR_CLASS:
        return None
    return int((config.get("image_processor") or {}).get("max_soft_tokens", DEFAULT_SOFT_TOKENS))


def set_image_budget(processor, max_soft_tokens: int) -> None:
    """Make a loaded Gemma 4 processor resize images to `max_soft_tokens`; save_pretrained records it."""
    if max_soft_tokens not in SUPPORTED_SOFT_TOKENS:
        raise ValueError(f"max_soft_tokens must be one of {SUPPORTED_SOFT_TOKENS}, got {max_soft_tokens}")
    processor.image_processor.max_soft_tokens = max_soft_tokens


def set_tree_image_budget(processor, datasets) -> int | None:
    """Give the training processor the image budget its pre-tokenized data was built at.

    The trainer saves the processor in every checkpoint-N, so the checkpoint then records the budget
    it was trained at. The budget is read off the data (patches per image / 9), not off a config, and
    every image dataset must agree: the collator cannot batch two budgets together anyway.

    `datasets`: the pre-tokenized datasets (train and validation); each one's first sample decides,
    text-only ones are skipped. Returns the budget when it differs from the processor's (which is
    then set), None otherwise and for every other model family.
    """
    if not _is_gemma4_processor(processor):
        return None
    patches_per_token = processor.image_processor.pooling_kernel_size ** 2
    budgets = set()
    for dataset in datasets:
        pixel_values = dataset[0]["pixel_values"]
        if pixel_values.numel() > 0:
            budgets.add(pixel_values.shape[-2] // patches_per_token)
    if len(budgets) > 1:
        raise ValueError(f"training datasets were built at different image budgets: {sorted(budgets)}")
    if not budgets or budgets == {processor.image_processor.max_soft_tokens}:
        return None
    budget = budgets.pop()
    set_image_budget(processor, budget)
    return budget


def carry_image_budget(processor, checkpoint_dir) -> int | None:
    """Give the processor a merge saves the image budget recorded in the checkpoint it merges.

    `checkpoint_dir` is the trainer's checkpoint-N, whose processor_config.json the trainer wrote
    after set_tree_image_budget. The processor is set to the budget recorded there (left alone when
    nothing is recorded). Returns that budget when it is not the default 280, None otherwise and for
    every other model family.
    """
    if not _is_gemma4_processor(processor):
        return None
    budget = image_budget(checkpoint_dir)
    if budget is None:
        return None
    set_image_budget(processor, budget)
    return budget if budget != DEFAULT_SOFT_TOKENS else None


def vllm_mm_processor_kwargs(model_name) -> dict | None:
    """vLLM mm_processor_kwargs that run a Gemma 4 checkpoint at the image budget recorded in it.

    None for every other model, hub ids and checkpoints at the default 280. Required, not cosmetic:
    vLLM 0.20.1 sizes an image's placeholder run from mm_processor_kwargs (else from the model
    config's 280), not from the processor config on disk, so without it a 1120 checkpoint would get
    256 placeholders for the 1089 embeddings its vision tower produces.
    """
    budget = image_budget(model_name)
    if budget is None or budget == DEFAULT_SOFT_TOKENS:
        return None
    return {"max_soft_tokens": budget}


# ---- SFT: 4-bit quantization -------------------------------------------------------------------
# The patch embedder is a plain nn.Linear that receives the PIXELS cast to its own weight dtype
# (modeling_gemma4.py: `self.input_proj(pixel_values.to(self.input_proj.weight.dtype))`). Under the
# recipe's forced nf4 QLoRA that weight becomes uint8, so every pixel in [0, 1] casts to 0: the
# model trains on blank images while vLLM inference (unquantized) sees real ones. Qwen never hit
# this because its patch embedding is a Conv3d, which bitsandbytes leaves alone.
#
# Names must be FULL prefixes: transformers matches them with re.match from the start of the module
# name, so a bare "vision_tower" matches nothing. An explicit list also REPLACES transformers' default
# skips, which is why lm_head is listed again here.
QLORA_SKIP_MODULES = (
    "model.vision_tower",
    "model.embed_vision",
    "model.audio_tower",
    "model.embed_audio",
    "lm_head",
)


def qlora_skip_modules(model_or_id) -> list[str] | None:
    """llm_int8_skip_modules for BitsAndBytesConfig; None (= transformers' defaults) for non-Gemma-4."""
    return list(QLORA_SKIP_MODULES) if is_gemma4(model_or_id) else None


def check_vision_not_quantized(model) -> None:
    """Raise if a Gemma 4 vision patch embedder was quantized; no-op for every other model."""
    if not is_gemma4(model):
        return
    found = False
    for name, module in model.named_modules():
        if name.endswith("vision_tower.patch_embedder.input_proj"):
            found = True
            weight = getattr(module, "weight", None)
            if weight is None or not weight.is_floating_point() or "4bit" in type(module).__name__:
                raise RuntimeError(
                    f"{name} is quantized ({type(module).__name__}, "
                    f"{getattr(weight, 'dtype', None)}): Gemma 4 would train on blank images. "
                    "Pass qlora_skip_modules() as llm_int8_skip_modules."
                )
    if not found:
        raise RuntimeError("Gemma 4 model without vision_tower.patch_embedder.input_proj")


# ---- SFT: the same LoRA gradient set on every rank ---------------------------------------------
# All-linear LoRA puts 4,599,808 adapter params on vision_tower + embed_vision. A training micro-batch
# whose 4 samples are all text-only (place_one_digit / place_next_digit carry no image) never runs
# the vision tower, so on that rank those params get no gradient. DeepSpeed ZeRO-2 then all-reduces
# a 38,879,232-element gradient bucket on that rank and a 43,479,040-element one on the others: NCCL
# hangs on the RTX PRO 6000 nodes (SHM transport) and returns misaligned sums over NVLink (H100).
# So a text-only micro-batch runs the vision tower on one blank image and adds 0 * its output to the
# input embeddings, where real image features would be merged: every rank then produces the same
# (zero) gradients for the same params in the same order.
def install_text_only_vision_pass(model, datasets) -> bool:
    """Make Gemma 4 run its vision tower (with zero effect) on text-only training micro-batches.

    `datasets`: the pre-tokenized train datasets; the first one whose first sample has an image
    lends its pixel_values shape (zeroed) and image_position_ids. Returns False, without patching,
    for every other model family or when no dataset has images.
    """
    if not is_gemma4(model):
        return False
    import torch
    from transformers.models.gemma4 import modeling_gemma4

    image_sample = next((ds[0] for ds in datasets if ds[0]["pixel_values"].numel() > 0), None)
    if image_sample is None:
        return False
    blank_pixels = torch.zeros_like(image_sample["pixel_values"][:1])
    positions = image_sample["image_position_ids"][:1].clone()
    original_forward = modeling_gemma4.Gemma4Model.forward

    def forward(self, *args, **kwargs):
        if (not self.training or not torch.is_grad_enabled() or args
                or kwargs.get("pixel_values") is not None or kwargs.get("inputs_embeds") is not None):
            return original_forward(self, *args, **kwargs)
        device = kwargs["input_ids"].device
        features = self.get_image_features(
            blank_pixels.to(device), positions.to(device), return_dict=True
        ).pooler_output
        zero = features.sum() * 0.0

        def add_zero(module, hook_args, hook_kwargs):
            hook_kwargs = dict(hook_kwargs)
            hook_kwargs["inputs_embeds"] = hook_kwargs["inputs_embeds"] + zero.to(hook_kwargs["inputs_embeds"].dtype)
            return hook_args, hook_kwargs

        handle = self.language_model.register_forward_pre_hook(add_zero, with_kwargs=True)
        try:
            return original_forward(self, *args, **kwargs)
        finally:
            handle.remove()

    modeling_gemma4.Gemma4Model.forward = forward
    return True


# ---- merge: KV-shared layers -------------------------------------------------------------------
# The last `num_kv_shared_layers` decoder layers (18 of 42 on E4B) reuse the K/V of an earlier
# layer, so transformers never builds their k_proj / v_proj / k_norm (they sit in
# _keys_to_ignore_on_load_unexpected) and save_pretrained cannot write them. The hub checkpoint
# still ships them, and vLLM 0.20.1 builds k_norm for EVERY layer and refuses a checkpoint that
# lacks one ("Following weights were not initialized from checkpoint"). So every merged SFT /
# distillation checkpoint needs them copied back from the base. They are never read by the
# shared layers and never touched by LoRA, so the base values are exact.
_KV_SHARED_KEY = re.compile(r"\.layers\.(\d+)\.self_attn\.(k_proj|v_proj|k_norm|v_norm)\.weight$")
BACKFILL_SHARD = "model-kv-shared-backfill.safetensors"


def _saved_keys(out_dir: Path) -> tuple[set, dict | None]:
    """Tensor names already in a saved checkpoint dir, plus its index (None if single-file)."""
    from safetensors import safe_open
    index_path = out_dir / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
        return set(index["weight_map"]), index
    keys = set()
    for shard in out_dir.glob("*.safetensors"):
        with safe_open(str(shard), "pt") as f:
            keys.update(f.keys())
    return keys, None


def backfill_kv_shared_tensors(base_model_id: str, out_dir, dtype) -> int:
    """Copy the base checkpoint's KV-shared-layer tensors into a merged checkpoint.

    Writes them to one extra shard and registers it in model.safetensors.index.json (creating the
    index when the save was a single file). Returns the number of tensors added; 0, without
    touching anything, for a model with no KV-shared layers.
    """
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(base_model_id, trust_remote_code=True)
    text_config = getattr(config, "text_config", config)
    n_shared = getattr(text_config, "num_kv_shared_layers", 0) or 0
    if config.model_type != MODEL_TYPE or n_shared == 0:
        return 0
    first_shared = text_config.num_hidden_layers - n_shared

    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import save_file

    out_dir = Path(out_dir)
    base_dir = Path(base_model_id)
    if not base_dir.is_dir():
        base_dir = Path(snapshot_download(base_model_id, allow_patterns=["*.safetensors", "*.json"]))

    have, index = _saved_keys(out_dir)
    extra = {}
    for shard in sorted(base_dir.glob("*.safetensors")):
        with safe_open(str(shard), "pt") as f:
            for key in f.keys():
                match = _KV_SHARED_KEY.search(key)
                if match and int(match.group(1)) >= first_shared and key not in have:
                    extra[key] = f.get_tensor(key).to(dtype).contiguous()
    if not extra:
        return 0

    save_file(extra, str(out_dir / BACKFILL_SHARD), metadata={"format": "pt"})
    if index is None:  # single-file save: build the index so the new shard is not ignored
        index = {"metadata": {}, "weight_map": {k: "model.safetensors" for k in have}}
    index["weight_map"].update({k: BACKFILL_SHARD for k in extra})
    total = index.setdefault("metadata", {}).get("total_size")
    if total is not None:
        index["metadata"]["total_size"] = total + sum(t.numel() * t.element_size() for t in extra.values())
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    return len(extra)
