"""Model families a pre-tokenized training tree can be built for.

A tree lives at <root>/<model_class>/<task folder>/ and is only usable by the tokenizer and
processor that built it: the tokenised_<split>/*.pt samples hold token ids and pixel tensors, and
two families' ids mean different tokens without any error being raised (Qwen3-VL is vocab 151,936,
Qwen3.8 248,320, Gemma 4 262,144). Hence one directory, and one entry here, per model_class.

  processor        HF id whose processor (tokenizer + image processor + chat template) builds the tree.
  template_kwargs  extra apply_chat_template kwargs, used for BOTH the prompt-only and the full-turn
                   render (see dataset_utils.pre_tokenize_as_chat).
  qwen_vision      extract images with qwen_vl_utils.process_vision_info, which also applies Qwen's
                   smart_resize to the 28-px grid. Every Qwen tree was built that way. Other
                   processors do their own resize, and vLLM never applies the Qwen one at inference.
  extra_keys       processor outputs stored in each sample on top of the common ones.
  pixel_dtype      storage dtype for pixel_values (None = as returned by the processor).
  processor_kwargs extra AutoProcessor.from_pretrained kwargs, e.g. Gemma 4's image-token budget
                   (max_soft_tokens). They change the stored pixels, hence a family of their own.

To add a family: add an entry, run dataset/main.py (or dataset/retokenize.py) with
--model_class <name>, and point the training yaml's {model_class} at it.
"""
from dataclasses import dataclass, field, replace

import torch


@dataclass(frozen=True)
class ModelFamily:
    processor: str
    template_kwargs: dict = field(default_factory=dict)
    qwen_vision: bool = True
    extra_keys: tuple = ()
    pixel_dtype: torch.dtype | None = None
    processor_kwargs: dict = field(default_factory=dict)


MODEL_FAMILIES = {
    "Qwen3-VL-Instruct": ModelFamily("Qwen/Qwen3-VL-32B-Instruct"),
    "Qwen2.5-VL-Instruct": ModelFamily("Qwen/Qwen2.5-VL-72B-Instruct"),
    # Qwen3.8-27B (also the Qwen3.5-27B tree: same ids, see launchers/pretraining.sh case 43).
    # AutoProcessor returns a Qwen3VLProcessor here, the same class Qwen3-VL uses. Without
    # enable_thinking=False the generation prompt ("<think>\n") is not a token prefix of the full
    # turn ("<think>\n\n</think>..." merges "\n\n" into one token) and every sample would fail the
    # label-mask assertion in pre_tokenize_as_chat.
    "Qwen3.8": ModelFamily("Qwen/Qwen3.8-27B", template_kwargs={"enable_thinking": False}),
    # Gemma 4 (gemma4_utils.py has the rest of the Gemma 4 support).
    #   enable_thinking=False is the template default, passed explicitly so the bare-<answer>
    #     target convention is visible: no <|think|> in the system turn, exactly like the Qwen trees.
    #   image_position_ids: the per-patch (x, y) grid, (-1, -1) for padding patches. The vision
    #     tower crashes without it and it cannot be rebuilt from the stored pixels.
    #   pixel_values are k/255 in [0, 1] (no normalisation) and the model casts them to its bf16
    #     weight dtype before the first layer, so bf16 storage is lossless for training and halves
    #     the tree (~7.7 MB -> ~3.9 MB per image sample).
    "Gemma4": ModelFamily(
        "google/gemma-4-E4B-it",
        template_kwargs={"enable_thinking": False},
        qwen_vision=False,
        extra_keys=("image_position_ids",),
        pixel_dtype=torch.bfloat16,
    ),
}
# Gemma 4 at a 4x image-token budget (2026-10-17, docs/analysis/gemma4_curve_failure.md): the "Gemma4"
# family with the image processor's max_soft_tokens raised from 280 to 1120, so a 504-px canvas becomes
# 1089 soft tokens instead of 256 (~15 px of canvas per token instead of ~32). Its own tree,
# training_tasks_augmented/Gemma4_soft1120/, holds the same samples re-tokenized from the
# Qwen3-VL-Instruct raw samples (launchers/generate_data.sh case 24, MODEL_CLASS=Gemma4_soft1120). The
# budget then travels with every SFT checkpoint trained on it, but not yet through distillation
# (gemma4_utils.py, "image-token budget").
MODEL_FAMILIES["Gemma4_soft1120"] = replace(MODEL_FAMILIES["Gemma4"], processor_kwargs={"max_soft_tokens": 1120})


def get_model_family(model_class: str) -> ModelFamily:
    try:
        return MODEL_FAMILIES[model_class]
    except KeyError:
        raise ValueError(
            f"No model family '{model_class}'. Known: {sorted(MODEL_FAMILIES)} "
            "(add one to dataset/model_families.py)"
        ) from None
