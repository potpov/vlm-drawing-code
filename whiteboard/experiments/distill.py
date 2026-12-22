"""On-policy distillation with the NEW TRL `DistillationTrainer` (teacher-server design).

Server-mode, 3-GPU layout (driven by launchers/on_policy_distillation.sh):
  * TEACHER  -> external vLLM server (use_teacher_server=True)  => NOT loaded on the training GPU
  * STUDENT generation -> external vLLM server (use_vllm, vllm_mode="server")
  * STUDENT training (bf16 + LoRA) -> this process, where the loss/backward happen

All knobs are plain CLI args so the launcher stays readable. The student starts from an
existing LoRA / checkpoint (`--peft_path`); the teacher is the vanilla base served by vLLM.
"""
import argparse
import functools
import os
import re

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from datasets import Dataset, concatenate_datasets, load_dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForImageTextToText, AutoProcessor

from trl.experimental.distillation import DistillationConfig, DistillationTrainer

from whiteboard.experiments.distillation_metrics import ThinkRateMixin
from whiteboard.paths import output_root


class ThinkRateDistillationTrainer(ThinkRateMixin, DistillationTrainer):
    """Stock trainer + wandb think-content-rate logging on the rollouts."""


def _bool(s):
    return str(s).lower() in {"1", "true", "yes", "y"}


# The drawing tasks carry this as their per-sample `system_prompt` (== GENERAL_SYSTEM_PROMPT in
# dataset/prompts.py). The text/base (alpaca/math) path has no system prompt by default;
# --draw_system_prompt injects this so the reasoning data is conditioned on the same persona.
DRAW_SYSTEM_PROMPT = "You are a drawing assistant."


def parse_args():
    p = argparse.ArgumentParser("On-policy distillation (DistillationTrainer, teacher-server)")
    # models / servers
    p.add_argument("--model", default="Qwen/Qwen3-VL-32B-Thinking")
    p.add_argument("--peft_path", default=None,
                   help="Student LoRA/checkpoint to continue from. Omit to start from a FRESH\n                        LoRA on the base weights -- lora_B is zero-initialised, so step 0 is\n                        mathematically the base model. Used by the base-weights dry run.")
    p.add_argument("--teacher_url", required=True, help="Teacher vLLM server base URL")
    p.add_argument("--vllm_host", default="127.0.0.1", help="Student vLLM server host")
    p.add_argument("--vllm_port", type=int, required=True, help="Student vLLM server port")
    p.add_argument("--vllm_group_port", type=int, default=51216, help="NCCL weight-sync group port (unique per node)")
    p.add_argument("--attn_implementation", default="sdpa")
    # data
    p.add_argument("--draw_paths", default="", help="Comma-separated drawing .json files")
    p.add_argument("--randomize_example", default="false",
                   help="Randomize the format-example coords/length per sample so the model can't "
                        "memorize/copy a fixed example as its answer (true/false)")
    p.add_argument("--include_example", default="true",
                   help="Include the format-answer example in the prompt (true/false). false = drop "
                        "it entirely (matches an SFT init trained without the example).")
    p.add_argument("--base_dataset", default="open-r1/OpenR1-Math-220k",
                   help="HF text-reasoning base (open-r1/OpenR1-Math-220k or Guilherme34/Reasoning-alpaca)")
    p.add_argument("--draw_system_prompt", default="false",
                   help="Inject the drawing system prompt ('You are a drawing assistant.') as the "
                        "system message of the text/base (alpaca/math) samples. true/false (default "
                        "false = keep the dataset's own default, i.e. no system prompt for text). "
                        "Pass a non-boolean string to use it as a custom system prompt verbatim. "
                        "Drawing samples are unaffected — they already carry it from the dataset.")
    p.add_argument("--enable_thinking", default="auto",
                   help="Chat-template enable_thinking for every prompt (teacher and student): "
                        "true / false / auto. auto turns it on only where it changes the rendered "
                        "prompt, i.e. for templates where thinking is opt-in (Gemma 4); Qwen3-VL "
                        "(no switch) and Qwen3.5/3.8 (on by default) render identically and are "
                        "left untouched.")
    p.add_argument("--num_train_samples", type=int, default=167)
    p.add_argument("--draw_samples", type=int, default=167, help="How many of the total come from drawing")
    p.add_argument("--shuffle_seed", type=int, default=42)
    # distillation
    p.add_argument("--lmbda", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--loss_top_k", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--num_generations", type=int, default=1)
    p.add_argument("--max_completion_length", type=int, default=1024)
    p.add_argument("--max_length", type=int, default=2048)
    # trainer
    p.add_argument("--per_device_train_batch_size", type=int, default=1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=128)
    p.add_argument("--learning_rate", type=float, default=1e-5)
    p.add_argument("--num_train_epochs", type=float, default=10)
    p.add_argument("--max_steps", type=int, default=-1)
    p.add_argument("--warmup_ratio", type=float, default=0.0,
                   help="LR warmup fraction. Was hardcoded 0.0; exposed 07-16 to test whether the "
                        "lr8e-5 run's peak-at-ckpt1-then-decay is violent early steps.")
    p.add_argument("--gradient_checkpointing", default="true")
    p.add_argument("--save_steps", type=int, default=25)
    p.add_argument("--save_total_limit", type=int, default=10)
    p.add_argument("--log_completions_steps", type=int, default=5, help="Print rollouts every N optimizer steps")
    p.add_argument("--num_completions_to_print", type=int, default=4, help="How many (prompt, completion) pairs per print")
    p.add_argument("--vllm_sync_frequency", type=int, default=1)
    # logging
    p.add_argument("--run_name", default="OnPolicyDistillServer")
    p.add_argument("--save_dir", default=str(output_root()))
    p.add_argument("--project", default="OnPolicyDistillation")
    p.add_argument("--entity", default=None)
    p.add_argument("--wandb", default="false")
    return p.parse_args()


# --------------------------------------------------------------------------------------
# Dataset -> PROMPT-ONLY chat messages (lmbda=1.0: the student generates the completion).
# --------------------------------------------------------------------------------------
def _random_example_paths(rng):
    """Random but valid <path> demo lines: 1-4 polylines of 2-5 points, coords in [0, 500].
    Used to break the fixed-example shortcut — the model was copying the single static
    `example` (M 10 20 L 30 40 L 50 60 / M 100 100 L 90 90) verbatim as its answer."""
    lines = []
    for _ in range(rng.randint(1, 4)):
        pts = [(rng.randint(0, 500), rng.randint(0, 500)) for _ in range(rng.randint(2, 5))]
        d = "M " + " L ".join(f"{x} {y}" for x, y in pts)
        lines.append(f'<path d="{d}"/>')
    return "\n".join(lines)


def _format_draw(sample, idx=0, randomize_example=False, include_example=True, seed=42):
    import random
    user = (sample.get("user_task") or "") + (sample.get("user_preamble") or "")
    example = (sample.get("example") or "") if include_example else ""
    if example and randomize_example:
        # Keep the instructional prefix ("... <answer> tags:") but swap the demo paths for
        # per-sample random ones so no single coordinate set can be memorized/copied.
        prefix = example.split("<answer>", 1)[0] if "<answer>" in example else "Wrap your answer in <answer> tags:\n"
        rng = random.Random(seed * 100003 + idx)
        example = f"{prefix}<answer>\n{_random_example_paths(rng)}\n</answer>\n"
    if example:
        user += "\n" + example
    return {"messages": [
        {"role": "system", "content": sample.get("system_prompt") or "You are a drawing assistant."},
        {"role": "user", "content": user},
    ]}


def _load_draw(draw_paths, n, seed, randomize_example=False, include_example=True):
    import json
    paths = [p.strip() for p in (draw_paths or "").split(",") if p.strip()]
    if not paths:
        raise ValueError("draw_samples>0 requires --draw_paths=<.json files, comma-separated>")
    rows = []
    for path in paths:
        rows.extend(json.load(open(path)))
    ds = Dataset.from_list(rows).shuffle(seed=seed).select(range(min(n, len(rows))))
    return ds.map(
        _format_draw, with_indices=True,
        fn_kwargs={"randomize_example": randomize_example, "include_example": include_example, "seed": seed},
        remove_columns=ds.column_names,
    )


def _load_text(dataset_id, n, seed, system_prompt=None):
    """Prompt-only loader for general text-reasoning sets.

    Handles both math-style datasets with a `problem` column (open-r1/OpenR1-Math-220k)
    and alpaca-style datasets with `instruction`/`input` columns (Guilherme34/Reasoning-alpaca).

    If `system_prompt` is set, it is prepended as a system turn (otherwise the prompt is the
    bare user question, which is the dataset's default).
    """
    raw = load_dataset(dataset_id, "default", split=f"train[:{n}]").shuffle(seed=seed)
    cols = set(raw.column_names)
    if "problem" in cols:
        def to_prompt(ex):
            return ex["problem"]
    elif "instruction" in cols:
        def to_prompt(ex):
            inp = (ex.get("input") or "").strip()
            text = ex["instruction"] + ("\n" + inp if inp else "")
            # Reasoning-alpaca stores raw chat markup (<|im_start|>system/user ... <|im_end|>)
            # in instruction/input; recover the bare user question so the chat template
            # doesn't get double-wrapped.
            if "<|im_start|>" in text:
                m = re.search(r"<\|im_start\|>user\s*(.*?)(?:<\|im_end\|>|\Z)", text, re.S)
                if m:
                    text = m.group(1).strip()
                else:
                    text = re.sub(r"<\|im_(?:start|end)\|>(?:system|user|assistant|reasoning)?", "", text).strip()
            return text
    else:
        raise ValueError(f"Cannot build prompts from columns {sorted(cols)} of {dataset_id}")

    def to_messages(ex):
        msgs = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": to_prompt(ex)})
        return {"messages": msgs}
    return raw.map(to_messages, remove_columns=raw.column_names)


def build_dataset(a):
    n_draw = a.draw_samples
    n_math = max(0, a.num_train_samples - n_draw)
    randomize_example = str(getattr(a, "randomize_example", "false")).lower() in {"1", "true", "yes", "y"}
    include_example = str(getattr(a, "include_example", "true")).lower() in {"1", "true", "yes", "y"}
    # --draw_system_prompt: "false"/empty -> keep the dataset default (no system turn for text);
    # "true" -> the canonical drawing prompt; any other string -> that string verbatim.
    raw_sp = str(getattr(a, "draw_system_prompt", "false") or "")
    if raw_sp.lower() in {"", "0", "false", "no", "n"}:
        text_system_prompt = None
    elif raw_sp.lower() in {"1", "true", "yes", "y"}:
        text_system_prompt = DRAW_SYSTEM_PROMPT
    else:
        text_system_prompt = raw_sp
    parts = []
    if n_draw > 0:
        parts.append(_load_draw(a.draw_paths, n_draw, a.shuffle_seed,
                                randomize_example=randomize_example, include_example=include_example))
    if n_math > 0:
        parts.append(_load_text(a.base_dataset, n_math, a.shuffle_seed, system_prompt=text_system_prompt))
    if not parts:
        raise ValueError("empty dataset: need draw_samples>0 or num_train_samples>draw_samples")
    return concatenate_datasets(parts).shuffle(seed=a.shuffle_seed) if len(parts) > 1 else parts[0]


def _apply_thinking_mode(tok, mode):
    """Bind enable_thinking onto the tokenizer's chat template, or leave it alone.

    TRL's _DistillationCollator renders every prompt with
    tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) and NO template
    kwargs, and the student vLLM server and the teacher server both consume exactly those prompt
    ids. Binding the kwarg on the tokenizer instance therefore switches teacher and student
    together. That matters for Gemma 4: its template defaults to non-thinking, so without this
    the raw teacher answers directly (P(<|channel>) at the first completion token 0.00 vs 0.98
    with enable_thinking) and the run distils no reasoning at all.
    """
    mode = str(mode).lower()
    if mode in {"1", "true", "yes", "y"}:
        value = True
    elif mode in {"0", "false", "no", "n"}:
        value = False
    else:  # auto: only where the switch changes the prompt
        probe = [{"role": "system", "content": "probe"}, {"role": "user", "content": "probe"}]
        plain = tok.apply_chat_template(probe, tokenize=False, add_generation_prompt=True)
        on = tok.apply_chat_template(probe, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        if plain == on:
            print("[distill] enable_thinking=auto: template thinks by default or has no switch; "
                  "prompts unchanged", flush=True)
            return
        value = True
    tok.apply_chat_template = functools.partial(tok.apply_chat_template, enable_thinking=value)
    print(f"[distill] chat template rendered with enable_thinking={value}", flush=True)


def _load_student(model_path, peft_path, attn, grad_ckpt):
    # Resolve the model class from the CONFIG, not from a hardcoded family. This mirrors
    # the fix already made in on_policy_distillation.py:_load_model -- but THIS is the
    # script the launcher actually runs (`experiments/distillation_server.py`), so pinning
    # Qwen3VLForConditionalGeneration here crashed any non-Qwen3-VL student on
    # from_pretrained: that class does not accept a Qwen3_5Config.
    # AutoModelForImageTextToText maps Qwen3-VL-* -> Qwen3VLForConditionalGeneration
    # (unchanged for every existing run) and Qwen3.8-* -> Qwen3_5ForConditionalGeneration.
    #
    # SAME CROSS-FAMILY CAVEAT as the other loader: this unblocks LOADING only. With
    # use_teacher_server=True the teacher model is None, so TRL's
    # _raise_if_local_teacher_tokenizer_mismatch() never fires; the server is sent the
    # STUDENT's ids to score, and a 248k-vocab student against a 152k-vocab teacher is
    # silent garbage. Keep teacher and student in the same family.
    kwargs = dict(attn_implementation=attn, trust_remote_code=True, low_cpu_mem_usage=True)
    try:
        student = AutoModelForImageTextToText.from_pretrained(model_path, dtype=torch.bfloat16, **kwargs)
    except TypeError:
        student = AutoModelForImageTextToText.from_pretrained(model_path, torch_dtype=torch.bfloat16, **kwargs)
    student.config.use_cache = False
    if grad_ckpt:
        student.enable_input_require_grads()  # bf16 + LoRA + grad checkpointing needs this
    if peft_path:
        return PeftModel.from_pretrained(student, peft_path, is_trainable=True)

    # No adapter given -> fresh LoRA on the base weights. Same shape as the SFT recipe
    # (pretraining.sh: r16 / alpha16 / all-linear), so a dry run exercises exactly the
    # module set a real distillation will train. PEFT zero-initialises lora_B, so the
    # wrapped model is numerically identical to the base model at step 0 -- which is the
    # point: it smoke-tests the whole path (teacher server, student server, weight sync,
    # JSD loss) without needing an SFT checkpoint to exist yet.
    print("[distill] no --peft_path: initialising a FRESH LoRA on the base weights")
    return get_peft_model(student, LoraConfig(
        r=16, lora_alpha=16, lora_dropout=0.05,
        target_modules="all-linear", modules_to_save=None, task_type="CAUSAL_LM",
    ))


def main():
    a = parse_args()
    grad_ckpt = _bool(a.gradient_checkpointing)
    out_dir = os.path.join(a.save_dir, a.project, a.run_name)

    if _bool(a.wandb):
        os.environ.setdefault("WANDB_PROJECT", a.project)
        os.environ.setdefault("WANDB_ENTITY", a.entity)

    # Single training GPU, no DeepSpeed (see launcher): plain bf16 + LoRA + gradient checkpointing.
    args = DistillationConfig(
        output_dir=out_dir,
        run_name=a.run_name,
        # distillation
        lmbda=a.lmbda,
        beta=a.beta,
        loss_top_k=a.loss_top_k,
        reverse_kl_top_1_mode="sampled",
        temperature=a.temperature,
        top_p=a.top_p,
        num_generations=a.num_generations,
        max_completion_length=a.max_completion_length,
        max_length=a.max_length,
        # teacher on its own vLLM server (no local teacher)
        use_teacher_server=True,
        teacher_model_server_url=a.teacher_url,
        # student generation on its own vLLM server
        use_vllm=True,
        vllm_mode="server",
        vllm_server_host=a.vllm_host,
        vllm_server_port=a.vllm_port,
        vllm_group_port=a.vllm_group_port,
        vllm_sync_frequency=a.vllm_sync_frequency,
        vllm_server_timeout=1200.0,
        # trainer
        per_device_train_batch_size=a.per_device_train_batch_size,
        gradient_accumulation_steps=a.gradient_accumulation_steps,
        learning_rate=a.learning_rate,
        num_train_epochs=a.num_train_epochs,
        max_steps=a.max_steps,
        lr_scheduler_type="cosine",
        warmup_ratio=a.warmup_ratio,
        max_grad_norm=0.3,
        optim="adamw_torch_fused",
        bf16=True,
        gradient_checkpointing=grad_ckpt,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1,
        save_strategy="steps",
        save_steps=a.save_steps,
        save_total_limit=a.save_total_limit,
        eval_strategy="no",
        report_to="wandb" if _bool(a.wandb) else "none",
        log_completions=True,
        log_completions_steps=a.log_completions_steps,
        num_completions_to_print=a.num_completions_to_print,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        dataloader_drop_last=True,
        ddp_timeout=14400,
    )

    proc = AutoProcessor.from_pretrained(a.model, trust_remote_code=True)
    tok = getattr(proc, "tokenizer", proc)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    _apply_thinking_mode(tok, a.enable_thinking)

    print(f"Student: {a.model} (bf16) + LoRA {a.peft_path}", flush=True)
    student = _load_student(a.model, a.peft_path, a.attn_implementation, grad_ckpt)

    train_ds = build_dataset(a)
    print(f"Train: {len(train_ds)} prompt-only samples (draw≈{a.draw_samples}, "
          f"math≈{max(0, a.num_train_samples - a.draw_samples)})", flush=True)

    trainer = ThinkRateDistillationTrainer(
        model=student,
        teacher_model=None,        # teacher lives on the vLLM server (use_teacher_server=True)
        args=args,
        train_dataset=train_ds,
        processing_class=tok,
    )

    print("Starting DistillationTrainer.train()", flush=True)
    trainer.train()
    trainer.save_model(out_dir)
    print("Training complete.", flush=True)


if __name__ == "__main__":
    main()
