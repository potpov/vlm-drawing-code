import json
import os
from functools import lru_cache
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from io import BytesIO
from pathlib import Path
import torch
from transformers import BitsAndBytesConfig
from PIL import Image
from tqdm import tqdm

from vlm_drawing.gemma4_utils import (
    REASONING_DELIMITERS as GEMMA4_REASONING_DELIMITERS,
    REASONING_LABEL as GEMMA4_REASONING_LABEL,
    vllm_mm_processor_kwargs as gemma4_vllm_mm_processor_kwargs,
)
from vlm_drawing.utils import (
    ask_claude_chat,
    ask_gemini_chat,
    ask_gpt_chat,
    inference_qwen,
    load_start_model,
    parse_markup,
    prepare_data_qwen,
)

# Concurrency for the NATIVE OpenAI / Anthropic routes. Same default as the gateway: 6 is what
# SVG-metrics sustains without 429s, and our own account's limits are no tighter than MIT's.
# Lower it with XL_API_WORKERS if a run starts collecting rate-limit retries.
NATIVE_API_WORKERS = int(os.getenv("XL_API_WORKERS", "6"))
# Gemini is a separate pool: Google's free tier is rate-limited far below OpenAI/Anthropic, so a
# 6-wide pool collects 429s on a free key. Raise it on a paid key with GEMINI_API_WORKERS.
GEMINI_WORKERS = int(os.getenv("GEMINI_API_WORKERS", "4"))
# Reasoning control for the native Gemini route. "low" is the FLOOR on Pro and Gemini-4 models
# (there is no off); "minimal" exists on the flash / flash-lite tiers. This is the knob that
# decides what a Gemini row costs -- see the note on ask_gemini_chat in utils.py.
GEMINI_THINKING_LEVEL = os.environ.get("BENCH_GEMINI_THINKING_LEVEL", "").strip() or "low"

GENERAL_MAX_TOKENS = 6000
# Both budgets are env-overridable, defaulting to the historical values so every
# existing run is byte-identical unless a run opts in. The knob exists because the
# 12k/4k split was tuned on Qwen3-VL: a family that reasons longer (GLM-4.6V-Flash
# pinned 62/64 smoke predictions at exactly 12,001 think tokens, i.e. vLLM forced
# `</think>` mid-thought on 97% of them) is measured on truncated reasoning, and
# scores 0 for what looks like inability. Raise BOTH when adding such a family --
# MIN_MODEL_LEN below tracks them, so the context window follows automatically.
# A run using non-default budgets is NOT comparable to the published numbers.
def _env_budget(name, default):
    """int(env) or `default`. Must tolerate the EMPTY STRING: the launcher forwards
    every BENCH_* knob unconditionally as `NAME='${NAME:-}'`, so an unset knob
    arrives as "" rather than absent, and a bare int("") would crash every run."""
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


THINKING_BUDGET = _env_budget("BENCH_THINKING_BUDGET", 12000)
ANSWER_BUDGET = _env_budget("BENCH_ANSWER_BUDGET", 4000)
INPUT_BUDGET = 4096       # tokens reserved for the prompt (system + task + up to 2 images).
                          # Measured benchmark inputs top out at ~1k tokens (small canvases),
                          # so 4k is a comfortable ~4x margin.
# A thinking generation costs up to THINKING_BUDGET + ANSWER_BUDGET output tokens, and the prompt
# shares the same context window, so max_model_len MUST hold input + think + answer. The old
# benchmark used 16000 == THINKING + ANSWER, i.e. ZERO input head-room: the window filled before
# the answer completed (final answer clipped), and a prompt larger than the answer slack would stop
# generation before the forced </think> could even fire. _load_vllm_offline_backend raises
# max_model_len to this floor for thinking models.
MIN_MODEL_LEN = INPUT_BUDGET + THINKING_BUDGET + ANSWER_BUDGET  # 20096
MAX_TOKENS_WINDOW = (256, 4096)
LOCAL_QWEN_MODEL = "Qwen/Qwen3-VL-32B-Instruct"


# ─── Open-weight baseline registry (cross-family final sweep, 2026-08-27) ───
# Per-family facts the harness cannot read off a model name. Both fields are
# silent footguns rather than conveniences:
#
#   thinking — `_resolve_is_thinking` below is a NAME heuristic, so anything
#     that is not Qwen3-VL-*-{Thinking,Instruct} falls through to INSTRUCT mode:
#     no ReasoningConfig and max_tokens=GENERAL_MAX_TOKENS (6000). A model whose
#     chat template PREFILLS `<think>` (verified for Qwen3.8) then burns the whole
#     6k budget inside the reasoning block and never emits an <answer> — which
#     reads as "this model cannot draw" rather than as a harness misconfiguration.
#
#   dtype — the historical default is float16 and every Qwen3-VL number logged so
#     far used it, so that family keeps it for continuity. Other families do not
#     get that choice: Gemma-3 overflows in float16 (its activations exceed fp16
#     range) and Molmo ships float32 weights. They run in their native bfloat16.
#
# `system_mode="merge"` marks a family whose chat template REJECTS a system turn
# (the vLLM path always emits one). Verified per model against the cached chat
# templates rather than assumed — notably Gemma-3 DOES accept a system turn, so it
# is not listed here even though utils.py's HF-path `no_system_models` names it.
#
# Matching is by substring against the lowercased model id, first match wins, so
# one entry covers every size in a family. `thinking: None` = defer to the name
# heuristic (that is what Qwen3-VL needs — the family has both variants).
# ChatML loop for the ORIGINAL-format InternVL3 release (OpenGVLab/InternVL3-*,
# no `-hf` suffix). Byte-for-byte the model's own template minus its system
# fast-path, which does a bare `'...' + messages[0]['content'] + '...'` with no
# `is string` guard and so raises `TypeError: can only concatenate str (not
# "list") to str` on our list-of-parts system turn — at prompt render, AFTER the
# weights load, which is why three benchmark runs read as
# model failures. The body loop below is already list-aware and is what the
# model ships; it is also character-identical to InternVL3.5-8B's whole template
# (which is why 3.5 runs clean on "openai"), and for a plain-string system turn
# it renders exactly what the original template renders, so nothing is lost.
_INTERNVL_CHATML_TEMPLATE = (
    "{% for message in messages %}"
    "{{'<|im_start|>' + message['role'] + '\n'}}"
    "{% if message['content'] is string %}{{ message['content'] }}"
    "{% else %}{% for content in message['content'] %}"
    "{% if content['type'] == 'image' %}{{ '<image>\n' }}"
    "{% elif content['type'] == 'video' %}{{ '<video>\n' }}"
    "{% elif content['type'] == 'text' %}{{ content['text'] }}"
    "{% endif %}{% endfor %}{% endif %}"
    "{{'<|im_end|>\n'}}{% endfor %}"
    "{% if add_generation_prompt %}{{'<|im_start|>assistant\n' }}{% endif %}"
)


# Shared by every GLM-4.x-V entry below; see the long note on the GLM block.
#
# `sampling` is the VENDOR'S OWN recommended decoding, copied verbatim from the
# GLM-4.6V-Flash model card ("To reproduce our leaderboard results, we recommend the
# following decoding parameters: top_p 0.6 / top_k 2 / temperature 0.8 /
# repetition_penalty 1.1") and consistent with the shipped generation_config.json,
# which sets `do_sample: true` with the same top_p/top_k/temperature. It is applied as
# ONE UNIT because that is how it was tuned; the four parameters are not independent
# knobs. See _resolve_model_sampling for how it replaces the harness greedy default.
_GLM_DEGEN_FIX = {
    "strip_tokens": ["<|begin_of_box|>", "<|end_of_box|>"],
    "sampling": {"temperature": 0.8, "top_p": 0.6, "top_k": 2, "repetition_penalty": 1.1},
    "stop": ["</answer>"],
}

# Shared by every Gemma 4 size (E2B / E4B / 26B-A4B / 31B); see the note on its entry.
#
# Gemma 4 does not think unless the chat template is rendered with `enable_thinking=True`
# (default false), which injects `<|think|>` at the top of the system turn. It then
# answers as `<|channel>thought\n…reasoning…<channel|>final answer`. The two delimiters
# are SINGLE SPECIAL tokens (ids 100 / 101), so three things follow:
#   reasoning_delimiters  — ReasoningConfig must be built on them, not on <think>, or the
#                           thinking budget never starts counting and is never enforced.
#   skip_special_tokens   — False, or vLLM drops both delimiters from the text and the
#                           reasoning runs straight into the answer with no boundary
#                           (verified offline: "thought\nI should …<answer>…").
#   reasoning_label       — the "thought\n" role label right after `<|channel>`; it is
#                           structural, not reasoning (vLLM's Gemma4ReasoningParser strips
#                           it too).
# _normalize_reasoning_delimiters then rewrites the block to `<think>\n…</think>`, so
# parse_markup, _has_reasoning and every downstream script see the Qwen shape unchanged.
_GEMMA4_THINKING = {
    "chat_template_kwargs": {"enable_thinking": True},
    "reasoning_delimiters": GEMMA4_REASONING_DELIMITERS,
    "reasoning_label": GEMMA4_REASONING_LABEL,
    "skip_special_tokens": False,
}

_MODEL_SPECS = [
    ("qwen3-vl",        {"thinking": None,  "dtype": "float16"}),
    ("qwen3.8",         {"thinking": True,  "dtype": "bfloat16"}),
    # OUR OWN Qwen3.8-derived checkpoints. A merged run dir is named e.g.
    # "Qwen38_27B_LoRA_augReasonV3_0902/merged/checkpoint-N" -- no dot -- so it matches
    # NEITHER "qwen3.8" NOR "qwen3-vl" and used to fall through to the historical
    # float16 default on a bf16-native model. dtype is the whole point of this entry.
    # `thinking: None` deliberately: unlike the raw model, our SFT data is tokenized
    # with enable_thinking=False and supervises a BARE <answer>, so the fine-tuned
    # model is an instruct-style emitter -- let the name/source_adapter_config path
    # decide (it resolves False) instead of forcing the base model's True.
    ("qwen38",          {"thinking": None,  "dtype": "bfloat16"}),
    # Qwen3.5 — the family 3.8 borrows its architecture from (`Qwen3_5ForConditionalGeneration`,
    # released 2026-02-24 vs 3.8's 2026-08-05). The two 27B configs differ only in cosmetics, so
    # 3.8's runtime clearance carries over unchanged: TP4 divides (q24/kv4, linear 48/16), bf16
    # native, 51.7 GiB of weights. Thinking for exactly the reason 3.8 is — its chat template ends
    # the generation prompt with a prefilled `<think>\n` unless `enable_thinking=false`, which we
    # never pass — so left to the name heuristic it would run INSTRUCT and burn the 6k budget
    # inside an unterminated reasoning block. Unlike 3.8 it injects NO reasoning-effort preamble
    # into the system turn, so it sees our system prompt verbatim: this row is comparable to the
    # Qwen3-VL ones without 3.8's caveat. A future SFT of it needs a dotless ("qwen35", ...) twin.
    ("qwen3.5",         {"thinking": True,  "dtype": "bfloat16"}),
    # OUR OWN Qwen3.5-derived checkpoints — the dotless twin the entry above calls for.
    # A merged run dir is named "Qwen35_27B_LoRA_augReasonV3_0907/merged/checkpoint-N", which
    # contains neither "qwen3.5" (the dot is gone) nor "qwen3-vl", so without this row it would
    # fall through to the historical float16 default on bf16-native weights. Mirrors the
    # ("qwen38", ...) row exactly, and for the same two reasons:
    #   dtype bfloat16 — the merge writes bf16.
    #   thinking None  — deliberately NOT the raw model's True. Our SFT data is tokenized with
    #                    enable_thinking=False and supervises a BARE <answer>, so the fine-tuned
    #                    model is an instruct-style emitter; let the name/source_adapter_config
    #                    path decide (it resolves False).
    # No collision with the row above in either direction: "qwen/qwen3.5-27b" does not contain
    # "qwen35", and "qwen35_27b_..." does not contain "qwen3.5".
    ("qwen35",          {"thinking": None,  "dtype": "bfloat16"}),
    ("qwen2.5-vl",      {"thinking": False, "dtype": "bfloat16"}),
    ("qwen2-vl",        {"thinking": False, "dtype": "bfloat16"}),
    # InternVL3.5 post-trains a reasoning mode and emits <think> UNPROMPTED — its chat
    # template does not prefill the tag, so nothing in the prompt reveals this. Measured
    # in a smoke run: 77/77 predictions opened <think>, 0 ever closed it, every one
    # burning the full 6000-token instruct budget inside the reasoning block => 0 parseable
    # answers on every task. Must precede the generic "internvl" entry (first match wins);
    # plain InternVL3 (the *-hf ids) is genuinely non-thinking.
    ("internvl3_5",     {"thinking": True,  "dtype": "bfloat16"}),
    ("internvl3.5",     {"thinking": True,  "dtype": "bfloat16"}),
    # The ORIGINAL-format InternVL3 release (no `-hf`) needs a chat-template override,
    # NOT a content-format one. `content_format: "auto"` was tried first, on
    # the theory that the template wanted flat strings; vLLM read the template, correctly
    # answered "openai", and the render crashed exactly as before. The template is in fact
    # list-aware everywhere EXCEPT its system fast-path -- see _INTERNVL_CHATML_TEMPLATE.
    # So: keep the default "openai" content format (what the body loop and every other
    # model want) and swap in the guard-free loop. Scoped to this entry on purpose --
    # InternVL3.5 above matches first and keeps the model's own template, which is fine.
    ("internvl",        {"thinking": False, "dtype": "bfloat16",
                         "chat_template": _INTERNVL_CHATML_TEMPLATE}),
    # GLM-4.x-V (zai-org). Thinks by DEFAULT and the name never says so: the chat
    # template appends `/nothink` and prefills `<think></think>` only when
    # `enable_thinking` is explicitly false, and we never pass it — so left to the
    # name heuristic these land in INSTRUCT mode and burn the 6000-token budget
    # inside an unterminated reasoning block, exactly like InternVL3.5 did.
    # Verified offline against the shipped `chat_template.jinja` (2026-09-01):
    # emits LITERAL `<think>`/`</think>` (so our ReasoningConfig applies unchanged),
    # accepts a real system turn, and is list-of-parts aware -> no `system_mode`
    # and no `chat_template` override needed.
    # Matched on the thinking variants only — `GLM-4.1V-9B-Base` is NOT one.
    #
    # WHY THIS FAMILY NEEDS A `sampling` ENTRY (settled 2026-09-02 over four smokes).
    # GLM-4.6V-Flash scored 0.0 on every metric of every task in the first three, and
    # again in the fourth. The cause is NOT the SVG parser, the format example
    # (verified present in the rendered prompt), or the `<|begin_of_box|>` tokens — the
    # first diagnosis blamed those and was WRONG: stripping them offline over all 96
    # stored predictions recovered exactly ZERO extra parses (2 -> 2 of 32).
    #
    # The model degenerates while REASONING, and it starts almost immediately. Its think
    # block collapses into a repetition attractor within ~100 characters — one prediction
    # stutters the object name itself ("lollipop" as a run of repeated glyphs) and then
    # cycles a single clause to the token cap. That is the textbook signature of greedy
    # decoding on a model that ships `do_sample: true`. It also explains the previously
    # recorded 62/64 predictions pinned at exactly 12,001 think tokens: thinking never
    # terminated on its own, vLLM force-closed `</think>`, and the garbage answer was
    # downstream of a model that had already collapsed. The answer-side corruption
    # (`d="` never closed in 13/16 predictions, a median of ONE clean M/L pair) is a
    # SYMPTOM of that, not an independent bug.
    #
    # The fourth smoke also proved what does NOT work: `repetition_penalty=1.1` alone, while still
    # greedy, does not stop the loop forming, and vLLM's `repetition_detection` fires on
    # the THINK loop and ends the request before any answer at all (killed inside
    # `<think>` 0/32 -> 27/32, `<answer>` emitted 26/32 -> 5/32). Do not re-add detection
    # here: for a thinking model it truncates reasoning rather than salvaging it.
    #
    # So the fix is to stop running it off-distribution: use the vendor's four recommended
    # parameters together (_GLM_DEGEN_FIX above). `strip_tokens` is retained as HYGIENE
    # ONLY — explicitly not the fix.
    #
    # COMPARABILITY: this makes GLM the one SAMPLED row in an otherwise greedy table.
    # That is unavoidable and honest — greedy produces no parseable output at all for
    # this model, so there is no greedy number to report. Label the row as sampled.
    ("glm-4.1v-9b-thinking", {"thinking": True, "dtype": "bfloat16", **_GLM_DEGEN_FIX}),
    ("glm-4.5v",        {"thinking": True,  "dtype": "bfloat16", **_GLM_DEGEN_FIX}),
    ("glm-4.6v",        {"thinking": True,  "dtype": "bfloat16", **_GLM_DEGEN_FIX}),
    ("molmo",           {"thinking": False, "dtype": "bfloat16", "system_mode": "merge"}),
    ("llava",           {"thinking": False, "dtype": "float16"}),
    ("gemma-3",         {"thinking": False, "dtype": "bfloat16"}),
    # Gemma 4 (2026). Unlike Gemma-3 it has a reasoning mode, but it is OPT-IN through
    # the chat template (see _GEMMA4_THINKING), so this row is run THINKING to sit beside
    # the other reasoning baselines. Template verified offline (2026-10-09) against
    # google/gemma-4-E4B-it: accepts our list-of-parts system turn, renders image parts as
    # `<|image|>`. Decoding stays at the harness default (greedy): the shipped
    # generation_config asks for sampling (T 1.0 / top_p 0.95 / top_k 64), but GLM is the
    # only family where greedy was MEASURED to fail; add a `sampling` entry here only if a
    # Gemma 4 run shows the same degeneration.
    # Needle is "gemma-4-" (not "gemma-4") so the Gemma-3-based google/medgemma-4b-it does
    # not match; every Gemma 4 id (E2B/E4B/12B/26B-A4B/31B) carries the dash.
    ("gemma-4-",        {"thinking": True,  "dtype": "bfloat16", **_GEMMA4_THINKING}),
    # OUR OWN Gemma 4 checkpoints -- the dashless twin, mirroring qwen38 / qwen35. A merged run dir
    # (Gemma4_E4B_LoRA_*/merged/checkpoint-N, DistillSrv_sweep_gemma4*_.../merged/checkpoint-N)
    # contains no "gemma-4-", and without this row it would fall through to float16, <think>
    # delimiters and stripped special tokens. RUN NAMES MUST CARRY "gemma4" AND NEVER "gemma-4-":
    # the dashed needle is the RAW model's row and would force thinking on.
    #   thinking None -> resolves False (the source_adapter_config base google/gemma-4-E4B-it says
    #     neither thinking nor instruct), so enable_thinking=False: exactly how the SFT data is
    #     rendered (bare <answer>, no <|think|>). Right for SFT checkpoints.
    #   Distilled checkpoints were trained on enable_thinking=True prompts (distillation_server.py
    #     --enable_thinking auto), so benchmark them with BENCH_IS_THINKING=1: that switches on
    #     <|think|>, the 12k budget on <|channel>/<channel|> and the <think> normalisation.
    ("gemma4",          {"thinking": None,  "dtype": "bfloat16", **_GEMMA4_THINKING}),
    ("pixtral",         {"thinking": False, "dtype": "bfloat16"}),
    ("phi-3.5-vision",  {"thinking": False, "dtype": "bfloat16", "system_mode": "merge"}),
]


@lru_cache(maxsize=64)
def _declared_family(model_name: str) -> str | None:
    """The `drawing_model_family` a checkpoint declares in its own config.json, if any.

    The registry below matches SUBSTRINGS of the model name, which is fragile: a checkpoint
    whose directory or Hub id happens not to contain the family needle falls through to the
    defaults silently, and a wrong dtype or thinking mode does not raise -- it just produces
    bad numbers. A checkpoint can therefore name its family explicitly, and that wins.

    Add it to any checkpoint of your own with:
        {"drawing_model_family": "qwen3-vl", ...}
    using one of the needles in _MODEL_SPECS.
    """
    import json as _json

    def _read(cfg):
        # whiteboard_model_family was the key's name before the rename; checkpoints published
        # with it still resolve, so an older config.json does not silently lose its family.
        return cfg.get("drawing_model_family") or cfg.get("whiteboard_model_family")

    try:                                            # local directory
        cfg_path = os.path.join(model_name, "config.json")
        if os.path.isfile(cfg_path):
            with open(cfg_path) as fh:
                return _read(_json.load(fh))
        from huggingface_hub import hf_hub_download   # Hub id
        with open(hf_hub_download(model_name, "config.json")) as fh:
            return _read(_json.load(fh))
    except Exception:
        return None                                  # offline, private, or not a checkpoint


def _model_spec(model_name: str) -> dict:
    """Registry entry for `model_name`, or {} when the family is unknown.

    An explicit `drawing_model_family` in the checkpoint's config.json is preferred over
    matching the name, because the name is a guess and the declaration is not.
    """
    declared = _declared_family(model_name)
    if declared:
        for needle, spec in _MODEL_SPECS:
            if needle == declared.lower():
                return spec
        print(f"[warn] {model_name} declares drawing_model_family={declared!r}, which is not "
              f"a key in _MODEL_SPECS; falling back to matching the name.", flush=True)

    lowered = (model_name or "").lower()
    for needle, spec in _MODEL_SPECS:
        if needle in lowered:
            return spec
    return {}


def _resolve_dtype(model_name: str, default: str = "float16") -> str:
    """vLLM dtype for `model_name`. BENCH_DTYPE overrides everything (escape hatch
    for a model whose family entry is wrong or missing); otherwise the registry
    decides; otherwise the historical float16 default stands."""
    env = os.environ.get("BENCH_DTYPE")
    if env:
        return env
    return _model_spec(model_name).get("dtype", default)


def _resolve_content_format(model_name: str) -> str:
    """How `llm.chat` should hand message content to the chat template: "openai"
    (list of typed parts — our default, what every Qwen/Gemma/LLaVA template wants),
    "string" (one flat string with the image placeholder), or "auto" (let vLLM read
    the template and decide). BENCH_CONTENT_FORMAT overrides, like BENCH_DTYPE."""
    env = os.environ.get("BENCH_CONTENT_FORMAT")
    if env:
        return env
    return _model_spec(model_name).get("content_format", "openai")


def _resolve_chat_template(model_name: str) -> str | None:
    """Chat template to hand `llm.chat`, or None to use the model's own.

    Only set for families whose shipped template cannot render our message shape
    (see _INTERNVL_CHATML_TEMPLATE). BENCH_CHAT_TEMPLATE overrides, like BENCH_DTYPE:
    a path to a .jinja file if it exists on disk, otherwise the literal template.
    """
    env = os.environ.get("BENCH_CHAT_TEMPLATE")
    if env:
        return open(env).read() if os.path.isfile(env) else env
    return _model_spec(model_name).get("chat_template")


def _resolve_system_mode(model_name: str) -> str:
    """"system" (a real system turn) or "merge" (prepend it to the first user
    message) — for the families whose chat template has no system role."""
    return _model_spec(model_name).get("system_mode", "system")


def _resolve_model_sampling(model_name: str) -> dict:
    """The vendor's own required decoding parameters for `model_name`, or {}.

    Set ONLY for a family whose model card / generation_config says it must be sampled
    (`do_sample: true` plus specific values). For such a model our greedy default is not
    a neutral choice but an OFF-DISTRIBUTION one: GLM-4.6V-Flash run greedy collapses
    into a repetition loop within ~100 characters of starting to think
    (`\u68d2\u68d2\u68d2\u68d2\u68d2...` stuttering the object name, then one clause cycling to the
    token cap), which scores 0 and reads as "this model cannot draw".

    Returned as one dict and applied as one unit — these values were tuned together and
    picking a subset is what produced three failed smokes: one used none of them,
    one set temperature+top_p but left top_k and repetition_penalty at vLLM defaults,
    and one set repetition_penalty but stayed greedy. BENCH_IGNORE_MODEL_SAMPLING=1
    restores plain greedy for a controlled pre-fix reproduction."""
    if os.environ.get("BENCH_IGNORE_MODEL_SAMPLING") == "1":
        return {}
    return _model_spec(model_name).get("sampling", {})


def _resolve_repetition_penalty(model_name: str) -> float | None:
    """vLLM `repetition_penalty` for `model_name`, or None to leave it at vLLM's
    default of 1.0 (no penalty) — which is what every historical benchmark ran with,
    so an unlisted family is byte-identical to before.

    Only set for a family MEASURED to degenerate into unbounded repetition (see the
    GLM block in _MODEL_SPECS). Deliberately not global: SVG coordinate streams
    legitimately repeat numbers, so penalising repetition across the board would
    distort our own models' geometry. BENCH_REPETITION_PENALTY overrides, like
    BENCH_DTYPE; pass "1.0" to disable it for a family that has one, e.g. to
    reproduce a pre-fix number."""
    env = os.environ.get("BENCH_REPETITION_PENALTY", "").strip()
    if env:
        return float(env)
    return _model_spec(model_name).get("repetition_penalty")


def _resolve_stop(model_name: str) -> list[str] | None:
    """Extra stop strings for `model_name`, or None for vLLM's default (EOS only).

    Used to cap a runaway generation at the point its answer is already complete.
    `include_stop_str_in_output=True` is set alongside this so the stop string
    SURVIVES in the output — dropping a `</answer>` would hand the parser an
    unterminated tag and turn a good prediction into a format error.

    THE HAZARD, and why it is safe for GLM: vLLM applies `stop` to the WHOLE output
    stream, reasoning block included, so a model that drafts a full `<answer>…</answer>`
    inside `<think>` would be cut off mid-reasoning and lose its real answer. That is not
    hypothetical — our own augPlaceTok checkpoints do exactly that. It was checked rather
    than assumed before enabling it here: across all 96 predictions of the three GLM
    smokes, `</answer>` appears inside the reasoning block ZERO times (a bare `<answer>`
    appears 1-3 times per run, never closed). Re-check this before adding `stop` to any
    other family."""
    return _model_spec(model_name).get("stop")


def _strip_special_tokens(text: str, model_name: str) -> str:
    """Remove a family's own special tokens when they come back as LITERAL TEXT.

    GLM emits `<|begin_of_box|>`/`<|end_of_box|>` around its final answer; they are
    not part of the SVG and they collide with the `<answer>` wrapper we ask for.
    Stripping is cosmetic — it recovers no parses on its own (verified offline on the
    stored predictions: 2 -> 2 of 32) — but it keeps the stored
    predictions and the `<answer>` count honest for the next person reading them."""
    for tok in _model_spec(model_name).get("strip_tokens", ()):
        text = text.replace(tok, "")
    return text


DEFAULT_REASONING_DELIMITERS = ("<think>", "</think>")


def _resolve_reasoning_delimiters(model_name: str) -> tuple[str, str]:
    """(start, end) strings that wrap the chain-of-thought for `model_name` — what
    ReasoningConfig is built on. `<think>`/`</think>` unless the family emits its own
    (Gemma 4: `<|channel>`/`<channel|>`)."""
    return tuple(_model_spec(model_name).get("reasoning_delimiters", DEFAULT_REASONING_DELIMITERS))


def _resolve_chat_template_kwargs(model_name: str) -> dict | None:
    """Extra kwargs for the chat template, e.g. Gemma 4's `enable_thinking=True`.

    `enable_thinking` follows the RESOLVED mode, so BENCH_IS_THINKING=0 gives a real
    non-thinking run instead of a thinking one with no budget and a 6k cap."""
    kwargs = _model_spec(model_name).get("chat_template_kwargs")
    if kwargs and "enable_thinking" in kwargs:
        kwargs = {**kwargs, "enable_thinking": _resolve_is_thinking(model_name)}
    return kwargs


def _normalize_reasoning_delimiters(text: str, model_name: str) -> str:
    """Rewrite a family's own reasoning delimiters to `<think>`/`</think>`.

    Everything downstream keys on the literal Qwen tags: parse_markup drops the text
    before `</think>` (so an `<answer>` drafted while reasoning is not scored), and
    _has_reasoning / the reasoning-% metrics look for the same tag. A no-op for every
    family that already emits `<think>`."""
    start, end = _resolve_reasoning_delimiters(model_name)
    if (start, end) == DEFAULT_REASONING_DELIMITERS:
        return text
    label = _model_spec(model_name).get("reasoning_label")
    if label:
        text = text.replace(start + label + "\n", start + "\n")
    return text.replace(start, DEFAULT_REASONING_DELIMITERS[0]).replace(end, DEFAULT_REASONING_DELIMITERS[1])


# ─── Backends ───────────────────────────────────────────────────────────────
def _load_local_qwen_backend(
    model_name: str = LOCAL_QWEN_MODEL,
    lora_adapter_path: str | None = None,
    model=None,
):
    """Load HF model + processor in bf16. If `lora_adapter_path` is given,
    apply PEFT on top. If `model_name` points to an already-merged checkpoint,
    leave it as-is — no PEFT, no quantization."""
    if model is not None:
        if isinstance(model, tuple) and len(model) == 2:
            return model
        raise ValueError("Expected `model` to be a (model, processor) tuple when provided.")

    print(f"[backend] Loading HF model: {model_name} (lora={lora_adapter_path})")

    _bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model_obj, processor = load_start_model(
        model_name=model_name,
        is_multimodal=True,
        device={"device_map": "auto"},
        attention_impl="flash_attention_2",
        bnb_config=_bnb if lora_adapter_path else None,
    )
    if lora_adapter_path:
        from peft import PeftModel
        print(f"[backend] Attaching PEFT adapter: {lora_adapter_path}")
        model_obj = PeftModel.from_pretrained(model_obj, lora_adapter_path, is_trainable=False)
    model_obj.eval()
    return model_obj, processor


def _resolve_is_thinking(model_name: str) -> bool:
    """Decide whether `model_name` is a thinking model (vs an instruct one).

    Checks the model identity in order: an explicit BENCH_IS_THINKING override,
    the `_MODEL_SPECS` family entry, the name/HF id, then — for a local dir —
    the base model recorded in `source_adapter_config.json` (merged checkpoints)
    or `adapter_config.json` (raw LoRA adapters). Falls back to False (Instruct)
    when no signal is found, since merged checkpoint paths carry no type hint."""
    env = os.environ.get("BENCH_IS_THINKING")
    if env not in (None, ""):
        return env.strip().lower() in ("1", "true", "yes")

    # A family entry can settle it outright (e.g. Qwen3.8 thinks by default and
    # says so nowhere in its name). `thinking: None` means "no family-level answer,
    # use the name" — which is what Qwen3-VL needs, since it ships both variants.
    spec_thinking = _model_spec(model_name).get("thinking")
    if spec_thinking is not None:
        return spec_thinking

    lowered = (model_name or "").lower()
    if "thinking" in lowered:
        return True
    if "instruct" in lowered:
        return False

    p = Path(model_name) if model_name else None
    if p is not None and p.is_dir():
        for cfg_name in ("source_adapter_config.json", "adapter_config.json"):
            try:
                base = json.loads((p / cfg_name).read_text()).get(
                    "base_model_name_or_path", "").lower()
            except (OSError, ValueError):
                continue
            if "thinking" in base:
                return True
            if "instruct" in base:
                return False

    return False


def _rope_subconfigs(cfg):
    """(name, sub-config) pairs that may carry a rope entry, outermost last.

    A multimodal config hides its language model under a different attribute per
    checkpoint FORMAT, and the two InternVL layouts disagree: the transformers-native
    `-hf` conversion uses `text_config` (model_type "internvl"), while the original
    OpenGVLab release uses `llm_config` (model_type "internvl_chat"). Looking only at
    `text_config` made this a silent no-op on every original-format InternVL — the
    override would print nothing and the model would still run on vLLM's rebased rope.
    `language_config` is the same idea in a few other families. The top-level config is
    checked last so a nested entry wins.
    """
    seen, out = set(), []
    for attr in ("text_config", "llm_config", "language_config"):
        sub = getattr(cfg, attr, None)
        if sub is not None and id(sub) not in seen:
            seen.add(id(sub))
            out.append((attr, sub))
    out.append(("config", cfg))
    return out


def _dynamic_rope_override(model_name: str, max_model_len: int):
    """vLLM `hf_overrides` that neutralises a NO-OP `rope_type: "dynamic"` entry.

    HF gates dynamic-NTK on the ACTUAL sequence length — `_compute_dynamic_ntk_parameters`
    clamps `seq_len` up to `max_position_embeddings`, so below that window the scaling
    cancels out exactly and the model runs on its trained rope base. vLLM instead builds
    ONE static cos/sin cache from the FULLY EXTENDED length (`max_position_embeddings *
    factor`) and applies it at every position, including position 0.

    Measured on InternVL3-38B-hf (trained base 1e6, max_position_embeddings 32768,
    factor 2.0, rotary_dim 128), transformers 5.7.0:

        HF   seq_len<=32768 -> base 1,000,000   (no-op, attention_factor 1.0)
        HF   seq_len =65536 -> base 3,052,777
        vLLM any position   -> base 3,052,774

    So vLLM ran the model at 3.05x its trained rope base at every position, which is why
    InternVL3-38B emitted multilingual token soup on EVERY task — image-conditioned and
    text-only alike, at TP=2 and TP=4. It is the only family in
    the sweep with `rope_type: "dynamic"`; every model that produced sane output uses
    "default" (Qwen mrope) or "linear" (Gemma-3).

    We only ever request max_model_len 20096 << 32768, so the scaling is provably inert
    here and dropping it reproduces HF's numbers exactly. Returns None (change nothing)
    unless the entry is dynamic AND the window is inside the native one, so no other
    model is touched. Escape hatch: BENCH_KEEP_DYNAMIC_ROPE=1 restores vLLM's behaviour
    for a controlled A/B.
    """
    if os.environ.get("BENCH_KEEP_DYNAMIC_ROPE") == "1":
        return None
    try:
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    except Exception as e:                                   # local ckpt, no network, ...
        print(f"[backend] rope check skipped ({type(e).__name__}: {e})")
        return None

    def _rope_of(sub):
        for attr in ("rope_parameters", "rope_scaling"):     # transformers 5.x, then 4.x
            rp = getattr(sub, attr, None)
            if isinstance(rp, dict):
                return attr, rp
        return None, None

    targets = []
    for name, sub in _rope_subconfigs(cfg):
        if sub is None:
            continue
        attr, rp = _rope_of(sub)
        if rp and str(rp.get("rope_type") or rp.get("type") or "").lower() == "dynamic":
            mpe = getattr(sub, "max_position_embeddings", None)
            if mpe is None or max_model_len > mpe:
                print(f"[backend] !!! dynamic rope_scaling with max_model_len={max_model_len} > "
                      f"max_position_embeddings={mpe} — extension is REAL, leaving it alone.")
                return None
            targets.append((name, rp))

    if not targets:
        return None

    print(f"[backend] >>> neutralising no-op dynamic rope_scaling {targets[0][1]} "
          f"(max_model_len={max_model_len} <= max_position_embeddings, so HF treats it as a no-op; "
          f"vLLM would statically rebase). Set BENCH_KEEP_DYNAMIC_ROPE=1 to keep vLLM's behaviour.")

    def _override(hf_config):
        for name, sub in _rope_subconfigs(hf_config):
            if sub is None:
                continue
            attr, rp = _rope_of(sub)
            if not rp or str(rp.get("rope_type") or rp.get("type") or "").lower() != "dynamic":
                continue
            theta = rp.get("rope_theta", getattr(sub, "rope_theta", None))
            if theta is None:
                # Never write a base-less entry: transformers 5.x keeps rope_theta INSIDE
                # rope_parameters (there is no `config.rope_theta` attribute any more), so a
                # dropped base does not raise — vLLM silently falls back to its own default
                # and the model runs on the wrong rope anyway, which is the bug we are fixing.
                # Leaving the dynamic entry in place is the lesser evil: it is at least the
                # failure we already know how to recognise.
                print("[backend] !!! rope override ABORTED: no rope_theta on this config; "
                      "leaving rope_scaling untouched.")
                continue
            # Land on `{"rope_type": "default"}` rather than None: it is the exact shape the
            # models that DO work already ship (Qwen adds mrope_section to it), and vLLM's
            # get_rope() maps a "default" entry with no mrope_section to a plain
            # RotaryEmbedding on `rope_theta`. In transformers 5.x `rope_scaling` is a
            # property aliasing `rope_parameters`, so write whichever name this config
            # exposes — writing both just overwrites the same storage.
            if hasattr(sub, "rope_parameters"):
                sub.rope_parameters = {"rope_type": "default", "rope_theta": theta}
            else:
                sub.rope_scaling = None
            if theta is not None:
                try:
                    sub.rope_theta = theta
                except Exception:                            # 5.x makes this read-only
                    pass
            print(f"[backend] >>> rope override applied on {name}: dynamic -> default, base={theta}")
        return hf_config

    return _override


def _load_vllm_offline_backend(
    model_name: str,
    max_model_len: int = 32768,
    gpu_mem_util: float = 0.9,
    enforce_eager: bool = True,
    max_images_per_prompt: int = 2,
    tensor_parallel_size: int = 1,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int | None = 42,
    dtype: str = "float16",
):
    os.environ.setdefault("VLLM_ENABLE_CUDA_COMPATIBILITY", "1")
    from vllm import LLM, SamplingParams

    is_thinking = _resolve_is_thinking(model_name)
    _mode = "THINKING" if is_thinking else "INSTRUCT (non-thinking)"
    print(
        f"[backend] >>> is_thinking={is_thinking} -> running in {_mode} mode "
        f"for model: {model_name}"
    )
    # Family-aware dtype. Defaults to the caller's value (float16), so every
    # Qwen3-VL / merged-checkpoint run keeps the exact dtype it has always used.
    dtype = _resolve_dtype(model_name, default=dtype)
    print(f"[backend] >>> dtype={dtype} (system_mode={_resolve_system_mode(model_name)}, "
          f"content_format={_resolve_content_format(model_name)}, "
          f"chat_template={'OVERRIDE' if _resolve_chat_template(model_name) else 'model default'}, "
          f"chat_template_kwargs={_resolve_chat_template_kwargs(model_name)})")

    # A thinking model needs room for input + THINKING_BUDGET + ANSWER_BUDGET in one window,
    # else the prompt eats into the forced </think> + answer and outputs get truncated.
    # Escape hatch: ALLOW_SMALL_MODEL_LEN=1 keeps the requested (sub-MIN) window on purpose,
    # e.g. to reproduce the pre-fix small-benchmark config (window=16000) for a controlled rerun.
    if is_thinking and max_model_len < MIN_MODEL_LEN and os.environ.get("ALLOW_SMALL_MODEL_LEN") != "1":
        print(
            f"[backend] max_model_len={max_model_len} < required {MIN_MODEL_LEN} for a thinking "
            f"model (input {INPUT_BUDGET} + think {THINKING_BUDGET} + answer {ANSWER_BUDGET}); "
            f"raising it so the prompt never eats into the forced </think> + answer."
        )
        max_model_len = MIN_MODEL_LEN
    elif is_thinking and max_model_len < MIN_MODEL_LEN:
        print(
            f"[backend] ALLOW_SMALL_MODEL_LEN=1 -> honoring requested max_model_len={max_model_len} "
            f"(< {MIN_MODEL_LEN}); thinking/answer may be clipped by the window (intentional)."
        )

    llm_kwargs = dict(
        model=model_name,
        dtype=dtype,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_mem_util,
        max_model_len=max_model_len,
        limit_mm_per_prompt={"image": max_images_per_prompt},
        trust_remote_code=True,
        enforce_eager=enforce_eager,
    )

    # Gemma 4 only (None for every other model): run the checkpoint at the image-token budget it was
    # trained at, as recorded in its processor_config.json (gemma4_utils, "image-token budget").
    _mm_kwargs = gemma4_vllm_mm_processor_kwargs(model_name)
    if _mm_kwargs:
        llm_kwargs["mm_processor_kwargs"] = _mm_kwargs
        print(f"[backend] mm_processor_kwargs={_mm_kwargs} (image budget recorded in the checkpoint)")

    # A `rope_type: "dynamic"` entry that HF treats as a no-op at our window becomes a
    # 3x static rebase under vLLM — the InternVL3 token-soup bug. See the helper.
    _rope_override = _dynamic_rope_override(model_name, max_model_len)
    if _rope_override is not None:
        llm_kwargs["hf_overrides"] = _rope_override

    if is_thinking:
        # https://docs.vllm.ai/en/latest/features/reasoning_outputs/#offline-inference
        # ReasoningConfig tells vLLM which tags wrap the chain-of-thought, which
        # is what enables `thinking_token_budget` on SamplingParams below.
        from vllm.config import ReasoningConfig
        # The reasoning block is delimited by the literal tags the model actually emits
        # (<think>/</think>, or the family's own — see _resolve_reasoning_delimiters).
        # reasoning_end_str MUST be one the model emits — vLLM uses it both to split
        # reasoning_content from the final content and as the string injected to force
        # an exit once thinking_token_budget is hit. A longer sentinel the model never
        # emits leaves reasoning unterminated, so the final answer never lands in
        # out.outputs[0].text.
        _r_start, _r_end = _resolve_reasoning_delimiters(model_name)
        llm_kwargs["reasoning_config"] = ReasoningConfig(
            reasoning_start_str=_r_start,
            reasoning_end_str=_r_end,
        )
        print(f"[backend] reasoning delimiters: {_r_start!r} ... {_r_end!r}")

    print(
        f"[backend] Loading vLLM offline: {model_name} "
        f"(TP={tensor_parallel_size}, max_model_len={max_model_len}, "
        f"enforce_eager={enforce_eager}, thinking={is_thinking})"
    )
    llm = LLM(**llm_kwargs)

    # Decoding mode. temperature=0 is greedy — the default, so every historical benchmark
    # number stays reproducible unless a temperature is passed explicitly. vLLM ignores
    # top_p/seed at temperature=0, so they are only attached when sampling is actually on;
    # `seed` is what keeps a sampled benchmark reproducible across reruns.
    # A family that ships `do_sample: true` plus specific decoding parameters is not
    # OPTIONALLY sampled — greedy is off-distribution for it and degenerates. Such a
    # family carries a "sampling" spec, and it REPLACES the harness default of greedy.
    # An explicit VLLM_TEMPERATURE>0 still wins (deliberate experiments beat the
    # default), and BENCH_IGNORE_MODEL_SAMPLING=1 restores plain greedy to reproduce a
    # pre-fix number. Every model without a "sampling" entry is untouched.
    _fam_sampling = _resolve_model_sampling(model_name)
    if _fam_sampling and temperature == 0:
        sampler_kwargs = dict(_fam_sampling)
        if seed is not None:
            sampler_kwargs["seed"] = seed
        print(f"[backend] decoding: MODEL-RECOMMENDED SAMPLING {_fam_sampling} (seed={seed}) "
              f"— this family REQUIRES sampling; the harness greedy default does not apply")
    else:
        sampler_kwargs = {"temperature": temperature}
        if temperature > 0:
            sampler_kwargs["top_p"] = top_p
            if seed is not None:
                sampler_kwargs["seed"] = seed
            print(f"[backend] decoding: SAMPLING (temperature={temperature}, top_p={top_p}, seed={seed})")
        else:
            print("[backend] decoding: GREEDY (temperature=0)")
        # Standalone penalty, for a family that needs one without a full sampling spec.
        _rep = _resolve_repetition_penalty(model_name)
        if _rep is not None and _rep != 1.0:
            sampler_kwargs["repetition_penalty"] = _rep
            print(f"[backend] repetition_penalty={_rep} (family-scoped anti-degeneration)")

    _stop = _resolve_stop(model_name)
    if _stop:
        sampler_kwargs["stop"] = _stop
        # keep the stop string, or the parser sees an unterminated <answer>
        sampler_kwargs["include_stop_str_in_output"] = True
        print(f"[backend] stop={_stop} (kept in output)")
    _repdet = _model_spec(model_name).get("repetition_detection")
    if _repdet:
        from vllm.sampling_params import RepetitionDetectionParams
        sampler_kwargs["repetition_detection"] = RepetitionDetectionParams(**_repdet)
        print(f"[backend] repetition_detection={_repdet} (ends a runaway early)")
    # A family whose reasoning delimiters are special tokens needs them kept in the text,
    # or the reasoning/answer boundary is lost (see _GEMMA4_THINKING).
    if _model_spec(model_name).get("skip_special_tokens") is False:
        sampler_kwargs["skip_special_tokens"] = False
        print("[backend] skip_special_tokens=False (reasoning delimiters are special tokens)")

    if is_thinking:
        # Once thinking emits THINKING_BUDGET tokens, vLLM forces `</think>`;
        # max_tokens then reserves ANSWER_BUDGET more tokens for the final
        # answer in the worst case.
        sampling_params = SamplingParams(
            **sampler_kwargs,
            max_tokens=THINKING_BUDGET + ANSWER_BUDGET,
            thinking_token_budget=THINKING_BUDGET,
        )
    else:
        sampling_params = SamplingParams(**sampler_kwargs, max_tokens=GENERAL_MAX_TOKENS)

    return llm, sampling_params


# ─── Prompt builders ────────────────────────────────────────────────────────
def _pil_to_data_url(img: Image.Image, fmt: str = "PNG") -> str:
    buf = BytesIO()
    img.convert("RGB").save(buf, format=fmt)
    return f"data:image/{fmt.lower()};base64,{b64encode(buf.getvalue()).decode('ascii')}"


def _build_hf_chat_messages(s, system_prompt, format_example, is_fewshot):
    """HF-style messages (raw PIL images, strings) for prepare_data_qwen.
    Image-first to match training."""
    if is_fewshot:
        fewshot_text = s["fewshot_query"] + s["user_preamble"]
        if format_example:
            fewshot_text += "\n" + format_example
        fewshot_content = []
        if s.get("fewshot_image"):
            fewshot_content.append(Image.open(s["fewshot_image"]))
        fewshot_content.append(fewshot_text)

        current_user_content = []
        if s.get("image"):
            current_user_content.append(Image.open(s["image"]))
        current_user_content.append(s["user_task"] + s["user_preamble"])

        return [
            {"role": "system",    "content": [system_prompt]},
            {"role": "user",      "content": fewshot_content},
            {"role": "assistant", "content": [s.get("fewshot_answer", s.get("fewshot_text", ""))]},
            {"role": "user",      "content": current_user_content},
        ]
    user_text = s["user_task"] + s["user_preamble"]
    if format_example:
        user_text += "\n" + format_example
    user_content = []
    if s.get("image"):
        user_content.append(Image.open(s["image"]))
    user_content.append(user_text)
    return [
        {"role": "system", "content": [system_prompt]},
        {"role": "user",   "content": user_content},
    ]


def _apply_system_mode(msgs, system_mode):
    """Fold the system turn into the first user turn when the model's chat
    template has no system role (system_mode="merge"). Text only — the system
    prompt never carries an image — and the merged text keeps the system prompt
    FIRST, so the model sees the same instruction order either way."""
    if system_mode != "merge" or not msgs or msgs[0]["role"] != "system":
        return msgs
    sys_text = "\n\n".join(
        p["text"] for p in msgs[0]["content"] if p.get("type") == "text"
    )
    rest = msgs[1:]
    for m in rest:
        if m["role"] != "user":
            continue
        for part in m["content"]:
            if part.get("type") == "text":
                part["text"] = f"{sys_text}\n\n{part['text']}"
                return rest
        # user turn is image-only: append the system prompt as its own text part
        m["content"].append({"type": "text", "text": sys_text})
        return rest
    return rest


def _build_openai_messages(s, system_prompt, format_example, is_fewshot,
                           system_mode="system"):
    """OpenAI-format messages (image_url with data URL) for vLLM offline.

    Structurally aligned with _build_hf_chat_messages: same image-first order,
    same system / user / (assistant) / user turn layout, same text content,
    and list-of-typed-parts content blocks for every role — which mirrors the
    `[{"type": "text", "text": ...}]` shape produced by prepare_data_qwen on
    the HF path and the training data format in dataset_utils.format_data.
    """
    def _img_part(path):
        return {
            "type": "image_url",
            "image_url": {"url": _pil_to_data_url(Image.open(path).convert("RGB"))},
        }

    def _text_part(text):
        return {"type": "text", "text": text}

    if is_fewshot:
        fewshot_text = s["fewshot_query"] + s["user_preamble"]
        if format_example:
            fewshot_text += "\n" + format_example
        fewshot_content = []
        if s.get("fewshot_image"):
            fewshot_content.append(_img_part(s["fewshot_image"]))
        fewshot_content.append(_text_part(fewshot_text))

        current_user_content = []
        if s.get("image"):
            current_user_content.append(_img_part(s["image"]))
        current_user_content.append(_text_part(s["user_task"] + s["user_preamble"]))

        return _apply_system_mode([
            {"role": "system",    "content": [_text_part(system_prompt)]},
            {"role": "user",      "content": fewshot_content},
            {"role": "assistant", "content": [_text_part(
                s.get("fewshot_answer", s.get("fewshot_text", "")))]},
            {"role": "user",      "content": current_user_content},
        ], system_mode)

    user_text = s["user_task"] + s["user_preamble"]
    if format_example:
        user_text += "\n" + format_example
    user_content = []
    if s.get("image"):
        user_content.append(_img_part(s["image"]))
    user_content.append(_text_part(user_text))
    return _apply_system_mode([
        {"role": "system", "content": [_text_part(system_prompt)]},
        {"role": "user",   "content": user_content},
    ], system_mode)


# ─── Per-result helper (shared) ─────────────────────────────────────────────
def _has_reasoning(pred: str) -> bool:
    """Did the model re-introduce reasoning? The prompt pre-fills '<think>\\n', so the model's
    output is the chain-of-thought followed by '</think>' then the answer. True iff there is
    non-empty text before that closing tag (an immediate '</think>' => reasoning NOT
    re-introduced)."""
    if not pred:
        return False
    head = pred.split("</think>", 1)[0] if "</think>" in pred else pred
    return bool(head.replace("<think>", "").strip())


def _make_result_dict(s, pred, max_tokens, prompt_repr, is_fewshot):
    is_error = False
    try:
        gt_cmds, _   = parse_markup(s["gt"])
        pred_cmds, _ = parse_markup(pred)
        assert len(pred_cmds) > 0 and len(gt_cmds) > 0
    except Exception:
        is_error = True
    return {
        "raw_pred": pred, "raw_gt": s["gt"], "is_error": is_error,
        "has_reasoning": _has_reasoning(pred),
        "max_tokens": max_tokens,
        "scoring_fn": s["scoring_fn"], "metric_used": s["scoring_fn"],
        "input_chat_template": prompt_repr,
        "image_uri": s.get("image"),
        "canvas_size": s.get("canvas_size"),
        "fewshot_image":     s.get("fewshot_image") if is_fewshot else None,
        "fewshot_image_uri": s.get("fewshot_image") if is_fewshot else None,
        "class_name":     s.get("class_name"),
        "all_classes":    s.get("all_classes"),
        "benchmark_name": s.get("benchmark_name"),
        "scoring_meta":   s.get("scoring_meta"),
    }


# ─── API call dispatcher (HF Qwen / GPT / Claude) ───────────────────────────
def _get_api_call_fn(
    model_name: str,
    model=None,
    lora_adapter_path: str | None = None,
):
    """Return a batched callable for the non-vLLM backends."""
    lowered = (model_name or "").lower()

    # Local HF Qwen — model_name may be an HF id or a local merged-model dir
    if "qwen" in lowered or (model_name and "/" in model_name and "gpt" not in lowered
                              and "claude" not in lowered and "anthropic" not in lowered
                              and "gemini" not in lowered):
        local_model, local_processor = _load_local_qwen_backend(
            model_name=model_name,
            lora_adapter_path=lora_adapter_path,
            model=model,
        )

        def _call_local_qwen(batch_msgs, max_tokens=None):
            device = next(local_model.parameters()).device
            inputs = prepare_data_qwen(
                qwen_version="3", chat_messages=batch_msgs,
                processor=local_processor, device=device, return_template=False,
            )
            preds = inference_qwen(
                model=local_model, processor=local_processor, inputs=inputs,
                max_tokens=max_tokens or GENERAL_MAX_TOKENS,
            )
            return list(preds) if preds else [""] * len(batch_msgs)
        return _call_local_qwen


    # Native Google Gemini. Must come before nothing else matches "gemini", which is why the
    # local-Qwen catch-all above excludes it explicitly
    # (a "models/gemini-..." or "google/gemini-..." id contains "/" and would otherwise be sent
    # to the HF Qwen loader).
    #
    # Budget: unlike every other route, we do NOT pass GENERAL_MAX_TOKENS. Google counts thought
    # tokens against max_output_tokens, so a 6000 ceiling truncates the answer -- the model
    # reasons past it and the visible completion is cut off. Spend is controlled by thinking_level
    # instead, and ask_gemini_chat's default ceiling leaves room for both.
    if "gemini" in lowered:
        single = partial(ask_gemini_chat, model=model_name,
                         thinking_level=GEMINI_THINKING_LEVEL)

        def _call_gemini(batch_msgs, max_tokens=None):
            with ThreadPoolExecutor(max_workers=GEMINI_WORKERS) as pool:
                return list(pool.map(lambda c: single(c), batch_msgs))
        return _call_gemini

    # Native OpenAI / Anthropic, billed to the key in $OPENAI_API_KEY / $ANTHROPIC_API_KEY.
    # THREADED for the same reason the gateway branch is: these calls are 20-150 s each, and the
    # XL delta config alone is 378 of them per model, so a sequential pass is 2-15 h of pure
    # waiting per model. Order is preserved, and the budget is whatever the caller passes --
    # _commercials_inference passes GENERAL_MAX_TOKENS, so native and gateway runs of the same
    # model use the SAME 6000-token budget and stay comparable.
    if "gpt" in lowered or "anthropic" in lowered or "claude" in lowered:
        ask = ask_gpt_chat if "gpt" in lowered else ask_claude_chat
        single = partial(ask, model=model_name)

        def _call_native(batch_msgs, max_tokens=None):
            budget = max_tokens or GENERAL_MAX_TOKENS
            with ThreadPoolExecutor(max_workers=NATIVE_API_WORKERS) as pool:
                return list(pool.map(lambda c: single(c, max_tokens=budget), batch_msgs))
        return _call_native

    raise ValueError(f"Unknown backend for model_name: {model_name}")


def _vllm_offline_inference(
    llm, sampling_params, dataset, eval_samples, batch_size,
    include_example, is_fewshot, title="vLLM", model_name=None,
):
    n = min(eval_samples, len(dataset))
    sub = dataset.shuffle(seed=42).select(range(n))
    system_prompt  = sub["system_prompt"][0]
    format_example = sub["example"][0] if include_example else ""
    system_mode    = _resolve_system_mode(model_name)
    content_format = _resolve_content_format(model_name)
    chat_template  = _resolve_chat_template(model_name)
    chat_template_kwargs = _resolve_chat_template_kwargs(model_name)

    results = []
    for i in tqdm(range(0, n, batch_size),
                  desc=f"{title} ({'fewshot' if is_fewshot else 'zeroshot'})"):
        batch = sub.select(list(range(i, min(i + batch_size, n))))
        batch_msgs = [_build_openai_messages(s, system_prompt, format_example, is_fewshot,
                                             system_mode=system_mode)
                      for s in batch]
        chat_kwargs = {"chat_template": chat_template} if chat_template else {}
        if chat_template_kwargs:
            chat_kwargs["chat_template_kwargs"] = chat_template_kwargs
        outputs = llm.chat(
            batch_msgs, sampling_params=sampling_params, use_tqdm=False,
            chat_template_content_format=content_format, **chat_kwargs,
        )
        for s, out in zip(batch, outputs):
            pred = _strip_special_tokens(out.outputs[0].text, model_name)
            results.append(_make_result_dict(
                s, _normalize_reasoning_delimiters(pred, model_name),
                sampling_params.max_tokens,
                prompt_repr=out.prompt, is_fewshot=is_fewshot,
            ))
    _warn_if_thinking_misconfigured(results, model_name)
    return results


def _warn_if_thinking_misconfigured(results, model_name):
    """Catch a model that reasons but is being run in INSTRUCT mode.

    A model post-trained to reason emits `<think>` unprompted even when its chat
    template does not prefill the tag, so nothing visible in the prompt reveals it.
    In INSTRUCT mode there is no ReasoningConfig and no forced `</think>`, so every
    generation burns the whole GENERAL_MAX_TOKENS budget inside the reasoning block
    and never reaches an `<answer>` — scoring 0 on every task. That reads as "this
    model cannot draw" rather than as a misconfiguration, which is the whole danger.
    Observed on InternVL3.5 (77/77 unterminated in a smoke run) and predicted for
    Qwen3.8 by its prefilled template.

    Only meaningful when we are NOT already in thinking mode — there vLLM forces the
    closing tag at the budget, so an unterminated block is expected, not a symptom.
    """
    if not results or _resolve_is_thinking(model_name):
        return
    open_think = sum(
        1 for r in results
        if "<think>" in (r.get("raw_pred") or "") and "</think>" not in (r.get("raw_pred") or "")
    )
    if open_think / len(results) < 0.5:
        return
    print(
        f"\n[backend] !!! THINKING-MODE MISCONFIGURATION: {open_think}/{len(results)} predictions "
        f"opened <think> and never closed it, while running {model_name} in INSTRUCT mode.\n"
        f"[backend] !!! These score 0 regardless of the model's real ability. Re-run with "
        f"--export=ALL,BENCH_IS_THINKING=1 and add the family to _MODEL_SPECS.\n"
    )


def commercials_inference(
    dataset,
    eval_samples,
    batch_size,
    model_name,
    include_example,
    title="Commercial Inference",
    is_fewshot=False,
    model=None,
    use_vllm_offline=False,
    lora_adapter_path=None,
):
    """One entry point for all backends. `model` is the pre-loaded backend:
       - vLLM offline: (LLM, SamplingParams) tuple
       - Local HF Qwen: (model, processor) tuple
       - GPT/Claude: ignored"""
    if use_vllm_offline:
        if not (isinstance(model, tuple) and len(model) == 2):
            raise ValueError(
                "use_vllm_offline=True requires `model` to be a "
                "(LLM, SamplingParams) tuple from _load_vllm_offline_backend()."
            )
        llm, sampling_params = model
        return _vllm_offline_inference(
            llm=llm, sampling_params=sampling_params,
            dataset=dataset, eval_samples=eval_samples, batch_size=batch_size,
            include_example=include_example, is_fewshot=is_fewshot, title=title,
            model_name=model_name,
        )

    api_call_fn = _get_api_call_fn(
        model_name, model=model, lora_adapter_path=lora_adapter_path,
    )
    n = min(eval_samples, len(dataset))
    sub = dataset.shuffle(seed=42).select(range(n))
    system_prompt  = sub["system_prompt"][0]
    format_example = sub["example"][0] if include_example else ""

    results = []
    for i in tqdm(range(0, n, batch_size),
                  desc=f"{title} ({'fewshot' if is_fewshot else 'zeroshot'})"):
        batch = sub.select(list(range(i, min(i + batch_size, n))))
        batch_msgs = [_build_hf_chat_messages(s, system_prompt, format_example, is_fewshot)
                      for s in batch]
        preds = api_call_fn(batch_msgs, max_tokens=GENERAL_MAX_TOKENS)
        assert len(preds) == len(batch_msgs)
        for s, pred in zip(batch, preds):
            results.append(_make_result_dict(
                s, pred, GENERAL_MAX_TOKENS,
                prompt_repr=str(batch_msgs[0]), is_fewshot=is_fewshot,
            ))
    return results