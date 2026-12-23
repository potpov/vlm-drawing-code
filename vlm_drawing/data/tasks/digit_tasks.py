"""
Handwritten-digit sequence tasks.

Input image (fixed size, e.g. 504x504):
    A horizontal sequence of handwritten symbols drawn from recorded variants
    and placed in a sample-specific centred slot grid. Symbols are grouped
    into "blocks" (e.g. all digits of a single number form one block); cells
    within the same block sit closer together (``intra_pad``) than cells
    across block boundaries (``inter_pad``), so a number like ``23`` reads
    as one unit while still keeping ``23 + 9`` clearly spaced.

Tasks: transform the input sequence according to one of several rules and draw
only the *completion* (the symbols the rule adds on top of the input). The
slot grid is computed per sample so the symbols always fit the canvas — wide
samples (e.g. ``99 × 99 = 9801``) shrink the cell size automatically.

Active tasks:
    append_next  : input is a sequence of numbers following a               e.g. 2, 5, 8 → 11      (ascending AP, +3)
                   mathematical progression — arithmetic (constant         e.g. 11, 8, 5 → 2       (descending AP, +3)
                   step) or geometric (constant ratio); the rule          e.g. 1, 3, 9, 27 → 81  (ascending GP, ×3)
                   appends the next term. Direction (ascending or         e.g. 81, 27, 9, 3 → 1   (descending GP, ×3)
                   descending) is drawn uniformly per sample. Numbers
                   may be 1- or 2-digit (configurable via
                   ``append_next_max_value``).
    mirror       : input is a random single-digit sequence;                e.g. 273 → 273372
                   rule appends reverse(input) (palindrome).
    arithmetic   : solve "a {plus|minus|times} b ="                        e.g. 23 × 9 = 207
                   operands a, b are 1- or 2-digit naturals
                   (configurable via ``operand_range``); the
                   result may be 1–4 digits (e.g. 99×99=9801).

``append_prev`` and ``repeat_last`` are intentionally disabled — see the
commented-out entries in ``TASKS`` to re-enable.

Mixed dataset:
    Pass ``task_name="mixed"`` to the constructor to get a benchmark that
    samples uniformly across the active tasks. ``create_dataset_split`` then
    accepts ``num_samples=[train, test, validation]`` directly and dispatches
    each sample to the appropriate sub-task. All per-sample methods (prompts,
    GT, rendering) work on the resulting samples by reading
    ``sample["task_name"]`` and delegating to the matching sub-instance.

Deduplication:
    ``create_dataset_split`` supports ``deduplicate=True`` (default) to ensure
    every sample in the dataset is logically unique — no two samples share the
    same (task, progression parameters / digit sequence / arithmetic operands).
    With ``deduplicate_across_splits=True`` (default), uniqueness is enforced
    globally, so no validation sample repeats any training sample.

GT output format: `<answer>` containing one or more `<path d="M x y L x y …"/>`
elements in absolute image coordinates, same format as the other benchmarks.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
from pathlib import Path

from vlm_drawing.data.dataset_utils import SketchBenchmark
from vlm_drawing.data.prompts import DIGIT_TASK_USER_PROMPTS
from vlm_drawing.data.reasoning_prompts import DIGIT_TASK_REASONING
from vlm_drawing.utils import render
from vlm_drawing.paths import portable_asset_path

logger = logging.getLogger(__name__)

# Spelled-out ordinals for repeat_last prompt formatting (kept for future
# re-enablement of repeat_last). Falls back to a numeric ordinal ("11th",
# "12th", …) for positions beyond the table.
_ORDINAL_WORDS = (
    "first", "second", "third", "fourth", "fifth",
    "sixth", "seventh", "eighth", "ninth", "tenth",
)


def _join_and(items: list[str]) -> str:
    """['x=1'] -> 'x=1'; ['x=1','x=2'] -> 'x=1 and x=2'; 3+ -> 'a, b and c'."""
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _ordinal_word(idx_one_based: int) -> str:
    if 1 <= idx_one_based <= len(_ORDINAL_WORDS):
        return _ORDINAL_WORDS[idx_one_based - 1]
    n = idx_one_based
    if n % 100 in (11, 12, 13):
        suf = "th"
    else:
        suf = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


# ── Per-task definitions ─────────────────────────────────────────────────────
# Each task: the transform (input → full output) and a task-specific user query.
# For append-style tasks, `fn` MUST produce an output whose prefix equals the
# input. Arithmetic has no `fn` — its sampling is handled separately.
TASKS: dict[str, dict] = {
    "append_next": {
        "display_name": "Append next number (progression, asc/desc)",
        "example":      "2, 5, 8 → 11   /   11, 8, 5 → 2",
        "fn":           None,  # custom sampling — see _sample_progression_from_rng
        "user_task":    DIGIT_TASK_USER_PROMPTS["append_next"],
    },
    # ── Disabled: append_prev (subsumed into append_next via random direction) ──
    # "append_prev": {
    #     "display_name": "Append previous number (decreasing progression)",
    #     "example":      "11, 8, 5 → 2   (arithmetic, step -3)",
    #     "fn":           None,  # custom sampling — see _sample_progression_from_rng
    #     "user_task":    DIGIT_TASK_USER_PROMPTS["append_prev"],
    # },
    # ── Disabled: repeat_last (commented out, easy to re-enable later) ────
    # "repeat_last": {
    #     "display_name": "Repeat the chosen digit",
    #     "example":      "273, 'second' → 7",
    #     "fn":           None,  # custom sampling — see _sample_repeat_index_from_rng
    #     "user_task":    DIGIT_TASK_USER_PROMPTS["repeat_last"],
    # },
    "mirror": {
        "display_name": "Mirror (palindrome)",
        "example":      "123 → 123321",
        "fn":           lambda d: d + d[::-1],
        "user_task":    DIGIT_TASK_USER_PROMPTS["mirror"],
    },
    "arithmetic": {
        "display_name": "Arithmetic",
        "example":      "23 × 9 = 207",
        "fn":           None,  # custom sampling — see _sample_arithmetic
        "user_task":    DIGIT_TASK_USER_PROMPTS["arithmetic"],
    },
}


# Tasks included in the "mixed" benchmark by default. Order is irrelevant —
# sampling is uniform across this tuple.
ACTIVE_TASKS_FOR_MIXED: tuple[str, ...] = ("append_next", "mirror", "arithmetic")


# Operation name → printable symbol, used only for debugging / logging.
_OP_SYMBOL = {"plus": "+", "minus": "-", "times": "×", "equal": "="}


class DigitTasks(SketchBenchmark):
    """
    A digit-sequence transformation benchmark (one task per instance).

    Parameters
    ----------
    height, width, origin : inherited, should match the rest of the pipeline
        (504x504, "top-left").
    task_name : one of ``TASKS.keys()`` or the special value ``"mixed"``.
        ``"mixed"`` builds one sub-benchmark per task in
        ``mixed_active_tasks`` (default ``ACTIVE_TASKS_FOR_MIXED``) and routes
        sampling and rendering to the appropriate sub-instance per sample.
    digits_json_path : path to the `digits.json` produced by
        `digit_recorder.html`.
    operations_json_path : path to the `operations.json` holding handwritten
        variants of "plus", "minus", "times", "equal". Required only when
        ``task_name == "arithmetic"`` *or* when ``"arithmetic"`` is included
        in ``mixed_active_tasks``.
    digit_range : (min_input_len, max_input_len) — inclusive. Used by the
        random-digit tasks (mirror). Ignored for append_next (which uses
        ``append_next_input_len``) and arithmetic (which always uses two
        operands).
    arithmetic_ops : tuple of operation names to sample from. Must be a subset
        of {"plus", "minus", "times"}. Ignored for non-arithmetic tasks.
    operand_range : (min_operand, max_operand) for the arithmetic task,
        inclusive. Default ``(0, 99)`` allows 1- and 2-digit operands; pass
        ``(0, 9)`` to restrict to single-digit operands. Ignored for the
        sequence tasks.
    append_next_progressions : tuple of progression kinds for the append_next
        task. Subset of {"arithmetic", "geometric"}.
    append_next_input_len : (min, max) inclusive number of *visible* terms in
        the progression. The answer (the next term) is appended on top, so the
        full sequence has one extra term.
    append_next_max_value : maximum value any term in the progression may
        take, including the answer. Default 99 keeps all terms 1- or 2-digit.
    append_next_arithmetic_step_range : (min, max) inclusive positive step
        range for arithmetic progressions. Steps are always positive — the
        sequence always grows in canonical (ascending) form — so default
        (1, 10) yields canonical steps in {+1..+10}; descending samples just
        render the same sequence reversed.
    append_next_arithmetic_step_weighting : how AP candidates are weighted
        across the step values. ``"uniform"`` picks each step equiprobably;
        ``"linear_decay"`` weights step ``d`` by ``(step_hi - d + 1)`` so
        smaller steps appear more often (e.g. with step range (1, 10):
        P(d=1) ≈ 18%, P(d=5) ≈ 11%, P(d=10) ≈ 2%); ``"harmonic"`` weights
        ``d`` by ``1/d`` for an even stronger small-step bias.
        Default ``"linear_decay"``.
    append_next_geometric_ratio_range : (min, max) inclusive integer ratios
        for geometric progressions. Default (2, 4).
    append_next_low_start_range : (lo, hi) "low" range for the starting term
        a_0. When active (see ``append_next_low_start_prob``), a_0 is
        constrained to the intersection of its feasibility range and this
        range. Default (1, 30) — pass ``None`` to disable.
    append_next_low_start_prob : probability of activating the low-start range
        on each sample. The remaining probability falls back to the full
        feasibility range, so a few samples still start from larger values.
        Default 0.85.
    append_next_easy_mode_prob : probability of forcing a "didactic" AP — start
        in ``append_next_easy_start_range`` *and* step in
        ``append_next_easy_step_range`` — before falling back to the general
        sampler. With the defaults this gives ~75% of samples in the obvious
        small-add regime (e.g. ``2, 3, 4 → 5`` or ``5, 7, 9 → 11``) and the
        remaining ~25% spread across larger steps, larger starts, and
        geometric progressions. Set to 0.0 to disable.
    append_next_easy_start_range : (lo, hi) inclusive range for ``a_0`` when
        easy mode fires. Default (1, 10).
    append_next_easy_step_range : (lo, hi) inclusive range for the AP step
        when easy mode fires. Default (1, 5).
    append_next_descending_prob : probability of rendering an append_next
        sample with the visible sequence in *descending* order (e.g.
        ``11, 8, 5 → 2``). Default 0.5 — the same canonical (kind, param,
        a_0) progression is sampled either way; only the rendering direction
        and the location of the answer change.
    mixed_active_tasks : tuple of task names included in the mixed dataset.
        Only used when ``task_name == "mixed"``. Defaults to the module-level
        ``ACTIVE_TASKS_FOR_MIXED``.
    control_point_keep_step : positive integer ``k`` controlling how aggressively
        the recorded handwriting is sub-sampled before rendering. With ``k=1``
        (default) all control points are kept exactly as recorded. With ``k=2``
        only every second point is kept, with ``k=3`` every third, and so on —
        useful to probe how few control points still produce a legible digit.
        The first and last point of every stroke are always preserved so a
        stroke never collapses below two points.
    Layout note: each sample carries ``input_blocks`` and ``completion_blocks``
    — lists of blocks where each block is a list of cells (digits or operator
    symbols). Cells inside the same block are spaced with ``intra_pad``,
    cells across block boundaries with ``inter_pad`` (= ``self.cell_pad``).
    Grid size is computed per sample so the symbols always fit the canvas.
    """

    def __init__(
        self,
        height: int,
        width: int,
        origin: str,
        task_name: str,
        digits_json_path: str | Path | None = None,
        operations_json_path: str | Path | None = None,
        digit_range: tuple[int, int] = (2, 4),
        arithmetic_ops: tuple[str, ...] = ("plus", "minus", "times"),
        operand_range: tuple[int, int] = (0, 99),
        append_next_progressions: tuple[str, ...] = ("arithmetic", "geometric"),
        append_next_input_len: tuple[int, int] = (3, 4),
        append_next_max_value: int = 99,
        append_next_arithmetic_step_range: tuple[int, int] = (1, 10),
        append_next_arithmetic_step_weighting: str = "linear_decay",
        append_next_geometric_ratio_range: tuple[int, int] = (2, 4),
        append_next_low_start_range: tuple[int, int] | None = (1, 30),
        append_next_low_start_prob: float = 0.85,
        append_next_easy_mode_prob: float = 0.75,
        append_next_easy_start_range: tuple[int, int] = (1, 10),
        append_next_easy_step_range: tuple[int, int] = (1, 5),
        append_next_descending_prob: float = 0.5,
        mixed_active_tasks: tuple[str, ...] = ACTIVE_TASKS_FOR_MIXED,
        control_point_keep_step: int = 3,
        same_style_per_sample: bool = False,
        save_name: str | None = None,
    ):
        super().__init__(height=height, width=width, origin=origin)

        # Optional override for the output directory name (getSaveName). Lets a
        # config generate a *versioned* copy (e.g. "digit_task_mixed_v2") without
        # overwriting the original dataset or the benchmark folders.
        self._save_name = save_name

        # Validate the control-point undersampling step up-front so the mixed
        # branch can forward it without re-validating per sub-task.
        if int(control_point_keep_step) < 1:
            raise ValueError(
                "control_point_keep_step must be a positive integer (≥ 1); got "
                f"{control_point_keep_step}."
            )
        self.control_point_keep_step = int(control_point_keep_step)

        # When True, every occurrence of a given symbol within one sample is
        # rendered with the SAME recorded style (variant), chosen at random per
        # sample; styles differ only across samples. This matters for banks
        # where each "variant" is a full independent handwriting sample (e.g.
        # pendigits), so a number like ``11`` doesn't mix two different "1"
        # traces. See ``_assign_input_completion_variants``.
        self.same_style_per_sample = bool(same_style_per_sample)

        # ── "mixed" mode: build one sub-benchmark per active task and route ──
        if task_name == "mixed":
            bad = [t for t in mixed_active_tasks if t not in TASKS]
            if bad:
                raise ValueError(
                    f"mixed_active_tasks contains unknown task(s) {bad}; "
                    f"valid task names are {list(TASKS)}."
                )
            self.task_name = "mixed"
            self.task = {
                "display_name": "Mixed (digit tasks)",
                "example":      "uniform across active tasks",
                "fn":           None,
                "user_task":    None,  # filled per-sample by sub-instance
            }
            self.scoring_fn = "gt_compare_digits"
            self.cell_pad = 8
            # Construct each sub-task with the same shared parameters. Each
            # sub-instance loads its own variant data and is fully self-
            # sufficient for sampling and rendering its own samples.
            shared_kwargs = dict(
                height=height, width=width, origin=origin,
                digits_json_path=digits_json_path,
                operations_json_path=operations_json_path,
                digit_range=digit_range,
                arithmetic_ops=arithmetic_ops,
                operand_range=operand_range,
                append_next_progressions=append_next_progressions,
                append_next_input_len=append_next_input_len,
                append_next_max_value=append_next_max_value,
                append_next_arithmetic_step_range=append_next_arithmetic_step_range,
                append_next_arithmetic_step_weighting=append_next_arithmetic_step_weighting,
                append_next_geometric_ratio_range=append_next_geometric_ratio_range,
                append_next_low_start_range=append_next_low_start_range,
                append_next_low_start_prob=append_next_low_start_prob,
                append_next_easy_mode_prob=append_next_easy_mode_prob,
                append_next_easy_start_range=append_next_easy_start_range,
                append_next_easy_step_range=append_next_easy_step_range,
                append_next_descending_prob=append_next_descending_prob,
                control_point_keep_step=control_point_keep_step,
                same_style_per_sample=same_style_per_sample,
            )
            self._sub_benches: dict[str, "DigitTasks"] = {
                name: DigitTasks(task_name=name, **shared_kwargs)
                for name in mixed_active_tasks
            }
            self.mixed_active_tasks: tuple[str, ...] = tuple(mixed_active_tasks)
            return

        # ── Regular single-task mode ─────────────────────────────────────────
        if task_name not in TASKS:
            raise ValueError(
                f"Unknown digit task '{task_name}'. Choose from "
                f"{list(TASKS)} or 'mixed'."
            )

        self.task_name = task_name
        self.task = TASKS[task_name]
        self.digit_range = tuple(digit_range)
        self.arithmetic_ops = tuple(arithmetic_ops)
        self.operand_range = tuple(operand_range)
        if not (0 <= self.operand_range[0] <= self.operand_range[1]):
            raise ValueError(
                f"operand_range must satisfy 0 <= low <= high; got {operand_range}."
            )
        # ── Append-next (progression) configuration ──
        self.append_next_progressions = tuple(append_next_progressions)
        bad_kinds = [
            k for k in self.append_next_progressions
            if k not in {"arithmetic", "geometric"}
        ]
        if bad_kinds:
            raise ValueError(
                f"append_next_progressions must be a subset of "
                f"{{'arithmetic', 'geometric'}}; got {append_next_progressions}."
            )
        self.append_next_input_len = tuple(append_next_input_len)
        if not (1 <= self.append_next_input_len[0] <= self.append_next_input_len[1]):
            raise ValueError(
                f"append_next_input_len must satisfy 1 <= low <= high; "
                f"got {append_next_input_len}."
            )
        self.append_next_max_value = int(append_next_max_value)
        if self.append_next_max_value < 1:
            raise ValueError(
                f"append_next_max_value must be ≥ 1; got {append_next_max_value}."
            )
        self.append_next_arithmetic_step_range = tuple(
            append_next_arithmetic_step_range
        )
        if not (1 <= self.append_next_arithmetic_step_range[0]
                <= self.append_next_arithmetic_step_range[1]):
            raise ValueError(
                "append_next_arithmetic_step_range must satisfy 1 <= low <= high; "
                f"got {append_next_arithmetic_step_range}."
            )
        self.append_next_arithmetic_step_weighting = str(
            append_next_arithmetic_step_weighting
        )
        if self.append_next_arithmetic_step_weighting not in {
            "uniform", "linear_decay", "harmonic",
        }:
            raise ValueError(
                "append_next_arithmetic_step_weighting must be one of "
                "{'uniform', 'linear_decay', 'harmonic'}; got "
                f"{append_next_arithmetic_step_weighting!r}."
            )
        self.append_next_geometric_ratio_range = tuple(
            append_next_geometric_ratio_range
        )
        if not (2 <= self.append_next_geometric_ratio_range[0]
                <= self.append_next_geometric_ratio_range[1]):
            raise ValueError(
                "append_next_geometric_ratio_range must satisfy 2 <= low <= high; "
                f"got {append_next_geometric_ratio_range}."
            )
        self.append_next_low_start_range = (
            tuple(append_next_low_start_range)
            if append_next_low_start_range is not None
            else None
        )
        if self.append_next_low_start_range is not None:
            lo, hi = self.append_next_low_start_range
            if not (1 <= lo <= hi):
                raise ValueError(
                    "append_next_low_start_range must satisfy 1 <= low <= high; "
                    f"got {append_next_low_start_range}."
                )
        self.append_next_low_start_prob = float(append_next_low_start_prob)
        if not (0.0 <= self.append_next_low_start_prob <= 1.0):
            raise ValueError(
                "append_next_low_start_prob must be in [0, 1]; got "
                f"{append_next_low_start_prob}."
            )
        self.append_next_easy_mode_prob = float(append_next_easy_mode_prob)
        if not (0.0 <= self.append_next_easy_mode_prob <= 1.0):
            raise ValueError(
                "append_next_easy_mode_prob must be in [0, 1]; got "
                f"{append_next_easy_mode_prob}."
            )
        self.append_next_easy_start_range = tuple(append_next_easy_start_range)
        if not (1 <= self.append_next_easy_start_range[0]
                <= self.append_next_easy_start_range[1]):
            raise ValueError(
                "append_next_easy_start_range must satisfy 1 <= low <= high; "
                f"got {append_next_easy_start_range}."
            )
        self.append_next_easy_step_range = tuple(append_next_easy_step_range)
        if not (1 <= self.append_next_easy_step_range[0]
                <= self.append_next_easy_step_range[1]):
            raise ValueError(
                "append_next_easy_step_range must satisfy 1 <= low <= high; "
                f"got {append_next_easy_step_range}."
            )
        self.append_next_descending_prob = float(append_next_descending_prob)
        if not (0.0 <= self.append_next_descending_prob <= 1.0):
            raise ValueError(
                "append_next_descending_prob must be in [0, 1]; got "
                f"{append_next_descending_prob}."
            )
        self.scoring_fn = "gt_compare_digits"

        self.digits_json_path = Path(digits_json_path)
        self.operations_json_path = (
            Path(operations_json_path) if operations_json_path else None
        )

        # ── Dynamic slot grid ──
        # Slot count is computed per sample from sequence length.
        self.cell_pad = 8

        # ── Load recorded digit variants ──
        self.variants = self._load_variants(self.digits_json_path, int_keys=True)
        missing = [d for d in range(10) if not self.variants.get(d)]
        if missing:
            raise RuntimeError(
                f"digits.json at {self.digits_json_path} is missing variants for "
                f"digits {missing}. Open digit_recorder.html, draw at least one "
                f"sample per digit, and export again."
            )

        # ── Load recorded operation variants (only needed for arithmetic) ──
        self.operations: dict[str, list] = {}
        if self.task_name == "arithmetic":
            if self.operations_json_path is None:
                raise ValueError(
                    "Task 'arithmetic' requires `operations_json_path` pointing "
                    "to the JSON with 'plus', 'minus', 'times', 'equal' variants."
                )
            self.operations = self._load_variants(
                self.operations_json_path, int_keys=False
            )
            bad_ops = [op for op in self.arithmetic_ops if op not in {"plus", "minus", "times"}]
            if bad_ops:
                raise ValueError(
                    f"Unsupported arithmetic_ops {bad_ops}. Allowed: plus, minus, times."
                )
            required = set(self.arithmetic_ops) | {"equal"}
            missing_ops = [op for op in required if not self.operations.get(op)]
            if missing_ops:
                raise RuntimeError(
                    f"operations.json at {self.operations_json_path} is missing "
                    f"variants for {missing_ops}. Record at least one variant per "
                    f"required operation symbol."
                )

    # ────────────────────────────────────────────────────────────────────────
    # Mixed-mode delegation helper
    # ────────────────────────────────────────────────────────────────────────

    def _delegate(self, single_sample: dict) -> "DigitTasks":
        """In mixed mode, return the sub-benchmark that produced this sample."""
        if self.task_name == "mixed":
            try:
                return self._sub_benches[single_sample["task_name"]]
            except KeyError as e:
                raise KeyError(
                    f"Sample task_name {single_sample.get('task_name')!r} not "
                    f"in mixed_active_tasks={self.mixed_active_tasks}."
                ) from e
        return self

    # ────────────────────────────────────────────────────────────────────────
    # SVG variant parsing / normalisation
    # ────────────────────────────────────────────────────────────────────────

    _D_RE = re.compile(r'd="([^"]*)"')
    _TOKEN_RE = re.compile(r"[MLml]|[-+]?\d*\.?\d+")

    @classmethod
    def _parse_path_d(cls, d_str: str) -> list[tuple[float, float]]:
        tokens = cls._TOKEN_RE.findall(d_str)
        pts: list[tuple[float, float]] = []
        i = 0
        while i < len(tokens):
            t = tokens[i]
            if t in "MLml":
                i += 1
                continue
            try:
                pts.append((float(tokens[i]), float(tokens[i + 1])))
                i += 2
            except (IndexError, ValueError):
                i += 1
        return pts

    @classmethod
    def _parse_variant(cls, variant_str: str) -> list[list[tuple[float, float]]]:
        strokes = []
        for d in cls._D_RE.findall(variant_str):
            pts = cls._parse_path_d(d)
            if len(pts) >= 2:
                strokes.append(pts)
        return strokes

    @staticmethod
    def _undersample_stroke(
        stroke: list[tuple[float, float]], step: int
    ) -> list[tuple[float, float]]:
        """Keep one control point every ``step``; always preserve endpoints.

        With ``step <= 1`` the stroke is returned unchanged. Strokes that
        already have ≤ 2 points are also returned as-is so a stroke can
        never collapse below the two points required by ``_strokes_to_paths``.
        """
        if step <= 1 or len(stroke) <= 2:
            return stroke
        kept = list(stroke[::step])
        if kept[-1] != stroke[-1]:
            kept.append(stroke[-1])
        return kept

    @staticmethod
    def _normalise(
        strokes: list[list[tuple[float, float]]],
        out_size: int,
        margin_frac: float = 0.08,
    ) -> list[list[tuple[float, float]]]:
        """Scale + centre strokes to fit [0, out_size]^2 preserving aspect ratio."""
        all_pts = [p for s in strokes for p in s]
        if not all_pts:
            return strokes
        xs, ys = zip(*all_pts)
        mn_x, mx_x = min(xs), max(xs)
        mn_y, mx_y = min(ys), max(ys)
        span = max(mx_x - mn_x, mx_y - mn_y) or 1.0
        pad = out_size * margin_frac
        scale = (out_size - 2 * pad) / span
        cx = (mn_x + mx_x) / 2
        cy = (mn_y + mx_y) / 2
        return [
            [((x - cx) * scale + out_size / 2, (y - cy) * scale + out_size / 2) for x, y in s]
            for s in strokes
        ]

    @classmethod
    def _load_variants(cls, json_path: Path, int_keys: bool = True) -> dict:
        """
        Load a variants JSON where each value is a list of stroke-bundle strings.

        int_keys=True  → keys coerced to int (digits "0".."9"), others skipped.
        int_keys=False → keys kept as strings (operations "plus", "minus", …).
        """
        if not json_path.exists():
            raise FileNotFoundError(
                f"variants JSON not found at {json_path}."
            )
        with open(json_path) as f:
            raw = json.load(f)
        variants: dict = {}
        for k, vs in raw.items():
            if int_keys:
                try:
                    key = int(k)
                except ValueError:
                    continue
            else:
                key = str(k)
            parsed = []
            for v in vs:
                strokes = cls._parse_variant(v)
                if strokes:
                    parsed.append(strokes)
            if parsed:
                variants[key] = parsed
        return variants

    def _get_variants(self, symbol) -> list:
        """
        Dispatcher: ints look up digit variants, strings look up op variants.
        """
        if isinstance(symbol, int):
            return self.variants[symbol]
        return self.operations[symbol]

    # ────────────────────────────────────────────────────────────────────────
    # Slot geometry and path construction
    # ────────────────────────────────────────────────────────────────────────

    # Padding fractions (relative to cell_size). intra is just enough to keep
    # adjacent digits inside a number from visually touching; inter is large
    # enough that two adjacent single-digit numbers (e.g. ``3, 6``) cannot be
    # confused with the two digits of a two-digit number (e.g. ``36``). The
    # ~15× ratio gives an unambiguous visual boundary at all cell sizes.
    _INTRA_PAD_FRAC = 0.05
    _INTER_PAD_FRAC = 0.75

    def _build_layout(self, blocks: list[list]) -> dict:
        """
        Compute a centred horizontal grid for a sequence of blocks.

        ``blocks`` is a list of blocks; each block is a list of cells (digits or
        operator symbols). Cells inside the same block are spaced with
        ``intra_pad``; cells across block boundaries with ``inter_pad``. Both
        pads scale with ``cell_size`` so the gap between two single-digit
        numbers stays visually proportional even when the cell is large. The
        returned layout exposes ``cell_origins_x`` — per-cell top-left x in
        image coordinates, indexed by global slot index.
        """
        if not blocks or any(len(b) == 0 for b in blocks):
            raise ValueError("blocks must be a non-empty list of non-empty lists")

        total_slots = sum(len(b) for b in blocks)
        num_blocks  = len(blocks)
        intra_gaps  = total_slots - num_blocks   # cells minus blocks
        inter_gaps  = num_blocks - 1

        intra_frac = self._INTRA_PAD_FRAC
        inter_frac = self._INTER_PAD_FRAC

        # Solve for cell_size assuming proportional pads. The horizontal width
        # constraint is:
        #   total_slots*c + intra_gaps*(intra_frac*c) + inter_gaps*(inter_frac*c)
        #     <= width - 2*margin
        avail_w  = self.width - 2 * self.margin
        denom    = total_slots + intra_gaps * intra_frac + inter_gaps * inter_frac
        cell_f   = avail_w / denom
        cell_size = max(1, min(int(cell_f), self.height - 2 * self.margin))

        intra_pad = max(2, int(round(intra_frac * cell_size)))
        inter_pad = max(intra_pad + self.cell_pad,
                        int(round(inter_frac * cell_size)))

        # Rounding may push us past the available width; shrink the cell size
        # by one pixel at a time until the row fits.
        def _row_width(c, ip, op):
            return total_slots * c + intra_gaps * ip + inter_gaps * op

        while _row_width(cell_size, intra_pad, inter_pad) > avail_w and cell_size > 1:
            cell_size -= 1
            intra_pad = max(2, int(round(intra_frac * cell_size)))
            inter_pad = max(intra_pad + self.cell_pad,
                            int(round(inter_frac * cell_size)))

        total_w  = _row_width(cell_size, intra_pad, inter_pad)
        x_margin = (self.width - total_w) // 2
        y_top    = (self.height - cell_size) // 2

        cell_origins_x: list[int] = []
        x = x_margin
        for bi, block in enumerate(blocks):
            for ci in range(len(block)):
                cell_origins_x.append(x)
                x += cell_size
                if ci < len(block) - 1:
                    x += intra_pad
            if bi < num_blocks - 1:
                x += inter_pad

        return {
            "total_slots":    total_slots,
            "cell_size":      cell_size,
            "x_margin":       x_margin,
            "y_top":          y_top,
            "cell_origins_x": cell_origins_x,
            "intra_pad":      intra_pad,
            "inter_pad":      inter_pad,
        }

    def _layout_for_sample(self, single_sample: dict) -> dict:
        """Build a layout from the sample's blocks (falling back to one cell per block)."""
        input_blocks      = single_sample.get("input_blocks")
        completion_blocks = single_sample.get("completion_blocks")
        if input_blocks is None or completion_blocks is None:
            # Backward-compat: treat each symbol as its own block.
            symbols = (
                list(single_sample["input_symbols"])
                + list(single_sample["completion_symbols"])
            )
            blocks = [[s] for s in symbols]
        else:
            blocks = list(input_blocks) + list(completion_blocks)
        return self._build_layout(blocks)

    def _slot_origin(self, slot_idx: int, layout: dict) -> tuple[int, int]:
        """Top-left pixel of slot `slot_idx` in image coordinates."""
        return layout["cell_origins_x"][slot_idx], layout["y_top"]

    def _place_strokes(
        self,
        strokes: list[list[tuple[float, float]]],
        slot_idx: int,
        layout: dict[str, int],
    ) -> list[list[tuple[float, float]]]:
        ox, oy = self._slot_origin(slot_idx, layout)
        return [[(p[0] + ox, p[1] + oy) for p in s] for s in strokes]

    @staticmethod
    def _strokes_to_paths(strokes: list[list[tuple[float, float]]]) -> list[str]:
        """Convert strokes to `<path d="M x y L x y …"/>` strings with integer coords."""
        out = []
        for stroke in strokes:
            if len(stroke) < 2:
                continue
            x0, y0 = stroke[0]
            d = f"M {int(round(x0))} {int(round(y0))}"
            for x, y in stroke[1:]:
                d += f" L {int(round(x))} {int(round(y))}"
            out.append(f'<path d="{d}"/>')
        return out

    def _placed_strokes_for_sequence(
        self,
        symbols: list,
        variant_indices: list[int],
        slot_offset: int,
        layout: dict[str, int],
    ) -> list[list[tuple[float, float]]]:
        """Return placed (post-undersample, post-normalise) strokes in image coords.

        Same pipeline ``_paths_for_sequence`` walks, but stops one step earlier
        so callers (visualisations, debugging tools) can inspect the actual
        control points that will end up in the SVG paths.
        """
        out: list[list[tuple[float, float]]] = []
        step = self.control_point_keep_step
        for i, (sym, vi) in enumerate(zip(symbols, variant_indices)):
            variants_for_sym = self._get_variants(sym)
            raw_strokes = variants_for_sym[vi % len(variants_for_sym)]
            if step > 1:
                raw_strokes = [
                    self._undersample_stroke(s, step) for s in raw_strokes
                ]
            strokes = self._normalise(raw_strokes, out_size=layout["cell_size"])
            placed = self._place_strokes(strokes, slot_offset + i, layout)
            out.extend(placed)
        return out

    def _paths_for_sequence(
        self,
        symbols: list,
        variant_indices: list[int],
        slot_offset: int,
        layout: dict[str, int],
    ) -> list[str]:
        """Build SVG paths for `symbols` (ints and/or strings) starting at `slot_offset`."""
        placed = self._placed_strokes_for_sequence(
            symbols, variant_indices, slot_offset, layout
        )
        return self._strokes_to_paths(placed)

    def get_placed_strokes(self, single_sample: dict) -> dict:
        """Public helper: return placed control-point strokes for a sample.

        Returns a dict with keys ``"input"`` and ``"completion"``, each a list
        of strokes (a stroke is a list of ``(x, y)`` floats in image coords)
        that match exactly what gets serialised to SVG. Useful for overlay
        visualisations (e.g. plotting every retained control point on top of
        the rendered image) — in mixed mode the call is forwarded to the
        sub-bench that owns the sample's task.
        """
        if self.task_name == "mixed":
            return self._delegate(single_sample).get_placed_strokes(single_sample)
        layout = self._layout_for_sample(single_sample)
        n_input = len(single_sample["input_symbols"])
        input_strokes = self._placed_strokes_for_sequence(
            single_sample["input_symbols"],
            single_sample["input_variants"],
            slot_offset=0,
            layout=layout,
        )
        completion_strokes = self._placed_strokes_for_sequence(
            single_sample["completion_symbols"],
            single_sample["completion_variants"],
            slot_offset=n_input,
            layout=layout,
        )
        return {"input": input_strokes, "completion": completion_strokes}

    # ────────────────────────────────────────────────────────────────────────
    # Deduplication
    # ────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _logical_key(sample: dict) -> tuple:
        """Return a hashable key uniquely identifying the logical content.

        Two samples with the same logical key produce the same mathematical
        problem (same visible numbers, same answer) even if rendered with
        different handwriting variants. This is used by ``create_dataset_split``
        to ensure no logical duplicates appear in the dataset.
        """
        task = sample["task_name"]
        if task == "append_next":
            return (
                task,
                sample["progression_kind"],
                sample["progression_param"],
                sample["progression_start"],
                sample["progression_direction"],
                len(sample["input_numbers"]),
            )
        elif task == "mirror":
            return (task, tuple(sample["input_digits"]))
        elif task == "arithmetic":
            return (task, sample["op"], sample["a"], sample["b"])
        else:
            # Generic fallback for any future / re-enabled tasks.
            return (
                task,
                tuple(sample["input_symbols"]),
                tuple(sample["completion_symbols"]),
            )

    def _estimate_logical_space_size(self) -> dict[str, int]:
        """Estimate the number of unique logical outcomes per active task.

        Used for informative logging when deduplication is enabled. The
        estimates are exact for arithmetic and append_next (with both
        directions counted separately), and exact for mirror.
        """
        # ── Mixed mode: aggregate from sub-benchmarks ──
        if self.task_name == "mixed":
            sizes: dict[str, int] = {}
            for name, sub in self._sub_benches.items():
                sub_sizes = sub._estimate_logical_space_size()
                sizes.update(sub_sizes)
            return sizes

        sizes: dict[str, int] = {}

        # ── append_next ──
        if self.task_name == "append_next":
            count = 0
            n_min, n_max = self.append_next_input_len
            max_val = self.append_next_max_value
            step_lo, step_hi = self.append_next_arithmetic_step_range
            step_hi_eff = min(step_hi, max_val)
            for n_input in range(n_min, n_max + 1):
                n_total = n_input + 1
                if "arithmetic" in self.append_next_progressions:
                    for d in range(step_lo, step_hi_eff + 1):
                        a0_hi = max_val - (n_total - 1) * d
                        if a0_hi >= 0:
                            count += a0_hi + 1  # a_0 in [0, a0_hi]
                if "geometric" in self.append_next_progressions:
                    r_lo, r_hi = self.append_next_geometric_ratio_range
                    for r in range(r_lo, r_hi + 1):
                        last_factor = r ** (n_total - 1)
                        a0_hi = max_val // last_factor
                        if a0_hi >= 1:
                            count += a0_hi  # a_0 in [1, a0_hi]
            # × 2 for ascending / descending
            sizes["append_next"] = count * 2

        # ── mirror ──
        if self.task_name == "mirror":
            lo, hi = self.digit_range
            sizes["mirror"] = sum(10 ** n for n in range(lo, hi + 1))

        # ── arithmetic ──
        if self.task_name == "arithmetic":
            a_min, a_max = self.operand_range
            span = a_max - a_min + 1
            arith_count = 0
            for op in self.arithmetic_ops:
                if op == "minus":
                    arith_count += span * (span + 1) // 2
                else:
                    arith_count += span * span
                sizes["arithmetic"] = arith_count

        return sizes

    # ────────────────────────────────────────────────────────────────────────
    # Sampling
    # ────────────────────────────────────────────────────────────────────────

    def _assign_variant_indices(
        self, symbols: list, rng: random.Random, counter_start: int | None = None
    ) -> tuple[list[int], int]:
        """
        Walk a growing counter across symbols so consecutive slots tend to pick
        different recorded variants (matches the existing append-task behaviour).
        Returns (variant_indices, next_counter).
        """
        counter = rng.randrange(1000) if counter_start is None else counter_start
        indices = []
        for sym in symbols:
            n_var = len(self._get_variants(sym))
            indices.append(counter % n_var)
            counter += 1
        return indices, counter

    def _assign_input_completion_variants(
        self, input_symbols: list, completion_symbols: list, rng: random.Random
    ) -> tuple[list[int], list[int]]:
        """Assign style (variant) indices for a sample's input + completion.

        Two modes, selected by ``self.same_style_per_sample``:

        * **per-symbol** (default): the original rolling-counter behaviour — a
          growing counter walks the input symbols then continues across the
          completion, so *adjacent* slots tend to pick different recorded
          variants. Preserved bit-for-bit so existing datasets are unchanged.
        * **same-style-per-sample**: pick ONE variant index per *distinct*
          symbol value (uniformly at random from that symbol's bank) and reuse
          it for every occurrence across BOTH input and completion. So a
          repeated digit (e.g. both ``1``s in ``11``) is always rendered with
          the identical trace within a sample, while different samples draw
          different styles. Used by the pendigits (v2) banks, where each
          "variant" is a whole independent handwriting sample and mixing styles
          inside one number is undesirable.
        """
        if not self.same_style_per_sample:
            input_variants, counter = self._assign_variant_indices(input_symbols, rng)
            completion_variants, _ = self._assign_variant_indices(
                completion_symbols, rng, counter_start=counter
            )
            return input_variants, completion_variants

        style_by_symbol: dict = {}

        def _idx(sym):
            if sym not in style_by_symbol:
                style_by_symbol[sym] = rng.randrange(len(self._get_variants(sym)))
            return style_by_symbol[sym]

        input_variants = [_idx(s) for s in input_symbols]
        completion_variants = [_idx(s) for s in completion_symbols]
        return input_variants, completion_variants

    def _build_mirror_sample(
        self, rng: random.Random, input_digits: list[int]
    ) -> dict:
        """Materialise a mirror sample from a fixed input digit list.

        ``rng`` is only consumed for variant-index assignment (logical content
        is fully determined by ``input_digits``), so deterministic callers can
        pass an rng seeded from their enumeration key.
        """
        input_digits = list(input_digits)
        output_digits = self.task["fn"](input_digits)
        n = len(input_digits)
        assert output_digits[:n] == input_digits, (
            f"Task '{self.task_name}' does not prepend the input — this code path "
            f"currently only supports append-style tasks."
        )
        completion_digits = output_digits[n:]

        input_variants, completion_variants = self._assign_input_completion_variants(
            input_digits, completion_digits, rng
        )
        input_blocks      = [[d] for d in input_digits]
        completion_blocks = [[d] for d in completion_digits]
        return {
            "task_name":           self.task_name,
            "input_digits":        input_digits,
            "completion_digits":   completion_digits,
            "input_symbols":       list(input_digits),
            "completion_symbols":  list(completion_digits),
            "input_variants":      input_variants,
            "completion_variants": completion_variants,
            "input_blocks":        input_blocks,
            "completion_blocks":   completion_blocks,
        }

    def _sample_simple_sequence_from_rng(self, rng: random.Random) -> dict:
        """Sample mirror (the only remaining append-style task with ``fn``)."""
        n = rng.randint(*self.digit_range)
        input_digits = [rng.randrange(10) for _ in range(n)]
        return self._build_mirror_sample(rng, input_digits)

    def _sample_repeat_index_from_rng(self, rng: random.Random) -> dict:
        """Sample repeat_last (currently disabled in TASKS but kept for re-enable).

        The prompt (built per-sample by ``create_user_task``) tells the model
        which positional digit to repeat — e.g. "Append a copy of the second
        digit". The GT is a single-digit completion: the digit at that index.
        ``repeat_index`` is stored 0-based on the sample for downstream
        formatting.
        """
        n = rng.randint(*self.digit_range)
        input_digits = [rng.randrange(10) for _ in range(n)]
        # Force the chosen digit to be unique inside the input — otherwise
        # both "first" and "third" would resolve to the same answer and the
        # task can't distinguish position from content.
        repeat_index = rng.randrange(n)
        chosen = input_digits[repeat_index]
        for i in range(n):
            if i != repeat_index:
                while input_digits[i] == chosen:
                    input_digits[i] = rng.randrange(10)
        completion_digits = [input_digits[repeat_index]]

        input_variants, _ = self._assign_variant_indices(input_digits, rng)
        # GT must reuse the *exact* recorded handwriting of the chosen input
        # digit — same variant index → same strokes. This makes the task
        # truly a "copy" rather than "produce another rendering of the same
        # numeral".
        completion_variants = [input_variants[repeat_index]]
        input_blocks      = [[d] for d in input_digits]
        completion_blocks = [[d] for d in completion_digits]
        return {
            "task_name":           self.task_name,
            "repeat_index":        repeat_index,         # 0-based
            "input_digits":        input_digits,
            "completion_digits":   completion_digits,
            "input_symbols":       list(input_digits),
            "completion_symbols":  list(completion_digits),
            "input_variants":      input_variants,
            "completion_variants": completion_variants,
            "input_blocks":        input_blocks,
            "completion_blocks":   completion_blocks,
        }

    def _build_progression_sample(
        self,
        rng: random.Random,
        kind: str,
        param: int,
        a0: int,
        n_input: int,
        direction: str = "ascending",
    ) -> dict:
        """Materialise a progression sample once (kind, param, a_0, n_input) are picked.

        ``direction`` is ``"ascending"`` (sequence grows; the answer is the
        largest term) or ``"descending"`` (sequence shrinks; the answer is the
        smallest term — the original ``a_0`` of the underlying ascending
        generator).
        """
        if kind == "arithmetic":
            terms = [a0 + i * param for i in range(n_input + 1)]
        elif kind == "geometric":
            terms = [a0 * (param ** i) for i in range(n_input + 1)]
        else:
            raise ValueError(f"Unsupported progression kind '{kind}'.")

        if direction == "descending":
            # The same canonical (kind, param, a_0) generator, presented in
            # reverse so the visible sequence decreases. Last shown number is
            # the second-smallest term; the answer is the smallest one (a_0).
            terms = list(reversed(terms))
        elif direction != "ascending":
            raise ValueError(
                f"direction must be 'ascending' or 'descending'; got {direction!r}."
            )

        input_numbers      = terms[:-1]
        completion_numbers = terms[-1:]

        input_blocks      = [[int(c) for c in str(num)] for num in input_numbers]
        completion_blocks = [[int(c) for c in str(num)] for num in completion_numbers]

        input_symbols      = [d for block in input_blocks      for d in block]
        completion_symbols = [d for block in completion_blocks for d in block]

        input_variants, completion_variants = self._assign_input_completion_variants(
            input_symbols, completion_symbols, rng
        )

        return {
            "task_name":             self.task_name,
            "progression_kind":      kind,
            "progression_param":     param,
            "progression_start":     a0,
            "progression_direction": direction,
            "input_numbers":         input_numbers,
            "completion_numbers":    completion_numbers,
            "input_digits":          input_symbols,
            "completion_digits":     completion_symbols,
            "input_symbols":         input_symbols,
            "completion_symbols":    completion_symbols,
            "input_variants":        input_variants,
            "completion_variants":   completion_variants,
            "input_blocks":          input_blocks,
            "completion_blocks":     completion_blocks,
        }

    def _try_sample_easy_ap_from_rng(
        self,
        rng: random.Random,
        n_min: int,
        n_max: int,
        max_val: int,
        direction: str = "ascending",
    ) -> dict | None:
        """
        Try to sample a didactic AP — a_0 in ``easy_start_range`` AND step in
        ``easy_step_range``. Returns ``None`` if no feasible (n_input, d, a_0)
        triple exists under the current configuration so the caller can fall
        back to the general sampler.
        """
        es_lo, es_hi = self.append_next_easy_step_range
        ea_lo, ea_hi = self.append_next_easy_start_range

        # Intersect the easy step range with the configured AP step range so a
        # user-narrowed ``arithmetic_step_range`` is still respected.
        cfg_lo, cfg_hi = self.append_next_arithmetic_step_range
        es_lo = max(es_lo, cfg_lo)
        es_hi = min(es_hi, cfg_hi, max_val)
        if es_lo > es_hi:
            return None

        candidates: list[tuple[int, int, int, int, float]] = []
        for n_input in range(n_min, n_max + 1):
            n_total = n_input + 1
            for d in range(es_lo, es_hi + 1):
                a0_max_feasible = max_val - (n_total - 1) * d
                a0_lo = max(1, ea_lo)
                a0_hi = min(ea_hi, a0_max_feasible)
                if a0_lo <= a0_hi:
                    # Same linear-decay weighting on step inside easy mode so
                    # step=1 still dominates (otherwise large easy steps would
                    # over-represent because they admit fewer a_0 values).
                    weighting = self.append_next_arithmetic_step_weighting
                    if weighting == "uniform":
                        w = 1.0
                    elif weighting == "linear_decay":
                        w = float(es_hi - d + 1)
                    else:  # "harmonic"
                        w = 1.0 / d
                    candidates.append((n_input, d, a0_lo, a0_hi, w))

        if not candidates:
            return None

        weights = [c[4] for c in candidates]
        n_input, d, a0_lo, a0_hi, _ = rng.choices(candidates, weights=weights, k=1)[0]
        a0 = rng.randint(a0_lo, a0_hi)
        return self._build_progression_sample(
            rng, kind="arithmetic", param=d, a0=a0, n_input=n_input, direction=direction,
        )

    def _sample_progression_from_rng(
        self, rng: random.Random, direction: str
    ) -> dict:
        """Sample an arithmetic / geometric progression for append_next.

        ``direction='ascending'`` shows ``a_0..a_{n_input-1}`` and asks for the
        larger ``a_{n_input}``. ``direction='descending'`` flips the visible
        sequence so it shows ``a_{n_input}..a_1`` and asks for the smaller
        ``a_0``. The same underlying progression is sampled either way; only
        the rendering order and the location of the answer change.

        Sampling strategy
        -----------------
        Easy mode (default 75%) forces a didactic small-start small-step AP.
        Otherwise we enumerate every feasible ``(kind, n_input, parameter)``
        triple, pick a kind uniformly, then a candidate within the kind with
        AP-step weighting (default linear-decay so step 1 dominates), then a
        feasible ``a_0`` biased toward the configured low range. This avoids
        rejection sampling and keeps coverage balanced across kinds.
        """
        n_min, n_max = self.append_next_input_len
        max_val      = self.append_next_max_value

        # ── Easy mode ────────────────────────────────────────────────
        # With high probability, force a didactic small-start small-step AP
        # like ``3, 4, 5 → 6`` or ``2, 4, 6, 8 → 10``. We try this branch first
        # and fall through to the general sampler if the configured ranges
        # don't intersect the feasibility space (e.g. user passed a
        # max_value too small to fit any easy AP).
        if (
            "arithmetic" in self.append_next_progressions
            and self.append_next_easy_mode_prob > 0.0
            and rng.random() < self.append_next_easy_mode_prob
        ):
            easy = self._try_sample_easy_ap_from_rng(
                rng, n_min, n_max, max_val, direction=direction
            )
            if easy is not None:
                return easy

        # Build per-kind candidate lists separately so each progression *kind*
        # gets equal weight in the final sample. Within a kind, candidates may
        # carry sampling weights (used by AP step weighting).
        # Each candidate: (n_input, param, a0_lo, a0_hi, weight).
        per_kind: dict[str, list[tuple[int, int, int, int, float]]] = {}

        step_lo, step_hi = self.append_next_arithmetic_step_range
        step_hi_eff = min(step_hi, max_val)
        weighting = self.append_next_arithmetic_step_weighting

        def _step_weight(d: int) -> float:
            if weighting == "uniform":
                return 1.0
            if weighting == "linear_decay":
                # smaller d → larger weight; weights = step_hi_eff..1
                return float(step_hi_eff - d + 1)
            # "harmonic"
            return 1.0 / d

        for n_input in range(n_min, n_max + 1):
            n_total = n_input + 1
            if "arithmetic" in self.append_next_progressions:
                # Positive integer step only — sequences always grow in
                # canonical (ascending) form. With d > 0, the feasibility
                # constraint reduces to 0 <= a_0 <= max_val - (n_total - 1)*d.
                for d in range(step_lo, step_hi_eff + 1):
                    last_offset = (n_total - 1) * d
                    a0_lo = 0
                    a0_hi = max_val - last_offset
                    if a0_lo <= a0_hi:
                        per_kind.setdefault("arithmetic", []).append(
                            (n_input, d, a0_lo, a0_hi, _step_weight(d))
                        )
            if "geometric" in self.append_next_progressions:
                r_lo, r_hi = self.append_next_geometric_ratio_range
                # Integer ratios r >= 2; require a_0 >= 1 and last term <= max_val.
                for r in range(r_lo, r_hi + 1):
                    last_factor = r ** (n_total - 1)
                    if last_factor < 1:
                        continue
                    a0_hi = max_val // last_factor
                    if a0_hi >= 1:
                        per_kind.setdefault("geometric", []).append(
                            (n_input, r, 1, a0_hi, 1.0)
                        )

        non_empty_kinds = [k for k, v in per_kind.items() if v]
        if not non_empty_kinds:
            raise RuntimeError(
                "No valid append_next progression configurations given the "
                f"current settings: progressions={self.append_next_progressions}, "
                f"input_len={self.append_next_input_len}, "
                f"max_value={self.append_next_max_value}, "
                f"geometric_ratio_range={self.append_next_geometric_ratio_range}."
            )

        kind = rng.choice(non_empty_kinds)
        cands = per_kind[kind]
        weights = [c[4] for c in cands]
        n_input, param, a0_lo, a0_hi, _ = rng.choices(cands, weights=weights, k=1)[0]

        # Bias the start value toward the configured low range with probability
        # ``append_next_low_start_prob``. If the intersection is empty (e.g. a
        # large step pushes a_0 below the low range's minimum), fall back to
        # the full feasibility range so we don't drop the candidate.
        sample_lo, sample_hi = a0_lo, a0_hi
        if (
            self.append_next_low_start_range is not None
            and rng.random() < self.append_next_low_start_prob
        ):
            low_lo, low_hi = self.append_next_low_start_range
            inter_lo = max(a0_lo, low_lo)
            inter_hi = min(a0_hi, low_hi)
            if inter_lo <= inter_hi:
                sample_lo, sample_hi = inter_lo, inter_hi
        a0 = rng.randint(sample_lo, sample_hi)

        return self._build_progression_sample(
            rng, kind=kind, param=param, a0=a0, n_input=n_input, direction=direction,
        )

    def _build_arithmetic_sample(
        self, rng: random.Random, op: str, a: int, b: int
    ) -> dict:
        """Materialise an arithmetic sample from fixed ``(op, a, b)`` operands.

        ``rng`` is only used for variant selection. Caller is responsible for
        passing operands consistent with the op semantics (``a >= b`` for
        ``minus`` so the result stays non-negative).
        """
        if op == "plus":
            result = a + b
        elif op == "minus":
            if a < b:
                raise ValueError(
                    f"_build_arithmetic_sample: 'minus' requires a >= b, got a={a}, b={b}."
                )
            result = a - b
        elif op == "times":
            result = a * b
        else:
            raise ValueError(f"Unsupported op '{op}'.")

        # Each operand and the result is split into its constituent decimal
        # digits so they render across one slot per digit (e.g. 23 → [2, 3],
        # 9801 → [9, 8, 0, 1]). No leading zeros — str(7) gives a single slot.
        a_digits      = [int(c) for c in str(a)]
        b_digits      = [int(c) for c in str(b)]
        result_digits = [int(c) for c in str(result)]

        # Block layout: each multi-digit number becomes one block with tight
        # intra-block spacing; operator and '=' each get their own block so
        # they sit cleanly between operand blocks at full inter-block padding.
        input_blocks      = [list(a_digits), [op], list(b_digits), ["equal"]]
        completion_blocks = [list(result_digits)]

        input_symbols      = [s for block in input_blocks      for s in block]
        completion_symbols = [s for block in completion_blocks for s in block]

        input_variants, completion_variants = self._assign_input_completion_variants(
            input_symbols, completion_symbols, rng
        )

        return {
            "task_name":           self.task_name,
            "op":                  op,
            "a":                   a,
            "b":                   b,
            "result":              result,
            "input_digits":        a_digits + b_digits,
            "completion_digits":   result_digits,
            "input_symbols":       input_symbols,
            "completion_symbols":  completion_symbols,
            "input_variants":      input_variants,
            "completion_variants": completion_variants,
            "input_blocks":        input_blocks,
            "completion_blocks":   completion_blocks,
        }

    def _sample_arithmetic_from_rng(self, rng: random.Random) -> dict:
        """Sample an arithmetic expression 'a op b =' with result digit(s) as GT.

        Operands are sampled from ``self.operand_range`` (default 0..99), so
        each operand may render across one or two slots. Results may be 1-4
        digits (e.g. ``99 × 99 = 9801``). The shared layout helper computes
        the slot grid from the actual symbol count, so wider samples shrink
        the cell size automatically and narrower samples keep the margins.
        """
        op = rng.choice(self.arithmetic_ops)
        a_min, a_max = self.operand_range
        a = rng.randint(a_min, a_max)
        b = rng.randint(a_min, a_max)
        # Keep subtraction non-negative to avoid introducing a sign in the result.
        if op == "minus" and a < b:
            a, b = b, a
        return self._build_arithmetic_sample(rng, op, a, b)

    def _sample_from_rng(self, rng: random.Random) -> dict:
        if self.task_name == "mixed":
            # Pick a sub-task uniformly from the active set, then delegate.
            chosen = rng.choice(self.mixed_active_tasks)
            return self._sub_benches[chosen]._sample_from_rng(rng)
        if self.task_name == "arithmetic":
            return self._sample_arithmetic_from_rng(rng)
        if self.task_name == "append_next":
            # Direction is chosen per sample. Default 50/50, configurable via
            # ``append_next_descending_prob``.
            direction = (
                "descending"
                if rng.random() < self.append_next_descending_prob
                else "ascending"
            )
            return self._sample_progression_from_rng(rng, direction=direction)
        if self.task_name == "append_prev":
            # Disabled in TASKS but kept here for easy re-enable: would always
            # use direction="descending".
            return self._sample_progression_from_rng(rng, direction="descending")
        if self.task_name == "repeat_last":
            return self._sample_repeat_index_from_rng(rng)
        return self._sample_simple_sequence_from_rng(rng)

    def create_single_random_sample(self, seed: int) -> dict:
        rng = random.Random(seed)
        return self._sample_from_rng(rng)

    # ────────────────────────────────────────────────────────────────────────
    # Deterministic per-subtask enumeration
    #
    # The random sampler above is uniform across active subtasks, but the
    # subtasks have very different logical-space sizes (arithmetic ~25k vs
    # append_next ~3k under current defaults). When you want a fixed number of
    # samples per subtask — e.g. to balance training data without burning the
    # arithmetic budget on duplicates — use ``create_dataset_split_per_subtask``
    # which walks every (subtask, logical-key) tuple in deterministic order.
    # ────────────────────────────────────────────────────────────────────────

    def _iter_subtask_logical_keys(self, subtask: str):
        """Yield every unique logical key for ``subtask`` in deterministic order.

        A "logical key" is a subtask-specific tuple that uniquely identifies a
        sample independent of handwriting variant selection. Two samples with
        the same logical key represent the same mathematical problem rendered
        with possibly different recorded strokes.
        """
        if subtask == "arithmetic":
            a_lo, a_hi = self.operand_range
            for op in self.arithmetic_ops:
                for a in range(a_lo, a_hi + 1):
                    for b in range(a_lo, a_hi + 1):
                        # Keep subtraction non-negative — same constraint the
                        # random sampler enforces by swapping operands.
                        if op == "minus" and a < b:
                            continue
                        yield ("arithmetic", op, a, b)
        elif subtask == "mirror":
            from itertools import product
            for n in range(self.digit_range[0], self.digit_range[1] + 1):
                for digits in product(range(10), repeat=n):
                    yield ("mirror", digits)
        elif subtask == "append_next":
            n_min, n_max = self.append_next_input_len
            max_val      = self.append_next_max_value
            for direction in ("ascending", "descending"):
                for n_input in range(n_min, n_max + 1):
                    n_total = n_input + 1
                    if "arithmetic" in self.append_next_progressions:
                        step_lo, step_hi = self.append_next_arithmetic_step_range
                        step_hi_eff = min(step_hi, max_val)
                        for d in range(step_lo, step_hi_eff + 1):
                            a0_hi = max_val - (n_total - 1) * d
                            for a0 in range(0, a0_hi + 1):
                                yield (
                                    "append_next", "arithmetic", d, a0,
                                    n_input, direction,
                                )
                    if "geometric" in self.append_next_progressions:
                        r_lo, r_hi = self.append_next_geometric_ratio_range
                        for r in range(r_lo, r_hi + 1):
                            last_factor = r ** (n_total - 1)
                            a0_hi = max_val // last_factor
                            for a0 in range(1, a0_hi + 1):
                                yield (
                                    "append_next", "geometric", r, a0,
                                    n_input, direction,
                                )
        else:
            raise ValueError(
                f"Unknown subtask {subtask!r}. Known: arithmetic, mirror, "
                f"append_next."
            )

    def _materialize_logical_key(self, key: tuple, seed: int) -> dict:
        """Build a full sample dict from a logical key.

        The rng is seeded deterministically from ``(seed, key)`` so the recorded
        handwriting variants picked for a given key are reproducible across
        runs but still vary across samples within a single run.
        """
        payload = f"{seed}|{key}".encode("utf-8")
        sample_seed = int.from_bytes(hashlib.md5(payload).digest()[:8], "big")
        rng = random.Random(sample_seed)
        head = key[0]
        if head == "arithmetic":
            _, op, a, b = key
            return self._build_arithmetic_sample(rng, op, a, b)
        if head == "mirror":
            _, digits = key
            return self._build_mirror_sample(rng, list(digits))
        if head == "append_next":
            _, kind, param, a0, n_input, direction = key
            return self._build_progression_sample(
                rng,
                kind=kind, param=param, a0=a0,
                n_input=n_input, direction=direction,
            )
        raise ValueError(f"Unknown logical-key head {head!r}.")

    def get_max_per_subtask(self) -> dict[str, int]:
        """Return ``{subtask: max_unique_samples}`` under current parameters.

        Thin wrapper around ``_estimate_logical_space_size`` exposed for
        callers writing YAMLs — handy for picking per-subtask counts that fit
        inside each space.
        """
        return self._estimate_logical_space_size()

    def create_dataset_split_per_subtask(
        self,
        per_subtask_counts: dict[str, dict[str, int]],
        seed: int = 0,
        splits: list[str] = ["train", "test", "validation"],
    ) -> dict[str, list]:
        """Deterministic per-subtask dataset generation.

        Parameters
        ----------
        per_subtask_counts
            Mapping ``{subtask_name: {split_name: count}}``. Subtasks missing
            from the dict are skipped. Split counts missing from a subtask
            default to 0.
        seed
            Base seed for both sample selection and handwriting variant
            selection. The full logical-key space is enumerated, shuffled
            deterministically from this seed, then sliced into splits — so which
            problems appear (and their train/test/val assignment) is fully
            reproducible for a given seed, but no longer a structured prefix of
            the enumeration. This keeps each split an IID sample of the space
            (mixing ops, directions and lengths) instead of a biased tail.
        splits
            Output split names; the returned dict has exactly these keys. The
            order also defines how the shuffled samples are distributed —
            ``splits=["train", "test", "validation"]`` assigns the first
            ``counts["train"]`` selected samples to train, the next
            ``counts["test"]`` to test, and so on. Slices are disjoint, so no
            sample is shared across splits.

        Raises
        ------
        RuntimeError
            If any subtask is asked for more samples than its logical space
            contains. The error message names the offending subtask and the
            available maximum.
        """
        if self.task_name != "mixed":
            raise RuntimeError(
                "create_dataset_split_per_subtask is only meaningful on a "
                "mixed-mode DigitTasks instance (task_name='mixed')."
            )

        unknown = [
            t for t in per_subtask_counts if t not in self.mixed_active_tasks
        ]
        if unknown:
            raise ValueError(
                f"Unknown subtask(s) in per_subtask_counts: {unknown}. "
                f"Active subtasks for this benchmark: "
                f"{list(self.mixed_active_tasks)}."
            )

        max_counts = self.get_max_per_subtask()
        dataset: dict[str, list] = {split: [] for split in splits}

        for subtask in self.mixed_active_tasks:
            counts_for_subtask = per_subtask_counts.get(subtask, {})
            per_split = [
                int(counts_for_subtask.get(split, 0)) for split in splits
            ]
            total_needed = sum(per_split)
            if total_needed == 0:
                continue

            available = max_counts.get(subtask, 0)
            if total_needed > available:
                raise RuntimeError(
                    f"Subtask '{subtask}' has at most {available} unique "
                    f"logical samples available under current parameters, "
                    f"but {total_needed} were requested "
                    f"(per-split: {dict(zip(splits, per_split))}). "
                    f"Reduce the requested count or widen the parameter "
                    f"ranges (e.g. operand_range, digit_range, "
                    f"append_next_input_len)."
                )

            sub = self._sub_benches[subtask]
            # Enumerate the full logical-key space, then shuffle deterministically
            # (seeded) before slicing into splits. The enumeration order is
            # structured (op-major for arithmetic, direction-major for
            # append_next, length-major for mirror), so a sequential prefix slice
            # would put a biased, non-representative tail into test/val and drop
            # whole categories (e.g. multiplication) past the cutoff entirely.
            # Shuffling first makes every split an IID sample of the space while
            # keeping train/test/val disjoint.
            all_keys = list(sub._iter_subtask_logical_keys(subtask))
            shuffle_payload = f"{seed}|{subtask}|shuffle".encode("utf-8")
            shuffle_seed = int.from_bytes(
                hashlib.md5(shuffle_payload).digest()[:8], "big"
            )
            random.Random(shuffle_seed).shuffle(all_keys)
            materialised = [
                sub._materialize_logical_key(key, seed=seed)
                for key in all_keys[:total_needed]
            ]

            offset = 0
            for split, n in zip(splits, per_split):
                dataset[split].extend(materialised[offset : offset + n])
                offset += n

            logger.info(
                "Subtask '%s': enumerated %d unique samples "
                "(per-split: %s) out of %d available.",
                subtask, total_needed,
                dict(zip(splits, per_split)),
                available,
            )

        return dataset

    def create_dataset_split(
        self,
        seed: int = 0,
        splits: list[str] = ["train", "test", "validation"],
        num_samples=[4000, 10, 400],
        deduplicate: bool = True,
        deduplicate_across_splits: bool = True,
        max_retries: int = 200,
    ) -> dict[str, list]:
        """Build a deterministic per-split dataset with deduplication.

        ``num_samples`` accepts two shapes:

        * ``list[int]`` — legacy mode. Per-split totals; subtasks (in mixed
          mode) are sampled uniformly at random. Existing behaviour.
        * ``dict[str, dict[str, int]]`` — per-subtask deterministic mode.
          Keys are subtask names (e.g. ``"arithmetic"``, ``"mirror"``,
          ``"append_next"``) and values are ``{split_name: count}`` mappings.
          Each subtask's logical-key space is enumerated, shuffled
          deterministically (seeded), and the first ``sum(counts)`` samples are
          sliced into the requested splits. See
          ``create_dataset_split_per_subtask`` for the full contract.

        Parameters
        ----------
        seed : base seed for deterministic generation.
        splits : list of split names.
        num_samples : per-split totals (list) or per-subtask per-split mapping
            (dict). See above.
        deduplicate : if True (default), no two samples in the dataset share
            the same logical content (same progression params, same digit
            sequence, or same arithmetic operands). Only used in the legacy
            random-sampling path; the per-subtask path enumerates unique keys
            so deduplication is automatic.
        deduplicate_across_splits : if True (default) and deduplicate is True,
            uniqueness is enforced *globally* across all splits — so no
            validation sample can repeat any training sample.
        max_retries : maximum number of re-draws per slot before raising a
            RuntimeError. If the logical sample space is too small for the
            requested number of unique samples, this prevents infinite loops
            and gives a clear error message.

        Returns
        -------
        dict mapping split names to lists of sample dicts.
        """
        # ── Per-subtask deterministic mode ──
        # When `num_samples` is a dict, treat it as a per-subtask mapping and
        # hand off to the deterministic enumerator. This keeps existing call
        # sites (e.g. `generate_benchmark_dataset`) working without a signature
        # change — they just need to pass a dict instead of a list.
        if isinstance(num_samples, dict):
            return self.create_dataset_split_per_subtask(
                per_subtask_counts=num_samples,
                seed=seed,
                splits=splits,
            )

        assert len(splits) == len(num_samples), (
            "splits and num_samples must have the same length"
        )

        # ── Space-size warning ──
        if deduplicate:
            space_sizes = self._estimate_logical_space_size()
            total_requested = sum(num_samples)
            total_space = sum(space_sizes.values())
            if total_requested > total_space * 0.8:
                logger.warning(
                    f"Requesting {total_requested} unique samples but estimated "
                    f"logical space is only ~{total_space} "
                    f"(per-task: {space_sizes}). Deduplication may require many "
                    f"retries or fail. Consider widening parameter ranges."
                )
            for task_name, size in space_sizes.items():
                # In mixed mode, each task gets ~total/n_tasks samples.
                if self.task_name == "mixed":
                    expected_per_task = total_requested / len(self.mixed_active_tasks)
                else:
                    expected_per_task = total_requested
                if task_name == self.task_name or self.task_name == "mixed":
                    if expected_per_task > size * 0.8:
                        logger.warning(
                            f"Task '{task_name}' has ~{size} unique outcomes but "
                            f"~{int(expected_per_task)} samples are expected for it. "
                            f"Retries will be frequent."
                        )

        # ── Sampling with deduplication ──
        dataset = {split: [] for split in splits}
        global_seen: set[tuple] = set()

        for split_name, n in zip(splits, num_samples):
            # Choose the seen-set: global (across splits) or per-split.
            if deduplicate and deduplicate_across_splits:
                seen = global_seen
            elif deduplicate:
                seen = set()
            else:
                seen = None  # type: ignore[assignment]

            for i in range(n):
                sample = None
                for retry in range(max_retries):
                    # Deterministic seed incorporates the retry counter so
                    # re-draws are reproducible and don't repeat the same
                    # candidate.
                    key = (
                        f"{seed}|{self.task_name}|{split_name}|{i}|{retry}"
                        .encode("utf-8")
                    )
                    sample_seed = int.from_bytes(
                        hashlib.md5(key).digest()[:8], "big"
                    )
                    candidate = self.create_single_random_sample(sample_seed)

                    if not deduplicate:
                        sample = candidate
                        break

                    lk = self._logical_key(candidate)
                    if lk not in seen:
                        seen.add(lk)
                        sample = candidate
                        break
                else:
                    raise RuntimeError(
                        f"Could not find a unique sample for "
                        f"split='{split_name}', index={i} after {max_retries} "
                        f"retries. The logical sample space is likely too small "
                        f"for {n} unique samples in this split (plus "
                        f"{len(global_seen)} already used by earlier splits). "
                        f"Estimated space sizes: "
                        f"{self._estimate_logical_space_size()}. "
                        f"Consider widening parameter ranges or reducing "
                        f"num_samples."
                    )

                dataset[split_name].append(sample)

        if deduplicate:
            logger.info(
                f"Dataset created with {len(global_seen)} unique logical samples "
                f"across {len(splits)} splits."
            )

        return dataset

    # ────────────────────────────────────────────────────────────────────────
    # Prompts / GT / image
    #
    # In mixed mode the parent benchmark holds one sub-instance per active
    # task. Per-sample methods read ``sample["task_name"]`` and dispatch to
    # the matching sub-instance so the right prompt, GT and rendering are
    # produced for that sample's task.
    # ────────────────────────────────────────────────────────────────────────

    def create_user_task(self, single_sample) -> str:
        if self.task_name == "mixed":
            # Share augmentation state with the sub-instance so the delegated
            # prompt is drawn from the same (seeded) stream as this benchmark.
            sub = self._delegate(single_sample)
            sub.augment_prompts = self.augment_prompts
            sub._prompt_rng = self._prompt_rng
            return sub.create_user_task(single_sample)
        template = self.sample_prompt(
            "DIGIT_TASK_USER_PROMPTS", self.task["user_task"], key=self.task_name
        )
        if self.task_name == "repeat_last":
            ordinal = _ordinal_word(single_sample["repeat_index"] + 1)
            return template.format(ordinal=ordinal)
        return template

    def get_scoring_meta(self, single_sample: dict) -> dict:
        """Per-sample payload for the `gt_compare_digits` scoring fn.

        Carries the answer-slot geometry and the true completion digits so the
        eval can classify each predicted glyph (template NN over the digits
        JSON used at generation) without regenerating the dataset.
        """
        if self.task_name == "mixed":
            return self._delegate(single_sample).get_scoring_meta(single_sample)
        layout = self._layout_for_sample(single_sample)
        n_input = len(single_sample["input_symbols"])
        completion = list(single_sample["completion_symbols"])
        slot_centers_x = [
            layout["cell_origins_x"][n_input + k] + layout["cell_size"] / 2
            for k in range(len(completion))
        ]
        return {
            "completion_digits": [int(d) for d in completion],
            "slot_centers_x": slot_centers_x,
            "cell_size": layout["cell_size"],
            "y_top": layout["y_top"],
            # Repo-relative when the bank ships with the code, so the record stays portable
            # (this value travels into the published dataset). scoring_fn resolves it back.
            "digits_json_path": portable_asset_path(self.digits_json_path),
            "control_point_keep_step": self.control_point_keep_step,
        }

    def _reasoning_values(self, single_sample: dict) -> dict | None:
        """Placeholder values for this sample's reasoning template.

        Everything is read straight off the sample dict and the slot layout, so
        the derivation states the SAME operands, result and geometry the GT
        strokes draw. Returns None for subtasks with no template.
        """
        task = single_sample["task_name"]
        if task not in DIGIT_TASK_REASONING:
            return None

        layout = self._layout_for_sample(single_sample)
        n_input = len(single_sample["input_symbols"])
        digits = [int(d) for d in single_sample["completion_symbols"]]
        centers = [
            int(round(layout["cell_origins_x"][n_input + k] + layout["cell_size"] / 2))
            for k in range(len(digits))
        ]

        vals = {
            "digit_list": ", then ".join(f"the digit {d}" for d in digits),
            "digit_csv": ", then ".join(str(d) for d in digits),
            "n_digits": len(digits),
            "slot_list": _join_and([f"x={c}" for c in centers]),
            "y_top": int(round(layout["y_top"])),
            "cell": int(round(layout["cell_size"])),
        }

        if task == "arithmetic":
            sym = _OP_SYMBOL.get(single_sample["op"], single_sample["op"])
            vals["expr"] = f"{single_sample['a']} {sym} {single_sample['b']}"
            vals["result"] = single_sample["result"]
        elif task == "append_next":
            kind = single_sample["progression_kind"]
            param = single_sample["progression_param"]
            ascending = single_sample.get("progression_direction", "ascending") == "ascending"
            if kind == "arithmetic":
                vals["rule"] = (f"Each term is {param} more than the previous one"
                                if ascending else
                                f"Each term is {param} less than the previous one")
            else:
                vals["rule"] = (f"Each term is the previous one times {param}"
                                if ascending else
                                f"Each term is the previous one divided by {param}")
            vals["seq"] = ", ".join(str(n) for n in single_sample["input_numbers"])
            vals["last"] = single_sample["input_numbers"][-1]
            vals["next"] = single_sample["completion_numbers"][0]
        else:  # mirror
            vals["seq"] = ", ".join(str(d) for d in single_sample["input_digits"])
            vals["rev"] = ", ".join(str(d) for d in digits)
        return vals

    def create_reasoning(self, single_sample: dict) -> str:
        if self.task_name == "mixed":
            sub = self._delegate(single_sample)
            sub.augment_prompts = self.augment_prompts
            sub._prompt_rng = self._prompt_rng
            return sub.create_reasoning(single_sample)
        vals = self._reasoning_values(single_sample)
        if vals is None:
            return ""
        template = self.sample_reasoning("DIGIT_TASK_REASONING", key=self.task_name)
        return template.format(**vals) if template else ""

    def create_gt(self, single_sample: dict) -> str:
        if self.task_name == "mixed":
            return self._delegate(single_sample).create_gt(single_sample)
        n_input = len(single_sample["input_symbols"])
        layout = self._layout_for_sample(single_sample)
        paths = self._paths_for_sequence(
            single_sample["completion_symbols"],
            single_sample["completion_variants"],
            slot_offset=n_input,
            layout=layout,
        )
        return "<answer>\n" + "\n".join(paths) + "\n</answer>"

    def create_grid_image(self, single_sample: dict):
        """Render the input canvas with only the input symbols in black."""
        if self.task_name == "mixed":
            return self._delegate(single_sample).create_grid_image(single_sample)
        layout = self._layout_for_sample(single_sample)
        paths = self._paths_for_sequence(
            single_sample["input_symbols"],
            single_sample["input_variants"],
            slot_offset=0,
            layout=layout,
        )
        svg = "<answer>\n" + "\n".join(paths) + "\n</answer>"
        return render(
            svg,
            width=self.width,
            height=self.height,
            rgb_strokes=["black"],
            stroke_width=3,
            linecap="round",
        )

    def visualize_gt_highlighted_with_input(self, single_sample: dict):
        """Render input (black) + GT completion (green) on the same canvas."""
        if self.task_name == "mixed":
            return self._delegate(single_sample).visualize_gt_highlighted_with_input(
                single_sample
            )
        input_img = self.create_grid_image(single_sample)
        gt_as_str = self.create_gt(single_sample)
        return render(
            gt_as_str,
            background=input_img,
            width=self.width,
            height=self.height,
            rgb_strokes=["rgb(0, 255, 0)"],
        )

    def create_fewshot_payload(self, image_dir: str, seed: int):
        """Deterministic solved example, always the same regardless of `seed`.

        In mixed mode we pick a fixed sub-task for the few-shot demonstration
        (the first entry in ``mixed_active_tasks``) so the example is stable
        across runs and clearly representative rather than dependent on a
        random task draw at seed=0.
        """
        if self.task_name == "mixed":
            primary = self._sub_benches[self.mixed_active_tasks[0]]
            return primary.create_fewshot_payload(image_dir, seed)
        few_shot_sample = self.create_single_random_sample(seed=0)
        fewshot_query = self.create_user_task(few_shot_sample)
        fewshot_answer = self.create_gt(few_shot_sample)
        fewshot_img = self.create_grid_image(few_shot_sample)
        fewshot_image_path = os.path.join(image_dir, "fewshot_example.png")
        fewshot_img.save(fewshot_image_path)
        return fewshot_query, fewshot_answer, fewshot_image_path

    def get_class_name(self, single_sample) -> str:
        if self.task_name == "mixed":
            return self._delegate(single_sample).get_class_name(single_sample)
        if self.task_name == "arithmetic":
            op_sym = _OP_SYMBOL.get(single_sample["op"], single_sample["op"])
            return f"Arithmetic ({op_sym})"
        if self.task_name in ("append_next", "append_prev"):
            kind      = single_sample.get("progression_kind", "?")
            param     = single_sample.get("progression_param", "?")
            direction = single_sample.get("progression_direction", "ascending")
            label = "Append next" if self.task_name == "append_next" else "Append prev"
            if kind == "arithmetic":
                sign = "+" if direction == "ascending" else "-"
                return f"{label} (AP, step {sign}{param}, {direction})"
            if kind == "geometric":
                op = "×" if direction == "ascending" else "÷"
                return f"{label} (GP, ratio {op}{param}, {direction})"
        if self.task_name == "repeat_last":
            idx = single_sample.get("repeat_index")
            if idx is not None:
                return f"Repeat digit ({_ordinal_word(idx + 1)})"
        return self.task["display_name"]

    def getSaveName(self) -> str:
        return self._save_name or f"digit_task_{self.task_name}"