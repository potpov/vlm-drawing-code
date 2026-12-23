"""
Two atomic digit-placement tasks — NO image input for either. These replace the
earlier bounding-box `PlaceDigits` task (the red-box image mode is gone).

PlaceOneDigit  (Task 1): place ONE digit at a described location/size.
    Template: "Draw the digit {d} {placement}. Draw using SVG polylines."
    {placement} variants: box / center / span / region.

PlaceNextDigit (Task 2): given ONE context digit as <path> text, place ONE new
    digit to the right of it.
    Template: "Given the following digit:\n{context_paths}\n
               Draw the digit {dt} {objective}. Draw using SVG polylines."
    {objective} variants: rel / gap / start / nooverlap. The target is always
    drawn at the SAME size as the context digit. (The earlier size/align
    variants, which drew the target at a DELIBERATELY different size, were
    removed — they looked bizarre next to the context glyph.)

Both draw exactly one digit's <path> as the answer, scored with `gt_compare`
(chamfer between pred and GT — placement-sensitive because the GT sits at its
true pixel location). All numbers stated in a prompt are
derived from the SAME placed geometry as the GT, so the prompt never disagrees
with what the answer draws. Coordinates refer to the digit's ink bounding box
(what the model actually sees / reasons about), consistent with the <path>
context in Task 2.
"""
from __future__ import annotations

import hashlib
import math
import random
from pathlib import Path

from vlm_drawing.data.dataset_utils import SketchBenchmark
from vlm_drawing.data.prompts import PLACE_ONE_DIGIT_PROMPTS, PLACE_NEXT_DIGIT_PROMPTS
from vlm_drawing.data.reasoning_prompts import PLACE_ONE_DIGIT_REASONING, PLACE_NEXT_DIGIT_REASONING
from vlm_drawing.data.tasks.digit_tasks import DigitTasks
from vlm_drawing.utils import render


# ── shared glyph helpers (reuse the DigitTasks recorded-handwriting machinery) ─
def _load_digit_variants(path: str | Path) -> dict:
    return DigitTasks._load_variants(Path(path), int_keys=True)


def _place_glyph(variants, digit, ox, oy, size, vi, keep_step):
    """Recorded glyph `digit` scaled into a size×size cell at (ox, oy)."""
    raw = variants[digit][vi % len(variants[digit])]
    if keep_step > 1:
        raw = [DigitTasks._undersample_stroke(s, keep_step) for s in raw]
    strokes = DigitTasks._normalise(raw, out_size=size)  # centred in [0,size]^2
    return [[(px + ox, py + oy) for px, py in s] for s in strokes]


def _bbox(strokes):
    xs = [p[0] for s in strokes for p in s]
    ys = [p[1] for s in strokes for p in s]
    return min(xs), min(ys), max(xs), max(ys)


def _shift(strokes, dx, dy):
    return [[(px + dx, py + dy) for px, py in s] for s in strokes]


def _answer(paths):
    return "<answer>\n" + "\n".join(paths) + "\n</answer>"


def _seeded_split(bench, seed, splits, num_samples, deduplicate, max_retries=200):
    """Deterministic per-split sampling with global (cross-split) dedup — same
    md5-seeded redraw pattern the other digit tasks use."""
    assert len(splits) == len(num_samples), "splits and num_samples length mismatch"
    dataset = {s: [] for s in splits}
    seen: set = set()
    for split, n in zip(splits, num_samples):
        for i in range(n):
            for retry in range(max_retries):
                key = f"{seed}|{bench.getSaveName()}|{split}|{i}|{retry}".encode("utf-8")
                ss = int.from_bytes(hashlib.md5(key).digest()[:8], "big")
                cand = bench.create_single_random_sample(ss)
                if not deduplicate:
                    break
                lk = bench._logical_key(cand)
                if lk not in seen:
                    seen.add(lk)
                    break
            else:
                raise RuntimeError(
                    f"{bench.getSaveName()}: no unique sample for split={split}, "
                    f"i={i} after {max_retries} retries ({len(seen)} used)."
                )
            dataset[split].append(cand)
    return dataset


# ── Task 1 : place one digit at a described location ──────────────────────────
_REGION_LABELS = (
    "top-left", "top", "top-right",
    "left", "centre", "right",
    "bottom-left", "bottom", "bottom-right",
)


class PlaceOneDigit(SketchBenchmark):
    """Place ONE digit at a described location/size (no image)."""

    VARIANTS = ("box", "center", "span", "region")

    def __init__(self, height, width, origin, digits_json_path,
                 size_range=(60, 150), variant="mixed", control_point_keep_step=3,
                 same_style_per_sample=False, save_name=None):
        super().__init__(height=height, width=width, origin=origin)
        if variant not in self.VARIANTS + ("mixed",):
            raise ValueError(f"variant must be one of {self.VARIANTS + ('mixed',)}")
        self.variant = variant
        self.size_range = tuple(int(v) for v in size_range)
        self.keep = int(control_point_keep_step)
        # PlaceOneDigit draws a single glyph, so "same style per sample" is
        # trivially satisfied; the flag is accepted for API parity with the
        # other digit tasks (and so main.py can pass it uniformly). save_name
        # overrides getSaveName (e.g. a pendigits variant that must not clobber
        # the mydigits output dir).
        self.same_style_per_sample = bool(same_style_per_sample)
        self._save_name = save_name
        # Chamfer scoring (gt_compare); the "_place" label only routes eval to
        # render_place_digits. PlaceOneDigit has no context/reference to draw, so
        # that renderer falls back to the plain GT|pred view for these samples.
        self.scoring_fn = "gt_compare_place"
        self.digits_json_path = Path(digits_json_path)
        self.variants = _load_digit_variants(self.digits_json_path)

    # region grid ---------------------------------------------------------
    def _region_rect(self, label):
        col = 0 if label in ("top-left", "left", "bottom-left") else \
              2 if label in ("top-right", "right", "bottom-right") else 1
        row = 0 if label in ("top-left", "top", "top-right") else \
              2 if label in ("bottom-left", "bottom", "bottom-right") else 1
        return (col * self.width / 3, row * self.height / 3,
                (col + 1) * self.width / 3, (row + 1) * self.height / 3)

    # sampling ------------------------------------------------------------
    def _sample_from_rng(self, rng):
        variant = rng.choice(self.VARIANTS) if self.variant == "mixed" else self.variant
        d = rng.randrange(10)
        vi = rng.randrange(1000)
        if variant == "region":
            label = rng.choice(_REGION_LABELS)
            rx0, ry0, rx1, ry1 = self._region_rect(label)
            side = int(min(rx1 - rx0, ry1 - ry0)) - 2 * self.margin
            h = rng.randint(self.size_range[0], min(self.size_range[1], side))
            x = rng.randint(int(rx0) + self.margin, int(rx1) - self.margin - h)
            y = rng.randint(int(ry0) + self.margin, int(ry1) - self.margin - h)
            region = label
        else:
            h = rng.randint(*self.size_range)
            x = rng.randint(self.margin, self.width - self.margin - h)
            y = rng.randint(self.margin, self.height - self.margin - h)
            region = None
        ink = tuple(int(round(v)) for v in
                    _bbox(_place_glyph(self.variants, d, x, y, h, vi, self.keep)))
        return {"task": "place_one_digit", "variant": variant, "digit": d,
                "vi": vi, "x": x, "y": y, "h": h, "region": region, "ink": ink}

    def create_single_random_sample(self, seed):
        return self._sample_from_rng(random.Random(seed))

    def _logical_key(self, s):
        return (s["variant"], s["digit"], s["x"], s["y"], s["h"], s["region"])

    def create_dataset_split(self, seed=0, splits=("train", "test", "validation"),
                             num_samples=(4000, 10, 400), deduplicate=True):
        return _seeded_split(self, seed, list(splits), list(num_samples), deduplicate)

    # prompt / GT ---------------------------------------------------------
    def _placement_values(self, s):
        """All coordinate placeholders any variant's template may reference —
        box/span use the stated box; center/height use the digit's true ink."""
        x, y, h = s["x"], s["y"], s["h"]
        ix0, iy0, ix1, iy1 = s["ink"]
        return dict(d=s["digit"], x=x, y=y, w=h, h=h,
                    cx=(ix0 + ix1) // 2, cy=(iy0 + iy1) // 2, ht=iy1 - iy0,
                    x0=x, x1=x + h, y0=y, y1=y + h, region=s["region"] or "")

    def create_user_task(self, s):
        v = s["variant"]
        tmpl = self.sample_prompt("PLACE_ONE_DIGIT_PROMPTS",
                                  PLACE_ONE_DIGIT_PROMPTS[v], key=v)
        return tmpl.format(**self._placement_values(s))

    # Per-variant wording for the derivation; the level templates supply the rest.
    _WHERE_SHORT = {
        "box":    "inside the box given in the prompt",
        "center": "at the centre given in the prompt",
        "span":   "inside the x and y range given in the prompt",
        "region": "in the {region} of the canvas",
    }
    _WHERE_FULL = {
        "box":    "inside the box with top-left corner ({x}, {y}), width {w} and height {h}",
        "center": "centred at ({cx}, {cy}) and about {ht} px tall",
        "span":   "within x {x0} to {x1} and y {y0} to {y1}",
        "region": "in the {region} of the canvas",
    }

    def create_reasoning(self, s):
        """Plain-text derivation: what digit, where it was asked for, and (at L3)
        the ink box the GT strokes actually occupy."""
        tmpl = self.sample_reasoning("PLACE_ONE_DIGIT_REASONING")
        if not tmpl:
            return ""
        vals = self._placement_values(s)
        ix0, iy0, ix1, iy1 = s["ink"]
        v = s["variant"]
        return tmpl.format(where_short=self._WHERE_SHORT[v].format(**vals),
                           where_full=self._WHERE_FULL[v].format(**vals),
                           ix0=ix0, iy0=iy0, ix1=ix1, iy1=iy1, **vals)

    def _placed(self, s):
        return _place_glyph(self.variants, s["digit"], s["x"], s["y"], s["h"],
                            s["vi"], self.keep)

    def create_gt(self, s):
        return _answer(DigitTasks._strokes_to_paths(self._placed(s)))

    def create_grid_image(self, s):
        return None

    def visualize_gt_highlighted_with_input(self, s):
        return render(self.create_gt(s), width=self.width, height=self.height,
                      rgb_strokes=["rgb(0,180,0)"], stroke_width=3)

    # No get_scoring_meta: chamfer scoring is coordinate-based (ignores meta),
    # and this task has no context/reference digit for render_place_digits to
    # draw, so the base None is correct — the renderer shows plain GT|pred.

    def create_fewshot_payload(self, image_dir, seed):
        ex = self.create_single_random_sample(seed=0)
        return self.create_user_task(ex), self.create_gt(ex), None

    def get_class_name(self, s):
        return f"Place one digit ({s['variant']})"

    def getSaveName(self):
        if self._save_name:
            return self._save_name
        return "place_one_digit" if self.variant == "mixed" else f"place_one_digit_{self.variant}"


# ── Task 2 : place one digit to the right of a <path> context digit ───────────
class PlaceNextDigit(SketchBenchmark):
    """Given a context digit as <path>, place ONE digit to its right (no image)."""

    VARIANTS = ("rel", "gap", "start", "nooverlap")

    def __init__(self, height, width, origin, digits_json_path,
                 ctx_size_range=(55, 120),
                 variant="mixed", control_point_keep_step=3,
                 same_style_per_sample=False, save_name=None):
        super().__init__(height=height, width=width, origin=origin)
        if variant not in self.VARIANTS + ("mixed",):
            raise ValueError(f"variant must be one of {self.VARIANTS + ('mixed',)}")
        self.variant = variant
        self.ctx_size_range = tuple(int(v) for v in ctx_size_range)
        self.keep = int(control_point_keep_step)
        # When True, if the context and target are the SAME digit value they are
        # drawn from the SAME recorded trace (only their size/placement differ) —
        # so a sample never mixes two different handwriting styles of one digit.
        # Matters for banks where each variant is a whole pen-trace (pendigits).
        # save_name overrides getSaveName so a pendigits variant writes to its own
        # output dir instead of clobbering the mydigits one.
        self.same_style_per_sample = bool(same_style_per_sample)
        self._save_name = save_name
        # Chamfer scoring (gt_compare); the "_place" label routes eval to
        # render_place_digits, which also draws this task's context digit (see
        # get_scoring_meta) in gray under the GT and the prediction.
        self.scoring_fn = "gt_compare_place"
        self.digits_json_path = Path(digits_json_path)
        self.variants = _load_digit_variants(self.digits_json_path)

    # sampling ------------------------------------------------------------
    def _sample_from_rng(self, rng):
        v = rng.choice(self.VARIANTS) if self.variant == "mixed" else self.variant
        dc, dt = rng.randrange(10), rng.randrange(10)
        vc, vt = rng.randrange(1000), rng.randrange(1000)
        if self.same_style_per_sample and dc == dt:
            vt = vc  # same digit value -> same recorded trace within this sample
        h_ctx = rng.randint(*self.ctx_size_range)

        # per-variant free value → gap. The target height always equals the
        # context height (the size/align variants that drew the target at a
        # DIFFERENT size were removed — see class docstring), and both glyphs
        # share a common baseline.
        h_tgt = h_ctx
        if v == "gap":
            gap = rng.randint(6, 55)
        elif v == "nooverlap":
            gap = rng.randint(2, 6)
        else:  # rel, start
            gap = max(4, round(rng.uniform(0.12, 0.35) * h_ctx))

        # place both glyphs at the origin to measure their ink extents
        ctx0 = _place_glyph(self.variants, dc, 0, 0, h_ctx, vc, self.keep)
        tgt0 = _place_glyph(self.variants, dt, 0, 0, h_tgt, vt, self.keep)
        cx0, cy0, cx1, cy1 = _bbox(ctx0)
        tx0, ty0, tx1, ty1 = _bbox(tgt0)
        cw, ch = cx1 - cx0, cy1 - cy0
        tw, th = tx1 - tx0, ty1 - ty0
        total_w = cw + gap + tw
        tall = max(ch, th)

        # sample the group position so both ink boxes fit inside the margins
        gx = rng.randint(self.margin, self.width - self.margin - math.ceil(total_w))
        # baseline: both glyphs share the bottom edge
        base = rng.randint(self.margin + math.ceil(tall), self.height - self.margin)
        ctx_dy, tgt_dy = base - cy1, base - ty1

        ctx = _shift(ctx0, gx - cx0, ctx_dy)                      # ink-left → gx
        tgt = _shift(tgt0, (gx + cw + gap) - tx0, tgt_dy)         # ink-left → gx+cw+gap
        cb = _bbox(ctx)
        tb = _bbox(tgt)

        return {"task": "place_next_digit", "variant": v,
                "context": dc, "target": dt,
                "context_paths": "\n".join(DigitTasks._strokes_to_paths(ctx)),
                "gt_paths": DigitTasks._strokes_to_paths(tgt),
                "gap": int(round(tb[0] - cb[2])),               # ink gap, exact
                "start_x": int(round(tb[0])),                   # target ink left
                "h_tgt": h_tgt,
                "tgt_box": (tb[0], tb[1], tb[2], tb[3]),
                "ctx_box": (cb[0], cb[1], cb[2], cb[3])}

    def create_single_random_sample(self, seed):
        return self._sample_from_rng(random.Random(seed))

    def _logical_key(self, s):
        cb = tuple(int(round(v)) for v in s["ctx_box"])
        return (s["variant"], s["context"], s["target"], cb,
                s["h_tgt"], s["gap"], s["start_x"])

    def create_dataset_split(self, seed=0, splits=("train", "test", "validation"),
                             num_samples=(4000, 10, 400), deduplicate=True):
        return _seeded_split(self, seed, list(splits), list(num_samples), deduplicate)

    # prompt / GT ---------------------------------------------------------
    def _objective_values(self, s):
        """All placeholders any variant's template may reference. `h` is the
        target's true ink height (used by the 'size' variant)."""
        x0, y0, x1, y1 = s["tgt_box"]
        return dict(context_paths=s["context_paths"], dt=s["target"],
                    gap=s["gap"], start_x=s["start_x"], h=int(round(y1 - y0)))

    def create_user_task(self, s):
        v = s["variant"]
        tmpl = self.sample_prompt("PLACE_NEXT_DIGIT_PROMPTS",
                                  PLACE_NEXT_DIGIT_PROMPTS[v], key=v)
        return tmpl.format(**self._objective_values(s))

    _CONSTRAINT = {
        "rel":       "at the same size and on the same baseline",
        "gap":       "leaving about {gap} px between them",
        "start":     "starting at x={start_x}",
        "nooverlap": "as close as possible without overlapping",
    }

    def create_reasoning(self, s):
        """Plain-text derivation: names the CONTEXT digit (read grounding from the
        <path> text in the prompt), then the target digit and — at L3 — the ink
        box the GT strokes occupy."""
        tmpl = self.sample_reasoning("PLACE_NEXT_DIGIT_REASONING")
        if not tmpl:
            return ""
        cx0, cy0, cx1, cy1 = (int(round(v)) for v in s["ctx_box"])
        tx0, ty0, tx1, ty1 = (int(round(v)) for v in s["tgt_box"])
        constraint = self._CONSTRAINT[s["variant"]].format(gap=s["gap"], start_x=s["start_x"])
        return tmpl.format(dc=s["context"], dt=s["target"], constraint=constraint,
                           cx0=cx0, cy0=cy0, cx1=cx1, cy1=cy1, ch=cy1 - cy0,
                           tx0=tx0, ty0=ty0, tx1=tx1, ty1=ty1,
                           gap=s["gap"], start_x=s["start_x"], h=ty1 - ty0)

    def create_gt(self, s):
        return _answer(s["gt_paths"])

    def create_grid_image(self, s):
        return None

    def visualize_gt_highlighted_with_input(self, s):
        """Debug only: context digit (black) + GT target (green). The real task
        gives the context as text, so there is no input image at train time."""
        base = render(_answer(s["context_paths"].split("\n")),
                      width=self.width, height=self.height,
                      rgb_strokes=["black"], stroke_width=3)
        return render(self.create_gt(s), background=base, width=self.width,
                      height=self.height, rgb_strokes=["rgb(0,180,0)"])

    def get_scoring_meta(self, s):
        """Rendering-only payload: the context digit (given in the prompt as
        <path> text) so ``render_place_digits`` can draw it in gray under both
        the GT and the prediction. Chamfer scoring ignores this."""
        return {"context_paths": s["context_paths"]}

    def create_fewshot_payload(self, image_dir, seed):
        ex = self.create_single_random_sample(seed=0)
        return self.create_user_task(ex), self.create_gt(ex), None

    def get_class_name(self, s):
        return f"Place next digit ({s['variant']})"

    def getSaveName(self):
        if self._save_name:
            return self._save_name
        return "place_next_digit" if self.variant == "mixed" else f"place_next_digit_{self.variant}"
