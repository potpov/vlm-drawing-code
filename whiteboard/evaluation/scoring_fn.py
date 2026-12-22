import torch
import numpy as np
import re
import cairosvg
import os
from PIL import Image
from io import BytesIO
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor
from whiteboard.utils import parse_markup, sample_from_commands, ask_gpt_chat
from whiteboard.utils import chamfer_distance, recompose_sketch, resolve_canvas_size
CLIP_CAPTION = "A drawing of {}"   # gallery wording for CLIPScore

from whiteboard.evaluation.rendering_fn import (render_prediction_on_canvas,
                                     render_prediction_fixed_scale,
                                     clipped_fraction, render_for_clip,
                                     SAMPLING_DIST)
from whiteboard.evaluation.prompts import (
    PLOT_FUNCTIONS_SYSTEM_PROMPT,
    PLOT_FUNCTIONS_USER_PROMPT,
    TEXT_INSTRUCTED_SHAPES_SYSTEM_PROMPT,
    TEXT_INSTRUCTED_SHAPES_USER_PROMPT,
    PLOT_FUNCTIONS_GROUNDED_SYSTEM_PROMPT,
    PLOT_FUNCTIONS_GROUNDED_USER_PROMPT,
    TEXT_INSTRUCTED_SHAPES_HARD_SYSTEM_PROMPT,
    TEXT_INSTRUCTED_SHAPES_HARD_USER_PROMPT,
)
from whiteboard.paths import resolve_asset_path

#####
# functions to call to compute a score
# gt_compare -> simply compares the generated answer to the gt answer
# returns: chamfer with gt, accuracy on a threashold 

def get_samples(answer, parser_fn):
    '''
    Given an answer and parser function, parse and sample to get coordinates
    '''
    cmds, _ = parser_fn(answer)
    # print(f"{cmds=}")

    if len(cmds) == 0:
        raise ValueError("Empty command list after parsing")

    samples = [sample_from_commands(cmd, sample_distance=SAMPLING_DIST) for cmd in cmds]
    
    return samples

# parser selection removed; use parse_markup everywhere


def gt_compare(results):
    # compute chamfer distance between pred_answer and gt_answer
    # compute accuracy on a threshold (e.g., 10 pixels)
    # expects preds and gt as drawing commands 
    
    MATCH_THRESHOLD = 10.0 # threshold for chamfer and dtw matching
    # A sample counts as a MATCH when at least this fraction of its sampled points lie within
    # MATCH_THRESHOLD of the GT (and vice-versa). `chamfer_acc` averages the raw per-sample rates
    # and silently drops unparseable predictions; `chamfer_match_acc` is the hard per-sample
    # accuracy over ALL samples, so an unrenderable prediction counts as a miss.
    # See docs/analysis/chamfer_match_acc.md for why the cut sits at 0.90.
    MATCH_ACC_THRESHOLD = 0.90

    error_count = 0
    chamfer_values = []
    chamfer_acc = []
    match_rates = []   # one entry per result, 0.0 when the prediction could not be scored

    for result in results:
        try:     
            parser_fn = parse_markup
                
            sampled_pred = get_samples(result["raw_pred"], parser_fn)
            sampled_gt = get_samples(result["raw_gt"], parser_fn)
            pred_points = torch.asarray([pt for sublist in sampled_pred for pt in sublist])
            gt_points = torch.asarray([pt for sublist in sampled_gt for pt in sublist])

            if pred_points.numel() == 0 or gt_points.numel() == 0:
                raise ValueError("No sampled points for chamfer")
            
            gt_points = gt_points.unique_consecutive(dim=0)
            pred_points = pred_points.unique_consecutive(dim=0)

            chamfer_result = chamfer_distance(pred_points, gt_points, match_threshold=MATCH_THRESHOLD)
            result["metric_value"] = chamfer_result["mean_bidirectional"]
            chamfer_values.append(round(chamfer_result['mean_bidirectional'], 2))
            match_rate = float(chamfer_result["match_rate"])
            chamfer_acc.append(match_rate)
            match_rates.append(match_rate)
            # per-sample rate in the predictions table, so chamfer_match_acc can be
            # re-derived (or re-thresholded) offline without recomputing chamfer
            result["metric_details"] = f"match_rate={match_rate:.3f}"

        except Exception as e:
            print(
                "Error in gt_compare: "
                f"{type(e).__name__}: {e} | parser=markup | "
                f"pred={str(result.get('raw_pred', ''))[:160]}"
            )
            result["metric_value"] = np.nan
            result["metric_details"] = "match_rate=0.000 (unscorable)"
            match_rates.append(0.0)
            error_count += 1

    metrics = {
        "chamfer_mean_bidirectional": sum(chamfer_values) / len(chamfer_values) if chamfer_values else np.nan,
        "chamfer_acc": sum(chamfer_acc) / len(chamfer_acc) if chamfer_acc else np.nan,
        "chamfer_match_acc": (
            sum(r >= MATCH_ACC_THRESHOLD for r in match_rates) / len(match_rates)
            if match_rates else np.nan
        ),
        "error_count": error_count
    }
    return metrics, results


# ── gt_compare_digits: chamfer + answer-digit identity accuracy ──────────────
# Used by the digit tasks. Chamfer alone cannot tell a solved digit task from
# an unsolved one (a wrong digit drawn in the correct slot scores ~the same as
# the right digit), so on top of the regular gt_compare chamfer we classify
# each predicted glyph against the handwriting templates the dataset was
# generated from (nearest neighbour under symmetric chamfer) and report the
# fraction of answer slots holding the correct digit.
#
# Requires `scoring_meta` on each result row (exported per-sample by
# DigitTasks.get_scoring_meta): true completion digits, answer-slot centers,
# cell size, and the digits JSON path + control-point keep step used at
# generation. Rows without meta keep their chamfer score and are skipped by
# the accuracy aggregate (digit_acc = nan if no row carries meta).

_DIGIT_PATH_D_RE = re.compile(r'd="([^"]*)"')
_DIGIT_TOKEN_RE = re.compile(r"[MLml]|[-+]?\d*\.?\d+")
_DIGIT_BANK_CACHE: dict = {}


def _digit_parse_strokes(svg_text):
    """Parse `<path d="M x y L x y ..."/>` strings into point-list strokes."""
    strokes = []
    for d_str in _DIGIT_PATH_D_RE.findall(svg_text or ""):
        tokens = _DIGIT_TOKEN_RE.findall(d_str)
        pts, i = [], 0
        while i < len(tokens):
            if tokens[i] in "MLml":
                i += 1
                continue
            try:
                pts.append((float(tokens[i]), float(tokens[i + 1])))
                i += 2
            except (IndexError, ValueError):
                i += 1
        if len(pts) >= 2:
            strokes.append(pts)
    return strokes


def _digit_resample(stroke, n=24):
    pts = np.asarray(stroke, dtype=float)
    if len(pts) == 1:
        return np.repeat(pts, n, 0)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    if cum[-1] == 0:
        return np.repeat(pts[:1], n, 0)
    t = np.linspace(0, cum[-1], n)
    return np.stack([np.interp(t, cum, pts[:, 0]), np.interp(t, cum, pts[:, 1])], 1)


def _digit_glyph_points(strokes, out=64.0):
    """Arc-length resample + center/scale-normalise a stroke bundle."""
    arrs = [np.asarray(s, dtype=float) for s in strokes]
    allp = np.concatenate(arrs, 0)
    mn, mx = allp.min(0), allp.max(0)
    span = max((mx - mn).max(), 1e-6)
    pts = np.concatenate([_digit_resample(a) for a in arrs], 0)
    return (pts - (mn + mx) / 2) / span * out


def _digit_chamfer(a, b):
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    return float(d.min(1).mean() + d.min(0).mean())


def _digit_undersample(stroke, step):
    if step <= 1 or len(stroke) <= 2:
        return stroke
    kept = list(stroke[::step])
    if kept[-1] != stroke[-1]:
        kept.append(stroke[-1])
    return kept


def _digit_template_bank(digits_json_path, keep_step):
    # Records published in the dataset carry a repo-relative bank path; resolve it here so
    # scoring works from any working directory and on any checkout.
    digits_json_path = resolve_asset_path(digits_json_path)
    """[(digit, normalised template points)] from the generation-time variants."""
    key = (str(digits_json_path), int(keep_step))
    if key not in _DIGIT_BANK_CACHE:
        import json as _json
        with open(digits_json_path) as f:
            raw = _json.load(f)
        bank = []
        for k, variants in raw.items():
            try:
                digit = int(k)
            except ValueError:
                continue
            for variant_str in variants:
                strokes = _digit_parse_strokes(variant_str)
                if not strokes:
                    continue
                strokes = [_digit_undersample(s, int(keep_step)) for s in strokes]
                bank.append((digit, _digit_glyph_points(strokes)))
        if not bank:
            raise ValueError(f"No digit templates parsed from {digits_json_path}")
        _DIGIT_BANK_CACHE[key] = bank
    return _DIGIT_BANK_CACHE[key]


def gt_compare_digits(results):
    """Chamfer (gt_compare, unchanged metric_value) + answer-digit accuracy.

    Adds `digit_acc` (per-slot identity accuracy) and `digit_seq_acc` (fraction
    of samples with every answer digit correct) to the aggregate metrics, and a
    per-row `metric_details` like "digits gt=110 pred=123 (1/3)".
    """
    metrics, results = gt_compare(results)

    slot_correct, slot_total = 0, 0
    seq_correct, seq_total = 0, 0
    for result in results:
        meta = result.get("scoring_meta") or {}
        digits = meta.get("completion_digits")
        centers = meta.get("slot_centers_x")
        if not digits or not centers:
            continue
        seq_total += 1
        slot_total += len(digits)
        try:
            bank = _digit_template_bank(
                meta["digits_json_path"], meta.get("control_point_keep_step", 1)
            )
            cell = float(meta.get("cell_size") or 0)
            per_slot = [[] for _ in digits]
            for stroke in _digit_parse_strokes(result.get("raw_pred", "")):
                mean_x = float(np.mean([p[0] for p in stroke]))
                k = int(np.argmin([abs(mean_x - c) for c in centers]))
                # Ignore strokes clearly outside the answer region (e.g. the
                # model re-drawing the input): more than one cell away from
                # every answer-slot center.
                if cell and abs(mean_x - centers[k]) > cell:
                    continue
                per_slot[k].append(stroke)
            preds = []
            for slot_strokes in per_slot:
                if not slot_strokes:
                    preds.append(None)
                    continue
                glyph = _digit_glyph_points(slot_strokes)
                preds.append(min(bank, key=lambda t: _digit_chamfer(glyph, t[1]))[0])
            n_ok = sum(int(p == t) for p, t in zip(preds, digits))
            slot_correct += n_ok
            seq_correct += int(n_ok == len(digits))
            result["digit_acc"] = n_ok / len(digits)
            pred_str = "".join("_" if p is None else str(p) for p in preds)
            gt_str = "".join(str(t) for t in digits)
            result["metric_details"] = f"digits gt={gt_str} pred={pred_str} ({n_ok}/{len(digits)})"
        except Exception as e:
            # Slots already counted as wrong (no increment of the correct counters).
            result["digit_acc"] = 0.0
            result["metric_details"] = f"digit scoring error: {type(e).__name__}: {e}"

    metrics["digit_acc"] = slot_correct / slot_total if slot_total else np.nan
    metrics["digit_seq_acc"] = seq_correct / seq_total if seq_total else np.nan
    return metrics, results


def gt_compare_digits_box(results):
    """gt_compare_digits for box-placement tasks (place_digits).

    Same chamfer + per-slot glyph identity, with two extra gates the centred
    digit tasks don't need:

    * Vertical placement gate — strokes whose mean y is more than one cell
      from the box's vertical center are dropped. gt_compare_digits bins by
      mean x only, which is safe when the answer row is always the centred
      band, but here the box's y position IS the task: without this gate a
      model drawing the right digits at the right x but outside the box
      would still score digit_acc = 1.0.
    * Box-outline gates — the target box coincides with the answer cells, so
      a model that re-traces the box (the prompt explicitly forbids it) would
      otherwise get the box edges merged into the slot glyphs and fail NN
      classification even with correct digits. GT digits span only ~84% of
      the cell (the 8% normalisation margin), so strokes covering ≥92% of the
      box in both dims (full-box rectangles) or ≥92% of one box dim while
      hugging the perimeter in the other (individual edges) can only be the
      traced box and are dropped.
    """
    metrics, results = gt_compare(results)

    slot_correct, slot_total = 0, 0
    seq_correct, seq_total = 0, 0
    for result in results:
        meta = result.get("scoring_meta") or {}
        digits = meta.get("completion_digits")
        centers = meta.get("slot_centers_x")
        if not digits or not centers:
            continue
        seq_total += 1
        slot_total += len(digits)
        try:
            bank = _digit_template_bank(
                meta["digits_json_path"], meta.get("control_point_keep_step", 1)
            )
            cell = float(meta.get("cell_size") or 0)
            y_top = float(meta.get("y_top") or 0)
            y_center = y_top + cell / 2
            box_x0 = min(centers) - cell / 2
            box_x1 = max(centers) + cell / 2
            box_w = box_x1 - box_x0
            per_slot = [[] for _ in digits]
            for stroke in _digit_parse_strokes(result.get("raw_pred", "")):
                xs = [p[0] for p in stroke]
                ys = [p[1] for p in stroke]
                mean_x, mean_y = float(np.mean(xs)), float(np.mean(ys))
                w_s, h_s = max(xs) - min(xs), max(ys) - min(ys)
                if not cell:
                    per_slot[0].append(stroke)
                    continue
                # Vertical placement gate (same one-cell tolerance as x).
                if abs(mean_y - y_center) > cell:
                    continue
                # Box-outline gates: full-box rectangle...
                if w_s >= 0.92 * box_w and h_s >= 0.92 * cell:
                    continue
                # ...horizontal edge (full box width, ~flat)...
                if h_s <= 0.10 * cell and w_s >= 0.92 * box_w:
                    continue
                # ...vertical edge (full box height, ~flat, at a box side).
                if (
                    w_s <= 0.10 * cell and h_s >= 0.92 * cell
                    and min(abs(mean_x - box_x0), abs(mean_x - box_x1)) <= 0.10 * cell
                ):
                    continue
                k = int(np.argmin([abs(mean_x - c) for c in centers]))
                if abs(mean_x - centers[k]) > cell:
                    continue
                per_slot[k].append(stroke)
            preds = []
            for slot_strokes in per_slot:
                if not slot_strokes:
                    preds.append(None)
                    continue
                glyph = _digit_glyph_points(slot_strokes)
                preds.append(min(bank, key=lambda t: _digit_chamfer(glyph, t[1]))[0])
            n_ok = sum(int(p == t) for p, t in zip(preds, digits))
            slot_correct += n_ok
            seq_correct += int(n_ok == len(digits))
            result["digit_acc"] = n_ok / len(digits)
            pred_str = "".join("_" if p is None else str(p) for p in preds)
            gt_str = "".join(str(t) for t in digits)
            result["metric_details"] = f"digits gt={gt_str} pred={pred_str} ({n_ok}/{len(digits)})"
        except Exception as e:
            # Slots already counted as wrong (no increment of the correct counters).
            result["digit_acc"] = 0.0
            result["metric_details"] = f"digit scoring error: {type(e).__name__}: {e}"

    metrics["digit_acc"] = slot_correct / slot_total if slot_total else np.nan
    metrics["digit_seq_acc"] = seq_correct / seq_total if seq_total else np.nan
    return metrics, results


def perpendicular_acc(results):
    error_count = 0
    squared_diffs = [] # avg squared diff in slope for each sample
    
    for result in results:
        try: 
            parser_fn = parse_markup
            
            # calculate slope of gt
            gt_cmds, _ = parser_fn(result["raw_gt"])
            gt_cmds_flattened = [el for gt_cmd in gt_cmds for el in gt_cmd]
            assert len(gt_cmds_flattened)==6 \
                and 'M' == gt_cmds_flattened[0] and 'L' == gt_cmds_flattened[3], \
                    "Ground truth for perpendicular dataset not formatted as expected"   
            _, x_0, y_0, _, x_1, y_1 = gt_cmds_flattened
            x_0, y_0, x_1, y_1 = [float(val) for val in [x_0, y_0, x_1, y_1]]
            # print(f"{gt_cmds_flattened=}, {x_0=}, {x_1=}, {y_0=}, {y_1=}")
            # represent slopes as angles to prevent div by 0 error
            gt_slope_angle = np.arctan(np.inf if x_1-x_0==0 else (y_1-y_0)/(x_1-x_0))
            # print(f"{gt_slope_angle=}")
            # get samples along predicted path
            # print(f"{result['raw_pred']=}")
            sampled_pred = get_samples(result["raw_pred"], parser_fn)
            # print(f"{sampled_pred=}")
            pred_points = torch.asarray([pt for sublist in sampled_pred for pt in sublist])
            
            # calculate slope between sampled points on line
            intermediate_slope_angles = []
            intermediate_lengths = []
            for i in range(1, len(pred_points)):
                x0, y0 = [float(pt) for pt in pred_points[i-1]]
                x1, y1 = [float(pt) for pt in pred_points[i]]
                # print(f"{pred_points=}")
                slope_angle = np.arctan(np.inf if x1-x0==0 else  (y1-y0)/(x1-x0))
                
                # print(f"{slope_angle=}")
                intermediate_slope_angles.append(slope_angle)
                intermediate_lengths.append((y1-y0)**2 +(x1-x0)**2)
                
            total_length = sum(intermediate_lengths)
            if total_length==0:
                squared_diffs.append(np.inf)
            else:
                intermediate_slopes_np = np.array(intermediate_slope_angles)
                intermediate_lengths_np = np.array(intermediate_lengths)
                assert intermediate_slopes_np.ndim == 1, "intermediate_slopes_np must be 1D"

                # get weighted average squared diffs between intermediate slope angles and gt slope
                # angle diffs close to 0 or +/- pi should be considered similar
                angle_diff = np.minimum(np.abs(intermediate_slopes_np - gt_slope_angle), np.pi - np.abs(intermediate_slopes_np - gt_slope_angle))
                weighted_average = (angle_diff**2) * intermediate_lengths_np/intermediate_lengths_np.sum()
                squared_diffs.append(weighted_average.sum())
                        
        except Exception as e:
            print(e)
            error_count += 1
            
    metrics = {
        "avg_squared_diff_angle": sum(squared_diffs) / len(squared_diffs) if squared_diffs else np.nan,
        "error_count": error_count
    }
    return metrics, results


def vllm_judge_function(results, model="gpt-5.4"):
    """
    Evaluate predictions by asking a VLM if each rendered drawing matches result["class_name"].
    Uses the reasoning prompt format from notebooks/sanity_check_VLM_judge.ipynb (#2 Reasoning).
    """
        
    def _parse_judge_answer(answer_text):
        answer_match = re.search(r"<answer>\s*(.*?)\s*</answer>", answer_text, flags=re.IGNORECASE | re.DOTALL)
        text = (answer_match.group(1) if answer_match else answer_text).strip().lower()
        if text == "false":
            return False
        if text == "true":
            return True
        raise ValueError(f"Could not parse VLM output: {text} from full answer: {answer_text}")

    correct_count = 0
    judged_count = 0
    error_count = 0

    for result in results:
        try:
            parser_fn = parse_markup
            class_name = result["class_name"]
            image_path = result.get("image_uri")
            canvas_size = result.get("canvas_size")
            try:
                # Fixed-scale render: `render_prediction_on_canvas` sizes the canvas from the
                # prediction's own bbox when the sample pins neither image nor canvas_size
                # (plot_functions), so a math-unit prediction reached the judge as a 60x60 blob
                # while a large-span one got a hairline. Same ValueError contract as before.
                pred_image = render_prediction_fixed_scale(
                    result["raw_pred"], parser_fn, image_path, canvas_size=canvas_size)
            except ValueError:
                # Non-renderable predictions are counted as misses.
                judged_count += 1
                result["metric_value"] = False
                result["vlm_judge"] = False
                result["metric_details"] = "non-renderable prediction (counted as miss)"
                continue

            # Frame-known samples keep absolute position and stay clipped at the frame edge
            # (position is part of the question). Record how much is cut so it is not silent.
            clipped = clipped_fraction(result["raw_pred"], parser_fn, image_path, canvas_size)

            benchmark_name = result.get("benchmark_name")
            match benchmark_name:
                case "plot_functions":
                    system_prompt, user_prompt = [PLOT_FUNCTIONS_SYSTEM_PROMPT, PLOT_FUNCTIONS_USER_PROMPT.format(function=class_name)]
                case "text_instructed_shapes":
                    system_prompt, user_prompt = [
                        TEXT_INSTRUCTED_SHAPES_SYSTEM_PROMPT,
                        TEXT_INSTRUCTED_SHAPES_USER_PROMPT.format(image_description=class_name),
                    ]
                # Harder variants (2026-09-19). Both carry their whole rubric in `class_name`
                # (a numbered ALL-of checklist built by the generator), so routing is the only
                # change the scoring code needs -- the metric is still vlm_judge_acc.
                case "plot_functions_grounded":
                    system_prompt, user_prompt = [
                        PLOT_FUNCTIONS_GROUNDED_SYSTEM_PROMPT,
                        PLOT_FUNCTIONS_GROUNDED_USER_PROMPT.format(description=class_name),
                    ]
                case "text_instructed_shapes_hard":
                    system_prompt, user_prompt = [
                        TEXT_INSTRUCTED_SHAPES_HARD_SYSTEM_PROMPT,
                        TEXT_INSTRUCTED_SHAPES_HARD_USER_PROMPT.format(
                            image_description=class_name),
                    ]
                case _:
                    raise ValueError(f"Unknown or missing benchmark_name: {benchmark_name!r}")

            chat_messages = [
                {"role": "system", "content": [system_prompt]},
                {"role": "user", "content": [user_prompt, pred_image]},
            ]

            response_text = ask_gpt_chat(chat_messages, model=model)
            result["metric_details"] = (   # the judge's raw answer for the table recap
                f"{response_text}" + (f" | clipped={clipped:.2f}" if clipped else ""))
            is_correct = _parse_judge_answer(response_text)

            judged_count += 1
            result["metric_value"] = is_correct
            result["vlm_judge"] = is_correct
            if is_correct:
                correct_count += 1
        except Exception as e:
            print(f"Error occurred while judging result: {e}")
            result["metric_value"] = False
            result["vlm_judge"] = False
            result.setdefault("metric_details", f"judge error: {e}")
            error_count += 1

    metrics = {
        "vlm_judge_acc": correct_count / judged_count if judged_count > 0 else np.nan,
        "error_count": error_count,
    }
    return metrics, results


def classify_shape_and_position(results):
    """Score shape-arrangement predictions against the GT shape, position, and bbox."""
    from whiteboard.evaluation.scoring_arrangement import (
        classify_shape_and_position as score_shape_arrangement,
        parse_class_name,
    )

    error_count = 0
    correct_count = 0

    for result in results:
        try:
            image_path = result["image_uri"]
            canvas_size = result.get("canvas_size")

            # Always use markup parser
            pred_cmds, _ = parse_markup(result["raw_pred"])
            # Use priority order: image > canvas_size > computed
            if image_path and isinstance(image_path, str) and os.path.exists(image_path):
                _, _, pred_cmds, _ = resolve_canvas_size(image_path, pred_cmds=pred_cmds)
            elif canvas_size is not None:
                # Use canvas_size hint, but still resolve coordinates from commands for proper centering
                _, _, pred_cmds, _ = resolve_canvas_size(None, pred_cmds=pred_cmds, default_size=canvas_size)

            shape, position, bbox = parse_class_name(result.get("class_name", ""))
            if not shape or not position or bbox is None:
                raise ValueError(f"Invalid class_name payload: {result.get('class_name', '')}")

            is_correct, reason = score_shape_arrangement(shape, position, bbox, pred_cmds)
            result["metric_value"] = bool(is_correct)
            result["metric_details"] = reason
            correct_count += int(is_correct)
        except Exception as e:
            print(f"Error in classify_shape_and_position: {e}")
            result["metric_value"] = False
            result["metric_details"] = str(e)
            error_count += 1

    metrics = {
        "shape_arrangement_acc": correct_count / len(results) if results else np.nan,
        "error_count": error_count,
    }
    return metrics, results


def CLIPScore(
    results,
    clip_model_name="openai/clip-vit-base-patch16",
    clip_model=None,
    clip_processor=None,
    device=None,
):
    """
    Evaluate predictions by using CLIP to classify each rendering among result["all_classes"].
    The returned metrics are top-1 and top-5 classification accuracy against result["class_name"].
    """

    if clip_model is None or clip_processor is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        clip_model = CLIPModel.from_pretrained(clip_model_name).to(device)
        clip_processor = CLIPProcessor.from_pretrained(clip_model_name)
        clip_model.eval()

    clip_scores = []
    clip_top5_scores = []
    error_count = 0

    for sample_idx, result in enumerate(results):
        try:
            parser_fn = parse_markup

            class_name = result.get("class_name")
            all_classes = result.get("all_classes")
            if len(all_classes) < 2:
                raise ValueError(f"Missing classes for CLIPScore evaluation: {all_classes}")

            image_path = result["image_uri"]
            canvas_size = result.get("canvas_size")
            try:
                # Render at CLIP's native 224 (see rendering_fn.render_for_clip): the old path
                # rasterised on a bbox-fitted or 256 canvas and let CLIPProcessor resample it,
                # so framing and line weight varied with the prediction's coordinate range.
                pred_image = render_for_clip(result["raw_pred"], parser_fn, image_path,
                                             canvas_size=canvas_size)
            except ValueError:
                # Non-renderable predictions are counted as misses.
                clip_scores.append(0.0)
                clip_top5_scores.append(0.0)
                result["metric_value"] = False
                result["clipscore"] = 0.0
                result["clipscore_top5"] = 0.0
                continue

            # "A drawing of" describes the stimulus better than "An image of" — these are
            # line sketches, not photographs. NB this changes CLIP scores: the wording moves
            # models by different amounts (4-9pp measured), so historical clipscore_top1/top5
            # are not comparable across this change. See docs/analysis/clip_caption*.md.
            captions = [CLIP_CAPTION.format(c) for c in all_classes]

            with torch.inference_mode():
                image_inputs = clip_processor(images=[pred_image], return_tensors="pt").to(device)
                text_inputs = clip_processor(text=captions, return_tensors="pt", padding=True).to(device)

                image_output = clip_model.get_image_features(pixel_values=image_inputs["pixel_values"])
                text_output = clip_model.get_text_features(
                    input_ids=text_inputs["input_ids"],
                    attention_mask=text_inputs["attention_mask"],
                )

                # Extract embeddings from BaseModelOutputWithPooling objects
                image_embeds = image_output if isinstance(image_output, torch.Tensor) else image_output.pooler_output
                text_embeds = text_output if isinstance(text_output, torch.Tensor) else text_output.pooler_output

                image_embeds = F.normalize(image_embeds, p=2, dim=-1)
                text_embeds = F.normalize(text_embeds, p=2, dim=-1)
                similarities = image_embeds @ text_embeds.T

            top5_indices = torch.argsort(similarities, dim=-1, descending=True)[0][:5]
            top5_class_names = [all_classes[int(i)] for i in top5_indices.tolist()]
            is_correct = float(top5_class_names[0] == class_name)
            is_correct_top5 = float(class_name in top5_class_names)
            result["metric_details"] = ", ".join(top5_class_names)

            clip_scores.append(is_correct)
            clip_top5_scores.append(is_correct_top5)
            result["metric_value"] = bool(is_correct)
            result["clipscore"] = is_correct
            result["clipscore_top5"] = is_correct_top5

        except Exception as e:
            print(f"Error occurred while evaluating CLIP score: {e}")
            error_count += 1

    metrics = {
        "clipscore_top1_acc": float(np.mean(clip_scores)) if clip_scores else np.nan,
        "clipscore_top5_acc": float(np.mean(clip_top5_scores)) if clip_top5_scores else np.nan,
        "error_count": error_count,
    }
    return metrics, results
    
    