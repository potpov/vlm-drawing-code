from PIL import Image, ImageDraw
from io import BytesIO
import numpy as np
import torch
import wandb
import cairosvg
import io
import os

from whiteboard.utils import parse_markup, sample_from_commands, resolve_canvas_size
from whiteboard.utils import scan_svg_points, shift_svg_commands
from whiteboard.utils import chamfer_distance, dtw_distance, recompose_sketch

SAMPLING_DIST = 15  # distance for sampling points along the paths
RADIUS = 3  # radius for drawing points
BORDER_WIDTH = 2


def _add_borders(img, divider_x=None):
    """Draw thin black outer border and optional vertical divider between two side-by-side images."""
    draw = ImageDraw.Draw(img)
    w, h = img.size
    draw.rectangle([0, 0, w - 1, h - 1], outline="black", width=BORDER_WIDTH)
    if divider_x is not None:
        draw.line([(divider_x, 0), (divider_x, h - 1)], fill="black", width=BORDER_WIDTH)
    return img


# ── fixed-scale judge render ────────────────────────────────────────────────
# Moved from scripts/render_judge_fixed_scale.py. `render_prediction_on_canvas` sizes the
# canvas from the prediction's own bbox when the sample pins neither an image nor a
# canvas_size (plot_functions), while stroke_width stays a hard-coded 5 — so line weight
# ranges 1.1%..8.3% of the image and a math-unit prediction (M -10 0 L 10 0) reaches the
# judge as a 60x60 ink blob. These render every sample at TARGET_JUDGE with a
# canvas-relative stroke instead. Same signature and same ValueError contract, so it is a
# drop-in for the judge path.
TARGET_JUDGE = 512      # every judge image comes out at TARGET_JUDGE x TARGET_JUDGE
STROKE_FRAC = 5 / 504   # ~1% of the canvas — the weight the GT is drawn with on its 504 canvas
MARGIN = 0.05           # bbox padding when the sample pins no frame

def _source_frame(pred_cmds, image_path=None, canvas_size=None):
    """(width, height, cmds, has_frame) — the coordinate frame to map onto the target canvas.

    Mirrors the priority of `utils.resolve_canvas_size` (image > canvas_size > content bbox) so a
    swap-in keeps the same semantics; the difference is what happens afterwards.
    """
    if image_path and isinstance(image_path, str) and os.path.exists(image_path):
        with Image.open(image_path) as img:
            return img.width, img.height, pred_cmds, True
    if canvas_size:
        return canvas_size, canvas_size, pred_cmds, True

    pts = scan_svg_points(pred_cmds)
    if not pts:
        return TARGET_JUDGE, TARGET_JUDGE, pred_cmds, False

    xs, ys = zip(*pts)
    span = max(max(xs) - min(xs), max(ys) - min(ys))
    if span <= 1e-6:            # a single point / degenerate stroke: give it a frame to sit in
        span = 1.0
    side = span * (1 + 2 * MARGIN)
    dx = (side - (max(xs) - min(xs))) / 2.0 - min(xs)
    dy = (side - (max(ys) - min(ys))) / 2.0 - min(ys)
    return side, side, shift_svg_commands(pred_cmds, dx, dy), False


def render_prediction_fixed_scale(
    raw_pred, parser_fn, image_path=None, canvas_size=None, target=TARGET_JUDGE,
    stroke_frac=STROKE_FRAC, color="rgb(0, 0, 0)",
):
    """Drop-in replacement for `render_prediction_on_canvas`: always `target x target`,
    stroke always `stroke_frac` of the canvas, aspect ratio never distorted."""
    try:
        pred_cmds, _ = parser_fn(raw_pred)
    except Exception as exc:
        raise ValueError("Prediction is not renderable: parse failed") from exc
    if len(pred_cmds) == 0:
        raise ValueError("Prediction is not renderable: empty command list")

    src_w, src_h, pred_cmds, has_frame = _source_frame(pred_cmds, image_path, canvas_size)
    scale = target / max(src_w, src_h)
    out_w, out_h = max(1, round(src_w * scale)), max(1, round(src_h * scale))

    # stroke is expressed in SOURCE units so that after the uniform scale it lands on
    # stroke_frac * target px, whatever the prediction's coordinate range was
    svg = recompose_sketch(
        pred_cmds,
        color=[color] * len(pred_cmds),
        show_last_controls=False,
        im_width=src_w,
        im_height=src_h,
        stroke_width=stroke_frac * max(src_w, src_h),
        linecap="round",
        fill="none",
    )
    foreground = Image.open(
        io.BytesIO(cairosvg.svg2png(bytestring=svg.encode("utf-8"), output_width=out_w, output_height=out_h))
    ).convert("RGBA")

    canvas = Image.new("RGBA", (target, target), (255, 255, 255, 255))
    if has_frame and image_path and isinstance(image_path, str) and os.path.exists(image_path):
        canvas.paste(Image.open(image_path).convert("RGBA").resize((out_w, out_h)),
                     ((target - out_w) // 2, (target - out_h) // 2))
    canvas.paste(foreground, ((target - out_w) // 2, (target - out_h) // 2), foreground)
    return canvas.convert("RGB")


def content_span(raw_pred, parser_fn):
    """Largest bbox side of the drawing, in its own coordinate units — None when unparseable.

    A prediction can be a perfectly good plot drawn at 20px on a 504 canvas. The fixed-scale
    render blows it up to fill the frame (which is what the judge should see), so the panel would
    otherwise lose the fact that it was microscopic. Report it in the caption instead.
    """
    try:
        cmds, _ = parser_fn(raw_pred)
        pts = scan_svg_points(cmds)
    except Exception:
        return None
    if not pts:
        return None
    xs, ys = zip(*pts)
    return max(max(xs) - min(xs), max(ys) - min(ys))


def clipped_fraction(raw_pred, parser_fn, image_path=None, canvas_size=None) -> float:
    """Fraction of control points the frame cuts off — 0.0 whenever there is no frame to leave.

    Worth logging next to the judge verdict: today a prediction drawn outside the canvas just
    vanishes, and the judge marks it wrong without anything recording why.
    """
    try:
        pred_cmds, _ = parser_fn(raw_pred)
        pts = scan_svg_points(pred_cmds)
    except Exception:
        return 0.0
    if not pts:
        return 0.0
    if image_path and isinstance(image_path, str) and os.path.exists(image_path):
        with Image.open(image_path) as img:
            w, h = img.size
    elif canvas_size:
        w = h = canvas_size
    else:
        return 0.0
    return sum(not (0 <= x <= w and 0 <= y <= h) for x, y in pts) / len(pts)


# ──────────────────────────── before/after harness ────────────────────────────


def render_prediction_on_canvas(raw_pred, parser_fn, image_path, canvas_size=None):
    """Render a single prediction to a PIL Image tensor with priority fallback for canvas size."""
    try:
        pred_cmds, _ = parser_fn(raw_pred)
    except Exception as exc:
        raise ValueError("Prediction is not renderable: parse failed") from exc

    if len(pred_cmds) == 0:
        raise ValueError("Prediction is not renderable: empty command list")

    # resolve_canvas_size handles priority: image > canvas_size > coordinates
    canvas_width, canvas_height, pred_cmds, _ = resolve_canvas_size(
        image_path,
        pred_cmds=pred_cmds,
        canvas_size=canvas_size,
    )

    if image_path and isinstance(image_path, str) and os.path.exists(image_path):
        canvas = Image.open(image_path).convert("RGBA")
    else:
        canvas = Image.new("RGBA", (canvas_width, canvas_height), (255, 255, 255, 255))

    svg = recompose_sketch(
        pred_cmds,
        color=["rgb(0, 0, 0)"] * len(pred_cmds),
        show_last_controls=False,
        im_width=canvas_width,
        im_height=canvas_height,
        stroke_width=5,
        linecap="round",
        fill="none",
    )

    foreground = Image.open(BytesIO(cairosvg.svg2png(bytestring=svg.encode("utf-8")))).convert("RGBA")
    canvas.paste(foreground, (0, 0), foreground)
    return canvas.convert("RGB")



# ── CLIP-native render ──────────────────────────────────────────────────────
# CLIPProcessor resizes whatever it is handed to 224 and centre-crops. Production used to
# rasterise on the canvas `resolve_canvas_size` picked — 256 for the completion tasks, or a box
# fitted to the prediction's own bbox for draw_common_objects (65..1025 px measured) — so line
# weight and framing depended on the prediction's coordinate range and everything was resampled.
# Rendering at 224 directly removes the resample. NOTE the two cases need different handling:
# a task with a known frame (image/canvas_size) scales by a FIXED factor, while a bbox-space task
# must fit its own bbox first — applying a fixed 224/256 there shrinks a small drawing to a speck.
CLIP_RES = 224
# Stroke is a RENDERING choice, not part of the prediction, so it must not depend on how large
# the model happened to draw. Production states 5px on the resolved canvas; for
# draw_common_objects that canvas is fitted to the prediction's own bbox (60..570px measured),
# so CLIP received 5*224/canvas = 1.96..18.67px — a 9.5x spread, fat lines for models that draw
# small. Ground truth, whose canvas is always ~294px, lands at 3.80px every time. Pin every
# prediction to that same 3.8px so predictions and GT are rendered alike; docs/analysis/
# clip_stroke_width.md measured every GT hit inside the 2.5-8px band and 0/19 hits above 8px.
CLIP_STROKE_AT_RES = 3.8


def render_for_clip(raw_pred, parser_fn, image_path=None, canvas_size=None, res=CLIP_RES):
    """Prediction rendered at CLIP's native resolution, context underneath when there is one.

    Same ValueError contract as `render_prediction_on_canvas`.
    """
    try:
        pred_cmds, _ = parser_fn(raw_pred)
    except Exception as exc:
        raise ValueError("Prediction is not renderable: parse failed") from exc
    if len(pred_cmds) == 0:
        raise ValueError("Prediction is not renderable: empty command list")

    # Use PRODUCTION's frame (resolve_canvas_size: image > canvas_size > bbox+40) so the
    # geometry and the 5px stroke keep exactly the weight they have today — the ONLY change is
    # rasterising at `res` instead of letting CLIPProcessor resample. `_source_frame`'s 5%
    # bbox margin is for the judge path, where the stroke is canvas-relative; combining it with
    # a fixed 5px stroke turns a span-20 drawing into a 51px-stroke blob.
    src_w, src_h, pred_cmds, _ = resolve_canvas_size(
        image_path, pred_cmds=pred_cmds, canvas_size=canvas_size)
    scale = res / max(src_w, src_h)

    canvas = Image.new("RGB", (res, res), (255, 255, 255))
    if image_path and isinstance(image_path, str) and os.path.exists(image_path):
        # the given context IS most of the canvas for the completion tasks
        canvas.paste(Image.open(image_path).convert("RGB").resize((res, res), Image.LANCZOS), (0, 0))

    svg = recompose_sketch(
        pred_cmds,
        color=["rgb(0, 0, 255)"] * len(pred_cmds),
        show_last_controls=False,
        im_width=src_w,
        im_height=src_h,
        # stated in SOURCE units so that after the uniform scale it lands at exactly
        # CLIP_STROKE_AT_RES px on the `res` canvas, whatever the source canvas was
        stroke_width=CLIP_STROKE_AT_RES * max(src_w, src_h) / res,
        linecap="round",
        fill="none",
    )
    fg = Image.open(BytesIO(cairosvg.svg2png(
        bytestring=svg.encode("utf-8"),
        output_width=max(1, round(src_w * scale)),
        output_height=max(1, round(src_h * scale)),
    ))).convert("RGBA")
    canvas.paste(fg, (0, 0), fg)
    return canvas


def clip_caption(class_name, top5_names, is_hit):
    """target=BIRD | OK | clip=bird, beach, tree, ball, eye"""
    return (f"target={str(class_name).upper()} | {'OK' if is_hit else 'FAIL'} | "
            f"clip={', '.join(top5_names) if top5_names else '-'}")


def render_predictions(results, add_bg=False):
    """Render predictions with ground truth for visualization."""
    wandb_imgs = []
    error_count = 0

    for result in results:
        try: 
            image_path = result["image_uri"]
            canvas_size = result.get("canvas_size")

            # Always use markup parser for this project
            parser = parse_markup

            pred_cmds, _ = parser(result["raw_pred"])
            gt_cmds, _ = parser(result["raw_gt"])

            width, height, pred_cmds, gt_cmds = resolve_canvas_size(
                image_path,
                pred_cmds=pred_cmds,
                gt_cmds=gt_cmds,
                canvas_size=canvas_size,
            )

            if len(pred_cmds) == 0 or len(gt_cmds) == 0:
                raise ValueError("Empty command list after parsing")
            
            output_canvas = Image.new('RGBA', (width * 2, height), (255, 255, 255, 255))

            sampled_pred = [sample_from_commands(cmd, sample_distance=SAMPLING_DIST) for cmd in pred_cmds]
            sampled_gt = [sample_from_commands(cmd, sample_distance=SAMPLING_DIST) for cmd in gt_cmds]

            pred_points = torch.asarray([pt for sublist in sampled_pred for pt in sublist])
            gt_points = torch.asarray([pt for sublist in sampled_gt for pt in sublist])

            if pred_points.numel() == 0 or gt_points.numel() == 0:
                raise ValueError("No sampled points for rendering")
            
            gt_points = gt_points.unique_consecutive(dim=0)
            pred_points = pred_points.unique_consecutive(dim=0)
            
            # Load background image if add_bg is True
            bg_image = None
            if add_bg and image_path and isinstance(image_path, str) and os.path.exists(image_path):
                bg_image = Image.open(image_path).convert("RGBA").resize((width, height))
            
            # Image 1. Ground Truth only
            svg_combined = recompose_sketch(gt_cmds, color=["rgb(0, 255, 0)"] * len(gt_cmds), show_last_controls=False, im_height=height, im_width=width, stroke_width=5, linecap="round")
            png_gt = cairosvg.svg2png(bytestring=svg_combined.encode('utf-8'))
            png_gt = Image.open(BytesIO(png_gt))
            
            if bg_image:
                gt_canvas = bg_image.copy()
                gt_canvas.paste(png_gt, (0, 0), png_gt)
            else:
                gt_canvas = png_gt
            
            draw = ImageDraw.Draw(gt_canvas)
            for (x, y) in gt_points:
                draw.ellipse([x-RADIUS, y-RADIUS, x+RADIUS, y+RADIUS], fill='green', outline='black')
            output_canvas.paste(gt_canvas, (0, 0), gt_canvas)
            
            # Image 2. Prediction only (chamfer matches are highlighted)
            svg_pred = recompose_sketch(pred_cmds, color=["rgb(0, 0, 255)"] * len(pred_cmds), show_last_controls=False, im_height=height, im_width=width, stroke_width=5, linecap="round")
            png_pred = cairosvg.svg2png(bytestring=svg_pred.encode('utf-8'))
            png_pred = Image.open(BytesIO(png_pred))
            
            if bg_image:
                pred_canvas = bg_image.copy()
                pred_canvas.paste(png_pred, (0, 0), png_pred)
            else:
                pred_canvas = png_pred
            
            draw = ImageDraw.Draw(pred_canvas)

            for (x, y) in pred_points: 
                draw.ellipse([x-RADIUS, y-RADIUS, x+RADIUS, y+RADIUS], fill='red', outline='black')
            output_canvas.paste(pred_canvas, (width, 0), pred_canvas)

            metric_value = result.get("metric_value", "n/a")
            _add_borders(output_canvas, divider_x=width)
            wandb_imgs.append(
                wandb.Image(
                    output_canvas,
                    caption=f"GT vs Pred. Chamfer Bidirectional:{metric_value}"
                )
            )

        except Exception as e:
            print(
                f"Error occurred while rendering. {type(e).__name__}: {e}"
            )
            wandb_imgs.append(
                wandb.Image(
                    np.zeros((100, 100, 3), dtype=np.uint8),
                    caption="Rendering failed: placeholder",
                )
            )
            error_count += 1
        
    return wandb_imgs


def render_predictions_with_bg(results):
    """Render predictions with ground truth and input image background."""
    return render_predictions(results, add_bg=True)


def render_place_digits(results):
    """Render GT vs pred for the digit-placement tasks (no input image).

    Same side-by-side GT|pred layout as ``render_predictions``, but also draws
    the prompt's context digit — which ``PlaceNextDigit`` exports as
    ``context_paths`` in ``scoring_meta`` — in muted gray on BOTH panels, so the
    target digit's placement can be judged against the digit it was told to sit
    next to. The context is a *given*: it carries no chamfer dots and is never
    scored. Samples without a context (``PlaceOneDigit``) render exactly like
    ``render_predictions``.

    Absolute placement is preserved because the place tasks export
    ``canvas_size`` (= 504), so ``resolve_canvas_size`` pins the frame instead of
    cropping to the digit's bbox; the (unshifted) context paths share that frame.
    """
    wandb_imgs = []
    error_count = 0

    for result in results:
        try:
            image_path = result["image_uri"]
            canvas_size = result.get("canvas_size")

            # Always use markup parser for this project
            parser = parse_markup

            pred_cmds, _ = parser(result["raw_pred"])
            gt_cmds, _ = parser(result["raw_gt"])

            # Context digit (PlaceNextDigit only): parsed for display, not scored.
            meta = result.get("scoring_meta") or {}
            ctx_paths = meta.get("context_paths")
            ctx_cmds = []
            if ctx_paths:
                try:
                    ctx_cmds, _ = parser("<answer>\n" + ctx_paths + "\n</answer>")
                except Exception:
                    ctx_cmds = []

            width, height, pred_cmds, gt_cmds = resolve_canvas_size(
                image_path,
                pred_cmds=pred_cmds,
                gt_cmds=gt_cmds,
                canvas_size=canvas_size,
            )

            if len(pred_cmds) == 0 or len(gt_cmds) == 0:
                raise ValueError("Empty command list after parsing")

            output_canvas = Image.new('RGBA', (width * 2, height), (255, 255, 255, 255))

            sampled_pred = [sample_from_commands(cmd, sample_distance=SAMPLING_DIST) for cmd in pred_cmds]
            sampled_gt = [sample_from_commands(cmd, sample_distance=SAMPLING_DIST) for cmd in gt_cmds]

            pred_points = torch.asarray([pt for sublist in sampled_pred for pt in sublist])
            gt_points = torch.asarray([pt for sublist in sampled_gt for pt in sublist])

            if pred_points.numel() == 0 or gt_points.numel() == 0:
                raise ValueError("No sampled points for rendering")

            gt_points = gt_points.unique_consecutive(dim=0)
            pred_points = pred_points.unique_consecutive(dim=0)

            # Shared context foreground (gray), pasted under GT/pred on each panel.
            ctx_png = None
            if ctx_cmds:
                svg_ctx = recompose_sketch(ctx_cmds, color=["rgb(140, 140, 140)"] * len(ctx_cmds), show_last_controls=False, im_height=height, im_width=width, stroke_width=5, linecap="round")
                ctx_png = Image.open(BytesIO(cairosvg.svg2png(bytestring=svg_ctx.encode('utf-8')))).convert("RGBA")

            # Image 1. Ground Truth (context drawn under it)
            if ctx_png:
                output_canvas.paste(ctx_png, (0, 0), ctx_png)
            svg_gt = recompose_sketch(gt_cmds, color=["rgb(0, 255, 0)"] * len(gt_cmds), show_last_controls=False, im_height=height, im_width=width, stroke_width=5, linecap="round")
            gt_canvas = Image.open(BytesIO(cairosvg.svg2png(bytestring=svg_gt.encode('utf-8')))).convert("RGBA")
            draw = ImageDraw.Draw(gt_canvas)
            for (x, y) in gt_points:
                draw.ellipse([x-RADIUS, y-RADIUS, x+RADIUS, y+RADIUS], fill='green', outline='black')
            output_canvas.paste(gt_canvas, (0, 0), gt_canvas)

            # Image 2. Prediction (same context drawn under it)
            if ctx_png:
                output_canvas.paste(ctx_png, (width, 0), ctx_png)
            svg_pred = recompose_sketch(pred_cmds, color=["rgb(0, 0, 255)"] * len(pred_cmds), show_last_controls=False, im_height=height, im_width=width, stroke_width=5, linecap="round")
            pred_canvas = Image.open(BytesIO(cairosvg.svg2png(bytestring=svg_pred.encode('utf-8')))).convert("RGBA")
            draw = ImageDraw.Draw(pred_canvas)
            for (x, y) in pred_points:
                draw.ellipse([x-RADIUS, y-RADIUS, x+RADIUS, y+RADIUS], fill='red', outline='black')
            output_canvas.paste(pred_canvas, (width, 0), pred_canvas)

            metric_value = result.get("metric_value", "n/a")
            ctx_note = " Context in gray." if ctx_cmds else ""
            _add_borders(output_canvas, divider_x=width)
            wandb_imgs.append(
                wandb.Image(
                    output_canvas,
                    caption=f"GT vs Pred.{ctx_note} Chamfer Bidirectional:{metric_value}"
                )
            )

        except Exception as e:
            print(
                f"Error occurred while rendering. {type(e).__name__}: {e}"
            )
            wandb_imgs.append(
                wandb.Image(
                    np.zeros((100, 100, 3), dtype=np.uint8),
                    caption="Rendering failed: placeholder",
                )
            )
            error_count += 1

    return wandb_imgs


def render_perps(results):
    """Render predictions for perpendicular finetuning."""

    wandb_imgs = []
    error_count = 0

    for result in results:
        try: 
            image_path = result["image_uri"]
            canvas_size = result.get("canvas_size")

            # Always use markup parser for this project
            parser = parse_markup

            pred_cmds, _ = parser(result["raw_pred"])
            width, height, pred_cmds, _ = resolve_canvas_size(image_path, pred_cmds=pred_cmds, canvas_size=canvas_size)

            if len(pred_cmds) == 0:
                raise ValueError("Empty command list after parsing")

            if image_path and isinstance(image_path, str) and os.path.exists(image_path):
                canvas = Image.open(image_path)
                canvas = canvas.convert('RGBA') if canvas.mode != 'RGBA' else canvas
            else:
                canvas = Image.new('RGBA', (width, height), (255, 255, 255, 255))
            
            # Prediction only (chamfer matches are highlighted)
            svg_pred = recompose_sketch(pred_cmds, color=["rgb(0, 0, 255)"] * len(pred_cmds), show_last_controls=False, im_height=height, im_width=width, stroke_width=5, linecap="round")
            png_pred = cairosvg.svg2png(bytestring=svg_pred.encode('utf-8'))
            png_pred = Image.open(BytesIO(png_pred))
            canvas.paste(png_pred, (0, 0), png_pred)
            
            caption = f"Predictions for perpendicular finetuning."
            _add_borders(canvas)
            wandb_imgs.append(
                wandb.Image(
                    canvas,
                    caption=caption
                )
            )

        except Exception as e:
            print(
                f"Error occurred while rendering. {type(e).__name__}: {e}"
            )
            wandb_imgs.append(
                wandb.Image(
                    np.zeros((100, 100, 3), dtype=np.uint8),
                    caption="Rendering failed: placeholder",
                )
            )
            error_count += 1
        
    return wandb_imgs


def render_vlm_judge(results):
    """Render GT and prediction side by side for function-plot judging.

    GT and prediction are scaled INDEPENDENTLY to TARGET_JUDGE. The old panel resolved ONE
    canvas from GT and prediction together, so a math-unit prediction (span ~20) drawn beside a
    GT spanning 0..504 came out as a speck in the corner — the panel showed a "tiny" prediction
    even when the drawing was fine. Both sides now fill their own square, matching the pixels
    the judge is actually shown (`render_prediction_fixed_scale`).
    """

    wandb_imgs = []
    error_count = 0

    for result in results:
        try:
            image_path = result["image_uri"]
            canvas_size = result.get("canvas_size")

            # Always use markup parser for this project
            parser = parse_markup

            pred_img = render_prediction_fixed_scale(
                result["raw_pred"], parser, image_path, canvas_size=canvas_size,
                color="rgb(0, 0, 255)").convert("RGBA")
            try:
                gt_img = render_prediction_fixed_scale(
                    result["raw_gt"], parser, image_path, canvas_size=canvas_size,
                    color="rgb(0, 170, 0)").convert("RGBA")
            except ValueError:
                gt_img = Image.new("RGBA", pred_img.size, (255, 255, 255, 255))

            width, height = pred_img.size
            combined_canvas = Image.new("RGBA", (width * 2, height), (255, 255, 255, 255))
            combined_canvas.paste(gt_img, (0, 0), gt_img)
            combined_canvas.paste(pred_img, (width, 0), pred_img)

            verdict = result.get("metric_value")
            verdict_s = "OK" if verdict is True else ("FAIL" if verdict is False else "n/a")
            span = content_span(result["raw_pred"], parser)
            gt_span = content_span(result["raw_gt"], parser) or 504
            # both sides are blown up to fill, so record the true drawn size
            span_s = (f" | pred span={span:.0f}px vs GT {gt_span:.0f}px"
                      if span is not None else "")
            caption = (f'{verdict_s} | target={result.get("class_name", "")}'
                       f'{span_s}  (GT left, pred right)')
            _add_borders(combined_canvas, divider_x=width)
            wandb_imgs.append(wandb.Image(combined_canvas, caption=caption))
            continue

        except Exception as e:
            print(f"Error occurred while rendering. {type(e).__name__}: {e}")
            wandb_imgs.append(
                wandb.Image(
                    np.zeros((100, 100, 3), dtype=np.uint8),
                    caption="Rendering failed: placeholder",
                )
            )
            error_count += 1

    return wandb_imgs


def render_clipscore(results):
    """Render predictions for CLIPScore-based datasets, at the SAME 224 the scorer uses.

    Panel and metric must not diverge: the judge path already had that bug (the wandb panel
    resolved a different canvas than the pixels the judge saw), so both go through
    `render_for_clip` here.
    """
    wandb_imgs = []
    error_count = 0

    for result in results:
        try:
            img = render_for_clip(result["raw_pred"], parse_markup, result["image_uri"],
                                  canvas_size=result.get("canvas_size")).convert("RGBA")
            names = [n.strip() for n in str(result.get("metric_details", "")).split(",") if n.strip()]
            caption = clip_caption(result.get("class_name", ""), names,
                                   bool(result.get("metric_value")))
            _add_borders(img)
            wandb_imgs.append(wandb.Image(img, caption=caption))

        except Exception as e:
            print(f"Error occurred while rendering. {type(e).__name__}: {e}")
            wandb_imgs.append(
                wandb.Image(
                    np.zeros((100, 100, 3), dtype=np.uint8),
                    caption="Rendering failed: placeholder",
                )
            )
            error_count += 1

    return wandb_imgs


def render_classify_shape_and_position(results):
    """Render the predicted arrangement overlay for shape-arrangement classification."""
    wandb_imgs = []

    for result in results:
        try:
            image_path = result["image_uri"]
            canvas_size = result.get("canvas_size")

            # Always use markup parser for this project
            parser = parse_markup

            pred_cmds, _ = parser(result["raw_pred"])
            width, height, pred_cmds, _ = resolve_canvas_size(image_path, pred_cmds=pred_cmds, canvas_size=canvas_size)

            if len(pred_cmds) == 0:
                raise ValueError(f"Empty command list after parsing. Pred commands: {len(pred_cmds)}")

            if image_path and isinstance(image_path, str) and os.path.exists(image_path):
                output_img = Image.open(image_path).convert("RGBA").resize((width, height))
            else:
                output_img = Image.new("RGBA", (width, height), (255, 255, 255, 255))

            pred_canvas = recompose_sketch(
                pred_cmds,
                color=["rgb(0, 0, 255)"] * len(pred_cmds),
                show_last_controls=False,
                stroke_width=5,
                linecap="round",
                im_height=height,
                im_width=width,
            )
            pred_img = Image.open(BytesIO(cairosvg.svg2png(bytestring=pred_canvas.encode("utf-8")))).convert("RGBA")
            output_img.paste(pred_img, (0, 0), pred_img)

            _add_borders(output_img)
            wandb_imgs.append(
                wandb.Image(
                    output_img,
                    caption=(
                        f"arrangement_acc={result.get('metric_value')} | "
                        f"reason={result.get('metric_details', '')} | class={result.get('class_name', '')}"
                    ),
                )
            )
        except Exception as e:
            print(f"Error in render_classify_shape_and_position: {e}")
            wandb_imgs.append(
                wandb.Image(
                    np.zeros((100, 100, 3), dtype=np.uint8),
                    caption="Rendering failed: placeholder",
                )
            )

    return wandb_imgs