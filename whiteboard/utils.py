from PIL import Image
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import torch
import os
from svgpathtools import wsvg, svgstr2paths, parse_path
import re
from bs4 import BeautifulSoup
import math 
from whiteboard.visualization import svg_to_image, make_side_by_side_gif_from_points, get_stroke_colors, save_image_with_legend
import cairosvg
import io
from scipy.spatial import KDTree
from dtaidistance import dtw_ndim
import torch
import numpy as np
import base64
from dotenv import load_dotenv


#########
# LOGGING
#########

def add_wandb_tags(tag):
    new_tags = [tag] if isinstance(tag, str) else list(tag)
    existing = [t.strip() for t in os.environ.get("WANDB_TAGS", "").split(",") if t.strip()]
    # Bare "," — wandb splits WANDB_TAGS on commas WITHOUT stripping, so ", " gave every
    # tag after the first a leading space (' gemma4', ' complete_easy_shapes').
    os.environ["WANDB_TAGS"] = ",".join(dict.fromkeys(existing + [str(t).strip() for t in new_tags if str(t).strip()]))

#################
# SVG Basic UTILS
#################

def extract_sketch_points(svg_string):
    """
    Take the content of an svg file, returns the commands of the bezier curves casted 
    expected svg path structure: "COMMAND<space>COORD"
    """
    pattern_number = re.compile(r"^-?\d+(?:\.\d+)?$")  # regex to match numbers
    _, attributes = svgstr2paths(svg_string, return_svg_attributes=False)
    results = []
    for idx in range(len(attributes)):
        results.append([
            str(int((float(coord)))) if pattern_number.match(coord) else coord
            for coord in attributes[idx]["d"].split(" ") 
        ])
    return results


# ---------------------------------------------------------------------------------------------
# <answer>-tag repair
# ---------------------------------------------------------------------------------------------
# Some distilled checkpoints learn to close </think> and then write the drawing as bare <path>
# lines, with no <answer> wrapper. The strict parser finds no answer, returns no commands, and
# every production scorer counts the sample as a miss over the full denominator -- so the bias is
# always deflation, and the drawing itself is usually correct.
#
# This was measured on Qwen-VL-3.5 27B, whose paper row reports the repaired values for Draw
# Objects, Text-Instructed Shapes and Functions (strict: 0.0 / 16.7 / 16.0). The repair is
# deterministic and a strict NO-OP on well-formed output -- it fires only when all of
#   (1) the prediction has a </think>,
#   (2) nothing after it opens an <answer>,
#   (3) there is at least one <path ...> tag after it
# hold at once -- so it is safe to leave on for every model, and it cannot move the number of a
# model that tags correctly.
#
# Turn it off with WBAI_REPAIR_ANSWER_TAGS=0.
REPAIR_ANSWER_TAGS = os.environ.get("WBAI_REPAIR_ANSWER_TAGS", "1").lower() not in ("0", "false", "no")

# Incremented on every repair; `whiteboard/experiments/benchmark.py` reads and resets it per task
# so the count is reported next to the score instead of being invisible.
ANSWER_TAG_REPAIRS = {"count": 0}


def repair_answer_tags(prediction):
    """Wrap bare post-</think> <path> tags in <answer>. Returns the text unchanged if it does not
    need repair, so callers can apply it unconditionally."""
    if not prediction or "</think>" not in prediction:
        return prediction
    head, tail = prediction.split("</think>", 1)
    if "<answer>" in tail:
        return prediction
    paths = re.findall(r"<path\b[^>]*>", tail)
    if not paths:
        return prediction
    ANSWER_TAG_REPAIRS["count"] += 1
    return head + "</think>\n<answer>\n" + "\n".join(paths) + "\n</answer>"


def parse_markup(string_xml, query="answer"):
    """
    Parse gt/pred from markup using <answer><path d="..."/></answer> into tokenized commands.
    optionally include the context in the <context> tag if passed
    If multiple query tags exist, only the last one is parsed.
    """
    assert query in ["answer", "context"], "Query must be either 'answer' or 'context'."

    if query == "answer" and REPAIR_ANSWER_TAGS:
        string_xml = repair_answer_tags(string_xml)

    format_error = False
    
    # Strip reasoning block — its contents may contain example markup
    if "</think>" in string_xml:
        string_xml = string_xml.split("</think>", 1)[1]

    # Check if the main query tag is ever open
    if string_xml.count(f'<{query}>') == 0:
        format_error = True
        return [], format_error
    
    ######################
    # Block useful for reasoning outputs:
    # if multiple query tags exist, extract content from the last one
    if string_xml.count(f'<{query}>') > 1:
        format_error = True
        # Find the position of the last opening tag
        last_open_idx = string_xml.rfind(f'<{query}>')
        # Extract from last opening tag to end
        string_xml = string_xml[last_open_idx:]
    
    soup = BeautifulSoup(string_xml, 'html.parser')
    tag = soup.find(query)
    
    if tag is None:
        format_error = True
        return [], format_error

    path_tags = tag.find_all("path")
    if len(path_tags) == 0:
        format_error = True
        return [], format_error
    
    # Check if the main query tag is ever closed
    if string_xml.count(f'</{query}>') != 1:
        format_error = True

    paths = []
    number_pattern = re.compile(r"^-?\d+(?:\.\d+)?$")
    for path_tag in path_tags:
        path_str = (path_tag.get("d") or "").strip()
        if not path_str:
            format_error = True
            continue

        # strict check on allowed characters (commands + signed/float coordinates)
        if not re.fullmatch(r"[MLCZ0-9\.\s,\-\+]+", path_str):
            raise ValueError("Invalid characters in path string", path_str)
        
        # add a space between letters and commands if missing
        # path_str = re.sub(r"([MLCZmlcz])", r" \1 ", path_str).strip()
        path_str = re.sub(r"([MLCZ])", r" \1 ", path_str).strip()

        # replace commas with spaces then split by space
        path_str = path_str.replace(",", " ")
        values = [str(int(float(token))) if number_pattern.fullmatch(token) else token for token in path_str.split()]

        # A `d` that opens on a bare coordinate instead of a command letter is invalid SVG
        # (the spec requires an initial moveto) AND it HANGS cairosvg 2.8.2 forever: in
        # cairosvg/path.py the token-spacing loop leaves `letter` bound to "Z", so a non-letter
        # first token matches no branch, the zZ dispatch consumes nothing, and the `while string`
        # loop never shrinks its input — a silent single-core spin with no exception and no
        # timeout. Job 2495089_28 burned 4h20m of 4 idle GPUs on one such prediction
        # (`<path d="192 128 L 192 256"/>`, the model dropped the M). Drop the path like an
        # empty `d`; the other paths in the same answer still render.
        if values and values[0] not in ("M", "L", "C", "Z"):
            format_error = True
            continue

        paths.append(values)
    
    return paths, format_error


def scan_svg_points(cmds):
    # Number of coordinate tokens following each command token.
    # QuickDraw data uses M/L; C is kept for compatibility with other datasets.
    coord_tokens_per_command = {"M": 2, "L": 2, "C": 6}
    points = []

    for command in cmds or []:
        i = 0
        while i < len(command):
            token = str(command[i]).upper()
            coord_tokens = coord_tokens_per_command.get(token, 0)

            if coord_tokens == 0 or i + coord_tokens >= len(command):
                i += 1
                continue

            for j in range(0, coord_tokens, 2):
                x_idx = i + 1 + j
                y_idx = i + 2 + j
                try:
                    x_val = float(command[x_idx])
                    y_val = float(command[y_idx])
                    points.append((x_val, y_val))
                except (TypeError, ValueError):
                    continue

            i += coord_tokens + 1

    return points


def shift_svg_commands(cmds, dx, dy):
    coord_tokens_per_command = {"M": 2, "L": 2, "C": 6}

    def format_coord(value):
        rounded = round(value)
        if abs(value - rounded) < 1e-6:
            return str(int(rounded))
        return f"{value:.6f}".rstrip("0").rstrip(".")

    shifted_commands = []
    for command in cmds or []:
        shifted = []
        i = 0

        while i < len(command):
            token = str(command[i]).upper()
            coord_tokens = coord_tokens_per_command.get(token, 0)

            if coord_tokens == 0 or i + coord_tokens >= len(command):
                shifted.append(command[i])
                i += 1
                continue

            shifted.append(command[i])
            for j in range(0, coord_tokens, 2):
                x_idx = i + 1 + j
                y_idx = i + 2 + j
                x_val = float(command[x_idx]) + dx
                y_val = float(command[y_idx]) + dy
                shifted.extend([format_coord(x_val), format_coord(y_val)])

            i += coord_tokens + 1

        shifted_commands.append(shifted)

    return shifted_commands


def resolve_canvas_size(image_path, pred_cmds=None, gt_cmds=None, canvas_size=None, default_size=256):
    if image_path and isinstance(image_path, str) and os.path.exists(image_path):
        with Image.open(image_path) as img:
            return img.width, img.height, pred_cmds, gt_cmds
    
    if canvas_size is not None:
        return canvas_size, canvas_size, pred_cmds, gt_cmds

    pts = scan_svg_points(pred_cmds) + scan_svg_points(gt_cmds)

    if not pts:
        return default_size, default_size, pred_cmds, gt_cmds

    xs, ys = zip(*pts)
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    span_x = max_x - min_x
    span_y = max_y - min_y
    side = min(int(max(span_x, span_y)) + 40, 5000)

    dx, dy = (side - span_x) / 2.0 - min_x, (side - span_y) / 2.0 - min_y

    return side, side, shift_svg_commands(pred_cmds, dx, dy), shift_svg_commands(gt_cmds, dx, dy)

def render(
    output,
    background=None,
    width=504,
    height=504,
    rgb_strokes=None,
    stroke_width=5,
    linecap="round",
    linejoin="round",
    auto_center=False,
):
    """
    Parse the output of a prediction using the parse_markup defined in this file, 
    recompose an SVG string and render the image as PIL image.
    If background is provided, it is used as the background image, otherwise a white.
    When background is None, auto_center=True centers commands on an inferred square canvas.
    """
    cmds = parse_markup(output)[0]
    if background is None:
        if auto_center:
            width, height, cmds, _ = resolve_canvas_size(None, pred_cmds=cmds, default_size=max(width, height))
        background = Image.new('RGB', (width, height), 'white')
    elif isinstance(background, Image.Image):
        width, height = background.size
    elif isinstance(background, str):
        background = Image.open(background)
        width, height = background.size
    else:
        raise ValueError("Background must be either a PIL Image or a file path string.")

    if rgb_strokes is None:
        colors = get_stroke_colors(len(cmds))
    else:
        colors = rgb_strokes * len(cmds)  # "rgb({0}, {1}, {2})" * len(cmds)
    svg = recompose_sketch(
        cmds, 
        color=colors, 
        show_last_controls=False,
        stroke_width=stroke_width,
        linecap=linecap,
        linejoin=linejoin,
        im_width=width,
        im_height=height,
    )
    png_bytes = cairosvg.svg2png(bytestring=svg.encode('utf-8'))
    foreground = Image.open(io.BytesIO(png_bytes))
    background.paste(foreground, (0, 0), foreground)
    return background


def filter_control_points(points_list):
    """
    Takes a command list and keeps only the control points of the bezier curves converting them to float.
    """
    return [eval(p) for p in points_list if p not in ["M", "C", "L", "Z"]]
    
def add_commands(control_points):
    """ 
    Re-include initial Move and Cubic Bezier command into a set of control points.
    """
    print("WARNING: add_commands is deprecated. We support only Polylines now.")
    return [["M", f"{p[0]}", f"{p[1]}", "C", f"{p[2]}", f"{p[3]}", f"{p[4]}", f"{p[5]}", f"{p[6]}", f"{p[7]}"] for p in control_points]


def recompose_sketch(
        points_list, 
        stroke_width=5,
        linecap="round",
        linejoin="round",
        opacity=1.0,
    color="rgb(0, 0, 0)",
        fill="none",
        im_width=500,
        im_height=500,
        show_last_controls=False
        ):
    """
    Recompose a sketch from a list of points, returning an SVG string.
    adds all the boilerplate parts to the svg string
    """
    if type(color) == str:
        color = [color] * len(points_list)

    final_sketch = f"""<?xml version="1.0" ?>\n<svg xmlns="http://www.w3.org/2000/svg" version="1.1" width="{im_width}" height="{im_height}">\n  <defs/>"""
    for command_id, commands in enumerate(points_list):
        final_sketch += f"""
        <path stroke-linejoin="{linejoin}" stroke-linecap="{linecap}" stroke="{color[command_id]}" stroke-width="{stroke_width}" stroke-opacity="{opacity}" fill="{fill}" d="{' '.join(commands)}"/>
        """

    if show_last_controls:
        control = points_list[-1]
        control = filter_control_points(control) 
        for x, y in zip(control[::2], control[1::2]):  # removing commands
            cx, cy = int(x), int(y)
            final_sketch += f'\n  <circle cx="{cx}" cy="{cy}" r="5" fill="rgb(255,0,255)" />'

    final_sketch += "</svg>"
    return final_sketch

def sample_line_by_distance(start, end, sample_distance):
    """Sample points along a line at equal distances."""
    start = np.array(start, dtype=float)
    end = np.array(end, dtype=float)
    
    # Calculate total length
    length = np.linalg.norm(end - start)
    
    if length == 0:
        return [tuple(end)]
    
    # Calculate number of segments
    num_segments = max(1, int(np.ceil(length / sample_distance)))
    
    # Generate evenly spaced points (excluding start, including end)
    t_values = np.linspace(0, 1, num_segments + 1)[1:]  # [1/(n+1), 2/(n+1), ..., 1]
    points = [tuple(start + t * (end - start)) for t in t_values]
    
    return points

def interpolate_line(p0, p1, steps=10):
    """Return sampled points along a line segment from p0 to p1."""
    return [(p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t) for t in [i / steps for i in range(1, steps + 1)]]


def sample_from_commands(cmds, bezier_steps=20, line_steps=None, sample_distance=1.0):
    """Parses a list of path commands and returns a list of sampled points."""

    if line_steps is not None: 
        print("WARNING: line_steps parameter is deprecated. Use sample_distance instead.")

    i = 0
    points = []
    current_pos = None
    start_coords = None
    while i < len(cmds):
        cmd = cmds[i].upper()
        if cmd == 'M':
            x, y = float(cmds[i + 1]), float(cmds[i + 2])
            current_pos = (x, y)
            points.append(current_pos)
            i += 3
            if start_coords is None:
                start_coords = current_pos
        elif cmd == 'L':
            x, y = float(cmds[i + 1]), float(cmds[i + 2])
            target = (x, y)
            if current_pos is None:
                raise ValueError("L command before M command.")
            # sampled = interpolate_line(current_pos, target, steps=line_steps)
            sampled = sample_line_by_distance(current_pos, target, sample_distance)
            points.extend(sampled)
            current_pos = target
            i += 3
        elif cmd == 'C':
            if current_pos is None:
                raise ValueError("C command encountered before initial M command.")
            x1, y1 = float(cmds[i + 1]), float(cmds[i + 2])
            x2, y2 = float(cmds[i + 3]), float(cmds[i + 4])
            x, y   = float(cmds[i + 5]), float(cmds[i + 6])
            bezier_points = get_sampled_points([current_pos, (x1, y1), (x2, y2), (x, y)], steps=bezier_steps)
            if bezier_points[0] == points[-1]:
                bezier_points = bezier_points[1:]
            points.extend(bezier_points)
            current_pos = (x, y)
            i += 7
        elif cmd == 'Z':
            if current_pos is None or start_coords is None:
                raise ValueError("Z command encountered before initial M command.")
            # sampled = interpolate_line(current_pos, start_coords, steps=line_steps)
            sampled = sample_line_by_distance(current_pos, start_coords, sample_distance)
            points.extend(sampled)
            current_pos = start_coords
            i += 1
        else:
            raise ValueError(f"Unknown command {cmd} at position {i}")

    return points


def convert_all_to_poly(cmds, tolerance=1):
    """Parses SVG path commands and converts everything to M and L commands."""
    i = 0
    current_pos = None
    out_cmds = []

    while i < len(cmds):
        cmd = cmds[i]
        if cmd == 'M':
            x, y = float(cmds[i + 1]), float(cmds[i + 2])
            current_pos = (x, y)
            out_cmds.extend(['M', str(int(x)), str(int(y))])
            i += 3
        elif cmd == 'L':
            x, y = float(cmds[i + 1]), float(cmds[i + 2])
            target = (x, y)
            out_cmds.extend(['L', cmds[i + 1], cmds[i + 2]])
            current_pos = target
            i += 3
        elif cmd == 'C':
            if current_pos is None:
                raise ValueError("C command before M command.")
            x1, y1 = float(cmds[i + 1]), float(cmds[i + 2])
            x2, y2 = float(cmds[i + 3]), float(cmds[i + 4])
            x, y   = float(cmds[i + 5]), float(cmds[i + 6])
            lines = flatten_cubic_to_lines(current_pos, (x1, y1), (x2, y2), (x, y), tol=tolerance)
            for _, end in lines:
                out_cmds.extend(['L', str(int(end[0])), str(int(end[1]))])
                
            # bezier_points = get_sampled_points(
            #     [current_pos, (x1, y1), (x2, y2), (x, y)],
            #     steps=bezier_steps
            # )
            # # skip first point if it's the same as current
            # if bezier_points[0] == current_pos:
            #     bezier_points = bezier_points[1:]
            # for pt in bezier_points:
            #     out_cmds.extend(['L', str(int(pt[0])), str(int(pt[1]))])
            current_pos = (x, y)
            i += 7
        else:
            raise ValueError(f"Unknown command {cmd} at index {i}")

    return out_cmds


#########################
# SVG ordering primitives
#########################

def bezier_point(t, p0, p1, p2, p3):
    """Evaluate cubic Bezier curve at parameter t."""
    x = (1 - t)**3 * p0[0] + 3 * (1 - t)**2 * t * p1[0] + 3 * (1 - t) * t**2 * p2[0] + t**3 * p3[0]
    y = (1 - t)**3 * p0[1] + 3 * (1 - t)**2 * t * p1[1] + 3 * (1 - t) * t**2 * p2[1] + t**3 * p3[1]
    return (x, y)


def get_sampled_points(points, steps=20):
    """Sample points along a cubic Bezier curve."""
    if len(points) == 4:
        p0, p1, p2, p3 = points
    elif len(points) == 8:
        p0, p1, p2, p3 = list(zip(points[::2], points[1::2]))
    else:
        raise ValueError("Points must be a list of 4 points or 8 values defining a cubic Bezier curve.")
    return [bezier_point(t, p0, p1, p2, p3) for t in [i / steps for i in range(steps + 1)]]


def sort_strokes(strokes, policy='bbox_center'):
    """
    Sort a list of cubic Bezier curves based on the specified policy.
    Args:
        strokes (list): List of cubic Bezier curves, each defined by four points ((x0, y0), (x1, y1), (x2, y2), (x3, y3)).
        policy (str): Policy for ordering. Options are 'start', 'average', 'bbox_center', 'bbox_topleft'.
    Returns:
        list: Sorted list of cubic Bezier curves.
    """
    order_values = [get_policy_value(stroke, policy) for stroke in strokes]
    sorted_pairs = sorted(zip(strokes, order_values), key=lambda pair: (pair[1][0], pair[1][1]))  # first sort by x, then by y
    return [pair[0] for pair in sorted_pairs]

def get_policy_value(points, policy='bbox_center'):
    """
    Return a value for ordering the paths based on the specified policy.
    Args:
        points (list): A list of points defining the cubic Bezier curve 
        either in the form  ((x0, y0), (x1, y1), (x2, y2), (x3, y3))
        or as a flat list of coordinates [x0, y0, x1, y1, x2, y2, x3, y3]
        policy (str): Policy for ordering. Options are 'start', 'average', 'bbox_center', 'bbox_topleft'.
    """

    if len(points) == 4:  # already sampled points, return just a value for ordering
        p0, _, _, _ = points
    elif len(points) == 8:
        p0, _, _, _ =list(zip(points[::2], points[1::2]))
    else:
        raise ValueError("Points must be a list of 4 points defining a cubic Bezier curve.")
    
    
    samples = get_sampled_points(points)

    if policy == 'start':
        return p0
    elif policy == 'average':
        avg_x = int(sum(p[0] for p in samples) / len(samples))
        avg_y = int(sum(p[1] for p in samples) / len(samples))
        return (avg_x, avg_y)
    elif policy == 'bbox_center':
        xs, ys = zip(*samples)
        return (int(min(xs) + max(xs)) / 2, int(min(ys) + max(ys)) / 2)
    elif policy == 'bbox_topleft':
        xs, ys = zip(*samples)
        return (int(min(xs)), int(min(ys)))
    else:
        raise ValueError("Unknown policy")

####################
#### Conversion utils
####################

# cubic to quadratic 
def midpoint(p1, p2):
    return ((p1[0]+p2[0])/2, (p1[1]+p2[1])/2)

def subdivide_cubic(P0, P1, P2, P3):
    """De Casteljau subdivision of a cubic Bézier curve."""
    P01 = midpoint(P0, P1)
    P12 = midpoint(P1, P2)
    P23 = midpoint(P2, P3)
    P012 = midpoint(P01, P12)
    P123 = midpoint(P12, P23)
    P0123 = midpoint(P012, P123)
    return (P0, P01, P012, P0123), (P0123, P123, P23, P3)

def cubic_flatness(P0, P1, P2, P3):
    """Estimate cubic deviation from linearity."""
    # Use maximum distance of control points from baseline
    def point_line_distance(p, a, b):
        # distance from p to line ab
        num = abs((b[1]-a[1])*p[0] - (b[0]-a[0])*p[1] + b[0]*a[1] - b[1]*a[0])
        den = math.hypot(b[0]-a[0], b[1]-a[1])
        return num / den if den != 0 else 0
    return max(point_line_distance(P1, P0, P3), point_line_distance(P2, P0, P3))

def flatten_cubic_to_lines(P0, P1, P2, P3, tol=0.01):
    """
    Recursively flatten a cubic Bézier into a list of line segments.
    Returns a list of (start_point, end_point) tuples.
    """
    if cubic_flatness(P0, P1, P2, P3) < tol:
        return [(P0, P3)]
    else:
        left, right = subdivide_cubic(P0, P1, P2, P3)
        return flatten_cubic_to_lines(*left, tol=tol) + flatten_cubic_to_lines(*right, tol=tol)

########################
## Distances for points
########################

def chamfer_distance(pred, gt, match_threshold=10.0):
    set_A = torch.as_tensor(gt)
    set_B = torch.as_tensor(pred)
    # remove points that are sampled consecutively
    set_A = set_A.unique_consecutive(dim=0)
    set_B = set_B.unique_consecutive(dim=0)
    tree = KDTree(set_B)
    dist_A = tree.query(set_A)[0]
    tree = KDTree(set_A)
    dist_B = tree.query(set_B)[0]
    matched_A = dist_A < match_threshold
    matched_B = dist_B < match_threshold
    dist_all = np.concatenate([dist_A, dist_B])
    match_rate = ((matched_A.sum()/len(matched_A)) + (matched_B.sum() / len(matched_B))) / 2
    result = {
        "mean_bidirectional": (np.mean(dist_A) + np.mean(dist_B))/2.0,
        "std_bidirectional": np.std(dist_all),
        "mean_gt2pred": np.mean(dist_A),
        "std_gt2pred": np.std(dist_A),
        "sum_gt2pred": np.sum(dist_A),
        "mean_pred2gt": np.mean(dist_B),
        "std_pred2gt": np.std(dist_B),
        # "matches_A": matched_A,
        # "matches_B": matched_B,
        "match_rate": match_rate
    }
    return result


def dtw_distance(pred, gt, match_threshold=10.0):
    gt = torch.as_tensor(gt)
    pred = torch.as_tensor(pred)
    # remove points that are sampled consecutively
    gt = gt.unique_consecutive(dim=0)
    pred = pred.unique_consecutive(dim=0)
    path = dtw_ndim.warping_path(gt.numpy(), pred.numpy())
    dwt_cost = sum(np.linalg.norm(gt[i] - pred[j]) for i, j in path)
    dtw_mean = dwt_cost / len(path)
    dtw_std = np.std([np.linalg.norm(gt[i] - pred[j]) for i, j in path])
    matches = [np.linalg.norm(gt[i] - pred[j]) < match_threshold for i, j in path]
    match_rate = sum(matches) / len(matches)
    return {
        "dtw_cost": dwt_cost,
        "mean_dtw_cost": dtw_mean,
        "std_dtw_cost": dtw_std,
        "matches": matches,
        "match_rate": match_rate
    }


########################
## MODEL UTILS
########################
from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from transformers import Qwen2VLForConditionalGeneration, Qwen2VLProcessor
from transformers import Qwen3VLForConditionalGeneration, AutoModelForImageTextToText

def resolve_attn_implementation(attention_impl, model_name=""):
    """Turn "auto" into something this machine can actually load.

    FlashAttention 2 is NOT in requirements/train.txt: it needs `--no-build-isolation` and a
    matching toolchain, so a clean install does not have it. Defaulting to flash_attention_2
    therefore failed at load time with "the package for FlashAttention2 doesn't seem to be
    installed". "auto" uses it when present and falls back to sdpa when not.

    Gemma 4 never gets FA2 whatever is installed: its head_dim of 512 is beyond what FA2
    supports, which is why the paper's Gemma runs passed --attn_implementation sdpa by hand.
    """
    if attention_impl != "auto":
        return attention_impl
    lowered = (model_name or "").lower()
    if "gemma4" in lowered or "gemma-4" in lowered:
        print("[attn] Gemma 4 head_dim 512 is unsupported by FlashAttention 2; using sdpa.")
        return "sdpa"
    import importlib.util
    if importlib.util.find_spec("flash_attn") is not None:
        return "flash_attention_2"
    print("[attn] flash_attn is not installed; using sdpa. "
          "For the paper's exact kernels: pip install flash-attn==2.8.3 --no-build-isolation")
    return "sdpa"


def load_start_model(model_name, is_multimodal, device, attention_impl="auto", bnb_config=None):

    attention_impl = resolve_attn_implementation(attention_impl, model_name)

    model_arguments = {
        **device
    }
    if attention_impl != "none":
        model_arguments["attn_implementation"] = attention_impl
    else:
        print("Warning: Loading model without any fast attention implementation.")

    if "qwen2.5-" in model_name.lower():
        # load 2.5
        if is_multimodal:
            print(f"Using Vision-and-Language Model ({model_name})")
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_name,
                **model_arguments,
                trust_remote_code=True,
                dtype=torch.bfloat16,
                quantization_config=bnb_config,
            )
            processor = AutoProcessor.from_pretrained(model_name, padding_side="left")
        else:
            print(f"Using Text-Only Model ({model_name})")
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                **model_arguments,
                trust_remote_code=True,
                dtype=torch.bfloat16,
                quantization_config=bnb_config,
            )
            processor = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    elif "qwen2-" in model_name.lower():
        # load 2.0
        assert is_multimodal, "Qwen 2.0 only supports multimodal models."
        print(f"Using Vision-and-Language Model ({model_name})")
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name,
            **model_arguments,
            dtype=torch.bfloat16,
            trust_remote_code=True,
            quantization_config=bnb_config,
        )
        processor = Qwen2VLProcessor.from_pretrained(model_name, padding_side="left")
    elif "qwen3-" in model_name.lower() or "qwen3_" in model_name.lower():
        if is_multimodal: 
            print(f"Using Vision-and-Language Model ({model_name})")
            processor = AutoProcessor.from_pretrained(model_name, padding_side="left")
            model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_name,
                **model_arguments,
                trust_remote_code=True,
                dtype=torch.bfloat16,
                quantization_config=bnb_config,
            )
        else:
            print(f"Using Text-Only Model ({model_name})")
            processor = AutoTokenizer.from_pretrained(model_name, padding_side="left")
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                **model_arguments,
                trust_remote_code=True,
                dtype=torch.bfloat16,
        )
    else:
        # Family-agnostic fallback. The branches above are NAME-matched, so a new Qwen
        # family silently falls off the end: "Qwen/Qwen3.8-27B" contains neither "qwen3-"
        # nor "qwen3_" and used to raise "Unknown model name" here.
        #
        # AutoModelForImageTextToText resolves the class from the model's own config
        # rather than from its name, and was verified to map BOTH families correctly:
        #   Qwen3-VL-32B-Thinking -> Qwen3VLForConditionalGeneration   (vocab 151,936)
        #   Qwen3.8-27B           -> Qwen3_5ForConditionalGeneration   (vocab 248,320)
        # Note Qwen3VLForConditionalGeneration will NOT accept a Qwen3_5Config, so the
        # named branches above genuinely cannot be reused for the newer family.
        #
        # Left as a FALLBACK rather than replacing the branches above: those pin exact
        # classes and processor kwargs that every existing checkpoint was trained with,
        # and rewriting them would change loading for runs we want bit-reproducible.
        if is_multimodal:
            print(f"Using Vision-and-Language Model ({model_name}) via AutoModelForImageTextToText")
            processor = AutoProcessor.from_pretrained(model_name, padding_side="left")
            model = AutoModelForImageTextToText.from_pretrained(
                model_name,
                **model_arguments,
                trust_remote_code=True,
                dtype=torch.bfloat16,
                quantization_config=bnb_config,
            )
        else:
            print(f"Using Text-Only Model ({model_name}) via AutoModelForCausalLM")
            processor = AutoTokenizer.from_pretrained(model_name, padding_side="left")
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                **model_arguments,
                trust_remote_code=True,
                dtype=torch.bfloat16,
                quantization_config=bnb_config,
            )
    return model, processor


def prepare_data_qwen(qwen_version, chat_messages, processor, device, return_template=False):
    """
    Prepare batched chat inputs for Qwen models.

    chat_messages can be:
    - a single conversation: [{"role": ..., "content": [...]}]
    - a batch of conversations: [[{"role": ..., "content": [...]}], ...]

    Each content item is expected to be either text (str) or a PIL image.
    """

    assert qwen_version in ["2", "2.5", "3"], "Qwen version must be '2', '2.5' or '3'."

    if isinstance(chat_messages[0], dict):
        chat_messages = [chat_messages]  # single conversation -> batch of size 1

    # Multimodal processors expose .tokenizer, text tokenizers do not.
    is_multimodal = hasattr(processor, "tokenizer")
    
    batch_messages = []
    batch_images = []
    for conversation in chat_messages:
        messages = []
        images = []

        for message in conversation:
            role = message["role"]
            content = message.get("content", [])
            if not isinstance(content, list):
                content = [content]

            if is_multimodal:
                typed_content = []
                for item in content:
                    if isinstance(item, Image.Image):
                        img_path = getattr(item, "filename", None)
                        if img_path is None:
                            raise ValueError("PIL image must include a valid .filename path")
                        typed_content.append({"type": "image", "image": img_path})
                        images.append(item)
                    else:
                        typed_content.append({"type": "text", "text": str(item)})
                messages.append({"role": role, "content": typed_content})
            else:
                text_content = "\n".join(str(item) for item in content if not isinstance(item, Image.Image))
                messages.append({"role": role, "content": text_content})

        batch_messages.append(messages)
        if is_multimodal:
            batch_images.append(images)
    
    template_text = None

    ###### Qwen 3.0
    if qwen_version == "3":
        if is_multimodal: 
            if return_template:
                template_text = processor.apply_chat_template(
                    batch_messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            inputs = processor.apply_chat_template(
                batch_messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                processor_kwargs={"padding": True},
            )  # no need of calling processor for qwen 3-VL
        else:
            text = processor.apply_chat_template(
                batch_messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True
            )
            if return_template:
                template_text = text
            inputs = processor(text, return_tensors="pt", padding=True)
    ###### Qwen 2.5 and 2.0
    elif qwen_version in ["2", "2.5"]:
        input_text = [
            processor.apply_chat_template(
                mes, 
                tokenize=False,
                add_generation_prompt=True,
            ) for mes in batch_messages
        ]  
        if return_template:
            template_text = input_text

        if is_multimodal:
            inputs = processor(
                text=input_text,
                images=batch_images,
                return_tensors="pt",
                padding=True,
            )
        else:
            inputs = processor(input_text, return_tensors="pt", padding=True)
    else:
        raise ValueError("Unknown Qwen version", qwen_version)
    
    inputs = inputs.to(device)
    if return_template:
        return inputs, template_text
    return inputs

def inference_qwen(model, processor, inputs, max_tokens=32768):
    """
    Single entry to generate text with Qwen models: 2, 2.5 and 3.0.
    Supports text-only and multimodal inputs.
    """

    model.eval()
    # Greedy decoding to match vLLM offline (SamplingParams(temperature=0, ...))
    # so the HF and vLLM backends produce identical outputs for the same prompt.
    generate_kwargs = {
        "max_new_tokens": max_tokens,
        "use_cache": True,
        "do_sample": False,
    }

    # with torch.amp.autocast('cuda', dtype=torch.bfloat16):
    with torch.inference_mode():
        generated_ids = model.generate(**inputs, **generate_kwargs)

    # remove input
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]

    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True,
    )
    
    return output_text


########################
## COMMERCIAL VLM UTILS
########################

def _to_base64_jpeg(img):
    if isinstance(img, str):
        img = Image.open(img)
    if not isinstance(img, Image.Image):
        raise ValueError("Image must be a PIL image or a file path.")

    buffer = io.BytesIO()
    img.convert("RGB").save(buffer, format="JPEG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")

def _is_image(item):
    """Check if an item is a PIL image or an image file path."""
    if isinstance(item, Image.Image):
        return True
    if isinstance(item, str) and item.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp")):
        return True
    return False
 
 
def ask_gpt_chat(messages, model="gpt-5.4", max_tokens=None):
    """
    Query GPT with a multi-turn conversation (supports few-shot with images).
 
    Parameters
    ----------
    messages : list[dict]
        Each dict has "role" ("system"|"user"|"assistant") and "content" (list of str/Image).
    model : str
    max_tokens : int | None
    """
    # Lazy, like ask_claude_chat and ask_gemini_chat: the OpenAI SDK is only needed for the
    # two judge columns and the closed-model rows, so generating data or training must not
    # require it to be installed.
    from openai import OpenAI

    load_dotenv()
    gpt = OpenAI()
 
    system_prompt = None
    api_messages = []
 
    for msg in messages:
        role = msg["role"]
        content_items = msg["content"]
 
        # Extract system prompt separately (OpenAI Responses API uses "instructions")
        if role == "system":
            system_prompt = " ".join(item for item in content_items if isinstance(item, str))
            continue
 
        api_content = []
        for item in content_items:
            if _is_image(item):
                image_input = item
                if isinstance(item, Image.Image) and getattr(item, "filename", None):
                    image_input = item.filename
                api_content.append({
                    "type": "input_image",
                    "image_url": f"data:image/jpeg;base64,{_to_base64_jpeg(image_input)}",
                })
            else:
                text_type = "input_text" if role == "user" else "output_text"
                api_content.append({"type": text_type, "text": str(item)})
 
        api_messages.append({"role": role, "content": api_content})
 
    request = {
        "model": model,
        "input": api_messages,
    }
    if system_prompt:
        request["instructions"] = system_prompt
    if max_tokens is not None:
        request["max_output_tokens"] = max_tokens
 
    response = gpt.responses.create(**request)
    return response.output_text
 
 
def ask_claude_chat(messages, model="claude-sonnet-4-5", max_tokens=4096):
    """
    Query Claude with a multi-turn conversation (supports few-shot with images).
 
    Parameters
    ----------
    messages : list[dict]
        Each dict has "role" ("system"|"user"|"assistant") and "content" (list of str/Image).
    model : str
    max_tokens : int
    """
    import anthropic
 
    load_dotenv()
    client = anthropic.Anthropic()
 
    system_prompt = None
    api_messages = []
 
    for msg in messages:
        role = msg["role"]
        content_items = msg["content"]
 
        if role == "system":
            system_prompt = " ".join(item for item in content_items if isinstance(item, str))
            continue
 
        api_content = []
        for item in content_items:
            if _is_image(item):
                image_input = item
                if isinstance(item, Image.Image) and getattr(item, "filename", None):
                    image_input = item.filename
                api_content.append({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": _to_base64_jpeg(image_input),
                    },
                })
            else:
                api_content.append({"type": "text", "text": str(item)})
 
        api_messages.append({"role": role, "content": api_content})
 
    kwargs = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": api_messages,
    }
    if system_prompt:
        kwargs["system"] = system_prompt
 
    response = client.messages.create(**kwargs)
    return "".join(
        block.text for block in response.content if getattr(block, "type", None) == "text"
    )



# Per-call usage, appended when `usage_sink` is passed. Nothing in this repo logged API usage
# before (every historical hidden-token figure was backed out of a dollar charge), which is why
# a Gemini projection had to be guessed. Logging it makes the next projection measured.
def _gemini_thinking_config(types, model, thinking_level=None, thinking_budget=None):
    """Build a ThinkingConfig appropriate to `model`'s generation, or None.

    Never sets both fields: the API returns 400 when thinkingLevel and thinkingBudget are sent
    together. 2.5-and-earlier take only the numeric budget; 3.x/4.x take only the level.
    """
    lowered = (model or "").lower()
    is_legacy = any(tag in lowered for tag in ("gemini-2.", "gemini-1."))

    if is_legacy:
        if thinking_budget is None:
            return None
        return types.ThinkingConfig(thinking_budget=int(thinking_budget))

    if thinking_budget is not None and thinking_level is not None:
        # MEASURED 2026-11-15: sending both returns
        # 400 INVALID_ARGUMENT "You can only set only one of thinking...".
        raise ValueError(
            f"Pass thinking_level OR thinking_budget for {model}, not both — the API rejects "
            f"both at once with 400 INVALID_ARGUMENT."
        )
    if thinking_budget is not None:
        # A numeric budget IS accepted on Gemini 3.x/4.x (no error) and measurably REDUCES
        # reasoning — but it is NOT a cap. MEASURED on gemini-3.1-pro-preview, functions#0:
        #   no thinking_config -> 9,736 thought tokens
        #   thinking_budget=256  -> 2,440   (9.5x OVER the stated budget)
        #   thinking_budget=1024 -> 3,054   (3.0x OVER)
        # So treat it as a dial, never as a spend bound. The only HARD ceiling is
        # max_output_tokens, which counts thought tokens — demonstrated by gemini-4-carbon at
        # thinking_level="high" landing on exactly 19,997 thoughts + 3 answer = the 20,000
        # ceiling, finish_reason=MAX_TOKENS.
        return types.ThinkingConfig(thinking_budget=int(thinking_budget))
    if thinking_level is None:
        return None
    return types.ThinkingConfig(thinking_level=str(thinking_level).lower())


def ask_gemini_chat(messages, model="gemini-4-carbon", max_tokens=None,
                    thinking_level="low", thinking_budget=None, usage_sink=None):
    """
    Query Gemini natively through google-genai.

    Same `messages` contract as ask_gpt_chat / ask_claude_chat: each dict has
    "role" and "content" = list of str / PIL.Image / image paths, so the dispatcher does not need
    to know which backend it is talking to.

    Parameters
    ----------
    messages : list[dict]
    model : str
        A bare Developer-API id, e.g. "gemini-4-carbon", "gemini-3.1-pro-preview",
        "gemini-3.5-flash-lite". NOT prefixed with "models/".
    max_tokens : int | None
        Hard ceiling on the response, THOUGHT TOKENS INCLUDED (Google counts them against
        max_output_tokens). Defaults to GEMINI_MAX_OUTPUT_TOKENS, which leaves ~8k for thinking
        on top of the 4k the measured answers need. Setting this tight is how the truncation failure
        reproduces — lower `thinking_level` instead.
    thinking_level : str | None
        "minimal" | "low" | "medium" | "high" | "xhigh" for Gemini 3.x/4.x. The supported subset
        is per-model and there is no "off" on Pro/Gemini-4 (floor is "low").
    thinking_budget : int | None
        Numeric budget for Gemini 2.5 and earlier only (0 = off, -1 = automatic).
    usage_sink : list | None
        If given, one dict per call is appended with the token counts Google reports, so a run
        can price itself exactly instead of estimating.
    """
    # Lazy import, like ask_claude_chat does for anthropic: the benchmark container
    # docker://potpov/sketch-vllm:v4 is not known to ship google-genai, and a module-level
    # import would break every vLLM run too.
    from google import genai
    from google.genai import types

    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "No Gemini key: set GEMINI_API_KEY (or GOOGLE_API_KEY) in the environment or .env."
        )
    client = genai.Client(api_key=api_key)

    system_text = None
    contents = []
    for msg in messages:
        role = msg["role"]
        content_items = msg["content"]

        # Gemini takes the system turn OUT of band, like Anthropic and unlike the gateway.
        if role == "system":
            system_text = " ".join(i for i in content_items if isinstance(i, str))
            continue

        parts = []
        for item in content_items:
            if _is_image(item):
                image_input = item
                if isinstance(item, Image.Image) and getattr(item, "filename", None):
                    image_input = item.filename
                # Same JPEG bytes every other route sends (PIL default quality, RGB), so a
                # Gemini row is comparable to the OpenAI/Anthropic rows on identical pixels.
                parts.append(types.Part.from_bytes(
                    data=base64.b64decode(_to_base64_jpeg(image_input)),
                    mime_type="image/jpeg",
                ))
            else:
                parts.append(types.Part.from_text(text=str(item)))
        # Gemini's role vocabulary is "user" / "model"; "assistant" is not accepted.
        contents.append(types.Content(
            role="model" if role == "assistant" else "user", parts=parts))

    cfg_kwargs = {"max_output_tokens": max_tokens or GEMINI_MAX_OUTPUT_TOKENS}
    if system_text:
        cfg_kwargs["system_instruction"] = system_text
    tc = _gemini_thinking_config(types, model, thinking_level, thinking_budget)
    if tc is not None:
        cfg_kwargs["thinking_config"] = tc

    response = client.models.generate_content(
        model=model, contents=contents, config=types.GenerateContentConfig(**cfg_kwargs),
    )

    um = getattr(response, "usage_metadata", None)
    if usage_sink is not None and um is not None:
        usage_sink.append({
            "model": model,
            "prompt_tokens": getattr(um, "prompt_token_count", None),
            "thoughts_tokens": getattr(um, "thoughts_token_count", None),
            "output_tokens": getattr(um, "candidates_token_count", None),
            "total_tokens": getattr(um, "total_token_count", None),
        })

    # Same guard as the gateway route: a response that spent the whole ceiling on thinking is a
    # harness misconfiguration, not a model result, and must not be logged as a silent zero.
    finish = None
    cands = getattr(response, "candidates", None)
    if cands:
        finish = str(getattr(cands[0], "finish_reason", "") or "")
    if finish and "MAX_TOKENS" in finish.upper():
        thoughts = getattr(um, "thoughts_token_count", None) if um else None
        print(f"[gemini] !!! {model} hit the "
              f"{max_tokens or GEMINI_MAX_OUTPUT_TOKENS}-token ceiling (finish_reason={finish}; "
              f"thoughts={thoughts}) — the answer is TRUNCATED, not a model result. "
              f"Lower thinking_level or raise max_tokens.")

    return (getattr(response, "text", None) or "").strip()


def _adapt_messages_for_model(messages, model):
    model_lower = model.lower()
    
    # Models without a system role: merge system into first user message
    no_system_models = ["gemma", "molmo"]
    
    if any(m in model_lower for m in no_system_models):
        system_text = ""
        filtered = []
        for msg in messages:
            if msg["role"] == "system":
                # Extract system content as text
                content_items = msg.get("content", [])
                system_text = "\n".join(str(c) for c in content_items)
            else:
                filtered.append(msg)
        
        # Prepend system text to the first user message
        if system_text and filtered and filtered[0]["role"] == "user":
            first_content = filtered[0]["content"]
            if isinstance(first_content, list):
                filtered[0]["content"] = [system_text + "\n" + str(first_content[0])] + first_content[1:]
            else:
                filtered[0]["content"] = system_text + "\n" + first_content
        
        return filtered
    
    return messages


def ask_vllm_chat(messages, model="qwen3-vl-2b", max_tokens=None, host="http://127.0.0.1:8000"):
    """
    Send a chat-style request to a local vLLM (OpenAI-compatible) server.

    This helper flattens the project chat message format into a simple
    list of {role, content} messages where content is a string. Images are
    embedded as data URLs (base64 jpeg).
    """
    import urllib.request
    import urllib.error
    import json

    base = (host or "http://127.0.0.1:8000").rstrip("/")
    url = f"{base}/v1/chat/completions"

    # Apply any per-model message-format adaptations (e.g., Gemma has no system role).
    messages = _adapt_messages_for_model(messages, model)

    api_messages = []
    for msg in messages:
        role = msg.get("role")
        content_items = msg.get("content", [])
        parts = []
        for item in content_items:
            if _is_image(item):
                parts.append(f"data:image/jpeg;base64,{_to_base64_jpeg(item)}")
            else:
                parts.append(str(item))
        api_messages.append({"role": role, "content": "\n".join(parts)})

    payload = {"model": model, "messages": api_messages}
    if max_tokens is not None:
        payload["max_tokens"] = int(max_tokens)

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")

    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            resp_json = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"vLLM HTTP error {exc.code}: {exc.reason} | body: {body}")

    # Try common response shapes: OpenAI-style chat completions or vLLM's choices
    if isinstance(resp_json, dict):
        # OpenAI-like Chat Completion
        try:
            return resp_json["choices"][0]["message"]["content"]
        except Exception:
            pass
        # fallback to output_text
        if "output_text" in resp_json:
            return resp_json["output_text"]

    # Last resort: return raw stringified JSON for debugging
    return json.dumps(resp_json)