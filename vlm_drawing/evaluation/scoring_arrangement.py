#!/usr/bin/env python3

import argparse
import math
import re
import sys
from typing import Iterable


def parse_path_to_points(d: str) -> list[tuple[float, float]]:
    tokens = re.findall(r"[ML]|-?\d*\.?\d+", d)
    points: list[tuple[float, float]] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token in {"M", "L"}:
            points.append((float(tokens[i + 1]), float(tokens[i + 2])))
            i += 3
        else:
            i += 1
    return points


def points_to_segments(points: list[tuple[float, float]]) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    return [(points[i], points[i + 1]) for i in range(len(points) - 1)]


def _token_commands(command: str | Iterable[str]) -> list[list[str]]:
    if isinstance(command, str):
        return []

    items = list(command)
    if not items:
        return []

    if all(isinstance(item, (list, tuple)) for item in items):
        return [[str(token) for token in item] for item in items]

    return [[str(token) for token in items]]


def _parse_tokenized_path(tokens: list[str]) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    i = 0
    while i < len(tokens):
        token = str(tokens[i]).upper()

        if token in {"M", "L"} and i + 2 < len(tokens):
            points.append((float(tokens[i + 1]), float(tokens[i + 2])))
            i += 3
            continue

        if token == "C" and i + 6 < len(tokens):
            for j in (0, 2, 4):
                points.append((float(tokens[i + 1 + j]), float(tokens[i + 2 + j])))
            i += 7
            continue

        i += 1

    return points


def _command_text(command: str | Iterable[str]) -> str:
    if isinstance(command, str):
        return command
    return "\n".join(str(item) for item in command)


def command_to_points(command: str | Iterable[str]) -> list[tuple[float, float]]:
    if isinstance(command, str):
        path_ds = re.findall(r"<path\b[^>]*\bd\s*=\s*\"([^\"]+)\"[^>]*/?>", command)
        points: list[tuple[float, float]] = []
        for d in path_ds:
            points.extend(parse_path_to_points(d))
        return points

    token_paths = _token_commands(command)
    points: list[tuple[float, float]] = []
    for token_path in token_paths:
        points.extend(_parse_tokenized_path(token_path))
    return points


def command_to_segments(command: str | Iterable[str]) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    if isinstance(command, str):
        path_ds = re.findall(r"<path\b[^>]*\bd\s*=\s*\"([^\"]+)\"[^>]*/?>", command)
        all_segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
        for d in path_ds:
            pts = parse_path_to_points(d)
            all_segments.extend(points_to_segments(pts))
        return all_segments

    token_paths = _token_commands(command)
    all_segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for token_path in token_paths:
        pts = _parse_tokenized_path(token_path)
        all_segments.extend(points_to_segments(pts))
    return all_segments


def stitch_segments(
    segments: list[tuple[tuple[float, float], tuple[float, float]]],
) -> list[tuple[float, float]]:
    if not segments:
        return []

    remaining = list(segments)
    first = remaining.pop(0)
    points = [first[0], first[1]]
    current = first[1]

    while remaining:
        match_idx = None
        next_point: tuple[float, float] | None = None

        for idx, (a, b) in enumerate(remaining):
            if a == current:
                match_idx = idx
                next_point = b
                break
            if b == current:
                match_idx = idx
                next_point = a
                break

        if match_idx is None or next_point is None:
            raise ValueError(
                f"Cannot continue chain at {current}; {len(remaining)} segments left unconnected"
            )

        points.append(next_point)
        current = next_point
        remaining.pop(match_idx)

    return points


def get_ordered_vertices(command: str | Iterable[str]) -> list[tuple[float, float]] | None:
    segments = command_to_segments(command)
    if not segments:
        return None

    try:
        points = stitch_segments(segments)
    except ValueError:
        return None

    if points[0] != points[-1]:
        return None

    return points[:-1]


def is_regular_polygon(
    vertices: list[tuple[float, float]], n_sides: int, rel_tol: float = 0.06
) -> tuple[bool, str]:
    if len(vertices) != n_sides:
        return False, f"has {len(vertices)} vertices, expected {n_sides}"

    cx = sum(v[0] for v in vertices) / n_sides
    cy = sum(v[1] for v in vertices) / n_sides

    radii = [math.hypot(v[0] - cx, v[1] - cy) for v in vertices]
    sides = [
        math.hypot(
            vertices[(i + 1) % n_sides][0] - vertices[i][0],
            vertices[(i + 1) % n_sides][1] - vertices[i][1],
        )
        for i in range(n_sides)
    ]

    def all_close(values: list[float]) -> bool:
        avg = sum(values) / len(values)
        if avg == 0:
            return True
        return (max(values) - min(values)) / avg < rel_tol

    if not all_close(sides):
        return False, f"side lengths vary too much: {[round(side, 2) for side in sides]}"
    if not all_close(radii):
        return False, "vertices not equidistant from center"

    return True, f"regular {n_sides}-gon"


def is_circle(
    vertices: list[tuple[float, float]], min_vertices: int = 12, rel_tol: float = 0.05
) -> tuple[bool, str]:
    n = len(vertices)
    if n < min_vertices:
        return False, f"only {n} vertices (need at least {min_vertices} for a circle)"

    cx = sum(v[0] for v in vertices) / n
    cy = sum(v[1] for v in vertices) / n
    radii = [math.hypot(v[0] - cx, v[1] - cy) for v in vertices]

    avg = sum(radii) / n
    spread = (max(radii) - min(radii)) / avg
    if spread > rel_tol:
        return False, f"vertices not equidistant from center (spread {spread:.3f})"

    return True, f"circle (approx. {n}-gon)"


def check_shape(command: str | Iterable[str]) -> tuple[str, str]:
    vertices = get_ordered_vertices(command)
    if vertices is None:
        return "unknown", "shape not closed or segments do not connect"

    n = len(vertices)
    if n == 3:
        a, b, c = vertices
        cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(cross) < 1e-9:
            return "unknown", "3 collinear points"
        return "triangle", "3 non-collinear vertices"

    for name, n_sides in [("square", 4), ("pentagon", 5), ("hexagon", 6), ("octagon", 8)]:
        if n == n_sides:
            ok, reason = is_regular_polygon(vertices, n_sides)
            return (name if ok else "unknown"), reason

    if n >= 12:
        ok, reason = is_circle(vertices)
        return ("circle" if ok else "unknown"), reason

    return "unknown", f"{n} vertices does not match known shapes"


def check_location(
    command: str | Iterable[str],
    anchor_bbox: tuple[float, float, float, float],
) -> tuple[str, str]:
    points = command_to_points(command)
    if not points:
        return "wrong", "no points found in command"

    x1, y1, x2, y2 = anchor_bbox
    left = min(x1, x2)
    right = max(x1, x2)
    top = min(y1, y2)
    bottom = max(y1, y2)

    for x, y in points:
        if left <= x <= right and top <= y <= bottom:
            return "wrong", "at least one point falls inside/touches the anchor bbox"

    all_left = all(x < left for x, _ in points)
    all_right = all(x > right for x, _ in points)
    all_above = all(y < top for _, y in points)
    all_below = all(y > bottom for _, y in points)

    if all_left:
        return "left", "all points are in the left zone of anchor bbox"
    if all_right:
        return "right", "all points are in the right zone of anchor bbox"
    if all_above:
        return "above", "all points are in the top zone of anchor bbox"
    if all_below:
        return "below", "all points are in the bottom zone of anchor bbox"

    return "wrong", "points span multiple anchor-centered zones"


def check_bbox_touch(command: str | Iterable[str], bbox: tuple[float, float, float, float]) -> tuple[str, str]:
    x1, y1, x2, y2 = bbox
    left = min(x1, x2)
    right = max(x1, x2)
    top = min(y1, y2)
    bottom = max(y1, y2)

    points = command_to_points(command)
    if not points:
        return "wrong", "no predicted points found in command"

    touching_points = [(x, y) for x, y in points if left <= x <= right and top <= y <= bottom]
    if touching_points:
        return "inside_or_touching", (
            f"{len(touching_points)} predicted point(s) lie inside or on the expected bbox"
        )
    return "outside", "no predicted points lie inside or on the expected bbox"


def parse_class_name(class_name: str) -> tuple[str, str, tuple[float, float, float, float] | None]:
    match = re.match(
        r"^(?P<shape>[a-z_]+)-(?P<position>left|right|above|below)-(?P<x1>-?\d+(?:\.\d+)?),"
        r"(?P<y1>-?\d+(?:\.\d+)?),(?P<x2>-?\d+(?:\.\d+)?),(?P<y2>-?\d+(?:\.\d+)?)$",
        class_name.strip(),
        flags=re.IGNORECASE,
    )
    if not match:
        return "", "", None

    bbox = (
        float(match.group("x1")),
        float(match.group("y1")),
        float(match.group("x2")),
        float(match.group("y2")),
    )
    return match.group("shape").lower(), match.group("position").lower(), bbox


def classify_shape_and_position(
    shape: str,
    position: str,
    bbox: tuple[float, float, float, float] | None,
    pred_cmds: str | Iterable[str],
) -> tuple[bool, str]:
    if bbox is None:
        return False, "missing anchor bbox"

    if isinstance(pred_cmds, str) and not pred_cmds.strip():
        return False, "prediction is empty"

    predicted_shape, shape_reason = check_shape(pred_cmds)
    predicted_position, position_reason = check_location(pred_cmds, bbox)
    bbox_status, bbox_reason = check_bbox_touch(pred_cmds, bbox)

    failures: list[str] = []
    if predicted_shape != shape:
        failures.append(f"shape mismatch: expected {shape}, got {predicted_shape} ({shape_reason})")
    if predicted_position != position:
        failures.append(
            f"position mismatch: expected {position}, got {predicted_position} ({position_reason})"
        )
    if bbox_status != "outside":
        failures.append(f"bbox overlap: {bbox_reason}")

    if failures:
        return False, "; ".join(failures)

    return True, "prediction matches shape, position, and bbox constraints"


def _iter_commands(args: argparse.Namespace) -> Iterable[str]:
    commands: list[str] = []
    if args.input_file:
        with open(args.input_file, "r", encoding="utf-8") as handle:
            commands.append(handle.read())

    if args.command:
        commands.extend(args.command)

    if not commands and not sys.stdin.isatty():
        commands.append(sys.stdin.read())

    return commands


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify a predicted polygon against a GT shape arrangement.")
    parser.add_argument("--class-name", help="GT class_name in the form shape-position-x1,y1,x2,y2.")
    parser.add_argument("--shape", help="GT shape label.")
    parser.add_argument("--position", help="GT position label.")
    parser.add_argument("--bbox", help="GT bbox as x1,y1,x2,y2.")
    parser.add_argument("-f", "--input-file", help="Path to a text file containing one or more commands.")
    parser.add_argument("-c", "--command", action="append", help="Provide a command string directly.")
    args = parser.parse_args()

    if args.class_name:
        shape, position, bbox = parse_class_name(args.class_name)
    else:
        if not (args.shape and args.position and args.bbox):
            raise SystemExit("Provide --class-name or all of --shape, --position, and --bbox.")
        shape = args.shape.lower()
        position = args.position.lower()
        bbox = tuple(float(part) for part in args.bbox.split(","))  # type: ignore[assignment]
        if len(bbox) != 4:
            raise SystemExit("--bbox must contain four comma-separated numbers.")

    commands = list(_iter_commands(args))
    if not commands:
        raise SystemExit("No commands found. Provide --input-file, --command, or stdin input.")

    print(f"Found {len(commands)} command(s)")
    for index, command in enumerate(commands, start=1):
        is_correct, reason = classify_shape_and_position(shape, position, bbox, command)
        print(f"{index}. correct={is_correct} | reason={reason}")


if __name__ == "__main__":
    main()