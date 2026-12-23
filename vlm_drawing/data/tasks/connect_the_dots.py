"""
Connect-the-Dots puzzle benchmark.

Drop this file in your tasks/ directory and import ConnectTheDots like the
other benchmark classes.  Add to main.py:

    from tasks.connect_the_dots import ConnectTheDots
    ...
    if config["connect_the_dots"]:
        benchmark = ConnectTheDots(image_height, image_width, origin)
        generate_benchmark_dataset(benchmark, OUTPUT_DIR, model_class=model_class,
                                   splits=["train", "test", "validation"],
                                   num_samples=[1000, 50, 250], seed=SEED)

Raw sample schema
-----------------
{
    "dots":  list[tuple[float, float]]  — dot positions; dots[k] ↔ label k+1
    "conn":  list[int]                  — 0-indexed connection sequence
    "style": str                        — circle | square | triangle | plain
    "paths": list[list[tuple[float,float]]]  — jittered arch polylines
    "n":     int                        — number of dots actually placed
}
"""

import io
import math
import os
import random

from PIL import Image

try:
    import cairosvg as _cairosvg
    HAS_CAIRO = True
except ImportError:
    HAS_CAIRO = False

from vlm_drawing.data.dataset_utils import SketchBenchmark, split_seed
from vlm_drawing.data.prompts import CONNECT_DOTS_USER_TASK
from vlm_drawing.utils import render

# ── palette ───────────────────────────────────────────────────────────────────

HEX_BG   = "#ffffff"
HEX_FILL = "#ffffff"
HEX_INK  = "#1e1e2e"


# ═══════════════════════════════════════════════════════════════════════════════
#  GEOMETRY
# ═══════════════════════════════════════════════════════════════════════════════

def _ctrl_pt(A, B, h, peak):
    dx, dy = B[0] - A[0], B[1] - A[1]
    L = math.hypot(dx, dy)
    if L < 1e-9:
        return A
    nx, ny = -dy / L, dx / L
    return (A[0] + peak * dx + h * L * nx,
            A[1] + peak * dy + h * L * ny)


def _qb(A, P1, B, t):
    m = 1.0 - t
    return (m * m * A[0] + 2 * m * t * P1[0] + t * t * B[0],
            m * m * A[1] + 2 * m * t * P1[1] + t * t * B[1])


def _min_dist(A, P1, B, Q, steps=120):
    best = float('inf')
    for i in range(steps + 1):
        p = _qb(A, P1, B, i / steps)
        d = (p[0] - Q[0]) ** 2 + (p[1] - Q[1]) ** 2
        if d < best:
            best = d
    return math.sqrt(best)


def _clear(A, B, P1, others, cr):
    return all(_min_dist(A, P1, B, q) >= cr for q in others)


def _prefer_side(A, B, others):
    if not others:
        return 1 if random.random() > 0.5 else -1
    cx = sum(p[0] for p in others) / len(others)
    cy = sum(p[1] for p in others) / len(others)
    cross = (B[0] - A[0]) * (cy - A[1]) - (B[1] - A[1]) * (cx - A[0])
    return -1 if cross > 0 else 1


def _find_safe_arch(A, B, others, cr=30):
    if not others:
        h = (1 if random.random() > 0.5 else -1) * (0.10 + random.random() * 0.12)
        return dict(h=h, peak=0.5, ok=True)
    pref  = _prefer_side(A, B, others)
    sides = [pref, -pref]
    # Pass 1: sweep magnitude at centre
    for side in sides:
        mag = 0.08
        while mag <= 0.72:
            P1 = _ctrl_pt(A, B, side * mag, 0.5)
            if _clear(A, B, P1, others, cr):
                return dict(h=side * mag, peak=0.5, ok=True)
            mag += 0.02
    # Pass 2: sweep magnitude + off-centre peaks
    for side in sides:
        for peak in [0.35, 0.65, 0.25, 0.75, 0.40, 0.60]:
            mag = 0.10
            while mag <= 0.72:
                P1 = _ctrl_pt(A, B, side * mag, peak)
                if _clear(A, B, P1, others, cr):
                    return dict(h=side * mag, peak=peak, ok=True)
                mag += 0.03
    # Fallback: maximise clearance
    bh, bs = sides[0] * 0.4, -float('inf')
    for side in sides:
        mag = 0.10
        while mag <= 0.65:
            P1 = _ctrl_pt(A, B, side * mag, 0.5)
            sc = sum(_min_dist(A, P1, B, q) for q in others)
            if sc > bs:
                bs, bh = sc, side * mag
            mag += 0.05
    return dict(h=bh, peak=0.5, ok=False)


def _sample_arc_length(A, P1, B, spacing=20):
    DENSE = 300
    raw   = [_qb(A, P1, B, i / DENSE) for i in range(DENSE + 1)]
    arc   = [0.0]
    for i in range(1, DENSE + 1):
        dx, dy = raw[i][0] - raw[i - 1][0], raw[i][1] - raw[i - 1][1]
        arc.append(arc[-1] + math.hypot(dx, dy))
    total    = arc[-1]
    num_segs = max(2, round(total / spacing))
    pts, ptr = [], 0
    for j in range(num_segs + 1):
        if j == 0:
            pts.append(raw[0]);      continue
        if j == num_segs:
            pts.append(raw[DENSE]);  continue
        target = total * j / num_segs
        while ptr < DENSE and arc[ptr] < target:
            ptr += 1
        d_arc = arc[ptr] - arc[ptr - 1]
        frac  = (target - arc[ptr - 1]) / d_arc if d_arc > 0 else 0.0
        pts.append((raw[ptr - 1][0] + frac * (raw[ptr][0] - raw[ptr - 1][0]),
                    raw[ptr - 1][1] + frac * (raw[ptr][1] - raw[ptr - 1][1])))
    return pts


def _apply_jitter(pts, jitter=3.0):
    if len(pts) < 3 or jitter <= 0:
        return pts
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        prev, curr, nxt = pts[i - 1], pts[i], pts[i + 1]
        tx, ty = nxt[0] - prev[0], nxt[1] - prev[1]
        tl     = math.hypot(tx, ty) or 1.0
        nx, ny = -ty / tl, tx / tl
        j      = (random.random() - 0.5) * jitter * 2
        out.append((curr[0] + j * nx, curr[1] + j * ny))
    out.append(pts[-1])
    return out


def _place_points(N, W, H):
    margin = max(50, W // 8)
    ew, eh = W - 2 * margin, H - 2 * margin
    min_d  = max(55, min(150, math.sqrt(ew * eh / N) * 0.62))
    pts, tries = [], 0
    while len(pts) < N and tries < 100_000:
        x = margin + random.random() * ew
        y = margin + random.random() * eh
        if all((p[0] - x) ** 2 + (p[1] - y) ** 2 >= min_d ** 2 for p in pts):
            pts.append((x, y))
        tries += 1
    return pts


def _build_tour(pts, chaos=0.25):
    n   = len(pts)
    vis = [False] * n
    tour = [0]; vis[0] = True
    for _ in range(1, n):
        last  = tour[-1]
        cands = [j for j in range(n) if not vis[j]]
        chosen = (random.choice(cands) if random.random() < chaos
                  else min(cands, key=lambda j:
                      (pts[j][0] - pts[last][0]) ** 2 +
                      (pts[j][1] - pts[last][1]) ** 2))
        tour.append(chosen); vis[chosen] = True
    return tour


# ═══════════════════════════════════════════════════════════════════════════════
#  SVG RENDERING
# ═══════════════════════════════════════════════════════════════════════════════

def _dot_svg(x, y, num, style, n_total):
    r   = 20
    fsz = 13 if n_total > 9 else 15
    lw  = 2

    if style == 'circle':
        shadow = (f'<circle cx="{x+1:.1f}" cy="{y+2:.1f}" r="{r}" '
                  f'fill="black" opacity="0.09"/>')
        shape  = (f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" '
                  f'fill="{HEX_FILL}" stroke="{HEX_INK}" stroke-width="{lw}"/>')
        label  = (f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="middle" '
                  f'dominant-baseline="central" '
                  f'font-family="system-ui,Helvetica,Arial,sans-serif" '
                  f'font-size="{fsz}" font-weight="bold" fill="{HEX_INK}">{num}</text>')

    elif style == 'square':
        shadow = (f'<rect x="{x-r+1:.1f}" y="{y-r+2:.1f}" '
                  f'width="{2*r}" height="{2*r}" fill="black" opacity="0.09"/>')
        shape  = (f'<rect x="{x-r:.1f}" y="{y-r:.1f}" '
                  f'width="{2*r}" height="{2*r}" '
                  f'fill="{HEX_FILL}" stroke="{HEX_INK}" stroke-width="{lw}"/>')
        label  = (f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="middle" '
                  f'dominant-baseline="central" '
                  f'font-family="system-ui,Helvetica,Arial,sans-serif" '
                  f'font-size="{fsz}" font-weight="bold" fill="{HEX_INK}">{num}</text>')

    elif style == 'triangle':
        a0  = -math.pi / 2
        vs  = [(x + r * math.cos(a0 + k * 2 * math.pi / 3),
                y + r * math.sin(a0 + k * 2 * math.pi / 3)) for k in range(3)]
        pts_s = ' '.join(f"{vx:.1f},{vy:.1f}"     for vx, vy in vs)
        spt_s = ' '.join(f"{vx+1:.1f},{vy+2:.1f}" for vx, vy in vs)
        cy    = y + r * 0.15
        shadow = f'<polygon points="{spt_s}" fill="black" opacity="0.09"/>'
        shape  = (f'<polygon points="{pts_s}" '
                  f'fill="{HEX_FILL}" stroke="{HEX_INK}" stroke-width="{lw}"/>')
        label  = (f'<text x="{x:.1f}" y="{cy:.1f}" text-anchor="middle" '
                  f'dominant-baseline="central" '
                  f'font-family="system-ui,Helvetica,Arial,sans-serif" '
                  f'font-size="{fsz}" font-weight="bold" fill="{HEX_INK}">{num}</text>')

    else:  # plain — small dot + label to the right
        dr     = 3
        shadow = ''
        shape  = f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{dr}" fill="{HEX_INK}"/>'
        label  = (f'<text x="{x+dr+3:.1f}" y="{y:.1f}" dominant-baseline="central" '
                  f'font-family="system-ui,Helvetica,Arial,sans-serif" '
                  f'font-size="{fsz}" font-weight="bold" fill="{HEX_INK}">{num}</text>')

    return shadow + '\n  ' + shape + '\n  ' + label


def _build_svg(
    dots,
    style,
    arch_paths,
    W,
    H,
    stroke_weight=1.8,
    show_arches=False,
    arch_color=HEX_INK,
    arches_on_top=False,
):
    n   = len(dots)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}">',
        f'  <rect width="{W}" height="{H}" fill="{HEX_BG}"/>',
    ]
    def append_arches():
        if show_arches and arch_paths:
            out.append(f'  <g stroke="{arch_color}" stroke-width="{stroke_weight}" fill="none" '
                       f'stroke-linecap="round" stroke-linejoin="round">')
            for pts in arch_paths:
                if not pts:
                    continue
                d = f"M {pts[0][0]:.1f} {pts[0][1]:.1f}"
                for p in pts[1:]:
                    d += f" L {p[0]:.1f} {p[1]:.1f}"
                out.append(f'    <path d="{d}"/>')
            out.append('  </g>')

    if not arches_on_top:
        append_arches()

    out.append('  <g>')
    for k, pt in enumerate(dots):
        out.append('  ' + _dot_svg(pt[0], pt[1], k + 1, style, n))
    out.append('  </g>')

    if arches_on_top:
        append_arches()

    out.append('</svg>')
    return '\n'.join(out)


def _svg_to_pil(svg_str, W, H):
    png_bytes = _cairosvg.svg2png(
        bytestring=svg_str.encode(), output_width=W, output_height=H
    )
    return Image.open(io.BytesIO(png_bytes)).convert('RGB')


def _pil_fallback(
    dots,
    style,
    arch_paths,
    W,
    H,
    stroke_weight=1.8,
    show_arches=False,
    arch_color=(30, 30, 46),
    arches_on_top=False,
):
    """Minimal PIL renderer used when cairosvg is not installed."""
    from PIL import ImageDraw, ImageFont
    S     = 4
    C_BG  = (255, 255, 255)
    C_INK = (30,  30,  46)
    C_FILL= (255, 255, 255)
    img   = Image.new('RGB', (W * S, H * S), C_BG)
    drw   = ImageDraw.Draw(img)
    r     = 20 * S
    def draw_arches():
        if show_arches and arch_paths:
            sw = max(2, int(stroke_weight * S))
            if isinstance(arch_color, str) and arch_color.startswith("rgb("):
                color_vals = arch_color.removeprefix("rgb(").removesuffix(")").split(",")
                stroke = tuple(int(v.strip()) for v in color_vals)
            else:
                stroke = arch_color
            for pts in arch_paths:
                if len(pts) < 2:
                    continue
                ip = [(int(p[0] * S), int(p[1] * S)) for p in pts]
                drw.line(ip, fill=stroke, width=sw)

    if not arches_on_top:
        draw_arches()

    font = ImageFont.load_default()
    for k, pt in enumerate(dots):
        px, py = int(pt[0] * S), int(pt[1] * S)
        if style == 'square':
            drw.rectangle((px - r, py - r, px + r, py + r),
                          fill=C_FILL, outline=C_INK, width=2)
        elif style == 'triangle':
            a0 = -math.pi / 2
            vs = [(int(px + r * math.cos(a0 + k2 * 2 * math.pi / 3)),
                   int(py + r * math.sin(a0 + k2 * 2 * math.pi / 3)))
                  for k2 in range(3)]
            try:
                drw.polygon(vs, fill=C_FILL, outline=C_INK, width=2)
            except TypeError:
                drw.polygon(vs, fill=C_FILL, outline=C_INK)
        elif style == 'plain':
            dr = 3 * S
            drw.ellipse((px - dr, py - dr, px + dr, py + dr), fill=C_INK)
        else:
            drw.ellipse((px - r, py - r, px + r, py + r),
                        fill=C_FILL, outline=C_INK, width=2)
        try:
            drw.text((px, py), str(k + 1), fill=C_INK, font=font, anchor='mm')
        except TypeError:
            drw.text((px - 4, py - 6), str(k + 1), fill=C_INK, font=font)

    if arches_on_top:
        draw_arches()

    return img.resize((W, H), Image.LANCZOS)


def _render_image(
    dots,
    style,
    paths,
    W,
    H,
    stroke_weight=1.8,
    show_arches=False,
    arch_color=HEX_INK,
    arches_on_top=False,
):
    svg = _build_svg(
        dots,
        style,
        paths,
        W,
        H,
        stroke_weight,
        show_arches,
        arch_color,
        arches_on_top,
    )
    if HAS_CAIRO:
        return _svg_to_pil(svg, W, H)
    return _pil_fallback(
        dots,
        style,
        paths,
        W,
        H,
        stroke_weight,
        show_arches,
        arch_color,
        arches_on_top,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  BENCHMARK CLASS
# ═══════════════════════════════════════════════════════════════════════════════

class ConnectTheDots(SketchBenchmark):
    """
    Connect-the-Dots puzzle benchmark.

    The VLM is shown an image of N numbered dots and must output SVG polylines
    that connect them in the specified order.

    Variability per sample
    ----------------------
    - n_dots: uniformly sampled from N_RANGE
    - dot style: uniformly sampled from STYLES
    - connection order: sequential (1→2→…→N) 90% of the time;
      random permutation the remaining 10%
    """

    N_RANGE          = (5, 12)
    STYLES           = ['circle', 'square', 'triangle', 'plain']
    CR               = 30      # collision-avoidance radius (px)
    CHAOS            = 0.25    # nearest-neighbour tour randomness
    PEAK_NOISE       = 0.05    # arch peak position noise
    LINE_JITTER      = 3.0     # per-point perpendicular jitter (px)
    SAMPLE_DIST      = 20      # arc-length spacing (px)
    STROKE_WEIGHT    = 1.8     # preview stroke width (px)
    CUSTOM_ORDER_PROB= 0.50    # probability of non-sequential connection order

    def __init__(self, height: int, width: int, origin: str = "top-left"):
        super().__init__(height=height, width=width, origin=origin)
        self.scoring_fn = "gt_compare_with_bg"

    # ── sample construction ────────────────────────────────────────────────────

    def _make_sample(self, seed: int) -> dict:
        """Build one raw sample deterministically from `seed`."""
        random.seed(seed)
        W, H = self.width, self.height

        n     = random.randint(*self.N_RANGE)
        style = random.choice(self.STYLES)

        raw_pts  = _place_points(n, W, H)
        n        = len(raw_pts)             # may be < requested if canvas is small
        tour_idx = _build_tour(raw_pts, self.CHAOS)
        dots     = [raw_pts[i] for i in tour_idx]   # dots[k] ↔ label k+1

        # Connection order
        if random.random() < self.CUSTOM_ORDER_PROB:
            conn = list(range(n))
            random.shuffle(conn)
        else:
            conn = list(range(n))

        # Arches + jittered polylines
        paths = []
        for i in range(len(conn) - 1):
            ai, bi  = conn[i], conn[i + 1]
            others  = [dots[j] for j in range(n) if j != ai and j != bi]
            arch    = _find_safe_arch(dots[ai], dots[bi], others, self.CR)
            A, B    = dots[ai], dots[bi]
            peak_n  = max(0.1, min(0.9, arch['peak'] +
                                   random.uniform(-1, 1) * self.PEAK_NOISE))
            P1      = _ctrl_pt(A, B, arch['h'], peak_n)
            P1      = (P1[0] + random.uniform(-1, 1) * self.LINE_JITTER * 0.25,
                       P1[1] + random.uniform(-1, 1) * self.LINE_JITTER * 0.25)
            raw     = _sample_arc_length(A, P1, B, self.SAMPLE_DIST)
            paths.append(_apply_jitter(raw, self.LINE_JITTER))

        return {"dots": dots, "conn": conn, "style": style, "paths": paths, "n": n}

    def _order_str(self, sample: dict) -> str:
        return ", ".join(str(c + 1) for c in sample["conn"])

    def _shape_label(self, sample: dict) -> str:
        if sample["style"] == "plain":
            return "dots"
        return f"{sample['style']}s"

    # ── SketchBenchmark interface ──────────────────────────────────────────────

    def getSaveName(self) -> str:
        return "connect_the_dots"

    def create_single_random_sample(self, seed: int) -> dict:
        return self._make_sample(seed)

    def create_dataset_split(
        self,
        seed: int,
        splits: list = ["test", "validation"],
        num_samples: list = [10, 10],
    ) -> dict:
        """
        Each split uses its own base seed via split_seed(seed, split_name) so
        train/val/test draw from disjoint streams even when generated with the
        same base `seed` (e.g. cpt and benchmark both use seed=42).
        """
        dataset = {}
        for split_name, n in zip(splits, num_samples):
            base = split_seed(seed, split_name)
            dataset[split_name] = [self._make_sample(base + i) for i in range(n)]
        return dataset

    def create_fewshot_payload(
        self, image_dir: str, seed: int = 0
    ) -> tuple:
        sample  = self._make_sample(seed)
        query   = self.create_user_task(sample)
        answer  = self.create_gt(sample)
        img     = self.create_grid_image(sample)
        path    = os.path.join(image_dir, "connect_the_dots_fewshot.png")
        img.save(path)
        return query, answer, path

    def create_user_task(self, single_sample) -> str:
        return self.sample_prompt("CONNECT_DOTS_USER_TASK", CONNECT_DOTS_USER_TASK).format(
            shape_label=self._shape_label(single_sample),
            order_str=self._order_str(single_sample)
        )

    def create_reasoning(self, single_sample) -> str:
        """Derivation for the v3 targets: the dot count read off the image, the
        required order, and the number of segments that implies."""
        tmpl = self.sample_reasoning("CONNECT_DOTS_REASONING")
        if not tmpl:
            return ""
        paths = [p for p in single_sample["paths"] if p]
        first = paths[0][0] if paths else (0, 0)
        last = paths[-1][-1] if paths else (0, 0)
        return tmpl.format(
            n_dots=single_sample["n"],
            shape_label=self._shape_label(single_sample),
            order_str=self._order_str(single_sample),
            n_segments=len(paths),
            first_xy=f"({int(round(first[0]))}, {int(round(first[1]))})",
            last_xy=f"({int(round(last[0]))}, {int(round(last[1]))})",
        )

    def create_gt(self, single_sample) -> str:
        """Integer-coordinate SVG polylines wrapped in <answer> tags."""
        svg_paths = []
        for pts in single_sample["paths"]:
            if not pts:
                continue
            d = f"M {round(pts[0][0])} {round(pts[0][1])}"
            for p in pts[1:]:
                d += f" L {round(p[0])} {round(p[1])}"
            svg_paths.append(f'<path d="{d}"/>')
        return '<answer>\n' + '\n'.join(svg_paths) + '\n</answer>'

    def create_grid_image(self, single_sample) -> Image.Image:
        """Input image: dots only, no arches."""
        return _render_image(
            single_sample["dots"],
            single_sample["style"],
            single_sample["paths"],
            self.width, self.height,
            self.STROKE_WEIGHT,
            show_arches=False,
        )

    def visualize_gt_highlighted_with_input(self, single_sample) -> Image.Image:
        """Preview image: draw GT overlay over input image using shared renderer."""
        input_image = self.create_grid_image(single_sample)
        gt_as_str = self.create_gt(single_sample)
        return render(
            gt_as_str,
            background=input_image,
            width=self.width,
            height=self.height,
            rgb_strokes=["rgb(0, 255, 0)"],
            stroke_width=2,
        )