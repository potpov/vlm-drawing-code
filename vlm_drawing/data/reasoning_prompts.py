"""Reasoning prefixes for the v3 datasets.

A v3 target keeps the SFT-C format (a bare ``<answer>`` block, NO ``<think>``
tags) but prepends a short plain-text derivation:

    The image shows 94 - 45 = . 94 - 45 = 49, so I draw the digit 4, then the
    digit 9. The empty slots are centred at x=424 and x=470, on the baseline at
    y=230, about 43 px tall.
    <answer>
    <path d="..."/>
    </answer>

Why: stroke-only targets never put a symbol's *identity* anywhere in the
sequence, so nothing binds "the answer is 4" to the coordinates that draw a 4.
Stating what must be read off the image, then the selection, then what will be
drawn, is the cheapest place to create that binding.

THREE DETAIL LEVELS
-------------------
Every bank is keyed by level:

  L1  the derivation only          - what is in the image, what follows from it
  L2  + where the output goes      - counts, slots, which strokes, no raw numbers
  L3  + explicit geometry          - coordinates, baselines, sizes

``SketchBenchmark.pick_reasoning_level`` samples uniformly over the three on the
TRAIN split and pins validation/test to L2, so eval targets stay fixed and the
train split teaches the model to be useful at every verbosity. It also gives a
free ablation: if L1 matches L3 on the digit read-out, the coordinates were
never the active ingredient.

Every template must be formattable from the values dict its task builds
(``_reasoning_values`` on each benchmark), so a template may only use
placeholders its task supplies at that level.
"""

LEVELS = ("L1", "L2", "L3")

# ── digit_task_mixed ────────────────────────────────────────────────────────
# values: expr/result (arithmetic), seq/rule/last/next (append_next),
#         seq/rev (mirror), plus digit_list, digit_csv, n_digits,
#         slot_list, y_top, cell.
DIGIT_TASK_REASONING = {
    "arithmetic": {
        "L1": [
            "The image shows {expr} = . {expr} = {result}, so I draw {digit_list}.",
            "Reading the expression in the image: {expr}. That gives {result}, so the answer is {digit_csv}.",
            "The handwritten expression is {expr} = , and {expr} = {result}. I write {digit_list}.",
        ],
        "L2": [
            "The image shows {expr} = . {expr} = {result}, so I draw {digit_list} in the {n_digits} empty slots after the '='.",
            "Reading the expression in the image: {expr}. That gives {result}, so I write {digit_csv} into the free slots that follow the '='.",
            "The handwritten expression is {expr} = , and {expr} = {result}. That is {n_digits} digit(s) — {digit_csv} — drawn in the empty slots at the end of the row.",
        ],
        "L3": [
            "The image shows {expr} = . {expr} = {result}, so I draw {digit_list}. The empty slots are centred at {slot_list}, on the baseline at y={y_top}, about {cell} px tall.",
            "Reading the expression in the image: {expr}. That gives {result}, so the answer is {digit_csv}. It goes in the free slots centred at {slot_list} (baseline y={y_top}, about {cell} px tall).",
            "The handwritten expression is {expr} = , and {expr} = {result}. I write {digit_list} into the empty slots at {slot_list}; each digit is about {cell} px tall with its baseline at y={y_top}.",
        ],
    },
    "append_next": {
        "L1": [
            "The image shows the numbers {seq}. {rule}, so the next term after {last} is {next}.",
            "Reading the sequence: {seq}. {rule}, so it continues with {next}.",
            "The sequence in the image is {seq}. {rule}; continuing from {last} gives {next}.",
        ],
        "L2": [
            "The image shows the numbers {seq}. {rule}, so the next term after {last} is {next} — {digit_csv} — drawn in the empty slots at the end of the row.",
            "Reading the sequence: {seq}. {rule}, so it continues with {next}. I draw {digit_list} in the {n_digits} free slots that follow.",
            "The sequence in the image is {seq}. {rule}; continuing from {last} gives {next}, so {n_digits} digit(s) go in the empty slots after it.",
        ],
        "L3": [
            "The image shows the numbers {seq}. {rule}, so the next term after {last} is {next}. That is {digit_list}, drawn in the empty slots centred at {slot_list}, on the baseline at y={y_top}, about {cell} px tall.",
            "Reading the sequence: {seq}. {rule}, so it continues with {next}. I draw {digit_csv} in the free slots at {slot_list} (baseline y={y_top}, about {cell} px tall).",
            "The sequence in the image is {seq}. {rule}; continuing from {last} gives {next}, i.e. {digit_list}. Slots: {slot_list}, baseline y={y_top}, height about {cell} px.",
        ],
    },
    "mirror": {
        "L1": [
            "The image shows the digits {seq}. Reversed, that sequence is {rev}, so I append {digit_list}.",
            "Reading the digits: {seq}. In reverse order they are {rev}, so I draw {digit_csv}.",
            "The sequence in the image is {seq}. Mirroring it appends {rev}.",
        ],
        "L2": [
            "The image shows the digits {seq}. Reversed, that sequence is {rev}, so I append {digit_list} in the {n_digits} empty slots after it.",
            "Reading the digits: {seq}. In reverse order they are {rev}, so I draw {digit_csv} into the free slots that follow the row.",
            "The sequence in the image is {seq}. Mirroring it appends {rev}, i.e. {n_digits} digits drawn in the empty slots at the end.",
        ],
        "L3": [
            "The image shows the digits {seq}. Reversed, that sequence is {rev}, so I append {digit_list} in the empty slots centred at {slot_list}, on the baseline at y={y_top}, about {cell} px tall.",
            "Reading the digits: {seq}. In reverse order they are {rev}, so I draw {digit_csv} in the free slots at {slot_list} (baseline y={y_top}, about {cell} px tall).",
            "The sequence in the image is {seq}. Mirroring it appends {rev}, i.e. {digit_list}. Slots: {slot_list}, baseline y={y_top}, height about {cell} px.",
        ],
    },
}

# ── place_one_digit ─────────────────────────────────────────────────────────
# The per-variant wording lives in the task ({where_short} / {where_full});
# the templates only vary the level. values: d, where_short, where_full,
# ix0, iy0, ix1, iy1, ht.
PLACE_ONE_DIGIT_REASONING = {
    "L1": [
        "I have to draw a single digit {d} {where_short}.",
        "The target is one digit {d}, {where_short}.",
        "One digit {d} to draw, {where_short}.",
    ],
    "L2": [
        "I have to draw a single digit {d} {where_full}.",
        "The target is one digit {d}, {where_full}.",
        "One digit {d} to draw, {where_full}. Its strokes are the only thing in the answer.",
    ],
    "L3": [
        "I have to draw a single digit {d} {where_full}, so its ink spans x {ix0} to {ix1} and y {iy0} to {iy1}.",
        "The target is one digit {d}, {where_full}; that puts its ink at x {ix0}-{ix1}, y {iy0}-{iy1}.",
        "One digit {d}, {where_full}. Its strokes therefore cover x {ix0} to {ix1} and y {iy0} to {iy1}.",
    ],
}

# ── place_next_digit ────────────────────────────────────────────────────────
# values: dc, dt, constraint, cx0, cy0, cx1, cy1, ch, tx0, ty0, tx1, ty1
PLACE_NEXT_DIGIT_REASONING = {
    "L1": [
        "The given digit is a {dc}. I draw the {dt} to its right, {constraint}.",
        "The path in the prompt is the digit {dc}; the {dt} goes to its right, {constraint}.",
        "Reading the given path: it is a {dc}. The {dt} follows on its right, {constraint}.",
    ],
    "L2": [
        "The given digit is a {dc}, about {ch} px tall. I draw the {dt} to its right, {constraint}, on the same baseline and at the same size.",
        "The path in the prompt is the digit {dc} (~{ch} px tall); the {dt} goes to its right, {constraint}, matching its size and baseline.",
        "Reading the given path: it is a {dc}, roughly {ch} px tall. The {dt} follows on its right, {constraint}, same baseline, same height.",
    ],
    "L3": [
        "The given digit is a {dc}; its ink spans x {cx0} to {cx1} with the baseline at y={cy1} and a height of about {ch} px. I draw the {dt} to its right, {constraint}, so it spans x {tx0} to {tx1} and y {ty0} to {ty1}.",
        "The path in the prompt is the digit {dc}, x {cx0}-{cx1}, baseline y={cy1}, ~{ch} px tall. The {dt} goes to its right, {constraint}, at x {tx0}-{tx1}, y {ty0}-{ty1}.",
        "Reading the given path: digit {dc}, x {cx0}-{cx1}, baseline y={cy1}. Placing the {dt} to its right, {constraint}, gives x {tx0} to {tx1} and y {ty0} to {ty1}.",
    ],
}

# ── trace_polygon ───────────────────────────────────────────────────────────
# values: n_shapes, shape_word, shape_desc, corner_total, starts
TRACE_POLYGON_REASONING = {
    "L1": [
        "The image shows {n_shapes} closed {shape_word}. I trace each outline as one closed polyline.",
        "There {is_are} {n_shapes} closed {shape_word} in the image; each one becomes a single closed polyline.",
        "I count {n_shapes} closed {shape_word} in the image and copy each outline.",
    ],
    "L2": [
        "The image shows {n_shapes} closed {shape_word}: {shape_desc}. I trace each outline as one closed polyline, {corner_total} points in total.",
        "There {is_are} {n_shapes} closed {shape_word} in the image — {shape_desc} — so the answer has {n_shapes} closed {polyline_word} and {corner_total} points.",
        "I count {n_shapes} closed {shape_word} in the image ({shape_desc}) and copy each outline point by point.",
    ],
    "L3": [
        "The image shows {n_shapes} closed {shape_word}: {shape_desc}, starting at {starts}. I trace each outline as one closed polyline, returning to its first point.",
        "There {is_are} {n_shapes} closed {shape_word} in the image — {shape_desc} — starting at {starts}. Each becomes one closed polyline.",
        "I count {n_shapes} closed {shape_word} ({shape_desc}); their first corners are {starts}. I copy each outline point by point and close it.",
    ],
}

# ── connect_the_dots ────────────────────────────────────────────────────────
# values: n_dots, shape_label, order_str, n_segments, first_xy, last_xy
CONNECT_DOTS_REASONING = {
    "L1": [
        "The image shows {n_dots} numbered {shape_label}. I connect them in the order {order_str}.",
        "There are {n_dots} numbered {shape_label} in the image; the required order is {order_str}.",
        "I read {n_dots} numbered {shape_label} off the image and join them in the order {order_str}.",
    ],
    "L2": [
        "The image shows {n_dots} numbered {shape_label}. Connecting them in the order {order_str} gives {n_segments} segments, one polyline each.",
        "There are {n_dots} numbered {shape_label}; the order {order_str} links consecutive pairs, so the answer has {n_segments} polylines.",
        "I read {n_dots} numbered {shape_label} off the image and join consecutive pairs in the order {order_str} — {n_segments} segments in all.",
    ],
    "L3": [
        "The image shows {n_dots} numbered {shape_label}. Connecting them in the order {order_str} gives {n_segments} segments, running from {first_xy} to {last_xy}.",
        "There are {n_dots} numbered {shape_label}; following {order_str} links consecutive pairs into {n_segments} polylines, the first starting at {first_xy} and the last ending at {last_xy}.",
        "I read {n_dots} numbered {shape_label} off the image and join them in the order {order_str}: {n_segments} segments from {first_xy} to {last_xy}.",
    ],
}

# ── colored_polygon_copy / colored_curves_copy ──────────────────────────────
# values: n_items, item_word, color_csv, polarity, target_color, n_selected,
#         selected_ordinals, selected_desc
COLORED_COPY_REASONING = {
    "L1": [
        "The image has {n_items} {item_word}, coloured {color_csv}. The task asks for the ones that {polarity} {target_color}, so I copy {n_selected} of the {n_items}.",
        "Reading the colours: {color_csv}. I keep only the ones that {polarity} {target_color} — {n_selected} of {n_items}.",
        "There {is_are} {n_items} {item_word} in the image, coloured {color_csv}; {n_selected} of them {polarity} {target_color}, and those are the ones to copy.",
    ],
    "L2": [
        "The image has {n_items} {item_word}, coloured {color_csv}. The task asks for the ones that {polarity} {target_color}, so I copy {n_selected} of them: {selected_ordinals}.",
        "Reading the colours: {color_csv}. Only the ones that {polarity} {target_color} qualify — {selected_ordinals} — so the answer has {n_selected} {polyline_word}.",
        "There {is_are} {n_items} {item_word} coloured {color_csv}; I copy {selected_ordinals} and leave the rest out.",
    ],
    "L3": [
        "The image has {n_items} {item_word}, coloured {color_csv}. The task asks for the ones that {polarity} {target_color}, so I copy {n_selected} of them: {selected_desc}.",
        "Reading the colours: {color_csv}. Only the ones that {polarity} {target_color} qualify, namely {selected_desc}; that is {n_selected} {polyline_word}.",
        "There {is_are} {n_items} {item_word} coloured {color_csv}; the ones that {polarity} {target_color} — {selected_desc} — are what I draw.",
    ],
}
