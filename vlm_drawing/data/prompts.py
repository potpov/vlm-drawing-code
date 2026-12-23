# NORMAL REQUEST is built with
# system: GENERAL SYSTEM
# user: USER_TASK + USER_PREAMBLE + OUTPUT_FORMAT_EXAMPLE_PROMPT

# FEW SHOT REQUEST is built using:
# system: GENERAL
# user: FEW_SHOT_EXAMPLE + USER_PREAMBLE + OUTPUT_FORMAT_EXAMPLE_PROMPT
# assistant: FEW_SHOT_EXAMPLE_ANSWER
# user: USER_TASK

GENERAL_SYSTEM_PROMPT = "You are a drawing assistant."

USER_PREAMBLE = (
    "{canvas_size_if_needed}"
    "Represent the drawing as <path> elements using only M (move to) and L (line to) commands inside <path d=\"...\"/> elements. Use multiple paths for disconnected strokes. Only the \"d\" attribute is allowed.\n"
)

# This text is injected at the end of the user query to explain the output format.
# Used ONLY on the initial evaluation BEFORE training, and for zero-shot prompting (no fewshot example).
OUTPUT_FORMAT_EXAMPLE_PROMPT = (
    "Wrap your answer in <answer> tags:\n"
    "<answer>\n"
    "<path d=\"M 10 20 L 30 40 L 50 60\"/>\n"
    "<path d=\"M 100 100 L 90 90\"/>\n"
    "</answer>\n"
)

######################
# Puzzle Tasks
######################

COMPLETE_POLYGON_USER_TASK = "Draw a straight line to complete the polygon. Draw using SVG polylines.\n"

CONNECT_DOTS_USER_TASK = "Connect the numbered {shape_label} in the following order: {order_str}. Draw using SVG polylines.\n"

SKETCH_COMPLETION_USER_TASK = "Complete the sketch to form a {class_name}. Draw only the missing strokes as SVG polylines.\n"
SKETCH_COMPLETION_INPUT_CONTEXT = (
    "The image already contains the following strokes:\n"
    "{partial_paths_as_markup}\n"
)

REFLECTION_ACROSS_LINE_USER_TASK = "Draw the reflection of the shape across the black line. Draw only the reflection using SVG polylines."

######################
# Class-conditioned Tasks
######################

PLOT_FUNCTIONS_USER_TASK = "Draw the plot of the function {function_name} using SVG polylines. Start with the x and y axes, then add the function.\n"

# ARRANGE_SHAPES_USER_TASK = """Draw {article_1} {shape_1} {preposition} the {shape_2} in the input image. Draw using SVG polylines. The shapes should not overlap and should be approximately the same size."""
ARRANGE_SHAPES_USER_TASK = """Draw {article_1} {shape_1} {preposition} the {shape_2} in the input image. Draw using SVG polylines. The shapes should not overlap."""

# ARRANGE_SHAPES_CLASS = """{article_1} {shape_1} {preposition} {article_2} {shape_2}. The shapes should not overlap and should be approximately the same size."""
ARRANGE_SHAPES_CLASS = """{article_1} {shape_1} {preposition} {article_2} {shape_2}. The shapes should not overlap."""

DRAW_COMMON_OBJECTS_USER_TASK = "Produce a sketch of a {class_name}. Draw the sketch using SVG polylines.\n"

# Digit sequence tasks
DIGIT_TASK_USER_PROMPTS = {
    "append_next": (
        "The image shows a sequence of handwritten numbers that follow a "
        "mathematical pattern. Identify the "
        "pattern and append the number that comes next in the sequence. "
        "Draw using SVG polylines."
    ),
    "append_prev": (
        "The image shows a sequence of handwritten numbers in random order. Append the digit that comes immediately before the last digit. Draw using SVG polylines."
    ),
    "repeat_last": (
        "The image shows a sequence of handwritten digits in random order. "
        "Append a copy of the {ordinal} digit of the sequence. Draw using SVG polylines."
    ),
    "mirror":  "The image shows a sequence of handwritten digits. Append the sequence in reverse order. Draw using SVG polylines.",
    "arithmetic": (
    "The image shows an arithmetic expression ending with '='. "
    "Complete the equation by drawing the result digit(s) as SVG polylines. "
),
}

# ── Digit-placement tasks (no input image) ──────────────────────────────────
# Canonical templates keyed by variant. Paraphrases for prompt augmentation live
# in augmented_prompts.py under the same variable names (dict → list per variant).

# Task 1 — place ONE digit at a described location/size.
PLACE_ONE_DIGIT_PROMPTS = {
    "box":    "Draw the digit {d} inside a bounding box with top-left corner at ({x}, {y}), width {w} and height {h}. Draw using SVG polylines.\n",
    "center": "Draw the digit {d} centered at ({cx}, {cy}), about {ht} pixels tall. Draw using SVG polylines.\n",
    "span":   "Draw the digit {d} with x from {x0} to {x1} and y from {y0} to {y1}. Draw using SVG polylines.\n",
    "region": "Draw the digit {d} in the {region} of the canvas. Draw using SVG polylines.\n",
}

# Task 2 — place ONE digit to the right of a given <path> context digit.
PLACE_NEXT_DIGIT_PROMPTS = {
    "rel":       "Given the following digit:\n{context_paths}\nDraw the digit {dt} to the right of this digit, at the same size and on the same baseline. Draw using SVG polylines.\n",
    "gap":       "Given the following digit:\n{context_paths}\nDraw the digit {dt} to the right of this digit, leaving about {gap} px between them. Draw using SVG polylines.\n",
    "start":     "Given the following digit:\n{context_paths}\nDraw the digit {dt} to the right of this digit, starting at x={start_x}. Draw using SVG polylines.\n",
    "nooverlap": "Given the following digit:\n{context_paths}\nDraw the digit {dt} to the right of this digit, as close as possible without overlapping. Draw using SVG polylines.\n",
}

# Drawing from text instructions only
# Class is for the VLLM judge prompt; both user and class prompt should have same args with same name
TEXT_ONLY_DRAW_SEQUENCE = "Draw a {row_or_column} of {count} {shape}s. Draw using SVG polylines.\n"
TEXT_ONLY_DRAW_SEQUENCE_ORDERED = "Draw a {row_or_column} of {count} {shape}s in {increasing_or_decreasing} size order {direction}. Draw using SVG polylines.\n"
TEXT_ONLY_INSCRIBE_IN_CIRCLE = "Draw a circle in the {location} and inscribe {article} {inscribed_shape} in the circle. Draw using SVG polylines.\n"
TEXT_ONLY_NESTED_SHAPES = "Draw {article_inside} {inside_shape} inside of {article_outside} {outside_shape}. Draw using SVG polylines.\n"

TEXT_ONLY_DRAW_SEQUENCE_CLASS = "A {row_or_column} of {count} {shape}s."
TEXT_ONLY_DRAW_SEQUENCE_ORDERED_CLASS = "A {row_or_column} of {count} {shape}s in {increasing_or_decreasing} size order {direction}."
TEXT_ONLY_INSCRIBE_IN_CIRCLE_CLASS = "{article} {inscribed_shape} inscribed in a circle in the {location} of the image."
TEXT_ONLY_NESTED_SHAPES_CLASS = "{article_inside} {inside_shape} inside of {article_outside} {outside_shape}."

######################
# Tracing / Copy Tasks
######################

TRACE_COMPLEX_USER_TASK = "Copy the provided image as SVG polylines.\n"

TRACE_POLYGON_USER_TASK = "Copy the provided image as SVG polylines.\n"

SCRIBBLE_USER_TASK = "Copy the black stroke in the image as SVG polylines, starting from the part that is closest to the {corner} corner.\n"

COLORED_POLYGON_COPY_USER_TASK = "Copy all sides of the shape that {are_or_are_not} colored {color}. Use SVG polylines."

COLORED_CURVES_COPY_USER_TASK = "Copy all curves that {are_or_are_not} colored {color}. Use SVG polylines."

############
# Old tasks
############

LINE_BETWEEN_POINTS_USER_TASK = "Draw the line that connects the two points shown in the input image as SVG polylines.\n"

PERP_LINE_USER_TASK = "Draw a line perpendicular to the one given in the image as SVG polylines.\n"
