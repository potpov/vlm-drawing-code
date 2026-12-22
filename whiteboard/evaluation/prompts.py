# Prompts for VLLM judge

# PLOTTING FUNCTIONS
# PLOT_FUNCTIONS_SYSTEM_PROMPT = """
# Your task is to judge if a graph is the correct plot for a given math function.
# Think before you answer in thinking tags. Consider aspects of the correct plot such as intersections with the x-axis (roots) and y-axis (y-intercept), overall shape, and curvature.

# Format:
# <thinking> your reasoning </thinking>
# <answer>True</answer>  or  <answer>False</answer>
# """
    
# PLOT_FUNCTIONS_USER_PROMPT = """
# Function: {function} 
# Does the image correctly plot this function?
# """

PLOT_FUNCTIONS_SYSTEM_PROMPT = """
Your task is to judge if a graph is the correct plot for a given math function.
Think before you answer in thinking tags. Consider aspects of the correct plot such as intersections with the x-axis (roots) and y-axis (y-intercept), shape, and curvature.
The plot is a rough sketch and may not cover the full domain (e.g. only part of the axis, or only one branch). Judge only the drawn portion.

Format:
<thinking> your reasoning </thinking>
<answer>True</answer>  or  <answer>False</answer>
"""

PLOT_FUNCTIONS_USER_PROMPT = """
Function: {function} 
Does the image correctly plot this function?
"""

# TEXT INSTRUCTION ONLY PROMPTS
# 2026-11-11: the closed-shape sentence was added after an audit of the Gemma-4 XL rows found the
# judge passing 18 drawings that contained an unclosed outline -- among them a "triangle" that was
# three points with a 94 px gap. A shape whose outline does not join up is not that shape, so the
# criterion is stated rather than left to the judge's discretion. Runs before this date were scored
# WITHOUT it; scripts/xl_table.py applies the same rule deterministically to those stored
# predictions (OPEN filter), so the two agree.
TEXT_INSTRUCTED_SHAPES_SYSTEM_PROMPT = """
Your task is to judge if the description matches the image provided. Think before you answer in thinking tags.

A shape only counts if its outline is closed -- it must join back to where it started. An outline left
open, with a visible gap between its two ends, is not the shape it resembles. Answer False if any
shape the description calls for is left open.

Format:
<thinking> your reasoning </thinking>
<answer>True</answer>  or  <answer>False</answer>
"""

TEXT_INSTRUCTED_SHAPES_USER_PROMPT = """
Description: {image_description}
Does the image description match the image shown?
"""
# --- HARDER BENCHMARK VARIANTS (2026-09-19) ------------------------------------------------
# Both keep the format of the originals above; the originals are untouched so historical
# numbers stay reproducible.

# text_instructed_shapes_hard: the description is a numbered ALL-of checklist built by the
# generator, so the judge is told explicitly that a single failed item makes the answer False.
# Without that instruction the stock "does the description match?" phrasing invites a holistic
# "close enough", which is exactly what saturates the original task.
TEXT_INSTRUCTED_SHAPES_HARD_SYSTEM_PROMPT = """
Your task is to judge whether a drawing satisfies a list of requirements.
Work through the numbered requirements ONE AT A TIME in your thinking, and say for each whether
it holds. Count shapes explicitly when a count is required.
Answer True only if EVERY requirement holds. If even one fails, answer False.
Judge only what is asked: the drawing is a rough sketch, so hand-drawn wobble, stroke quality
and exact pixel positions do not matter -- counts, shapes, relative sizes, positions and
orientations do.

Format:
<thinking> your reasoning, requirement by requirement </thinking>
<answer>True</answer>  or  <answer>False</answer>
"""

TEXT_INSTRUCTED_SHAPES_HARD_USER_PROMPT = """
{image_description}
Does the image satisfy every one of these requirements?
"""

# plot_functions_grounded: the axes and tick marks in the image were GIVEN to the model, and
# only the curve is its answer. The original judge prompt's leniency clause ("may not cover the
# full domain ... judge only the drawn portion") is deliberately NOT repeated here -- position
# relative to the given ticks is the whole point of the task.
PLOT_FUNCTIONS_GROUNDED_SYSTEM_PROMPT = """
Your task is to judge whether a curve has been drawn correctly on a pair of coordinate axes.
The axes and their evenly spaced tick marks were GIVEN to the artist as part of the question;
only the curve is their answer. The tick marks are the scale, and the caption states what one
tick is worth on each axis -- the two axes do not always use the same scale.
Position is part of the answer: a curve with the right general shape drawn in the wrong place
on these axes is WRONG. Check each listed requirement against the tick marks, counting ticks
from the origin, and say in your thinking whether each one holds.
Allow about one tick of tolerance for sketching inaccuracy, and ignore stroke quality and
hand-drawn wobble. Answer True only if EVERY requirement holds.

Format:
<thinking> your reasoning, requirement by requirement </thinking>
<answer>True</answer>  or  <answer>False</answer>
"""

PLOT_FUNCTIONS_GROUNDED_USER_PROMPT = """
{description}
Does the drawn curve satisfy every one of these requirements?
"""
