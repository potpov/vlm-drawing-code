# Adding a task

New tasks are the contribution we most want. The benchmark covers nine; the interesting gaps are
the ones we did not think of.

## The shape of a task

A task is one class. It makes its own stimulus, makes its own reference answer, and names the
scorer it wants. The harness reads the scorer **from the data**, so nothing central has to learn
about your task.

```python
from whiteboard.data.dataset_utils import SketchBenchmark

class MyTask(SketchBenchmark):
    # --- the seven abstract methods ---------------------------------------------------
    def getSaveName(self) -> str:
        return "my_task"                      # the output folder name

    def create_single_random_sample(self, seed):
        """Everything that defines one item: the shapes, the target, the distractors.
        Deterministic in `seed` -- the whole dataset is reproducible from one."""

    def create_gt(self, single_sample):
        """The reference drawing, as SVG <path> elements."""

    def create_user_task(self, single_sample):
        """What the model is asked. Keep the canvas conventions of the other tasks."""

    def create_grid_image(self, single_sample, verbose=False):
        """The input image, or None for a text-only task."""

    def create_fewshot_payload(self, image_dir, seed):
        """(query, answer, image_path) for the optional few-shot example."""

    def create_dataset_split(self, seed, splits, num_samples):
        """Yield samples per split. Most tasks just loop create_single_random_sample."""

    # --- optional overrides ------------------------------------------------------------
    def get_scoring_fn(self):
        return "gt_compare"                   # key of SCORING_FN_MAPPING, see below

    def get_scoring_meta(self, single_sample):
        """Extra data the scorer needs. Only the digit and placement tasks use this."""
```

`whiteboard/data/tasks/trace_complex_bender.py` is the shortest real example — about 120 lines,
all seven methods, nothing clever.

Then register it in `whiteboard/data/generate.py` and give it a block in a data config:

```yaml
my_task:
  train: 0
  validation: 0
  test: 50
  my_knob: 3
```

It now generates, scores and reports alongside everything else.

## Choosing a scorer

| scorer | use when | reports |
|---|---|---|
| `gt_compare` | there is one correct drawing | chamfer distance |
| `gt_compare_with_bg` | the stimulus is part of the answer and must be redrawn | chamfer + match accuracy |
| `Classify_shape_and_position` | the answer is an arrangement of shapes | arrangement accuracy |
| `CLIPScore` | many drawings are correct — "draw a cat" | top-1 / top-5 retrieval |
| `VLM_as_judge` | correctness needs a reader, e.g. "label the axes" | judged accuracy (paid API) |

Prefer a free scorer. A judge column costs money every time anyone benchmarks anything.

## The check that matters most

**Draw your ground truth and look at it.** The most common defect in a new task is a reference
drawing no model could reasonably produce — ambiguous phrasing, an unstated convention, a target
that depends on information the prompt never gives. It looks like a hard task; it is a broken one.

```bash
whiteboard-generate --model_class Qwen3-VL-Instruct \
    --data_config configs/data/my_task.yaml --write_examples
```

`--write_examples` renders a few samples per task, input and ground truth side by side, into
`<output_dir>/examples`. Then benchmark a strong model: if it scores near zero while a human
reading the prompt would succeed, the task is underspecified, not hard.

Two more worth knowing, both learned the hard way:

- **Watch what the metric rewards.** On a trail-following task a perfectly straight line scored
  well, because the metric rewarded a convention of the ground truth rather than the behaviour we
  meant to measure. Ask what the cheapest output that scores well looks like.
- **Beware context leakage in retrieval scoring.** On sketch completion, the context strokes alone
  retrieved the right class 36.7% of the time — before the model drew anything. A retrieval score
  needs a baseline measured on the stimulus with no prediction at all.

## Submitting

Open a PR with the task module, its config block, a line in `docs/DATA.md`, and a rendered example
or two. Say what the task is meant to measure and what the ground-truth convention is — that is
the part a reader cannot recover from the code.
