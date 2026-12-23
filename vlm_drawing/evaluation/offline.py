"""Run the benchmark without a Weights & Biases account.

Upstream, the benchmark was wandb-only: it raised if ``--wandb false`` and the only thing it left
on disk was a single ``predictions.csv`` that every task overwrote in turn, so a nine-task run kept
one task's rows. This module supplies the two pieces that fix that.

``NullWandb``            a stand-in for the ``wandb`` module, so the evaluation loop needs no
                         branching: tables accumulate in memory and ``log()`` is a no-op.
``OfflineResultWriter``  writes what a reader actually needs to audit a number -- one
                         ``predictions/<mode>__<task>.jsonl`` per task with every per-sample
                         prediction, ground truth and score, plus a ``metrics.json`` summary.

Both are active whenever wandb is off; ``OfflineResultWriter`` also runs when it is on, so a run
logged to wandb still leaves a complete on-disk copy.
"""

from __future__ import annotations

import json
import os
from typing import Any


class _Table:
    """The 2 % of ``wandb.Table`` the evaluation loop touches."""

    def __init__(self, columns, data=None):
        self.columns = list(columns)
        self.data = [list(row) for row in (data or [])]

    def add_data(self, *row):
        self.data.append(list(row))


class NullWandb:
    """Duck-types the ``wandb`` module for an offline run.

    Only the surface ``vlm_drawing/experiments/benchmark.py`` uses is implemented. ``run.step`` is
    a monotonic counter so the ``step`` column keeps meaning something in the JSONL.
    """

    class _Run:
        def __init__(self):
            self.step = 0

    def __init__(self):
        self.run = NullWandb._Run()
        self.config = {}

    @staticmethod
    def Table(columns, data=None):
        return _Table(columns, data)

    @staticmethod
    def Image(value, *_args, **_kwargs):
        # Keep the path/array as-is: the offline writer records image paths, not pixels.
        return value

    def log(self, *_args, **_kwargs):
        self.run.step += 1

    def init(self, *_args, **_kwargs):
        return self.run

    def finish(self, *_args, **_kwargs):
        return None


def _jsonable(value: Any) -> Any:
    """Best-effort conversion so one odd field never loses a whole task's rows."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return str(value)


# Fields worth keeping per sample. `rendered_pred` holds an image object, not a path, so it is
# deliberately absent -- renders are written as files by the caller when it wants them.
_RECORD_FIELDS = (
    "step", "metric_used", "raw_gt", "raw_pred", "class_name", "all_classes",
    "metric_value", "metric_details", "clipscore_top5", "is_error", "max_tokens",
    "has_reasoning", "image_uri", "fewshot_image_uri", "input_chat_template",
)


class OfflineResultWriter:
    """Per-task JSONL plus one metrics.json, under ``<out_dir>/``."""

    def __init__(self, out_dir: str):
        self.out_dir = out_dir
        self.predictions_dir = os.path.join(out_dir, "predictions")
        os.makedirs(self.predictions_dir, exist_ok=True)
        self._metrics: dict[str, Any] = {}

    def write_task(self, mode: str, task: str, results, gt_metrics: dict) -> str:
        """One JSONL per (mode, task). Returns the path written."""
        safe = f"{mode}__{task}".replace("/", "_")
        path = os.path.join(self.predictions_dir, f"{safe}.jsonl")
        with open(path, "w", encoding="utf-8") as fh:
            for r in results:
                row = {k: _jsonable(r.get(k)) for k in _RECORD_FIELDS if k in r}
                row["task"] = task
                row["mode"] = mode
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._metrics[f"{mode}/{task}"] = _jsonable(gt_metrics)
        return path

    def add_metrics(self, key: str, value) -> None:
        self._metrics[key] = _jsonable(value)

    def finish(self, extra: dict | None = None) -> str:
        """Write ``metrics.json``. Safe to call more than once."""
        payload = dict(self._metrics)
        if extra:
            payload.update({k: _jsonable(v) for k, v in extra.items()})
        path = os.path.join(self.out_dir, "metrics.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False, sort_keys=True)
        return path
