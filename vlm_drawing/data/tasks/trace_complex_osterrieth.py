import json
import os
from pathlib import Path

import numpy as np

from vlm_drawing.data.dataset_utils import SketchBenchmark
from vlm_drawing.data.prompts import TRACE_COMPLEX_USER_TASK
from vlm_drawing.utils import render
from vlm_drawing.paths import COMPLEX_FIGURES_DIR


class ComplexOsterrieth(SketchBenchmark):
    """
    Task: trace complex, fixed Osterrieth figures loaded from labeled JSON files.
    """

    def __init__(
        self,
        height,
        width,
        origin,
        data_dir=str(COMPLEX_FIGURES_DIR / "osterrieth"),
    ):
        super().__init__(height=height, width=width, origin=origin)
        self.scoring_fn = "gt_compare"
        self.data_dir = Path(data_dir)
        self.samples = self._load_samples()

        if len(self.samples) < 2:
            raise ValueError(
                f"Need at least 2 labeled files in {self.data_dir} "
                "(1 few-shot + >=1 test sample)."
            )

    def _sort_key(self, json_path: Path):
        stem = json_path.stem
        if stem.isdigit():
            return (0, int(stem))
        return (1, stem)

    def _load_samples(self):
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")

        json_paths = sorted(self.data_dir.glob("*.json"), key=self._sort_key)
        if not json_paths:
            raise FileNotFoundError(f"No JSON files found in {self.data_dir}")

        samples = []
        for json_path in json_paths:
            with json_path.open() as f:
                gt_cmds = [[str(token) for token in stroke] for stroke in json.load(f)]
            samples.append({"id": json_path.stem, "strokes": gt_cmds})

        return samples

    def _extract_strokes(self, raw_data):
        return raw_data["strokes"]

    def create_gt(self, raw_data):
        strokes = self._extract_strokes(raw_data)
        parts = ["<answer>"]
        for stroke in strokes:
            parts.append(f"<path d=\"{' '.join(stroke)}\"/>")
        parts.append("</answer>")
        return "\n".join(parts)

    def create_single_random_sample(self, seed):
        rng = np.random.default_rng(seed)
        idx = int(rng.integers(0, len(self.samples)))
        return self.samples[idx]

    def create_fewshot_payload(self, image_dir: str, seed: int) -> tuple[str, str, str]:
        # Always keep one fixed solved example: first sorted JSON sample.
        few_shot_sample = self.samples[0]
        fewshot_query = self.create_user_task(few_shot_sample)
        fewshot_answer = self.create_gt(few_shot_sample)
        fewshot_img = self.create_grid_image(few_shot_sample)
        fewshot_image_path = os.path.join(image_dir, "fewshot_example.png")
        fewshot_img.save(fewshot_image_path)
        return fewshot_query, fewshot_answer, fewshot_image_path

    def visualize_gt_highlighted_with_input(self, raw_data):
        gt_as_str = self.create_gt(raw_data)
        drawing = render(gt_as_str, width=self.width, height=self.height, rgb_strokes=["rgb(0, 255, 0)"])
        return drawing

    def create_user_task(self, single_sample):
        return TRACE_COMPLEX_USER_TASK

    def create_grid_image(self, single_sample, verbose=False):
        # Re-render the labeled SVG commands to build the benchmark input image.
        gt = self.create_gt(single_sample)
        return render(
            gt,
            width=self.width,
            height=self.height,
            rgb_strokes=["black"],
            stroke_width=5,
            linecap="round",
        )

    def create_dataset_split(self, seed, splits=["test", "validation"], num_samples=[10, 10]):
        """
        Fixed split policy for this dataset:
        - sample 0: used only for few-shot payload
        - all remaining samples: test
        - train/validation: empty
        """
        dataset = {split: [] for split in splits}

        test_samples = self.samples[1:]
        for split_name in splits:
            if split_name == "test":
                dataset[split_name] = test_samples
            else:
                dataset[split_name] = []

        return dataset

    def getSaveName(self) -> str:
        return "trace_complex_osterrieth"
