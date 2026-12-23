import io
import os
import re
import xml.etree.ElementTree as ET

import numpy as np
import matplotlib.pyplot as plt

from vlm_drawing.data.dataset_utils import SketchBenchmark
from vlm_drawing.data.prompts import PLOT_FUNCTIONS_USER_TASK, USER_PREAMBLE
from vlm_drawing.utils import render


class PlotFunctionsBenchmark(SketchBenchmark):
    def __init__(self, height, width, origin):
        super().__init__(height=height, width=width, origin=origin)
        self.scoring_fn = "VLM_as_judge"
        self.example_function = "y = x"
        self.sample_count = 40

        self.function_specs = [
            ("y = x", lambda t: t, "full"),
            ("y = x^3", lambda t: t**3, "full"),
            ("y = log(x)", np.log, "pos"),
            ("y = x^2", lambda t: t**2, "full"),
            ("y = sin(x)", np.sin, "full"),
            ("y = e^x", np.exp, "full"),
            ("y = -x", lambda t: -t, "full"),
            ("y = x^4", lambda t: t**4, "full"),
            ("y = |x|", np.abs, "full"),
            ("y = cos(x)", np.cos, "full"),
            ("y = tanh(x)", np.tanh, "full"),
            ("y = sqrt(x)", np.sqrt, "pos"),
            ("y = 1/x", lambda t: 1 / t, "pos"),
            ("y = log10(x)", np.log10, "pos"),
            ("y = e^(-x)", lambda t: np.exp(-t), "full"),
            # --- extended test pool (kept disjoint from train_function_specs) so the
            # benchmark can export up to 50 distinct functions; all finite over their
            # domain so they render cleanly. ---
            ("y = x + 3", lambda t: t + 3, "full"),
            ("y = x - 3", lambda t: t - 3, "full"),
            ("y = 3x", lambda t: 3 * t, "full"),
            ("y = x/2", lambda t: t / 2, "full"),
            ("y = -2x", lambda t: -2 * t, "full"),
            ("y = x^2 + 2", lambda t: t**2 + 2, "full"),
            ("y = x^2 - 2", lambda t: t**2 - 2, "full"),
            ("y = -x^2 + 4", lambda t: -t**2 + 4, "full"),
            ("y = (x-2)^2", lambda t: (t - 2) ** 2, "full"),
            ("y = (x+2)^2", lambda t: (t + 2) ** 2, "full"),
            ("y = x^3 + 2x", lambda t: t**3 + 2 * t, "full"),
            ("y = x^3/4", lambda t: t**3 / 4, "full"),
            ("y = x^2 + x", lambda t: t**2 + t, "full"),
            ("y = sin(3x)", lambda t: np.sin(3 * t), "full"),
            ("y = cos(3x)", lambda t: np.cos(3 * t), "full"),
            ("y = sin(x/2)", lambda t: np.sin(t / 2), "full"),
            ("y = cos(x/2)", lambda t: np.cos(t / 2), "full"),
            ("y = 2sin(x)", lambda t: 2 * np.sin(t), "full"),
            ("y = 2cos(x)", lambda t: 2 * np.cos(t), "full"),
            ("y = sin(x) + cos(x)", lambda t: np.sin(t) + np.cos(t), "full"),
            ("y = cos(x) - x", lambda t: np.cos(t) - t, "full"),
            ("y = e^(-x/2)", lambda t: np.exp(-t / 2), "full"),
            ("y = -e^(-x)", lambda t: -np.exp(-t), "full"),
            ("y = tanh(2x)", lambda t: np.tanh(2 * t), "full"),
            ("y = x - x^3", lambda t: t - t**3, "full"),
            ("y = |x| + 1", lambda t: np.abs(t) + 1, "full"),
            ("y = |x - 2|", lambda t: np.abs(t - 2), "full"),
            ("y = 1 - x^2", lambda t: 1 - t**2, "full"),
            ("y = x^4 - 4", lambda t: t**4 - 4, "full"),
            ("y = -x^4", lambda t: -t**4, "full"),
            ("y = x^2 - x", lambda t: t**2 - t, "full"),
            ("y = 3sin(x)", lambda t: 3 * np.sin(t), "full"),
            ("y = sin(x)^2", lambda t: np.sin(t) ** 2, "full"),
            ("y = cos(x)^2", lambda t: np.cos(t) ** 2, "full"),
            ("y = e^x - x", lambda t: np.exp(t) - t, "full"),
            ("y = x^2 + 1", lambda t: t**2 + 1, "full"),
        ]
        # Disjoint TRAIN functions for distillation. The benchmark only exports its `test`
        # split (from `function_specs`), so these never affect benchmark samples and keep
        # train/test functions disjoint (no leakage).
        self.train_function_specs = [
            ("y = x^5", lambda t: t**5, "full"),
            ("y = 2^x", lambda t: 2.0**t, "full"),
            ("y = sin(2x)", lambda t: np.sin(2 * t), "full"),
            ("y = cos(2x)", lambda t: np.cos(2 * t), "full"),
            ("y = x^2 - 4", lambda t: t**2 - 4, "full"),
            ("y = -x^3", lambda t: -t**3, "full"),
            ("y = |x| - 2", lambda t: np.abs(t) - 2, "full"),
            ("y = x^3 - x", lambda t: t**3 - t, "full"),
            ("y = 2x + 1", lambda t: 2 * t + 1, "full"),
            ("y = sin(x) + x", lambda t: np.sin(t) + t, "full"),
            ("y = e^(x/2)", lambda t: np.exp(t / 2), "full"),
            ("y = -x^2", lambda t: -t**2, "full"),
            ("y = 1/(x^2+1)", lambda t: 1.0 / (t**2 + 1), "full"),
            ("y = x^2/4", lambda t: t**2 / 4, "full"),
            ("y = -sin(x)", lambda t: -np.sin(t), "full"),
            ("y = sin(x)cos(x)", lambda t: np.sin(t) * np.cos(t), "full"),
            ("y = ln(x+6)", lambda t: np.log(t + 6), "full"),
            ("y = sqrt(x+6)", lambda t: np.sqrt(t + 6), "full"),
        ]
        self.spec_by_name = {
            name: (fn, domain)
            for name, fn, domain in (self.function_specs + self.train_function_specs)
        }

    def get_canvas_size_to_export(self) -> int | None:
        '''
        PlotFunctionsBenchmark does not have a reference image nor reference canvas size,
        so we export None. Internal dimensions are used only for rendering/visualization.
        '''
        return None

    def _get_x(self, domain):
        if domain == "pos":
            return np.linspace(0.1, 3.0, self.sample_count)
        return np.linspace(-5.5, 5.5, self.sample_count)

    def _build_plot(self, function_name):
        fn, domain = self.spec_by_name[function_name]
        x = self._get_x(domain)
        y = fn(x)

        fig, ax = plt.subplots(figsize=(self.width / 72, self.height / 72))
        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")

        ax.axhline(0, color="black", linewidth=1)
        ax.axvline(0, color="black", linewidth=1)
        ax.plot(x, y, color="black", linewidth=1.8)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.tight_layout(pad=0)

        return fig

    def _plot_function_to_svg(self, function_name):
        fig = self._build_plot(function_name)
        buf = io.StringIO()
        fig.savefig(buf, format="svg", facecolor="white")
        svg = buf.getvalue()
        buf.close()
        plt.close(fig)
        return svg

    def _svg_paths_to_int_commands(self, svg_text):
        root = ET.fromstring(svg_text)
        token_re = re.compile(r"[A-Za-z]|[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")

        paths = []
        for elem in root.findall(".//{http://www.w3.org/2000/svg}path"):
            d = elem.attrib.get("d", "")
            style = elem.attrib.get("style", "")
            stroke = elem.attrib.get("stroke", "")
            fill = elem.attrib.get("fill", "")

            style_is_stroke = "fill: none" in style and "stroke:" in style
            attr_is_stroke = stroke not in ("", "none") and fill in ("", "none")
            if not d or not (style_is_stroke or attr_is_stroke):
                continue

            tokens = token_re.findall(d)
            parsed = [t if t.isalpha() else int(round(float(t))) for t in tokens]
            if parsed:
                paths.append(parsed)

        return paths

    def create_gt(self, single_sample):
        svg_text = self._plot_function_to_svg(single_sample)
        cmds = self._svg_paths_to_int_commands(svg_text)
        lines = [f"<path d=\"{' '.join(str(tok) for tok in cmd)}\"/>" for cmd in cmds]
        return "<answer>\n" + "\n".join(lines) + "\n</answer>"

    def create_single_random_sample(self, seed):
        return self.example_function

    def create_fewshot_payload(self, image_dir: str, seed: int) -> tuple[str, str, str]:
        few_shot_sample = self.create_single_random_sample(seed)
        fewshot_query = self.create_user_task(few_shot_sample)
        fewshot_answer = self.create_gt(few_shot_sample)
        return fewshot_query, fewshot_answer, None

    def create_user_preamble(self, single_sample):
        return self.sample_prompt("USER_PREAMBLE", USER_PREAMBLE).format(canvas_size_if_needed="")

    def create_user_task(self, single_sample):
        return PLOT_FUNCTIONS_USER_TASK.format(function_name=single_sample)

    def create_grid_image(self, single_sample):
        return None

    def get_class_name(self, single_sample) -> str:
        return str(single_sample)

    def visualize_gt_highlighted_with_input(self, raw_data):
        input_shape = self.create_grid_image(raw_data)
        gt_as_str = self.create_gt(raw_data)
        return render(gt_as_str, background=input_shape, width=self.width, height=self.height, rgb_strokes=["rgb(0, 255, 0)"])

    def create_dataset_split(self, seed, splits=["test", "validation"], num_samples=[10, 10]):
        sizes = {s: int(n) for s, n in zip(splits, num_samples)}
        dataset = {split: [] for split in splits}
        test_functions = [name for name, _, _ in self.function_specs if name != self.example_function]
        train_functions = [name for name, _, _ in self.train_function_specs]

        if "test" in dataset:
            # Export the requested number of distinct test functions. Assert the pool
            # is large enough so an over-large request fails loudly at generation time
            # instead of silently truncating. (Unspecified -> export the whole pool.)
            n = sizes.get("test", len(test_functions))
            assert n <= len(test_functions), (
                f"plot_functions: requested {n} test functions but only "
                f"{len(test_functions)} are available (extend function_specs)."
            )
            dataset["test"] = test_functions[:n]
        if "train" in dataset:
            n = sizes.get("train", 0)
            dataset["train"] = train_functions[: max(0, n)] if n else []
        # validation stays empty

        return dataset

    def getSaveName(self) -> str:
        return "plot_functions"
