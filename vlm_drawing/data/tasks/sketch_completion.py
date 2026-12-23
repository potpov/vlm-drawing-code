import os
import random
from collections import Counter

import numpy as np
from datasets import concatenate_datasets, load_dataset

from vlm_drawing.data.dataset_utils import SketchBenchmark
from vlm_drawing.data.prompts import (
    SKETCH_COMPLETION_INPUT_CONTEXT,
    SKETCH_COMPLETION_USER_TASK,
    USER_PREAMBLE,
)
from vlm_drawing.utils import parse_markup, render


HF_TU_DATASET_ID = "sketchingsquad/TU_partial"
FEWSHOT_SAMPLE_ID = "pear:3"
DO_NOT_SAMPLE_FROM = ["tablemap", "pipe (for smoking)", "saxophone", "sponge bob", "strawberry", "giraffe", "mouse (animal)", "rollerblades"] # DO NOT SAMPLE FROM THESE CLASSES
FORBIDDEN_CLASSES = ["smiley face"] # COMPLETELY SKIP THESE CLASSES
FORBIDDEN_SAMPLES = ["trombone:43", "bottle opener:60", "lightbulb:42", "trombone:42", "giraffe:8", "backpack:53", "hot-dog:40", "pumpkin:33", "pumpkin:19", "kangaroo:46"]
# Minimum fraction of strokes that must be removed (e.g. 0.4 => 40%)
MIN_REMOVED_STROKES = 0.75

class SketchCompletion(SketchBenchmark):
    def __init__(
        self,
        height,
        width,
        origin,
        include_input_context=False,
        task_name="tu_sketch_completion",
        test_samples_per_category=10,
        num_categories=10,
        train_samples_per_category=0,
        category_list=None,
        curated_samples=None,
    ):
        super().__init__(height=height, width=width, origin=origin)
        self.scoring_fn = "CLIPScore"
        self.include_input_context = include_input_context
        self.task_name = task_name
        self.test_samples_per_category = test_samples_per_category
        self.num_categories = num_categories
        self.train_samples_per_category = train_samples_per_category
        # Hand-curated allowlist of sample_ids ("sailboat:5"). When set it REPLACES the
        # MIN_REMOVED_STROKES heuristic: a human looked at these and said yes, which is a
        # stronger signal than the stroke-fraction proxy the filter stands in for. The
        # complement of FORBIDDEN_SAMPLES, and the only way to pin an exact test set.
        self.curated_samples = set(curated_samples) if curated_samples else None
        if self.curated_samples and category_list is None:
            # Index only the classes we need, plus the few-shot sample's class — dropping it
            # would send _pick_fewshot_sample to a curated sample and leak the test set into
            # the demo turn.
            category_list = sorted(
                {sid.rsplit(":", 1)[0] for sid in self.curated_samples}
                | {FEWSHOT_SAMPLE_ID.rsplit(":", 1)[0]}
            )
        self.category_list = category_list
        self.samples_by_category, self.all_categories = self._index_hf_dataset()
        self._fewshot_sample = self._pick_fewshot_sample()

    def _row_class_name(self, row):
        class_name = row.get("class_name")
        if class_name is None:
            class_name = row.get("classname")
        if class_name is None:
            raise ValueError("Missing class_name/classname in HF row")
        return str(class_name)

    def _compute_target_paths(self, full_paths, partial_paths):
        partial_counter = Counter(" ".join(path_cmd) for path_cmd in partial_paths)
        target_paths = []
        for path_cmd in full_paths:
            serialized = " ".join(path_cmd)
            if partial_counter[serialized] > 0:
                partial_counter[serialized] -= 1
            else:
                target_paths.append(path_cmd)

        if any(v > 0 for v in partial_counter.values()):
            raise ValueError("partial_svg contains paths not found in svg")
        if len(target_paths) == 0:
            raise ValueError("Empty target path set after subtracting partial_svg")
        return target_paths

    def _make_hf_sample(self, row):
        svg = row.get("svg")
        if not svg:
            raise ValueError("Missing svg in HF row")
        full_paths, _ = parse_markup(f"<answer>{svg}</answer>")
        if not full_paths:
            raise ValueError("Could not parse paths from svg")

        partial_svg = row.get("partial_svg")
        if not partial_svg:
            raise ValueError("Missing partial_svg in HF row")
        input_paths, _ = parse_markup(f"<answer>{partial_svg}</answer>")
        if not input_paths:
            raise ValueError("Could not parse paths from partial_svg")
        target_paths = self._compute_target_paths(full_paths, input_paths)

        sample = {
            "category": self._row_class_name(row),
            "sample_id": row.get("sample_id", ""),
            "svg": row["svg"],
            "partial_svg": partial_svg,
            "all_paths": full_paths,
            "rendered_image": row.get("rendered_image"),
            "input_paths": input_paths,
            "target_paths": target_paths,
            "clipscore": row.get("clipscore"),
            "clipprob": row.get("clipprob"),
        }
        return sample

    def _index_hf_dataset(self):
        loaded = load_dataset(HF_TU_DATASET_ID)
        if hasattr(loaded, "keys"):
            dataset_parts = [loaded[split_name] for split_name in loaded.keys()]
            if len(dataset_parts) == 1:
                dataset = dataset_parts[0]
            else:
                dataset = concatenate_datasets(dataset_parts)
        else:
            dataset = loaded

        category_filter = set(self.category_list) if self.category_list is not None else None
        all_categories = set()
        out = {}
        for row in dataset:
            try:
                class_name = self._row_class_name(row)
            except Exception:
                class_name = None
            # Skip forbidden classes entirely
            if class_name in FORBIDDEN_CLASSES:
                continue
            # Collect the full vocabulary before filtering, so all_classes stays complete
            # for CLIPScore evaluation regardless of which categories are selected.
            if class_name is not None:
                all_categories.add(class_name)
            # Skip categories not in the requested list (avoids parsing SVGs we won't use).
            if category_filter is not None and class_name not in category_filter:
                continue
            try:
                sample = self._make_hf_sample(row)
            except Exception:
                continue
            # Skip forbidden samples
            if sample.get("sample_id") in FORBIDDEN_SAMPLES:
                continue
            out.setdefault(sample["category"], []).append(sample)

        if not out:
            raise ValueError(f"No valid TU samples found in {HF_TU_DATASET_ID}")

        if category_filter is not None:
            missing = sorted(category_filter - all_categories)
            if missing:
                print(
                    f"WARNING: {len(missing)} requested categories not found in "
                    f"{HF_TU_DATASET_ID}: {missing}"
                )

        for class_name in out:
            out[class_name] = sorted(out[class_name], key=lambda item: item.get("sample_id", ""))
        return out, sorted(all_categories)

    def _pick_fewshot_sample(self):
        for class_samples in self.samples_by_category.values():
            for sample in class_samples:
                if sample.get("sample_id") == FEWSHOT_SAMPLE_ID and sample.get("sample_id") not in FORBIDDEN_SAMPLES:
                    return sample
        first_class = sorted(self.samples_by_category.keys())[0]
        for sample in self.samples_by_category[first_class]:
            if sample.get("sample_id") not in FORBIDDEN_SAMPLES:
                return sample
        return self.samples_by_category[first_class][0]

    def _filter_description(self):
        if self.curated_samples is not None:
            return f"curated allowlist of {len(self.curated_samples)} sample_ids"
        return f"MIN_REMOVED_STROKES={MIN_REMOVED_STROKES}"

    def _excluded_candidate_categories(self):
        """Categories to exclude from candidate selection in create_dataset_split.
        By default, the fewshot sample's category is excluded to avoid leakage.
        When category_list is set the user is asking for those exact categories,
        so we don't drop any of them (otherwise a single-category list could end
        up with zero candidates)."""
        if self.category_list is not None:
            return set()
        return {self._fewshot_sample["category"]}

    def _eligible_samples_for_category(self, class_samples):
        # Treat MIN_REMOVED_STROKES as a fraction of the original strokes removed.
        eligible = []
        for sample in class_samples:
            # Skip forbidden samples
            if sample.get("sample_id") in FORBIDDEN_SAMPLES:
                continue
            if self.curated_samples is not None:
                # Curated set: membership IS the filter, stroke fraction included.
                if sample.get("sample_id") in self.curated_samples:
                    eligible.append(sample)
                continue
            total = len(sample.get("all_paths", []))
            removed = len(sample.get("target_paths", []))
            if total == 0:
                continue
            if (removed / total) >= MIN_REMOVED_STROKES:
                eligible.append(sample)
        return eligible

    def _serialize_input_paths_as_markup(self, single_sample):
        return "\n".join(f"<path d=\"{' '.join(cmd)}\"/>" for cmd in single_sample["input_paths"])

    def create_gt(self, raw_data):
        lines = [f"<path d=\"{' '.join(cmd)}\"/>" for cmd in raw_data["target_paths"]]
        return "<answer>\n" + "\n".join(lines) + "\n</answer>"

    def create_single_random_sample(self, seed):
        rng = np.random.default_rng(seed)
        eligible_classes = [
            class_name
            for class_name, class_samples in self.samples_by_category.items()
            if (class_name not in DO_NOT_SAMPLE_FROM and len(self._eligible_samples_for_category(class_samples)) > 0)
        ]
        if not eligible_classes:
            raise ValueError(f"No eligible sketch completion samples found for {self.task_name}")

        class_name = eligible_classes[int(rng.integers(0, len(eligible_classes)))]
        class_samples = self._eligible_samples_for_category(self.samples_by_category[class_name])
        selected_sample = class_samples[int(rng.integers(0, len(class_samples)))]
        print(f"Selected random sample: {selected_sample.get('sample_id')} ({class_name})")
        return selected_sample

    def create_fewshot_payload(self, image_dir: str, seed: int) -> tuple[str, str, str]:
        few_shot_sample = self._fewshot_sample
        fewshot_query = self.create_user_task(few_shot_sample)
        fewshot_answer = self.create_gt(few_shot_sample)
        fewshot_img = self.create_grid_image(few_shot_sample)
        fewshot_image_path = os.path.join(image_dir, "fewshot_example.png")
        fewshot_img.save(fewshot_image_path)
        return fewshot_query, fewshot_answer, fewshot_image_path

    def create_user_preamble(self, single_sample):
        preamble = self.sample_prompt("USER_PREAMBLE", USER_PREAMBLE).format(canvas_size_if_needed=f"Canvas size: {self.width}x{self.height}. ")
        if not self.include_input_context:
            return preamble
        partial_paths_as_markup = self._serialize_input_paths_as_markup(single_sample)
        return preamble + SKETCH_COMPLETION_INPUT_CONTEXT.format(
            partial_paths_as_markup=partial_paths_as_markup
        )

    def create_user_task(self, single_sample):
        return SKETCH_COMPLETION_USER_TASK.format(class_name=single_sample["category"])

    def create_grid_image(self, single_sample):
        if "input_paths" in single_sample:
            partial_answer = "<answer>\n" + "\n".join(
                f"<path d=\"{' '.join(cmd)}\"/>" for cmd in single_sample["input_paths"]
            ) + "\n</answer>"
        else:
            partial_answer = single_sample["svg"]
        return render(
            partial_answer,
            width=self.width,
            height=self.height,
            rgb_strokes=["black"],
            stroke_width=5,
            linecap="round",
            auto_center=False,
        )

    def visualize_gt_highlighted_with_input(self, raw_data):
        input_img = self.create_grid_image(raw_data)
        gt_as_str = self.create_gt(raw_data)
        return render(
            gt_as_str,
            background=input_img,
            width=self.width,
            height=self.height,
            rgb_strokes=["rgb(0, 255, 0)"],
        )

    def create_dataset_split(self, seed, splits=["train", "test", "validation"], num_samples=None):
        # SketchCompletion uses instance variables test_samples_per_category,
        # train_samples_per_category, and num_categories, ignoring num_samples.
        dataset = {split: [] for split in splits}
        rng = random.Random(seed)

        needed = self.train_samples_per_category + self.test_samples_per_category
        excluded = self._excluded_candidate_categories()
        candidate_categories = [
            class_name
            for class_name in self.all_categories
            if class_name not in excluded
            and class_name in self.samples_by_category
            and class_name not in DO_NOT_SAMPLE_FROM
        ]
        rng.shuffle(candidate_categories)

        chosen_categories = []
        per_category_selection = {}
        max_eligible = 0
        for class_name in candidate_categories:
            eligible_samples = self._eligible_samples_for_category(self.samples_by_category[class_name])
            if len(eligible_samples) > max_eligible:
                max_eligible = len(eligible_samples)
            if len(chosen_categories) < self.num_categories and len(eligible_samples) >= needed:
                selected = rng.sample(eligible_samples, needed) if needed > 0 else []
                chosen_categories.append(class_name)
                per_category_selection[class_name] = selected

        if len(chosen_categories) < self.num_categories:
            print(
                f"WARNING: requested num_categories={self.num_categories}, but only "
                f"{len(chosen_categories)} class(es) have >= {needed} eligible samples "
                f"(train_samples_per_category={self.train_samples_per_category} + "
                f"test_samples_per_category={self.test_samples_per_category}). "
                f"Filter: {self._filter_description()}.\n"
                f"         => The largest eligible class in this dataset has only "
                f"{max_eligible} samples, so requesting {needed} per class is impossible "
                f"regardless of the filter.\n"
                f"         => Exporting only {len(chosen_categories)} class(es) instead "
                f"of {self.num_categories}. The exported dataset will contain "
                f"{len(chosen_categories) * self.train_samples_per_category} train and "
                f"{len(chosen_categories) * self.test_samples_per_category} test samples.\n"
                f"         => To get more classes, lower train_samples_per_category and/or "
                f"test_samples_per_category so that their sum is <= {max_eligible}."
            )

        train_samples, test_samples = [], []
        for class_name, selected in per_category_selection.items():
            train_part = selected[: self.train_samples_per_category]
            test_part = selected[self.train_samples_per_category : self.train_samples_per_category + self.test_samples_per_category]
            for sample in train_part:
                print(f"Selected train sample: {sample.get('sample_id')} ({class_name})")
            for sample in test_part:
                print(f"Selected test sample: {sample.get('sample_id')} ({class_name})")
            train_samples.extend(train_part)
            test_samples.extend(test_part)

        rng.shuffle(train_samples)
        rng.shuffle(test_samples)

        if "train" in dataset:
            dataset["train"] = train_samples
        if "test" in dataset:
            dataset["test"] = test_samples
        # validation (and any other splits) remain empty

        print(
            f"Selected {len(chosen_categories)}/{self.num_categories} classes "
            f"({len(train_samples)} train + {len(test_samples)} test samples): "
            f"{chosen_categories}"
        )

        return dataset

    def get_class_name(self, single_sample) -> str:
        return single_sample["category"]

    def get_all_classes(self, single_sample) -> list[str]:
        return self.all_categories

    def getSaveName(self) -> str:
        return self.task_name


class SketchCompletionWithPoints(SketchCompletion):
    def __init__(
        self,
        height,
        width,
        origin,
        test_samples_per_category=10,
        num_categories=10,
        train_samples_per_category=0,
        category_list=None,
        curated_samples=None,
    ):
        super().__init__(
            height=height,
            width=width,
            origin=origin,
            include_input_context=True,
            task_name="sketch_completion_with_points",
            test_samples_per_category=test_samples_per_category,
            num_categories=num_categories,
            train_samples_per_category=train_samples_per_category,
            category_list=category_list,
            curated_samples=curated_samples,
        )
