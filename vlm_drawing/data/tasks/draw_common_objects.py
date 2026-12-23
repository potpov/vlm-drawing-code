import os
import random

from datasets import concatenate_datasets, load_dataset

from vlm_drawing.data.dataset_utils import SketchBenchmark
from vlm_drawing.data.prompts import (
    DRAW_COMMON_OBJECTS_USER_TASK,
    SKETCH_COMPLETION_USER_TASK,
    USER_PREAMBLE,
)
from vlm_drawing.utils import parse_markup, render


class DrawCommonObjects(SketchBenchmark):
    def __init__(
        self,
        height,
        width,
        origin,
        task_name="draw_common_objects",
        test_samples_per_category=10,
        num_categories=50,
        train_samples_per_category=0,
        dataset_id="sketchingsquad/QuickdrawHDexamples",
        category_list=None,
        exclude_categories=None,
    ):
        super().__init__(height=height, width=width, origin=origin)
        self.scoring_fn = "CLIPScore"
        self.task_name = task_name
        self.test_samples_per_category = test_samples_per_category
        self.num_categories = num_categories
        self.train_samples_per_category = train_samples_per_category
        self.dataset_id = dataset_id
        self.category_list = category_list
        # Build a fast index without materializing samples; samples are loaded
        # lazily per category via _samples_for_category.
        self._dataset, self._indices_by_category = self._index_hf_dataset_indices()
        self._samples_cache = {}
        all_in_dataset = sorted(self._indices_by_category.keys())
        self._all_dataset_classes = all_in_dataset
        if category_list is not None:
            if isinstance(category_list, str):
                category_list = [category_list]
            requested = set(category_list)
            present = set(all_in_dataset)
            missing = sorted(requested - present)
            if missing:
                print(f"WARNING: {len(missing)} requested categories not found in {self.dataset_id}: {missing}")
            self.available_categories = sorted(requested & present)
        else:
            self.available_categories = all_in_dataset
        # Drop categories used by the benchmark so the distillation train set is disjoint.
        if exclude_categories:
            _excl = set(exclude_categories)
            self.available_categories = [c for c in self.available_categories if c not in _excl]
        if len(self.available_categories) == 0:
            raise ValueError(f"No QuickDraw categories found in: {self.dataset_id}")

    def _make_hf_sample(self, row):
        return {
            "category": row["classname"],
            "sample_id": row.get("sample_id"),
            "svg": row["svg"],
            "clipscore": row.get("clipscore"),
        }

    def _index_hf_dataset_indices(self):
        """Single pass over the `classname` column only — Arrow-native, fast even
        on millions of rows. Returns (dataset, {category: [row_indices]})."""
        loaded = load_dataset(self.dataset_id)
        if hasattr(loaded, "keys"):
            parts = [loaded[k] for k in loaded.keys()]
            dataset = concatenate_datasets(parts) if len(parts) > 1 else parts[0]
        else:
            dataset = loaded

        classnames = dataset["classname"]  # column read; pyarrow-backed
        indices_by_category = {}
        for idx, name in enumerate(classnames):
            indices_by_category.setdefault(name, []).append(idx)
        return dataset, indices_by_category

    def _samples_for_category(self, category):
        """Materialize samples for `category` on demand (and cache them)."""
        if category in self._samples_cache:
            return self._samples_cache[category]
        indices = self._indices_by_category.get(category, [])
        if not indices:
            self._samples_cache[category] = []
            return []
        rows = self._dataset.select(indices)
        samples = []
        for row in rows:
            try:
                samples.append(self._make_hf_sample(row))
            except Exception:
                continue
        samples.sort(key=lambda s: s.get("sample_id") or "")
        self._samples_cache[category] = samples
        return samples

    def get_canvas_size_to_export(self) -> int | None:
        '''
        DrawCommonObjects does not have a reference image nor reference canvas size,
        so we export None. Internal dimensions are used only for rendering/visualization.
        '''
        return None

    def _sample_categories(self, rng):
        max_categories = min(self.num_categories, len(self.available_categories))
        return rng.sample(self.available_categories, max_categories)

    def _pick_fewshot_sample(self, excluded_categories, rng):
        candidate_classes = [
            class_name for class_name in self.available_categories if class_name not in excluded_categories
        ]

        if len(candidate_classes) == 0:
            candidate_classes = list(self.available_categories)

        fewshot_class = rng.choice(candidate_classes)
        class_samples = self._samples_for_category(fewshot_class)
        return class_samples[rng.randrange(len(class_samples))]

    def _sample_random_drawing_from_category(self, category, rng):
        class_samples = self._samples_for_category(category)
        return class_samples[rng.randrange(len(class_samples))]

    def _quickdraw_to_answer_markup(self, strokes):
        path_lines = []
        for stroke in strokes:
            if len(stroke) != 2:
                continue
            x_coords, y_coords = stroke
            if not x_coords or not y_coords:
                continue

            commands = [f"M {int(x_coords[0])} {int(y_coords[0])}"]
            commands.extend(
                f"L {int(x)} {int(y)}" for x, y in zip(x_coords[1:], y_coords[1:])
            )
            path_lines.append(f"<path d=\"{' '.join(commands)}\"/>")

        if len(path_lines) == 0:
            raise ValueError("Could not convert QuickDraw sample to valid path list")

        return "<answer>\n" + "\n".join(path_lines) + "\n</answer>"

    def _build_sample(self, category, drawing):
        return {
            "category": category,
            "sample_id": drawing.get("sample_id"),
            "svg": drawing["svg"],
            "clipscore": drawing.get("clipscore"),
        }

    def create_gt(self, single_sample):
        return single_sample["svg"]

    def create_single_random_sample(self, seed):
        rng = random.Random(seed)
        sampled_categories = self._sample_categories(rng)
        category = rng.choice(sampled_categories)
        sample = self._sample_random_drawing_from_category(category, rng)
        return self._build_sample(category, sample)

    def create_fewshot_payload(self, image_dir: str, seed: int) -> tuple[str, str, str]:
        rng = random.Random(seed)
        sampled_categories = self._sample_categories(rng)
        few_shot_sample = self._pick_fewshot_sample(set(sampled_categories), rng)
        fewshot_query = self.create_user_task(few_shot_sample)
        fewshot_answer = self.create_gt(few_shot_sample)
        return fewshot_query, fewshot_answer, None

    def create_user_preamble(self, single_sample):
        return self.sample_prompt("USER_PREAMBLE", USER_PREAMBLE).format(canvas_size_if_needed="")

    def create_user_task(self, single_sample):
        return DRAW_COMMON_OBJECTS_USER_TASK.format(class_name=single_sample["category"])

    def create_grid_image(self, single_sample):
        return None

    def visualize_gt_highlighted_with_input(self, raw_data):
        input_img = self.create_grid_image(raw_data)
        gt_as_str = self.create_gt(raw_data)
        return render(
            gt_as_str,
            background=input_img,
            width=self.width,
            height=self.height,
            rgb_strokes=["rgb(0, 255, 0)"],
            auto_center=True,
        )

    def create_dataset_split(self, seed, splits=["train", "test", "validation"], num_samples=None):
        # DrawCommonObjects uses test_samples_per_category, train_samples_per_category,
        # and num_categories from the instance; ignores num_samples to avoid mismatches.
        rng = random.Random(seed)
        needed = self.train_samples_per_category + self.test_samples_per_category

        candidate_categories = list(self.available_categories)
        rng.shuffle(candidate_categories)

        chosen_categories = []
        per_category_selection = {}
        max_available = 0

        for category in candidate_categories:
            n_available = len(self._indices_by_category.get(category, []))
            if n_available > max_available:
                max_available = n_available
            if len(chosen_categories) >= self.num_categories:
                continue  # keep iterating only to track max_available accurately
            if n_available < needed:
                continue
            class_samples = self._samples_for_category(category)
            if len(class_samples) < needed:
                continue  # safety net if some rows fail _make_hf_sample
            selected = rng.sample(class_samples, needed) if needed > 0 else []
            chosen_categories.append(category)
            per_category_selection[category] = selected

        if len(chosen_categories) < self.num_categories:
            print(
                f"WARNING: requested num_categories={self.num_categories}, but only "
                f"{len(chosen_categories)} class(es) have >= {needed} samples "
                f"(train_samples_per_category={self.train_samples_per_category} + "
                f"test_samples_per_category={self.test_samples_per_category}).\n"
                f"         => The largest class in {self.dataset_id} has {max_available} "
                f"samples.\n"
                f"         => Exporting only {len(chosen_categories)} class(es) instead "
                f"of {self.num_categories}. The exported dataset will contain "
                f"{len(chosen_categories) * self.train_samples_per_category} train and "
                f"{len(chosen_categories) * self.test_samples_per_category} test samples.\n"
                f"         => To get more classes, lower train_samples_per_category and/or "
                f"test_samples_per_category so that their sum is <= {max_available}."
            )

        train_samples, test_samples = [], []
        for category, selected in per_category_selection.items():
            train_part = selected[: self.train_samples_per_category]
            test_part = selected[self.train_samples_per_category : self.train_samples_per_category + self.test_samples_per_category]
            train_samples.extend(self._build_sample(category, s) for s in train_part)
            test_samples.extend(self._build_sample(category, s) for s in test_part)

        rng.shuffle(train_samples)
        rng.shuffle(test_samples)

        dataset = {split: [] for split in splits}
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
        return list(self._all_dataset_classes)

    def getSaveName(self) -> str:
        return self.task_name


class DrawCommonObjectsCompletion(DrawCommonObjects):
    """Sketch-completion variant of DrawCommonObjects.

    Same dataset loading, lazy indexing, train/test split and category-list logic
    as the parent class — only the per-sample content changes: a deterministic
    half of each sample's paths is rendered as the input partial sketch and the
    other half becomes the GT to predict. Uses SKETCH_COMPLETION_USER_TASK as the
    prompt and exports a canvas size (since the model now sees a reference image).
    """

    def __init__(
        self,
        height,
        width,
        origin,
        task_name="draw_common_objects_completion",
        test_samples_per_category=10,
        num_categories=50,
        train_samples_per_category=0,
        dataset_id="sketchingsquad/QuickdrawHDexamples",
        category_list=None,
        partial_fraction=0.5,
    ):
        # partial_fraction must exist before super().__init__ in case anything in
        # the parent chain triggers a call to _build_sample.
        self.partial_fraction = partial_fraction
        super().__init__(
            height=height,
            width=width,
            origin=origin,
            task_name=task_name,
            test_samples_per_category=test_samples_per_category,
            num_categories=num_categories,
            train_samples_per_category=train_samples_per_category,
            dataset_id=dataset_id,
            category_list=category_list,
        )

    @staticmethod
    def _wrap_in_answer(svg: str) -> str:
        s = svg.strip()
        if s.startswith("<answer>"):
            return s
        return f"<answer>{s}</answer>"

    def _split_paths(self, full_paths, sample_id):
        # Deterministic per-sample shuffle so partial/GT are stable across runs.
        rng = random.Random(f"{sample_id}")
        indices = list(range(len(full_paths)))
        rng.shuffle(indices)
        n_input = max(1, int(round(len(full_paths) * self.partial_fraction)))
        n_input = min(n_input, len(full_paths) - 1)  # leave at least one path as GT
        input_idx = sorted(indices[:n_input])
        target_idx = sorted(indices[n_input:])
        return [full_paths[i] for i in input_idx], [full_paths[i] for i in target_idx]

    def _make_hf_sample(self, row):
        # Parse + split here so samples with < 2 paths (which would yield an empty
        # partial render) are dropped at materialization time. _samples_for_category
        # wraps this in try/except, so raising = the sample is skipped silently.
        svg = row["svg"]
        full_paths, _ = parse_markup(self._wrap_in_answer(svg))
        if not full_paths or len(full_paths) < 2:
            raise ValueError(
                f"Sample has only {len(full_paths) if full_paths else 0} path(s); "
                f"need at least 2 to split into partial + GT"
            )
        sample_id = row.get("sample_id") or ""
        input_paths, target_paths = self._split_paths(full_paths, sample_id)
        return {
            "category": row["classname"],
            "sample_id": row.get("sample_id"),
            "svg": svg,
            "clipscore": row.get("clipscore"),
            "input_paths": input_paths,
            "target_paths": target_paths,
        }

    def _build_sample(self, category, drawing):
        # Passthrough: input_paths / target_paths are already on the materialized
        # sample (set by _make_hf_sample above).
        return {
            "category": category,
            "sample_id": drawing.get("sample_id"),
            "svg": drawing["svg"],
            "input_paths": drawing["input_paths"],
            "target_paths": drawing["target_paths"],
            "clipscore": drawing.get("clipscore"),
        }

    def create_gt(self, single_sample):
        target_paths = single_sample.get("target_paths") or []
        if not target_paths:
            # Defensive fallback (e.g. fewshot path that hasn't been built).
            return single_sample["svg"]
        lines = [f"<path d=\"{' '.join(cmd)}\"/>" for cmd in target_paths]
        return "<answer>\n" + "\n".join(lines) + "\n</answer>"

    def create_grid_image(self, single_sample):
        input_paths = single_sample.get("input_paths") or []
        if not input_paths:
            return None
        partial_answer = "<answer>\n" + "\n".join(
            f"<path d=\"{' '.join(cmd)}\"/>" for cmd in input_paths
        ) + "\n</answer>"
        return render(
            partial_answer,
            width=self.width,
            height=self.height,
            rgb_strokes=["black"],
            stroke_width=5,
            linecap="round",
            auto_center=False,
        )

    def create_user_task(self, single_sample):
        return SKETCH_COMPLETION_USER_TASK.format(class_name=single_sample["category"])

    def create_user_preamble(self, single_sample):
        return self.sample_prompt("USER_PREAMBLE", USER_PREAMBLE).format(canvas_size_if_needed=f"Canvas size: {self.width}x{self.height}. ")

    def get_canvas_size_to_export(self) -> int | None:
        # Unlike DrawCommonObjects, this variant exposes a partial reference
        # image so we export its canvas size.
        return self.width

    def create_fewshot_payload(self, image_dir: str, seed: int) -> tuple[str, str, str]:
        rng = random.Random(seed)
        sampled_categories = self._sample_categories(rng)
        # _make_hf_sample already populates input_paths / target_paths on the
        # materialized sample, so the fewshot sample is ready to use as-is.
        fewshot_sample = self._pick_fewshot_sample(set(sampled_categories), rng)
        fewshot_query = self.create_user_task(fewshot_sample)
        fewshot_answer = self.create_gt(fewshot_sample)
        fewshot_img = self.create_grid_image(fewshot_sample)
        if fewshot_img is None:
            return fewshot_query, fewshot_answer, None
        fewshot_image_path = os.path.join(image_dir, "fewshot_example.png")
        fewshot_img.save(fewshot_image_path)
        return fewshot_query, fewshot_answer, fewshot_image_path

    def visualize_gt_highlighted_with_input(self, raw_data):
        input_img = self.create_grid_image(raw_data)
        gt_as_str = self.create_gt(raw_data)
        return render(
            gt_as_str,
            background=input_img,
            width=self.width,
            height=self.height,
            rgb_strokes=["rgb(0, 255, 0)"],
            auto_center=False,
        )
