import json
import os
import numpy as np
from PIL import Image, ImageDraw, ImageColor
from tqdm import tqdm

from vlm_drawing.data.dataset_utils import SketchBenchmarkSample, SketchBenchmark
from vlm_drawing.data.tasks.shape_arrangements import get_article
from vlm_drawing.data.prompts import TEXT_ONLY_DRAW_SEQUENCE, TEXT_ONLY_DRAW_SEQUENCE_CLASS, TEXT_ONLY_DRAW_SEQUENCE_ORDERED, TEXT_ONLY_DRAW_SEQUENCE_ORDERED_CLASS, TEXT_ONLY_INSCRIBE_IN_CIRCLE, TEXT_ONLY_INSCRIBE_IN_CIRCLE_CLASS, TEXT_ONLY_NESTED_SHAPES, TEXT_ONLY_NESTED_SHAPES_CLASS
from vlm_drawing.utils import render
import textwrap


FEWSHOT_PEN = {
    "prompt": "Draw a row of 3 triangles in decreasing size order from left to right. Draw using SVG polylines.",
    "gt": """
        <answer>
            <path d="M 14 161 L 17 156 L 20 150 L 22 144 L 23 140 L 26 133 L 28 127 L 30 122 L 31 118 L 33 113 L 34 109 L 35 104 L 37 100 L 38 96 L 40 92 L 42 88 L 44 84 L 47 80 L 52 87 L 54 91 L 57 97 L 60 101 L 62 107 L 64 112 L 67 118 L 69 122 L 72 125 L 74 130 L 76 134 L 77 138 L 79 142 L 81 147 L 82 151 L 84 155 L 85 159 L 79 160 L 71 160 L 67 160 L 62 160 L 58 161 L 54 161 L 49 161 L 44 160 L 40 160 L 36 160 L 32 160 L 27 161 L 23 161 L 19 161 L 15 161"/>
            <path d="M 100 157 L 101 152 L 103 146 L 104 140 L 106 134 L 107 130 L 109 126 L 110 122 L 112 118 L 113 114 L 114 110 L 114 106 L 117 109 L 119 113 L 122 116 L 124 120 L 126 124 L 128 128 L 131 133 L 133 137 L 134 141 L 136 145 L 137 149 L 139 153 L 135 156 L 131 156 L 127 155 L 123 155 L 119 155 L 115 155 L 111 155 L 107 155 L 103 155 L 99 156"/>
            <path d="M 159 154 L 160 150 L 161 144 L 163 139 L 164 135 L 164 131 L 165 127 L 166 123 L 170 125 L 173 128 L 176 132 L 179 135 L 182 139 L 185 142 L 187 146 L 190 149 L 186 151 L 182 151 L 178 151 L 174 151 L 170 152 L 166 152 L 162 152"/>
        </answer>
    """
}


FEWSHOT = {
    "prompt": "Draw a row of 3 triangles in decreasing size order from left to right. Draw using SVG polylines.",
    "gt": textwrap.dedent("""\
        <answer>
          <path d="M 15 169 L 43 87 L 75 169 L 15 169"/>
          <path d="M 99 169 L 122 105 L 155 169 L 99 169"/>
          <path d="M 183 169 L 199 119 L 223 169 L 183 169"/>
        </answer>""")
}



class TextInstructedShapes(SketchBenchmark):
    '''
    Sketching task: given only text-based instructions and a blank canvas, draw the shape configurations
    
    Note: no ground truths for now
    '''
    
    def __init__(self, height, width, origin, test_tail_extra=0):
        super().__init__(height=height, width=width, origin=origin)
        self.test_tail_extra = test_tail_extra
        self.scoring_fn = "VLM_as_judge"
        self.shapes = ["circle", "square", "triangle", "pentagon", "hexagon", "octagon"]
        self.locations = ["top right corner", "bottom right corner", "top left corner", "bottom left corner", "center"]
        self.arrangements = ["above", "below", "to the left of", "to the right of"]
        self.row_or_column = ["row", "column"]
        self.increasing_or_decreasing = ["increasing", "decreasing"]
        self.counts = [3, 4, 5, 6]

        # Keep the hardcoded few-shot prompt/answer out of the evaluation set.
        unfiltered_dataset = (
            self.get_shape_sequence_prompts()
            + self.get_ordered_shape_sequence_prompts()
            + self.get_inscribe_shape_in_circle_prompts()
            + self.get_nested_shape_prompts()
        )
        self.dataset = [
            sample
            for sample in unfiltered_dataset
            if self.create_user_task(sample).strip() != FEWSHOT["prompt"].strip()
        ]

    # def get_simple_polygon_prompts(self):
    #     '''
    #     Returns a list of samples for the single polygon prompt
    #     Single samples are tuples of the form (prompt_template, class_template, args) where the prompt_template can be formatted with the args (same args used for formatting class text)
    #     '''
    #     prompts = []
    #     for shape in self.shapes:
    #         for location in self.locations:
    #             prompts.append((TEXT_ONLY_DRAW_POLYGON, TEXT_ONLY_DRAW_POLYGON_CLASS, {"article": get_article(shape), "shape": shape, "location": location}))
    #     return prompts
    
    def get_shape_sequence_prompts(self):
        prompts = []
        for orientation in self.row_or_column:
            for count in self.counts:
                for shape in self.shapes:
                    prompts.append((TEXT_ONLY_DRAW_SEQUENCE, TEXT_ONLY_DRAW_SEQUENCE_CLASS, {"shape": shape, "count": count, "row_or_column": orientation}))
        return prompts
    
    def get_ordered_shape_sequence_prompts(self):
        prompts = []
        for orientation in self.row_or_column:
            for count in self.counts:
                for shape in self.shapes:
                    for order in self.increasing_or_decreasing:
                        possible_directions = ["from left to right", "from right to left"] if orientation == "row" else ["from top to bottom", "from bottom to top"]
                        for direction in possible_directions:
                            prompts.append((TEXT_ONLY_DRAW_SEQUENCE_ORDERED, TEXT_ONLY_DRAW_SEQUENCE_ORDERED_CLASS, 
                                            {"shape": shape, "count": count, "row_or_column": orientation, "increasing_or_decreasing": order, "direction": direction}))
        return prompts

    def get_inscribe_shape_in_circle_prompts(self):
        prompts = []
        for shape in self.shapes:
            if shape == "circle":
                pass
            for location in self.locations:
                prompts.append((TEXT_ONLY_INSCRIBE_IN_CIRCLE, TEXT_ONLY_INSCRIBE_IN_CIRCLE_CLASS, {"article": get_article(shape), "inscribed_shape": shape, "location": location}))
        return prompts

    def get_nested_shape_prompts(self):
        prompts = []
        for shape_1 in self.shapes:
            for shape_2 in self.shapes:
                prompts.append((TEXT_ONLY_NESTED_SHAPES, TEXT_ONLY_NESTED_SHAPES_CLASS, {"article_inside": get_article(shape_1), "inside_shape": shape_1, "article_outside": get_article(shape_2), "outside_shape": shape_2}))
        return prompts
    
    # def get_shape_arrangement_prompts(self):
    #     prompts = []
    #     for shape_1 in self.shapes:
    #         for shape_2 in self.shapes:
    #             for preposition in self.arrangements:
    #                 prompts.append((TEXT_ONLY_SHAPE_ARRANGEMENT, TEXT_ONLY_SHAPE_ARRANGEMENT_CLASS, {"article_1": get_article(shape_1), "shape_1": shape_1, "article_2": get_article(shape_2), "shape_2": shape_2, "preposition": preposition}))
    #     return prompts
    
    def create_user_task(self, single_sample):
        user_prompt, vllm_judge_text, formatting_dict = single_sample
        return user_prompt.format(**formatting_dict)
    
    def rng_sample_random_arrangement(self, rng):
        random_sample_index = rng.integers(low=0, high=len(self.dataset))
        return self.dataset[random_sample_index]
    
    def create_single_random_sample(self, seed):
        rng = np.random.default_rng(seed)
        sample = self.rng_sample_random_arrangement(rng)
        return sample

    def create_fewshot_payload(self, image_dir: str, seed: int) -> tuple[str, str, str]:
        fewshot_query = FEWSHOT["prompt"].strip()
        fewshot_answer = FEWSHOT["gt"].strip()
        return fewshot_query, fewshot_answer, None
    
    def visualize_gt_highlighted_with_input(self, raw_data):
        '''''
        Returns blank canvas; gt not implemented for this eval dataset
        '''''
        img = Image.new('RGB', (self.width, self.height), 'white')
        return img
    
    def create_grid_image(self, single_sample, verbose=False):
        '''''
        Returns blank canvas
        '''''
        return None
    def create_gt(self, single_sample):
        return "Ground Truth Not Implemented"
    
    def get_class_name(self, single_sample) -> str:
        user_prompt, vllm_judge_text, formatting_dict = single_sample
        return vllm_judge_text.format(**formatting_dict).capitalize()
    
    def create_dataset_split(self, seed, splits=["test"], num_samples=[10]):
        """Split policy: `test` always takes the head of the seeded permutation (so the
        benchmark test set is identical whether or not a train split is requested), and
        `train`/`validation` take disjoint slices AFTER it -- no leakage with the benchmark.
        `test_tail_extra` additionally appends the LAST n samples of the permutation to
        `test`, so the benchmark test set can grow without shifting (or leaking into) the
        train slice that sits right after the head."""
        rng = np.random.default_rng(seed)
        shuffled = list(rng.permutation(self.dataset))
        sizes = {s: max(0, int(n)) for s, n in zip(splits, num_samples)}
        n_test, n_train, n_val = sizes.get("test", 0), sizes.get("train", 0), sizes.get("validation", 0)
        n_tail = max(0, int(getattr(self, "test_tail_extra", 0)))
        assert n_test + n_train + n_val + n_tail <= len(shuffled), (
            f"split sizes overlap: test {n_test} + train {n_train} + val {n_val} "
            f"+ test_tail_extra {n_tail} > pool {len(shuffled)}")
        out = {
            "test": shuffled[:n_test] + (shuffled[len(shuffled) - n_tail:] if n_tail else []),
            "train": shuffled[n_test:n_test + n_train],
            "validation": shuffled[n_test + n_train:n_test + n_train + n_val],
        }
        return {s: out.get(s, []) for s in splits}
    
    def getSaveName(self) -> str:
        return f"text_instructed_shapes"
