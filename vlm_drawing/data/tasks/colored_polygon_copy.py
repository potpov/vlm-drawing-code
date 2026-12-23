import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageColor
from tqdm import tqdm

from vlm_drawing.data.dataset_utils import SketchBenchmarkSample, SketchBenchmark, generate_random_polygons, split_seed
from vlm_drawing.data.prompts import COLORED_POLYGON_COPY_USER_TASK
from vlm_drawing.utils import render

###################################
###### DOC TO ALL THE TESTED FORMAT
###################################
# FORMAT A: no thinking tags, single <path d="..."/> tag with all commands.
###################################

class ColoredPolygonCopy(SketchBenchmark):
    '''
    Task: partial copying of polygons based on a target color to copy or to avoid
    '''
    def __init__(self, height, width, origin, min_sides=3, max_sides=8):
        super().__init__(height=height, width=width, origin=origin)
        self.scoring_fn = "gt_compare_with_bg"
        self.is_random_center = True
        self.min_sides = min_sides
        self.max_sides = max_sides
        self.color_palette = ["red", "blue", "yellow", "green", "brown", "grey", "orange", "black"]
        
    ##### ANSWERS ######
    _ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth",
                 "seventh", "eighth", "ninth", "tenth")

    @classmethod
    def _ordinal(cls, i):
        return cls._ORDINALS[i] if i < len(cls._ORDINALS) else f"{i + 1}th"

    def _colored_reasoning(self, colormap, target_color, are_or_are_not,
                           item_word, describe):
        """Shared derivation for the two colour-selection tasks.

        Names every item's colour BEFORE the selection, which is the read
        grounding these tasks lack: the GT is stroke-only, so nothing in the
        target ever says which curve/side was which colour.
        """
        tmpl = self.sample_reasoning("COLORED_COPY_REASONING")
        if not tmpl:
            return ""
        keep = [i for i, c in enumerate(colormap)
                if ((c == target_color) if are_or_are_not else (c != target_color))]
        n = len(colormap)
        return tmpl.format(
            n_items=n,
            is_are="is" if n == 1 else "are",
            polyline_word="polyline" if len(keep) == 1 else "polylines",
            item_word=item_word if n == 1 else item_word + "s",
            color_csv=", ".join(str(c) for c in colormap),
            polarity="are" if are_or_are_not else "are not",
            target_color=target_color,
            n_selected=len(keep),
            selected_ordinals=(", ".join(f"the {self._ordinal(i)}" for i in keep)
                               if keep else "none of them"),
            selected_desc=(", ".join(describe(i) for i in keep)
                           if keep else "none of them"),
        )

    def create_reasoning(self, single_sample):
        vertices = single_sample["vertices"]
        n = len(vertices)

        def describe(i):
            a, b = vertices[i], vertices[(i + 1) % n]
            return f"({int(a[0])}, {int(a[1])})->({int(b[0])}, {int(b[1])})"

        return self._colored_reasoning(
            single_sample["colormap"], single_sample["target_color"],
            single_sample["are_or_are_not"], "side", describe)

    def create_gt(self, single_sample):
        colormap = single_sample["colormap"]
        vertices = single_sample["vertices"]
        are_or_are_not = single_sample["are_or_are_not"]
        target_color = single_sample["target_color"]
        
        svg_paths = []
        traced_previous = False
        current_path = ""
        
        assert len(vertices) >= 3, "Too few vertices specified" # there should be at least 3 vertices
        
        for i in range(len(vertices)):
            current_vertex = vertices[i]
            next_vertex = vertices[(i+1)%len(vertices)]
            trace_current = (colormap[i] == target_color) if are_or_are_not else (colormap[i] != target_color)
            if trace_current and traced_previous:
                current_path += f" L {round(next_vertex[0])} {round(next_vertex[1])}"
            elif (trace_current and not traced_previous):
                if (current_path!=""):
                    svg_paths.append(f'<path d="{current_path}"/>')
                    current_path = ""
                current_path = f"M {round(current_vertex[0])} {round(current_vertex[1])} L {round(next_vertex[0])} {round(next_vertex[1])}"
            traced_previous = trace_current
        
        if current_path:
            svg_paths.append(f'<path d="{current_path}"/>')
            
        assert len(svg_paths)>=1, "Expected to have at least 1 path in ground truth"
        return '<answer>\n' + '\n'.join(svg_paths) + '\n</answer>'
    
    ###### EXAMPLES FOR FEW SHOT LEARNING ######
    def create_single_random_sample(self, seed):
        # return random data sample as a map with the following key-value pairs: 
        # 1. vertices: [(x0, y0), (x1, y1), ...] <- length is the number of vertices
        # 2. colormap: [] <- should have same number elements as (1)
        # 3. are_or_are_not: true/false (true means we copy colors that match, false means we copy colors that don't match)
        # 4. target_color: the color to target
        rng = np.random.default_rng(seed)
        samples = self.generate_target_points(rng)
        
        return samples

    def create_fewshot_payload(self, image_dir: str, seed: int) -> tuple[str, str, str]:
        few_shot_sample = self.create_single_random_sample(seed)
        fewshot_query = self.create_user_task(few_shot_sample)
        fewshot_answer = self.create_gt(few_shot_sample)
        fewshot_img = self.create_grid_image(few_shot_sample)
        fewshot_image_path = os.path.join(image_dir, "fewshot_example.png")
        fewshot_img.save(fewshot_image_path)
        return fewshot_query, fewshot_answer, fewshot_image_path

    def visualize_gt_highlighted_with_input(self, raw_data):
        input_shape = self.create_grid_image(raw_data)
        gt_as_str = self.create_gt(raw_data)
        drawing = render(gt_as_str, background=input_shape, width=self.width, height=self.height, rgb_strokes=["rgb(0, 255, 0)"])
        return drawing
    
    def generate_target_points(self, rng):
        """
        Generate points that form a clear, visible shape
        Uses an rng object passed in
        
        return random data sample as a map with the following key-value pairs: 
        1. vertices: [(x0, y0), (x1, y1), ...] <- length is the number of vertices
        2. colormap: [] <- should have same number elements as (1)
        3. are_or_are_not: true/false (true means we copy colors that match, false means we copy colors that don't match)
        """
        
        # sample are_or_are_not for whether we traice colors that match or colors that don't match
        are_or_are_not = rng.choice([True, False])
        
        vertices = generate_random_polygons(rng, self.width, self.height, self.margin, self.min_sides, self.max_sides, self.is_random_center)
        number_of_sides = vertices.shape[0]
        
        # produce a color mapping
        color_indices = np.arange(0, len(self.color_palette))
        target_color_idx = rng.integers(low=0, high=len(self.color_palette))
        target_color = self.color_palette[target_color_idx]
        non_target_color_indices = color_indices[color_indices!=target_color_idx]
        
        # we want at least 1 side to be the target color and at least 1 side to not be the target color
        num_sides_to_match_target_color = rng.integers(low=1, high=number_of_sides-1, endpoint=True)
        sides_to_match_target_color = rng.choice(np.arange(0, number_of_sides), num_sides_to_match_target_color, replace=False)
        
        color_assignments = []
        for side_number in range(number_of_sides):
            
            if side_number in sides_to_match_target_color:
                next_color = target_color
            else:
                random_non_target_color_index = rng.choice(non_target_color_indices)
                next_color = self.color_palette[random_non_target_color_index]
                
            assert next_color in self.color_palette, "Not a valid color in the palette"
            color_assignments.append(next_color)
        
        assert len(color_assignments) == vertices.shape[0], "Unexpected number of color assignments"
        assert target_color in color_assignments, "Expected target color to be present in the color assignments"
        
        return {"colormap": color_assignments, "vertices": vertices, "are_or_are_not": are_or_are_not, "target_color": target_color}
        

    ##### USER PROMPTS ######
    def create_user_task(self, single_sample):
        return self.sample_prompt("COLORED_POLYGON_COPY_USER_TASK", COLORED_POLYGON_COPY_USER_TASK).format(are_or_are_not = "are" if single_sample["are_or_are_not"] else "are not", color=single_sample["target_color"])

    ##### GRID ######
    def create_grid_image(self, single_sample, verbose=False):
        '''
        Generates a single grid image based on the provided points
        '''
        img = Image.new('RGB', (self.width, self.height), 'white')
        draw = ImageDraw.Draw(img)
        
        if verbose:
            print("getting arguments", self.fill_color, self.line_width)
            print("first point is ", tuple(single_sample["vertices"][0]))
    
        vertices = single_sample["vertices"]
        color_assignments = single_sample["colormap"]
        
        n = len(vertices)
        for i in range(n):
            draw.line([tuple(vertices[i]), tuple(vertices[(i + 1)%n])], fill=color_assignments[i], width=self.line_width)
        return img
    
    def create_dataset_split(self, seed, splits=["test", "validation"], num_samples=[10, 10]):
        '''
        For each split in splits, create a list samples p1, p2, ... that can be passed into create_grid_image
        e.g. {"test": [p1, p2, ...], "validation": [p1, p2, ...]}

        Each split uses its own RNG seeded with split_seed(seed, split_name) so train/val/test
        draw from disjoint streams even when generated with the same base `seed`.
        '''

        assert(len(splits) == len(num_samples))

        dataset = {split: [] for split in splits}

        for split_name, count in zip(splits, num_samples):
            rng = np.random.default_rng(split_seed(seed, split_name))
            for _ in range(count):
                points = self.generate_target_points(rng)
                dataset[split_name].append(points)
        return dataset

    def getSaveName(self) -> str:
        return f"colored_polygon_copy"