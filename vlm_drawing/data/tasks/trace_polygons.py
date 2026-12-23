import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageColor
from tqdm import tqdm
from shapely.geometry import Polygon
from vlm_drawing.data.dataset_utils import SketchBenchmarkSample, SketchBenchmark, generate_polygon_vertices, generate_ellipse, split_seed
from vlm_drawing.data.prompts import TRACE_POLYGON_USER_TASK
from vlm_drawing.utils import render

###################################
###### DOC TO ALL THE TESTED FORMAT
###################################
# FORMAT A: no thinking tags, single <path d="..."/> tag with all commands.
###################################

class TracePolygon(SketchBenchmark):
    '''
    Task: Trace 1-2 closed polygons
    '''
    def __init__(self, height, width, origin, min_sides=3, max_sides=8):
        super().__init__(height=height, width=width, origin=origin)
        self.scoring_fn = "gt_compare_with_bg"
        self.is_random_center = True # True if we want random center
        self.min_sides = min_sides
        self.max_sides = max_sides
                
    ##### ANSWERS ######
    _SHAPE_NAMES = {3: "triangle", 4: "quadrilateral", 5: "pentagon", 6: "hexagon",
                    7: "heptagon", 8: "octagon"}

    def _shape_phrase(self, n_corners):
        # generate_ellipse emits a fixed 50-point ring, so a high vertex count is
        # an ellipse, not a 50-gon — and ellipses are the majority of shapes here.
        if n_corners >= 20:
            return "an ellipse"
        name = self._SHAPE_NAMES.get(n_corners)
        return f"a {name}" if name else f"a {n_corners}-corner shape"

    _COUNT_WORDS = ("", "", "two", "three", "four", "five", "six")

    def _shape_desc(self, counts):
        """'a triangle and a hexagon' / 'two ellipses' — group repeats so the
        derivation never reads 'an ellipse and an ellipse'."""
        from collections import Counter
        parts = []
        for n_corners, k in Counter(counts).items():
            phrase = self._shape_phrase(n_corners)
            if k == 1:
                parts.append(phrase)
            else:
                noun = phrase.split(" ", 1)[1]
                word = self._COUNT_WORDS[k] if k < len(self._COUNT_WORDS) else str(k)
                parts.append(f"{word} {noun}s")
        if len(parts) == 1:
            return parts[0]
        return ", ".join(parts[:-1]) + " and " + parts[-1]

    def create_reasoning(self, single_sample) -> str:
        """Derivation for the v3 targets: how many closed shapes are in the image
        and how many corners each has — the read-grounding this task actually
        fails at (dropped/added vertices)."""
        tmpl = self.sample_reasoning("TRACE_POLYGON_REASONING")
        if not tmpl:
            return ""
        shapes = [list(v) for v in single_sample]
        counts = [len(v) for v in shapes]
        starts = ", ".join(f"({int(round(v[0][0]))}, {int(round(v[0][1]))})" for v in shapes)
        return tmpl.format(
            n_shapes=len(shapes),
            shape_word="shape" if len(shapes) == 1 else "shapes",
            is_are="is" if len(shapes) == 1 else "are",
            shape_desc=self._shape_desc(counts),
            corner_total=sum(counts),
            polyline_word="polyline" if len(shapes) == 1 else "polylines",
            starts=starts,
        )

    def create_gt(self, single_sample):
        all_shape_paths = []
        for shape_vertices in single_sample:
            first_point = f"M {int(shape_vertices[0][0])} {int(shape_vertices[0][1])}"
            list_of_commands_as_str = [first_point]
            
            num_edges = len(shape_vertices)
            for i in range(1, num_edges+1):
                next_move = f"L {int(shape_vertices[i%len(shape_vertices)][0])} {int(shape_vertices[i%len(shape_vertices)][1])}"
                list_of_commands_as_str.append(next_move)
            
            shape_svg = f"<path d=\"{' '.join(list_of_commands_as_str)}\"/>"
            all_shape_paths.append(shape_svg)
        
        newline = '\n'
        final_answer = f"<answer>\n{newline.join(all_shape_paths)}\n</answer>"
        return final_answer

    ###### EXAMPLES FOR FEW SHOT LEARNING ######
    def create_single_random_sample(self, seed):
        # return random data sample of form [(x0, y0), (x1, y1)]
        rng = np.random.default_rng(seed)
        sample = self.generate_target_points(rng)
        return sample

    def create_fewshot_payload(self, image_dir: str, seed: int) -> tuple[str, str, str]:
        few_shot_sample = self.create_single_random_sample(seed)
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

    def generate_target_points(self, rng):
        """
        Generate points that form a clear, visible shape
        Uses an rng object passed in
        """
        
        num_shapes = rng.choice([1, 2])        
        shape_types = rng.choice(["polygon", "ellipse"], num_shapes, replace=True)
        
        MARGIN=self.margin
        center_margin = min(self.width, self.height)//4 # provide a buffer for circle center

        all_shape_vertices = []
        circle_centers = []
        circle_radii = []
        
        should_overlap = rng.choice([True, False]) and num_shapes != 1
        if num_shapes == 1: # one shape or non-overlapping shapes
            for _ in range(num_shapes):
                curr_center = rng.integers(low=(center_margin, center_margin), high=(self.width - center_margin, self.height - center_margin), size=(2,))
                max_radius = min(curr_center[0] - MARGIN, curr_center[1] - MARGIN, self.width-curr_center[0]-MARGIN, self.height-curr_center[1]-MARGIN)
                min_radius = max(max_radius * 0.5, MARGIN)
                radius = rng.uniform(min_radius, max_radius)
                circle_centers.append(curr_center)
                circle_radii.append(radius)
        else:
            if not should_overlap:
                larger_radius = rng.integers(low=(min(self.width, self.height)-2*MARGIN)//8, high=(min(self.width, self.height)-2*MARGIN)//6) 
                scale_factor = rng.uniform(low=0.5, high=1.0)
                smaller_radius = (larger_radius * scale_factor)
                large_circle_margins = larger_radius + 2*smaller_radius + MARGIN # distance required between larger circle's center and canvas margins
                random_center_larger_circle = rng.integers(low=(large_circle_margins, large_circle_margins), high=(self.width-large_circle_margins, self.height-large_circle_margins), size=(2,)) 
                random_angle = rng.uniform(0, 2*np.pi)
                jitter = rng.uniform(1, 1.5)
                random_center_smaller_circle = random_center_larger_circle + ((larger_radius+smaller_radius) * jitter *np.array([np.cos(random_angle), np.sin(random_angle)])) # sample random point on circumference of larger circle
                
                min_x = MARGIN + smaller_radius
                max_x = self.width - MARGIN - smaller_radius
                min_y = MARGIN + smaller_radius
                max_y = self.height - MARGIN - smaller_radius

                random_center_smaller_circle = np.array([
                    np.clip(random_center_smaller_circle[0], min_x, max_x),
                    np.clip(random_center_smaller_circle[1], min_y, max_y),
                ])
                
                circle_centers.extend([random_center_larger_circle, random_center_smaller_circle])
                circle_radii.extend([larger_radius, smaller_radius])
            else:
                larger_radius = rng.integers(low=(min(self.width, self.height)-2*MARGIN)//6, high=(min(self.width, self.height)-2*MARGIN)//4) 
                scale_factor = rng.uniform(low=0.5, high=1.0)
                smaller_radius = (larger_radius * scale_factor)
                large_circle_margins = larger_radius + smaller_radius + MARGIN # distance required between larger circle's center and canvas margins
                random_center_larger_circle = rng.integers(low=(large_circle_margins, large_circle_margins), high=(self.width-large_circle_margins, self.height-large_circle_margins), size=(2,)) 
                random_angle = rng.uniform(0, 2*np.pi)
                random_center_smaller_circle = random_center_larger_circle + (larger_radius * np.array([np.cos(random_angle), np.sin(random_angle)])) # sample random point on circumference of larger circle
                
                circle_centers.extend([random_center_larger_circle, random_center_smaller_circle])
                circle_radii.extend([larger_radius, smaller_radius])
                
            
        for curr_shape, curr_center, curr_radius in zip(shape_types, circle_centers, circle_radii):
            if curr_shape == "polygon":
                number_sides = rng.integers(low=self.min_sides, high=self.max_sides, endpoint=True)
                polygon_vertices = generate_polygon_vertices(rng, curr_radius, curr_center, number_sides, self.width, self.height, MARGIN)
                all_shape_vertices.append(polygon_vertices)
            elif curr_shape == "ellipse":
                radius_x = curr_radius
                radius_y = curr_radius
                radius_to_scale_down = rng.choice(["x", "y"])
                scale_factor = rng.choice([1, 0.75, 0.5])
                if radius_to_scale_down == "x":
                    radius_x = radius_x * scale_factor
                else:
                    radius_y = radius_y * scale_factor
                ellipse_vertices = generate_ellipse(curr_center, radius_x, radius_y)
                all_shape_vertices.append(ellipse_vertices)
            else:
                raise Exception("Not valid shape") 
            
        # check overlap
        min_overlap = 0.25
        if should_overlap:
            shape_0 = all_shape_vertices[0] # larger
            shape_1 = all_shape_vertices[1] # smaller
            overlap = Polygon(shape_0).intersection(Polygon(shape_1)).area / min(Polygon(shape_0).area, Polygon(shape_1).area)
            while (overlap < min_overlap):
                smaller_radius = circle_radii[1]
                translation = (circle_centers[0] - circle_centers[1])/np.linalg.norm(circle_centers[0] - circle_centers[1]) * 2 # move smaller shape towards larger 
                circle_centers[1] = circle_centers[1] + translation
                shape_1 = shape_1 + translation
                all_shape_vertices[1] = shape_1 # re-write smaller polygon location
                overlap = Polygon(shape_0).intersection(Polygon(shape_1)).area / min(Polygon(shape_0).area, Polygon(shape_1).area)
                
        return all_shape_vertices

    ##### USER PROMPTS ######
    def create_user_task(self, single_sample):
        return self.sample_prompt("TRACE_POLYGON_USER_TASK", TRACE_POLYGON_USER_TASK)

    ##### GRID ######
    def create_grid_image(self, single_sample, verbose=False):
        '''
        Generates a single grid image based on the provided points
        '''
        img = Image.new('RGB', (self.width, self.height), 'white')
        draw = ImageDraw.Draw(img)
        
        if verbose:
            print("getting arguments", self.fill_color, self.line_width)
            print("first point is ", tuple(single_sample[1][0]))
        
        for shape in single_sample:
            num_edges = len(shape)
            for i in range(num_edges):
                draw.line([tuple(shape[i]), tuple(shape[(i + 1)%len(shape)])], fill=self.fill_color, width=self.line_width)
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
                sample = self.generate_target_points(rng)
                dataset[split_name].append(sample)
        return dataset

    def getSaveName(self) -> str:
        return f"trace_polygon_{'randomCenter' if self.is_random_center else 'centered'}"