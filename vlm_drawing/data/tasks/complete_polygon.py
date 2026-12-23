import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageColor
from tqdm import tqdm

from vlm_drawing.data.dataset_utils import SketchBenchmarkSample, SketchBenchmark, generate_random_polygons
from vlm_drawing.data.prompts import COMPLETE_POLYGON_USER_TASK
from vlm_drawing.utils import render

###################################
###### DOC TO ALL THE TESTED FORMAT
###################################
# FORMAT A: no thinking tags, single <path d="..."/> tag with all commands.
###################################

class CompletePolygon(SketchBenchmark):
    '''
    Task: draw a line to close an open polygon
    '''
    def __init__(self, height, width, origin, is_random_center, min_sides=3, max_sides=8):
        super().__init__(height=height, width=width, origin=origin)
        self.scoring_fn = "gt_compare_with_bg"
        self.is_random_center = is_random_center
        self.min_sides = min_sides
        self.max_sides = max_sides
        
    ##### ANSWERS ######
    def create_gt(self, raw_data):
        move_to_last_point = f"M {int(raw_data[-1][0])} {int(raw_data[-1][1])}"
        line_to_first_point = f"L {int(raw_data[0][0])} {int(raw_data[0][1])}"
        final_answer = f"<answer>\n<path d=\"{move_to_last_point} {line_to_first_point}\"/>\n</answer>"
        return final_answer

    ###### EXAMPLES FOR FEW SHOT LEARNING ######
    def create_single_random_sample(self, seed):
        # return random data sample of form [(x0, y0), (x1, y1), ...]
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
        """        
        return generate_random_polygons(rng, self.width, self.height, self.margin, self.min_sides, self.max_sides, self.is_random_center)

    ##### USER PROMPTS ######
    def create_user_task(self, single_sample):
        return COMPLETE_POLYGON_USER_TASK

    ##### GRID ######
    def create_grid_image(self, single_sample, verbose=False):
        '''
        Generates a single grid image based on the provided points
        '''
        img = Image.new('RGB', (self.width, self.height), 'white')
        draw = ImageDraw.Draw(img)
        
        if verbose:
            print("getting arguments", self.fill_color, self.line_width)
            print("first point is ", tuple(single_sample[0]))
    
        for i in range(len(single_sample) - 1):
            draw.line([tuple(single_sample[i]), tuple(single_sample[i + 1])], fill=self.fill_color, width=self.line_width)
        
        return img
    
    def create_dataset_split(self, seed, splits=["test", "validation"], num_samples=[10, 10]):
        '''
        For each split in splits, create a list samples p1, p2, ... that can be passed into create_grid_image
        e.g. {"test": [p1, p2, ...], "validation": [p1, p2, ...]}
        '''
        
        assert(len(splits) == len(num_samples))
        
        dataset = {split: [] for split in splits}
        rng = np.random.default_rng(seed)
        
        for split_name, count in zip(splits, num_samples):
            for _ in range(count):
                points = self.generate_target_points(rng)
                dataset[split_name].append(points)
        return dataset

    def getSaveName(self) -> str:
        return f"complete_polygons_{'randomCenter' if self.is_random_center else 'centered'}"