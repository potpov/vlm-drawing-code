import json
import os
import numpy as np
from PIL import Image, ImageDraw, ImageColor
from tqdm import tqdm
import math
from vlm_drawing.data.dataset_utils import SketchBenchmarkSample, SketchBenchmark, generate_ellipse
from vlm_drawing.data.prompts import ARRANGE_SHAPES_USER_TASK
from vlm_drawing.utils import render

def get_article(word):
    if word[0].lower() in "aeiou":
        return "an"
    else:
        return "a"
    
class ShapeArrangements(SketchBenchmark):
    '''
    Sketching task: draw a shape above, below, left, or right of a given shape
    '''
    
    def __init__(self, height, width, origin):
        super().__init__(height=height, width=width, origin=origin)
        self.scoring_fn = "Classify_shape_and_position"

        self.shapes = ["circle", "square", "triangle", "pentagon", "hexagon", "octagon"]
        self.arrangements = ["above", "below", "to the left of", "to the right of"]
        self.arrangement_to_position = {
            "to the left of": "left",
            "to the right of": "right",
            "above": "above",
            "below": "below",
        }
        
        min_radius = min(self.width, self.height)//16
        max_radius = min(self.width, self.height)//7
        intermediate_radius = (min_radius + max_radius)//2
        self.radius_set = [min_radius, intermediate_radius, max_radius]            
        
        self.split = None
        
        num_shapes = len(self.shapes)
        num_arrangements = len(self.arrangements)
                
        # create fixed dataset
        self.all_unique_data_classes = [] # unique sets of shape_1, arrangement_index
        for shape_1_index in range(num_shapes):
            for arrangement_index in range(num_arrangements):
                self.all_unique_data_classes.append((shape_1_index, arrangement_index))
        
        # remove few shot class
        self.example_few_shot_class = self.all_unique_data_classes[-1] # [shape_1, arrangement_index] that is the few shot class
        self.all_unique_data_classes = self.all_unique_data_classes[:-1] # exclude final few_shot class
        
        # pick a sample from the few shot class; this class will never be included in train/test/val split
        self.example_few_shot = self.create_example(self.shapes[self.example_few_shot_class[0]], self.shapes[0], self.arrangements[self.example_few_shot_class[1]], self.radius_set[1])
        
    def load_data(self, rng, split):
        '''
        split should be dictionary of ratios for train, test, validation split (train and test keys are required, validation key is not)
        '''
        
        assert sum(split.values()) <= 1, "Expected splits to sum to <=1"
        if self.split is not None and self.split == split:
            # already split before in the same way, data has been loaded 
            return
        
        self.train_dataset = []
        self.val_dataset = []
        self.test_dataset = []
        
        self.split = split
        num_shapes = len(self.shapes)
        num_arrangements = len(self.arrangements)
        
        # shuffle the classes
        all_unique_data_classes_shuffled = rng.permutation(self.all_unique_data_classes)
        
        num_train_classes = math.ceil(self.split["train"] * len(all_unique_data_classes_shuffled))
        num_test_classes = math.ceil(self.split["test"] * len(all_unique_data_classes_shuffled))
        num_val_classes = len(all_unique_data_classes_shuffled) - num_train_classes - num_test_classes # validation gets whatever is left
        assert num_train_classes + num_val_classes + num_test_classes == len(all_unique_data_classes_shuffled), "expected total number samples across splits to add up to total samples"
        class_idx = 0
        while class_idx < len(all_unique_data_classes_shuffled):
            
            shape_1_index, arrangement_index = all_unique_data_classes_shuffled[class_idx]
            
            if class_idx < num_train_classes:
                # put data into train
                data_array = self.train_dataset
            elif class_idx < num_train_classes + num_test_classes:
               # put data into test 
               data_array = self.test_dataset
            else:
                # put data into val
                data_array = self.val_dataset
            
            for shape_2_index in range(num_shapes):
                for radius in self.radius_set:
                    next_example = self.create_example(self.shapes[shape_1_index], self.shapes[shape_2_index], self.arrangements[arrangement_index], radius)
                    # check if we are doing regular benchmarking and this is the first sample (which should go into fewshot)
                    data_array.append(next_example)
            class_idx += 1
        assert num_shapes*(num_shapes*num_arrangements-1)*len(self.radius_set) == len(self.train_dataset) + len(self.val_dataset) + len(self.test_dataset), "unexpected number of datasamples"        
        
    def create_example(self, shape_1, shape_2, arrangement, circle_radius):
        
        output_dict = {"shape_1": shape_1, "shape_2": shape_2, "arrangement": arrangement}
        
        # set second circle in center of canvas, center the other between the shape and margin of canvas
        circle_2_center = np.array((self.width//2, self.height//2))
                
        match output_dict["arrangement"]:
            case "below":
                circle_1_center = [circle_2_center[0], ((circle_2_center[1]+circle_radius) + (self.height-self.margin))//2]
            case "above":
                circle_1_center = [circle_2_center[0], ((circle_2_center[1]-circle_radius) + (self.margin))//2]
            case "to the right of":
                circle_1_center = [((circle_2_center[0]+circle_radius) + (self.width-self.margin))//2, circle_2_center[1]]
            case "to the left of":
                circle_1_center = [((circle_2_center[0]-circle_radius) + (self.margin))//2, circle_2_center[1]]
            case _:
                raise Exception("not a valid shape arrangement")
                    
        output_dict["shape_1_pixels"] = self.generate_shape(center=circle_1_center, radius=circle_radius, shape_name=output_dict["shape_1"])
        output_dict["shape_2_pixels"] = self.generate_shape(center=circle_2_center, radius=circle_radius, shape_name=output_dict["shape_2"])    
        
        return output_dict
    
    def create_user_task(self, single_sample):
        return ARRANGE_SHAPES_USER_TASK.format(article_1=get_article(single_sample["shape_1"]), shape_1=single_sample["shape_1"], preposition=single_sample["arrangement"], shape_2=single_sample["shape_2"])
    
    def generate_shape(self, center, radius, shape_name):
        '''
        inscribes shape_name shape into circle centered at center with specified radius
        returns the vertices of the shape to connect
        '''
        vertices = []
        
        match shape_name:
            case "circle":
                return generate_ellipse(center, radius, radius)
            case "square":
                turnFrequency = 4
                initialFacingDir = 3*np.pi/4
            case "triangle":
                turnFrequency = 3
                initialFacingDir = np.pi/2
            case "pentagon":
                turnFrequency = 5
                initialFacingDir = np.pi/2
            case "hexagon":
                turnFrequency = 6
                initialFacingDir = 2*np.pi/3
            case "octagon":
                turnFrequency = 8
                initialFacingDir = 3*np.pi/8
            case _:
                raise Exception("Unknown shape specified")     
        # draw in counterclockwise direction
        for i in range(turnFrequency):
            turnAngle = (2*np.pi) * (i/turnFrequency)
            next_vertex_x = int(center[0] + np.cos(initialFacingDir + turnAngle) * radius)
            next_vertex_y = int(center[1] - np.sin(initialFacingDir + turnAngle) * radius)
            vertices.append([next_vertex_x, next_vertex_y])
        
        return np.array(vertices)
        
        
    def rng_sample_random_arrangement(self, rng):
        '''
        Returns {"shape_1": random_shape_1, "shape_1_pixels": shape_1_pixels, "shape_2": random_shape_2, "shape_2_pixels": shape_2_pixels, "arrangement": random_arrangement}
        shape_1 is the shape to draw, shape_2 is the input shape
        '''
        self.load_data(rng, {"train": 0, "test": 1, "validation": 0}) # load the data into test if it doesn't exist yet
        random_sample_index = rng.integers(low=0, high=len(self.test_dataset))
        return self.test_dataset[random_sample_index]
    
    def create_single_random_sample(self, seed):
        '''
        return random data sample of form
        {"shape_1": random_shape_1, "shape_1_pixels": shape_1_pixels, "shape_2": random_shape_2, "shape_2_pixels": shape_2_pixels, "arrangement": random_arrangement}
        '''
        rng = np.random.default_rng(seed)
        sample = self.rng_sample_random_arrangement(rng)
        return sample
    
    def create_fewshot_payload(self, image_dir: str, seed: int) -> tuple[str, str, str]:
        few_shot_sample = self.example_few_shot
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
    
    def create_grid_image(self, single_sample, verbose=False):
        '''
        Generates a single grid input image based on the sample (dictionary returned by create_single_random_sample)
        '''
        img = Image.new('RGB', (self.width, self.height), 'white')
        draw = ImageDraw.Draw(img)
        
        if verbose:
            print("getting arguments", self.fill_color, self.line_width)
            print("input shape is ", single_sample["shape_2"])
    
        # draw the input shape
        single_sample_coords = single_sample["shape_2_pixels"]
        for i in range(len(single_sample_coords)):
            draw.line([tuple(single_sample_coords[i]), tuple(single_sample_coords[(i + 1)%len(single_sample_coords)])], fill=self.fill_color, width=self.line_width)
        
        return img
    
    def create_gt(self, single_sample):
        ground_truth_vertices = single_sample["shape_1_pixels"]
        svg_cmds = []
        for i, vertex in enumerate(ground_truth_vertices):
            cmd = "M" if i == 0 else "L"
            svg_cmds.append(f"{cmd} {vertex[0]} {vertex[1]}")
        # add back first vertex
        first_vertex = ground_truth_vertices[0]
        svg_cmds.append(f"L {first_vertex[0]} {first_vertex[1]}")

        path_d = " ".join(svg_cmds)
        return f"<answer>\n <path d=\"{path_d}\" />\n</answer>"
    
    def create_dataset_split(self, seed, splits=["train", "test", "validation"], num_samples=[0, 1, 0]):
        """
        num_samples define number of samples in each split (validation optional, will be defaulted to 0 samples)
        """
        rng = np.random.default_rng(seed)
        assert (splits == ["train", "test", "validation"] and len(num_samples)==3) or (splits == ["train", "test"] and len(num_samples)==2), "unexpected splits specified"
        
        # calulate proportions of the dataset needed
        samples_per_class = len(self.shapes) * len(self.radius_set)
        
        split_as_proportions = {}
        required_train_prop = (num_samples[0] / samples_per_class) / len(self.all_unique_data_classes)
        split_as_proportions["train"] = required_train_prop
        required_test_prop = (num_samples[1] / samples_per_class) / len(self.all_unique_data_classes)
        split_as_proportions["test"] = required_test_prop
        if "validation" in splits:
            required_val_prop = (num_samples[2] / samples_per_class) / len(self.all_unique_data_classes)
        else:
            num_samples.append(0)
            required_val_prop = 0
        split_as_proportions["validation"] = required_val_prop

        # data loading
        self.load_data(rng, split=split_as_proportions)
        
        shuffled_train = rng.permutation(self.train_dataset)
        shuffled_test = rng.permutation(self.test_dataset)
        shuffled_val = rng.permutation(self.val_dataset)
        
        print("SUMMARY:\n", 
              f"Generated {len(shuffled_train)} train samples, {len(shuffled_test)} test samples, {len(shuffled_val)} validation samples\n",
              f"Requesting the following train/test/validation split: {num_samples}")
        assert num_samples[0]<=len(shuffled_train) and num_samples[1]<=len(shuffled_test) and num_samples[2] <= len(shuffled_val), "Insufficient samples generated"

        return {"train": shuffled_train[:num_samples[0]],
                "test": shuffled_test[:num_samples[1]],
                "validation": shuffled_val[:num_samples[2]],
                }
    
    def get_class_name(self, single_sample) -> str:
        # Class label should encode the target shape to be predicted (shape_1).
        shape_name = single_sample["shape_1"]
        arrangement = single_sample["arrangement"]
        position = self.arrangement_to_position[arrangement]
        shape_pixels = np.asarray(single_sample["shape_2_pixels"])
        x_min, y_min = shape_pixels.min(axis=0).astype(int).tolist()
        x_max, y_max = shape_pixels.max(axis=0).astype(int).tolist()
        bbox = f"{x_min},{y_min},{x_max},{y_max}"
        return f"{shape_name}-{position}-{bbox}"
    
    def getSaveName(self) -> str:
        return f"shape_arrangements"
