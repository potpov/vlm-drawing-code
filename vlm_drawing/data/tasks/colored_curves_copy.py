import numpy as np
from scipy.special import binom
import re
import matplotlib.pyplot as plt
import os
import json
import numpy as np
from PIL import Image, ImageDraw, ImageColor
from tqdm import tqdm

from vlm_drawing.data.dataset_utils import SketchBenchmarkSample, SketchBenchmark, split_seed
from vlm_drawing.data.prompts import COLORED_CURVES_COPY_USER_TASK
from vlm_drawing.utils import render

# Original code provided by Yael Vinker

# ---------------- Geometry (unchanged core) ----------------
def sampleCubicBezier(points, num=10):
    '''
    For a list of 4 control points, samples bezier curve at num equally spaced t values from 0 to 1
    Returns a (num, 2) size array for the sampled points
    '''
    assert len(points) == 4, "Expected 4 control points"
    
    bernstein = lambda n, k, t: binom(n,k) * t**k * (1.-t)**(n-k)
    
    N = len(points)
    t = np.linspace(0, 1, num=num)
    curve = np.zeros((num, 2))
    for i in range(N):
        curve += np.outer(bernstein(N - 1, i, t), points[i])
    return curve

class Segment:
    '''
    Class representing a cubic bezier curve
    '''
    def __init__(self, p1, p2, angle1, angle2, **kw):
        self.p1 = p1; self.p2 = p2
        self.angle1 = angle1; self.angle2 = angle2
        self.numpoints = kw.get("numpoints", 10)
        r = kw.get("r", 0.2)
        d = np.sqrt(np.sum((self.p2-self.p1)**2))
        self.r = r*d
        self.p = np.zeros((4,2))
        self.p[0,:] = self.p1[:]
        self.p[3,:] = self.p2[:]
        self.calc_intermediate_points(self.r)

    def calc_intermediate_points(self, r):
        '''
        Fills in intermediate 2 control points for p0 and p1
        r controls how far the 2 new control points are from their closest endpoint (p0 or p2)
        smaller r means control points are close to the endpoints
        '''
        
        self.p[1,:] = self.p1 + np.array([self.r*np.cos(self.angle1),
                                           self.r*np.sin(self.angle1)])
        self.p[2,:] = self.p2 + np.array([self.r*np.cos(self.angle2+np.pi),
                                           self.r*np.sin(self.angle2+np.pi)])
        self.curve = sampleCubicBezier(self.p, self.numpoints)

def get_curve(points, **kw):
    '''
    Given a set of points (of form (x, y, angle)), builds each pair of points into a Cubic Bezier
    Returns list of segments of size (N-1, 2) where N is the length of points; each segment s has control points given by s.curve
    '''
    segments = []
    for i in range(len(points)-1):
        seg = Segment(points[i,:2], points[i+1,:2], points[i,2], points[i+1,2], **kw)
        segments.append(seg)
    return segments # list of cubic bezier segments

def ccw_sort(p):
    '''
    Sorts list of points in CCW order 
    '''
    d = p - np.mean(p, axis=0)
    s = np.arctan2(d[:,0], d[:,1])
    return p[np.argsort(s),:]

def get_bezier_curve(points_to_connect, rad=0.2, edgy=0):
    '''
    Get a curved path through a list of (x, y) points as a list of Segments, each of which is its own cubic bezier
    '''
    
    # edgey controls how much we blend adjacent angles
    p = np.arctan(edgy)/np.pi + .5
    points_to_connect = ccw_sort(points_to_connect)
    points_to_connect = np.append(points_to_connect, np.atleast_2d(points_to_connect[0,:]), axis=0) # close shape
    
    d = np.diff(points_to_connect, axis=0)
    ang = np.arctan2(d[:,1], d[:,0])
    f = lambda ang : (ang>=0)*ang + (ang<0)*(ang+2*np.pi)
    ang = f(ang)
    angTowards = ang
    
    angAway = np.roll(ang, 1)
    ang = p*angTowards + (1-p)*angAway + (np.abs(angAway-angTowards) > np.pi)*np.pi # blend using edgey
    ang = np.append(ang, [ang[0]]) # close shape
    
    A = np.append(points_to_connect, np.atleast_2d(ang).T, axis=1) # array of (x, y, angleToNextPoint)
    
    segments = get_curve(A, r=rad)
    curve = np.concatenate([s.curve for s in segments])
    return curve  # curve: list of curves

# ---------------- Normalization & mapping ----------------
_NUM_RE = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"

def compute_bounds_from_polylines(polylines):
    """Return (minx, miny, width, height) for a list of Nx2 arrays."""
    all_pts = np.vstack(polylines)
    minx, miny = all_pts.min(axis=0)
    maxx, maxy = all_pts.max(axis=0)
    return float(minx), float(miny), float(maxx-minx), float(maxy-miny)


def remap_points_to_canvas(XY, src_vb, canvas_size, flip_y=True, pad_px=0):
    '''
    Remaps to canvas dimensions and round everything to nearest integer and clips to canvas margins
    '''
    sx0, sy0, sw, sh = src_vb
    W, H = canvas_size
    innerW, innerH = max(1, W - 2*pad_px), max(1, H - 2*pad_px)
    sx = innerW / sw
    sy = innerH / sh
    pts = XY.copy()
    pts[:,0] = (pts[:,0] - sx0) * sx + pad_px
    pts[:,1] = (pts[:,1] - sy0) * sy
    pts[:,1] = (H - pad_px) - pts[:,1] if flip_y else (pad_px + pts[:,1])
    
    pts_as_integers = np.round(pts)
    pts_as_integers[:,0] = np.clip(pts_as_integers[:,0], pad_px, W-pad_px-1)
    pts_as_integers[:,1] = np.clip(pts_as_integers[:,1], pad_px, H-pad_px-1)
    return pts_as_integers
        


################################
# SKETCH BENCHMARK STARTS HERE #
################################

class ColoredCurvesCopy(SketchBenchmark):
    '''
    Task: partial copying of image with curved shapes based on a target color to copy or to avoid
    '''
    def __init__(self, height, width, origin, num_row_bounds=[1, 3], num_cols_bounds=[1, 3], num_points_per_shape_bounds=[3, 8], edgy_bounds=[0, 5], rad_bounds=[0.2, 0.8]):
        super().__init__(height=height, width=width, origin=origin)
        self.scoring_fn = "gt_compare_with_bg"
        self.color_palette = ["red", "blue", "yellow", "green", "brown", "grey", "orange", "black"]
        
        # grid specifications for bounds (inclusive of endpoints)
        self.num_row_bounds = num_row_bounds
        self.num_cols_bounds = num_cols_bounds
        self.edgy_bounds = edgy_bounds
        self.rad_bounds = rad_bounds
        self.num_points_per_shape_bounds = num_points_per_shape_bounds
        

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
        shapes = single_sample["shapes"]

        def describe(i):
            pt = shapes[i][0]
            return f"the {self._ordinal(i)}, starting at ({int(pt[0])}, {int(pt[1])})"

        return self._colored_reasoning(
            single_sample["colormap"], single_sample["target_color"],
            single_sample["are_or_are_not"], "curve", describe)

    def create_gt(self, single_sample):
        colormap = single_sample["colormap"]
        shapes = single_sample["shapes"]
        are_or_are_not = single_sample["are_or_are_not"]
        target_color = single_sample["target_color"]
        
        svg_paths = []                
        for shape_num in range(len(shapes)):
            trace_current = (colormap[shape_num] == target_color) if are_or_are_not else (colormap[shape_num] != target_color)
            if not trace_current:
                continue
            
            current_shape_polylines = ""
            
            assert len(shapes[shape_num]) >= 3, "Expected at least 3 vertices per point"
            for vertex_num in range(len(shapes[shape_num])-1): # vertex list already includes closing point for shape
                curr_point = shapes[shape_num][vertex_num]
                next_point = shapes[shape_num][vertex_num+1]
                if vertex_num==0:
                    current_shape_polylines += f"M {round(curr_point[0])} {round(curr_point[1])} L {round(next_point[0])} {round(next_point[1])}" 
                else:
                    current_shape_polylines += f" L {round(next_point[0])} {round(next_point[1])}"
            svg_paths.append(f'<path d="{current_shape_polylines}"/>')
        
        assert len(svg_paths)>=1, "Expected to have at least 1 path in ground truth"
        return '<answer>\n' + '\n'.join(svg_paths) + '\n</answer>'
    
    ###### EXAMPLES FOR FEW SHOT LEARNING ######
    def create_single_random_sample(self, seed):
        # return random data sample as a map with the following key-value pairs: 
        # 1. shapes: list of array of (N, 2) points to connect (closing point already included)
        # 2. colormap: [] <- should have same number elements as (1)
        # 3. are_or_are_not: true/false (true means we copy colors that match, false means we copy colors that don't match)
        # 4. target_color: the color to target
        rng = np.random.default_rng(seed)
        samples = self.generate_raw_data_sample(rng)
        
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
        '''
        Returns list of GRID_R*GRID_C shapes, each of which is a numpy array of points to connect
        '''
        # ======= Canvas and layout params you can change =======
        CANVAS_W, CANVAS_H = self.width, self.height        # any size you want
        PADDING_PX = self.margin                            # margin on all sides (in canvas pixels)
        
        # these parameters work well for "scribbles":
        # GRID_R, GRID_C = 2, 3                   # place shapes in a 2x3 grid, If you want a single big shape (not a grid), set GRID_R=1, GRID_C=1
        # POINTS_PER_SHAPE = 20                   # more points -> more "curely" (non-smooth) curves
        # rad = 0.8                               # rad, the radius around the points at which the control points of the bezier curve sit. 
        #                                         # This number is relative to the distance between adjacent points and should hence be between 0 and 1. The larger the radius, the sharper the features of the curve.
        # edgy = 5                                # edgy, a parameter to determine the smoothness of the curve. If 0 the angle of the curve through each point will be the mean between the direction to adjacent points. 
                                                # The larger it gets, the more the angle will be determined only by one adjacent point. The curve hence gets "edgier".
        # CLOSED = False             # True = closed paths (adds 'Z'), False = open

        # exmaples to other params and their output:
        GRID_R, GRID_C = rng.integers(low=[self.num_row_bounds[0], self.num_cols_bounds[0]], high=[self.num_row_bounds[1], self.num_cols_bounds[1]], size=(2,), endpoint=True)
        
        rad = rng.uniform(low=self.rad_bounds[0], high=self.rad_bounds[1])
        # # =======================================================

        # 1) Build shapes in a normalized source space [0, GRID_C] × [0, GRID_R]
        polylines_src = []

        j = 0
        for r in range(GRID_R):
            for c in range(GRID_C):
                edgy = rng.uniform(low=self.edgy_bounds[0], high=self.edgy_bounds[1])
                POINTS_PER_SHAPE = rng.integers(low=self.num_points_per_shape_bounds[0], high=self.num_points_per_shape_bounds[1], endpoint=True)
                # generate random points in one cell [c, c+1] × [r, r+1]
                points_to_connect = rng.random((POINTS_PER_SHAPE, 2)) * 0.85 + 0.075  # keep inside cell with local padding
                # shift to correct cell
                points_to_connect[:,0] += c
                points_to_connect[:,1] += r
                
                # get bezier curve from control points
                curveXY = get_bezier_curve(points_to_connect, rad=rad, edgy=edgy)
                
                # keep for bounds + plotting
                polylines_src.append(curveXY)
                j +=1

        # 2) Compute source bounds -> used to scale/fit all shapes into canvas
        src_vb = compute_bounds_from_polylines(polylines_src)  # (minx, miny, w, h)

        polylines_canvas = []
        
        for segment in polylines_src:
            # estimate points per cubic segment in the sampled polyline
            pts_canvas = remap_points_to_canvas(segment, src_vb, (CANVAS_W, CANVAS_H),
                                                flip_y=True, pad_px=PADDING_PX)
            polylines_canvas.append(pts_canvas)

        assert len(polylines_canvas) == GRID_C*GRID_R, f"Expected {GRID_C*GRID_R} shapes but received {len(polylines_canvas)} shapes"
        
        return polylines_canvas
    
    def generate_raw_data_sample(self, rng):
        """
        Generate points that form a clear, visible shape
        Uses an rng object passed in
        
        return random data sample as a map with the following key-value pairs: 
        # 1. shapes: list of array of (N, 2) points to connect (closing point already included)
        # 2. colormap: [] <- should have same number elements as (1)
        # 3. are_or_are_not: true/false (true means we copy colors that match, false means we copy colors that don't match)
        # 4. target_color: the color to target
        """
        
        # sample are_or_are_not for whether we trace colors that match or colors that don't match
        are_or_are_not = rng.choice([True, False])
        
        target_points = self.generate_target_points(rng) # list of shapes, each of which has shape (N, 2) 
        number_shapes = len(target_points)
        
        # produce a color mapping
        color_indices = np.arange(0, len(self.color_palette))
        target_color_idx = rng.integers(low=0, high=len(self.color_palette))
        target_color = self.color_palette[target_color_idx]
        non_target_color_indices = color_indices[color_indices!=target_color_idx]
        
        # guarantee at least 1 color to trace
        if (number_shapes == 1):
            if are_or_are_not: # we are copying the target color
                num_shapes_to_match_target_color = 1
            else: # we are not coloring the target color
                num_shapes_to_match_target_color = 0
        else:
            num_shapes_to_match_target_color = rng.integers(low=1, high=number_shapes-1, endpoint=True)
        shapes_to_match_target_color = rng.choice(np.arange(0, number_shapes), num_shapes_to_match_target_color, replace=False)
        
        color_assignments = []
        for shape_num in range(number_shapes):
            
            if shape_num in shapes_to_match_target_color:
                next_color = target_color
            else:
                random_non_target_color_index = rng.choice(non_target_color_indices)
                next_color = self.color_palette[random_non_target_color_index]
                
            assert next_color in self.color_palette, "Not a valid color in the palette"
            color_assignments.append(next_color)
        
        assert len(color_assignments) == number_shapes, f"Unexpected number of color assignments. Expected {number_shapes} assignments but got {len(color_assignments)}"
        
        return {"colormap": color_assignments, "shapes": target_points, "are_or_are_not": are_or_are_not, "target_color": target_color}
        

    ##### USER PROMPTS ######
    def create_user_task(self, single_sample):
        return self.sample_prompt("COLORED_CURVES_COPY_USER_TASK", COLORED_CURVES_COPY_USER_TASK).format(are_or_are_not = "are" if single_sample["are_or_are_not"] else "are not", color=single_sample["target_color"])

    ##### GRID ######
    def create_grid_image(self, single_sample, verbose=False):
        '''
        Generates a single grid image based on the provided points
        '''
        img = Image.new('RGB', (self.width, self.height), 'white')
        draw = ImageDraw.Draw(img)
        
        if verbose:
            print("getting arguments", self.fill_color, self.line_width)
            print("first point is ", tuple(single_sample["shapes"][0]))
    
        shapes = single_sample["shapes"]
        color_assignments = single_sample["colormap"]
        
        for shape_idx in range(len(shapes)):
            for vertex_num in range(len(shapes[shape_idx])-1): # already includes closing point to connect
                curr_point = shapes[shape_idx][vertex_num]
                next_point = shapes[shape_idx][vertex_num+1]
                assert curr_point.shape==(2,), f"Unexpected shape of points: {curr_point.shape}"
                assert next_point.shape==(2,), f"Unexpected shape of points: {next_point.shape}"
                draw.line([tuple(curr_point), tuple(next_point)], fill=color_assignments[shape_idx], width=self.line_width)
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
                points = self.generate_raw_data_sample(rng)
                dataset[split_name].append(points)
        return dataset

    def getSaveName(self) -> str:
        return f"colored_curves_copy"