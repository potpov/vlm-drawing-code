import json
import argparse
import yaml
import os
import threading
from pathlib import Path
from PIL import Image

from vlm_drawing.data.dataset_utils import generate_benchmark_dataset as _generate_benchmark_dataset
from vlm_drawing.data.tasks.complete_polygon import CompletePolygon
from vlm_drawing.data.tasks.trace_polygons import TracePolygon
from vlm_drawing.data.tasks.plot_functions import PlotFunctionsBenchmark
from vlm_drawing.data.tasks.trace_complex_bender import ComplexBender
from vlm_drawing.data.tasks.trace_complex_osterrieth import ComplexOsterrieth
from vlm_drawing.data.tasks.shape_arrangements import ShapeArrangements
from vlm_drawing.data.tasks.sketch_completion import SketchCompletion, SketchCompletionWithPoints
from vlm_drawing.data.tasks.draw_common_objects import DrawCommonObjects
from vlm_drawing.data.tasks.text_instructed_shapes import TextInstructedShapes
from vlm_drawing.data.tasks.digit_tasks import DigitTasks
from vlm_drawing.data.tasks.place_digits import PlaceOneDigit, PlaceNextDigit
from vlm_drawing.data.tasks.connect_the_dots import ConnectTheDots
from vlm_drawing.data.tasks.colored_polygon_copy import ColoredPolygonCopy
from vlm_drawing.data.tasks.colored_curves_copy import ColoredCurvesCopy
from transformers import AutoConfig

from vlm_drawing.paths import DIGITS_DIR, REPO_ROOT, data_root

def _asset_path(path):
    """Resolve a path from a data config: absolute as given, else relative to the repo root."""
    p = Path(path)
    return p if p.is_absolute() else (REPO_ROOT / p)



def main():

    parser = argparse.ArgumentParser(description="Generate benchmark datasets")
    parser.add_argument("--model_class", type=str, required=True, help="Name of model")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Root output directory for generated data (default: $WBAI_DATA_ROOT, else <repo>/data)")
    parser.add_argument("--data_config", type=str, required=True, help="Path to dataset configuration YAML file")
    parser.add_argument("--add_reasoning", action="store_true", help="Wrap assistant targets with an empty <think></think> block (for Thinking checkpoints)")
    parser.add_argument("--augmented_bank", type=str, default="v1", choices=["v1", "v3"], help="Which paraphrase bank to sample from: v1 = the original augmented_prompts.py (every folder built before 2026-08-20), v3 = the audited/cleaned bank")
    parser.add_argument("--reasoning_text", action="store_true", help="Prepend each task's plain-text derivation (create_reasoning) to the assistant target, in front of <answer> and with no <think> wrapper (v3 digit datasets)")
    parser.add_argument("--write_examples", action="store_true",
                        help="Also render a small preview gallery per task into <output_dir>/examples. "
                             "Previews are not part of any dataset; use them to eyeball a new task.")
    parser.add_argument("--augment_prompts", action="store_true", help="Sample paraphrased prompts (augmented_prompts.py) per sample on the train split (test/validation stay canonical)")

    config = vars(parser.parse_args())

    model_class = config["model_class"]
    root_output_dir = config["output_dir"] or str(data_root())
    data_config_path = config["data_config"]

    # Each dataset's tokenizer runs single-threaded so the dataset-level threads
    # below don't oversubscribe the CPU (and to silence the fork/parallelism warning).
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    # Run every dataset generation in its own thread (still injecting add_reasoning,
    # without touching the ~20 call sites). Threads are collected here and joined
    # later, before the example visualisations are written. Each benchmark writes to
    # its own output dir and uses its own RNG instance, so the generations are
    # independent. (Caveat: connect_the_dots and trace_scribbles use the *global*
    # `random` module — safe only because at most one of them is active per config.)
    _gen_threads: list[threading.Thread] = []
    _gen_errors: list[Exception] = []

    def generate_benchmark_dataset(*args, **kwargs):
        kwargs.setdefault("add_reasoning", config["add_reasoning"])
        kwargs.setdefault("augment_prompts", config["augment_prompts"])
        kwargs.setdefault("reasoning_text", config["reasoning_text"])
        kwargs.setdefault("augmented_bank", config["augmented_bank"])

        def _run():
            try:
                _generate_benchmark_dataset(*args, **kwargs)
            except Exception as exc:  # collect so the main thread can re-raise
                _gen_errors.append(exc)

        thread = threading.Thread(target=_run)
        thread.start()
        _gen_threads.append(thread)
        return thread
    
    with open(data_config_path, "r") as f:
        data_config = yaml.safe_load(f)
    
    if data_config is None:
        raise ValueError(f"Failed to load dataset config from {data_config_path}")

    print(f"Using config {config}\n")
    print(f"Loaded dataset config from: {data_config_path}\n")
    
    ####
    # General configuration
    MARGIN = 10
    image_width = 504
    image_height = 504
    # Sketch completion should stay in the original TU 256x256 coordinate system.
    sketch_completion_width = 256
    sketch_completion_height = 256
    origin = "top-left"

    DIGITS_JSON_PATH = str(DIGITS_DIR)
    EXAMPLE_ROOT = os.path.join(root_output_dir, "examples")
    SEED=42

    # Optional per-task output-folder overrides, e.g.
    #   save_names: {trace_polygon: trace_polygon_randomCenter_v3}
    # so a variant build (reasoning targets) lands beside the original.
    SAVE_NAMES = data_config.get("save_names", {}) or {}

    benchmarks_for_examples = []
    ##########
    # TRAINING DATA
    # Create Polygon Dataset
    trace_polygon_cfg = data_config.get("trace_polygon", None)
    if trace_polygon_cfg is not None:
        is_random_center = True
        print("Creating Trace Polygon Dataset...")
        sizes = trace_polygon_cfg
        output_path = os.path.join(root_output_dir, data_config.get("folder"))
        sizes and (
            benchmark := TracePolygon(image_height, image_width, origin),
            generate_benchmark_dataset(
                benchmark, 
                output_path, 
                model_class=model_class, 
                splits=[split_name for split_name in ("train", "test", "validation") if split_name in sizes], 
                num_samples=[sizes[split_name] for split_name in ("train", "test", "validation") if split_name in sizes],
                seed=SEED,
                save_name=SAVE_NAMES.get("trace_polygon"),
                
                ),
            benchmarks_for_examples.append(benchmark),
        )

    # Create Connect-the-Dots Dataset
    connect_the_dots_cfg = data_config.get("connect_the_dots", None)
    if connect_the_dots_cfg is not None:
        print("Creating Connect-the-Dots Dataset...")
        sizes = connect_the_dots_cfg
        output_path = os.path.join(root_output_dir, data_config.get("folder"))
        sizes and (
            benchmark := ConnectTheDots(image_height, image_width, origin),
            generate_benchmark_dataset(
                benchmark,
                output_path,
                model_class=model_class,
                splits=[split_name for split_name in ("train", "test", "validation") if split_name in sizes],
                num_samples=[sizes[split_name] for split_name in ("train", "test", "validation") if split_name in sizes],
                seed=SEED,
                save_name=SAVE_NAMES.get("connect_the_dots"),
                
            ),
            benchmarks_for_examples.append(benchmark),
        )
        
    # Create Colored Polygon Copy Dataset
    colored_polygon_copy_cfg = data_config.get("colored_polygon_copy", None)
    if colored_polygon_copy_cfg is not None:
        print("Creating Colored Polygon Copy Dataset...")
        sizes = colored_polygon_copy_cfg
        output_path = os.path.join(root_output_dir, data_config.get("folder"))
        sizes and (
            benchmark := ColoredPolygonCopy(image_height, image_width, origin),
            generate_benchmark_dataset(
                benchmark,
                output_path,
                model_class=model_class,
                splits=[split_name for split_name in ("train", "test", "validation") if split_name in sizes],
                num_samples=[sizes[split_name] for split_name in ("train", "test", "validation") if split_name in sizes],
                seed=SEED,
                save_name=SAVE_NAMES.get("colored_polygon_copy"),
                
            ),
            benchmarks_for_examples.append(benchmark),
        )

    digit_tasks_cfg = data_config.get("digit_tasks", None)
    if digit_tasks_cfg is not None:
        print("Creating Digit Tasks Dataset...")
        sizes = digit_tasks_cfg
        output_path = os.path.join(root_output_dir, data_config.get("folder"))

        is_per_subtask = (
            isinstance(sizes, dict)
            and sizes
            and all(isinstance(v, dict) for v in sizes.values())
        )
        assert is_per_subtask, "Updated digit task requires per-subtask data size specification. Sampling is disabled."

        splits_in_use = ["train", "test", "validation"]
        num_samples_arg = sizes  # dict; DigitTasks.create_dataset_split dispatches on this

        # Top-level `digits_json` key in the data config selects the digit
        # variant pool (e.g. digits_single.json = one glyph per digit, so the
        # GT strokes are deterministic given the answer). Defaults to the
        # original multi-variant digits.json.
        digits_json_name = data_config.get("digits_json", "digits.json")

        sizes and (
            benchmark := DigitTasks(
                height=image_height,
                width=image_width,
                origin=origin,
                task_name="mixed",
                digits_json_path=os.path.join(DIGITS_JSON_PATH, digits_json_name),
                operations_json_path=os.path.join(DIGITS_JSON_PATH, "operations.json"),
                save_name=data_config.get("digit_save_name", None),
                # v2 pendigits bank: each glyph is a whole recorded pen-trace, so
                # (a) keep all control points (already ~8), and (b) use one style
                # per distinct digit within a sample. Both default to the original
                # mydigits behaviour when the keys are absent.
                control_point_keep_step=data_config.get("digit_control_point_keep_step", 3),
                same_style_per_sample=data_config.get("digit_same_style_per_sample", False),
            ),
            generate_benchmark_dataset(
                benchmark,
                output_path,
                model_class=model_class,
                splits=splits_in_use,
                num_samples=num_samples_arg,
                seed=SEED,
            ),
            benchmarks_for_examples.append(benchmark),
        )
        
    # Create Place-One-Digit (Task 1) and Place-Next-Digit (Task 2) datasets.
    # Both take NO input image; digits_json selector shared with digit_tasks.
    digits_json_name = data_config.get("digits_json", "digits.json")
    for cfg_key, cls in (("place_one_digit", PlaceOneDigit),
                         ("place_next_digit", PlaceNextDigit)):
        sizes = data_config.get(cfg_key, None)
        if sizes is None:
            continue
        print(f"Creating {cfg_key} Dataset...")
        output_path = os.path.join(root_output_dir, data_config.get("folder"))
        sizes and (
            benchmark := cls(
                height=image_height,
                width=image_width,
                origin=origin,
                digits_json_path=os.path.join(DIGITS_JSON_PATH, digits_json_name),
                variant=sizes.get("variant", "mixed"),
                # Same pendigits knobs as digit_tasks: keep all control points and
                # one style per repeated digit value. Defaults preserve mydigits
                # behaviour. save_name (per-task) lets a pendigits variant write to
                # its own dir instead of clobbering the mydigits place_* output.
                control_point_keep_step=data_config.get("digit_control_point_keep_step", 3),
                same_style_per_sample=data_config.get("digit_same_style_per_sample", False),
                save_name=sizes.get("save_name", None),
            ),
            generate_benchmark_dataset(
                benchmark,
                output_path,
                model_class=model_class,
                splits=[s for s in ("train", "test", "validation") if s in sizes],
                num_samples=[sizes[s] for s in ("train", "test", "validation") if s in sizes],
                seed=SEED,
            ),
            benchmarks_for_examples.append(benchmark),
        )

    # Create Colored Curves Copy Dataset
    colored_curves_copy_cfg = data_config.get("colored_curves_copy", None)
    if colored_curves_copy_cfg is not None:
        print("Creating Colored Curves Copy Dataset...")
        sizes = colored_curves_copy_cfg
        output_path = os.path.join(root_output_dir, data_config.get("folder"))
        sizes and (
            benchmark := ColoredCurvesCopy(image_height, image_width, origin),
            generate_benchmark_dataset(
                benchmark,
                output_path,
                model_class=model_class,
                splits=[split_name for split_name in ("train", "test", "validation") if split_name in sizes],
                num_samples=[sizes[split_name] for split_name in ("train", "test", "validation") if split_name in sizes],
                seed=SEED,
                save_name=SAVE_NAMES.get("colored_curves_copy"),
                
            ),
            benchmarks_for_examples.append(benchmark),
        )
            

    ##############
    # EVAL DATA  #
    ##############

    # Create a Shape completing Dataset
    complete_polygon_cfg = data_config.get("complete_polygon", None)
    if complete_polygon_cfg is not None:
        is_random_center = True
        print("Creating CompletePolygon Dataset...")
        sizes = complete_polygon_cfg
        output_path = os.path.join(root_output_dir, data_config.get("folder"))
        sizes and (
            benchmark := CompletePolygon(image_height, image_width, origin, is_random_center),
            generate_benchmark_dataset(
                benchmark, 
                output_path, 
                model_class=model_class, 
                splits=["train", "test", "validation"], 
                num_samples=[sizes["train"], sizes["test"], sizes["validation"]],
                seed=SEED,
                ),
            benchmarks_for_examples.append(benchmark),
        )

    # Create Plot Functions Dataset
    plot_functions_cfg = data_config.get("plot_functions", None)
    if plot_functions_cfg is not None:
        print("Creating Plot Functions Dataset...")
        sizes = plot_functions_cfg
        output_path = os.path.join(root_output_dir, data_config.get("folder"))
        sizes and (
            benchmark := PlotFunctionsBenchmark(image_height, image_width, origin),
            generate_benchmark_dataset(
                benchmark,
                output_path,
                model_class=model_class,    
                splits=["train", "test", "validation"],
                num_samples=[sizes["train"], sizes["test"], sizes["validation"]],
                seed=SEED,
            ),
            benchmarks_for_examples.append(benchmark),
        )

    # Create Complex Bender Dataset
    trace_complex_bender_cfg = data_config.get("trace_complex_bender", None)
    if trace_complex_bender_cfg is not None:
        print("Creating Complex Bender Dataset...")
        sizes = trace_complex_bender_cfg
        output_path = os.path.join(root_output_dir, data_config.get("folder"))
        sizes and (
            benchmark := ComplexBender(image_height, image_width, origin),
            generate_benchmark_dataset(
                benchmark,
                output_path,
                model_class=model_class,
                splits=["train", "test", "validation"],
                num_samples=[sizes["train"], sizes["test"], sizes["validation"]],
                seed=SEED,
            ),
            benchmarks_for_examples.append(benchmark),
        )

    # Create Complex Osterrieth Dataset
    trace_complex_osterrieth_cfg = data_config.get("trace_complex_osterrieth", None)
    if trace_complex_osterrieth_cfg is not None:
        print("Creating Complex Osterrieth Dataset...")
        sizes = trace_complex_osterrieth_cfg
        output_path = os.path.join(root_output_dir, data_config.get("folder"))
        sizes and (
            benchmark := ComplexOsterrieth(image_height, image_width, origin),
            generate_benchmark_dataset(
                benchmark,
                output_path,
                model_class=model_class,
                splits=["train", "test", "validation"],
                num_samples=[sizes["train"], sizes["test"], sizes["validation"]],
                seed=SEED,
            ),
            benchmarks_for_examples.append(benchmark),
        )
        
    # Create Shape Arrangement Dataset
    shape_arrangements_cfg = data_config.get("shape_arrangements", None)
    if shape_arrangements_cfg is not None:
        print("Creating Shape Arrangement Dataset...")
        sizes = shape_arrangements_cfg
        output_path = os.path.join(root_output_dir, data_config.get("folder"))
        sizes and (
            benchmark := ShapeArrangements(image_height, image_width, origin),
            generate_benchmark_dataset(
                benchmark,
                output_path,
                model_class=model_class,
                splits=["train", "test", "validation"],
                num_samples=[sizes["train"], sizes["test"], sizes["validation"]],
                seed=SEED,
            ),
            benchmarks_for_examples.append(benchmark),
        )
    
    # Create Sketch Completion Dataset
    sketch_completion_cfg = data_config.get("sketch_completion", None)
    if sketch_completion_cfg is not None:
        print("Creating Sketch Completion Dataset...")
        sizes = sketch_completion_cfg
        output_path = os.path.join(root_output_dir, data_config.get("folder"))
        # Hand-curated test set: a JSON list of sample_ids pins exactly which TU_partial
        # samples make it in, in place of the random draw over MIN_REMOVED_STROKES.
        curated = sizes.get("curated_samples")
        if sizes.get("curated_samples_file"):
            with open(_asset_path(sizes["curated_samples_file"])) as curated_file:
                curated = json.load(curated_file)
            print(f"  curated allowlist: {len(curated)} sample_ids from {sizes['curated_samples_file']}")
        sizes and (
            benchmark := SketchCompletion(
                sketch_completion_height, 
                sketch_completion_width, 
                origin, 
                test_samples_per_category=sizes["test_samples_per_category"], 
                train_samples_per_category=sizes["train_samples_per_category"],
                num_categories=sizes["num_categories"],
                category_list=sizes.get("category_list"),
                curated_samples=curated,
            ),
            # Note: SketchCompletion ignores num_samples and uses test_samples_per_category * test_categories
            generate_benchmark_dataset(
                benchmark,
                output_path,
                model_class=model_class,
                splits=["train", "test", "validation"],
                seed=SEED,
            ),
            benchmarks_for_examples.append(benchmark),
        )

    # Create Sketch Completion Dataset (with input path context)
    sketch_completion_with_points_cfg = data_config.get("sketch_completion_with_points", None)
    if sketch_completion_with_points_cfg is not None:
        print("Creating Sketch Completion With Points Dataset...")
        sizes = sketch_completion_with_points_cfg
        output_path = os.path.join(root_output_dir, data_config.get("folder"))
        # Same hand-curated allowlist mechanism as sketch_completion above.
        curated_wp = sizes.get("curated_samples")
        if sizes.get("curated_samples_file"):
            with open(_asset_path(sizes["curated_samples_file"])) as curated_file:
                curated_wp = json.load(curated_file)
            print(f"  curated allowlist: {len(curated_wp)} sample_ids from {sizes['curated_samples_file']}")
        sizes and (
            benchmark := SketchCompletionWithPoints(
                sketch_completion_height, 
                sketch_completion_width, 
                origin, 
                test_samples_per_category=sizes["test_samples_per_category"], 
                train_samples_per_category=sizes["train_samples_per_category"],
                num_categories=sizes["num_categories"],
                category_list=sizes.get("category_list"),
                curated_samples=curated_wp),
            # Note: SketchCompletionWithPoints ignores num_samples and uses test_samples_per_category * test_categories
            generate_benchmark_dataset(
                benchmark,
                output_path,
                model_class=model_class,
                splits=["train", "test", "validation"],
                seed=SEED,
            ),
            benchmarks_for_examples.append(benchmark),
        )

    # Create Draw Common Objects Dataset
    draw_common_objects_cfg = data_config.get("draw_common_objects", None)
    if draw_common_objects_cfg is not None:
        print("Creating Draw Common Objects Dataset...")
        # QuickDraw strokes are in a 256x256 coordinate system.
        sizes = draw_common_objects_cfg
        output_path = os.path.join(root_output_dir, data_config.get("folder"))
        sizes and (
            benchmark := DrawCommonObjects(
                height=256,
                width=256,
                origin=origin,
                test_samples_per_category=sizes["test_samples_per_category"],
                num_categories=sizes["num_categories"],
                train_samples_per_category=sizes.get("train_samples_per_category", 0),
                dataset_id=sizes.get("dataset_id", "sketchingsquad/QuickdrawHDexamples"),
                category_list=sizes.get("category_list"),
                exclude_categories=sizes.get("exclude_categories"),
            ),
            
            # Note: DrawCommonObjects ignores num_samples and uses test_samples_per_category * test_categories per split
            generate_benchmark_dataset(
                benchmark,
                output_path,
                model_class=model_class,
                splits=["train", "test"],
                seed=SEED,
            ),
            benchmarks_for_examples.append(benchmark),
        )
    # Create Text Instructions Shape Dataset
    text_instructed_shapes_cfg = data_config.get("text_instructed_shapes", None)
    if text_instructed_shapes_cfg is not None:
        print("Creating Text Instructions Shape Dataset...")
        sizes = text_instructed_shapes_cfg
        output_path = os.path.join(root_output_dir, data_config.get("folder"))
        sizes and (
            benchmark := TextInstructedShapes(height=256, width=256, origin=origin,
                                              test_tail_extra=sizes.get("test_tail_extra", 0)),
            generate_benchmark_dataset(
                benchmark,
                output_path,
                model_class=model_class,
                splits=[s for s in ("train", "test", "validation") if s in sizes],
                num_samples=[sizes[s] for s in ("train", "test", "validation") if s in sizes],
                seed=SEED,
            ),
            benchmarks_for_examples.append(benchmark),
        )

    #########
    # Wait for every dataset-generation thread to finish before writing examples.
    for thread in _gen_threads:
        thread.join()
    if _gen_errors:
        raise _gen_errors[0]

    # Optional preview gallery: a few rendered samples per generated task, for eyeballing a
    # new or modified task. Nothing reads these back -- they are not part of any dataset -- so
    # they are off by default and land beside the data, never inside the repo.
    if not config["write_examples"]:
        print("done!")
        return
    os.makedirs(EXAMPLE_ROOT, exist_ok=True)
    num_examples = 3
    for benchmark in benchmarks_for_examples:
        for i in range(num_examples):
            example_image_name = f"{EXAMPLE_ROOT}/{benchmark.getSaveName()}_input_img_{i}.png"
            gt_example_image_name = f"{EXAMPLE_ROOT}/{benchmark.getSaveName()}_gt_highlighted_{i}.png"
            example_raw_sample = benchmark.create_single_random_sample(seed=SEED + i)
            image_of_sample = benchmark.create_grid_image(example_raw_sample)
            if image_of_sample is not None:
                image_of_sample.save(example_image_name)

            image_of_sample_with_gt = benchmark.visualize_gt_highlighted_with_input(example_raw_sample)
            image_of_sample_with_gt.save(gt_example_image_name)
            # print(benchmark.create_gt(example_raw_sample))

    print("done!")
    

    


if __name__ == "__main__":
    main()
