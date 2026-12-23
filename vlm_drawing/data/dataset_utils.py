
import json
import os
import random

import numpy as np
import torch
from PIL import Image, ImageDraw
from tqdm import tqdm
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from typing import List, Dict, Any

from vlm_drawing.data import augmented_prompts
from vlm_drawing.data import augmented_prompts_v3
from vlm_drawing.data import reasoning_prompts
from vlm_drawing.data.model_families import MODEL_FAMILIES, ModelFamily, get_model_family

# Prompt-paraphrase banks. 'v1' is the original file every dataset built before
# 2026-08-20 used; 'v3' is the audited/cleaned bank (scripts/build_prompt_bank_v3.py).
# Selected per generation run via --augmented_bank so old folders stay reproducible.
AUGMENTED_BANKS = {"v1": augmented_prompts, "v3": augmented_prompts_v3}
from vlm_drawing.data.prompts import GENERAL_SYSTEM_PROMPT, USER_PREAMBLE, OUTPUT_FORMAT_EXAMPLE_PROMPT

from transformers import (
    AutoTokenizer,
    AutoProcessor,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    Qwen2_5_VLForConditionalGeneration
)

from qwen_vl_utils import process_vision_info

# Disjoint base-seed offsets per split so that train/val/test never share samples,
# even when the same `seed` is passed (e.g. cpt and benchmark both use seed=42).
# train uses offset 0 so existing pre-generated training data is unchanged.
SPLIT_SEED_OFFSETS = {"train": 0, "validation": 100_000, "test": 1_000_000}


def split_seed(base_seed: int, split_name: str) -> int:
    """Return a per-split base seed so different splits draw from disjoint streams."""
    if split_name not in SPLIT_SEED_OFFSETS:
        raise ValueError(
            f"Unknown split '{split_name}'. Known splits: {list(SPLIT_SEED_OFFSETS)}"
        )
    return base_seed + SPLIT_SEED_OFFSETS[split_name]


@dataclass
class SketchBenchmarkSample:
    id: int
    system_prompt: str
    user_preamble: str
    user_task: str
    fewshot_query: str
    fewshot_answer: str
    image: str | None # path to image
    gt: str
    benchmark_name: str 
    scoring_fn: str # name of scoring function
    class_name: str = "" # optional class label / textual function descriptor
    all_classes: list[str] | None = None # optional class inventory for class-conditioned tasks
    example: str = "" # optional example to include in prompt
    fewshot_image: str | None = None # optional fewshot image path to include in prompt
    canvas_size: int | None = None # canvas size to export (None for tasks without reference image)
    scoring_meta: dict | None = None # optional per-sample payload for the scoring fn (e.g. slot geometry + GT digits for gt_compare_digits)
    reasoning: str = "" # optional plain-text derivation prepended to the assistant target (v3 digit datasets; see reasoning_prompts.py)

class SketchBenchmark(ABC):
    '''
    Base class for sketching benchmarks
    '''
    # Prompt augmentation state, set per-benchmark by generate_benchmark_dataset.
    # When augment_prompts is True, prompt templates are drawn from
    # augmented_prompts.py (paraphrases) instead of the canonical prompts.py.
    augment_prompts = False
    augmented_bank = "v1"
    _prompt_rng = None

    def sample_prompt(self, name: str, canonical: str, key: str | None = None) -> str:
        '''
        Return a prompt template by its variable name in prompts.py.

        When augmentation is off (or no paraphrases exist for `name`), returns
        `canonical` unchanged so output is byte-identical to the non-augmented
        pipeline. When on, samples one paraphrase from augmented_prompts.<name>.
        `key` indexes dict-valued banks (e.g. DIGIT_TASK_USER_PROMPTS[subtask]).
        Sampling never strips placeholders, so callers still apply .format(...).
        '''
        if not self.augment_prompts:
            return canonical
        variants = getattr(AUGMENTED_BANKS[self.augmented_bank], name, None)
        if key is not None and isinstance(variants, dict):
            variants = variants.get(key)
        if not variants:
            return canonical
        return (self._prompt_rng or random).choice(variants)

    def pick_reasoning_level(self) -> str:
        """Detail level for this sample's derivation (see reasoning_prompts.py).

        Uniform over L1/L2/L3 on the train split; pinned to L2 elsewhere so
        validation/test targets stay fixed and comparable across arms.
        """
        if not self.augment_prompts:
            return "L2"
        return (self._prompt_rng or random).choice(reasoning_prompts.LEVELS)

    def sample_reasoning(self, name: str, key: str | None = None,
                         level: str | None = None) -> str | None:
        """Return a reasoning template from reasoning_prompts.py.

        `key` indexes per-subtask banks (e.g. DIGIT_TASK_REASONING['mirror']);
        banks that vary only by level are addressed without one. Entry 0 of the
        level is the canonical phrasing and is returned whenever augmentation is
        off, so eval targets are fixed; the train split samples the whole list.
        Returns None when no bank/level exists.
        """
        bank = getattr(reasoning_prompts, name, None)
        if key is not None and isinstance(bank, dict) and key in bank:
            bank = bank[key]
        if not isinstance(bank, dict):
            return None
        variants = bank.get(level or self.pick_reasoning_level())
        if not variants:
            return None
        if not self.augment_prompts:
            return variants[0]
        return (self._prompt_rng or random).choice(variants)

    def __init__(self, height: int, width: int, line_width=3, point_radius=5, fill_color="black", margin=10, origin="top-left"):
        assert origin in ["top-left"], "Currently only supports top-left origin"
        self.height = height # image height
        self.width = width # image width
        self.line_width = line_width
        self.point_radius = point_radius
        self.fill_color = fill_color
        self.margin = margin # keep image border clear
        self.origin = origin
        self.scoring_fn = None # string name of scoring function, e.g. gt_compare
    
    def get_scoring_fn(self):
        assert self.scoring_fn is not None, "Scoring function is not set for this benchmark!"
        return self.scoring_fn

    def create_reasoning(self, single_sample) -> str:
        '''
        Optional plain-text derivation prepended to the assistant target when
        the dataset is generated with `--reasoning_text`. Empty string (the
        default) leaves the target byte-identical to the non-reasoning build.
        '''
        return ""

    def get_scoring_meta(self, single_sample) -> dict | None:
        '''
        Optional per-sample metadata consumed by the scoring function at eval
        time (exported as `scoring_meta` on each sample). Benchmarks whose
        scoring only needs the pred/gt strings return None (default).
        '''
        return None

    def get_class_name(self, single_sample) -> str:
        '''
        Optional class name / descriptor to export in raw json samples.
        '''
        return ""

    def get_all_classes(self, single_sample) -> list[str] | None:
        '''
        Optional list of all classes in the reference dataset.
        '''
        return None
    
    def get_canvas_size_to_export(self) -> int | None:
        '''
        Returns the canvas size to export with the data.
        Default is self.width for tasks with reference images.
        Override to return None for tasks without reference images.
        '''
        return self.width
    
    @abstractmethod
    def create_dataset_split(self, seed, splits=["test", "validation"], num_samples=[10, 10]) -> Dict[str, List]:
        '''
        For each split in splits, create a list of n raw data samples where n is the corresponding number of samples in num_samples
        
        e.g. For LineBetweenTwoPointsBenchmark, a single raw data sample is of the form (x, y) so this method called with 
        splits=["test", "validation"] and num_samples=[2, 1] would return:
                    {"test": [(point1_a, point1_b), (point2_a, point2_b)], "validation": [(point1_a, point1_b)]}
                    
        Each raw sample should be compatible with the format expected by the single_sample arguments of other methods in the class
        '''
        pass
    
    @abstractmethod
    def create_single_random_sample(self, seed) -> str:
        '''
        Returns a random example of a raw data sample that can be fed in as "single_sample" to the methods below
        '''
        raise NotImplementedError

    @abstractmethod
    def create_fewshot_payload(self, image_dir: str, seed: int) -> tuple[str, str, str | None]:
        '''
        Builds and saves few-shot assets.
        Returns (fewshot_query, fewshot_answer, fewshot_image_path).
        '''
        raise NotImplementedError
    
    def create_example_answer(self) -> str:
        '''
        Returns an example of a user response (output-format hint)
        '''
        return self.sample_prompt("OUTPUT_FORMAT_EXAMPLE_PROMPT", OUTPUT_FORMAT_EXAMPLE_PROMPT)

    
    def create_system_prompt(self, single_sample) -> str:
        '''
        Returns the system prompt based on a single data sample
        '''
        return self.sample_prompt("GENERAL_SYSTEM_PROMPT", GENERAL_SYSTEM_PROMPT)

    def create_user_preamble(self, single_sample) -> str:
        '''
        Returns the dataset-specific user preamble based on a single data sample.
        Tasks with a non-standard canvas hint (or extra context) override this.
        '''
        return self.sample_prompt("USER_PREAMBLE", USER_PREAMBLE).format(
            canvas_size_if_needed=f"Canvas size: {self.width}x{self.height}. "
        )

    @abstractmethod
    def create_user_task(self, single_sample) -> str:
        '''
        Returns the task-specific user query based on a single data sample
        '''
        raise NotImplementedError

    def create_user_prompt(self, single_sample) -> str:
        '''
        Returns the merged user prompt based on a single data sample
        '''
        return self.create_user_task(single_sample) + self.create_user_preamble(single_sample)
    
    @abstractmethod
    def create_gt(self, point_list) -> str:
        '''
        Returns the ground truth user response expected
        '''
        raise NotImplementedError
    
    @abstractmethod
    def create_grid_image(self, single_sample) -> Image.Image:
        '''
        Returns a single grid image based on the raw data sample
        This is the image fed into the VLM
        '''
        raise NotImplementedError
    
    @abstractmethod
    def getSaveName(self) -> str:
        '''
        Returns the name of the directory to save the benchmark
        '''
        raise NotImplementedError

def generate_benchmark_dataset(benchmark: SketchBenchmark, root_data: str, splits=["test", "validation"], num_samples=[10, 10], model_class=None, seed=42, add_reasoning=False, augment_prompts=False, reasoning_text=False, augmented_bank="v1", save_name=None):
    '''
    root_data: path for saving data
    model_class: the class of model to generate data for
    add_reasoning: wrap assistant targets with an empty <think></think> block (for Thinking checkpoints)
    reasoning_text: prepend the task's plain-text derivation (create_reasoning) to the
        assistant target. Independent of add_reasoning: the text goes in front of
        <answer> with NO <think> wrapper, matching the SFT-C target format.
        Applied to every split; the phrasing is paraphrased on train only.
    augment_prompts: sample paraphrased prompts (from augmented_prompts.py) per sample.
        Applied to the train split only; test/validation stay on the canonical
        prompt so eval remains comparable. The few-shot payload also stays canonical.
    '''
    # One model_class = one pre-tokenized tree; its processor and render settings live in
    # vlm_drawing/data/model_families.py (Qwen3-VL-Instruct, Qwen2.5-VL-Instruct, Qwen3.8, Gemma4).
    processor = None
    template_kwargs = {}
    family = None
    if model_class:
        family = get_model_family(model_class)
        processor = AutoProcessor.from_pretrained(family.processor, **family.processor_kwargs)
        template_kwargs = dict(family.template_kwargs)

    # save_name lets one benchmark class write to a variant folder (e.g. the _v3
    # reasoning build) without clobbering the original.
    out_name = save_name or benchmark.getSaveName()
    save_dir = os.path.join(root_data, str(model_class), out_name)
    image_dir = os.path.join(save_dir, "images")
    os.makedirs(image_dir, exist_ok=True)
    if model_class and os.path.exists(os.path.join(save_dir, "stats.txt")): os.remove(os.path.join(save_dir, "stats.txt"))

    # Seed a dedicated RNG for prompt sampling (deterministic given `seed`).
    # Each benchmark is owned by a single generation thread, so this is safe.
    # Keep augmentation off for the few-shot payload so it stays canonical.
    benchmark._prompt_rng = random.Random(seed)
    benchmark.augmented_bank = augmented_bank
    benchmark.augment_prompts = False
    fewshot_query, fewshot_answer, fewshot_image_path = benchmark.create_fewshot_payload(image_dir=image_dir, seed=0)

    dataset_raw_split = benchmark.create_dataset_split(seed=seed, splits=splits, num_samples=num_samples)
    for split_name, data_samples in dataset_raw_split.items():
        # Augment train-split prompts only; keep test/validation canonical.
        benchmark.augment_prompts = augment_prompts and split_name == "train"
        context_lengths = []

        # --- Prepare tokenized output dir early ---
        if model_class:
            tokenized_split_dir = os.path.join(save_dir, f"tokenised_{split_name}")
            os.makedirs(tokenized_split_dir, exist_ok=True)
            sample_index = []

        # --- Stream JSON samples to disk instead of accumulating ---
        json_path = os.path.join(save_dir, f"{split_name}.json")
        json_file = open(json_path, "w")
        json_file.write("[\n")

        for id, data_sample in tqdm(enumerate(data_samples)):
            img_name = f"{split_name}_{id}.png"
            img_path = os.path.join(image_dir, img_name)

            img = benchmark.create_grid_image(data_sample)

            system_prompt = benchmark.create_system_prompt(data_sample)
            user_preamble = benchmark.create_user_preamble(data_sample)
            user_task = benchmark.create_user_task(data_sample)
            gt = benchmark.create_gt(data_sample)
            reasoning = benchmark.create_reasoning(data_sample) if reasoning_text else ""
            example = benchmark.create_example_answer()
            all_classes = benchmark.get_all_classes(data_sample)
            if all_classes is None or len(all_classes) == 0:
                all_classes = ["NO_CLASS"]
            else:
                all_classes = [str(class_name) for class_name in all_classes]

            image_value = img_path if img is not None else None
            sample = SketchBenchmarkSample(
                id=id,
                system_prompt=system_prompt,
                user_preamble=user_preamble,
                user_task=user_task,
                fewshot_query=fewshot_query,
                fewshot_answer=fewshot_answer,
                image=image_value,
                gt=gt,
                example=example,
                fewshot_image=fewshot_image_path,
                scoring_fn=benchmark.get_scoring_fn(),
                class_name=benchmark.get_class_name(data_sample),
                all_classes=all_classes,
                benchmark_name=out_name,
                canvas_size=benchmark.get_canvas_size_to_export(),
                scoring_meta=benchmark.get_scoring_meta(data_sample),
                reasoning=reasoning,
            )

            # --- Stream JSON: write each sample immediately ---
            sample_dict = asdict(sample)
            if id > 0:
                json_file.write(",\n")
            json.dump(sample_dict, json_file, indent=2)

            # Save image before tokenization
            if img is not None:
                img.save(img_path)
                img.close()  # <-- free PIL memory immediately
                del img

            if model_class:
                chat_message = format_data(sample, model_class, add_reasoning=add_reasoning)["messages"]
                tokenized_chat_data = pre_tokenize_as_chat(chat_message, processor, template_kwargs, family)

                # --- Save immediately, don't accumulate ---
                sample_pt_path = os.path.join(tokenized_split_dir, f"{id}.pt")
                torch.save(tokenized_chat_data, sample_pt_path)
                sample_index.append(sample_pt_path)
                context_lengths.append(len(tokenized_chat_data["input_ids"]))

                # --- Free memory immediately ---
                del tokenized_chat_data
                del chat_message

            del sample, sample_dict

        # Close streaming JSON
        json_file.write("\n]")
        json_file.close()

        num_samples_in_split = len(data_samples)
        # Free the raw data samples for this split
        del data_samples

        if num_samples_in_split > 0:
            print(f"Exported split '{split_name}': {num_samples_in_split} samples -> {json_path}")

        if model_class:
            # Save index file
            index_path = os.path.join(save_dir, f"{split_name}_indexes.json")
            with open(index_path, "w") as f:
                json.dump({"sample_paths": sample_index}, f, indent=2)

            if num_samples_in_split > 0:
                print(f"Index file created: {index_path}")
                with open(os.path.join(save_dir, "stats.txt"), "a") as f:
                    p90 = int(np.percentile(context_lengths, 90))
                    p95 = int(np.percentile(context_lengths, 95))
                    p99 = int(np.percentile(context_lengths, 99))
                    over_2048 = sum(1 for x in context_lengths if x > 2048)
                    f.write(f"{split_name}: mean={np.mean(context_lengths):.2f}, median={np.median(context_lengths):.2f}, "
                            f"p90={p90}, p95={p95}, p99={p99}, max={max(context_lengths)}, min={min(context_lengths)}, "
                            f"over_2048={over_2048}/{len(context_lengths)} ({100*over_2048/len(context_lengths):.1f}%)\n")
            del sample_index, context_lengths

def format_data(sketchSample: SketchBenchmarkSample, model_class: str, add_reasoning: bool = False):
    # Thinking checkpoints expect the assistant turn to open with a <think>...</think>
    # block before the answer. We prepend an empty one so SFT keeps that structure
    # intact (and so reasoning traces can later be dropped into the block unchanged).
    #
    # The SINGLE newline in "<think>\n</think>" is deliberate. The Qwen3 Thinking
    # chat template emits "<think>\n" as its generation prompt, which tokenizes as
    # [<think>, \n] = [151667, 198]. The target must continue from exactly that
    # boundary. Using "<think>\n\n" instead tokenizes the gap as the single token
    # [271] (\n\n), so the inference prompt ([..., 151667, 198]) is NOT a token
    # prefix of the trained sequence ([..., 151667, 271, ...]). That pushes the
    # model off-distribution on the very first generated token — it dumps the
    # answer inside the think block and emits a stray </think>. With a single \n
    # the prompt is a clean prefix and the model's first emitted token is </think>.
    #
    # `reasoning` (v3 digit datasets) is a plain-text derivation that goes in
    # FRONT of <answer> with no tags of its own — SFT-C trains on bare <answer>
    # targets, so the derivation must live in the same untagged region. It
    # composes with add_reasoning: with both on, the text sits inside the think
    # block instead.
    answer_text = f"{sketchSample.reasoning}\n{sketchSample.gt}" if sketchSample.reasoning else sketchSample.gt
    gt_text = f"<think>\n</think>\n\n{answer_text}" if add_reasoning else answer_text
    # The message layout (list-of-parts system turn, image before text in the user turn) is the
    # same for every family; each family's chat template renders it.
    if model_class in MODEL_FAMILIES:
        user_content = []
        if sketchSample.image:
            user_content.append(
                {
                    "type": "image",
                    "image": Image.open(sketchSample.image),
                }
            )
        user_content.append(
            {
                "type": "text",
                "text": sketchSample.user_task + sketchSample.user_preamble,
            }
        )
        return {
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": sketchSample.system_prompt,
                    }
                ],
            },
            {
                "role": "user",
                "content": user_content,
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": gt_text
                    }
                ],
            },
            ]
        }
    else:
        raise Exception(f"No message template found for {model_class}")


def _message_images(chat_message):
    """PIL images of a chat message, in order, as RGB. The non-Qwen counterpart of
    qwen_vl_utils.process_vision_info: no resize, the family's own processor does that."""
    return [
        part["image"].convert("RGB")
        for message in chat_message if isinstance(message.get("content"), list)
        for part in message["content"] if part.get("type") == "image"
    ]


def pre_tokenize_as_chat(chat_message, processor, template_kwargs=None, family: ModelFamily | None = None):
    '''
    Given a formatted chat message, tokenize.
    The output dimensions:
    - input_ids:      [seq_len]
    - attention_mask: [seq_len]
    - labels:         [seq_len]
    - pixel_values:   (model-specific)
    - image_grid_thw: [1, 3] (Qwen families; empty otherwise)
    - plus family.extra_keys (e.g. image_position_ids for Gemma 4)

    family: the ModelFamily of the tree being built (vlm_drawing/data/model_families.py). It decides how
    images are extracted and what is stored on top of the common keys. None keeps the historical
    Qwen behaviour.

    template_kwargs: extra kwargs for apply_chat_template, passed to BOTH renderings.
    Needed by thinking-by-default families: Qwen3.8's template ends its generation prompt
    with "<think>\n" but renders the full turn as "<think>\n\n</think>...", and the
    "\n"+"\n" pair merges into the single token 271, so the prompt is NOT a token prefix
    of the full sequence and the assertion below fires. `enable_thinking=False` makes the
    template self-consistent and supervises exactly the assistant target. That is the same
    convention we already use for Qwen3-VL, whose data is tokenized with the *Instruct*
    processor even though the trained LoRAs are Thinking checkpoints (the Thinking template
    fails this assertion too, for the identical reason).
    '''
    template_kwargs = template_kwargs or {}
    if processor.tokenizer.pad_token is None:
        raise Exception("No padding token set")
        
    full_processed_text = processor.apply_chat_template(
        chat_message, tokenize=False, add_generation_prompt=False, **template_kwargs
    )
    
    # apply chat template, don't tokenize yet (we need the images)
    prompt_only_processed_text = processor.apply_chat_template(
        # no assistant reponse
        chat_message[:-1], tokenize=False, add_generation_prompt=True, **template_kwargs
    )
    
    if family is None or family.qwen_vision:
        image_inputs, video_inputs = process_vision_info(chat_message)
    else:
        image_inputs, video_inputs = _message_images(chat_message), []
    image_inputs = image_inputs or []
    video_inputs = video_inputs or []
    has_image = len(image_inputs) > 0

    # only tokenize, no padding yet since we don't have batches
    if has_image:
        image = image_inputs[0]
        full_inputs = processor(
            text=[full_processed_text],
            images=[image],
            padding=False,
            return_tensors="pt",
        )

        prompt_inputs = processor(
            text=[prompt_only_processed_text],
            images=[image],
            padding=False,
            return_tensors="pt",
        )
    else:
        full_inputs = processor(
            text=[full_processed_text],
            padding=False,
            return_tensors="pt",
        )

        prompt_inputs = processor(
            text=[prompt_only_processed_text],
            padding=False,
            return_tensors="pt",
        )
    
    # Squeeze batch dimension from all tensors (processor returns [1, ...] format)
    input_ids = full_inputs["input_ids"].squeeze(0)  # [1, seq_len] -> [seq_len]
    attention_mask = full_inputs["attention_mask"].squeeze(0)  # [1, seq_len] -> [seq_len]
    
    # pixel/image tensors are missing for text-only prompts
    pixel_values = full_inputs.get("pixel_values", torch.empty((0,), dtype=torch.long))
    image_grid_thw = full_inputs.get("image_grid_thw", torch.empty((0,), dtype=torch.long))
    mm_token_type_ids = full_inputs.get("mm_token_type_ids")
    if mm_token_type_ids is None:
        mm_token_type_ids = torch.zeros_like(input_ids)
    else:
        mm_token_type_ids = mm_token_type_ids.squeeze(0)  # [1, seq_len] -> [seq_len]

    # Compute assistant mask: find where assistant response starts in token sequence
    prompt_len = prompt_inputs["input_ids"].shape[1]
    full_len = full_inputs["input_ids"].shape[1]
    assert torch.equal(full_inputs["input_ids"][0, :prompt_len], prompt_inputs["input_ids"][0])
    # Create labels: -100 for prompt tokens, token ids for assistant response
    labels = input_ids.clone()
    labels[:prompt_len] = -100

    if family is not None and family.pixel_dtype is not None and pixel_values.numel() > 0:
        pixel_values = pixel_values.to(family.pixel_dtype)

    sample = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "pixel_values": pixel_values,
        "labels": labels,
        # "kind": "chat",
        "image_grid_thw": image_grid_thw,
        "mm_token_type_ids": mm_token_type_ids
        # "full_text": full_processed_text,
    }
    # Family-specific processor outputs, batched by the collator the same way as pixel_values.
    # Empty for text-only samples.
    for key in (family.extra_keys if family is not None else ()):
        sample[key] = full_inputs.get(key, torch.empty((0,), dtype=torch.long))
    return sample

def generate_random_polygons(rng, width, height, margin, min_sides, max_sides, is_random_center):
    """
    Generate points that form a clear, visible shape on a canvas [height x width]
    Cannot draw within margin of the canvas edge
    Uses an rng object passed in
    
    Returns array of shape [num_points, 2]
    """
    MARGIN = margin
    center_margin = min(width, height)//4 # provide a little buffer for the circle center
    
    # Method 1: Generate points around a circle (most reliable)
    if is_random_center:
        center = rng.integers(low=(center_margin, center_margin), high=(width - center_margin, height - center_margin), size=(2,)) 
    else:
        center = np.array([width // 2, height // 2])

    # Random radius that fits within margins
    max_radius = min(center[0] - MARGIN, center[1] - MARGIN, width-center[0]-MARGIN, height-center[1]-MARGIN)
    min_radius = max(max_radius * 0.5, MARGIN)
    radius = rng.uniform(min_radius, max_radius)
    if radius == 0:
        raise Exception("Cannot generate shape with radius 0")
    
    # Generate points around circle with some randomness
    number_sides = rng.integers(low=min_sides, high=max_sides, endpoint=True)
    return generate_polygon_vertices(rng, radius, center, number_sides, width, height, MARGIN)

def generate_polygon_vertices(rng, radius, center, number_of_sides, width, height, margin):
    '''
    Generates a polygon with number of sides in a circle with specified radius at center
    '''
    MARGIN = margin
    # Generate points around circle with some randomness
    points = []
    angle_step = 2 * np.pi / number_of_sides
    start_angle = rng.uniform(0, 2 * np.pi)
    
    for i in range(number_of_sides):
        angle = start_angle + i * angle_step
        # Add some randomness to radius and angle
        r = radius * rng.uniform(0.8, 1.2)
        a = angle + rng.uniform(-angle_step * 0.2, angle_step * 0.2)
        
        x = center[0] + r * np.cos(a)
        y = center[1] + r * np.sin(a)
        
        # Clamp to canvas bounds
        x = np.maximum(MARGIN, np.minimum(width - MARGIN, x))
        y = np.maximum(MARGIN, np.minimum(height - MARGIN, y))
        points.append([int(x), int(y)])
        
    # points is currently a num_points list of size-2 arrays 
    points_np = np.array(points) # [num_points, 2]
    
    return points_np

def generate_ellipse(center, radius_x, radius_y):
    turnFrequency = 50
    vertices = []
    for i in range(turnFrequency):
        turnAngle = (2*np.pi) * (i/turnFrequency)
        next_vertex_x = int(center[0] + np.cos(turnAngle) * radius_x)
        next_vertex_y = int(center[1] - np.sin(turnAngle) * radius_y)
        vertices.append([next_vertex_x, next_vertex_y])
    
    return np.array(vertices)