from accelerate import PartialState
from accelerate.utils import gather_object
from tqdm import tqdm
import torch
from PIL import Image

from vlm_drawing.evaluation.commercials_inference import MAX_TOKENS_WINDOW
from vlm_drawing.utils import inference_qwen, parse_markup, prepare_data_qwen

# from lm_eval.models.huggingface import HFLM_Accelerate

def parse_coords(string):
    """Parse space-separated coords '100 100 150 150...' and return ["M", x, y, "L", x, y, ...]"""
    nums = string.strip().split()
    result = []
    is_correct = True
    for i in range(0, len(nums), 2):
        if i + 1 < len(nums):
            try:
                float(nums[i]), float(nums[i+1])
                result.extend(["M" if i == 0 else "L", nums[i], nums[i+1]])
            except ValueError:
                is_correct = False
                continue
    result = [result] # wrap in list to match expected output format
    return result, is_correct


# Parser inference helper removed — project standardizes on markup parsing.


def _count_tokens(text: str, processor) -> int:
    """Count tokens with the model tokenizer when available, with a safe fallback."""
    tokenizer = getattr(processor, "tokenizer", processor)
    if tokenizer is not None and hasattr(tokenizer, "encode"):
        try:
            return len(tokenizer.encode(text, add_special_tokens=False))
        except TypeError:
            return len(tokenizer.encode(text))
    # Fallback approximation for rare processors without encode().
    return max(1, len(text) // 4)


def distributed_inference(dataset, processor, model, eval_samples, batch_size, model_name, include_example, title="Distributed Inference", is_fewshot=False) -> tuple[dict, list]: 
    """
    Distributed evaluation using Accelerate.
    Return a list where each element is a prediction, with the respecting GT 
    and the score function used to compute the metrics
    """
    state = PartialState()
    
    model = model.to(state.device)

    total_samples = min(eval_samples, len(dataset))
    sampled_dataset = dataset.shuffle(seed=42).select(range(total_samples))

    # Use one token budget for the whole eval pass to reduce per-batch latency skew.
    # We set it from GT token statistics with a multiplier and a hard cap.
    gt_token_lengths = [_count_tokens(gt, processor) for gt in sampled_dataset["gt"]]
    sorted_gt_lens = sorted(gt_token_lengths)
    p95_index = int(0.95 * (len(sorted_gt_lens) - 1)) if sorted_gt_lens else 0
    p95_len = sorted_gt_lens[p95_index] if sorted_gt_lens else 256
    max_tokens = int(p95_len * 1.3)
    max_tokens = max(MAX_TOKENS_WINDOW[0], min(max_tokens, MAX_TOKENS_WINDOW[1]))
    
    system_prompt = dataset["system_prompt"][0]
    format_example = dataset["example"][0] if include_example else ""
    
    results = []
    predicted_token_counts = []
    with state.split_between_processes(sampled_dataset) as local_data:

        pbar = tqdm(
            range(0, len(local_data), batch_size),
            desc=title,
            disable=(not state.is_main_process),
            leave=True,
        )
        
        for i in pbar:
            batch = local_data.select(list(range(i, min(i+batch_size, len(local_data)))))
            
            assert len(batch["image"]) == len(batch["gt"])
            assert len(batch["image"]) == len(batch["user_preamble"])
            assert len(batch["image"]) == len(batch["user_task"])
            
            gts = [s["gt"] for s in batch]
            scoring_fn = [s["scoring_fn"] for s in batch]
            chat_messages = []
            for s in batch:
                if is_fewshot:
                    fewshot_user_content = []
                    if s.get("fewshot_image"):
                        fewshot_user_content.append(Image.open(s["fewshot_image"]))
                    fewshot_user_content.append(
                        s.get("fewshot_query", "") + s["user_preamble"] + ("\n" + format_example if format_example else "")
                    )

                    current_user_content = []
                    if s.get("image"):
                        current_user_content.append(Image.open(s["image"]))
                    current_user_content.append(s["user_task"])

                    chat_messages.append([
                        {"role": "system", "content": [system_prompt]},
                        {
                            "role": "user",
                            "content": fewshot_user_content,
                        },
                        {"role": "assistant", "content": [s.get("fewshot_answer", s.get("fewshot_text", ""))]},
                        {"role": "user", "content": current_user_content},
                    ])
                else:
                    user_text = s["user_task"] + s["user_preamble"]
                    if format_example:
                        user_text = user_text + "\n" + format_example
                    user_content = []
                    if s.get("image"):
                        user_content.append(Image.open(s["image"]))
                    user_content.append(user_text)
                    chat_messages.append([
                        {"role": "system", "content": [system_prompt]},
                        {"role": "user", "content": user_content},
                    ])

            inputs, input_chat_templates = prepare_data_qwen(
                "2.5" if "2.5" in model_name else "3", 
                chat_messages=chat_messages,
                processor=processor, 
                device=state.device,
                return_template=True,
            )
            
            preds = inference_qwen(model, processor, inputs, max_tokens=max_tokens)
            
            for batch_id, (p, gt, scoring) in enumerate(zip(preds, gts, scoring_fn)): 
                predicted_token_counts.append(_count_tokens(p, processor))
                is_error = False
                # Always use markup parser
                parser = parse_markup
                try:
                    pred_cmds, _ = parser(p)
                    assert len(pred_cmds) > 0, f"No predictions were valid: {p}"
                except Exception:
                    is_error = True

                results.append({
                        "raw_pred": p,
                        "raw_gt": gt,
                        "is_error": is_error,
                        "max_tokens": max_tokens,
                        "scoring_fn": scoring,
                        "metric_used": scoring,
                        "input_chat_template": input_chat_templates[batch_id] if input_chat_templates is not None else None,
                        # "image": batch["image"][batch_id],
                        "image_uri": batch["image"][batch_id],
                        "canvas_size": batch["canvas_size"][batch_id] if "canvas_size" in batch.column_names else None,
                        "fewshot_image": batch["fewshot_image"][batch_id] if is_fewshot and "fewshot_image" in batch.column_names else None,
                        "fewshot_image_uri": batch["fewshot_image"][batch_id] if is_fewshot and "fewshot_image" in batch.column_names else None,
                        "class_name": batch["class_name"][batch_id] if "class_name" in batch.column_names else None,
                        "all_classes": batch["all_classes"][batch_id] if "all_classes" in batch.column_names else None,
                        "benchmark_name": batch["benchmark_name"][batch_id] if "benchmark_name" in batch.column_names else None,
                        "scoring_meta": batch["scoring_meta"][batch_id] if "scoring_meta" in batch.column_names else None,
                    })

            if predicted_token_counts:
                avg_pred_tokens = sum(predicted_token_counts) / len(predicted_token_counts)
                max_pred_tokens = max(predicted_token_counts)
                pbar.set_postfix(
                    avg_pred_tokens=f"{avg_pred_tokens:.1f}",
                    max_pred_tokens=max_pred_tokens,
                    limit=max_tokens,
                )
                    
        state.wait_for_everyone()
        results = gather_object(results)
        if state.is_main_process:
            # print(f"[MAIN PROCESS] collected {len(results)} results from distributed processes")
            return results
    return None
