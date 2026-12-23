import os

import pandas as pd


def get_table_columns(): 
    return [
        "step",
        "progress",
        "input_chat_template",
        "image",
        "fewshot_image",
        "metric",
        "gt",
        "predictions",
        "class_name",
        "rendered_pred",
        "metric_value",
        "clipscore_top5",
        "metric_details",
        "good_format",
        "max_tokens",
    ]
METRIC_DESCRIPTIONS = {
    "gt_compare": "Chamfer on GT and Pred (sampled points)",
    "gt_compare_place": "Chamfer on GT and Pred (digit placement; context shown in gray)",
    "gt_compare_digits": "Chamfer + answer-digit identity accuracy",
    "perpendicular_acc": "Angle distance between GT and pred lines",
    "VLM_as_judge": "VLM as a Judge",
    "CLIPScore": "CLIP score",
    "Classify_shape_and_position": "Placeholder shape-position-bbox classifier",
}

def log_raw_predictions(
    results,
    output_dir,
    wandb_logger,
    wandbkey,
    wandb_table,
    step,
    total_steps=None,
):
    """Log current predictions as a compact dataframe-backed W&B table."""
    os.makedirs(output_dir, exist_ok=True)
    progress = 100 * (step / total_steps) if total_steps else None

    new_df = pd.DataFrame({
        "step": [r["step"] for r in results],
        "progress": [progress for r in results],
        "input_chat_template": [str(r["input_chat_template"]) for r in results],
        "image": [wandb_logger.Image(r["image_uri"]) if r.get("image_uri") else None for r in results],
        "fewshot_image": [wandb_logger.Image(r["fewshot_image_uri"]) if r.get("fewshot_image_uri") else None for r in results],
        "metric": [METRIC_DESCRIPTIONS.get(r["metric_used"], r["metric_used"]) for r in results],
        "gt": [str(r["raw_gt"]) for r in results],
        "predictions": [str(r["raw_pred"]) for r in results],
        "class_name": [r.get("class_name") for r in results],
        "rendered_pred": [r["rendered_pred"] for r in results],
        "metric_value": [r.get("metric_value") for r in results],
        "clipscore_top5": [r.get("clipscore_top5") for r in results],
        "metric_details": [r.get("metric_details", "") for r in results],
        "good_format": [not r["is_error"] for r in results],
        "max_tokens": [r["max_tokens"] for r in results],
    }, columns=get_table_columns())

    # One CSV per task. Upstream this was a constant "predictions.csv" written once per task,
    # so a nine-task run left only the last task's rows on disk.
    safe = str(wandbkey).replace("/", "__")
    csv_dir = os.path.join(output_dir, "predictions")
    os.makedirs(csv_dir, exist_ok=True)
    new_df.to_csv(os.path.join(csv_dir, f"{safe}.csv"), index=False)

    for row in new_df.itertuples(index=False, name=None):
        wandb_table.add_data(*row)

    table_to_log = wandb_logger.Table(columns=wandb_table.columns, data=list(wandb_table.data))
    wandb_logger.log({wandbkey: table_to_log}, step=step, commit=False)
    return table_to_log


def log_benchmark_overview(
    gt_metrics,
    wandb_logger,
    wandbkey,
    wandb_table,
    step,
):
    """Append one benchmark-level metrics row and log the full table."""
    metrics_to_log = gt_metrics

    existing_columns = list(wandb_table.columns)
    final_columns = list(existing_columns)
    for key in metrics_to_log:
        if key not in final_columns:
            final_columns.append(key)

    if final_columns != existing_columns:
        expanded_table = wandb_logger.Table(columns=final_columns)
        for row in wandb_table.data:
            row_dict = dict(zip(existing_columns, row))
            expanded_table.add_data(*[row_dict.get(col) for col in final_columns])
        wandb_table = expanded_table

    row_data = {"step": step, **metrics_to_log}
    wandb_table.add_data(*[row_data.get(col) for col in wandb_table.columns])

    table_to_log = wandb_logger.Table(columns=wandb_table.columns, data=list(wandb_table.data))
    wandb_logger.log({wandbkey: table_to_log}, step=step, commit=False)
    return table_to_log
