from vlm_drawing.evaluation.logger import log_raw_predictions, log_benchmark_overview
import torch
from accelerate import PartialState
from vlm_drawing.evaluation.distributed_inference import distributed_inference
from transformers.integrations import WandbCallback
from transformers import CLIPModel, CLIPProcessor

from vlm_drawing.evaluation.scoring_fn import gt_compare, gt_compare_digits, gt_compare_digits_box, perpendicular_acc, vllm_judge_function, CLIPScore, classify_shape_and_position
from vlm_drawing.evaluation.rendering_fn import render_predictions, render_predictions_with_bg, render_place_digits, render_perps, render_vlm_judge, render_clipscore, render_classify_shape_and_position
from vlm_drawing.evaluation.logger import get_table_columns

SCORING_FN_MAPPING = {
    "gt_compare": gt_compare,
    "perpendicular_acc": perpendicular_acc,
    "gt_compare_with_bg": gt_compare,
    "gt_compare_place": gt_compare,
    "gt_compare_digits": gt_compare,  # chamfer-only for now; answer-digit identity accuracy scraped (restore: -> gt_compare_digits)
    "gt_compare_digits_box": gt_compare_digits_box,
    "VLM_as_judge": vllm_judge_function,
    "CLIPScore": CLIPScore,
    "Classify_shape_and_position": classify_shape_and_position,
    "Skip": lambda results: ({}, results),
}

RENDERING_FN_MAPPING = {
    "gt_compare": render_predictions,
    "gt_compare_with_bg": render_predictions_with_bg,
    "gt_compare_place": render_place_digits,
    "gt_compare_digits": render_predictions_with_bg,
    "gt_compare_digits_box": render_predictions_with_bg,
    "perpendicular_acc": render_perps,
    "VLM_as_judge": render_vlm_judge,
    "CLIPScore": render_clipscore,
    "Classify_shape_and_position": render_classify_shape_and_position,
    "Skip": render_predictions_with_bg,
}

class EvalCallback(WandbCallback):

    def __init__(self, trainer, tokenizer, datasets, output_dir, eval_samples, batch_size, model_name, trigger_key, skip_fewshot):
        super().__init__()
        self.trainer = trainer
        self.processor = tokenizer
        self.eval_samples = eval_samples
        self.batch_size = batch_size
        self.model_name = model_name
        self.datasets_to_eval = datasets
        self.trigger_key = trigger_key
        self.output_dir = output_dir
        self.clip_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch16").to(self.clip_device)
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16")
        self.clip_model.eval()
        self.skip_fewshot = skip_fewshot
        self.tables = {
            f"{benchmark_mode}/Overall_{dataset_name}": self._wandb.Table(columns=get_table_columns())
            for benchmark_mode in ("Benchmark-Fewshot", "Benchmark-Zeroshot")
            for dataset_name in self.datasets_to_eval
        }
        self.benchmark_overview_tables = {
            f"{benchmark_mode}/BenchmarkOverview": self._wandb.Table(columns=["step"])
            for benchmark_mode in ("Benchmark-Fewshot", "Benchmark-Zeroshot")
        }

    def _safe_step(self, step):
        """Return a step that is >= current wandb run.step to avoid monotonicity warnings.

        Keeps the original trainer step in table rows for provenance, but ensures
        WandB writes use a non-decreasing step value.
        """
        try:
            run = getattr(self._wandb, "run", None)
            if run is None:
                return step
            current = getattr(run, "step", None)
            if current is None:
                return step
            return step if step >= current else current
        except Exception:
            return step

    def on_train_end(self, args, state, control, **kwargs):
        print("Saving.")
        distributed_state = PartialState()
        if distributed_state.is_main_process:
            self.trainer.save_model(self.output_dir)

        distributed_state.wait_for_everyone()

        print("Running Final Evaluation.")
        self.evaluate(include_example=False, step=state.global_step)

    def on_log(self, args, state, control, logs=None, **kwargs):
        return control
                
    # def on_evaluate(self, args, state, control, **kwargs):
    #     if self.trigger_key in state.log_history[-1]:  # check if last eval was the one we use as trigger
    #         is_first_eval = state.global_step == 0
    #         if is_first_eval:
    #             print("[Info]: Running Initial Evaluation (with example).")
    #         self.evaluate(include_example=is_first_eval, step=state.global_step)


    def evaluate(self, step, include_example=False):
        """
        Run evaluation and log current-batch predictions.
        """
        distributed_state = PartialState()
        dataset_items = list(self.datasets_to_eval.items())
        safe_step = self._safe_step(step)
    
        for do_fewshot in ([True, False] if not self.skip_fewshot else [False]): 
            benchmark_mode = "Benchmark-Fewshot" if do_fewshot else "Benchmark-Zeroshot"
            benchmark_overview_key = f"{benchmark_mode}/BenchmarkOverview"
            aggregated_gt_metrics = {}

            for dataset_name, test_dataset in dataset_items:
                wandbkey = f"{benchmark_mode}/Overall_{dataset_name}"
                
                torch.cuda.empty_cache()
                results = distributed_inference(
                    title=f"Benchmarking {dataset_name} ({'fewshot' if do_fewshot else 'zeroshot'})",
                    dataset=test_dataset, 
                    processor=self.processor, 
                    model=self.trainer.model, 
                    eval_samples=self.eval_samples, 
                    batch_size=self.batch_size,
                    model_name=self.model_name,
                    include_example=include_example,
                    is_fewshot=do_fewshot,
                )
                
                dataset_scoring_fn = test_dataset["scoring_fn"][0]
                scoring_fn = SCORING_FN_MAPPING.get(dataset_scoring_fn)
                rendering_fn = RENDERING_FN_MAPPING.get(dataset_scoring_fn)
                if scoring_fn is None or rendering_fn is None:
                    raise Exception(f"Invalid scoring function specified in dataset {dataset_name}: {dataset_scoring_fn}")
                
                if distributed_state.is_main_process and results is not None:
                    if dataset_scoring_fn == "CLIPScore":
                        gt_metrics, results = scoring_fn(results, clip_model=self.clip_model, clip_processor=self.clip_processor, device=self.clip_device)
                    else:
                        gt_metrics, results = scoring_fn(results)
                    rendered_imgs = rendering_fn(results)

                    for idx, r in enumerate(results):
                        r["step"] = step
                        r["rendered_pred"] = rendered_imgs[idx]

                    self.tables[wandbkey] = log_raw_predictions(
                        results,
                        self.output_dir,
                        wandb_logger=self._wandb,
                        wandbkey=wandbkey,
                        wandb_table=self.tables[wandbkey],
                        step=safe_step,
                        total_steps=self.trainer.state.max_steps,
                    )

                    aggregated_gt_metrics.update({
                        f"{dataset_name}/{key}": value
                        for key, value in gt_metrics.items()
                        if "error" not in key.lower()
                    })
                    
                    self._wandb.log({f"{benchmark_mode}/Rendering_{dataset_name}": rendered_imgs}, step=safe_step, commit=False)
                    for key, value in gt_metrics.items():
                        self._wandb.log({f"{benchmark_mode}/{key}_{dataset_name}": value}, step=safe_step, commit=False)
            
            distributed_state.wait_for_everyone()
            if distributed_state.is_main_process and aggregated_gt_metrics:
                self.benchmark_overview_tables[benchmark_overview_key] = log_benchmark_overview(
                    gt_metrics=aggregated_gt_metrics,
                    wandb_logger=self._wandb,
                    wandbkey=benchmark_overview_key,
                    wandb_table=self.benchmark_overview_tables[benchmark_overview_key],
                    step=safe_step,
                )
                    
        if distributed_state.is_main_process:
            self._wandb.log({}, step=safe_step, commit=True)

        distributed_state.wait_for_everyone()