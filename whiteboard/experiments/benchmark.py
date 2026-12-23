import json
from pathlib import Path
import os
import shutil
import subprocess
import time
import torch
import wandb
import yaml
from datasets import load_dataset, DatasetDict
from transformers import CLIPModel, CLIPProcessor

from whiteboard.config.benchmark_config import BenchmarkConfigParser
from whiteboard.evaluation.commercials_inference import (
    commercials_inference,
    _load_local_qwen_backend,
    _load_vllm_offline_backend,
)
from whiteboard.evaluation.logger import (
    get_table_columns, log_benchmark_overview, log_raw_predictions,
)
from whiteboard.evaluation.offline import NullWandb, OfflineResultWriter
from whiteboard.evaluation.wandb_callback import RENDERING_FN_MAPPING, SCORING_FN_MAPPING
from whiteboard.utils import ANSWER_TAG_REPAIRS, add_wandb_tags
from whiteboard.paths import resolve


def _is_local_qwen(model_name: str) -> bool:
    """Heuristic: is this a local HF Qwen model (HF id or local merged dir)?"""
    if not model_name:
        return False
    lowered = model_name.lower()
    if ("gpt" in lowered or "claude" in lowered or "anthropic" in lowered
            or "gemini" in lowered):
        return False
    return "qwen" in lowered or "/" in model_name


def _autoprobe_nccl_p2p() -> None:
    """Turn NCCL P2P off on the RTX PRO 6000 nodes, where it hangs the first collective.

    MEASURED on gx33, 2026-11-15, inside a live allocation holding GPUs 0-3: a bare 4-rank
    torch all-reduce (`~/tmp/nccl_probe/allreduce.py`) TIMES OUT at 100 s with P2P on and
    completes in 0.24 s for 64 M floats with `NCCL_P2P_DISABLE=1`. Four vLLM TP4 benchmarks
    died of it first (3324083, 3324091, 3324051_8, 3324051_9): the workers print
    `pynccl is using nccl==...` and then spin at 100% GPU / 0% memory-controller / ~100 W with
    weights never loaded, where a healthy run prints the `custom_all_reduce` warning one second
    later. It is NOT about the tensor-parallel degree and NOT about whether the four GPUs are
    socket-local -- a straddling set (IDX 1-2,4-5) and a clean one (IDX 0-3) both hung, alone on
    the node and sharing it. `pretraining.sh` and `on_policy_distillation.sh` already force the
    same flag on RTX; this puts the benchmark path on the same footing.

    TP4 did complete with P2P on on gx31/gx32/gx35 (job 3292451), so SHM may cost bandwidth
    there. Correctness first: set `BENCH_P2P_FORCE=1` to keep P2P on, or `NCCL_P2P_DISABLE=1`
    to force SHM anywhere. A literal `NCCL_P2P_DISABLE=0` is ignored on purpose -- it is what
    `xl_benchmark.sh` passes by default (`${NCCL_P2P_DISABLE:-0}`), not a considered choice.
    """
    if os.environ.get("BENCH_P2P_FORCE", "").strip() not in ("", "0"):
        print("[nccl] BENCH_P2P_FORCE set -> leaving P2P enabled", flush=True)
        return
    explicit = os.environ.get("NCCL_P2P_DISABLE", "").strip()
    if explicit not in ("", "0"):
        print(f"[nccl] NCCL_P2P_DISABLE={explicit} set explicitly -> leaving it alone", flush=True)
        return
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=60).stdout
    except Exception as exc:  # no nvidia-smi, no GPUs, timeout
        print(f"[nccl] GPU probe unavailable ({exc}) -> leaving NCCL_P2P_DISABLE unset", flush=True)
        return
    names = [n.strip() for n in out.splitlines() if n.strip()]
    if any("RTX PRO 6000" in n for n in names):
        os.environ["NCCL_P2P_DISABLE"] = "1"
        print(f"[nccl] {len(names)}x {names[0]} -> NCCL_P2P_DISABLE=1 "
              f"(PCIe P2P hangs the first collective on these nodes; SHM transport)", flush=True)
    else:
        print(f"[nccl] {len(names)}x {names[0] if names else '?'} -> keeping P2P enabled", flush=True)

class Evaluator:
    def __init__(
        self,
        model_name,
        datasets,
        output_dir,
        eval_samples,
        batch_size,
        trigger_key,
        lora_adapter_path=None,
        skip_fewshot=False,
        eval_samples_overrides=None,
        use_vllm_offline=False,
        vllm_max_model_len=8192,
        vllm_gpu_mem_util=0.9,
        vllm_enforce_eager=True,
        vllm_tensor_parallel_size=1,
        vllm_temperature=0.0,
        vllm_top_p=1.0,
        vllm_seed=42,
        use_wandb=True,
    ):
        # `self.wb` is the real wandb module, or a no-op stand-in when wandb is off,
        # so the evaluation loop below never branches on it.
        self.wb = wandb if use_wandb else NullWandb()
        self.offline = OfflineResultWriter(output_dir)
        self.skip_fewshot      = skip_fewshot
        self.eval_samples      = eval_samples
        self.eval_samples_overrides = eval_samples_overrides or {}
        self.batch_size        = batch_size
        self.model_name        = model_name
        self.use_vllm_offline  = use_vllm_offline
        self.lora_adapter_path = lora_adapter_path
        self.datasets_to_eval  = datasets
        self.trigger_key       = trigger_key
        self.output_dir        = output_dir
        self.clip_device       = "cuda" if torch.cuda.is_available() else "cpu"
        self.clip_model        = CLIPModel.from_pretrained(
            "openai/clip-vit-base-patch16").to(self.clip_device).eval()
        self.clip_processor    = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16")

        # ── pick exactly one backend ───────────────────────────────────────
        self.backend = None
        if use_vllm_offline:
            if lora_adapter_path:
                raise ValueError(
                    "use_vllm_offline=True expects --model_name to be a MERGED "
                    "model directory; do not pass --peft_path. Run "
                    "scripts/merge_lora.py first."
                )
            self.backend = _load_vllm_offline_backend(
                model_name=model_name,
                max_model_len=vllm_max_model_len,
                gpu_mem_util=vllm_gpu_mem_util,
                enforce_eager=vllm_enforce_eager,
                tensor_parallel_size=vllm_tensor_parallel_size,
                temperature=vllm_temperature,
                top_p=vllm_top_p,
                seed=vllm_seed,
            )
        elif _is_local_qwen(model_name):
            self.backend = _load_local_qwen_backend(
                model_name=model_name, lora_adapter_path=lora_adapter_path,
            )
        # else: commercial API (GPT/Claude) — no preload, resolved per call

    def evaluate(self, prefix="", include_example=False):
        dataset_items = list(self.datasets_to_eval.items())
        tables = {
            f"{mode}/Overall_{n}": self.wb.Table(columns=get_table_columns())
            for mode in ("Benchmark-Fewshot", "Benchmark-Zeroshot")
            for n in self.datasets_to_eval
        }
        ov_tables = {
            f"{mode}/BenchmarkOverview": self.wb.Table(columns=["step"])
            for mode in ("Benchmark-Fewshot", "Benchmark-Zeroshot")
        }
        metrics_summary = {}

        for do_fewshot in ([False] if self.skip_fewshot else [True, False]):
            mode = "Benchmark-Fewshot" if do_fewshot else "Benchmark-Zeroshot"
            agg = {}
            reason_glob = {"with": 0, "total": 0}   # reasoning-re-introduction tally (this mode)
            for ds_name, ds in dataset_items:
                print(f"\n[{mode}] >>> {ds_name}")

                t0 = time.time()
                results = commercials_inference(
                    title=f"Benchmarking {ds_name}",
                    dataset=ds,
                    # A per-dataset override CAPS that dataset below the global count; it must
                    # never raise it above it, or --eval_samples stops being a ceiling. Every
                    # shipped config already satisfies this (small: 30 vs 60; large: 60 vs 100),
                    # so min() is a no-op there — but it makes a deliberately small
                    # --eval_samples (BENCH_EVAL_SAMPLES smoke tests) actually bound the run.
                    # Without it a 4-sample smoke still evaluated 30-60 samples on every
                    # training-peek task and timed out (jobs 2490535 / 2490694).
                    eval_samples=min(
                        self.eval_samples_overrides.get(ds_name, self.eval_samples),
                        self.eval_samples,
                    ),
                    batch_size=self.batch_size, model_name=self.model_name,
                    include_example=include_example, is_fewshot=do_fewshot,
                    model=self.backend,
                    use_vllm_offline=self.use_vllm_offline,
                    lora_adapter_path=self.lora_adapter_path,
                )
                print(f"  [time] infer:    {time.time()-t0:6.1f}s")

                fn_name = ds["scoring_fn"][0]
                scoring_fn  = SCORING_FN_MAPPING[fn_name]
                rendering_fn = RENDERING_FN_MAPPING[fn_name]
                if results is None:
                    continue

                # --- reasoning re-introduction: fraction of predictions with non-empty <think> ---
                n_reason = sum(bool(r.get("has_reasoning")) for r in results)
                reason_pct = 100.0 * n_reason / max(1, len(results))
                reason_glob["with"]  += n_reason
                reason_glob["total"] += len(results)
                print(f"  [reasoning] {ds_name}: {n_reason}/{len(results)} = {reason_pct:.1f}% re-introduced <think>")
                self.wb.log({f"{mode}/Reasoning_pct_{ds_name}": reason_pct})

                # Count <answer>-tag repairs for THIS task only (see utils.repair_answer_tags):
                # a repaired sample would otherwise have scored as an unrenderable miss, so the
                # count belongs next to the score, not hidden.
                ANSWER_TAG_REPAIRS["count"] = 0

                t0 = time.time()
                if fn_name == "CLIPScore":
                    gt_metrics, results = scoring_fn(
                        results, clip_model=self.clip_model,
                        clip_processor=self.clip_processor, device=self.clip_device)
                else:
                    gt_metrics, results = scoring_fn(results)
                print(f"  [time] score:    {time.time()-t0:6.1f}s  ({fn_name})")

                repairs = ANSWER_TAG_REPAIRS["count"]
                if repairs:
                    print(f"  [answer-repair] {ds_name}: wrapped bare <path> output in <answer> "
                          f"for {repairs} prediction(s)")
                    gt_metrics = dict(gt_metrics, answer_tag_repairs=repairs)

                metrics_summary[f"{mode}/{ds_name}"] = gt_metrics
                agg.update({f"{ds_name}/{k}": v for k, v in gt_metrics.items()
                            if "error" not in k.lower()})

                t0 = time.time()
                rendered = rendering_fn(results)
                print(f"  [time] render:   {time.time()-t0:6.1f}s  ({len(rendered)} imgs)")

                step = self.wb.run.step
                for idx, r in enumerate(results):
                    r["step"] = step
                    r["rendered_pred"] = rendered[idx]

                wkey = f"{mode}/Overall_{ds_name}"
                t0 = time.time()
                tables[wkey] = log_raw_predictions(
                    results, self.output_dir, wandb_logger=self.wb,
                    wandbkey=wkey, wandb_table=tables[wkey],
                    step=step, total_steps=None,
                )
                print(f"  [time] log_raw:  {time.time()-t0:6.1f}s")

                # Always write the per-sample record to disk, one JSONL per (mode, task), so a
                # published number can be audited without a wandb account.
                self.offline.write_task(mode, ds_name, results, gt_metrics)

                t0 = time.time()
                self.wb.log({f"{mode}/Rendering_{ds_name}": rendered})
                print(f"  [time] wandb_log:{time.time()-t0:6.1f}s")

            if reason_glob["total"] > 0:
                g_pct = 100.0 * reason_glob["with"] / reason_glob["total"]
                print(f"[{mode}] [reasoning] GLOBAL: {reason_glob['with']}/{reason_glob['total']} "
                      f"= {g_pct:.1f}% re-introduced <think>")
                self.wb.log({f"{mode}/Reasoning_pct_GLOBAL": g_pct})
                metrics_summary[f"{mode}/Reasoning_pct_GLOBAL"] = g_pct
                self.offline.add_metrics(f"{mode}/Reasoning_pct_GLOBAL", g_pct)

            if agg:
                ov_key = f"{mode}/BenchmarkOverview"
                t0 = time.time()
                ov_tables[ov_key] = log_benchmark_overview(
                    gt_metrics=agg, wandb_logger=self.wb,
                    wandbkey=ov_key, wandb_table=ov_tables[ov_key],
                    step=self.wb.run.step,
                )
                print(f"[{mode}] [time] overview: {time.time()-t0:6.1f}s")
                self.offline.add_metrics(f"{mode}/BenchmarkOverview", agg)
        print(f"[benchmark] wrote {self.offline.finish()}")
        return metrics_summary


def main(config, out_dir):
    cfg_path = config["data_params"]["data_path"]
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"Dataset config YAML not found: {cfg_path}")
    with open(cfg_path) as f:
        ds_cfg = yaml.safe_load(f)
    if "Test" not in ds_cfg or not isinstance(ds_cfg["Test"], dict) or not ds_cfg["Test"]:
        raise ValueError("Dataset config YAML must define a non-empty 'Test' mapping")

    model_class = config["model_params"]["model_class"]
    test_paths = {n: resolve(p, model_class) for n, p in ds_cfg["Test"].items()}

    # Optional per-dataset cap on evaluated samples (overrides --eval_samples); used to
    # keep the training-task sanity peeks small while the benchmark datasets run in full.
    eval_samples_overrides = ds_cfg.get("eval_samples_overrides") or {}
    unknown = set(eval_samples_overrides) - set(test_paths)
    if unknown:
        raise ValueError(f"eval_samples_overrides references unknown datasets: {sorted(unknown)}")
    # The data tree is keyed by model_class, so benchmarking a family whose tree was never
    # prepared fails here. load_dataset's own error names only the missing file, which does
    # not hint at the fix.
    missing = {n: p for n, p in test_paths.items() if not Path(p).exists()}
    if missing:
        first = sorted(missing)[0]
        raise FileNotFoundError(
            f"{len(missing)} of {len(test_paths)} benchmark files are missing for "
            f"model_class={model_class!r}, e.g. {missing[first]}\n"
            f"Prepare the tree for this family first:\n"
            f"  python scripts/prepare_data.py --dataset sketchingsquad/whiteboard-bench "
            f"--model_class {model_class} --out <your data root>/benchmark --raw_only"
        )
    vlm = DatasetDict({
        n: load_dataset("json", data_files={"data": p})["data"]
        for n, p in test_paths.items()
    })
    print("Test samples:")
    for n in test_paths:
        print(f"{n}: {len(vlm[n])}")

    # wandb is optional. Without it every per-sample prediction, its render and its score
    # still land on disk under <out_dir>/predictions/, one JSONL per task, plus metrics.json.
    # See whiteboard/evaluation/logger.py:OfflineResultWriter.
    if config.get("wandb", False):
        add_wandb_tags(",".join(test_paths.keys()))
    else:
        print("[benchmark] wandb disabled - results go to "
              f"{os.path.join(out_dir, 'predictions')} and {os.path.join(out_dir, 'metrics.json')}")

    # small vs large benchmark — surfaced as a top-level wandb config column so it
    # can be pinned/filtered in the UI (the two test sets are benchmark.yaml and
    # benchmark_large.yaml; large datasets live under .../benchmark_large/...).
    # table_1_benchmark.yaml is the paper table's task set: same 9 test files and the same
    # 100-sample caps as benchmark_large.yaml, just without the training-task peeks. Matching
    # on the substring "large" alone would tag it "small" and make it look like a
    # benchmark.yaml run in the wandb filter, which it is not.
    _cfg_base = os.path.basename(cfg_path).lower()
    benchmark_size = "large" if ("large" in _cfg_base or "table_1" in _cfg_base) else "small"
    print(f"[benchmark] data config: {os.path.basename(cfg_path)} -> benchmark_size={benchmark_size}")

    init = {"project": config["logging_params"]["project"],
            "entity":  config["logging_params"]["entity"],
            "name":    str(config["logging_params"]["run_name"]),
            "config":  config, "dir": out_dir}
    if config["logging_params"].get("id", False):
        init["id"] = config["logging_params"]["id"]
        init["resume"] = "allow"
    use_wandb = bool(config.get("wandb", False))
    if use_wandb:
        wandb.init(**init)

    # top-level config key (sibling of the nested params) for easy pin/filter
    if use_wandb:
        wandb.config["benchmark_size"] = benchmark_size

    evaluator = Evaluator(
        use_wandb=use_wandb,
        model_name=config["model_params"]["model_name"],
        datasets=vlm, output_dir=out_dir,
        eval_samples=config["trainer_params"].get("eval_samples", 1000),
        batch_size=config["trainer_params"]["batch_size"],
        trigger_key=ds_cfg.get("metric_for_best_model", ""),
        lora_adapter_path=config["model_params"].get("peft_path", None),
        skip_fewshot=config["logging_params"].get("skip_fewshot", True),
        eval_samples_overrides=eval_samples_overrides,
        use_vllm_offline=config["model_params"].get("use_vllm_offline", False),
        vllm_max_model_len=config["model_params"].get("vllm_max_model_len", 8192),
        vllm_gpu_mem_util=config["model_params"].get("vllm_gpu_mem_util", 0.9),
        vllm_enforce_eager=config["model_params"].get("vllm_enforce_eager", True),
        vllm_tensor_parallel_size=config["model_params"].get("vllm_tensor_parallel_size", 1),
        vllm_temperature=config["model_params"].get("vllm_temperature", 0.0),
        vllm_top_p=config["model_params"].get("vllm_top_p", 1.0),
        vllm_seed=config["model_params"].get("vllm_seed", 42),
    )

    print("Benchmarking starts.")
    metrics = evaluator.evaluate(
        include_example=config["data_params"].get("include_example_in_test", False),
    )
    print("Metrics summary:")
    for k, v in metrics.items():
        print(f"- {k}: {v}")

    cd = os.path.join(out_dir, "config"); os.makedirs(cd, exist_ok=True)
    with open(os.path.join(cd, "run_config.json"), "w") as f:
        json.dump({"config": config, "metrics_summary": metrics}, f, indent=2, default=str)
    shutil.copy2(cfg_path, os.path.join(cd, os.path.basename(cfg_path)))
    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    _autoprobe_nccl_p2p()
    config = BenchmarkConfigParser().parse_args()
    out_dir = str(os.path.join(
        config["logging_params"]["save_dir"],
        config["logging_params"]["project"],
        str(config["logging_params"]["run_name"]),
    ))
    if config["wandb"]:
        os.environ["WANDB_PROJECT"] = config["logging_params"]["project"]
        os.environ["WANDB_ENTITY"]  = config["logging_params"]["entity"]
        if config["logging_params"].get("id", False):
            os.environ["WANDB_RUN_ID"] = config["logging_params"]["id"]
    main(config, out_dir)