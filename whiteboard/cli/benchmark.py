"""`whiteboard-benchmark` — run the benchmark against a model.

    whiteboard-benchmark \
        --run_name ours_qwen3vl_32b \
        --project SketchBenchmark \
        --model_path <hf-id-or-local-merged-checkpoint> \
        --data_path configs/manifests/table1.yaml \
        --use_vllm_offline true --eval_samples 100 --skip_fewshot true

wandb is optional. With `--wandb false` (the default) every per-sample prediction, its score and
a `metrics.json` summary are written under `<save_dir>/<project>/<run_name>/`.
"""

import os

from whiteboard.config.benchmark_config import BenchmarkConfigParser
from whiteboard.experiments.benchmark import _autoprobe_nccl_p2p, main as _run


def main() -> None:
    _autoprobe_nccl_p2p()
    config = BenchmarkConfigParser().parse_args()
    out_dir = str(os.path.join(
        config["logging_params"]["save_dir"],
        config["logging_params"]["project"],
        str(config["logging_params"]["run_name"]),
    ))
    if config["wandb"]:
        os.environ["WANDB_PROJECT"] = config["logging_params"]["project"]
        entity = config["logging_params"].get("entity")
        if entity:
            os.environ["WANDB_ENTITY"] = entity
        if config["logging_params"].get("id", False):
            os.environ["WANDB_RUN_ID"] = config["logging_params"]["id"]
    _run(config, out_dir)


if __name__ == "__main__":
    main()
