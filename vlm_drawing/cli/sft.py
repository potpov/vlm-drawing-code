"""`drawing-sft` — supervised fine-tuning (QLoRA) of a VLM on the drawing mixture.

Launch under accelerate, one process per GPU:

    accelerate launch --config_file configs/accelerate/accelerate_ddp.yaml \
        --num_processes 4 -m vlm_drawing.cli.sft \
        --run_name sft_qwen3vl_32b \
        --model_path Qwen/Qwen3-VL-32B-Thinking \
        --model_class Qwen3-VL-Instruct \
        --data_path configs/manifests/sft_mixture.yaml \
        --use_lora true --lora_ranking 16 --lora_alpha 16 \
        --learning_rate 2e-4 --num_train_epochs 1

Note that `--use_lora true` means QLoRA: the base is loaded 4-bit NF4 and the adapter trains in
bf16. This is what every model in the paper used.

Upstream, `--project` doubled as the experiment dispatcher and had to be the literal string
`DomainAdaptationVLM`. Here it is only the wandb project name and you may call it anything.
"""

import os

from vlm_drawing.config.config import ConfigParser
from vlm_drawing.experiments.sft import main as _run
from vlm_drawing.utils import add_wandb_tags

os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")


def main() -> None:
    config = ConfigParser().parse_args()

    out_dir = str(os.path.join(
        config["logging_params"]["save_dir"],
        config["logging_params"]["project"],
        str(config["logging_params"]["run_name"]),
    ))

    config["trainer_params"]["report_to"] = "none"
    if config["wandb"]:
        add_wandb_tags(os.environ.get("WANDB_TAGS", "RUN" if not config["debug"] else "DEBUG"))
        os.environ["WANDB_PROJECT"] = config["logging_params"]["project"]
        entity = config["logging_params"].get("entity")
        if entity:
            os.environ["WANDB_ENTITY"] = entity
        config["trainer_params"]["report_to"] = "wandb"
        if config["logging_params"].get("id", False):
            os.environ["WANDB_RUN_ID"] = config["logging_params"]["id"]

    _run(config, out_dir)


if __name__ == "__main__":
    main()
