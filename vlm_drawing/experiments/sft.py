
import os
import json
import shutil

import torch
import yaml
from accelerate import DistributedType, PartialState
from datasets import load_dataset
from transformers import BitsAndBytesConfig
from peft import LoraConfig, PeftModel
from trl import SFTConfig, SFTTrainer

from vlm_drawing.evaluation.wandb_callback import EvalCallback
from vlm_drawing.gemma4_utils import (
    check_vision_not_quantized, install_text_only_vision_pass, qlora_skip_modules, set_tree_image_budget,
)
from vlm_drawing.utils import load_start_model
from vlm_drawing.data.dataloader import PTDataset, SimpleVisionCollator
from torch.utils.data import ConcatDataset
from vlm_drawing.utils import add_wandb_tags
from vlm_drawing.paths import resolve

def main(config, out_dir):

    # reloading checkpoint, training where you left
    resume_experiment = config['logging_params'].get("id", False) and config["model_params"]["peft_path"]
    # reloading some checkpoint for the next phase!
    load_pretrained = config["model_params"]["peft_path"] and not resume_experiment
    if resume_experiment:
        print("WARNING: resuming experiment, starting where we were left.")
        config["trainer_params"]["eval_on_start"] = False
    if load_pretrained:
        print("WARNING: resuming without referring to a wandb run ID")
        print("Reloading model weights from PEFT path but starting a new experiment.")

    # Conditionally enable quantization with LoRA
    bnb_config = None
    if config["model_params"]["use_lora"]:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            # None (transformers' default skips) for every family except Gemma 4, whose vision
            # patch embedder must stay unquantized (see gemma4_utils.QLORA_SKIP_MODULES).
            llm_int8_skip_modules=qlora_skip_modules(config["model_params"]["model_path"]),
        )

    state = PartialState()
    device_string = state.process_index
    print("Loading Base Model: ", config["model_params"]["model_path"])
    # Ensure rank 0 performs download/cache materialization first to avoid shard races.
    with state.main_process_first():
        model, processor = load_start_model(
            model_name=config["model_params"]["model_path"],
            is_multimodal=True,
            device={'device_map': {'': device_string}},
            attention_impl=config["model_params"]["attn_implementation"],
            bnb_config=bnb_config,
        )
    check_vision_not_quantized(model)  # Gemma 4 only; no-op otherwise

    ##### PEFT / LoRA Configuration #####
    lora_args = {}
    if config["model_params"]["use_lora"] and not (resume_experiment or load_pretrained):
        lora_config = LoraConfig(
            r=config["model_params"]["lora_ranking"],
            lora_alpha=config["model_params"]["lora_alpha"],
            lora_dropout=0.05,
            target_modules="all-linear",
            # modules_to_save=["lm_head", "embed_token"],
            modules_to_save=None,
            task_type="CAUSAL_LM",
        )
        lora_args = {"peft_config": lora_config}
    elif config["model_params"]["use_lora"]:
        print(f"Loading PEFT Model: {config['model_params']['peft_path']}")
        model = PeftModel.from_pretrained(model, config["model_params"]["peft_path"], is_trainable=True)

    ############
    # DATA LOADING / CREATING
    dataset_config_path = config["data_params"]["data_path"]
    if not os.path.exists(dataset_config_path):
        raise FileNotFoundError(f"Dataset config YAML not found: {dataset_config_path}")

    with open(dataset_config_path, "r", encoding="utf-8") as f:
        dataset_config = yaml.safe_load(f)
    metric_for_best_model = config["trainer_params"].get("metric_for_best_model") or dataset_config["metric_for_best_model"]

    for section in ["Train", "Validation"]:
        if section not in dataset_config or not isinstance(dataset_config[section], dict) or not dataset_config[section]:
            raise ValueError(f"Dataset config YAML must define a non-empty '{section}' mapping")

    max_seq_length = config["data_params"]["max_seq_length"]
    collator = SimpleVisionCollator(processor, max_seq_length=max_seq_length)

    ##########
    # TRAIN datasets
    # Should be already tokenized and preprocessed.
    model_class = config["model_params"]["model_class"]
    train_datasets = {
        name: PTDataset(resolve(path, model_class), max_seq_length=max_seq_length)
        for name, path in dataset_config["Train"].items()
    }
    unified_train_dataset = ConcatDataset(list(train_datasets.values()))  # simple workaround for now that we have no phases
    # Gemma 4 only (no-op otherwise): a text-only micro-batch still runs the vision tower, so every
    # rank all-reduces the same LoRA gradient set (gemma4_utils.install_text_only_vision_pass).
    install_text_only_vision_pass(model, train_datasets.values())

    # disable this if we wanna use phases!
    # SEEDED: an unseeded randperm here gave every run a different curriculum (the trainer's own
    # set_seed runs later, so seed= never reached this shuffle). That made SFT unreproducible:
    # aug_06_06 vs augRepro_07_15 shared config/data/seed/hardware yet landed 9x apart on osterrieth.
    _shuffle_gen = torch.Generator().manual_seed(int(config["trainer_params"]["seed"]))
    unified_train_dataset = torch.utils.data.Subset(
        unified_train_dataset,
        torch.randperm(len(unified_train_dataset), generator=_shuffle_gen).tolist(),
    )

    # --num_train_samples caps the run, for a smoke test or a quick sweep. It is applied AFTER
    # the shuffle above, so the cap still draws from every task; capping before would have taken
    # the first N of whichever task ConcatDataset happened to place first. -1 means everything.
    n_train = int(config["data_params"].get("num_train_samples", -1) or -1)
    if 0 < n_train < len(unified_train_dataset):
        unified_train_dataset = torch.utils.data.Subset(unified_train_dataset, list(range(n_train)))
        print(f"capped training set to {n_train} samples (--num_train_samples)")

    ##########
    # VALIDATION dataset
    # the validation that goes into the trainer should be loaded as PT (pre-tokenized, quick eval)
    validation_datasets = {
        name: PTDataset(resolve(path, model_class), max_seq_length=max_seq_length)
        for name, path in dataset_config["Validation"].items()
    }

    # Per task, so every task keeps an eval loss: metric_for_best_model names one of them.
    n_val = int(config["data_params"].get("num_val_samples", -1) or -1)
    if n_val > 0:
        validation_datasets = {
            name: (torch.utils.data.Subset(ds, list(range(min(n_val, len(ds)))))
                   if len(ds) > n_val else ds)
            for name, ds in validation_datasets.items()
        }
        print(f"capped each validation set to {n_val} samples (--num_val_samples)")

    ######
    # BENCHMARK datasets
    # the test data for the autoregressive evaluation should be in clear.
    test_section = dataset_config.get("Test") or {}
    if isinstance(test_section, dict):
        test_datasets = {name: resolve(path, model_class) for name, path in test_section.items()}
    else:
        print("No valid 'Test' section found in dataset config YAML. Skipping benchmarking.")
        test_datasets = {}
    vlm_bench_dataset = load_dataset("json", data_files=test_datasets) if test_datasets else {}

    print("Training samples:")
    for k, v in train_datasets.items():
        print(f"{k}: {len(v)}")
    print("Validation samples:")
    for k, v in validation_datasets.items():
        print(f"{k}: {len(v)}")
    print("Total training samples: ", len(unified_train_dataset))
    print("Test samples:")
    for k in test_datasets:
        print(f"{k}: {len(vlm_bench_dataset[k])}")
    ####### END OF DATA LOADING #######
    
    # computing the correct steps to have exactly 6 checkpoints (including the final one).
    # number of available gpus via code
    N_CHECKPOINTS = config["trainer_params"]["n_save"]
    N_EVALS = config["trainer_params"]["n_eval"]
    effective_batch_size = (
        config["trainer_params"]["per_device_train_batch_size"]     # BS  
        * torch.cuda.device_count()                                 # GPUs
        * config["trainer_params"]["gradient_accumulation_steps"]   # Accumulation steps
    )
    steps_per_epoch = len(unified_train_dataset) // effective_batch_size
    total_steps = steps_per_epoch * config["trainer_params"]["num_train_epochs"]

    # Compute eval_steps first, then derive save_steps as a multiple of eval_steps.
    # load_best_model_at_end requires save_steps % eval_steps == 0, so saves must
    # land on evaluation points.  We choose to save every k evaluations where
    # k = ceil(N_EVALS / N_CHECKPOINTS), giving at most N_CHECKPOINTS saves.
    eval_steps = max(1, total_steps // N_EVALS)
    save_every_k_evals = max(1, (N_EVALS + N_CHECKPOINTS - 1) // N_CHECKPOINTS)  # ceil division
    save_steps = eval_steps * save_every_k_evals
    actual_saves = max(1, total_steps // save_steps)
    print(f"Eval every {eval_steps} steps ({N_EVALS}x total). "
          f"Save every {save_steps} steps (every {save_every_k_evals} evals, ~{actual_saves} checkpoints). "
          f"Total steps: {total_steps}.")
    print(f"Hardcoding eval to happen {N_EVALS} times (i.e. every {eval_steps} steps) and checkpoint saving to happen {N_CHECKPOINTS} times (i.e. every {save_steps}). Total steps should be {total_steps}")
    config["trainer_params"]["eval_strategy"] = "steps"
    config["trainer_params"]["save_strategy"] = "steps"
    config["trainer_params"]["save_total_limit"] = N_CHECKPOINTS
    config["trainer_params"]["eval_steps"] = eval_steps
    config["trainer_params"]["save_steps"] = save_steps
    config["trainer_params"]["metric_for_best_model"] = metric_for_best_model

    # Remove keys that are not valid SFTConfig init args (keeps original config untouched)
    trainer_kwargs = dict(config["trainer_params"]) if isinstance(config.get("trainer_params"), dict) else {}
    trainer_kwargs.pop("n_eval", None)
    trainer_kwargs.pop("n_save", None)

    args = SFTConfig(
        dataloader_drop_last=True,
        remove_unused_columns=False,
        output_dir=out_dir,
        run_name=config['logging_params']['run_name'],
        gradient_checkpointing_kwargs={'use_reentrant': False},
        max_length=config["data_params"]["max_seq_length"],
        resume_from_checkpoint=resume_experiment,
        dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True},
        train_sampling_strategy="sequential",
        ddp_timeout=14400,
        **trainer_kwargs,
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset = unified_train_dataset,  
        # Change this with the pre-tokenized PT validation objects.
        eval_dataset=validation_datasets,
        args=args,
        data_collator=collator,
        **lora_args
    )
    # Gemma 4 only (no-op otherwise): the processor the trainer saves in every checkpoint (TRL loads
    # its own from the base model) records the image budget the pre-tokenized data was built at.
    image_budget = set_tree_image_budget(
        trainer.processing_class, [*train_datasets.values(), *validation_datasets.values()]
    )
    if image_budget:
        print(f"Gemma 4 image budget: max_soft_tokens={image_budget} (read off the pre-tokenized data)")

    if vlm_bench_dataset:
        eval_callback = EvalCallback(
            trainer=trainer,
            tokenizer=processor,
            output_dir=out_dir,
            eval_samples=config["logging_params"]["eval_samples"],
            batch_size=config["trainer_params"]["per_device_eval_batch_size"],
            model_name=config["model_params"]["model_path"],
            datasets=vlm_bench_dataset,
            trigger_key=metric_for_best_model,
            skip_fewshot=config["logging_params"]["skip_fewshot"]
        )
        trainer.add_callback(eval_callback)
    else:
        print("No benchmark datasets provided — skipping EvalCallback registration.")

    # save all the config for this experiment.
    cfg_dir = os.path.join(out_dir, "config"); os.makedirs(cfg_dir, exist_ok=True)
    with open(os.path.join(cfg_dir, "run_config.json"), "w", encoding="utf-8") as f: json.dump({"config": config, "sft_args": args.to_dict() if hasattr(args, "to_dict") else vars(args)}, f, indent=2, default=str)
    shutil.copy2(dataset_config_path, os.path.join(cfg_dir, os.path.basename(dataset_config_path)))

    print("Training starts.")
    trainer.train(resume_from_checkpoint=resume_experiment)
    trainer.save_model(out_dir)
