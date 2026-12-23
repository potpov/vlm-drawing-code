import argparse
from vlm_drawing.paths import output_root


class DistillationConfig:
    """Argparse-based config for on-policy GOLD distillation, mirroring vlm_drawing/config/config.py.

    Replaces the old GOLD_* environment variables. Every CLI arg is a string and is
    converted against its default's type by `_parse` (so `--use_vllm true` -> bool,
    `--max_steps -1` -> int). Access is dict-like: config["trainer_params"]["max_steps"].
    """

    DEFAULT_PEFT = None  # the SFT adapter to continue from; required, no default
    DEFAULT_SAVE = str(output_root())
    DEFAULT_BASE = "Qwen/Qwen3-VL-32B-Thinking"

    def __init__(self):
        self.parser = argparse.ArgumentParser(description="On-policy GOLD distillation configuration")
        self._setup_arguments()
        self.args = None
        self._config = None

    def _setup_arguments(self):
        p = self.parser
        # Logging
        p.add_argument("--wandb", type=str, help="Use wandb logging (true/false)")
        p.add_argument("--project", type=str, help="wandb project")
        p.add_argument("--entity", type=str, help="wandb entity")
        p.add_argument("--run_name", type=str, help="Run name")
        p.add_argument("--save_dir", type=str, help="Root results dir")
        # Model
        p.add_argument("--model_path", type=str, help="Student/teacher base model")
        p.add_argument("--peft_path", type=str, help="Student LoRA adapter to continue training")
        p.add_argument("--teacher_model_path", type=str, help="Teacher model (frozen)")
        p.add_argument("--attn_implementation", type=str, help="sdpa | flash_attention_2 | eager")
        p.add_argument("--student_4bit", type=str, help="Load student 4-bit (else bf16, needed for vLLM sync)")
        p.add_argument("--teacher_4bit", type=str, help="Load teacher 4-bit (else bf16)")
        # Data  (GOLD is text-only: a text reasoning base + the text-only drawing tasks)
        p.add_argument("--base_dataset", type=str, help="HF id of the text reasoning base (math)")
        p.add_argument("--draw_paths", type=str, help="Comma-separated SketchBenchmark .json files (drawing complement)")
        p.add_argument("--randomize_example", type=str, help="Randomize the format-example coords/length per sample so the model can't memorize/copy a fixed example (true/false)")
        p.add_argument("--num_train_samples", type=str, help="Total training samples")
        p.add_argument("--draw_samples", type=str, help="How many of the total come from the drawing tasks")
        p.add_argument("--num_eval_samples", type=str, help="Eval samples")
        p.add_argument("--shuffle_seed", type=str, help="Shuffle seed")
        # GKD / distillation
        p.add_argument("--temperature", type=str, help="GKD generation temperature")
        p.add_argument("--lmbda", type=str, help="On-policy fraction (1.0 = fully on-policy)")
        p.add_argument("--beta", type=str, help="Generalized JSD beta")
        p.add_argument("--max_completion_length", type=str, help="Max generated completion length")
        p.add_argument("--seq_kd", type=str, help="Sequence-level KD")
        p.add_argument("--num_generations", type=str, help="On-policy rollouts generated per prompt")
        # Trainer
        p.add_argument("--per_device_train_batch_size", type=str)
        p.add_argument("--gradient_accumulation_steps", type=str)
        p.add_argument("--learning_rate", type=str)
        p.add_argument("--max_steps", type=str)
        p.add_argument("--num_train_epochs", type=str)
        p.add_argument("--max_grad_norm", type=str)
        p.add_argument("--warmup_ratio", type=str)
        p.add_argument("--lr_scheduler_type", type=str)
        p.add_argument("--optim", type=str)
        p.add_argument("--logging_steps", type=str)
        p.add_argument("--save_steps", type=str)
        p.add_argument("--save_total_limit", type=str)
        p.add_argument("--max_length", type=str)
        # vLLM
        p.add_argument("--use_vllm", type=str, help="Use the vLLM server for generation (else in-process HF)")
        p.add_argument("--vllm_mode", type=str, help="server | colocate")
        p.add_argument("--vllm_gpu_memory_utilization", type=str, help="vLLM GPU mem fraction; keep low (~0.3) in colocate so the in-process vLLM leaves room for the training models")
        p.add_argument("--vllm_server_host", type=str)
        p.add_argument("--vllm_server_port", type=str)
        p.add_argument("--log_completions_steps", type=str, help="Log rollouts to wandb every N steps")
        p.add_argument("--num_completions_to_print", type=str)

    def _parse(self, name, default):
        value = getattr(self.args, name, None)
        if value is None:
            return default
        if isinstance(default, bool):
            return str(value).lower() in {"1", "true", "yes", "y"}
        if isinstance(default, int):
            return int(value)
        if isinstance(default, float):
            return float(value)
        return value

    def parse_args(self, args=None):
        self.args = self.parser.parse_args(args)
        g = self._parse
        self._config = {
            "wandb": g("wandb", False),
            "logging_params": {
                "project": g("project", "OnPolicyDistillation"),
                "entity": g("entity", None),
                "run_name": g("run_name", "OnPolicyDistill"),
                "save_dir": g("save_dir", self.DEFAULT_SAVE),
            },
            "model_params": {
                "model_path": g("model_path", self.DEFAULT_BASE),
                "peft_path": g("peft_path", self.DEFAULT_PEFT),
                "teacher_model_path": g("teacher_model_path", self.DEFAULT_BASE),
                "attn_implementation": g("attn_implementation", "sdpa"),
                "student_4bit": g("student_4bit", False),
                "teacher_4bit": g("teacher_4bit", False),
            },
            "data_params": {
                "base_dataset": g("base_dataset", "open-r1/OpenR1-Math-220k"),
                "draw_paths": g("draw_paths", ""),
                "randomize_example": g("randomize_example", False),
                "num_train_samples": g("num_train_samples", 2000),
                "draw_samples": g("draw_samples", 500),
                "num_eval_samples": g("num_eval_samples", 0),
                "shuffle_seed": g("shuffle_seed", 42),
            },
            "gkd_params": {
                "temperature": g("temperature", 0.9),
                "lmbda": g("lmbda", 1.0),
                "beta": g("beta", 0.5),
                "max_completion_length": g("max_completion_length", 1024),
                "num_generations": g("num_generations", 2),
                "seq_kd": g("seq_kd", False),
            },
            "trainer_params": {
                "per_device_train_batch_size": g("per_device_train_batch_size", 1),
                "gradient_accumulation_steps": g("gradient_accumulation_steps", 32),
                "learning_rate": g("learning_rate", 1e-5),
                "max_steps": g("max_steps", -1),
                "num_train_epochs": g("num_train_epochs", 1),
                "max_grad_norm": g("max_grad_norm", 0.3),
                "warmup_ratio": g("warmup_ratio", 0.0),
                "lr_scheduler_type": g("lr_scheduler_type", "cosine"),
                "optim": g("optim", "adamw_torch_fused"),
                "logging_steps": g("logging_steps", 1),
                "save_steps": g("save_steps", 25),
                "save_total_limit": g("save_total_limit", 10),
                "max_length": g("max_length", 4096),
                "report_to": "none",  # overwritten to "wandb" in __main__ when --wandb true
            },
            "vllm_params": {
                "use_vllm": g("use_vllm", True),
                "vllm_mode": g("vllm_mode", "server"),
                "vllm_gpu_memory_utilization": g("vllm_gpu_memory_utilization", 0.9),
                "vllm_server_host": g("vllm_server_host", "127.0.0.1"),
                "vllm_server_port": g("vllm_server_port", 8001),
                "log_completions_steps": g("log_completions_steps", 25),
                "num_completions_to_print": g("num_completions_to_print", 2),
            },
        }
        return self

    def __getitem__(self, key):
        return self._config[key]

    def __contains__(self, key):
        return key in self._config

    def get(self, key, default=None):
        return self._config.get(key, default)

    def to_dict(self):
        return self._config
