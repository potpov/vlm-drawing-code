import argparse
from vlm_drawing.paths import output_root


class BenchmarkConfigParser:
    def __init__(self):
        self.parser = argparse.ArgumentParser(description="SketchLLM Benchmark Configuration")
        self._setup_arguments()
        self.args = None
        self._config = None

    def _setup_arguments(self):
        # Others
        self.parser.add_argument("--wandb", "-w", help="use wandb for logging")
        self.parser.add_argument("--debug", help="Disable wandb logs.")

        # Model Parameters
        self.parser.add_argument("--model_name", type=str, help="Commercial API model name")
        self.parser.add_argument("--model_path", type=str, help="Alias for commercial API model name")
        self.parser.add_argument("--model_class", type=str, help="Model class (used to format dataset paths)")
        self.parser.add_argument("--peft_path", type=str, help="Optional LoRA/PEFT adapter path for local Qwen inference")

        # Data Parameters
        self.parser.add_argument("--data_path", type=str, help="Path to dataset configuration YAML file")
        self.parser.add_argument("--use_raster", type=str, help="Multimodal dataset, use raster images as context")
        self.parser.add_argument("--include_example_in_test", type=str, help="Include few-shot prompt in benchmark test")

        # Benchmark Parameters
        self.parser.add_argument("--batch_size", dest="batch_size", type=str, help="Evaluation batch size")
        self.parser.add_argument("--eval_samples", type=str, help="Number of samples to evaluate")
        self.parser.add_argument("--skip_fewshot", type=str, default="true", help="Skip the few-shot eval pass (default: true)")

        # Logging Parameters
        self.parser.add_argument("--entity", type=str, help="Wandb entity")
        self.parser.add_argument("--project", type=str, help="Wandb project")
        self.parser.add_argument("--save_dir", type=str, help="Save directory")
        self.parser.add_argument("--run_name", type=str, help="Run name")
        self.parser.add_argument("--id", type=str, help="Wandb run ID")

        # VLLM parameters
        self.parser.add_argument("--use_vllm_offline", type=str, help="Use vLLM offline batched inference (true/false)")
        self.parser.add_argument("--vllm_max_model_len", type=str, help="vLLM max_model_len (default 8192)")
        self.parser.add_argument("--vllm_gpu_mem_util", type=str, help="vLLM gpu_memory_utilization 0..1 (default 0.9)")
        self.parser.add_argument("--vllm_enforce_eager", type=str, help="vLLM enforce_eager (true/false; default true to avoid Qwen3-VL deepstack bug)")
        self.parser.add_argument("--vllm_tensor_parallel_size", type=str, help="vLLM tensor_parallel_size (default 1, i.e. no tensor parallelism)")
        self.parser.add_argument("--vllm_temperature", type=str, help="vLLM sampling temperature (default 0 = greedy decoding)")
        self.parser.add_argument("--vllm_top_p", type=str, help="vLLM top_p, only applied when temperature > 0 (default 1.0 = pure temperature)")
        self.parser.add_argument("--vllm_seed", type=str, help="vLLM sampling seed, only applied when temperature > 0 (default 42)")

    def _parse(self, arg_name, default_value):
        value = getattr(self.args, arg_name, None) or default_value

        if isinstance(default_value, bool):
            if isinstance(value, str):
                return value.lower() == "true"
            return value

        if isinstance(default_value, int):
            return int(value) if value != default_value else default_value

        if isinstance(default_value, float):
            return float(value) if value != default_value else default_value

        return value

    def parse_args(self, args=None):
        self.args = self.parser.parse_args(args)

        model_name = self._parse("model_name", None)
        model_path = self._parse("model_path", None)
        resolved_model_name = model_name or model_path or "Qwen/Qwen3-VL-32B-Instruct"

        self._config = {
            "wandb": self._parse("wandb", True),
            "debug": self._parse("debug", False),
            "model_params": {
                "model_name": resolved_model_name,
                "model_class": self._parse("model_class", "Qwen3-VL-Instruct"),
                "peft_path": self._parse("peft_path", None),
                "use_vllm_offline":   self._parse("use_vllm_offline", False),
                "vllm_max_model_len": self._parse("vllm_max_model_len", 8192),
                "vllm_gpu_mem_util":  self._parse("vllm_gpu_mem_util", 0.9),
                "vllm_enforce_eager": self._parse("vllm_enforce_eager", True),
                "vllm_tensor_parallel_size": self._parse("vllm_tensor_parallel_size", 1),
                "vllm_temperature": self._parse("vllm_temperature", 0.0),
                "vllm_top_p":       self._parse("vllm_top_p", 1.0),
                "vllm_seed":        self._parse("vllm_seed", 42),
            },
            "data_params": {
                "data_path": self._parse("data_path", "config/training_datasets/cpt_dataset.yaml"),
                "use_raster": self._parse("use_raster", True),
                "include_example_in_test": self._parse("include_example_in_test", True),
            },
            "trainer_params": {
                "batch_size": self._parse("batch_size", 1),
                "eval_samples": self._parse("eval_samples", 100),
            },
            "logging_params": {
                "entity": self._parse("entity", None),
                "project": self._parse("project", "SketchBenchmark"),
                "save_dir": self._parse("save_dir", str(output_root())),
                "run_name": self._parse("run_name", "Unnamed-benchmark"),
                "skip_fewshot": self._parse('skip_fewshot', True),
                "id": self._parse("id", None),
            },
        }
        return self

    def __getitem__(self, key):
        if self._config is None:
            raise ValueError("Must call parse_args() first")
        return self._config[key]

    def __setitem__(self, key, value):
        if self._config is None:
            raise ValueError("Must call parse_args() first")
        self._config[key] = value

    def __contains__(self, key):
        if self._config is None:
            raise ValueError("Must call parse_args() first")
        return key in self._config

    def keys(self):
        if self._config is None:
            raise ValueError("Must call parse_args() first")
        return self._config.keys()

    def values(self):
        if self._config is None:
            raise ValueError("Must call parse_args() first")
        return self._config.values()

    def items(self):
        if self._config is None:
            raise ValueError("Must call parse_args() first")
        return self._config.items()

    def get(self, key, default=None):
        if self._config is None:
            raise ValueError("Must call parse_args() first")
        return self._config.get(key, default)

    def to_dict(self):
        if self._config is None:
            raise ValueError("Must call parse_args() first")
        return self._config

    def __repr__(self):
        if self._config is None:
            return "BenchmarkConfigParser(not parsed yet - call parse_args())"
        return f"BenchmarkConfigParser({self._config})"
