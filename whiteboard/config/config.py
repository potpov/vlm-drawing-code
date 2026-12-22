import argparse
from typing import Optional, List
from whiteboard.paths import output_root


class ConfigParser:
    def __init__(self):
        self.parser = argparse.ArgumentParser(description="SketchLLM Configuration")
        self._setup_arguments()
        self.args = None
        self._config = None
    
    def _setup_arguments(self):

        # Others
        self.parser.add_argument("--wandb", "-w", help="use wandb for logging")
        self.parser.add_argument('--debug', help='Disable wandb logs and set workers to 0.')
    
        # Model Parameters
        self.parser.add_argument("--model_path", type=str, help="Model path")
        self.parser.add_argument("--model_class", type=str, help="Model class (e.g. Qwen3-VL-Instruct, Qwen2.5-VL-Instruct)")
        self.parser.add_argument("--peft_path", type=str, help="PEFT model path")
        self.parser.add_argument("--lora_ranking", type=str, help="lora ranking")
        self.parser.add_argument("--lora_alpha", type=str, help="lora alpha")
        self.parser.add_argument("--attn_implementation", type=str, help="auto (default: flash_attention_2 if installed, else sdpa) | sdpa | flash_attention_2 | eager")
        self.parser.add_argument("--use_special_tokens", type=str, help="Use special tokens [<t> <p> <answer>]")
        self.parser.add_argument("--loss_on_assistant", type=str, help="Add custom template and compute loss only on assistant responses")
        self.parser.add_argument("--vllm_server_host", type=str, help="The server IP")
        self.parser.add_argument("--early_stopping", type=str, help="do early stopping")
        self.parser.add_argument("--use_lora", type=str, help="Use LoRA fine-tuning with quantization")
        # Data Parameters  
        self.parser.add_argument("--data_path", type=str, help="Path to dataset configuration YAML file")
        self.parser.add_argument("--use_raster", type=str, help="Multimodal dataset, use raster images as context")
        self.parser.add_argument("--max_seq_length", type=str, help="Maximum sequence length")
        self.parser.add_argument("--include_example_in_train", type=str, help="Include few shot learning prompt in training/val")
        self.parser.add_argument("--include_example_in_test", type=str, help="Include few shot learning prompt in test")
        self.parser.add_argument("--num_train_samples", type=str, help="Number of training samples to use")
        self.parser.add_argument("--num_val_samples", type=str, help="Number of validation samples to use")
        self.parser.add_argument("--num_test_samples", type=str, help="Number of test samples to use")
        
        # Trainer Parameters
        self.parser.add_argument("--num_train_epochs", type=str, help="Number of training epochs")
        self.parser.add_argument("--per_device_train_batch_size", type=str, help="Training batch size per device")
        self.parser.add_argument("--per_device_eval_batch_size", type=str, help="Evaluation batch size per device")
        self.parser.add_argument("--dataloader_num_workers", type=str, help="Number of dataloader workers")
        self.parser.add_argument("--gradient_accumulation_steps", type=str, help="Gradient accumulation steps")
        self.parser.add_argument("--gradient_checkpointing", type=str, help="Enable gradient checkpointing")
        self.parser.add_argument("--optim", type=str, help="Optimizer")
        self.parser.add_argument("--prediction_loss_only", type=str, help="Prediction loss only")
        self.parser.add_argument("--eval_on_start", type=str, help="Evaluate on start")
        self.parser.add_argument("--do_eval", type=str, help="Do evaluation")
        self.parser.add_argument("--eval_strategy", type=str, help="Evaluation strategy")
        self.parser.add_argument("--n_eval", type=str, help="Number of times to run evals, overrides eval_steps param if set")
        self.parser.add_argument("--n_save", type=str, help="Number of times to save checkpoints, overrides save_steps param if set")
        self.parser.add_argument("--eval_steps", type=str, help="Evaluation steps")
        self.parser.add_argument("--save_steps", type=str, help="Saving steps")
        self.parser.add_argument("--save_strategy", type=str, help="Save strategy")
        self.parser.add_argument("--greater_is_better", type=str, help="Whether greater metric is better")
        self.parser.add_argument("--load_best_model_at_end", type=str, help="Load the best checkpoint at the end of training")
        self.parser.add_argument("--logging_strategy", type=str, help="Logging strategy")
        self.parser.add_argument("--logging_steps", type=str, help="Logging steps")
        self.parser.add_argument("--batch_eval_metrics", type=str, help="Batch evaluation metrics")
        self.parser.add_argument("--save_total_limit", type=str, help="Save total limit")
        self.parser.add_argument("--learning_rate", type=str, help="Learning rate")
        self.parser.add_argument("--weight_decay", type=str, help="Weight decay")
        self.parser.add_argument("--metric_for_best_model", type=str, help="Metric name used to select the best checkpoint")
        self.parser.add_argument("--fp16", type=str, help="Use FP16")
        self.parser.add_argument("--bf16", type=str, help="Use BF16")
        self.parser.add_argument("--max_grad_norm", type=str, help="Max gradient norm")
        self.parser.add_argument("--warmup_ratio", type=str, help="Warmup ratio")
        self.parser.add_argument("--log_on_each_node", type=str, help="Log on each node")
        self.parser.add_argument("--lr_scheduler_type", type=str, help="Learning rate scheduler type")
        self.parser.add_argument("--deepspeed", type=str, help="DeepSpeed config file path")
        self.parser.add_argument("--seed", type=str, help="Training seed; also seeds the train-set shuffle in domain_adaptation_vlm (see :98)")

        # Logging Parameters
        self.parser.add_argument("--eval_samples", type=str, help="Number of samples to evaluate")
        self.parser.add_argument("--entity", type=str, help="Wandb entity")
        self.parser.add_argument("--project", type=str, help="Wandb project")
        self.parser.add_argument("--save_dir", type=str, help="Save directory")
        self.parser.add_argument("--run_name", type=str, help="Run name")
        self.parser.add_argument("--id", type=str, help="Wandb run ID")
        self.parser.add_argument("--version", type=str, help="Version")
        self.parser.add_argument("--author", type=str, help="Author")
        self.parser.add_argument("--skip_fewshot", type=str, help="Whether to skip fewshot evals")
        
    def _parse(self, arg_name, default_value):
        """Helper to get argument value or default, with type conversion"""
        value = getattr(self.args, arg_name, None) or default_value
        
        # Convert string booleans to actual booleans
        if isinstance(default_value, bool):
            if isinstance(value, str):
                return value.lower() == "true"
            return value
        
        # Convert string numbers to actual numbers
        if isinstance(default_value, int):
            return int(value) if value != default_value else default_value
        
        if isinstance(default_value, float):
            return float(value) if value != default_value else default_value
            
        return value
    
    def parse_args(self, args=None):
        """Parse arguments and create nested config structure"""
        self.args = self.parser.parse_args(args)
        
        # Create nested structure with exact YAML keys and defaults
        self._config = {
            "wandb": self._parse('wandb', True),
            "debug": self._parse('debug', False),
            "model_params": {
                "model_path": self._parse('model_path', "Qwen/Qwen3-VL-32B-Instruct"),
                "model_class": self._parse('model_class', "Qwen3-VL-Instruct"),
                "peft_path": self._parse('peft_path', None),
                "lora_ranking": self._parse('lora_ranking', 16),
                "lora_alpha": self._parse('lora_alpha', 16),
                "use_lora": self._parse('use_lora', False),
                "attn_implementation": self._parse('attn_implementation', "auto"),
                "use_special_tokens": self._parse('use_special_tokens', False),
                "loss_on_assistant": self._parse('loss_on_assistant', True),
                "vllm_server_host": self._parse('vllm_server_host', None),
                "early_stopping": self._parse('early_stopping', True),
            },
            "data_params": {
                "data_path": self._parse('data_path', "config/cpt_dataset.yaml"),
                "max_seq_length": self._parse('max_seq_length', 2048),
                "use_raster": self._parse('use_raster', False),
                "include_example_in_train": self._parse('include_example_in_train', False),
                "include_example_in_test": self._parse('include_example_in_test', False),
                "num_train_samples": self._parse('num_train_samples', -1),
                "num_val_samples": self._parse('num_val_samples', -1),
                "num_test_samples": self._parse('num_test_samples', -1)
            },
            "trainer_params": {
                "num_train_epochs": self._parse('num_train_epochs', 20),
                "per_device_train_batch_size": self._parse('per_device_train_batch_size', 2),
                "per_device_eval_batch_size": self._parse('per_device_eval_batch_size', 2),
                "dataloader_num_workers": self._parse('dataloader_num_workers', 0),
                "gradient_accumulation_steps": self._parse('gradient_accumulation_steps', 8),
                "gradient_checkpointing": self._parse('gradient_checkpointing', True),
                "optim": self._parse('optim', "adamw_torch"),
                "eval_on_start": self._parse('eval_on_start', True),
                "do_eval": self._parse('do_eval', True),
                "eval_strategy": self._parse('eval_strategy', "steps"),
                "n_eval": self._parse('n_eval', 4),
                "n_save": self._parse('n_save', 4),
                "eval_steps": self._parse('eval_steps', None),
                "save_steps": self._parse('save_steps', None),
                "save_strategy": self._parse('save_strategy', "steps"),
                "greater_is_better": self._parse('greater_is_better', False),
                "load_best_model_at_end": self._parse('load_best_model_at_end', True),
                "logging_strategy": self._parse('logging_strategy', "steps"),
                "logging_steps": self._parse('logging_steps', 5),
                "batch_eval_metrics": self._parse('batch_eval_metrics', True),
                "prediction_loss_only": self._parse('prediction_loss_only', False),
                "save_total_limit": self._parse('save_total_limit', 3),
                "seed": self._parse('seed', 42),
                "learning_rate": self._parse('learning_rate', 5e-5),
                "weight_decay": self._parse('weight_decay', 0.001),
                "metric_for_best_model": self._parse('metric_for_best_model', None),
                "fp16": self._parse('fp16', False),
                "bf16": self._parse('bf16', True),
                "max_grad_norm": self._parse('max_grad_norm', 0.5),
                "warmup_ratio": self._parse('warmup_ratio', 0.03),
                "log_on_each_node": self._parse('log_on_each_node', True),
                "lr_scheduler_type": self._parse('lr_scheduler_type', "cosine"),
            },
            "logging_params": {
                "entity": self._parse('entity', None),
                "project": self._parse('project', "SketchLLM"),
                "save_dir": self._parse('save_dir', str(output_root())),
                "run_name": self._parse('run_name', "Unnamed-run"),
                "id": self._parse('id', None),
                "version": self._parse('version', 1.0),
                "author": self._parse('author', "Marco"),
                "eval_samples": self._parse("eval_samples", 100),
                "skip_fewshot": self._parse('skip_fewshot', False),
            },
            "data_generation_params": {
                "model_class": self._parse('model_class', 'Qwen2.5-VL-Instruct'),
                "polygon": self._parse('polygon', False),
                "complete_polygon": self._parse('complete_polygon', False),
                "scribble": self._parse('scribble', False),
                "line_between_points": self._parse('line_between_points', False),
                "perpendicular_line": self._parse('perpendicular_line', False),
                
            }
        }
        
        return self
    
    def __getitem__(self, key):
        """Allow dictionary-like access using config['key']['nested_key']"""
        if self._config is None:
            raise ValueError("Must call parse_args() first")
        return self._config[key]
    
    def __setitem__(self, key, value):
        """Allow dictionary-like setting"""
        if self._config is None:
            raise ValueError("Must call parse_args() first")
        self._config[key] = value
    
    def __contains__(self, key):
        """Allow 'in' operator"""
        if self._config is None:
            raise ValueError("Must call parse_args() first")
        return key in self._config
    
    def keys(self):
        """Return config keys"""
        if self._config is None:
            raise ValueError("Must call parse_args() first")
        return self._config.keys()
    
    def values(self):
        """Return config values"""
        if self._config is None:
            raise ValueError("Must call parse_args() first")
        return self._config.values()
    
    def items(self):
        """Return config items"""
        if self._config is None:
            raise ValueError("Must call parse_args() first")
        return self._config.items()
    
    def get(self, key, default=None):
        """Get method like dict"""
        if self._config is None:
            raise ValueError("Must call parse_args() first")
        return self._config.get(key, default)
    
    def to_dict(self):
        """Return the full configuration as a dictionary"""
        if self._config is None:
            raise ValueError("Must call parse_args() first")
        return self._config
    
    def __repr__(self):
        """String representation"""
        if self._config is None:
            return "ConfigParser(not parsed yet - call parse_args())"
        return f"ConfigParser({self._config})"