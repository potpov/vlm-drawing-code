"""`whiteboard-distill` — on-policy distillation of an SFT checkpoint.

Needs THREE GPUs on one node and the image in containers/Dockerfile.train:
  GPU 0  frozen teacher, served by `trl vllm-serve`
  GPU 1  student, served by `trl vllm-serve`, receiving LoRA weights every step
  GPU 2  the trainer itself

Teacher and student share the same base model: this is self-distillation from the raw base into
the SFT adapter named by `--peft_path`. See slurm/02_distill.sbatch for the full launch.
"""

from whiteboard.experiments.distill import main as _run


def main() -> None:
    _run()


if __name__ == "__main__":
    main()
