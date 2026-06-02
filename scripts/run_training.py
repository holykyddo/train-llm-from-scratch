"""
Entry point for orchestrated training runs.

This script replaces the procedural ``train_transformer.py`` with a thin CLI
around :class:`TrainingOrchestrator`. It loads the default configuration,
applies command-line overrides, and starts (or resumes) a managed run with
experiment directories, checkpointing, LR scheduling and pluggable logging.

Examples
--------
Fresh run with defaults::

    python -m scripts.run_training

Override a few settings and use cosine LR with TensorBoard logging::

    python -m scripts.run_training \
        --lr-schedule warmup_cosine --train-steps 20000 \
        --loggers console jsonl tensorboard

Resume the latest checkpoint of an existing run directory::

    python -m scripts.run_training --resume --resume-dir runs/transformer_20260602-101500
"""

import argparse
from typing import Any, Dict

from config.config import default_config
from src.orchestrator import TrainingOrchestrator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run an orchestrated training session.")

    # Run / experiment management.
    parser.add_argument("--experiment-name", type=str, help="Logical name for the run.")
    parser.add_argument("--experiment-dir", type=str, help="Root directory for run folders.")
    parser.add_argument("--seed", type=int, help="Global RNG seed.")
    parser.add_argument("--device", type=str, choices=["cuda", "cpu", "auto"], help="Device to train on.")

    # Resume.
    parser.add_argument("--resume", action="store_true", help="Resume from an existing run directory.")
    parser.add_argument("--resume-dir", type=str, help="Existing run directory to resume into.")

    # Training schedule.
    parser.add_argument("--train-steps", type=int, help="Total number of training steps.")
    parser.add_argument("--batch-size", type=int, help="Training batch size.")
    parser.add_argument("--context-length", type=int, help="Training context length (sequence length).")
    parser.add_argument("--lr", type=float, help="Initial learning rate.")
    parser.add_argument(
        "--lr-schedule",
        type=str,
        choices=["constant", "step_decay", "warmup_cosine"],
        help="Learning-rate schedule.",
    )
    parser.add_argument("--warmup-steps", type=int, help="Warmup steps (warmup_cosine).")
    parser.add_argument("--min-lr", type=float, help="Minimum learning rate (warmup_cosine).")
    parser.add_argument("--grad-clip", type=float, help="Max gradient norm (0 disables clipping).")

    # Cadence.
    parser.add_argument("--eval-steps", type=int, help="Evaluate every N steps.")
    parser.add_argument("--log-every", type=int, help="Log metrics every N steps.")
    parser.add_argument("--checkpoint-every", type=int, help="Checkpoint every N steps.")

    # Logging backends.
    parser.add_argument(
        "--loggers",
        nargs="+",
        choices=["console", "jsonl", "tensorboard", "wandb"],
        help="Logging backends to enable.",
    )

    return parser.parse_args()


def build_config(args: argparse.Namespace) -> Dict[str, Any]:
    """Merge CLI overrides onto the default configuration."""
    config = dict(default_config)

    overrides = {
        "experiment_name": args.experiment_name,
        "experiment_dir": args.experiment_dir,
        "seed": args.seed,
        "device": args.device,
        "t_train_steps": args.train_steps,
        "t_batch_size": args.batch_size,
        "t_context_length": args.context_length,
        "t_lr": args.lr,
        "lr_schedule": args.lr_schedule,
        "warmup_steps": args.warmup_steps,
        "min_lr": args.min_lr,
        "grad_clip": args.grad_clip,
        "t_eval_steps": args.eval_steps,
        "log_every": args.log_every,
        "checkpoint_every": args.checkpoint_every,
        "loggers": args.loggers,
    }
    for key, value in overrides.items():
        if value is not None:
            config[key] = value

    return config


def main() -> None:
    args = parse_args()
    if args.resume and not args.resume_dir:
        raise SystemExit("--resume requires --resume-dir pointing at an existing run directory.")

    config = build_config(args)
    orchestrator = TrainingOrchestrator.from_config(
        config,
        resume=args.resume,
        resume_dir=args.resume_dir,
    )
    orchestrator.train()


if __name__ == "__main__":
    main()
