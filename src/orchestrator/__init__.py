"""
Training orchestration package.

This package provides a thin, modular layer on top of the raw model and
data-loading code. Instead of a single procedural training script, the
orchestrator decomposes a training run into independent, testable concerns:

- ``scheduler``   : learning-rate schedules (constant / step-decay / cosine).
- ``logger``      : pluggable metric logging (console / JSONL / TensorBoard / W&B).
- ``experiment``  : per-run directory layout, config snapshots and metadata.
- ``checkpoint``  : checkpoint saving, pruning, resume and RNG state handling.
- ``trainer``     : the :class:`TrainingOrchestrator` that wires everything
                    together and drives the training loop.

The high-level entry point is :class:`TrainingOrchestrator`, which can be built
directly from a configuration dictionary via
:meth:`TrainingOrchestrator.from_config`.
"""

from src.orchestrator.scheduler import (
    LRSchedule,
    ConstantSchedule,
    StepDecaySchedule,
    WarmupCosineSchedule,
    build_scheduler,
)
from src.orchestrator.logger import (
    Logger,
    ConsoleLogger,
    JSONLLogger,
    MultiLogger,
    build_logger,
)
from src.orchestrator.experiment import ExperimentManager
from src.orchestrator.checkpoint import CheckpointManager
from src.orchestrator.trainer import TrainingOrchestrator

__all__ = [
    "LRSchedule",
    "ConstantSchedule",
    "StepDecaySchedule",
    "WarmupCosineSchedule",
    "build_scheduler",
    "Logger",
    "ConsoleLogger",
    "JSONLLogger",
    "MultiLogger",
    "build_logger",
    "ExperimentManager",
    "CheckpointManager",
    "TrainingOrchestrator",
]
