"""
Learning-rate schedules for the training orchestrator.

Each schedule maps a (zero-based) training ``step`` to a learning rate. Keeping
this logic in dedicated, side-effect-free objects makes the policy explicit,
testable in isolation, and trivially swappable from configuration.
"""

import math
from typing import Any, Dict


class LRSchedule:
    """Base class for learning-rate schedules."""

    def get_lr(self, step: int) -> float:
        """
        Return the learning rate to use at the given training step.

        Args:
            step (int): Zero-based global training step.

        Returns:
            float: Learning rate for this step.
        """
        raise NotImplementedError

    def state_dict(self) -> Dict[str, Any]:
        """Return a serialisable description of the schedule (for checkpoints)."""
        return {"type": type(self).__name__}


class ConstantSchedule(LRSchedule):
    """A constant learning rate for the entire run."""

    def __init__(self, lr: float) -> None:
        self.lr = lr

    def get_lr(self, step: int) -> float:
        return self.lr

    def state_dict(self) -> Dict[str, Any]:
        return {"type": "ConstantSchedule", "lr": self.lr}


class StepDecaySchedule(LRSchedule):
    """
    Piecewise-constant schedule that drops the learning rate at a fixed step.

    This reproduces the behaviour of the original training script: ``lr`` is used
    until ``decay_step`` (inclusive), after which ``lr_decayed`` is used.
    """

    def __init__(self, lr: float, decay_step: int, lr_decayed: float) -> None:
        self.lr = lr
        self.decay_step = decay_step
        self.lr_decayed = lr_decayed

    def get_lr(self, step: int) -> float:
        return self.lr if step < self.decay_step else self.lr_decayed

    def state_dict(self) -> Dict[str, Any]:
        return {
            "type": "StepDecaySchedule",
            "lr": self.lr,
            "decay_step": self.decay_step,
            "lr_decayed": self.lr_decayed,
        }


class WarmupCosineSchedule(LRSchedule):
    """
    Linear warmup followed by cosine decay down to ``min_lr``.

    - For ``step < warmup_steps`` the LR rises linearly from 0 to ``max_lr``.
    - For ``warmup_steps <= step < total_steps`` it follows a cosine curve from
      ``max_lr`` down to ``min_lr``.
    - For ``step >= total_steps`` it stays at ``min_lr``.
    """

    def __init__(self, max_lr: float, warmup_steps: int, total_steps: int, min_lr: float = 0.0) -> None:
        if total_steps <= warmup_steps:
            raise ValueError("total_steps must be greater than warmup_steps")
        self.max_lr = max_lr
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr

    def get_lr(self, step: int) -> float:
        if step < self.warmup_steps:
            # Linear warmup. Use (step + 1) so the very first step is non-zero.
            return self.max_lr * (step + 1) / max(1, self.warmup_steps)
        if step >= self.total_steps:
            return self.min_lr
        progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + (self.max_lr - self.min_lr) * cosine

    def state_dict(self) -> Dict[str, Any]:
        return {
            "type": "WarmupCosineSchedule",
            "max_lr": self.max_lr,
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps,
            "min_lr": self.min_lr,
        }


def build_scheduler(config: Dict[str, Any]) -> LRSchedule:
    """
    Build an :class:`LRSchedule` from a configuration dictionary.

    The schedule is selected by ``config['lr_schedule']`` (defaults to
    ``'step_decay'`` for backwards compatibility with the original script).

    Args:
        config (dict): Orchestrator configuration dictionary.

    Returns:
        LRSchedule: The configured schedule instance.
    """
    kind = config.get("lr_schedule", "step_decay")
    lr = config["t_lr"]

    if kind == "constant":
        return ConstantSchedule(lr)
    if kind == "step_decay":
        return StepDecaySchedule(
            lr=lr,
            decay_step=config["t_lr_decay_step"],
            lr_decayed=config["t_lr_decayed"],
        )
    if kind == "warmup_cosine":
        return WarmupCosineSchedule(
            max_lr=lr,
            warmup_steps=config.get("warmup_steps", 1000),
            total_steps=config["t_train_steps"],
            min_lr=config.get("min_lr", config["t_lr_decayed"]),
        )
    raise ValueError(f"Unknown lr_schedule '{kind}'. "
                     f"Expected one of: constant, step_decay, warmup_cosine.")
