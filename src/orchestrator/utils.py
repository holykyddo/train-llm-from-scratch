"""Small shared helpers for the training orchestrator."""

import random
from typing import Optional

import numpy as np
import torch


def resolve_device(requested: Optional[str] = None) -> str:
    """
    Resolve the device to train on.

    If ``requested`` is ``'cuda'`` but no GPU is available, transparently fall
    back to CPU instead of crashing. ``'auto'`` (or ``None``) picks CUDA when
    available, otherwise CPU.

    Args:
        requested (str, optional): ``'cuda'``, ``'cpu'``, ``'auto'`` or ``None``.

    Returns:
        str: A device string usable with ``tensor.to(device)``.
    """
    if requested in (None, "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        print("Warning: CUDA requested but not available; falling back to CPU.")
        return "cpu"
    return requested


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and Torch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: torch.nn.Module) -> int:
    """Return the total number of parameters in a model."""
    return sum(p.numel() for p in model.parameters())
