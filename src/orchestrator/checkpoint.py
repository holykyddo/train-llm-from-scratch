"""
Checkpoint management for the training orchestrator.

A :class:`CheckpointManager` is responsible for the durability of a run:

- writing periodic, step-named checkpoints;
- maintaining ``latest.pt`` (most recent) and ``best.pt`` (best eval metric);
- pruning old step checkpoints to bound disk usage;
- capturing and restoring RNG state so a resumed run is reproducible.

A checkpoint is a plain dictionary; the orchestrator decides what to put in it
(model/optimizer state, step counter, loss history, config, ...). This module
only handles persistence, selection and RNG bookkeeping.
"""

import glob
import os
import re
from typing import Any, Dict, List, Optional

import numpy as np
import torch


class CheckpointManager:
    """Saves, prunes and loads training checkpoints for a single run."""

    LATEST_NAME = "latest.pt"
    BEST_NAME = "best.pt"
    STEP_PATTERN = "checkpoint_step_{step}.pt"

    def __init__(self, checkpoint_dir: str, keep_last: int = 3) -> None:
        """
        Args:
            checkpoint_dir (str): Directory in which checkpoints are stored.
            keep_last (int): Number of step checkpoints to retain (``latest.pt``
                and ``best.pt`` are always kept regardless of this limit).
        """
        self.checkpoint_dir = checkpoint_dir
        self.keep_last = keep_last
        os.makedirs(self.checkpoint_dir, exist_ok=True)

    def save(self, state: Dict[str, Any], step: int, is_best: bool = False) -> str:
        """
        Save ``state`` as the checkpoint for ``step``.

        Always refreshes ``latest.pt``; additionally writes ``best.pt`` when
        ``is_best`` is True. Old step checkpoints beyond ``keep_last`` are pruned.

        Args:
            state (dict): Arbitrary serialisable training state.
            step (int): Global step this checkpoint corresponds to.
            is_best (bool): Whether this is the best checkpoint so far.

        Returns:
            str: Path to the step checkpoint that was written.
        """
        step_path = os.path.join(self.checkpoint_dir, self.STEP_PATTERN.format(step=step))
        torch.save(state, step_path)
        # latest.pt is a full copy (not a symlink) for portability across systems.
        torch.save(state, os.path.join(self.checkpoint_dir, self.LATEST_NAME))
        if is_best:
            torch.save(state, os.path.join(self.checkpoint_dir, self.BEST_NAME))
        self._prune()
        return step_path

    def load(self, path: str, map_location: Optional[str] = None) -> Dict[str, Any]:
        """Load a checkpoint dictionary from an explicit path."""
        return torch.load(path, map_location=map_location, weights_only=False)

    def load_latest(self, map_location: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """
        Load ``latest.pt`` if present.

        Returns:
            dict or None: The checkpoint state, or ``None`` if no checkpoint exists.
        """
        latest_path = os.path.join(self.checkpoint_dir, self.LATEST_NAME)
        if os.path.exists(latest_path):
            return self.load(latest_path, map_location=map_location)
        # Fall back to the highest-numbered step checkpoint if latest is missing.
        step_checkpoints = self._step_checkpoints()
        if step_checkpoints:
            return self.load(step_checkpoints[-1], map_location=map_location)
        return None

    def has_checkpoint(self) -> bool:
        """Return True if any checkpoint exists in the directory."""
        return os.path.exists(os.path.join(self.checkpoint_dir, self.LATEST_NAME)) or bool(
            self._step_checkpoints()
        )

    def _step_checkpoints(self) -> List[str]:
        """Return step checkpoint paths sorted by ascending step number."""
        pattern = os.path.join(self.checkpoint_dir, self.STEP_PATTERN.format(step="*"))
        paths = glob.glob(pattern)

        def step_of(path: str) -> int:
            match = re.search(r"checkpoint_step_(\d+)\.pt$", os.path.basename(path))
            return int(match.group(1)) if match else -1

        return sorted(paths, key=step_of)

    def _prune(self) -> None:
        """Delete the oldest step checkpoints beyond ``keep_last``."""
        if self.keep_last is None or self.keep_last <= 0:
            return
        step_checkpoints = self._step_checkpoints()
        excess = len(step_checkpoints) - self.keep_last
        for path in step_checkpoints[:max(0, excess)]:
            try:
                os.remove(path)
            except OSError:
                pass


def capture_rng_state() -> Dict[str, Any]:
    """Snapshot Python/NumPy/Torch RNG state for reproducible resumption."""
    state: Dict[str, Any] = {
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Optional[Dict[str, Any]]) -> None:
    """Restore RNG state previously captured by :func:`capture_rng_state`."""
    if not state:
        return
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(_as_byte_tensor(state["torch"]))
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([_as_byte_tensor(s) for s in state["torch_cuda"]])


def _as_byte_tensor(value: Any) -> torch.Tensor:
    """Ensure an RNG state value is a CPU ByteTensor as expected by torch."""
    if isinstance(value, torch.Tensor):
        return value.cpu().to(torch.uint8)
    return torch.tensor(value, dtype=torch.uint8)
