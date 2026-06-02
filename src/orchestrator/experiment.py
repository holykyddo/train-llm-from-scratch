"""
Experiment / run management for the training orchestrator.

An :class:`ExperimentManager` owns the on-disk layout of a single training run::

    <base_dir>/<run_name>/
        config.json        # snapshot of the configuration used
        metadata.json      # run metadata (timestamps, status, ...)
        checkpoints/       # model/optimizer checkpoints
        logs/              # metric logs (JSONL, TensorBoard event files, ...)

Centralising this keeps every other component free of path-building logic and
makes runs self-describing and reproducible.
"""

import json
import os
import time
from typing import Any, Dict, Optional


class ExperimentManager:
    """Creates and tracks the directory layout for one training run."""

    def __init__(
        self,
        base_dir: str = "runs",
        name: str = "transformer",
        config: Optional[Dict[str, Any]] = None,
        resume_dir: Optional[str] = None,
    ) -> None:
        """
        Args:
            base_dir (str): Root directory under which run folders are created.
            name (str): Logical experiment name; a timestamp is appended for
                uniqueness when creating a fresh run.
            config (dict, optional): Configuration to snapshot to ``config.json``.
            resume_dir (str, optional): Path to an existing run directory to
                resume into instead of creating a new one.
        """
        if resume_dir is not None:
            self.run_dir = resume_dir
            if not os.path.isdir(self.run_dir):
                raise FileNotFoundError(f"Cannot resume: run directory '{resume_dir}' does not exist.")
            self.run_name = os.path.basename(os.path.normpath(resume_dir))
        else:
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            self.run_name = f"{name}_{timestamp}"
            self.run_dir = os.path.join(base_dir, self.run_name)

        self.checkpoint_dir = os.path.join(self.run_dir, "checkpoints")
        self.log_dir = os.path.join(self.run_dir, "logs")

        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)

        if config is not None and resume_dir is None:
            self.save_config(config)

        self._update_metadata(
            {"created_at": time.time(), "status": "initialised"}
            if resume_dir is None
            else {"resumed_at": time.time(), "status": "resumed"}
        )

    @property
    def config_path(self) -> str:
        return os.path.join(self.run_dir, "config.json")

    @property
    def metadata_path(self) -> str:
        return os.path.join(self.run_dir, "metadata.json")

    def save_config(self, config: Dict[str, Any]) -> None:
        """Persist a JSON snapshot of the configuration used for this run."""
        with open(self.config_path, "w", encoding="utf-8") as fh:
            json.dump(_jsonable(config), fh, indent=2, sort_keys=True)

    def set_status(self, status: str, **extra: Any) -> None:
        """Update the run status (e.g. ``'training'``, ``'completed'``, ``'interrupted'``)."""
        self._update_metadata({"status": status, "updated_at": time.time(), **extra})

    def _update_metadata(self, updates: Dict[str, Any]) -> None:
        metadata: Dict[str, Any] = {}
        if os.path.exists(self.metadata_path):
            try:
                with open(self.metadata_path, "r", encoding="utf-8") as fh:
                    metadata = json.load(fh)
            except (json.JSONDecodeError, OSError):
                metadata = {}
        metadata.update(updates)
        with open(self.metadata_path, "w", encoding="utf-8") as fh:
            json.dump(_jsonable(metadata), fh, indent=2, sort_keys=True)


def _jsonable(obj: Any) -> Any:
    """Best-effort conversion of an object into something JSON-serialisable."""
    try:
        json.dumps(obj)
        return obj
    except (TypeError, ValueError):
        if isinstance(obj, dict):
            return {k: _jsonable(v) for k, v in obj.items()}
        return str(obj)
