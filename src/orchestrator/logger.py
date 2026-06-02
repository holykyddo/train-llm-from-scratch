"""
Pluggable metric logging for the training orchestrator.

A :class:`Logger` consumes scalar metrics (``{name: value}``) at a given step
and forwards them to one or more backends. Backends are intentionally small and
optional: console and JSONL logging have no third-party dependencies, while
TensorBoard and Weights & Biases are imported lazily so the package works even
when they are not installed.
"""

import json
import os
import time
from typing import Any, Dict, List, Optional


class Logger:
    """Base class for metric loggers."""

    def log_metrics(self, metrics: Dict[str, float], step: int) -> None:
        """Record a dictionary of scalar metrics at ``step``."""
        raise NotImplementedError

    def log_hparams(self, hparams: Dict[str, Any]) -> None:
        """Record run hyper-parameters / configuration (optional)."""

    def close(self) -> None:
        """Flush and release any resources held by the logger."""


class ConsoleLogger(Logger):
    """Logs metrics to stdout in a compact, human-readable form."""

    def __init__(self, prefix: str = "") -> None:
        self.prefix = prefix

    def log_metrics(self, metrics: Dict[str, float], step: int) -> None:
        formatted = " | ".join(f"{k}={v:.4g}" for k, v in metrics.items())
        line = f"[step {step}] {formatted}"
        # Print via tqdm.write when available so the progress bar is not broken.
        try:
            from tqdm import tqdm

            tqdm.write(self.prefix + line)
        except Exception:
            print(self.prefix + line)


class JSONLLogger(Logger):
    """Appends each metric record as one JSON line to ``metrics.jsonl``."""

    def __init__(self, log_dir: str, filename: str = "metrics.jsonl") -> None:
        os.makedirs(log_dir, exist_ok=True)
        self.path = os.path.join(log_dir, filename)
        # Open in append mode so resumed runs keep their history.
        self._fh = open(self.path, "a", encoding="utf-8")

    def log_metrics(self, metrics: Dict[str, float], step: int) -> None:
        record = {"step": step, "wall_time": time.time(), **metrics}
        self._fh.write(json.dumps(record) + "\n")
        self._fh.flush()

    def log_hparams(self, hparams: Dict[str, Any]) -> None:
        record = {"event": "hparams", "wall_time": time.time(), "hparams": _jsonable(hparams)}
        self._fh.write(json.dumps(record) + "\n")
        self._fh.flush()

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()


class TensorBoardLogger(Logger):
    """Logs scalars to TensorBoard (requires ``tensorboard`` to be installed)."""

    def __init__(self, log_dir: str) -> None:
        from torch.utils.tensorboard import SummaryWriter  # lazy import

        self._writer = SummaryWriter(log_dir=log_dir)

    def log_metrics(self, metrics: Dict[str, float], step: int) -> None:
        for name, value in metrics.items():
            self._writer.add_scalar(name, value, step)

    def log_hparams(self, hparams: Dict[str, Any]) -> None:
        self._writer.add_text("hparams", json.dumps(_jsonable(hparams), indent=2))

    def close(self) -> None:
        self._writer.flush()
        self._writer.close()


class WandbLogger(Logger):
    """Logs metrics to Weights & Biases (requires ``wandb`` to be installed)."""

    def __init__(self, project: str, name: Optional[str] = None, config: Optional[Dict[str, Any]] = None) -> None:
        import wandb  # lazy import

        self._wandb = wandb
        self._run = wandb.init(project=project, name=name, config=_jsonable(config or {}))

    def log_metrics(self, metrics: Dict[str, float], step: int) -> None:
        self._wandb.log(metrics, step=step)

    def log_hparams(self, hparams: Dict[str, Any]) -> None:
        self._run.config.update(_jsonable(hparams), allow_val_change=True)

    def close(self) -> None:
        self._run.finish()


class MultiLogger(Logger):
    """Fan-out logger that forwards every call to a list of child loggers."""

    def __init__(self, loggers: List[Logger]) -> None:
        self.loggers = loggers

    def log_metrics(self, metrics: Dict[str, float], step: int) -> None:
        for logger in self.loggers:
            logger.log_metrics(metrics, step)

    def log_hparams(self, hparams: Dict[str, Any]) -> None:
        for logger in self.loggers:
            logger.log_hparams(hparams)

    def close(self) -> None:
        for logger in self.loggers:
            logger.close()


def build_logger(config: Dict[str, Any], log_dir: str, run_name: str) -> MultiLogger:
    """
    Build a :class:`MultiLogger` from configuration.

    ``config['loggers']`` is a list of backend names. Supported values:
    ``'console'``, ``'jsonl'``, ``'tensorboard'``, ``'wandb'``. Optional
    backends that fail to import are skipped with a warning so a missing
    dependency never aborts training.

    Args:
        config (dict): Orchestrator configuration.
        log_dir (str): Directory for file-based logs.
        run_name (str): Human-readable run name (used by W&B).

    Returns:
        MultiLogger: Composite logger over all successfully built backends.
    """
    requested = config.get("loggers", ["console", "jsonl"])
    loggers: List[Logger] = []

    for name in requested:
        try:
            if name == "console":
                loggers.append(ConsoleLogger())
            elif name == "jsonl":
                loggers.append(JSONLLogger(log_dir))
            elif name == "tensorboard":
                loggers.append(TensorBoardLogger(log_dir))
            elif name == "wandb":
                loggers.append(
                    WandbLogger(
                        project=config.get("wandb_project", "train-llm-from-scratch"),
                        name=run_name,
                        config=config,
                    )
                )
            else:
                print(f"Warning: unknown logger '{name}', skipping.")
        except Exception as exc:  # pragma: no cover - depends on optional deps
            print(f"Warning: could not initialise logger '{name}' ({exc}). Skipping.")

    return MultiLogger(loggers)


def _jsonable(obj: Any) -> Any:
    """Best-effort conversion of a config object into something JSON-serialisable."""
    try:
        json.dumps(obj)
        return obj
    except (TypeError, ValueError):
        return {k: str(v) for k, v in (obj.items() if isinstance(obj, dict) else {})}
