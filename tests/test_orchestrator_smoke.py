"""
End-to-end smoke test for the training orchestrator.

Runs a *tiny* model on synthetic HDF5 data on CPU for a handful of steps, then
verifies that a checkpoint is written and that the run can be resumed from it.
This exercises the full wiring (experiment dirs, scheduler, logger, checkpoint
manager, trainer) without needing a GPU or the real dataset.

Run directly::

    python -m tests.test_orchestrator_smoke

or via pytest::

    pytest tests/test_orchestrator_smoke.py
"""

import os
import tempfile

import h5py
import numpy as np

from src.orchestrator import (
    TrainingOrchestrator,
    WarmupCosineSchedule,
    StepDecaySchedule,
    ConstantSchedule,
    build_scheduler,
)


def _make_dummy_h5(path: str, n_tokens: int = 2000, vocab_size: int = 64) -> None:
    with h5py.File(path, "w") as fh:
        fh.create_dataset("tokens", data=np.random.randint(0, vocab_size, size=n_tokens))


def _tiny_config(tmp_dir: str) -> dict:
    train_path = os.path.join(tmp_dir, "train.h5")
    dev_path = os.path.join(tmp_dir, "dev.h5")
    _make_dummy_h5(train_path)
    _make_dummy_h5(dev_path)
    return {
        "vocab_size": 64,
        "context_length": 16,
        "n_embed": 32,
        "n_head": 4,
        "n_blocks": 2,
        "train_path": train_path,
        "dev_path": dev_path,
        "t_batch_size": 4,
        "t_context_length": 8,
        "t_train_steps": 12,
        "t_eval_steps": 5,
        "t_eval_iters": 3,
        "t_lr_decay_step": 8,
        "t_lr": 1e-3,
        "t_lr_decayed": 1e-4,
        "device": "cpu",
        "experiment_dir": os.path.join(tmp_dir, "runs"),
        "experiment_name": "smoke",
        "seed": 0,
        "lr_schedule": "warmup_cosine",
        "warmup_steps": 3,
        "min_lr": 1e-4,
        "log_every": 2,
        "checkpoint_every": 5,
        "keep_last_checkpoints": 2,
        "grad_clip": 1.0,
        "avg_window": 8,
        "loggers": ["console", "jsonl"],
    }


def test_schedulers_basic() -> None:
    assert ConstantSchedule(0.5).get_lr(100) == 0.5

    step = StepDecaySchedule(lr=1.0, decay_step=10, lr_decayed=0.1)
    assert step.get_lr(0) == 1.0
    assert step.get_lr(9) == 1.0
    assert step.get_lr(10) == 0.1

    cos = WarmupCosineSchedule(max_lr=1.0, warmup_steps=10, total_steps=100, min_lr=0.0)
    assert cos.get_lr(0) > 0.0                      # non-zero on the first step
    assert abs(cos.get_lr(9) - 1.0) < 1e-6          # peaks at end of warmup
    assert cos.get_lr(100) == 0.0                   # floors at min_lr after the end
    assert cos.get_lr(50) < 1.0                     # decays in between

    assert isinstance(build_scheduler({"lr_schedule": "constant", "t_lr": 0.3}), ConstantSchedule)


def test_train_and_resume() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        config = _tiny_config(tmp_dir)

        orch = TrainingOrchestrator.from_config(config)
        run_dir = orch.experiment.run_dir
        final_losses = orch.train()

        assert "train" in final_losses and "dev" in final_losses
        # A checkpoint and the metrics log must exist.
        assert os.path.exists(os.path.join(run_dir, "checkpoints", "latest.pt"))
        assert os.path.exists(os.path.join(run_dir, "logs", "metrics.jsonl"))
        assert os.path.exists(os.path.join(run_dir, "config.json"))

        # Resuming should pick up from the saved step without error.
        config_resume = dict(config)
        config_resume["t_train_steps"] = config["t_train_steps"] + 6
        resumed = TrainingOrchestrator.from_config(config_resume, resume=True, resume_dir=run_dir)
        assert resumed.step > 0  # resumed beyond step 0
        resumed.train()

        print("Smoke test passed.")


if __name__ == "__main__":
    test_schedulers_basic()
    test_train_and_resume()
