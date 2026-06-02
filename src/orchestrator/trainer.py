"""
The training orchestrator.

:class:`TrainingOrchestrator` wires together the model, optimizer, learning-rate
schedule, data iterators, logging and checkpointing, and drives the training
loop. It is responsible for the *operational* concerns of a run -- resuming,
periodic evaluation, checkpointing, LR scheduling, gradient clipping and
graceful interruption -- while delegating the actual maths to the model.
"""

from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from data_loader.data_loader import get_batch_iterator
from src.models.transformer import Transformer
from src.orchestrator.checkpoint import CheckpointManager, capture_rng_state, restore_rng_state
from src.orchestrator.experiment import ExperimentManager
from src.orchestrator.logger import Logger, build_logger
from src.orchestrator.scheduler import LRSchedule, build_scheduler
from src.orchestrator.utils import count_parameters, resolve_device, set_seed


class TrainingOrchestrator:
    """Coordinates a single end-to-end training run."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: LRSchedule,
        config: Dict[str, Any],
        experiment: ExperimentManager,
        checkpoint_manager: CheckpointManager,
        logger: Logger,
        device: str,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.experiment = experiment
        self.checkpoints = checkpoint_manager
        self.logger = logger
        self.device = device

        # Mutable run state (updated as training progresses / on resume).
        self.step = 0
        self.losses: list[float] = []
        self.best_metric = float("inf")

        # Operational cadence (with sensible fallbacks).
        self.total_steps = config["t_train_steps"]
        self.eval_steps = config["t_eval_steps"]
        self.eval_iters = config["t_eval_iters"]
        self.log_every = config.get("log_every", 10)
        self.checkpoint_every = config.get("checkpoint_every", config["t_eval_steps"])
        self.grad_clip = config.get("grad_clip", 0.0)
        self.avg_window = config.get("avg_window", 64)

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #
    @classmethod
    def from_config(
        cls,
        config: Dict[str, Any],
        resume: bool = False,
        resume_dir: Optional[str] = None,
    ) -> "TrainingOrchestrator":
        """
        Build a fully-wired orchestrator from a configuration dictionary.

        Args:
            config (dict): Merged model + training + orchestrator configuration.
            resume (bool): If True, attempt to resume from ``resume_dir``'s latest
                checkpoint.
            resume_dir (str, optional): Existing run directory to resume into. When
                ``resume`` is True this is required.

        Returns:
            TrainingOrchestrator: A ready-to-train orchestrator.
        """
        set_seed(config.get("seed", 1337))
        device = resolve_device(config.get("device"))

        experiment = ExperimentManager(
            base_dir=config.get("experiment_dir", "runs"),
            name=config.get("experiment_name", "transformer"),
            config=config,
            resume_dir=resume_dir if resume else None,
        )

        model = Transformer(
            n_head=config["n_head"],
            n_embed=config["n_embed"],
            context_length=config["context_length"],
            vocab_size=config["vocab_size"],
            N_BLOCKS=config["n_blocks"],
        ).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=config["t_lr"])
        scheduler = build_scheduler(config)

        checkpoint_manager = CheckpointManager(
            experiment.checkpoint_dir,
            keep_last=config.get("keep_last_checkpoints", 3),
        )
        logger = build_logger(config, experiment.log_dir, experiment.run_name)

        orchestrator = cls(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            config=config,
            experiment=experiment,
            checkpoint_manager=checkpoint_manager,
            logger=logger,
            device=device,
        )

        if resume:
            orchestrator._resume()

        return orchestrator

    # ------------------------------------------------------------------ #
    # Resume
    # ------------------------------------------------------------------ #
    def _resume(self) -> None:
        """Restore model/optimizer/step/RNG state from the latest checkpoint."""
        state = self.checkpoints.load_latest(map_location=self.device)
        if state is None:
            print("No checkpoint found to resume from; starting a fresh run.")
            return
        self.model.load_state_dict(state["model_state_dict"])
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        # Resume from the step *after* the one that was checkpointed.
        self.step = state.get("step", 0) + 1
        self.losses = state.get("losses", [])
        self.best_metric = state.get("best_metric", float("inf"))
        restore_rng_state(state.get("rng_state"))
        print(f"Resumed from step {self.step} (best metric: {self.best_metric:.4f}).")

    # ------------------------------------------------------------------ #
    # Evaluation
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        """
        Estimate average loss on the train and dev splits.

        Returns:
            dict: ``{'train': float, 'dev': float}`` average losses.
        """
        self.model.eval()
        out: Dict[str, float] = {}
        for split in ["train", "dev"]:
            data_path = self.config["train_path"] if split == "train" else self.config["dev_path"]
            iterator = get_batch_iterator(
                data_path,
                self.config["t_batch_size"],
                self.config["t_context_length"],
                device=self.device,
            )
            losses_eval = torch.zeros(self.eval_iters)
            last = 0
            for k in range(self.eval_iters):
                try:
                    xb, yb = next(iterator)
                    _, loss = self.model(xb, yb)
                    losses_eval[k] = loss.item()
                    last = k
                except StopIteration:
                    print(f"Warning: iterator for '{split}' ended early.")
                    break
            out[split] = losses_eval[: last + 1].mean().item()
        self.model.train()
        return out

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def train(self) -> Dict[str, float]:
        """
        Run the training loop from ``self.step`` to ``self.total_steps``.

        Returns:
            dict: Final evaluation losses.
        """
        total_params = count_parameters(self.model)
        print(f"Total number of parameters in the model: {total_params:,}")
        print(f"Run directory: {self.experiment.run_dir}")
        self.logger.log_hparams({**self.config, "total_params": total_params})
        self.experiment.set_status("training", total_params=total_params)

        batch_iterator = get_batch_iterator(
            self.config["train_path"],
            self.config["t_batch_size"],
            self.config["t_context_length"],
            device=self.device,
        )

        self.model.train()
        pbar = tqdm(
            range(self.step, self.total_steps),
            initial=self.step,
            total=self.total_steps,
        )

        try:
            for step in pbar:
                self.step = step

                # Apply the scheduled learning rate for this step.
                lr = self.scheduler.get_lr(step)
                for group in self.optimizer.param_groups:
                    group["lr"] = lr

                xb, yb = next(batch_iterator)
                _, loss = self.model(xb, yb)

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if self.grad_clip and self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()

                loss_value = loss.item()
                self.losses.append(loss_value)
                running = float(np.mean(self.losses[-self.avg_window:]))
                pbar.set_description(f"Train loss: {running:.4f}")

                if step % self.log_every == 0:
                    self.logger.log_metrics(
                        {"train/loss": loss_value, "train/loss_avg": running, "lr": lr},
                        step,
                    )

                if step > 0 and step % self.eval_steps == 0:
                    self._evaluate_and_checkpoint(step)

                elif step > 0 and step % self.checkpoint_every == 0:
                    self._save_checkpoint(step, is_best=False)

        except KeyboardInterrupt:
            print("\nTraining interrupted; saving checkpoint before exiting...")
            self._save_checkpoint(self.step, is_best=False)
            self.experiment.set_status("interrupted", step=self.step)
            self.logger.close()
            raise

        # Final evaluation + checkpoint.
        final_losses = self._evaluate_and_checkpoint(self.step, force_checkpoint=True)
        self.experiment.set_status(
            "completed",
            step=self.step,
            train_loss=final_losses["train"],
            dev_loss=final_losses["dev"],
        )
        self.logger.close()
        print(
            f"Finished training. Train loss: {final_losses['train']:.4f}, "
            f"Dev loss: {final_losses['dev']:.4f}"
        )
        return final_losses

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _evaluate_and_checkpoint(self, step: int, force_checkpoint: bool = False) -> Dict[str, float]:
        """Evaluate, log eval metrics and checkpoint (marking best when improved)."""
        eval_losses = self.evaluate()
        self.logger.log_metrics(
            {"eval/train_loss": eval_losses["train"], "eval/dev_loss": eval_losses["dev"]},
            step,
        )
        print(
            f"Step: {step}, Train loss: {eval_losses['train']:.4f}, "
            f"Dev loss: {eval_losses['dev']:.4f}"
        )

        is_best = eval_losses["dev"] < self.best_metric
        if is_best:
            self.best_metric = eval_losses["dev"]
        if is_best or force_checkpoint or step % self.checkpoint_every == 0:
            self._save_checkpoint(step, is_best=is_best, eval_losses=eval_losses)
        return eval_losses

    def _save_checkpoint(
        self,
        step: int,
        is_best: bool = False,
        eval_losses: Optional[Dict[str, float]] = None,
    ) -> None:
        """Assemble and persist a checkpoint for the given step."""
        state: Dict[str, Any] = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "step": step,
            "losses": self.losses,
            "best_metric": self.best_metric,
            "rng_state": capture_rng_state(),
            "config": self.config,
        }
        if eval_losses is not None:
            state["train_loss"] = eval_losses["train"]
            state["dev_loss"] = eval_losses["dev"]
        path = self.checkpoints.save(state, step=step, is_best=is_best)
        tqdm.write(f"Saved checkpoint to {path}{' (best)' if is_best else ''}")
