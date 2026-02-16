"""Training pipeline for sign language recognition model.

Implements the complete training loop with Adam optimizer, mixed precision,
gradient clipping, learning rate scheduling, checkpointing, and early stopping.
"""

import os
import time
import json
import logging
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from typing import Optional

from ..models.hybrid_architecture import HybridCNNGRU
from .config import TrainingConfig
from .validator import Validator

logger = logging.getLogger(__name__)


class Trainer:
    """Complete training pipeline for the hybrid CNN-GRU model.

    Handles model training with Adam optimizer, AMP, gradient clipping,
    LR scheduling, checkpointing, early stopping, and TensorBoard logging.

    Args:
        config: Training configuration object.
        model: HybridCNNGRU model instance (created if None).
        device: Training device ('cuda' or 'cpu').
    """

    def __init__(
        self,
        config: TrainingConfig,
        model: Optional[HybridCNNGRU] = None,
        device: Optional[str] = None,
    ):
        self.config = config
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Reproducibility
        self._set_seed(config.seed)

        # Model
        if model is None:
            self.model = HybridCNNGRU(
                num_classes=config.num_classes,
                feature_dim=config.feature_dim,
                gru_hidden=config.gru_hidden,
                gru_layers=config.gru_layers,
                gru_dropout=config.gru_dropout,
                classifier_dropout=config.classifier_dropout,
                pretrained_backbone=config.pretrained_backbone,
                freeze_backbone_layers=config.freeze_backbone_layers,
                mode=config.mode,
            )
        else:
            self.model = model

        self.model = self.model.to(self.device)

        # Loss function
        if config.mode == "isolated":
            self.criterion = nn.CrossEntropyLoss()
        else:
            self.criterion = nn.CTCLoss(blank=config.num_classes, zero_infinity=True)

        # Optimizer: Adam with specified hyperparameters
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config.learning_rate,
            betas=(config.adam_beta1, config.adam_beta2),
            eps=config.adam_epsilon,
            weight_decay=config.weight_decay,
        )

        # Learning rate scheduler
        self.scheduler = self._create_scheduler()

        # Mixed precision
        self.scaler = GradScaler(enabled=config.use_amp)
        self.use_amp = config.use_amp

        # Validator
        self.validator = Validator(self.model, self.criterion, self.device, config)

        # Logging
        self.writer = SummaryWriter(config.log_dir)
        self.global_step = 0

        # Tracking
        self.best_val_acc = 0.0
        self.epochs_without_improvement = 0
        self.start_epoch = 0

        # Resume from checkpoint if specified
        if config.resume_from:
            self._load_checkpoint(config.resume_from)

    def _set_seed(self, seed: int):
        """Set random seeds for reproducibility."""
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        import numpy as np
        import random

        np.random.seed(seed)
        random.seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def _create_scheduler(self):
        """Create learning rate scheduler based on config."""
        cfg = self.config
        if cfg.lr_scheduler == "step":
            return torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=cfg.lr_step_size, gamma=cfg.lr_gamma
            )
        elif cfg.lr_scheduler == "reduce_on_plateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="max",
                factor=cfg.lr_gamma,
                patience=cfg.lr_patience,
                min_lr=cfg.lr_min,
            )
        elif cfg.lr_scheduler == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=cfg.num_epochs, eta_min=cfg.lr_min
            )
        else:
            return None

    def train_epoch(self, train_loader) -> dict:
        """Run a single training epoch.

        Args:
            train_loader: Training DataLoader.

        Returns:
            Dictionary with epoch training metrics.
        """
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, batch in enumerate(train_loader):
            frames = batch["frames"].to(self.device)
            labels = batch["labels"].to(self.device)
            lengths = batch.get("lengths")

            self.optimizer.zero_grad()

            with autocast(enabled=self.use_amp):
                outputs = self.model(frames, lengths)

                if self.config.mode == "isolated":
                    loss = self.criterion(outputs, labels)
                else:
                    # CTC loss for continuous mode
                    input_lengths = torch.full(
                        (outputs.size(1),), outputs.size(0), dtype=torch.long
                    )
                    target_lengths = (
                        lengths if lengths is not None else torch.full(
                            (labels.size(0),), labels.size(1), dtype=torch.long
                        )
                    )
                    loss = self.criterion(outputs, labels, input_lengths, target_lengths)

            self.scaler.scale(loss).backward()

            # Gradient clipping
            if self.config.gradient_clip > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.gradient_clip
                )

            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()
            if self.config.mode == "isolated":
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

            # Logging
            self.global_step += 1
            if self.global_step % self.config.log_every == 0:
                self.writer.add_scalar("train/loss", loss.item(), self.global_step)
                self.writer.add_scalar(
                    "train/lr", self.optimizer.param_groups[0]["lr"], self.global_step
                )

        avg_loss = total_loss / max(len(train_loader), 1)
        accuracy = 100.0 * correct / max(total, 1) if self.config.mode == "isolated" else 0.0

        return {"loss": avg_loss, "accuracy": accuracy}

    def train(self, train_loader, val_loader) -> dict:
        """Run full training loop with validation and early stopping.

        Args:
            train_loader: Training DataLoader.
            val_loader: Validation DataLoader.

        Returns:
            Dictionary with training history.
        """
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

        logger.info(
            f"Starting training for {self.config.num_epochs} epochs on {self.device}"
        )
        logger.info(f"Model parameters: {self.model.get_model_summary()}")

        for epoch in range(self.start_epoch, self.config.num_epochs):
            epoch_start = time.time()

            # Train
            train_metrics = self.train_epoch(train_loader)

            # Validate
            val_metrics = self.validator.validate(val_loader)

            epoch_time = time.time() - epoch_start

            # Record history
            history["train_loss"].append(train_metrics["loss"])
            history["train_acc"].append(train_metrics["accuracy"])
            history["val_loss"].append(val_metrics["loss"])
            history["val_acc"].append(val_metrics["accuracy"])

            # Logging
            logger.info(
                f"Epoch {epoch + 1}/{self.config.num_epochs} "
                f"[{epoch_time:.1f}s] - "
                f"Train Loss: {train_metrics['loss']:.4f}, "
                f"Train Acc: {train_metrics['accuracy']:.2f}% - "
                f"Val Loss: {val_metrics['loss']:.4f}, "
                f"Val Acc: {val_metrics['accuracy']:.2f}%"
            )

            self.writer.add_scalar("epoch/train_loss", train_metrics["loss"], epoch)
            self.writer.add_scalar("epoch/val_loss", val_metrics["loss"], epoch)
            self.writer.add_scalar("epoch/val_accuracy", val_metrics["accuracy"], epoch)

            # LR scheduling
            if self.scheduler:
                if isinstance(
                    self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
                ):
                    self.scheduler.step(val_metrics["accuracy"])
                else:
                    self.scheduler.step()

            # Checkpointing
            is_best = val_metrics["accuracy"] > self.best_val_acc
            if is_best:
                self.best_val_acc = val_metrics["accuracy"]
                self.epochs_without_improvement = 0
                self._save_checkpoint(epoch, is_best=True)
            else:
                self.epochs_without_improvement += 1

            if (epoch + 1) % self.config.save_every == 0:
                self._save_checkpoint(epoch)

            # Early stopping
            if self.epochs_without_improvement >= self.config.early_stopping_patience:
                logger.info(
                    f"Early stopping at epoch {epoch + 1} "
                    f"(no improvement for {self.config.early_stopping_patience} epochs)"
                )
                break

        self.writer.close()

        # Save training history
        history_path = os.path.join(self.config.checkpoint_dir, "training_history.json")
        with open(history_path, "w") as f:
            json.dump(history, f, indent=2)

        return history

    def _save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint.

        Args:
            epoch: Current epoch number.
            is_best: Whether this is the best model so far.
        """
        state = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": (
                self.scheduler.state_dict() if self.scheduler else None
            ),
            "scaler_state_dict": self.scaler.state_dict(),
            "best_val_acc": self.best_val_acc,
            "global_step": self.global_step,
            "config": self.config.to_dict(),
        }

        path = os.path.join(
            self.config.checkpoint_dir, f"checkpoint_epoch_{epoch + 1}.pth"
        )
        torch.save(state, path)

        if is_best:
            best_path = os.path.join(self.config.checkpoint_dir, "best_model.pth")
            torch.save(state, best_path)
            logger.info(f"Saved best model (val_acc={self.best_val_acc:.2f}%)")

    def _load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint for resume training.

        Args:
            checkpoint_path: Path to checkpoint file.
        """
        if not os.path.exists(checkpoint_path):
            logger.warning(f"Checkpoint not found: {checkpoint_path}")
            return

        state = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(state["model_state_dict"])
        self.optimizer.load_state_dict(state["optimizer_state_dict"])

        if state.get("scheduler_state_dict") and self.scheduler:
            self.scheduler.load_state_dict(state["scheduler_state_dict"])

        self.scaler.load_state_dict(state["scaler_state_dict"])
        self.best_val_acc = state.get("best_val_acc", 0.0)
        self.global_step = state.get("global_step", 0)
        self.start_epoch = state.get("epoch", 0) + 1

        logger.info(f"Resumed from epoch {self.start_epoch}")
