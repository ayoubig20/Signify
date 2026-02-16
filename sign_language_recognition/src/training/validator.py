"""Validation pipeline for sign language recognition model.

Implements model evaluation on validation/test sets with loss computation,
accuracy tracking, and per-class metrics collection.
"""

import torch
import torch.nn as nn
from torch.cuda.amp import autocast
from typing import Optional


class Validator:
    """Validation pipeline for evaluating model performance.

    Args:
        model: The HybridCNNGRU model to evaluate.
        criterion: Loss function (CrossEntropy or CTC).
        device: Evaluation device.
        config: Training configuration.
    """

    def __init__(self, model, criterion, device: str, config):
        self.model = model
        self.criterion = criterion
        self.device = device
        self.config = config

    @torch.no_grad()
    def validate(self, val_loader) -> dict:
        """Run validation loop and compute metrics.

        Args:
            val_loader: Validation DataLoader.

        Returns:
            Dictionary with validation metrics:
                - loss: Average validation loss
                - accuracy: Top-1 accuracy (%)
                - top5_accuracy: Top-5 accuracy (%)
                - predictions: All predictions
                - targets: All targets
        """
        self.model.eval()
        total_loss = 0.0
        correct_top1 = 0
        correct_top5 = 0
        total = 0
        all_predictions = []
        all_targets = []

        for batch in val_loader:
            frames = batch["frames"].to(self.device)
            labels = batch["labels"].to(self.device)
            lengths = batch.get("lengths")

            with autocast(enabled=self.config.use_amp):
                outputs = self.model(frames, lengths)

                if self.config.mode == "isolated":
                    loss = self.criterion(outputs, labels)

                    # Top-1 accuracy
                    _, predicted = outputs.max(1)
                    correct_top1 += predicted.eq(labels).sum().item()

                    # Top-5 accuracy
                    _, top5_pred = outputs.topk(5, dim=1)
                    correct_top5 += (
                        top5_pred.eq(labels.unsqueeze(1).expand_as(top5_pred))
                        .any(dim=1)
                        .sum()
                        .item()
                    )

                    total += labels.size(0)
                    all_predictions.extend(predicted.cpu().tolist())
                    all_targets.extend(labels.cpu().tolist())
                else:
                    input_lengths = torch.full(
                        (outputs.size(1),), outputs.size(0), dtype=torch.long
                    )
                    target_lengths = (
                        lengths if lengths is not None else torch.full(
                            (labels.size(0),), labels.size(1), dtype=torch.long
                        )
                    )
                    loss = self.criterion(outputs, labels, input_lengths, target_lengths)
                    total += labels.size(0)

            total_loss += loss.item()

        avg_loss = total_loss / max(len(val_loader), 1)
        top1_acc = 100.0 * correct_top1 / max(total, 1)
        top5_acc = 100.0 * correct_top5 / max(total, 1)

        return {
            "loss": avg_loss,
            "accuracy": top1_acc,
            "top5_accuracy": top5_acc,
            "predictions": all_predictions,
            "targets": all_targets,
        }

    @torch.no_grad()
    def predict_batch(self, frames: torch.Tensor) -> dict:
        """Run inference on a single batch.

        Args:
            frames: Input tensor of shape (B, T, C, H, W).

        Returns:
            Dictionary with predictions and probabilities.
        """
        self.model.eval()
        frames = frames.to(self.device)

        with autocast(enabled=self.config.use_amp):
            outputs = self.model(frames)

        if self.config.mode == "isolated":
            probs = torch.softmax(outputs, dim=-1)
            top5_probs, top5_indices = probs.topk(5, dim=1)

            return {
                "predictions": outputs.argmax(dim=1).cpu().tolist(),
                "probabilities": probs.cpu(),
                "top5_indices": top5_indices.cpu().tolist(),
                "top5_probs": top5_probs.cpu().tolist(),
            }
        else:
            # CTC decoding for continuous mode
            decoded = self.model.classifier.decode_greedy(outputs)
            return {"decoded_sequences": decoded}
