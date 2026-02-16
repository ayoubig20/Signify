"""Knowledge distillation for model compression.

Implements teacher-student training with combined hard/soft label supervision.
Teacher model (~5.6M params) transfers knowledge to smaller student models
(2.1-3.2M params) using temperature-scaled soft targets.
"""

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from ..models.hybrid_architecture import HybridCNNGRU

logger = logging.getLogger(__name__)


class DistillationLoss(nn.Module):
    """Combined hard and soft label distillation loss.

    L = alpha * KL(soft_student || soft_teacher) * T^2 + (1 - alpha) * CE(student, labels)

    Args:
        temperature: Softmax temperature for knowledge distillation (default 3).
        alpha: Balance coefficient between soft and hard losses (default 0.5).
    """

    def __init__(self, temperature: float = 3.0, alpha: float = 0.5):
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        """Compute combined distillation loss.

        Args:
            student_logits: Student model output logits (B, C).
            teacher_logits: Teacher model output logits (B, C).
            labels: Ground truth class labels (B,).

        Returns:
            Tuple of (total_loss, loss_components_dict).
        """
        T = self.temperature

        # Soft targets from teacher
        soft_teacher = F.softmax(teacher_logits / T, dim=-1)
        soft_student = F.log_softmax(student_logits / T, dim=-1)

        # KL divergence loss (scaled by T^2 as per Hinton et al.)
        soft_loss = F.kl_div(soft_student, soft_teacher, reduction="batchmean") * (T * T)

        # Hard label cross-entropy loss
        hard_loss = self.ce_loss(student_logits, labels)

        # Combined loss
        total_loss = self.alpha * soft_loss + (1 - self.alpha) * hard_loss

        return total_loss, {
            "soft_loss": soft_loss.item(),
            "hard_loss": hard_loss.item(),
            "total_loss": total_loss.item(),
        }


class KnowledgeDistiller:
    """Knowledge distillation pipeline from teacher to student models.

    Trains smaller student models to mimic the teacher's output distribution
    while also learning from ground truth labels.

    Args:
        teacher_model: Pre-trained teacher model.
        num_classes: Number of sign classes.
        temperature: Distillation temperature (default 3).
        alpha: Balance coefficient (default 0.5).
        device: Computation device.
    """

    def __init__(
        self,
        teacher_model: HybridCNNGRU,
        num_classes: int = 500,
        temperature: float = 3.0,
        alpha: float = 0.5,
        device: str = "cuda",
    ):
        self.teacher = teacher_model.to(device)
        self.teacher.eval()  # Teacher is always in eval mode
        self.num_classes = num_classes
        self.device = device

        self.criterion = DistillationLoss(temperature=temperature, alpha=alpha)

    def create_student(self, student_type: str = "large") -> HybridCNNGRU:
        """Create a student model of the specified size.

        Args:
            student_type: 'large' (~3.2M params) or 'small' (~2.1M params).

        Returns:
            Student model instance.
        """
        if student_type == "large":
            return HybridCNNGRU.create_student_large(self.num_classes)
        elif student_type == "small":
            return HybridCNNGRU.create_student_small(self.num_classes)
        else:
            raise ValueError(f"Unknown student type: {student_type}")

    def distill(
        self,
        student: HybridCNNGRU,
        train_loader,
        val_loader,
        num_epochs: int = 50,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        gradient_clip: float = 5.0,
    ) -> dict:
        """Train student model using knowledge distillation.

        Args:
            student: Student model to train.
            train_loader: Training DataLoader.
            val_loader: Validation DataLoader.
            num_epochs: Number of distillation epochs.
            learning_rate: Student optimizer learning rate.
            weight_decay: L2 regularization.
            gradient_clip: Maximum gradient norm.

        Returns:
            Training history dictionary.
        """
        student = student.to(self.device)
        optimizer = torch.optim.Adam(
            student.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_epochs, eta_min=1e-6
        )

        history = {
            "train_loss": [],
            "soft_loss": [],
            "hard_loss": [],
            "val_acc": [],
        }

        best_val_acc = 0.0

        teacher_summary = self.teacher.get_model_summary()
        student_summary = student.get_model_summary()
        logger.info(
            f"Distillation: Teacher ({teacher_summary['total_params']} params) "
            f"-> Student ({student_summary['total_params']} params)"
        )

        for epoch in range(num_epochs):
            # Training
            student.train()
            epoch_loss = 0.0
            epoch_soft = 0.0
            epoch_hard = 0.0

            for batch in train_loader:
                frames = batch["frames"].to(self.device)
                labels = batch["labels"].to(self.device)

                # Get teacher predictions (no gradient)
                with torch.no_grad():
                    teacher_logits = self.teacher(frames)

                # Student forward pass
                student_logits = student(frames)

                # Distillation loss
                loss, components = self.criterion(
                    student_logits, teacher_logits, labels
                )

                optimizer.zero_grad()
                loss.backward()

                if gradient_clip > 0:
                    nn.utils.clip_grad_norm_(student.parameters(), gradient_clip)

                optimizer.step()

                epoch_loss += components["total_loss"]
                epoch_soft += components["soft_loss"]
                epoch_hard += components["hard_loss"]

            n_batches = max(len(train_loader), 1)
            scheduler.step()

            # Validation
            val_acc = self._evaluate(student, val_loader)

            # Record history
            history["train_loss"].append(epoch_loss / n_batches)
            history["soft_loss"].append(epoch_soft / n_batches)
            history["hard_loss"].append(epoch_hard / n_batches)
            history["val_acc"].append(val_acc)

            if val_acc > best_val_acc:
                best_val_acc = val_acc

            logger.info(
                f"Distill Epoch {epoch + 1}/{num_epochs} - "
                f"Loss: {epoch_loss / n_batches:.4f} "
                f"(soft: {epoch_soft / n_batches:.4f}, "
                f"hard: {epoch_hard / n_batches:.4f}) - "
                f"Val Acc: {val_acc:.2f}% (best: {best_val_acc:.2f}%)"
            )

        return history

    @torch.no_grad()
    def _evaluate(self, model: nn.Module, loader) -> float:
        """Evaluate model accuracy."""
        model.eval()
        correct = 0
        total = 0
        for batch in loader:
            frames = batch["frames"].to(self.device)
            labels = batch["labels"].to(self.device)
            outputs = model(frames)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)
        return 100.0 * correct / max(total, 1)

    def compare_models(
        self,
        students: dict[str, HybridCNNGRU],
        test_loader,
    ) -> dict:
        """Compare teacher and student models on test set.

        Args:
            students: Dictionary of student models {name: model}.
            test_loader: Test DataLoader.

        Returns:
            Comparison results dictionary.
        """
        results = {}

        # Teacher baseline
        teacher_acc = self._evaluate(self.teacher, test_loader)
        teacher_summary = self.teacher.get_model_summary()
        results["teacher"] = {
            "accuracy": teacher_acc,
            "params": teacher_summary["total_params"],
            "size_mb": teacher_summary["model_size_mb"],
        }

        # Students
        for name, student in students.items():
            student = student.to(self.device)
            acc = self._evaluate(student, test_loader)
            summary = student.get_model_summary()
            results[name] = {
                "accuracy": acc,
                "params": summary["total_params"],
                "size_mb": summary["model_size_mb"],
                "accuracy_drop": teacher_acc - acc,
                "compression_ratio": (
                    teacher_summary["total_params"] / summary["total_params"]
                ),
            }

        return results
