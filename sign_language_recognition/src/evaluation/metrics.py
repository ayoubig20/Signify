"""Evaluation metrics for sign language recognition.

Implements Top-1, Top-5 accuracy, per-class F1 scores, confusion matrix,
and comprehensive per-class analysis for model evaluation.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)
from typing import Optional


class MetricsCalculator:
    """Comprehensive metrics computation for sign language recognition.

    Computes accuracy (Top-1, Top-5), F1 scores, precision, recall,
    and confusion matrices for model evaluation.

    Args:
        num_classes: Number of sign classes (default 500).
        class_names: Optional list of class/gloss names.
    """

    def __init__(
        self,
        num_classes: int = 500,
        class_names: Optional[list[str]] = None,
    ):
        self.num_classes = num_classes
        self.class_names = class_names or [str(i) for i in range(num_classes)]

    def compute_top1_accuracy(
        self, predictions: list[int], targets: list[int]
    ) -> float:
        """Compute Top-1 accuracy.

        Args:
            predictions: Predicted class indices.
            targets: Ground truth class indices.

        Returns:
            Top-1 accuracy as percentage.
        """
        return accuracy_score(targets, predictions) * 100.0

    def compute_top5_accuracy(
        self, probabilities: np.ndarray, targets: list[int]
    ) -> float:
        """Compute Top-5 accuracy from probability distributions.

        Args:
            probabilities: Prediction probability matrix (N, num_classes).
            targets: Ground truth class indices.

        Returns:
            Top-5 accuracy as percentage.
        """
        top5_preds = np.argsort(probabilities, axis=1)[:, -5:]
        correct = sum(
            1 for i, t in enumerate(targets) if t in top5_preds[i]
        )
        return 100.0 * correct / max(len(targets), 1)

    def compute_f1_scores(
        self,
        predictions: list[int],
        targets: list[int],
        average: str = "macro",
    ) -> dict:
        """Compute F1, precision, and recall scores.

        Args:
            predictions: Predicted class indices.
            targets: Ground truth class indices.
            average: Averaging method ('macro', 'micro', 'weighted').

        Returns:
            Dictionary with F1, precision, recall scores.
        """
        return {
            "f1": f1_score(targets, predictions, average=average, zero_division=0),
            "precision": precision_score(
                targets, predictions, average=average, zero_division=0
            ),
            "recall": recall_score(
                targets, predictions, average=average, zero_division=0
            ),
        }

    def compute_per_class_f1(
        self, predictions: list[int], targets: list[int]
    ) -> dict[str, float]:
        """Compute per-class F1 scores.

        Args:
            predictions: Predicted class indices.
            targets: Ground truth class indices.

        Returns:
            Dictionary mapping class names to F1 scores.
        """
        per_class = f1_score(
            targets, predictions, average=None, zero_division=0,
            labels=list(range(self.num_classes)),
        )
        return {
            self.class_names[i]: score
            for i, score in enumerate(per_class)
            if i < len(self.class_names)
        }

    def compute_confusion_matrix(
        self, predictions: list[int], targets: list[int]
    ) -> np.ndarray:
        """Compute confusion matrix.

        Args:
            predictions: Predicted class indices.
            targets: Ground truth class indices.

        Returns:
            Confusion matrix of shape (num_classes, num_classes).
        """
        return confusion_matrix(
            targets,
            predictions,
            labels=list(range(self.num_classes)),
        )

    def compute_all_metrics(
        self,
        predictions: list[int],
        targets: list[int],
        probabilities: Optional[np.ndarray] = None,
    ) -> dict:
        """Compute all evaluation metrics comprehensively.

        Args:
            predictions: Predicted class indices.
            targets: Ground truth class indices.
            probabilities: Optional probability matrix for Top-5 accuracy.

        Returns:
            Dictionary with all metrics.
        """
        results = {
            "top1_accuracy": self.compute_top1_accuracy(predictions, targets),
            "macro_f1": self.compute_f1_scores(predictions, targets, "macro"),
            "weighted_f1": self.compute_f1_scores(predictions, targets, "weighted"),
            "per_class_f1": self.compute_per_class_f1(predictions, targets),
            "confusion_matrix": self.compute_confusion_matrix(
                predictions, targets
            ).tolist(),
            "num_samples": len(targets),
        }

        if probabilities is not None:
            results["top5_accuracy"] = self.compute_top5_accuracy(
                probabilities, targets
            )

        # Identify worst-performing classes
        per_class = results["per_class_f1"]
        worst = sorted(per_class.items(), key=lambda x: x[1])[:10]
        results["worst_classes"] = worst

        # Identify best-performing classes
        best = sorted(per_class.items(), key=lambda x: x[1], reverse=True)[:10]
        results["best_classes"] = best

        return results

    def generate_report(
        self, predictions: list[int], targets: list[int]
    ) -> str:
        """Generate a human-readable classification report.

        Args:
            predictions: Predicted class indices.
            targets: Ground truth class indices.

        Returns:
            Formatted classification report string.
        """
        return classification_report(
            targets,
            predictions,
            labels=list(range(self.num_classes)),
            target_names=self.class_names[: self.num_classes],
            zero_division=0,
        )
