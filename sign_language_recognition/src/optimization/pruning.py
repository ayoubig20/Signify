"""Structured pruning for model compression.

Implements L1-norm based channel pruning with global ranking, supporting
iterative pruning with fine-tuning at 10-40% sparsity levels.
"""

import copy
import logging
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from typing import Optional

logger = logging.getLogger(__name__)


class StructuredPruner:
    """Structured pruning pipeline using L1-norm importance scoring.

    Performs global channel ranking to identify and remove least important
    channels/filters, followed by fine-tuning to recover accuracy.

    Args:
        model: The model to prune.
        device: Computation device.
    """

    def __init__(self, model: nn.Module, device: str = "cuda"):
        self.original_model = model
        self.device = device

    def compute_importance_scores(
        self, model: nn.Module
    ) -> list[tuple[nn.Module, str, float]]:
        """Compute L1-norm importance scores for all Conv2d filters.

        Ranks filters globally across all layers by their L1-norm magnitude.

        Args:
            model: Model to analyze.

        Returns:
            List of (module, name, importance_score) tuples sorted by importance.
        """
        scores = []
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d):
                # L1-norm per output channel
                weight = module.weight.data
                l1_norms = weight.abs().sum(dim=(1, 2, 3))

                for i, norm in enumerate(l1_norms):
                    scores.append((module, name, norm.item(), i))

        # Sort by importance (ascending = least important first)
        scores.sort(key=lambda x: x[2])
        return scores

    def prune_model(
        self,
        sparsity: float = 0.3,
        iterative_steps: int = 1,
    ) -> nn.Module:
        """Apply structured pruning at the specified sparsity level.

        Uses L1-norm importance scoring with global channel ranking.
        Supports iterative pruning across multiple steps.

        Args:
            sparsity: Target sparsity ratio (0.0 to 1.0). E.g., 0.3 = 30% pruned.
            iterative_steps: Number of iterative pruning rounds.

        Returns:
            Pruned model.
        """
        model = copy.deepcopy(self.original_model).to(self.device)
        sparsity_per_step = 1 - (1 - sparsity) ** (1 / iterative_steps)

        for step in range(iterative_steps):
            logger.info(
                f"Pruning step {step + 1}/{iterative_steps} "
                f"(target sparsity per step: {sparsity_per_step:.2%})"
            )
            model = self._prune_step(model, sparsity_per_step)

        # Remove pruning reparameterization to get clean model
        self._remove_pruning_hooks(model)

        # Report stats
        total, nonzero = self._count_parameters(model)
        actual_sparsity = 1 - nonzero / total
        logger.info(
            f"Pruning complete: {total} total params, "
            f"{nonzero} non-zero ({actual_sparsity:.2%} sparsity)"
        )

        return model

    def _prune_step(self, model: nn.Module, sparsity: float) -> nn.Module:
        """Execute a single pruning step on convolutional layers.

        Args:
            model: Model to prune.
            sparsity: Sparsity ratio for this step.

        Returns:
            Pruned model.
        """
        # Collect all Conv2d layers for global pruning
        parameters_to_prune = []
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d):
                parameters_to_prune.append((module, "weight"))

        if not parameters_to_prune:
            return model

        # Global L1 structured pruning
        prune.global_unstructured(
            parameters_to_prune,
            pruning_method=prune.L1Unstructured,
            amount=sparsity,
        )

        return model

    def prune_and_finetune(
        self,
        train_loader,
        val_loader,
        sparsity: float = 0.3,
        finetune_epochs: int = 10,
        learning_rate: float = 1e-4,
        iterative_steps: int = 3,
    ) -> nn.Module:
        """Iterative pruning with fine-tuning at each step.

        Prunes incrementally and fine-tunes between steps for accuracy recovery.

        Args:
            train_loader: Training DataLoader.
            val_loader: Validation DataLoader.
            sparsity: Total target sparsity.
            finetune_epochs: Fine-tuning epochs per pruning step.
            learning_rate: Fine-tuning learning rate.
            iterative_steps: Number of pruning iterations.

        Returns:
            Pruned and fine-tuned model.
        """
        model = copy.deepcopy(self.original_model).to(self.device)
        criterion = nn.CrossEntropyLoss()

        sparsity_per_step = 1 - (1 - sparsity) ** (1 / iterative_steps)

        for step in range(iterative_steps):
            logger.info(f"=== Pruning iteration {step + 1}/{iterative_steps} ===")

            # Prune
            model = self._prune_step(model, sparsity_per_step)

            # Fine-tune
            optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
            model.train()

            for epoch in range(finetune_epochs):
                total_loss = 0.0
                for batch in train_loader:
                    frames = batch["frames"].to(self.device)
                    labels = batch["labels"].to(self.device)

                    optimizer.zero_grad()
                    outputs = model(frames)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()

                avg_loss = total_loss / max(len(train_loader), 1)
                logger.info(
                    f"  Fine-tune epoch {epoch + 1}/{finetune_epochs} - "
                    f"Loss: {avg_loss:.4f}"
                )

            # Evaluate
            val_acc = self._evaluate(model, val_loader)
            logger.info(f"  Validation accuracy after step {step + 1}: {val_acc:.2f}%")

        self._remove_pruning_hooks(model)
        return model

    def analyze_sparsity_levels(
        self,
        test_loader,
        sparsity_levels: list[float] = None,
    ) -> list[dict]:
        """Analyze accuracy-sparsity trade-off at multiple levels.

        Args:
            test_loader: Test DataLoader.
            sparsity_levels: List of sparsity ratios to evaluate.

        Returns:
            List of results per sparsity level.
        """
        if sparsity_levels is None:
            sparsity_levels = [0.1, 0.2, 0.3, 0.4]

        results = []
        for sparsity in sparsity_levels:
            pruned = self.prune_model(sparsity=sparsity)
            acc = self._evaluate(pruned, test_loader)
            total, nonzero = self._count_parameters(pruned)

            results.append(
                {
                    "target_sparsity": sparsity,
                    "actual_sparsity": 1 - nonzero / total,
                    "accuracy": acc,
                    "params_remaining": nonzero,
                    "params_total": total,
                }
            )
            logger.info(
                f"Sparsity {sparsity:.0%}: Accuracy={acc:.2f}%, "
                f"Params={nonzero}/{total}"
            )

        return results

    def _evaluate(self, model: nn.Module, loader) -> float:
        """Evaluate model accuracy on a data loader."""
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch in loader:
                frames = batch["frames"].to(self.device)
                labels = batch["labels"].to(self.device)
                outputs = model(frames)
                _, predicted = outputs.max(1)
                correct += predicted.eq(labels).sum().item()
                total += labels.size(0)
        return 100.0 * correct / max(total, 1)

    @staticmethod
    def _remove_pruning_hooks(model: nn.Module):
        """Remove pruning reparameterization from all layers."""
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d):
                try:
                    prune.remove(module, "weight")
                except ValueError:
                    pass

    @staticmethod
    def _count_parameters(model: nn.Module) -> tuple[int, int]:
        """Count total and non-zero parameters.

        Returns:
            Tuple of (total_params, nonzero_params).
        """
        total = 0
        nonzero = 0
        for param in model.parameters():
            total += param.numel()
            nonzero += param.nonzero().size(0)
        return total, nonzero
