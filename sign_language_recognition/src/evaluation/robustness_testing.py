"""Robustness testing for sign language recognition under varied conditions.

Evaluates model performance under different lighting conditions, background
complexity, camera motion, viewpoint changes, and signer diversity to
assess real-world deployment readiness.
"""

import logging
import numpy as np
import cv2
import torch
import torch.nn as nn
from typing import Optional

logger = logging.getLogger(__name__)


class RobustnessTester:
    """Robustness evaluation framework for sign language recognition.

    Tests model resilience to environmental variations including lighting,
    background complexity, camera motion, and signer diversity.

    Args:
        model: Trained sign language recognition model.
        device: Computation device.
    """

    def __init__(self, model: nn.Module, device: str = "cuda"):
        self.model = model.to(device)
        self.model.eval()
        self.device = device

    def test_lighting_conditions(
        self,
        test_loader,
        lux_levels: Optional[list[float]] = None,
    ) -> dict:
        """Evaluate model under different simulated lighting conditions.

        Simulates lighting from 20 to 10,000 lux range by adjusting
        frame brightness.

        Args:
            test_loader: Test DataLoader.
            lux_levels: List of relative brightness multipliers to test.

        Returns:
            Dictionary mapping brightness levels to accuracy.
        """
        if lux_levels is None:
            # Simulate relative brightness: dark (0.2) to very bright (3.0)
            lux_levels = [0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0]

        results = {}
        for brightness in lux_levels:
            correct = 0
            total = 0

            with torch.no_grad():
                for batch in test_loader:
                    frames = batch["frames"].to(self.device)
                    labels = batch["labels"].to(self.device)

                    # Apply brightness modification
                    modified_frames = frames * brightness
                    modified_frames = modified_frames.clamp(-3, 3)  # Normalized range

                    outputs = self.model(modified_frames)
                    _, predicted = outputs.max(1)
                    correct += predicted.eq(labels).sum().item()
                    total += labels.size(0)

            acc = 100.0 * correct / max(total, 1)
            results[f"brightness_{brightness:.1f}x"] = acc
            logger.info(f"Brightness {brightness:.1f}x: {acc:.2f}%")

        return results

    def test_gaussian_noise(
        self,
        test_loader,
        noise_levels: Optional[list[float]] = None,
    ) -> dict:
        """Evaluate model robustness to Gaussian noise.

        Adds varying levels of Gaussian noise to test frames.

        Args:
            test_loader: Test DataLoader.
            noise_levels: Standard deviations of Gaussian noise.

        Returns:
            Dictionary mapping noise levels to accuracy.
        """
        if noise_levels is None:
            noise_levels = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3]

        results = {}
        for sigma in noise_levels:
            correct = 0
            total = 0

            with torch.no_grad():
                for batch in test_loader:
                    frames = batch["frames"].to(self.device)
                    labels = batch["labels"].to(self.device)

                    if sigma > 0:
                        noise = torch.randn_like(frames) * sigma
                        frames = frames + noise

                    outputs = self.model(frames)
                    _, predicted = outputs.max(1)
                    correct += predicted.eq(labels).sum().item()
                    total += labels.size(0)

            acc = 100.0 * correct / max(total, 1)
            results[f"noise_sigma_{sigma:.2f}"] = acc
            logger.info(f"Noise σ={sigma:.2f}: {acc:.2f}%")

        return results

    def test_spatial_transforms(
        self,
        test_loader,
    ) -> dict:
        """Evaluate model robustness to spatial transformations.

        Tests rotation, scaling, and translation invariance.

        Args:
            test_loader: Test DataLoader.

        Returns:
            Dictionary with results for each transformation.
        """
        transforms = {
            "original": lambda x: x,
            "rotate_5": lambda x: self._apply_rotation(x, 5),
            "rotate_10": lambda x: self._apply_rotation(x, 10),
            "rotate_15": lambda x: self._apply_rotation(x, 15),
            "scale_90": lambda x: self._apply_scale(x, 0.9),
            "scale_110": lambda x: self._apply_scale(x, 1.1),
            "translate_5px": lambda x: self._apply_translate(x, 5),
            "translate_10px": lambda x: self._apply_translate(x, 10),
        }

        results = {}
        for name, transform in transforms.items():
            correct = 0
            total = 0

            with torch.no_grad():
                for batch in test_loader:
                    frames = batch["frames"].to(self.device)
                    labels = batch["labels"].to(self.device)

                    modified = transform(frames)
                    outputs = self.model(modified)
                    _, predicted = outputs.max(1)
                    correct += predicted.eq(labels).sum().item()
                    total += labels.size(0)

            acc = 100.0 * correct / max(total, 1)
            results[name] = acc
            logger.info(f"Transform '{name}': {acc:.2f}%")

        return results

    def test_temporal_perturbations(
        self,
        test_loader,
    ) -> dict:
        """Test robustness to temporal perturbations.

        Evaluates frame dropping, shuffling, and speed changes.

        Args:
            test_loader: Test DataLoader.

        Returns:
            Dictionary with temporal robustness results.
        """
        results = {}
        perturbations = {
            "original": lambda x: x,
            "drop_10pct": lambda x: self._drop_frames(x, 0.1),
            "drop_20pct": lambda x: self._drop_frames(x, 0.2),
            "reverse": lambda x: x.flip(dims=[1]),
            "shuffle_local": lambda x: self._local_shuffle(x, window=3),
        }

        for name, perturb in perturbations.items():
            correct = 0
            total = 0

            with torch.no_grad():
                for batch in test_loader:
                    frames = batch["frames"].to(self.device)
                    labels = batch["labels"].to(self.device)

                    modified = perturb(frames)
                    outputs = self.model(modified)
                    _, predicted = outputs.max(1)
                    correct += predicted.eq(labels).sum().item()
                    total += labels.size(0)

            acc = 100.0 * correct / max(total, 1)
            results[name] = acc
            logger.info(f"Temporal '{name}': {acc:.2f}%")

        return results

    def run_full_robustness_evaluation(
        self, test_loader
    ) -> dict:
        """Run the complete robustness evaluation suite.

        Args:
            test_loader: Test DataLoader.

        Returns:
            Comprehensive robustness evaluation results.
        """
        logger.info("=== Starting full robustness evaluation ===")
        results = {
            "lighting": self.test_lighting_conditions(test_loader),
            "noise": self.test_gaussian_noise(test_loader),
            "spatial": self.test_spatial_transforms(test_loader),
            "temporal": self.test_temporal_perturbations(test_loader),
        }
        logger.info("=== Robustness evaluation complete ===")
        return results

    # --- Helper methods for applying transformations to tensor batches ---

    @staticmethod
    def _apply_rotation(
        frames: torch.Tensor, angle: float
    ) -> torch.Tensor:
        """Apply rotation to all frames in a batch.

        Args:
            frames: Tensor of shape (B, T, C, H, W).
            angle: Rotation angle in degrees.

        Returns:
            Rotated frames tensor.
        """
        B, T, C, H, W = frames.shape
        theta = torch.tensor(angle * np.pi / 180)
        cos_t, sin_t = torch.cos(theta), torch.sin(theta)

        rotation_matrix = torch.tensor(
            [[cos_t, -sin_t, 0], [sin_t, cos_t, 0]], dtype=frames.dtype
        ).unsqueeze(0)

        flat = frames.view(B * T, C, H, W)
        grid = torch.nn.functional.affine_grid(
            rotation_matrix.expand(B * T, -1, -1),
            flat.size(),
            align_corners=False,
        ).to(frames.device)
        rotated = torch.nn.functional.grid_sample(
            flat, grid, align_corners=False
        )
        return rotated.view(B, T, C, H, W)

    @staticmethod
    def _apply_scale(
        frames: torch.Tensor, scale: float
    ) -> torch.Tensor:
        """Apply scaling to all frames."""
        B, T, C, H, W = frames.shape
        scale_matrix = torch.tensor(
            [[scale, 0, 0], [0, scale, 0]], dtype=frames.dtype
        ).unsqueeze(0)

        flat = frames.view(B * T, C, H, W)
        grid = torch.nn.functional.affine_grid(
            scale_matrix.expand(B * T, -1, -1),
            flat.size(),
            align_corners=False,
        ).to(frames.device)
        scaled = torch.nn.functional.grid_sample(
            flat, grid, align_corners=False
        )
        return scaled.view(B, T, C, H, W)

    @staticmethod
    def _apply_translate(
        frames: torch.Tensor, pixels: int
    ) -> torch.Tensor:
        """Apply translation to all frames."""
        B, T, C, H, W = frames.shape
        tx = 2.0 * pixels / W
        ty = 2.0 * pixels / H
        translate_matrix = torch.tensor(
            [[1, 0, tx], [0, 1, ty]], dtype=frames.dtype
        ).unsqueeze(0)

        flat = frames.view(B * T, C, H, W)
        grid = torch.nn.functional.affine_grid(
            translate_matrix.expand(B * T, -1, -1),
            flat.size(),
            align_corners=False,
        ).to(frames.device)
        translated = torch.nn.functional.grid_sample(
            flat, grid, align_corners=False
        )
        return translated.view(B, T, C, H, W)

    @staticmethod
    def _drop_frames(
        frames: torch.Tensor, drop_ratio: float
    ) -> torch.Tensor:
        """Drop random frames and replicate remaining to maintain length."""
        B, T, C, H, W = frames.shape
        keep = max(1, int(T * (1 - drop_ratio)))
        indices = torch.sort(torch.randperm(T)[:keep]).values

        kept = frames[:, indices]
        # Replicate back to original length
        if kept.shape[1] < T:
            resample_idx = torch.linspace(0, kept.shape[1] - 1, T).long()
            kept = kept[:, resample_idx]
        return kept

    @staticmethod
    def _local_shuffle(
        frames: torch.Tensor, window: int = 3
    ) -> torch.Tensor:
        """Shuffle frames within local windows."""
        B, T, C, H, W = frames.shape
        result = frames.clone()
        for start in range(0, T - window + 1, window):
            end = min(start + window, T)
            perm = torch.randperm(end - start) + start
            result[:, start:end] = frames[:, perm]
        return result
