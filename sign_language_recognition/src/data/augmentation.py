"""Data augmentation strategies for sign language video training.

Implements spatial augmentations (flip, rotate, color jitter, blur) and
temporal augmentations (random cropping, speed variation) designed
specifically for sign language gesture video data.
"""

import random
import numpy as np
import cv2
from typing import Optional


class SignLanguageAugmentor:
    """Comprehensive augmentation pipeline for sign language videos.

    Applies spatial and temporal augmentations to video sequences during
    training to improve model robustness and generalization.

    Args:
        spatial_config: Dictionary of spatial augmentation parameters.
        temporal_config: Dictionary of temporal augmentation parameters.
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        spatial_config: Optional[dict] = None,
        temporal_config: Optional[dict] = None,
        seed: Optional[int] = None,
    ):
        self.spatial_config = spatial_config or self._default_spatial_config()
        self.temporal_config = temporal_config or self._default_temporal_config()

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

    @staticmethod
    def _default_spatial_config() -> dict:
        return {
            "horizontal_flip_prob": 0.5,
            "rotation_prob": 0.3,
            "rotation_range": 15,
            "color_jitter_prob": 0.3,
            "brightness_range": 0.2,
            "contrast_range": 0.2,
            "saturation_range": 0.2,
            "hue_range": 10,
            "gaussian_blur_prob": 0.2,
            "blur_sigma_min": 0.1,
            "blur_sigma_max": 2.0,
        }

    @staticmethod
    def _default_temporal_config() -> dict:
        return {
            "temporal_crop_prob": 0.5,
            "temporal_crop_min": 0.8,
            "temporal_crop_max": 1.0,
            "speed_variation_prob": 0.3,
            "speed_min": 0.9,
            "speed_max": 1.1,
        }

    def apply_horizontal_flip(
        self, frames: list[np.ndarray]
    ) -> list[np.ndarray]:
        """Randomly flip all frames horizontally.

        Args:
            frames: List of video frames.

        Returns:
            Flipped frames (or original if not triggered).
        """
        if random.random() < self.spatial_config["horizontal_flip_prob"]:
            return [cv2.flip(f, 1) for f in frames]
        return frames

    def apply_rotation(
        self, frames: list[np.ndarray]
    ) -> list[np.ndarray]:
        """Randomly rotate all frames by the same angle.

        Args:
            frames: List of video frames.

        Returns:
            Rotated frames (or original if not triggered).
        """
        if random.random() < self.spatial_config["rotation_prob"]:
            angle = random.uniform(
                -self.spatial_config["rotation_range"],
                self.spatial_config["rotation_range"],
            )
            h, w = frames[0].shape[:2]
            center = (w // 2, h // 2)
            matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            return [
                cv2.warpAffine(f, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)
                for f in frames
            ]
        return frames

    def apply_color_jitter(
        self, frames: list[np.ndarray]
    ) -> list[np.ndarray]:
        """Apply random color jittering (brightness, contrast, saturation, hue).

        Same jitter parameters are applied consistently across all frames.

        Args:
            frames: List of BGR video frames.

        Returns:
            Color-jittered frames.
        """
        if random.random() >= self.spatial_config["color_jitter_prob"]:
            return frames

        cfg = self.spatial_config
        brightness = random.uniform(1 - cfg["brightness_range"], 1 + cfg["brightness_range"])
        contrast = random.uniform(1 - cfg["contrast_range"], 1 + cfg["contrast_range"])
        saturation = random.uniform(1 - cfg["saturation_range"], 1 + cfg["saturation_range"])
        hue_shift = random.uniform(-cfg["hue_range"], cfg["hue_range"])

        jittered = []
        for frame in frames:
            f = frame.astype(np.float32)

            # Brightness
            f = f * brightness

            # Contrast
            mean = f.mean()
            f = (f - mean) * contrast + mean

            # Saturation and hue in HSV
            f = np.clip(f, 0, 255).astype(np.uint8)
            hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 1] *= saturation
            hsv[:, :, 0] += hue_shift
            hsv[:, :, 0] = np.mod(hsv[:, :, 0], 180)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
            f = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

            jittered.append(f)

        return jittered

    def apply_gaussian_blur(
        self, frames: list[np.ndarray]
    ) -> list[np.ndarray]:
        """Apply random Gaussian blur with the same sigma to all frames.

        Args:
            frames: List of video frames.

        Returns:
            Blurred frames (or original if not triggered).
        """
        if random.random() < self.spatial_config["gaussian_blur_prob"]:
            sigma = random.uniform(
                self.spatial_config["blur_sigma_min"],
                self.spatial_config["blur_sigma_max"],
            )
            # Kernel size must be odd
            ksize = int(np.ceil(sigma * 6)) | 1
            return [cv2.GaussianBlur(f, (ksize, ksize), sigma) for f in frames]
        return frames

    def apply_temporal_crop(
        self, frames: list[np.ndarray]
    ) -> list[np.ndarray]:
        """Randomly crop a temporal sub-sequence (80-100% of original).

        Args:
            frames: List of video frames.

        Returns:
            Temporally cropped frames.
        """
        if random.random() >= self.temporal_config["temporal_crop_prob"]:
            return frames

        n = len(frames)
        crop_ratio = random.uniform(
            self.temporal_config["temporal_crop_min"],
            self.temporal_config["temporal_crop_max"],
        )
        crop_len = max(1, int(n * crop_ratio))
        start = random.randint(0, n - crop_len)
        return frames[start : start + crop_len]

    def apply_speed_variation(
        self, frames: list[np.ndarray]
    ) -> list[np.ndarray]:
        """Simulate playback speed variation by resampling frames.

        Speed < 1.0 = slower (more frames), speed > 1.0 = faster (fewer frames).

        Args:
            frames: List of video frames.

        Returns:
            Speed-modified frame sequence.
        """
        if random.random() >= self.temporal_config["speed_variation_prob"]:
            return frames

        n = len(frames)
        speed = random.uniform(
            self.temporal_config["speed_min"],
            self.temporal_config["speed_max"],
        )
        new_len = max(1, int(n / speed))
        indices = np.linspace(0, n - 1, new_len, dtype=int)
        return [frames[i] for i in indices]

    def augment(
        self, frames: list[np.ndarray], apply_spatial: bool = True, apply_temporal: bool = True
    ) -> list[np.ndarray]:
        """Apply the full augmentation pipeline to a video sequence.

        Temporal augmentations are applied first (cropping, speed), then
        spatial augmentations (flip, rotate, color, blur).

        Args:
            frames: List of BGR video frames.
            apply_spatial: Whether to apply spatial augmentations.
            apply_temporal: Whether to apply temporal augmentations.

        Returns:
            Augmented video frames.
        """
        if apply_temporal:
            frames = self.apply_temporal_crop(frames)
            frames = self.apply_speed_variation(frames)

        if apply_spatial:
            frames = self.apply_horizontal_flip(frames)
            frames = self.apply_rotation(frames)
            frames = self.apply_color_jitter(frames)
            frames = self.apply_gaussian_blur(frames)

        return frames
