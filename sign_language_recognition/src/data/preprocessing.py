"""Data preprocessing pipeline for sign language video frames.

Implements frame normalization (224x224), temporal normalization
(fixed-length sampling, sliding window), and photometric normalization
(ImageNet statistics) for preparing video data for the CNN-GRU model.
"""

import numpy as np
import cv2
import torch
from typing import Optional


# ImageNet normalization statistics
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class FramePreprocessor:
    """Comprehensive frame preprocessing for sign language videos.

    Handles spatial resizing, temporal normalization, and photometric
    normalization to prepare video sequences for model input.

    Args:
        target_size: Spatial resolution for output frames (default 224).
        num_frames: Fixed number of frames for isolated recognition (default 16).
        window_size: Sliding window size for continuous recognition (default 16).
        window_stride: Stride for sliding window (default 8, 50% overlap).
        maintain_aspect_ratio: Whether to preserve aspect ratio during resize.
    """

    def __init__(
        self,
        target_size: int = 224,
        num_frames: int = 16,
        window_size: int = 16,
        window_stride: int = 8,
        maintain_aspect_ratio: bool = True,
    ):
        self.target_size = target_size
        self.num_frames = num_frames
        self.window_size = window_size
        self.window_stride = window_stride
        self.maintain_aspect_ratio = maintain_aspect_ratio

    def resize_frame(self, frame: np.ndarray) -> np.ndarray:
        """Resize a single frame to target_size x target_size.

        If maintain_aspect_ratio is True, pads with black borders to preserve
        the original aspect ratio.

        Args:
            frame: Input frame of shape (H, W, 3) in BGR format.

        Returns:
            Resized frame of shape (target_size, target_size, 3).
        """
        h, w = frame.shape[:2]
        target = self.target_size

        if self.maintain_aspect_ratio:
            scale = min(target / h, target / w)
            new_h, new_w = int(h * scale), int(w * scale)
            resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

            # Center-pad to target size
            canvas = np.zeros((target, target, 3), dtype=frame.dtype)
            y_offset = (target - new_h) // 2
            x_offset = (target - new_w) // 2
            canvas[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized
            return canvas
        else:
            return cv2.resize(frame, (target, target), interpolation=cv2.INTER_LINEAR)

    def normalize_photometric(self, frame: np.ndarray) -> np.ndarray:
        """Apply ImageNet photometric normalization.

        Converts BGR to RGB, scales to [0,1], then applies mean/std normalization.

        Args:
            frame: Input frame of shape (H, W, 3) in BGR uint8 format.

        Returns:
            Normalized frame of shape (H, W, 3) in float32.
        """
        # BGR to RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Scale to [0, 1]
        frame = frame.astype(np.float32) / 255.0
        # Apply ImageNet normalization
        frame = (frame - IMAGENET_MEAN) / IMAGENET_STD
        return frame

    def temporal_normalize_isolated(
        self, frames: list[np.ndarray]
    ) -> list[np.ndarray]:
        """Normalize temporal length for isolated sign recognition.

        Uses frame replication for short sequences and uniform downsampling
        for long sequences to produce exactly self.num_frames frames.

        Args:
            frames: List of video frames (variable length).

        Returns:
            List of exactly self.num_frames frames.
        """
        n = len(frames)
        target = self.num_frames

        if n == target:
            return frames
        elif n < target:
            # Replicate frames uniformly
            indices = np.linspace(0, n - 1, target, dtype=int)
        else:
            # Uniform downsampling
            indices = np.linspace(0, n - 1, target, dtype=int)

        return [frames[i] for i in indices]

    def temporal_normalize_continuous(
        self, frames: list[np.ndarray]
    ) -> list[list[np.ndarray]]:
        """Create sliding windows for continuous sign recognition.

        Produces overlapping windows with 50% overlap (stride=window_stride).

        Args:
            frames: List of video frames (variable length).

        Returns:
            List of frame windows, each containing window_size frames.
        """
        windows = []
        n = len(frames)

        if n < self.window_size:
            # Pad short sequences
            padded = self.temporal_normalize_isolated(frames)
            windows.append(padded)
        else:
            for start in range(0, n - self.window_size + 1, self.window_stride):
                window = frames[start : start + self.window_size]
                windows.append(window)

            # Handle last window if it doesn't align
            if (n - self.window_size) % self.window_stride != 0:
                window = frames[n - self.window_size : n]
                windows.append(window)

        return windows

    def process_video(
        self,
        frames: list[np.ndarray],
        mode: str = "isolated",
        hand_boxes: Optional[list[Optional[tuple[int, int, int, int]]]] = None,
    ) -> torch.Tensor:
        """Full preprocessing pipeline for a video sequence.

        Args:
            frames: List of BGR video frames.
            mode: 'isolated' for fixed-length or 'continuous' for sliding window.
            hand_boxes: Optional per-frame hand bounding boxes (x1, y1, x2, y2).

        Returns:
            Preprocessed tensor:
                isolated: (T, C, H, W) where T=num_frames
                continuous: (num_windows, T, C, H, W)
        """
        processed_frames = []
        for i, frame in enumerate(frames):
            # Crop to hand region if available
            if hand_boxes is not None and hand_boxes[i] is not None:
                x1, y1, x2, y2 = hand_boxes[i]
                frame = frame[y1:y2, x1:x2]

            frame = self.resize_frame(frame)
            frame = self.normalize_photometric(frame)
            processed_frames.append(frame)

        if mode == "isolated":
            normalized = self.temporal_normalize_isolated(processed_frames)
            # Convert to tensor: (T, H, W, C) -> (T, C, H, W)
            tensor = np.stack(normalized, axis=0)
            tensor = np.transpose(tensor, (0, 3, 1, 2))
            return torch.from_numpy(tensor)
        elif mode == "continuous":
            windows = self.temporal_normalize_continuous(processed_frames)
            window_tensors = []
            for window in windows:
                tensor = np.stack(window, axis=0)
                tensor = np.transpose(tensor, (0, 3, 1, 2))
                window_tensors.append(torch.from_numpy(tensor))
            return torch.stack(window_tensors)
        else:
            raise ValueError(f"Unknown mode: {mode}")

    def load_video(
        self, video_path: str, max_frames: int = 300
    ) -> list[np.ndarray]:
        """Load video frames from file.

        Args:
            video_path: Path to video file.
            max_frames: Maximum number of frames to load.

        Returns:
            List of BGR frames as numpy arrays.
        """
        cap = cv2.VideoCapture(video_path)
        frames = []

        while len(frames) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)

        cap.release()
        return frames
