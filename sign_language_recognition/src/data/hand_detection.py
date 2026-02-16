"""Hand region detection using MediaPipe for sign language preprocessing.

Integrates MediaPipe Hands for bounding box extraction with margin expansion,
multi-hand unified bounding box computation, and Kalman filter temporal
smoothing for detection stability.
"""

import numpy as np
import cv2

try:
    import mediapipe as mp
except ImportError:
    mp = None


class KalmanBoxFilter:
    """Kalman filter for temporal smoothing of bounding box coordinates.

    Smooths jitter in detected hand bounding boxes across frames
    using a constant-velocity Kalman filter model.
    """

    def __init__(self):
        # State: [x1, y1, x2, y2, dx1, dy1, dx2, dy2]
        self.kf = cv2.KalmanFilter(8, 4)

        # Transition matrix (constant velocity model)
        self.kf.transitionMatrix = np.eye(8, dtype=np.float32)
        for i in range(4):
            self.kf.transitionMatrix[i, i + 4] = 1.0

        # Measurement matrix
        self.kf.measurementMatrix = np.zeros((4, 8), dtype=np.float32)
        for i in range(4):
            self.kf.measurementMatrix[i, i] = 1.0

        # Process and measurement noise
        self.kf.processNoiseCov = np.eye(8, dtype=np.float32) * 1e-2
        self.kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * 1e-1
        self.kf.errorCovPost = np.eye(8, dtype=np.float32)

        self.initialized = False

    def update(self, bbox: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        """Update filter with new measurement and return smoothed bbox.

        Args:
            bbox: Detected bounding box (x1, y1, x2, y2).

        Returns:
            Smoothed bounding box (x1, y1, x2, y2).
        """
        measurement = np.array(bbox, dtype=np.float32).reshape(4, 1)

        if not self.initialized:
            self.kf.statePost[:4] = measurement
            self.kf.statePost[4:] = 0
            self.initialized = True
            return bbox

        self.kf.predict()
        corrected = self.kf.correct(measurement)
        smoothed = corrected[:4].flatten().astype(int)
        return tuple(smoothed.tolist())

    def predict(self) -> tuple[int, int, int, int]:
        """Predict next bounding box without measurement update.

        Returns:
            Predicted bounding box (x1, y1, x2, y2).
        """
        if not self.initialized:
            return (0, 0, 0, 0)
        predicted = self.kf.predict()
        return tuple(predicted[:4].flatten().astype(int).tolist())

    def reset(self):
        """Reset the filter state."""
        self.initialized = False


class HandDetector:
    """MediaPipe-based hand region detector for sign language videos.

    Detects hand landmarks, computes bounding boxes with configurable
    expansion margin, handles multi-hand scenarios with unified bounding
    boxes, and applies Kalman filter temporal smoothing.

    Args:
        expansion_margin: Fractional margin to expand bounding box (default 0.2 = 20%).
        max_num_hands: Maximum number of hands to detect (default 2).
        min_detection_confidence: Minimum detection confidence (default 0.5).
        min_tracking_confidence: Minimum tracking confidence (default 0.5).
        use_temporal_smoothing: Whether to apply Kalman filter smoothing.
    """

    def __init__(
        self,
        expansion_margin: float = 0.2,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        use_temporal_smoothing: bool = True,
    ):
        self.expansion_margin = expansion_margin
        self.use_temporal_smoothing = use_temporal_smoothing

        if mp is not None:
            self.hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=max_num_hands,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        else:
            self.hands = None

        self.kalman_filter = KalmanBoxFilter() if use_temporal_smoothing else None
        self._last_valid_box = None

    def detect_hands(
        self, frame: np.ndarray
    ) -> list[tuple[int, int, int, int]]:
        """Detect hand regions in a single frame.

        Args:
            frame: BGR input frame of shape (H, W, 3).

        Returns:
            List of bounding boxes [(x1, y1, x2, y2), ...] for each hand.
        """
        if self.hands is None:
            return []

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        boxes = []
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                x_coords = [lm.x * w for lm in hand_landmarks.landmark]
                y_coords = [lm.y * h for lm in hand_landmarks.landmark]

                x1 = int(min(x_coords))
                y1 = int(min(y_coords))
                x2 = int(max(x_coords))
                y2 = int(max(y_coords))

                # Expand with margin
                box_w = x2 - x1
                box_h = y2 - y1
                margin_x = int(box_w * self.expansion_margin)
                margin_y = int(box_h * self.expansion_margin)

                x1 = max(0, x1 - margin_x)
                y1 = max(0, y1 - margin_y)
                x2 = min(w, x2 + margin_x)
                y2 = min(h, y2 + margin_y)

                boxes.append((x1, y1, x2, y2))

        return boxes

    def get_unified_box(
        self, boxes: list[tuple[int, int, int, int]]
    ) -> tuple[int, int, int, int] | None:
        """Compute unified bounding box for multi-hand signs.

        Merges all detected hand boxes into a single encompassing box
        for two-handed signs.

        Args:
            boxes: List of individual hand bounding boxes.

        Returns:
            Unified bounding box (x1, y1, x2, y2) or None if no hands detected.
        """
        if not boxes:
            return None

        x1 = min(b[0] for b in boxes)
        y1 = min(b[1] for b in boxes)
        x2 = max(b[2] for b in boxes)
        y2 = max(b[3] for b in boxes)

        return (x1, y1, x2, y2)

    def detect_unified(
        self, frame: np.ndarray
    ) -> tuple[int, int, int, int] | None:
        """Detect hands and return a single unified bounding box.

        Applies temporal smoothing if enabled.

        Args:
            frame: BGR input frame.

        Returns:
            Smoothed unified bounding box or None.
        """
        boxes = self.detect_hands(frame)
        unified = self.get_unified_box(boxes)

        if unified is None:
            if self._last_valid_box is not None:
                # Use prediction from Kalman filter if available
                if self.kalman_filter and self.kalman_filter.initialized:
                    return self.kalman_filter.predict()
                return self._last_valid_box
            return None

        if self.kalman_filter:
            unified = self.kalman_filter.update(unified)

        self._last_valid_box = unified
        return unified

    def process_video_frames(
        self, frames: list[np.ndarray]
    ) -> list[tuple[int, int, int, int] | None]:
        """Detect hand regions for all frames in a video.

        Args:
            frames: List of BGR frames.

        Returns:
            List of bounding boxes (one per frame, None if no detection).
        """
        self.reset()
        boxes = []
        for frame in frames:
            box = self.detect_unified(frame)
            boxes.append(box)
        return boxes

    def reset(self):
        """Reset detector state for a new video."""
        if self.kalman_filter:
            self.kalman_filter.reset()
        self._last_valid_box = None

    def close(self):
        """Release MediaPipe resources."""
        if self.hands is not None:
            self.hands.close()
