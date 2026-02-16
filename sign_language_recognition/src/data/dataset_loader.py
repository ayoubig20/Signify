"""Dataset loading for Chinese Sign Language (CSL) with signer-independent splits.

Implements PyTorch Dataset classes for loading CSL video data with
signer-independent train/val/test splits (70/15/15), supporting both
isolated and continuous recognition modes.
"""

import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Optional

from .preprocessing import FramePreprocessor
from .augmentation import SignLanguageAugmentor
from .hand_detection import HandDetector


class CSLDataset(Dataset):
    """Chinese Sign Language dataset with signer-independent splits.

    Loads CSL video sequences and labels, with optional hand detection
    preprocessing and data augmentation for training.

    Args:
        data_root: Root directory containing video data.
        split: Dataset split ('train', 'val', 'test').
        mode: Recognition mode ('isolated' or 'continuous').
        num_frames: Number of frames per clip for isolated mode.
        num_classes: Number of sign classes (default 500).
        num_signers: Total number of signers in dataset (default 50).
        transform: Optional preprocessing transform.
        augmentor: Optional augmentation pipeline (training only).
        use_hand_detection: Whether to crop to hand regions.
        annotation_file: Path to annotation JSON file.
    """

    # Signer-independent split ratios
    TRAIN_RATIO = 0.70
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15

    def __init__(
        self,
        data_root: str,
        split: str = "train",
        mode: str = "isolated",
        num_frames: int = 16,
        num_classes: int = 500,
        num_signers: int = 50,
        transform: Optional[FramePreprocessor] = None,
        augmentor: Optional[SignLanguageAugmentor] = None,
        use_hand_detection: bool = False,
        annotation_file: Optional[str] = None,
    ):
        assert split in ("train", "val", "test"), f"Invalid split: {split}"
        assert mode in ("isolated", "continuous"), f"Invalid mode: {mode}"

        self.data_root = data_root
        self.split = split
        self.mode = mode
        self.num_frames = num_frames
        self.num_classes = num_classes

        self.transform = transform or FramePreprocessor(num_frames=num_frames)
        self.augmentor = augmentor if split == "train" else None
        self.hand_detector = HandDetector() if use_hand_detection else None

        # Create signer-independent splits
        self.signer_ids = self._create_signer_splits(num_signers)
        self.samples = self._load_annotations(annotation_file)

    def _create_signer_splits(self, num_signers: int) -> list[int]:
        """Partition signers into train/val/test sets.

        Args:
            num_signers: Total number of signers.

        Returns:
            List of signer IDs belonging to the current split.
        """
        all_signers = list(range(num_signers))
        # Use fixed seed for reproducible splits
        rng = np.random.RandomState(42)
        rng.shuffle(all_signers)

        n_train = int(num_signers * self.TRAIN_RATIO)
        n_val = int(num_signers * self.VAL_RATIO)

        if self.split == "train":
            return all_signers[:n_train]
        elif self.split == "val":
            return all_signers[n_train : n_train + n_val]
        else:
            return all_signers[n_train + n_val :]

    def _load_annotations(
        self, annotation_file: Optional[str]
    ) -> list[dict]:
        """Load dataset annotations and filter by signer split.

        Expected annotation format:
        [
            {
                "video_path": "path/to/video.avi",
                "label": 42,
                "signer_id": 5,
                "gloss": "hello"
            },
            ...
        ]

        Args:
            annotation_file: Path to JSON annotation file.

        Returns:
            Filtered list of sample dictionaries.
        """
        if annotation_file and os.path.exists(annotation_file):
            with open(annotation_file, "r") as f:
                all_annotations = json.load(f)
        else:
            # Auto-discover from directory structure
            all_annotations = self._discover_from_directory()

        # Filter by signer split
        filtered = [
            s for s in all_annotations if s.get("signer_id", 0) in self.signer_ids
        ]

        return filtered

    def _discover_from_directory(self) -> list[dict]:
        """Auto-discover samples from standard CSL directory structure.

        Expected structure:
            data_root/
                signer_XX/
                    class_YYY/
                        sample_ZZZ.avi

        Returns:
            List of discovered sample dictionaries.
        """
        samples = []
        if not os.path.exists(self.data_root):
            return samples

        for signer_dir in sorted(os.listdir(self.data_root)):
            signer_path = os.path.join(self.data_root, signer_dir)
            if not os.path.isdir(signer_path):
                continue

            try:
                signer_id = int(signer_dir.split("_")[-1])
            except (ValueError, IndexError):
                continue

            for class_dir in sorted(os.listdir(signer_path)):
                class_path = os.path.join(signer_path, class_dir)
                if not os.path.isdir(class_path):
                    continue

                try:
                    label = int(class_dir.split("_")[-1])
                except (ValueError, IndexError):
                    continue

                for video_file in sorted(os.listdir(class_path)):
                    if video_file.endswith((".avi", ".mp4", ".mov")):
                        samples.append(
                            {
                                "video_path": os.path.join(
                                    class_path, video_file
                                ),
                                "label": label,
                                "signer_id": signer_id,
                                "gloss": class_dir,
                            }
                        )

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        """Load and preprocess a single video sample.

        Args:
            idx: Sample index.

        Returns:
            Dictionary with keys:
                - 'frames': Preprocessed tensor (T, C, H, W)
                - 'label': Integer class label
                - 'video_path': Path to source video
                - 'gloss': Sign gloss text
        """
        sample = self.samples[idx]
        video_path = sample["video_path"]
        label = sample["label"]

        # Load video frames
        frames = self.transform.load_video(video_path)

        if len(frames) == 0:
            # Return a blank sequence for missing/corrupt videos
            blank = np.zeros(
                (self.transform.target_size, self.transform.target_size, 3),
                dtype=np.uint8,
            )
            frames = [blank] * self.num_frames

        # Hand detection
        hand_boxes = None
        if self.hand_detector:
            hand_boxes = self.hand_detector.process_video_frames(frames)

        # Data augmentation (training only)
        if self.augmentor:
            frames = self.augmentor.augment(frames)

        # Preprocess
        tensor = self.transform.process_video(frames, mode=self.mode, hand_boxes=hand_boxes)

        return {
            "frames": tensor,
            "label": label,
            "video_path": video_path,
            "gloss": sample.get("gloss", ""),
        }


def collate_fn(batch: list[dict]) -> dict:
    """Custom collate function handling variable-length sequences.

    Args:
        batch: List of sample dictionaries from CSLDataset.__getitem__.

    Returns:
        Batched dictionary with padded tensors and lengths.
    """
    frames = [item["frames"] for item in batch]
    labels = [item["label"] for item in batch]

    # Determine max sequence length in batch
    lengths = torch.tensor([f.shape[0] for f in frames])
    max_len = lengths.max().item()

    # Pad sequences to max length
    padded = []
    for f in frames:
        if f.shape[0] < max_len:
            pad_size = max_len - f.shape[0]
            padding = torch.zeros(pad_size, *f.shape[1:])
            f = torch.cat([f, padding], dim=0)
        padded.append(f)

    return {
        "frames": torch.stack(padded),
        "labels": torch.tensor(labels, dtype=torch.long),
        "lengths": lengths,
        "video_paths": [item["video_path"] for item in batch],
        "glosses": [item["gloss"] for item in batch],
    }


def create_data_loaders(
    data_root: str,
    batch_size: int = 16,
    num_workers: int = 4,
    num_frames: int = 16,
    num_classes: int = 500,
    mode: str = "isolated",
    use_hand_detection: bool = False,
    annotation_file: Optional[str] = None,
) -> dict[str, DataLoader]:
    """Create train/val/test data loaders with signer-independent splits.

    Args:
        data_root: Root directory for video data.
        batch_size: Batch size (default 16).
        num_workers: Number of dataloader workers.
        num_frames: Frames per clip for isolated mode.
        num_classes: Number of sign classes.
        mode: Recognition mode.
        use_hand_detection: Whether to use hand region detection.
        annotation_file: Path to annotation JSON.

    Returns:
        Dictionary with 'train', 'val', 'test' DataLoader instances.
    """
    preprocessor = FramePreprocessor(num_frames=num_frames)
    augmentor = SignLanguageAugmentor()

    loaders = {}
    for split in ("train", "val", "test"):
        dataset = CSLDataset(
            data_root=data_root,
            split=split,
            mode=mode,
            num_frames=num_frames,
            num_classes=num_classes,
            transform=preprocessor,
            augmentor=augmentor if split == "train" else None,
            use_hand_detection=use_hand_detection,
            annotation_file=annotation_file,
        )

        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=True,
            drop_last=(split == "train"),
        )

    return loaders
