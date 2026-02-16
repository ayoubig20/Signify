"""Training configuration for sign language recognition.

Centralizes all hyperparameters and training settings with sensible
defaults matching the project specification.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TrainingConfig:
    """Complete training configuration.

    Attributes:
        # Model architecture
        num_classes: Number of sign language classes.
        feature_dim: MobileNetV2 output dimension.
        gru_hidden: GRU hidden units per direction.
        gru_layers: Number of GRU layers.
        gru_dropout: Dropout between GRU layers.
        classifier_dropout: Dropout in classification head.
        mode: Recognition mode ('isolated' or 'continuous').

        # Training hyperparameters
        batch_size: Training batch size.
        learning_rate: Initial learning rate for Adam.
        weight_decay: L2 regularization coefficient.
        num_epochs: Maximum number of training epochs.
        gradient_clip: Maximum gradient norm.

        # Adam optimizer
        adam_beta1: Adam first moment decay.
        adam_beta2: Adam second moment decay.
        adam_epsilon: Adam numerical stability constant.

        # Learning rate schedule
        lr_scheduler: Type of LR scheduler.
        lr_step_size: Step size for StepLR.
        lr_gamma: Decay factor for StepLR.
        lr_patience: Patience for ReduceLROnPlateau.
        lr_min: Minimum learning rate.

        # Data
        data_root: Root directory for dataset.
        annotation_file: Path to annotation JSON.
        num_frames: Frames per clip.
        num_workers: DataLoader workers.
        use_hand_detection: Whether to use hand region cropping.

        # Model backbone
        pretrained_backbone: Use ImageNet pretrained weights.
        freeze_backbone_layers: Number of backbone layers to freeze.

        # Mixed precision
        use_amp: Enable automatic mixed precision.

        # Checkpointing
        checkpoint_dir: Directory for model checkpoints.
        save_every: Save checkpoint every N epochs.
        resume_from: Path to checkpoint to resume from.

        # Reproducibility
        seed: Random seed for reproducibility.

        # Early stopping
        early_stopping_patience: Epochs without improvement before stopping.

        # Logging
        log_dir: TensorBoard log directory.
        log_every: Log metrics every N steps.
    """

    # Model architecture
    num_classes: int = 500
    feature_dim: int = 1280
    gru_hidden: int = 512
    gru_layers: int = 2
    gru_dropout: float = 0.3
    classifier_dropout: float = 0.5
    mode: str = "isolated"

    # Training hyperparameters
    batch_size: int = 16
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    num_epochs: int = 100
    gradient_clip: float = 5.0

    # Adam optimizer
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8

    # Learning rate schedule
    lr_scheduler: str = "reduce_on_plateau"
    lr_step_size: int = 30
    lr_gamma: float = 0.1
    lr_patience: int = 10
    lr_min: float = 1e-6

    # Data
    data_root: str = "data/csl"
    annotation_file: Optional[str] = None
    num_frames: int = 16
    num_workers: int = 4
    use_hand_detection: bool = False

    # Model backbone
    pretrained_backbone: bool = True
    freeze_backbone_layers: int = 0

    # Mixed precision
    use_amp: bool = True

    # Checkpointing
    checkpoint_dir: str = "checkpoints"
    save_every: int = 5
    resume_from: Optional[str] = None

    # Reproducibility
    seed: int = 42

    # Early stopping
    early_stopping_patience: int = 20

    # Logging
    log_dir: str = "runs"
    log_every: int = 10

    def to_dict(self) -> dict:
        """Convert config to dictionary for serialization."""
        return {k: v for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, d: dict) -> "TrainingConfig":
        """Create config from dictionary."""
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in valid_keys}
        return cls(**filtered)
