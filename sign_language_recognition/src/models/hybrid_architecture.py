"""Hybrid CNN-GRU architecture for sign language recognition.

Combines MobileNetV2 spatial feature extraction with Bidirectional GRU
temporal modeling for end-to-end sign language video recognition.
Supports both isolated and continuous recognition modes.
"""

import torch
import torch.nn as nn

from .mobilenet_backbone import MobileNetV2Backbone
from .gru_temporal import BidirectionalGRU
from .classification_head import (
    IsolatedClassificationHead,
    ContinuousClassificationHead,
)


class HybridCNNGRU(nn.Module):
    """Hybrid CNN-GRU model for sign language recognition.

    Pipeline: Video frames -> MobileNetV2 (per-frame) -> BiGRU (temporal)
    -> Classification head (isolated or continuous).

    Args:
        num_classes: Number of sign language classes (default 500).
        feature_dim: MobileNetV2 output dimension (default 1280).
        gru_hidden: GRU hidden units per direction (default 512).
        gru_layers: Number of GRU layers (default 2).
        gru_dropout: Dropout between GRU layers (default 0.3).
        classifier_dropout: Dropout in classification head (default 0.5).
        pretrained_backbone: Use ImageNet pretrained MobileNetV2 (default True).
        freeze_backbone_layers: Number of backbone layers to freeze (default 0).
        mode: Recognition mode, 'isolated' or 'continuous' (default 'isolated').
    """

    def __init__(
        self,
        num_classes: int = 500,
        feature_dim: int = 1280,
        gru_hidden: int = 512,
        gru_layers: int = 2,
        gru_dropout: float = 0.3,
        classifier_dropout: float = 0.5,
        pretrained_backbone: bool = True,
        freeze_backbone_layers: int = 0,
        mode: str = "isolated",
    ):
        super().__init__()
        self.mode = mode
        self.num_classes = num_classes

        # Stage 3: Spatial Feature Extraction
        self.backbone = MobileNetV2Backbone(
            pretrained=pretrained_backbone,
            freeze_layers=freeze_backbone_layers,
            feature_dim=feature_dim,
        )

        # Stage 4: Temporal Modeling
        self.temporal = BidirectionalGRU(
            input_dim=feature_dim,
            hidden_dim=gru_hidden,
            num_layers=gru_layers,
            dropout=gru_dropout,
        )

        temporal_output_dim = gru_hidden * 2  # Bidirectional

        # Stage 5: Classification
        if mode == "isolated":
            self.classifier = IsolatedClassificationHead(
                input_dim=temporal_output_dim,
                num_classes=num_classes,
                dropout=classifier_dropout,
            )
        elif mode == "continuous":
            self.classifier = ContinuousClassificationHead(
                input_dim=temporal_output_dim,
                num_classes=num_classes + 1,  # +1 for CTC blank
                dropout=classifier_dropout,
            )
        else:
            raise ValueError(f"Unknown mode: {mode}. Use 'isolated' or 'continuous'.")

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor = None,
    ) -> torch.Tensor:
        """Forward pass through the full hybrid architecture.

        Args:
            x: Input video tensor of shape (B, T, C, H, W).
            lengths: Optional sequence lengths for variable-length inputs (B,).

        Returns:
            For isolated mode: Class logits of shape (B, num_classes).
            For continuous mode: Log-probs of shape (T, B, num_classes+1).
        """
        # Extract per-frame spatial features: (B, T, C, H, W) -> (B, T, feature_dim)
        spatial_features = self.backbone.extract_sequence_features(x)

        # Model temporal dynamics: (B, T, feature_dim) -> (B, T, gru_hidden*2)
        temporal_output, hidden = self.temporal(spatial_features, lengths)

        # Classify
        output = self.classifier(temporal_output)

        return output

    def get_model_summary(self) -> dict:
        """Return a summary of model architecture and parameter counts."""
        backbone_params = self.backbone.get_total_params()
        temporal_params = sum(p.numel() for p in self.temporal.parameters())
        classifier_params = sum(p.numel() for p in self.classifier.parameters())
        total_params = backbone_params + temporal_params + classifier_params
        trainable_params = sum(
            p.numel() for p in self.parameters() if p.requires_grad
        )

        return {
            "mode": self.mode,
            "num_classes": self.num_classes,
            "backbone_params": backbone_params,
            "temporal_params": temporal_params,
            "classifier_params": classifier_params,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "model_size_mb": total_params * 4 / (1024 * 1024),  # FP32
        }

    @classmethod
    def create_teacher(cls, num_classes: int = 500, **kwargs) -> "HybridCNNGRU":
        """Create the full teacher model (~5.6M params).

        Args:
            num_classes: Number of sign classes.

        Returns:
            Teacher model instance.
        """
        return cls(
            num_classes=num_classes,
            feature_dim=1280,
            gru_hidden=512,
            gru_layers=2,
            **kwargs,
        )

    @classmethod
    def create_student_large(
        cls, num_classes: int = 500, **kwargs
    ) -> "HybridCNNGRU":
        """Create a large student model (~3.2M params).

        Args:
            num_classes: Number of sign classes.

        Returns:
            Large student model instance.
        """
        return cls(
            num_classes=num_classes,
            feature_dim=640,
            gru_hidden=256,
            gru_layers=2,
            **kwargs,
        )

    @classmethod
    def create_student_small(
        cls, num_classes: int = 500, **kwargs
    ) -> "HybridCNNGRU":
        """Create a small student model (~2.1M params).

        Args:
            num_classes: Number of sign classes.

        Returns:
            Small student model instance.
        """
        return cls(
            num_classes=num_classes,
            feature_dim=320,
            gru_hidden=128,
            gru_layers=2,
            **kwargs,
        )
