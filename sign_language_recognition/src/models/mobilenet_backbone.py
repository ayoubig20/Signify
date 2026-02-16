"""MobileNetV2 backbone for spatial feature extraction.

Implements the MobileNetV2 architecture with ImageNet pretrained weights
as the spatial feature extractor for sign language video frames.
The backbone processes 224x224x3 frames into 1280-dimensional feature vectors.
"""

import torch
import torch.nn as nn
import torchvision.models as models


class MobileNetV2Backbone(nn.Module):
    """MobileNetV2 feature extractor for per-frame spatial encoding.

    Architecture: 17 inverted residual bottleneck layers with depthwise
    separable convolutions, ReLU6 activations, and batch normalization.
    Outputs 1280-dimensional feature vectors via global average pooling.

    Args:
        pretrained: Whether to load ImageNet pretrained weights.
        freeze_layers: Number of initial layers to freeze for transfer learning.
            Use -1 to freeze all layers, 0 to freeze none.
        feature_dim: Output feature dimension (default 1280 from MobileNetV2).
    """

    def __init__(
        self,
        pretrained: bool = True,
        freeze_layers: int = 0,
        feature_dim: int = 1280,
    ):
        super().__init__()
        self.feature_dim = feature_dim

        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        mobilenet = models.mobilenet_v2(weights=weights)

        # Extract feature layers (everything except the final classifier)
        self.features = mobilenet.features
        self.pool = nn.AdaptiveAvgPool2d(1)

        # Optional projection if feature_dim differs from default 1280
        if feature_dim != 1280:
            self.projection = nn.Sequential(
                nn.Linear(1280, feature_dim),
                nn.ReLU6(inplace=True),
                nn.Dropout(p=0.2),
            )
        else:
            self.projection = None

        if freeze_layers != 0:
            self._freeze_layers(freeze_layers)

    def _freeze_layers(self, num_layers: int):
        """Freeze the first num_layers inverted residual blocks.

        Args:
            num_layers: Number of layers to freeze. -1 freezes all.
        """
        layers = list(self.features.children())
        if num_layers == -1:
            num_layers = len(layers)
        for layer in layers[:num_layers]:
            for param in layer.parameters():
                param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract spatial features from a single frame.

        Args:
            x: Input tensor of shape (B, C, H, W) where H=W=224.

        Returns:
            Feature tensor of shape (B, feature_dim).
        """
        x = self.features(x)
        x = self.pool(x)
        x = x.flatten(1)

        if self.projection is not None:
            x = self.projection(x)

        return x

    def extract_sequence_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features from a sequence of frames.

        Reshapes (B, T, C, H, W) to process each frame independently,
        then reshapes back to (B, T, feature_dim).

        Args:
            x: Input tensor of shape (B, T, C, H, W).

        Returns:
            Feature tensor of shape (B, T, feature_dim).
        """
        batch_size, seq_len, c, h, w = x.shape
        # Merge batch and time dimensions for efficient processing
        x = x.view(batch_size * seq_len, c, h, w)
        features = self.forward(x)
        # Reshape back to (B, T, feature_dim)
        features = features.view(batch_size, seq_len, self.feature_dim)
        return features

    def get_trainable_params(self):
        """Return the number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_total_params(self):
        """Return the total number of parameters."""
        return sum(p.numel() for p in self.parameters())
