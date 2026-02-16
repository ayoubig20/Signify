"""Bidirectional GRU for temporal modeling of sign language sequences.

Implements a 2-layer Bidirectional GRU that captures both forward (gesture
evolution) and backward (future context) temporal dependencies from the
spatial feature sequences produced by MobileNetV2.
"""

import torch
import torch.nn as nn


class BidirectionalGRU(nn.Module):
    """2-layer Bidirectional GRU for temporal sequence modeling.

    Processes sequences of spatial features to capture temporal dynamics
    of sign language gestures. The bidirectional architecture enables
    both causal and anti-causal context modeling.

    Args:
        input_dim: Dimension of input features per timestep (default 1280).
        hidden_dim: Number of hidden units per direction (default 512).
        num_layers: Number of stacked GRU layers (default 2).
        dropout: Dropout probability between layers (default 0.3).
        batch_first: If True, input/output tensors have batch as first dim.
    """

    def __init__(
        self,
        input_dim: int = 1280,
        hidden_dim: int = 512,
        num_layers: int = 2,
        dropout: float = 0.3,
        batch_first: bool = True,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_dim = hidden_dim * 2  # Bidirectional doubles output

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=batch_first,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.layer_norm = nn.LayerNorm(self.output_dim)
        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self, x: torch.Tensor, lengths: torch.Tensor = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Process temporal feature sequence through bidirectional GRU.

        Args:
            x: Input features of shape (B, T, input_dim).
            lengths: Optional sequence lengths for packed padding (B,).

        Returns:
            Tuple of:
                - output: All hidden states, shape (B, T, hidden_dim * 2).
                - hidden: Final hidden state, shape (num_layers * 2, B, hidden_dim).
        """
        if lengths is not None:
            # Pack padded sequences for efficient computation
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            output, hidden = self.gru(packed)
            output, _ = nn.utils.rnn.pad_packed_sequence(
                output, batch_first=True
            )
        else:
            output, hidden = self.gru(x)

        output = self.layer_norm(output)
        output = self.dropout(output)

        return output, hidden

    def get_final_representation(
        self, hidden: torch.Tensor
    ) -> torch.Tensor:
        """Combine forward and backward final hidden states.

        Takes the final hidden states from both directions of the last
        GRU layer and concatenates them.

        Args:
            hidden: Hidden state tensor of shape (num_layers * 2, B, hidden_dim).

        Returns:
            Combined representation of shape (B, hidden_dim * 2).
        """
        # hidden shape: (num_layers * num_directions, B, hidden_dim)
        # Last layer forward: hidden[-2], Last layer backward: hidden[-1]
        forward_final = hidden[-2]
        backward_final = hidden[-1]
        return torch.cat([forward_final, backward_final], dim=-1)
