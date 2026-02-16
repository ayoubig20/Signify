"""Classification heads for isolated and continuous sign language recognition.

Implements dual classification pathways:
- Isolated: Global temporal average pooling -> FC layers -> Softmax (500 classes)
- Continuous: CTC decoding for variable-length output sequences
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class IsolatedClassificationHead(nn.Module):
    """Classification head for isolated sign recognition.

    Applies global temporal average pooling followed by fully connected
    layers with dropout to produce class predictions for 500 sign classes.

    Args:
        input_dim: Dimension of temporal features (default 1024 = 512*2 bidirectional).
        num_classes: Number of sign classes (default 500 for CSL dataset).
        hidden_dim: Hidden dimension for FC layers (default 256).
        dropout: Dropout probability (default 0.5).
    """

    def __init__(
        self,
        input_dim: int = 1024,
        num_classes: int = 500,
        hidden_dim: int = 256,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.num_classes = num_classes

        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, temporal_output: torch.Tensor) -> torch.Tensor:
        """Classify isolated sign from temporal features.

        Args:
            temporal_output: GRU output of shape (B, T, input_dim).

        Returns:
            Class logits of shape (B, num_classes).
        """
        # Global temporal average pooling
        pooled = temporal_output.mean(dim=1)  # (B, input_dim)
        logits = self.classifier(pooled)
        return logits

    def predict(self, temporal_output: torch.Tensor) -> torch.Tensor:
        """Get class predictions with softmax probabilities.

        Args:
            temporal_output: GRU output of shape (B, T, input_dim).

        Returns:
            Probability distribution of shape (B, num_classes).
        """
        logits = self.forward(temporal_output)
        return F.softmax(logits, dim=-1)


class ContinuousClassificationHead(nn.Module):
    """Classification head for continuous sign recognition using CTC.

    Produces per-frame class distributions for CTC decoding, enabling
    variable-length output sequence prediction from continuous signing.

    Args:
        input_dim: Dimension of temporal features (default 1024).
        num_classes: Number of sign classes + blank token (default 501).
        hidden_dim: Hidden dimension for projection (default 256).
        dropout: Dropout probability (default 0.3).
    """

    def __init__(
        self,
        input_dim: int = 1024,
        num_classes: int = 501,  # 500 signs + CTC blank
        hidden_dim: int = 256,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.blank_idx = num_classes - 1

        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, temporal_output: torch.Tensor) -> torch.Tensor:
        """Produce per-frame class distributions for CTC decoding.

        Args:
            temporal_output: GRU output of shape (B, T, input_dim).

        Returns:
            Log-probabilities of shape (T, B, num_classes) for CTC loss.
        """
        # Project each timestep to class space
        logits = self.projection(temporal_output)  # (B, T, num_classes)
        # CTC loss expects (T, B, C) with log-softmax
        log_probs = F.log_softmax(logits, dim=-1)
        log_probs = log_probs.permute(1, 0, 2)  # (T, B, num_classes)
        return log_probs

    def decode_greedy(self, log_probs: torch.Tensor) -> list[list[int]]:
        """Greedy CTC decoding: take argmax at each timestep, collapse repeats.

        Args:
            log_probs: Log-probabilities of shape (T, B, num_classes).

        Returns:
            List of decoded sequences (one per batch element).
        """
        # log_probs: (T, B, C)
        predictions = log_probs.argmax(dim=-1)  # (T, B)
        predictions = predictions.permute(1, 0)  # (B, T)

        decoded_sequences = []
        for seq in predictions:
            decoded = []
            prev = self.blank_idx
            for token in seq.tolist():
                if token != prev and token != self.blank_idx:
                    decoded.append(token)
                prev = token
            decoded_sequences.append(decoded)

        return decoded_sequences

    def decode_beam_search(
        self,
        log_probs: torch.Tensor,
        beam_width: int = 10,
    ) -> list[list[int]]:
        """Beam search CTC decoding for improved accuracy.

        Args:
            log_probs: Log-probabilities of shape (T, B, num_classes).
            beam_width: Number of beams to maintain (default 10).

        Returns:
            List of decoded sequences (one per batch element).
        """
        batch_size = log_probs.size(1)
        decoded_sequences = []

        for b in range(batch_size):
            frame_probs = log_probs[:, b, :]  # (T, C)
            # Initialize beams: (prefix_tuple, log_prob)
            beams = [((), 0.0)]

            for t in range(frame_probs.size(0)):
                new_beams = {}
                for prefix, score in beams:
                    for c in range(self.num_classes):
                        new_score = score + frame_probs[t, c].item()

                        if c == self.blank_idx:
                            new_prefix = prefix
                        elif len(prefix) > 0 and c == prefix[-1]:
                            new_prefix = prefix
                        else:
                            new_prefix = prefix + (c,)

                        if (
                            new_prefix not in new_beams
                            or new_beams[new_prefix] < new_score
                        ):
                            new_beams[new_prefix] = new_score

                # Keep top beam_width beams
                beams = sorted(
                    new_beams.items(), key=lambda x: x[1], reverse=True
                )[:beam_width]

            best_prefix = beams[0][0] if beams else ()
            decoded_sequences.append(list(best_prefix))

        return decoded_sequences
