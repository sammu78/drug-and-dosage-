"""Phase 5: Compact PyTorch LSTM model for longitudinal EHR sequence modeling."""
import torch
import torch.nn as nn


class ClinicalOutcomeLSTM(nn.Module):
    """2-layer regularized LSTM with temporal mean-pooling for small-cohort longitudinal clinical sequences."""

    def __init__(self, input_dim: int, hidden_dim: int = 32, num_layers: int = 1, dropout: float = 0.25):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 16),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(x)
        seq_out, _ = self.lstm(x)
        pooled = seq_out.mean(dim=1)
        logits = self.head(self.dropout(pooled)).squeeze(-1)
        return logits
