# model/ann.py
"""
Feed-forward Artificial Neural Network for binary fraud classification.

Architecture:
    Input(12) → Dense(128) → BN → ReLU → Dropout(0.3)
              → Dense(64)  → BN → ReLU → Dropout(0.3)
              → Dense(32)  → BN → ReLU
              → Dense(1)   → Sigmoid

Design decisions:
  • Batch Normalisation stabilises training on mixed-scale financial data.
  • Dropout regularises against overfitting on majority-class patterns.
  • Single sigmoid output → BCEWithLogitsLoss handles class weighting.
"""
import torch
import torch.nn as nn


class FraudANN(nn.Module):
    def __init__(self, input_dim: int = 12, dropout: float = 0.3):
        super().__init__()

        def block(in_f: int, out_f: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(in_f, out_f),
                nn.BatchNorm1d(out_f),
                nn.ReLU(),
                nn.Dropout(dropout),
            )

        self.net = nn.Sequential(
            block(input_dim, 128),
            block(128, 64),
            block(64, 32),
            nn.Linear(32, 1),   # raw logit; sigmoid applied at inference
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)   # shape: (batch,)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return fraud probability in [0, 1]."""
        with torch.no_grad():
            return torch.sigmoid(self.forward(x))