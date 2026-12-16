"""Deep-learning model: BiLSTM with attention pooling over landmark sequences."""
from __future__ import annotations

import torch
import torch.nn as nn


class SignLSTM(nn.Module):
    """Sequence classifier for sign gestures.

    Input:  (batch, T, F) per-frame landmark features.
    Each frame is augmented with its velocity (frame difference), projected,
    run through a bidirectional LSTM, pooled with learned attention over time
    and classified.
    """

    def __init__(self, input_dim: int, num_classes: int, hidden: int = 128,
                 layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.hparams = dict(input_dim=input_dim, num_classes=num_classes,
                            hidden=hidden, layers=layers, dropout=dropout)
        self.proj = nn.Sequential(
            nn.Linear(input_dim * 2, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(hidden, hidden, num_layers=layers, batch_first=True,
                            bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.attn = nn.Linear(hidden * 2, 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden * 2, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        vel = torch.zeros_like(x)
        vel[:, 1:] = x[:, 1:] - x[:, :-1]
        h = self.proj(torch.cat([x, vel], dim=-1))
        out, _ = self.lstm(h)                                   # (B, T, 2H)
        weights = torch.softmax(self.attn(out).squeeze(-1), 1)  # (B, T)
        pooled = (out * weights.unsqueeze(-1)).sum(dim=1)       # (B, 2H)
        return self.head(pooled)


def save_checkpoint(path, model: SignLSTM, labels: list[str], seq_len: int, metrics: dict | None = None):
    torch.save({
        "state_dict": model.state_dict(),
        "hparams": model.hparams,
        "labels": labels,
        "seq_len": seq_len,
        "metrics": metrics or {},
    }, path)


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = SignLSTM(**ckpt["hparams"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["labels"], ckpt["seq_len"]
