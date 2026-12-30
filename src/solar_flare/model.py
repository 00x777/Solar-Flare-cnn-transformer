"""CNN–Transformer flare classifier."""

from __future__ import annotations

import torch
import torch.nn as nn


class CNNTransformerClassifier(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        seq_len: int = 8,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        num_classes: int = 1,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((8, 8)),
        )
        self.feature_dim = 32 * 8 * 8
        self.project_embed = nn.Linear(self.feature_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = x.shape
        x_flat = x.view(b * t, c, h, w)
        features = self.cnn(x_flat)
        features = features.view(b * t, -1)
        embeddings = self.project_embed(features).view(b, t, -1)
        temporal_out = self.transformer(embeddings)
        pooled = temporal_out.mean(dim=1)
        return self.head(pooled).squeeze(-1)