"""LinkProfileNet: a residual correction to the calibrated log-distance baseline.

The network predicts how wrong the physical baseline is for a link, not RSRP from scratch, so
the learned part only has to represent the environment. It fuses scaled geometry, embeddings for
the discrete radio context, and the sampled terrain profile. The profile branch keeps four
positional segments plus a global maximum, because where an obstruction sits along the path
matters as much as whether one exists.
"""

from __future__ import annotations

from typing import cast

import torch
from torch import Tensor, nn

PROFILE_SEGMENTS = 4


class ResidualBlock1d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
        )
        self.activation = nn.GELU()

    def forward(self, inputs: Tensor) -> Tensor:
        return cast(Tensor, self.activation(inputs + self.block(inputs)))


class LinkProfileNet(nn.Module):
    def __init__(
        self,
        numerical_features: int,
        category_sizes: list[int],
        profile_channels: int = 4,
        hidden_dim: int = 192,
        dropout: float = 0.15,
        profile_width: int = 64,
    ) -> None:
        super().__init__()
        self.numerical = nn.Sequential(
            nn.Linear(numerical_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        embedding_dims = [min(16, max(3, (size + 1) // 2)) for size in category_sizes]
        self.embeddings = nn.ModuleList(
            [
                nn.Embedding(size, dimension)
                for size, dimension in zip(category_sizes, embedding_dims, strict=True)
            ]
        )
        self.profile = nn.Sequential(
            nn.Conv1d(profile_channels, profile_width, 5, padding=2),
            nn.GroupNorm(8, profile_width),
            nn.GELU(),
            ResidualBlock1d(profile_width),
            ResidualBlock1d(profile_width),
        )
        self.segments = nn.AdaptiveAvgPool1d(PROFILE_SEGMENTS)
        self.peak = nn.AdaptiveMaxPool1d(1)
        profile_features = profile_width * (PROFILE_SEGMENTS + 1)

        fusion = hidden_dim + sum(embedding_dims) + profile_features
        self.head = nn.Sequential(
            nn.Linear(fusion, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 2),
        )

    def forward(
        self, numerical: Tensor, categorical: Tensor, profile: Tensor
    ) -> tuple[Tensor, Tensor]:
        numerical_vector = self.numerical(numerical)
        categorical_vector = torch.cat(
            [embedding(categorical[:, index]) for index, embedding in enumerate(self.embeddings)],
            dim=1,
        )
        encoded = self.profile(profile)
        profile_vector = torch.cat(
            [self.segments(encoded).flatten(1), self.peak(encoded).flatten(1)], dim=1
        )
        output = self.head(torch.cat([numerical_vector, categorical_vector, profile_vector], dim=1))
        residual = output[:, 0]
        # Bounded so the variance head cannot collapse the likelihood early in training.
        log_variance = torch.clamp(output[:, 1], min=-6.0, max=6.0)
        return residual, log_variance


def heteroscedastic_loss(
    residual_mean: Tensor,
    log_variance: Tensor,
    baseline: Tensor,
    target: Tensor,
    l1_weight: float = 0.02,
) -> Tensor:
    prediction = baseline + residual_mean
    squared = (target - prediction).square()
    nll = 0.5 * (log_variance + squared * torch.exp(-log_variance))
    return nll.mean() + l1_weight * torch.abs(target - prediction).mean()


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
