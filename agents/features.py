"""Observation encoder shared by every learned controller.

The environment supplies the fixed offset and divisor of every observation entry.
"""

from __future__ import annotations

import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


class ScaledFeatures(BaseFeaturesExtractor):
    """Fixed normalization, layer normalization and one ReLU layer."""

    def __init__(self, observation_space, offsets, scales, features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        self.register_buffer('offsets', torch.tensor(offsets, dtype=torch.float32))
        self.register_buffer('scales', torch.tensor(scales, dtype=torch.float32))
        self.network = nn.Sequential(nn.LayerNorm(len(scales)),
                                     nn.Linear(len(scales), features_dim), nn.ReLU())

    def forward(self, observations):
        return self.network((observations - self.offsets) / self.scales)
