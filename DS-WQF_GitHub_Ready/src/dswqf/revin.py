# -*- coding: utf-8 -*-
"""Reversible instance normalization (RevIN) used by the RevIN-based backbones
(TimeMixer and iTransformer).

Ported from water_quality_baselines.models.moving_avg_revin (only the RevIN
component is needed here). Input convention: x of shape (batch, seq_len,
channels).
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["RevIN"]


class RevIN(nn.Module):
    """Reversible instance normalization, one statistic per channel.

    Normalizes each window (B, L, C) per channel along the time dimension
    using per-channel mean/variance; predictions are denormalized back with
    the same statistics (denormalize). With affine=True it carries learnable
    per-channel scale and bias.

    Purpose: mitigates train/test distribution shift; a key component for
    stable TimeMixer / iTransformer training.
    """

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("_mean", torch.zeros(1, 1, num_features), persistent=False)
        self.register_buffer("_stdev", torch.ones(1, 1, num_features), persistent=False)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        self._mean = x.mean(dim=1, keepdim=True).detach()
        self._stdev = torch.sqrt(
            x.var(dim=1, keepdim=True, unbiased=False) + self.eps
        ).detach()
        x = (x - self._mean) / self._stdev
        if self.affine:
            x = x * self.weight + self.bias
        return x

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        if self.affine:
            x = (x - self.bias) / self.weight
        return x * self._stdev + self._mean
