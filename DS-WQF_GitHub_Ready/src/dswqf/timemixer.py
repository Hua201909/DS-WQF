# -*- coding: utf-8 -*-
"""TimeMixer -- Decomposable Multiscale Mixing (Wang et al., ICLR 2024).

Paper: "TimeMixer: Decomposable Multiscale Mixing for Time Series
Forecasting" (arXiv:2405.14616).

Ported from water_quality_baselines.models.timemixer (compact reproduction
of the PDM/FMM core idea, not a line-by-line mirror of the official repo).
RevIN is reused from the project-local ``dswqf.revin`` module.

Architecture overview
---------------------
    x (B, L, C)
      -> RevIN per-channel instance normalization
      -> per-step channel embedding Linear(C -> d_model)      (B, L, D)
      -> multi-scale average pooling (n_scales scales, halved by down_window)
      -> PDM (Past-Decomposable Mixing), per scale:
            MovingAvg decomposition into season / trend
            |- within-scale trend mixing: Linear(L_i -> L_i) over time
            `- cross-scale seasonal mixing: upsampled seasons mixed over the
               scale axis by a zero-initialized MLP (identity at init)
      -> FMM: per-scale Linear(L_i -> H) forecasts, learned softmax-weighted sum
      -> channel projection Linear(d_model -> C)
      -> RevIN denormalization -> (B, H, C)
"""

from __future__ import annotations

import math
from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .revin import RevIN

__all__ = ["MovingAvg", "TimeMixer"]


class MovingAvg(nn.Module):
    """Centered moving average with replication padding, input (B, L, C).

    Trend extractor for series decomposition:
        trend = MovingAvg(x),  seasonal = x - trend
    """

    def __init__(self, kernel_size: int = 25):
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer")
        self.kernel_size = kernel_size
        self.pad = (kernel_size - 1) // 2
        self.avg = nn.AvgPool1d(kernel_size, stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad:
            front = x[:, :1, :].expand(-1, self.pad, -1)
            end = x[:, -1:, :].expand(-1, self.pad, -1)
            x = torch.cat([front, x, end], dim=1)
        x = x.permute(0, 2, 1)
        x = self.avg(x)
        return x.permute(0, 2, 1)


def _scale_lengths(seq_len: int, n_scales: int, factor: int) -> List[int]:
    lengths = [seq_len]
    for _ in range(1, n_scales):
        lengths.append(int(math.ceil(lengths[-1] / factor)))
    return lengths


class _PDM(nn.Module):
    """Past-Decomposable Mixing block.

    At every scale: decompose into seasonal/trend, mix the trend within the
    scale by a linear map over time, and mix seasonal components across scales
    with a tiny MLP over the scale axis.  The cross-scale branch is zero
    initialized, so PDM starts as an identity mapping.
    """

    def __init__(self, lengths: Sequence[int], kernel_size: int, dropout: float):
        super().__init__()
        self.decomp = MovingAvg(kernel_size)
        self.trend_mixers = nn.ModuleList(
            [nn.Linear(length, length) for length in lengths]
        )
        self.cross_scale = nn.Linear(len(lengths), len(lengths))
        nn.init.zeros_(self.cross_scale.weight)
        nn.init.zeros_(self.cross_scale.bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, scales: List[torch.Tensor]) -> List[torch.Tensor]:
        seasons: List[torch.Tensor] = []
        trends: List[torch.Tensor] = []
        for i, h in enumerate(scales):
            trend = self.decomp(h)
            season = h - trend
            trend = self.trend_mixers[i](trend.transpose(1, 2)).transpose(1, 2)
            seasons.append(season)
            trends.append(trend)

        base_len = scales[0].shape[1]
        upsampled = [
            F.interpolate(
                s.transpose(1, 2), size=base_len, mode="linear", align_corners=False
            ).transpose(1, 2)
            for s in seasons
        ]
        stack = torch.stack(upsampled, dim=1)
        delta = self.cross_scale(stack.permute(0, 2, 3, 1))
        delta = delta.permute(0, 3, 1, 2)

        out: List[torch.Tensor] = []
        for i, h in enumerate(scales):
            d = delta[:, i]
            if d.shape[1] != h.shape[1]:
                d = F.interpolate(
                    d.transpose(1, 2),
                    size=h.shape[1],
                    mode="linear",
                    align_corners=False,
                ).transpose(1, 2)
            out.append(self.dropout(seasons[i] + d) + trends[i])
        return out


class TimeMixer(nn.Module):
    """Decomposable multi-scale MLP forecaster.

    Pipeline: RevIN -> per-step channel embedding -> multi-scale average
    pooling -> PDM (seasonal/trend decomposition + cross-scale seasonal
    mixing + within-scale trend mixing) -> one linear predictor per scale ->
    learned softmax-weighted sum (FMM) -> channel projection.

    No attention; trains quickly compared with Transformer backbones.
    """

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        channels: int,
        d_model: int = 128,
        n_scales: int = 3,
        down_window: int = 2,
        kernel_size: int = 25,
        dropout: float = 0.1,
        use_revin: bool = True,
    ):
        super().__init__()
        if n_scales < 1:
            raise ValueError("n_scales must be >= 1")
        if down_window < 1:
            raise ValueError("down_window must be >= 1")
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.channels = channels
        self.n_scales = n_scales
        self.down_window = down_window
        self.use_revin = use_revin
        if use_revin:
            self.revin = RevIN(channels)

        self.embed = nn.Linear(channels, d_model)
        self.dropout = nn.Dropout(dropout)
        lengths = _scale_lengths(seq_len, n_scales, down_window)
        self.lengths = lengths
        self.pdm = _PDM(lengths, kernel_size, dropout)
        self.predictors = nn.ModuleList(
            [nn.Linear(length, pred_len) for length in lengths]
        )
        # FMM: learned scale weights, initialized uniformly.
        self.scale_logits = nn.Parameter(torch.zeros(n_scales))
        self.output_proj = nn.Linear(d_model, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_revin:
            x = self.revin.normalize(x)
        h = self.dropout(self.embed(x))  # (B, L, D)

        scales: List[torch.Tensor] = []
        for i in range(self.n_scales):
            scales.append(h)
            if i < self.n_scales - 1:
                h = F.avg_pool1d(
                    h.transpose(1, 2),
                    kernel_size=self.down_window,
                    stride=self.down_window,
                    ceil_mode=True,
                ).transpose(1, 2)

        scales = self.pdm(scales)
        preds = [
            self.predictors[i](h.transpose(1, 2)).transpose(1, 2)
            for i, h in enumerate(scales)
        ]  # each (B, H, D)
        weights = torch.softmax(self.scale_logits, dim=0)
        stacked = torch.stack(preds, dim=1)  # (B, S, H, D)
        mixed = (stacked * weights.view(1, -1, 1, 1)).sum(dim=1)
        out = self.output_proj(mixed)  # (B, H, C)

        if self.use_revin:
            out = self.revin.denormalize(out)
        return out
