from __future__ import annotations

import torch
from torch import nn

from .revin import RevIN
from .timemixer import TimeMixer


class LSTMForecaster(nn.Module):
    """Shared sequence-to-one LSTM backbone used by all experiments."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 1,
        lstm_dropout: float = 0.20,
        fc_dropout: float = 0.20,
        output_size: int = 1,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout if num_layers > 1 else 0.0,
        )
        self.fc_dropout = nn.Dropout(fc_dropout)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence_output, _ = self.lstm(x)
        last_step = sequence_output[:, -1, :]
        return self.fc(self.fc_dropout(last_step))


class BiLSTMForecaster(nn.Module):
    """One-layer bidirectional LSTM for sequence-to-one regression.

    Input shape:  [batch, sequence_length, input_features]
    Output shape: [batch, output_size]

    ``hidden_size`` is the hidden dimension of EACH direction. The final
    forward and backward hidden states are concatenated, so the regression
    head receives a feature vector of size ``2 * hidden_size``.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 1,
        lstm_dropout: float = 0.20,
        fc_dropout: float = 0.20,
        output_size: int = 1,
    ) -> None:
        super().__init__()
        if input_size < 1:
            raise ValueError("input_size must be positive.")
        if hidden_size < 1:
            raise ValueError("hidden_size must be positive.")
        if num_layers < 1:
            raise ValueError("num_layers must be positive.")

        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.lstm = nn.LSTM(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=float(lstm_dropout) if self.num_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.fc_dropout = nn.Dropout(float(fc_dropout))
        self.fc = nn.Linear(self.hidden_size * 2, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(
                "BiLSTMForecaster expects input with shape "
                "[batch, sequence_length, input_features]."
            )
        if x.shape[-1] != self.input_size:
            raise ValueError(
                f"Expected {self.input_size} input features, got {x.shape[-1]}."
            )

        _, (hidden_state, _) = self.lstm(x)
        # For the last recurrent layer: [-2] is the final forward state and
        # [-1] is the final backward state. Concatenate both directions.
        forward_state = hidden_state[-2]
        backward_state = hidden_state[-1]
        representation = torch.cat((forward_state, backward_state), dim=1)
        return self.fc(self.fc_dropout(representation))


class CNNForecaster(nn.Module):
    """Shared 1D-CNN sequence-to-one backbone used by all experiments.

    Input shape:  [batch, sequence_length, input_features]
    Output shape: [batch, output_size]

    Architecture:
      Conv1d(input_features -> channels, kernel=3) + ReLU
      Conv1d(channels -> channels, kernel=3) + ReLU
      Adaptive average pooling to 16 ordered temporal bins
      Dropout + fully connected regression head
    """

    def __init__(
        self,
        input_size: int,
        channels: int = 64,
        fc_dropout: float = 0.20,
        output_size: int = 1,
        pooled_length: int = 16,
    ) -> None:
        super().__init__()
        if input_size < 1:
            raise ValueError("input_size must be positive.")
        if channels < 1:
            raise ValueError("channels must be positive.")
        if pooled_length < 1:
            raise ValueError("pooled_length must be positive.")

        self.input_size = int(input_size)
        self.channels = int(channels)
        self.pooled_length = int(pooled_length)

        self.conv1 = nn.Conv1d(
            in_channels=self.input_size,
            out_channels=self.channels,
            kernel_size=3,
            stride=1,
            padding=1,
        )
        self.conv2 = nn.Conv1d(
            in_channels=self.channels,
            out_channels=self.channels,
            kernel_size=3,
            stride=1,
            padding=1,
        )
        self.activation = nn.ReLU()
        self.temporal_pool = nn.AdaptiveAvgPool1d(self.pooled_length)
        self.fc_dropout = nn.Dropout(float(fc_dropout))
        self.fc = nn.Linear(self.channels * self.pooled_length, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(
                "CNNForecaster expects input with shape "
                "[batch, sequence_length, input_features]."
            )
        if x.shape[-1] != self.input_size:
            raise ValueError(
                f"Expected {self.input_size} input features, got {x.shape[-1]}."
            )

        # Conv1d expects [batch, channels, sequence_length].
        x = x.transpose(1, 2)
        x = self.activation(self.conv1(x))
        x = self.activation(self.conv2(x))
        x = self.temporal_pool(x)
        x = torch.flatten(x, start_dim=1)
        x = self.fc_dropout(x)
        return self.fc(x)


class TimeMixerForecaster(nn.Module):
    """TimeMixer backbone (Wang et al., ICLR 2024) for the DS-WQF framework.

    Paper: "TimeMixer: Decomposable Multiscale Mixing for Time Series
    Forecasting" (arXiv:2405.14616).

    Architecture: after per-timestep channel embedding, the lookback window is
    downsampled into multi-scale series; each scale is decomposed into
    trend/seasonal components by MovingAvg and mixed across scales (PDM);
    each scale predicts independently and the predictions are combined by a
    learnable softmax weighting (FMM). RevIN provides reversible instance
    normalization to mitigate distribution shift. All-MLP, no attention.

    The DS-WQF training framework expects a sequence-to-one scalar output
    with shape (batch, 1), so this wrapper returns the target channel's
    one-step prediction after RevIN denormalization.
    """

    def __init__(
        self,
        input_size: int,
        seq_len: int = 64,
        pred_len: int = 1,
        target_index: int = 0,
        d_model: int = 128,
        n_scales: int = 3,
        down_window: int = 2,
        kernel_size: int = 25,
        dropout: float = 0.2,
        use_revin: bool = True,
    ) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.channels = int(input_size)
        self.target_index = int(target_index)
        self.core = TimeMixer(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            channels=self.channels,
            d_model=int(d_model),
            n_scales=int(n_scales),
            down_window=int(down_window),
            kernel_size=int(kernel_size),
            dropout=float(dropout),
            use_revin=bool(use_revin),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TimeMixer core: (B, L, C) -> (B, H, C), RevIN handled internally.
        out = self.core(x)
        # Sequence-to-one: return the target channel's next-step value, (B, 1).
        return out[:, 0, self.target_index : self.target_index + 1]


class ITransformerForecaster(nn.Module):
    """iTransformer backbone (Liu et al., ICLR 2024) for the DS-WQF framework.

    Paper: "iTransformer: Inverted Transformers Are Effective for Time Series
    Forecasting" (arXiv:2310.06625).

    Architecture: the full lookback window of each variable is embedded by a
    Linear(L -> d_model) into one token (number of tokens = number of
    variables C); multi-head self-attention over the variable dimension
    models cross-variable interactions, a per-token FFN models the
    within-variable temporal structure, and Linear(d_model -> pred_len)
    projects directly onto the forecast horizon. RevIN provides reversible
    instance normalization to mitigate distribution shift.

    The DS-WQF training framework expects a sequence-to-one scalar output
    with shape (batch, 1), so this wrapper returns the target channel's
    one-step prediction after RevIN denormalization.
    """

    def __init__(
        self,
        input_size: int,
        seq_len: int = 64,
        pred_len: int = 1,
        target_index: int = 0,
        d_model: int = 64,
        n_heads: int = 8,
        n_layers: int = 2,
        d_ff: int = 256,
        dropout: float = 0.1,
        use_revin: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.channels = int(input_size)
        self.target_index = int(target_index)
        self.use_revin = bool(use_revin)
        if self.use_revin:
            self.revin = RevIN(self.channels)

        self.embed = nn.Linear(self.seq_len, d_model)
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.proj = nn.Linear(d_model, self.pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_revin:
            x = self.revin.normalize(x)
        tokens = self.embed(x.permute(0, 2, 1))  # (B, L, C) -> (B, C, D)
        tokens = self.dropout(tokens)
        tokens = self.encoder(tokens)
        out = self.proj(tokens).permute(0, 2, 1)  # (B, C, H) -> (B, H, C)
        if self.use_revin:
            out = self.revin.denormalize(out)
        # Sequence-to-one: return the target channel's next-step value, (B, 1).
        return out[:, 0, self.target_index : self.target_index + 1]
