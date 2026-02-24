from __future__ import annotations

import torch
from torch import nn


class StateSpaceMixer(nn.Module):
    """Lightweight gated temporal mixer used as an efficient state branch."""

    def __init__(self, d_model: int, kernel_size: int = 5, dropout: float = 0.0) -> None:
        super().__init__()
        self.in_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.dw_conv = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=kernel_size,
            groups=d_model,
            bias=False,
        )
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.kernel_size = kernel_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq, dim]
        gate, value = self.in_proj(x).chunk(2, dim=-1)
        value_t = value.transpose(1, 2).contiguous()

        # Causal depthwise convolution for temporal mixing.
        padded = torch.nn.functional.pad(value_t, (self.kernel_size - 1, 0)).contiguous()
        mixed = self.dw_conv(padded).transpose(1, 2).contiguous()

        out = torch.sigmoid(gate) * mixed
        out = self.dropout(self.out_proj(out))
        return out
