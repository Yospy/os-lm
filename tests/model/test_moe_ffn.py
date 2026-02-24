from __future__ import annotations

import torch
from torch import nn

from oslm.model.layers.moe_ffn import Top1MoEFFN


class HalfExpert(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.half()


def test_moe_handles_mixed_expert_dtype() -> None:
    moe = Top1MoEFFN(d_model=8, experts=1)
    moe.experts[0] = HalfExpert()

    x = torch.randn(2, 4, 8, dtype=torch.float32)
    out, aux = moe(x)

    assert out.dtype == torch.float32
    assert out.shape == x.shape
    assert aux.numel() == 1
