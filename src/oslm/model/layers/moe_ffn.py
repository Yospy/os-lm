from __future__ import annotations

import torch
from torch import nn


class ExpertFFN(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(torch.nn.functional.silu(self.w1(x)))


class Top1MoEFFN(nn.Module):
    def __init__(self, d_model: int, hidden_mult: float = 3.0, experts: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        hidden_dim = int(d_model * hidden_mult)
        self.router = nn.Linear(d_model, experts, bias=False)
        self.experts = nn.ModuleList([ExpertFFN(d_model, hidden_dim) for _ in range(experts)])
        self.dropout = nn.Dropout(dropout)
        self.num_experts = experts

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, dim = x.shape
        flat = x.reshape(-1, dim)

        router_logits = self.router(flat)
        probs = torch.softmax(router_logits, dim=-1)
        top_expert = torch.argmax(probs, dim=-1)

        out = torch.zeros_like(flat)
        for idx, expert in enumerate(self.experts):
            mask = top_expert == idx
            if mask.any():
                out[mask] = expert(flat[mask]).to(dtype=out.dtype)

        out = self.dropout(out).reshape(bsz, seq_len, dim)

        # Auxiliary load-balancing loss for stable expert usage.
        mean_probs = probs.mean(dim=0)
        token_fraction = torch.stack([(top_expert == i).float().mean() for i in range(self.num_experts)])
        aux_loss = (mean_probs * token_fraction).sum() * float(self.num_experts)
        return out, aux_loss
