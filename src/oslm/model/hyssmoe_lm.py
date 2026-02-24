from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from oslm.model.layers.moe_ffn import Top1MoEFFN
from oslm.model.layers.sparse_attention import SparseAttention
from oslm.model.layers.state_space import StateSpaceMixer


@dataclass
class HySSMoEConfig:
    vocab_size: int = 16000
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int = 2
    max_seq_len: int = 512
    dropout: float = 0.1
    moe_experts: int = 4
    moe_hidden_mult: float = 3.0
    local_window: int = 128
    global_tokens: int = 16
    memory_tokens: int = 8
    use_bias: bool = False


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return norm * self.weight


class HySSMoEBlock(nn.Module):
    def __init__(self, cfg: HySSMoEConfig) -> None:
        super().__init__()
        self.norm_in = RMSNorm(cfg.d_model)
        self.state = StateSpaceMixer(cfg.d_model, kernel_size=5, dropout=cfg.dropout)
        self.attn = SparseAttention(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            n_kv_heads=cfg.n_kv_heads,
            local_window=cfg.local_window,
            global_tokens=cfg.global_tokens,
            dropout=cfg.dropout,
        )
        self.fusion_gate = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.norm_ffn = RMSNorm(cfg.d_model)
        self.moe = Top1MoEFFN(
            d_model=cfg.d_model,
            hidden_mult=cfg.moe_hidden_mult,
            experts=cfg.moe_experts,
            dropout=cfg.dropout,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.norm_in(x)
        state_out = self.state(h)
        attn_out = self.attn(h)
        gate = torch.sigmoid(self.fusion_gate(h))
        x = x + gate * attn_out + (1.0 - gate) * state_out

        ffn_out, aux = self.moe(self.norm_ffn(x))
        x = x + ffn_out
        return x, aux


class HySSMoELM(nn.Module):
    def __init__(self, cfg: HySSMoEConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len + cfg.memory_tokens, cfg.d_model)
        self.memory_params = nn.Parameter(torch.zeros(cfg.memory_tokens, cfg.d_model))
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([HySSMoEBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_out = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        self.lm_head.weight = self.tok_emb.weight

    def _build_inputs(self, input_ids: torch.Tensor, memory: torch.Tensor | None) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        tok = self.tok_emb(input_ids)
        if memory is None:
            memory = self.memory_params.unsqueeze(0).expand(bsz, -1, -1)
        x = torch.cat([memory, tok], dim=1)
        positions = torch.arange(x.size(1), device=input_ids.device).unsqueeze(0)
        x = x + self.pos_emb(positions)
        return self.drop(x)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        memory: torch.Tensor | None = None,
    ) -> dict:
        x = self._build_inputs(input_ids, memory)
        aux_total = torch.zeros([], device=input_ids.device)
        for block in self.blocks:
            x, aux = block(x)
            aux_total = aux_total + aux

        new_memory = x[:, : self.cfg.memory_tokens, :]
        token_hidden = x[:, self.cfg.memory_tokens :, :]
        logits = self.lm_head(self.norm_out(token_hidden))

        out = {
            "logits": logits,
            "memory": new_memory.detach(),
            "aux_loss": aux_total / len(self.blocks),
        }
        if labels is not None:
            shift_logits = logits[:, :-1, :]
            shift_labels = labels[:, 1:]
            loss = torch.nn.functional.cross_entropy(
                shift_logits.reshape(-1, shift_logits.size(-1)),
                shift_labels.reshape(-1),
            )
            out["loss"] = loss + 0.01 * out["aux_loss"]
        return out
