from __future__ import annotations

import torch


def causal_lm_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    return torch.nn.functional.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
    )


def total_loss(lm_loss: torch.Tensor, aux_loss: torch.Tensor, aux_weight: float = 0.01) -> torch.Tensor:
    return lm_loss + aux_weight * aux_loss
