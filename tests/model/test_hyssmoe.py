from __future__ import annotations

import torch

from oslm.model.hyssmoe_lm import HySSMoEConfig, HySSMoELM


def test_model_forward_shapes() -> None:
    cfg = HySSMoEConfig(
        vocab_size=128,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        max_seq_len=64,
        memory_tokens=4,
        local_window=16,
        global_tokens=4,
    )
    model = HySSMoELM(cfg)
    input_ids = torch.randint(0, cfg.vocab_size, (2, 32))
    out = model(input_ids, labels=input_ids)

    assert out["logits"].shape == (2, 32, cfg.vocab_size)
    assert out["memory"].shape == (2, cfg.memory_tokens, cfg.d_model)
    assert torch.isfinite(out["loss"]).all()


def test_model_backward() -> None:
    cfg = HySSMoEConfig(
        vocab_size=64,
        d_model=32,
        n_layers=1,
        n_heads=4,
        n_kv_heads=2,
        max_seq_len=32,
        memory_tokens=2,
        local_window=8,
        global_tokens=2,
    )
    model = HySSMoELM(cfg)
    input_ids = torch.randint(0, cfg.vocab_size, (1, 16))
    loss = model(input_ids, labels=input_ids)["loss"]
    loss.backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
