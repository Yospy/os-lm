from __future__ import annotations

from oslm.train.preflight import run_preflight


def test_preflight_fields() -> None:
    out = run_preflight()
    assert "python" in out
    assert "torch" in out
    assert "device" in out
    assert "warnings" in out
