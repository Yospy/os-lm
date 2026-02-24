from __future__ import annotations

from pathlib import Path

from oslm.train.mock_suite import run_mock_suite


def test_mock_suite_quick(tmp_path: Path) -> None:
    out = run_mock_suite(str(tmp_path / "suite"), device="cpu", quick=True)
    assert out["status"] == "ok"
    assert "smoke" in out["checks"]
    assert "resume" in out["checks"]
    assert out["results"]["resume"]["resumed"]["metrics_points"] >= 1
    assert (tmp_path / "suite" / "summary.json").exists()
