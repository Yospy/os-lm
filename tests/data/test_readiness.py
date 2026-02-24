from __future__ import annotations

import json
from pathlib import Path

from oslm.data.readiness import check_dataset_readiness


def _write_jsonl(path: Path, n: int) -> None:
    lines = [json.dumps({"text": f"doc-{i}"}) for i in range(n)]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def test_readiness_passes_thresholds(tmp_path: Path) -> None:
    _write_jsonl(tmp_path / "train.jsonl", 16)
    _write_jsonl(tmp_path / "val.jsonl", 4)
    _write_jsonl(tmp_path / "test.jsonl", 4)
    (tmp_path / "licenses_report.json").write_text(
        json.dumps({"sources": [{"name": "a", "license": "MIT"}]}), encoding="utf-8"
    )

    out = check_dataset_readiness(str(tmp_path), min_docs=20, min_val=2, min_test=2)
    assert out["status"] == "ok"
    assert out["counts"]["docs"] == 24
    assert out["errors"] == []


def test_readiness_fails_on_counts_and_license(tmp_path: Path) -> None:
    _write_jsonl(tmp_path / "train.jsonl", 1)
    _write_jsonl(tmp_path / "val.jsonl", 0)
    _write_jsonl(tmp_path / "test.jsonl", 1)
    (tmp_path / "licenses_report.json").write_text(
        json.dumps({"sources": [{"name": "bad", "license": "GPL-3.0"}]}), encoding="utf-8"
    )

    out = check_dataset_readiness(str(tmp_path), min_docs=20, min_val=2, min_test=2)
    assert out["status"] == "error"
    assert any("docs_below_min" in err for err in out["errors"])
    assert any("val_below_min" in err for err in out["errors"])
    assert any("test_below_min" in err for err in out["errors"])
    assert any("license_not_allowed:bad:GPL-3.0" == err for err in out["errors"])
