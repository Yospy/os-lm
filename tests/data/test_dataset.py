from __future__ import annotations

import json
from pathlib import Path

from oslm.data.build_dataset import build_dataset


def test_build_dataset_outputs_files(tmp_path: Path) -> None:
    sample = tmp_path / "sample.txt"
    sample.write_text("kernel process thread\n", encoding="utf-8")

    manifest = tmp_path / "sources.yaml"
    manifest.write_text(
        """
sources:
  - name: sample
    path: ./sample.txt
    license: MIT
""".strip(),
        encoding="utf-8",
    )

    out = tmp_path / "out"
    stats = build_dataset(str(manifest), str(out), repo_root=str(tmp_path))

    assert stats["docs"] == 1
    assert (out / "train.jsonl").exists()
    assert (out / "val.jsonl").exists()
    assert (out / "test.jsonl").exists()

    report = json.loads((out / "licenses_report.json").read_text(encoding="utf-8"))
    assert report["sources"][0]["license"] == "MIT"
