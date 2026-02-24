from __future__ import annotations

import pathlib
from dataclasses import dataclass
from typing import Iterable, List

import yaml

from oslm.data.licensing import validate_source_licenses


@dataclass
class IngestedDocument:
    source_name: str
    path: str
    text: str
    license: str


def load_sources_manifest(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as fh:
        payload = yaml.safe_load(fh) or {}
    sources = payload.get("sources", [])
    if not isinstance(sources, list):
        raise ValueError("sources manifest must contain a list under 'sources'")
    return sources


def ingest_local_sources(sources: Iterable[dict], repo_root: str = ".") -> List[IngestedDocument]:
    issues = validate_source_licenses(sources)
    if issues:
        rendered = ", ".join(f"{i.name}:{i.reason}" for i in issues)
        raise ValueError(f"license validation failed: {rendered}")

    docs: List[IngestedDocument] = []
    for source in sources:
        name = str(source["name"])
        rel_path = str(source.get("path", ""))
        if not rel_path:
            raise ValueError(f"source '{name}' is missing path")
        path = pathlib.Path(repo_root, rel_path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"missing source file: {path}")

        text = path.read_text(encoding="utf-8")
        docs.append(
            IngestedDocument(
                source_name=name,
                path=str(path),
                text=text,
                license=str(source["license"]),
            )
        )
    return docs
