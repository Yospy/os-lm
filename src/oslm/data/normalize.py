from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Iterable, List

from oslm.data.ingest import IngestedDocument


WS_RE = re.compile(r"[\t\r ]+")


@dataclass
class NormalizedDocument:
    source_name: str
    license: str
    text: str
    content_hash: str


def normalize_text(text: str) -> str:
    cleaned_lines = []
    for line in text.splitlines():
        cleaned = WS_RE.sub(" ", line).strip()
        if cleaned:
            cleaned_lines.append(cleaned)
    return "\n".join(cleaned_lines)


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_documents(docs: Iterable[IngestedDocument]) -> List[NormalizedDocument]:
    seen_hashes: set[str] = set()
    out: List[NormalizedDocument] = []
    for doc in docs:
        text = normalize_text(doc.text)
        if not text:
            continue
        digest = content_hash(text)
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        out.append(
            NormalizedDocument(
                source_name=doc.source_name,
                license=doc.license,
                text=text,
                content_hash=digest,
            )
        )
    return out
