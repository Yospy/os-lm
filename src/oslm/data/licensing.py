from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

ALLOWED_LICENSES = {
    "MIT",
    "BSD-2-CLAUSE",
    "BSD-3-CLAUSE",
    "APACHE-2.0",
    "ISC",
    "CC-BY-4.0",
    "PUBLIC-DOMAIN",
}


@dataclass(frozen=True)
class SourceLicenseIssue:
    name: str
    license_value: str
    reason: str


def normalize_license(value: str) -> str:
    return value.strip().upper().replace(" ", "-")


def is_allowed_license(value: str) -> bool:
    return normalize_license(value) in ALLOWED_LICENSES


def validate_source_licenses(sources: Iterable[dict]) -> List[SourceLicenseIssue]:
    issues: List[SourceLicenseIssue] = []
    for source in sources:
        name = str(source.get("name", "unknown"))
        raw_license = str(source.get("license", "")).strip()
        if not raw_license:
            issues.append(
                SourceLicenseIssue(name=name, license_value="", reason="missing_license")
            )
            continue
        if not is_allowed_license(raw_license):
            issues.append(
                SourceLicenseIssue(
                    name=name,
                    license_value=raw_license,
                    reason="license_not_allowed",
                )
            )
    return issues
