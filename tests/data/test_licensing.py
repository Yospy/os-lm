from __future__ import annotations

from oslm.data.licensing import is_allowed_license, validate_source_licenses


def test_allowed_license() -> None:
    assert is_allowed_license("mit")
    assert is_allowed_license("CC-BY-4.0")


def test_reject_disallowed_license() -> None:
    issues = validate_source_licenses([{"name": "bad", "license": "GPL-3.0"}])
    assert len(issues) == 1
    assert issues[0].reason == "license_not_allowed"


def test_reject_missing_license() -> None:
    issues = validate_source_licenses([{"name": "bad"}])
    assert len(issues) == 1
    assert issues[0].reason == "missing_license"
