"""Tests for asset resolution across Mac + server environments."""

from pathlib import Path

import pytest

from anima_whippet.assets import (
    AssetStatus,
    ARTIFACTS_ROOT,
    artifact_dir,
    candidate_dataset_roots,
    collect_asset_statuses,
    format_asset_report,
    resolve_dataset_path,
    sha256_of,
)


def test_candidate_roots_include_mac_and_server():
    roots = candidate_dataset_roots()
    assert any("forge-data" in str(r) for r in roots)
    assert any("AIFlowDev" in str(r) for r in roots)


def test_candidate_roots_dedupe_explicit(tmp_path: Path):
    roots = candidate_dataset_roots(tmp_path)
    assert roots[0] == tmp_path
    assert len(roots) == len(set(roots))


def test_resolve_dataset_path_finds_tmp(tmp_path: Path):
    (tmp_path / "wave10_staging" / "visdrone").mkdir(parents=True)
    found = resolve_dataset_path("wave10_staging/visdrone", [tmp_path])
    assert found is not None
    assert found.name == "visdrone"


def test_resolve_dataset_path_returns_none_when_missing(tmp_path: Path):
    assert resolve_dataset_path("nothing/here", [tmp_path]) is None


def test_collect_status_returns_known_categories():
    statuses = collect_asset_statuses()
    categories = {s.category for s in statuses}
    assert categories == {"dataset", "weight"}
    assert any(s.name.startswith("EDNet") for s in statuses)
    assert any(s.name == "VisDrone" for s in statuses)


def test_format_report_is_nonempty():
    statuses = [
        AssetStatus("x", "dataset", "FOUND", "/tmp", "n"),
        AssetStatus("y", "weight", "MISSING", "/tmp", "n"),
    ]
    report = format_asset_report(statuses)
    assert "FOUND" in report and "MISSING" in report


def test_artifact_dir_rejects_unknown_kind():
    with pytest.raises(ValueError):
        artifact_dir("garbage")


def test_artifact_dir_uses_shared_root():
    path = artifact_dir("checkpoints")
    assert str(path).startswith(str(ARTIFACTS_ROOT))
    assert path.name == "project_whippet"


def test_sha256_of_tmp_file(tmp_path: Path):
    sample = tmp_path / "w.bin"
    sample.write_bytes(b"whippet")
    digest = sha256_of(sample)
    assert len(digest) == 64
    assert digest == sha256_of(sample)
