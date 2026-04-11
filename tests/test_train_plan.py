"""Tests for train plan rendering (no actual training)."""

from pathlib import Path

import pytest

from anima_whippet.config import load_config
from anima_whippet.train import TrainArgs, build_plan
from anima_whippet.yolo26_rebase import render_visdrone_data_yaml


@pytest.fixture
def tmp_visdrone(tmp_path: Path) -> Path:
    root = tmp_path / "wave10_staging" / "visdrone"
    root.mkdir(parents=True)
    (root / "images").mkdir()
    return tmp_path


def test_render_visdrone_data_yaml(tmp_visdrone: Path):
    content = render_visdrone_data_yaml(tmp_visdrone / "wave10_staging" / "visdrone")
    assert "nc: 10" in content
    assert "pedestrian" in content
    assert "train: images/train" in content


def test_render_visdrone_custom_names(tmp_path: Path):
    content = render_visdrone_data_yaml(tmp_path, names=["uav", "bg"])
    assert "nc: 2" in content
    assert "uav" in content


def test_build_plan_resolves_paths(monkeypatch, tmp_visdrone: Path, tmp_path: Path):
    config = load_config()
    monkeypatch.setattr(
        "anima_whippet.train.candidate_dataset_roots",
        lambda *_a, **_kw: [tmp_visdrone],
    )
    monkeypatch.setattr(
        "anima_whippet.train.artifact_dir",
        lambda kind, project="project_whippet": tmp_path / kind,
    )
    args = TrainArgs(
        config_path=None,
        scale="n",
        epochs=3,
        batch=4,
        device="cpu",
        data_yaml=None,
        dry_run=True,
        resume=None,
    )
    plan = build_plan(args, config)
    assert plan["epochs"] == 3
    assert plan["batch"] == 4
    assert plan["device"] == "cpu"
    assert Path(plan["model_yaml"]).exists()
    assert Path(plan["data_yaml"]).exists()
    assert "wave10_staging/visdrone" in plan["visdrone_root"]


def test_build_plan_raises_when_dataset_missing(monkeypatch, tmp_path: Path):
    config = load_config()
    monkeypatch.setattr(
        "anima_whippet.train.candidate_dataset_roots",
        lambda *_a, **_kw: [tmp_path / "nowhere"],
    )
    args = TrainArgs(
        config_path=None,
        scale="n",
        epochs=None,
        batch=None,
        device="cpu",
        data_yaml=None,
        dry_run=True,
        resume=None,
    )
    with pytest.raises(FileNotFoundError):
        build_plan(args, config)
