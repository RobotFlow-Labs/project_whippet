"""Typed config loading for WHIPPET."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib


class ProjectConfig(BaseModel):
    name: str
    codename: str
    wave: int
    theme: str


class PaperConfig(BaseModel):
    title: str
    arxiv_id: str
    paper_date: str
    repo: str


class ComputeConfig(BaseModel):
    backend: Literal["auto", "mlx", "cuda", "cpu"] = "auto"
    mlx_batch_size: int = Field(default=4, ge=1)
    cuda_batch_size: int = Field(default=16, ge=1)
    cpu_batch_size: int = Field(default=1, ge=1)


class TrainingConfig(BaseModel):
    epochs: int = Field(default=200, ge=1)
    image_size: int = Field(default=640, ge=32)
    learning_rate: float = Field(default=0.01, gt=0)
    momentum: float = Field(default=0.9, ge=0, le=1)
    optimizer: str = "sgd"
    loss: str = "wiouv3"


class YOLO26Config(BaseModel):
    default_scale: Literal["t", "n", "s", "m", "b", "l", "x"] = "m"
    base_weights: str = "yolo26m.pt"
    uav_weights: str = "yolo26m-uav.pt"
    num_classes: int = Field(default=10, ge=1)


class PathsConfig(BaseModel):
    dataset_root: Path
    papers_dir: Path
    generated_model_dir: Path


class WhippetConfig(BaseModel):
    project: ProjectConfig
    paper: PaperConfig
    compute: ComputeConfig
    training: TrainingConfig
    yolo26: YOLO26Config
    paths: PathsConfig


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_config_path() -> Path:
    return repo_root() / "configs" / "default.toml"


def load_config(path: str | Path | None = None) -> WhippetConfig:
    config_path = Path(path) if path is not None else default_config_path()
    with config_path.open("rb") as handle:
        data = tomllib.load(handle)
    cfg = WhippetConfig.model_validate(data)
    cfg.paths.papers_dir = (repo_root() / cfg.paths.papers_dir).resolve()
    cfg.paths.generated_model_dir = (repo_root() / cfg.paths.generated_model_dir).resolve()
    return cfg
