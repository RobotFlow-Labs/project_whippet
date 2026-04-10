"""Dataset and weight manifest helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


DEFAULT_DATASET_ROOT = Path("/Volumes/AIFlowDev/RobotFlowLabs/datasets")


@dataclass(frozen=True)
class AssetStatus:
    name: str
    category: str
    status: str
    location: str
    note: str


def _dataset_checks(root: Path) -> Iterable[AssetStatus]:
    candidates = [
        ("VisDrone", root / "wave10_staging" / "visdrone", "public benchmark"),
        ("UAVDT", root / "wave10_staging" / "uavdt", "public follow-on benchmark"),
        ("DroneVehicle", root / "wave10_staging" / "dronevehicle", "optional extension"),
        ("SeaDronesSee", root / "wave10_staging" / "seadronessee", "optional extension"),
        ("Mega-UAV", root / "mega_uav", "internal adaptation corpus"),
    ]
    for name, path, note in candidates:
        yield AssetStatus(
            name=name,
            category="dataset",
            status="FOUND" if path.exists() else "MISSING",
            location=str(path),
            note=note,
        )


def _weight_checks() -> Iterable[AssetStatus]:
    weights = [
        ("EDNet-Tiny", "https://raw.githubusercontent.com/zsniko/EDNet/main/pretrained/tiny.pt"),
        ("EDNet-N", "https://raw.githubusercontent.com/zsniko/EDNet/main/pretrained/nano.pt"),
        ("EDNet-S", "https://raw.githubusercontent.com/zsniko/EDNet/main/pretrained/small.pt"),
        ("EDNet-M", "https://raw.githubusercontent.com/zsniko/EDNet/main/pretrained/medium.pt"),
        ("EDNet-B", "https://raw.githubusercontent.com/zsniko/EDNet/main/pretrained/big.pt"),
        ("EDNet-L", "https://raw.githubusercontent.com/zsniko/EDNet/main/pretrained/large.pt"),
        ("EDNet-X", "https://raw.githubusercontent.com/zsniko/EDNet/main/pretrained/xlarge.pt"),
        ("YOLO26m", "yolo26m.pt"),
        ("YOLO26m-UAV", "yolo26m-uav.pt"),
    ]
    for name, location in weights:
        status = "READY" if location.startswith("https://") else "UNVERIFIED-LOCAL"
        yield AssetStatus(
            name=name,
            category="weight",
            status=status,
            location=location,
            note="paper weight" if name.startswith("EDNet") else "anima rebase weight",
        )


def collect_asset_statuses(dataset_root: Path | None = None) -> list[AssetStatus]:
    root = dataset_root or DEFAULT_DATASET_ROOT
    return [*_dataset_checks(root), *_weight_checks()]


def format_asset_report(statuses: list[AssetStatus]) -> str:
    lines = []
    for item in statuses:
        lines.append(
            f"{item.category:7} {item.status:16} {item.name:12} {item.location} ({item.note})"
        )
    return "\n".join(lines)
