"""Dataset and weight manifest helpers.

Resolves dataset and weight paths across the two ANIMA environments:

- Mac development: ``/Volumes/AIFlowDev/RobotFlowLabs/datasets``
- GPU server:     ``/mnt/forge-data/datasets`` with overflow on
                  ``/mnt/train-data/datasets`` and ``/mnt/titan-healthcare``

The resolver tries each candidate root in order and reports the first hit.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

MAC_DATASET_ROOT = Path("/Volumes/AIFlowDev/RobotFlowLabs/datasets")
SERVER_DATASET_ROOTS: tuple[Path, ...] = (
    Path("/mnt/forge-data/datasets"),
    Path("/mnt/train-data/datasets"),
    Path("/mnt/titan-healthcare/datasets"),
)
SERVER_MODELS_ROOT = Path("/mnt/forge-data/models")
ARTIFACTS_ROOT = Path("/mnt/artifacts-datai")


@dataclass(frozen=True)
class AssetStatus:
    name: str
    category: str
    status: str
    location: str
    note: str


def candidate_dataset_roots(explicit: Path | None = None) -> list[Path]:
    """Return the ordered list of dataset roots to probe."""
    roots: list[Path] = []
    if explicit is not None:
        roots.append(Path(explicit))
    roots.append(MAC_DATASET_ROOT)
    roots.extend(SERVER_DATASET_ROOTS)
    seen: set[Path] = set()
    unique: list[Path] = []
    for root in roots:
        if root in seen:
            continue
        seen.add(root)
        unique.append(root)
    return unique


def resolve_dataset_path(relative: str, roots: Sequence[Path] | None = None) -> Path | None:
    """Resolve a dataset relative path to the first existing root."""
    probe = roots or candidate_dataset_roots()
    for root in probe:
        candidate = root / relative
        if candidate.exists():
            return candidate
    return None


def _dataset_checks(explicit_root: Path | None) -> Iterable[AssetStatus]:
    relatives = [
        ("VisDrone", "wave10_staging/visdrone", "public benchmark"),
        ("UAVDT", "wave10_staging/uavdt", "public follow-on benchmark"),
        ("DroneVehicle", "wave10_staging/dronevehicle", "optional extension"),
        ("SeaDronesSee", "wave10_staging/seadronessee", "optional extension"),
        ("Mega-UAV", "mega_uav", "internal adaptation corpus"),
    ]
    roots = candidate_dataset_roots(explicit_root)
    for name, rel, note in relatives:
        found = resolve_dataset_path(rel, roots)
        if found is not None:
            yield AssetStatus(name, "dataset", "FOUND", str(found), note)
        else:
            expected = roots[0] / rel
            yield AssetStatus(name, "dataset", "MISSING", str(expected), note)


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
        if location.startswith("https://"):
            status = "REMOTE-READY"
        else:
            local = SERVER_MODELS_ROOT / location
            status = "FOUND" if local.exists() else "MISSING"
            location = str(local)
        yield AssetStatus(
            name=name,
            category="weight",
            status=status,
            location=location,
            note="paper weight" if name.startswith("EDNet") else "anima rebase weight",
        )


def collect_asset_statuses(dataset_root: Path | None = None) -> list[AssetStatus]:
    return [*_dataset_checks(dataset_root), *_weight_checks()]


def format_asset_report(statuses: list[AssetStatus]) -> str:
    lines = []
    for item in statuses:
        lines.append(
            f"{item.category:7} {item.status:14} {item.name:12} {item.location} ({item.note})"
        )
    return "\n".join(lines)


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    """Stream sha256 of a file without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact_dir(kind: str, project: str = "project_whippet") -> Path:
    """Return the artifact directory for a given kind (checkpoints, logs, ...)."""
    allowed = {"checkpoints", "models", "logs", "exports", "reports", "tensorboard"}
    if kind not in allowed:
        raise ValueError(f"Unknown artifact kind '{kind}'. Allowed: {sorted(allowed)}")
    return ARTIFACTS_ROOT / kind / project
