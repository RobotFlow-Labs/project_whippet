"""Paper facts and verification notes for EDNet."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PaperBenchmark:
    model: str
    map50: float
    map50_95: float
    params_millions: float


PAPER_TITLE = (
    "EDNet: Edge-Optimized Small Target Detection in UAV Imagery - Faster Context "
    "Attention, Better Feature Fusion, and Hardware Acceleration"
)
ARXIV_ID = "2501.05885"
ARXIV_DATE = "2025-01-10"
UPSTREAM_REPO = "https://github.com/zsniko/EDNet"
CORE_DATASET = "VisDrone 2019-DET"
TRAINING_HARDWARE = "NVIDIA A100 80GB PCIe"
TRAINING_RECIPE = {
    "optimizer": "SGD",
    "learning_rate": 0.01,
    "momentum": 0.9,
    "epochs": 200,
    "image_size": 640,
    "loss": "WIoUv3",
}

BENCHMARKS = (
    PaperBenchmark("EDNet-Tiny", 33.3, 19.5, 1.8),
    PaperBenchmark("EDNet-N", 33.8, 19.8, 2.9),
    PaperBenchmark("EDNet-S", 42.5, 25.6, 9.3),
    PaperBenchmark("EDNet-M", 47.1, 28.7, 19.1),
    PaperBenchmark("EDNet-B", 48.3, 29.9, 25.5),
    PaperBenchmark("EDNet-L", 49.0, 30.4, 31.7),
    PaperBenchmark("EDNet-X", 50.2, 31.2, 48.7),
)


def verification_report() -> str:
    lines = [
        f"title: {PAPER_TITLE}",
        f"arxiv: {ARXIV_ID}",
        f"correct arxiv date: {ARXIV_DATE}",
        "status: PROCEED-WITH-CAVEATS",
        "facts:",
        "- upstream EDNet repository is public and populated",
        "- method is based on improved YOLOv10, not YOLO26",
        f"- public benchmark is {CORE_DATASET}",
        f"- training hardware reported by paper: {TRAINING_HARDWARE}",
        "- YOLO26 is an ANIMA rebase target",
    ]
    return "\n".join(lines)
