"""WHIPPET training entrypoint.

This is a thin wrapper around Ultralytics YOLO26 that:

1. Registers WHIPPET custom modules (C2fFCA, etc.) with ultralytics
2. Renders a VisDrone data YAML pointing at the resolved dataset path
3. Calls ``YOLO.train()`` with paper hyperparameters

Training is intentionally NOT launched at module import time. The entrypoint
is invoked either via ``python -m anima_whippet.train`` or from scripts that
pass an explicit ``TrainArgs``. Both paths land in ``run_training``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .assets import artifact_dir, candidate_dataset_roots, resolve_dataset_path
from .config import WhippetConfig, load_config
from .device import resolve_backend
from .yolo26_rebase import (
    export_yolo26_yaml,
    register_custom_modules,
    render_visdrone_data_yaml,
)


@dataclass
class TrainArgs:
    config_path: Path | None
    scale: str
    epochs: int | None
    batch: int | None
    device: str
    data_yaml: Path | None
    dry_run: bool
    resume: Path | None


def _parse_args(argv: list[str] | None) -> TrainArgs:
    parser = argparse.ArgumentParser(prog="anima-whippet-train")
    parser.add_argument("--config", type=Path, default=None, help="Path to WHIPPET TOML config")
    parser.add_argument("--scale", default="m", choices=sorted(set("tnsmblx")))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--device", default="cuda", help="torch device string")
    parser.add_argument("--data-yaml", type=Path, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve all paths and render configs but do NOT call YOLO.train()",
    )
    parser.add_argument("--resume", type=Path, default=None)
    ns = parser.parse_args(argv)
    return TrainArgs(
        config_path=ns.config,
        scale=ns.scale,
        epochs=ns.epochs,
        batch=ns.batch,
        device=ns.device,
        data_yaml=ns.data_yaml,
        dry_run=ns.dry_run,
        resume=ns.resume,
    )


def _resolve_visdrone_root(config: WhippetConfig) -> Path:
    roots = candidate_dataset_roots(config.paths.dataset_root)
    found = resolve_dataset_path("wave10_staging/visdrone", roots)
    if found is None:
        raise FileNotFoundError(
            "VisDrone dataset not found in any of: "
            + ", ".join(str(r / 'wave10_staging/visdrone') for r in roots)
        )
    return found


def _materialize_model_yaml(config: WhippetConfig, scale: str) -> Path:
    out = config.paths.generated_model_dir / f"whippet-yolo26{scale}.yaml"
    return export_yolo26_yaml(out, scale=scale, num_classes=config.yolo26.num_classes)


def _materialize_data_yaml(
    data_yaml: Path | None, visdrone_root: Path, project_root: Path
) -> Path:
    if data_yaml is not None:
        return data_yaml
    out = project_root / "configs" / "models" / "visdrone.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_visdrone_data_yaml(visdrone_root), encoding="utf-8")
    return out


def build_plan(args: TrainArgs, config: WhippetConfig) -> dict[str, Any]:
    """Resolve every file and parameter needed to start training.

    Kept pure so that ``--dry-run`` can exercise the full planning path with
    no side effects on GPU or disk beyond writing the generated YAMLs.
    """
    backend = resolve_backend("cuda" if args.device.startswith("cuda") else "cpu")
    visdrone_root = _resolve_visdrone_root(config)
    model_yaml = _materialize_model_yaml(config, args.scale)
    project_root = Path(__file__).resolve().parents[2]
    data_yaml = _materialize_data_yaml(args.data_yaml, visdrone_root, project_root)
    ckpt_dir = artifact_dir("checkpoints")
    log_dir = artifact_dir("logs")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    return {
        "backend": backend,
        "device": args.device,
        "model_yaml": str(model_yaml),
        "data_yaml": str(data_yaml),
        "epochs": args.epochs or config.training.epochs,
        "imgsz": config.training.image_size,
        "batch": args.batch or config.compute.cuda_batch_size,
        "lr0": config.training.learning_rate,
        "momentum": config.training.momentum,
        "optimizer": config.training.optimizer.upper(),
        "project": str(ckpt_dir),
        "name": f"whippet-yolo26{args.scale}",
        "resume": str(args.resume) if args.resume else None,
        "visdrone_root": str(visdrone_root),
    }


def run_training(args: TrainArgs) -> int:
    config = load_config(args.config)
    plan = build_plan(args, config)

    print("[WHIPPET] training plan:")
    for key in sorted(plan):
        print(f"  {key}: {plan[key]}")

    if args.dry_run:
        print("[WHIPPET] --dry-run: plan rendered, not calling YOLO.train()")
        return 0

    try:
        register_custom_modules()
        from ultralytics import YOLO  # type: ignore
    except Exception as exc:  # pragma: no cover - runtime path
        print(f"[WHIPPET] cannot start training: {exc}")
        return 2

    model = YOLO(plan["model_yaml"])
    model.train(
        data=plan["data_yaml"],
        epochs=plan["epochs"],
        imgsz=plan["imgsz"],
        batch=plan["batch"],
        lr0=plan["lr0"],
        momentum=plan["momentum"],
        optimizer=plan["optimizer"],
        device=plan["device"],
        project=plan["project"],
        name=plan["name"],
        resume=plan["resume"],
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    return run_training(_parse_args(argv))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
