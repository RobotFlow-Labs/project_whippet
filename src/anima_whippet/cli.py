"""CLI entrypoints for WHIPPET."""

from __future__ import annotations

import argparse
from pathlib import Path

from .assets import collect_asset_statuses, format_asset_report
from .config import load_config
from .device import get_device_info
from .paper import verification_report
from .yolo26_rebase import export_yolo26_yaml


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="anima-whippet")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("backend", help="Print resolved backend info")
    subparsers.add_parser("verify-paper", help="Print paper verification facts")
    subparsers.add_parser("check-assets", help="Inspect dataset and weight readiness")

    export = subparsers.add_parser("export-yolo26", help="Export WHIPPET YOLO26 scaffold YAML")
    export.add_argument("--scale", default="m")
    export.add_argument("--output", required=True)
    export.add_argument("--num-classes", type=int, default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = load_config()

    if args.command == "backend":
        info = get_device_info(config.compute.backend)
        print(f"backend={info.backend}")
        print(f"requested={info.requested}")
        print(info.reason)
        return 0

    if args.command == "verify-paper":
        print(verification_report())
        return 0

    if args.command == "check-assets":
        statuses = collect_asset_statuses(config.paths.dataset_root)
        print(format_asset_report(statuses))
        return 0

    if args.command == "export-yolo26":
        num_classes = args.num_classes or config.yolo26.num_classes
        output = export_yolo26_yaml(Path(args.output), scale=args.scale, num_classes=num_classes)
        print(output)
        return 0

    parser.error(f"Unhandled command: {args.command}")
    return 1
