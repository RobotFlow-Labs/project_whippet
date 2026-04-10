"""Backend resolution for MLX, CUDA, and CPU."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

BackendName = Literal["auto", "mlx", "cuda", "cpu"]


@dataclass(frozen=True)
class DeviceInfo:
    backend: Literal["mlx", "cuda", "cpu"]
    requested: BackendName
    reason: str


def _mlx_available() -> bool:
    try:
        import mlx.core  # noqa: F401
    except ImportError:
        return False
    return True


def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def backend_available(name: BackendName) -> bool:
    if name == "auto":
        return True
    if name == "mlx":
        return _mlx_available()
    if name == "cuda":
        return _cuda_available()
    return True


def resolve_backend(requested: BackendName | None = None) -> Literal["mlx", "cuda", "cpu"]:
    explicit = requested or os.environ.get("ANIMA_BACKEND", "auto")
    if explicit not in {"auto", "mlx", "cuda", "cpu"}:
        raise ValueError(f"Unsupported backend: {explicit}")
    if explicit == "mlx":
        if not _mlx_available():
            raise RuntimeError("Requested backend 'mlx' is not available.")
        return "mlx"
    if explicit == "cuda":
        if not _cuda_available():
            raise RuntimeError("Requested backend 'cuda' is not available.")
        return "cuda"
    if explicit == "cpu":
        return "cpu"
    if _mlx_available():
        return "mlx"
    if _cuda_available():
        return "cuda"
    return "cpu"


def get_device_info(requested: BackendName | None = None) -> DeviceInfo:
    explicit = requested or os.environ.get("ANIMA_BACKEND", "auto")
    resolved = resolve_backend(explicit)
    if explicit == "auto":
        if resolved == "mlx":
            reason = "auto-selected MLX because mlx.core imported successfully"
        elif resolved == "cuda":
            reason = "auto-selected CUDA because torch.cuda.is_available() is true"
        else:
            reason = "auto-selected CPU because neither MLX nor CUDA is available"
    else:
        reason = f"explicit backend request honored: {explicit}"
    return DeviceInfo(backend=resolved, requested=explicit, reason=reason)


def get_torch_device(requested: BackendName | None = None):
    """Return a torch device for CUDA/CPU flows.

    MLX callers should branch on backend first and avoid torch device creation.
    """

    backend = resolve_backend(requested)
    if backend == "mlx":
        return "mlx"
    import torch

    return torch.device("cuda" if backend == "cuda" else "cpu")
