"""FastAPI inference server for WHIPPET.

Contract:

- ``GET /health``   liveness + backend info (no model load required)
- ``GET /ready``    readiness; returns 503 until a model is loaded
- ``POST /predict`` run inference on a single image payload (multipart)
- ``GET /info``     paper, model, and backend metadata

The server starts with a ``lazy`` model policy: the model is loaded on the
first request unless ``WHIPPET_PRELOAD=1`` is set, so container boot stays
fast in CI and the Docker HEALTHCHECK can pass even before GPU warmup.
"""

from __future__ import annotations

import io
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:  # pragma: no cover - only used at runtime
    import numpy as np
    from fastapi import FastAPI, File, HTTPException, UploadFile
    from fastapi.responses import JSONResponse
    from PIL import Image
except ImportError as exc:  # pragma: no cover
    raise RuntimeError(
        "anima_whippet.serve requires fastapi + pillow; install with "
        "`uv pip install fastapi pillow python-multipart uvicorn`"
    ) from exc

from .device import get_device_info
from .paper import ARXIV_DATE, ARXIV_ID, PAPER_TITLE, TRAINING_RECIPE
from .version import __version__

_FILE_DEPENDENCY = File(...)


@dataclass
class ServerState:
    model: Any = None
    model_path: str | None = None
    loaded_at: float | None = None
    last_predict_ms: float | None = None
    classes: list[str] = field(default_factory=list)


state = ServerState()
app = FastAPI(title="WHIPPET — EDNet YOLO26 rebase", version=__version__)


def _default_weights_path() -> Path:
    custom = os.environ.get("WHIPPET_WEIGHTS")
    if custom:
        return Path(custom)
    return Path("/mnt/forge-data/models/yolo26m-uav.pt")


def _load_model() -> Any:
    if state.model is not None:
        return state.model
    weights = _default_weights_path()
    if not weights.exists():
        raise HTTPException(
            status_code=503,
            detail=f"model weights not found at {weights}. Set WHIPPET_WEIGHTS or mount weights.",
        )
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"ultralytics not installed inside the serve image: {exc}",
        ) from exc
    state.model = YOLO(str(weights))
    state.model_path = str(weights)
    state.loaded_at = time.time()
    state.classes = list(getattr(state.model, "names", {}).values())
    return state.model


def _decode_image(raw: bytes) -> np.ndarray:
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"invalid image: {exc}") from exc
    return np.array(img)


@app.get("/health")
def health() -> JSONResponse:
    info = get_device_info()
    return JSONResponse(
        {
            "status": "ok",
            "version": __version__,
            "backend": info.backend,
            "requested": info.requested,
            "model_loaded": state.model is not None,
            "nighthawk_hold": os.environ.get("WHIPPET_NIGHTHAWK_HOLD", "false"),
        }
    )


@app.get("/ready")
def ready() -> JSONResponse:
    if state.model is None:
        raise HTTPException(status_code=503, detail="model not loaded yet")
    return JSONResponse({"status": "ready", "model_path": state.model_path})


@app.get("/info")
def info() -> JSONResponse:
    device = get_device_info()
    return JSONResponse(
        {
            "paper": {
                "title": PAPER_TITLE,
                "arxiv": ARXIV_ID,
                "date": ARXIV_DATE,
                "recipe": TRAINING_RECIPE,
            },
            "backend": device.backend,
            "model_path": state.model_path,
            "classes": state.classes,
            "last_predict_ms": state.last_predict_ms,
        }
    )


@app.post("/predict")
async def predict(
    file: UploadFile = _FILE_DEPENDENCY,
    conf: float = 0.25,
    iou: float = 0.45,
) -> JSONResponse:
    if not 0.0 < conf <= 1.0 or not 0.0 < iou <= 1.0:
        raise HTTPException(status_code=400, detail="conf and iou must be in (0, 1]")
    payload = await file.read()
    img = _decode_image(payload)
    model = _load_model()
    t0 = time.perf_counter()
    results = model.predict(img, conf=conf, iou=iou, verbose=False)  # type: ignore
    state.last_predict_ms = (time.perf_counter() - t0) * 1000.0

    detections: list[dict[str, Any]] = []
    if results:
        first = results[0]
        boxes = getattr(first, "boxes", None)
        if boxes is not None:
            xyxy = boxes.xyxy.cpu().tolist() if hasattr(boxes.xyxy, "cpu") else boxes.xyxy.tolist()
            confs = boxes.conf.cpu().tolist() if hasattr(boxes.conf, "cpu") else boxes.conf.tolist()
            clss = boxes.cls.cpu().tolist() if hasattr(boxes.cls, "cpu") else boxes.cls.tolist()
            for box, score, cls in zip(xyxy, confs, clss, strict=False):
                detections.append(
                    {
                        "bbox_xyxy": [float(v) for v in box],
                        "score": float(score),
                        "class_id": int(cls),
                        "class_name": state.classes[int(cls)] if state.classes else str(int(cls)),
                    }
                )
    return JSONResponse(
        {
            "detections": detections,
            "latency_ms": state.last_predict_ms,
            "image_shape": list(img.shape),
        }
    )


def _preload_if_requested() -> None:
    if os.environ.get("WHIPPET_PRELOAD") == "1":
        try:
            _load_model()
        except HTTPException as exc:
            print(f"[WHIPPET.serve] preload skipped: {exc.detail}")


_preload_if_requested()
