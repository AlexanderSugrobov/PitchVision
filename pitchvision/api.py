from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from pitchvision import e7_filter, video
from pitchvision.log_config import configure_logging

configure_logging()
logger = logging.getLogger("pitchvision.api")

os.environ.setdefault("YOLO_OFFLINE", "1")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MiB
UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MiB
DEFAULT_MODEL: Literal["E7b", "E6", "E0"] = "E7b"
DEFAULT_CONF = 0.25
ALLOWED_MODELS: tuple[Literal["E7b", "E6", "E0"], ...] = ("E7b", "E6", "E0")
ALLOWED_CONTENT_TYPES: frozenset[str] = frozenset(
    {
        "",
        "video/mp4",
        "application/octet-stream",
    }
)
_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9_-]+")


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    device: str
    default_model: str
    max_upload_bytes: int
    weights_ready: bool
    models_available: dict[str, bool]


class ModelInfo(BaseModel):
    id: Literal["E7b", "E6", "E0"]
    title: str
    label: str
    weights: str
    referee_filter: bool
    referee_filter_weights: str | None = None
    available: bool
    default: bool


class ModelsResponse(BaseModel):
    default_model: Literal["E7b", "E6", "E0"]
    default_conf: float
    max_upload_bytes: int
    models: list[ModelInfo]


class DetectionItem(BaseModel):
    class_id: int
    class_name: str = Field(..., alias="class")
    confidence: float
    xyxy: list[float]


class FramePrediction(BaseModel):
    frame: int
    time_sec: float
    width: int
    height: int
    count: int
    detections: list[DetectionItem]
    referee_filtered: int | None = None


class PredictJsonResponse(BaseModel):
    model: Literal["E7b", "E6", "E0"]
    input: str
    weights: str
    conf: float
    fps: float
    width: int
    height: int
    frame_count: int
    total_detections: int
    avg_detections: float | None = None
    processing_fps: float
    elapsed_sec: float | None = None
    referee_filter: dict[str, Any]
    frames: list[FramePrediction]


app = FastAPI(
    title="PitchVision Local CPU Video API",
    version="1.0.0",
    description=(
        "Local CPU football player detection API backed by PitchVision "
        "(E7b player detector + referee filter, E6 player detector, and E0 YOLOv8n baseline)."
    ),
)


def _model_info(model_id: Literal["E7b", "E6", "E0"]) -> ModelInfo:
    cfg = video.MODELS[model_id]
    weights_path = Path(cfg["weights"])
    use_filter = model_id == "E7b"
    filter_path = e7_filter.DEFAULT_WEIGHTS if use_filter else None
    available = weights_path.is_file() and (filter_path is None or filter_path.is_file())
    return ModelInfo(
        id=model_id,
        title=str(cfg["title"]),
        label=str(cfg["label"]),
        weights=weights_path.as_posix(),
        referee_filter=use_filter,
        referee_filter_weights=filter_path.as_posix() if filter_path is not None else None,
        available=available,
        default=(model_id == DEFAULT_MODEL),
    )


def sanitize_upload_filename(filename: str | None) -> tuple[str, str]:
    """Validate an uploaded MP4 filename and return (safe_stem, safe_mp4_name)."""
    if not filename:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file must include a filename with a .mp4 extension.",
        )
    cleaned = filename.replace("\x00", "").strip()
    leaf = cleaned.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if not leaf or leaf in {".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid upload filename.")
    if Path(leaf).suffix.lower() != ".mp4":
        raise HTTPException(status_code=400, detail="Only .mp4 video files are supported.")
    safe_stem = _SAFE_STEM_RE.sub("_", Path(leaf).stem).strip("._-")[:64] or "video"
    return safe_stem, f"{safe_stem}.mp4"


def _validate_content_type(content_type: str | None) -> None:
    media_type = (content_type or "").split(";", 1)[0].strip().lower()
    if media_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported media type '{media_type}'. Expected 'video/mp4'.",
        )


def _cleanup_dir(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)


async def _save_upload_limited(upload: UploadFile, dest: Path) -> int:
    limit = MAX_UPLOAD_BYTES
    total = 0
    with dest.open("wb") as fh:
        while True:
            chunk = await upload.read(UPLOAD_CHUNK_SIZE)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise HTTPException(
                    status_code=413,
                    detail=f"Uploaded file exceeds maximum allowed size of {limit} bytes.",
                )
            fh.write(chunk)
    if total == 0:
        raise HTTPException(status_code=400, detail="Uploaded MP4 file is empty.")
    return total


def _sanitize_json_payload(
    raw_payload: dict[str, Any],
    stats: dict[str, Any],
    model_id: Literal["E7b", "E6", "E0"],
    safe_input_name: str,
    weights_posix: str,
    filter_weights_posix: str | None,
) -> dict[str, Any]:
    ref_info = raw_payload.get("referee_filter")
    if isinstance(ref_info, dict):
        sanitized_ref: dict[str, Any] = {
            **ref_info,
            "enabled": bool(ref_info.get("enabled", True)),
            "weights": filter_weights_posix or e7_filter.DEFAULT_WEIGHTS.as_posix(),
        }
    else:
        sanitized_ref = {"enabled": False}
    return {
        "model": model_id,
        "input": safe_input_name,
        "weights": weights_posix,
        "conf": raw_payload.get("conf"),
        "fps": raw_payload.get("fps", stats.get("fps")),
        "width": raw_payload.get("width", stats.get("width")),
        "height": raw_payload.get("height", stats.get("height")),
        "frame_count": raw_payload.get("frame_count", stats.get("frame_count")),
        "total_detections": raw_payload.get("total_detections", stats.get("total_detections")),
        "avg_detections": stats.get("avg_detections"),
        "processing_fps": raw_payload.get("processing_fps", stats.get("processing_fps")),
        "elapsed_sec": stats.get("elapsed_sec"),
        "referee_filter": sanitized_ref,
        "frames": raw_payload.get("frames", []),
    }


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["system"],
    summary="Service health and model weight readiness",
)
def health() -> HealthResponse:
    specs = [_model_info(model_id) for model_id in ALLOWED_MODELS]
    availability = {spec.id: spec.available for spec in specs}
    ready = all(availability.values())
    return HealthResponse(
        status="ok" if ready else "degraded",
        service="pitchvision-api",
        device="cpu",
        default_model=DEFAULT_MODEL,
        max_upload_bytes=MAX_UPLOAD_BYTES,
        weights_ready=ready,
        models_available=availability,
    )


@app.get(
    "/models",
    response_model=ModelsResponse,
    tags=["models"],
    summary="List supported CPU inference models",
)
def list_models() -> ModelsResponse:
    return ModelsResponse(
        default_model=DEFAULT_MODEL,
        default_conf=DEFAULT_CONF,
        max_upload_bytes=MAX_UPLOAD_BYTES,
        models=[_model_info(model_id) for model_id in ALLOWED_MODELS],
    )


@app.post(
    "/predict",
    response_model=None,
    tags=["inference"],
    summary="Run CPU player detection on an uploaded MP4 video",
    responses={
        200: {
            "model": PredictJsonResponse,
            "description": "Per-frame JSON detections (default) or annotated MP4 video stream.",
            "content": {
                "video/mp4": {"schema": {"type": "string", "format": "binary"}},
            },
        },
        400: {"description": "Invalid filename, empty file, or unreadable MP4 video."},
        413: {"description": "Uploaded MP4 exceeds the 50 MiB size limit."},
        415: {"description": "Unsupported Content-Type."},
        422: {"description": "Invalid model, confidence threshold, or output format."},
        503: {"description": "Required model weights are unavailable."},
    },
)
async def predict(
    file: Annotated[UploadFile, File(description="Input MP4 video file (max 50 MiB).")],
    model: Annotated[
        Literal["E7b", "E6", "E0"],
        Form(
            description=(
                "Inference model: E7b (default, player + referee filter), E6, or E0."
            ),
        ),
    ] = DEFAULT_MODEL,
    conf: Annotated[
        float,
        Form(
            ge=0.0,
            le=1.0,
            description="Confidence threshold in [0.0, 1.0].",
        ),
    ] = DEFAULT_CONF,
    output: Annotated[
        Literal["json", "mp4"],
        Form(
            description="Response format: 'json' (default) or 'mp4'.",
        ),
    ] = "json",
) -> JSONResponse | FileResponse:
    if not math.isfinite(conf) or not 0.0 <= conf <= 1.0:
        raise HTTPException(
            status_code=422,
            detail="Confidence threshold 'conf' must be a finite number in [0.0, 1.0].",
        )

    tmp_dir: Path | None = None
    cleanup_now = True
    try:
        _validate_content_type(file.content_type)
        safe_stem, safe_input_name = sanitize_upload_filename(file.filename)

        tmp_dir = Path(tempfile.mkdtemp(prefix="pitchvision_api_"))
        input_path = tmp_dir / "input.mp4"
        output_path = tmp_dir / "output.mp4"

        await _save_upload_limited(file, input_path)

        logger.info("Processing upload model=%s output=%s", model, output)
        spec = _model_info(model)
        weights_path = Path(video.MODELS[model]["weights"])
        use_referee_filter = model == "E7b"

        try:
            stats = await run_in_threadpool(
                video.process_video,
                input_path,
                weights_path,
                output_path,
                conf=conf,
                referee_filter=use_referee_filter,
            )
        except ValueError as exc:
            logger.warning("Inference failed model=%s reason=ValueError", model)
            raise HTTPException(
                status_code=400,
                detail="Invalid or unreadable MP4 video input.",
            ) from exc
        except FileNotFoundError as exc:
            logger.error("Inference failed model=%s reason=FileNotFoundError", model)
            raise HTTPException(
                status_code=503,
                detail=f"Model '{model}' weights are not available.",
            ) from exc
        except RuntimeError as exc:
            logger.exception("Inference failed model=%s reason=RuntimeError", model)
            raise HTTPException(
                status_code=500,
                detail="Video inference failed.",
            ) from exc

        resolved_tmp = tmp_dir.resolve()
        if output == "mp4":
            out_mp4 = Path(stats["output_mp4"]).resolve()
            if not out_mp4.is_relative_to(resolved_tmp) or not out_mp4.is_file():
                raise HTTPException(status_code=500, detail="Rendered MP4 output is unavailable.")
            response = FileResponse(
                path=out_mp4,
                media_type="video/mp4",
                filename=f"{safe_stem}_{model.lower()}.mp4",
                headers={
                    "X-PitchVision-Model": model,
                    "X-PitchVision-Frames": str(stats.get("frame_count", 0)),
                    "X-PitchVision-Detections": str(stats.get("total_detections", 0)),
                },
                background=BackgroundTask(_cleanup_dir, tmp_dir),
            )
            cleanup_now = False
            return response

        out_json = Path(stats["output_json"]).resolve()
        if not out_json.is_relative_to(resolved_tmp) or not out_json.is_file():
            raise HTTPException(status_code=500, detail="Prediction JSON output is unavailable.")
        raw_payload = json.loads(out_json.read_text(encoding="utf-8"))
        sanitized = _sanitize_json_payload(
            raw_payload=raw_payload,
            stats=stats,
            model_id=model,
            safe_input_name=safe_input_name,
            weights_posix=spec.weights,
            filter_weights_posix=spec.referee_filter_weights,
        )
        return JSONResponse(content=sanitized)
    finally:
        await file.close()
        if cleanup_now and tmp_dir is not None:
            _cleanup_dir(tmp_dir)
