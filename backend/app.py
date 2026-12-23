import asyncio
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import re
import threading
import time
import uuid

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from starlette.concurrency import run_in_threadpool

from .image_processor import (
    ImageModelError,
    ImageProcessingError,
    ImageTooLargeError,
    MAX_IMAGE_PIXELS,
    UnsupportedImageError,
    enhance_image,
)

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR.parent
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
logger = logging.getLogger("picture_service")
logger.setLevel(logging.DEBUG)
logger.propagate = False
if not logger.handlers:
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    for handler in (
        logging.StreamHandler(),
        RotatingFileHandler(
            BASE_DIR / "service.log",
            maxBytes=5 * 1024 * 1024,
            backupCount=1,
            encoding="utf-8",
        ),
    ):
        handler.setLevel(logging.DEBUG)
        handler.setFormatter(formatter)
        logger.addHandler(handler)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

app = FastAPI(title="Picture Studio local service", docs_url=None, redoc_url=None)
processing_slot = asyncio.Semaphore(1)
PROCESSING_STEPS = (
    {"id": "exposure", "label": "Float32 virtual-exposure blend"},
    {"id": "denoise", "label": "NAFNet-SIDD noise cleanup"},
    {"id": "masks", "label": "Scene and skin masks"},
    {"id": "tone", "label": "LAB HDR tone mapping"},
    {"id": "color", "label": "Skin-aware color tuning"},
    {"id": "sharpen", "label": "Skin-safe detail sharpening"},
)
progress_records = {}
progress_lock = threading.Lock()
PROGRESS_RETENTION_SECONDS = 1800
MAX_PROGRESS_RECORDS = 32


def _prune_progress_records(now):
    expired = [
        request_id
        for request_id, record in progress_records.items()
        if now - record["updated_at"] > PROGRESS_RETENTION_SECONDS
    ]
    for request_id in expired:
        progress_records.pop(request_id, None)
    while len(progress_records) > MAX_PROGRESS_RECORDS:
        oldest = min(progress_records, key=lambda key: progress_records[key]["updated_at"])
        progress_records.pop(oldest, None)


def _start_progress_record(request_id):
    now = time.time()
    with progress_lock:
        _prune_progress_records(now)
        progress_records[request_id] = {
            "state": "queued",
            "updated_at": now,
            "steps": {
                step["id"]: {"label": step["label"], "status": "pending", "progress": 0.0}
                for step in PROCESSING_STEPS
            },
        }
        _prune_progress_records(now)


def _update_progress(request_id, stage=None, status=None, percent=None, state=None):
    with progress_lock:
        record = progress_records.get(request_id)
        if record is None:
            return
        if stage is not None and stage in record["steps"]:
            step = record["steps"][stage]
            step["status"] = status
            if percent is not None:
                step["progress"] = round(max(0.0, min(100.0, percent)), 1)
            elif status == "done":
                step["progress"] = 100.0
        if state is not None:
            record["state"] = state
        record["updated_at"] = time.time()


def _read_progress(request_id):
    with progress_lock:
        record = progress_records.get(request_id)
        if record is None:
            return None
        return {
            "request_id": request_id,
            "state": record["state"],
            "steps": [
                {"id": step["id"], **record["steps"][step["id"]]}
                for step in PROCESSING_STEPS
            ],
        }


@app.get("/", include_in_schema=False)
async def frontend():
    return FileResponse(FRONTEND_DIR / "index.html", media_type="text/html")


@app.get("/frontend.js", include_in_schema=False)
async def frontend_script():
    return FileResponse(FRONTEND_DIR / "frontend.js", media_type="text/javascript")


@app.get("/api/health")
async def health():
    return {"status": "ok", "processing": "on-device", "models": "bundled"}


@app.post("/api/enhance")
async def enhance(
    file: UploadFile = File(...),
    client_request_id: str | None = Header(default=None, alias="X-Request-ID"),
):
    request_id = (
        client_request_id.lower()
        if client_request_id and re.fullmatch(r"[a-fA-F0-9]{32}", client_request_id)
        else uuid.uuid4().hex
    )
    _start_progress_record(request_id)
    started_at = time.perf_counter()
    logger.info(
        "[%s] Upload started: content_type=%s",
        request_id,
        file.content_type or "unknown",
    )
    if file.content_type and not file.content_type.lower().startswith("image/"):
        await file.close()
        _update_progress(request_id, state="failed")
        logger.warning("[%s] Rejected upload with non-image content type", request_id)
        raise HTTPException(status_code=415, detail="Choose a supported image file.")

    try:
        contents = await file.read(MAX_UPLOAD_BYTES + 1)
    finally:
        await file.close()

    if len(contents) > MAX_UPLOAD_BYTES:
        _update_progress(request_id, state="failed")
        logger.warning("[%s] Rejected upload larger than %d bytes", request_id, MAX_UPLOAD_BYTES)
        raise HTTPException(status_code=413, detail="The image is too large. Choose a file under 50 MB.")

    logger.info("[%s] Upload accepted: %d bytes", request_id, len(contents))
    queued_at = time.perf_counter()
    async with processing_slot:
        wait_seconds = time.perf_counter() - queued_at
        _update_progress(request_id, state="processing")
        logger.info("[%s] Processing slot acquired after %.2f seconds", request_id, wait_seconds)
        try:
            result = await run_in_threadpool(
                enhance_image,
                contents,
                request_id,
                lambda stage, status, percent=None: _update_progress(
                    request_id,
                    stage=stage,
                    status=status,
                    percent=percent,
                ),
            )
        except UnsupportedImageError as error:
            _update_progress(request_id, state="failed")
            logger.warning("[%s] Unsupported image: %s", request_id, error)
            raise HTTPException(status_code=415, detail=str(error)) from error
        except ImageTooLargeError as error:
            _update_progress(request_id, state="failed")
            logger.warning("[%s] Image exceeds pixel limit: %s", request_id, error)
            raise HTTPException(status_code=413, detail=str(error)) from error
        except ImageModelError as error:
            _update_progress(request_id, state="failed")
            logger.exception("[%s] Bundled image model failed", request_id)
            raise HTTPException(status_code=503, detail=str(error)) from error
        except ImageProcessingError as error:
            _update_progress(request_id, state="failed")
            logger.exception("[%s] Image processing failed", request_id)
            raise HTTPException(status_code=422, detail=str(error)) from error
        except Exception as error:
            _update_progress(request_id, state="failed")
            logger.exception("[%s] Unexpected local image-processing failure", request_id)
            raise HTTPException(status_code=500, detail="The local service could not process this image.") from error

    _update_progress(request_id, state="completed")
    logger.info(
        "[%s] Completed: %dx%d, %d output bytes, mean absolute pixel change=%.3f/255, "
        "pixels changed by >2 levels=%.2f%%, elapsed=%.2fs",
        request_id,
        result.width,
        result.height,
        len(result.data),
        result.mean_abs_change,
        result.changed_pixels_percent,
        time.perf_counter() - started_at,
    )
    return Response(
        content=result.data,
        media_type="image/jpeg",
        headers={
            "Cache-Control": "no-store",
            "X-Image-Width": str(result.width),
            "X-Image-Height": str(result.height),
            "X-Max-Image-Pixels": str(MAX_IMAGE_PIXELS),
            "X-Processing-Location": "on-device",
            "X-Request-ID": request_id,
            "X-Mean-Absolute-Pixel-Change": f"{result.mean_abs_change:.3f}",
            "X-Changed-Pixels-Percent": f"{result.changed_pixels_percent:.2f}",
        },
    )


@app.get("/api/progress/{request_id}")
async def enhancement_progress(request_id: str):
    if not re.fullmatch(r"[a-fA-F0-9]{32}", request_id):
        raise HTTPException(status_code=400, detail="Invalid processing request ID.")
    progress = _read_progress(request_id.lower())
    if progress is None:
        raise HTTPException(status_code=404, detail="Processing request not found.")
    return progress
