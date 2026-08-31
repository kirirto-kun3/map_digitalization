from __future__ import annotations

import asyncio
import html
import json
import logging
import math
import mimetypes
import shutil
import time
import uuid
import warnings
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from .config import Settings
from .manager import JobManager, PUBLIC_ARTIFACTS
from .store import JobRecord, JobStore


LOGGER = logging.getLogger(__name__)
# Debian's default MIME database does not consistently include GeoJSON.  The
# frontend ships static .geojson examples, so register the precise media type
# before StaticFiles resolves them (especially important with nosniff enabled).
mimetypes.add_type("application/geo+json", ".geojson")
UPLOAD_CONTENT_TYPES = {"image/jpeg", "image/png", "application/octet-stream", ""}
CHUNK_SIZE = 1024 * 1024
MULTIPART_OVERHEAD_BYTES = 1024 * 1024


def _error(status_code: int, code: str, message: str, *, retryable: bool = False) -> HTTPException:
    return HTTPException(
        status_code=status_code,
        detail={"code": code, "message": message, "retryable": retryable},
    )


def _job_id(value: str) -> str:
    try:
        parsed = uuid.UUID(value)
    except (ValueError, AttributeError):
        raise _error(404, "job_not_found", "Задача не найдена.") from None
    if parsed.version != 4 or str(parsed) != value.lower():
        raise _error(404, "job_not_found", "Задача не найдена.")
    return str(parsed)


def _iso(timestamp: float | None) -> str | None:
    if timestamp is None:
        return None
    return (
        datetime.fromtimestamp(timestamp, timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def _serialize_job(job: JobRecord) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": job.id,
        "status": job.status,
        "created_at": _iso(job.created_at),
        "expires_at": _iso(job.expires_at),
        "progress": {
            "stage": job.progress_stage or job.status,
            "percent": job.progress_percent if job.progress_percent is not None else 0,
            "message": job.progress_message or "",
        },
    }
    if job.status == "succeeded" and job.result is not None:
        payload["result"] = job.result
    if job.status == "failed":
        payload["error"] = {
            "code": job.error_code or "processing_failed",
            "message": job.error_message or "Не удалось обработать карту.",
            "retryable": job.error_retryable,
        }
    return payload


def _parse_bbox(value: str | None) -> tuple[float, float, float, float] | None:
    if value is None or not value.strip():
        return None
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != 4:
        raise _error(
            422,
            "invalid_bbox",
            "bbox должен содержать west,south,east,north.",
        )
    try:
        west, south, east, north = (float(part) for part in parts)
    except ValueError:
        raise _error(422, "invalid_bbox", "Все координаты bbox должны быть числами.") from None
    if not all(math.isfinite(item) for item in (west, south, east, north)):
        raise _error(422, "invalid_bbox", "Координаты bbox должны быть конечными числами.")
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise _error(
            422,
            "invalid_bbox",
            "bbox должен удовлетворять −180 ≤ west < east ≤ 180 и −90 ≤ south < north ≤ 90.",
        )
    return west, south, east, north


async def _write_upload(upload: UploadFile, target: Path, max_bytes: int) -> int:
    size = 0
    with target.open("xb") as handle:
        while chunk := await upload.read(CHUNK_SIZE):
            size += len(chunk)
            if size > max_bytes:
                raise _error(
                    status.HTTP_413_CONTENT_TOO_LARGE,
                    "file_too_large",
                    f"Максимальный размер файла — {max_bytes} байт.",
                )
            handle.write(chunk)
    if size == 0:
        raise _error(422, "image_decode_failed", "Загруженный файл пуст.")
    return size


def _validate_image(path: Path, declared_type: str, max_pixels: int) -> str:
    with path.open("rb") as handle:
        header = handle.read(16)
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        expected_format, extension, media_type = "PNG", ".png", "image/png"
    elif header.startswith(b"\xff\xd8\xff"):
        expected_format, extension, media_type = "JPEG", ".jpg", "image/jpeg"
    else:
        raise _error(415, "unsupported_type", "Поддерживаются только изображения JPEG и PNG.")
    if declared_type in {"image/jpeg", "image/png"} and declared_type != media_type:
        raise _error(415, "unsupported_type", "Тип содержимого файла не совпадает с изображением.")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as image:
                if image.format != expected_format:
                    raise _error(415, "unsupported_type", "Поддерживаются только изображения JPEG и PNG.")
                width, height = image.size
                if width * height > max_pixels:
                    raise _error(
                        413,
                        "image_too_large",
                        f"Изображение превышает ограничение {max_pixels} пикселей.",
                    )
                if width < 64 or height < 64:
                    raise _error(422, "image_too_small", "Минимальный размер изображения — 64 × 64 пикселя.")
                if max(width, height) / min(width, height) > 10:
                    raise _error(422, "invalid_image_dimensions", "Соотношение сторон не должно превышать 10:1.")
                image.load()
    except HTTPException:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise _error(413, "image_too_large", "Изображение содержит слишком много пикселей.") from None
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        raise _error(422, "image_decode_failed", "Не удалось декодировать изображение.") from None
    return extension


def _safe_original_name(name: str | None) -> str:
    candidate = Path((name or "map").replace("\x00", "")).name.strip()
    return (candidate or "map")[:255]


def _geojson_viewer(path: Path) -> HTMLResponse:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("GeoJSON viewer requires an object")
    features = payload.get("features")
    if payload.get("type") != "FeatureCollection" or not isinstance(features, list):
        raise ValueError("GeoJSON viewer requires a FeatureCollection")
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    crs = metadata.get("crs")
    crs_label = crs if isinstance(crs, str) and crs else "не задана"
    bbox = payload.get("bbox")
    bbox_label = json.dumps(bbox, ensure_ascii=False) if isinstance(bbox, list) else "не указан"
    first_feature = features[0] if features else {"message": "В слое нет объектов"}
    preview = json.dumps(first_feature, ensure_ascii=False, indent=2)
    if len(preview) > 14_000:
        preview = f"{preview[:14_000]}\n… фрагмент сокращён …"
    document = f"""<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Проверка GeoJSON</title>
  <style>
    :root {{ color-scheme: light; font-family: Inter, system-ui, sans-serif; }}
    body {{ background:#f5f1e5; color:#162a23; margin:0; padding:32px 18px; }}
    main {{ margin:auto; max-width:980px; }}
    .status {{ color:#6b5a19; font-size:12px; font-weight:800; letter-spacing:.08em; text-transform:uppercase; }}
    h1 {{ font-family:Georgia,serif; font-size:clamp(32px,6vw,64px); font-weight:400; margin:10px 0 12px; }}
    .lead {{ color:#51625b; font-size:16px; line-height:1.6; max-width:760px; }}
    .facts {{ display:grid; gap:10px; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); margin:26px 0; }}
    .fact, pre {{ background:#fffdf8; border:1px solid rgba(22,42,35,.15); border-radius:16px; }}
    .fact {{ padding:16px; }}
    .fact span {{ color:#6b7772; display:block; font-size:11px; margin-bottom:7px; text-transform:uppercase; }}
    .fact strong {{ overflow-wrap:anywhere; }}
    a {{ background:#162a23; border-radius:999px; color:white; display:inline-block; font-weight:800; padding:13px 18px; text-decoration:none; }}
    h2 {{ font-family:Georgia,serif; font-size:28px; font-weight:400; margin-top:34px; }}
    pre {{ font:12px/1.55 ui-monospace,SFMono-Regular,Consolas,monospace; max-height:480px; overflow:auto; padding:18px; white-space:pre-wrap; }}
  </style>
</head>
<body>
  <main>
    <div class="status">Файл разобран успешно</div>
    <h1>GeoJSON готов к проверке</h1>
    <p class="lead">Это валидная коллекция объектов. Скачайте файл и откройте его в QGIS. Если CRS локальная пиксельная, слой ещё не имеет географической привязки.</p>
    <div class="facts">
      <div class="fact"><span>Тип</span><strong>FeatureCollection</strong></div>
      <div class="fact"><span>Объекты</span><strong>{len(features)}</strong></div>
      <div class="fact"><span>CRS</span><strong>{html.escape(crs_label)}</strong></div>
      <div class="fact"><span>BBOX</span><strong>{html.escape(bbox_label)}</strong></div>
    </div>
    <a href="?download=1">Скачать GeoJSON для QGIS</a>
    <h2>Первый объект</h2>
    <pre>{html.escape(preview)}</pre>
  </main>
</body>
</html>"""
    return HTMLResponse(
        document,
        headers={
            "Cache-Control": "no-store",
            "Content-Security-Policy": (
                "default-src 'none'; style-src 'unsafe-inline'; "
                "base-uri 'none'; frame-ancestors 'self'"
            ),
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
        },
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    current_settings = settings or Settings.from_env()
    current_settings.validate()
    store = JobStore(current_settings.database_path)
    manager = JobManager(current_settings, store)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        current_settings.data_dir.mkdir(parents=True, exist_ok=True)
        current_settings.jobs_dir.mkdir(parents=True, exist_ok=True)
        await manager.start()
        application.state.job_store = store
        application.state.job_manager = manager
        try:
            yield
        finally:
            await manager.stop()

    application = FastAPI(
        title="Map Digitalization API",
        version="1.0.0",
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
    )
    application.state.settings = current_settings
    application.state.job_store = store
    application.state.job_manager = manager

    # GeoJSON is highly compressible and uploaded-map layers commonly span
    # several megabytes.  Compress JSON/SVG/static text while Starlette keeps
    # already-compressed images and ZIP artifacts excluded by default.
    application.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=5)

    if current_settings.allowed_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=list(current_settings.allowed_origins),
            allow_credentials=False,
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["Content-Type"],
            max_age=600,
        )

    @application.middleware("http")
    async def security_headers(request: Request, call_next):  # type: ignore[no-untyped-def]
        if request.method == "POST" and request.url.path == "/api/jobs":
            content_length = request.headers.get("content-length")
            if content_length:
                try:
                    declared_body_size = int(content_length)
                except ValueError:
                    declared_body_size = -1
                if declared_body_size < 0:
                    return JSONResponse(
                        status_code=400,
                        content={
                            "detail": {
                                "code": "invalid_request",
                                "message": "Некорректный Content-Length.",
                                "retryable": False,
                            }
                        },
                        headers={
                            "X-Content-Type-Options": "nosniff",
                            "Cache-Control": "no-store",
                        },
                    )
                if declared_body_size > (
                    current_settings.max_upload_bytes + MULTIPART_OVERHEAD_BYTES
                ):
                    return JSONResponse(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        content={
                            "detail": {
                                "code": "file_too_large",
                                "message": (
                                    "Тело запроса превышает допустимый размер. "
                                    "Уменьшите файл и повторите попытку."
                                ),
                                "retryable": False,
                            }
                        },
                        headers={
                            "X-Content-Type-Options": "nosniff",
                            "Cache-Control": "no-store",
                        },
                    )
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        if request.url.path.startswith("/api/") or request.url.path == "/healthz":
            response.headers["Cache-Control"] = "no-store"
        return response

    @application.exception_handler(RequestValidationError)
    async def validation_error(_request: Request, _error: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "detail": {
                    "code": "invalid_request",
                    "message": "Проверьте поля запроса.",
                    "retryable": False,
                }
            },
        )

    @application.exception_handler(Exception)
    async def unexpected_error(_request: Request, error: Exception) -> JSONResponse:
        LOGGER.exception("Unhandled API error", exc_info=error)
        return JSONResponse(
            status_code=500,
            content={
                "detail": {
                    "code": "internal_error",
                    "message": "Внутренняя ошибка сервиса.",
                    "retryable": True,
                }
            },
        )

    @application.get("/healthz")
    async def health() -> JSONResponse:
        counts = store.status_counts()
        running = manager.running
        return JSONResponse(
            status_code=200 if running else 503,
            content={
                "status": "ok" if running else "unhealthy",
                "worker": "running" if running else "stopped",
                "active_jobs": sum(
                    counts.get(name, 0)
                    for name in (
                        "queued",
                        "validating",
                        "segmenting",
                        "vectorizing",
                        "rendering",
                        "finalizing",
                    )
                ),
            },
        )

    @application.post("/api/jobs", status_code=status.HTTP_202_ACCEPTED)
    async def create_job(
        file: UploadFile = File(...),
        bbox: str | None = Form(default=None),
    ) -> JSONResponse:
        parsed_bbox = _parse_bbox(bbox)
        declared_type = (file.content_type or "").lower().split(";", 1)[0].strip()
        if declared_type not in UPLOAD_CONTENT_TYPES:
            raise _error(415, "unsupported_type", "Поддерживаются только изображения JPEG и PNG.")
        if store.active_count() >= current_settings.queue_limit:
            raise _error(
                429,
                "rate_limited",
                "Очередь обработки заполнена. Повторите попытку позже.",
                retryable=True,
            )

        identifier = str(uuid.uuid4())
        job_dir = current_settings.jobs_dir / identifier
        input_dir = job_dir / "input"
        partial_path = input_dir / "upload.part"
        try:
            input_dir.mkdir(parents=True, exist_ok=False)
            await _write_upload(file, partial_path, current_settings.max_upload_bytes)
            extension = await asyncio.to_thread(
                _validate_image,
                partial_path,
                declared_type,
                current_settings.max_image_pixels,
            )
            input_filename = f"source{extension}"
            partial_path.replace(input_dir / input_filename)
            record = store.create_job(
                job_id=identifier,
                input_filename=input_filename,
                original_name=_safe_original_name(file.filename),
                bbox=parsed_bbox,
                ttl_seconds=current_settings.job_ttl_seconds,
                queue_limit=current_settings.queue_limit,
            )
            if record is None:
                raise _error(
                    429,
                    "rate_limited",
                    "Очередь обработки заполнена. Повторите попытку позже.",
                    retryable=True,
                )
        except Exception:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise
        finally:
            await file.close()
        manager.notify()
        return JSONResponse(status_code=202, content=_serialize_job(record))

    @application.get("/api/jobs/{job_id}")
    async def get_job(job_id: str) -> dict[str, Any]:
        record = store.get_job(_job_id(job_id))
        if record is None:
            raise _error(404, "job_not_found", "Задача не найдена.")
        return _serialize_job(record)

    @application.delete("/api/jobs/{job_id}")
    async def cancel_job(job_id: str) -> dict[str, Any]:
        record = await manager.cancel(_job_id(job_id))
        if record is None:
            raise _error(404, "job_not_found", "Задача не найдена.")
        return _serialize_job(record)

    @application.get("/api/jobs/{job_id}/artifacts/{artifact_name}")
    async def artifact(
        job_id: str, artifact_name: str, download: bool = False, view: bool = False
    ) -> Response:
        identifier = _job_id(job_id)
        record = store.get_job(identifier)
        if record is None:
            raise _error(404, "job_not_found", "Задача не найдена.")
        if record.status != "succeeded":
            raise _error(409, "job_not_ready", "Результат задачи ещё не готов.", retryable=True)
        specification = PUBLIC_ARTIFACTS.get(artifact_name)
        if specification is None:
            raise _error(404, "artifact_not_found", "Артефакт не найден.")
        filename, media_type, force_download = specification
        output_root = (current_settings.jobs_dir / identifier / "output").resolve()
        path = (output_root / filename).resolve()
        if path.parent != output_root or not path.is_file() or path.is_symlink():
            raise _error(404, "artifact_not_found", "Артефакт не найден.")
        if view:
            if artifact_name != "vectors_geojson":
                raise _error(404, "artifact_not_found", "Просмотр для этого файла недоступен.")
            return await asyncio.to_thread(_geojson_viewer, path)
        disposition = "attachment" if force_download or download else "inline"
        return FileResponse(
            path,
            media_type=media_type,
            filename=filename,
            content_disposition_type=disposition,
            headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"},
        )

    # Mounted last so /api/* and /healthz always win over the static frontend.
    if current_settings.static_dir.is_dir():
        application.mount(
            "/", StaticFiles(directory=current_settings.static_dir, html=True), name="frontend"
        )

    return application


app = create_app()
