from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import shutil
import signal
import stat
import sys
import time
import zipfile
from collections import deque
from contextlib import suppress
from pathlib import Path
from typing import Any

from .config import Settings
from .store import JobRecord, JobStore


LOGGER = logging.getLogger(__name__)

REQUIRED_OUTPUTS = (
    "preview.jpg",
    "clusters.png",
    "overlay.jpg",
    "vectors.svg",
    "vectors.json",
    "vectors.geojson",
    "metrics.json",
)
OPTIONAL_OUTPUTS: tuple[str, ...] = ()
ARCHIVE_NAME = "result.zip"

PUBLIC_ARTIFACTS: dict[str, tuple[str, str, bool]] = {
    "preview": ("preview.jpg", "image/jpeg", False),
    "clusters": ("clusters.png", "image/png", False),
    "overlay": ("overlay.jpg", "image/jpeg", False),
    "vectors_svg": ("vectors.svg", "image/svg+xml", True),
    "vectors_json": ("vectors.json", "application/json", False),
    "metrics_json": ("metrics.json", "application/json", False),
    "vectors_geojson": ("vectors.geojson", "application/geo+json", False),
    "package_zip": (ARCHIVE_NAME, "application/zip", True),
}

STAGE_ALIASES = {
    "queued": "queued",
    "validating": "validating",
    "segmenting": "segmenting",
    "vectorizing": "vectorizing",
    "rendering": "rendering",
    "finalizing": "finalizing",
    "completed": "finalizing",
}

STAGE_MESSAGES = {
    "queued": "Задача ожидает запуска",
    "validating": "Проверяем загруженную карту",
    "segmenting": "Выделяем цветовые области",
    "vectorizing": "Строим векторные контуры",
    "rendering": "Создаём слои предпросмотра",
    "finalizing": "Проверяем и упаковываем результат",
}


class JobManager:
    def __init__(self, settings: Settings, store: JobStore):
        self.settings = settings
        self.store = store
        self._stop = asyncio.Event()
        self._wake = asyncio.Event()
        self._worker_task: asyncio.Task[None] | None = None
        self._current_job_id: str | None = None
        self._current_process: asyncio.subprocess.Process | None = None
        self._process_lock = asyncio.Lock()

    @property
    def running(self) -> bool:
        return self._worker_task is not None and not self._worker_task.done()

    @property
    def current_job_id(self) -> str | None:
        return self._current_job_id

    async def start(self) -> None:
        if self.running:
            return
        self.settings.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.store.initialize()
        recovered = self.store.recover_incomplete()
        if recovered:
            LOGGER.info("Requeued %s interrupted map job(s)", recovered)
        await self.cleanup_expired()
        self._stop.clear()
        self._wake.set()
        self._worker_task = asyncio.create_task(self._worker_loop(), name="map-job-worker")

    async def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        async with self._process_lock:
            process = self._current_process
        if process is not None and process.returncode is None:
            await self._terminate_process_tree(process)
        task = self._worker_task
        if task is not None:
            try:
                await asyncio.wait_for(task, timeout=8.0)
            except asyncio.TimeoutError:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
        self._worker_task = None

    def notify(self) -> None:
        self._wake.set()

    async def cancel(self, job_id: str) -> JobRecord | None:
        record = self.store.cancel_job(job_id, self.settings.job_ttl_seconds)
        if record is None:
            return None
        async with self._process_lock:
            process = self._current_process if self._current_job_id == job_id else None
        if process is not None and process.returncode is None:
            await self._terminate_process_tree(process)
        self._wake.set()
        return self.store.get_job(job_id)

    async def cleanup_expired(self) -> int:
        expired = self.store.expired_terminal_jobs()
        removed: list[str] = []
        jobs_root = self.settings.jobs_dir.resolve()
        for job in expired:
            job_dir = (jobs_root / job.id).resolve()
            if job_dir.parent != jobs_root:
                LOGGER.error("Refusing to clean unexpected job path for %s", job.id)
                continue
            try:
                if job_dir.exists():
                    await asyncio.to_thread(shutil.rmtree, job_dir)
            except OSError:
                LOGGER.exception("Could not remove expired job directory %s", job.id)
                continue
            if job_dir.exists():
                LOGGER.error("Expired job directory still exists: %s", job_dir)
                continue
            removed.append(job.id)
        self.store.delete_jobs(removed)
        return len(removed)

    async def _worker_loop(self) -> None:
        next_cleanup = 0.0
        while not self._stop.is_set():
            if time.monotonic() >= next_cleanup:
                await self.cleanup_expired()
                next_cleanup = time.monotonic() + max(
                    0.1, self.settings.cleanup_interval_seconds
                )

            job = self.store.claim_next()
            if job is not None:
                await self._run_job(job)
                continue

            self._wake.clear()
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=0.5)
            except asyncio.TimeoutError:
                pass

    def _command(self, job: JobRecord, input_path: Path, output_dir: Path) -> list[str]:
        command = [
            sys.executable,
            str(self.settings.cli_path),
            "--input",
            str(input_path),
            "--output",
            str(output_dir),
            "--profile",
            self.settings.profile,
            "--work-size",
            str(self.settings.work_size),
            "--max-input-bytes",
            str(self.settings.max_upload_bytes),
            "--max-image-pixels",
            str(self.settings.max_image_pixels),
        ]
        if job.bbox is not None:
            command.extend(["--bbox-wgs84", *(format(value, ".15g") for value in job.bbox)])
        return command

    async def _run_job(self, job: JobRecord) -> None:
        current = self.store.get_job(job.id)
        if current is None or current.status == "cancelled" or self._stop.is_set():
            return
        job_dir = self.settings.jobs_dir / job.id
        input_path = job_dir / "input" / job.input_filename
        output_dir = job_dir / "output"
        output_dir.mkdir(parents=True, exist_ok=True)
        if not input_path.is_file() or not self.settings.cli_path.is_file():
            self.store.fail_job(
                job.id,
                code="processing_unavailable",
                message="Сервис обработки временно недоступен.",
                retryable=True,
                ttl_seconds=self.settings.job_ttl_seconds,
            )
            return

        environment = os.environ.copy()
        environment["PYTHONUNBUFFERED"] = "1"
        subprocess_options: dict[str, Any] = {
            "cwd": str(self.settings.repo_root),
            "env": environment,
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
        }
        if os.name == "nt":
            subprocess_options["creationflags"] = 0x00000200  # CREATE_NEW_PROCESS_GROUP
        else:
            subprocess_options["start_new_session"] = True

        try:
            process = await asyncio.create_subprocess_exec(
                *self._command(job, input_path, output_dir),
                **subprocess_options,
            )
        except (OSError, ValueError):
            LOGGER.exception("Could not start vectorization process for job %s", job.id)
            self.store.fail_job(
                job.id,
                code="processing_unavailable",
                message="Сервис обработки временно недоступен.",
                retryable=True,
                ttl_seconds=self.settings.job_ttl_seconds,
            )
            return

        async with self._process_lock:
            self._current_job_id = job.id
            self._current_process = process

        stderr_tail: deque[str] = deque(maxlen=30)
        stdout_task = asyncio.create_task(self._consume_stdout(job.id, process.stdout))
        stderr_task = asyncio.create_task(self._consume_stderr(process.stderr, stderr_tail))
        wait_task = asyncio.create_task(process.wait())
        deadline = time.monotonic() + self.settings.job_timeout_seconds
        progress_mtime: int | None = None
        stopped_for_shutdown = False
        timed_out = False
        cancelled = False
        try:
            while not wait_task.done():
                if self._stop.is_set():
                    stopped_for_shutdown = True
                    await self._terminate_process_tree(process)
                    break
                latest = self.store.get_job(job.id)
                if latest is None or latest.status == "cancelled" or latest.cancel_requested:
                    cancelled = True
                    await self._terminate_process_tree(process)
                    break
                if time.monotonic() >= deadline:
                    timed_out = True
                    await self._terminate_process_tree(process)
                    break
                progress_mtime = await self._read_progress_file(
                    job.id, output_dir / "progress.json", progress_mtime
                )
                try:
                    await asyncio.wait_for(asyncio.shield(wait_task), timeout=0.2)
                except asyncio.TimeoutError:
                    pass

            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(wait_task, timeout=3.0)
            await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
        finally:
            for task in (stdout_task, stderr_task, wait_task):
                if not task.done():
                    task.cancel()
            async with self._process_lock:
                if self._current_process is process:
                    self._current_process = None
                    self._current_job_id = None

        if stopped_for_shutdown:
            return
        if cancelled or (self.store.get_job(job.id) or job).status == "cancelled":
            return
        if timed_out:
            self.store.fail_job(
                job.id,
                code="processing_timeout",
                message="Обработка превысила допустимое время.",
                retryable=True,
                ttl_seconds=self.settings.job_ttl_seconds,
            )
            return
        if process.returncode != 0:
            if stderr_tail:
                LOGGER.warning(
                    "Vectorization job %s failed with code %s; stderr tail: %s",
                    job.id,
                    process.returncode,
                    " | ".join(stderr_tail),
                )
            self.store.fail_job(
                job.id,
                code="processing_failed",
                message="Не удалось обработать карту. Попробуйте другой скан или повторите позже.",
                retryable=False,
                ttl_seconds=self.settings.job_ttl_seconds,
            )
            return

        self.store.update_progress(
            job.id,
            stage="finalizing",
            percent=97,
            message=STAGE_MESSAGES["finalizing"],
        )
        try:
            result = await asyncio.to_thread(self._build_result, job, output_dir)
        except (OSError, ValueError, json.JSONDecodeError, zipfile.BadZipFile):
            LOGGER.exception("Output validation failed for job %s", job.id)
            self.store.fail_job(
                job.id,
                code="invalid_processing_output",
                message="Конвейер не сформировал полный набор результатов.",
                retryable=True,
                ttl_seconds=self.settings.job_ttl_seconds,
            )
            return
        self.store.complete_job(job.id, result, self.settings.job_ttl_seconds)

    async def _consume_stdout(
        self, job_id: str, stream: asyncio.StreamReader | None
    ) -> None:
        if stream is None:
            return
        while line := await stream.readline():
            if len(line) > 64 * 1024:
                continue
            try:
                payload = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if isinstance(payload, dict):
                self._apply_progress(job_id, payload)

    @staticmethod
    async def _consume_stderr(
        stream: asyncio.StreamReader | None, tail: deque[str]
    ) -> None:
        if stream is None:
            return
        while line := await stream.readline():
            tail.append(line.decode("utf-8", errors="replace").strip()[:1000])

    async def _read_progress_file(
        self, job_id: str, path: Path, previous_mtime: int | None
    ) -> int | None:
        try:
            current_mtime = path.stat().st_mtime_ns
            if current_mtime == previous_mtime or path.stat().st_size > 64 * 1024:
                return current_mtime
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                self._apply_progress(job_id, payload)
            return current_mtime
        except (FileNotFoundError, OSError, UnicodeDecodeError, json.JSONDecodeError):
            return previous_mtime

    def _apply_progress(self, job_id: str, payload: dict[str, Any]) -> None:
        raw_stage = str(payload.get("stage", "")).strip().lower()
        stage = STAGE_ALIASES.get(raw_stage)
        if stage is None:
            return
        raw_percent = payload.get("percent", payload.get("progress"))
        if not isinstance(raw_percent, (int, float)) or isinstance(raw_percent, bool):
            return
        percent = float(raw_percent)
        if 0 < percent <= 1:
            percent *= 100
        if not math.isfinite(percent):
            return
        percent = min(99.0, max(0.0, percent))
        raw_message = payload.get("message")
        message = (
            str(raw_message).strip()[:500]
            if isinstance(raw_message, str) and raw_message.strip()
            else STAGE_MESSAGES[stage]
        )
        self.store.update_progress(
            job_id, stage=stage, percent=percent, message=message
        )

    @staticmethod
    def _is_regular_output(path: Path, output_dir: Path) -> bool:
        try:
            resolved = path.resolve(strict=True)
            mode = path.lstat().st_mode
        except OSError:
            return False
        return resolved.parent == output_dir.resolve() and stat.S_ISREG(mode) and not path.is_symlink()

    def _build_result(self, job: JobRecord, output_dir: Path) -> dict[str, Any]:
        for filename in REQUIRED_OUTPUTS:
            path = output_dir / filename
            if not self._is_regular_output(path, output_dir) or path.stat().st_size <= 0:
                raise ValueError(f"Missing required output: {filename}")
        if (output_dir / "RUN_INCOMPLETE").exists():
            raise ValueError("Pipeline left an incomplete-run marker")

        metrics_path = output_dir / "metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        vectors = json.loads((output_dir / "vectors.json").read_text(encoding="utf-8"))
        geojson = json.loads((output_dir / "vectors.geojson").read_text(encoding="utf-8"))
        if not isinstance(metrics, dict) or not isinstance(vectors, dict):
            raise ValueError("JSON outputs must be objects")
        if (
            not isinstance(geojson, dict)
            or geojson.get("type") != "FeatureCollection"
            or not isinstance(geojson.get("features"), list)
        ):
            raise ValueError("GeoJSON output must be a FeatureCollection")

        archive_path = output_dir / ARCHIVE_NAME
        archive_temp = output_dir / f"{ARCHIVE_NAME}.tmp"
        archive_temp.unlink(missing_ok=True)
        with zipfile.ZipFile(
            archive_temp, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
        ) as archive:
            for filename in (*REQUIRED_OUTPUTS, *OPTIONAL_OUTPUTS):
                path = output_dir / filename
                if self._is_regular_output(path, output_dir):
                    archive.write(path, arcname=filename)
        archive_temp.replace(archive_path)

        url_prefix = f"/api/jobs/{job.id}/artifacts"
        artifacts: dict[str, str] = {}
        for public_name, (filename, _media_type, _download) in PUBLIC_ARTIFACTS.items():
            if self._is_regular_output(output_dir / filename, output_dir):
                artifacts[public_name] = f"{url_prefix}/{public_name}"

        georeferencing = metrics.get("georeferencing")
        if not isinstance(georeferencing, dict):
            georeferencing = {}
        georeferencing_status = str(
            georeferencing.get("status", "not_georeferenced")
        )
        coordinate_system = (
            "WGS 84 / OGC:CRS84 (приблизительная привязка по bbox)"
            if georeferencing_status == "user_supplied_axis_aligned_bbox"
            else "Координаты изображения (пиксели)"
        )

        summary = {
            "polygon_count": _finite_number(metrics.get("feature_count"), integer=True),
            "coverage": _finite_number(metrics.get("coverage")),
            "elapsed_seconds": _finite_number(metrics.get("elapsed_seconds")),
            "ocr_candidates": 0,
            "georeferencing_status": georeferencing_status,
            "coordinate_system": coordinate_system,
        }
        layers = [
            {
                "id": "clusters",
                "label": "Цветовая сегментация",
                "url": artifacts["clusters"],
                "description": "Автоматически найденные цветовые области.",
            },
            {
                "id": "overlay",
                "label": "Векторные границы",
                "url": artifacts["overlay"],
                "description": "Контуры кандидатов поверх подготовленного скана.",
            },
        ]
        return {
            "source_image_url": artifacts["preview"],
            "layers": layers,
            "summary": summary,
            "artifacts": artifacts,
        }

    async def _terminate_process_tree(self, process: asyncio.subprocess.Process) -> None:
        if process.returncode is not None:
            return
        try:
            if os.name == "nt":
                killer = await asyncio.create_subprocess_exec(
                    "taskkill.exe",
                    "/PID",
                    str(process.pid),
                    "/T",
                    "/F",
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                with suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(killer.wait(), timeout=3.0)
            else:
                os.killpg(process.pid, signal.SIGTERM)
        except (ProcessLookupError, OSError):
            pass
        try:
            await asyncio.wait_for(process.wait(), timeout=2.0)
        except asyncio.TimeoutError:
            try:
                if os.name == "nt":
                    process.kill()
                else:
                    os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, OSError):
                pass
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(process.wait(), timeout=2.0)


def _finite_number(value: Any, *, integer: bool = False) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    number = float(value)
    if not math.isfinite(number):
        return 0
    return int(number) if integer else number
