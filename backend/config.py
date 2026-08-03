from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _positive_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as error:
        raise RuntimeError(f"{name} must be an integer") from error
    if value <= 0:
        raise RuntimeError(f"{name} must be greater than zero")
    return value


@dataclass(frozen=True, slots=True)
class Settings:
    data_dir: Path
    static_dir: Path
    max_upload_bytes: int = 50 * 1024 * 1024
    max_image_pixels: int = 50_000_000
    job_timeout_seconds: int = 600
    work_size: int = 2048
    queue_limit: int = 4
    job_ttl_seconds: int = 86_400
    allowed_origins: tuple[str, ...] = ()
    profile: str = "detail"
    repo_root: Path = Path(__file__).resolve().parents[1]
    cleanup_interval_seconds: float = 30.0

    @property
    def database_path(self) -> Path:
        return self.data_dir / "jobs.sqlite3"

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    @property
    def cli_path(self) -> Path:
        return self.repo_root / "src" / "vectorize_uploaded_map.py"

    def validate(self) -> None:
        if not 256 <= self.work_size <= 3072:
            raise RuntimeError("MAP_WORK_SIZE must be between 256 and 3072")
        if self.profile not in {"balanced", "detail"}:
            raise RuntimeError("MAP_PROFILE must be either 'balanced' or 'detail'")
        if "*" in self.allowed_origins:
            raise RuntimeError("MAP_ALLOWED_ORIGINS must list explicit origins, not '*'")
        for name, value in (
            ("MAP_MAX_UPLOAD_BYTES", self.max_upload_bytes),
            ("MAP_MAX_IMAGE_PIXELS", self.max_image_pixels),
            ("MAP_JOB_TIMEOUT_SECONDS", self.job_timeout_seconds),
            ("MAP_QUEUE_LIMIT", self.queue_limit),
            ("MAP_JOB_TTL_SECONDS", self.job_ttl_seconds),
        ):
            if value <= 0:
                raise RuntimeError(f"{name} must be greater than zero")

    @classmethod
    def from_env(cls) -> "Settings":
        repo_root = Path(__file__).resolve().parents[1]
        profile = os.getenv("MAP_PROFILE", "detail").strip().lower()
        if profile not in {"balanced", "detail"}:
            raise RuntimeError("MAP_PROFILE must be either 'balanced' or 'detail'")
        work_size = _positive_int("MAP_WORK_SIZE", 2048)
        if not 256 <= work_size <= 3072:
            raise RuntimeError("MAP_WORK_SIZE must be between 256 and 3072")
        origins = tuple(
            origin.strip().rstrip("/")
            for origin in os.getenv("MAP_ALLOWED_ORIGINS", "").split(",")
            if origin.strip()
        )
        if "*" in origins:
            raise RuntimeError("MAP_ALLOWED_ORIGINS must list explicit origins, not '*'")
        settings = cls(
            data_dir=Path(os.getenv("MAP_DATA_DIR", "/data")).expanduser().resolve(),
            static_dir=Path(
                os.getenv("MAP_STATIC_DIR", str(repo_root / "web" / "out"))
            ).expanduser().resolve(),
            max_upload_bytes=_positive_int("MAP_MAX_UPLOAD_BYTES", 50 * 1024 * 1024),
            max_image_pixels=_positive_int("MAP_MAX_IMAGE_PIXELS", 50_000_000),
            job_timeout_seconds=_positive_int("MAP_JOB_TIMEOUT_SECONDS", 600),
            work_size=work_size,
            queue_limit=_positive_int("MAP_QUEUE_LIMIT", 4),
            job_ttl_seconds=_positive_int("MAP_JOB_TTL_SECONDS", 86_400),
            allowed_origins=origins,
            profile=profile,
            repo_root=repo_root,
        )
        settings.validate()
        return settings
