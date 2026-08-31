from __future__ import annotations

import io
import json
import textwrap
import time
import uuid
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from backend.app import create_app
from backend.config import Settings
from backend.manager import JobManager
from backend.store import JobStore


FAKE_CLI = r'''
import argparse
import json
import time
from pathlib import Path
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--profile", required=True)
parser.add_argument("--work-size", required=True, type=int)
parser.add_argument("--max-input-bytes")
parser.add_argument("--max-image-pixels")
parser.add_argument("--bbox-wgs84", nargs=4, type=float)
args = parser.parse_args()
output = Path(args.output)
output.mkdir(parents=True, exist_ok=True)
print(json.dumps({"event":"progress","stage":"validating","progress":5}), flush=True)
if __MODE__ == "slow":
    print(json.dumps({"event":"progress","stage":"segmenting","progress":20}), flush=True)
    time.sleep(30)
source = Image.open(args.input).convert("RGB")
source.thumbnail((args.work_size, args.work_size))
print(json.dumps({"event":"progress","stage":"segmenting","progress":20}), flush=True)
source.save(output / "preview.jpg", quality=90)
source.save(output / "clusters.png")
print(json.dumps({"event":"progress","stage":"vectorizing","progress":62}), flush=True)
source.save(output / "overlay.jpg", quality=90)
(output / "vectors.svg").write_text("<svg xmlns='http://www.w3.org/2000/svg'></svg>", encoding="utf-8")
(output / "vectors.json").write_text(json.dumps({"type":"ImageSpaceFeatureCollection","features":[]}), encoding="utf-8")
(output / "vectors.geojson").write_text(json.dumps({
    "type":"FeatureCollection",
    "metadata": {"crs": "OGC:CRS84" if args.bbox_wgs84 else None},
    "features":[]
}), encoding="utf-8")
status = "user_supplied_axis_aligned_bbox" if args.bbox_wgs84 else "not_georeferenced"
(output / "metrics.json").write_text(json.dumps({
    "feature_count": 17,
    "coverage": 0.875,
    "elapsed_seconds": 1.25,
    "georeferencing": {"status": status},
    "received_profile": args.profile,
    "received_bbox": args.bbox_wgs84,
}), encoding="utf-8")
print(json.dumps({"event":"progress","stage":"rendering","progress":82}), flush=True)
print(json.dumps({"event":"progress","stage":"finalizing","progress":95}), flush=True)
'''


def image_bytes(*, image_format: str = "JPEG", size: tuple[int, int] = (96, 80)) -> bytes:
    output = io.BytesIO()
    Image.new("RGB", size, (187, 155, 112)).save(output, format=image_format)
    return output.getvalue()


def make_settings(
    temporary_path: Path,
    *,
    mode: str = "success",
    timeout: int = 10,
    max_upload_bytes: int = 2_000_000,
    max_pixels: int = 1_000_000,
    queue_limit: int = 4,
    ttl: int = 60,
) -> Settings:
    repository = temporary_path / "repo"
    source = repository / "src"
    source.mkdir(parents=True)
    script = textwrap.dedent(FAKE_CLI).replace("__MODE__", repr(mode))
    (source / "vectorize_uploaded_map.py").write_text(script, encoding="utf-8")
    static = temporary_path / "static"
    static.mkdir()
    (static / "index.html").write_text("<!doctype html><title>Map demo</title>", encoding="utf-8")
    return Settings(
        data_dir=temporary_path / "data",
        static_dir=static,
        max_upload_bytes=max_upload_bytes,
        max_image_pixels=max_pixels,
        job_timeout_seconds=timeout,
        work_size=512,
        queue_limit=queue_limit,
        job_ttl_seconds=ttl,
        allowed_origins=("http://localhost:3000",),
        profile="detail",
        repo_root=repository,
        cleanup_interval_seconds=0.1,
    )


def wait_for_terminal(client: TestClient, job_id: str, timeout: float = 12) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"/api/jobs/{job_id}")
        assert response.status_code == 200
        payload = response.json()
        if payload["status"] in {"succeeded", "failed", "cancelled"}:
            return payload
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not finish")


def test_successful_upload_job_manifest_artifacts_and_static(tmp_path: Path) -> None:
    app = create_app(make_settings(tmp_path))
    with TestClient(app) as client:
        health = client.get("/healthz")
        assert health.status_code == 200
        assert health.json() == {"status": "ok", "worker": "running", "active_jobs": 0}
        assert health.headers["cache-control"] == "no-store"

        created = client.post(
            "/api/jobs",
            files={"file": ("map.jpg", image_bytes(), "image/jpeg")},
            data={"bbox": "66,44,72,48"},
        )
        assert created.status_code == 202
        assert created.headers["x-content-type-options"] == "nosniff"
        job_id = created.json()["id"]
        assert uuid.UUID(job_id).version == 4
        assert created.json()["status"] == "queued"

        completed = wait_for_terminal(client, job_id)
        assert completed["status"] == "succeeded"
        result = completed["result"]
        assert [layer["id"] for layer in result["layers"]] == ["clusters", "overlay"]
        assert result["source_image_url"].endswith("/artifacts/preview")
        assert result["summary"] == {
            "polygon_count": 17,
            "coverage": 0.875,
            "elapsed_seconds": 1.25,
            "ocr_candidates": 0,
            "georeferencing_status": "user_supplied_axis_aligned_bbox",
            "coordinate_system": "WGS 84 / OGC:CRS84 (приблизительная привязка по bbox)",
        }
        assert set(result["artifacts"]) == {
            "preview",
            "clusters",
            "overlay",
            "vectors_svg",
            "vectors_json",
            "metrics_json",
            "vectors_geojson",
            "package_zip",
        }

        preview = client.get(result["artifacts"]["preview"])
        assert preview.status_code == 200
        assert preview.headers["content-type"].startswith("image/jpeg")
        assert preview.headers["content-disposition"].startswith("inline")
        assert preview.headers["x-content-type-options"] == "nosniff"
        preview_download = client.get(f'{result["artifacts"]["preview"]}?download=1')
        assert preview_download.status_code == 200
        assert preview_download.headers["content-disposition"].startswith("attachment")
        vector = client.get(result["artifacts"]["vectors_svg"])
        assert vector.status_code == 200
        assert vector.headers["content-disposition"].startswith("attachment")
        geojson = client.get(result["artifacts"]["vectors_geojson"])
        assert geojson.status_code == 200
        assert geojson.headers["content-type"].startswith("application/geo+json")
        assert geojson.headers["content-disposition"].startswith("inline")
        assert geojson.json()["type"] == "FeatureCollection"
        geojson_download = client.get(f'{result["artifacts"]["vectors_geojson"]}?download=1')
        assert geojson_download.headers["content-type"].startswith("application/geo+json")
        assert geojson_download.headers["content-disposition"].startswith("attachment")
        viewer = client.get(f'{result["artifacts"]["vectors_geojson"]}?view=1')
        assert viewer.status_code == 200
        assert viewer.headers["content-type"].startswith("text/html")
        assert viewer.headers["content-security-policy"].startswith("default-src 'none'")
        assert "GeoJSON готов к проверке" in viewer.text
        assert "FeatureCollection" in viewer.text
        assert '?download=1' in viewer.text
        package = client.get(result["artifacts"]["package_zip"])
        assert package.status_code == 200
        assert package.content.startswith(b"PK")

        metrics = json.loads(
            (tmp_path / "data" / "jobs" / job_id / "output" / "metrics.json").read_text(
                encoding="utf-8"
            )
        )
        assert metrics["received_profile"] == "detail"
        assert metrics["received_bbox"] == [66.0, 44.0, 72.0, 48.0]

        assert client.get(f"/api/jobs/{job_id}/artifacts/not-whitelisted").status_code == 404
        static = client.get("/")
        assert static.status_code == 200
        assert "Map demo" in static.text
        assert "no-store" not in static.headers.get("cache-control", "")


def test_successful_job_without_bbox_still_returns_gis_readable_geojson(tmp_path: Path) -> None:
    app = create_app(make_settings(tmp_path))
    with TestClient(app) as client:
        created = client.post(
            "/api/jobs",
            files={"file": ("map.png", image_bytes(image_format="PNG"), "image/png")},
        )
        assert created.status_code == 202
        completed = wait_for_terminal(client, created.json()["id"])
        assert completed["status"] == "succeeded"
        result = completed["result"]
        assert result["summary"]["georeferencing_status"] == "not_georeferenced"
        assert result["summary"]["coordinate_system"] == "Координаты изображения (пиксели)"
        response = client.get(result["artifacts"]["vectors_geojson"])
        assert response.status_code == 200
        assert response.json() == {
            "type": "FeatureCollection",
            "metadata": {"crs": None},
            "features": [],
        }


def test_static_geojson_uses_geojson_media_type_and_remains_parseable(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    payload = {
        "type": "FeatureCollection",
        "metadata": {"compression_probe": "x" * 2048},
        "features": [],
    }
    (settings.static_dir / "sample.geojson").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    app = create_app(settings)
    with TestClient(app) as client:
        response = client.get("/sample.geojson")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("application/geo+json")
        assert response.headers["content-encoding"] == "gzip"
        assert response.json() == payload


def test_declared_oversize_body_is_rejected_before_multipart_parsing(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    app = create_app(settings)
    with TestClient(app) as client:
        response = client.post(
            "/api/jobs",
            content=b"not-a-multipart-body",
            headers={
                "Content-Type": "multipart/form-data; boundary=missing",
                "Content-Length": str(settings.max_upload_bytes + 1024 * 1024 + 1),
            },
        )
        assert response.status_code == 413
        assert response.json()["detail"]["code"] == "file_too_large"
        assert response.headers["cache-control"] == "no-store"


def test_upload_validation_rejects_bad_bbox_magic_decode_size_and_pixels(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, max_upload_bytes=2000, max_pixels=9000)
    app = create_app(settings)
    with TestClient(app) as client:
        bad_bbox = client.post(
            "/api/jobs",
            files={"file": ("map.jpg", image_bytes(), "image/jpeg")},
            data={"bbox": "nan,44,72,48"},
        )
        assert bad_bbox.status_code == 422
        assert bad_bbox.json()["detail"]["code"] == "invalid_bbox"

        bad_magic = client.post(
            "/api/jobs",
            files={"file": ("map.jpg", b"not an image", "image/jpeg")},
        )
        assert bad_magic.status_code == 415
        assert bad_magic.json()["detail"]["code"] == "unsupported_type"

        truncated = client.post(
            "/api/jobs",
            files={"file": ("map.jpg", b"\xff\xd8\xff" + b"broken", "image/jpeg")},
        )
        assert truncated.status_code == 422
        assert truncated.json()["detail"]["code"] == "image_decode_failed"

        oversized = client.post(
            "/api/jobs",
            files={"file": ("map.png", b"\x89PNG\r\n\x1a\n" + b"x" * 3000, "image/png")},
        )
        assert oversized.status_code == 413
        assert oversized.json()["detail"]["code"] == "file_too_large"

        too_many_pixels = client.post(
            "/api/jobs",
            files={"file": ("map.png", image_bytes(image_format="PNG", size=(100, 100)), "image/png")},
        )
        assert too_many_pixels.status_code == 413
        assert too_many_pixels.json()["detail"]["code"] == "image_too_large"

    assert not any((tmp_path / "data" / "jobs").iterdir())


def test_cancel_running_job_terminates_process_tree(tmp_path: Path) -> None:
    app = create_app(make_settings(tmp_path, mode="slow", timeout=20))
    with TestClient(app) as client:
        response = client.post(
            "/api/jobs", files={"file": ("map.jpg", image_bytes(), "image/jpeg")}
        )
        job_id = response.json()["id"]
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            current = client.get(f"/api/jobs/{job_id}").json()
            if current["status"] != "queued":
                break
            time.sleep(0.05)
        cancelled = client.delete(f"/api/jobs/{job_id}")
        assert cancelled.status_code == 200
        assert cancelled.json()["status"] == "cancelled"
        assert wait_for_terminal(client, job_id)["status"] == "cancelled"


def test_job_timeout_is_generic_and_does_not_expose_traceback(tmp_path: Path) -> None:
    app = create_app(make_settings(tmp_path, mode="slow", timeout=1))
    with TestClient(app) as client:
        created = client.post(
            "/api/jobs", files={"file": ("map.jpg", image_bytes(), "image/jpeg")}
        )
        failed = wait_for_terminal(client, created.json()["id"], timeout=8)
        assert failed["status"] == "failed"
        assert failed["error"]["code"] == "processing_timeout"
        assert "Traceback" not in json.dumps(failed)
        assert "result" not in failed


def test_artifacts_are_unavailable_until_success_and_ids_do_not_traverse(tmp_path: Path) -> None:
    app = create_app(make_settings(tmp_path, mode="slow", timeout=20))
    with TestClient(app) as client:
        created = client.post(
            "/api/jobs", files={"file": ("map.jpg", image_bytes(), "image/jpeg")}
        )
        job_id = created.json()["id"]
        assert client.get(f"/api/jobs/{job_id}/artifacts/preview").status_code == 409
        assert client.get("/api/jobs/not-a-uuid").status_code == 404
        assert client.get("/api/jobs/..%2F..%2Fetc%2Fpasswd").status_code in {404, 405}
        client.delete(f"/api/jobs/{job_id}")


def test_restart_recovery_and_ttl_cleanup_are_durable(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, ttl=1)
    settings.jobs_dir.mkdir(parents=True)
    store = JobStore(settings.database_path)
    store.initialize()
    first_id = str(uuid.uuid4())
    first_dir = settings.jobs_dir / first_id / "input"
    first_dir.mkdir(parents=True)
    (first_dir / "source.jpg").write_bytes(image_bytes())
    assert store.create_job(
        job_id=first_id,
        input_filename="source.jpg",
        original_name="map.jpg",
        bbox=None,
        ttl_seconds=60,
    ) is not None
    assert store.claim_next().status == "validating"  # type: ignore[union-attr]
    assert store.recover_incomplete() == 1
    assert store.get_job(first_id).status == "queued"  # type: ignore[union-attr]

    store.cancel_job(first_id, ttl_seconds=0)
    manager = JobManager(settings, store)
    assert _run(manager.cleanup_expired()) == 1
    assert store.get_job(first_id) is None
    assert not (settings.jobs_dir / first_id).exists()


def test_health_is_503_if_worker_stops(tmp_path: Path) -> None:
    app = create_app(make_settings(tmp_path))
    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200
        assert client.portal is not None
        client.portal.call(app.state.job_manager.stop)
        response = client.get("/healthz")
        assert response.status_code == 503
        assert response.json()["status"] == "unhealthy"


def _run(coroutine):  # type: ignore[no-untyped-def]
    import asyncio

    return asyncio.run(coroutine)
