from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw
from shapely.geometry import shape

from src.vectorize_uploaded_map import (
    effective_profile,
    load_image,
    resize_for_work,
    validate_bbox,
)


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "src" / "vectorize_uploaded_map.py"
STABLE_ARTIFACTS = {
    "preview.jpg",
    "clusters.png",
    "overlay.jpg",
    "vectors.svg",
    "vectors.json",
    "vectors.geojson",
}


def make_synthetic_map(path: Path) -> None:
    image = Image.new("RGB", (360, 216), "#e9dfbd")
    draw = ImageDraw.Draw(image)
    draw.rectangle((2, 2, 357, 213), outline="#242424", width=3)
    draw.polygon([(8, 8), (178, 8), (148, 108), (8, 94)], fill="#e8b783")
    draw.polygon([(178, 8), (351, 8), (351, 116), (148, 108)], fill="#96c99a")
    draw.polygon([(8, 94), (148, 108), (198, 208), (8, 208)], fill="#adc9e8")
    draw.polygon([(148, 108), (351, 116), (351, 208), (198, 208)], fill="#d5a6cf")
    draw.line((12, 172, 344, 64), fill="#a52626", width=3)
    draw.ellipse((128, 70, 216, 148), outline="#303030", width=2)
    image.save(path, format="PNG")


def run_cli(input_path: Path, output: Path, *extra: str) -> list[dict[str, object]]:
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--input",
            str(input_path),
            "--output",
            str(output),
            "--work-size",
            "256",
            *extra,
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return [json.loads(line) for line in result.stdout.splitlines() if line.strip()]


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_bbox_validation_is_strict_and_does_not_invent_a_crs() -> None:
    assert validate_bbox(None) is None
    assert validate_bbox([66, 44, 72, 48]) == (66.0, 44.0, 72.0, 48.0)
    for invalid in (
        [72, 44, 66, 48],
        [66, 48, 72, 44],
        [-181, 44, 72, 48],
        [66, 44, 181, 48],
        [66, 44, float("nan"), 48],
    ):
        with pytest.raises(ValueError):
            validate_bbox(invalid)


def test_resize_preserves_aspect_ratio_without_upscaling() -> None:
    wide = np.zeros((120, 300, 3), dtype=np.uint8)
    resized, scale = resize_for_work(wide, 256)
    assert resized.shape[:2] == (102, 256)
    assert scale == pytest.approx(256 / 300)
    small = np.zeros((100, 160, 3), dtype=np.uint8)
    unchanged, small_scale = resize_for_work(small, 256)
    assert unchanged.shape == small.shape
    assert small_scale == 1.0


def test_detail_profile_is_explicitly_more_detailed_not_more_accurate() -> None:
    balanced = effective_profile("balanced", 3072, 2048)
    detail = effective_profile("detail", 3072, 2048)
    assert detail["min_area"] < balanced["min_area"]
    assert detail["simplify"] < balanced["simplify"]
    assert "not measured geological accuracy" in detail["interpretation"]


def test_loader_enforces_format_byte_pixel_limits_and_exif(tmp_path: Path) -> None:
    invalid = tmp_path / "invalid.jpg"
    invalid.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="valid JPEG or PNG"):
        load_image(invalid, 1024, 10_000)

    image_path = tmp_path / "rotated.jpg"
    image = Image.new("RGB", (96, 64), "red")
    exif = Image.Exif()
    exif[274] = 6
    image.save(image_path, format="JPEG", exif=exif)
    loaded, metadata = load_image(image_path, 1024 * 1024, 10_000)
    assert loaded.shape[:2] == (96, 64)
    assert (metadata["width"], metadata["height"]) == (64, 96)
    with pytest.raises(ValueError, match="decoded pixels"):
        load_image(image_path, 1024 * 1024, 100)
    with pytest.raises(ValueError, match="exceeds"):
        load_image(image_path, 8, 10_000)

    tiny_path = tmp_path / "tiny.png"
    Image.new("RGB", (32, 32), "white").save(tiny_path)
    with pytest.raises(ValueError, match="64 x 64"):
        load_image(tiny_path, 1024 * 1024, 10_000)
    strip_path = tmp_path / "strip.png"
    Image.new("RGB", (704, 64), "white").save(strip_path)
    with pytest.raises(ValueError, match="10:1"):
        load_image(strip_path, 1024 * 1024, 100_000)


def test_cli_writes_image_space_result_and_progress_protocol(tmp_path: Path) -> None:
    source = tmp_path / "map.png"
    make_synthetic_map(source)
    output = tmp_path / "result"
    events = run_cli(source, output, "--profile", "balanced")

    assert [(event["stage"], event["progress"]) for event in events] == [
        ("validating", 5),
        ("segmenting", 20),
        ("vectorizing", 62),
        ("rendering", 82),
        ("finalizing", 95),
        ("completed", 100),
    ]
    assert all(event["event"] == "progress" for event in events)
    assert not (output / "RUN_INCOMPLETE").exists()
    assert STABLE_ARTIFACTS | {"metrics.json"} == {path.name for path in output.iterdir()}

    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["coordinate_space"] == "image_pixels_top_left"
    assert metrics["georeferencing"] == {"status": "not_georeferenced", "crs": None}
    assert metrics["working_image"]["width"] == 256
    assert metrics["working_image"]["height"] == 154
    assert metrics["working_image"]["aspect_ratio_preserved"] is True
    assert metrics["feature_count"] > 0
    assert 0.0 < metrics["coverage"] <= 1.0
    for name in STABLE_ARTIFACTS:
        assert metrics["artifacts"][name]["sha256"] == file_sha(output / name)

    vectors = json.loads((output / "vectors.json").read_text(encoding="utf-8"))
    coordinate_space = vectors["coordinate_space"]
    assert coordinate_space["kind"] == "image_pixels"
    assert coordinate_space["origin"] == "top_left"
    assert coordinate_space["crs"] is None
    for feature in vectors["features"]:
        min_x, min_y, max_x, max_y = shape(feature["geometry"]).bounds
        assert 0 <= min_x <= max_x <= 255
        assert 0 <= min_y <= max_y <= 153

    geojson = json.loads((output / "vectors.geojson").read_text(encoding="utf-8"))
    assert geojson["type"] == "FeatureCollection"
    assert geojson["bbox"] == [0.0, 0.0, 255.0, 153.0]
    assert geojson["crs"]["type"] == "name"
    assert geojson["crs"]["properties"]["name"].startswith('LOCAL_CS["Image pixels"')
    assert geojson["metadata"]["crs"] == geojson["crs"]["properties"]["name"]
    assert geojson["metadata"]["coordinate_space"] == "image_pixels_bottom_left"
    assert geojson["metadata"]["georeferencing"] == "not_georeferenced"
    assert len(geojson["features"]) == metrics["feature_count"]
    for feature in geojson["features"]:
        geometry = shape(feature["geometry"])
        assert geometry.is_valid
        min_x, min_y, max_x, max_y = geometry.bounds
        assert 0 <= min_x <= max_x <= 255
        assert 0 <= min_y <= max_y <= 153
    svg = (output / "vectors.svg").read_text(encoding="utf-8")
    assert 'viewBox="0 0 256 154"' in svg


def test_cli_leaves_failure_sentinel_and_no_metrics_for_bad_input(tmp_path: Path) -> None:
    source = tmp_path / "bad.png"
    source.write_bytes(b"not a png")
    output = tmp_path / "failed"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--input", str(source), "--output", str(output)],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0
    assert (output / "RUN_INCOMPLETE").is_file()
    assert not (output / "metrics.json").exists()


def test_cli_exports_wgs84_geojson_for_explicit_bbox_and_is_deterministic(tmp_path: Path) -> None:
    source = tmp_path / "map.png"
    make_synthetic_map(source)
    first = tmp_path / "first"
    second = tmp_path / "second"
    bbox_args = ("--profile", "detail", "--bbox-wgs84", "66", "44", "72", "48")
    run_cli(source, first, *bbox_args)
    run_cli(source, second, *bbox_args)

    metrics = json.loads((first / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["profile"]["name"] == "detail"
    assert metrics["coordinate_space"] == "wgs84_bbox_and_image_pixels"
    assert metrics["bbox_wgs84"] == [66.0, 44.0, 72.0, 48.0]
    assert metrics["georeferencing"]["accuracy_measured"] is False

    geojson = json.loads((first / "vectors.geojson").read_text(encoding="utf-8"))
    assert geojson["type"] == "FeatureCollection"
    assert geojson["bbox"] == [66.0, 44.0, 72.0, 48.0]
    assert geojson["metadata"]["crs"] == "OGC:CRS84"
    assert len(geojson["features"]) == metrics["feature_count"]
    for feature in geojson["features"]:
        geometry = shape(feature["geometry"])
        assert geometry.is_valid
        min_x, min_y, max_x, max_y = geometry.bounds
        assert 66 <= min_x <= max_x <= 72
        assert 44 <= min_y <= max_y <= 48

    for name in STABLE_ARTIFACTS | {"vectors.geojson"}:
        assert file_sha(first / name) == file_sha(second / name), name
