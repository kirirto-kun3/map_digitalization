#!/usr/bin/env python3
"""Generic, review-first vectorization for user-uploaded coloured maps.

Unlike the map-specific research pipeline, this command never invents a geographic CRS.
Its primary vectors use top-left-origin image pixels.  Every run also creates
a GIS-readable GeoJSON: WGS84 when the caller supplies a bounding box, or an
explicitly ungeoreferenced bottom-left pixel layer otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from shapely import make_valid
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, mapping, shape
from shapely.geometry.polygon import orient
from shapely.ops import transform, unary_union
from shapely.strtree import STRtree

try:
    from .vectorize_geological_map import classify_colours, label_boundaries
except ImportError:  # Direct execution: python src/vectorize_uploaded_map.py
    from vectorize_geological_map import classify_colours, label_boundaries


PIPELINE_VERSION = "generic-image-space-v2"
LOCAL_IMAGE_CRS_WKT = (
    'LOCAL_CS["Image pixels",'
    'LOCAL_DATUM["Image datum",32767],'
    'UNIT["pixel",1],'
    'AXIS["x",EAST],'
    'AXIS["y",NORTH]]'
)
PROFILE_BASELINES = {
    "balanced": {"min_area": 168.0, "simplify": 1.2},
    "detail": {"min_area": 100.0, "simplify": 0.9},
}
OUTPUT_MEDIA_TYPES = {
    "preview.jpg": "image/jpeg",
    "clusters.png": "image/png",
    "overlay.jpg": "image/jpeg",
    "vectors.svg": "image/svg+xml",
    "vectors.json": "application/json",
    "metrics.json": "application/json",
    "vectors.geojson": "application/geo+json",
}


def emit_progress(stage: str, progress: int, **extra: Any) -> None:
    print(
        json.dumps(
            {"event": "progress", "stage": stage, "progress": progress, **extra},
            ensure_ascii=False,
            separators=(",", ":"),
        ),
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--profile", choices=sorted(PROFILE_BASELINES), default="balanced")
    parser.add_argument("--work-size", type=int, default=2048, help="Maximum output side; aspect ratio is retained")
    parser.add_argument("--bbox-wgs84", nargs=4, type=float, metavar=("WEST", "SOUTH", "EAST", "NORTH"))
    parser.add_argument("--max-input-bytes", type=int, default=50 * 1024 * 1024)
    parser.add_argument("--max-image-pixels", type=int, default=50_000_000)
    return parser.parse_args()


def validate_bbox(values: Iterable[float] | None) -> tuple[float, float, float, float] | None:
    if values is None:
        return None
    west, south, east, north = (float(value) for value in values)
    if not all(math.isfinite(value) for value in (west, south, east, north)):
        raise ValueError("WGS84 bbox values must be finite")
    if not (-180.0 <= west < east <= 180.0 and -90.0 <= south < north <= 90.0):
        raise ValueError("WGS84 bbox must satisfy -180 <= west < east <= 180 and -90 <= south < north <= 90")
    return west, south, east, north


def load_image(path: Path, max_input_bytes: int, max_image_pixels: int) -> tuple[np.ndarray, dict[str, Any]]:
    if max_input_bytes <= 0 or max_image_pixels <= 0:
        raise ValueError("Input limits must be positive")
    size = path.stat().st_size
    if size <= 0:
        raise ValueError("Input image is empty")
    if size > max_input_bytes:
        raise ValueError(f"Input exceeds {max_input_bytes} bytes")
    data = path.read_bytes()
    try:
        with Image.open(io.BytesIO(data)) as opened:
            if opened.format not in {"JPEG", "PNG"}:
                raise ValueError("Only JPEG and PNG images are supported")
            width, height = opened.size
            if width < 64 or height < 64:
                raise ValueError("Image dimensions must be at least 64 x 64")
            if max(width, height) / min(width, height) > 10.0:
                raise ValueError("Image aspect ratio must not exceed 10:1")
            if width * height > max_image_pixels:
                raise ValueError(f"Image exceeds {max_image_pixels} decoded pixels")
            normalized = ImageOps.exif_transpose(opened).convert("RGB")
            normalized.load()
            rgb = np.asarray(normalized, dtype=np.uint8)
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("Input is not a valid JPEG or PNG image") from error
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return bgr, {
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": size,
        "width": int(bgr.shape[1]),
        "height": int(bgr.shape[0]),
    }


def resize_for_work(image: np.ndarray, maximum_side: int) -> tuple[np.ndarray, float]:
    if not 256 <= maximum_side <= 3072:
        raise ValueError("--work-size must be between 256 and 3072")
    height, width = image.shape[:2]
    scale = min(1.0, maximum_side / max(width, height))
    target_width = max(2, int(round(width * scale)))
    target_height = max(2, int(round(height * scale)))
    if (target_width, target_height) == (width, height):
        return image.copy(), 1.0
    return cv2.resize(image, (target_width, target_height), interpolation=cv2.INTER_AREA), scale


def _odd_kernel(value: int, maximum: int) -> int:
    value = max(1, min(value, maximum))
    if value % 2 == 0:
        value = value - 1 if value == maximum else value + 1
    return max(1, value)


def effective_profile(profile: str, width: int, height: int) -> dict[str, Any]:
    baseline = PROFILE_BASELINES[profile]
    scale = max(width, height) / 3072.0
    return {
        "name": profile,
        "clusters": 30,
        "majority_kernel": _odd_kernel(max(3, int(round(7 * scale))), min(width, height)),
        "watershed_radius": max(1, int(round(6 * scale))),
        "watershed_preserve_min_area": max(1, int(round(1000 * scale * scale))),
        "min_area": max(1.0, float(baseline["min_area"]) * scale * scale),
        "simplify": max(0.1, float(baseline["simplify"]) * scale),
        "reference_resolution": 3072,
        "interpretation": (
            "detail retains smaller regions and more vertices; it improves fidelity to the segmentation raster, "
            "not measured geological accuracy"
        ),
    }


def polygon_parts(geometry: Any) -> list[Polygon]:
    if geometry.is_empty:
        return []
    if isinstance(geometry, Polygon):
        return [geometry]
    if isinstance(geometry, (MultiPolygon, GeometryCollection)):
        return [polygon for part in geometry.geoms for polygon in polygon_parts(part)]
    return []


def contour_ring(contour: np.ndarray, epsilon: float) -> tuple[list[tuple[float, float]], np.ndarray] | None:
    approximation = cv2.approxPolyDP(contour, epsilon, True)
    points = approximation[:, 0, :]
    if len(points) < 3:
        return None
    ring = [(float(x), float(y)) for x, y in points]
    if ring[0] != ring[-1]:
        ring.append(ring[0])
    return ring, approximation


def extract_features(
    labels: np.ndarray,
    centres_bgr: np.ndarray,
    min_area: float,
    simplify: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    raw: list[dict[str, Any]] = []
    class_counts: Counter[int] = Counter()
    repaired = 0
    raw_vertices = 0
    simplified_vertices = 0
    for class_id in range(len(centres_bgr)):
        mask = np.uint8(labels == class_id) * 255
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if hierarchy is None:
            continue
        hierarchy = hierarchy[0]
        for index, contour in enumerate(contours):
            if hierarchy[index][3] != -1 or cv2.contourArea(contour) < min_area:
                continue
            outer = contour_ring(contour, simplify)
            if outer is None:
                continue
            outer_ring, outer_approx = outer
            holes: list[list[tuple[float, float]]] = []
            raw_vertices += len(contour)
            simplified_vertices += len(outer_approx)
            child = int(hierarchy[index][2])
            while child != -1:
                child_contour = contours[child]
                if cv2.contourArea(child_contour) >= max(4.0, min_area / 5.0):
                    hole = contour_ring(child_contour, simplify)
                    if hole is not None:
                        hole_ring, hole_approx = hole
                        holes.append(hole_ring)
                        raw_vertices += len(child_contour)
                        simplified_vertices += len(hole_approx)
                child = int(hierarchy[child][0])
            geometry: Any = Polygon(outer_ring, holes)
            was_repaired = not geometry.is_valid
            if was_repaired:
                geometry = make_valid(geometry)
                repaired += 1
            parts = [part for part in polygon_parts(geometry) if part.area > 0]
            if not parts:
                continue
            geometry = parts[0] if len(parts) == 1 else MultiPolygon(parts)
            raw.append({"class_id": class_id, "geometry": geometry, "geometry_repaired": was_repaired})

    if raw:
        geometries = [item["geometry"] for item in raw]
        priority = sorted(range(len(raw)), key=lambda item: (geometries[item].area, item))
        rank = {feature_index: order for order, feature_index in enumerate(priority)}
        tree = STRtree(geometries)
        cleaned_items: list[dict[str, Any]] = []
        for index, item in enumerate(raw):
            lower = [
                int(other)
                for other in tree.query(item["geometry"], predicate="intersects")
                if rank[int(other)] < rank[index]
            ]
            cleaned: Any = item["geometry"]
            if lower:
                cleaned = cleaned.difference(unary_union([geometries[other] for other in lower]))
            if not cleaned.is_valid:
                cleaned = make_valid(cleaned)
            parts = [part for part in polygon_parts(cleaned) if part.area > 0]
            if not parts:
                continue
            cleaned_items.append(
                {
                    **item,
                    "geometry": parts[0] if len(parts) == 1 else MultiPolygon(parts),
                    "topology_overlap_clipped": cleaned.area < item["geometry"].area - 1e-9,
                }
            )
        raw = cleaned_items

    features: list[dict[str, Any]] = []
    for feature_id, item in enumerate(raw):
        class_id = int(item["class_id"])
        class_counts[class_id] += 1
        colour = centres_bgr[class_id]
        hex_colour = f"#{int(colour[2]):02x}{int(colour[1]):02x}{int(colour[0]):02x}"
        features.append(
            {
                "type": "Feature",
                "id": feature_id,
                "properties": {
                    "id": feature_id,
                    "class_id": class_id,
                    "class_hex": hex_colour,
                    "area_px": round(float(item["geometry"].area), 2),
                    "status": "automatic_colour_region_requires_review",
                    "geometry_repaired": bool(item["geometry_repaired"]),
                    "topology_overlap_clipped": bool(item.get("topology_overlap_clipped", False)),
                },
                "geometry": mapping(item["geometry"]),
            }
        )
    classes = []
    pixel_total = labels.size
    for class_id, colour in enumerate(centres_bgr):
        pixel_count = int(np.count_nonzero(labels == class_id))
        classes.append(
            {
                "class_id": class_id,
                "class_hex": f"#{int(colour[2]):02x}{int(colour[1]):02x}{int(colour[0]):02x}",
                "pixels": pixel_count,
                "pixel_share": round(pixel_count / pixel_total, 6),
                "feature_count": class_counts[class_id],
            }
        )
    return features, classes, {
        "geometry_repairs": repaired,
        "raw_contour_vertices": raw_vertices,
        "simplified_vertices": simplified_vertices,
    }


def image_collection(features: list[dict[str, Any]], classes: list[dict[str, Any]], width: int, height: int) -> dict[str, Any]:
    return {
        "type": "ImageSpaceFeatureCollection",
        "schema_version": 1,
        "coordinate_space": {
            "kind": "image_pixels",
            "origin": "top_left",
            "x_axis": "right",
            "y_axis": "down",
            "width": width,
            "height": height,
            "crs": None,
        },
        "review_warning": "Automatic colour regions are an editable draft, not expert-confirmed map objects.",
        "classes": classes,
        "features": features,
    }


def image_space_geojson_collection(
    features: list[dict[str, Any]], width: int, height: int
) -> dict[str, Any]:
    """Return a QGIS/GDAL-readable FeatureCollection in local pixel space.

    The pipeline's canonical JSON keeps the image-native top-left origin.  GIS
    canvases conventionally use a bottom-left origin, so this export flips Y
    and declares a local engineering pixel CRS.  This makes the layer editable
    in QGIS without pretending that pixel coordinates are geographic.
    """

    def to_bottom_left(x: Any, y: Any, z: Any = None) -> tuple[Any, Any]:
        x_values = np.asarray(x, dtype=float)
        y_values = np.asarray(y, dtype=float)
        return x_values, (height - 1) - y_values

    exported = []
    for feature in features:
        geometry = transform(to_bottom_left, shape(feature["geometry"]))
        if isinstance(geometry, Polygon):
            geometry = orient(geometry, sign=1.0)
        elif isinstance(geometry, MultiPolygon):
            geometry = MultiPolygon([orient(part, sign=1.0) for part in geometry.geoms])
        exported.append({**feature, "geometry": mapping(geometry)})
    return {
        "type": "FeatureCollection",
        # RFC 7946 assumes WGS84 when `crs` is absent.  QGIS/GDAL still support
        # this legacy named-CRS member, which prevents an ungeoreferenced pixel
        # layer from being silently and incorrectly labelled EPSG:4326.
        "crs": {"type": "name", "properties": {"name": LOCAL_IMAGE_CRS_WKT}},
        "bbox": [0.0, 0.0, float(max(width - 1, 0)), float(max(height - 1, 0))],
        "metadata": {
            "crs": LOCAL_IMAGE_CRS_WKT,
            "geojson_crs_encoding": "legacy_named_crs_for_desktop_gis_interoperability",
            "coordinate_space": "image_pixels_bottom_left",
            "source_image_width": width,
            "source_image_height": height,
            "georeferencing": "not_georeferenced",
            "warning": (
                "The layer opens in GIS software but has no geographic placement. "
                "Supply a WGS84 bbox or georeference it with control points before map overlay."
            ),
        },
        "features": exported,
    }


def wgs84_collection(
    features: list[dict[str, Any]], width: int, height: int, bbox: tuple[float, float, float, float]
) -> dict[str, Any]:
    west, south, east, north = bbox

    def project(x: Any, y: Any, z: Any = None) -> tuple[Any, Any]:
        x_values = np.asarray(x, dtype=float)
        y_values = np.asarray(y, dtype=float)
        lon = west + x_values / max(width - 1, 1) * (east - west)
        lat = north - y_values / max(height - 1, 1) * (north - south)
        return lon, lat

    exported = []
    for feature in features:
        geometry = transform(project, shape(feature["geometry"]))
        if isinstance(geometry, Polygon):
            geometry = orient(geometry, sign=1.0)
        elif isinstance(geometry, MultiPolygon):
            geometry = MultiPolygon([orient(part, sign=1.0) for part in geometry.geoms])
        exported.append({**feature, "geometry": mapping(geometry)})
    return {
        "type": "FeatureCollection",
        "bbox": [west, south, east, north],
        "metadata": {
            "crs": "OGC:CRS84",
            "georeferencing": "user_supplied_axis_aligned_bbox",
            "warning": "No internal GCP warp or independent georeferencing accuracy check was performed.",
        },
        "features": exported,
    }


def svg_document(features: list[dict[str, Any]], width: int, height: int) -> str:
    paths: list[str] = []
    for feature in features:
        geometry = shape(feature["geometry"])
        commands: list[str] = []
        for polygon in polygon_parts(geometry):
            for ring in [polygon.exterior, *polygon.interiors]:
                coordinates = list(ring.coords)
                if not coordinates:
                    continue
                commands.append(f"M {coordinates[0][0]:.2f} {coordinates[0][1]:.2f}")
                commands.extend(f"L {x:.2f} {y:.2f}" for x, y in coordinates[1:])
                commands.append("Z")
        colour = feature["properties"]["class_hex"]
        paths.append(
            f'<path data-feature-id="{feature["id"]}" d="{" ".join(commands)}" '
            f'fill="{colour}" fill-opacity="0.58" fill-rule="evenodd" '
            'stroke="#20242b" stroke-width="0.65" vector-effect="non-scaling-stroke"/>'
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="Automatic vector candidates">\n'
        '<g id="vector-candidates">\n'
        + "\n".join(paths)
        + "\n</g>\n</svg>\n"
    )


def write_image(path: Path, image: np.ndarray, parameters: list[int] | None = None) -> None:
    if not cv2.imwrite(str(path), image, parameters or []):
        raise OSError(f"Could not write image: {path}")


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    bbox = validate_bbox(args.bbox_wgs84)
    output = args.output.resolve()
    input_path = args.input.resolve()
    if output == input_path or output in input_path.parents:
        raise ValueError("Output directory must not contain or replace the input image")
    output.mkdir(parents=True, exist_ok=True)
    incomplete = output / "RUN_INCOMPLETE"
    incomplete.write_text("The generic vectorization run is incomplete.\n", encoding="utf-8")
    for filename in OUTPUT_MEDIA_TYPES:
        (output / filename).unlink(missing_ok=True)

    emit_progress("validating", 5)
    source, input_metadata = load_image(input_path, args.max_input_bytes, args.max_image_pixels)
    preview, resize_scale = resize_for_work(source, args.work_size)
    height, width = preview.shape[:2]
    profile = effective_profile(args.profile, width, height)
    emit_progress("segmenting", 20, width=width, height=height)
    diagnostics: dict[str, Any] = {}
    labels, _, centres_bgr = classify_colours(
        preview,
        clusters=profile["clusters"],
        seed=42,
        majority_kernel=profile["majority_kernel"],
        watershed_radius=profile["watershed_radius"],
        watershed_preserve_min_area=profile["watershed_preserve_min_area"],
        watershed_diagnostics=diagnostics,
    )

    emit_progress("vectorizing", 62)
    features, classes, geometry_statistics = extract_features(
        labels, centres_bgr, profile["min_area"], profile["simplify"]
    )
    covered_area = sum(float(shape(feature["geometry"]).area) for feature in features)
    coverage = max(0.0, min(1.0, covered_area / float(width * height)))
    emit_progress("rendering", 82, feature_count=len(features))
    quantized = centres_bgr[labels].astype(np.uint8)
    boundary = label_boundaries(labels)
    overlay = cv2.addWeighted(preview, 0.58, quantized, 0.42, 0)
    overlay[boundary] = (24, 24, 24)

    write_image(output / "preview.jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 94])
    write_image(output / "clusters.png", quantized)
    write_image(output / "overlay.jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, 94])
    image_payload = image_collection(features, classes, width, height)
    write_json(output / "vectors.json", image_payload)
    (output / "vectors.svg").write_text(svg_document(features, width, height), encoding="utf-8")
    geojson_payload = (
        wgs84_collection(features, width, height, bbox)
        if bbox is not None
        else image_space_geojson_collection(features, width, height)
    )
    write_json(output / "vectors.geojson", geojson_payload)

    emit_progress("finalizing", 95)
    artifact_names = [name for name in OUTPUT_MEDIA_TYPES if name != "metrics.json" and (output / name).is_file()]
    metrics = {
        "pipeline_version": PIPELINE_VERSION,
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "profile": profile,
        "input": input_metadata,
        "working_image": {
            "width": width,
            "height": height,
            "resize_scale": round(resize_scale, 8),
            "aspect_ratio_preserved": True,
        },
        "coordinate_space": "wgs84_bbox_and_image_pixels" if bbox else "image_pixels_top_left",
        "geojson_coordinate_space": (
            "OGC:CRS84" if bbox else "image_pixels_bottom_left_ungeoreferenced"
        ),
        "bbox_wgs84": list(bbox) if bbox else None,
        "georeferencing": (
            {
                "status": "user_supplied_axis_aligned_bbox",
                "crs": "OGC:CRS84",
                "internal_gcp_count": 0,
                "accuracy_measured": False,
            }
            if bbox
            else {"status": "not_georeferenced", "crs": None}
        ),
        "feature_count": len(features),
        "class_count": len(classes),
        "coverage": round(coverage, 6),
        "geometry_statistics": geometry_statistics,
        "watershed": diagnostics,
        "limitations": [
            "Regions are unsupervised colour/CV candidates and require review.",
            "No geological class semantics are inferred for an arbitrary upload.",
            "The detail profile measures raster fidelity, not expert geological accuracy.",
        ],
        "artifacts": {},
    }
    write_json(output / "metrics.json", metrics)
    for name in artifact_names:
        path = output / name
        metrics["artifacts"][name] = {
            "media_type": OUTPUT_MEDIA_TYPES[name],
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
    # A file cannot contain its own stable size/hash without a recursive
    # definition.  The API may stat this final file when building its manifest.
    metrics["artifacts"]["metrics.json"] = {"media_type": OUTPUT_MEDIA_TYPES["metrics.json"]}
    write_json(output / "metrics.json", metrics)
    incomplete.unlink()
    emit_progress("completed", 100, feature_count=len(features))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
