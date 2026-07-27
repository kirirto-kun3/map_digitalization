#!/usr/bin/env python3
"""CPU-first proof of concept for turning a coloured Soviet map into GIS vectors.

The script intentionally separates what is demonstrated (georeferenced polygon
geometry and reviewable line candidates) from what still needs supervised ML
(authoritative semantic labels, OCR and production-grade georeferencing).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import shapely
import sklearn
from shapely import make_valid
from shapely.geometry import GeometryCollection, MultiPolygon, Point, Polygon, box, mapping, shape
from shapely.geometry.polygon import orient
from shapely.ops import unary_union
from shapely.strtree import STRtree

try:
    from .extract_printed_unit_codes import edit_distance, normalize_code
    from .semantic_style_model import fit_from_control_data, split_control_points
except ImportError:  # Direct execution: python src/vectorize_geological_map.py
    from extract_printed_unit_codes import edit_distance, normalize_code
    from semantic_style_model import fit_from_control_data, split_control_points


PIPELINE_VERSION = "accuracy-v4"
CORE_OUTPUT_FILENAMES = {
    "00_comparison.jpg",
    "01_rectified.jpg",
    "01_rectified.jgw",
    "01_rectified.prj",
    "01_rectified_semantic.png",
    "02_colour_clusters.png",
    "03_polygon_candidate_overlay.jpg",
    "04_line_candidates_overlay.jpg",
    "05_confirmed_semantic_overlay.jpg",
    "06_ocr_semantic_candidates_overlay.jpg",
    "classes.csv",
    "classes.json",
    "geological_unit_candidates.geojson",
    "map_boundary.geojson",
    "metrics.json",
    "red_line_candidates.geojson",
    "viewer.html",
    "RUN_INCOMPLETE",
}
WGS84_WKT = (
    'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,'
    '298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]'
)


@dataclass(frozen=True)
class Bounds:
    west: float
    south: float
    east: float
    north: float

    @classmethod
    def from_dict(cls, value: dict[str, float]) -> "Bounds":
        return cls(value["west"], value["south"], value["east"], value["north"])

    def pixel_to_lonlat(self, x: float, y: float, width: int, height: int) -> tuple[float, float]:
        lon = self.west + (x / max(width - 1, 1)) * (self.east - self.west)
        lat = self.north - (y / max(height - 1, 1)) * (self.north - self.south)
        return round(lon, 6), round(lat, 6)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Source JPG/PNG scan")
    parser.add_argument("--config", required=True, type=Path, help="Map-specific JSON config")
    parser.add_argument("--output", required=True, type=Path, help="Output directory")
    parser.add_argument("--work-size", type=int, default=3072, help="Rectified square side in pixels")
    parser.add_argument("--clusters", type=int, default=30, help="Number of CIELAB colour classes")
    parser.add_argument("--majority-kernel", type=int, default=7, help="Odd local mode-filter width")
    parser.add_argument(
        "--watershed-radius",
        type=int,
        default=6,
        help="Edge-aware boundary refinement band in pixels; 0 disables it",
    )
    parser.add_argument(
        "--watershed-blur-kernel",
        type=int,
        default=0,
        help="Optional odd Gaussian blur width used only by watershed; 0 disables it",
    )
    parser.add_argument(
        "--watershed-preserve-min-area",
        type=int,
        default=1000,
        help=(
            "Restore a watershed seed for every pre-watershed colour component at least this large; "
            "0 disables component preservation"
        ),
    )
    parser.add_argument(
        "--frame-margin",
        type=int,
        default=24,
        help="Exclude this many rectified pixels around the printed neatline from geology",
    )
    parser.add_argument(
        "--control-points",
        type=Path,
        help="Optional manually verified printed unit-code points for semantic anchoring and holdout QA",
    )
    parser.add_argument(
        "--ocr-points",
        type=Path,
        help="Optional strict-whitelist OCR unit-code candidates from extract_printed_unit_codes.py",
    )
    parser.add_argument("--min-area", type=float, default=168.0, help="Minimum polygon area in pixels")
    parser.add_argument("--simplify", type=float, default=1.2, help="Douglas-Peucker epsilon in pixels")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def write_image(path: Path, image: np.ndarray, parameters: list[int] | None = None) -> None:
    """Write an image or fail instead of silently leaving a stale artifact."""

    if not cv2.imwrite(str(path), image, parameters or []):
        raise OSError(f"OpenCV could not write image: {path}")


def reject_core_input_output_aliases(output: Path, inputs: list[Path | None]) -> None:
    """Reject exact aliases between source inputs and fixed core output files."""

    targets = {(output / filename).resolve() for filename in CORE_OUTPUT_FILENAMES}
    for path in inputs:
        if path is not None and path.resolve() in targets:
            raise ValueError(f"Input path aliases a core output target: {path}")


def robust_patch_bgr(image: np.ndarray, x0: int, x1: int, y: int, half_height: int) -> np.ndarray:
    patch = image[max(0, y - half_height) : y + half_height + 1, x0:x1]
    if patch.size == 0:
        raise ValueError(f"Empty legend sample at y={y}")
    flat = patch.reshape(-1, 3)
    # The inner text and hatch marks are dark outliers; a channel-wise median
    # recovers the printed fill colour for the predominantly solid swatches.
    return np.median(flat, axis=0).astype(np.uint8)


def bgr_hex(bgr: Iterable[int]) -> str:
    b, g, r = (int(v) for v in bgr)
    return f"#{r:02x}{g:02x}{b:02x}"


def sample_legend(source_bgr: np.ndarray, config: dict[str, Any]) -> list[dict[str, Any]]:
    legend_config = config.get("legend") or {}
    items = legend_config.get("items") or []
    if not items:
        return []
    x0, x1 = legend_config["sample_x_px"]
    half_height = int(legend_config.get("sample_half_height_px", 12))
    result: list[dict[str, Any]] = []
    for item in items:
        colour = robust_patch_bgr(source_bgr, int(x0), int(x1), int(item["y_px"]), half_height)
        record = dict(item)
        record["bgr"] = [int(v) for v in colour]
        record["hex"] = bgr_hex(colour)
        result.append(record)
    return result


def rectify(source_bgr: np.ndarray, quad: list[list[float]], size: int) -> np.ndarray:
    src = np.asarray(quad, dtype=np.float32)
    if src.shape != (4, 2):
        raise ValueError("source_quad_px must contain TL, TR, BR, BL points")
    dst = np.asarray([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(source_bgr, transform, (size, size), flags=cv2.INTER_AREA)


def colour_sort_key(bgr: np.ndarray) -> tuple[int, int, int, int]:
    hsv = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0, 0]
    h, s, v = (int(x) for x in hsv)
    neutral = 1 if s < 35 else 0
    return neutral, h, -s, -v


def classify_colours(
    rectified_bgr: np.ndarray,
    clusters: int,
    seed: int,
    majority_kernel: int = 5,
    watershed_radius: int = 0,
    watershed_blur_kernel: int = 0,
    watershed_preserve_min_area: int = 0,
    watershed_diagnostics: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Two median passes remove most labels, hatching and thin line work while
    # retaining the transitions between geological fills.
    smoothed = cv2.medianBlur(rectified_bgr, 9)
    smoothed = cv2.medianBlur(smoothed, 5)
    lab = cv2.cvtColor(smoothed, cv2.COLOR_BGR2LAB)
    stride = max(2, int(round(max(rectified_bgr.shape[:2]) / 512)))
    sample = lab[::stride, ::stride].reshape(-1, 3).astype(np.float32)

    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 0.15)
    _, _, centres = cv2.kmeans(sample, clusters, None, criteria, 4, cv2.KMEANS_PP_CENTERS)

    centre_bgr = cv2.cvtColor(np.uint8(centres.reshape(1, -1, 3)), cv2.COLOR_LAB2BGR).reshape(-1, 3)
    order = sorted(range(clusters), key=lambda index: colour_sort_key(centre_bgr[index]))
    centres = centres[order]
    centre_bgr = centre_bgr[order]

    flat = lab.reshape(-1, 3).astype(np.float32)
    labels = np.empty(len(flat), dtype=np.uint8)
    for start in range(0, len(flat), 180_000):
        part = flat[start : start + 180_000]
        distances = ((part[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        labels[start : start + len(part)] = np.argmin(distances, axis=1).astype(np.uint8)
    labels = labels.reshape(lab.shape[:2])
    labels = majority_filter(labels, clusters, majority_kernel)
    if watershed_radius > 0:
        labels = edge_aware_watershed(
            rectified_bgr,
            labels,
            watershed_radius,
            blur_kernel=watershed_blur_kernel,
            preserve_min_area=watershed_preserve_min_area,
            diagnostics=watershed_diagnostics,
        )
    return labels, centres, centre_bgr


def majority_filter(labels: np.ndarray, clusters: int, kernel_size: int) -> np.ndarray:
    # A 255x255 window already sums to 65,025, which overflows int16.  Keep
    # both the OpenCV accumulator and the running maximum in int32 so large
    # (but still image-bounded) CLI kernels remain numerically correct.
    best_score = np.full(labels.shape, -1, dtype=np.int32)
    result = np.zeros(labels.shape, dtype=np.uint8)
    for class_id in range(clusters):
        mask = (labels == class_id).astype(np.uint8)
        score = cv2.boxFilter(
            mask,
            ddepth=cv2.CV_32S,
            ksize=(kernel_size, kernel_size),
            normalize=False,
            borderType=cv2.BORDER_REPLICATE,
        )
        better = score > best_score
        result[better] = class_id
        best_score[better] = score[better]
    return result


def label_boundaries(labels: np.ndarray) -> np.ndarray:
    boundary = np.zeros(labels.shape, dtype=bool)
    boundary[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    boundary[1:, :] |= labels[1:, :] != labels[:-1, :]
    return boundary


def edge_aware_watershed(
    image_bgr: np.ndarray,
    labels: np.ndarray,
    radius: int,
    blur_kernel: int = 0,
    preserve_min_area: int = 0,
    diagnostics: dict[str, Any] | None = None,
) -> np.ndarray:
    """Snap only a narrow label-boundary band to strong scan gradients.

    Interior pixels remain fixed markers, so watershed cannot invent a new
    semantic class or move a boundary farther than the requested band.
    """
    if radius <= 0:
        return labels.copy()
    if blur_kernel < 0 or (blur_kernel > 0 and blur_kernel % 2 == 0):
        raise ValueError("blur_kernel must be zero or a positive odd integer")
    if preserve_min_area < 0:
        raise ValueError("preserve_min_area must be non-negative")
    boundary = np.uint8(label_boundaries(labels))
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), dtype=np.uint8)
    uncertain = cv2.dilate(boundary, kernel) > 0
    markers = labels.astype(np.int32) + 1
    markers[uncertain] = 0
    restored_component_seeds = 0
    if preserve_min_area > 0:
        # A narrow or small geological body may lie entirely inside the
        # uncertain band and therefore lose every marker. Restore one marker
        # at its maximum-inscribed pixel so watershed cannot erase the body.
        for class_id in np.unique(labels):
            component_count, component_labels, stats, _ = cv2.connectedComponentsWithStats(
                np.uint8(labels == class_id), connectivity=8
            )
            for component_id in range(1, component_count):
                x, y, width, height, area = (
                    int(value) for value in stats[component_id]
                )
                if area < preserve_min_area:
                    continue
                component_roi = component_labels[y : y + height, x : x + width] == component_id
                marker_roi = markers[y : y + height, x : x + width]
                if np.any(marker_roi[component_roi] == int(class_id) + 1):
                    continue
                distance = cv2.distanceTransform(
                    component_roi.astype(np.uint8), cv2.DIST_L2, 3
                )
                seed_y, seed_x = np.unravel_index(int(np.argmax(distance)), distance.shape)
                markers[y + seed_y, x + seed_x] = int(class_id) + 1
                restored_component_seeds += 1
    # Keep the frame seeded; OpenCV otherwise turns it into a watershed ridge.
    markers[0, :] = labels[0, :] + 1
    markers[-1, :] = labels[-1, :] + 1
    markers[:, 0] = labels[:, 0] + 1
    markers[:, -1] = labels[:, -1] + 1
    watershed_image = image_bgr
    if blur_kernel > 0:
        watershed_image = cv2.GaussianBlur(
            image_bgr,
            (blur_kernel, blur_kernel),
            sigmaX=0,
            borderType=cv2.BORDER_REPLICATE,
        )
    watershed = cv2.watershed(watershed_image.copy(), markers)
    refined = labels.copy()
    assigned = watershed > 0
    refined[assigned] = (watershed[assigned] - 1).astype(labels.dtype)
    if diagnostics is not None:
        diagnostics.update(
            {
                "radius_px": radius,
                "blur_kernel_px": blur_kernel,
                "preserve_min_area_px": preserve_min_area,
                "restored_component_seeds": restored_component_seeds,
                "pre_watershed_boundary_pixels": int(np.count_nonzero(boundary)),
                "refined_boundary_pixels": int(np.count_nonzero(label_boundaries(refined))),
                "pixel_agreement_with_pre_watershed": round(float(np.mean(refined == labels)), 6),
            }
        )
    return refined


def match_legend(centre_lab: np.ndarray, legend: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not legend:
        return None
    bgr = np.uint8([[item["bgr"] for item in legend]])
    legend_lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[0].astype(np.float32)
    distances = np.linalg.norm(legend_lab - centre_lab.astype(np.float32), axis=1)
    order = np.argsort(distances)
    index = int(order[0])
    distance = float(distances[index])
    second_distance = float(distances[int(order[1])]) if len(order) > 1 else distance
    margin = max(0.0, second_distance - distance)
    # Conservative heuristic: a match must be both close in absolute colour and
    # clearly separated from the runner-up. It remains explicitly uncalibrated.
    absolute_score = max(0.0, min(1.0, 1.0 - distance / 55.0))
    separation_score = 1.0 - math.exp(-margin / 8.0)
    confidence = absolute_score * separation_score
    runner_up_index = int(order[1]) if len(order) > 1 else index
    return {
        "nearest": legend[index],
        "runner_up": legend[runner_up_index],
        "distance": round(distance, 2),
        "runner_up_distance": round(second_distance, 2),
        "margin": round(margin, 2),
        "confidence_heuristic": round(confidence, 3),
    }


def polygon_parts(geometry: Any) -> list[Polygon]:
    if geometry.is_empty:
        return []
    if isinstance(geometry, Polygon):
        return [geometry]
    if isinstance(geometry, (MultiPolygon, GeometryCollection)):
        # make_valid may return GeometryCollection -> MultiPolygon -> Polygon.
        # Flatten recursively or valid polygonal parts are silently lost.
        return [polygon for part in geometry.geoms for polygon in polygon_parts(part)]
    return []


def orient_rfc7946(geometry: Polygon | MultiPolygon) -> Polygon | MultiPolygon:
    """Return CCW exterior rings and CW holes as recommended by RFC 7946."""
    if isinstance(geometry, Polygon):
        return orient(geometry, sign=1.0)
    return MultiPolygon([orient(part, sign=1.0) for part in geometry.geoms])


def spherical_ring_area_km2(coordinates: Iterable[tuple[float, float]]) -> float:
    """Approximate geodesic ring area on a sphere, avoiding a fixed-latitude scale."""
    points = list(coordinates)
    if len(points) < 3:
        return 0.0
    radius_km = 6371.0088
    total = 0.0
    for (lon1, lat1), (lon2, lat2) in zip(points, points[1:] + points[:1]):
        total += math.radians(lon2 - lon1) * (
            math.sin(math.radians(lat1)) + math.sin(math.radians(lat2))
        )
    return abs(total) * radius_km * radius_km / 2.0


def spherical_geometry_area_km2(geometry: Polygon | MultiPolygon) -> float:
    polygons = [geometry] if isinstance(geometry, Polygon) else list(geometry.geoms)
    total = 0.0
    for polygon in polygons:
        area = spherical_ring_area_km2(polygon.exterior.coords)
        area -= sum(spherical_ring_area_km2(ring.coords) for ring in polygon.interiors)
        total += max(area, 0.0)
    return total


def enforce_non_overlapping_topology(
    features: list[dict[str, Any]], pixel_area_km2: float
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Restore the mutually exclusive topology of the source label raster.

    Simplification and geometry repair can close a hole or move neighbouring
    rings across each other. Smaller raster-derived islands get priority, and
    every larger geometry is differenced by intersecting lower-area geometry.
    """
    if not features:
        return [], {"clipped_features": 0, "removed_features": 0}
    geometries = [shape(feature["geometry"]) for feature in features]
    priority = sorted(range(len(features)), key=lambda index: (geometries[index].area, index))
    rank = {feature_index: order for order, feature_index in enumerate(priority)}
    tree = STRtree(geometries)
    output: list[dict[str, Any]] = []
    clipped_count = 0
    removed_count = 0
    for feature_index, (feature, geometry) in enumerate(zip(features, geometries)):
        lower_priority = [
            int(other_index)
            for other_index in tree.query(geometry, predicate="intersects")
            if rank[int(other_index)] < rank[feature_index]
        ]
        cleaned = geometry
        if lower_priority:
            cleaned = geometry.difference(unary_union([geometries[index] for index in lower_priority]))
        if not cleaned.is_valid:
            cleaned = make_valid(cleaned)
        parts = [part for part in polygon_parts(cleaned) if part.area > 0]
        if not parts:
            removed_count += 1
            continue
        cleaned = parts[0] if len(parts) == 1 else MultiPolygon(parts)
        cleaned = orient_rfc7946(cleaned)
        was_clipped = cleaned.area < geometry.area - 1e-12
        clipped_count += was_clipped
        item = {
            **feature,
            "properties": {**feature["properties"]},
            "geometry": mapping(cleaned),
        }
        item["properties"]["topology_overlap_clipped"] = bool(was_clipped)
        area_km2 = spherical_geometry_area_km2(cleaned)
        item["properties"]["area_km2_approx"] = round(max(area_km2, 0.0), 3)
        item["properties"]["area_px_equivalent"] = round(
            max(area_km2 / max(pixel_area_km2, 1e-12), 0.0), 1
        )
        output.append(item)
    for feature_id, feature in enumerate(output):
        feature["id"] = feature_id
        feature["properties"]["id"] = feature_id
    return output, {"clipped_features": clipped_count, "removed_features": removed_count}


def rasterize_exported_polygons(
    features: list[dict[str, Any]], bounds: Bounds, width: int, height: int
) -> np.ndarray:
    """Rasterize actual repaired/exported coordinates for independent QA."""
    canvas = np.full((height, width), -1, dtype=np.int16)

    def pixels(ring: Iterable[Iterable[float]]) -> np.ndarray:
        coordinates = np.asarray(list(ring), dtype=np.float64)
        x = (coordinates[:, 0] - bounds.west) / (bounds.east - bounds.west) * (width - 1)
        y = (bounds.north - coordinates[:, 1]) / (bounds.north - bounds.south) * (height - 1)
        return np.rint(np.column_stack([x, y])).astype(np.int32)

    # Parents first, then smaller islands. A later island refills its parent's
    # cleared hole without depending on the original feature order.
    ordered = sorted(features, key=lambda item: shape(item["geometry"]).area, reverse=True)
    for feature in ordered:
        class_id = int(feature["properties"]["class_id"])
        for polygon in polygon_parts(shape(feature["geometry"])):
            cv2.fillPoly(canvas, [pixels(polygon.exterior.coords)], class_id)
            for interior in polygon.interiors:
                cv2.fillPoly(canvas, [pixels(interior.coords)], -1)
    return canvas


def contour_ring(
    contour: np.ndarray, bounds: Bounds, width: int, height: int, epsilon: float
) -> tuple[list[tuple[float, float]], np.ndarray] | None:
    approximation = cv2.approxPolyDP(contour, epsilon, True)
    points = approximation[:, 0, :]
    if len(points) < 3:
        return None
    ring = [bounds.pixel_to_lonlat(float(x), float(y), width, height) for x, y in points]
    if ring[0] != ring[-1]:
        ring.append(ring[0])
    return ring, approximation


def vectorize_polygons(
    labels: np.ndarray,
    centres_lab: np.ndarray,
    centres_bgr: np.ndarray,
    legend: list[dict[str, Any]],
    bounds: Bounds,
    min_area: float,
    simplify: float,
    valid_mask: np.ndarray | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], np.ndarray, dict[str, Any]]:
    height, width = labels.shape
    if valid_mask is None:
        valid_mask = np.ones(labels.shape, dtype=bool)
    if valid_mask.shape != labels.shape or not np.any(valid_mask):
        raise ValueError("valid_mask must match labels and contain at least one valid pixel")
    features: list[dict[str, Any]] = []
    classes: list[dict[str, Any]] = []
    reconstructed = np.full(labels.shape, -1, dtype=np.int16)
    raw_vertices = 0
    simplified_vertices = 0
    repaired_geometries = 0
    feature_id = 0
    radius_km = 6371.0088
    sheet_area_km2 = (
        radius_km
        * radius_km
        * math.radians(bounds.east - bounds.west)
        * (math.sin(math.radians(bounds.north)) - math.sin(math.radians(bounds.south)))
    )
    pixel_area_km2 = sheet_area_km2 / float(width * height)

    for class_id in range(len(centres_bgr)):
        mask = np.uint8((labels == class_id) & valid_mask) * 255
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        legend_match = match_legend(centres_lab[class_id], legend)
        class_features = 0
        class_canvas = np.zeros(labels.shape, dtype=np.uint8)
        if hierarchy is not None:
            hierarchy = hierarchy[0]
            for index, contour in enumerate(contours):
                if hierarchy[index][3] != -1 or cv2.contourArea(contour) < min_area:
                    continue
                outer = contour_ring(contour, bounds, width, height, simplify)
                if outer is None:
                    continue
                outer_ring, outer_approx = outer
                raw_vertices += len(contour)
                simplified_vertices += len(outer_approx)
                hole_rings: list[list[tuple[float, float]]] = []
                hole_approximations: list[np.ndarray] = []
                child = int(hierarchy[index][2])
                while child != -1:
                    child_contour = contours[child]
                    if cv2.contourArea(child_contour) >= max(6.0, min_area / 5.0):
                        hole = contour_ring(child_contour, bounds, width, height, simplify)
                        if hole is not None:
                            ring, approximation = hole
                            hole_rings.append(ring)
                            hole_approximations.append(approximation)
                            raw_vertices += len(child_contour)
                            simplified_vertices += len(approximation)
                    child = int(hierarchy[child][0])

                polygon = Polygon(outer_ring, hole_rings)
                was_repaired = not polygon.is_valid
                if was_repaired:
                    polygon = make_valid(polygon)
                    repaired_geometries += 1
                valid_parts = [part for part in polygon_parts(polygon) if part.area > 0]
                if not valid_parts:
                    continue
                geometry = valid_parts[0] if len(valid_parts) == 1 else MultiPolygon(valid_parts)
                geometry = orient_rfc7946(geometry)

                # Area is derived from the final repaired/simplified geometry,
                # not from the pre-simplification OpenCV contour.
                area_km2 = spherical_geometry_area_km2(geometry)
                area_px_equivalent = area_km2 / max(pixel_area_km2, 1e-12)
                properties: dict[str, Any] = {
                    "id": feature_id,
                    "class_id": class_id,
                    "class_hex": bgr_hex(centres_bgr[class_id]),
                    "area_px_equivalent": round(max(area_px_equivalent, 0.0), 1),
                    "area_km2_approx": round(max(area_km2, 0.0), 3),
                    "classification_status": "automatic_colour_match_requires_review",
                    "geometry_repaired": was_repaired,
                }
                if legend_match is not None:
                    nearest = legend_match["nearest"]
                    runner_up = legend_match["runner_up"]
                    properties.update(
                        {
                            "legend_code_manual_anchor": None,
                            "nearest_legend_code_candidate": nearest["code"],
                            "nearest_legend_description_ru": nearest.get("description_ru"),
                            "runner_up_legend_code_candidate": runner_up["code"],
                            "runner_up_legend_description_ru": runner_up.get("description_ru"),
                            "legend_colour_distance_lab": legend_match["distance"],
                            "runner_up_colour_distance_lab": legend_match["runner_up_distance"],
                            "legend_colour_margin_lab": legend_match["margin"],
                            "legend_colour_confidence_heuristic": legend_match["confidence_heuristic"],
                        }
                    )
                features.append(
                    {"type": "Feature", "id": feature_id, "properties": properties, "geometry": mapping(geometry)}
                )
                feature_id += 1
                class_features += 1

                cv2.drawContours(class_canvas, [outer_approx], -1, 255, thickness=cv2.FILLED)
                for hole_approx in hole_approximations:
                    cv2.drawContours(class_canvas, [hole_approx], -1, 0, thickness=cv2.FILLED)

        reconstructed[class_canvas > 0] = class_id
        class_pixels = int(np.count_nonzero((labels == class_id) & valid_mask))
        prediction = class_canvas > 0
        truth = (labels == class_id) & valid_mask
        true_positive = int(np.count_nonzero(prediction & truth))
        false_positive = int(np.count_nonzero(prediction & ~truth))
        false_negative = int(np.count_nonzero(~prediction & truth))
        precision = true_positive / max(true_positive + false_positive, 1)
        recall = true_positive / max(true_positive + false_negative, 1)
        iou = true_positive / max(true_positive + false_positive + false_negative, 1)
        class_record: dict[str, Any] = {
            "class_id": class_id,
            "class_hex": bgr_hex(centres_bgr[class_id]),
            "pixels": class_pixels,
            "share_of_valid_data": round(class_pixels / np.count_nonzero(valid_mask), 6),
            "polygons": class_features,
            "raster_precision_vs_colour_cluster": round(precision, 6),
            "raster_recall_vs_colour_cluster": round(recall, 6),
            "raster_iou_vs_colour_cluster": round(iou, 6),
        }
        if legend_match is not None:
            nearest = legend_match["nearest"]
            runner_up = legend_match["runner_up"]
            class_record.update(
                {
                    "nearest_legend_code_candidate": nearest["code"],
                    "nearest_legend_description_ru": nearest.get("description_ru"),
                    "runner_up_legend_code_candidate": runner_up["code"],
                    "runner_up_legend_description_ru": runner_up.get("description_ru"),
                    "legend_colour_distance_lab": legend_match["distance"],
                    "runner_up_colour_distance_lab": legend_match["runner_up_distance"],
                    "legend_colour_margin_lab": legend_match["margin"],
                    "legend_colour_confidence_heuristic": legend_match["confidence_heuristic"],
                }
            )
        classes.append(class_record)

    pre_repair_reconstructed = reconstructed
    pre_repair_covered = pre_repair_reconstructed >= 0
    features, topology_statistics = enforce_non_overlapping_topology(features, pixel_area_km2)
    feature_counts = Counter(int(feature["properties"]["class_id"]) for feature in features)
    for class_record in classes:
        class_record["polygons"] = feature_counts[int(class_record["class_id"])]

    reconstructed = rasterize_exported_polygons(features, bounds, width, height)
    covered = reconstructed >= 0
    full_accuracy = float(np.mean(reconstructed == labels))
    valid_accuracy = float(np.mean(reconstructed[valid_mask] == labels[valid_mask]))
    covered_accuracy = float(np.mean(reconstructed[covered] == labels[covered])) if np.any(covered) else 0.0
    output_geometries = [shape(feature["geometry"]) for feature in features]
    sheet_geometry = box(bounds.west, bounds.south, bounds.east, bounds.north)
    valid_y, valid_x = np.nonzero(valid_mask)
    valid_west, valid_north = bounds.pixel_to_lonlat(float(valid_x.min()), float(valid_y.min()), width, height)
    valid_east, valid_south = bounds.pixel_to_lonlat(float(valid_x.max()), float(valid_y.max()), width, height)
    valid_geometry = box(valid_west, valid_south, valid_east, valid_north)
    if output_geometries:
        final_union = unary_union(output_geometries)
        clipped_union_area = final_union.intersection(sheet_geometry).area
        summed_clipped_area = sum(geometry.intersection(sheet_geometry).area for geometry in output_geometries)
    else:
        clipped_union_area = 0.0
        summed_clipped_area = 0.0
    qa = {
        "polygon_count": len(features),
        "retained_pixel_coverage": round(float(np.mean(covered)), 6),
        "retained_pixel_coverage_on_valid_data": round(float(np.mean(covered[valid_mask])), 6),
        "rasterized_vector_agreement_full": round(full_accuracy, 6),
        "rasterized_vector_agreement_on_valid_data": round(valid_accuracy, 6),
        "rasterized_vector_agreement_on_covered": round(covered_accuracy, 6),
        "pre_repair_contour_coverage_on_valid_data": round(
            float(np.mean(pre_repair_covered[valid_mask])), 6
        ),
        "pre_repair_contour_agreement_on_covered": round(
            float(np.mean(pre_repair_reconstructed[pre_repair_covered] == labels[pre_repair_covered]))
            if np.any(pre_repair_covered)
            else 0.0,
            6,
        ),
        "final_geojson_union_sheet_coverage": round(clipped_union_area / sheet_geometry.area, 6),
        "final_geojson_union_valid_data_coverage": round(
            final_union.intersection(valid_geometry).area / valid_geometry.area if output_geometries else 0.0,
            6,
        ),
        "final_geojson_overlap_sheet_share": round(
            max(0.0, summed_clipped_area - clipped_union_area) / sheet_geometry.area, 6
        ),
        "raw_contour_vertices": raw_vertices,
        "simplified_vertices": simplified_vertices,
        "vertex_reduction": round(1.0 - simplified_vertices / max(raw_vertices, 1), 6),
        "repaired_geometries": repaired_geometries,
        "topology_overlap_clipped_features": topology_statistics["clipped_features"],
        "topology_removed_features": topology_statistics["removed_features"],
    }
    return features, classes, reconstructed, qa


def boundary_support_metrics(
    image_bgr: np.ndarray,
    labels: np.ndarray,
    valid_mask: np.ndarray,
    tolerance_px: int = 2,
) -> dict[str, Any]:
    """Measure same-scan edge support as a self-consistency proxy.

    Watershed also uses gradients from this scan, so this is not independent
    ground-truth accuracy. The displaced control only helps quantify how much
    dense grid/text ink inflates the proxy.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    scan_edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 45, 110) > 0
    near_edge = cv2.dilate(
        np.uint8(scan_edges), np.ones((2 * tolerance_px + 1, 2 * tolerance_px + 1), np.uint8)
    ) > 0
    boundaries = label_boundaries(labels) & valid_mask
    supported = float(np.mean(near_edge[boundaries])) if np.any(boundaries) else 0.0
    # A deterministic displaced-boundary control makes the score interpretable:
    # dense text/grid ink can otherwise make almost any boundary look supported.
    shifted = np.roll(boundaries, shift=(17, 23), axis=(0, 1)) & valid_mask
    shifted_support = float(np.mean(near_edge[shifted])) if np.any(shifted) else 0.0
    return {
        "metric_kind": "same_scan_self_consistency_proxy_not_ground_truth",
        "interpretation_warning": (
            "Watershed and Canny both use the same scan; this score is not independent boundary accuracy."
        ),
        "tolerance_px": tolerance_px,
        "boundary_pixels": int(np.count_nonzero(boundaries)),
        "edge_supported_boundary_share": round(supported, 6),
        "shifted_control_share": round(shifted_support, 6),
        "support_lift_over_shifted_control": round(supported - shifted_support, 6),
    }


def control_point_location(point: dict[str, Any], control_data: dict[str, Any], bounds: Bounds) -> Point:
    size = int(control_data["coordinate_size"])
    lon, lat = bounds.pixel_to_lonlat(float(point["x"]), float(point["y"]), size, size)
    return Point(lon, lat)


def validate_point_records(
    data: dict[str, Any],
    *,
    expected_map_id: str,
    legend_codes: set[str],
    require_frozen_split: bool,
) -> None:
    if data.get("map_id") != expected_map_id:
        raise ValueError("Point-data map_id does not match the selected map")
    coordinate_size = data.get("coordinate_size")
    if not isinstance(coordinate_size, int) or isinstance(coordinate_size, bool) or coordinate_size <= 0:
        raise ValueError("Point-data coordinate_size must be a positive integer")
    if data.get("coordinate_space") not in {None, f"rectified_{coordinate_size}"}:
        raise ValueError("Point-data coordinate_space does not match coordinate_size")
    points = data.get("points")
    if not isinstance(points, list) or (require_frozen_split and not points):
        raise ValueError("Point-data points must be a list")
    for index, point in enumerate(points):
        if not isinstance(point, dict):
            raise ValueError(f"Point {index} must be an object")
        code = str(point.get("code", ""))
        if code not in legend_codes:
            raise ValueError(f"Point {index} has out-of-legend code: {code!r}")
        try:
            x = float(point["x"])
            y = float(point["y"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Point {index} has invalid coordinates") from error
        if not (math.isfinite(x) and math.isfinite(y) and 0 <= x < coordinate_size and 0 <= y < coordinate_size):
            raise ValueError(f"Point {index} lies outside the declared coordinate space")
    if require_frozen_split:
        test_indices = data.get("test_indices")
        if not isinstance(test_indices, list) or not test_indices:
            raise ValueError("Control data must declare a non-empty frozen test_indices list")
        if any(not isinstance(index, int) or isinstance(index, bool) for index in test_indices):
            raise ValueError("Control test_indices must contain integers")
        normalized = list(test_indices)
        if len(set(normalized)) != len(normalized):
            raise ValueError("Control test_indices must be unique")
        if any(index < 0 or index >= len(points) for index in normalized):
            raise ValueError("Control test_indices contains an out-of-range index")
        if len(normalized) >= len(points):
            raise ValueError("Control split must leave at least one training point")


def validate_ocr_payload(
    data: dict[str, Any],
    *,
    expected_map_id: str,
    legend_codes: set[str],
    input_sha256: str,
    config_sha256: str,
) -> None:
    validate_point_records(
        data,
        expected_map_id=expected_map_id,
        legend_codes=legend_codes,
        require_frozen_split=False,
    )
    if data.get("coordinate_space") != f"rectified_{data['coordinate_size']}":
        raise ValueError("OCR coordinate_space must explicitly match coordinate_size")
    supported_versions = {
        "multiscale-strict-v2",
        "multiresolution-accuracy-v3",
        "multiresolution-accuracy-v4",
    }
    if data.get("pipeline_version") not in supported_versions:
        raise ValueError("Unsupported OCR candidate pipeline_version")
    if data.get("anchor_kind") != "automatic_ocr_candidate":
        raise ValueError("OCR candidate anchor_kind must be automatic_ocr_candidate")
    input_metadata = data.get("input")
    config_metadata = data.get("config")
    if not isinstance(input_metadata, dict) or input_metadata.get("sha256") != input_sha256:
        raise ValueError("OCR candidates were generated from a different or unhashed input scan")
    if not isinstance(config_metadata, dict) or config_metadata.get("sha256") != config_sha256:
        raise ValueError("OCR candidates were generated from a different or unhashed map config")
    for index, point in enumerate(data["points"]):
        try:
            score = float(point["ocr_score"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"OCR point {index} has invalid ocr_score") from error
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(f"OCR point {index} has out-of-range ocr_score")
        if not isinstance(point.get("ocr_pass"), str) or not point["ocr_pass"]:
            raise ValueError(f"OCR point {index} has no OCR-pass provenance")
        method = point.get("match_method")
        expected_distance = {
            "exact": 0,
            "unique_edit_distance_1": 1,
            "unique_edit_distance_2": 2,
        }.get(method)
        if expected_distance is None:
            raise ValueError(f"OCR point {index} has unsupported match_method")
        if point.get("edit_distance") != expected_distance:
            raise ValueError(f"OCR point {index} has inconsistent edit_distance provenance")
        if not isinstance(point.get("ocr_text"), str) or not point["ocr_text"].strip():
            raise ValueError(f"OCR point {index} has no recognized-text provenance")
        normalized_code = normalize_code(str(point["code"]))
        normalized_text = normalize_code(str(point.get("ocr_text", "")))
        if edit_distance(normalized_text, normalized_code) != expected_distance:
            raise ValueError(f"OCR point {index} text does not support its declared edit distance")
        if method == "unique_edit_distance_2":
            if not (
                normalized_code.startswith("pg")
                and "+n" in normalized_code
                and normalized_text.startswith("pg")
                and "+n" in normalized_text
            ):
                raise ValueError(
                    f"OCR point {index} uses edit distance 2 outside the restricted Pg+N grammar"
                )
        if data.get("pipeline_version") == "multiresolution-accuracy-v4":
            is_single = point.get("single_character", False)
            if not isinstance(is_single, bool):
                raise ValueError(f"OCR point {index} has invalid single_character provenance")
            if is_single or str(point["code"]) == "N":
                try:
                    box_height = float(point["box_height"])
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"OCR point {index} has invalid single-N box height") from error
                if not (
                    is_single
                    and str(point["code"]) == "N"
                    and point["ocr_text"].strip() == "N"
                    and method == "exact"
                    and score >= 0.70
                    and box_height >= 10.0
                ):
                    raise ValueError(f"OCR point {index} violates the accuracy-v4 single-N gate")
    parameters = data.get("parameters")
    radius = parameters.get("spatial_deduplication_radius_px") if isinstance(parameters, dict) else None
    if not isinstance(radius, (int, float)) or isinstance(radius, bool) or float(radius) != 34.0:
        raise ValueError("OCR payload must declare the supported 34 px spatial deduplication radius")
    if data.get("pipeline_version") == "multiresolution-accuracy-v4":
        if parameters.get("single_n_minimum_ocr_score") != 0.70:
            raise ValueError("Accuracy-v4 OCR payload must declare the 0.70 single-N score gate")
        if parameters.get("single_n_minimum_box_height_px") != 10.0:
            raise ValueError("Accuracy-v4 OCR payload must declare the 10 px single-N height gate")
    for left_index, left in enumerate(data["points"]):
        for right_index in range(left_index + 1, len(data["points"])):
            right = data["points"][right_index]
            if str(left["code"]) == str(right["code"]):
                continue
            distance = math.hypot(float(left["x"]) - float(right["x"]), float(left["y"]) - float(right["y"]))
            if distance < float(radius):
                raise ValueError(
                    f"OCR points {left_index} and {right_index} violate spatial conflict abstention"
                )


def locate_feature_index(
    geometries: list[Any], point: Point, tolerance_degrees: float = 0.012
) -> int | None:
    covering = [index for index, geometry in enumerate(geometries) if geometry.covers(point)]
    if covering:
        # Prefer the smallest covering geometry if repaired pieces overlap locally.
        return min(covering, key=lambda index: geometries[index].area)
    if not geometries:
        return None
    nearest = min(range(len(geometries)), key=lambda index: geometries[index].distance(point))
    return nearest if geometries[nearest].distance(point) <= tolerance_degrees else None


def evaluate_semantic_holdout(
    features: list[dict[str, Any]], control_data: dict[str, Any], bounds: Bounds
) -> dict[str, Any]:
    geometries = [shape(feature["geometry"]) for feature in features]
    test_indices = [int(index) for index in control_data.get("test_indices", [])]
    top1 = 0
    top2 = 0
    located = 0
    errors: list[dict[str, Any]] = []
    for index in test_indices:
        point_record = control_data["points"][index]
        feature_index = locate_feature_index(
            geometries, control_point_location(point_record, control_data, bounds)
        )
        if feature_index is None:
            errors.append({"point_index": index, "expected": point_record["code"], "prediction": None})
            continue
        located += 1
        properties = features[feature_index]["properties"]
        candidates = [
            properties.get("nearest_legend_code_candidate"),
            properties.get("runner_up_legend_code_candidate"),
        ]
        expected = point_record["code"]
        top1 += candidates[0] == expected
        top2 += expected in candidates
        if candidates[0] != expected:
            errors.append(
                {
                    "point_index": index,
                    "expected": expected,
                    "prediction": candidates[0],
                    "runner_up": candidates[1],
                }
            )
    denominator = max(len(test_indices), 1)
    return {
        "protocol": control_data.get("split_note"),
        "warning": "Printed-label holdout evaluates colour candidates before manual anchors are applied.",
        "test_points": len(test_indices),
        "located_points": located,
        "top1_accuracy": round(top1 / denominator, 6),
        "top2_accuracy": round(top2 / denominator, 6),
        "errors": errors,
    }


def wilson_interval(correct: int, total: int, z: float = 1.96) -> list[float] | None:
    if total <= 0:
        return None
    proportion = correct / total
    denominator = 1.0 + z * z / total
    centre = proportion + z * z / (2 * total)
    radius = z * math.sqrt(
        (proportion * (1.0 - proportion) + z * z / (4 * total)) / total
    )
    return [
        round((centre - radius) / denominator, 6),
        round((centre + radius) / denominator, 6),
    ]


def evaluate_semantic_style_model(
    model: Any,
    rectified_bgr: np.ndarray,
    control_data: dict[str, Any],
) -> tuple[dict[str, Any], dict[int, list[str]]]:
    test_indices = [int(index) for index in control_data.get("test_indices", [])]
    test_points = [control_data["points"][index] for index in test_indices]
    predictions = model.predict_topk(
        rectified_bgr,
        test_points,
        coordinate_size=float(control_data["coordinate_size"]),
        k=3,
    )
    top1 = 0
    top3 = 0
    rows: list[dict[str, Any]] = []
    rankings: dict[int, list[str]] = {}
    for point_index, point, prediction in zip(test_indices, test_points, predictions):
        expected = str(point["code"])
        codes = list(prediction.top_codes)
        rankings[point_index] = codes
        top1 += codes[0] == expected
        top3 += expected in codes
        rows.append(
            {
                "point_index": point_index,
                "expected": expected,
                "top3": codes,
                "rank_scores": [round(float(value), 6) for value in prediction.rank_scores],
            }
        )
    total = len(test_indices)
    metrics = {
        "protocol": (
            f"Fixed {model.training_anchor_count_}-fit / {total}-regression same-map split; "
            "regression points are excluded from fitting"
        ),
        "model": "ExtraTrees compact-r21 (0.75) plus RBF-SVM Lab-r11 (0.25) rank ensemble",
        "training_points": model.training_anchor_count_,
        "test_points": total,
        "top1_correct": top1,
        "top1_accuracy": round(top1 / max(total, 1), 6),
        "top1_wilson_95": wilson_interval(top1, total),
        "top3_correct": top3,
        "top3_accuracy": round(top3 / max(total, 1), 6),
        "predictions": rows,
        "status": "review_only_not_auto_confirmed",
        "warning": (
            "This is a reused same-map sparse-point regression holdout, not cross-sheet, blind, or "
            "polygon-complete validation. "
            "The model candidates must remain review-required."
        ),
    }
    return metrics, rankings


def apply_semantic_style_candidates(
    features: list[dict[str, Any]],
    model: Any,
    rectified_bgr: np.ndarray,
    bounds: Bounds,
) -> dict[str, Any]:
    points: list[dict[str, float]] = []
    geometries = [shape(feature["geometry"]) for feature in features]
    for geometry in geometries:
        representative = geometry.representative_point()
        x = (representative.x - bounds.west) / (bounds.east - bounds.west) * rectified_bgr.shape[1]
        y = (bounds.north - representative.y) / (bounds.north - bounds.south) * rectified_bgr.shape[0]
        points.append({"x": float(x), "y": float(y)})
    predictions = model.predict_topk(
        rectified_bgr,
        points,
        coordinate_size=float(rectified_bgr.shape[1]),
        k=3,
    )
    for feature, prediction in zip(features, predictions):
        properties = feature["properties"]
        properties["style_model_top3_candidates"] = list(prediction.top_codes)
        properties["style_model_rank_scores"] = [
            round(float(value), 6) for value in prediction.rank_scores
        ]
        properties["style_model_status"] = prediction.status
        properties["style_model_provenance"] = prediction.provenance
    return {
        "training_anchor_points": model.training_anchor_count_,
        "features_with_review_candidates": len(predictions),
        "candidate_count_per_feature": len(predictions[0].top_codes) if predictions else 0,
        "status": "automatic_style_model_requires_review",
        "provenance_warning": (
            "Sparse same-sheet anchors calibrate style proposals only; no style-model label is auto-confirmed."
        ),
    }


def apply_printed_label_anchors(
    features: list[dict[str, Any]], control_data: dict[str, Any], bounds: Bounds
) -> dict[str, Any]:
    """Attach manually transcribed printed map codes without pretending they are ML output."""
    geometries = [shape(feature["geometry"]) for feature in features]
    votes: dict[int, Counter[str]] = defaultdict(Counter)
    assigned_points = 0
    for point_record in control_data["points"]:
        feature_index = locate_feature_index(
            geometries, control_point_location(point_record, control_data, bounds)
        )
        if feature_index is None:
            continue
        assigned_points += 1
        votes[feature_index][str(point_record["code"])] += 1

    anchored_indices: list[int] = []
    conflicts = 0
    for feature_index, code_votes in votes.items():
        total = sum(code_votes.values())
        code, count = code_votes.most_common(1)[0]
        agreement = count / total
        properties = features[feature_index]["properties"]
        properties["printed_label_code_votes"] = dict(code_votes)
        properties["printed_label_seed_count"] = total
        properties["printed_label_agreement"] = round(agreement, 3)
        if agreement == 1.0:
            properties["legend_code_manual_anchor"] = code
            properties["classification_status"] = "manual_label_anchor_boundary_requires_review"
            properties["semantic_provenance"] = "printed_label_control_point"
            anchored_indices.append(feature_index)
        else:
            properties["classification_status"] = "conflicting_printed_labels_requires_review"
            properties["semantic_provenance"] = "printed_label_control_point_conflict"
            conflicts += 1

    anchored_union = unary_union([geometries[index] for index in anchored_indices]) if anchored_indices else None
    sheet = box(bounds.west, bounds.south, bounds.east, bounds.north)
    return {
        "control_points": len(control_data["points"]),
        "assigned_control_points": assigned_points,
        "features_with_printed_labels": len(votes),
        "manual_anchor_features": len(anchored_indices),
        "conflicting_features": conflicts,
        "manual_anchor_associated_polygon_area_share": round(
            anchored_union.intersection(sheet).area / sheet.area if anchored_union is not None else 0.0,
            6,
        ),
        "provenance_warning": (
            "Manual anchors verify a printed code at one point. The associated whole-polygon area is not "
            "independently verified semantic area and its automatic boundary still requires review."
        ),
    }


def greedy_ocr_control_matches(
    ocr_data: dict[str, Any],
    control_data: dict[str, Any],
    control_indices: list[int],
    maximum_distance_px: float,
) -> list[tuple[int, int]]:
    """Match OCR detections to controls by position only, one-to-one."""
    possible_pairs = sorted(
        (
            math.hypot(
                float(ocr_point["x"]) - float(control_data["points"][control_index]["x"]),
                float(ocr_point["y"]) - float(control_data["points"][control_index]["y"]),
            ),
            ocr_index,
            control_index,
        )
        for ocr_index, ocr_point in enumerate(ocr_data["points"])
        for control_index in control_indices
    )
    matches: list[tuple[int, int]] = []
    used_ocr: set[int] = set()
    used_controls: set[int] = set()
    for distance, ocr_index, control_index in possible_pairs:
        if distance > maximum_distance_px:
            break
        if ocr_index in used_ocr or control_index in used_controls:
            continue
        used_ocr.add(ocr_index)
        used_controls.add(control_index)
        matches.append((ocr_index, control_index))
    return matches


def evaluate_ocr_against_manual_controls(
    ocr_data: dict[str, Any], control_data: dict[str, Any], maximum_distance_px: float = 85.0
) -> dict[str, Any]:
    if int(ocr_data["coordinate_size"]) != int(control_data["coordinate_size"]):
        raise ValueError("OCR and manual control points must use the same coordinate size")

    def evaluate_subset(control_indices: list[int]) -> dict[str, Any]:
        # One-to-one spatial assignment prevents duplicate detections from
        # inflating either precision or recall. Codes are read only for scoring.
        matches = greedy_ocr_control_matches(
            ocr_data, control_data, control_indices, maximum_distance_px
        )
        correct = 0
        exact_matched = 0
        exact_correct = 0
        for ocr_index, control_index in matches:
            ocr_point = ocr_data["points"][ocr_index]
            control_point = control_data["points"][control_index]
            is_correct = str(ocr_point["code"]) == str(control_point["code"])
            correct += is_correct
            if ocr_point.get("match_method") == "exact":
                exact_matched += 1
                exact_correct += is_correct
        matched = len(matches)
        return {
            "controls": len(control_indices),
            "matched_controls": matched,
            "correct_matched_controls": correct,
            "precision_on_matched_controls": round(correct / matched, 6) if matched else None,
            "control_recall": round(matched / max(len(control_indices), 1), 6),
            "exact_matches_checked": exact_matched,
            "exact_match_precision": round(exact_correct / exact_matched, 6) if exact_matched else None,
        }

    all_indices = list(range(len(control_data["points"])))
    all_metrics = evaluate_subset(all_indices)
    test_indices = [int(index) for index in control_data.get("test_indices", [])]
    development_indices = [index for index in all_indices if index not in set(test_indices)]
    return {
        "protocol": f"Nearest manually transcribed printed label within {maximum_distance_px:g} px on rectified map",
        "ocr_candidates": len(ocr_data["points"]),
        "matched_manual_controls": all_metrics["matched_controls"],
        "matching_policy": "Greedy nearest-distance one-to-one matching",
        "correct_matched_controls": all_metrics["correct_matched_controls"],
        "precision_on_matched_controls": all_metrics["precision_on_matched_controls"],
        "unique_manual_controls_matched": all_metrics["matched_controls"],
        "manual_control_recall": all_metrics["control_recall"],
        "exact_matches_checked": all_metrics["exact_matches_checked"],
        "exact_match_precision": all_metrics["exact_match_precision"],
        "development_subset": evaluate_subset(development_indices),
        "predefined_20_point_subset": evaluate_subset(test_indices),
        "warning": (
            "Precision applies only to spatially matched candidates; unmatched OCR candidates are unverified. "
            "The fixed subset is a reused same-map regression holdout, not an external-map blind test."
        ),
    }


def evaluate_hybrid_semantic_holdout(
    features: list[dict[str, Any]],
    ocr_data: dict[str, Any],
    control_data: dict[str, Any],
    bounds: Bounds,
    maximum_distance_px: float = 85.0,
    fallback_rankings: dict[int, list[str]] | None = None,
) -> dict[str, Any]:
    """Evaluate OCR-first semantics with a fixed model or colour fallback."""
    if int(ocr_data["coordinate_size"]) != int(control_data["coordinate_size"]):
        raise ValueError("OCR and manual control points must use the same coordinate size")
    geometries = [shape(feature["geometry"]) for feature in features]
    test_indices = [int(index) for index in control_data.get("test_indices", [])]
    matches = greedy_ocr_control_matches(
        ocr_data, control_data, test_indices, maximum_distance_px
    )
    ocr_by_control = {control_index: ocr_index for ocr_index, control_index in matches}
    top1 = 0
    top3 = 0
    ocr_predictions = 0
    ocr_correct = 0
    fallback_predictions = 0
    errors: list[dict[str, Any]] = []
    for control_index in test_indices:
        control_point = control_data["points"][control_index]
        expected = str(control_point["code"])
        fallback_codes: list[str] = []
        if fallback_rankings is not None:
            fallback_codes = list(fallback_rankings.get(control_index, []))
            fallback_source = "fixed_style_model_fallback"
        else:
            feature_index = locate_feature_index(
                geometries, control_point_location(control_point, control_data, bounds)
            )
            if feature_index is not None:
                properties = features[feature_index]["properties"]
                fallback_codes = [
                    code
                    for code in (
                        properties.get("nearest_legend_code_candidate"),
                        properties.get("runner_up_legend_code_candidate"),
                    )
                    if code is not None
                ]
            fallback_source = "colour_fallback"
        if control_index in ocr_by_control:
            ocr_predictions += 1
            ocr_code = str(ocr_data["points"][ocr_by_control[control_index]]["code"])
            ranking = [ocr_code] + [code for code in fallback_codes if code != ocr_code]
            source = "ocr"
            ocr_correct += ocr_code == expected
        else:
            fallback_predictions += bool(fallback_codes)
            ranking = fallback_codes
            source = fallback_source
        prediction = ranking[0] if ranking else None
        top1 += prediction == expected
        top3 += expected in ranking[:3]
        if prediction != expected:
            errors.append(
                {
                    "point_index": control_index,
                    "expected": expected,
                    "prediction": prediction,
                    "top3": ranking[:3],
                    "source": source,
                }
            )
    denominator = max(len(test_indices), 1)
    return {
        "protocol": (
            f"Fixed reused {len(test_indices)}-point same-map regression holdout; one-to-one OCR within "
            f"{maximum_distance_px:g}px, "
            f"{'fixed style model' if fallback_rankings is not None else 'colour candidate'} otherwise"
        ),
        "test_points": len(test_indices),
        "correct_predictions": top1,
        "top1_accuracy": round(top1 / denominator, 6),
        "top1_wilson_95": wilson_interval(top1, len(test_indices)),
        "top3_correct_predictions": top3,
        "top3_accuracy": round(top3 / denominator, 6),
        "ocr_predictions": ocr_predictions,
        "ocr_correct_predictions": ocr_correct,
        "ocr_precision_on_matched_test_points": round(ocr_correct / ocr_predictions, 6)
        if ocr_predictions
        else None,
        "fallback_method": "fixed_style_model" if fallback_rankings is not None else "colour",
        "fallback_predictions": fallback_predictions,
        "colour_fallback_predictions": fallback_predictions if fallback_rankings is None else 0,
        "style_model_fallback_predictions": fallback_predictions
        if fallback_rankings is not None
        else 0,
        "errors": errors,
        "warning": (
            "This measures predictions at printed-label points, not polygon-complete semantic accuracy. "
            "It is a reused internal same-map regression holdout; unmatched OCR candidates remain unverified."
        ),
    }


def apply_ocr_label_candidates(
    features: list[dict[str, Any]], ocr_data: dict[str, Any], bounds: Bounds
) -> dict[str, Any]:
    geometries = [shape(feature["geometry"]) for feature in features]
    votes: dict[int, Counter[str]] = defaultdict(Counter)
    scores: dict[int, list[float]] = defaultdict(list)
    evidence: dict[int, list[dict[str, Any]]] = defaultdict(list)
    assigned = 0
    for point_record in ocr_data["points"]:
        feature_index = locate_feature_index(
            geometries, control_point_location(point_record, ocr_data, bounds)
        )
        if feature_index is None:
            continue
        assigned += 1
        votes[feature_index][str(point_record["code"])] += 1
        scores[feature_index].append(float(point_record.get("ocr_score", 0.0)))
        evidence[feature_index].append(
            {
                key: point_record.get(key)
                for key in (
                    "code",
                    "ocr_text",
                    "ocr_score",
                    "match_method",
                    "edit_distance",
                    "ocr_pass",
                    "ocr_passes",
                    "ensemble_support",
                    "raw_ensemble_support",
                    "ocr_resolution",
                    "single_character",
                    "box_height",
                )
                if point_record.get(key) is not None
            }
        )

    candidate_indices: list[int] = []
    conflicts = 0
    agreements_with_manual = 0
    disagreements_with_manual = 0
    withheld_for_manual_conflict = 0
    for feature_index, code_votes in votes.items():
        properties = features[feature_index]["properties"]
        properties["ocr_label_code_votes"] = dict(code_votes)
        properties["ocr_label_seed_count"] = sum(code_votes.values())
        properties["ocr_score_mean"] = round(float(np.mean(scores[feature_index])), 4)
        properties["ocr_detection_evidence"] = evidence[feature_index]
        if len(code_votes) != 1:
            properties["ocr_semantic_status"] = "conflicting_ocr_codes_requires_review"
            conflicts += 1
            continue
        code = next(iter(code_votes))
        manual_code = properties.get("legend_code_manual_anchor")
        if manual_code is not None:
            agrees = manual_code == code
            properties["ocr_agrees_with_manual_label"] = agrees
            agreements_with_manual += agrees
            disagreements_with_manual += not agrees
            continue
        if properties.get("printed_label_seed_count", 0) > 0:
            properties["ocr_semantic_status"] = "withheld_due_to_conflicting_manual_label_anchors"
            withheld_for_manual_conflict += 1
            continue
        properties["legend_code_ocr_candidate"] = code
        properties["ocr_semantic_status"] = "automatic_ocr_legend_candidate_requires_review"
        properties["ocr_semantic_provenance"] = (
            f"automatic_ocr:{ocr_data['pipeline_version']}"
        )
        candidate_indices.append(feature_index)

    candidate_union = unary_union([geometries[index] for index in candidate_indices]) if candidate_indices else None
    sheet = box(bounds.west, bounds.south, bounds.east, bounds.north)
    return {
        "ocr_points": len(ocr_data["points"]),
        "assigned_ocr_points": assigned,
        "features_with_ocr_codes": len(votes),
        "new_ocr_candidate_features": len(candidate_indices),
        "conflicting_ocr_features": conflicts,
        "agreements_with_manual_features": agreements_with_manual,
        "disagreements_with_manual_features": disagreements_with_manual,
        "withheld_due_to_manual_anchor_conflict_features": withheld_for_manual_conflict,
        "new_ocr_candidate_sheet_area_share": round(
            candidate_union.intersection(sheet).area / sheet.area if candidate_union is not None else 0.0,
            6,
        ),
        "provenance_warning": "OCR codes are automatic candidates and are never written as manual anchors.",
    }


def semantic_coverage_summary(
    features: list[dict[str, Any]], bounds: Bounds
) -> dict[str, Any]:
    geometries = [shape(feature["geometry"]) for feature in features]
    manual = [
        geometry
        for feature, geometry in zip(features, geometries)
        if feature["properties"].get("legend_code_manual_anchor") is not None
    ]
    ocr = [
        geometry
        for feature, geometry in zip(features, geometries)
        if feature["properties"].get("legend_code_ocr_candidate") is not None
    ]
    sheet = box(bounds.west, bounds.south, bounds.east, bounds.north)

    def area_share(items: list[Any]) -> float:
        return unary_union(items).intersection(sheet).area / sheet.area if items else 0.0

    manual_conflicts = [
        geometry
        for feature, geometry in zip(features, geometries)
        if feature["properties"].get("classification_status") == "conflicting_printed_labels_requires_review"
    ]
    ocr_only_conflicts = [
        geometry
        for feature, geometry in zip(features, geometries)
        if feature["properties"].get("ocr_semantic_status") == "conflicting_ocr_codes_requires_review"
        and feature["properties"].get("classification_status") == "automatic_colour_match_requires_review"
    ]
    ocr_conflicts_on_manual_anchors = sum(
        feature["properties"].get("ocr_semantic_status") == "conflicting_ocr_codes_requires_review"
        and feature["properties"].get("legend_code_manual_anchor") is not None
        for feature in features
    )
    ocr_evidence_on_manual_conflicts = sum(
        feature["properties"].get("classification_status") == "conflicting_printed_labels_requires_review"
        and feature["properties"].get("ocr_semantic_status") is not None
        for feature in features
    )
    reviewed_indices = {
        index
        for index, feature in enumerate(features)
        if feature["properties"].get("legend_code_manual_anchor") is not None
        or feature["properties"].get("legend_code_ocr_candidate") is not None
        or feature["properties"].get("classification_status") == "conflicting_printed_labels_requires_review"
        or feature["properties"].get("ocr_semantic_status") == "conflicting_ocr_codes_requires_review"
    }
    return {
        "total_polygon_features": len(features),
        "manual_label_anchor_features": len(manual),
        "automatic_ocr_candidate_features": len(ocr),
        "manual_anchor_conflict_features": len(manual_conflicts),
        "ocr_only_conflict_features": len(ocr_only_conflicts),
        "ocr_conflicts_on_manual_anchor_features": ocr_conflicts_on_manual_anchors,
        "ocr_evidence_on_manual_conflict_features": ocr_evidence_on_manual_conflicts,
        "colour_only_review_features": len(features) - len(reviewed_indices),
        "manual_anchor_associated_polygon_area_share": round(area_share(manual), 6),
        "automatic_ocr_candidate_sheet_area_share": round(area_share(ocr), 6),
        "combined_manual_or_ocr_sheet_area_share": round(area_share(manual + ocr), 6),
        "interpretation_warning": (
            "Coverage is the area of automatic polygons associated with local label anchors, not independently "
            "verified semantic accuracy or boundary accuracy."
        ),
        "acceptance_policy": "Manual anchors, OCR candidates, conflicts and colour-only proposals remain separate.",
    }


def line_angle(segment: tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = segment
    return math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0


def angle_distance(a: float, b: float) -> float:
    delta = abs(a - b) % 180.0
    return min(delta, 180.0 - delta)


def extract_red_line_candidates(
    rectified_bgr: np.ndarray, bounds: Bounds, max_features: int = 450
) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, Any]]:
    b, g, r = cv2.split(rectified_bgr.astype(np.int16))
    red_excess = r - np.maximum(g, b)
    red_mask = np.uint8((red_excess > 30) & (r > 105)) * 255
    density = cv2.boxFilter(red_mask, cv2.CV_32F, (11, 11), normalize=True)
    thin_red = np.uint8((red_mask > 0) & (density < 185)) * 255
    thin_red = cv2.morphologyEx(thin_red, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    raw = cv2.HoughLinesP(
        thin_red,
        rho=1,
        theta=np.pi / 360.0,
        threshold=24,
        minLineLength=max(24, rectified_bgr.shape[0] // 65),
        maxLineGap=max(5, rectified_bgr.shape[0] // 220),
    )
    candidates: list[tuple[float, tuple[int, int, int, int]]] = []
    if raw is not None:
        for x1, y1, x2, y2 in raw[:, 0, :]:
            segment = (int(x1), int(y1), int(x2), int(y2))
            length = math.hypot(x2 - x1, y2 - y1)
            candidates.append((length, segment))
    candidates.sort(reverse=True)

    kept: list[tuple[float, tuple[int, int, int, int]]] = []
    for length, segment in candidates:
        x1, y1, x2, y2 = segment
        midpoint = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        angle = line_angle(segment)
        duplicate = False
        for _, existing in kept:
            ex1, ey1, ex2, ey2 = existing
            existing_midpoint = ((ex1 + ex2) / 2.0, (ey1 + ey2) / 2.0)
            if (
                math.dist(midpoint, existing_midpoint) < 12.0
                and angle_distance(angle, line_angle(existing)) < 7.0
            ):
                duplicate = True
                break
        if not duplicate:
            kept.append((length, segment))
    exported = kept[:max_features]

    height, width = red_mask.shape
    features: list[dict[str, Any]] = []
    for feature_id, (length, (x1, y1, x2, y2)) in enumerate(exported):
        coordinates = [
            bounds.pixel_to_lonlat(x1, y1, width, height),
            bounds.pixel_to_lonlat(x2, y2, width, height),
        ]
        features.append(
            {
                "type": "Feature",
                "id": feature_id,
                "properties": {
                    "id": feature_id,
                    "kind": "red_linear_feature_candidate",
                    "review_status": "unverified",
                    "length_px": round(length, 2),
                    "angle_deg": round(line_angle((x1, y1, x2, y2)), 2),
                },
                "geometry": {"type": "LineString", "coordinates": coordinates},
            }
        )
    statistics = {
        "raw_hough_segments": len(candidates),
        "deduplicated_segments": len(kept),
        "exported_segments": len(features),
        "export_limit": max_features,
        "truncated": len(kept) > max_features,
    }
    return features, thin_red, statistics


def geojson_collection(features: list[dict[str, Any]], metadata: dict[str, Any]) -> dict[str, Any]:
    return {"type": "FeatureCollection", "metadata": metadata, "features": features}


def write_world_files(image_path: Path, bounds: Bounds, size: int) -> None:
    # Destination pixel centres (0, 0) and (size-1, size-1) were assigned to
    # the four sheet corners during rectification; keep the sidecar identical.
    x_resolution = (bounds.east - bounds.west) / max(size - 1, 1)
    y_resolution = -(bounds.north - bounds.south) / max(size - 1, 1)
    world = "\n".join(
        [
            f"{x_resolution:.12f}",
            "0.0",
            "0.0",
            f"{y_resolution:.12f}",
            f"{bounds.west:.12f}",
            f"{bounds.north:.12f}",
        ]
    )
    image_path.with_suffix(".jgw").write_text(world + "\n", encoding="ascii")
    image_path.with_suffix(".prj").write_text(WGS84_WKT + "\n", encoding="ascii")


def rasterize_polygon_features(
    features: list[dict[str, Any]], bounds: Bounds, width: int, height: int
) -> np.ndarray:
    """Rasterize the final exported GeoJSON geometry for an honest overlay."""
    result = np.full((height, width), -1, dtype=np.int16)

    def ring_to_pixels(ring: list[list[float]] | tuple[tuple[float, float], ...]) -> np.ndarray:
        points: list[list[int]] = []
        for lon, lat in ring:
            x = round((lon - bounds.west) / (bounds.east - bounds.west) * (width - 1))
            y = round((bounds.north - lat) / (bounds.north - bounds.south) * (height - 1))
            points.append([int(x), int(y)])
        return np.asarray(points, dtype=np.int32)

    for feature in features:
        class_id = int(feature["properties"]["class_id"])
        geometry = feature["geometry"]
        polygons = [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]
        for polygon in polygons:
            if not polygon:
                continue
            outer = ring_to_pixels(polygon[0])
            x0 = max(0, int(np.min(outer[:, 0])))
            y0 = max(0, int(np.min(outer[:, 1])))
            x1 = min(width - 1, int(np.max(outer[:, 0])))
            y1 = min(height - 1, int(np.max(outer[:, 1])))
            if x1 < x0 or y1 < y0:
                continue
            offset = np.asarray([x0, y0], dtype=np.int32)
            mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.uint8)
            cv2.fillPoly(mask, [outer - offset], 255)
            for hole in polygon[1:]:
                cv2.fillPoly(mask, [ring_to_pixels(hole) - offset], 0)
            view = result[y0 : y1 + 1, x0 : x1 + 1]
            view[mask > 0] = class_id
    return result


def make_quicklooks(
    output: Path,
    rectified: np.ndarray,
    labels: np.ndarray,
    centres_bgr: np.ndarray,
    polygon_features: list[dict[str, Any]],
    line_features: list[dict[str, Any]],
    bounds: Bounds,
) -> None:
    quantized = centres_bgr[labels].astype(np.uint8)
    write_image(output / "02_colour_clusters.png", quantized)

    height, width = labels.shape
    final_raster = rasterize_polygon_features(polygon_features, bounds, width, height)
    missing = final_raster < 0
    candidate_colours = np.full_like(rectified, (30, 30, 30))
    candidate_colours[~missing] = centres_bgr[final_raster[~missing]]
    boundary = np.zeros(labels.shape, dtype=bool)
    boundary[:, 1:] |= final_raster[:, 1:] != final_raster[:, :-1]
    boundary[1:, :] |= final_raster[1:, :] != final_raster[:-1, :]
    overlay = cv2.addWeighted(rectified, 0.58, candidate_colours, 0.42, 0)
    overlay[boundary] = (25, 25, 25)
    overlay[missing & ~boundary] = cv2.addWeighted(
        rectified[missing & ~boundary], 0.65, np.full_like(rectified[missing & ~boundary], (30, 30, 30)), 0.35, 0
    )
    write_image(
        output / "03_polygon_candidate_overlay.jpg",
        overlay,
        [cv2.IMWRITE_JPEG_QUALITY, 94],
    )

    panel_size = 760
    panels: list[np.ndarray] = []
    for caption, image in [
        ("1. RECTIFIED SCAN", rectified),
        ("2. AUTOMATIC COLOUR CLUSTERS", quantized),
        ("3. POLYGON CANDIDATE OVERLAY", overlay),
    ]:
        panel = cv2.resize(image, (panel_size, panel_size), interpolation=cv2.INTER_AREA)
        cv2.rectangle(panel, (0, 0), (panel_size, 42), (18, 24, 34), cv2.FILLED)
        cv2.putText(panel, caption, (16, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 245, 245), 2, cv2.LINE_AA)
        panels.append(panel)
    comparison = np.hstack(panels)
    write_image(output / "00_comparison.jpg", comparison, [cv2.IMWRITE_JPEG_QUALITY, 94])

    line_overlay = overlay.copy()

    def lonlat_to_pixel(lon: float, lat: float) -> tuple[int, int]:
        x = round((lon - bounds.west) / (bounds.east - bounds.west) * (width - 1))
        y = round((bounds.north - lat) / (bounds.north - bounds.south) * (height - 1))
        return int(x), int(y)

    for feature in line_features:
        coordinates = feature["geometry"]["coordinates"]
        p1 = lonlat_to_pixel(*coordinates[0])
        p2 = lonlat_to_pixel(*coordinates[1])
        cv2.line(line_overlay, p1, p2, (255, 255, 0), 2, cv2.LINE_AA)
    write_image(
        output / "04_line_candidates_overlay.jpg",
        line_overlay,
        [cv2.IMWRITE_JPEG_QUALITY, 94],
    )


def make_confirmed_semantic_overlay(
    output: Path,
    rectified: np.ndarray,
    polygon_features: list[dict[str, Any]],
    legend: list[dict[str, Any]],
    bounds: Bounds,
) -> None:
    code_to_index = {str(item["code"]): index for index, item in enumerate(legend)}

    def render(property_names: tuple[str, ...], filename: str) -> None:
        destination = output / filename
        selected: list[dict[str, Any]] = []
        for feature in polygon_features:
            code = next(
                (
                    feature["properties"].get(name)
                    for name in property_names
                    if feature["properties"].get(name) is not None
                ),
                None,
            )
            if code not in code_to_index:
                continue
            selected.append(
                {
                    "type": "Feature",
                    "properties": {"class_id": code_to_index[code]},
                    "geometry": feature["geometry"],
                }
            )
        if not selected:
            destination.unlink(missing_ok=True)
            return
        height, width = rectified.shape[:2]
        raster = rasterize_polygon_features(selected, bounds, width, height)
        present = raster >= 0
        colours = np.asarray([item["bgr"] for item in legend], dtype=np.uint8)
        gray = cv2.cvtColor(cv2.cvtColor(rectified, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        overlay = cv2.addWeighted(rectified, 0.55, gray, 0.45, 0)
        overlay[present] = cv2.addWeighted(
            rectified[present], 0.42, colours[raster[present]], 0.58, 0
        )
        boundary = label_boundaries(raster)
        overlay[boundary & present] = (20, 20, 20)
        write_image(destination, overlay, [cv2.IMWRITE_JPEG_QUALITY, 94])

    render(("legend_code_manual_anchor",), "05_confirmed_semantic_overlay.jpg")
    if any(feature["properties"].get("legend_code_ocr_candidate") for feature in polygon_features):
        render(
            ("legend_code_manual_anchor", "legend_code_ocr_candidate"),
            "06_ocr_semantic_candidates_overlay.jpg",
        )
    else:
        (output / "06_ocr_semantic_candidates_overlay.jpg").unlink(missing_ok=True)


def write_classes_csv(path: Path, classes: list[dict[str, Any]]) -> None:
    if not classes:
        return
    fields = list(classes[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(classes)


def write_viewer(path: Path, title: str, metrics: dict[str, Any]) -> None:
    safe_title = escape(title, quote=True)
    anchor_metrics = metrics.get("semantic_anchors") or {}
    ocr_metrics = metrics.get("ocr_anchors") or {}
    coverage_metrics = metrics.get("semantic_coverage") or {}
    hybrid_metrics = metrics.get("hybrid_semantic_holdout") or {}
    summary = (
        f"{metrics['qa']['polygon_count']} polygons; "
        f"{metrics['qa']['retained_pixel_coverage_on_valid_data'] * 100:.1f}% retained valid-data coverage; "
        f"{anchor_metrics.get('manual_anchor_features', 0)} polygons with manual label anchors; "
        f"{ocr_metrics.get('new_ocr_candidate_features', 0)} additional OCR candidates; "
        f"{coverage_metrics.get('combined_manual_or_ocr_sheet_area_share', 0) * 100:.1f}% polygon area associated with labels (not accuracy); "
        f"fixed-point hybrid top-1/top-3 "
        f"{hybrid_metrics.get('top1_accuracy', 0) * 100:.0f}%/{hybrid_metrics.get('top3_accuracy', 0) * 100:.0f}%"
    )
    semantic_option = (
        '<option value="05_confirmed_semantic_overlay.jpg">Manual label anchors</option>'
        if (path.parent / "05_confirmed_semantic_overlay.jpg").exists()
        else ""
    )
    ocr_option = (
        '<option value="06_ocr_semantic_candidates_overlay.jpg">Manual + OCR semantic candidates</option>'
        if (path.parent / "06_ocr_semantic_candidates_overlay.jpg").exists()
        else ""
    )
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'self'; img-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; object-src 'none'; base-uri 'none'">
<title>{safe_title} - vectorization PoC</title>
<style>
body{{margin:0;background:#111827;color:#e5e7eb;font:15px system-ui,sans-serif}}main{{max-width:1180px;margin:auto;padding:22px}}
h1{{font-size:23px;margin:0 0 5px}}p{{color:#aab4c4}}.controls{{display:flex;gap:16px;align-items:center;flex-wrap:wrap;margin:16px 0}}
.map{{position:relative;width:min(100%,1000px);aspect-ratio:1;background:#fff;overflow:hidden;border-radius:10px;box-shadow:0 8px 30px #0008}}
.map img{{position:absolute;inset:0;width:100%;height:100%;object-fit:contain}}#result{{opacity:.64}}input{{width:260px}}button{{padding:7px 12px}}
code{{color:#93c5fd}}.note{{max-width:1000px;font-size:13px}}
</style></head><body><main><h1>{safe_title}</h1><p>{summary}</p>
<div class="controls"><label>Layer <select id="layer"><option value="03_polygon_candidate_overlay.jpg">Polygon candidates</option><option value="02_colour_clusters.png">Colour clusters</option><option value="04_line_candidates_overlay.jpg">Line candidates</option>{semantic_option}{ocr_option}</select></label><label>Result opacity <input id="opacity" type="range" min="0" max="100" value="64"></label>
<button id="toggle">Show/hide result</button></div>
<div class="map"><img src="01_rectified.jpg" alt="Rectified source"><img id="result" src="03_polygon_candidate_overlay.jpg" alt="Vectorization overlay"></div>
<p class="note">In "Line candidates" mode, cyan segments are automatically detected red linear-feature candidates, not confirmed faults. Colour and style-model labels remain review candidates. "Manual label anchors" shows automatic polygons containing manually transcribed unit codes; their full boundaries still require review. "Manual + OCR" additionally shows strict-whitelist RapidOCR candidates. Hybrid accuracy is measured on a reused fixed 20-point regression set from this same sheet, not over full polygon area or independent maps. For GIS, open <code>geological_unit_candidates.geojson</code> and <code>red_line_candidates.geojson</code>.</p>
<script>const r=document.querySelector('#result'),s=document.querySelector('#opacity'),l=document.querySelector('#layer');s.oninput=()=>r.style.opacity=s.value/100;l.onchange=()=>r.src=l.value;document.querySelector('#toggle').onclick=()=>r.style.display=r.style.display==='none'?'block':'none';</script>
</main></body></html>"""
    path.write_text(html, encoding="utf-8")


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    if args.work_size < 256 or args.work_size > 4096:
        raise ValueError("--work-size must be between 256 and 4096")
    if args.clusters < 2 or args.clusters > 64:
        raise ValueError("--clusters must be between 2 and 64")
    if (
        args.majority_kernel < 1
        or args.majority_kernel % 2 == 0
        or args.majority_kernel > args.work_size
    ):
        raise ValueError("--majority-kernel must be a positive odd integer no larger than --work-size")
    if args.watershed_radius < 0 or args.watershed_radius > 16:
        raise ValueError("--watershed-radius must be between 0 and 16")
    if args.watershed_blur_kernel < 0 or (
        args.watershed_blur_kernel > 0 and args.watershed_blur_kernel % 2 == 0
    ):
        raise ValueError("--watershed-blur-kernel must be zero or a positive odd integer")
    if args.watershed_preserve_min_area < 0:
        raise ValueError("--watershed-preserve-min-area must be non-negative")
    if args.frame_margin < 0 or args.frame_margin * 2 >= args.work_size:
        raise ValueError("--frame-margin must leave a non-empty map interior")

    reject_core_input_output_aliases(
        args.output,
        [args.input, args.config, args.control_points, args.ocr_points],
    )

    config_bytes = args.config.read_bytes()
    input_bytes = args.input.read_bytes()
    config_digest = hashlib.sha256(config_bytes).hexdigest()
    input_digest = hashlib.sha256(input_bytes).hexdigest()
    config = json.loads(config_bytes.decode("utf-8"))
    legend_codes = {str(item["code"]) for item in config["legend"]["items"]}
    bounds = Bounds.from_dict(config["bounds_wgs84"])
    source = cv2.imdecode(np.frombuffer(input_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if source is None:
        raise FileNotFoundError(f"Could not read {args.input}")
    args.output.mkdir(parents=True, exist_ok=True)
    incomplete_marker = args.output / "RUN_INCOMPLETE"
    incomplete_marker.write_text(
        "The most recent vectorization run did not reach its final commit. Do not trust mixed outputs.\n",
        encoding="utf-8",
    )
    (args.output / "metrics.json").unlink(missing_ok=True)
    (args.output / "viewer.html").unlink(missing_ok=True)

    legend = sample_legend(source, config)
    rectified = rectify(source, config["source_quad_px"], args.work_size)
    rectified_path = args.output / "01_rectified.jpg"
    write_image(rectified_path, rectified, [cv2.IMWRITE_JPEG_QUALITY, 95])
    semantic_raster_path = args.output / "01_rectified_semantic.png"
    write_image(semantic_raster_path, rectified)
    write_world_files(rectified_path, bounds, args.work_size)

    watershed_diagnostics: dict[str, Any] = {}
    labels, centres_lab, centres_bgr = classify_colours(
        rectified,
        args.clusters,
        args.seed,
        majority_kernel=args.majority_kernel,
        watershed_radius=args.watershed_radius,
        watershed_blur_kernel=args.watershed_blur_kernel,
        watershed_preserve_min_area=args.watershed_preserve_min_area,
        watershed_diagnostics=watershed_diagnostics,
    )
    valid_mask = np.ones(labels.shape, dtype=bool)
    if args.frame_margin:
        valid_mask[: args.frame_margin, :] = False
        valid_mask[-args.frame_margin :, :] = False
        valid_mask[:, : args.frame_margin] = False
        valid_mask[:, -args.frame_margin :] = False
    polygon_features, classes, reconstructed, qa = vectorize_polygons(
        labels,
        centres_lab,
        centres_bgr,
        legend,
        bounds,
        args.min_area,
        args.simplify,
        valid_mask=valid_mask,
    )
    line_features, _, line_statistics = extract_red_line_candidates(rectified, bounds)

    control_data: dict[str, Any] | None = None
    semantic_holdout: dict[str, Any] | None = None
    semantic_style_holdout: dict[str, Any] | None = None
    semantic_style_candidates: dict[str, Any] | None = None
    semantic_style_rankings: dict[int, list[str]] | None = None
    semantic_anchors: dict[str, Any] | None = None
    control_digest: str | None = None
    ocr_data: dict[str, Any] | None = None
    ocr_digest: str | None = None
    ocr_validation: dict[str, Any] | None = None
    hybrid_semantic_holdout: dict[str, Any] | None = None
    ocr_anchors: dict[str, Any] | None = None
    if args.control_points:
        control_bytes = args.control_points.read_bytes()
        control_digest = hashlib.sha256(control_bytes).hexdigest()
        control_data = json.loads(control_bytes.decode("utf-8"))
        validate_point_records(
            control_data,
            expected_map_id=config["id"],
            legend_codes=legend_codes,
            require_frozen_split=True,
        )
        semantic_holdout = evaluate_semantic_holdout(polygon_features, control_data, bounds)
        semantic_image = rectified
        semantic_model = fit_from_control_data(semantic_image, control_data)
        semantic_style_holdout, semantic_style_rankings = evaluate_semantic_style_model(
            semantic_model, semantic_image, control_data
        )
        semantic_style_candidates = apply_semantic_style_candidates(
            polygon_features, semantic_model, semantic_image, bounds
        )
        semantic_anchors = apply_printed_label_anchors(polygon_features, control_data, bounds)
    if args.ocr_points:
        ocr_bytes = args.ocr_points.read_bytes()
        ocr_digest = hashlib.sha256(ocr_bytes).hexdigest()
        ocr_data = json.loads(ocr_bytes.decode("utf-8"))
        validate_ocr_payload(
            ocr_data,
            expected_map_id=config["id"],
            legend_codes=legend_codes,
            input_sha256=input_digest,
            config_sha256=config_digest,
        )
        if control_data is not None:
            ocr_validation = evaluate_ocr_against_manual_controls(ocr_data, control_data)
            hybrid_semantic_holdout = evaluate_hybrid_semantic_holdout(
                polygon_features,
                ocr_data,
                control_data,
                bounds,
                fallback_rankings=semantic_style_rankings,
            )
        ocr_anchors = apply_ocr_label_candidates(polygon_features, ocr_data, bounds)
    semantic_coverage = semantic_coverage_summary(polygon_features, bounds)

    common_metadata = {
        "pipeline_version": PIPELINE_VERSION,
        "map_id": config["id"],
        "title": config["title"],
        "source_page": config.get("source_page"),
        "sheet": config.get("sheet"),
        "scale": config.get("scale"),
        "crs": "EPSG:4326 (approximate sheet-corner transform)",
        "georeferencing_note": config.get("georeferencing_note"),
        "classification_warning": "Colour-to-legend matches are heuristic and require expert review.",
        "semantic_anchor_note": (
            "legend_code_manual_anchor records local manually transcribed evidence; the automatic polygon boundary still requires review."
            if semantic_anchors
            else None
        ),
        "ocr_anchor_note": (
            "legend_code_ocr_candidate values are strict-whitelist OCR candidates and require review."
            if ocr_anchors
            else None
        ),
        "rights_note": config.get("source_note"),
    }
    write_json(
        args.output / "geological_unit_candidates.geojson",
        geojson_collection(
            polygon_features,
            {
                **common_metadata,
                "layer": "geological_unit_candidates",
                "warning": "Candidate regions are colour clusters, not expert-confirmed geological units.",
            },
        ),
    )
    write_json(
        args.output / "red_line_candidates.geojson",
        geojson_collection(
            line_features,
            {
                **common_metadata,
                "layer": "red_line_candidates",
                "warning": "Candidates may include polygon edges and hatch marks; review before use.",
            },
        ),
    )
    boundary_ring = [
        [bounds.west, bounds.south],
        [bounds.east, bounds.south],
        [bounds.east, bounds.north],
        [bounds.west, bounds.north],
        [bounds.west, bounds.south],
    ]
    write_json(
        args.output / "map_boundary.geojson",
        geojson_collection(
            [
                {
                    "type": "Feature",
                    "properties": {"sheet": config.get("sheet"), "georeferencing": "approximate"},
                    "geometry": {"type": "Polygon", "coordinates": [boundary_ring]},
                }
            ],
            {**common_metadata, "layer": "map_boundary"},
        ),
    )
    write_json(args.output / "classes.json", {"legend_samples": legend, "classes": classes})
    write_classes_csv(args.output / "classes.csv", classes)
    make_quicklooks(
        args.output,
        rectified,
        labels,
        centres_bgr,
        polygon_features,
        line_features,
        bounds,
    )
    make_confirmed_semantic_overlay(
        args.output,
        rectified,
        polygon_features,
        legend,
        bounds,
    )

    legend_margins = [
        float(record["legend_colour_margin_lab"])
        for record in classes
        if record.get("legend_colour_margin_lab") is not None
    ]
    matched_codes = {
        str(record["nearest_legend_code_candidate"])
        for record in classes
        if record.get("nearest_legend_code_candidate") is not None
    }
    loaded_files = [(args.input, input_digest), (args.config, config_digest)]
    if args.control_points and control_digest is not None:
        loaded_files.append((args.control_points, control_digest))
    if args.ocr_points and ocr_digest is not None:
        loaded_files.append((args.ocr_points, ocr_digest))
    if any(sha256(path) != digest for path, digest in loaded_files):
        raise RuntimeError(
            "An input file changed during vectorization; refusing stale provenance and leaving "
            "RUN_INCOMPLETE"
        )
    metrics = {
        "pipeline_version": PIPELINE_VERSION,
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "input": {
            "path": str(args.input),
            "sha256": input_digest,
            "width": int(source.shape[1]),
            "height": int(source.shape[0]),
        },
        "config": {"path": str(args.config), "sha256": config_digest},
        "semantic_model_input": {
            "path": semantic_raster_path.name,
            "sha256": sha256(semantic_raster_path),
            "encoding": "lossless_png",
        },
        "control_points": (
            {"path": str(args.control_points), "sha256": control_digest}
            if args.control_points and control_digest is not None
            else None
        ),
        "ocr_points": (
            {
                "path": str(args.ocr_points),
                "sha256": ocr_digest,
                "pipeline_version": ocr_data["pipeline_version"],
            }
            if args.ocr_points and ocr_data is not None
            else None
        ),
        "reproducibility": {
            "deterministic_core_outputs": True,
            "volatile_metrics_fields": ["run_utc", "elapsed_seconds"],
            "note": (
                "Core data outputs are deterministic for identical hashed inputs, parameters, and "
                "recorded dependency versions."
            ),
        },
        "parameters": {
            "work_size": args.work_size,
            "clusters": args.clusters,
            "majority_kernel": args.majority_kernel,
            "watershed_radius_px": args.watershed_radius,
            "watershed_blur_kernel_px": args.watershed_blur_kernel,
            "watershed_preserve_min_area_px": args.watershed_preserve_min_area,
            "frame_margin_px": args.frame_margin,
            "min_area_px": args.min_area,
            "simplify_epsilon_px": args.simplify,
            "seed": args.seed,
        },
        "qa": qa,
        "boundary_support": boundary_support_metrics(rectified, labels, valid_mask),
        "watershed_refinement": watershed_diagnostics or None,
        "line_candidates": len(line_features),
        "line_candidate_detection": line_statistics,
        "legend_match_statistics": {
            "colour_clusters": len(classes),
            "legend_samples": len(legend),
            "unique_nearest_legend_codes": len(matched_codes),
            "clusters_with_margin_below_1_5_lab": sum(margin < 1.5 for margin in legend_margins),
            "minimum_margin_lab": round(min(legend_margins), 3) if legend_margins else None,
            "median_margin_lab": round(float(np.median(legend_margins)), 3) if legend_margins else None,
        },
        "georeferencing_validation": {
            "method": "four_corner_sheet_bbox_homography",
            "gcp_count": 0,
            "independent_checkpoint_count": 0,
            "rmse_m": None,
            "status": "unvalidated_approximation",
        },
        "semantic_holdout": semantic_holdout,
        "semantic_style_holdout": semantic_style_holdout,
        "semantic_style_candidates": semantic_style_candidates,
        "hybrid_semantic_holdout": hybrid_semantic_holdout,
        "semantic_anchors": semantic_anchors,
        "ocr_validation": ocr_validation,
        "ocr_anchors": ocr_anchors,
        "semantic_coverage": semantic_coverage,
        "limitations": [
            (
                "No polygon-complete expert ground truth exists; "
                f"{len(control_data['points'])} printed-label points validate only local semantics."
                if control_data is not None
                else "No polygon-complete expert ground truth or printed-label controls were supplied."
            ),
            "A manual label anchor verifies a local printed code, not the whole automatic polygon boundary or its full area.",
            "Boundary support is a same-scan self-consistency proxy because segmentation and edge detection inspect the same raster; it is not expert boundary accuracy.",
            "Colour-only holdout accuracy is low, so colour labels remain review candidates.",
            "The semantic style model is calibrated and tested on sparse points from one sheet, not independent sheets.",
            "OCR precision is measured only on spatially matched controls; unmatched candidates remain unverified.",
            "EPSG:4326 placement is derived from sheet corners and ignores the original projection's internal distortion.",
            "Red-line candidates need manual review and may contain coloured polygon edges or hatching.",
        ],
        "environment": {
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "shapely": shapely.__version__,
            "scikit_learn": sklearn.__version__,
            "platform": platform.platform(),
        },
    }
    write_json(args.output / "metrics.json", metrics)
    write_viewer(args.output / "viewer.html", config["title"], metrics)
    incomplete_marker.unlink()
    console_summary = {
        "pipeline_version": PIPELINE_VERSION,
        "elapsed_seconds": metrics["elapsed_seconds"],
        "output": str(args.output),
        "polygon_count": qa["polygon_count"],
        "valid_interior_coverage": qa["final_geojson_union_valid_data_coverage"],
        "boundary_support": metrics["boundary_support"]["edge_supported_boundary_share"],
        "style_model_top1": semantic_style_holdout.get("top1_accuracy")
        if semantic_style_holdout
        else None,
        "style_model_top3": semantic_style_holdout.get("top3_accuracy")
        if semantic_style_holdout
        else None,
        "hybrid_top1": hybrid_semantic_holdout.get("top1_accuracy")
        if hybrid_semantic_holdout
        else None,
        "hybrid_top3": hybrid_semantic_holdout.get("top3_accuracy")
        if hybrid_semantic_holdout
        else None,
    }
    print(json.dumps(console_summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
