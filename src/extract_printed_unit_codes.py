#!/usr/bin/env python3
"""Extract geological unit-code candidates printed inside a historical map.

This optional stage uses RapidOCR for text detection/recognition, then accepts
only strings that exactly or unambiguously match a code from the map legend.
It deliberately excludes ordinary words and leaves fuzzy matches marked for
review. Run it in a separate Python 3.12 environment because the core vector
pipeline has no OCR dependency.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


OCR_PIPELINE_VERSION = "multiresolution-accuracy-v4"
LEGACY_OCR_PIPELINE_VERSION = "multiscale-strict-v2"
ACCURACY_COORDINATE_SIZE = 2800
SHORT_CODE_MIN_SCORE = 0.65
SINGLE_CODE_MIN_HEIGHT = 10.0
SINGLE_CODE_MIN_SCORE = 0.70


@dataclass(frozen=True)
class OCRPassSpec:
    """One reproducible OCR pass; tile dimensions live in its rectified space."""

    name: str
    rectified_size: int
    tile_sizes: tuple[int, ...]
    tile_overlap: int
    minimum_ocr_score: float
    box_threshold: float
    unclip_ratio: float
    include_full_pass: bool = True
    apply_recall_filter: bool = False
    collect_single_n: bool = False


def accuracy_pass_plan() -> tuple[OCRPassSpec, ...]:
    """Return the dev-frozen pass plan used by the accuracy profile."""
    return (
        OCRPassSpec(
            name="strict_2800",
            rectified_size=2800,
            tile_sizes=(700, 900, 1100),
            tile_overlap=140,
            minimum_ocr_score=0.45,
            box_threshold=0.30,
            unclip_ratio=1.60,
        ),
        OCRPassSpec(
            name="recall_2800",
            rectified_size=2800,
            tile_sizes=(500, 600, 800, 1000),
            tile_overlap=180,
            minimum_ocr_score=0.30,
            box_threshold=0.20,
            unclip_ratio=1.50,
            apply_recall_filter=True,
        ),
        OCRPassSpec(
            name="recall_3500",
            rectified_size=3500,
            tile_sizes=(625, 750, 1000, 1250),
            tile_overlap=225,
            minimum_ocr_score=0.30,
            box_threshold=0.20,
            unclip_ratio=1.50,
            apply_recall_filter=True,
            collect_single_n=True,
        ),
    )


def deterministic_engine_parameters() -> dict[str, Any]:
    """RapidOCR parameters that remove its known CPU thread-level drift."""
    return {
        "Global.log_level": "warning",
        "EngineConfig.onnxruntime.intra_op_num_threads": 1,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
    }


def ocr_profile_provenance(profile: str) -> tuple[str, str]:
    """Return an honest version and method description for an OCR CLI profile."""

    if profile == "accuracy":
        return (
            OCR_PIPELINE_VERSION,
            "RapidOCR multi-resolution ensemble plus strict legend-code grammar and conflict "
            "abstention; all candidates require review.",
        )
    if profile == "legacy":
        return (
            LEGACY_OCR_PIPELINE_VERSION,
            "RapidOCR single-resolution multi-scale tiling plus strict legend-code grammar and "
            "conflict abstention; all candidates require review.",
        )
    raise ValueError(f"Unsupported OCR profile: {profile}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reject_output_alias(output: Path, protected_paths: list[Path]) -> None:
    """Reject an OCR output path that would overwrite an input or model file."""

    resolved_output = output.resolve()
    if any(resolved_output == path.resolve() for path in protected_paths):
        raise ValueError("--output must not overwrite an OCR input, config, or model file")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rectified-size", type=int, default=2800)
    parser.add_argument("--min-ocr-score", type=float, default=0.45)
    parser.add_argument(
        "--tile-sizes",
        type=int,
        nargs="+",
        default=[700, 900, 1100],
        help="Multi-scale tile sizes. The full-image OCR pass is still run only once.",
    )
    parser.add_argument("--tile-overlap", type=int, default=140)
    parser.add_argument("--disable-full-pass", action="store_true")
    parser.add_argument(
        "--accuracy-mode",
        action="store_true",
        help=(
            "Run the frozen 2800/3500 multi-resolution recall ensemble. "
            "Without this flag the legacy single-resolution CLI remains unchanged."
        ),
    )
    return parser.parse_args()


def normalize_code(value: str) -> str:
    normalized = value.strip().lower()
    normalized = normalized.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789"))
    normalized = normalized.replace("—", "-").replace("–", "-")
    normalized = re.sub(r"[\s.,:;_'\"`]+", "", normalized)
    return normalized


def edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for row, char_left in enumerate(left, start=1):
        current = [row]
        for column, char_right in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (char_left != char_right),
                )
            )
        previous = current
    return previous[-1]


def match_legend_code(text: str, codes: list[str]) -> tuple[str, str, int] | None:
    query = normalize_code(text)
    lookup = {normalize_code(code): code for code in codes}
    if query in lookup:
        # One-character Q/N/q detections are too ambiguous in dense map text.
        if len(query) == 1:
            return None
        return lookup[query], "exact", 0
    if len(query) < 3 or not re.search(r"\d", query):
        return None

    candidate_items = list(lookup.items())
    # Preserve the printed grammar. In particular, OCR often confuses the
    # digits in Pg3+N1, but the literal N is strong evidence that this is not
    # one of the numeric-only Pg1+2 / Pg2+3 units.
    max_distance = 1
    if query.startswith("pg") and "+n" in query:
        candidate_items = [(key, code) for key, code in candidate_items if key.startswith("pg") and "+n" in key]
        max_distance = 2
    elif query.startswith("pg") and "+" in query:
        candidate_items = [(key, code) for key, code in candidate_items if key.startswith("pg") and "+n" not in key]
    if not candidate_items:
        return None
    distances = sorted((edit_distance(query, key), code) for key, code in candidate_items)
    best_distance, best_code = distances[0]
    second_distance = distances[1][0] if len(distances) > 1 else 99
    # A single OCR insertion/deletion/substitution is allowed only when the
    # legend candidate is unique. This recovers Pg3+N -> Pg3+N1 and Cr3 -> Cr2
    # without accepting arbitrary topographic words.
    if best_distance <= max_distance and second_distance > best_distance:
        return best_code, f"unique_edit_distance_{best_distance}", best_distance
    return None


def match_accuracy_single_n(text: str, codes: list[str]) -> tuple[str, str, int] | None:
    """Accept only an exact, case-sensitive N from the one-character legend codes.

    Q/q remained too ambiguous in development experiments. Keeping this helper
    separate from ``match_legend_code`` prevents the permissive path from
    changing the backwards-compatible strict matcher.
    """
    query = text.strip()
    if query == "N" and query in codes:
        return query, "exact", 0
    return None


def scale_box(box: np.ndarray, source_size: int, target_size: int) -> np.ndarray:
    """Scale an OCR quadrilateral into the common ensemble coordinate space."""
    if source_size <= 0 or target_size <= 0:
        raise ValueError("Coordinate sizes must be positive")
    return np.asarray(box, dtype=np.float32) * (float(target_size) / float(source_size))


def candidate_from_detection(
    box: np.ndarray,
    text: str,
    score: float,
    pass_name: str,
    codes: list[str],
    source_size: int,
    target_size: int,
    *,
    single_n: bool = False,
) -> dict[str, Any] | None:
    """Convert one raw OCR detection into a normalized legend candidate."""
    matched = match_accuracy_single_n(text, codes) if single_n else match_legend_code(text, codes)
    if matched is None:
        return None
    code, method, distance = matched
    common_box = scale_box(box, source_size, target_size)
    centre = np.mean(common_box, axis=0)
    width = float(np.linalg.norm(common_box[1] - common_box[0]))
    height = float(np.linalg.norm(common_box[3] - common_box[0]))
    return {
        "x": round(float(centre[0]), 2),
        "y": round(float(centre[1]), 2),
        "code": code,
        "ocr_text": str(text),
        "ocr_score": round(float(score), 4),
        "match_method": method,
        "edit_distance": distance,
        "ocr_pass": pass_name,
        "ocr_resolution": source_size,
        "single_character": single_n,
        "box_width": round(width, 2),
        "box_height": round(height, 2),
        "box": [[round(float(x), 2), round(float(y), 2)] for x, y in common_box],
    }


def retain_recall_candidate(point: dict[str, Any]) -> bool:
    """Dev-frozen precision gate for candidates from low-threshold passes."""
    return (
        len(str(point["code"])) > 2
        or float(point["ocr_score"]) >= SHORT_CODE_MIN_SCORE
        or int(point.get("ensemble_support", 1)) >= 2
    )


def retain_single_n_candidate(point: dict[str, Any]) -> bool:
    """Conservative same-sheet QA gate for the otherwise ambiguous one-character N."""
    return (
        str(point.get("ocr_text", "")).strip() == "N"
        and str(point.get("code", "")) == "N"
        and float(point.get("box_height", 0.0)) >= SINGLE_CODE_MIN_HEIGHT
        and float(point.get("ocr_score", 0.0)) >= SINGLE_CODE_MIN_SCORE
    )


def rectify(image: np.ndarray, quad: list[list[float]], size: int) -> np.ndarray:
    source = np.asarray(quad, dtype=np.float32)
    target = np.asarray([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(source, target)
    return cv2.warpPerspective(image, transform, (size, size), flags=cv2.INTER_AREA)


def axis_starts(length: int, tile_size: int, overlap: int) -> list[int]:
    if tile_size >= length:
        return [0]
    stride = tile_size - overlap
    starts = list(range(0, max(length - tile_size, 0) + 1, stride))
    final = length - tile_size
    if starts[-1] != final:
        starts.append(final)
    return starts


def ocr_passes(
    engine: Any,
    image: np.ndarray,
    tile_size: int,
    overlap: int,
    min_score: float,
    include_full: bool,
    box_threshold: float = 0.3,
    unclip_ratio: float | None = None,
    pass_prefix: str = "",
) -> tuple[list[tuple[np.ndarray, str, float, str]], int]:
    detections: list[tuple[np.ndarray, str, float, str]] = []
    raw_count = 0

    def run(crop: np.ndarray, offset_x: int, offset_y: int, pass_name: str) -> None:
        nonlocal raw_count
        kwargs: dict[str, Any] = {"text_score": min_score, "box_thresh": box_threshold}
        if unclip_ratio is not None:
            kwargs["unclip_ratio"] = unclip_ratio
        result = engine(crop, **kwargs)
        boxes = result.boxes if result.boxes is not None else []
        texts = result.txts if result.txts is not None else []
        scores = result.scores if result.scores is not None else []
        raw_count += len(texts)
        offset = np.asarray([offset_x, offset_y], dtype=np.float32)
        for box, text, score in zip(boxes, texts, scores):
            qualified_name = f"{pass_prefix}/{pass_name}" if pass_prefix else pass_name
            detections.append(
                (np.asarray(box, dtype=np.float32) + offset, str(text), float(score), qualified_name)
            )

    if include_full:
        run(image, 0, 0, "full")
    for y in axis_starts(image.shape[0], tile_size, overlap):
        for x in axis_starts(image.shape[1], tile_size, overlap):
            run(image[y : y + tile_size, x : x + tile_size], x, y, f"tile_{tile_size}")
    return detections, raw_count


def candidate_priority_key(point: dict[str, Any]) -> tuple[Any, ...]:
    """Stable priority key: exact/high-score first, then deterministic ties."""
    return (
        0 if point.get("match_method") == "exact" else 1,
        -float(point.get("ocr_score", 0.0)),
        round(float(point.get("y", 0.0)), 6),
        round(float(point.get("x", 0.0)), 6),
        str(point.get("code", "")),
        str(point.get("ocr_text", "")),
        str(point.get("ocr_pass", "")),
        # Resolve every otherwise-equal representative deterministically.  Raw
        # boxes and dimensions affect the exported evidence and later gates.
        json.dumps(point, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
    )


def deduplicate_code_points(
    points: list[dict[str, Any]], maximum_centre_distance: float = 34.0
) -> tuple[list[dict[str, Any]], int]:
    """Collapse repeated multi-scale detections and abstain on local code conflicts."""
    ranked = sorted(points, key=candidate_priority_key)
    remaining = set(range(len(ranked)))
    deduplicated: list[dict[str, Any]] = []
    conflicts = 0
    while remaining:
        seed_index = min(remaining)
        seed = ranked[seed_index]
        group_indices = {
            index
            for index in remaining
            if math.hypot(
                float(seed["x"]) - float(ranked[index]["x"]),
                float(seed["y"]) - float(ranked[index]["y"]),
            )
            < maximum_centre_distance
        }
        remaining.difference_update(group_indices)
        group = [ranked[index] for index in sorted(group_indices)]
        if len({str(point["code"]) for point in group}) != 1:
            conflicts += 1
            continue
        # ``seed`` is the highest-priority remaining detection.  Do not let
        # unordered set iteration replace it with a weaker group member.
        representative = dict(seed)
        representative["ensemble_support"] = len(group)
        representative["raw_ensemble_support"] = sum(int(point.get("ensemble_support", 1)) for point in group)
        representative["ocr_passes"] = sorted(
            {
                str(pass_name)
                for point in group
                for pass_name in point.get("ocr_passes", [point["ocr_pass"]])
            }
        )
        deduplicated.append(representative)
    return sorted(
        deduplicated,
        key=lambda point: (float(point["y"]), float(point["x"]), str(point["code"])),
    ), conflicts


def select_single_n_candidates(
    raw_multi_character_points: list[dict[str, Any]],
    raw_single_n_points: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Select N only after abstaining on nearby pre-filter code conflicts.

    This deliberately uses the raw multi-character stream before the short-code
    recall filter. A weak nearby ``Ar``/``D1`` detection is still evidence that
    a one-character N is ambiguous, even if that weak code is not emitted.
    """
    if not raw_single_n_points:
        return [], 0
    single_points, single_stream_conflicts = deduplicate_code_points(raw_single_n_points)
    selected: list[dict[str, Any]] = []
    nearby_multi_conflicts = 0
    for point in single_points:
        has_conflict = any(
            str(other["code"]) != str(point["code"])
            and math.hypot(
                float(point["x"]) - float(other["x"]),
                float(point["y"]) - float(other["y"]),
            )
            < 34.0
            for other in raw_multi_character_points
        )
        if has_conflict:
            nearby_multi_conflicts += 1
            continue
        if retain_single_n_candidate(point):
            selected.append(point)
    # Multi-only conflicts are already counted by the caller. Count here only
    # conflicts internal to the N stream or conflicts that actually reject N.
    return selected, single_stream_conflicts + nearby_multi_conflicts


def finalize_cross_pass_candidates(
    multi_character_points: list[dict[str, Any]],
    single_n_points: list[dict[str, Any]],
    raw_multi_obstacles: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Deduplicate final streams, preferring multi-character evidence over single N."""

    # A single-character N accepted in one pass can still be a fragment of a
    # D1, Ar, or other code found only in another pass.  Preserve the stronger
    # multi-character candidate and abstain only on the ambiguous N.
    multi_points, multi_conflicts = deduplicate_code_points(multi_character_points)
    selected_n, single_conflicts = select_single_n_candidates(
        raw_multi_obstacles if raw_multi_obstacles is not None else multi_character_points,
        single_n_points,
    )
    return sorted(
        [*multi_points, *selected_n],
        key=lambda point: (float(point["y"]), float(point["x"]), str(point["code"])),
    ), multi_conflicts + single_conflicts


def run_configured_pass(
    engine: Any,
    source: np.ndarray,
    source_quad: list[list[float]],
    codes: list[str],
    spec: OCRPassSpec,
    target_coordinate_size: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run one pass spec and return multi-character points, N points, and metrics."""
    image = rectify(source, source_quad, spec.rectified_size)
    detections: list[tuple[np.ndarray, str, float, str]] = []
    raw_count = 0
    for index, tile_size in enumerate(spec.tile_sizes):
        pass_detections, pass_raw_count = ocr_passes(
            engine,
            image,
            tile_size=tile_size,
            overlap=spec.tile_overlap,
            min_score=spec.minimum_ocr_score,
            include_full=spec.include_full_pass and index == 0,
            box_threshold=spec.box_threshold,
            unclip_ratio=spec.unclip_ratio,
            pass_prefix=spec.name,
        )
        detections.extend(pass_detections)
        raw_count += pass_raw_count

    raw_points: list[dict[str, Any]] = []
    raw_single_n: list[dict[str, Any]] = []
    for box, text, score, pass_name in detections:
        point = candidate_from_detection(
            box,
            text,
            score,
            pass_name,
            codes,
            spec.rectified_size,
            target_coordinate_size,
        )
        if point is not None:
            raw_points.append(point)
        if spec.collect_single_n:
            single = candidate_from_detection(
                box,
                text,
                score,
                pass_name,
                codes,
                spec.rectified_size,
                target_coordinate_size,
                single_n=True,
            )
            if single is not None:
                raw_single_n.append(single)

    points, spatial_conflicts = deduplicate_code_points(raw_points)
    before_recall_filter = len(points)
    if spec.apply_recall_filter:
        points = [point for point in points if retain_recall_candidate(point)]

    single_points, single_selection_conflicts = select_single_n_candidates(raw_points, raw_single_n)
    statistics = {
        "name": spec.name,
        "raw_ocr_detections": raw_count,
        "raw_legend_matches": len(raw_points),
        "deduplicated_before_recall_filter": before_recall_filter,
        "retained_multi_character_candidates": len(points),
        "retained_single_n_candidates": len(single_points),
        "discarded_multi_stream_conflicts": spatial_conflicts,
        "discarded_single_selection_stream_conflicts": single_selection_conflicts,
        "discarded_spatial_code_conflicts": spatial_conflicts + single_selection_conflicts,
    }
    return points, single_points, raw_points, statistics


def default_model_provenance(model_root: Path) -> list[dict[str, str]]:
    """Hash the three default models actually selected by RapidOCR 3.9.x."""
    models = (
        ("detection", "PP-OCRv6_det_small.onnx"),
        ("orientation", "ch_ppocr_mobile_v2.0_cls_mobile.onnx"),
        ("recognition", "PP-OCRv6_rec_small.onnx"),
    )
    provenance: list[dict[str, str]] = []
    for role, filename in models:
        path = model_root / filename
        item = {"role": role, "filename": filename}
        if path.is_file():
            item["sha256"] = sha256(path)
        else:
            item["sha256"] = "missing"
        provenance.append(item)
    return provenance


def main() -> int:
    from rapidocr import RapidOCR

    args = parse_args()
    reject_output_alias(args.output, [args.input, args.config])
    config_bytes = args.config.read_bytes()
    input_bytes = args.input.read_bytes()
    config_digest = hashlib.sha256(config_bytes).hexdigest()
    input_digest = hashlib.sha256(input_bytes).hexdigest()
    config = json.loads(config_bytes.decode("utf-8"))
    source = cv2.imdecode(np.frombuffer(input_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if source is None:
        raise FileNotFoundError(args.input)

    cv2.setNumThreads(1)
    np.random.seed(0)
    engine = RapidOCR(params=deterministic_engine_parameters())
    model_root = Path(engine.cfg.Det.model_root_dir)
    model_provenance = default_model_provenance(model_root)
    reject_output_alias(
        args.output,
        [model_root / item["filename"] for item in model_provenance],
    )
    codes = [str(item["code"]) for item in config["legend"]["items"]]

    if args.accuracy_mode:
        target_coordinate_size = ACCURACY_COORDINATE_SIZE
        pass_plan = accuracy_pass_plan()
        profile = "accuracy"
    else:
        target_coordinate_size = args.rectified_size
        pass_plan = (
            OCRPassSpec(
                name="legacy_custom",
                rectified_size=args.rectified_size,
                tile_sizes=tuple(args.tile_sizes),
                tile_overlap=args.tile_overlap,
                minimum_ocr_score=args.min_ocr_score,
                box_threshold=0.30,
                unclip_ratio=1.60,
                include_full_pass=not args.disable_full_pass,
            ),
        )
        profile = "legacy"

    pipeline_version, method_description = ocr_profile_provenance(profile)

    multi_character_points: list[dict[str, Any]] = []
    raw_multi_obstacles: list[dict[str, Any]] = []
    single_n_points: list[dict[str, Any]] = []
    per_pass_statistics: list[dict[str, Any]] = []
    for spec in pass_plan:
        pass_points, pass_single_n, pass_raw_points, pass_statistics = run_configured_pass(
            engine,
            source,
            config["source_quad_px"],
            codes,
            spec,
            target_coordinate_size,
        )
        multi_character_points.extend(pass_points)
        raw_multi_obstacles.extend(pass_raw_points)
        single_n_points.extend(pass_single_n)
        per_pass_statistics.append(pass_statistics)

    points, cross_pass_conflicts = finalize_cross_pass_candidates(
        multi_character_points,
        single_n_points if args.accuracy_mode else [],
        raw_multi_obstacles if args.accuracy_mode else None,
    )

    payload = {
        "pipeline_version": pipeline_version,
        "map_id": config["id"],
        "coordinate_space": f"rectified_{target_coordinate_size}",
        "coordinate_size": target_coordinate_size,
        "method": method_description,
        "anchor_kind": "automatic_ocr_candidate",
        "input": {
            "path": str(args.input),
            "sha256": input_digest,
            "width": int(source.shape[1]),
            "height": int(source.shape[0]),
        },
        "config": {"path": str(args.config), "sha256": config_digest},
        "parameters": {
            "profile": profile,
            "pass_plan": [asdict(spec) for spec in pass_plan],
            "short_code_minimum_score": SHORT_CODE_MIN_SCORE if args.accuracy_mode else None,
            "single_n_minimum_box_height_px": SINGLE_CODE_MIN_HEIGHT if args.accuracy_mode else None,
            "single_n_minimum_ocr_score": SINGLE_CODE_MIN_SCORE if args.accuracy_mode else None,
            "spatial_deduplication_radius_px": 34.0,
        },
        "environment": {
            "python": platform.python_version(),
            "rapidocr": importlib.metadata.version("rapidocr"),
            "onnxruntime": importlib.metadata.version("onnxruntime"),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "model_family": "RapidOCR package defaults (PP-OCRv6 detection/recognition)",
            "model_files": model_provenance,
            "deterministic_settings": {
                "opencv_threads": 1,
                "onnxruntime_intra_op_threads": 1,
                "onnxruntime_inter_op_threads": 1,
                "numpy_seed": 0,
                "stable_candidate_tie_breaking": True,
            },
        },
        "points": points,
        "statistics": {
            "raw_ocr_detections_across_passes": sum(
                item["raw_ocr_detections"] for item in per_pass_statistics
            ),
            "per_pass": per_pass_statistics,
            "legend_code_candidates": len(points),
            "exact_matches": sum(point["match_method"] == "exact" for point in points),
            "fuzzy_matches": sum(point["match_method"] != "exact" for point in points),
            "single_n_candidates": sum(bool(point.get("single_character")) for point in points),
            "discarded_cross_pass_code_conflicts": cross_pass_conflicts,
            "discarded_spatial_code_conflicts": cross_pass_conflicts
            + sum(item["discarded_spatial_code_conflicts"] for item in per_pass_statistics),
            "validation_warning": (
                "Precision was measured only on spatially matched sparse controls; unmatched candidates remain unverified."
            ),
        },
    }
    if sha256(args.input) != input_digest or sha256(args.config) != config_digest:
        raise RuntimeError("OCR input scan or config changed during processing; refusing stale provenance")
    if default_model_provenance(model_root) != model_provenance:
        raise RuntimeError("OCR model files changed during processing; refusing stale provenance")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload["statistics"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
