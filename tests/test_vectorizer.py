import json
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, shape
from shapely.ops import unary_union

from src.extract_printed_unit_codes import deduplicate_code_points, match_legend_code
from src.vectorize_geological_map import (
    PIPELINE_VERSION,
    Bounds,
    edge_aware_watershed,
    evaluate_hybrid_semantic_holdout,
    majority_filter,
    polygon_parts,
    reject_core_input_output_aliases,
    validate_ocr_payload,
    validate_point_records,
    vectorize_polygons,
    write_viewer,
    write_image,
)


ROOT = Path(__file__).resolve().parents[1]


class VectorizerUnitTests(unittest.TestCase):
    def test_sheet_corner_mapping(self) -> None:
        bounds = Bounds(66.0, 44.0, 72.0, 48.0)
        self.assertEqual(bounds.pixel_to_lonlat(0, 0, 101, 101), (66.0, 48.0))
        self.assertEqual(bounds.pixel_to_lonlat(100, 100, 101, 101), (72.0, 44.0))
        self.assertEqual(bounds.pixel_to_lonlat(50, 50, 101, 101), (69.0, 46.0))

    def test_majority_filter_removes_single_pixel_noise(self) -> None:
        labels = np.zeros((9, 9), dtype=np.uint8)
        labels[4, 4] = 1
        cleaned = majority_filter(labels, clusters=2, kernel_size=5)
        self.assertEqual(int(cleaned[4, 4]), 0)

    def test_majority_filter_large_kernel_does_not_overflow(self) -> None:
        labels = np.zeros((256, 256), dtype=np.uint8)
        cleaned = majority_filter(labels, clusters=2, kernel_size=255)
        self.assertTrue(np.all(cleaned == 0))

    def test_point_schema_rejects_out_of_legend_and_edge_coordinates(self) -> None:
        base = {
            "map_id": "map",
            "coordinate_space": "rectified_100",
            "coordinate_size": 100,
            "test_indices": [1],
            "points": [
                {"x": 10, "y": 10, "code": "A"},
                {"x": 20, "y": 20, "code": "A"},
            ],
        }
        validate_point_records(
            base, expected_map_id="map", legend_codes={"A"}, require_frozen_split=True
        )
        with self.assertRaisesRegex(ValueError, "out-of-legend"):
            validate_point_records(
                {**base, "points": [{"x": 10, "y": 10, "code": "B"}]},
                expected_map_id="map",
                legend_codes={"A"},
                require_frozen_split=False,
            )
        with self.assertRaisesRegex(ValueError, "outside"):
            validate_point_records(
                {**base, "points": [{"x": 100, "y": 10, "code": "A"}]},
                expected_map_id="map",
                legend_codes={"A"},
                require_frozen_split=False,
            )

    def test_ocr_schema_requires_exact_input_provenance(self) -> None:
        payload = {
            "pipeline_version": "multiresolution-accuracy-v4",
            "map_id": "map",
            "coordinate_space": "rectified_100",
            "coordinate_size": 100,
            "anchor_kind": "automatic_ocr_candidate",
            "input": {"sha256": "scan"},
            "config": {"sha256": "config"},
            "parameters": {
                "spatial_deduplication_radius_px": 34.0,
                "single_n_minimum_ocr_score": 0.70,
                "single_n_minimum_box_height_px": 10.0,
            },
            "points": [
                {
                    "x": 10,
                    "y": 10,
                    "code": "A",
                    "ocr_text": "A",
                    "ocr_score": 0.9,
                    "ocr_pass": "strict/full",
                    "match_method": "exact",
                    "edit_distance": 0,
                }
            ],
        }
        validate_ocr_payload(
            payload,
            expected_map_id="map",
            legend_codes={"A"},
            input_sha256="scan",
            config_sha256="config",
        )
        with self.assertRaisesRegex(ValueError, "text does not support"):
            validate_ocr_payload(
                {
                    **payload,
                    "points": [
                        {
                            **payload["points"][0],
                            "ocr_text": "completely-wrong-999",
                            "match_method": "unique_edit_distance_1",
                            "edit_distance": 1,
                        }
                    ],
                },
                expected_map_id="map",
                legend_codes={"A"},
                input_sha256="scan",
                config_sha256="config",
            )
        conflicting_payload = {
            **payload,
            "points": [
                {
                    **payload["points"][0],
                    "code": "Cr2",
                    "ocr_text": "Cr2",
                    "x": 10,
                },
                {
                    **payload["points"][0],
                    "code": "D1",
                    "ocr_text": "D1",
                    "x": 20,
                },
            ],
        }
        with self.assertRaisesRegex(ValueError, "spatial conflict abstention"):
            validate_ocr_payload(
                conflicting_payload,
                expected_map_id="map",
                legend_codes={"Cr2", "D1"},
                input_sha256="scan",
                config_sha256="config",
            )
        weak_n_payload = {
            **payload,
            "points": [
                {
                    **payload["points"][0],
                    "code": "N",
                    "ocr_text": "N",
                    "ocr_score": 0.1,
                    "single_character": True,
                    "box_height": 5.0,
                }
            ],
        }
        with self.assertRaisesRegex(ValueError, "single-N gate"):
            validate_ocr_payload(
                weak_n_payload,
                expected_map_id="map",
                legend_codes={"N"},
                input_sha256="scan",
                config_sha256="config",
            )
        pg_payload = {
            **payload,
            "points": [
                {
                    **payload["points"][0],
                    "code": "pg3+n1",
                    "ocr_text": "Pg2+_N",
                    "match_method": "unique_edit_distance_2",
                    "edit_distance": 2,
                }
            ],
        }
        validate_ocr_payload(
            pg_payload,
            expected_map_id="map",
            legend_codes={"A", "pg3+n1"},
            input_sha256="scan",
            config_sha256="config",
        )
        with self.assertRaisesRegex(ValueError, "different or unhashed input"):
            validate_ocr_payload(
                {**payload, "input": {}},
                expected_map_id="map",
                legend_codes={"A"},
                input_sha256="scan",
                config_sha256="config",
            )
        with self.assertRaisesRegex(ValueError, "coordinate_space"):
            validate_ocr_payload(
                {key: value for key, value in payload.items() if key != "coordinate_space"},
                expected_map_id="map",
                legend_codes={"A"},
                input_sha256="scan",
                config_sha256="config",
            )

    def test_viewer_escapes_config_controlled_title(self) -> None:
        metrics = {
            "qa": {"polygon_count": 0, "retained_pixel_coverage_on_valid_data": 0.0},
            "semantic_anchors": None,
            "ocr_anchors": None,
            "semantic_coverage": None,
            "hybrid_semantic_holdout": None,
        }
        hostile = "</title><script>alert(1)</script>"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "viewer.html"
            write_viewer(path, hostile, metrics)
            content = path.read_text(encoding="utf-8")
        self.assertNotIn(hostile, content)
        self.assertIn("&lt;/title&gt;&lt;script&gt;alert(1)&lt;/script&gt;", content)

    def test_image_writer_fails_instead_of_leaving_stale_output(self) -> None:
        with patch("src.vectorize_geological_map.cv2.imwrite", return_value=False):
            with self.assertRaisesRegex(OSError, "could not write"):
                write_image(Path("never-written.png"), np.zeros((2, 2, 3), dtype=np.uint8))

    def test_core_inputs_cannot_alias_fixed_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with self.assertRaisesRegex(ValueError, "aliases"):
                reject_core_input_output_aliases(
                    output,
                    [output / "metrics.json"],
                )

    def test_watershed_preserves_a_component_that_lost_all_markers(self) -> None:
        labels = np.zeros((64, 64), dtype=np.uint8)
        labels[29:35, 29:35] = 1
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        image[29:35, 29:35] = 255
        unprotected = edge_aware_watershed(image, labels, radius=6)
        diagnostics = {}
        protected = edge_aware_watershed(
            image,
            labels,
            radius=6,
            preserve_min_area=20,
            diagnostics=diagnostics,
        )
        self.assertEqual(int(np.count_nonzero(unprotected == 1)), 0)
        self.assertGreater(int(np.count_nonzero(protected == 1)), 0)
        self.assertEqual(diagnostics["restored_component_seeds"], 1)

    def test_hybrid_holdout_uses_ocr_then_colour_fallback(self) -> None:
        feature = {
            "type": "Feature",
            "properties": {"nearest_legend_code_candidate": "A"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]],
            },
        }
        controls = {
            "coordinate_size": 100,
            "test_indices": [0, 1],
            "points": [
                {"x": 25, "y": 25, "code": "A"},
                {"x": 75, "y": 75, "code": "B"},
            ],
        }
        ocr = {
            "coordinate_size": 100,
            "points": [{"x": 75, "y": 75, "code": "B"}],
        }
        result = evaluate_hybrid_semantic_holdout(
            [feature], ocr, controls, Bounds(0, 0, 1, 1), maximum_distance_px=10
        )
        self.assertEqual(result["top1_accuracy"], 1.0)
        self.assertEqual(result["ocr_predictions"], 1)
        self.assertEqual(result["colour_fallback_predictions"], 1)

    def test_l42_config_is_well_formed(self) -> None:
        config = json.loads((ROOT / "configs" / "l42_karsakpay_1949.json").read_text(encoding="utf-8"))
        self.assertEqual(config["sheet"], "L-42")
        self.assertEqual(len(config["source_quad_px"]), 4)
        self.assertEqual(config["bounds_wgs84"], {"west": 66.0, "south": 44.0, "east": 72.0, "north": 48.0})

    def test_manual_semantic_control_split_is_frozen(self) -> None:
        controls = json.loads(
            (ROOT / "data" / "validation" / "l42_printed_label_points.json").read_text(encoding="utf-8")
        )
        self.assertEqual(controls["coordinate_size"], 2800)
        self.assertEqual(len(controls["points"]), 65)
        self.assertEqual(len(controls["test_indices"]), 20)
        self.assertEqual(len(set(controls["test_indices"])), 20)

    def test_polygon_parts_recursively_keeps_nested_multipolygon(self) -> None:
        first = Polygon([(0, 0), (1, 0), (1, 1), (0, 0)])
        second = Polygon([(2, 0), (3, 0), (3, 1), (2, 0)])
        nested = GeometryCollection([MultiPolygon([first, second])])
        self.assertEqual(len(polygon_parts(nested)), 2)

    def test_ocr_matcher_preserves_geological_code_grammar(self) -> None:
        codes = ["Pg3+N1", "Pg2+3", "Pg1+2", "Cr2", "Q"]
        self.assertEqual(match_legend_code("Pg2+N", codes)[0], "Pg3+N1")
        self.assertEqual(match_legend_code("Pg3+3", codes)[0], "Pg2+3")
        self.assertEqual(match_legend_code("Cr3", codes)[0], "Cr2")
        self.assertIsNone(match_legend_code("Q", codes))
        self.assertIsNone(match_legend_code("ordinary word", codes))
        self.assertIsNone(match_legend_code("Pg2+N", ["Cr2"]))

    def test_multiscale_ocr_abstains_on_spatial_code_conflict(self) -> None:
        base = {"x": 100.0, "y": 200.0, "ocr_score": 0.9, "match_method": "exact"}
        points = [
            {**base, "code": "Cr2", "ocr_pass": "tile_700"},
            {**base, "x": 101.0, "code": "Cr2", "ocr_pass": "tile_900"},
            {**base, "x": 500.0, "code": "Pg2+3", "ocr_pass": "tile_700"},
            {**base, "x": 501.0, "code": "C2-3", "ocr_pass": "tile_1100"},
        ]
        result, conflicts = deduplicate_code_points(points)
        self.assertEqual(conflicts, 1)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["code"], "Cr2")
        self.assertEqual(result[0]["ensemble_support"], 2)

    def test_synthetic_labels_vectorize_without_source_artifact(self) -> None:
        labels = np.zeros((64, 64), dtype=np.uint8)
        labels[8:28, 8:28] = 1
        labels[36:57, 34:59] = 1
        centres_lab = np.asarray([[220, 128, 128], [100, 170, 150]], dtype=np.float32)
        centres_bgr = np.asarray([[220, 220, 220], [50, 70, 170]], dtype=np.uint8)
        features, classes, _, qa = vectorize_polygons(
            labels,
            centres_lab,
            centres_bgr,
            legend=[],
            bounds=Bounds(0.0, 0.0, 1.0, 1.0),
            min_area=10.0,
            simplify=0.5,
        )
        self.assertGreaterEqual(len(features), 3)
        self.assertEqual(len(classes), 2)
        self.assertTrue(all(shape(feature["geometry"]).is_valid for feature in features))
        self.assertGreater(qa["final_geojson_union_sheet_coverage"], 0.9)


class GeneratedArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.output = ROOT / "artifacts" / "l42_karsakpay_1949"
        if not cls.output.exists():
            raise unittest.SkipTest("Run the PoC first to validate generated artifacts")

    def test_metrics_match_expected_proof_run(self) -> None:
        metrics = json.loads((self.output / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(metrics["pipeline_version"], PIPELINE_VERSION)
        self.assertGreater(metrics["qa"]["polygon_count"], 500)
        self.assertGreater(metrics["qa"]["retained_pixel_coverage_on_valid_data"], 0.96)
        self.assertGreater(metrics["qa"]["rasterized_vector_agreement_on_covered"], 0.99)
        self.assertGreater(metrics["qa"]["final_geojson_union_sheet_coverage"], 0.93)
        self.assertLess(metrics["qa"]["final_geojson_overlap_sheet_share"], 0.000001)
        self.assertGreater(metrics["boundary_support"]["edge_supported_boundary_share"], 0.87)
        self.assertGreater(metrics["boundary_support"]["support_lift_over_shifted_control"], 0.42)
        self.assertEqual(metrics["parameters"]["majority_kernel"], 7)
        self.assertEqual(metrics["parameters"]["watershed_radius_px"], 6)
        self.assertEqual(metrics["parameters"]["watershed_preserve_min_area_px"], 1000)
        self.assertGreater(metrics["watershed_refinement"]["restored_component_seeds"], 0)
        self.assertEqual(metrics["semantic_holdout"]["test_points"], 20)
        self.assertEqual(metrics["semantic_holdout"]["located_points"], 20)
        self.assertEqual(metrics["semantic_style_holdout"]["top1_accuracy"], 0.45)
        self.assertEqual(metrics["semantic_style_holdout"]["top3_accuracy"], 0.85)
        self.assertGreaterEqual(metrics["hybrid_semantic_holdout"]["top1_accuracy"], 0.8)
        self.assertEqual(metrics["hybrid_semantic_holdout"]["top3_accuracy"], 0.95)
        self.assertEqual(metrics["hybrid_semantic_holdout"]["ocr_predictions"], 12)
        self.assertGreaterEqual(
            metrics["semantic_anchors"]["manual_anchor_associated_polygon_area_share"], 0.3
        )
        self.assertEqual(metrics["ocr_validation"]["precision_on_matched_controls"], 1.0)
        self.assertGreaterEqual(metrics["ocr_validation"]["manual_control_recall"], 0.58)
        self.assertEqual(metrics["ocr_validation"]["predefined_20_point_subset"]["control_recall"], 0.6)
        self.assertGreaterEqual(metrics["ocr_anchors"]["new_ocr_candidate_features"], 5)
        self.assertIsNotNone(metrics["semantic_coverage"])
        self.assertIn("interpretation_warning", metrics["semantic_coverage"])
        ocr = json.loads((self.output / "ocr_unit_code_candidates.json").read_text(encoding="utf-8"))
        self.assertEqual(metrics["ocr_validation"]["ocr_candidates"], len(ocr["points"]))
        self.assertEqual(ocr["pipeline_version"], "multiresolution-accuracy-v4")
        self.assertEqual(ocr["parameters"]["profile"], "accuracy")
        self.assertEqual(
            [item["name"] for item in ocr["parameters"]["pass_plan"]],
            ["strict_2800", "recall_2800", "recall_3500"],
        )
        self.assertEqual(ocr["statistics"]["legend_code_candidates"], 64)
        self.assertEqual(ocr["statistics"]["exact_matches"], 58)
        self.assertEqual(ocr["statistics"]["fuzzy_matches"], 6)
        self.assertEqual(ocr["statistics"]["single_n_candidates"], 3)
        self.assertGreaterEqual(ocr["statistics"]["discarded_spatial_code_conflicts"], 1)
        source = ROOT / metrics["input"]["path"]
        self.assertEqual(metrics["input"]["sha256"], hashlib.sha256(source.read_bytes()).hexdigest())
        self.assertEqual(ocr["input"]["sha256"], metrics["input"]["sha256"])
        self.assertEqual(metrics["config"]["sha256"], ocr["config"]["sha256"])
        self.assertEqual(metrics["ocr_points"]["pipeline_version"], ocr["pipeline_version"])
        semantic_raster = self.output / metrics["semantic_model_input"]["path"]
        self.assertEqual(
            metrics["semantic_model_input"]["sha256"],
            hashlib.sha256(semantic_raster.read_bytes()).hexdigest(),
        )
        self.assertTrue(metrics["line_candidate_detection"]["truncated"])
        self.assertEqual(metrics["line_candidate_detection"]["exported_segments"], 450)

    def test_all_generated_geometries_are_valid(self) -> None:
        polygon_geometries = []
        for filename in ["geological_unit_candidates.geojson", "red_line_candidates.geojson", "map_boundary.geojson"]:
            collection = json.loads((self.output / filename).read_text(encoding="utf-8"))
            for feature in collection["features"]:
                geometry = shape(feature["geometry"])
                self.assertFalse(geometry.is_empty, filename)
                self.assertTrue(geometry.is_valid, filename)
                if filename == "geological_unit_candidates.geojson":
                    polygon_geometries.append(geometry)
                    properties = feature["properties"]
                    self.assertNotIn("legend_code_confirmed", properties)
                    self.assertEqual(
                        properties.get("style_model_status"),
                        "automatic_style_model_requires_review",
                    )
                    self.assertEqual(len(properties.get("style_model_top3_candidates", [])), 3)
                    self.assertEqual(len(properties.get("style_model_rank_scores", [])), 3)
                    if properties.get("legend_code_manual_anchor") is not None:
                        self.assertEqual(
                            properties.get("classification_status"),
                            "manual_label_anchor_boundary_requires_review",
                        )
                    if properties.get("legend_code_ocr_candidate") is not None:
                        self.assertIsNone(properties.get("legend_code_manual_anchor"))
                        self.assertEqual(
                            properties.get("ocr_semantic_status"),
                            "automatic_ocr_legend_candidate_requires_review",
                        )
                        self.assertTrue(properties.get("ocr_detection_evidence"))
                    polygons = [geometry] if geometry.geom_type == "Polygon" else list(geometry.geoms)
                    for polygon in polygons:
                        self.assertTrue(polygon.exterior.is_ccw, filename)
                        self.assertTrue(all(not ring.is_ccw for ring in polygon.interiors), filename)
        union = unary_union(polygon_geometries)
        overlap = sum(geometry.area for geometry in polygon_geometries) - union.area
        self.assertLess(abs(overlap), 1e-10)


if __name__ == "__main__":
    unittest.main()
