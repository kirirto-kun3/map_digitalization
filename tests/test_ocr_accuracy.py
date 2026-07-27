import unittest
from pathlib import Path

import numpy as np

from src.extract_printed_unit_codes import (
    SHORT_CODE_MIN_SCORE,
    accuracy_pass_plan,
    candidate_from_detection,
    deduplicate_code_points,
    deterministic_engine_parameters,
    finalize_cross_pass_candidates,
    match_accuracy_single_n,
    ocr_profile_provenance,
    retain_recall_candidate,
    reject_output_alias,
    retain_single_n_candidate,
    scale_box,
    select_single_n_candidates,
)


class OCRAccuracyUnitTests(unittest.TestCase):
    def test_accuracy_pass_plan_is_frozen(self) -> None:
        plan = accuracy_pass_plan()
        self.assertEqual([item.name for item in plan], ["strict_2800", "recall_2800", "recall_3500"])
        self.assertEqual(plan[0].tile_sizes, (700, 900, 1100))
        self.assertEqual(plan[1].tile_sizes, (500, 600, 800, 1000))
        self.assertEqual(plan[2].tile_sizes, (625, 750, 1000, 1250))
        self.assertEqual(plan[2].rectified_size, 3500)
        self.assertTrue(plan[2].collect_single_n)
        self.assertEqual(plan[1].minimum_ocr_score, 0.30)
        self.assertEqual(plan[1].box_threshold, 0.20)

    def test_box_scaling_and_candidate_coordinates_share_2800_space(self) -> None:
        box = np.asarray([[100.0, 200.0], [200.0, 200.0], [200.0, 240.0], [100.0, 240.0]])
        scaled = scale_box(box, source_size=3500, target_size=2800)
        np.testing.assert_allclose(scaled, box * 0.8)
        point = candidate_from_detection(
            box,
            "Cr2",
            0.91,
            "recall_3500/tile_750",
            ["Cr2"],
            3500,
            2800,
        )
        self.assertIsNotNone(point)
        assert point is not None
        self.assertEqual((point["x"], point["y"]), (120.0, 176.0))
        self.assertEqual(point["box_height"], 32.0)
        self.assertEqual(point["ocr_resolution"], 3500)

    def test_recall_filter_is_conservative_for_short_codes(self) -> None:
        base = {"code": "D1", "ocr_score": SHORT_CODE_MIN_SCORE - 0.01, "ensemble_support": 1}
        self.assertFalse(retain_recall_candidate(base))
        self.assertTrue(retain_recall_candidate({**base, "ocr_score": SHORT_CODE_MIN_SCORE}))
        self.assertTrue(retain_recall_candidate({**base, "ensemble_support": 2}))
        self.assertTrue(retain_recall_candidate({**base, "code": "Cr2"}))

    def test_single_n_gate_is_case_sensitive_and_uses_scaled_height(self) -> None:
        codes = ["N", "Q", "q"]
        self.assertEqual(match_accuracy_single_n("N", codes), ("N", "exact", 0))
        self.assertIsNone(match_accuracy_single_n("n", codes))
        self.assertIsNone(match_accuracy_single_n("Q", codes))
        accepted = {"code": "N", "ocr_text": "N", "box_height": 10.0, "ocr_score": 0.9}
        self.assertTrue(retain_single_n_candidate(accepted))
        self.assertFalse(retain_single_n_candidate({**accepted, "box_height": 9.99}))
        self.assertFalse(retain_single_n_candidate({**accepted, "ocr_text": "n"}))
        self.assertFalse(retain_single_n_candidate({**accepted, "ocr_score": 0.6999}))

    def test_single_n_abstains_on_pre_filter_short_code_conflict(self) -> None:
        weak_ar = {
            "x": 110.0, "y": 100.0, "code": "Ar", "ocr_text": "AR", "ocr_score": 0.33,
            "match_method": "exact", "ocr_pass": "recall_3500/tile_625", "single_character": False,
        }
        possible_n = {
            "x": 100.0, "y": 100.0, "code": "N", "ocr_text": "N", "ocr_score": 0.99,
            "match_method": "exact", "ocr_pass": "recall_3500/tile_750", "single_character": True,
            "box_height": 14.0,
        }
        self.assertFalse(retain_recall_candidate(weak_ar))
        selected, conflicts = select_single_n_candidates([weak_ar], [possible_n])
        self.assertEqual(selected, [])
        self.assertEqual(conflicts, 1)

    def test_deduplication_is_independent_of_input_order(self) -> None:
        points = [
            {"x": 100.0, "y": 100.0, "code": "Cr2", "ocr_text": "Cr2", "ocr_score": 0.9,
             "match_method": "exact", "ocr_pass": "b"},
            {"x": 101.0, "y": 100.0, "code": "Cr2", "ocr_text": "Cr2", "ocr_score": 0.9,
             "match_method": "exact", "ocr_pass": "a"},
            {"x": 500.0, "y": 500.0, "code": "Pg2+3", "ocr_text": "Pg2+3", "ocr_score": 0.8,
             "match_method": "exact", "ocr_pass": "a"},
        ]
        forward = deduplicate_code_points(points)
        backward = deduplicate_code_points(list(reversed(points)))
        self.assertEqual(forward, backward)
        self.assertEqual(forward[0][0]["ocr_pass"], "b")

    def test_deduplication_keeps_highest_priority_seed_for_sparse_set_indices(self) -> None:
        points = [
            {"x": 0.0, "y": 0.0, "code": "Cr2", "ocr_text": "Cr2", "ocr_score": 0.99,
             "match_method": "exact", "ocr_pass": "singleton"},
            {"x": 500.0, "y": 500.0, "code": "D1", "ocr_text": "D1", "ocr_score": 0.98,
             "match_method": "exact", "ocr_pass": "best"},
        ]
        points.extend(
            {"x": 1000.0 + index * 100.0, "y": 1000.0, "code": "Cr2", "ocr_text": "Cr2",
             "ocr_score": 0.97 - index * 0.01, "match_method": "exact", "ocr_pass": f"filler-{index}"}
            for index in range(6)
        )
        points.append(
            {"x": 501.0, "y": 500.0, "code": "D1", "ocr_text": "D1", "ocr_score": 0.91,
             "match_method": "exact", "ocr_pass": "weaker"}
        )
        result, conflicts = deduplicate_code_points(points)
        grouped = next(point for point in result if point["code"] == "D1")
        self.assertEqual(conflicts, 0)
        self.assertEqual(grouped["ocr_pass"], "best")
        self.assertEqual(grouped["ocr_score"], 0.98)

    def test_equal_priority_deduplication_is_independent_of_box_input_order(self) -> None:
        base = {
            "x": 100.0, "y": 100.0, "code": "Cr2", "ocr_text": "Cr2", "ocr_score": 0.9,
            "match_method": "exact", "edit_distance": 0, "ocr_pass": "same",
        }
        first = {**base, "box_height": 10.0, "box": [[0, 0], [1, 0], [1, 1], [0, 1]]}
        second = {**base, "box_height": 20.0, "box": [[0, 0], [2, 0], [2, 2], [0, 2]]}
        self.assertEqual(
            deduplicate_code_points([first, second]),
            deduplicate_code_points([second, first]),
        )

    def test_single_n_conflict_count_excludes_unrelated_multi_conflict(self) -> None:
        base = {"ocr_text": "x", "ocr_score": 0.9, "match_method": "exact", "ocr_pass": "pass"}
        multi = [
            {**base, "x": 100.0, "y": 100.0, "code": "Cr2"},
            {**base, "x": 101.0, "y": 100.0, "code": "D1"},
        ]
        single_n = [
            {**base, "x": 500.0, "y": 500.0, "code": "N", "ocr_text": "N",
             "single_character": True, "box_height": 14.0}
        ]
        selected, conflicts = select_single_n_candidates(multi, single_n)
        self.assertEqual(conflicts, 0)
        self.assertEqual(len(selected), 1)

    def test_final_cross_pass_gate_rejects_nearby_single_n_and_multi_code(self) -> None:
        base = {"ocr_text": "x", "match_method": "exact", "ocr_pass": "pass"}
        multi = [
            {**base, "x": 1925.5, "y": 414.0, "code": "D1", "ocr_score": 0.91},
            {**base, "x": 400.0, "y": 400.0, "code": "Cr2", "ocr_score": 0.95},
        ]
        single_n = [
            {**base, "x": 1951.6, "y": 409.6, "code": "N", "ocr_text": "N",
             "ocr_score": 0.65, "single_character": True, "box_height": 22.5}
        ]
        selected, conflicts = finalize_cross_pass_candidates(multi, single_n)
        self.assertEqual(conflicts, 1)
        self.assertEqual([point["code"] for point in selected], ["Cr2", "D1"])

    def test_engine_parameters_pin_cpu_threads(self) -> None:
        params = deterministic_engine_parameters()
        self.assertEqual(params["EngineConfig.onnxruntime.intra_op_num_threads"], 1)
        self.assertEqual(params["EngineConfig.onnxruntime.inter_op_num_threads"], 1)

    def test_legacy_and_accuracy_profiles_have_distinct_honest_provenance(self) -> None:
        self.assertEqual(ocr_profile_provenance("accuracy")[0], "multiresolution-accuracy-v4")
        legacy_version, legacy_method = ocr_profile_provenance("legacy")
        self.assertEqual(legacy_version, "multiscale-strict-v2")
        self.assertIn("single-resolution", legacy_method)

    def test_ocr_output_cannot_overwrite_an_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not overwrite"):
            reject_output_alias(Path("same.json"), [Path("same.json")])


if __name__ == "__main__":
    unittest.main()
