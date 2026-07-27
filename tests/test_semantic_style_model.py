import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.semantic_style_model import (
    SemanticStyleModel,
    deterministic_score_order,
    evaluate_frozen_split,
    extract_semantic_features,
    fit_from_control_data,
    split_control_points,
)


ROOT = Path(__file__).resolve().parents[1]
IMAGE_PATH = ROOT / "artifacts/l42_karsakpay_1949/01_rectified_semantic.png"
CONTROL_PATH = ROOT / "data/validation/l42_printed_label_points.json"


def load_real_inputs():
    if not IMAGE_PATH.exists():
        pytest.skip("Generated L-42 artifact is not present; run run_poc.ps1 for integration checks")
    image = cv2.imread(str(IMAGE_PATH), cv2.IMREAD_COLOR)
    assert image is not None
    controls = json.loads(CONTROL_PATH.read_text(encoding="utf-8"))
    return image, controls


def test_feature_extraction_is_exact_shape_finite_and_deterministic():
    image = np.full((96, 96, 3), (140, 180, 220), dtype=np.uint8)
    cv2.line(image, (0, 48), (95, 48), (25, 25, 25), 2)
    points = [{"x": 2, "y": 2}, {"x": 48, "y": 48}, {"x": 94, "y": 94}]

    first = extract_semantic_features(image, points, coordinate_size=96)
    second = extract_semantic_features(image, points, coordinate_size=96)

    assert first["compact_r21"].shape == (3, 12)
    assert first["lab_r11"].shape == (3, 3)
    assert np.isfinite(first["compact_r21"]).all()
    assert np.isfinite(first["lab_r11"]).all()
    np.testing.assert_array_equal(first["compact_r21"], second["compact_r21"])
    np.testing.assert_array_equal(first["lab_r11"], second["lab_r11"])


def test_score_ties_have_explicit_lexical_order():
    order = deterministic_score_order([0.5, 0.9, 0.9, 0.2], ["z", "beta", "alpha", "x"])
    assert order.tolist() == [2, 1, 0, 3]


def test_declared_split_has_45_train_and_20_frozen_test_points():
    _, controls = load_real_inputs()
    train, test = split_control_points(controls)
    assert len(train) == 45
    assert len(test) == 20
    assert controls["test_indices"] == [10, 14, 15, 16, 20, 23, 24, 28, 30, 35, 36, 38, 44, 51, 52, 55, 59, 61, 63, 64]


def test_frozen_semantic_metrics_reproduce_selected_model():
    image, controls = load_real_inputs()
    result = evaluate_frozen_split(image, controls)

    assert result["train_points"] == 45
    assert result["test_points"] == 20
    assert result["top1_correct"] == 9
    assert result["top1_accuracy"] == pytest.approx(0.45)
    assert result["top3_correct"] == 17
    assert result["top3_accuracy"] == pytest.approx(0.85)


def test_arbitrary_point_api_returns_ranked_review_only_proposals():
    image, controls = load_real_inputs()
    model = fit_from_control_data(image, controls)
    points = [{"x": 500, "y": 500}, {"x": 1400, "y": 1400}, {"x": 2500, "y": 2500}]
    predictions = model.predict_topk(image, points, coordinate_size=2800, k=3)

    assert model.training_anchor_count_ == 45
    assert len(predictions) == 3
    for point, prediction in zip(points, predictions):
        assert prediction.x == point["x"]
        assert prediction.y == point["y"]
        assert len(prediction.top_codes) == 3
        assert len(set(prediction.top_codes)) == 3
        assert len(prediction.rank_scores) == 3
        assert list(prediction.rank_scores) == sorted(prediction.rank_scores, reverse=True)
        assert prediction.status == "automatic_style_model_requires_review"
        assert "confirm" not in prediction.status


def test_model_rejects_prediction_before_fit():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="fitted"):
        SemanticStyleModel().predict_topk(image, [{"x": 1, "y": 1}], coordinate_size=32)


def test_binary_style_model_ranks_both_classes():
    image = np.full((128, 128, 3), 180, dtype=np.uint8)
    image[:, :64] = (70, 100, 210)
    image[:, 64:] = (190, 210, 80)
    anchors = [
        {"x": 20, "y": 20, "code": "left"},
        {"x": 40, "y": 100, "code": "left"},
        {"x": 90, "y": 20, "code": "right"},
        {"x": 110, "y": 100, "code": "right"},
    ]
    model = SemanticStyleModel().fit(image, anchors, coordinate_size=128)
    predictions = model.predict_topk(
        image,
        [{"x": 24, "y": 64}, {"x": 104, "y": 64}],
        coordinate_size=128,
        k=3,
    )
    assert predictions[0].top_codes == ("left", "right")
    assert predictions[1].top_codes == ("right", "left")
