"""Map-style semantic classifier calibrated from sparse printed-code anchors.

The model is deliberately conservative: it returns ranked geological unit-code
proposals only.  It does not confirm labels, apply OCR, or use an abstention
threshold.  Callers must preserve that provenance and keep predictions in a
review-required field.

The frozen L-42 configuration is a rank ensemble of:

* ExtraTrees on compact Lab/HSV/texture features at radius 21 px (weight 0.75)
* an RBF SVM on robust median Lab at radius 11 px (weight 0.25)

Coordinates may be supplied in any square coordinate space by passing its
``coordinate_size``; they are scaled to the rectified image dimensions.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


EXTRA_WEIGHT = 0.75
SVM_WEIGHT = 0.25
EXTRA_RADIUS_PX = 21
SVM_RADIUS_PX = 11


@dataclass(frozen=True)
class SemanticPrediction:
    """Ranked, review-required semantic proposal at one map point."""

    x: float
    y: float
    top_codes: tuple[str, ...]
    rank_scores: tuple[float, ...]
    status: str = "automatic_style_model_requires_review"
    provenance: str = "sparse_anchor_extra_svm_rank_ensemble_v1"


def deterministic_score_order(scores: Sequence[float], classes: Sequence[str]) -> np.ndarray:
    """Rank descending scores with an explicit lexical class tie-break."""

    score_array = np.asarray(scores, dtype=float)
    class_array = np.asarray(classes, dtype=str)
    if score_array.ndim != 1 or class_array.ndim != 1 or len(score_array) != len(class_array):
        raise ValueError("scores and classes must be same-length one-dimensional arrays")
    return np.lexsort((class_array, -score_array))


def _circular_patch(array: np.ndarray, x: int, y: int, radius: int) -> np.ndarray:
    height, width = array.shape[:2]
    x0, x1 = max(0, x - radius), min(width, x + radius + 1)
    y0, y1 = max(0, y - radius), min(height, y + radius + 1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    mask = (xx - x) ** 2 + (yy - y) ** 2 <= radius**2
    return array[y0:y1, x0:x1][mask]


def _scaled_pixel(point: dict[str, Any], image: np.ndarray, coordinate_size: float) -> tuple[int, int]:
    if coordinate_size <= 0:
        raise ValueError("coordinate_size must be positive")
    x = int(round(float(point["x"]) * image.shape[1] / coordinate_size))
    y = int(round(float(point["y"]) * image.shape[0] / coordinate_size))
    x = min(max(x, 0), image.shape[1] - 1)
    y = min(max(y, 0), image.shape[0] - 1)
    return x, y


def _robust_colour_values(lab_values: np.ndarray, hsv_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Suppress dark printed ink while retaining the dominant unit fill."""

    keep = lab_values[:, 0] >= np.percentile(lab_values[:, 0], 25)
    if not np.any(keep):
        keep = np.ones(len(lab_values), dtype=bool)
    return lab_values[keep], hsv_values[keep]


def extract_semantic_features(
    image_bgr: np.ndarray,
    points: Sequence[dict[str, Any]],
    coordinate_size: float = 2800.0,
) -> dict[str, np.ndarray]:
    """Extract the exact frozen ExtraTrees and SVM feature vectors.

    Returns ``{"compact_r21": (N, 12), "lab_r11": (N, 3)}``.
    ``image_bgr`` must be an OpenCV-style uint8 BGR image.
    """

    if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("image_bgr must be a non-empty HxWx3 BGR image")
    if image_bgr.dtype != np.uint8:
        raise ValueError("image_bgr must have dtype uint8")

    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gradient = cv2.magnitude(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3),
    )

    compact_rows: list[np.ndarray] = []
    svm_rows: list[np.ndarray] = []
    for point in points:
        x, y = _scaled_pixel(point, image_bgr, coordinate_size)

        lab21 = _circular_patch(lab, x, y, EXTRA_RADIUS_PX)
        hsv21 = _circular_patch(hsv, x, y, EXTRA_RADIUS_PX)
        gray21 = _circular_patch(gray, x, y, EXTRA_RADIUS_PX)
        gradient21 = _circular_patch(gradient, x, y, EXTRA_RADIUS_PX)
        lab21_kept, hsv21_kept = _robust_colour_values(lab21, hsv21)
        texture = np.asarray(
            [
                np.std(gray21),
                np.percentile(gray21, 75) - np.percentile(gray21, 25),
                np.mean(gradient21),
                np.std(gradient21),
                np.percentile(gradient21, 90),
                np.mean(gradient21 > 40.0),
            ],
            dtype=np.float32,
        )
        compact_rows.append(
            np.concatenate(
                [
                    np.median(lab21_kept, axis=0),
                    np.median(hsv21_kept, axis=0),
                    texture,
                ]
            ).astype(np.float32)
        )

        lab11 = _circular_patch(lab, x, y, SVM_RADIUS_PX)
        hsv11 = _circular_patch(hsv, x, y, SVM_RADIUS_PX)
        lab11_kept, _ = _robust_colour_values(lab11, hsv11)
        svm_rows.append(np.median(lab11_kept, axis=0).astype(np.float32))

    if not points:
        return {
            "compact_r21": np.empty((0, 12), dtype=np.float32),
            "lab_r11": np.empty((0, 3), dtype=np.float32),
        }
    return {"compact_r21": np.vstack(compact_rows), "lab_r11": np.vstack(svm_rows)}


def _rank_scores(model: Any, rows: np.ndarray, global_classes: Sequence[str]) -> np.ndarray:
    """Convert uncalibrated model output to comparable Borda-style rank scores."""

    model_classes = np.asarray(model.classes_, dtype=str)
    results: list[np.ndarray] = []
    for row in rows:
        if hasattr(model, "predict_proba"):
            raw = np.asarray(model.predict_proba(row[None])[0], dtype=float)
        else:
            decision = np.asarray(model.decision_function(row[None]), dtype=float)
            raw = decision[0] if decision.ndim > 1 else decision
            if raw.size == 1 and len(model_classes) == 2:
                margin = float(raw.reshape(-1)[0])
                raw = np.asarray([-margin, margin], dtype=float)
        ranked = model_classes[deterministic_score_order(raw, model_classes)].tolist()
        rank_by_class = {code: rank for rank, code in enumerate(ranked)}
        denominator = max(len(ranked) - 1, 1)
        results.append(
            np.asarray(
                [(len(ranked) - 1 - rank_by_class[code]) / denominator for code in global_classes],
                dtype=np.float64,
            )
        )
    if not results:
        return np.empty((0, len(global_classes)), dtype=np.float64)
    return np.vstack(results)


class SemanticStyleModel:
    """Sparse-anchor within-style classifier that returns review-only top-k codes."""

    def __init__(self) -> None:
        self.extra_model = ExtraTreesClassifier(
            n_estimators=512,
            min_samples_leaf=1,
            max_features="sqrt",
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        )
        self.svm_model = Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    SVC(C=3.0, gamma=0.01, kernel="rbf", class_weight="balanced"),
                ),
            ]
        )
        self.classes_: tuple[str, ...] = ()
        self.training_anchor_count_: int = 0

    def fit(
        self,
        image_bgr: np.ndarray,
        labelled_points: Sequence[dict[str, Any]],
        coordinate_size: float = 2800.0,
    ) -> "SemanticStyleModel":
        """Fit from sparse points containing ``x``, ``y`` and ``code``."""

        if not labelled_points:
            raise ValueError("At least one labelled point is required")
        labels = np.asarray([str(point["code"]) for point in labelled_points])
        if len(set(labels.tolist())) < 2:
            raise ValueError("At least two semantic classes are required")
        features = extract_semantic_features(image_bgr, labelled_points, coordinate_size)
        self.extra_model.fit(features["compact_r21"], labels)
        self.svm_model.fit(features["lab_r11"], labels)
        self.classes_ = tuple(sorted(set(labels.tolist())))
        self.training_anchor_count_ = len(labelled_points)
        return self

    def predict_topk(
        self,
        image_bgr: np.ndarray,
        points: Sequence[dict[str, Any]],
        coordinate_size: float = 2800.0,
        k: int = 3,
    ) -> list[SemanticPrediction]:
        """Return top-k proposals for arbitrary ``x``/``y`` points."""

        if not self.classes_:
            raise RuntimeError("Model must be fitted before prediction")
        if k <= 0:
            raise ValueError("k must be positive")
        k = min(k, len(self.classes_))
        features = extract_semantic_features(image_bgr, points, coordinate_size)
        extra_scores = _rank_scores(self.extra_model, features["compact_r21"], self.classes_)
        svm_scores = _rank_scores(self.svm_model, features["lab_r11"], self.classes_)
        combined = EXTRA_WEIGHT * extra_scores + SVM_WEIGHT * svm_scores
        result: list[SemanticPrediction] = []
        for point, scores in zip(points, combined):
            order = deterministic_score_order(scores, self.classes_)[:k]
            result.append(
                SemanticPrediction(
                    x=float(point["x"]),
                    y=float(point["y"]),
                    top_codes=tuple(self.classes_[int(index)] for index in order),
                    rank_scores=tuple(float(scores[int(index)]) for index in order),
                )
            )
        return result


def split_control_points(control_data: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Apply the declared frozen split without inspecting labels to choose it."""

    test_indices = {int(index) for index in control_data["test_indices"]}
    points = list(control_data["points"])
    train = [point for index, point in enumerate(points) if index not in test_indices]
    test = [point for index, point in enumerate(points) if index in test_indices]
    return train, test


def fit_from_control_data(
    image_bgr: np.ndarray,
    control_data: dict[str, Any],
) -> SemanticStyleModel:
    """Fit only the non-test controls declared by ``test_indices``."""

    train, _ = split_control_points(control_data)
    coordinate_size = float(control_data.get("coordinate_size", 2800))
    return SemanticStyleModel().fit(image_bgr, train, coordinate_size)


def evaluate_frozen_split(image_bgr: np.ndarray, control_data: dict[str, Any]) -> dict[str, Any]:
    """Fit on the declared train controls and evaluate the frozen test once."""

    train, test = split_control_points(control_data)
    coordinate_size = float(control_data.get("coordinate_size", 2800))
    model = SemanticStyleModel().fit(image_bgr, train, coordinate_size)
    predictions = model.predict_topk(image_bgr, test, coordinate_size, k=3)
    truth = [str(point["code"]) for point in test]
    top1 = [prediction.top_codes[0] == expected for prediction, expected in zip(predictions, truth)]
    top3 = [expected in prediction.top_codes[:3] for prediction, expected in zip(predictions, truth)]
    return {
        "protocol": "fit declared non-test controls; evaluate declared frozen test indices",
        "train_points": len(train),
        "test_points": len(test),
        "top1_correct": int(sum(top1)),
        "top1_accuracy": float(np.mean(top1)),
        "top3_correct": int(sum(top3)),
        "top3_accuracy": float(np.mean(top3)),
        "predictions": [
            {
                "expected": expected,
                **asdict(prediction),
            }
            for expected, prediction in zip(truth, predictions)
        ],
    }


def _load_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--controls", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    image = _load_image(args.image)
    controls = json.loads(args.controls.read_text(encoding="utf-8"))
    result = evaluate_frozen_split(image, controls)
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
