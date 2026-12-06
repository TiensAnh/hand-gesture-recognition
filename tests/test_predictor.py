# Kiểm thử bộ dự đoán cử chỉ, lọc ngưỡng tin cậy, làm mượt cửa sổ trượt và nạp ảnh/model an toàn

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.config.settings import AppConfig
from src.gui.app import load_image_bgr
from src.main import _create_gesture_classifier
from src.ml.dataset import GestureDataset
from src.ml.features import FEATURE_VECTOR_SIZE, GESTURE_LABELS
from src.ml.predictor import (
    GestureClassifier,
    GesturePrediction,
    GestureSmoother,
    format_gesture_label,
)
from src.ml.training import save_trained_model, train_and_evaluate_models
from src.vision.hand_tracker import draw_gesture_label


# Mô hình giả lập trả về phân phối xác suất định trước để kiểm thử bộ lọc ngưỡng tin cậy
class _FakeProbEstimator:
    # Khởi tạo danh sách lớp và xác suất đầu ra cố định
    def __init__(self, classes: list[str], probs: list[float]) -> None:
        self.classes_ = np.asarray(classes, dtype=object)
        self._probs = np.asarray(probs, dtype=np.float64)

    # Trả về ma trận xác suất cho từng mẫu trong batch
    def predict_proba(self, batch: np.ndarray) -> np.ndarray:
        return np.tile(self._probs, (len(batch), 1))


# Mô hình giả lập chỉ hỗ trợ hàm predict (không có predict_proba)
class _FakeHardEstimator:
    # Trả về nhãn cố định cho mọi mẫu đầu vào
    def predict(self, batch: np.ndarray) -> np.ndarray:
        return np.asarray(["peace"] * len(batch), dtype=object)


# Kiểm tra lọc theo ngưỡng độ tin cậy của GestureClassifier
def test_classifier_confidence_threshold_filtering() -> None:
    classes = ["fist", "open_palm", "peace"]
    features = np.zeros(FEATURE_VECTOR_SIZE, dtype=np.float32)

    low_conf_clf = GestureClassifier(
        estimator=_FakeProbEstimator(classes, [0.55, 0.30, 0.15]),
        labels=classes,
        confidence_threshold=0.6,
    )
    low_pred = low_conf_clf.predict_features(features)
    assert low_pred.is_confident is False
    assert low_pred.label is None
    assert low_pred.raw_label == "fist"
    assert low_pred.confidence == pytest.approx(0.55)

    high_conf_clf = GestureClassifier(
        estimator=_FakeProbEstimator(classes, [0.10, 0.82, 0.08]),
        labels=classes,
        confidence_threshold=0.6,
    )
    high_pred = high_conf_clf.predict_features(features)
    assert high_pred.is_confident is True
    assert high_pred.label == "open_palm"
    assert high_pred.raw_label == "open_palm"
    assert high_pred.confidence == pytest.approx(0.82)


# Kiểm tra dự đoán từ 21 điểm landmark và fallback khi mô hình không có predict_proba
def test_classifier_predict_landmarks_and_fallback() -> None:
    clf = GestureClassifier(
        estimator=_FakeHardEstimator(),
        labels=GESTURE_LABELS,
        confidence_threshold=0.7,
    )
    sample_landmarks = [(0.1 + i * 0.01, 0.2 + i * 0.01, 0.0) for i in range(21)]
    pred = clf.predict_landmarks(sample_landmarks)

    assert pred.is_confident is True
    assert pred.label == "peace"
    assert pred.confidence == pytest.approx(1.0)
    assert "peace" in format_gesture_label("peace")
    assert format_gesture_label(None) == "Không rõ"


# Kiểm tra bộ làm mượt cửa sổ trượt majority voting triệt nhiễu đơn lẻ và hỗ trợ reset
def test_gesture_smoother_majority_voting_and_reset() -> None:
    smoother = GestureSmoother(window_size=5, min_votes=3)

    def make_pred(label: str | None, conf: float = 0.9) -> GesturePrediction:
        return GesturePrediction(
            label=label,
            raw_label=label if label is not None else "fist",
            confidence=conf,
            is_confident=label is not None,
        )

    # Hai khung hình đầu chưa đủ tối thiểu 3 phiếu
    assert smoother.update(make_pred("fist", 0.90)).is_confident is False
    assert smoother.update(make_pred("fist", 0.80)).is_confident is False

    # Khung hình thứ 3 cùng nhãn -> chốt nhãn ổn định
    res3 = smoother.update(make_pred("fist", 0.85))
    assert res3.is_confident is True
    assert res3.label == "fist"
    assert res3.confidence == pytest.approx(0.85)

    # Xuất hiện 1 khung hình nhiễu khác nhãn không làm lật kết quả đang ổn định
    res4 = smoother.update(make_pred("rock", 0.95))
    assert res4.is_confident is True
    assert res4.label == "fist"

    # Khung hình nhiễu dưới ngưỡng cũng bị bỏ qua khi đếm phiếu đa số
    res5 = smoother.update(make_pred(None, 0.40))
    assert res5.is_confident is True
    assert res5.label == "fist"

    # Sau khi reset, lịch sử phiếu bị xóa sạch
    smoother.reset()
    assert smoother.update(make_pred("peace", 0.92)).is_confident is False


# Kiểm tra nạp GestureClassifier từ file .joblib và .json thực tế lưu trong tmp_path
def test_classifier_from_files_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    rows: list[np.ndarray] = []
    labels: list[str] = []
    for idx, label in enumerate(("fist", "open_palm", "peace")):
        center = np.zeros(FEATURE_VECTOR_SIZE, dtype=np.float32)
        center[idx * 2] = 1.0
        for _ in range(6):
            rows.append(center + rng.normal(0.0, 0.03, FEATURE_VECTOR_SIZE).astype(np.float32))
            labels.append(label)

    dataset = GestureDataset(features=np.vstack(rows), labels=labels)
    summary = train_and_evaluate_models(dataset, test_size=0.33, random_state=42)

    model_path = tmp_path / "gesture_classifier.joblib"
    labels_path = tmp_path / "gesture_labels.json"
    save_trained_model(
        evaluation=summary.best_evaluation,
        labels=summary.labels,
        model_path=model_path,
        metadata_path=labels_path,
        summary=summary,
    )

    loaded_clf = GestureClassifier.from_files(model_path, labels_path, confidence_threshold=0.5)
    assert loaded_clf.labels == ("fist", "open_palm", "peace")
    prediction = loaded_clf.predict_features(rows[0])
    assert prediction.raw_label == "fist"


# Kiểm tra khởi tạo app an toàn khi chưa có file model cử chỉ trên đĩa
def test_create_gesture_classifier_handles_missing_model(tmp_path: Path) -> None:
    config = AppConfig(
        gesture_model_path=tmp_path / "missing.joblib",
        gesture_labels_path=tmp_path / "missing.json",
    )
    classifier, error_message = _create_gesture_classifier(config)

    assert classifier is None
    assert error_message is not None
    assert "train_model.py" in error_message


# Kiểm tra vẽ nhãn cử chỉ lên ảnh và đọc file ảnh với đường dẫn chứa ký tự Unicode
def test_draw_gesture_label_and_load_unicode_image(tmp_path: Path) -> None:
    frame = np.zeros((120, 240, 3), dtype=np.uint8)
    annotated = draw_gesture_label(frame, gesture_label="thumbs_up", confidence=0.94)
    assert annotated.shape == frame.shape
    assert not np.array_equal(annotated, frame)

    unicode_dir = tmp_path / "ảnh kiểm thử"
    unicode_dir.mkdir(parents=True, exist_ok=True)
    image_path = unicode_dir / "bàn_tay.png"
    ok, encoded = cv2.imencode(".png", frame)
    assert ok is True
    image_path.write_bytes(encoded.tobytes())

    loaded = load_image_bgr(image_path)
    assert loaded is not None
    assert loaded.shape == frame.shape
