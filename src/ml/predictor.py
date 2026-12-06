# Dự đoán nhãn cử chỉ từ 21 điểm mốc và làm mượt kết quả theo cửa sổ trượt

from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.ml.features import FEATURE_VECTOR_SIZE, extract_landmark_features
from src.ml.training import load_trained_model

# Ngưỡng độ tin cậy mặc định để chấp nhận kết quả phân loại cử chỉ
DEFAULT_CONFIDENCE_THRESHOLD = 0.6
# Kích thước cửa sổ trượt mặc định cho thuật toán làm mượt majority voting
DEFAULT_SMOOTHING_WINDOW = 5

# Bảng tên hiển thị thân thiện kèm mô tả tiếng Việt cho 7 cử chỉ chuẩn
GESTURE_DISPLAY_NAMES: dict[str, str] = {
    "fist": "fist (Nắm tay)",
    "open_palm": "open_palm (Xòe bàn tay)",
    "point": "point (Chỉ ngón trỏ)",
    "peace": "peace (Chữ V / Hai ngón)",
    "ok": "ok (Dấu OK)",
    "thumbs_up": "thumbs_up (Ngón cái lên)",
    "rock": "rock (Chữ Rock)",
}


# Kết quả dự đoán một cử chỉ kèm độ tin cậy và trạng thái đạt ngưỡng
@dataclass(frozen=True)
class GesturePrediction:
    label: str | None
    raw_label: str
    confidence: float
    is_confident: bool


# Định dạng nhãn cử chỉ kèm mô tả dễ đọc cho giao diện người dùng
def format_gesture_label(label: str | None) -> str:
    if label is None:
        return "Không rõ"
    return GESTURE_DISPLAY_NAMES.get(label, label)


# Bộ phân loại cử chỉ bọc mô hình scikit-learn đã huấn luyện và lọc ngưỡng tin cậy
class GestureClassifier:
    # Khởi tạo bộ phân loại từ estimator, danh sách nhãn và ngưỡng tin cậy
    def __init__(
        self,
        estimator: Any,
        labels: Sequence[str],
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        feature_size: int = FEATURE_VECTOR_SIZE,
    ) -> None:
        if not labels:
            raise ValueError("Danh sách nhãn của mô hình cử chỉ không được rỗng.")
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold phải nằm trong khoảng [0.0, 1.0].")
        if feature_size != FEATURE_VECTOR_SIZE:
            raise ValueError(
                f"Kích thước đặc trưng của mô hình ({feature_size}) "
                f"không khớp chuẩn {FEATURE_VECTOR_SIZE}."
            )

        self._estimator = estimator
        self._labels = tuple(str(label) for label in labels)
        self._confidence_threshold = float(confidence_threshold)

    # Nạp bộ phân loại từ cặp file .joblib và metadata .json đã lưu ở bước huấn luyện
    @classmethod
    def from_files(
        cls,
        model_path: str | Path,
        metadata_path: str | Path,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> "GestureClassifier":
        estimator, metadata = load_trained_model(model_path, metadata_path)
        raw_labels = metadata.get("labels")
        if not isinstance(raw_labels, list) or not raw_labels:
            raise ValueError("File metadata nhãn thiếu danh sách 'labels' hợp lệ.")

        feature_size = int(metadata.get("feature_size", FEATURE_VECTOR_SIZE))
        return cls(
            estimator=estimator,
            labels=raw_labels,
            confidence_threshold=confidence_threshold,
            feature_size=feature_size,
        )

    # Trả về ngưỡng độ tin cậy đang cấu hình
    @property
    def confidence_threshold(self) -> float:
        return self._confidence_threshold

    # Trả về danh sách nhãn mà mô hình hỗ trợ
    @property
    def labels(self) -> tuple[str, ...]:
        return self._labels

    # Dự đoán nhãn cử chỉ từ vector đặc trưng 42 chiều đã chuẩn hóa
    def predict_features(
        self,
        features: Sequence[float] | np.ndarray,
    ) -> GesturePrediction:
        feature_array = np.asarray(features, dtype=np.float32)
        if feature_array.ndim != 1 or feature_array.shape[0] != FEATURE_VECTOR_SIZE:
            raise ValueError(
                f"Vector đặc trưng phải là mảng 1 chiều gồm {FEATURE_VECTOR_SIZE} phần tử."
            )

        sample_batch = feature_array.reshape(1, -1)

        # Lấy phân phối xác suất nếu mô hình hỗ trợ predict_proba
        if hasattr(self._estimator, "predict_proba"):
            probabilities = np.asarray(
                self._estimator.predict_proba(sample_batch)[0],
                dtype=np.float64,
            )
            classes = getattr(self._estimator, "classes_", self._labels)
            best_idx = int(np.argmax(probabilities))
            raw_label = str(classes[best_idx])
            confidence = float(np.clip(probabilities[best_idx], 0.0, 1.0))
        else:
            predicted = self._estimator.predict(sample_batch)
            raw_label = str(predicted[0])
            confidence = 1.0

        is_confident = confidence >= self._confidence_threshold
        accepted_label = raw_label if is_confident else None
        return GesturePrediction(
            label=accepted_label,
            raw_label=raw_label,
            confidence=confidence,
            is_confident=is_confident,
        )

    # Trích xuất đặc trưng từ 21 điểm mốc bàn tay và dự đoán cử chỉ
    def predict_landmarks(
        self,
        landmarks: Sequence[Sequence[float]],
    ) -> GesturePrediction:
        features = extract_landmark_features(landmarks)
        return self.predict_features(features)


# Bộ làm mượt nhãn cử chỉ theo cửa sổ trượt sử dụng majority voting
class GestureSmoother:
    # Khởi tạo kích thước cửa sổ trượt và số phiếu tối thiểu để chốt nhãn ổn định
    def __init__(
        self,
        window_size: int = DEFAULT_SMOOTHING_WINDOW,
        min_votes: int | None = None,
    ) -> None:
        if window_size < 1:
            raise ValueError("window_size phải lớn hơn hoặc bằng 1.")

        default_min_votes = (window_size // 2) + 1
        resolved_min_votes = default_min_votes if min_votes is None else int(min_votes)
        if not 1 <= resolved_min_votes <= window_size:
            raise ValueError("min_votes phải nằm trong khoảng [1, window_size].")

        self._window_size = int(window_size)
        self._min_votes = resolved_min_votes
        self._history: deque[tuple[str | None, float]] = deque(maxlen=self._window_size)

    # Xóa lịch sử cửa sổ khi mất bàn tay hoặc chuyển đổi nguồn đầu vào
    def reset(self) -> None:
        self._history.clear()

    # Cập nhật dự đoán mới nhất và trả về nhãn đã làm mượt theo đa số phiếu
    def update(self, prediction: GesturePrediction) -> GesturePrediction:
        recorded_label = prediction.label if prediction.is_confident else None
        self._history.append((recorded_label, float(prediction.confidence)))

        confident_labels = [label for label, _conf in self._history if label is not None]
        if not confident_labels:
            return GesturePrediction(
                label=None,
                raw_label=prediction.raw_label,
                confidence=prediction.confidence,
                is_confident=False,
            )

        counts = Counter(confident_labels)
        top_label, top_votes = counts.most_common(1)[0]
        if top_votes < self._min_votes:
            return GesturePrediction(
                label=None,
                raw_label=prediction.raw_label,
                confidence=prediction.confidence,
                is_confident=False,
            )

        # Tính độ tin cậy trung bình trên các khung hình thuộc nhãn thắng phiếu
        matching_confidences = [
            conf for label, conf in self._history if label == top_label
        ]
        averaged_confidence = float(sum(matching_confidences) / len(matching_confidences))
        return GesturePrediction(
            label=top_label,
            raw_label=prediction.raw_label,
            confidence=averaged_confidence,
            is_confident=True,
        )
