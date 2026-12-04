# Huấn luyện, so sánh, đánh giá và lưu mô hình phân loại cử chỉ bàn tay bằng scikit-learn

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from matplotlib.figure import Figure
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.ml.dataset import GestureDataset
from src.ml.features import FEATURE_VECTOR_SIZE, GESTURE_LABELS

# Thứ tự tên các mô hình huấn luyện và so sánh
MODEL_NAMES: tuple[str, ...] = ("MLP", "SVM", "KNN")


# Kết quả đánh giá cho một mô hình phân loại trên tập kiểm thử
@dataclass(frozen=True)
class ModelEvaluation:
    model_name: str
    estimator: Pipeline
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    confusion_matrix: np.ndarray
    classification_report_text: str


# Tổng hợp kết quả huấn luyện toàn bộ các mô hình ứng viên
@dataclass(frozen=True)
class TrainingSummary:
    labels: tuple[str, ...]
    train_count: int
    test_count: int
    class_counts: dict[str, int]
    evaluations: list[ModelEvaluation]
    best_evaluation: ModelEvaluation


# Sắp xếp danh sách nhãn xuất hiện theo thứ tự chuẩn của GESTURE_LABELS
def _ordered_labels(raw_labels: Sequence[str]) -> tuple[str, ...]:
    present = set(raw_labels)
    ordered = [label for label in GESTURE_LABELS if label in present]
    extras = sorted(present.difference(GESTURE_LABELS))
    return tuple([*ordered, *extras])


# Kiểm tra tính hợp lệ của tập dữ liệu trước khi chia train/test phân tầng
def validate_dataset_for_training(
    dataset: GestureDataset,
    test_size: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size phải nằm trong khoảng (0, 1).")

    sample_count = len(dataset.labels)
    if sample_count == 0:
        raise ValueError("Tập dữ liệu rỗng, không thể huấn luyện mô hình.")

    features = np.asarray(dataset.features, dtype=np.float32)
    if features.ndim != 2 or features.shape != (sample_count, FEATURE_VECTOR_SIZE):
        raise ValueError(
            f"Ma trận đặc trưng phải có kích thước ({sample_count}, {FEATURE_VECTOR_SIZE})."
        )

    if not bool(np.all(np.isfinite(features))):
        raise ValueError("Ma trận đặc trưng chứa giá trị NaN hoặc Inf.")

    # Kiểm tra mỗi nhãn có ít nhất 2 mẫu và đủ số lượng cho cả tập train và test
    label_counts = Counter(dataset.labels)
    if len(label_counts) < 2:
        raise ValueError("Cần ít nhất 2 lớp cử chỉ khác nhau để huấn luyện mô hình.")

    insufficient = [label for label, count in label_counts.items() if count < 2]
    if insufficient:
        raise ValueError(
            f"Mỗi lớp cần tối thiểu 2 mẫu để chia train/test, lớp thiếu: {', '.join(insufficient)}."
        )

    labels_ordered = _ordered_labels(dataset.labels)
    num_classes = len(labels_ordered)
    expected_test = int(round(sample_count * test_size))
    expected_train = sample_count - expected_test
    if expected_test < num_classes or expected_train < num_classes:
        raise ValueError(
            f"Số mẫu ({sample_count}) quá ít để chia {num_classes} lớp vào cả train và test."
        )

    labels_array = np.asarray(dataset.labels, dtype=object)
    return features, labels_array, labels_ordered


# Tạo bộ 3 pipeline mô hình MLP, SVM (RBF) và KNN với chuẩn hóa đặc trưng đồng nhất
def build_candidate_models(
    random_state: int = 42,
    n_train_samples: int = 100,
    min_train_class_count: int = 5,
) -> dict[str, Pipeline]:
    knn_neighbors = min(5, max(1, n_train_samples))
    base_svm = SVC(
        kernel="rbf",
        C=10.0,
        gamma="scale",
        random_state=random_state,
    )
    # Dùng CalibratedClassifierCV thay cho SVC(probability=True) để có predict_proba không cảnh báo
    if min_train_class_count >= 2:
        svm_classifier: Any = CalibratedClassifierCV(
            estimator=base_svm,
            cv=min(5, min_train_class_count),
            ensemble=False,
        )
    else:
        svm_classifier = SVC(
            kernel="rbf",
            C=10.0,
            gamma="scale",
            probability=True,
            random_state=random_state,
        )

    return {
        "MLP": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    MLPClassifier(
                        hidden_layer_sizes=(128, 64),
                        max_iter=500,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "SVM": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", svm_classifier),
            ]
        ),
        "KNN": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    KNeighborsClassifier(
                        n_neighbors=knn_neighbors,
                        weights="distance",
                    ),
                ),
            ]
        ),
    }


# Huấn luyện và đánh giá một mô hình ứng viên trên tập train/test đã chia
def _evaluate_single_model(
    model_name: str,
    estimator: Pipeline,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    labels_list: list[str],
) -> ModelEvaluation:
    estimator.fit(x_train, y_train)
    y_pred = estimator.predict(x_test)

    accuracy = float(accuracy_score(y_test, y_pred))
    precision_macro = float(
        precision_score(y_test, y_pred, labels=labels_list, average="macro", zero_division=0)
    )
    recall_macro = float(
        recall_score(y_test, y_pred, labels=labels_list, average="macro", zero_division=0)
    )
    f1_macro = float(
        f1_score(y_test, y_pred, labels=labels_list, average="macro", zero_division=0)
    )
    cm = confusion_matrix(y_test, y_pred, labels=labels_list)
    report_text = str(
        classification_report(y_test, y_pred, labels=labels_list, digits=4, zero_division=0)
    )

    return ModelEvaluation(
        model_name=model_name,
        estimator=estimator,
        accuracy=accuracy,
        precision_macro=precision_macro,
        recall_macro=recall_macro,
        f1_macro=f1_macro,
        confusion_matrix=cm,
        classification_report_text=report_text,
    )


# Chia dữ liệu phân tầng, huấn luyện cả 3 mô hình và chọn mô hình tốt nhất
def train_and_evaluate_models(
    dataset: GestureDataset,
    test_size: float = 0.2,
    random_state: int = 42,
) -> TrainingSummary:
    features, labels_array, labels_ordered = validate_dataset_for_training(
        dataset, test_size=test_size
    )
    labels_list = list(labels_ordered)

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels_array,
        test_size=test_size,
        random_state=random_state,
        stratify=labels_array,
    )

    # Huấn luyện lần lượt từng mô hình trong bảng ứng viên và thu thập kết quả
    train_class_counts = Counter(y_train.tolist())
    min_train_class_count = min(train_class_counts.values())
    candidates = build_candidate_models(
        random_state=random_state,
        n_train_samples=len(x_train),
        min_train_class_count=min_train_class_count,
    )
    evaluations: list[ModelEvaluation] = []
    for model_name, estimator in candidates.items():
        evaluation = _evaluate_single_model(
            model_name=model_name,
            estimator=estimator,
            x_train=x_train,
            y_train=y_train,
            x_test=x_test,
            y_test=y_test,
            labels_list=labels_list,
        )
        evaluations.append(evaluation)

    # Chọn mô hình tốt nhất theo macro F1 rồi đến accuracy
    best_evaluation = max(
        evaluations,
        key=lambda item: (round(item.f1_macro, 8), round(item.accuracy, 8)),
    )

    raw_counts = Counter(dataset.labels)
    class_counts = {label: raw_counts.get(label, 0) for label in labels_ordered}

    return TrainingSummary(
        labels=labels_ordered,
        train_count=len(x_train),
        test_count=len(x_test),
        class_counts=class_counts,
        evaluations=evaluations,
        best_evaluation=best_evaluation,
    )


# Tạo bảng văn bản so sánh chỉ số Accuracy, Precision, Recall và Macro F1 giữa các mô hình
def format_comparison_table(evaluations: Sequence[ModelEvaluation]) -> str:
    header = (
        f"{'Model':<10} | {'Accuracy':>10} | {'Precision':>10} | {'Recall':>10} | {'F1-Macro':>10}"
    )
    separator = "-" * len(header)
    lines = [header, separator]
    for ev in evaluations:
        lines.append(
            f"{ev.model_name:<10} | "
            f"{ev.accuracy:>10.4f} | "
            f"{ev.precision_macro:>10.4f} | "
            f"{ev.recall_macro:>10.4f} | "
            f"{ev.f1_macro:>10.4f}"
        )
    return "\n".join(lines)


# Lưu mô hình tốt nhất (.joblib) và file metadata danh sách nhãn/chỉ số (.json)
def save_trained_model(
    evaluation: ModelEvaluation,
    labels: Sequence[str],
    model_path: str | Path,
    metadata_path: str | Path,
    summary: TrainingSummary | None = None,
) -> tuple[Path, Path]:
    target_model = Path(model_path)
    target_metadata = Path(metadata_path)
    target_model.parent.mkdir(parents=True, exist_ok=True)
    target_metadata.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(evaluation.estimator, target_model, compress=3)

    metadata: dict[str, Any] = {
        "model_name": evaluation.model_name,
        "labels": list(labels),
        "feature_size": FEATURE_VECTOR_SIZE,
        "metrics": {
            "accuracy": round(evaluation.accuracy, 6),
            "precision_macro": round(evaluation.precision_macro, 6),
            "recall_macro": round(evaluation.recall_macro, 6),
            "f1_macro": round(evaluation.f1_macro, 6),
        },
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    if summary is not None:
        metadata["train_count"] = summary.train_count
        metadata["test_count"] = summary.test_count
        metadata["class_counts"] = summary.class_counts

    target_metadata.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return target_model, target_metadata


# Nạp lại mô hình đã huấn luyện và metadata từ đĩa
def load_trained_model(
    model_path: str | Path,
    metadata_path: str | Path,
) -> tuple[Any, dict[str, Any]]:
    source_model = Path(model_path)
    source_metadata = Path(metadata_path)

    if not source_model.exists():
        raise FileNotFoundError(f"Không tìm thấy file mô hình: '{source_model}'.")
    if not source_metadata.exists():
        raise FileNotFoundError(f"Không tìm thấy file metadata nhãn: '{source_metadata}'.")

    estimator = joblib.load(source_model)
    metadata = json.loads(source_metadata.read_text(encoding="utf-8"))
    return estimator, metadata


# Vẽ và lưu ảnh confusion matrix bằng Matplotlib không phụ thuộc cửa sổ GUI
def save_confusion_matrix_image(
    confusion_mat: np.ndarray,
    labels: Sequence[str],
    output_path: str | Path,
    model_name: str,
) -> Path:
    target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    label_list = list(labels)
    figure = Figure(figsize=(8, 6.5), dpi=150)
    axes = figure.add_subplot(111)

    image = axes.imshow(confusion_mat, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axes)

    tick_positions = np.arange(len(label_list))
    axes.set_xticks(tick_positions)
    axes.set_yticks(tick_positions)
    axes.set_xticklabels(label_list, rotation=35, ha="right")
    axes.set_yticklabels(label_list)
    axes.set_xlabel("Nhãn dự đoán")
    axes.set_ylabel("Nhãn thực tế")
    axes.set_title(f"Confusion Matrix - {model_name}")

    # Hiển thị số lượng mẫu trong từng ô với màu chữ tương phản theo nền
    max_value = int(np.max(confusion_mat)) if confusion_mat.size > 0 else 0
    threshold = max_value / 2.0
    for row_idx in range(confusion_mat.shape[0]):
        for col_idx in range(confusion_mat.shape[1]):
            cell_value = int(confusion_mat[row_idx, col_idx])
            text_color = "white" if cell_value > threshold else "black"
            axes.text(
                col_idx,
                row_idx,
                str(cell_value),
                ha="center",
                va="center",
                color=text_color,
            )

    figure.tight_layout()
    figure.savefig(target_path, dpi=150)
    figure.clear()
    return target_path


# Lưu báo cáo đánh giá tổng hợp gồm bảng so sánh 3 mô hình và báo cáo chi tiết mô hình tốt nhất
def save_evaluation_report(summary: TrainingSummary, output_path: str | Path) -> Path:
    target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "=== BÁO CÁO HUẤN LUYỆN VÀ ĐÁNH GIÁ MÔ HÌNH CỬ CHỈ ===",
        f"Tổng mẫu train: {summary.train_count} | Tổng mẫu test: {summary.test_count}",
        f"Phân bố lớp: {json.dumps(summary.class_counts, ensure_ascii=False)}",
        "",
        "--- Bảng so sánh các mô hình ---",
        format_comparison_table(summary.evaluations),
        "",
        f"Mô hình tốt nhất: {summary.best_evaluation.model_name} "
        f"(F1-Macro={summary.best_evaluation.f1_macro:.4f}, "
        f"Accuracy={summary.best_evaluation.accuracy:.4f})",
        "",
        f"--- Classification Report ({summary.best_evaluation.model_name}) ---",
        summary.best_evaluation.classification_report_text,
    ]
    target_path.write_text("\n".join(lines), encoding="utf-8")
    return target_path
