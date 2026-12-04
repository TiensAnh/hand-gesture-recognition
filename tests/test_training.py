# Kiểm thử quy trình huấn luyện, so sánh mô hình, lưu/nạp và xuất báo cáo đánh giá

from pathlib import Path

import numpy as np
import pytest

from scripts.train_model import run_training_cli
from src.ml.dataset import GestureDataset, append_sample
from src.ml.features import FEATURE_VECTOR_SIZE, GESTURE_LABELS
from src.ml.training import (
    MODEL_NAMES,
    format_comparison_table,
    load_trained_model,
    save_confusion_matrix_image,
    save_evaluation_report,
    save_trained_model,
    train_and_evaluate_models,
    validate_dataset_for_training,
)


# Tạo tập dữ liệu giả lập nhỏ tách biệt rõ 7 lớp để chạy test nhanh
def _make_synthetic_dataset(samples_per_class: int = 8) -> GestureDataset:
    rng = np.random.default_rng(123)
    feature_rows: list[np.ndarray] = []
    labels: list[str] = []

    for class_idx, label in enumerate(GESTURE_LABELS):
        center = np.zeros(FEATURE_VECTOR_SIZE, dtype=np.float32)
        center[class_idx * 2] = 1.0
        center[class_idx * 2 + 1] = -0.5

        for _ in range(samples_per_class):
            noise = rng.normal(0.0, 0.05, size=FEATURE_VECTOR_SIZE).astype(np.float32)
            sample = np.clip(center + noise, -1.0, 1.0).astype(np.float32)
            feature_rows.append(sample)
            labels.append(label)

    return GestureDataset(
        features=np.vstack(feature_rows),
        labels=labels,
    )


# Kiểm tra pipeline huấn luyện chạy đủ 3 mô hình MLP, SVM, KNN và chọn mô hình tốt nhất
def test_train_and_evaluate_models_compares_all_three_models() -> None:
    dataset = _make_synthetic_dataset(samples_per_class=8)
    summary = train_and_evaluate_models(dataset, test_size=0.25, random_state=42)

    assert summary.labels == GESTURE_LABELS
    assert summary.train_count + summary.test_count == len(dataset.labels)
    assert [ev.model_name for ev in summary.evaluations] == list(MODEL_NAMES)

    for ev in summary.evaluations:
        assert 0.0 <= ev.accuracy <= 1.0
        assert 0.0 <= ev.precision_macro <= 1.0
        assert 0.0 <= ev.recall_macro <= 1.0
        assert 0.0 <= ev.f1_macro <= 1.0
        assert ev.confusion_matrix.shape == (len(GESTURE_LABELS), len(GESTURE_LABELS))
        assert int(ev.confusion_matrix.sum()) == summary.test_count
        assert hasattr(ev.estimator, "predict_proba")

    best = summary.best_evaluation
    assert best in summary.evaluations
    assert best.f1_macro >= 0.85

    table_text = format_comparison_table(summary.evaluations)
    for model_name in MODEL_NAMES:
        assert model_name in table_text


# Kiểm tra lưu và nạp lại mô hình .joblib cùng metadata .json giữ nguyên dự đoán
def test_save_and_load_trained_model_preserves_predictions(tmp_path: Path) -> None:
    dataset = _make_synthetic_dataset(samples_per_class=8)
    summary = train_and_evaluate_models(dataset, test_size=0.25, random_state=42)

    model_path = tmp_path / "models" / "gesture_classifier.joblib"
    metadata_path = tmp_path / "models" / "gesture_labels.json"
    save_trained_model(
        evaluation=summary.best_evaluation,
        labels=summary.labels,
        model_path=model_path,
        metadata_path=metadata_path,
        summary=summary,
    )

    loaded_estimator, metadata = load_trained_model(model_path, metadata_path)
    assert metadata["model_name"] == summary.best_evaluation.model_name
    assert metadata["labels"] == list(GESTURE_LABELS)
    assert metadata["feature_size"] == FEATURE_VECTOR_SIZE
    assert metadata["train_count"] == summary.train_count
    assert metadata["test_count"] == summary.test_count

    expected_preds = summary.best_evaluation.estimator.predict(dataset.features[:5])
    actual_preds = loaded_estimator.predict(dataset.features[:5])
    assert np.array_equal(expected_preds, actual_preds)


# Kiểm tra xuất ảnh confusion matrix PNG hợp lệ và file báo cáo văn bản
def test_save_confusion_matrix_and_report_creates_valid_files(tmp_path: Path) -> None:
    dataset = _make_synthetic_dataset(samples_per_class=8)
    summary = train_and_evaluate_models(dataset, test_size=0.25, random_state=42)

    cm_path = tmp_path / "confusion_matrix.png"
    report_path = tmp_path / "evaluation_report.txt"

    save_confusion_matrix_image(
        confusion_mat=summary.best_evaluation.confusion_matrix,
        labels=summary.labels,
        output_path=cm_path,
        model_name=summary.best_evaluation.model_name,
    )
    save_evaluation_report(summary=summary, output_path=report_path)

    assert cm_path.exists()
    assert cm_path.read_bytes().startswith(b"\x89PNG")
    report_content = report_path.read_text(encoding="utf-8")
    assert summary.best_evaluation.model_name in report_content
    assert "MLP" in report_content
    assert "SVM" in report_content
    assert "KNN" in report_content


# Kiểm tra các trường hợp dữ liệu không hợp lệ bị từ chối rõ ràng
def test_validate_dataset_rejects_invalid_inputs() -> None:
    empty_dataset = GestureDataset(
        features=np.empty((0, FEATURE_VECTOR_SIZE), dtype=np.float32),
        labels=[],
    )
    with pytest.raises(ValueError, match="rỗng"):
        validate_dataset_for_training(empty_dataset)

    single_class = GestureDataset(
        features=np.zeros((4, FEATURE_VECTOR_SIZE), dtype=np.float32),
        labels=["fist", "fist", "fist", "fist"],
    )
    with pytest.raises(ValueError, match="ít nhất 2 lớp"):
        validate_dataset_for_training(single_class)

    too_few_samples = GestureDataset(
        features=np.zeros((3, FEATURE_VECTOR_SIZE), dtype=np.float32),
        labels=["fist", "fist", "open_palm"],
    )
    with pytest.raises(ValueError, match="tối thiểu 2 mẫu"):
        validate_dataset_for_training(too_few_samples)

    bad_shape = GestureDataset(
        features=np.zeros((4, 10), dtype=np.float32),
        labels=["fist", "fist", "open_palm", "open_palm"],
    )
    with pytest.raises(ValueError, match="kích thước"):
        validate_dataset_for_training(bad_shape)

    with pytest.raises(ValueError, match="test_size"):
        validate_dataset_for_training(_make_synthetic_dataset(4), test_size=1.2)


# Kiểm tra chạy script CLI huấn luyện đầu-cuối trên file CSV giả lập trong tmp_path
def test_train_model_cli_end_to_end(tmp_path: Path) -> None:
    dataset = _make_synthetic_dataset(samples_per_class=6)
    csv_path = tmp_path / "gestures.csv"
    for row_idx, label in enumerate(dataset.labels):
        append_sample(csv_path, label, dataset.features[row_idx])

    model_out = tmp_path / "out" / "model.joblib"
    labels_out = tmp_path / "out" / "labels.json"
    cm_out = tmp_path / "out" / "cm.png"
    report_out = tmp_path / "out" / "report.txt"

    exit_code = run_training_cli(
        [
            "--dataset",
            str(csv_path),
            "--model-out",
            str(model_out),
            "--labels-out",
            str(labels_out),
            "--cm-out",
            str(cm_out),
            "--report-out",
            str(report_out),
            "--test-size",
            "0.25",
        ]
    )

    assert exit_code == 0
    assert model_out.exists()
    assert labels_out.exists()
    assert cm_out.exists()
    assert report_out.exists()
