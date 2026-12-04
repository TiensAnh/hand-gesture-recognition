# Script huấn luyện, so sánh MLP/SVM/KNN và xuất báo cáo đánh giá mô hình cử chỉ

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

# Thêm thư mục gốc dự án vào sys.path khi chạy trực tiếp dưới dạng script
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.settings import (  # noqa: E402
    DEFAULT_CONFUSION_MATRIX_PATH,
    DEFAULT_DATASET_PATH,
    DEFAULT_EVALUATION_REPORT_PATH,
    DEFAULT_GESTURE_LABELS_PATH,
    DEFAULT_GESTURE_MODEL_PATH,
)
from src.ml import (  # noqa: E402
    format_comparison_table,
    load_dataset,
    save_confusion_matrix_image,
    save_evaluation_report,
    save_trained_model,
    train_and_evaluate_models,
)


# Khởi tạo trình phân tích tham số dòng lệnh cho script huấn luyện mô hình
def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Huấn luyện và đánh giá các mô hình MLP, SVM, KNN phân loại 7 cử chỉ tay."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Đường dẫn file CSV tập dữ liệu đặc trưng landmark.",
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=DEFAULT_GESTURE_MODEL_PATH,
        help="Đường dẫn lưu file mô hình tốt nhất (.joblib).",
    )
    parser.add_argument(
        "--labels-out",
        type=Path,
        default=DEFAULT_GESTURE_LABELS_PATH,
        help="Đường dẫn lưu file metadata danh sách nhãn và chỉ số (.json).",
    )
    parser.add_argument(
        "--cm-out",
        type=Path,
        default=DEFAULT_CONFUSION_MATRIX_PATH,
        help="Đường dẫn lưu ảnh confusion matrix của mô hình tốt nhất (.png).",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=DEFAULT_EVALUATION_REPORT_PATH,
        help="Đường dẫn lưu file báo cáo đánh giá tổng hợp (.txt).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Tỉ lệ tập kiểm thử trên toàn bộ dữ liệu (mặc định: 0.2).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Hạt giống ngẫu nhiên để tái lập kết quả chia dữ liệu và huấn luyện.",
    )
    return parser


# Thực thi toàn bộ quy trình nạp CSV, huấn luyện, so sánh và lưu kết quả đánh giá
def run_training_cli(argv: Sequence[str] | None = None) -> int:
    parser = build_argument_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if not args.dataset.exists():
        print(f"Lỗi: Không tìm thấy file dữ liệu '{args.dataset}'.", file=sys.stderr)
        return 1

    try:
        dataset = load_dataset(args.dataset)
        summary = train_and_evaluate_models(
            dataset=dataset,
            test_size=args.test_size,
            random_state=args.random_state,
        )
    except ValueError as exc:
        print(f"Lỗi dữ liệu huấn luyện: {exc}", file=sys.stderr)
        return 1

    # Lưu mô hình tốt nhất, metadata, ảnh confusion matrix và báo cáo văn bản
    saved_model, saved_labels = save_trained_model(
        evaluation=summary.best_evaluation,
        labels=summary.labels,
        model_path=args.model_out,
        metadata_path=args.labels_out,
        summary=summary,
    )
    saved_cm = save_confusion_matrix_image(
        confusion_mat=summary.best_evaluation.confusion_matrix,
        labels=summary.labels,
        output_path=args.cm_out,
        model_name=summary.best_evaluation.model_name,
    )
    saved_report = save_evaluation_report(summary=summary, output_path=args.report_out)

    # In tóm tắt kết quả so sánh và đường dẫn các file đã xuất ra màn hình
    print(f"Tập dữ liệu: {args.dataset} (train={summary.train_count}, test={summary.test_count})")
    print(f"Số mẫu từng lớp: {summary.class_counts}")
    print()
    print(format_comparison_table(summary.evaluations))
    print()
    print(
        f"Mô hình được chọn: {summary.best_evaluation.model_name} "
        f"(F1-Macro={summary.best_evaluation.f1_macro:.4f}, "
        f"Accuracy={summary.best_evaluation.accuracy:.4f})"
    )
    print()
    print(summary.best_evaluation.classification_report_text)
    print(f"Đã lưu model: {saved_model}")
    print(f"Đã lưu metadata nhãn: {saved_labels}")
    print(f"Đã lưu confusion matrix: {saved_cm}")
    print(f"Đã lưu báo cáo đánh giá: {saved_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_training_cli())
