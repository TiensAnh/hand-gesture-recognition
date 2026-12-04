# T005 - Huấn luyện và đánh giá mô hình phân loại cử chỉ

Cập nhật: 2026-12-04
Epic: E02
Spec: không có
Nhánh: `feature/huan-luyen-mo-hinh`
Phụ thuộc: T004

## Mục tiêu
- Viết script huấn luyện và so sánh các mô hình `scikit-learn` (MLP, SVM, KNN) trên tập đặc trưng landmark, lưu mô hình tốt nhất và xuất báo cáo đánh giá phục vụ báo cáo môn học.

## Phạm vi (lát cắt dọc)
- Huấn luyện: chia tập train/test (stratified), huấn luyện MLP, SVM (RBF) và KNN, chọn mô hình có F1/Accuracy tốt nhất.
- Lưu trữ & Đánh giá: lưu mô hình + danh sách nhãn vào `models/` (`.joblib` + `.json`), xuất bảng chỉ số (accuracy, precision, recall, F1) và ảnh confusion matrix (`matplotlib`).
- Kiểm thử: unit test chạy pipeline huấn luyện/dự đoán trên dữ liệu giả lập nhỏ để đảm bảo kiểm thử tự động luôn chạy nhanh.

## Xong khi (kiểm tra được bằng chạy hoặc test)
- [x] Chạy script huấn luyện tạo ra file model trong `models/` và ảnh confusion matrix không lỗi.
- [x] Có bảng so sánh kết quả giữa MLP, SVM và KNN trên tập kiểm thử.
- [x] `ruff check .` và `pytest` đều đạt.

## Ghi chú
- Không commit file model dung lượng quá lớn nếu vượt nhu cầu; giữ kích thước nhẹ (mô hình scikit-learn trên 42 đặc trưng rất nhỏ, vài trăm KB).

## Kết quả (điền ở commit cuối nhánh task trước khi push/merge)
- Ngày xong: 2026-12-04
- Nhánh / PR chính: `feature/huan-luyen-mo-hinh`
- Việc phát sinh hoặc còn tồn: Đã huấn luyện trên 1.467 mẫu (`train=1173`, `test=294`); MLP đạt cao nhất (Accuracy=0.9728, F1-Macro=0.9766) so với SVM (F1-Macro=0.9755) và KNN (F1-Macro=0.9603); đã xuất `models/gesture_classifier.joblib` (~214 KB), `models/gesture_labels.json`, `models/confusion_matrix.png` và `models/evaluation_report.txt`.
