# Script tải annotation 21 landmark từ HaGRID v2 và chuyển sang data/gestures.csv

import argparse
import csv
import json
import random
import struct
import sys
import urllib.request
import zlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np

# Thêm thư mục gốc dự án vào sys.path khi chạy trực tiếp dưới dạng script
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.settings import DEFAULT_DATASET_PATH  # noqa: E402
from src.ml.dataset import CSV_HEADER  # noqa: E402
from src.ml.features import extract_landmark_features  # noqa: E402

HAGRID_ANNOTATIONS_URL = (
    "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/"
    "datasets/hagrid_v2/annotations_with_landmarks/annotations.zip"
)

# Ánh xạ tên lớp trong HaGRID v2 sang 7 nhãn cử chỉ chuẩn của dự án
HAGRID_TO_PROJECT_LABELS: dict[str, str] = {
    "fist": "fist",
    "palm": "open_palm",
    "one": "point",
    "peace": "peace",
    "ok": "ok",
    "like": "thumbs_up",
    "rock": "rock",
}


# Đọc một dải byte từ URL hỗ trợ HTTP Range
def fetch_byte_range(url: str, start: int, end: int, timeout: float = 60.0) -> bytes:
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


# Lấy bảng mục lục (Central Directory) của file ZIP từ xa để tránh tải toàn bộ 685 MB
def read_remote_zip_index(url: str, timeout: float = 30.0) -> dict[str, tuple[int, int, int]]:
    head_request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(head_request, timeout=timeout) as response:
        total_size = int(response.headers["Content-Length"])

    # Đọc 64 KB cuối file ZIP để tìm bản ghi End of Central Directory (EOCD)
    tail_start = max(0, total_size - 65536)
    tail_bytes = fetch_byte_range(url, tail_start, total_size - 1, timeout=timeout)
    eocd_offset = tail_bytes.rfind(b"PK\x05\x06")
    if eocd_offset < 0:
        raise ValueError("Không tìm thấy cấu trúc mục lục ZIP hợp lệ từ nguồn HaGRID.")

    cd_size, cd_offset = struct.unpack("<II", tail_bytes[eocd_offset + 12 : eocd_offset + 20])
    cd_bytes = fetch_byte_range(url, cd_offset, cd_offset + cd_size - 1, timeout=timeout)

    # Phân tích từng mục Central Directory: (compression, compressed_size, local_offset)
    entries: dict[str, tuple[int, int, int]] = {}
    position = 0
    while position < len(cd_bytes):
        fields = struct.unpack("<IHHHHHHIIIHHHHHII", cd_bytes[position : position + 46])
        compression = fields[4]
        compressed_size = fields[8]
        name_len = fields[10]
        extra_len = fields[11]
        comment_len = fields[12]
        local_header_offset = fields[16]

        entry_name = cd_bytes[position + 46 : position + 46 + name_len].decode("utf-8")
        entries[entry_name] = (compression, compressed_size, local_header_offset)
        position += 46 + name_len + extra_len + comment_len

    return entries


# Tải và giải nén đúng một file JSON từ kho ZIP HaGRID qua HTTP Range
def download_zip_entry_json(
    url: str,
    entry_meta: tuple[int, int, int],
    timeout: float = 60.0,
) -> dict:
    compression, compressed_size, local_offset = entry_meta
    local_header = fetch_byte_range(url, local_offset, local_offset + 29, timeout=timeout)
    _, _, _, _, _, _, _, _, _, name_len, extra_len = struct.unpack("<IHHHHHIIIHH", local_header)

    data_start = local_offset + 30 + name_len + extra_len
    compressed_bytes = fetch_byte_range(
        url,
        data_start,
        data_start + compressed_size - 1,
        timeout=timeout,
    )

    if compression == 0:
        raw_bytes = compressed_bytes
    elif compression == 8:
        raw_bytes = zlib.decompress(compressed_bytes, -zlib.MAX_WBITS)
    else:
        raise ValueError(f"Phương thức nén ZIP không được hỗ trợ: {compression}")

    return json.loads(raw_bytes.decode("utf-8"))


# Trích xuất tối đa samples_per_class vector 42 chiều hợp lệ từ một file JSON HaGRID
def extract_hagrid_class_samples(
    annotations: dict,
    hagrid_label: str,
    samples_per_class: int,
    seed: int,
) -> list[np.ndarray]:
    valid_vectors: list[np.ndarray] = []

    for record in annotations.values():
        labels = record.get("labels") or []
        hands = record.get("hand_landmarks") or []

        for raw_label, landmarks in zip(labels, hands, strict=False):
            if raw_label != hagrid_label or not isinstance(landmarks, list):
                continue

            try:
                features = extract_landmark_features(landmarks)
            except ValueError:
                continue

            # Bỏ qua bàn tay suy biến toàn 0.0
            if float(np.max(np.abs(features))) <= 1e-12:
                continue

            valid_vectors.append(features)

    # Xáo trộn cố định theo seed và lấy đúng số lượng cân bằng cho mỗi lớp
    rng = random.Random(seed)
    rng.shuffle(valid_vectors)
    return valid_vectors[:samples_per_class]


# Ghi toàn bộ mẫu đã trích xuất ra file CSV 43 cột theo cách an toàn (ghi tạm rồi thay thế)
def write_dataset_csv(output_path: Path, rows: list[tuple[str, np.ndarray]]) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(".csv.tmp")

    try:
        with temp_path.open("w", encoding="utf-8", newline="") as file_obj:
            writer = csv.writer(file_obj)
            writer.writerow(CSV_HEADER)
            for label, features in rows:
                writer.writerow([label, *(f"{float(value):.6f}" for value in features)])
        temp_path.replace(output_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()

    return output_path


# Tạo bộ phân tích tham số dòng lệnh cho script nhập HaGRID
def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Tải 7 lớp annotation 21 landmark từ HaGRID v2 và tạo file data/gestures.csv."
    )
    parser.add_argument(
        "--split",
        choices=("val", "test", "train"),
        default="val",
        help="Tập con HaGRID cần tải (mặc định: val, tổng ~12.3 MB).",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=1000,
        help="Số mẫu cân bằng tối đa cho mỗi cử chỉ (mặc định: 1000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Hạt giống ngẫu nhiên khi lấy mẫu (mặc định: 42).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Đường dẫn file CSV đầu ra (mặc định: data/gestures.csv).",
    )
    return parser


# Thực thi toàn bộ luồng tải HaGRID, trích xuất đặc trưng và xuất CSV
def run_import_cli(argv: Sequence[str] | None = None) -> int:
    parser = build_argument_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.samples_per_class <= 0:
        print("Lỗi: --samples-per-class phải lớn hơn 0.", file=sys.stderr)
        return 1

    print(f"Đang đọc mục lục HaGRID v2 (split={args.split})...")
    zip_index = read_remote_zip_index(HAGRID_ANNOTATIONS_URL)

    all_rows: list[tuple[str, np.ndarray]] = []
    counts: dict[str, int] = {}

    for offset, (hagrid_label, project_label) in enumerate(HAGRID_TO_PROJECT_LABELS.items()):
        entry_name = f"annotations/{args.split}/{hagrid_label}.json"
        if entry_name not in zip_index:
            print(f"Lỗi: Không tìm thấy '{entry_name}' trong kho HaGRID.", file=sys.stderr)
            return 1

        size_mb = zip_index[entry_name][1] / 1048576
        print(f"Đang tải {entry_name} ({size_mb:.2f} MB) -> nhãn '{project_label}'...")
        annotations = download_zip_entry_json(HAGRID_ANNOTATIONS_URL, zip_index[entry_name])
        vectors = extract_hagrid_class_samples(
            annotations=annotations,
            hagrid_label=hagrid_label,
            samples_per_class=args.samples_per_class,
            seed=args.seed + offset,
        )

        counts[project_label] = len(vectors)
        for vector in vectors:
            all_rows.append((project_label, vector))

    saved_path = write_dataset_csv(args.output, all_rows)
    size_mb = saved_path.stat().st_size / 1048576
    print(f"Hoàn tất! Đã lưu {len(all_rows)} mẫu ({size_mb:.2f} MB) vào: {saved_path}")
    print(f"Số mẫu từng lớp: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_import_cli())
