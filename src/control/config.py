# Nạp và kiểm tra tính hợp lệ cấu hình ánh xạ cử chỉ sang hành động điều khiển

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.ml.features import GESTURE_LABELS

# Danh sách 8 hành động điều khiển máy tính được hỗ trợ kèm tên hiển thị tiếng Việt
SUPPORTED_ACTIONS: dict[str, str] = {
    "volume_up": "Tăng âm lượng",
    "volume_down": "Giảm âm lượng",
    "volume_mute": "Tắt/Bật tiếng",
    "media_play_pause": "Phát/Tạm dừng",
    "media_next": "Bài tiếp theo",
    "media_prev": "Bài trước đó",
    "next_slide": "Slide tiếp theo",
    "prev_slide": "Slide trước đó",
}

# Tập hợp nhãn cử chỉ hợp lệ dùng để kiểm tra khóa trong file JSON
_VALID_GESTURE_LABELS = frozenset(GESTURE_LABELS)


# Cấu hình thời gian giữ, thời gian hồi chiêu và bảng ánh xạ cử chỉ -> hành động
@dataclass(frozen=True)
class ControlConfig:
    hold_seconds: float
    cooldown_seconds: float
    actions: dict[str, str | None]


# Kiểm tra và chuyển đổi một tham số thời gian không âm từ dữ liệu JSON
def _parse_non_negative_float(raw_value: Any, field_name: str) -> float:
    if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
        raise ValueError(f"Trường '{field_name}' phải là số thực không âm.")

    numeric_value = float(raw_value)
    if not math.isfinite(numeric_value) or numeric_value < 0.0:
        raise ValueError(f"Trường '{field_name}' phải là số hữu hạn lớn hơn hoặc bằng 0.")

    return numeric_value


# Đọc và kiểm tra tính hợp lệ file JSON cấu hình điều khiển máy tính bằng cử chỉ
def load_control_config(path: str | Path) -> ControlConfig:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as config_file:
        raw_data = json.load(config_file)

    if not isinstance(raw_data, dict):
        raise ValueError("File cấu hình điều khiển phải có đối tượng JSON gốc (object).")

    if "hold_seconds" not in raw_data:
        raise ValueError("Thiếu trường bắt buộc 'hold_seconds' trong cấu hình điều khiển.")
    if "cooldown_seconds" not in raw_data:
        raise ValueError("Thiếu trường bắt buộc 'cooldown_seconds' trong cấu hình điều khiển.")
    if "actions" not in raw_data:
        raise ValueError("Thiếu trường bắt buộc 'actions' trong cấu hình điều khiển.")

    hold_seconds = _parse_non_negative_float(raw_data["hold_seconds"], "hold_seconds")
    cooldown_seconds = _parse_non_negative_float(
        raw_data["cooldown_seconds"],
        "cooldown_seconds",
    )

    raw_actions = raw_data["actions"]
    if not isinstance(raw_actions, dict):
        raise ValueError("Trường 'actions' phải là một đối tượng ánh xạ cử chỉ -> hành động.")

    # Kiểm tra từng cặp cử chỉ và hành động (cho phép subset của GESTURE_LABELS)
    parsed_actions: dict[str, str | None] = {}
    for gesture_label, raw_action in raw_actions.items():
        if not isinstance(gesture_label, str) or gesture_label not in _VALID_GESTURE_LABELS:
            raise ValueError(
                f"Cử chỉ '{gesture_label}' không hợp lệ. "
                f"Chỉ chấp nhận: {', '.join(GESTURE_LABELS)}."
            )

        if raw_action is None:
            parsed_actions[gesture_label] = None
            continue

        if not isinstance(raw_action, str):
            raise ValueError(
                f"Hành động cho cử chỉ '{gesture_label}' phải là chuỗi tên hành động hoặc null."
            )

        normalized_action = raw_action.strip().lower()
        if normalized_action == "none":
            parsed_actions[gesture_label] = None
            continue

        if normalized_action not in SUPPORTED_ACTIONS:
            raise ValueError(
                f"Hành động '{raw_action}' của cử chỉ '{gesture_label}' không được hỗ trợ."
            )

        parsed_actions[gesture_label] = normalized_action

    return ControlConfig(
        hold_seconds=hold_seconds,
        cooldown_seconds=cooldown_seconds,
        actions=parsed_actions,
    )


# Chuyển mã hành động sang tên tiếng Việt dễ đọc để hiển thị trên giao diện
def format_action_name(action: str | None) -> str:
    if action is None:
        return "Không gán"
    return SUPPORTED_ACTIONS.get(action, action)
