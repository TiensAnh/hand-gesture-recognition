# Điểm khởi chạy chính của ứng dụng Desktop nhận diện cử chỉ bàn tay

import json

import customtkinter as ctk

from src.capture.camera import CameraManager
from src.config.settings import AppConfig
from src.control.config import load_control_config
from src.control.controller import GestureControlController
from src.control.executor import WindowsActionExecutor
from src.gui.app import HandGestureApp
from src.ml.predictor import GestureClassifier
from src.vision.hand_tracker import HandTracker


# Khởi tạo bộ nhận diện bàn tay an toàn, trả về thông báo lỗi nếu thiếu file model
def _create_hand_tracker(config: AppConfig) -> tuple[HandTracker | None, str | None]:
    try:
        tracker = HandTracker(
            model_path=config.hand_model_path,
            max_num_hands=config.max_num_hands,
            min_hand_detection_confidence=config.min_hand_detection_confidence,
            min_hand_presence_confidence=config.min_hand_presence_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
        )
        return tracker, None
    except FileNotFoundError as exc:
        return None, str(exc)
    except Exception as exc:
        return None, f"Không khởi tạo được MediaPipe HandLandmarker: {exc}"


# Nạp mô hình phân loại 7 cử chỉ an toàn, không làm dừng app nếu chưa có file model
def _create_gesture_classifier(
    config: AppConfig,
) -> tuple[GestureClassifier | None, str | None]:
    try:
        classifier = GestureClassifier.from_files(
            model_path=config.gesture_model_path,
            metadata_path=config.gesture_labels_path,
            confidence_threshold=config.gesture_confidence_threshold,
        )
        return classifier, None
    except FileNotFoundError:
        return (
            None,
            "Chưa có mô hình cử chỉ. Chạy scripts\\train_model.py để huấn luyện.",
        )
    except Exception as exc:
        return None, f"Không nạp được mô hình cử chỉ: {exc}"


# Khởi tạo bộ điều khiển máy tính bằng cử chỉ an toàn từ file cấu hình JSON
def _create_control_controller(
    config: AppConfig,
) -> tuple[GestureControlController | None, str | None]:
    try:
        control_config = load_control_config(config.control_config_path)
        executor = WindowsActionExecutor()
        controller = GestureControlController(
            config=control_config,
            executor=executor,
            enabled=False,
        )
        return controller, None
    except FileNotFoundError:
        return None, "Thiếu file cấu hình config\\gesture_actions.json."
    except json.JSONDecodeError:
        return None, "File cấu hình điều khiển sai định dạng JSON."
    except ValueError as exc:
        return None, f"Cấu hình điều khiển lỗi: {exc}"
    except OSError as exc:
        return None, f"Không đọc được cấu hình điều khiển: {exc}"


# Khởi tạo cấu hình, camera, bộ nhận diện bàn tay, mô hình cử chỉ và chạy giao diện
def main() -> None:
    ctk.set_appearance_mode("System")
    ctk.set_default_color_theme("blue")

    config = AppConfig()
    camera_manager = CameraManager(
        frame_width=config.frame_width,
        frame_height=config.frame_height,
    )
    hand_tracker, tracker_error = _create_hand_tracker(config)
    gesture_classifier, classifier_error = _create_gesture_classifier(config)
    control_controller, control_error = _create_control_controller(config)
    app = HandGestureApp(
        config=config,
        camera_manager=camera_manager,
        hand_tracker=hand_tracker,
        tracker_error=tracker_error,
        gesture_classifier=gesture_classifier,
        classifier_error=classifier_error,
        control_controller=control_controller,
        control_error=control_error,
    )
    app.mainloop()


if __name__ == "__main__":
    main()
