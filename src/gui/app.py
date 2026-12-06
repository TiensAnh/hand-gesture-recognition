# Cửa sổ giao diện Desktop CustomTkinter hiển thị webcam/ảnh/video và nhận diện 7 cử chỉ

import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog
from typing import Any

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image

from src.capture.camera import CameraManager
from src.config.settings import AppConfig, parse_camera_source
from src.control.config import format_action_name
from src.control.controller import ControlDecision, GestureControlController
from src.ml.collector import select_primary_detection
from src.ml.predictor import (
    GestureClassifier,
    GesturePrediction,
    GestureSmoother,
    format_gesture_label,
)
from src.vision.hand_tracker import (
    FpsCounter,
    HandDetection,
    HandTracker,
    draw_gesture_label,
    draw_hand_landmarks,
)
from src.vision.preprocessing import PreprocessOptions, preprocess_frame

# Chuỗi hướng dẫn mặc định hiển thị trong khung video khi chưa có nguồn đầu vào
IDLE_PLACEHOLDER_TEXT = (
    "Chưa bật camera.\n"
    "Nhập 0 (cam laptop), 1/2 (DroidCam/Iriun) hoặc URL IP Webcam rồi bấm Bật camera,\n"
    "hoặc chọn Mở ảnh / Mở video để kiểm thử từ file có sẵn."
)


# Đọc file ảnh từ đường dẫn bất kỳ (hỗ trợ cả đường dẫn Unicode trên Windows)
def load_image_bgr(file_path: str | Path) -> np.ndarray | None:
    path = Path(file_path)
    if not path.is_file():
        return None
    raw_bytes = path.read_bytes()
    buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    return decoded


# Độ dài tối đa của chuỗi thông báo điều khiển để tránh kéo giãn cửa sổ vượt 760px
MAX_CONTROL_MESSAGE_LENGTH = 72


# Rút gọn thông báo dài để hiển thị gọn gàng trong thanh thông tin
def _truncate_control_message(message: str, max_length: int = MAX_CONTROL_MESSAGE_LENGTH) -> str:
    cleaned = " ".join(message.split())
    if len(cleaned) <= max_length:
        return cleaned
    return cleaned[: max_length - 3].rstrip() + "..."


# Tạo bản tóm tắt ngắn kèm mốc giờ HH:MM:SS cho hành động vừa kích hoạt hoặc vừa gặp lỗi
def build_control_event_summary(
    decision: ControlDecision,
    timestamp_text: str,
) -> str | None:
    if decision.status == "triggered":
        action_name = format_action_name(decision.action)
        return f"{action_name} ({timestamp_text})"
    if decision.status == "error":
        action_name = format_action_name(decision.action)
        return f"Lỗi {action_name} ({timestamp_text})"
    return None


# Định dạng dòng log điều khiển bền vững, giữ hành động/lỗi gần nhất qua cooldown và idle
def format_control_log_text(
    decision: ControlDecision,
    last_event: str | None = None,
) -> str:
    if decision.status == "triggered":
        if last_event:
            return _truncate_control_message(f"Điều khiển: Đã thực thi {last_event}")
        return _truncate_control_message(f"Điều khiển: {decision.message}")

    if decision.status == "error":
        if last_event:
            return _truncate_control_message(f"Điều khiển: {last_event}")
        return _truncate_control_message(f"Điều khiển: {decision.message}")

    if decision.status == "cooldown":
        if last_event:
            raw_text = (
                f"Điều khiển: Hồi chiêu {decision.remaining_cooldown:.1f}s "
                f"| Gần nhất: {last_event}"
            )
            return _truncate_control_message(raw_text)
        return _truncate_control_message(f"Điều khiển: {decision.message}")

    if decision.status == "idle":
        if last_event:
            return _truncate_control_message(f"Điều khiển: Sẵn sàng | Gần nhất: {last_event}")
        return _truncate_control_message(f"Điều khiển: {decision.message}")

    if decision.status == "unmapped":
        if last_event:
            raw_text = (
                f"Điều khiển: Chưa gán '{decision.gesture}' | Gần nhất: {last_event}"
            )
            return _truncate_control_message(raw_text)
        return _truncate_control_message(f"Điều khiển: {decision.message}")

    return _truncate_control_message(f"Điều khiển: {decision.message}")


# Ứng dụng Desktop hiển thị luồng video/ảnh, tiền xử lý, bàn tay và nhận diện 7 cử chỉ
class HandGestureApp(ctk.CTk):
    # Khởi tạo cửa sổ chính, camera, bộ nhận diện bàn tay, mô hình cử chỉ và điều khiển
    def __init__(
        self,
        config: AppConfig | None = None,
        camera_manager: CameraManager | None = None,
        hand_tracker: HandTracker | None = None,
        tracker_error: str | None = None,
        gesture_classifier: GestureClassifier | None = None,
        classifier_error: str | None = None,
        control_controller: GestureControlController | None = None,
        control_error: str | None = None,
    ) -> None:
        super().__init__()

        self._config = config if config is not None else AppConfig()
        self._camera = (
            camera_manager
            if camera_manager is not None
            else CameraManager(
                frame_width=self._config.frame_width,
                frame_height=self._config.frame_height,
            )
        )
        self._hand_tracker = hand_tracker
        self._tracker_error = tracker_error
        self._gesture_classifier = gesture_classifier
        self._classifier_error = classifier_error
        self._control_controller = control_controller
        self._control_error = control_error
        self._last_control_event: str | None = None
        self._gesture_smoother = GestureSmoother(
            window_size=self._config.gesture_smoothing_window
        )
        self._fps_counter = FpsCounter()

        self._after_job_id: str | None = None
        self._current_image: ctk.CTkImage | None = None
        self._current_image_bgr: np.ndarray | None = None
        self._video_capture: cv2.VideoCapture | None = None
        self._video_interval_ms: int = self._config.refresh_interval_ms
        self._active_mode: str = "idle"
        self._last_frame_id = 0
        self._is_connecting = False
        self._is_closing = False
        self._connect_request_id = 0

        # Các biến trạng thái điều khiển tùy chọn tiền xử lý và công tắc điều khiển máy tính
        self._flip_var = tk.BooleanVar(value=True)
        self._blur_var = tk.BooleanVar(value=False)
        self._clahe_var = tk.BooleanVar(value=False)
        self._control_enabled_var = tk.BooleanVar(value=False)

        self._configure_window()
        self._build_layout()

    # Thiết lập tiêu đề, kích thước và sự kiện đóng cửa sổ
    def _configure_window(self) -> None:
        self.title(self._config.window_title)
        self.geometry(f"{self._config.window_width}x{self._config.window_height}")
        self.minsize(760, 640)
        self.protocol("WM_DELETE_WINDOW", self._handle_close)

    # Dựng bố cục điều khiển nguồn, tiền xử lý, khung hiển thị, thông tin bàn tay và cử chỉ
    def _build_layout(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        # Thanh điều khiển nguồn đầu vào (Webcam / Ảnh / Video) phía trên
        control_frame = ctk.CTkFrame(self)
        control_frame.grid(row=0, column=0, padx=16, pady=(16, 6), sticky="ew")
        control_frame.grid_columnconfigure(1, weight=1)

        source_label = ctk.CTkLabel(control_frame, text="Nguồn camera:")
        source_label.grid(row=0, column=0, padx=(12, 8), pady=12)

        self._source_entry = ctk.CTkEntry(
            control_frame,
            placeholder_text="0 (cam laptop), 1/2 (cam ảo) hoặc http://...",
        )
        self._source_entry.insert(0, self._config.default_camera_source)
        self._source_entry.grid(row=0, column=1, padx=8, pady=12, sticky="ew")

        self._toggle_button = ctk.CTkButton(
            control_frame,
            text="Bật camera",
            width=130,
            command=self._handle_toggle_camera,
        )
        self._toggle_button.grid(row=0, column=2, padx=(6, 4), pady=12)

        self._open_image_button = ctk.CTkButton(
            control_frame,
            text="Mở ảnh",
            width=90,
            command=self._handle_open_image,
        )
        self._open_image_button.grid(row=0, column=3, padx=4, pady=12)

        self._open_video_button = ctk.CTkButton(
            control_frame,
            text="Mở video",
            width=96,
            command=self._handle_open_video,
        )
        self._open_video_button.grid(row=0, column=4, padx=(4, 12), pady=12)

        # Thanh bật/tắt tùy chọn tiền xử lý OpenCV realtime
        preprocess_frame_box = ctk.CTkFrame(self)
        preprocess_frame_box.grid(row=1, column=0, padx=16, pady=6, sticky="ew")

        preprocess_title = ctk.CTkLabel(preprocess_frame_box, text="Tiền xử lý OpenCV:")
        preprocess_title.grid(row=0, column=0, padx=(12, 12), pady=10)

        self._flip_checkbox = ctk.CTkCheckBox(
            preprocess_frame_box,
            text="Lật gương",
            variable=self._flip_var,
            command=self._handle_preprocess_change,
        )
        self._flip_checkbox.grid(row=0, column=1, padx=10, pady=10)

        self._blur_checkbox = ctk.CTkCheckBox(
            preprocess_frame_box,
            text="Lọc nhiễu Gaussian",
            variable=self._blur_var,
            command=self._handle_preprocess_change,
        )
        self._blur_checkbox.grid(row=0, column=2, padx=10, pady=10)

        self._clahe_checkbox = ctk.CTkCheckBox(
            preprocess_frame_box,
            text="Cân bằng sáng CLAHE",
            variable=self._clahe_var,
            command=self._handle_preprocess_change,
        )
        self._clahe_checkbox.grid(row=0, column=3, padx=10, pady=10)

        # Khung hiển thị video hoặc ảnh ở trung tâm
        video_frame = ctk.CTkFrame(self)
        video_frame.grid(row=2, column=0, padx=16, pady=6, sticky="nsew")
        video_frame.grid_columnconfigure(0, weight=1)
        video_frame.grid_rowconfigure(0, weight=1)

        self._video_label = ctk.CTkLabel(
            video_frame,
            text=IDLE_PLACEHOLDER_TEXT,
            justify="center",
        )
        self._video_label.grid(row=0, column=0, padx=12, pady=12, sticky="nsew")

        # Khung thông tin nhận diện bàn tay, cử chỉ, độ tin cậy và FPS cố định
        info_frame = ctk.CTkFrame(self)
        info_frame.grid(row=3, column=0, padx=16, pady=6, sticky="ew")
        info_frame.grid_columnconfigure(0, weight=1)

        self._hand_info_label = ctk.CTkLabel(
            info_frame,
            text=self._get_idle_hand_info_text(),
            anchor="w",
        )
        self._hand_info_label.grid(row=0, column=0, padx=(12, 8), pady=(8, 2), sticky="ew")

        self._fps_label = ctk.CTkLabel(
            info_frame,
            text="FPS: --",
            width=100,
            anchor="e",
        )
        self._fps_label.grid(row=0, column=1, columnspan=2, padx=(8, 12), pady=(8, 2), sticky="e")

        self._gesture_label = ctk.CTkLabel(
            info_frame,
            text=self._get_idle_gesture_text(),
            anchor="w",
        )
        self._gesture_label.grid(row=1, column=0, padx=(12, 8), pady=2, sticky="ew")

        self._confidence_bar = ctk.CTkProgressBar(info_frame, width=150)
        self._confidence_bar.set(0.0)
        self._confidence_bar.grid(row=1, column=1, padx=(8, 6), pady=2, sticky="e")

        self._confidence_value_label = ctk.CTkLabel(
            info_frame,
            text="--%",
            width=54,
            anchor="e",
        )
        self._confidence_value_label.grid(row=1, column=2, padx=(0, 12), pady=2, sticky="e")

        self._control_log_label = ctk.CTkLabel(
            info_frame,
            text=self._get_idle_control_text(),
            anchor="w",
        )
        self._control_log_label.grid(row=2, column=0, padx=(12, 8), pady=(2, 8), sticky="ew")

        self._control_switch = ctk.CTkSwitch(
            info_frame,
            text="Điều khiển máy tính",
            variable=self._control_enabled_var,
            command=self._handle_toggle_control,
        )
        self._control_switch.grid(
            row=2,
            column=1,
            columnspan=2,
            padx=(8, 12),
            pady=(2, 8),
            sticky="e",
        )
        if not self._can_enable_control():
            self._control_switch.configure(state="disabled")

        # Thanh trạng thái kết nối và nguồn đầu vào phía dưới
        self._status_label = ctk.CTkLabel(
            self,
            text="Trạng thái: Sẵn sàng",
            anchor="w",
        )
        self._status_label.grid(row=4, column=0, padx=20, pady=(2, 14), sticky="ew")

    # Tạo nội dung mặc định cho vùng thông tin bàn tay khi chờ hoặc khi thiếu model
    def _get_idle_hand_info_text(self) -> str:
        if self._tracker_error:
            return f"Cảnh báo nhận diện bàn tay: {self._tracker_error}"
        if self._hand_tracker is None:
            return "Nhận diện bàn tay: Chưa kích hoạt"
        return "Nhận diện bàn tay: Chưa phát hiện bàn tay"

    # Tạo nội dung mặc định cho vùng thông tin cử chỉ khi chờ hoặc khi thiếu model ML
    def _get_idle_gesture_text(self) -> str:
        if self._classifier_error:
            return f"Cử chỉ: {self._classifier_error}"
        if self._gesture_classifier is None:
            return "Cử chỉ: Chưa có mô hình phân loại"
        return "Cử chỉ: Chưa nhận diện"

    # Kiểm tra ứng dụng có đủ cả 3 thành phần cần thiết để bật điều khiển máy tính không
    def _can_enable_control(self) -> bool:
        return (
            self._control_controller is not None
            and self._gesture_classifier is not None
            and self._hand_tracker is not None
        )

    # Tạo chuỗi trạng thái mặc định cho vùng điều khiển máy tính bằng cử chỉ
    def _get_idle_control_text(self) -> str:
        if self._control_error:
            return _truncate_control_message(f"Điều khiển: {self._control_error}")
        if self._control_controller is None:
            return "Điều khiển: Tắt (chưa cấu hình điều khiển)"
        if self._hand_tracker is None:
            return "Điều khiển: Tắt (thiếu model nhận diện bàn tay)"
        if self._gesture_classifier is None:
            return "Điều khiển: Tắt (thiếu mô hình phân loại cử chỉ)"

        if bool(self._control_enabled_var.get()):
            if self._active_mode in ("image", "video"):
                return "Điều khiển: Tạm ngưng khi xem ảnh/video"
            if self._active_mode == "webcam":
                return "Điều khiển: Đang bật — chờ cử chỉ ổn định"
            return "Điều khiển: Đang bật (chờ bật webcam)"

        return "Điều khiển: Đang tắt"

    # Định dạng thông báo từ kết quả quyết định của bộ điều khiển, giữ log sự kiện gần nhất
    def _format_control_decision(self, decision: ControlDecision) -> str:
        event_summary = build_control_event_summary(
            decision,
            datetime.now().strftime("%H:%M:%S"),
        )
        if event_summary is not None:
            self._last_control_event = event_summary
        return format_control_log_text(decision, self._last_control_event)

    # Xử lý sự kiện bật/tắt công tắc điều khiển máy tính bằng cử chỉ
    def _handle_toggle_control(self) -> None:
        if not self._can_enable_control() or self._control_controller is None:
            self._control_enabled_var.set(False)
            self._control_log_label.configure(text=self._get_idle_control_text())
            return

        enabled = bool(self._control_enabled_var.get())
        self._control_controller.set_enabled(enabled)
        self._control_controller.reset()
        self._last_control_event = None
        self._control_log_label.configure(text=self._get_idle_control_text())

    # Tạo chuỗi mô tả ngắn gọn các bàn tay đang phát hiện (tay trái/phải và số ngón)
    def _format_hand_summary(self, detections: list[HandDetection]) -> str:
        if self._tracker_error:
            return f"Cảnh báo nhận diện bàn tay: {self._tracker_error}"
        if self._hand_tracker is None:
            return "Nhận diện bàn tay: Chưa kích hoạt"
        if not detections:
            return "Nhận diện bàn tay: Chưa phát hiện bàn tay"

        parts: list[str] = []
        for detection in detections:
            if detection.handedness == "Left":
                hand_name = "Tay trái"
            elif detection.handedness == "Right":
                hand_name = "Tay phải"
            else:
                hand_name = "Không rõ"
            parts.append(f"{hand_name}: {detection.finger_count} ngón")

        return "Nhận diện bàn tay: " + " | ".join(parts)

    # Cập nhật nhãn tên cử chỉ và thanh phần trăm độ tin cậy trên giao diện
    def _update_gesture_display(
        self,
        prediction: GesturePrediction | None,
        has_hand: bool,
    ) -> None:
        if self._classifier_error:
            self._gesture_label.configure(text=f"Cử chỉ: {self._classifier_error}")
            self._confidence_bar.set(0.0)
            self._confidence_value_label.configure(text="--%")
            return

        if self._gesture_classifier is None:
            self._gesture_label.configure(text="Cử chỉ: Chưa có mô hình phân loại")
            self._confidence_bar.set(0.0)
            self._confidence_value_label.configure(text="--%")
            return

        if not has_hand or prediction is None:
            self._gesture_label.configure(text="Cử chỉ: Chưa nhận diện")
            self._confidence_bar.set(0.0)
            self._confidence_value_label.configure(text="--%")
            return

        confidence = float(np.clip(prediction.confidence, 0.0, 1.0))
        percent_text = f"{confidence * 100.0:.0f}%"
        self._confidence_bar.set(confidence)
        self._confidence_value_label.configure(text=percent_text)

        if prediction.is_confident and prediction.label is not None:
            readable_name = format_gesture_label(prediction.label)
            self._gesture_label.configure(text=f"Cử chỉ: {readable_name}")
        else:
            self._gesture_label.configure(
                text=f"Cử chỉ: Chưa chắc chắn (gần nhất: {prediction.raw_label})"
            )

    # Đọc tùy chọn tiền xử lý hiện tại từ các checkbox trên giao diện
    def _get_preprocess_options(self) -> PreprocessOptions:
        return PreprocessOptions(
            flip_horizontal=bool(self._flip_var.get()),
            enable_blur=bool(self._blur_var.get()),
            enable_clahe=bool(self._clahe_var.get()),
        )

    # Cập nhật nội dung hiển thị trên thanh trạng thái
    def _set_status(self, message: str) -> None:
        self._status_label.configure(text=f"Trạng thái: {message}")

    # Xóa ảnh hiện tại trên nhãn video trước khi bỏ tham chiếu để tránh TclError
    def _clear_video_image(self, placeholder_text: str) -> None:
        self._video_label.configure(image=None, text=placeholder_text)
        internal_label = getattr(self._video_label, "_label", None)
        if internal_label is not None:
            internal_label.configure(image="")
        self._current_image = None

    # Thay đổi kích thước khung hình BGR giữ nguyên tỉ lệ vừa khít vùng hiển thị
    def _resize_frame_for_display(self, frame_bgr: Any) -> tuple[Any, int, int] | None:
        src_height, src_width = frame_bgr.shape[:2]
        if src_width <= 0 or src_height <= 0:
            return None

        max_width = self._config.frame_width
        max_height = self._config.frame_height
        scale = min(max_width / src_width, max_height / src_height)
        resized_width = max(1, int(round(src_width * scale)))
        resized_height = max(1, int(round(src_height * scale)))

        # Bỏ qua bước resize nếu kích thước khung hình đã khớp kích thước hiển thị
        if resized_width == src_width and resized_height == src_height:
            return frame_bgr, src_width, src_height

        resized_bgr = cv2.resize(
            frame_bgr,
            (resized_width, resized_height),
            interpolation=cv2.INTER_LINEAR,
        )
        return resized_bgr, resized_width, resized_height

    # Dừng mọi nguồn đầu vào đang hoạt động (webcam/video/ảnh) và đưa trạng thái về rỗi
    def _stop_active_input(
        self,
        clear_display: bool = True,
        status_message: str | None = None,
    ) -> None:
        if self._after_job_id is not None:
            self.after_cancel(self._after_job_id)
            self._after_job_id = None

        if self._camera.is_opened:
            self._camera.release(wait_timeout=0)

        if self._video_capture is not None:
            self._video_capture.release()
            self._video_capture = None

        self._current_image_bgr = None
        self._active_mode = "idle"
        self._last_frame_id = 0
        self._fps_counter.reset()
        self._gesture_smoother.reset()
        self._last_control_event = None
        if self._control_controller is not None:
            self._control_controller.reset()

        if clear_display:
            self._clear_video_image(IDLE_PLACEHOLDER_TEXT)

        self._fps_label.configure(text="FPS: --")
        self._hand_info_label.configure(text=self._get_idle_hand_info_text())
        self._update_gesture_display(prediction=None, has_hand=False)
        self._control_log_label.configure(text=self._get_idle_control_text())
        self._toggle_button.configure(text="Bật camera", state="normal")
        self._source_entry.configure(state="normal")

        if status_message is not None:
            self._set_status(status_message)

    # Xử lý sự kiện nhấn nút Bật/Tắt camera hoặc Dừng video
    def _handle_toggle_camera(self) -> None:
        if self._is_connecting:
            return

        if self._active_mode == "webcam" or self._camera.is_opened:
            self._stop_active_input(clear_display=True, status_message="Đã tắt camera")
            return

        if self._active_mode == "video":
            self._stop_active_input(clear_display=True, status_message="Đã dừng video")
            return

        self._start_camera()

    # Phân tích nguồn camera và mở kết nối bất đồng bộ để không chặn giao diện
    def _start_camera(self) -> None:
        raw_source = self._source_entry.get()

        try:
            parsed_source = parse_camera_source(raw_source)
        except ValueError as exc:
            self._set_status(str(exc))
            return

        if self._active_mode != "idle":
            self._stop_active_input(clear_display=False)

        # Khóa nút điều khiển trong lúc đang kết nối để tránh bấm đúp
        self._is_connecting = True
        self._connect_request_id += 1
        request_id = self._connect_request_id

        self._toggle_button.configure(text="Đang kết nối...", state="disabled")
        self._source_entry.configure(state="disabled")
        self._set_status("Đang kết nối camera...")
        self.update_idletasks()

        # Thực hiện mở camera trên luồng nền rồi trả kết quả về luồng giao diện
        def open_in_background() -> None:
            opened, message = self._camera.open(parsed_source)
            try:
                self.after(0, self._handle_open_result, request_id, opened, message)
            except tk.TclError:
                if opened:
                    self._camera.release(wait_timeout=0)

        threading.Thread(target=open_in_background, daemon=True).start()

    # Xử lý kết quả mở camera trả về từ luồng nền trên main thread
    def _handle_open_result(self, request_id: int, opened: bool, message: str) -> None:
        # Hủy kết nối thừa nếu cửa sổ đang đóng hoặc yêu cầu đã cũ
        if self._is_closing or request_id != self._connect_request_id:
            if opened:
                self._camera.release(wait_timeout=0)
            return

        self._is_connecting = False
        self._set_status(message)

        if not opened:
            self._toggle_button.configure(text="Bật camera", state="normal")
            self._source_entry.configure(state="normal")
            return

        self._active_mode = "webcam"
        self._last_frame_id = 0
        self._fps_counter.reset()
        self._gesture_smoother.reset()
        self._last_control_event = None
        if self._control_controller is not None:
            self._control_controller.reset()
        self._control_log_label.configure(text=self._get_idle_control_text())
        self._toggle_button.configure(text="Tắt camera", state="normal")
        self._schedule_next_frame(self._config.refresh_interval_ms, self._update_camera_frame)

    # Mở hộp thoại chọn file ảnh tĩnh và nhận diện cử chỉ trên ảnh đó
    def _handle_open_image(self) -> None:
        if self._is_connecting:
            return

        file_path = filedialog.askopenfilename(
            title="Chọn ảnh bàn tay để kiểm thử",
            filetypes=[
                ("Ảnh", "*.png;*.jpg;*.jpeg;*.bmp;*.webp"),
                ("Tất cả file", "*.*"),
            ],
        )
        if not file_path:
            return

        try:
            image_bgr = load_image_bgr(file_path)
        except Exception as exc:
            self._set_status(f"Không đọc được file ảnh: {exc}")
            return

        if image_bgr is None:
            self._set_status("File ảnh không hợp lệ hoặc bị hỏng.")
            return

        self._stop_active_input(clear_display=False)
        self._active_mode = "image"
        self._current_image_bgr = image_bgr
        self._render_static_image()
        self._set_status(f"Đang xem ảnh: {Path(file_path).name}")

    # Xử lý và vẽ lại ảnh tĩnh hiện tại (dùng cả khi thay đổi tùy chọn tiền xử lý)
    def _render_static_image(self) -> None:
        if self._current_image_bgr is None:
            return
        self._process_and_render_frame(
            frame_bgr=self._current_image_bgr,
            fps=None,
            use_smoother=False,
        )

    # Mở hộp thoại chọn file video và phát nhận diện cử chỉ từng khung hình
    def _handle_open_video(self) -> None:
        if self._is_connecting:
            return

        file_path = filedialog.askopenfilename(
            title="Chọn file video để kiểm thử",
            filetypes=[
                ("Video", "*.mp4;*.avi;*.mov;*.mkv;*.wmv"),
                ("Tất cả file", "*.*"),
            ],
        )
        if not file_path:
            return

        capture = cv2.VideoCapture(file_path)
        if not capture.isOpened():
            capture.release()
            self._set_status("Không mở được file video đã chọn.")
            return

        self._stop_active_input(clear_display=False)
        raw_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if 1.0 <= raw_fps <= 120.0:
            self._video_interval_ms = max(15, int(round(1000.0 / raw_fps)))
        else:
            self._video_interval_ms = self._config.refresh_interval_ms

        self._video_capture = capture
        self._active_mode = "video"
        self._fps_counter.reset()
        self._gesture_smoother.reset()
        self._toggle_button.configure(text="Dừng video", state="normal")
        self._source_entry.configure(state="disabled")
        self._set_status(f"Đang phát video: {Path(file_path).name}")
        self._schedule_next_frame(1, self._update_video_frame)

    # Cập nhật lại ảnh tĩnh ngay khi người dùng bật/tắt tùy chọn tiền xử lý
    def _handle_preprocess_change(self) -> None:
        if self._active_mode == "image" and self._current_image_bgr is not None:
            self._render_static_image()

    # Tiền xử lý khung hình, nhận diện bàn tay/cử chỉ và cập nhật vùng hiển thị
    def _process_and_render_frame(
        self,
        frame_bgr: Any,
        fps: float | None,
        use_smoother: bool,
    ) -> None:
        resized_result = self._resize_frame_for_display(frame_bgr)
        if resized_result is None:
            return

        resized_bgr, resized_width, resized_height = resized_result
        preprocess_options = self._get_preprocess_options()
        processed_bgr = preprocess_frame(resized_bgr, preprocess_options)

        detections: list[HandDetection] = []
        runtime_error: str | None = None
        if self._hand_tracker is not None:
            try:
                detections = self._hand_tracker.process(
                    processed_bgr,
                    is_mirrored=preprocess_options.flip_horizontal,
                )
                # Gọi thêm một lượt ở ảnh tĩnh để tránh bám vùng theo dõi cũ từ webcam/video
                if not use_smoother and not detections:
                    detections = self._hand_tracker.process(
                        processed_bgr,
                        is_mirrored=preprocess_options.flip_horizontal,
                    )
            except Exception as exc:
                runtime_error = f"Lỗi xử lý nhận diện bàn tay: {exc}"

        primary_detection = select_primary_detection(detections)
        final_prediction: GesturePrediction | None = None
        if self._gesture_classifier is not None and primary_detection is not None:
            try:
                raw_prediction = self._gesture_classifier.predict_landmarks(
                    primary_detection.landmarks
                )
                if use_smoother:
                    final_prediction = self._gesture_smoother.update(raw_prediction)
                else:
                    final_prediction = raw_prediction
            except Exception as exc:
                runtime_error = f"Lỗi phân loại cử chỉ: {exc}"
        elif use_smoother:
            self._gesture_smoother.reset()

        annotated_bgr = draw_hand_landmarks(processed_bgr, detections, fps=fps)
        if self._gesture_classifier is not None and primary_detection is not None:
            display_label = (
                final_prediction.label if final_prediction is not None else None
            )
            display_confidence = (
                final_prediction.confidence if final_prediction is not None else None
            )
            annotated_bgr = draw_gesture_label(
                annotated_bgr,
                gesture_label=display_label,
                confidence=display_confidence,
            )

        frame_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)
        new_image = ctk.CTkImage(
            light_image=pil_image,
            dark_image=pil_image,
            size=(resized_width, resized_height),
        )
        self._video_label.configure(image=new_image, text="")
        self._current_image = new_image

        if fps is not None:
            self._fps_label.configure(text=f"FPS: {fps:.1f}")
        else:
            self._fps_label.configure(text="FPS: Ảnh tĩnh")

        if runtime_error is not None:
            self._hand_info_label.configure(text=runtime_error)
        else:
            self._hand_info_label.configure(text=self._format_hand_summary(detections))

        self._update_gesture_display(
            prediction=final_prediction,
            has_hand=primary_detection is not None,
        )

        # Chỉ kích hoạt bộ điều khiển khi đang chạy webcam, luôn gọi để reset hold khi mất tay/lỗi
        if self._control_controller is not None:
            if not self._can_enable_control():
                self._control_log_label.configure(text=self._get_idle_control_text())
            elif self._active_mode == "webcam":
                if runtime_error is not None:
                    decision = self._control_controller.process_prediction(
                        prediction=None,
                        has_hand=False,
                    )
                else:
                    decision = self._control_controller.process_prediction(
                        prediction=final_prediction,
                        has_hand=primary_detection is not None,
                    )
                self._control_log_label.configure(
                    text=self._format_control_decision(decision)
                )
            elif bool(self._control_enabled_var.get()):
                self._control_log_label.configure(
                    text="Điều khiển: Tạm ngưng khi xem ảnh/video"
                )

    # Đọc khung hình mới nhất từ webcam và cập nhật giao diện
    def _update_camera_frame(self) -> None:
        self._after_job_id = None

        if self._is_closing or self._active_mode != "webcam" or not self._camera.is_opened:
            return

        # Dừng camera và thông báo khi luồng nền báo mất tín hiệu
        if self._camera.has_error:
            self._stop_active_input(
                clear_display=True,
                status_message="Mất tín hiệu từ camera. Vui lòng kiểm tra kết nối và bật lại.",
            )
            return

        frame_id, frame_bgr = self._camera.get_latest_frame()

        # Bỏ qua render khi chưa có khung hình mới nhưng vẫn tiếp tục lên lịch đọc
        if frame_bgr is None or frame_id == self._last_frame_id:
            self._schedule_next_frame(self._config.refresh_interval_ms, self._update_camera_frame)
            return

        self._last_frame_id = frame_id
        current_fps = self._fps_counter.tick()
        self._process_and_render_frame(
            frame_bgr=frame_bgr,
            fps=current_fps,
            use_smoother=True,
        )
        self._schedule_next_frame(self._config.refresh_interval_ms, self._update_camera_frame)

    # Đọc khung hình tiếp theo từ file video và cập nhật giao diện
    def _update_video_frame(self) -> None:
        self._after_job_id = None

        if self._is_closing or self._active_mode != "video" or self._video_capture is None:
            return

        success, frame_bgr = self._video_capture.read()
        if not success or frame_bgr is None:
            self._stop_active_input(clear_display=False, status_message="Đã phát xong video")
            return

        current_fps = self._fps_counter.tick()
        self._process_and_render_frame(
            frame_bgr=frame_bgr,
            fps=current_fps,
            use_smoother=True,
        )
        self._schedule_next_frame(self._video_interval_ms, self._update_video_frame)

    # Đặt lịch đọc khung hình kế tiếp mà không chặn luồng giao diện
    def _schedule_next_frame(self, interval_ms: int, callback: Any) -> None:
        if self._is_closing:
            return

        self._after_job_id = self.after(interval_ms, callback)

    # Giải phóng tài nguyên sạch sẽ và luôn đóng cửa sổ ứng dụng an toàn
    def _handle_close(self) -> None:
        self._is_closing = True
        self._connect_request_id += 1

        try:
            if self._after_job_id is not None:
                self.after_cancel(self._after_job_id)
                self._after_job_id = None
            self._camera.release(wait_timeout=0)
            if self._video_capture is not None:
                self._video_capture.release()
                self._video_capture = None
            if self._hand_tracker is not None:
                self._hand_tracker.close()
            if self._control_controller is not None:
                self._control_controller.set_enabled(False)
                self._control_controller.reset()
            self._current_image = None
            self._current_image_bgr = None
        finally:
            self.destroy()
