# Bộ điều phối máy trạng thái hold/cooldown kích hoạt hành động từ dự đoán cử chỉ

import time
from collections.abc import Callable
from dataclasses import dataclass

from src.control.config import ControlConfig, format_action_name
from src.control.executor import ActionExecutor
from src.ml.predictor import GesturePrediction


# Kết quả quyết định của bộ điều khiển cho một khung hình nhận diện cử chỉ
@dataclass(frozen=True)
class ControlDecision:
    triggered: bool
    status: str
    gesture: str | None
    action: str | None
    hold_progress: float
    remaining_cooldown: float
    message: str
    triggered_at: float | None
    error: str | None = None


# Bộ điều khiển áp dụng quy tắc giữ cử chỉ (hold) và hồi chiêu toàn cục (global cooldown)
class GestureControlController:
    # Khởi tạo bộ điều khiển với cấu hình, bộ thực thi, trạng thái mặc định tắt và đồng hồ
    def __init__(
        self,
        config: ControlConfig,
        executor: ActionExecutor,
        enabled: bool = False,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._config = config
        self._executor = executor
        self._enabled = bool(enabled)
        self._clock = clock if clock is not None else time.monotonic

        self._holding_gesture: str | None = None
        self._hold_started_at: float | None = None
        self._last_triggered_at: float | None = None
        self._last_action: str | None = None
        self._last_error: str | None = None

    # Trả về cấu hình điều khiển hiện tại
    @property
    def config(self) -> ControlConfig:
        return self._config

    # Trả về trạng thái bật/tắt của bộ điều khiển
    @property
    def enabled(self) -> bool:
        return self._enabled

    # Trả về mã hành động gần nhất vừa thực thi thành công
    @property
    def last_action(self) -> str | None:
        return self._last_action

    # Trả về thông báo lỗi gần nhất nếu lần thực thi gần nhất thất bại
    @property
    def last_error(self) -> str | None:
        return self._last_error

    # Xóa trạng thái đếm giữ cử chỉ hiện tại
    def _reset_hold(self) -> None:
        self._holding_gesture = None
        self._hold_started_at = None

    # Bật hoặc tắt điều khiển máy tính (khi tắt sẽ reset trạng thái giữ cử chỉ)
    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)
        if not self._enabled:
            self._reset_hold()

    # Đặt lại toàn bộ trạng thái giữ cử chỉ, thời gian hồi chiêu và lịch sử gần nhất
    def reset(self) -> None:
        self._reset_hold()
        self._last_triggered_at = None
        self._last_action = None
        self._last_error = None

    # Xử lý dự đoán cử chỉ của một khung hình và quyết định có thực thi hành động hay không
    def process_prediction(
        self,
        prediction: GesturePrediction | None,
        has_hand: bool,
    ) -> ControlDecision:
        now = float(self._clock())

        # Không kích hoạt khi công tắc điều khiển đang tắt
        if not self._enabled:
            self._reset_hold()
            return ControlDecision(
                triggered=False,
                status="disabled",
                gesture=None,
                action=None,
                hold_progress=0.0,
                remaining_cooldown=0.0,
                message="Đang tắt",
                triggered_at=None,
            )

        # Kiểm tra hồi chiêu toàn cục khóa mọi hành động sau lần kích hoạt trước
        if self._last_triggered_at is not None and self._config.cooldown_seconds > 0.0:
            elapsed_since_trigger = now - self._last_triggered_at
            if elapsed_since_trigger < self._config.cooldown_seconds:
                remaining = self._config.cooldown_seconds - elapsed_since_trigger
                self._reset_hold()
                return ControlDecision(
                    triggered=False,
                    status="cooldown",
                    gesture=prediction.label if prediction is not None else None,
                    action=None,
                    hold_progress=0.0,
                    remaining_cooldown=remaining,
                    message=f"Đang hồi chiêu ({remaining:.1f}s)",
                    triggered_at=self._last_triggered_at,
                )

        # Reset giữ cử chỉ khi mất tay hoặc dự đoán chưa đủ độ tin cậy
        if (
            not has_hand
            or prediction is None
            or not prediction.is_confident
            or prediction.label is None
        ):
            self._reset_hold()
            return ControlDecision(
                triggered=False,
                status="idle",
                gesture=None,
                action=None,
                hold_progress=0.0,
                remaining_cooldown=0.0,
                message="Đang bật — chờ cử chỉ ổn định",
                triggered_at=None,
            )

        gesture = prediction.label
        action = self._config.actions.get(gesture)

        # Bỏ qua nếu cử chỉ hiện tại không được gán hành động điều khiển
        if action is None:
            self._reset_hold()
            return ControlDecision(
                triggered=False,
                status="unmapped",
                gesture=gesture,
                action=None,
                hold_progress=0.0,
                remaining_cooldown=0.0,
                message=f"Cử chỉ '{gesture}' chưa gán hành động",
                triggered_at=None,
            )

        # Bắt đầu đếm thời gian giữ mới nếu đổi sang cử chỉ khác hoặc chưa bắt đầu giữ
        if self._holding_gesture != gesture or self._hold_started_at is None:
            self._holding_gesture = gesture
            self._hold_started_at = now

        elapsed_hold = max(0.0, now - self._hold_started_at)
        action_name = format_action_name(action)

        # Chưa đủ thời gian giữ cử chỉ -> tiếp tục theo dõi tiến độ
        if self._config.hold_seconds > 0.0 and elapsed_hold < self._config.hold_seconds:
            progress = min(1.0, elapsed_hold / self._config.hold_seconds)
            hold_message = (
                f"Đang giữ {action_name} "
                f"({elapsed_hold:.1f}/{self._config.hold_seconds:.1f}s)"
            )
            return ControlDecision(
                triggered=False,
                status="holding",
                gesture=gesture,
                action=action,
                hold_progress=progress,
                remaining_cooldown=0.0,
                message=hold_message,
                triggered_at=None,
            )

        # Đủ thời gian giữ -> thực thi hành động, reset hold và bắt đầu hồi chiêu toàn cục
        try:
            self._executor.execute(action)
        except Exception as exc:
            self._last_triggered_at = now
            self._last_error = str(exc)
            self._reset_hold()
            return ControlDecision(
                triggered=False,
                status="error",
                gesture=gesture,
                action=action,
                hold_progress=0.0,
                remaining_cooldown=self._config.cooldown_seconds,
                message=f"Lỗi thực thi {action_name}: {exc}",
                triggered_at=None,
                error=str(exc),
            )

        self._last_triggered_at = now
        self._last_action = action
        self._last_error = None
        self._reset_hold()
        return ControlDecision(
            triggered=True,
            status="triggered",
            gesture=gesture,
            action=action,
            hold_progress=1.0,
            remaining_cooldown=self._config.cooldown_seconds,
            message=f"Đã thực thi: {action_name} ({gesture})",
            triggered_at=now,
        )
