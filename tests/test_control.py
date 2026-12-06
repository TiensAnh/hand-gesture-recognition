# Kiểm thử cấu hình điều khiển, Win32 SendInput, máy trạng thái hold/cooldown và khởi tạo app

import ctypes
import json
from pathlib import Path
from typing import Any

import pytest

from src.config.settings import DEFAULT_CONTROL_CONFIG_PATH, AppConfig
from src.control.config import (
    SUPPORTED_ACTIONS,
    ControlConfig,
    format_action_name,
    load_control_config,
)
from src.control.controller import GestureControlController
from src.control.executor import (
    ACTION_TO_VK,
    INPUT,
    INPUT_KEYBOARD,
    KEYEVENTF_EXTENDEDKEY,
    KEYEVENTF_KEYUP,
    WindowsActionExecutor,
    build_key_press_inputs,
)
from src.gui.app import (
    MAX_CONTROL_MESSAGE_LENGTH,
    build_control_event_summary,
    format_control_log_text,
)
from src.main import _create_control_controller
from src.ml.predictor import GesturePrediction


# Đồng hồ giả lập bắt đầu từ 0.0 để kiểm thử chính xác hold/cooldown không phụ thuộc thời gian thật
class _FakeClock:
    # Khởi tạo mốc thời gian ban đầu (mặc định 0.0)
    def __init__(self, start: float = 0.0) -> None:
        self.now = float(start)

    # Trả về thời gian hiện tại của đồng hồ giả
    def __call__(self) -> float:
        return self.now

    # Tăng thời gian thêm một khoảng delta giây
    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


# Bộ thực thi giả lập ghi lại danh sách hành động đã gọi hoặc phát sinh lỗi theo kịch bản
class _RecordingExecutor:
    # Khởi tạo bộ ghi hành động kèm tùy chọn giả lập ngoại lệ
    def __init__(self, fail_message: str | None = None) -> None:
        self.actions: list[str] = []
        self._fail_message = fail_message

    # Ghi nhận hành động được gọi hoặc ném ngoại lệ nếu đang cấu hình lỗi
    def execute(self, action: str) -> None:
        if self._fail_message is not None:
            raise OSError(self._fail_message)
        self.actions.append(action)


# Giả lập đối tượng user32.dll chỉ triển khai SendInput để kiểm thử không gọi Win32 thật
class _FakeUser32:
    # Khởi tạo giá trị trả về của SendInput và danh sách lần gọi đã ghi nhận
    def __init__(self, return_value: int) -> None:
        self._return_value = return_value
        self.calls: list[tuple[int, Any, int]] = []

    # Ghi nhận tham số truyền vào SendInput và trả về số sự kiện giả lập
    def SendInput(self, count: int, inputs: Any, size: int) -> int:
        self.calls.append((count, inputs, size))
        return self._return_value


# Tạo đối tượng GesturePrediction gọn gàng cho các ca kiểm thử
def _make_prediction(label: str | None, confidence: float = 0.92) -> GesturePrediction:
    return GesturePrediction(
        label=label,
        raw_label=label if label is not None else "fist",
        confidence=confidence,
        is_confident=label is not None,
    )


# Kiểm tra nạp file cấu hình mặc định config/gesture_actions.json khớp ánh xạ đã chốt
def test_load_default_control_config() -> None:
    config = load_control_config(DEFAULT_CONTROL_CONFIG_PATH)

    assert config.hold_seconds == pytest.approx(0.6)
    assert config.cooldown_seconds == pytest.approx(1.5)
    assert config.actions == {
        "thumbs_up": "volume_up",
        "fist": "volume_down",
        "ok": "volume_mute",
        "open_palm": "media_play_pause",
        "peace": "next_slide",
        "point": "prev_slide",
        "rock": "media_next",
    }
    assert format_action_name("volume_up") == "Tăng âm lượng"
    assert format_action_name(None) == "Không gán"


# Kiểm tra cho phép subset cử chỉ và chấp nhận null / "none" để tắt cử chỉ
def test_load_control_config_accepts_subset_and_none(tmp_path: Path) -> None:
    config_file = tmp_path / "subset.json"
    config_file.write_text(
        json.dumps(
            {
                "hold_seconds": 0,
                "cooldown_seconds": 1.0,
                "actions": {
                    "thumbs_up": "volume_up",
                    "fist": None,
                    "rock": "None",
                },
            }
        ),
        encoding="utf-8",
    )

    config = load_control_config(config_file)
    assert config.hold_seconds == pytest.approx(0.0)
    assert config.cooldown_seconds == pytest.approx(1.0)
    assert config.actions == {
        "thumbs_up": "volume_up",
        "fist": None,
        "rock": None,
    }


# Kiểm tra từ chối các cấu hình JSON sai kiểu, giá trị âm, bool, NaN/Inf, cử chỉ/hành động lạ
@pytest.mark.parametrize(
    "raw_json",
    [
        '["not", "an", "object"]',
        '{"hold_seconds": true, "cooldown_seconds": 1.0, "actions": {}}',
        '{"hold_seconds": 0.5, "cooldown_seconds": false, "actions": {}}',
        '{"hold_seconds": -0.1, "cooldown_seconds": 1.0, "actions": {}}',
        '{"hold_seconds": 0.5, "cooldown_seconds": -2.0, "actions": {}}',
        '{"hold_seconds": NaN, "cooldown_seconds": 1.0, "actions": {}}',
        '{"hold_seconds": 0.5, "cooldown_seconds": Infinity, "actions": {}}',
        '{"hold_seconds": 0.5, "cooldown_seconds": 1.0, "actions": []}',
        (
            '{"hold_seconds": 0.5, "cooldown_seconds": 1.0, '
            '"actions": {"unknown_gesture": "volume_up"}}'
        ),
        '{"hold_seconds": 0.5, "cooldown_seconds": 1.0, "actions": {"fist": "shutdown_pc"}}',
    ],
)
def test_load_control_config_rejects_invalid_schema(tmp_path: Path, raw_json: str) -> None:
    config_file = tmp_path / "invalid.json"
    config_file.write_text(raw_json, encoding="utf-8")

    with pytest.raises(ValueError):
        load_control_config(config_file)


# Kiểm tra kích thước struct Win32 INPUT và cờ KEYEVENTF_EXTENDEDKEY cho keydown/keyup
def test_win32_input_struct_size_and_flags() -> None:
    pointer_size = ctypes.sizeof(ctypes.c_void_p)
    expected_size = 40 if pointer_size == 8 else 28
    assert ctypes.sizeof(INPUT) == expected_size

    inputs = build_key_press_inputs(ACTION_TO_VK["volume_up"])
    assert len(inputs) == 2

    keydown = inputs[0]
    keyup = inputs[1]
    assert keydown.type == INPUT_KEYBOARD
    assert keydown.ki.wVk == 0xAF
    assert keydown.ki.dwFlags == KEYEVENTF_EXTENDEDKEY

    assert keyup.type == INPUT_KEYBOARD
    assert keyup.ki.wVk == 0xAF
    assert keyup.ki.dwFlags == (KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP)


# Kiểm tra WindowsActionExecutor ánh xạ đủ 8 hành động, từ chối hành động lạ và xử lý lỗi SendInput
def test_windows_action_executor_mapping_and_sendinput_errors() -> None:
    sent_vks: list[int] = []
    executor = WindowsActionExecutor(key_sender=sent_vks.append)

    for action in SUPPORTED_ACTIONS:
        executor.execute(action)

    assert len(sent_vks) == 8
    assert sent_vks == [ACTION_TO_VK[action] for action in SUPPORTED_ACTIONS]

    with pytest.raises(ValueError):
        executor.execute("unsupported_action")

    # Kiểm tra gọi SendInput thành công qua user32 giả lập
    ok_user32 = _FakeUser32(return_value=2)
    ok_executor = WindowsActionExecutor(user32=ok_user32)
    ok_executor.execute("next_slide")
    assert len(ok_user32.calls) == 1
    count, inputs, size = ok_user32.calls[0]
    assert count == 2
    assert size == ctypes.sizeof(INPUT)
    assert inputs[0].ki.wVk == ACTION_TO_VK["next_slide"]

    # Kiểm tra báo OSError khi SendInput gửi thiếu sự kiện (khác 2)
    fail_user32 = _FakeUser32(return_value=1)
    fail_executor = WindowsActionExecutor(user32=fail_user32)
    with pytest.raises(OSError):
        fail_executor.execute("volume_mute")


# Kiểm tra máy trạng thái hold -> trigger -> global cooldown -> đếm lại hold từ mốc 0.0
def test_controller_hold_trigger_global_cooldown_and_rehold_from_zero() -> None:
    clock = _FakeClock(start=0.0)
    executor = _RecordingExecutor()
    config = ControlConfig(
        hold_seconds=0.6,
        cooldown_seconds=1.5,
        actions={"thumbs_up": "volume_up", "fist": "volume_down", "rock": None},
    )
    controller = GestureControlController(
        config=config,
        executor=executor,
        enabled=False,
        clock=clock,
    )

    # Mặc định đang tắt nên không kích hoạt
    disabled_decision = controller.process_prediction(_make_prediction("thumbs_up"), has_hand=True)
    assert disabled_decision.triggered is False
    assert disabled_decision.status == "disabled"

    # Bật điều khiển, bắt đầu giữ tại t=0.0
    controller.set_enabled(True)
    d0 = controller.process_prediction(_make_prediction("thumbs_up"), has_hand=True)
    assert d0.triggered is False
    assert d0.status == "holding"
    assert d0.hold_progress == pytest.approx(0.0)

    # Tại t=0.3s: đang giữ một nửa
    clock.advance(0.3)
    d1 = controller.process_prediction(_make_prediction("thumbs_up"), has_hand=True)
    assert d1.triggered is False
    assert d1.status == "holding"
    assert d1.hold_progress == pytest.approx(0.5)

    # Tại t=0.6s: đủ hold -> kích hoạt 1 lần, reset hold và vào global cooldown 1.5s
    clock.advance(0.3)
    d2 = controller.process_prediction(_make_prediction("thumbs_up"), has_hand=True)
    assert d2.triggered is True
    assert d2.status == "triggered"
    assert d2.action == "volume_up"
    assert d2.triggered_at == pytest.approx(0.6)
    assert executor.actions == ["volume_up"]

    # Tại t=1.2s (đang cooldown): cử chỉ khác cũng bị khóa toàn cục
    clock.advance(0.6)
    d3 = controller.process_prediction(_make_prediction("fist"), has_hand=True)
    assert d3.triggered is False
    assert d3.status == "cooldown"
    assert d3.remaining_cooldown == pytest.approx(0.9)
    assert executor.actions == ["volume_up"]

    # Tại t=2.1s (hết cooldown): giữ tiếp thumbs_up phải đếm lại hold từ đầu
    clock.advance(0.9)
    d4 = controller.process_prediction(_make_prediction("thumbs_up"), has_hand=True)
    assert d4.triggered is False
    assert d4.status == "holding"
    assert d4.hold_progress == pytest.approx(0.0)

    # Giữ thêm 0.6s nữa -> kích hoạt lần thứ 2
    clock.advance(0.6)
    d5 = controller.process_prediction(_make_prediction("thumbs_up"), has_hand=True)
    assert d5.triggered is True
    assert executor.actions == ["volume_up", "volume_up"]


# Kiểm tra reset hold khi mất tay, đổi cử chỉ, dưới ngưỡng, cử chỉ không gán và khi tắt công tắc
def test_controller_resets_hold_on_interruptions_and_toggle() -> None:
    clock = _FakeClock(start=0.0)
    executor = _RecordingExecutor()
    config = ControlConfig(
        hold_seconds=0.6,
        cooldown_seconds=1.0,
        actions={"thumbs_up": "volume_up", "fist": "volume_down", "rock": None},
    )
    controller = GestureControlController(
        config=config,
        executor=executor,
        enabled=True,
        clock=clock,
    )

    # Giữ thumbs_up được 0.4s rồi mất tay -> phải reset hold
    controller.process_prediction(_make_prediction("thumbs_up"), has_hand=True)
    clock.advance(0.4)
    lost_hand = controller.process_prediction(None, has_hand=False)
    assert lost_hand.status == "idle"

    clock.advance(0.3)
    restart = controller.process_prediction(_make_prediction("thumbs_up"), has_hand=True)
    assert restart.status == "holding"
    assert restart.hold_progress == pytest.approx(0.0)

    # Giữ thêm 0.4s rồi dự đoán dưới ngưỡng tin cậy -> reset hold
    clock.advance(0.4)
    low_conf = controller.process_prediction(_make_prediction(None, 0.3), has_hand=True)
    assert low_conf.status == "idle"

    # Cử chỉ gán None -> trả status unmapped và không kích hoạt
    unmapped = controller.process_prediction(_make_prediction("rock"), has_hand=True)
    assert unmapped.status == "unmapped"
    assert unmapped.triggered is False

    # Đang hold rồi tắt công tắc -> bật lại phải đếm lại từ đầu
    controller.process_prediction(_make_prediction("fist"), has_hand=True)
    clock.advance(0.4)
    controller.set_enabled(False)
    controller.set_enabled(True)
    clock.advance(0.3)
    after_toggle = controller.process_prediction(_make_prediction("fist"), has_hand=True)
    assert after_toggle.status == "holding"
    assert after_toggle.hold_progress == pytest.approx(0.0)
    assert executor.actions == []


# Kiểm tra khi executor gặp lỗi không làm crash và vẫn áp dụng cooldown chống spam
def test_controller_handles_executor_error_with_cooldown() -> None:
    clock = _FakeClock(start=0.0)
    executor = _RecordingExecutor(fail_message="SendInput failed")
    config = ControlConfig(
        hold_seconds=0.5,
        cooldown_seconds=1.5,
        actions={"thumbs_up": "volume_up"},
    )
    controller = GestureControlController(
        config=config,
        executor=executor,
        enabled=True,
        clock=clock,
    )

    controller.process_prediction(_make_prediction("thumbs_up"), has_hand=True)
    clock.advance(0.5)
    err_decision = controller.process_prediction(_make_prediction("thumbs_up"), has_hand=True)
    assert err_decision.triggered is False
    assert err_decision.status == "error"
    assert err_decision.error == "SendInput failed"

    # Khung hình kế tiếp sau 0.05s bị giữ trong cooldown chống spam lỗi
    clock.advance(0.05)
    cd_decision = controller.process_prediction(_make_prediction("thumbs_up"), has_hand=True)
    assert cd_decision.status == "cooldown"

    # Sau khi reset(), cooldown bị xóa sạch
    controller.reset()
    next_decision = controller.process_prediction(_make_prediction("thumbs_up"), has_hand=True)
    assert next_decision.status == "holding"


# Kiểm tra _create_control_controller nạp thành công và bắt lỗi an toàn khi thiếu/hỏng file JSON
def test_create_control_controller_handles_missing_and_invalid_json(tmp_path: Path) -> None:
    ok_controller, ok_error = _create_control_controller(AppConfig())
    assert ok_controller is not None
    assert ok_controller.enabled is False
    assert ok_error is None

    # Thiếu file cấu hình
    missing_cfg = AppConfig(control_config_path=tmp_path / "missing.json")
    missing_controller, missing_error = _create_control_controller(missing_cfg)
    assert missing_controller is None
    assert missing_error is not None

    # File JSON sai cú pháp
    broken_json = tmp_path / "broken.json"
    broken_json.write_text("{invalid json", encoding="utf-8")
    broken_controller, broken_error = _create_control_controller(
        AppConfig(control_config_path=broken_json)
    )
    assert broken_controller is None
    assert broken_error is not None

    # File JSON sai schema
    bad_schema = tmp_path / "bad_schema.json"
    bad_schema.write_text(
        '{"hold_seconds": -1, "cooldown_seconds": 1, "actions": {}}',
        encoding="utf-8",
    )
    bad_controller, bad_error = _create_control_controller(
        AppConfig(control_config_path=bad_schema)
    )
    assert bad_controller is None
    assert bad_error is not None


# Kiểm tra giữ bền vững log hành động gần nhất và lỗi gần nhất qua pha cooldown và idle
def test_control_log_persists_last_action_and_error_across_cooldown_and_idle() -> None:
    clock = _FakeClock(start=0.0)
    ok_executor = _RecordingExecutor()
    config = ControlConfig(
        hold_seconds=0.5,
        cooldown_seconds=1.5,
        actions={"thumbs_up": "volume_up", "rock": None},
    )
    controller = GestureControlController(
        config=config,
        executor=ok_executor,
        enabled=True,
        clock=clock,
    )

    # Kích hoạt thành công thumbs_up -> lưu log hành động kèm giờ HH:MM:SS
    controller.process_prediction(_make_prediction("thumbs_up"), has_hand=True)
    clock.advance(0.5)
    triggered = controller.process_prediction(_make_prediction("thumbs_up"), has_hand=True)
    last_event = build_control_event_summary(triggered, "10:15:30")
    assert last_event == "Tăng âm lượng (10:15:30)"
    assert controller.last_action == "volume_up"
    assert controller.last_error is None

    # 15ms sau vào cooldown -> log vẫn giữ hành động gần nhất
    clock.advance(0.015)
    in_cooldown = controller.process_prediction(_make_prediction("thumbs_up"), has_hand=True)
    cooldown_text = format_control_log_text(in_cooldown, last_event)
    assert "Tăng âm lượng (10:15:30)" in cooldown_text
    assert "Hồi chiêu" in cooldown_text
    assert len(cooldown_text) <= MAX_CONTROL_MESSAGE_LENGTH

    # Hết cooldown và bỏ tay (idle) -> log vẫn giữ hành động gần nhất
    clock.advance(2.0)
    in_idle = controller.process_prediction(None, has_hand=False)
    idle_text = format_control_log_text(in_idle, last_event)
    assert "Tăng âm lượng (10:15:30)" in idle_text
    assert len(idle_text) <= MAX_CONTROL_MESSAGE_LENGTH
    assert controller.last_action == "volume_up"

    # Kịch bản lỗi thực thi -> log giữ thông tin lỗi xuyên qua cooldown và idle
    fail_clock = _FakeClock(start=0.0)
    fail_controller = GestureControlController(
        config=config,
        executor=_RecordingExecutor(fail_message="SendInput denied"),
        enabled=True,
        clock=fail_clock,
    )
    fail_controller.process_prediction(_make_prediction("thumbs_up"), has_hand=True)
    fail_clock.advance(0.5)
    err_decision = fail_controller.process_prediction(_make_prediction("thumbs_up"), has_hand=True)
    err_event = build_control_event_summary(err_decision, "10:16:00")
    assert err_event == "Lỗi Tăng âm lượng (10:16:00)"
    assert fail_controller.last_error == "SendInput denied"

    fail_clock.advance(0.015)
    err_cooldown = fail_controller.process_prediction(_make_prediction("thumbs_up"), has_hand=True)
    err_cooldown_text = format_control_log_text(err_cooldown, err_event)
    assert "Lỗi Tăng âm lượng (10:16:00)" in err_cooldown_text
    assert len(err_cooldown_text) <= MAX_CONTROL_MESSAGE_LENGTH

    fail_clock.advance(2.0)
    err_idle = fail_controller.process_prediction(None, has_hand=False)
    err_idle_text = format_control_log_text(err_idle, err_event)
    assert "Lỗi Tăng âm lượng (10:16:00)" in err_idle_text
    assert len(err_idle_text) <= MAX_CONTROL_MESSAGE_LENGTH

