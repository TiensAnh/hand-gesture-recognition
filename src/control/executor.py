# Thực thi phím điều khiển hệ thống trên Windows bằng ctypes user32.SendInput

import ctypes
import sys
from collections.abc import Callable
from typing import Any, Protocol

# Hằng số Win32 cho sự kiện bàn phím trong SendInput
INPUT_KEYBOARD = 1
KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002

# Bảng ánh xạ 8 hành động được hỗ trợ sang mã phím ảo (Virtual-Key Code) của Windows
ACTION_TO_VK: dict[str, int] = {
    "volume_up": 0xAF,
    "volume_down": 0xAE,
    "volume_mute": 0xAD,
    "media_play_pause": 0xB3,
    "media_next": 0xB0,
    "media_prev": 0xB1,
    "next_slide": 0x27,
    "prev_slide": 0x25,
}


# Giao thức thực thi hành động điều khiển để dễ tách biệt và kiểm thử
class ActionExecutor(Protocol):
    # Thực thi một mã hành động đã định nghĩa
    def execute(self, action: str) -> None: ...


# Cấu trúc Win32 MOUSEINPUT dùng trong union của INPUT để đảm bảo đúng kích thước struct
class MOUSEINPUT(ctypes.Structure):
    _fields_ = (
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_uint32),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", ctypes.c_size_t),
    )


# Cấu trúc Win32 KEYBDINPUT mô tả một sự kiện nhấn hoặc nhả phím ảo
class KEYBDINPUT(ctypes.Structure):
    _fields_ = (
        ("wVk", ctypes.c_uint16),
        ("wScan", ctypes.c_uint16),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", ctypes.c_size_t),
    )


# Cấu trúc Win32 HARDWAREINPUT dùng trong union của INPUT
class HARDWAREINPUT(ctypes.Structure):
    _fields_ = (
        ("uMsg", ctypes.c_uint32),
        ("wParamL", ctypes.c_uint16),
        ("wParamH", ctypes.c_uint16),
    )


# Union chứa cả 3 nhánh sự kiện Win32 (chuột, bàn phím, phần cứng)
class _INPUT_UNION(ctypes.Union):
    _fields_ = (
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    )


# Cấu trúc Win32 INPUT đầy đủ (40 bytes trên 64-bit, 28 bytes trên 32-bit)
class INPUT(ctypes.Structure):
    _anonymous_ = ("_union",)
    _fields_ = (
        ("type", ctypes.c_uint32),
        ("_union", _INPUT_UNION),
    )


# Tạo cặp sự kiện nhấn và nhả phím ảo có bật cờ KEYEVENTF_EXTENDEDKEY
def build_key_press_inputs(vk_code: int) -> ctypes.Array:
    keydown = INPUT(
        type=INPUT_KEYBOARD,
        ki=KEYBDINPUT(
            wVk=vk_code,
            wScan=0,
            dwFlags=KEYEVENTF_EXTENDEDKEY,
            time=0,
            dwExtraInfo=0,
        ),
    )
    keyup = INPUT(
        type=INPUT_KEYBOARD,
        ki=KEYBDINPUT(
            wVk=vk_code,
            wScan=0,
            dwFlags=KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP,
            time=0,
            dwExtraInfo=0,
        ),
    )
    return (INPUT * 2)(keydown, keyup)


# Bộ thực thi phím điều khiển Windows dùng thuần ctypes user32.SendInput
class WindowsActionExecutor:
    # Khởi tạo bộ thực thi, cho phép tiêm key_sender hoặc user32 giả lập khi kiểm thử
    def __init__(
        self,
        key_sender: Callable[[int], None] | None = None,
        user32: Any | None = None,
    ) -> None:
        self._key_sender = key_sender
        self._user32 = user32

    # Nạp lười thư viện user32.dll trên Windows và khai báo rõ chữ ký hàm SendInput
    def _get_user32(self) -> Any:
        if self._user32 is not None:
            return self._user32

        if sys.platform != "win32":
            raise OSError("WindowsActionExecutor chỉ hỗ trợ hệ điều hành Windows.")

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.SendInput.argtypes = (
            ctypes.c_uint,
            ctypes.POINTER(INPUT),
            ctypes.c_int,
        )
        user32.SendInput.restype = ctypes.c_uint
        self._user32 = user32
        return user32

    # Gửi cặp sự kiện nhấn và nhả phím trong một lần gọi Win32 SendInput
    def _send_virtual_key(self, vk_code: int) -> None:
        inputs = build_key_press_inputs(vk_code)
        user32 = self._get_user32()
        sent_count = int(user32.SendInput(len(inputs), inputs, ctypes.sizeof(INPUT)))

        if sent_count != len(inputs):
            error_code = ctypes.get_last_error()
            raise OSError(
                error_code,
                f"SendInput gửi thiếu sự kiện ({sent_count}/{len(inputs)}, mã lỗi={error_code}).",
            )

    # Ánh xạ tên hành động sang mã phím ảo tương ứng và thực thi
    def execute(self, action: str) -> None:
        vk_code = ACTION_TO_VK.get(action)
        if vk_code is None:
            raise ValueError(f"Hành động '{action}' không được hỗ trợ.")

        if self._key_sender is not None:
            self._key_sender(vk_code)
            return

        self._send_virtual_key(vk_code)
