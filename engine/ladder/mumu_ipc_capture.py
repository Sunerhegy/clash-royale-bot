"""Fastest frame source: MuMu Player's own IPC interface (external_renderer_ipc.dll), which reads the
emulator framebuffer DIRECTLY: no ADB, no window screenshot from the Windows desktop (mss/dxcam, see
desktop_capture.py). So it does not matter whether the MuMu window is visible, in front or covered by
another window, exactly the cases that sometimes gave black or frozen frames with window capture.

The ctypes signatures follow the public Python wrapper github.com/u-wlkjyy/mumu-python-api (MIT),
re-implemented here instead of added as a dependency to take only the tiny screenshot function: no
foreign binaries or weights, only a thin ctypes binding to a DLL that ships with MuMu Player anyway.

Drops out silently if MuMuManager.exe or the DLL is not found; AdbController then falls back to
desktop_capture.py (mss).
"""

from __future__ import annotations

import ctypes
import os

import numpy as np

# ordered by likelihood, for different MuMu versions (12.x vs. 15.x)
def _konfiguriert() -> list[str]:
    try:
        from core import konten
        p = konten.wert("emulator.mumu_path")
        return [os.path.join(p, "nx_main", "MuMuManager.exe")] if p else []
    except Exception:
        return []


_MANAGER_CANDIDATES = _konfiguriert() + [
    r"C:\Program Files\Netease\MuMuPlayer\nx_main\MuMuManager.exe",
    r"C:\Program Files\Netease\MuMuPlayerGlobal-12.0\shell\MuMuManager.exe",
]
_DLL_SUBPATHS = [
    ("nx_main", "sdk", "external_renderer_ipc.dll"),
    ("sdk", "external_renderer_ipc.dll"),
    ("shell", "sdk", "external_renderer_ipc.dll"),
]


def _find_manager_and_dll() -> tuple[str, str] | None:
    for manager in _MANAGER_CANDIDATES:
        if not os.path.exists(manager):
            continue
        install_root = os.path.dirname(os.path.dirname(manager))  # .../nx_main/.. -> Installationswurzel
        for parts in _DLL_SUBPATHS:
            candidate = os.path.join(install_root, *parts)
            if os.path.exists(candidate):
                return install_root, candidate
    return None


class MumuIpcCapture:
    def __init__(self, vm_index: int = 0, display_id: int = 0) -> None:
        found = _find_manager_and_dll()
        if found is None:
            raise RuntimeError("MuMuManager.exe/external_renderer_ipc.dll nicht gefunden")
        install_root, dll_path = found

        self._dll = ctypes.WinDLL(dll_path)
        self._dll.nemu_connect.argtypes = [ctypes.c_wchar_p, ctypes.c_int]
        self._dll.nemu_connect.restype = ctypes.c_int
        self._dll.nemu_disconnect.argtypes = [ctypes.c_int]
        self._dll.nemu_disconnect.restype = None
        self._dll.nemu_capture_display.argtypes = [
            ctypes.c_int, ctypes.c_uint, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_ubyte),
        ]
        self._dll.nemu_capture_display.restype = ctypes.c_int

        self.display_id = display_id
        self._handle = self._dll.nemu_connect(install_root, vm_index)
        if self._handle <= 0:
            raise RuntimeError(f"nemu_connect fehlgeschlagen (vm_index={vm_index})")

        self.width, self.height = self._query_size()
        self._buffer_size = self.width * self.height * 4
        self._pixels = (ctypes.c_ubyte * self._buffer_size)()

    def _query_size(self) -> tuple[int, int]:
        w, h = ctypes.c_int(0), ctypes.c_int(0)
        ret = self._dll.nemu_capture_display(self._handle, self.display_id, 0, ctypes.byref(w), ctypes.byref(h), None)
        if ret != 0 or w.value <= 0 or h.value <= 0:
            raise RuntimeError(f"nemu_capture_display(Groessenabfrage) fehlgeschlagen: ret={ret}")
        return w.value, h.value

    def grab(self) -> np.ndarray:
        """Returns a BGR image at the native resolution of the emulator display (scaling to
        FRAME_WIDTH/HEIGHT is done by the caller, like desktop_capture.DesktopCapture.grab()).
        """
        import cv2

        w, h = ctypes.c_int(self.width), ctypes.c_int(self.height)
        ret = self._dll.nemu_capture_display(
            self._handle, self.display_id, self._buffer_size, ctypes.byref(w), ctypes.byref(h), self._pixels
        )
        if ret != 0:
            raise RuntimeError(f"nemu_capture_display(Frame) fehlgeschlagen: ret={ret}")
        if w.value != self.width or h.value != self.height:
            # resolution changed (e.g. emulator window size): rebuild the buffer and retry once
            self.width, self.height = w.value, h.value
            self._buffer_size = self.width * self.height * 4
            self._pixels = (ctypes.c_ubyte * self._buffer_size)()
            return self.grab()

        arr = np.ctypeslib.as_array(self._pixels).reshape((self.height, self.width, 4))
        bgr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        return np.flipud(bgr)  # buffer is vertically flipped

    def close(self) -> None:
        try:
            self._dll.nemu_disconnect(self._handle)
        except Exception:
            pass
