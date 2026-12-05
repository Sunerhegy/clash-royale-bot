"""Fast frame source WITHOUT ADB: captures the MuMu Player window directly from the Windows desktop instead of
`adb screencap`.

adb screencap needs ~250-300 ms per frame. This path reads the window from the Windows graphics system
(GDI BitBlt via `mss`) in ~1-3 ms. ADB is still used for taps/swipes.

Uses `mss` (GDI) instead of `dxcam` (DXGI desktop duplication): dxcam is slightly faster but crashed natively in
the COM cleanup (comtypes __del__, not catchable as a Python exception) on a "desktop duplication access loss"
(overlay, UAC prompt, minimised window). `mss` does not have this failure class.

Returns frames in the same 540x960 coordinate system as AdbController.screenshot(), so all ROIs and calibrations
in config.py stay valid.
"""

from __future__ import annotations

import numpy as np

from . import config

# Window title/class of the actual game content window (not the MuMuPlayer toolbar),
# found via win32gui EnumWindows. Calibrated on a MuMu Player 12 setup.
_WINDOW_TITLE_HINTS = ("android device",)

# Share of the window border that is NOT game content (title/tab bar on top, thin frame at the sides/bottom),
# as a fraction of the window size instead of fixed pixels so small window size changes do not matter.
# Calibrated on a 778x1395 window.
_CROP_TOP_FRAC = 40 / 1395
_CROP_BOTTOM_FRAC = 4 / 1395
_CROP_LEFT_FRAC = 9 / 778
_CROP_RIGHT_FRAC = 11 / 778


def _find_window(win32gui, exact_title: str | None = None) -> int | None:
    """Find the window. Without `exact_title`: the first one whose title matches the hint.

    WITH `exact_title` (lower case, exact compare): exactly this window. Needed for multi-profile setups: the MuMu
    app cloner gives every profile its own window whose title carries the clone name ("#N1 <app> - Android
    Device"). A suffix/prefix match would be wrong, because "<app> - Android Device" is a suffix of
    "#N2 <app> - Android Device" and a fuzzy hit would pick the wrong profile.
    """
    found = []

    def _cb(hwnd, results):
        if not win32gui.IsWindowVisible(hwnd):
            return
        title = win32gui.GetWindowText(hwnd).lower()
        if exact_title is not None:
            if title == exact_title:
                results.append(hwnd)
        elif any(hint in title for hint in _WINDOW_TITLE_HINTS):
            results.append(hwnd)

    win32gui.EnumWindows(_cb, found)
    if exact_title is not None and len(found) > 1:
        # Two windows with the same title: fail instead of guessing.
        # A wrongly matched window means a bot reads another account's game and taps blindly on its own.
        return None
    return found[0] if found else None


class DesktopCapture:
    """Not thread-safe for parallel grab() calls; like AdbController, use from one loop thread only."""

    def __init__(self, exact_title: str | None = None) -> None:
        import mss
        import win32gui

        self._win32gui = win32gui
        self._sct = mss.mss()
        # lower-case once here so every grab() only compares
        self._exact_title = exact_title.lower() if exact_title else None
        hwnd = _find_window(win32gui, self._exact_title)
        self.available = hwnd is not None

    def grab(self) -> np.ndarray:
        """Returns a BGR image of FRAME_WIDTH x FRAME_HEIGHT (like AdbController.screenshot()). Raises RuntimeError
        on errors; the caller handles it like ADB screenshot errors.
        """
        import cv2

        hwnd = _find_window(self._win32gui, self._exact_title)
        if hwnd is None:
            if self._exact_title:
                raise RuntimeError(
                    f"Kein eindeutiges Fenster mit Titel {self._exact_title!r} gefunden "
                    f"(geschlossen, umbenannt oder doppelt vorhanden)"
                )
            raise RuntimeError("MuMu-Player-Fenster nicht gefunden (geschlossen?)")
        if self._win32gui.IsIconic(hwnd):
            # A minimised window is no longer rendered by the compositor; GDI/DXGI capture nothing useful (empty or
            # black image, with dxcam even a crash, see module docstring). Fail clearly instead of returning garbage;
            # the caller falls back to ADB.
            raise RuntimeError("MuMu-Player-Fenster ist minimiert -- bitte sichtbar lassen")

        x1, y1, x2, y2 = self._win32gui.GetWindowRect(hwnd)
        if x2 <= x1 or y2 <= y1:
            raise RuntimeError(f"MuMu-Player-Fenster hat ungueltige Groesse: {(x1, y1, x2, y2)}")

        raw = self._sct.grab({"left": x1, "top": y1, "width": x2 - x1, "height": y2 - y1})
        window = np.array(raw)  # BGRA

        wh, ww = window.shape[:2]
        ct, cb = int(wh * _CROP_TOP_FRAC), int(wh * _CROP_BOTTOM_FRAC)
        cl, cr = int(ww * _CROP_LEFT_FRAC), int(ww * _CROP_RIGHT_FRAC)
        content = window[ct:wh - cb, cl:ww - cr]
        if content.size == 0:
            raise RuntimeError("Desktop-Capture: leerer Bildausschnitt (Fenster zu klein/verdeckt?)")

        resized = cv2.resize(content, (config.FRAME_WIDTH, config.FRAME_HEIGHT))
        return cv2.cvtColor(resized, cv2.COLOR_BGRA2BGR)

    def close(self) -> None:
        try:
            self._sct.close()
        except Exception:
            pass
