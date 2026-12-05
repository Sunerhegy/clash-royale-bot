"""Read the REAL tower HP numbers (e.g. "1750") from the frame instead of estimating the bar fill level.
The game shows this number above/below every damaged tower, always at the same position relative to the tower
(see config.TOWER_HP_TEXT_ROIS), so fixed tight ROIs are used instead of a dynamic search. A wide search window
merged the number with the level badge next to it; a ROI that contains ONLY the number rules that out.

Runs in its own background thread (see start()), NOT in the decision loop: one easyocr call takes ~50-150 ms,
which would slow the loop noticeably with up to 6 towers per frame.
"""

from __future__ import annotations

import re
import threading
import time

import numpy as np

from . import config

_DIGIT_RE = re.compile(r"^\d{3,4}$")

# Seconds per tower read in the background thread; the 6 towers are read round-robin.
# A full pass over all six towers takes 6x this value.
#
# These numbers only feed the dashboard display. Game decisions use the bar fill level from TowerTracker
# (see learn.py: `game_state.tower_hp = tower_tracker.update(...)`; `tower_hp_absolute` only goes to
# write_status). 1.0 s meant six easyocr reads per second and bot on 4x upscaled crops, the largest cost after
# troop detection. Tower HP changes slowly, so one tower per second is enough.
REREAD_INTERVAL_SECONDS = 6.0

# no tower reaches 5-digit HP
_PLAUSIBLE_HP_RANGE = (300, 6000)
# With a tight ROI (only the number, no badge) correctly read text has high confidence throughout, so the
# threshold can be looser than with the earlier search window.
_MIN_OCR_CONFIDENCE = 0.5


from . import lastbremse


class TowerHPReader:
    def __init__(self) -> None:
        import easyocr  # lazy: expensive model load, only when actually needed

        # Deliberately CPU: GPU memory is taken by the emulator. The troop detector needs it more; this reader runs
        # in its own thread and may be slower.
        self._reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        self.absolute_hp: dict[str, float] = {}
        self.restzeit: int | None = None
        self._restzeit_stand: float = 0.0
        self._max_hp: dict[str, float] = {}
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = False

    def _read_number(self, frame: np.ndarray, roi: tuple[int, int, int, int]) -> int | None:
        import cv2

        x1, y1, x2, y2 = roi
        crop = frame[y1:y2, x1:x2]
        # Small ROIs (~65x18 px) gain a lot from upscaling before OCR; small digits are easily confused otherwise.
        # Cubic interpolation instead of pixel repetition, else the edges get too blocky.
        crop = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        try:
            results = self._reader.readtext(crop, allowlist="0123456789", detail=1)
        except Exception:
            return None

        candidates = []
        for _, text, conf in results:
            text = text.strip()
            if _DIGIT_RE.match(text) and conf >= _MIN_OCR_CONFIDENCE:
                value = int(text)
                if _PLAUSIBLE_HP_RANGE[0] <= value <= _PLAUSIBLE_HP_RANGE[1]:
                    candidates.append((conf, value))
        if not candidates:
            return None
        candidates.sort(reverse=True)
        return candidates[0][1]

    def _restzeit_lesen(self, frame) -> None:
        """Reads "remaining time: M:SS" top right.

        Runs in the same thread as the tower OCR because easyocr is loaded there anyway; a second model would
        only cost memory.
        """
        import cv2

        x1, y1, x2, y2 = config.RESTZEIT_ROI
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return
        crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        try:
            treffer = self._reader.readtext(crop, allowlist="0123456789:", detail=0)
        except Exception:  # noqa: BLE001
            return
        for text in treffer:
            text = text.strip().replace(" ", "")
            if ":" not in text:
                continue
            teile = text.split(":")
            if len(teile) != 2 or not all(t.isdigit() for t in teile):
                continue
            minuten, sekunden = int(teile[0]), int(teile[1])
            if minuten > 9 or sekunden > 59:
                continue
            with self._lock:
                self.restzeit = minuten * 60 + sekunden
                self._restzeit_stand = time.time()
            return

    def restzeit_sekunden(self, hoechstalter: float = 8.0):
        """Remaining time in seconds, or None if too old/unknown."""
        with self._lock:
            if not self._restzeit_stand or time.time() - self._restzeit_stand > hoechstalter:
                return None
            return self.restzeit

    def doppeltes_elixir(self) -> bool:
        rest = self.restzeit_sekunden()
        return rest is not None and rest <= config.DOPPELTES_ELIXIR_AB

    def _loop(self, get_frame, get_fill) -> None:
        slots = list(config.TOWER_HP_TEXT_ROIS.items())
        i = 0
        while not self._stop:
            slot, roi = slots[i % len(slots)]
            i += 1
            try:
                frame = get_frame()
                fill = get_fill(slot)
            except Exception:
                lastbremse.bremse(REREAD_INTERVAL_SECONDS, hoechstens=6.0)
                continue

            if frame is None or fill is None or fill <= 0.0:
                with self._lock:
                    self.absolute_hp.pop(slot, None)
                    self._max_hp.pop(slot, None)
                lastbremse.bremse(REREAD_INTERVAL_SECONDS / len(slots), hoechstens=2.0)
                continue

            # read the remaining time on every pass; it is a small crop and changes constantly
            self._restzeit_lesen(frame)

            value = self._read_number(frame, roi)
            if value is not None:
                with self._lock:
                    prev_max = self._max_hp.get(slot)
                    # Towers only lose HP: a value clearly above the last known maximum is an OCR error, not real HP gain.
                    if prev_max is None or value <= prev_max * 1.02:
                        self._max_hp[slot] = value / fill if fill > 0.05 else value
                        self.absolute_hp[slot] = float(value)
            elif slot in self._max_hp:
                with self._lock:
                    self.absolute_hp[slot] = round(self._max_hp[slot] * fill)

            lastbremse.bremse(REREAD_INTERVAL_SECONDS / len(slots), hoechstens=2.0)

    def start(self, get_frame, get_fill) -> None:
        """get_frame(): returns the newest frame (or None).
        get_fill(slot): returns the current bar fill for a tower slot (or None), e.g. from TowerTracker.hp.
        """
        if self._thread is not None:
            return
        self._stop = False
        self._thread = threading.Thread(target=self._loop, args=(get_frame, get_fill), daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop = True

    def get_all(self) -> dict[str, float]:
        with self._lock:
            return dict(self.absolute_hp)

    def reset(self) -> None:
        """At match start: old calibration invalid (new match, maybe other opponent/level)."""
        with self._lock:
            self.absolute_hp.clear()
            self._max_hp.clear()
