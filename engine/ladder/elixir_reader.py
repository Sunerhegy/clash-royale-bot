"""Reads the elixir level from the share of pink pixels in the elixir bar: no OCR, no extra Tesseract install,
robust against the digit display (which can look different per language/skin).
"""

from __future__ import annotations

import cv2
import numpy as np

from . import config

# HSV range for the pink/magenta elixir bar. Adjust if needed (see __main__ below).
ELIXIR_HSV_LOW = np.array([140, 80, 120])
ELIXIR_HSV_HIGH = np.array([170, 255, 255])

MAX_ELIXIR = 10


def read_elixir(frame: np.ndarray) -> float:
    x1, y1, x2, y2 = config.ELIXIR_BAR_ROI
    bar = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, ELIXIR_HSV_LOW, ELIXIR_HSV_HIGH)

    # fill level over columns: share of columns with enough pink pixels
    col_has_fill = mask.sum(axis=0) > (mask.shape[0] * 0.3 * 255)
    fill_ratio = col_has_fill.sum() / max(mask.shape[1], 1)
    return round(fill_ratio * MAX_ELIXIR * 2) / 2  # round to 0.5 steps


if __name__ == "__main__":
    # Tests elixir detection and shows the colour mask:
    # python -m engine.ladder.elixir_reader data/raw_frames/match_calibration.png
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/raw_frames/match_calibration.png"
    frame = cv2.imread(path)
    elixir = read_elixir(frame)
    print(f"Erkannter Elixir-Wert: {elixir}")

    x1, y1, x2, y2 = config.ELIXIR_BAR_ROI
    bar = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, ELIXIR_HSV_LOW, ELIXIR_HSV_HIGH)
    cv2.imwrite("data/raw_frames/elixir_mask_debug.png", mask)
    print("Debug-Maske gespeichert: data/raw_frames/elixir_mask_debug.png")
