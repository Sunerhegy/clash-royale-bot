"""Read the trait bar on the left edge of the board.
Icons from the bottom (y=715) every 37.5 px upwards. Icon shape = bright pixels in the crop
[y-15:y+11, 22:48] without the blue background, compared with shape templates (mean deviation).
Grey icons = inactive (mostly 1/2), coloured = active. Result: {trait: True/False (active)}.
Over 105 games: 1 active trait avg place 2.85 / 2 active 2.52 / 3 active 2.31.
"""
import os
import cv2
import numpy as np

_d = np.load(os.path.join(os.path.dirname(__file__), "..", "..", "runtime", "data", "merge", "eig_tpl.npz"))
_TPL = _d["tpl"]
_LAB = _d["lab"]
_yy, _xx = np.mgrid[0:26, 0:26]
_KREIS = (((_xx - 13) ** 2 + (_yy - 13) ** 2) <= 11 ** 2).astype(np.float32)  # symbol circle only (the wall on the right interfered)


def eigenschaften(bild):
    aus = {}
    for k in range(7):
        y = int(715 - 37.5 * k)
        if y - 17 < 0:
            break
        if cv2.cvtColor(bild[y - 17:y + 15, 16:52], cv2.COLOR_BGR2GRAY).std() < 20:
            continue
        c = bild[y - 15:y + 11, 22:48]
        h = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
        m = ((h[..., 2] > 150) & ((h[..., 1] < 90) | (h[..., 0] < 95) | (h[..., 0] > 135))).astype(np.float32) * _KREIS
        if m.mean() < 0.06 or m.mean() > 0.5:
            continue
        d = np.abs(_TPL - m).mean(axis=(1, 2))
        i = int(np.argmin(d))
        if d[i] > 0.12:
            continue
        farbig = float(((h[..., 1] > 110) & (h[..., 2] > 150) & ((h[..., 0] < 95) | (h[..., 0] > 135))).mean()) > 0.08
        e = str(_LAB[i])
        aus[e] = aus.get(e, False) or farbig
    return aus
