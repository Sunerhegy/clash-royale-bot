"""Elixir number inside the drop via digit templates (easyOCR mostly failed to read it).
White digit (S<70, V>200) in the crop [885:935, 392:450], components left->right,
nearest template (16x24). Uncertain -> None (the bot then uses the estimated cap).
"""
import os
import cv2
import numpy as np

_DATEI = os.path.join(os.path.dirname(__file__), "..", "..", "runtime", "data", "merge", "elix_tpl.npz")
_d = np.load(_DATEI)
_TPL = _d["tpl"].astype(np.int16)
_LAB = _d["lab"]


def elixier(bild):
    c = bild[885:935, 392:450]
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 1] < 70) & (hsv[..., 2] > 200)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    teile = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        # 1-2 px wide strokes (drop edge at the crop border, area 23-25) are not a digit;
        # without this the read flipped to None on 1 px of rounding
        if h < 14 or a < 25 or w <= 2:
            continue
        if h > 34 or w > 26:
            return None
        t = cv2.resize(((lab[y:y + h, x:x + w] == i) * 255).astype(np.uint8), (16, 24)).astype(np.int16)
        d = np.mean(np.abs(_TPL - t), axis=(1, 2))
        k = int(np.argmin(d))
        if d[k] > 40:
            return None
        teile.append((x, int(_LAB[k])))
    if not teile or len(teile) > 2:
        return None
    teile.sort()
    return int("".join(str(z) for _, z in teile))
