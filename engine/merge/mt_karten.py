"""Recognise shop cards by template (face crop like MTBot.karte).
Templates clustered from 3258 round-end frames, names assigned via the info panel (sell).
Greyscale, zero-mean normalised -> correlation; below 0.7 -> None.
"""
import os
import cv2
import numpy as np

_d = np.load(os.path.join(os.path.dirname(__file__), "..", "..", "runtime", "data", "merge", "karten_tpl.npz"))
_TPL = _d["tpl"]
_LAB = _d["lab"]
LADEN_X = (168, 258, 350)


def karte_name(bild, i, schwelle=0.7):
    x = LADEN_X[i]
    g = cv2.cvtColor(bild[852:905, x - 28:x + 28], cv2.COLOR_BGR2GRAY).astype(np.float32)
    if g.std() < 12:
        return None
    v = (g - g.mean()) / g.std()
    r = (_TPL * v).mean(axis=(1, 2))
    k = int(np.argmax(r))
    return str(_LAB[k]) if r[k] >= schwelle else None
