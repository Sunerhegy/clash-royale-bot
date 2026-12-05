"""Tap through the lucky chest after a match quickly.

After war matches a lucky chest appears (stars on top, question-mark coins below, blue/orange/purple/rainbow
background). Unhandled, the ladder bot treated it as unknown and pressed back/X for ~60 s. The chest looks the
same in every colour -> greyscale template match at several scales.
Measured (540x960): 21 chest frames 0.52-0.78, 1500 other frames (lobby, match, result, cards) at most 0.38.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

VORLAGE = Path(__file__).resolve().parents[1] / "runtime" / "data" / "card_templates" / "glueckstruhe.png"
SCHWELLE = 0.48
GROESSEN = (0.8, 0.9, 1.0, 1.1, 1.25)
TIPP = (270, 520)  # chest (slightly below centre) - on the chest screen this closes/confirms nothing
TIPP_ABSTAND_S = 0.25
_vorlagen: list | None = None


def _laden() -> list:
    global _vorlagen
    if _vorlagen is None:
        v = cv2.imread(str(VORLAGE), cv2.IMREAD_GRAYSCALE)
        _vorlagen = [] if v is None else [cv2.resize(v, None, fx=g, fy=g) for g in GROESSEN]
    return _vorlagen


def wert(bild: np.ndarray) -> float:
    """Best template score of the chest in the image (0..1); 0 without template/image."""
    if bild is None or not _laden():
        return 0.0
    if bild.shape[:2] != (960, 540):
        bild = cv2.resize(bild, (540, 960))
    grau = cv2.cvtColor(bild[200:760], cv2.COLOR_BGR2GRAY) if bild.ndim == 3 else bild[200:760]
    best = 0.0
    for t in _vorlagen:
        if t.shape[0] < grau.shape[0] and t.shape[1] < grau.shape[1]:
            best = max(best, float(cv2.matchTemplate(grau, t, cv2.TM_CCOEFF_NORMED).max()))
    return best


def ist_glueckstruhe(bild: np.ndarray) -> bool:
    try:
        return wert(bild) >= SCHWELLE
    except Exception:  # noqa: BLE001 -- recognition must never stop the game loop
        return False
