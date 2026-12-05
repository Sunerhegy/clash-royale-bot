"""Read the place (1-4) from the merge result screen: the own row is yellow."""
from __future__ import annotations
import cv2
import numpy as np

ZEILEN_Y = (282, 410, 537, 664)  # centre of the 4 player rows (540x960)


def platz(bild) -> int | None:
    werte = []
    for y in ZEILEN_Y:
        r = bild[y + 28:y + 40, 270:440].astype(int)
        b, g, rr = r[..., 0], r[..., 1], r[..., 2]
        werte.append(((rr > 200) & (g > 150) & (b < 90)).mean())
    i = int(np.argmax(werte))
    if werte[i] > 0.3:
        return i + 1
    return None


_ocr = None


def _anteil(bild, y1, y2, x1, x2, gold: bool) -> float:
    r = bild[y1:y2, x1:x2].astype(int)
    b, g, rr = r[..., 0], r[..., 1], r[..., 2]
    if gold:
        return float(((rr > 200) & (g > 120) & (g < 210) & (b < 90)).mean())
    return float(((rr > 170) & (g > 190) & (b > 210)).mean())


def platz_lorbeer(bild) -> int | None:
    """Erste Ergebnisseite: grosse Ziffer im Lorbeerkranz. Platz 1/2 stehen oben
    (Ziffer gold bzw. silber, darunter +Pokale), Platz 3/4 weiter unten."""
    if _anteil(bild, 180, 320, 235, 305, True) > 0.15 or _anteil(bild, 300, 440, 235, 305, True) > 0.15:  # wreath lower (animation)
        return 1
    if _anteil(bild, 180, 320, 235, 305, False) > 0.15 or _anteil(bild, 220, 340, 235, 305, False) > 0.2 or _anteil(bild, 340, 460, 235, 305, False) > 0.15:  # silver lower (animation)
        return 2
    global _ocr
    if _ocr is None:
        import easyocr
        _ocr = easyocr.Reader(["en"], gpu=False, verbose=False)
    t = "".join(_ocr.readtext(bild[150:500, 190:350], detail=0, allowlist="1234"))
    # image mid-swipe: read the trophy gain (+30 = place 1, +15 = place 2)
    z = "".join(_ocr.readtext(bild[380:430, 0:540], detail=0, allowlist="+0123456789"))
    # Place 1 is gold and stands out on top. A "1" from OCR without gold was twice the purple "4" with "-0"
    # (start in the middle of a game) -> only trust it with "+30".
    if t == "1" and z != "+30":
        return None
    if len(t) == 1:
        return int(t)
    return {"+30": 1, "+15": 2}.get(z)


if __name__ == "__main__":
    import os, sys, glob
    d = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "runtime", "data", "merge", "bilder")
    for p in sorted(glob.glob(os.path.join(d, f"p*_{sys.argv[1] if len(sys.argv) > 1 else ''}*_ergebnis.png"))):
        b = cv2.imread(p)
        print(os.path.basename(p), platz(b) or platz_lorbeer(b))
