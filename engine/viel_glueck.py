""""Good luck" at match start, merge mode (art "mt") and ladder/war battle (art "cr").

Flow: tap the chat button, find the text "Viel Glück" in the emote panel, tap it.
- First search per art via OCR (easyocr, once, released afterwards). Crop and position are stored
  (runtime/data/viel_glueck/<art>.png + .json, shared by all accounts); after that only template matching.
- Nothing found: close the chat panel, save the frame, log line. Never plays on with the panel open.
- The first sends per art save a proof frame after the tap (beleg_<art>_*.png).
Coordinates in the 540x960 grid of the frames (MTGeraet.foto / AdbController.screenshot).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

AN = True
KNOPF = {"mt": (93, 858), "cr": (52, 818)}  # speech bubble bottom left (merge and ladder)
SUCHBEREICH_Y = 250  # emote panel opens from the bottom
VORLAGE_SCHWELLE = 0.80
KNOPF_SCHWELLE = 0.70  # chat button visible? match frame 0.97-1.0, card reveal 0.33
KNOPF_RAND = 50                                  # Suchfenster um KNOPF
BELEGE = 3
ORDNER = Path(__file__).resolve().parents[1] / "runtime" / "data" / "viel_glueck"
_OCR = None


def _ocr():
    global _OCR
    if _OCR is None:
        import easyocr
        _OCR = easyocr.Reader(["de"], gpu=False, verbose=False)
    return _OCR


def _ist_glueck(text: str) -> bool:
    t = text.lower().replace("ü", "u").replace("ue", "u")
    return "gluck" in t or "glck" in t or t.startswith("viel g")


def _ocr_suchen(bild: np.ndarray):
    """-> (centre x, y, box x1, y1, x2, y2) of the good-luck text or None."""
    global _OCR
    try:
        teil = bild[SUCHBEREICH_Y:]
        treffer = _ocr().readtext(teil)
    finally:
        _OCR = None  # do not keep ~0.5 GB around
    for kasten, text, sicher in treffer:
        if _ist_glueck(text) and sicher > 0.2:
            xs = [p[0] for p in kasten]
            ys = [p[1] + SUCHBEREICH_Y for p in kasten]
            x1, y1, x2, y2 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
            return (x1 + x2) // 2, (y1 + y2) // 2, x1, y1, x2, y2
    return None


def _vorlage_suchen(art: str, bild: np.ndarray):
    p, j = ORDNER / f"{art}.png", ORDNER / f"{art}.json"
    if not (p.exists() and j.exists()):
        return None
    vorlage = cv2.imread(str(p))
    info = json.loads(j.read_text(encoding="utf-8"))
    if vorlage is None:
        return None
    teil = bild[SUCHBEREICH_Y:]
    if teil.shape[0] < vorlage.shape[0] or teil.shape[1] < vorlage.shape[1]:
        return None
    erg = cv2.matchTemplate(teil, vorlage, cv2.TM_CCOEFF_NORMED)
    _, wert, _, (x, y) = cv2.minMaxLoc(erg)
    if wert < VORLAGE_SCHWELLE:
        return None
    dx, dy = info.get("tipp_versatz", [vorlage.shape[1] // 2, vorlage.shape[0] // 2])
    return x + dx, y + SUCHBEREICH_Y + dy, round(float(wert), 2)


def _merken(art: str, bild: np.ndarray, fund) -> None:
    mx, my, x1, y1, x2, y2 = fund
    rx1, ry1 = max(0, x1 - 6), max(SUCHBEREICH_Y, y1 - 6)
    rx2, ry2 = min(bild.shape[1], x2 + 6), min(bild.shape[0], y2 + 6)
    ORDNER.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(ORDNER / f"{art}.png"), bild[ry1:ry2, rx1:rx2])
    (ORDNER / f"{art}.json").write_text(json.dumps(
        {"zeit": time.strftime("%Y-%m-%d %H:%M:%S"), "tipp": [mx, my], "tipp_versatz": [mx - rx1, my - ry1],
         "kasten": [x1, y1, x2, y2]}, ensure_ascii=False), encoding="utf-8")


def _knopf_fenster(art: str, bild: np.ndarray):
    kx, ky = KNOPF[art]
    x1, y1 = max(0, kx - KNOPF_RAND), max(0, ky - KNOPF_RAND)
    return cv2.cvtColor(bild[y1:ky + KNOPF_RAND, x1:kx + KNOPF_RAND], cv2.COLOR_BGR2GRAY)


def _knopf_wert(art: str, bild: np.ndarray):
    """Chat button match 0..1, None without a stored template (card reveal used to count as match start)."""
    vorlage = cv2.imread(str(ORDNER / f"knopf_{art}.png"), cv2.IMREAD_GRAYSCALE)
    if vorlage is None or bild is None:
        return None
    fenster = _knopf_fenster(art, bild)
    if fenster.shape[0] < vorlage.shape[0] or fenster.shape[1] < vorlage.shape[1]:
        return None
    return float(cv2.matchTemplate(fenster, vorlage, cv2.TM_CCOEFF_NORMED).max())


def _knopf_merken(art: str, bild: np.ndarray) -> None:
    """After the first real send: save the button from the previous capture as a template (bubble 62x50)."""
    kx, ky = KNOPF[art]
    p = ORDNER / f"knopf_{art}.png"
    if not p.exists() and bild is not None:
        cv2.imwrite(str(p), bild[ky - 23:ky + 27, kx - 30:kx + 32])


def _sichern(name: str, bild) -> None:
    try:
        ORDNER.mkdir(parents=True, exist_ok=True)
        if bild is not None:
            cv2.imwrite(str(ORDNER / f"{name}_{time.strftime('%m%d_%H%M%S')}.png"), bild)
    except Exception:  # noqa: BLE001 -- evidence only
        pass


def senden(art: str, tippe, foto, log=print) -> bool:
    """Open chat, send "good luck". tippe(x, y), foto() -> BGR 540x960. Errors never block the game."""
    if not AN or art not in KNOPF:
        return False
    t0 = time.time()
    kx, ky = KNOPF[art]
    try:
        vorher = foto()
        knopf = _knopf_wert(art, vorher)
        if knopf is not None and knopf < KNOPF_SCHWELLE:
            log(f"VIEL-GLUECK: kein Chat-Knopf zu sehen ({knopf:.2f}) – kein Spielbild, nichts getippt")
            return False
        tippe(kx, ky)
        time.sleep(0.7)
        bild = foto()
        fund = _vorlage_suchen(art, bild)
        quelle = f"Vorlage {fund[2]}" if fund else ""
        if fund is None:
            o = _ocr_suchen(bild)
            if o is not None:
                _merken(art, bild, o)
                fund, quelle = (o[0], o[1]), "Texterkennung (neu gemerkt)"
        if fund is None:
            _sichern(f"{art}_nicht_gefunden", bild)
            tippe(kx, ky)  # close the panel
            log(f"VIEL-GLUECK: Text nicht gefunden – Chat-Feld wieder zu, Bild gesichert ({time.time() - t0:.1f}s)")
            return False
        tippe(int(fund[0]), int(fund[1]))
        if knopf is None:
            _knopf_merken(art, vorher)
        n = len(list(ORDNER.glob(f"beleg_{art}_*.png")))
        if n < BELEGE:
            time.sleep(0.5)
            _sichern(f"beleg_{art}", foto())
        log(f"VIEL-GLUECK gesendet ({quelle}, Tipp {int(fund[0])},{int(fund[1])}, {time.time() - t0:.1f}s)")
        return True
    except Exception as ex:  # noqa: BLE001
        log(f"VIEL-GLUECK fehlgeschlagen: {ex}")
        return False
