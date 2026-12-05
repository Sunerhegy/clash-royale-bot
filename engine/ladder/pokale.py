"""Reads the trophy count from the lobby screen.

Why: wins and losses in the logs say little, because a win brings sometimes 30 and sometimes 2 trophies.

Deliberately frugal:

  * Read ONLY on the lobby screen, where the number is right of the name (y=183..208, x=228..300).
  * OCR runs on the CPU. The GPU is used by the emulator profiles, and another consumer there once
    blocked the whole game loop.
  * The value is stored and re-read only every few minutes; it only changes after a match.
"""

from __future__ import annotations

import json
import os
import re
import time

import numpy as np

from . import config

# Measured on lobby screenshots. A first crop (y up to 208) cut off the bottom of the digits and
# recognition returned nothing.
POKAL_ROI = (225, 180, 305, 216)

SPEICHER = os.path.join("data", "dashboard", "pokale.json")

_leser = None


def _ocr():
    """easyocr, deliberately on the CPU - see module docstring."""
    global _leser
    if _leser is None:
        import easyocr
        _leser = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _leser


def lies_pokale(frame: np.ndarray) -> int | None:
    """Trophy count from a lobby frame. None if nothing plausible is there."""
    import cv2

    x1, y1, x2, y2 = POKAL_ROI
    aus = frame[y1:y2, x1:x2]
    if aus.size == 0:
        return None

    # upscale and greyscale: the digits are small on a dark background, recognition is much more reliable
    gross = cv2.resize(aus, (aus.shape[1] * 4, aus.shape[0] * 4),
                       interpolation=cv2.INTER_CUBIC)
    grau = cv2.cvtColor(gross, cv2.COLOR_BGR2GRAY)
    _, schwarzweiss = cv2.threshold(grau, 140, 255, cv2.THRESH_BINARY)

    try:
        treffer = _ocr().readtext(schwarzweiss, allowlist="0123456789")
    except Exception:  # noqa: BLE001 -- OCR is an extra, not required
        return None

    for _box, text, sicherheit in treffer:
        ziffern = re.sub(r"\D", "", text)
        if ziffern and sicherheit > 0.3:
            wert = int(ziffern)
            # plausible: between 0 and 10000, anything else is a misread
            if 0 <= wert <= 10000:
                return wert
    return None


# Trophy change on the result screen ("+30" / "-29" right of the trophy icon in the own name banner).
# The crop starts RIGHT of the icon; with the icon, recognition read it as an extra "2" (9/15 correct).
AENDERUNG_ROI = (424, 548, 466, 586)


def lies_aenderung(frame: np.ndarray, sieg: bool) -> int | None:
    """Trophy change from the result screen. None if nothing is readable.

    The bots continue via "play again" and rarely see the lobby, so the last trophy count could be an hour old.
    Without it the actual goal (trophies) is not measurable and a trophy floor is blind.

    Only the AMOUNT is read; the sign follows from win/loss (the minus sign was often missed). Measured on 15
    labelled live frames: 14/15 correct, the error was -1 instead of -4.
    """
    import cv2

    x1, y1, x2, y2 = AENDERUNG_ROI
    aus = frame[y1:y2, x1:x2]
    if aus.size == 0:
        return None
    gross = cv2.resize(aus, (aus.shape[1] * 4, aus.shape[0] * 4),
                       interpolation=cv2.INTER_CUBIC)
    try:
        for bild in (gross, cv2.cvtColor(gross, cv2.COLOR_BGR2GRAY)):
            text = "".join(t[1] for t in _ocr().readtext(bild, allowlist="0123456789"))
            treffer = re.search(r"\d{1,2}", text)
            if treffer:
                betrag = int(treffer.group(0))
                # more than 40 trophies per match do not exist: misread
                if betrag <= 40:
                    return betrag if sieg else -betrag
    except Exception:  # noqa: BLE001 -- OCR is an extra, not required
        return None
    return None


# ---------------------------------------------------------------------------
# VS SCREEN - the reliable trophy source
# ---------------------------------------------------------------------------
# Before every match the game shows both players with their trophies: enemy on top, us below. The lobby number is
# read during the count-up animation and was off by about 200 once.
VS_VORLAGE = "data/card_templates/bildschirme/vs_schild.png"
VS_SUCHBEREICH = (150, 300, 390, 560)  # x1, y1, x2, y2 around the VS badge
VS_EIGEN_ROI = (330, 795, 520, 855)
VS_GEGNER_ROI = (40, 315, 220, 370)
_vs_vorlage = None


def ist_vs_bildschirm(frame: np.ndarray) -> bool:
    """Blue VS badge in the centre? 1.00 on the VS screen, at most 0.32 on 272 other stored screens."""
    global _vs_vorlage
    import cv2
    if frame is None or frame.shape[0] < 560 or frame.shape[1] < 390:
        return False
    if _vs_vorlage is None:
        pfad = os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "runtime"), VS_VORLAGE)
        _vs_vorlage = cv2.imread(pfad)
        if _vs_vorlage is None:
            return False
    x1, y1, x2, y2 = VS_SUCHBEREICH
    r = cv2.matchTemplate(frame[y1:y2, x1:x2], _vs_vorlage, cv2.TM_CCOEFF_NORMED)
    return float(r.max()) >= 0.7


def _zahl(frame: np.ndarray, roi) -> int | None:
    x1, y1, x2, y2 = roi
    text = " ".join(_ocr().readtext(frame[y1:y2, x1:x2], detail=0))
    treffer = re.findall(r"\d{3,5}", text.replace(" ", ""))
    return int(treffer[0]) if treffer else None


# Matchmaking pairs players with similar trophies, live almost always within +-50. If the own reading is further
# from the enemy's than that, it is misread (e.g. "1646" read as "646", leading 1 missing).
VS_MAX_ABSTAND_ZUM_GEGNER = 400


def lies_vs(frame: np.ndarray) -> tuple[int | None, int | None]:
    """(own trophies, opponent trophies) from the VS screen.

    The own number is discarded (None) if it is implausibly far from the opponent's.
    """
    eigen, gegner = _zahl(frame, VS_EIGEN_ROI), _zahl(frame, VS_GEGNER_ROI)
    if eigen is not None and gegner is not None and abs(eigen - gegner) > VS_MAX_ABSTAND_ZUM_GEGNER:
        return None, gegner
    return eigen, gegner


def wertung_aus_vs(vorher: int | None, nachher: int | None) -> bool | None:
    """Win/loss from two consecutive VS screens.

    Fallback for matches whose result screen was not readable (e.g. an enemy emote covered the crown and (0, 0)
    was read). The VS screen before the next match shows the new count. More than 40 trophies per match do not
    exist, 0 (arena floor) says nothing; neither is scored.
    """
    if vorher is None or nachher is None:
        return None
    d = int(nachher) - int(vorher)
    if 1 <= d <= 40:
        return True
    if -40 <= d <= -1:
        return False
    return None


def speichern(slot: str, pokale: int) -> None:
    daten = laden()
    eintrag = daten.get(slot, {})
    vorher = eintrag.get("pokale")
    daten[slot] = {
        "pokale": pokale,
        "zeit": time.time(),
        "start": eintrag.get("start", pokale),
        "start_zeit": eintrag.get("start_zeit", time.time()),
    }
    if vorher is not None and vorher != pokale:
        verlauf = eintrag.get("verlauf", [])
        verlauf.append({"zeit": time.time(), "pokale": pokale})
        daten[slot]["verlauf"] = verlauf[-200:]
    else:
        daten[slot]["verlauf"] = eintrag.get("verlauf", [])

    os.makedirs(os.path.dirname(SPEICHER), exist_ok=True)
    tmp = SPEICHER + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(daten, f, ensure_ascii=False, indent=1)
    os.replace(tmp, SPEICHER)


def laden() -> dict:
    if not os.path.exists(SPEICHER):
        return {}
    try:
        with open(SPEICHER, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
