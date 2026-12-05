"""Read card levels from the battle deck screen.

Levels change with every upgrade, so a hand-kept list in config goes stale. The deck screen shows "Level N"
under each of the eight cards and a progress bar "owned/needed" below it.

Measured on 24 cards with known level:
  * easyocr on the upscaled original: 22 of 24 (both errors a 7 read as 1). Colour filters made it worse
    (11 of 24) because the font colour depends on rarity.
  * The bar denominator ("39/50" -> 50) was read correctly in all 24 cases by majority vote.

So several crops and scales vote, and a read 1 only counts if the bar asks for 2 cards (a card at its start
level always needs exactly 2 for the next level).

If a level cannot be read reliably, None is returned and the previous value stays. No guessing.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections import Counter
from itertools import permutations

import numpy as np

# Card fields on the battle deck screen (540x960), measured on screenshots. Row = card image down to the
# bottom of the badge.
SPALTEN = ((18, 135), (148, 265), (278, 395), (408, 525))
REIHEN = ((240, 385), (450, 595))
BILDGROESSE = (960, 540)

# Start level per rarity (uniform 1-16 since the level change): common 1, rare 3, epic 6, each with
# "x/2" in the bar.
MINDESTLEVEL = {"Common": 1, "Rare": 3, "Epic": 6, "Legendary": 9, "Champion": 11}
HOECHSTLEVEL = 16

# Cards needed for the next level: ONLY what was seen on own screenshots. No table from memory:
# if a pair is missing, it is not checked.
BEOBACHTETE_NENNER = {
    ("Common", 1): 2, ("Common", 2): 4, ("Common", 3): 10, ("Common", 5): 50,
    ("Common", 6): 100, ("Common", 7): 200, ("Common", 8): 400,
    ("Common", 10): 1000,
    ("Rare", 3): 2, ("Rare", 5): 10, ("Rare", 6): 20, ("Rare", 7): 50,
    ("Rare", 8): 100, ("Rare", 9): 200, ("Rare", 10): 300,
    ("Epic", 6): 2,
}

# From this template score a card field counts as recognised. Measured: correct cards 0.57-0.92,
# other cards at most 0.32.
VORLAGE_SCHWELLE = 0.45

# voting: three crops x three scales for the level, two x two for the bar (measured, see above)
_LEVEL_AUSSCHNITTE = ((36, 10), (38, 8), (34, 12))
_LEVEL_FAKTOREN = (3, 4, 5)
_BALKEN_AUSSCHNITTE = ((4, 26), (2, 28))
_BALKEN_FAKTOREN = (3, 4)

SPEICHER = os.path.join("data", "kartenlevel.json")


def feld(i: int) -> tuple[int, int, int, int]:
    """(x1, y1, x2, y2) des Kartenfelds i (0-7, zeilenweise)."""
    (y1, y2), (x1, x2) = REIHEN[i // 4], SPALTEN[i % 4]
    return x1, y1, x2, y2


def _ocr():
    from .pokale import _ocr as leser  # the same CPU reader as for trophies
    return leser()


def _gross(bild, faktor):
    import cv2
    return cv2.resize(bild, (bild.shape[1] * faktor, bild.shape[0] * faktor),
                      interpolation=cv2.INTER_CUBIC)


def level_stimmen(frame, i: int, ocr=None) -> Counter:
    """All readings of "level N" for field i."""
    ocr = ocr or _ocr()
    x1, _y1, x2, y2 = feld(i)
    stimmen: Counter = Counter()
    for oben, unten in _LEVEL_AUSSCHNITTE:
        schild = frame[y2 - oben:y2 - unten, x1 + 8:x2 - 8]
        for faktor in _LEVEL_FAKTOREN:
            text = " ".join(t[1] for t in ocr.readtext(
                _gross(schild, faktor), allowlist="Level0123456789 "))
            treffer = re.search(r"(\d{1,2})\s*$", text.strip())
            if treffer:
                stimmen[int(treffer.group(1))] += 1
    return stimmen


def lies_nenner(frame, i: int, ocr=None) -> int | None:
    """Cards needed according to the progress bar ("39/50" -> 50)."""
    ocr = ocr or _ocr()
    x1, _y1, x2, y2 = feld(i)
    stimmen: Counter = Counter()
    for oben, unten in _BALKEN_AUSSCHNITTE:
        balken = frame[y2 + oben:y2 + unten, x1 + 20:x2 - 4]
        for faktor in _BALKEN_FAKTOREN:
            text = "".join(t[1] for t in ocr.readtext(
                _gross(balken, faktor), allowlist="0123456789/"))
            treffer = re.search(r"/(\d+)$", text)
            if treffer:
                stimmen[int(treffer.group(1))] += 1
    if not stimmen:
        return None
    wert, anzahl = stimmen.most_common(1)[0]
    return wert if anzahl * 2 > sum(stimmen.values()) else None


def entscheide_level(stimmen, nenner: int | None,
                     seltenheit: str | None = None) -> int | None:
    """Make ONE level from the readings, or None if not sure.

    1. A read 1 is a 7 if the bar does not ask for 2 (the only observed confusion).
    2. Below the rarity's start level and above 16 is impossible.
    3. Where the pair (rarity, level) has been observed, the bar decides.
    4. Otherwise a clear majority is needed.
    """
    kandidaten: Counter = Counter()
    for wert, anzahl in dict(stimmen).items():
        if wert is None:
            continue
        if wert == 1 and nenner is not None and nenner != 2:
            wert = 7
        if not 1 <= wert <= HOECHSTLEVEL:
            continue
        if seltenheit in MINDESTLEVEL and wert < MINDESTLEVEL[seltenheit]:
            continue
        kandidaten[wert] += anzahl
    if not kandidaten:
        return None

    if nenner is not None and seltenheit:
        passend = {w: a for w, a in kandidaten.items()
                   if BEOBACHTETE_NENNER.get((seltenheit, w)) == nenner}
        if passend:
            return max(passend, key=passend.get)
        kandidaten = Counter({w: a for w, a in kandidaten.items()
                              if (seltenheit, w) not in BEOBACHTETE_NENNER})
        if not kandidaten:
            return None

    wert, anzahl = kandidaten.most_common(1)[0]
    return wert if anzahl * 2 > sum(kandidaten.values()) else None


def orangenes_schild(frame, i: int) -> bool:
    """Rare cards have an orange level badge, common ones a dark one."""
    import cv2
    x1, _y1, x2, y2 = feld(i)
    schild = cv2.cvtColor(frame[y2 - 30:y2 - 8, x1 + 6:x2 - 6], cv2.COLOR_BGR2HSV)
    h, s, v = schild[:, :, 0], schild[:, :, 1], schild[:, :, 2]
    anteil = float(((h >= 8) & (h <= 22) & (s > 170) & (v > 150)).mean())
    return anteil > 0.15


def seltenheit_von(karte: str) -> str | None:
    from . import kartendaten
    eintrag = kartendaten.karte(karte) or {}
    return eintrag.get("seltenheit")


def _passt(karte: str, orange: bool, level: int | None, nenner: int | None) -> bool:
    """Can this card (without template) be in a field with these features?"""
    seltenheit = seltenheit_von(karte)
    if seltenheit is None:
        return True
    if orange != (seltenheit == "Rare"):
        return False
    if level is not None and level < MINDESTLEVEL.get(seltenheit, 1):
        return False
    if (level is not None and nenner is not None
            and (seltenheit, level) in BEOBACHTETE_NENNER
            and BEOBACHTETE_NENNER[(seltenheit, level)] != nenner):
        return False
    return True


def karten_zuordnen(frame, deck, recognizer, orange=None, level=None,
                    nenner=None) -> list[str | None]:
    """Which card is in which field?

    Cards with a template image are matched by image comparison (jointly, as in hand recognition). The other
    fields get the remaining deck cards, assigned only if rarity, start level and bar allow exactly ONE
    distribution. Otherwise None: better look again than guess.
    """
    from .card_recognition import _beste_zuordnung

    orange = orange if orange is not None else [orangenes_schild(frame, i) for i in range(8)]
    level = level if level is not None else [None] * 8
    nenner = nenner if nenner is not None else [None] * 8
    deck = list(deck)
    mit_vorlage = {k for k in deck if k in recognizer.templates}

    scores = []
    for i in range(8):
        x1, y1, x2, y2 = feld(i)
        werte = recognizer._slot_scores(frame[y1 + 5:y2 - 40, x1 + 5:x2 - 5], mit_vorlage) \
            if mit_vorlage else {}
        werte = {k: v for k, v in werte.items() if k in mit_vorlage}
        werte[f"_leer{i}"] = VORLAGE_SCHWELLE  # "no known card here"
        scores.append(werte)
    zuordnung = [None if (z is None or z.startswith("_leer")) else z
                 for z in _beste_zuordnung(scores)]

    freie_felder = [i for i in range(8) if zuordnung[i] is None]
    uebrige = [k for k in deck if k not in zuordnung]
    if freie_felder and len(uebrige) == len(freie_felder):
        moeglich = [p for p in permutations(uebrige)
                    if all(_passt(k, orange[i], level[i], nenner[i])
                           for k, i in zip(p, freie_felder))]
        if len(moeglich) == 1:
            for k, i in zip(moeglich[0], freie_felder):
                zuordnung[i] = k
    return zuordnung


def ist_deckbildschirm(frame, deck, recognizer, mindestens: int = 4) -> bool:
    """A battle deck screen: right size and enough known cards in the fixed fields."""
    if frame is None or tuple(frame.shape[:2]) != BILDGROESSE:
        return False
    bekannt = sum(1 for z in karten_zuordnen(frame, deck, recognizer,
                                             orange=[False] * 8)
                  if z and z in recognizer.templates)
    return bekannt >= mindestens


def lies_deck(frame, deck, recognizer, ocr=None) -> list[dict]:
    """Alle acht Felder: Karte, Level, Balken, Schildfarbe, Rohstimmen."""
    ocr = ocr or _ocr()
    stimmen = [level_stimmen(frame, i, ocr) for i in range(8)]
    nenner = [lies_nenner(frame, i, ocr) for i in range(8)]
    orange = [orangenes_schild(frame, i) for i in range(8)]
    vorlaeufig = [entscheide_level(stimmen[i], nenner[i]) for i in range(8)]
    karten = karten_zuordnen(frame, deck, recognizer, orange, vorlaeufig, nenner)
    ergebnis = []
    for i in range(8):
        seltenheit = seltenheit_von(karten[i]) if karten[i] else None
        ergebnis.append({
            "feld": i,
            "karte": karten[i],
            "level": entscheide_level(stimmen[i], nenner[i], seltenheit),
            "nenner": nenner[i],
            "orange": orange[i],
            "stimmen": dict(stimmen[i]),
            "vorlage": bool(karten[i] and karten[i] in recognizer.templates),
        })
    return ergebnis


def laden(pfad: str = SPEICHER) -> dict:
    if not os.path.exists(pfad):
        return {}
    try:
        with open(pfad, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def speichern(konto: str, ergebnis: list[dict], quelle: str = "",
              pfad: str = SPEICHER) -> dict:
    """Store levels of this account that were read for sure. Uncertain fields keep the old value."""
    daten = laden(pfad)
    eintrag = daten.get(konto, {})
    stufen = dict(eintrag.get("level", {}))
    for feld_ in ergebnis:
        if feld_["karte"] and feld_["level"] is not None:
            stufen[feld_["karte"]] = feld_["level"]
    daten[konto] = {"level": stufen, "zeit": time.time(), "quelle": quelle}
    os.makedirs(os.path.dirname(pfad) or ".", exist_ok=True)
    tmp = pfad + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(daten, f, ensure_ascii=False, indent=1)
    os.replace(tmp, pfad)
    return daten[konto]


def vorlagen_schreiben(frame, ergebnis: list[dict], ordner: str = "data/card_templates") -> list[str]:
    """Save card images for cards without a template. The deck crops also work for the hand."""
    import cv2
    geschrieben = []
    datum = time.strftime("%m%d")
    for feld_ in ergebnis:
        if not feld_["karte"] or feld_["vorlage"]:
            continue
        x1, y1, x2, y2 = feld(feld_["feld"])
        pfad = os.path.join(ordner, f"{feld_['karte']}_variant_deck{datum}.png")
        cv2.imwrite(pfad, frame[y1:y2, x1:x2])
        geschrieben.append(pfad)
    return geschrieben
