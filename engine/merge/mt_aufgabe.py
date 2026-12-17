"""Ruler Quests 2.0 (season 12): claim the quest rewards. The icon above the own ruler turns gold once a quest tier is reached and stays gold until the reward is claimed. A tap
opens a window with two rewards; after the choice the next reached tier opens at once. Works in placement and fight.
"""
from __future__ import annotations

import re

import cv2
import numpy as np

SYMBOL = (458, 640)  # press, not tap: a 0 ms tap on (458,622) had no effect, 100 ms here opens the window
WAHL = ((300, 400), (300, 538))  # centre of the two reward boxes
TEXT = ((355, 445), (495, 585))  # rows of title + description
GOLD_AB, FENSTER_AB = 0.25, 0.15


def _anteil(b, y1, y2, x1, x2, f) -> float:
    h = cv2.cvtColor(b[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    return float(f(h[..., 0], h[..., 1], h[..., 2]).mean())


def bereit(b) -> bool:
    """Reward waiting: the round icon above the own ruler is gold instead of blue."""
    return _anteil(b, 602, 648, 436, 480, lambda h, s, v: (h > 18) & (h < 32) & (s > 150) & (v > 190)) >= GOLD_AB


def punkt(b, versuch: int = 0) -> tuple[int, int]:
    """Press point. The icon hangs ~19 px lower over the spirit empress than over the elixir dragon -> middle of the gold disc first, then the fixed point."""
    h = cv2.cvtColor(b[570:670, 430:486], cv2.COLOR_BGR2HSV)
    g = (h[..., 0] > 18) & (h[..., 0] < 32) & (h[..., 1] > 150) & (h[..., 2] > 190)
    z = np.flatnonzero(g.sum(1) >= 8)
    if len(z) < 12:
        return SYMBOL
    mitte = 570 + int(np.median(z))
    return [(458, mitte), SYMBOL, (458, mitte - 14), (458, 662)][versuch % 4]


def fenster(b) -> bool:
    """Choice window open: red button with white X top right."""
    rot = _anteil(b, 300, 335, 432, 465, lambda h, s, v: ((h < 8) | (h > 172)) & (s > 150) & (v > 150))
    if rot < FENSTER_AB:
        return False
    return bool((b[308:326, 441:457].min(axis=2) > 200).mean() > 0.15)  # white X: 0.34, VS banners 0.0


def art(text: str) -> tuple[str, int]:
    """(kind, stars) of a reward from its OCR text."""
    t = text.lower().replace("ö", "o").replace("ä", "a").replace("ü", "u").replace("ß", "s")
    m = re.search(r"([123iIl])\s*[-–. ]?\s*stern", t)
    st = {"1": 1, "2": 2, "3": 3}.get(m.group(1), 1) if m else 0
    if "teamgr" in t or "verbundeten" in t:
        return "team", 0
    if "legendar" in t or "dolch" in t:
        return "legendaer", 0
    if "attrappe" in t:
        return "attrappe", 0
    if re.search(r"rekru|freig|froig|schaltet", t):  # "Neuer Rekrut": random troop that is not unlocked yet
        return "neue_truppe", max(1, st)
    if "elixier" in t and re.search(r"runden|einkommen", t):
        return "einkommen", 0
    if "elixier" in t and re.search(r"vereinig|komb|verschmelz|fusion", t):
        return "vereinigung", 0
    if st and re.search(r"laden|freigeschalt|freischalt|neue", t):
        return "neue_truppe", st
    if st or "exemplar" in t:
        return "truppe", max(1, st)
    if "elixier" in t and "truppe" not in t:
        return "elixier", 0
    if re.search(r"emblem|horn|trompete|laute|trommel|flote|eigenschaft", t):
        return "emblem", 0
    return "ausruestung", 0


def rekrut_stufe(text: str) -> int:
    """Stars of the recruit by its title: "Neuer" 1, "Zufaelliger" 2, "Versteckter Rekrut" 3 (the text names no stars)."""
    k = text.strip().lower()[:14]
    if re.search(r"ers.{0,2}e", k):
        return 3
    return 1 if re.match(r".?[nmh]?eu", k) else 2


def wert(text: str, runde: int, einheiten: list[dict], name_finden, kosten: dict) -> tuple[float, str]:
    """Value of a reward in elixir. einheiten = own units as {name, sterne, kosten, bank}."""
    a, st = art(text)
    rest = max(1, 9 - runde)  # rounds still to come (games end around round 7-8)
    k = lambda u: (u.get("kosten") or kosten.get(u.get("name")) or 3) * 2 ** ((u.get("sterne") or 1) - 1)
    feld = [k(u) for u in einheiten if not u.get("bank")]
    bank = [k(u) for u in einheiten if u.get("bank")]
    if a == "einkommen":
        return 0.95 * min(5, rest), a
    if a == "vereinigung":  # +1 elixir for each of the next 10 merges; measured 0.9 merges per round in placement + fight
        return min(10, 1.2 * rest), a
    if a == "elixier":
        m = re.search(r"(\d+)\s*elixier", text.lower())
        return float(m.group(1)) if m and 1 <= int(m.group(1)) <= 24 else 3.0, a
    if a == "team":  # one more unit on the board: the best bench unit or a new 1-star unit
        return max(bank + [3.0]) + 1.5, a
    if a in ("truppe", "neue_truppe"):
        nm = name_finden(text) if a == "truppe" else None
        kk = kosten.get(nm, 2 if st == 1 else 3)
        w = kk * 2 ** (st - 1)
        if nm and any(u.get("name") == nm and (u.get("sterne") or 1) == st for u in einheiten):
            return w + 1.5, f"{a} {nm} {st}* vereinigt sofort"
        schwach = min(feld) if feld and runde >= 2 else 0.0
        return max(0.5 * w, w - 0.7 * schwach), f"{a} {nm} {st}*"
    return {"legendaer": 6.5, "attrappe": 3.5, "emblem": 2.5, "ausruestung": 2.5}[a], a


def texte(b, ocr) -> list[str]:
    return [" ".join(ocr.readtext(cv2.resize(b[y1:y2, 218:500], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC),
                                  detail=0)) for y1, y2 in TEXT]
