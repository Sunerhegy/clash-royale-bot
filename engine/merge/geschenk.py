"""Christmas gift on the result page ("Artig oder unartig?"): open the gift, share ("Artig"), then the caller taps O.K.

Free event, no currency. Only the green button inside the recognised window is tapped.
"""
from __future__ import annotations

import time

import numpy as np

OK = (270, 868)
GESCHENK = (405, 865)
ARTIG = (376, 779)


def _median(b, y0, y1, x0, x1):
    return np.median(b[y0:y1, x0:x1].reshape(-1, 3), 0)


def ist_ergebnis(b) -> bool:
    """Blue O.K. button of the 1v1 result page."""
    m = _median(b, 845, 853, 215, 325)
    return bool(m[0] > 220 and 140 < m[1] < 215 and m[2] < 130)


def ist_offen(b) -> bool:
    """Gift tile yellow with the red "!" badge = we still have to choose."""
    m = _median(b, 830, 905, 361, 366)
    r = b[826:850, 420:452].astype(int)
    rot = ((r[..., 2] > 190) & (r[..., 1] < 70) & (r[..., 0] < 90)).mean()
    return bool(m[2] > 200 and m[1] > 130 and m[0] < 90 and rot > .1)


def ist_auswahl(b) -> bool:
    """Window with the red "Unartig" (left) and the green "Artig" button (right)."""
    r = _median(b, 825, 838, 70, 190)
    g = _median(b, 825, 838, 290, 410)
    return bool(r[2] > 170 and r[1] < 70 and g[1] > 140 and g[2] < 110 and g[0] < 110)


def waehle(g, log) -> bool:
    """On the result page: choose "Artig". Returns True when chosen."""
    if not ist_offen(g.foto()):
        return False
    g.tippe(*GESCHENK)
    for _ in range(12):
        time.sleep(.5)
        if ist_auswahl(g.foto()):
            g.tippe(*ARTIG)
            time.sleep(1.5)
            for _ in range(8):
                if not ist_auswahl(g.foto()):
                    log("GESCHENK: Artig gewaehlt")
                    return True
                g.tippe(*ARTIG)
                time.sleep(1)
            break
    log("GESCHENK: Auswahl nicht bestaetigt")
    return False
