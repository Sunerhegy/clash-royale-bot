"""Simple war battle player for the merge accounts (goal: war battles get played).

In battle it places the four hand cards in turn on the own side. Battle detected by the purple elixir bar at
the bottom. Ends when no bar has been visible for 20 s after a battle. Taps NOTHING outside a battle.

    python -m engine.merge.krieg_spam <android_user>
"""
from __future__ import annotations
import sys
import time
import cv2
import numpy as np
from engine.merge import geschenk
from engine.merge.mt_geraet import MTGeraet
from engine import viel_glueck

def log(t: str) -> None:
    """krieg_serie plugs its log in here (print alone left lines missing in the vault log)."""
    print(f"{time.strftime('%H:%M:%S')} {t}", flush=True)


SLOTS_X = (171, 270, 367, 465)
SLOT_Y = 857
ZIELE = ((140, 560), (400, 560), (270, 640), (140, 600), (400, 600))


def im_kampf(bild) -> float:
    r = bild[922:943, 180:515].astype(int)
    b, g, rr = r[..., 0], r[..., 1], r[..., 2]
    return float(((b > 150) & (rr > 120) & (g < 110)).mean())


def bezahlbar(bild) -> list[int]:
    """Coloured (not grey) hand cards. Grey = too expensive (saturation 0), empty slot = uniformly blue (small hue
    spread).
    """
    h = cv2.cvtColor(bild[810:900], cv2.COLOR_BGR2HSV)
    r = []
    for i, x in enumerate(SLOTS_X):
        f = h[:, x - 40:x + 40]
        if f[..., 1].mean() > 40 and f[..., 0].std() > 15:
            r.append(i)
    return r


def main(profil: str, max_min: float = 8.0) -> None:
    g = MTGeraet(profil)
    t0 = time.time(); gesehen = False; zuletzt = time.time(); n = 0
    while time.time() - t0 < max_min * 60:
        bild = g.foto()
        a = im_kampf(bild)
        if a > 0.05:
            if not gesehen:  # write "good luck" at battle start
                viel_glueck.senden("cr", g.tippe, g.foto, log)
            gesehen = True; zuletzt = time.time()
            if n % 15 == 0:
                log(f"Kampf (Leiste {a:.2f}), Zuege {n}")
            frei = bezahlbar(bild)
            if frei:
                s = SLOTS_X[frei[n % len(frei)]]; z = ZIELE[n % len(ZIELE)]
                g.tippe(s, SLOT_Y); time.sleep(0.25); g.tippe(*z)
                n += 1
            time.sleep(0.7)
        else:
            if gesehen and geschenk.ist_ergebnis(bild):  # gift can only be chosen for ~30 s
                time.sleep(2)
                geschenk.waehle(g, log)
                break
            if gesehen and time.time() - zuletzt > 20:
                break
            time.sleep(1.0)
    g.foto_speichern(f"krieg{profil}_ende_{time.strftime('%H%M%S')}")
    log(f"ENDE Kampf gesehen={gesehen} Zuege={n}")


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 8.0)
