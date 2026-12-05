"""Check every fast frame during a match.

Since the ladder bots use the MuMu fast frame, three frame errors appeared that plain ADB (3429 frames) never had:
  1. FOREIGN FRAME: the display of ANOTHER account (e.g. one account scored the result screen of another one
     while its own match was still running).
  2. MIXED FRAME: vertical stripes from two displays.
  3. SMEAR: parts of the frame are renderer garbage (vertically smeared columns, whole or as a band on top).
Cause: a passed fast-frame check (mt_nemu) is valid for 90 s, and in that time the ladder bot takes no ADB frame
in the match, so nobody checks whether the display still belongs to the own profile.

Check (read-only, ~2 ms on 270x480 grey):
- HEAD: enemy name/clan/trophies top left (y 2-30, x 25-100 at 270x480) stays the same for the whole match.
  Reference = head of the last ADB frame in the match (ADB surely shows the own display). Deviation > KOPF_MAX ->
  foreign. Emotes above the name reach ~19, foreign matches/result screens 39-75.
- SMEAR: >= SCHMIER_SPALTEN columns that are nearly constant vertically and noisy horizontally.
- SEAM: a vertical edge over > NAHT_ANTEIL of the arena height inside (x 30-240); arena walls lie outside,
  towers/bridges are shorter. Measured on the sharp frame (blurring lowers the value a lot).
Rejected -> the caller takes an ADB frame and re-checks the fast frame.
"""
from __future__ import annotations

import cv2
import numpy as np

KOPF_MAX = 30.0
SCHMIER_SPALTEN = 15
NAHT_ANTEIL = 0.62  # clean frames at most 0.56 (3429 frames), mixed frames 0.71-0.78
NAHT_X = (30, 240)
ZONE_Y = (40, 400)  # arena without header and card bar (at 270x480)


def grau_klein(bild: np.ndarray) -> np.ndarray:
    """BGR of any size -> grey 270x480 (float32)."""
    if bild.ndim == 3:
        bild = cv2.cvtColor(bild, cv2.COLOR_BGR2GRAY)
    if bild.shape[:2] != (480, 270):
        bild = cv2.resize(bild, (270, 480), interpolation=cv2.INTER_AREA)
    return bild.astype(np.float32)


def kopf(g: np.ndarray) -> np.ndarray:
    return g[2:30, 25:100]


def schmier_spalten(g: np.ndarray) -> int:
    zone = g[ZONE_Y[0]:ZONE_Y[1]]
    v = np.abs(np.diff(zone, axis=0)).mean(axis=0)[:-1]
    h = np.abs(np.diff(zone, axis=1)).mean(axis=0)
    return int(((v < 4) & (h > 12)).sum())


def naht_anteil(g: np.ndarray) -> float:
    zone = g[ZONE_Y[0]:ZONE_Y[1]]
    d = (np.abs(np.diff(zone, axis=1)) > 35).mean(axis=0)
    return float(d[NAHT_X[0]:NAHT_X[1]].max())


def pruefe(bild: np.ndarray, kopf_vorbild: np.ndarray | None) -> tuple[str | None, np.ndarray]:
    """-> (reason or None, grey image). Reason != None means: discard the fast capture."""
    g = grau_klein(bild)
    if kopf_vorbild is not None:
        d = float(np.abs(kopf(g) - kopf_vorbild).mean())
        if d > KOPF_MAX:
            return f"Kopf weicht ab ({d:.0f})", g
    s = schmier_spalten(g)
    if s >= SCHMIER_SPALTEN:
        return f"verschmiert ({s} Spalten)", g
    n = naht_anteil(g)
    if n > NAHT_ANTEIL:
        return f"Naht ({n:.2f})", g
    return None, g
