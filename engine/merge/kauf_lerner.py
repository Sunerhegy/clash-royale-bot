"""Learning buy advisor of the merge AI.

Unit values and bandit knobs were already learned, but which KIND of buy/sell helps in which phase was fixed by
hand rules. This learner estimates that from the own games and retrains after EVERY game:
- Every round is one observation: actions of the placement phase (buy per reason, sell, swap, cycle ...)
  -> lives lost in the following battle (goal: as few as possible).
- Ridge regression with controls (phase, lives, test account, empty slots). Result per feature: effect in lives
  and uncertainty (standard error).
- Live (Thompson sampling): per game every effect is drawn once from N(value, SE). Certain effects act strongly,
  uncertain ones scatter -> the AI keeps exploring instead of always doing the same.
Data: runtime/data/merge/ki/spiele.jsonl (appended by ki_modell after every game).
Weights: runtime/data/merge/ki/kauf_lerner.json
"""
from __future__ import annotations

import json
import os
import random
import time

import numpy as np

from engine.merge.ki_modell import KI_DIR, SPIELE
from engine.merge.merkmale import versuch

GEWICHTE = os.path.join(KI_DIR, "kauf_lerner.json")
GRUENDE = ("fuellen", "staerker", "zyklus", "pfeil", "kopie", "paar", "drei", "boss", "ziel", "bank", "gratis")
ANDERE = ("verkauf_fuer", "bank_luft", "tausch", "setze", "ordnen", "item", "behalten")
PHASEN = ((1, 3, "frueh"), (4, 6, "mitte"), (7, 99, "spaet"))
MAX_SPIELE = 2500
LAMBDA = 8.0
SKALA = 60.0     # Bewertungspunkte je Leben (Tierabstand fuellen 300 / staerker 200 / zyklus ~8)
DECKEL = 180.0


def phase(rn: int) -> str:
    for a, b, p in PHASEN:
        if a <= rn <= b:
            return p
    return "spaet"


def _merkmale() -> list[str]:
    m = []
    for p in ("frueh", "mitte", "spaet"):
        m += [f"kauf_{g}@{p}" for g in GRUENDE]
        m += [f"{a}@{p}" for a in ANDERE]
    return m


def _kontrollen() -> list[str]:
    return ["eins", "frueh", "mitte", "leben", "experimental", "leer"]


def _zeilen():
    """Per round (with a following round or elimination) -> (action counter, checks, life loss)."""
    zeilen = []
    try:
        alle = open(SPIELE, encoding="utf-8").readlines()[-MAX_SPIELE:]
    except OSError:
        return zeilen
    for z in alle:
        try:
            s = json.loads(z)
        except ValueError:
            continue
        R = s.get("runden")
        if not isinstance(R, list):
            continue
        R = [r for r in R if isinstance(r, dict) and isinstance(r.get("leben"), (int, float))]
        for k, r in enumerate(R):
            rn, lb = int(r.get("runde", k + 1)), r["leben"]
            if k + 1 < len(R):
                verlust = lb - R[k + 1]["leben"]
            elif s.get("platz") == 4 and len(R) <= 12:
                verlust = lb          # letzte Runde, ausgeschieden: alles Leben weg
            else:
                continue
            if verlust < 0 or verlust > 12:
                continue
            p = phase(rn)
            zaehl = {}
            for a in r.get("akt") or []:
                if not a:
                    continue
                if a[0] == "kauf" and len(a) > 2 and a[2] in GRUENDE and (len(a) < 5 or a[4]):
                    key = f"kauf_{a[2]}@{p}"
                elif a[0] in ANDERE:
                    key = f"{a[0]}@{p}"
                else:
                    continue
                zaehl[key] = zaehl.get(key, 0) + 1
            team = r.get("team") or [0, 0]
            leer = max(0, (team[1] if len(team) > 1 else 0) - (team[0] if team else 0))
            kon = {"eins": 1.0, "frueh": float(p == "frueh"), "mitte": float(p == "mitte"),
                   "leben": float(lb), "experimental": float(versuch(s.get("profil"))), "leer": float(leer)}
            zeilen.append((zaehl, kon, float(verlust)))
    return zeilen


def lernen() -> dict:
    """Recompute and save the ridge regression. Takes < 1 s."""
    t0 = time.time()
    zeilen = _zeilen()
    mk, ko = _merkmale(), _kontrollen()
    if len(zeilen) < 200:
        return {}
    X = np.zeros((len(zeilen), len(mk) + len(ko)))
    y = np.zeros(len(zeilen))
    idx = {m: i for i, m in enumerate(mk)}
    for r, (zaehl, kon, v) in enumerate(zeilen):
        for k, c in zaehl.items():
            X[r, idx[k]] = min(c, 6)
        for j, k in enumerate(ko):
            X[r, len(mk) + j] = kon[k]
        y[r] = v
    pen = np.full(X.shape[1], LAMBDA)
    pen[len(mk)] = 0.0  # do not shrink the intercept
    A = X.T @ X + np.diag(pen)
    Ainv = np.linalg.inv(A)
    beta = Ainv @ X.T @ y
    res = y - X @ beta
    s2 = float(res @ res) / max(1, len(y) - X.shape[1])
    se = np.sqrt(np.maximum(np.diag(Ainv) * s2, 1e-9))
    n = (X > 0).sum(axis=0)
    out = {"zeit": time.strftime("%Y-%m-%d %H:%M:%S"), "zeilen": len(zeilen), "s": round(s2 ** 0.5, 3),
           "merkmale": {m: [round(float(beta[i]), 4), round(float(se[i]), 4), int(n[i])] for i, m in enumerate(mk)},
           "kontrollen": {k: round(float(beta[len(mk) + j]), 4) for j, k in enumerate(ko)},
           "dauer_s": round(time.time() - t0, 2)}
    tmp = GEWICHTE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    os.replace(tmp, GEWICHTE)
    return out


class KaufLerner:
    """Live side: one Thompson draw per game, then a bonus per (reason, round) in rating points."""

    def __init__(self):
        self.zug: dict[str, float] = {}
        self.stand = ""

    def neues_spiel(self) -> str:
        try:
            g = json.load(open(GEWICHTE, encoding="utf-8"))
        except (OSError, ValueError):
            g = lernen()
        self.zug = {}
        for m, (b, se, n) in (g.get("merkmale") or {}).items():
            if n < 20:
                continue
            # mehr Lebensverlust = schlecht -> negativer Bonus
            self.zug[m] = max(-DECKEL, min(DECKEL, -random.gauss(b, se) * SKALA))
        self.stand = g.get("zeit", "?")
        top = sorted(self.zug.items(), key=lambda kv: kv[1])
        schlecht = ", ".join(f"{k} {v:+.0f}" for k, v in top[:3])
        gut = ", ".join(f"{k} {v:+.0f}" for k, v in top[-3:][::-1])
        return f"Modell {self.stand}, {g.get('zeilen', 0)} Runden | gut: {gut} | schlecht: {schlecht}"

    def bonus(self, grund: str, rn: int) -> float:
        return self.zug.get(f"kauf_{grund}@{phase(rn)}", 0.0)


if __name__ == "__main__":
    g = lernen()
    print("Runden:", g.get("zeilen"), "Rest-SD:", g.get("s"), "Dauer:", g.get("dauer_s"))
    for m, (b, se, n) in sorted(g["merkmale"].items(), key=lambda kv: kv[1][0]):
        if n >= 20:
            print(f"{m:28s} {b:+.3f} Leben  (SE {se:.3f}, n={n})  -> Bonus {-b * SKALA:+.0f}")
    print("Kontrollen:", g["kontrollen"])
