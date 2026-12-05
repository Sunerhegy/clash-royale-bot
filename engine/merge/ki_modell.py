"""Learning model of the merge AI.

Two parts, both learn automatically after EVERY game (all merge accounts share the model):
1. Unit values: Bayesian mean of the game reward per unit name (units on the board at the end). Prior from 290 own
   games (NAME_WERT).
2. Strategy parameters: one bandit per parameter (Thompson sampling, normal distribution).
   Every game draws a combination, the result (trophies) scores it.
Data: runtime/data/merge/ki/modell.json (state), spiele.jsonl (every game with rounds).
"""
from __future__ import annotations

import json
import math
import os
import random
import time

from engine.merge.mt_geraet import PROJEKT

KI_DIR = os.path.join(PROJEKT, "data", "merge", "ki")
MODELL = os.path.join(KI_DIR, "modell.json")
SPIELE = os.path.join(KI_DIR, "spiele.jsonl")
SPERRE = os.path.join(KI_DIR, "modell.lock")

# trophies per place (result screens: place 1 +30, place 2 +15; losses estimated)
POKALE = {1: 30, 2: 15, 3: -9, 4: -15}

# prior: (2.92 - place) * 120 from 290 games, here in elixir units (/40)
PRIOR = {'Musketierin': 40, 'Bogenschuetzin': 26, 'Walkuere': 19, 'Blasrohrkobold': 14, 'Prinzessin': 12,
         'Bogenschuetzen-Koenigin': 11, 'Drachenbaby': 1, 'Ritter': 0, 'Koboldkaefig': -1, 'Feuerwerkerin': -7,
         'Boss-Banditin': -7, 'Barbar': -7, 'Speerkobold': -8, 'Banditin': -10, 'Koenigsriese': -16,
         'Goldener Ritter': -16, 'Bomber': -17, 'Koenigsgeist': -20, 'Riese': -22, 'Koboldvernichter': -30,
         'Riesenskelett': -32, 'Hexe': -60, 'Koboldmaschine': -60}
PRIOR_N = 6.0          # Gewicht des Priors in "Spielen"

# Early value per unit = lives lost in the battles of rounds 1-3 (full team, no 2-star unit on the board) minus
# the round mean. Consistent in both halves of the data (ranged units lose fewer lives, some cheap units more, up to
# +-0.8 lives per battle). The end-place unit value (above) only reflects this with +-0.3 elixir.
FRUEH_N0 = 20.0  # shrinkage in "battle"
FRUEH_SKALA = 1.5      # Elixier-Gegenwert je Leben
FRUEH_MAX = 1.5
FRUEH_AB = "2026-10-23"

# strategy parameters and their arms
PARAMETER = {
    "boss_bonus": [1.0, 2.5, 4.0],      # Zusatzwert je Boss (Elixier-Gegenwert)
    # "reserve" [1,3,5] (together with the forced boss reserve 5 -> hardly any cycles) replaced by
    # jagd_rest = elixir that must remain after a cycle buy (old bot: 0 early, otherwise 2)
    "jagd_rest": [0, 2],
    "zyklus_ab": [1],  # 3 = -6.6 trophies/game (n=5) -> dropped
    "eig_bonus": [0.5, 1.5],  # value when a unit completes a trait level
    "boss_reserve": [0, 5],  # from round 3 hold back elixir for bosses
    "boss_feld": [0, 1],  # 1 = also sell board units for a new boss
    "haupt_bonus": [1.5, 3.0],  # extra value for cards of the main trait; 0.0 = -8.1 (n=7) dropped
    # boss4 = build boss 4 + forest/clan 2 on purpose: +2.0 (n=24) vs free -4.5 (n=14); >=2 bosses on the board ->
    # place 2.0, 0-1 bosses -> 3.4 -> only boss4.
    # "nutzer" = fixed hand-written plan (boss 4 + clan/forest 2, new boss before merges, other traits only as gap
    # fillers, trait item on the strongest unit).
    "plan": ["nutzer"],
    # earliest round for a NEW boss (without arrow). 1st boss in R2 -> place 2.93 (n=15), R3 2.73 (n=15), R4 2.44
    # (n=9). A boss in R2 once lost 8 lives in 2 rounds. Experimental accounts only.
    "boss_ab": [2, 3],
    # rule "new boss before cheap merges" (0 = off, 1 = on). Based only on a correlation (>=2 bosses -> place 2.0;
    # long games collect more bosses by themselves). 7 games place 3.57 vs 2.93 -> learned as A/B, experimental only
    "boss_vorrang": [0, 1],
    # 1 = cycle (buy + sell) also below the boss reserve; experimental only
    "zyklus_reserve": [0, 1],
    # 1 = in the fixed plan merge (arrow/pair) before a new boss, boss still before everything else; experimental only
    "verein_vor_boss": [0, 1],
    # 1 = re-read an unreadable shop before a buy leaves a team slot empty; experimental only
    "fuell_warte": [0, 1],
    # 1 = no boss reserve at <= 4 lives (spend everything); experimental only
    "leben_alles": [0, 1],
    # 1 = fill cheaper in R1-R3 (-1.5 strength per elixir above 2), keep elixir for pairs; experimental only
    "fuell_billig": [0, 1],
}


def _leer() -> dict:
    return {"version": 1, "spiele": 0, "einheiten": {}, "arme": {}, "verlauf": []}


class KIModell:
    def __init__(self):
        os.makedirs(KI_DIR, exist_ok=True)

    # ------------------------------------------------------------ Speicher (2 Prozesse)
    def _sperren(self):
        for _ in range(100):
            try:
                fd = os.open(SPERRE, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
                return True
            except FileExistsError:
                try:
                    if time.time() - os.path.getmtime(SPERRE) > 30:
                        os.remove(SPERRE)
                except OSError:
                    pass
                time.sleep(0.1)
        return False

    def _frei(self):
        try:
            os.remove(SPERRE)
        except OSError:
            pass

    def laden(self) -> dict:
        try:
            with open(MODELL, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return _leer()

    def _schreiben(self, m: dict) -> None:
        tmp = MODELL + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(m, f, ensure_ascii=False, indent=1)
        os.replace(tmp, MODELL)

    # ------------------------------------------------------------ Einheitenwerte
    def einheit_wert(self, m: dict, name: str | None) -> float:
        """Expected extra value (elixir equivalent) of a unit: Bayesian mean of prior and results."""
        if not name:
            return 0.0
        p = PRIOR.get(name, 0) / 40.0
        e = m["einheiten"].get(name)
        if not e:
            return p
        n, s = e["n"], e["summe"]
        # reward per game is -1..+2 (trophies/15) -> scale the mean deviation from 0 to elixir
        mittel = (PRIOR_N * p + s) / (PRIOR_N + n)
        return max(-2.0, min(2.5, mittel))

    # ------------------------------------------------------------ early value
    @staticmethod
    def _frueh_runden(runden) -> list:
        """(round, life loss, names) per fight R1-R3 with a full team and no 2-star unit."""
        if not isinstance(runden, list):
            return []
        L = {r.get("runde"): r for r in runden if isinstance(r, dict)}
        out = []
        for k in (1, 2, 3):
            a, b = L.get(k), L.get(k + 1)
            if not a or not b or a.get("leben") is None or b.get("leben") is None:
                continue
            verl = a["leben"] - b["leben"]
            t, tm = (list(a.get("team") or []) + [0, 0])[:2]
            feld = a.get("feld") or []
            if not 0 <= verl <= 8 or not tm or t < tm or any("**" in f for f in feld):
                continue
            namen = {f.split("*")[0].split("@")[0] for f in feld}
            out.append((k, verl, sorted(n for n in namen if n and n != "?" and not n.startswith("Super-"))))
        return out

    def _frueh_lernen(self, m: dict, runden) -> None:
        fm = m.setdefault("frueh_mittel", {})
        fe = m.setdefault("frueh", {})
        for k, verl, namen in self._frueh_runden(runden):
            st = fm.setdefault(str(k), [0, 0.0])
            mittel = st[1] / st[0] if st[0] else verl
            st[0] += 1
            st[1] += verl
            for n in namen:
                e = fe.setdefault(n, [0, 0.0])
                e[0] += 1
                e[1] += verl - mittel

    def frueh_start(self, m: dict) -> None:
        """Build once from spiele.jsonl if the model has no early value yet."""
        if "frueh" in m:
            return
        m["frueh"], m["frueh_mittel"] = {}, {}
        try:
            with open(SPIELE, encoding="utf-8") as f:
                for z in f:
                    try:
                        s = json.loads(z)
                    except ValueError:
                        continue
                    if s.get("zeit", "") >= FRUEH_AB and s.get("platz"):
                        self._frueh_lernen(m, s.get("runden"))
        except OSError:
            pass

    def einheit_frueh(self, m: dict, name: str | None) -> float:
        """Elixir equivalent of the battle strength in R1-R3 (positive = loses fewer lives)."""
        if not name:
            return 0.0
        self.frueh_start(m)
        e = m["frueh"].get(name)
        if not e:
            return 0.0
        return max(-FRUEH_MAX, min(FRUEH_MAX, -FRUEH_SKALA * e[1] / (e[0] + FRUEH_N0)))

    # ------------------------------------------------------------ Bandit
    def waehle(self, m: dict) -> dict:
        """Thompson sampling per parameter: draw from every arm distribution, take the best."""
        wahl = {}
        for p, arme in PARAMETER.items():
            best, bw = None, -1e9
            for a in arme:
                st = m["arme"].get(f"{p}={a}", {"n": 0, "summe": 0.0, "qsum": 0.0})
                n = st["n"]
                mittel = st["summe"] / n if n else 0.0
                sd = 20.0 / math.sqrt(n + 1)  # trophies spread ~20 per game
                w = random.gauss(mittel, sd)
                if w > bw:
                    best, bw = a, w
            wahl[p] = best
        return wahl

    # ------------------------------------------------------------ Lernen
    def spiel_ende(self, profil: str, platz: int, param: dict, feld_namen: list, runden: list, info: dict,
                   pokale: int | None = None) -> dict:
        """After every game: update the model, store the game. Returns a short report.
        pokale: real difference from the lobby, otherwise an estimate per place.
        """
        echt = pokale is not None
        pok = pokale if echt else POKALE.get(platz, 0)
        r = pok / 15.0
        ok = self._sperren()
        try:
            m = self.laden()
            m["spiele"] += 1
            if echt:  # calibration place -> trophies
                k = m.setdefault("pokal_eichung", {}).setdefault(str(platz), {"n": 0, "summe": 0})
                k["n"] += 1
                k["summe"] += pok
            for nm in set(n for n in feld_namen if n):
                e = m["einheiten"].setdefault(nm, {"n": 0, "summe": 0.0})
                e["n"] += 1
                e["summe"] += r
            self.frueh_start(m)  # build before this game is appended to spiele.jsonl
            self._frueh_lernen(m, runden)
            for p, a in param.items():
                st = m["arme"].setdefault(f"{p}={a}", {"n": 0, "summe": 0.0, "qsum": 0.0})
                st["n"] += 1
                st["summe"] += pok
                st["qsum"] += pok * pok
            m["verlauf"] = (m.get("verlauf", []) + [[time.strftime("%m-%d %H:%M"), profil, platz]])[-500:]
            self._schreiben(m)
        finally:
            if ok:
                self._frei()
        with open(SPIELE, "a", encoding="utf-8") as f:
            f.write(json.dumps({"zeit": time.strftime("%Y-%m-%d %H:%M:%S"), "profil": profil, "platz": platz,
                                "pokale": pok, "pokale_echt": echt, "param": param, "feld": feld_namen,
                                "runden": runden, **info}, ensure_ascii=False) + "\n")
        letzte = [v[2] for v in m["verlauf"][-20:]]
        return {"spiele": m["spiele"], "schnitt20": round(sum(letzte) / len(letzte), 2) if letzte else None}

    def eichen(self, platz: int, pokale: int) -> None:
        """Real trophies of a game (lobby before/after) -> calibration place -> trophies."""
        ok = self._sperren()
        try:
            m = self.laden()
            k = m.setdefault("pokal_eichung", {}).setdefault(str(platz), {"n": 0, "summe": 0})
            k["n"] += 1
            k["summe"] += pokale
            self._schreiben(m)
        finally:
            if ok:
                self._frei()

    def pokale_merken(self, profil: str, stand: int) -> None:
        """Log the lobby trophy count (progress toward the goal)."""
        with open(os.path.join(KI_DIR, "pokale.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"zeit": time.strftime("%Y-%m-%d %H:%M:%S"), "profil": profil, "stand": stand}) + "\n")

    def bericht(self) -> str:
        m = self.laden()
        zeilen = [f"Spiele gesamt: {m['spiele']}"]
        eich = m.get("pokal_eichung", {})
        if eich:
            zeilen.append("Pokale je Platz (echt): " + ", ".join(
                f"{p}: {e['summe'] / e['n']:+.1f} (n={e['n']})" for p, e in sorted(eich.items())))
        for p, arme in PARAMETER.items():
            t = []
            for a in arme:
                st = m["arme"].get(f"{p}={a}")
                if st and st["n"]:
                    t.append(f"{a}: {st['summe'] / st['n']:+.1f} (n={st['n']})")
            zeilen.append(f"{p}: " + ", ".join(t))
        ew = sorted(((self.einheit_wert(m, n), n, e["n"]) for n, e in m["einheiten"].items()), reverse=True)
        zeilen.append("Einheiten: " + ", ".join(f"{n} {w:+.2f} (n={k})" for w, n, k in ew))
        return "\n".join(zeilen)


if __name__ == "__main__":
    print(KIModell().bericht())
