"""Planner for Merge Tactics: values a whole position instead of working through fixed rules.

A position is (units on board + bench, elixir, team size, round, lives). For every shop card it tries the purchase, if needed
together with selling the least useful units, and takes the action that improves THIS position most. Which units, traits or
tanks come does not matter: the value follows from what is there.
Units are (name, stars); unknown names count as an average unit.
"""
from __future__ import annotations

import math
import os
from functools import lru_cache

STERN_FAKTOR = {1: 1.0, 2: 2.1, 3: 4.5, 4: 9.2}   # slots are limited, so one 3-star beats four 1-stars at equal elixir
EIG_2, EIG_4 = 0.14, 0.34                          # bonus on the members of a trait with 2 / 4 different units
TRUPPE = {"Musketierin": 1.28, "Boss-Banditin": 1.23, "Megaritter": 1.20, "Riese": 1.19, "Skelettkoenig": 1.18, "Bogenschuetzen-Koenigin": 1.15, "Goldener Ritter": 1.12, "Prinzessin": 1.10, "Walkuere": 1.08, "Blasrohrkobold": 1.06, "Mini-PEKKA": 1.05, "PEKKA": 1.05, "Hexe": 1.04, "Dunkler Prinz": 1.04, "Banditin": 1.03, "Feuerwerkerin": 1.01, "Koboldmaschine": 0.97, "Bogenschuetzin": 0.96, "Koenigsgeist": 0.95, "Magieschuetze": 0.94, "Bomber": 0.92, "Speerkobold": 0.86, "Ritter": 0.81, "Kobold": 0.75}
TRUPPE_STERN = {1: 1.0, 2: 1.61, 3: 2.72, 4: 4.60}
EICH_SKALA = 4.6                                   # keeps the size of the old values, the money weights are tuned to it
EIG_LOG = {'tank': (0.04, 0.11), 'ranger': (0.11, 0.11), 'blaster': (0.09, 0.09), 'kobold': (-0.07, -0.07), 'assassine': (-0.06, 0.0), 'superstar': (-0.03, -0.0), 'untot': (-0.04, 0.01), 'krieger': (-0.01, 0.0), 'wald': (0.04, 0.04), 'clan': (0.08, 0.08), 'adel': (0.07, 0.07), 'boss': (0.09, 0.09)}   # log bonus on the whole board with 2 / 4 units
if os.environ.get("MT_VIER", "0") == "1":
    EIG_LOG.update(tank=(0.04, 0.18), clan=(0.08, 0.15), ranger=(0.12, 0.16), adel=(0.07, 0.15), blaster=(0.10, 0.10))
DOPPELT_LOG = -0.08
DOPPELT = 0.55                                     # the same troop twice on the board gives no trait
LADEN_NEU = 0.9                                   # value of a new shop per elixir left (capped)
POT_1, POT_2, POT_HALB = 0.10, 0.05, 0.30           # share of the next star credited: single, 2-star alone, 2-star with one copy
ELIX = 0.5                                        # value of one saved elixir
MIN_GEWINN = 0.15
KREIS_REST, KREIS_BANK = 1, 3                     # circle: elixir kept, singles kept on the bench as pair candidates
RUECKGABE = {1: 1, 2: 2, 3: 4, 4: 8}


STUFE_PROZENT, STUFE_MITTE = 0.02, 14


def stufen(eigene: dict | None) -> dict:
    """Card levels of the account (merge.unit_levels), shifted so that the middle one counts as average."""
    lv = sorted((eigene or {}).values())
    versatz = STUFE_MITTE - lv[len(lv) // 2] if lv else 0
    return {n: v + versatz for n, v in (eigene or {}).items()}


class Werte:
    """Tables from mt_ki (handed over once so this module stays free of image code)."""
    kosten: dict = {}
    eig1: dict = {}
    eig2: dict = {}
    fern: set = set()
    guete: dict = {}
    stufen: dict = {}


def einrichten(kosten, eig1, eig2, fern, guete, stufen=None) -> None:
    Werte.stufen = dict(stufen or {})
    Werte.kosten, Werte.eig1, Werte.eig2, Werte.fern, Werte.guete = dict(kosten), dict(eig1), dict(eig2), set(fern), dict(guete)
    kraft.cache_clear()
    bestes_feld.cache_clear()


@lru_cache(maxsize=None)
def kraft(name, sterne: int) -> float:
    k = Werte.kosten.get(name, 3)
    stufe = (1 + STUFE_PROZENT) ** (Werte.stufen.get(name, STUFE_MITTE) - STUFE_MITTE)
    return EICH_SKALA * TRUPPE.get(name, 1.0 + 0.09 * (k - 3)) * TRUPPE_STERN[min(4, max(1, sterne))] * stufe


def erloes(name, sterne: int) -> int:
    return Werte.kosten.get(name, 3) * RUECKGABE[min(4, max(1, sterne))] - 1


def feld_wert(feld) -> float:
    """Fighting strength of a line-up: stars, active traits, front/back mix."""
    summe, namen, je, log = 0.0, set(), {}, 0.0
    for n, s in feld:
        summe += kraft(n, s)
        if n is None:
            continue
        if n in namen:
            log += DOPPELT_LOG
            continue
        namen.add(n)
        for e in (Werte.eig1.get(n), Werte.eig2.get(n)):
            if e:
                je[e] = je.get(e, 0) + 1
    for e, k in je.items():
        if k >= 2:
            log += EIG_LOG.get(e, (0.04, 0.06))[k >= 4]
    if len(feld) >= 3 and not any(n not in Werte.fern for n, _ in feld):
        log -= 0.08                                # nobody in front: hardly ever seen in the data, stay careful
    return summe * math.exp(log)


@lru_cache(maxsize=60000)
def bestes_feld(einheiten: tuple, plaetze: int) -> tuple:
    """(value, line-up) of the best board from all owned units."""
    e = sorted(einheiten, key=lambda u: -kraft(*u))
    if len(e) <= plaetze:
        return feld_wert(e), tuple(e)
    feld, rest = e[:plaetze], e[plaetze:]
    wert = feld_wert(feld)
    for _ in range(4):
        bester = None
        for i in range(len(feld)):
            for j in range(len(rest)):
                w = feld_wert(feld[:i] + [rest[j]] + feld[i + 1:])
                if w > wert + 1e-6 and (bester is None or w > bester[0]):
                    bester = (w, i, j)
        if not bester:
            break
        wert, i, j = bester
        feld[i], rest[j] = rest[j], feld[i]
    return wert, tuple(feld)


def zukunft(runde: int, leben: int) -> float:
    """How much unfinished pairs and saved elixir count: little with few lives, less the later the game."""
    w = 1.0 if leben >= 7 else 0.7 if leben >= 4 else 0.3
    return w * (1.0 if runde <= 5 else 0.75 if runde <= 8 else 0.5)


def vereinen(einheiten) -> tuple:
    """Two equal units of the same star level merge."""
    e = list(einheiten)
    while True:
        for i, u in enumerate(e):
            if u[0] is not None and u[1] < 4 and u in e[i + 1:]:
                e.remove(u)
                e.remove(u)
                e.append((u[0], u[1] + 1))
                break
        else:
            return tuple(sorted(e, key=lambda u: (str(u[0]), u[1])))


def stellung(einheiten: tuple, elixier: float, plaetze: int, runde: int, leben: int) -> float:
    wert, feld = bestes_feld(einheiten, plaetze)
    z = zukunft(runde, leben)
    hoch = {}
    for n, s in einheiten:
        if n is not None:
            hoch[n] = max(hoch.get(n, 0), s)
    pot = 0.0
    for n, s in einheiten:
        if n is None:
            continue
        gewinn = kraft(n, min(4, s + 1)) - kraft(n, s)
        if s == hoch[n]:
            pot += (POT_1 if s == 1 else POT_2 if s == 2 else 0.0) * gewinn      # one copy / two copies away from the next star
        elif hoch[n] - s == 1 and hoch[n] <= 3:
            pot += POT_HALB * (kraft(n, hoch[n] + 1) - kraft(n, hoch[n])) * (1.0 if hoch[n] == 2 else 0.5)  # half way to the next star
    elix = ELIX * min(elixier, 6) + 0.5 * ELIX * max(0.0, elixier - 6)
    return wert + z * (pot + elix)


def beste_aktion(einheiten, elixier: int, laden, plaetze: int, runde: int, leben: int, bank_max: int = 5, gesperrt=()):
    """laden = [(slot, name, cost)]. Returns None or (gain, slot, [indices of units to sell], merge?).

    gesperrt = indices that must not be sold (board units in the last seconds, buildings ...)."""
    ein = list(einheiten)
    jetzt = stellung(vereinen(ein), elixier, plaetze, runde, leben)
    beste = None
    for slot, name, kosten in laden:
        if kosten is None:
            continue
        opfer = []
        for _ in range(4):
            rest = [u for i, u in enumerate(ein) if i not in opfer]
            geld = elixier + sum(erloes(*ein[i]) for i in opfer) - kosten
            vorher = len(rest) + 1
            neu = vereinen(rest + [(name, 1)])
            merge = len(neu) < vorher
            if geld >= 0 and (merge or len(rest) < plaetze + bank_max):
                w = stellung(neu, geld + (vorher - len(neu)), plaetze, runde, leben)
                # every buy brings a new shop: worth something only if elixir is left for it
                w += zukunft(runde, leben) * LADEN_NEU * min(4.0, max(0.0, geld - 1))
                g = w - jetzt
                if g > MIN_GEWINN and (beste is None or g > beste[0]):
                    beste = (g, slot, list(opfer), merge)
                break
            # sell the unit whose loss hurts least
            kand = [i for i in range(len(ein)) if i not in opfer and i not in gesperrt and ein[i][0] != name]
            if not kand:
                break
            def verlust(i):
                r = tuple(u for j, u in enumerate(ein) if j != i and j not in opfer)
                return stellung(vereinen(r), elixier + erloes(*ein[i]), plaetze, runde, leben)
            opfer.append(max(kand, key=verlust))
            if len(ein) - len(opfer) + 1 < min(plaetze, len(ein)):
                break  # the board must stay full
    return beste


def wertloseste(einheiten, elixier: int, plaetze: int, runde: int, leben: int, gesperrt=()):
    """Index of the unit whose sale improves the position most (or hurts least) and the change in value."""
    ein = list(einheiten)
    jetzt = stellung(vereinen(ein), elixier, plaetze, runde, leben)
    b = None
    for i in range(len(ein)):
        if i in gesperrt:
            continue
        r = vereinen(u for j, u in enumerate(ein) if j != i)
        d = stellung(r, elixier + erloes(*ein[i]), plaetze, runde, leben) - jetzt
        if b is None or d > b[1]:
            b = (i, d)
    return b


G_ELIX, G_BANK = float(os.environ.get("MT_GELIX", "2.3")), 1.0       # value of an elixir, of an elixir bound in bench units
G_PAAR, G_PAAR2 = 7.0, 26.0     # value of the chance to meet the partner of a 1-star / to complete a 2-star with a copy
G_ZUKUNFT = 1.0                 # share of that chance that still counts when the phase is over (next round)
G_FELD = 0.5                    # share of the sale value of BOARD units that counts as money (they can be sold any time)
# Rounds 1-2 separately: at equal field strength dear troops went with a worse place (+0.08 per elixir of sale value in round 1,
# +0.04 in round 2; 1018 games, same sign in both halves), yet the planner counted that value as a plus.
G_FELD12 = float(os.environ.get("MT_GFELD12", "0.5"))
# From round 6 on: factor on the value of unfinished pairs and of elixir (test switches, 1 = unchanged)
G_SPAET_PAAR, G_SPAET_ELIX = float(os.environ.get("MT_SPAAR", "1")), float(os.environ.get("MT_SELIX", "1"))
G_ROLL = 2.5                    # value of turning the shop while there is money and time for another buy
G_MIN = -1.6                    # a new shop is worth a small loss while there is time
G_VIER = float(os.environ.get("MT_GVIER", "0.4"))                    # share of a group of four credited while its last troop is still missing (a third of it with two)
# Modes that pay elixir (set by mt_turbo before every decision)
MODUS = {"erste_wahl": False, "gratis": False, "handel": False, "geschenk": False,
         "brett_fest": None}   # ((name, stars), ...) on the board after the drag lock: only merges still change this fight
G_HANDEL = 0.85                 # elixir that only arrives next round, relative to one now
P_LADEN = 3 / 24


def eigenschaften(feld) -> int:
    """Number of active traits (2 or more different units)."""
    je = {}
    for n in {n for n, _ in feld if n is not None}:
        for e in (Werte.eig1.get(n), Werte.eig2.get(n)):
            if e:
                je[e] = je.get(e, 0) + 1
    return sum(v >= 2 for v in je.values())


# Early wins count twice for the elixir dragon (quest tiers = won rounds): 981 games, rounds 1+2 won = place 2.12, lost = 3.37
FRUEH = {1: float(os.environ.get("MT_FRUEH", "1.0")), 2: float(os.environ.get("MT_FRUEH", "1.0"))}


G_LEER = float(os.environ.get("MT_LEER", "0"))


def geld_wert(einheiten: tuple, elixier: float, plaetze: int, runde: int, leben: int, rest_sek: float) -> float:
    wert, feld = bestes_feld(einheiten, plaetze)
    wert *= FRUEH.get(runde, 1.0)
    if G_LEER and runde == 1 and len(feld) < plaetze:
        wert -= G_LEER * max(0.0, plaetze - len(feld) - max(0.0, elixier) / 3.0)   # 3 elixir left can still fill a slot
    z = zukunft(runde, leben)
    rest = list(feld)
    gebunden = (G_FELD12 if runde <= 2 else G_FELD) * sum(erloes(*u) for u in feld)
    hoch, anz, eins = {}, {}, {}
    for u in einheiten:
        n, s = u
        if u in rest:
            rest.remove(u)
        else:
            gebunden += erloes(n, s)
        if n is not None:
            hoch[n] = max(hoch.get(n, 0), s)
            anz[n] = anz.get(n, 0) + 2 ** (s - 1)
            if s == 1:
                eins[n] = 1
    if MODUS["brett_fest"]:
        jetzt = feld_wert([(n, max(s, hoch.get(n, s))) for n, s in MODUS["brett_fest"]])
        wert = jetzt + 0.5 * z * (wert - jetzt)      # bench units can only help from the next round on
    paar = 0.0
    for n in eins:
        p = P_LADEN
        paar += p * (G_PAAR2 if hoch[n] == 2 else G_PAAR)
    if G_VIER and plaetze >= 4 and runde <= 7:
        je = {}
        for n in hoch:
            for e in (Werte.eig1.get(n), Werte.eig2.get(n)):
                if e:
                    je.setdefault(e, []).append(kraft(n, hoch[n]))
        ziel = 0.0
        for e, ws in je.items():
            if 2 <= len(ws) <= 3:
                a, b = EIG_LOG.get(e, (0.04, 0.06))
                ziel = max(ziel, (b - a) * wert * (1.0 if len(ws) == 3 else 0.33))
        wert += G_VIER * z * ziel
    zeit = z * G_ZUKUNFT + (1.0 - z * G_ZUKUNFT) * min(1.0, max(0.0, rest_sek) / 10.0)
    e = min(elixier, 12) + 0.4 * max(0.0, elixier - 12)
    if MODUS["geschenk"]:           # +1 elixir at round end for every active trait
        wert += G_ELIX * G_HANDEL * z * eigenschaften(feld)
    fl = max(0.5 * z, min(1.0, rest_sek / 6.0))         # money is worth little when nothing can be bought any more
    if runde >= 6:
        paar, fl = paar * G_SPAET_PAAR, fl * G_SPAET_ELIX
    return wert + fl * (G_ELIX * e + G_ELIX * G_BANK * gebunden) + zeit * paar


def geld_aktion(einheiten, elixier: int, laden, plaetze: int, runde: int, leben: int, rest_sek: float, bank_max: int = 5,
                gesperrt=(), kaiserin: int = 0, erster: bool = False):
    """Best action of the money machine: (gain, slot | None = only sell, [indices to sell], merge?) or None = wait/stop."""
    ein = list(einheiten)
    jetzt = geld_wert(vereinen(ein), elixier, plaetze, runde, leben, rest_sek)
    frei = [i for i in range(len(ein)) if i not in gesperrt]
    ohne = {}

    def wert_ohne(weg):
        k = tuple(weg)
        if k not in ohne:
            ohne[k] = geld_wert(vereinen(u for j, u in enumerate(ein) if j not in weg),
                                elixier + sum(erloes(*ein[i]) for i in weg), plaetze, runde, leben, rest_sek)
        return ohne[k]

    beste = None
    stern = 2 if erster and MODUS["erste_wahl"] else 1   # first buy of the round arrives as a 2-star
    handel = G_ELIX * G_HANDEL * zukunft(runde, leben) if MODUS["handel"] else 0.0  # +1 elixir next round per sale
    for slot, name, kosten in laden:
        if kosten is None:
            continue
        if erster and MODUS["gratis"]:
            kosten = 0
        weg = []
        while True:
            rest = [u for i, u in enumerate(ein) if i not in weg]
            geld = elixier + sum(erloes(*ein[i]) for i in weg) - kosten
            neu = vereinen(rest + [(name, stern)])
            m = len(rest) + 1 - len(neu)
            if not any(n == name and s == stern for n, s in rest):
                m = 0
            if geld >= 0 and (m or len(rest) < plaetze + bank_max):
                g = geld_wert(neu, geld + m + min(m, kaiserin), plaetze, runde, leben, rest_sek) - jetzt + handel * len(weg)
                if G_ROLL and rest_sek > 1.5 and geld + m >= 1:
                    g += G_ROLL * min(1.0, (geld + m) / 3.0) * min(1.0, rest_sek / 4.0)
                if g > G_MIN and (beste is None or g > beste[0]):
                    beste = (g, slot, list(weg), m > 0)
                break
            kand = [i for i in frei if i not in weg and not (ein[i][0] == name and ein[i][1] == stern)]
            if not kand or len(weg) >= 3:
                break
            weg.append(max(kand, key=lambda i: wert_ohne(sorted(weg + [i]))))
    if beste is None and handel and len(ein) > plaetze:
        for i in frei:
            if ein[i][1] == 1:
                g = wert_ohne([i]) - jetzt + handel
                if g > 0 and (beste is None or g > beste[0]):
                    beste = (g, None, [i], False)
    return beste
