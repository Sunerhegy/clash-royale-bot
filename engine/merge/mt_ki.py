"""Merge mode AI, v50: decision layer for accounts in merge mode.

Why: a diagnosis game with the old bot (v41) showed, among other things:
  - a 5-cost super mega knight bought and left on the bench for a whole fight round
  - units bought and sold again at once ("haupt-bank" -> AUFRAEUMEN)
  - the weakest unit pulled onto the board via FELDTAUSCH
  - team display read as (0, 5) -> decisions on a wrong state
The old bot decides without a board model (dozens of A/B switches).

New here:
  * Board model: own units via the blue health bars, stars via the symbol left of the bar (bronze 1, silver 2, gold 3),
    name/cost/trait from the info window (once per unit, then remembered and carried along when dragging).
  * Strength = cost x 2^(stars-1) + learned unit value + boss/trait bonus.
  * Fixed order per loop: orbs -> bench to board -> equipment -> swap a stronger bench unit for the weakest board unit
    -> buy (3 stars > merge > fill slot > reinforce > copy > dice) -> clean up a full bench.
  * Learning (ki_modell.py): unit values + strategy bandit, after every game, all merge accounts.

Safety rules unchanged from MTBot.lauf(): battle only with the merge mode star, never 'reload', stop on 'other
device', never the sell button except for intended sales.

Start:  python -m engine.merge.mt_ki <profile> [--spiele N]
"""
from __future__ import annotations

import difflib
import os
import random
import re
import sys
import time

import cv2
import numpy as np

from engine.merge.mt_bot import (MTBot, LADEN_X, LADEN_Y, BANK, FELDER, VORNE, HINTEN, LOGDIR)
from engine.merge.mt_elixier import elixier as elixier_lesen
from engine.merge import mt_planer, mt_turbo
from engine.merge.mt_karten import karte_name, _TPL as _KTPL, _LAB as _KLAB
from engine.merge.ki_modell import KIModell, PARAMETER
from engine.merge import kauf_lerner  # learning buy advisor
from engine.merge.merkmale import Merkmal, versuch  # noqa: E402
LERN_PROFILE = Merkmal("lern_profile", "experimental")  # experimental profiles act on it first; all profiles share the training data
from engine import viel_glueck

VERSION = "ki213"
import difflib
# Known modifier titles (German UI, read from the blue mode window). OCR misreads such as "Sternevorbeil" are matched
# fuzzily.
MODI_BEKANNT = ("Sternevorteil", "Aufstieg", "Eigenschaftsgeschenk", "Sphaerenparadies", "Fluss",
                "Koboldschatz", "Giftzone", "Vorherrschaft", "Kombobonus", "3-Sterne-Fantasie",
                "Kombo Mini",  # "Your shop offers only 6 units. Fighting units cannot be
                                # moved until they are merged."
                # Newer modes (OCR variants such as "Grabisstarb", "ElixiecFest", "Klarer Ceist")
                "Gratisstart", "Elixierfest", "Klarer Geist", "Schadensfeld", "Abgrundfeld",
                # Texts taken from mode window captures
                "Vier Sterne", "Sprungfeld",
                # Season 12 training modes (OCR "Mombo-Training", "Eigenschafustraining"): merge training = elixir orb
                # 1/2/3 on merge 1/2/3, trait training = 1/3/10 elixir on trait level 1/2/3, trade training = 2/3/4
                # elixir for selling a 2-star unit (1st/2nd/3rd sale)
                "Kombo-Training", "Eigenschaftstraining", "Tauschtraining", "Handelstraining",
                "Schlauer Handel", "Erste Wahl", "Eigenschaftenattrappe", "Monsterdrink", "Bank der Pandora",
                "Letztes Gefecht", "Du gehoerst mir", "Feldtraining", "Gebaeudetraining", "Ausruestungstraining")
# Ascension = rightmost bench slot (health bar x of the bench units 135/191/247/303/358)
AUFSTIEG_X = 358
# Poison mode: "From round to round more tiles turn poisonous. Units on them take damage over time." Poison glows
# light yellow-green, starting at the edge. The AI used to put ranged units in the back row, the first poison row.
# Real hex grid of the own half; unit health bars sit ~28 px above the tile centre.
# Poison is brighter and more saturated than light tiles (S 180+, V 245+ vs S 160, V 200): share S>170, V>225 is
# 0.58-0.88 on poison (pulsing, weak 0.2), 0.05-0.2 with a unit on it, 0.00 on 40 normal boards.
GITTER = [(x, 568) for x in (170, 226, 282, 334, 388)] + [(x, 606) for x in (141, 197, 253, 309, 365)] + \
         [(x, 645) for x in (170, 226, 282, 334, 390)] + [(x, 687) for x in (139, 196, 253, 311, 366)]
GIFT_PROFILE = Merkmal("gift_profile", "all")  # avoiding poison won its first game
                              # (13 poison tiles, 3x GIFT-FLUCHT), place 4 twice before
# Modes that reward merging (texts from the blue window): star advantage (more stars = more damage, less taken),
# dominance (3/4 star bonus HP/damage), combo bonus (free 1-star base unit on merge), 3-star fantasy (3 stars +100 % HP,
# +50 % damage). 2+ two-star units at end of R3 -> place 2.59 (n=29), none -> 3.14 (n=14). Merge before a new boss there.
VEREIN_MODI = ("Sternevorteil", "Vorherrschaft", "Kombobonus", "3-Sterne-Fantasie", "Vier Sterne", "Kombo-Training")
# Use the game modes; high-star units often beat good combos.
# "Four stars": the unit pool is doubled and more units are in the shop (OCR variants "Vier Sberne", "Wier Scerne").
# More copies in the shop = merging pays twice -> merge mode.
# "Clear mind": an empty bench at round end gives +2 elixir next round. The bench was occupied at round end in about
# half of all rounds. At round end (RUHE) sell bench units without a partner (1 star, no same name on board/bench) if
# that empties the bench. Copies on the way to 3 stars stay.
KLAR_PROFILE = Merkmal("klar_profile", "all")
# A/B per game: the old plan gave a NEW boss 950 points, ahead of every merge (only 3 stars go first). Data from 351
# games with R4: 2-star units at R4 2 -> place 3.05, 3 -> 2.72, 4+ -> 2.20; 4-5 cost units bring no benefit.
# verein_vor_boss=1 (boss only 560, i.e. after arrow/pair, before filling) on even games (A), old plan on odd (B).
VVB_AB_PROFILE = Merkmal("vvb_ab_profile", "off")
# A/B result: vvb on n=16 place 2.25, top 2 62 % | old n=16 2.94, top 2 25 %, permutation p 0.05 -> merge before a new
# boss is fixed on all profiles.
VVB_FEST_PROFILE = Merkmal("vvb_fest_profile", "all")
# The "clear mind" +2 elixir was NEVER seen in the data: income after an empty bench n=56 mean 6.46, mostly +6 as in any
# mode; the elixir festival shows +8 with the same measurement. Selling for the bonus only costs elixir -> off. Code stays.
KLAR_GEIST_PROFILE = Merkmal("klar_geist_profile", "off")
# On all profiles. Merges by R3 0 -> place 3.26, 2 -> 2.12 (n=107).
VEREIN_PROFILE = Merkmal("verein_profile", "all")
# "Combo mini": "Your shop offers only 6 units. Fighting units cannot be moved until they are merged." Few unit types
# = many duplicates; merging is the way forward there.
VEREIN_MODI_TEST = ("Kombo Mini",)
# "Trait gift": +1 elixir per active trait at round end. A buy that activates a trait (2/4/6 different units) pays 1
# elixir every following round. Duplicates do not count; the noble/goblin/undead penalty is dropped there.
GESCHENK_PROFILE = Merkmal("geschenk_profile", "experimental")
GESCHENK_BONUS = 3.0
# "Free start": the first unit bought each round is free. The shop shows price 0 everywhere until the first buy and the
# elixir stays. The bot chose by normal price (fuell_billig: cheapest filler) and waited 5 s for a "shop card without
# price" in R3 (digit 0 has no template). Both observed games ended in place 4.
# Now: first buy per round = most valuable card (3 stars > 2-star boss > new boss > merge > most expensive), also for the
# bench (sale returns price - 1).
# Enabled on all profiles; only some accounts ever get this mode.
GRATIS_PROFILE = Merkmal("gratis_profile", "all")
LERN_PROFILE = Merkmal("lern_profile", "off")
LERN_AB = 4
LERN_MAX = 3
# Early trait: in round 1 (3 units) an active trait (2 equal) won 80-85 %, without 64-68 %; noble 93-96 %, undead
# 33-50 %. With 2 units it was almost never active. Cause: the starting unit was unknown (info only with a full team),
# eig_bonus 0.5 vs cost difference, penalty -1.5 for noble/goblin. Offline (64 real R1 shops): if the starting unit's
# trait is known the old logic already picks the matching trait 54x -> main bug = starting unit unread. Fix START_INFO:
# read the starting unit in R1 before buying.
# Strategy FRUEH_EIG (R1-R2 level 2 of a trait except undead +FRUEH_EIG_BONUS, no penalty; offline 64/64).
START_INFO_PROFILE = Merkmal("start_info_profile", "all")
FRUEH_EIG_PROFILE = Merkmal("frueh_eig_profile", "all")  # pair rate 67 % instead of 44 %, average place with pair 2.96 instead of 3.56
# Under load (5 game apps) one pass takes ~3 s, the good-luck message 4-6 s, START-INFO 3.5-4 s -> round 1 (~21 s
# placement) ended without a buy in 7 of 7 games, then place 4. The good-luck message now goes in the first fight (button
# found on 80/80 captures), START-INFO only in the first START_INFO_SEK.
GLUECK_KAMPF_PROFILE = Merkmal("glueck_kampf_profile", "all")
START_INFO_SEK = 9.0
FRUEH_EIG_RUNDEN = 2
FRUEH_EIG_BONUS = 3.0
EIG_LEISTE_PROFILE = Merkmal("eig_leiste_profile", "all")
EIG_LEISTE_DATEI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eig_leiste.npz")
EIG_LEISTE_MIN = 0.85
EIG_LEISTE_ABSTAND = 0.15
# One emulator capture costs 1.4-2.0 s under load (capture ~0.9 s + transfer of 2 MB ~1.2 s), the whole image analysis
# only 0.3 s. BUY->BUY took 3.0 s (median) because each buy needed two captures. Now: if the check capture already shows
# the complete buy (new bench unit, elixir deducted, all three shop cards recognised), it becomes the next frame. Not after
# merge/cycle/learning buy/free buy (animation or further action).
# Also with a new board unit if the team display in the check capture shows exactly one more unit. Team reading (EasyOCR
# ~0.28 s) only once per frame: cache for the last read frame.
VORBILD_PROFILE = Merkmal("vorbild_profile", "all")
VORBILD_MAX_S = 1.0
# Team display x/y via digit templates instead of EasyOCR. EasyOCR cost ~0.28 s per frame and misread 1724 stored
# digits ('' instead of 4/7/1/3 188x, '0' instead of 4 15x, '7' instead of 3 23x); 66 of 862 displays came out wrong.
# Templates 12x18 (mean per digit 1-8): smallest margin to the second-best digit 0.31, hole count always matches.
# Uncertain (correlation < 0.70, margin < 0.25, aspect or holes off, 0/9 without template) -> EasyOCR as before.
# Full-frame reading with 0/1 blobs (display dimmed/covered) gave 3 results on 338 frames, 2 wrong -> dropped (None).
TEAM_VORLAGEN_PROFILE = Merkmal("team_vorlagen_profile", "all")
TEAM_VORLAGEN_DATEI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "team_ziffern.npz")
TEAM_VORLAGE_MIN = 0.70
TEAM_VORLAGE_ABSTAND = 0.25
TEAM_SEITE_RAND = 0.08
TEAM_LOCHER = {"1": 0, "2": 0, "3": 0, "4": 1, "5": 0, "6": 1, "7": 0, "8": 2}
# Captures in the placement phase via the MuMu frame interface (mt_nemu.py): ~40 ms instead of 1.4-3.4 s via ADB, and the
# frame is fresh (ADB shows a 0.7-1.5 s old state on arrival). The buffer is the bilinear 4x upscale of the 540x960
# frame; mt_nemu reverses it (difference to the ADB capture 0.10, detection on 28 still pairs identical up to 1-2 px).
# Each display is checked against ADB captures (a frozen display stays on ADB).
# Only allowed in runde(); lobby, menus and the mode star always via ADB. Also fixed in mt_elixier: 1-2 px wide edge
# strokes are no digit (42 of 4000 stored frames read None instead of the right value).
NEMU_PROFILE = Merkmal("nemu_profile", "all")
START_NAMEN = {("adel", True): ("Ritter",), ("adel", False): ("Prinzessin",),
               ("clan", True): ("Barbar",), ("clan", False): ("Bogenschuetzin",),
               ("untot", True): ("Koenigsgeist",), ("untot", False): ("Bomber",),
               ("kobold", True): ("Kobold",), ("kobold", False): ("Speerkobold", "Blasrohrkobold"),
               ("wald", False): ("Feuerwerkerin", "Magieschuetze")}


def wabe(x: int, y: int) -> tuple[int, int]:
    return min(GITTER, key=lambda g: (g[0] - x) ** 2 + (g[1] - y) ** 2)


def ist_fluss(bild, p) -> bool:
    """River tile = turquoise, hue 80-110 at saturation > 60 (also in the dimmed start frame)."""
    x, y = p
    hsv = cv2.cvtColor(bild[y - 8:y + 8, x - 10:x + 10], cv2.COLOR_BGR2HSV)
    return float(((hsv[..., 0] > 80) & (hsv[..., 0] < 110) & (hsv[..., 1] > 60)).mean()) > 0.6


def ablage(u) -> tuple[int, int]:
    """Drop point for items = hex centre below the unit. Before: unit point + 12; large figures carry their bar higher, so + 12
    lay closer to the hex behind (super P.E.K.K.A 48 of 53 'without effect', giant skeleton 7/7, super mega knight/monk only
    at y <= 534). The tree + P.E.K.K.A combo almost never came together that way.
    """
    if u.bank:
        return u.x, u.y + 12
    return wabe(u.x, u.y + 28)


def gift_anteil(bild, g) -> float:
    x, y = g
    h = cv2.cvtColor(bild[y - 14:y + 14, x - 22:x + 22], cv2.COLOR_BGR2HSV)
    return float(((h[..., 0] > 25) & (h[..., 0] < 45) & (h[..., 1] > 170) & (h[..., 2] > 225)).mean())


def modus_name(roh: str) -> str:
    t = "".join(ch for ch in roh if ch.isalpha() or ch in " -")
    tl = t.strip().lower()
    # Two mode titles contain the game name; they get neutral keys (poison zone, river).
    if tl.startswith("battle") and len(tl) >= 9:
        return "Giftzone"
    if tl.endswith("fluss") and len(tl) > 6:
        return "Fluss"
    wert, m = max((difflib.SequenceMatcher(None, t.lower(), m.lower()).ratio(), m) for m in MODI_BEKANNT)
    return m if wert > 0.75 else t.strip()


MODUS_TPL_DATEI = os.path.join(os.path.dirname(__file__), "..", "..", "runtime", "data", "merge", "modus_tpl.npz")
MODUS_SYMBOL_MIN = 0.8
_MODUS_TPL = None


def modus_symbol(bild):
    """(mode or None, best score) from the hexagon symbol bottom right, search window +-6 px."""
    global _MODUS_TPL
    if _MODUS_TPL is None:
        d = np.load(MODUS_TPL_DATEI)
        _MODUS_TPL = {modus_name(k): d[k] for k in d.files}
    s = cv2.cvtColor(bild[837:873, 402:438], cv2.COLOR_BGR2GRAY)
    best, name = 0.0, None
    for k, arr in _MODUS_TPL.items():
        for v in arr:
            sc = float(cv2.matchTemplate(s, v, cv2.TM_CCOEFF_NORMED).max())
            if sc > best:
                best, name = sc, k
    return (name if best >= MODUS_SYMBOL_MIN else None), best

# The arm verein_vor_boss=1 hardly got picked after ONE bad game (Thompson: n=1 mean -19 vs n=9 mean +7 -> ~5 %), while
# the analysis clearly favours it (merges by R3: 0 -> place 3.26, 2 -> 2.12). So experimental profiles play the arm fixed
# until it has VVB_TEST_N games; the others are the comparison group.
VVB_TEST_N = 10
STERN_SCHUTZ_PROFILE = Merkmal("stern_schutz_profile", "all")
EIG_SCHUTZ_PROFILE = Merkmal("eig_schutz_profile", "all")
EIG_STUFE_WERT = 2.5
PAARE_PROFILE = Merkmal("paare_profile", "all")
PAAR_BONUS, VIERER_BONUS, HAUPT_MAX = 2.5, 1.5, 0.5
# Spend leftover elixir during the rounds unless a needed expensive unit (e.g. 5 elixir) is in the shop. Seen: 13 elixir
# in the fight with an empty bench, 18 elixir in R5. Spend in placement (nothing else to do) and in the fight; shop,
# prices and elixir are just as readable in the fight.
AUSGEBEN_PROFILE = Merkmal("ausgeben_profile", "all")
# The shop reshuffles completely after every buy -> when filling keep 3 elixir per further free slot
REST3_PROFILE = Merkmal("rest3_profile", "all")  # all profiles
# Items by effect (wand/glass/blessing not on the strongest carrier, spyglass/prince lance on ranged units)
ITEM_PROFILE = Merkmal("item_profile", "all")  # after 8 games place 1.88 (before 2.45-2.76) -> all profiles
ITEM_NEU = ("weg", "egal", "opfer")
AUSNUTZEN_PROFILE = Merkmal("ausnutzen_profile", "stable")
AUSNUTZEN_N = 30  # only once EVERY arm of the parameter has this many games
# Also NUR_TEST parameters whose arms all have >= AUSNUTZEN_N games. They used to be removed for exploiting profiles,
# which then silently played the default, for zyklus_reserve the clearly weaker arm (0: -2.05 n=88, 1: +2.31 n=122).
KAMPF_KAUF_MAX = 8
# Buy during the fight too. Placement spends almost everything (mean 1 elixir left), but new elixir arrives during the
# fight. The fight used to buy only copies of own troops (0.07 buys/round). Now also: a card of a trait already >= 2x in
# the team, cost >= 3, while >= 3 bench slots are free; placement can use it via staerker/swap.
KAMPF_EIG_PROFILE = Merkmal("kampf_eig_profile", "off")  # reverted: 24 games mean 3.00 vs 1.95 without (only 3 trait buys)
# laden_eig() returns None during the fight (all three cards without trait) -> table from all logged BUY lines (most
# common trait per name, n >= 400)
NAME_EIG = {"Banditin": "wald", "Barbar": "clan", "Blasrohrkobold": "kobold", "Bogenschuetzen-Koenigin": "clan",
            "Bogenschuetzin": "clan", "Bomber": "untot", "Boss-Banditin": "wald", "Feuerwerkerin": "wald",
            "Goldener Ritter": "adel", "Hexe": "untot", "Kobold": "kobold", "Koboldmaschine": "kobold",
            "Koboldvernichter": "kobold", "Koenigsgeist": "untot", "Koenigsriese": "adel", "Magieschuetze": "wald",
            "Musketierin": "adel", "Prinzessin": "adel", "Riese": "clan", "Riesenskelett": "untot", "Ritter": "adel",
            "Skelettkoenig": "untot", "Speerkobold": "kobold", "Walkuere": "clan",
            "Mini-PEKKA": "boss", "Megaritter": "boss", "PEKKA": "boss", "Dunkler Prinz": "boss", "Henker": "boss"}
# Season 12: every unit has a second trait (warrior, tank, ranger, superstar, assassin, blaster). Shop cards show two
# symbols, the old single-symbol reader only sees one -> traits by name from this table.
ZWEIT_EIG = {"Feuerwerkerin": "blaster", "Ritter": "tank", "Bogenschuetzin": "ranger", "Speerkobold": "blaster",
             "Bomber": "blaster", "Barbar": "assassine", "Kobold": "assassine", "Dunkler Prinz": "krieger",
             "Musketierin": "ranger", "Walkuere": "krieger", "Riesenskelett": "tank", "Blasrohrkobold": "ranger",
             "Koboldvernichter": "krieger", "Koenigsgeist": "assassine", "Magieschuetze": "ranger", "PEKKA": "superstar",
             "Henker": "blaster", "Mini-PEKKA": "assassine", "Megaritter": "tank", "Koenigsriese": "superstar",
             "Banditin": "assassine", "Riese": "tank", "Hexe": "superstar", "Prinzessin": "blaster",
             "Koboldmaschine": "superstar", "Skelettkoenig": "krieger", "Goldener Ritter": "krieger",
             "Bogenschuetzen-Koenigin": "superstar", "Boss-Banditin": "tank"}
ZWEIT_EIG_PROFILE = Merkmal("zweit_eig_profile", "all")
PLAENE = {
    "tank": ({"Riese", "Ritter", "Megaritter", "Boss-Banditin"},
             {"Magieschuetze", "Bogenschuetzin", "Musketierin"}, {"Boss-Banditin", "Magieschuetze", "Riese"}, 0.5),
    "clan": ({"Bogenschuetzin", "Bogenschuetzen-Koenigin", "Walkuere", "Riese"},
             {"PEKKA", "Mini-PEKKA"}, {"Walkuere", "Bogenschuetzin", "Bogenschuetzen-Koenigin"}, 0.3),
    "adel": ({"Goldener Ritter", "Musketierin", "Ritter", "Prinzessin"},
             {"Dunkler Prinz", "Mini-PEKKA", "Boss-Banditin", "Feuerwerkerin"}, {"Goldener Ritter"}, 0.0),
    "ass": ({"Mini-PEKKA", "PEKKA", "Dunkler Prinz", "Megaritter"},
            {"Goldener Ritter", "Walkuere", "Musketierin"}, {"PEKKA", "Walkuere"}, -0.2),
}
PLAN_PROFILE = Merkmal("plan_profile", "all")
AUFGABE_PROFILE = Merkmal("aufgabe_profile", "all")  # claim ruler quest rewards (mt_aufgabe)
AUFGABE_MAX = 5  # opening attempts per phase
PLAN_KERN, PLAN_HILFE, PLAN_STERN = 0.8, 0.4, 0.4  # elixir value of core / support unit, per star of a carry
PLAN_AB, PLAN_WECHSEL = 2.0, 1.0  # score from which a plan counts; lead another plan needs to take over


def plan_punkte(plan: str, einheiten) -> float:
    """How well the own units fit a target board (different names, more stars count more)."""
    kern, hilfe, _, start = PLAENE[plan]
    beste = {}
    for u in einheiten:
        if u.name:
            beste[u.name] = max(beste.get(u.name, 0), u.sterne)
    return start + sum((1.0 if n in kern else 0.6) * (1 + 0.8 * (max(1, st) - 1))
                       for n, st in beste.items() if n in kern or n in hilfe)


def plan_waehlen(alt: str | None, einheiten) -> str | None:
    """Target board for the current units; keeps the old one unless another is clearly ahead."""
    p = {k: plan_punkte(k, einheiten) for k in PLAENE}
    neu = max(p, key=p.get)
    if alt in p and p[alt] >= PLAN_AB and p[neu] < p[alt] + PLAN_WECHSEL:
        return alt
    return neu if p[neu] >= PLAN_AB else None


def plan_bonus(plan: str | None, name, sterne: int = 1) -> float:
    if plan not in PLAENE or not name:
        return 0.0
    kern, hilfe, traeger, _ = PLAENE[plan]
    if _V178["neu"] and plan == "tank":
        w = TANK_KERN_WERT if name in kern else TANK_HILFE_WERT if name in hilfe else 0.0
        return w + (PLAN_STERN * max(1, sterne) if name in traeger else 0.0)
    w = PLAN_KERN if name in kern else PLAN_HILFE if name in hilfe else 0.0
    return w + (PLAN_STERN * max(1, sterne) if name in traeger else 0.0)
STUFEN_ZWEIT = (2, 4)
# ORDNEN targets from GITTER instead of the old points (270,600)/(x,700), which lay between two hexes or at the bench
# edge (32 of 323 ORDNEN without effect). SETZE (99 % OK) keeps the old points.
# Reverted after 8 games (mean 3.13 vs 2.18 before); mechanically fine, but suspect your own change first. Code stays,
# profile empty.
ORDNEN_PROFILE = Merkmal("ordnen_profile", "off")
# ORDNEN only into the reliable GITTER rows. Without effect: melee at (x,600) 13-19 %, row 568 22 %, row 606 8 %; ranged at
# (x,700) 11 %, row 645 7 %. If nothing is free there: old points.
# On all profiles after 8 games mean 2.63 (3.38 before); ORDNEN without effect 2/17 (both 1-5 s before the fight) vs
# 4/15 with the old points.
ORDNEN_REIHEN_PROFILE = Merkmal("ordnen_reihen_profile", "all")
ORDNEN_NAH = (606,)
ORDNEN_FERN = (645, 687)
# Goblin treasure is the weakest mode (place ~3.1, about 2 lives more lost in R1-R3 than good modes). On 3 of 3 fight
# captures the enemy chest stands in the front rows (y 485-525), ours always at the back centre (253,687).
# Test: drag the own chest into the front row (tank like the opponents).
TRUHE_VOR_PROFILE = Merkmal("truhe_vor_profile", "all")  # with chest in front place 2.58 (n=65),
#                                     without 2.80 (n=50); overall both equal (2.60 / 2.57) -> all profiles
# River mode: the three river tiles heal 3 % HP/s but are turquoise (H~95) instead of green; ist_gras() always rejected
# them -> never a unit on them. Now: drag the strongest melee units onto free river tiles first. Mode average so far:
# 3.04 (n=28) and 2.85 (n=26).
FLUSS_VOR_PROFILE = Merkmal("fluss_vor_profile", "experimental")
FLUSSFELDER = ((170, 568), (282, 568), (388, 568))
# Spread ranged units instead of packing them in the middle. Strategy guides: spread out when facing AoE, separate ranged
# units so one splash hit does not catch all. They used to go to HINTEN (270,700),(214,700),(326,700) = three adjacent
# hexes in the middle.
# Now: free slot with the fewest own ranged units in neighbouring hexes (< 75 px), then back, then middle.
# With the spread 11 games mean 1.91 vs 3.3 without in the same period.
# Re-run as A/B per game (even = spread, odd = old) because before/after comparisons were skewed.
FERN_VERTEILT_PROFILE = Merkmal("fern_verteilt_profile", "all")  # A/B profiles only (FERN_AB_PROFILE)
FERN_NACHBAR_PX = 75
# A/B per game: even game number (self.spiele) spread, odd old order. Time of day and opponent strength skew before/after
# comparisons, a per-game switch does not. Analysis: "Spiel N" -> next PLATZ.
FERN_AB_PROFILE = Merkmal("fern_ab_profile", "stable")
# A/B end: spread (even) n=43 place 2.77 top 2 44 %, old order (odd) n=46 place 2.48 top 2 50 % (permutation p 0.12).
# That profile plays only the old order; the other stays spread (mean 1.43).
# The learner kept pulling clearly bad arms (last 40 games: jagd_rest=2 7x, places 3-4; boss_bonus=4.0 4x). Arms with mean
# + AUSSORT_SE standard errors below the best arm's mean are replaced by the best arm.
AUSSORT_PROFILE = Merkmal("aussort_profile", "experimental")
AUSSORT_SE = 1.0
# Early value per unit (ki_modell.einheit_frueh, learns after every game on all profiles) adds to buy and board strength
# in R1-R3.
# Effect reverted: 7 games mean 3.29 (2.63 before) vs 2.43 without in the same period. Learning continues (ki_modell),
# effect off so the buy-first change can be measured cleanly.
FRUEH_PROFILE = Merkmal("frueh_profile", "off")
FRUEH_RUNDEN = 3
# Buy and sell much faster; duplicate troops are almost never good, and neither is unused elixir. Seen: R5 with 19 elixir
# unused and 2x P.E.K.K.A on the board. Placement (~30 s) went to placing, items, 6 info windows and swaps; R4 without a
# buy, R5 first buy 6 s before the fight. Now: buy right after orbs/placing, before equipment and swaps; merges first
# without an info window; a bench unit whose troop already stands on the board is only placed if no buy is affordable,
# and takes no free slot for kauf_wahl.
KAUF_SOFORT = ("drei", "pfeil", "paar", "ziel", "boss", "gratis")  # free start
# 2-star troops sat on the bench while 1-star troops were on the board (three rounds in one case). Order was buy/cycle ->
# item -> swap; the swap came in the last 3 s ("get ready for battle", 2 s left) every time and failed. Now: star swap
# before buys without merge and before items. Merge, 3 stars, pair and target buy after sale stay ahead.
STERN_ZUERST_PROFILE = Merkmal("stern_zuerst_profile", "all")
STERN_VOR = ("drei", "pfeil", "paar", "ziel", "verkauf_fuer")
# Swaps with equal stars only came after all buys: a unit bought early, then 2 more buys, a cycle sale and an info
# window -> swap only 4 s before the fight -> UNSICHER, the unit stayed on the bench. In a day 76 / 58 UNSICHER swaps
# (all at fight start), 45 / 29 swaps <= 4 s before the fight. A swap does not reshuffle the shop, so the deferred buy
# stays possible.
# Now: every clearly better swap (like step 3: more stars or strength + 0.75) before cycle/staerker/kopie/bank; merges,
# 3 stars, pair, target buy and sale-for stay ahead (STERN_VOR).
TAUSCH_ZUERST_PROFILE = Merkmal("tausch_zuerst_profile", "all")
# R1 bought a boss bandit (4) 1 s after phase start -> 1 left, team 2/3, -3 lives. The third card (knight 2, noble) had no
# price yet under the fading VS overlay; with a readable knight kauf_wahl picks the knight (3 left, team 3/3). Now: in the
# first UNLESBAR_SEK of a round wait briefly for a priceless shop card (at most UNLESBAR_MAX passes), except for
# merge/3 stars/boss/target.
UNLESBAR_SEK = 6.0
LUECKE_PFEIL_PROFILE = Merkmal("luecke_pfeil_profile", "off")
# Sell by dragging onto the shop (below the bench)
ZIEH_VERKAUF_PROFILE = Merkmal("zieh_verkauf_profile", "all")
# Short drag also for SETZE/TAUSCH/ORDNEN/AUFSTIEG. Drag sale: 0.7-0.9 s instead of ~3 s, 4/4 OK. Before: SETZE 99.5 %,
# ORDNEN 89 %, ~430 swaps each.
ZUG_KURZ_PROFILE = Merkmal("zug_kurz_profile", "all")
TAUSCH_GLEICH = 0.72
UNLESBAR_MAX = 4
# After every buy the shop reshuffles and the new cards appear briefly ENLARGED (fade-in animation). A capture in that
# window reads neither name (correlation 0.3-0.7) nor symbol -> UNREADABLE, kauf_wahl skips the card and buys something
# else at once (mostly cycle) -> new shop, card gone. 61 of 66 UNREADABLE captures were the fade-in; still captures (1731
# affordable cards) never showed the pattern. Now: for such an affordable card, before a non-instant buy
# (fuellen/kopie/staerker/zyklus/lernen) re-read up to ANIM_WARTE_MAX x ANIM_WARTE_PAUSE s.
ANIM_WARTE_PROFILE = Merkmal("anim_warte_profile", "all")
ANIM_WARTE_MAX = 3
ANIM_WARTE_PAUSE = 0.3
ANIM_WARTE_REST = 4.0  # not anymore when fewer seconds than this remain until the drag lock
ACE_PROFILE = Merkmal("ace_profile", "off")
ACE_AB = Merkmal("ace_ab", "experimental")
ACE_RUNDEN = (2, 3)

NUR_TEST = ("boss_ab", "boss_vorrang", "zyklus_reserve", "fuell_warte", "leben_alles", "verein_vor_boss")
# New bandit parameters start on experimental profiles; the others use the old value.
# fuell_billig became a bandit arm on all profiles after 28 games (13x top 2)

KOSTEN = {"Barbar": 2, "Bogenschuetzin": 2, "Bomber": 2, "Feuerwerkerin": 2, "Ritter": 2, "Speerkobold": 2, "Kobold": 2,
          "Blasrohrkobold": 3, "Koenigsgeist": 3, "Magieschuetze": 3, "Koboldvernichter": 3, "Musketierin": 3,
          "Riesenskelett": 3, "Walkuere": 3, "Dunkler Prinz": 3, "PEKKA": 3, "Henker": 3,
          "Koenigsriese": 4, "Banditin": 4, "Riese": 4, "Hexe": 4, "Prinzessin": 4, "Koboldmaschine": 4,
          "Mini-PEKKA": 4, "Megaritter": 4,
          "Bogenschuetzen-Koenigin": 5, "Boss-Banditin": 5, "Goldener Ritter": 5, "Skelettkoenig": 5}
NAMEN = list(KOSTEN)
# Ace (Ass) has the purple symbol the reader calls "boss"; all former boss logic now applies to these units
BOSSE = {"Mini-PEKKA", "Megaritter", "PEKKA", "Dunkler Prinz", "Henker"}
# The boss shop card shows the boss, but karte_name only reports "Boss". The 6 boss templates belong to fixed bosses (522
# boss cards: margin to the second-best boss template >= 0.44). Example: super P.E.K.K.A 1 star on the board, P.E.K.K.A in
# the shop (5 elixir, no green arrow) -> musketeer bought instead of the 2-star P.E.K.K.A.
BOSS_VORLAGEN = {}  # season 12: no boss shop cards any more, every Ace card has its own template
# Template 53 = super hog rider (mean of 3 learning-buy shop captures, r 0.86-1.0 among each other). Matches 109/236
# UNREADABLE captures (r >= 0.7, nothing between 0.6 and 0.75), 0 conflicts with 6962 recognised shop cards (max r 0.29).
# Template 52 = super dark prince (found via learning buy: INFO 'Super-Dunkler-Prinz' eig=boss). Matches 48/102 UNREADABLE
# 5-cost captures (r 0.88-1.0) + 37 further unreadable shop cards, 0 conflicts with recognised cards (1859). Never bought
# before -> the boss plan was missing a boss.


def boss_name(bild, i):
    """Name of the boss on shop slot i or None (no boss card)."""
    x = LADEN_X[i]
    ab = bild[852:905, x - 28:x + 28]
    if not isinstance(ab, np.ndarray) or ab.shape[:2] != (53, 56):
        return None
    g = cv2.cvtColor(ab, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if g.std() < 12:
        return None
    v = (g - g.mean()) / g.std()
    r = (_KTPL * v).mean(axis=(1, 2))
    k = int(np.argmax(r))
    if str(_KLAB[k]) != "Boss" or r[k] < 0.7 or not BOSS_VORLAGEN:
        return None
    return BOSS_VORLAGEN.get(max(BOSS_VORLAGEN, key=lambda j: r[j]))
# Ranged units -> back row (bosses/melee in front)
FERN = {"Mini-PEKKA", "Musketierin", "Bogenschuetzin", "Prinzessin", "Feuerwerkerin", "Blasrohrkobold", "Speerkobold",
        "Bomber", "Hexe", "Henker", "Bogenschuetzen-Koenigin", "Magieschuetze", "Koboldvernichter"}
STUFEN = {"adel": (2, 4, 6), "wald": (2, 4, 6), "clan": (2, 4, 6), "kobold": (2, 4, 6), "untot": (2, 4, 6)}
NUTZER_EIG = ("clan", "adel", "wald")
NUTZER_MALUS = 1.5
STERNE_PLAN_PROFILE = Merkmal("sterne_plan_profile", "all")
# A full bench brings little because no new units can be bought. In R7+ the bench held 4-5 units at round end in 32-40 %
# of rounds and elixir was left (>= 3 elixir in 27 % of those rounds, otherwise 3 %). Full bench = no buy = no new shop.
# Content: 32-44 % without partner, 20-30 % 1-star copies (copies of 3-star units were bought too: 12 of 60 copy buys; 4
# stars were never read, a 3-star giant lay on board AND bench without merging), 23-27 % 2 stars without a board slot.
# AUFRAEUMEN only sold at 5 and only 1-star units without a board partner.
# Now: no more copies of 3-star units; sell bench units of a troop that has 3 stars; sell units without a partner that
# are not stronger than the weakest board unit from 3 bench units or from round 5 (until round 4 the strongest stays as a
# replacement for the next team slot); with a full bench always the weakest 1-star unit.
BANK_LUFT_PROFILE = Merkmal("bank_luft_profile", "all")
ZYKLUS_FRUEH_PROFILE = Merkmal("zyklus_frueh_profile", "off")  # reverted (2.585 vs 2.525)
R1_WAHL_PROFILE = Merkmal("r1_wahl_profile", "off")  # reverted (2.585 vs 2.525)
R1_GUT = ("Magieschuetze", "Blasrohrkobold", "Musketierin")
R1_SCHLECHT = ("Walkuere", "Koenigsriese")
BANK_POOL_PROFILE = Merkmal("bank_pool_profile", "off")  # reverted (2.585 vs 2.525)
BANK_POOL_MAX = 3
BANK_POOL_BIS = 4
# Do not buy a troop and sell it again while e.g. 10 elixir is left; sell only when space or elixir is needed, since early
# sales cost matches and elixir. Cycle/spend buys now stay on the bench while at most BEHALTEN_MAX_BANK units lie there
# afterwards (copy/staerker need < 4). Bench air sells units without a partner only from 4 bench units (space needed).
BEHALTEN_PROFILE = Merkmal("behalten_profile", "all")
BEHALTEN_MAX_BANK = 3
UMWAELZEN_PROFILE = Merkmal("umwaelzen_profile", "all")
UMWAELZEN_AB, UMWAELZEN_REST = 5, 3  # round, elixir that stays
# Ruler with +1 elixir per merge: each merge returns 2 elixir instead of 1 there (arrow/pair before filling is more
# affordable)
from engine.merge.merkmale import VEREIN_ELIX  # noqa: E402  (by hero: merge.hero)
EMPRESS_MAX = 5  # season 12: spirit empress gives +1 elixir for at most 5 merges per round
BEHALTEN_ELIX_PLATZ = 6  # make room with a full keep-bench from this much elixir
BANK_LUFT_AB = 3  # from this many bench units sell units without a partner (the bench has 5 slots)
BANK_LUFT_MAX = 5  # at most this many bench air sales per round
# Buy and swap contradicted each other. kauf_wahl compared a shop card with the weakest board unit overall (also 2/3 stars
# and buildings), while tausch_wahl only lets a 1-star unit onto the board for a 1-star unit (no building, no copy of a
# board troop) and counted traits only on some profiles. "staerker" in R4+ reached the board in only 41-66 % of cases;
# buys after VERKAUF FUER with a full bench in 12-17 %; the rest lay on the bench and was sold later. Now the swap decides:
# "staerker" and sale-for-buy only if tausch_wahl would swap the card for a board unit (gain > 0.75 or > 1.5); bench air
# sells units without a partner that the swap would not let onto the board.
# Also VERKAUF FUER on an arrow: bench units bought this round too (a unit just bought as "staerker" while the 3-star
# copy lay in the shop with 0 elixir -> 3 stars only in R4; 33 such phases), but no unknown bench unit while the 1-star
# partner is unknown (it could be the partner).
TAUSCH_KONSEQUENT_PROFILE = Merkmal("tausch_konsequent_profile", "all")
# Two swap bugs.
# a) Target: the swap dragged to unit point + 12. Large figures carry their bar higher (mount, giant) -> the point lay in
#    the hex above (empty or another unit). Super dark prince 0 of 11 swaps succeeded, royal giant 7 of 34 without effect;
#    board y 530-539 9 % without effect, 540-549 0.5 %. Items solved this already (target = hex centre) -> now the swap too.
# b) Time: 17-24 % of swaps came only after the drag lock ("get ready", UNSICHER) and failed 76-91 % of the time. Before
#    each one ~9-10 s of info windows, among them a check of the board unit (~2.5 s) that found only 3 wrong names in
#    69-89 swaps. Successful/UNSICHER by seconds since phase start: R1 <=16/>=15, R2 <=19/>=20, R3 <=23/>=22, R4 <=26/>=22,
#    R5 <=28/>=25, R6 <=31/>=29, R7+ <=31/>=31. With less than TAUSCH_KNAPP_SEK left before the lock the bot swaps without
#    info windows using what it knows (no unknown board unit as victim).
TAUSCH_WABE_PROFILE = Merkmal("tausch_wabe_profile", "all")
TAUSCH_ZEIT_PROFILE = Merkmal("tausch_zeit_profile", "all")
SPERRE_SEK = (15.5, 19.5, 22.5, 25.5, 28.5, 31.0, 33.0)  # round 1..7+: seconds from phase start until the drag lock
TAUSCH_KNAPP_SEK = 6.5  # info window 2-4 s + drag until drop ~2 s + reserve
VEREIN_RESERVE_PROFILE = Merkmal("verein_reserve_profile", "off")
VEREIN_RESERVE = 3
VEREIN_RESERVE_RUNDEN = (2, 3)
# "staerker" should replace a weaker board unit in THIS round. With < 4 s to the drag lock the bought unit reached the
# board 0 of 47 times (4-6.5 s: 6 of 25, >= 9 s: 65 of 105) and sat out the fight on the bench. Then better save elixir
# (it carries over; KAMPF-KAUF stays available for merges in the fight).
# Off on all profiles for the same reason as above (works against the star value rule).
STAERKER_ZEIT_PROFILE = Merkmal("staerker_zeit_profile", "off")
STAERKER_ZEIT_SEK = 4.0
STERNWERT_PROFILE = Merkmal("sternwert_profile", "all")
STERNWERT = {"Musketierin": 0.8, "Megaritter": 0.6, "Boss-Banditin": 0.6, "Bogenschuetzin": 0.5, "Bomber": 0.4,
             "Ritter": 0.4, "Walkuere": 0.3, "Skelettkoenig": 0.3, "Bogenschuetzen-Koenigin": 0.3, "Riese": 0.2, "PEKKA": 0.2,
             "Dunkler Prinz": -0.3, "Mini-PEKKA": -0.6, "Feuerwerkerin": -0.5, "Prinzessin": -0.4, "Speerkobold": -0.4}
STERNWERT_TABELLEN = {
    "Megaritter": 0.6, "Ritter": 0.6, "Musketierin": 0.6, "PEKKA": 0.5, "Boss-Banditin": 0.5, "Bogenschuetzin": 0.4,
    "Hexe": 0.3, "Bomber": 0.2, "Barbar": 0.2, "Walkuere": 0.1, "Bogenschuetzen-Koenigin": 0.1, "Feuerwerkerin": -0.1,
    "Skelettkoenig": -0.1, "Mini-PEKKA": -0.2, "Riese": -0.2, "Koboldmaschine": -0.2, "Kobold": -0.3,
    "Blasrohrkobold": -0.3, "Banditin": -0.4, "Prinzessin": -0.4, "Speerkobold": -0.5, "Koenigsgeist": -0.5}
ASS_AB_PROFILE = Merkmal("ass_ab_profile", "all")
ASS_PAAR_FAKTOR = 0.0
WEICH_MALUS = 1.5
WEICH = {"Kobold", "Koenigsgeist", "Barbar", "Dunkler Prinz", "Walkuere", "PEKKA", "Mini-PEKKA", "Banditin",
         "Koboldmaschine", "Goldener Ritter", "Skelettkoenig"}


PAAR_GEWICHT = {("ranger", 2): (1.5, 0.5), ("ranger", 3): (2.5, 1.5), ("tank", 2): (0.0, 2.0), ("tank", 3): (0.0, 2.0),
                ("clan", 2): (0.5, 0.0), ("adel", 2): (0.5, 0.5), ("kobold", 2): (-2.5, -1.0),
                ("assassine", 2): (-2.5, -2.0), ("superstar", 2): (-2.0, -2.5), ("untot", 2): (-1.5, -1.5),
                ("krieger", 2): (-0.5, -1.0)}


def paar_gewicht(eig, n, runde) -> float:
    return PAAR_GEWICHT.get((eig, n), (0.0, 0.0))[1 if runde >= 5 else 0] if _V178["alt181"] else 0.0


def weich_malus(name, andere) -> float:
    """Malus for a soft melee unit if another one already stands on the board (andere = names of the other board units)."""
    if not _V178["alt181"] or name not in WEICH:
        return 0.0
    return WEICH_MALUS * min(2, sum(1 for n in andere if n in WEICH and n != name))


_V178 = {"neu": False, "alt181": False, "los": []}
_V186 = {"neu": False, "los": []}
_V192 = {"drei": False}
_V193 = {"fokus": False, "los": []}
_V194 = {"planer": False}
PLANER_FELD_MIN = 2.5
TURBO = True


def kopie_von_2(u, alle) -> bool:
    """1-star copy of a unit we already own at exactly 2 stars (needed for the third star)."""
    return u.sterne == 1 and bool(u.name) and max((v.sterne for v in alle if v is not u and v.name == u.name), default=0) == 2


MOTOR_AB = 2          # from this round
MOTOR_REST_SEK = 5.0  # stop selling this long before the drag lock
MOTOR_MAX = 14        # sales per round


def motor_erloes(u) -> int:
    return (u.kosten or KOSTEN.get(u.name) or 2) * 2 ** (u.sterne - 1) - 1


def motor_wert(u, alle) -> tuple:
    """Motor wert."""
    partner = any(v is not u and v.name == u.name for v in alle)
    return (0 if u.sterne >= 2 and not partner else 2 if partner else 1, -motor_erloes(u))


BANK_ZWEI = 2  # at most this many 2-star units without a partner stay on the bench
REKRUT_WERT = {1: 4.0, 2: 7.5, 3: 8.0}


def bank_keep() -> int:
    """Units that may stay on the bench without being needed."""
    return 5 if _V186["neu"] else BEHALTEN_MAX_BANK


def bank_voll() -> int:
    """From this many bench units nothing more is bought for the bench."""
    return 5 if _V186["neu"] else 4


TANK_KERN = frozenset({"Riese", "Ritter", "Megaritter", "Boss-Banditin"})
TANK_AB = 2
TANK_JAGD_KOSTEN = 4
TANK_KERN_WERT, TANK_HILFE_WERT = 3.0, 1.5
STERNWERT_LEBEN_PROFILE = Merkmal("sternwert_leben_profile", "off")
STERNWERT_LEBEN_AB = Merkmal("sternwert_leben_ab", "experimental")
STERNWERT_LEBEN = {"Magieschuetze": 0.8, "Barbar": 0.4, "Skelettkoenig": -0.5, "Goldener Ritter": -0.5,
                   "Mini-PEKKA": -0.3}
KOBOLD_DECKEL = 2  # from this many goblin units on the board (from round 3) every further goblin buy costs ...
KOBOLD_DECKEL_MALUS = 1.0  # ... this value (buy only; merges via arrow/3* are not affected)

# Card level per account (info window "Level N", checked by hand on captures).
# Merge mode: +2 % HP and +2 % damage per level (public card stats) -> combat power ~ 1.04^(level - 13).
# Opponents are at 12-15. Level 1-2 units have ~60 % combat power.
from engine.merge import mt_aufgabe  # noqa: E402
from engine.merge.merkmale import LEVEL, LEVEL_STANDARD  # noqa: E402,F401  (per account: merge.unit_levels)

# Modifier "decoys": princess/king decoys stand on the own board (info window: 0 elixir, 1500 HP, no attack, "if this
# decoy is destroyed the opponent gets +1 elixir"). The AI counted them as units (team 7/5 -> no slots filled,
# swap/sale on decoys).
# OCR: "Raslel Prinzcssinncnottroppl", "Deze KonigsattRappe"
# Goblin treasure mode: the treasure tent stands as an object on the own board (does not count for the team, 4 s info
# window in R2) -> treat it like a decoy
ATTRAPPE = re.compile(r"attr?[ao]pp|ttr[ao]pp|rappe|roppl|sinnc|nn[ce]n?[ao]tt|gsatt|schatz")  # also an OCR variant of the princess name


def gebaeude(u) -> bool:
    """Modifier building on the own board (OCR 'Gzelt: Magieschiitze', 'Szelt: Koboldschatz')."""
    return bool(u.name) and bool(re.search(r"zelt|schatz|^tesla$", u.name.lower()))


def item_typ(text: str) -> str | None:
    """Item type from the info window text (e.g. 'noble trumpet ... gets the noble trait'). Trait first via the sentence
    'erhaelt die X-Eigenschaft', then names.
    """
    t = text.lower().replace("ö", "o").replace("ü", "u").replace("ä", "a")
    m = re.search(r"(adel|clan|wald|kobold|untot|boss)[- ]*eigenschaft", t)
    if m:
        return "eig:" + m.group(1)
    # search names only in the title ("ring" is inside other words): the title stands right before the durability line
    seg = t.split(" | ")
    h = next((i for i, x in enumerate(seg) if "haltbar" in x), None)
    t = " ".join(seg[max(0, h - 2):h] if h else seg[:2])
    # OCR read "Waldflobe" (1 of 24 items) -> also "waldfl"
    for wort, typ in (("trompete", "eig:adel"), ("horn", "eig:clan"), ("flote", "eig:wald"), ("waldfl", "eig:wald"), ("laute", "eig:kobold"),
                      ("trommel", "eig:untot"), ("maske", "eig:boss"),
                      ("rustung", "tank"), ("schuppe", "tank"), ("schild", "tank"), ("panzer", "tank"),
                      ("klinge", "nah"), ("dolch", "nah"), ("armbrust", "fern"), ("ring", "fern"), ("bogen", "fern"),
                      # Texts from the info windows (thrower spyglass +1 range, prince lance knockback, wand transforms the strongest
                      # opponent, glass/blessing act on the unit's knockout)
                      ("fernrohr", "weg"), ("prinzen", "weg"), ("zaubers", "egal"), ("glas", "opfer"), ("segen", "opfer")):
        if wort in t:
            return typ
    return None


# 728 -> 700. 3-star units are taller; their bar on the bench lies at y 715-728 (88x "board", e.g. a 3-star giant at
# 361,727 after ascension stayed on the bench while the AI bought a witch to fill; 26x ORDNEN "without effect"). Board
# units lie at y <= 685, bench otherwise 725-750.
BANK_Y = 700          # Einheitenpunkt (Balken + 30) unterhalb = Bank
INFO_ZU = (60, 230)  # neutral spot to close the info window


def _norm(t: str) -> str:
    t = t.lower().replace("ä", "ae").replace("ö", "oe").replace("ü", "ue").replace("ß", "ss")
    return re.sub(r"[^a-z]", "", t)


_NORM = {_norm(n): n for n in NAMEN}


def name_finden(text: str) -> str | None:
    """OCR text -> known name. Whole text, otherwise single words/word pairs
    ('Restzel Bomber (' = Bomber).
    """
    w = [x for x in re.split(r"[\s(]+", text) if x]
    kand = [text] + [" ".join(w[i:i + 2]) for i in range(len(w) - 1)] + w
    best, bq = None, 0.0
    for t in kand:
        k = _norm(t)
        if len(k) < 4:
            continue
        if k in _NORM:
            return _NORM[k]
        for n in difflib.get_close_matches(k, list(_NORM), n=1, cutoff=0.72):
            q = difflib.SequenceMatcher(None, k, n).ratio()
            if q > bq:
                best, bq = _NORM[n], q
    return best


# Life counter digits, collected from 1800 captures (threshold 190). "0" and "6" have two variants each (anti-aliasing),
# "1" is only 7 px tall.
_LEBEN_ZIFFERN = {
    "1": ["##", "##", "##", "##", "##", "##", "##"],
    "0": [".####..", "######.", "##..##.", "##..###", "##..##.", "##..##.", "######.", ".####.."],
    "0b": [".####.", "######", "##..##", "##..##", "##..##", "##..##", "######", ".####."],
    "2": ["#####", "...##", "...##", ".###.", "###..", "##...", "#####", "####."],
    "3": ["####.", "..###", "...#.", ".###.", "...##", "...##", "#####", "####."],
    "4": ["..####", ".#####", ".#..##", "##..##", "######", "######", "....##", "....#."],
    "5": ["#####", "##...", "##...", "###..", "..###", "...##", "#####", "###.."],
    "6": ["#####.", "##....", "##....", "######", "##..##", "##..##", "######", ".####."],
    "6b": ["#####.", "##....", "##....", "#####.", "##..##", "##..##", "######", ".####."],
    "7": ["#####", "..###", "..##.", "..##.", ".##..", ".##..", "##...", "##..."],
    "8": ["######", "##..##", "##..##", ".####.", "##..##", "##..##", "######", ".####."],
    "9": ["#####", "##.##", "##..#", "#####", "...##", "...##", ".####", ".##.."],
}
LEBEN_SCHABLONEN = [(z[0], np.array([[c == "#" for c in r] for r in zeilen], np.uint8))
                    for z, zeilen in _LEBEN_ZIFFERN.items()]


_TEAM_VL = None


def _team_vorlagen() -> dict:
    """Digit templates of the team display, loaded once (file missing -> {} = always EasyOCR)."""
    global _TEAM_VL
    if _TEAM_VL is None:
        try:
            d = np.load(TEAM_VORLAGEN_DATEI)
            vl = {}
            for n in d["namen"]:
                t = d["z" + str(n)].astype(np.float32)
                t = t - t.mean()
                vl[str(n)] = (t / (np.sqrt((t * t).sum()) + 1e-9), tuple(float(x) for x in d["s" + str(n)]))
            _TEAM_VL = vl
        except Exception:
            _TEAM_VL = {}
    return _TEAM_VL


def team_ziffer_vorlage(g) -> str | None:
    """One digit of the team display (black on white, 8 px border) via template; None = uncertain."""
    vl = _team_vorlagen()
    ys, xs = np.where(g < 128)
    if len(vl) < 2 or len(xs) == 0:
        return None
    c = g[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    v = cv2.resize(255 - c, (12, 18), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    v = v - v.mean()
    v = v / (np.sqrt((v * v).sum()) + 1e-9)
    werte = sorted(((float((v * t).sum()), n) for n, (t, _) in vl.items()), reverse=True)
    (s, n), s2 = werte[0], werte[1][0]
    lo, hi = vl[n][1]
    sv = (xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1)
    if s < TEAM_VORLAGE_MIN or s - s2 < TEAM_VORLAGE_ABSTAND or not lo - TEAM_SEITE_RAND <= sv <= hi + TEAM_SEITE_RAND:
        return None
    hier = cv2.findContours((g < 128).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)[-1]
    locher = 0 if hier is None else int((hier[0][:, 3] >= 0).sum())
    return n if locher == TEAM_LOCHER.get(n) else None


class Einheit:
    __slots__ = ("x", "y", "bx", "by", "bank", "sterne", "name", "kosten", "eig")

    def __init__(self, x, y, bx, by, bank, sterne):
        self.x, self.y, self.bx, self.by, self.bank, self.sterne = x, y, bx, by, bank, sterne
        self.name = self.kosten = self.eig = None

    def punkt(self):
        """Tap/drag point on the body (like MTBot: board +12, bench -8 below bar+30)."""
        return (self.x, self.y + (-8 if self.bank else 12))

    def __repr__(self):
        return f"{self.name or '?'}{'*' * self.sterne}@{self.x},{self.y}{'B' if self.bank else ''}"


BALKEN_MIN = 28


class MTKI(MTBot):
    def laden_eig(self, bild, i) -> str | None:
        """Season 12: shop cards carry two trait symbols; the old reader looks between them. Known name -> table."""
        nm = karte_name(bild, i)
        if nm in NAME_EIG:
            return NAME_EIG[nm]
        return super().laden_eig(bild, i)

    def __init__(self, profil: str):
        super().__init__(profil)
        self.log_pfad = os.path.join(LOGDIR, f"mt_ki_{profil}.log")
        self.ki = KIModell()
        self.modell = self.ki.laden()
        self.param = self.ki.waehle(self.modell)   # Start mitten im Spiel: trotzdem Parameter, aber
        self._lernbar = False  # do not learn from this game (only from neues_spiel)
        self.wissen = {}          # (gx, gy, bank) -> dict(name, kosten, eig, sterne)
        self.erwartet = []  # [(x, y, bank, info, zeit)] info that moves to a new position
        self.runden_log = []
        self.platz_gemeldet = False
        if str(profil) in STERNWERT_LEBEN_PROFILE:  # evidence in the live log
            self.log(f"KI139 LEBENSWERT aktiv{' als A/B (nur gerade Spiele)' if str(profil) in STERNWERT_LEBEN_AB else ''}: {STERNWERT_LEBEN}")
        if str(profil) in KLAR_PROFILE:
            self.log("KI145 Modi: Vier Sterne = Vereinigungs-Modus"
                     + (", Klarer Geist = Bank am Rundenende leeren" if str(profil) in KLAR_GEIST_PROFILE
                        else " (Klarer-Geist-Verkauf aus, ki145d: +2 nie gemessen)"))
        if str(profil) in VVB_FEST_PROFILE:
            self.log("KI145d Vereinigung vor neuem Boss FEST (vvb 1, A/B 2,25 gegen 2,94)")
        if str(profil) in VVB_AB_PROFILE:
            self.log("KI145c A/B: gerade Spiele Vereinigung vor neuem Boss (vvb 1), ungerade alter Plan")
        if str(profil) in ACE_PROFILE:
            self.log(f"KI143 ACE aktiv{' als A/B ((Spiel // 2) % 2 == 0)' if str(profil) in ACE_AB else ''}: R{ACE_RUNDEN} "
                     f"kein staerker bei eigener 2*-2er-Truppe, Zyklus fuer Kopien")
        if str(profil) in STERNWERT_PROFILE:  # evidence in the live log
            self.log(f"KI137 STERNWERT aktiv: {len(STERNWERT)} Einheiten, Adel ohne Malus, "
                     f"Kobold-Deckel ab {KOBOLD_DECKEL} (-{KOBOLD_DECKEL_MALUS})")
        if str(profil) in NEMU_PROFILE:
            try:
                from engine.merge.mt_nemu import NemuFoto
                self.g.nemu = NemuFoto(self.log)
            except Exception as ex:  # noqa: BLE001
                self.log(f"FOTO-NEMU nicht verfuegbar ({type(ex).__name__}: {ex}) - nur ADB")

    # ------------------------------------------------------------ Protokoll / Lernen
    def log(self, text: str) -> None:
        if text.startswith("PLATZ ") and not text.startswith("PLATZ unbekannt"):
            m = re.match(r"PLATZ (\d)", text)
            text = re.sub(r"\(.*?\)", f"({VERSION}_{'planer' if _V194['planer'] else 'basis'} {self.param_text()})", text, count=1)
            super().log(text)
            if m and not self.platz_gemeldet:
                self.platz_gemeldet = True
                self._letzter_platz = int(m.group(1))
                if self._lernbar:  # not if the bot was started mid-game
                    self.lernen(self._letzter_platz)
            return
        super().log(text)

    def erneut_knopf(self, bild) -> bool:
        """After each game 'play again'. Only every 10th game goes to the lobby via O.K. to read the trophy count.
        """
        if getattr(self, "_seit_lobby", 0) >= 10:
            return False
        return super().erneut_knopf(bild)

    @staticmethod
    def leben_schablone(roh) -> int | None:
        """Life counter from the fixed pixel font (threshold 190, digit 8 px tall) via stencil.
        Digits individually (components), best stencil by overlap (IoU >= 0.72), otherwise None.
        """
        m = (cv2.cvtColor(roh, cv2.COLOR_BGR2GRAY) > 190).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        teile = []
        for j in range(1, n):
            x, y, w, h, _a = st[j]
            if 6 <= h <= 10 and w <= 8:
                teile.append((x, (lab[y:y + h, x:x + w] == j).astype(np.uint8)))
        if not 1 <= len(teile) <= 2:
            return None
        text = ""
        for _x, g in sorted(teile, key=lambda t: t[0]):
            best, bz = 0.0, None
            for z, t in LEBEN_SCHABLONEN:
                if abs(g.shape[0] - t.shape[0]) > 1 or abs(g.shape[1] - t.shape[1]) > 1:
                    continue
                a = np.zeros((11, 10), np.uint8)
                b = np.zeros((11, 10), np.uint8)
                a[:g.shape[0], :g.shape[1]] = g
                b[:t.shape[0], :t.shape[1]] = t
                iou = float((a & b).sum()) / max(1, int((a | b).sum()))
                if iou > best:
                    best, bz = iou, z
            if bz is None or best < 0.72:
                return None
            text += bz
        if text in ("0", "") or int(text) > 10:
            return None  # a single 0 does not exist in placement
        return int(text)

    @staticmethod
    def leben_balken(bild) -> int | None:
        """Own lives from the length of the blue bar: 12 px per life minus 3, never more than 1 px off on 865 pictures."""
        for k in range(4):
            x1 = 135 * k
            hsv = cv2.cvtColor(bild[5:40, x1 + 5:x1 + 130], cv2.COLOR_BGR2HSV)
            if float(((hsv[..., 0] > 85) & (hsv[..., 0] < 105) & (hsv[..., 1] > 120)
                      & (hsv[..., 2] > 150)).mean()) > 0.3:
                z = bild[77:81, x1 + 2:x1 + 118].astype(int).mean(axis=0)
                n = int(((z[:, 0] > 150) & (z[:, 1] > 110)).sum())
                leben = round((n + 3) / 12)
                return leben if 1 <= leben <= 10 and abs(n - (12 * leben - 3)) <= 2 else None
        return None

    def leben_lesen(self, bild) -> int | None:
        """Number and bar together. self._leben_sicher = both agree or only the bar could be read."""
        zahl, balken = self._leben_zahl(bild), self.leben_balken(bild)
        self._leben_sicher = balken is not None and zahl in (None, balken)
        return balken if self._leben_sicher else zahl

    def _leben_zahl(self, bild) -> int | None:
        """Own life points at the top of the turquoise player field (number on the right, y 64-86)."""
        self._leben_kachel = False
        try:
            for k in range(4):
                x1 = 135 * k
                hsv = cv2.cvtColor(bild[5:40, x1 + 5:x1 + 130], cv2.COLOR_BGR2HSV)
                if float(((hsv[..., 0] > 85) & (hsv[..., 0] < 105) & (hsv[..., 1] > 120)
                          & (hsv[..., 2] > 150)).mean()) > 0.3:
                    self._leben_kachel = True
                    # with threshold + border ("10" was read as "0"); OCR does not read a single "1" at all
                    # -> narrow bright stroke = 1
                    roh = bild[64:86, x1 + 100:min(540, x1 + 135)]
                    sch = self.leben_schablone(roh)
                    if sch is not None:
                        return sch
                    g = cv2.cvtColor(cv2.resize(roh, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC),
                                     cv2.COLOR_BGR2GRAY)
                    _, th = cv2.threshold(g, 190, 255, cv2.THRESH_BINARY)
                    pad = cv2.copyMakeBorder(255 - th, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
                    t = "".join(self.ocr().readtext(pad, detail=0, allowlist="0123456789"))
                    if t and int(t) <= 20:
                        return int(t)
                    m1 = (cv2.cvtColor(roh, cv2.COLOR_BGR2GRAY) > 190).astype(np.uint8)
                    n, _, st, _ = cv2.connectedComponentsWithStats(m1)
                    striche = [s for s in st[1:] if s[3] >= 6 and s[2] <= 3]   # Ziffer ~8 px hoch, "1" 2 px breit, "5" 5 px
                    if n - 1 == 1 and len(striche) == 1:
                        return 1
                    return None
        except Exception:
            pass
        return None

    def pokale_lesen(self, bild) -> int | None:
        """Pokale lesen."""
        try:
            c = cv2.resize(bild[192:226, 222:296], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
            t = "".join(self.ocr().readtext(c, detail=0, allowlist="0123456789"))
            return int(t) if 3 <= len(t) <= 4 else None
        except Exception:
            return None

    def speichern(self, bild, name) -> None:
        super().speichern(bild, name)
        if name != "lobby":
            return
        vor = getattr(self, "_pokale_vor", None)
        stand = self.pokale_lesen(bild)
        # Star particles of the lobby animation cover the number (read None or 316 instead of 2508). On None or a jump >
        # max(400, 60 per game) recapture up to 2x after 1.5 s.
        _grenze = max(400, 60 * getattr(self, "_seit_lobby", 0))
        _erst = None
        for _versuch in range(2):
            if stand is not None and (vor is None or abs(stand - vor) <= _grenze):
                break
            self.log(f"POKALE-OCR unsicher ({stand}, vorher {vor}) - neues Foto in 1,5 s (ki146)")
            time.sleep(1.5)
            _erst = stand
            try:
                stand = self.pokale_lesen(self.g.foto())
            except Exception:
                stand = None
        if stand is not None and vor is not None and abs(stand - vor) > _grenze and _erst is not None \
                and abs(stand - _erst) <= 40 and stand >= 1000:
            self.log(f"POKALE-OCR: zwei Fotos einig ({_erst}/{stand}), alter Wert {vor} war falsch")
            vor = None
            if abs(stand - (getattr(self, "_pokale_start", None) or stand)) > 400:
                self._pokale_start = None
        if stand is not None and vor is not None and abs(stand - vor) > _grenze:
            self.log(f"POKALE-OCR verworfen: {stand} (vorher {vor}) (ki146)")
            stand = None
        diff = stand - vor if stand is not None and vor is not None else None
        if getattr(self, "_pokale_start", None) is None and stand is not None:
            self._pokale_start = stand
        self.log(f"POKALE stand={stand} seit letztem Lesen ({getattr(self, '_seit_lobby', 0)} Spiele)="
                 f"{diff if diff is not None else '?'} "
                 f"seit Botstart={stand - self._pokale_start if stand is not None else '?'}")
        if getattr(self, "_seit_lobby", 0) == 1 and diff is not None and abs(diff) <= 45                 and getattr(self, "_letzter_platz", None):
            self.ki.eichen(self._letzter_platz, diff)
        self._seit_lobby = 0
        if stand is not None:
            self._pokale_vor = stand
            self.ki.pokale_merken(str(self.profil), stand)

    def phase(self, bild) -> str:
        """Read the modifier. At the start of round 1 the game shows a blue window for ~3 s (symbol, title y 392-425, text), e.g. "Sternevorteil".
        """
        ph = super().phase(bild)
        if ph in ("unbekannt", "platzierung") and time.time() - getattr(self, "_modus_t", 0.0) > 2.5:
            try:
                hsv = cv2.cvtColor(bild[440:520, 140:400], cv2.COLOR_BGR2HSV)
                blau = float(((hsv[..., 0] >= 100) & (hsv[..., 0] <= 120) & (hsv[..., 1] > 120)
                              & (hsv[..., 2] > 150)).mean())
                if blau > 0.5:
                    self._modus_t = time.time()
                    c = cv2.resize(bild[392:425, 130:410], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                    roh = " ".join(self.ocr().readtext(c, detail=0)).strip()
                    titel = modus_name(roh)
                    modi = getattr(self, "_modi", [])
                    if titel and not any(difflib.SequenceMatcher(None, titel.lower(), m.lower()).ratio() > 0.75 for m in modi):
                        modi.append(titel)
                        self._modi = modi
                        self.log(f"MODUS: {titel} (blau {blau:.2f}, Runde {getattr(self, 'runde_nr', 0)})")
                        self.speichern(bild, "modus")
            except Exception as ex:
                self.log(f"MODUS-LESEN fehlgeschlagen ({ex})")
        if ph == "platzierung" and not getattr(self, "_modi", []):  # blue window missed -> symbol bottom right
            try:
                titel, sc = modus_symbol(bild)
                if titel:
                    self._modi = [titel]
                    self.log(f"MODUS: {titel} (Symbol {sc:.2f}, Runde {getattr(self, 'runde_nr', 0)})")
                elif getattr(self, "runde_nr", 0) >= 2 and not getattr(self, "_symbol_gemeldet", False):
                    self._symbol_gemeldet = True
                    self.log(f"MODUS-SYMBOL unbekannt (bester Wert {sc:.2f}) - neuer Modus? Foto gespeichert")
                    self.speichern(bild, "modus_symbol")
            except Exception as ex:
                if not getattr(self, "_symbol_gemeldet", False):
                    self._symbol_gemeldet = True
                    self.log(f"MODUS-SYMBOL fehlgeschlagen ({ex})")
        return ph

    def param_text(self) -> str:
        return " ".join(f"{k}={v}" for k, v in self.param.items())

    def lernen(self, platz: int, pokale: int | None = None) -> None:
        try:
            feld = [i.get("name") for k, i in self.wissen.items() if not k[2] and i.get("name") != "Attrappe"]
            r = self.ki.spiel_ende(str(self.profil), platz, self.param, feld, self.runden_log[-20:],
                                   {"runden_zahl": getattr(self, "runde_nr", 0), "modi": list(getattr(self, "_modi", []))}, pokale=pokale)  # the key "runden" overwrote the round data
            self.modell = self.ki.laden()
            self.log(f"KI-LERNEN: Platz {platz}, Pokale {pokale if pokale is not None else 'geschaetzt'}, "
                     f"Feld {feld}, Modell jetzt {r['spiele']} Spiele, Schnitt letzte 20 = {r['schnitt20']}")
            g = kauf_lerner.lernen()  # retrain after every game
            self.log(f"KAUF-LERNER trainiert: {g.get('zeilen')} Runden in {g.get('dauer_s')} s")
        except Exception as ex:
            self.log(f"KI-LERNEN fehlgeschlagen ({ex})")

    def ausnutzen(self, param: dict, modell: dict) -> dict:
        """Exploiting profiles take the arm with the best mean per parameter once all arms have >= AUSNUTZEN_N games.
        Experimental profiles keep exploring (Thompson) and keep the model current; the arms apply to all merge accounts.
        """
        self._ausgenutzt = set()
        if str(self.profil) not in AUSNUTZEN_PROFILE:
            return param
        neu, aend = dict(param), []
        for p, a in param.items():
            arme = [(x, modell.get("arme", {}).get(f"{p}={x}")) for x in PARAMETER.get(p, [])]
            if len(arme) < 2 or not all(st and st["n"] >= AUSNUTZEN_N for _, st in arme):
                continue
            b = max(arme, key=lambda t: t[1]["summe"] / t[1]["n"])[0]
            self._ausgenutzt.add(p)
            if b != a:
                neu[p] = b
                aend.append(f"{p} {a}->{b}")
        if aend:
            self.log(f"KI-AUSNUTZEN: {', '.join(aend)}")
        return neu

    def aussortieren(self, param: dict, modell: dict) -> dict:
        """Experimental profiles keep exploring, but not with clearly worse arms. If the drawn arm plus AUSSORT_SE standard errors
        lies below the best arm's mean (both >= AUSNUTZEN_N games), the best arm is taken.
        """
        if str(self.profil) not in AUSSORT_PROFILE:
            return param
        neu, aend = dict(param), []
        for p, a in param.items():
            st = {x: modell.get("arme", {}).get(f"{p}={x}") for x in PARAMETER.get(p, [])}
            st = {x: s for x, s in st.items() if s and s["n"] >= AUSNUTZEN_N}
            if a not in st or len(st) < 2:
                continue
            mu = {x: s["summe"] / s["n"] for x, s in st.items()}
            b = max(mu, key=mu.get)
            s = st[a]
            se = (max(s["qsum"] / s["n"] - mu[a] ** 2, 0.0) / s["n"]) ** 0.5
            if b != a and mu[a] + AUSSORT_SE * se < mu[b]:
                neu[p] = b
                aend.append(f"{p} {a}->{b}")
        if aend:
            self.log(f"KI-AUSSORTIEREN: {', '.join(aend)}")
        return neu

    def neues_spiel(self, grund: str) -> None:
        self._lernbar = True
        self._leben_alt = 10
        self._item_voll = set()
        self._ordnen_fehl = set()  # (name, target tile) of an ineffective rearrangement; do not retry every round
        self._team_bek = None  # otherwise the team of the last game (e.g. 7/7) still counted in round 1
        self._limit_off = None  # slots in round 1 minus 1
        self._plan = None  # target board (PLAENE)
        self._glueck = False  # good-luck message in round 1 still pending
        self._glueck_vers = 0  # attempts during the fight
        self._chat_verdacht = 0.0  # time of a failed good-luck message (chat field may be open)
        self._seit_lobby = getattr(self, "_seit_lobby", 0) + 1
        super().neues_spiel(grund)
        self.modell = self.ki.laden()
        self.param = self.ki.waehle(self.modell)
        self.param = self.ausnutzen(self.param, self.modell)
        _V178["neu"] = str(self.profil) in ASS_AB_PROFILE
        _V186["neu"] = str(self.profil) in ASS_AB_PROFILE
        _V192["drei"] = _V186["neu"]
        _V193["fokus"] = False
        _V194["planer"] = _V186["neu"]
        if _V194["planer"]:
            mt_planer.einrichten(KOSTEN, NAME_EIG, ZWEIT_EIG, FERN, STERNWERT, mt_planer.stufen(LEVEL.get(str(self.profil))))
        self.log(f"KI194 Variante {'planer (bester Kauf fuer die aktuelle Lage)' if _V194['planer'] else 'basis'}")
        self.param = self.aussortieren(self.param, self.modell)
        if not versuch(self.profil):
            for p in NUR_TEST:
                if p not in self._ausgenutzt:
                    self.param.pop(p, None)
        elif "verein_vor_boss" in self.param:
            # Test ended: verein_vor_boss=1 6 games place 3.67 (4,4,2,4,4,4) vs =0 2.55 (n=11).
            # Back to the boss plan (boss 4 first, only 3 stars go ahead)
            self.param["verein_vor_boss"] = 0
        self.wissen = {}
        self.erwartet = []
        self.runden_log = []
        self.platz_gemeldet = False
        self._deckel = (30, 0.0)
        self._modi = []  # modifiers of this game (titles from the blue window)
        self._symbol_gemeldet = False  # report an unknown mode symbol only once per game
        self._gift = set()  # poison tiles stay poisonous until the game ends
        self.log(f"KI-PARAMETER {self.param_text()}")
        try:
            if not hasattr(self, "kauf_lerner"):
                self.kauf_lerner = kauf_lerner.KaufLerner()
            self.log("KAUF-LERNER " + self.kauf_lerner.neues_spiel()
                     + ("" if str(self.profil) in LERN_PROFILE else " (nur Lernen, live aus)"))
        except Exception as ex:
            self.log(f"KAUF-LERNER fehlgeschlagen ({ex})")

    # ------------------------------------------------------------ perception
    @staticmethod
    def _stern_symbol(bild, x1, y1, w, h) -> int:
        def farben(c):
            hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
            H, S, V = (hsv[..., k].astype(int) for k in range(3))
            return (int((((H <= 14) | (H >= 170)) & (S > 110) & (V > 140)).sum()),
                    int(((S < 45) & (V > 165)).sum()),
                    int(((H >= 18) & (H <= 34) & (S > 110) & (V > 190)).sum()))

        # Core directly left of the bar by majority. "Bronze first" in the large crop read 12 % of 2-star units as 1 star (red
        # neighbours, treasure border, glow) -> 2-star units were swapped/sold for 1-star ones
        k = bild[max(0, y1):y1 + 4, max(0, x1 - 6):x1]
        if k.size:
            best = max(zip(farben(k), (1, 2, 3)))
            if best[0] >= 6:
                return best[1]
        f = bild[max(0, y1 - 4):y1 + 8, max(0, x1 - 16):x1 + 1]
        if f.size:
            bronze, silber, gold = farben(f)
            if gold >= 20 and gold >= silber and gold >= bronze:
                return 3
            if silber >= 15 and silber > bronze:
                return 2
            if bronze >= 10:
                return 1
        c = bild[max(0, y1 - 5):y1 + h + 4, max(0, x1 - 20):x1 + 1]
        if c.size == 0:
            return 1
        bronze, silber, gold = farben(c)
        if bronze >= 15:
            return 1
        if gold >= 25 and gold >= silber:
            return 3
        if silber >= 20:
            return 2
        return 1

    def einheiten(self, bild) -> list[Einheit]:
        """Own units (board + bench) via the blue health bars, with stars."""
        aus = self._balken(bild)
        self._zuordnen(aus)
        return aus

    def _balken(self, bild) -> list[Einheit]:
        """Detection only (without knowledge), e.g. for the check after a sale."""
        roi = bild[380:770, 95:445].astype(int)
        b, g, r = roi[..., 0], roi[..., 1], roi[..., 2]
        # Bars of units with very much health (3-star giant) consist almost only of tick marks = darker blue (178, 121, 1).
        # They were never seen: giant on the bench, bench "4 of 5", 20 buys without effect in the last duel.
        # 1808 placement images: 11 more units (9x 3-star giant), no false alarm, none lost.
        m = (((b > 200) & (g > 130) & (g < 185) & (r < 60))
             | ((abs(b - 178) <= 6) & (abs(g - 121) <= 5) & (r <= 8))).astype(np.uint8)
        roh = m
        m = cv2.dilate(m, np.ones((3, 7), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(m)
        aus = []
        for i in range(1, n):
            x, y, w, h, a = (int(v) for v in st[i])
            cx = int(cen[i][0]) + 95
            if w >= BALKEN_MIN and h > 12:
                teil = (roh[y:y + h, x:x + w] & (lab[y:y + h, x:x + w] == i)).sum(axis=1)
                z = [k for k in range(h) if teil[k] >= 22]
                if not z or z[-1] - z[0] > 9:
                    continue
                sp = np.flatnonzero(roh[y + z[0]:y + z[-1] + 1, x:x + w].sum(axis=0) * 2 > len(z))
                if len(sp) < 22 or sp[-1] - sp[0] > 50:
                    continue
                x, w = x + int(sp[0]) - 3, int(sp[-1] - sp[0]) + 7
                y, h = y + z[0] - 1, z[-1] - z[0] + 3
                cen[i] = (x + w / 2, y + h / 2)
                cx = int(cen[i][0]) + 95
            if w < BALKEN_MIN or h > 12 or cx >= 410:
                continue
            cy = int(cen[i][1]) + 380
            u = Einheit(cx, cy + 30, x + 95, y + 380, cy + 30 > BANK_Y, 1)
            u.sterne = self._stern_symbol(bild, x + 95, y + 380, w, h)
            aus.append(u)
        return aus

    @staticmethod
    def _schluessel(u: Einheit):
        return (round(u.x / 28), round(u.y / 25), u.bank)

    def _zuordnen(self, units: list[Einheit]) -> None:
        """Bekanntes Wissen (Name/Kosten/Eigenschaft) an die Einheiten haengen."""
        jetzt = time.time()
        self.erwartet = [e for e in self.erwartet if jetzt - e[4] < 40]
        # Knowledge stays even if a bar is briefly covered (info window, drag animation)
        # Counter 'fehlt' instead of time: nothing is looked at during the fight, knowledge must survive the round
        neu_wissen = {k: dict(i, fehlt=i.get("fehlt", 0) + 1) for k, i in self.wissen.items() if i.get("fehlt", 0) < 6}
        # Diagnosis only: ~40 % of INFO readings read a unit already known in the same game (~2 s each at round start). Report
        # when/where knowledge is lost.
        for kk, ii in self.wissen.items():
            if ii.get("fehlt", 0) >= 6 and ii.get("name"):
                nah = [u for u in units if u.bank == kk[2]]
                n = min(nah, key=lambda u: abs(u.x - ii.get("x", 0)) + abs(u.y - ii.get("y", 0)), default=None)
                self.log(f"WISSEN weg {ii.get('name')} {ii.get('sterne')}*@{ii.get('x')},{ii.get('y')}{'B' if kk[2] else ''} "
                         f"naechste={n!r} r={getattr(self, 'runde_nr', 0)}")
        for u in units:
            k = self._schluessel(u)
            # Nearest entry by pixel distance instead of +-1 grid. Diagonally adjacent tiles (263,572)/(291,543) fell into the same
            # +-1 window: two golden knights (1/2 stars) took each other's knowledge, both counted as unknown -> 7 info reads, the
            # target boss buy expired, 2 sales for nothing
            i, ik, bd = None, None, 30
            for kk, ii in neu_wissen.items():
                if kk[2] != u.bank or (ii.get("sterne") and u.sterne < ii["sterne"]):
                    continue
                d = abs(ii.get("x", kk[0] * 28) - u.x) + abs(ii.get("y", kk[1] * 25) - u.y)
                if d < bd:
                    i, ik, bd = ii, kk, d
            if i is None:
                # dragged/bought unit: info moves along
                best, bd = None, 1e9
                for e in self.erwartet:
                    if e[2] != u.bank:
                        continue
                    d = abs(e[0] - u.x) + abs(e[1] - u.y)
                    if d < bd:
                        best, bd = e, d
                if best is not None and bd < (70 if u.bank else 110):
                    i = dict(best[3])
                    self.erwartet.remove(best)
            if i is not None:
                if ik is not None:
                    del neu_wissen[ik]
                if i.get("sterne") and u.sterne < i["sterne"]:
                    i = None  # does not match (e.g. another unit after a sale)
                else:
                    u.name, u.kosten, u.eig = i.get("name"), i.get("kosten"), i.get("eig")
                    neu_wissen[k] = dict(i, sterne=u.sterne, fehlt=0, x=u.x, y=u.y)
        self.wissen = neu_wissen

    def info_lesen(self, u: Einheit) -> bool:
        """Open the unit info window, read name (OCR), trait and stars, close."""
        px, py = u.punkt()
        self.g.tippe(px, py)
        v = self.v.get("knopf_verkaufen")
        # look until the window stands still instead of a fixed pause
        t0, wo = time.time(), None
        while True:
            time.sleep(0.05 if self.g.schnell else 0.45)
            bild = self.g.foto()
            if v is None or not self.g.schnell:
                break
            _, w, _, ort = cv2.minMaxLoc(cv2.matchTemplate(bild, v, cv2.TM_CCOEFF_NORMED))
            if w >= 0.8 and wo == ort or time.time() - t0 > 0.8:
                break
            wo = ort if w >= 0.8 else None
        if v is None or float(cv2.matchTemplate(bild, v, cv2.TM_CCOEFF_NORMED).max()) < 0.8:
            self.g.tippe(*INFO_ZU); time.sleep(0.3)
            return False
        c = cv2.resize(bild[115:145, 360:540], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        txt = " ".join(self.ocr().readtext(c, detail=0))
        name = name_finden(txt)
        eig = self.eig_aus(bild[172:197, 373:398])
        if re.search(r"tes[l1i]a", txt.lower()):
            name, eig = "Tesla", None  # mode "you are mine" copies enemy buildings; was read as "Riese" and sold 5x in vain
        elif ATTRAPPE.search(txt.lower()):
            name, eig = "Attrappe", None  # modifier: 0 elixir, does not attack, not part of the team
        elif name in NAME_EIG:
            eig = NAME_EIG[name]  # season 12: two symbols in the window, the name is the reliable source
        elif eig is None and (name in BOSSE or "super-" in txt.lower()):
            eig = "boss"  # boss symbol not recognised; every "Super-" unit is a boss (including future new ones)
        st = self.sterne(bild)
        self.g.tippe(*INFO_ZU); time.sleep(0.12 if self.g.schnell else 0.3)
        u.name, u.eig = name or (txt.strip()[:24] or None), eig
        u.kosten = KOSTEN.get(name) if name else None
        if eig == "boss" and not u.kosten:
            u.kosten = 5
        # Stars only from the bar symbol; sterne() read 2 instead of 1 in the super window -> knowledge was discarded and the mega
        # knight tapped 3x per round
        self.wissen[self._schluessel(u)] = {"name": u.name, "kosten": u.kosten, "eig": u.eig, "sterne": u.sterne,
                                            "t": time.time(), "x": u.x, "y": u.y}
        self.log(f"INFO {u} eig={eig} ocr='{txt[:30]}'")
        return True

    _EL_VORLAGEN = None

    @classmethod
    def _el_vorlagen(cls) -> dict:
        if cls._EL_VORLAGEN is None:
            try:
                d = np.load(EIG_LEISTE_DATEI)
                cls._EL_VORLAGEN = {str(n): d[str(n)] for n in d["namen"]}
            except Exception:
                cls._EL_VORLAGEN = {}
        return cls._EL_VORLAGEN

    @staticmethod
    def _el_symbol_da(bild, cy) -> bool:
        """Trait symbol (dark blue ring, grey image in the middle) at (30, cy)?"""
        c = bild[cy - 20:cy + 20, 0:60]
        if c.shape[:2] != (40, 60):
            return False
        yy, xx = np.mgrid[0:40, 0:60]
        d = np.sqrt((xx - 30) ** 2 + (yy - 20) ** 2)
        hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
        ring, mitte = hsv[(d >= 11) & (d < 14)], hsv[d < 6]
        return bool(95 <= np.median(ring[:, 0]) <= 117 and np.median(ring[:, 1]) > 110
                    and 70 <= np.median(ring[:, 2]) <= 140 and np.median(mitte[:, 1]) < 60)

    def eig_leiste(self, bild):
        """(eig, best, margin) from the only grey symbol of the trait bar, otherwise None."""
        vl = self._el_vorlagen()
        if not vl or not self._el_symbol_da(bild, 716) or self._el_symbol_da(bild, 680):
            return None
        g = cv2.cvtColor(bild[698:734, 12:48], cv2.COLOR_BGR2GRAY).astype(np.float32)
        w = sorted(((float(cv2.matchTemplate(g, v, cv2.TM_CCOEFF_NORMED).max()), e) for e, v in vl.items()),
                   reverse=True)
        if len(w) < 2 or w[0][0] < EIG_LEISTE_MIN or w[0][0] - w[1][0] < EIG_LEISTE_ABSTAND:
            return None
        return w[0][1], w[0][0], w[0][0] - w[1][0]

    def erwarte(self, x, y, bank, info) -> None:
        self.erwartet.append((x, y, bank, info, time.time()))

    def _zug(self, x1, y1, x2, y2, ms, lang=False) -> None:
        """Drag bench/board; ZUG_KURZ_PROFILE with 3 steps without long follow-through (6 instead of 12 motionevents).
        lang=True forces the old drag (ascension onto the right bench slot).
        """
        t = time.time()
        if str(self.profil) in ZUG_KURZ_PROFILE and not lang:
            self.g.ziehe(x1, y1, x2, y2, min(ms, 300), schritte=3, nachfassen=False)
        else:
            self.g.ziehe(x1, y1, x2, y2, ms)
        self._zug_t = time.time() - t

    @staticmethod
    def _flecken_gleich(a, b, x, y) -> float:
        """Similarity (-1..1) of the unit image around (x, y) in two captures (bar+30 -> body y-25..y+15)."""
        try:
            p = [cv2.cvtColor(i[max(0, y - 25):y + 15, max(0, x - 20):x + 20], cv2.COLOR_BGR2GRAY).astype(np.float32)
                 for i in (a, b)]
        except Exception:
            return 0.0
        if p[0].shape != p[1].shape or p[0].size == 0 or p[0].std() < 1 or p[1].std() < 1:
            return 0.0
        return float(cv2.matchTemplate(p[1], p[0], cv2.TM_CCOEFF_NORMED).max())

    def _tausch_pruefen(self, vor, nach, b, f, w_vor, ew_vor, z) -> bool:
        """True = the swap worked. Otherwise reset knowledge/expectations to the state before the swap."""
        gb = self._flecken_gleich(vor, nach, b.x, b.y)
        gf = self._flecken_gleich(vor, nach, f.x, f.y)
        self._tausch_gleich = (gb, gf)
        # A swap counted as successful (gleich=0.27/-0.17) and the fight started 3 s later; in R2 the unit still lay on the bench
        # and the other unit stayed on the board. The capture after the drag already showed the fight start -> not comparable.
        # ~11 % of swaps happen at most 5 s before the fight.
        # Undo the bookkeeping instead of forgetting it: the swap never worked (capture: "get ready for battle", 2 s left, drag
        # locked). The forgotten bench spot then inherited the name of the next fight buy (a 2-star bandit was called "archer" ->
        # SETZE took the baby dragon).
        try:
            self._tausch_unsicher = MTBot.phase(self, nach) != "platzierung"
        except Exception:
            self._tausch_unsicher = False
        if self._tausch_unsicher:
            self.wissen = w_vor
            self.erwartet = ew_vor
            z["tausch_unsicher"] = z.get("tausch_unsicher", 0) + 1
            if getattr(self, "_tausch_fotos_u", 0) < 4:
                self._tausch_fotos_u = getattr(self, "_tausch_fotos_u", 0) + 1
                self.speichern(nach, "tausch_unsicher")
            return False
        if (gb + gf) / 2 > TAUSCH_GLEICH:
            self.wissen = w_vor
            self.erwartet = ew_vor
            z["tausch_fehl"] = z.get("tausch_fehl", 0) + 1
            if getattr(self, "_tausch_fotos", 0) < 6:
                self._tausch_fotos = getattr(self, "_tausch_fotos", 0) + 1
                self.speichern(vor, "tausch_vor")
                self.speichern(nach, "tausch_fehl")
            return False
        return True

    def vergiss(self, x, y, bank) -> None:
        """Forget knowledge about a spot, e.g. before a swap. Pixel distance < 30 instead of +-1 grid
        (that also deleted diagonally adjacent units).
        """
        for kk in [kk for kk, ii in self.wissen.items() if kk[2] == bank and
                   abs(ii.get("x", kk[0] * 28) - x) + abs(ii.get("y", kk[1] * 25) - y) < 30]:
            del self.wissen[kk]

    # ------------------------------------------------------------ scoring
    def item_ziele(self, typ, feld: list[Einheit]) -> list[Einheit]:
        """Order of targets for an item (which item suits which troop).
        Trait item -> unit without that trait, preferably if a level completes;
        tank -> strongest melee unit; ranged -> strongest ranged unit; otherwise strongest melee unit.
        """
        def nah(u):
            return u.name not in FERN

        feld = [u for u in feld if not gebaeude(u)] or feld

        if typ in ITEM_NEU:
            if str(self.profil) not in ITEM_PROFILE:
                typ = None  # other profiles: as before (strongest melee unit)
            elif typ == "weg":
                typ = "fern"  # range/knockback: ranged unit whose knockback keeps melee away from it
            else:
                # Carrier does not matter (wand) or acts on knockout (glass, blessing) -> not the strongest carrier, which stays free for
                # flute/sword/axe (a unit carries only ONE item)
                stark = max(feld, key=lambda u: self.staerke(u))
                rest = sorted([u for u in feld if u is not stark], key=lambda u: self.staerke(u))
                if typ == "opfer":
                    rest.sort(key=lambda u: (not nah(u), u.y > 560))  # melee in front falls first, area profits
                return rest + [stark]

        if typ and typ.startswith("eig:"):
            e = typ[4:]
            n = sum(1 for u in feld if u.eig == e)
            stufe = n + 1 in STUFEN.get(e, (2, 4, 6)) or (e == "boss")
            ohne = [u for u in feld if u.eig != e]
            if ohne:
                if self.param.get("plan") == "nutzer" and e != "boss":
                    # The tree pairs very well with P.E.K.K.A -> P.E.K.K.A first, then the other bosses
                    return sorted(ohne, key=lambda u: -(self.staerke(u) + (6.0 if u.name == "PEKKA" else 0)
                                                         + (3.0 if u.eig == "boss" or u.name in BOSSE else 0)))
                return sorted(ohne, key=lambda u: -(self.staerke(u) + (2.0 if stufe else 0)))
        if typ == "fern":
            fern = sorted([u for u in feld if not nah(u)], key=lambda u: -self.staerke(u))
            if fern:
                return fern + sorted([u for u in feld if nah(u)], key=lambda u: -self.staerke(u))
        return sorted(feld, key=lambda u: -(self.staerke(u) + (1.0 if nah(u) else 0)))

    def lv_faktor(self, name) -> float:
        """Combat power factor from this account's card level."""
        p = str(self.profil)
        lv = LEVEL.get(p, {}).get(name, LEVEL_STANDARD.get(p, 13)) if name else LEVEL_STANDARD.get(p, 13)
        return max(0.55, min(1.15, 1.04 ** (lv - 13)))

    def aufstieg_wahl(self, feld: list[Einheit], bank: list[Einheit]) -> Einheit | None:
        """Unit for ascension mode. Gain up to 3 stars = cost * (4 - 2^(stars-1)), boss/super +3 (super abilities), bench +1.5
        (does not drop out in the round 3 fight). Never buildings/decoys.
        """
        kand = [u for u in feld + bank if u.sterne < 3 and not gebaeude(u) and u.name != "Attrappe"]
        if not kand:
            return None

        def gewinn(u):
            k = u.kosten or KOSTEN.get(u.name, 5 if u.eig == "boss" else 3)
            return (k * (4 - 2 ** (u.sterne - 1)) + (3 if u.eig == "boss" or u.name in BOSSE else 0)
                    + (1.5 if u.bank else 0))
        return max(kand, key=gewinn)

    def staerke(self, u: Einheit, feld: list[Einheit] | None = None) -> float:
        k = u.kosten or (5 if u.eig == "boss" else 2.5)
        w = k * (2 ** (u.sterne - 1)) * self.lv_faktor(u.name)
        w += self.ki.einheit_wert(self.modell, u.name)
        if str(self.profil) in FRUEH_PROFILE and 1 <= getattr(self, "runde_nr", 0) <= FRUEH_RUNDEN:
            w += self.ki.einheit_frueh(self.modell, u.name)
        if (u.eig == "boss" or (u.name in BOSSE)) and str(self.profil) not in STERNE_PLAN_PROFILE:
            w += self.param.get("boss_bonus", 2.5)
        if u.eig and u.eig == getattr(self, "_haupt", None):
            w += self.haupt_bonus()
        # A spear goblin was bought as an early trait pair for the dart goblin and swapped 2 s later for a baby dragon bought as
        # "staerker" (4.7 vs 0.2); the pair on the board got neither the early bonus nor protection from the penalty. Now a board
        # pair in R1-R2 is treated the same as when buying
        paar_frueh = False
        if (str(self.profil) in FRUEH_EIG_PROFILE and 1 <= getattr(self, "runde_nr", 0) <= FRUEH_EIG_RUNDEN
                and not u.bank and u.eig in STUFEN and u.eig != "untot"):
            fe = feld if feld is not None else (getattr(self, "_feld_jetzt", None) or [])
            paar_frueh = any(not v.bank and v.eig == u.eig and abs(v.x - u.x) + abs(v.y - u.y) > 10 for v in fe)
            if paar_frueh:  # + haupt_bonus: a single baby dragon (forest = main, bonus up to 3.0) does not beat an R1 pair
                w += FRUEH_EIG_BONUS + self.haupt_bonus()
        sw = str(self.profil) in STERNWERT_PROFILE
        pb = plan_bonus(getattr(self, "_plan", None), u.name, u.sterne)
        w += pb
        if self.param.get("plan") == "nutzer" and u.eig in STUFEN and u.eig not in NUTZER_EIG and not paar_frueh \
                and not (sw and u.eig == "adel") and not pb:
            w -= NUTZER_MALUS
        if sw and u.name:
            w += self.sternwert(u.name) * max(1, u.sterne)  # including the life value
        fj = feld if feld is not None else (getattr(self, "_feld_jetzt", None) or [])
        w -= weich_malus(u.name, [v.name for v in fj if not v.bank and v is not u])
        return w

    def haupt_ki(self, einheiten: list[Einheit]) -> str:
        """Main trait as in the old bot: 2 points per own unit + base value (noble 5, forest 4, goblin 3, clan 2, undead 1). Boss is
        never the main trait.
        """
        if self.param.get("plan") == "nutzer":  # only clan or forest, tie -> forest (tree + P.E.K.K.A)
            if getattr(self, "_plan", None) in NUTZER_EIG:
                return self._plan
            return max(NUTZER_EIG, key=lambda e: 2 * sum(1 for u in einheiten if u.eig == e) + (1 if e == "wald" else 0))
        zahl = {}
        for u in einheiten:
            if u.eig:
                zahl[u.eig] = zahl.get(u.eig, 0) + 1
        return max((e for e in self.EIG_WERT if e != "boss"), key=lambda e: 2 * zahl.get(e, 0) + self.EIG_WERT[e])

    def stufen_bonus(self, n: int) -> float:
        """Value of a trait level reached with the n-th unit."""
        if str(self.profil) in PAARE_PROFILE:
            return PAAR_BONUS if n <= 2 else VIERER_BONUS
        return self.param.get("eig_bonus", 1.5)

    def haupt_bonus(self) -> float:
        b = self.param.get("haupt_bonus", 0.0)
        return min(b, HAUPT_MAX) if str(self.profil) in PAARE_PROFILE else b

    def sternwert(self, name) -> float:
        """Value per star (final place) + life value per star (only STERNWERT_LEBEN_PROFILE)."""
        w = STERNWERT.get(name, 0.0)
        if str(self.profil) in STERNWERT_LEBEN_PROFILE and not (
                str(self.profil) in STERNWERT_LEBEN_AB and getattr(self, "spiele", 0) % 2 == 1):
            w += STERNWERT_LEBEN.get(name, 0.0)
        return w

    def karten_staerke(self, name, kosten, eig, feld: list[Einheit]) -> float:
        w = float(kosten) * self.lv_faktor(name) + self.ki.einheit_wert(self.modell, name)
        w -= weich_malus(name, [u.name for u in feld])
        pb = plan_bonus(getattr(self, "_plan", None), name)
        w += pb
        if str(self.profil) in FRUEH_PROFILE and 1 <= getattr(self, "runde_nr", 0) <= FRUEH_RUNDEN:
            w += self.ki.einheit_frueh(self.modell, name)
        if str(self.profil) in STERNWERT_PROFILE and name:  # value per star from 935 games
            w += self.sternwert(name)
        if eig == "boss":
            if str(self.profil) not in STERNE_PLAN_PROFILE:  # boss only by cost/level/learned value
                w += self.param.get("boss_bonus", 2.5)
                bosse = {u.name for u in feld if u.eig == "boss" or u.name in BOSSE}
                if name and name in bosse:
                    w -= self.param.get("boss_bonus", 2.5)  # same boss brings no new boss level
            if _V178["alt181"]:
                asse = {u.name for u in feld if u.name in BOSSE}
                if name and name not in asse and len(asse) + 1 in STUFEN_ZWEIT:
                    w += ASS_PAAR_FAKTOR * self.stufen_bonus(len(asse) + 1)
        elif eig in STUFEN:
            n = sum(1 for u in feld if u.eig == eig)
            if not (name and any(u.name == name for u in feld)):
                w += paar_gewicht(eig, n + 1, getattr(self, "runde_nr", 0))
            if n + 1 in STUFEN[eig]:
                w += self.stufen_bonus(n + 1)
            frueh_eig = (str(self.profil) in FRUEH_EIG_PROFILE and 1 <= getattr(self, "runde_nr", 0) <= FRUEH_EIG_RUNDEN
                         and n + 1 == 2 and eig != "untot")
            if frueh_eig:
                w += FRUEH_EIG_BONUS
            if eig == getattr(self, "_haupt", None):
                w += self.haupt_bonus()
            sw = str(self.profil) in STERNWERT_PROFILE
            if self.param.get("plan") == "nutzer" and eig not in NUTZER_EIG and not frueh_eig \
                    and not (sw and eig == "adel") and not pb:
                w -= NUTZER_MALUS
            if sw and eig == "kobold" and getattr(self, "runde_nr", 0) >= 3 and n >= KOBOLD_DECKEL \
                    and not (name and any(u.name == name for u in feld)):
                w -= KOBOLD_DECKEL_MALUS  # new goblin (no copy) next to 2 goblins already
            if self.geschenk_aktiv():  # does this buy activate a trait level? -> +1 elixir per round
                namen = {u.name for u in feld if u.eig == eig and u.name}
                anz = len(namen) + sum(1 for u in feld if u.eig == eig and not u.name)
                if (not name or name not in namen) and anz + 1 in STUFEN[eig]:
                    w += GESCHENK_BONUS + (NUTZER_MALUS if self.param.get("plan") == "nutzer" and eig not in NUTZER_EIG
                                           and not frueh_eig and not (sw and eig == "adel") and not pb else 0)
        z2 = ZWEIT_EIG.get(name or "")
        if z2 and str(self.profil) in ZWEIT_EIG_PROFILE:
            # season 12: the second trait activates its own level (different names count, like factions)
            namen2 = {u.name for u in feld if u.name and ZWEIT_EIG.get(u.name) == z2}
            if name not in namen2:
                w += paar_gewicht(z2, len(namen2) + 1, getattr(self, "runde_nr", 0))
            if name not in namen2 and len(namen2) + 1 in STUFEN_ZWEIT:
                w += self.stufen_bonus(len(namen2) + 1)
                if z2 == "tank" and len(namen2) == 3:
                    w += 1.0  # 4 tanks = +100 % HP for the tanks (2 = +50 %)
        return w

    # ------------------------------------------------------------ Aktionen
    def _naechstes_bild(self, z, rn) -> np.ndarray:
        """Remembered check capture (at most VORBILD_MAX_S old) instead of a new capture."""
        vb, self._vorbild = getattr(self, "_vorbild", None), None
        if vb is not None and time.time() - vb[1] < VORBILD_MAX_S:
            z["vorbild"] = z.get("vorbild", 0) + 1
            if z["vorbild"] == 1:
                self.log(f"FOTO-SPAREN R{rn}: Pruef-Foto nach Kauf als naechstes Bild ({time.time() - vb[1]:.2f}s alt)")
            return vb[0]
        return self.g.foto()

    def team(self, bild):
        """Read the team display only once per frame (EasyOCR ~0.28 s; the check capture is evaluated twice)."""
        c = getattr(self, "_team_zwischen", None)
        if c is not None and c[0] is bild:
            return c[1]
        t = super().team(bild)
        self._team_zwischen = (bild, t)
        return t

    def team_ziffer(self, g) -> str:
        """Team display digit via template (~1 ms instead of EasyOCR ~0.14 s); uncertain -> EasyOCR."""
        d = team_ziffer_vorlage(g) if str(self.profil) in TEAM_VORLAGEN_PROFILE else None
        tz = self._team_zahl()
        tz[0 if d is not None else 1] += 1
        if tz[0] + tz[1] in (1, 400) or (tz[0] + tz[1]) % 2000 == 0:
            self.log(f"TEAM-VORLAGE: {tz[0]} Ziffern per Vorlage, {tz[1]} per EasyOCR, "
                     f"Ganzbild-Lesung {tz[2]}x gespart (seit Start)")
        return d if d is not None else super().team_ziffer(g)

    def team_ganz(self, flecken: int) -> bool:
        """No full-frame reading with 0/1 blobs (dimmed/covered: 3 of 338 read, 2 wrong)."""
        if str(self.profil) in TEAM_VORLAGEN_PROFILE and flecken in (0, 1):
            self._team_zahl()[2] += 1
            return False
        return super().team_ganz(flecken)

    def _team_zahl(self) -> list:
        """Counters [template, EasyOCR, full frame saved] since program start."""
        tz = getattr(self, "_tz", None)
        if tz is None:
            tz = self._tz = [0, 0, 0]
        return tz

    def _vorbild_merken(self, nach, t_nach, neu, gratis, grund, elix, kk, neu_f=None, team_vor=None) -> bool:
        """Remember the check capture if it already shows the complete buy (new bench unit, elixir deducted), or a new board unit
        with the team display at exactly +1.
        """
        if str(self.profil) not in VORBILD_PROFILE or gratis \
                or grund in ("zyklus", "pfeil", "drei", "lernen") or elix is None or not kk:
            return False
        if not neu:
            if not neu_f or not team_vor:
                return False
            t_n = self.team(nach)
            if not t_n or t_n[0] != team_vor[0] + 1:
                return False
        el_n = elixier_lesen(nach)
        if el_n is None or el_n > elix - kk:
            return False
        if any(karte_name(nach, j) is None for j in range(3)):
            return False  # shop card still animating (still images: 264/288 all three recognised)
        self._vorbild = (nach, t_nach)
        return True

    def kaufen(self, bild, i) -> tuple[bool, np.ndarray]:
        vorher = [self.karte(bild, j) for j in range(3)]
        self.g.tippe(LADEN_X[i], LADEN_Y)
        for n in range(4):
            time.sleep(0.4 if n == 0 else 0.35)
            nach = self.g.foto()
            ok = not all(self.gleich(self.karte(nach, j), vorher[j]) > 0.9 for j in range(3))
            if ok:
                if n:
                    self.log(f"KAUF-SPAET: Laden erst beim {n + 1}. Blick geaendert")
                break
        return ok, nach

    def verkaufen(self, u: Einheit) -> bool:
        """With verification. Before, the sale on the board reported 'OK' but the unit stayed (window still sliding in, tap
        missed) -> the boss was never bought.
        Now: see the button twice at the same spot, tap, afterwards the button must be gone.
        Selling by dragging the troop down onto the shop below the bench is faster, so drag first. Success = no unit at the
        spot any more and one fewer. Otherwise the old way via the button; after 3 failures in a row only the old way.
        """
        px, py = u.punkt()
        if str(self.profil) in ZIEH_VERKAUF_PROFILE and getattr(self, "_zieh_fehl", 0) < 3:
            t0 = time.time()
            vor = self._balken(self.g.foto())
            # One drag sale took 3.9 s: ziehe() sends 12 separate 'input motionevent' calls (each its own process, ~0.17 s) plus 1 s
            # pauses. A short drag is enough for selling (the shop is large): 5 instead of 12
            t1 = time.time()
            self.g.ziehe(px, py, LADEN_X[1], LADEN_Y, 200, schritte=2, nachfassen=False)
            t_zug = time.time() - t1
            nach_u, da = vor, [u]
            for _ in range(2):
                time.sleep(0.25)
                nach_u = self._balken(self.g.foto())
                da = [w for w in nach_u if w.bank == u.bank and abs(w.x - u.x) + abs(w.y - u.y) < 25]
                if not da and len(nach_u) < len(vor):
                    break
            if not da and len(nach_u) < len(vor):
                self._zieh_fehl = 0
                self.vergiss(u.x, u.y, u.bank)
                self.wissen.pop(self._schluessel(u), None)
                self.log(f"VERKAUF-ZIEHEN {u}: OK in {time.time() - t0:.1f}s (Zug {t_zug:.1f}s)")
                self._runde_akt.append(("zieh_verkauf", u.name, 1, round(time.time() - t0, 1)))
                return True
            self._zieh_fehl = getattr(self, "_zieh_fehl", 0) + 1
            self.log(f"VERKAUF-ZIEHEN {u}: ohne Wirkung in {time.time() - t0:.1f}s (Zug {t_zug:.1f}s, vorher {len(vor)}, "
                     f"nachher {len(nach_u)}, an der Stelle {da!r}) -> Knopf")
            if getattr(self, "_zieh_fotos", 0) < 6:  # inspect failures
                self._zieh_fotos = getattr(self, "_zieh_fotos", 0) + 1
                self.speichern(self.g.foto(), "zieh_fehl")
            self._runde_akt.append(("zieh_verkauf", u.name, 0, round(time.time() - t0, 1)))
            self.g.tippe(*INFO_ZU); time.sleep(0.3)
            if not da:
                # unit moved instead of sold -> do not tap blindly at the old spot
                self.vergiss(u.x, u.y, u.bank)
                return False
        v = self.v.get("knopf_verkaufen")
        self.g.tippe(px, py)
        time.sleep(0.6)
        pos = None
        for _ in range(4):
            bild = self.g.foto()
            r = cv2.matchTemplate(bild, v, cv2.TM_CCOEFF_NORMED)
            _, w, _, (x, y) = cv2.minMaxLoc(r)
            if w < 0.8:
                pos = None
                time.sleep(0.25)
                continue
            if pos and abs(pos[0] - x) <= 3 and abs(pos[1] - y) <= 3:
                break
            pos = (x, y)
            time.sleep(0.2)
        else:
            pos = None
        if pos is None:
            self.g.tippe(*INFO_ZU); time.sleep(0.3)
            return False
        for versuch in range(2):
            self.g.tippe(pos[0] + v.shape[1] // 2, pos[1] + v.shape[0] // 2)
            time.sleep(0.5)
            nach = self.g.foto()
            if float(cv2.matchTemplate(nach, v, cv2.TM_CCOEFF_NORMED).max()) < 0.7:
                self.wissen.pop(self._schluessel(u), None)
                return True
        self.speichern(nach, "verkauf_fehl")
        self.g.tippe(*INFO_ZU); time.sleep(0.3)
        return False

    @staticmethod
    def eig_stufen(einheiten) -> int:
        """Active trait levels (2/4/6 different units per trait; duplicates count once)."""
        namen = {}
        for u in einheiten:
            if u.eig in STUFEN and not gebaeude(u):
                namen.setdefault(u.eig, set()).add(u.name or id(u))
            if ZWEIT_EIG.get(u.name or "") and not gebaeude(u):
                namen.setdefault("2:" + ZWEIT_EIG[u.name], set()).add(u.name)
        return sum(sum(1 for st in STUFEN.get(e, STUFEN_ZWEIT) if len(n) >= st) for e, n in namen.items())

    def eig_extra(self, einheiten) -> float:
        """Sum of the pair weights (PAAR_GEWICHT) active on a board."""
        namen = {}
        for u in einheiten:
            if u.name and not gebaeude(u):
                for e in (NAME_EIG.get(u.name), ZWEIT_EIG.get(u.name)):
                    if e:
                        namen.setdefault(e, set()).add(u.name)
        rn = getattr(self, "runde_nr", 0)
        return sum(paar_gewicht(e, k, rn) for e, s in namen.items() for k in range(2, len(s) + 1))

    def eig_delta(self, feld, raus, rein) -> float:
        """Value of the trait levels the swap out -> in gains (+) or loses (-)."""
        if str(self.profil) not in EIG_SCHUTZ_PROFILE:
            return 0.0
        vorher = self.eig_stufen(feld)
        neu = [u for u in feld if u is not raus] + [rein]
        nachher = self.eig_stufen(neu)
        return ((nachher - vorher) * (EIG_STUFE_WERT + (1.0 if self.geschenk_aktiv() else 0.0))
                + self.eig_extra(neu) - self.eig_extra(feld))

    def tausch_wahl(self, bank, feld):
        """(bench unit, board unit or None, star swap?, trait value) for the swap with a full team."""
        # A 2-star monk must never be swapped for a 1-star one, and the same troop twice on the board is quite bad. A bench unit
        # whose troop already stands on the board only goes to the board as a star upgrade of exactly that copy; a duplicate
        # board unit is the first to make room.
        if _V194["planer"]:
            return self._planer_tausch(bank, feld)
        kopien = lambda u: [v for v in feld if u.name and v is not u and v.name == u.name]
        for u in sorted(bank, key=lambda u: -u.sterne):
            kop = kopien(u)
            if kop and all(v.sterne < u.sterne for v in kop):
                return u, min(kop, key=lambda v: v.sterne), True, 0.0
        bank = [u for u in bank if not kopien(u)]
        if not bank:
            return None, None, False, 0.0
        tanks = {u.name for u in feld if u.name in TANK_KERN} if _V178["neu"] else set()
        if _V178["neu"]:  # missing tank to the board; only the 4th one may displace a 2-star unit
            bt = [u for u in bank if u.name in TANK_KERN]
            if bt and len(tanks) < 4:
                b = max(bt, key=lambda u: (u.sterne, self.staerke(u)))
                grenze = max(b.sterne, 2 if len(tanks) == 3 else 1)
                opfer = [u for u in feld if not gebaeude(u) and u.name not in TANK_KERN and u.sterne <= grenze]
                if opfer:
                    f = min(opfer, key=lambda u: self.staerke(u))
                    return b, f, True, self.eig_delta(feld, f, b)
        b = max(bank, key=lambda u: self.staerke(u))
        # never swap modifier buildings (tent, goblin treasure) off the board
        kand = [u for u in feld if not gebaeude(u)] or feld
        if len(tanks) >= 3:  # keep the tank level
            kand = [u for u in kand if u.name not in TANK_KERN] or kand
        doppelt = [u for u in kand if any(v.sterne >= u.sterne for v in kopien(u)) and u.sterne <= b.sterne]
        if doppelt:
            f = min(doppelt, key=lambda u: (u.sterne, self.staerke(u)))
            return b, f, True, self.eig_delta(feld, f, b)
        if str(self.profil) in STERN_SCHUTZ_PROFILE:  # protect stars, stars to the board
            boss = lambda u: u.eig == "boss" or u.name in BOSSE
            bs = max(bank, key=lambda u: (u.sterne, self.staerke(u)))
            sp = str(self.profil) in STERNE_PLAN_PROFILE  # a 1-star boss is no longer a reason to protect
            schwach = [u for u in kand if u.sterne < bs.sterne and (sp or not boss(u))]
            if bs.sterne >= 2 and schwach:
                f = min(schwach, key=lambda u: self.staerke(u) - self.eig_delta(feld, u, bs))
                return bs, f, True, self.eig_delta(feld, f, bs)
            # Boss: prefer displacing a unit without a star lead, otherwise (boss 4 plan) 2 stars too
            kand = [u for u in kand if u.sterne <= b.sterne] or (kand if boss(b) and not sp else [])
        else:
            # 2 stars must never lose to 1 star: a freshly merged 2-star archer was swapped for a 1-star baby dragon (place 4). A
            # non-boss unit never displaces a unit with more stars. Bosses as before (boss 4 plan: a boss may displace 2 stars too).
            if not (b.eig == "boss" or b.name in BOSSE):
                kand = [u for u in kand if u.sterne <= b.sterne]
        if not kand:
            return b, None, False, 0.0
        f = min(kand, key=lambda u: self.staerke(u) - self.eig_delta(feld, u, b))  # trait loss counts
        return b, f, False, self.eig_delta(feld, f, b)

    def _tausch_gewinn(self, u, feld):
        """(gain, swap?) for bench unit u by the rules of tausch_wahl (like step 3: more stars or strength + traits > board + 0.75).
        (None, False) if u may not go onto the board at all.
        """
        b, f, mehr, eb = self.tausch_wahl([u], feld)
        if b is None or f is None:
            return None, False
        g = self.staerke(b) + eb - self.staerke(f)
        return g, bool(mehr or g > 0.75)

    def _karte_tausch_gewinn(self, nm, kk, eig, feld):
        """Swap gain of a shop card as a new 1-star bench unit (None = would never reach the board)."""
        p = Einheit(0, 0, 0, 0, True, 1)
        p.name, p.kosten, p.eig = nm, kk, eig
        return self._tausch_gewinn(p, feld)[0]

    @staticmethod
    def _sperre_rest(start, rn) -> float:
        """Estimated seconds until the drag lock ("get ready") in this placement phase."""
        return SPERRE_SEK[min(max(rn, 1), len(SPERRE_SEK)) - 1] - (time.time() - start)

    def ausgeben_wahl(self, bild, el, kosten, n_bank, besitz, n_bosse, nur_nuetzlich=False, eig_zahl=None):
        """Do not leave elixir unused -> (slot, reason, name, eig, cost) or None. Save only if a new boss (while < 4 different)
        lies in the shop and the elixir for it is still missing. Order: 3 stars, merge, new boss, bench unit (copy of a
        2-star troop, forest/clan, cheap = more shop changes).
        """
        namen = [karte_name(bild, i) for i in range(3)]
        for i in range(3):
            if namen[i] in KOSTEN:
                kosten[i] = KOSTEN[namen[i]]
        pf = [bool(kosten[i]) and self.pfeil(bild, i) for i in range(3)]
        # Boss by name: owning the same 1-star boss = merge (even without a green arrow)
        bn = [boss_name(bild, i) if namen[i] == "Boss" else None for i in range(3)]
        for i in range(3):
            if bn[i] and kosten[i] and besitz.get(bn[i]) == 1:
                pf[i] = True
        ist_boss = [namen[i] == "Boss" or (kosten[i] == 5 and self.laden_eig(bild, i) == "boss") for i in range(3)]
        neu_b = [ist_boss[i] and not (bn[i] and bn[i] in besitz) for i in range(3)]
        sp = str(self.profil) in STERNE_PLAN_PROFILE  # no more saving for bosses, no boss buys here
        if not sp and n_bosse < 4 and any(neu_b[i] and not pf[i] and kosten[i] and kosten[i] > el for i in range(3)):
            return None  # save: needed new boss in the shop, elixir still missing
        kauf = [i for i in range(3) if kosten[i] and kosten[i] <= el]

        def aus(i, grund):
            return (i, grund, bn[i] if namen[i] == "Boss" else namen[i],
                    "boss" if ist_boss[i] else (self.laden_eig(bild, i) or NAME_EIG.get(namen[i])), kosten[i])
        for i in kauf:
            if pf[i] and self.gold_rahmen(bild, i):
                return aus(i, "drei")
        for i in kauf:
            if pf[i]:
                return aus(i, "pfeil")
        if n_bank >= 5:
            return None
        for i in kauf:
            if neu_b[i] and n_bosse < 4 and not sp:
                return aus(i, "boss")
        if n_bank >= 4 and el < 5:
            # keep one bench slot free for boss/copy; not from 5 elixir (buying and selling must be fast; AUFRAEUMEN clears the full
            # bench during placement -> new shop for net 1 elixir)
            return None

        def wert(i):
            w = 3.0 if namen[i] and besitz.get(namen[i], 0) >= 2 else 0.0  # copy: with the next 2 -> 3 stars
            w += 1.0 if self.laden_eig(bild, i) in NUTZER_EIG else 0.0
            return w - 0.3 * kosten[i]
        rest = [i for i in kauf if not ist_boss[i]]
        if str(self.profil) in BANK_LUFT_PROFILE:  # no copy of a 3-star unit onto the bench (also during the fight)
            rest = [i for i in rest if besitz.get(namen[i], 0) < 3]
        if nur_nuetzlich:  # during the fight only copies of own troops (nothing is sold again there)
            kop = [i for i in rest if namen[i] and besitz.get(namen[i], 0) >= 1]
            if not kop and eig_zahl and n_bank <= 2:  # team trait (>= 2x), cost >= 3
                le = {i: self.laden_eig(bild, i) or NAME_EIG.get(namen[i]) for i in rest}
                eg = [i for i in rest if kosten[i] >= 3 and eig_zahl.get(le[i], 0) >= 2]
                if eg:
                    return aus(max(eg, key=lambda i: (eig_zahl.get(le[i], 0), kosten[i])), "eig")
            rest = kop
        # A spend buy went to the bench (3->4) and bench air sold it at once, twice (7 -> 4 elixir). From the keep limit only
        # copies of own troops go to the bench.
        if str(self.profil) in BEHALTEN_PROFILE and n_bank >= bank_keep() and not nur_nuetzlich:
            rest = [i for i in rest if namen[i] and besitz.get(namen[i], 0) >= 1]
        return aus(max(rest, key=wert), "bank") if rest else None

    def umwaelzen_wahl(self, bild, rn, el, kosten, n_bank, frei, rest):
        """Nothing useful in the shop but elixir left: cheapest card, sold again at once (net 1 elixir, new shop)."""
        if (str(self.profil) not in UMWAELZEN_PROFILE or rn < UMWAELZEN_AB or frei > 0 or n_bank >= 5 or rest < 5):
            return None
        kauf = [i for i in range(3) if kosten[i] and kosten[i] <= el and el - 1 >= UMWAELZEN_REST]
        if not kauf:
            return None
        i = min(kauf, key=lambda i: kosten[i])
        nm = karte_name(bild, i)
        nm = boss_name(bild, i) if nm == "Boss" else nm
        return i, "umwaelzen", nm, self.laden_eig(bild, i) or NAME_EIG.get(nm), kosten[i]

    @staticmethod
    def bank_sterne(bild) -> int:
        """Occupied bench slots via the star symbol below the slot (pink = 1 star, gold = 2/3 stars).
        Works during the fight too; bank_belegt (wood) missed small units (3 instead of 4).
        """
        hsv = cv2.cvtColor(bild[780:802], cv2.COLOR_BGR2HSV)
        n = 0
        for x, _ in BANK:
            r = hsv[:, x - 14:x + 14]
            rosa = (((r[..., 0] >= 160) | (r[..., 0] <= 4)) & (r[..., 1] > 90) & (r[..., 2] > 170)).sum()
            gold = ((r[..., 0] >= 18) & (r[..., 0] <= 32) & (r[..., 1] > 120) & (r[..., 2] > 225)).sum()
            n += int(rosa >= 10 or gold >= 8)
        return n

    def aufgabe_holen(self, bild, rn: int, z: dict) -> bool:
        """Claim waiting ruler quest rewards (up to 3 tiers in a row). True if something was tapped."""
        if str(self.profil) not in AUFGABE_PROFILE or z.get("aufgabe", 0) >= AUFGABE_MAX:
            return False
        offen = mt_aufgabe.fenster(bild)
        if not offen and not mt_aufgabe.bereit(bild):
            return False
        z["aufgabe"] = z.get("aufgabe", 0) + 1
        t0 = time.time()
        if not offen:
            pk = mt_aufgabe.punkt(bild, getattr(self, "_aufg_fehl", 0))
            self.g.wische(*pk, *pk, 100)
        alt = None
        for _ in range(3):
            b = None
            for warte in range(26):  # opening animation ~0.6 s
                time.sleep(0.08)
                b = self.g.foto()
                if mt_aufgabe.fenster(b):
                    break
                if alt is None and not offen and warte in (9, 17) and mt_aufgabe.bereit(b):  # no reaction: next point at once
                    self._aufg_fehl = getattr(self, "_aufg_fehl", 0) + 1
                    pk = mt_aufgabe.punkt(b, self._aufg_fehl)
                    self.g.wische(*pk, *pk, 100)
            else:
                if alt is None:
                    self.log(f"AUFGABE R{rn}: Fenster geht nicht auf ({time.time() - t0:.1f}s)")
                    self.speichern(b, f"aufgabe_zu_r{rn}")
                    # a single miss is usually the round change; another point only after two in a row
                    self._aufg_serie = getattr(self, "_aufg_serie", 0) + 1
                    if self._aufg_serie >= 2:
                        self._aufg_fehl = getattr(self, "_aufg_fehl", 0) + 1
                break
            if alt is None and not offen:
                if getattr(self, "_aufg_serie", 0) >= 2:
                    self.log(f"AUFGABE-PUNKT {pk} oeffnet das Fenster")
                self._aufg_serie = 0
            time.sleep(0.3)  # flash over the pictures
            b = self.g.foto()
            if not mt_aufgabe.fenster(b):
                break
            texte = mt_aufgabe.texte(b, self.ocr())
            if texte == alt:  # choice had no effect yet
                break
            alt = texte
            eigene = [{"name": i.get("name"), "sterne": i.get("sterne"), "kosten": i.get("kosten"), "bank": k[2]}
                      for k, i in self.wissen.items() if i.get("name") != "Attrappe"]
            w = [mt_aufgabe.wert(t, rn, eigene, name_finden, KOSTEN) for t in texte]
            if _V186["neu"]:
                w = [(REKRUT_WERT[mt_aufgabe.rekrut_stufe(t)], f"{a} Stufe {mt_aufgabe.rekrut_stufe(t)}") if mt_aufgabe.art(t)[0] == "neue_truppe" else (x, a)
                     for (x, a), t in zip(w, texte)]
            i = 0 if w[0][0] >= w[1][0] else 1
            self.speichern(b, f"aufgabe_r{rn}")
            for versuch_nr in range(3):
                self.g.wische(*mt_aufgabe.WAHL[i], *mt_aufgabe.WAHL[i], 90)
                time.sleep(0.45)
                b = self.g.foto()
                if not mt_aufgabe.fenster(b) or mt_aufgabe.texte(b, self.ocr()) != texte:
                    break
            self.log(f"AUFGABE R{rn}: {w[i][1]} ({w[i][0]:.1f}) statt {w[1 - i][1]} ({w[1 - i][0]:.1f}) "
                     f"in {time.time() - t0:.1f}s | {texte[0][:60]!r} / {texte[1][:60]!r}")
            self._runde_akt.append(("aufgabe", w[i][1], w[1 - i][1]))
            if not mt_aufgabe.fenster(b) and not mt_aufgabe.bereit(b):
                break
        self._vorbild = None
        return True

    def kampf_kauf(self, bild) -> None:
        """Spend elixir during the fight. Buys land on the bench, merges happen at once. No einheiten() reading during the fight
        (moving units would shift the knowledge).
        """
        kk = getattr(self, "_kk", None)
        if kk is None:
            st = getattr(self, "_kampf_stand", (0, {}, 0))
            kk = self._kk = {"t": 0.0, "n": 0, "fehl": 0, "bank": st[0], "besitz": st[1], "bosse": st[2], "foto": 0,
                             "start": time.time(), "gegner": 0}
        if not getattr(self, "_glueck", True) and str(self.profil) in GLUECK_KAMPF_PROFILE:
            # good-luck message in the first fight instead of the tight R1 placement (max. 2 attempts per game)
            self._glueck_vers = getattr(self, "_glueck_vers", 0) + 1
            ok = viel_glueck.senden("mt", self.g.tippe, self.g.foto, self.log)
            # The R1 fight sometimes lasts only ~6 s. Sending (4-7 s) then runs into the VS frame of the next round, the closing tap
            # (second tap on the chat button) hits a field that opens later, and the chat field covers shop + elixir during
            # placement: 18 s without action, 1 SETZE, -3 and -4 lives, place 4. 13x "text not found", 3 rounds with >= 17 s of
            # silence. Now: tap neutrally afterwards, early in placement.
            if ok:
                self._chat_verdacht = 0.0
            else:
                self._chat_verdacht = time.time()
                for _ in range(2):
                    time.sleep(0.6)
                    self.g.tippe(*INFO_ZU)
            if ok or self._glueck_vers >= 2:
                self._glueck = True
            return
        if time.time() - kk.get("start", 0) >= 2 and time.time() - kk.get("aufg_t", 0) >= 3:
            kk["aufg_t"] = time.time()
            if self.aufgabe_holen(bild, getattr(self, "runde_nr", 0), kk):
                return
        if not kk.get("gegner") and getattr(self, "runde_nr", 0) >= 1 and time.time() - kk.get("start", 0) >= (4 if self.runde_nr <= 3 else 2):
            # record the enemy board (recording only)
            kk["gegner"] = 1
            self.speichern(bild, f"kampf_r{self.runde_nr}")
        if str(self.profil) not in AUSGEBEN_PROFILE:
            return
        if kk["n"] >= KAMPF_KAUF_MAX or kk["fehl"] >= 2 or time.time() - kk["t"] < 0.8:  # 1.5 -> 0.8 s
            return
        kk["t"] = time.time()
        el = elixier_lesen(bild)
        if not el or el < 2:
            return
        # count the bench during the fight; the value from placement was stale after a swap (2 instead of 4)
        kk["bank"] = self.bank_sterne(bild)
        wahl = self.ausgeben_wahl(bild, el, [self.kosten(bild, i) for i in range(3)], kk["bank"], kk["besitz"], kk["bosse"],
                                  nur_nuetzlich=True,
                                  eig_zahl=getattr(self, "_kampf_eig", None) if str(self.profil) in KAMPF_EIG_PROFILE else None)
        if not wahl:
            if not kk.get("diag"):  # record once per fight what was left over
                kk["diag"] = 1
                self.log(f"KAMPF-ELIXIER {el} ohne Kauf: laden={[(karte_name(bild, j), self.laden_eig(bild, j), self.kosten(bild, j)) for j in range(3)]} "
                         f"bank={kk['bank']} team_eig={getattr(self, '_kampf_eig', None)}")
            return
        i, grund, nm, eig, k = wahl
        ok, nach = self.kaufen(bild, i)
        # the shop card changes more slowly during the fight ("without effect", but elixir 6 -> 3)
        if not ok:
            time.sleep(0.6)
            nach = self.g.foto()
            ok = not all(self.gleich(self.karte(nach, j), self.karte(bild, j)) > 0.9 for j in range(3))
        el2 = elixier_lesen(nach)
        if el2 is not None:
            ok = el2 < el
        if kk["foto"] < 1:
            kk["foto"] += 1
            self.speichern(bild, "kampf_kauf")
        self.log(f"KAMPF-KAUF slot={i} {nm or '?'} ({eig}, {k}) grund={grund} elixier={el} bank={kk['bank']}: "
                 f"{'OK' if ok else 'ohne Wirkung'}")
        if not ok:
            kk["fehl"] += 1
            self.info_schliessen(nach)
            return
        kk["n"] += 1
        if grund == "boss":
            kk["bosse"] += 1
        if grund == "pfeil" and nm:
            kk["besitz"][nm] = 2  # do not count it as a merge again
        if grund not in ("pfeil", "drei"):
            self.vergiss(BANK[min(kk["bank"], 4)][0], 740, True)  # do not inherit old bench knowledge
            self.erwarte(BANK[min(kk["bank"], 4)][0], 760, True, {"name": nm, "kosten": k, "eig": eig, "sterne": 1, "t": time.time()})

    def geschenk_aktiv(self) -> bool:
        # season 12: trait training also pays elixir per trait level -> same buy bonus, on all profiles
        m = getattr(self, "_modi", [])
        return "Eigenschaftstraining" in m or (str(self.profil) in GESCHENK_PROFILE and "Eigenschaftsgeschenk" in m)

    def gift_aktiv(self) -> bool:
        return str(self.profil) in GIFT_PROFILE and "Giftzone" in getattr(self, "_modi", [])

    def gratis_aktiv(self) -> bool:
        return str(self.profil) in GRATIS_PROFILE and "Gratisstart" in getattr(self, "_modi", [])

    def gratis_wahl(self, bild, kosten, team, feld, bank):
        """Free start: the first unit of the round costs nothing -> (slot, reason, name, eig, cost, value) or None."""
        feldn = {u.name for u in feld if u.name}
        frei = team[1] - team[0] - len([u for u in bank if u.name not in feldn])
        bosse = {u.name for u in feld + bank if u.eig == "boss" or u.name in BOSSE}
        eins = {u.name for u in feld + bank if u.name and u.sterne == 1}
        self._haupt = self.haupt_ki(feld + bank)
        best = None
        for i in range(3):
            nm = karte_name(bild, i)
            eig = self.laden_eig(bild, i)
            pf = self.pfeil(bild, i)
            bv = False
            if nm == "Boss":
                nm = boss_name(bild, i)
                eig = eig or ("boss" if nm else None)
                bv = bool(nm) and nm in eins
                pf = pf or bv
            kk = KOSTEN.get(nm) or kosten[i]
            if (eig is None or not kk) and not pf:
                continue   # unlesbar
            kk = kk or 2
            if not pf and frei <= 0 and len(bank) >= 5:
                continue  # no room on board and bench
            ks = self.karten_staerke(nm, kk, eig, feld)
            if pf and self.gold_rahmen(bild, i):
                sc, gr = 3000 + kk, "drei"
            elif bv:
                sc, gr = 2800 + kk, "pfeil"
            elif eig == "boss" and not pf and len(bosse) < 4 and not (nm and nm in bosse):
                sc, gr = 2200 + 100 * kk, "boss"
            elif pf:
                sc, gr = 2000 + 100 * kk + 10 * ks, "pfeil"
            else:
                sc, gr = 1000 + 100 * kk + 10 * ks - (150 if nm in feldn else 0), "gratis"
            if best is None or sc > best[5]:
                best = (i, gr, nm, eig, kk, sc)
        return best

    def gift_lesen(self, bild, einheiten) -> set:
        """Remember poison tiles."""
        if not self.gift_aktiv():
            return set()
        try:
            gift = getattr(self, "_gift", set())
            besetzt = {wabe(u.x, u.y + 28) for u in einheiten if not u.bank}
            neu = set()
            for g in GITTER:
                if g in gift:
                    continue
                a = gift_anteil(bild, g)
                if a > 0.15 or (g in besetzt and a > 0.04 and
                               any((h[0] - g[0]) ** 2 + (h[1] - g[1]) ** 2 < 70 ** 2 for h in gift | neu if h != g)):
                    neu.add(g)
            if neu:
                gift |= neu
                self._gift = gift
                self.log(f"GIFT: {sorted(neu)} -> jetzt {len(gift)} Felder")
            return gift
        except Exception as ex:
            self.log(f"GIFT-LESEN fehlgeschlagen ({ex})")
            return getattr(self, "_gift", set())

    def _fern_nachbarn(self, f, belegt) -> int:
        """Own ranged units on the board in hexes neighbouring f (unit point ~40 px above the hex)."""
        return sum(1 for u in belegt if u.name in FERN and not getattr(u, "bank", False)
                   and (u.x - f[0]) ** 2 + (u.y + 40 - f[1]) ** 2 < FERN_NACHBAR_PX ** 2)

    def freies_feld(self, bild, fern: bool, belegt: list[Einheit], gitter: bool = False,
                    reihen: tuple = ()) -> tuple[int, int] | None:
        reihe = (HINTEN if fern else VORNE) + FELDER
        verteilt = (fern and str(self.profil) in FERN_VERTEILT_PROFILE
                    and not (str(self.profil) in FERN_AB_PROFILE and getattr(self, "spiele", 0) % 2 == 1))
        gift = self.gift_lesen(bild, belegt) if self.gift_aktiv() else set()
        if gift or gitter or reihen:
            # Poison mode: real hexes instead of FELDER points (the occupied check of the points took free hexes for occupied).
            # Ranged as far back as possible, melee in front, each towards the middle; never on poison.
            besetzt = {wabe(u.x, u.y + 28) for u in belegt if not getattr(u, "bank", False)}
            if str(self.profil) in TRUHE_VOR_PROFILE:  # chest/decoy occupies its hex
                besetzt |= {wabe(u.x, u.y + 28) for u in getattr(self, "_attrappen_jetzt", [])}
            frei = [g for g in GITTER if g not in gift and g not in besetzt and g not in self._feld_fehl and self.ist_gras(bild, g)]
            if reihen and not gift and not gitter:
                # preferred row first, towards the middle within it; nothing free -> old points below
                gut = [g for g in frei if g[1] in reihen]
                if gut and verteilt:
                    w = min(gut, key=lambda g: (self._fern_nachbarn(g, belegt), reihen.index(g[1]), abs(g[0] - 265)))
                    self.log(f"FERN-VERTEILT (ki135) ORDNEN-Ziel {w}, Nachbarn {self._fern_nachbarn(w, belegt)}")
                    return w
                if gut:
                    return min(gut, key=lambda g: (reihen.index(g[1]), abs(g[0] - 265)))
            elif not frei:
                return None
            else:
                return max(frei, key=lambda g: (g[1] if fern else -g[1]) - 0.5 * abs(g[0] - 265))
        if verteilt:
            frei = [f for f in HINTEN if f not in self._feld_fehl
                    and not any(abs(u.x - f[0]) < 26 and -20 < f[1] - u.y < 60 for u in belegt)
                    and self.ist_gras(bild, f)]
            if frei:
                w = min(frei, key=lambda f: (self._fern_nachbarn(f, belegt), -f[1], abs(f[0] - 270)))
                self.log(f"FERN-VERTEILT (ki135) Ziel {w}, Nachbarn {self._fern_nachbarn(w, belegt)}")
                return w
        for f in reihe:
            if f in self._feld_fehl:
                continue
            # occupied? unit points lie ~40 px above the field centre
            if any(abs(u.x - f[0]) < 26 and -20 < f[1] - u.y < 60 for u in belegt):
                continue
            if self.ist_gras(bild, f):
                return f
        # River mode R5/R6 team 6/7, a 2-star royal giant on the bench, 11 -> 19 elixir: none of the fixed FELDER points free ->
        # no SETZE, no buy, two rounds of nothing, eliminated. Then search the real hexes (GITTER).
        if not (gift or gitter or reihen):
            w = self.freies_feld(bild, fern, belegt, gitter=True)
            if w:
                self.log(f"FREIES-FELD (ki159b): feste Punkte belegt -> Wabe {w}")
            return w
        return None

    def aufstellung_zug(self, bild, feld: list[Einheit]):
        """One rearrangement (unit, target field) or None: ranged units from the front row to the back, melee units
        from the back row to the front (unit point: front row y ~540, back row ~660).
        """
        echte = [u for u in feld if u.name and not gebaeude(u)]
        if self.gift_aktiv():
            # Poison mode: drag the strongest unit on a poison tile to a free poison-free tile first
            gift = self.gift_lesen(bild, feld)
            for u in sorted(echte, key=lambda u: -self.staerke(u)):
                w = wabe(u.x, u.y + 28)
                if w in gift:
                    ziel = self.freies_feld(bild, u.name in FERN, feld)
                    if ziel and (u.name, ziel) not in getattr(self, "_ordnen_fehl", set()):
                        self.log(f"GIFT-FLUCHT {u} steht auf Gift {w} -> {ziel}")
                        return u, ziel
        if (str(self.profil) in TRUHE_VOR_PROFILE and "Koboldschatz" in getattr(self, "_modi", [])) \
                or "Eigenschaftenattrappe" in getattr(self, "_modi", []):
            # drag the own goblin treasure chest from the back half into the front row (middle first)
            for t in getattr(self, "_attrappen_jetzt", []):
                if t.y > 630:
                    ziel = self.freies_feld(bild, False, feld, True)
                    if ziel and ziel[1] == 568:
                        self.log(f"ATTRAPPE/TRUHE-VOR {t} -> {ziel}")
                        return t, ziel
        if str(self.profil) in FLUSS_VOR_PROFILE and "Fluss" in getattr(self, "_modi", []):
            # strongest melee unit not yet on a river tile -> next free river tile
            besetzt = {wabe(u.x, u.y + 28) for u in feld if not getattr(u, "bank", False)}
            besetzt |= {wabe(u.x, u.y + 28) for u in getattr(self, "_attrappen_jetzt", [])}
            frei = [g for g in FLUSSFELDER if g not in besetzt and g not in self._feld_fehl
                    and (bild is None or ist_fluss(bild, g))]
            if frei:
                for u in sorted(echte, key=lambda u: -self.staerke(u)):
                    if u.name in FERN or wabe(u.x, u.y + 28) in FLUSSFELDER:
                        continue
                    ziel = min(frei, key=lambda g: (g[0] - u.x) ** 2 + (g[1] - u.y - 28) ** 2)
                    if (u.name, ziel) not in getattr(self, "_ordnen_fehl", set()):
                        self.log(f"FLUSS-VOR (ki148) {u} -> Flussfeld {ziel}")
                        return u, ziel
        gitter = str(self.profil) in ORDNEN_PROFILE
        rh = str(self.profil) in ORDNEN_REIHEN_PROFILE
        for u in echte:
            if u.name in FERN and u.y < 580:
                ziel = self.freies_feld(bild, True, feld, gitter, ORDNEN_FERN if rh else ())
                if ziel and ziel[1] >= (645 if rh else 650):
                    return u, ziel
        for u in echte:
            if u.name not in FERN and u.y > 630:
                ziel = self.freies_feld(bild, False, feld, gitter, ORDNEN_NAH if rh else ())
                if ziel and ziel[1] <= (606 if rh else 600):
                    return u, ziel
        return None

    # ------------------------------------------------------------ Runde
    def runde(self) -> bool:
        """Allow the fast capture (mt_nemu) only in the placement phase."""
        self.g.schnell = self.g.nemu is not None
        try:
            return self._runde_ablauf()
        finally:
            self.g.schnell = False

    def _runde_ablauf(self) -> bool:
        # Restart on the result screen after the old process had already pressed "battle" -> entry mid game without
        # neues_spiel(), crash AttributeError '_ordnen_fehl'
        if not hasattr(self, "_ordnen_fehl"):
            self.neues_spiel("Start mitten im Spiel")
            # neues_spiel sets _lernbar, but never learn from a game joined mid-way (already eliminated after a PC restart, a purple
            # "4" learned as place 1)
            self._lernbar = False
        ps = getattr(self, "_pstart", 0.0)
        gleiche_phase = time.time() - ps < 70
        start = ps if gleiche_phase else time.time()
        if not gleiche_phase:
            self.runde_nr = getattr(self, "runde_nr", 0) + 1
            self._zaehler = {"zyklen": 0, "kaeufe": 0, "infos": 0, "tausch": 0, "items": 0, "verkauf": 0, "setz_fehl": 0}
            self._feld_fehl = set()
            self._item_fehl = 0
            self._runde_akt = []
            self._leben = None
            self._leben_vers = 0
            self._kk = None  # fight buys per round
        self._pstart = start
        z = self._zaehler
        still = z.setdefault("still", {})  # silent passes per reason (diagnosis R1 without buy)
        ende = start + 60
        self._abbruch = False
        intro = leer = fehlkauf = idle = 0
        team_bek = getattr(self, "_team_bek", None)
        if not gleiche_phase and team_bek and self.runde_nr <= 5:
            # +1 slot every round (round n -> limit n+2 up to round 5). The display is often unreadable at round start -> old limit
            # (2,3) instead of 2/4 -> boss bought for 5, team stayed 3/4, place 4
            team_bek = (team_bek[0], max(team_bek[1] + 1, self.runde_nr + (getattr(self, "_limit_off", None) or 2)))
        dk = getattr(self, "_deckel", (30, 0.0))
        deckel = dk[0] if time.time() - dk[1] < 25 else 30
        rn = self.runde_nr
        VERSATZ = ((0, -14), (0, 14), (-18, 0), (18, 0), (0, 0))
        kugel_tipps = 0
        self._vorbild = None
        while time.time() < ende:
            bild = self._naechstes_bild(z, rn)  # after a buy often the check capture
            self._bild = bild
            ph = self.phase(bild)
            if ph != "platzierung":
                if ph == "unbekannt" and intro < 12:
                    still["phase"] = still.get("phase", 0) + 1
                    intro += 1; time.sleep(0.5); continue
                self._abbruch = True
                break
            # Learn to recognise modifiers (ascension: at end of round 3 the unit on the rightmost bench slot becomes 3 stars).
            # Captures first, then recognition.
            if rn <= 1 and z.get("r1_fotos", 0) < 3 and time.time() - start > 1.5 * z.get("r1_fotos", 0):
                z["r1_fotos"] = z.get("r1_fotos", 0) + 1
                self.speichern(bild, f"r1_start{z['r1_fotos']}")
            if mt_aufgabe.fenster(bild) and self.aufgabe_holen(bild, rn, z):
                continue
            if self.info_schliessen(bild):
                still["info_zu"] = still.get("info_zu", 0) + 1
                continue
            if getattr(self, "_leben", None) is None and getattr(self, "_leben_vers", 0) < 3:
                self._leben = self.leben_lesen(bild)
                # an attempt only counts once the player bar is visible (the VS overlay dims it)
                if getattr(self, "_leben_kachel", True):
                    self._leben_vers = getattr(self, "_leben_vers", 0) + 1
                if self._leben == 1 and getattr(self, "_leben_alt", 10) > 5 and not getattr(self, "_leben_sicher", False):
                    self._leben = None
                if self._leben is not None:
                    self._leben_alt = self._leben
                    self.log(f"LEBEN runde={rn}: {self._leben}")
                    if rn >= 2:  # frame at round start (leftover gold/pink question marks)
                        self.speichern(bild, f"start_r{rn}")
            if self.selbst_tot(bild):
                if not getattr(self, "_tot_gemeldet", False):
                    self._tot_gemeldet = True
                    self.speichern(bild, "selbst_tot")
                    self.log("SELBST AUSGESCHIEDEN - keine Aktionen mehr")
                self._abbruch = True
                time.sleep(2)
                break
            # VS intro (round 1) / overlay: the header already shows 'placement phase', but shop and elixir are covered. The bot took
            # that for 'nothing to do' -> 15 s lock -> round 1 without a buy (1/3 units), 1 HP after 2 rounds, place 4. Now: wait
            # until readable.
            el = elixier_lesen(bild)
            # send the good-luck message at game start, once per game, as soon as the shop is readable
            if rn <= 1 and el is not None and not getattr(self, "_glueck", True) \
                    and str(self.profil) not in GLUECK_KAMPF_PROFILE:
                self._glueck = True
                viel_glueck.senden("mt", self.g.tippe, self.g.foto, self.log)
                continue
            kosten = [self.kosten(bild, i) for i in range(3)]
            # Price from the recognised name; the digit read 2 or 3 for 5 cards and nothing in ~8 % (262 of ~3200 shop readings; a
            # card without a price was never bought, not even as a merge)
            for i in range(3):
                nm_i = karte_name(bild, i)
                if nm_i in KOSTEN:
                    kosten[i] = KOSTEN[nm_i]
            eigs = [self.laden_eig(bild, i) if kosten[i] else None for i in range(3)]
            if el is None and not any(eigs):
                still["laden_leer"] = still.get("laden_leer", 0) + 1
                leer += 1
                zv = self.v.get("knopf_zurueck")  # spectator view of an opponent: no shop there, leave it at once
                if zv is not None and float(cv2.matchTemplate(bild[840:930], zv, cv2.TM_CCOEFF_NORMED).max()) > 0.85:
                    self.log(f"ZUSCHAUER-ANSICHT R{rn}: zurueck zum eigenen Feld")
                    self.g.tippe(270, 884)
                    time.sleep(0.5)
                    continue
                # after a failed good-luck message close on the 2nd and 4th empty capture already (otherwise only on the 8th)
                chat = getattr(self, "_chat_verdacht", 0.0) and time.time() - self._chat_verdacht < 90
                if leer in (8, 20) or (chat and leer in (2, 4)):
                    if chat and leer in (2, 4):
                        self.log(f"CHAT-ZU R{rn}: Laden {leer}x nicht lesbar nach misslungenem Viel Glueck -> Tipp {INFO_ZU}")
                    self.g.tippe(*INFO_ZU)
                time.sleep(0.4)
                continue
            self._chat_verdacht = 0.0  # shop readable -> no chat field in the way
            if time.time() - start < 24 and self.aufgabe_holen(bild, rn, z):
                continue  # rewards first: elixir and units count for the purchases of this round
            # --- 0) orbs (question marks) always first: elixir, equipment, team+1, 3-star troop
            def fehl(p):
                return sum(abs(p[0] - q[0]) < 25 and abs(p[1] - q[1]) < 25 for q in self.orb_sperre)
            k = [p for p in self.kugeln(bild, gold=True) if fehl(p) < len(VERSATZ)]
            # River mode has three glowing river tiles that count as orbs. R1 (12 s left at the first capture): 3 taps of ~4 s each,
            # then the fight with 1/2 units. River mode R1 without a buy in 2/5 and 4/7 games (place 3.8 / 3.0). Turquoise does not
            # separate (sphere paradise orbs are turquoise too) -> in R1 at most one orb tap before the needed buys, the rest after.
            # Sphere paradise: the first orb often gives a boss, the team is then full (2/2) and no buy follows; without this
            # exception the other orbs would lie there all of R1.
            team_voll = bool(team_bek) and team_bek[0] >= team_bek[1]
            if k and rn == 1 and kugel_tipps >= 1 and z["kaeufe"] < (getattr(self, "_limit_off", None) or 2) and not team_voll:
                if not z.get("kugel_r1_log"):
                    z["kugel_r1_log"] = 1
                    self.log(f"KUGEL-R1: {len(k)} weitere Kugel(n) erst nach dem Kauf")
                k = []
            if k and kugel_tipps < 14:
                kugel_tipps += 1
                p = k[0]
                dx, dy = VERSATZ[fehl(p)]
                self.g.tippe(p[0] + dx, p[1] + dy)
                time.sleep(0.5)
                nb = self.g.foto()
                if self.info_schliessen(nb):
                    self.orb_sperre.append(p)
                elif any(abs(p[0] - q[0]) < 25 and abs(p[1] - q[1]) < 25 for q in self.kugeln(nb, gold=True)):
                    if self.kugel_tuerkis(bild, p):
                        self.orb_sperre.extend([p] * len(VERSATZ))
                    else:
                        self.orb_sperre.append(p)
                else:
                    deckel = 30   # Kugel gab Elixier
                self.log(f"KUGEL bei {p} getippt (Versatz {dx},{dy})")
                continue
            # --- Zustand
            units = self.einheiten(bild)
            # decoys (modifier) are not own units -> never count/swap/sell
            self._attrappen_jetzt = [u for u in units if u.name == "Attrappe" and not u.bank]
            units = [u for u in units if u.name != "Attrappe"]
            feld = [u for u in units if not u.bank]
            self._feld_jetzt = feld  # pair protection in staerke()
            bank = [u for u in units if u.bank]
            if str(self.profil) in PLAN_PROFILE:
                pl = "tank" if _V178["neu"] else plan_waehlen(getattr(self, "_plan", None), feld + bank)
                if pl != getattr(self, "_plan", None):
                    self.log(f"KI171 PLAN R{rn}: {getattr(self, '_plan', None)} -> {pl} "
                             f"{ {k: round(plan_punkte(k, feld + bank), 1) for k in PLAENE} }")
                    self._plan = pl
            team = self.team(bild)
            if team and team[0] == 0 and len(feld) > 0:
                team = (len(feld), team[1])  # read (0, 5) with 4 units on the board
            # Display at round start READABLE but still old (2/3 in round 2): 23x at the first buy of the round, e.g. boss for 5
            # instead of 2 fillers, fight with 3/4, place 4.
            # The limit is round + 2 up to 7 (RUHE lines: R1 3, R2 4, R3 5, R4 6, R5+ 7, rarely 8).
            # Some profiles have round 1 = 2 slots (limit round + 1). The correction turned a correctly read 3/3 in round 2 into 3/4
            # -> filler buy without a slot, 21 of 27 SETZE "without effect", place 4.
            # The plan now comes from the round 1 display (2 or 3); without a reading it stays round + 2.
            if team and rn == 1 and team[1] in (2, 3) and team[1] - 1 != getattr(self, "_limit_off", None):
                self._limit_off = team[1] - 1
                self.log(f"TEAM-PLAN: Runde 1 hat {team[1]} Plaetze -> Obergrenze Runde + {self._limit_off}")
            off = getattr(self, "_limit_off", None) or 2
            if team and rn >= 2 and team[1] == min(rn, 5) + off - 1:
                self.log(f"TEAM-LIMIT veraltet gelesen {team} in Runde {rn} -> {team[1] + 1}")
                team = (team[0], team[1] + 1)
            if team:
                team_bek = team
            elif team_bek:
                team = (len(feld), max(team_bek[1], len(feld)))
            else:
                team = (len(feld), max(len(feld), min(rn, 5) + off))  # round 1 = 3 slots (was rn + 1)
            self._team_bek = team_bek
            anzeige_voll = team[0] >= team[1]
            if team[0] >= team[1] > len(feld) and time.time() - z.get("platz_frei", 0.0) < 3:
                team = (len(feld), team[1])
            frei = team[1] - team[0]
            self._deckel = (deckel, time.time())
            if el is not None:
                deckel = el
            elix = el if el is not None else (deckel if any(kosten) else None)
            if elix is None:
                still["elixier"] = still.get("elixier", 0) + 1
                leer += 1
                if leer in (2, 5):
                    self.g.tippe(*INFO_ZU)
                time.sleep(0.4)
                continue

            # --- Ascension mode: at the end of round 3 the unit on the rightmost bench slot becomes a powerful 3-star unit. In
            # round 3 put the unit with the biggest gain (1-star boss) on the right bench slot first; it stays there until round end
            # (do not place, swap or sell). The free board slot is then filled normally from bench/buy.
            if rn == 3 and "Aufstieg" in getattr(self, "_modi", []):
                if not z.get("aufstieg") and z.get("aufstieg_vers", 0) < 2:
                    for u in feld + bank:
                        if u.name is None and z["infos"] < 14:
                            z["infos"] += 1
                            self.info_lesen(u)
                    best = self.aufstieg_wahl(feld, bank)
                    if best is not None and best.bank and abs(best.x - AUFSTIEG_X) < 25:
                        z["aufstieg"] = 1
                        self.log(f"AUFSTIEG: {best} liegt schon auf dem rechten Bankplatz")
                    elif best is not None:
                        z["aufstieg_vers"] = z.get("aufstieg_vers", 0) + 1
                        info = {"name": best.name, "kosten": best.kosten, "eig": best.eig, "sterne": best.sterne}
                        self.vergiss(best.x, best.y, best.bank)
                        self.erwarte(BANK[4][0], 760, True, info)
                        # Since the short drag 24/24 AUFSTIEG without effect: the unit landed on the board (379,660) instead of the bench; with
                        # the old drag 19/19 OK. Without ascension the free 3-star unit is missing (eliminated in R3)
                        self._zug(best.x, best.y + 12, BANK[4][0], BANK[4][1], 600, lang=True)
                        time.sleep(0.5)
                        ok = any(u.bank and abs(u.x - AUFSTIEG_X) < 25 for u in self.einheiten(self.g.foto()))
                        if ok:
                            z["aufstieg"] = 1
                        self.log(f"AUFSTIEG: {best} -> rechter Bankplatz {BANK[4]}: {'OK' if ok else 'ohne Wirkung'}")
                        self._runde_akt.append(("aufstieg", best.name, ok))
                        continue
                bank = [u for u in bank if abs(u.x - AUFSTIEG_X) >= 25]  # the ascension unit stays put

            # --- 1) bench to board while there is room (strongest first)
            if frei > 0 and bank and z["setz_fehl"] < 2:
                for u in bank:
                    if u.name is None and z["infos"] < 12:
                        z["infos"] += 1
                        self.info_lesen(u)
                # no second copy to the board while a buy is affordable (then kauf_wahl fills the slot)
                feldn = {v.name for v in feld if v.name}
                bezahlbar = bool(elix) and any(k and k <= elix for k in kosten)
                kand = [u for u in bank if u.name not in feldn] or ([] if bezahlbar else bank)
                b = max(kand or bank, key=lambda u: self.staerke(u))
                ziel = (self.freies_feld(bild, b.name in FERN, feld, reihen=ORDNEN_FERN if b.name in FERN else ORDNEN_NAH)
                        if kand else None)
                if ziel:
                    px, py = b.punkt()
                    self._zug(px, b.y + 12, ziel[0], ziel[1], 350)
                    time.sleep(0.4)
                    nb = [u for u in self.einheiten(self.g.foto()) if u.bank]
                    ok = len(nb) < len(bank)
                    if ok:
                        # Clear bench slot knowledge; otherwise the next bought bench unit inherited the name (a boss bandit counted as "spear
                        # goblin", was not swapped and sold in R4)
                        self.vergiss(b.x, b.y, True)
                        self.erwarte(ziel[0], ziel[1] - 40, False, {"name": b.name, "kosten": b.kosten, "eig": b.eig, "sterne": b.sterne})
                        team_bek = (team[0] + 1, team[1])
                    else:
                        self._feld_fehl.add(ziel)
                        z["setz_fehl"] += 1
                        if anzeige_voll:
                            z["voll_bei"] = min(len(feld), z.get("voll_bei", 99))
                        if z["setz_fehl"] >= 2:
                            team_bek = (team[1], team[1])  # team is apparently full
                    self.log(f"SETZE {b} -> {ziel} team={team}: {'OK' if ok else 'ohne Wirkung'} (Zug {self._zug_t:.1f}s)")
                    self._runde_akt.append(("setze", b.name, ok))
                    continue

            if TURBO and _V194["planer"] \
                    and not (rn == 3 and "Aufstieg" in getattr(self, "_modi", [])):
                if mt_turbo.lauf(self, z, rn, start, team):
                    deckel = 30
                    continue
            # --- 4) Buy (before equipment and swap; team full: first know which board unit is the weakest)
            ziel_offen = z.get("ziel") and time.time() - z["ziel"][2] < 12
            wahl = None
            gratis = self.gratis_aktiv() and z["kaeufe"] == 0 and z.get("gratis_fehl", 0) < 2
            if gratis:
                wahl = self.gratis_wahl(bild, kosten, team, feld, bank)
                if wahl is None and z.get("gratis_warte", 0) < 5 and time.time() - start < UNLESBAR_SEK:
                    z["gratis_warte"] = z.get("gratis_warte", 0) + 1  # shop not readable yet (VS overlay)
                    time.sleep(0.4)
                    continue
            if wahl is None:
                # Read the starting unit first (otherwise kauf_wahl does not know its trait)
                # A decoy (modifier) read as 'starting unit' does not count -> read the next
                # A starting unit recognised via the bar with an open name is not read again via the info window
                unbek_f = [u for u in feld if (u.name is None or (u.eig is None and u.name != "Attrappe"))
                           and not self.wissen.get(self._schluessel(u), {}).get("leiste")]
                if (str(self.profil) in START_INFO_PROFILE and rn == 1 and frei > 0 and unbek_f
                        and z.get("start_info", 0) < 3 and z["infos"] < 14
                        and time.time() - start < START_INFO_SEK):  # then buy first
                    # Trait (and mostly name) from the bar (~1 ms) instead of the info window (2-4 s), only if the starting unit stands alone
                    # on the board (an orb boss shows no symbol in the bar)
                    su, lt, sk = unbek_f[0], None, None
                    if (str(self.profil) in EIG_LEISTE_PROFILE and not z.get("el_vers") and len(feld) == 1
                            and su is feld[0] and su.name is None and su.eig is None):
                        z["el_vers"] = 1
                        lt = self.eig_leiste(bild)
                        sk = START_NAMEN.get((lt[0], su.y < 600)) if lt else None
                    if sk:
                        su.eig, su.kosten = lt[0], 2  # starting units are 2-cost units
                        su.name = sk[0] if len(sk) == 1 else None  # goblin/forest ranged unit: name open
                        self.wissen[self._schluessel(su)] = {"name": su.name, "kosten": 2, "eig": su.eig,
                                                             "sterne": su.sterne, "t": time.time(), "x": su.x,
                                                             "y": su.y, "leiste": True}
                        self.log(f"EIG-LEISTE R1: {su} eig={lt[0]} (Vorlage {lt[1]:.2f}, Abstand {lt[2]:.2f}), Name "
                                 f"{su.name or 'offen ' + '/'.join(sk)}, statt Infofenster bei t={time.time() - start:.1f}s")
                        self._runde_akt.append(("eig_leiste", lt[0], su.name))
                    else:
                        z["start_info"] = z.get("start_info", 0) + 1
                        z["infos"] += 1
                        t_i = time.time()
                        ok_i = self.info_lesen(unbek_f[0])
                        if ok_i and unbek_f[0].name != "Attrappe":
                            z["start_info"] = 9
                        self.log(f"START-INFO R1: {unbek_f[0]} vor dem Kauf gelesen: {'OK' if ok_i else 'Fenster fehlt'} "
                                 f"({time.time() - t_i:.1f}s)")
                        continue
                wahl = self.kauf_wahl(bild, kosten, elix, team, feld, bank, rn, z)
            sz = self._stern_zuerst(z, frei, bank, feld)
            if sz:
                zurueck = bool(wahl) and wahl[1] not in STERN_VOR
                if not z.get("sz_log"):
                    z["sz_log"] = 1
                    art = "STERN-ZUERST" if sz[0].sterne > sz[1].sterne else "TAUSCH-ZUERST"
                    self.log(f"{art} R{rn}: Bank {sz[0]} statt Feld {sz[1]}"
                             + (f", Kauf {wahl[1]} {wahl[2] or '?'} danach" if zurueck else ""))
                    self._runde_akt.append(("stern_zuerst", sz[0].name, sz[1].name))
                if zurueck:
                    wahl = None
            # Buy merge/3 stars/boss/target at once; info windows (~2 s each) only if the choice depends on the weakest board unit
            # (staerker, sale, cycle)
            sofort = bool(wahl) and wahl[1] in KAUF_SOFORT
            if frei <= 0 and z["infos"] < 14 and not ziel_offen and not sofort:  # target buy after sale goes first
                unbek = [u for u in feld if u.name is None]
                if unbek:
                    z["infos"] += 1
                    self.info_lesen(unbek[0])
                    continue
            if (wahl and not sofort and any(k is None for k in kosten) and time.time() - start < UNLESBAR_SEK
                    and z.get("unlesbar_warte", 0) < UNLESBAR_MAX):
                z["unlesbar_warte"] = z.get("unlesbar_warte", 0) + 1
                if z["unlesbar_warte"] == 1:
                    self.log(f"WARTE R{rn}: Ladenkarte ohne Preis {kosten}, Wahl {wahl[1]} {wahl[2] or '?'} zurueckgestellt")
                time.sleep(0.4)
                continue
            if str(self.profil) in ANIM_WARTE_PROFILE:
                # shop card still in the fade-in animation -> wait briefly instead of skipping it
                if z.get("aw_k") != z["kaeufe"]:
                    z["aw_k"], z["aw_n"], z["aw_ok"] = z["kaeufe"], 0, 0
                anim = [j for j in range(3) if kosten[j] and elix is not None and kosten[j] <= elix
                        and self.laden_eig(bild, j) is None and not self.pfeil(bild, j) and karte_name(bild, j) is None]
                if (wahl and not sofort and anim and z["aw_n"] < ANIM_WARTE_MAX
                        and self._sperre_rest(start, rn) > ANIM_WARTE_REST):
                    z["aw_n"] += 1
                    if z["aw_n"] == 1:
                        self.log(f"ANIM-WARTE R{rn}: Slot {anim} ohne Name/Symbol (Einblendung), Wahl {wahl[1]} "
                                 f"{wahl[2] or '?'} zurueckgestellt")
                    time.sleep(ANIM_WARTE_PAUSE)
                    continue
                if z["aw_n"] and not z["aw_ok"]:
                    z["aw_ok"] = 1
                    self.log(f"ANIM-WARTE R{rn}: nach {z['aw_n']}x " + ("lesbar" if not anim else f"weiter unlesbar {anim}")
                             + (f", Wahl jetzt {wahl[1]} {wahl[2] or '?'}" if wahl else ", keine Wahl"))
                    self._runde_akt.append(("anim_warte", z["aw_n"], not anim, wahl[1] if wahl else None))
            # Two units were sold for ONE princess: the elixir display was still old (1) after the first sale, the target buy did
            # not happen, and the next pass sold again. Open target buy (< 4 s) -> no further sale for the same slot.
            if wahl and wahl[1] == "verkauf_fuer" and z.get("ziel") and z["ziel"][0] == wahl[0] \
                    and time.time() - z["ziel"][2] < 4:
                time.sleep(0.3)
                continue
            if wahl and wahl[1] == "verkauf_fuer" and z["verkauf"] < (MOTOR_MAX if _V186["neu"] else 6):
                # bench units do not fight: turn them into elixir for 3 stars / merge / new boss
                i, _, nm, eig, kk, sc, opfer = wahl
                for u in opfer:
                    z["verkauf"] += 1
                    if not u.bank:
                        z["feld_opfer"] = z.get("feld_opfer", 0) + 1
                    ok = self.verkaufen(u)
                    self.log(f"VERKAUF FUER slot={i} {nm or '?'} ({eig}, {kk}) elixier={elix}: {u} {'OK' if ok else 'Knopf fehlt'}")
                    self._runde_akt.append(("verkauf_fuer", u.name, nm, ok))
                z["ziel"] = (i, kk, time.time())  # the next pass buys exactly this card
                # Buy at once. Of 291 VERKAUF FUER, the fight started before the target buy in 25 %; 15x a board unit had been sold ->
                # fight with one slot fewer (10 -> 5 lives)
                for _v in range(3):  # the elixir display needs a moment after the sale
                    bild2 = self.g.foto()
                    el2 = elixier_lesen(bild2)
                    if el2 is None or el2 >= kk:
                        break
                    time.sleep(0.3)
                k2 = KOSTEN.get(karte_name(bild2, i)) or self.kosten(bild2, i)
                if k2 == kk and (el2 is None or el2 >= kk):
                    ok, nach = self.kaufen(bild2, i)
                    self.log(f"KAUF slot={i} {nm or '?'} ({eig}, {kk}) grund=ziel sofort elixier={el2}: "
                             f"{'OK' if ok else 'ohne Wirkung'}")
                    self._runde_akt.append(("kauf", nm, "ziel", kk, ok))
                    if ok:
                        z["kaeufe"] += 1
                        z["ziel"] = None
                continue
            if wahl and wahl[1] != "verkauf_fuer" and fehlkauf < 4 and z["kaeufe"] < 40:
                i, grund, nm, eig, kk, sc = wahl[:6]
                bank_vor = [(u.x, u.y) for u in bank]
                ok, nach = self.kaufen(bild, i)
                t_nach = time.time()
                self.log(f"KAUF slot={i} {nm or '?'} ({eig}, {kk}) grund={grund} wert={sc:.0f} elixier={elix} "
                         f"team={team} bank={len(bank)}{' GRATIS' if gratis else ''}: {'OK' if ok else 'ohne Wirkung'}")
                self._runde_akt.append(("kauf", nm, grund, kk, ok))
                if not ok:
                    fehlkauf += 1
                    if gratis:
                        z["gratis_fehl"] = z.get("gratis_fehl", 0) + 1
                    else:
                        deckel = min(deckel, kk - 1)
                    self.info_schliessen(nach)
                    continue
                z["kaeufe"] += 1
                deckel = max(0, elix - (0 if gratis else kk) + (1 if grund in ("pfeil", "drei") else 0))
                info = {"name": nm, "kosten": kk, "eig": eig, "sterne": 1, "t": time.time()}
                feld_vor = [(u.x, u.y) for u in feld]
                nach_u = self.einheiten(nach)
                nb = [u for u in nach_u if u.bank]
                neu = [u for u in nb if all(abs(u.x - x) > 25 for x, _ in bank_vor)]
                neu_f = [u for u in nach_u if not u.bank and all(abs(u.x - x) > 20 or abs(u.y - y) > 20 for x, y in feld_vor)]
                if grund == "zyklus":
                    z["zyklen"] += 1
                    besitz_z = {}
                    for _u in feld + bank:
                        if _u.name:
                            besitz_z[_u.name] = max(besitz_z.get(_u.name, 0), _u.sterne)
                    if (neu and str(self.profil) in BANK_POOL_PROFILE and rn <= BANK_POOL_BIS and len(bank) < BANK_POOL_MAX
                            and nm and nm != "Boss" and eig != "boss" and nm not in BOSSE and kk <= 3 and elix - kk >= 2
                            and nm not in {u.name for u in feld + bank if u.name}):
                        self.wissen[self._schluessel(neu[0])] = dict(info)  # keep as a pair candidate
                        self.log(f"BANK-POOL (ki152) R{rn}: {nm} ({kk}) behalten, Bank {len(bank) + 1}, elixier={elix - kk}")
                        self._runde_akt.append(("bank_pool", nm, kk))
                    elif neu and str(self.profil) in BEHALTEN_PROFILE and len(bank) + 1 <= bank_keep() \
                            and not (nm and besitz_z.get(nm, 0) >= 3):
                        self.wissen[self._schluessel(neu[0])] = dict(info)  # keep (match chance)
                        self.log(f"ZYKLUS-BEHALTEN (ki157) R{rn}: {nm} bleibt auf der Bank ({len(bank) + 1}), elixier={elix - kk}")
                        self._runde_akt.append(("behalten", nm, kk))
                    elif neu:
                        ok2 = self.verkaufen(neu[0])
                        deckel += kk - 1 if ok2 else 0
                        self.log(f"ZYKLUS: {nm} wieder verkauft: {'OK' if ok2 else 'Knopf fehlt'}")
                elif neu and grund not in ("pfeil", "drei"):
                    self.wissen[self._schluessel(neu[0])] = dict(info)
                elif neu_f and grund not in ("pfeil", "drei"):
                    self.wissen[self._schluessel(neu_f[0])] = dict(info)
                    team_bek = (team[0] + 1, team[1])
                elif grund not in ("pfeil", "drei"):
                    # bar not visible yet (buy animation) -> info moves to the next new unit
                    self.erwarte(BANK[min(len(bank), 4)][0], 760, True, info)
                self._vorbild_merken(nach, t_nach, neu, gratis, grund, elix, kk, neu_f, team)
                if grund == "lernen":
                    self._lern_n = getattr(self, "_lern_n", 0) + 1
                    z["lern"] = 1
                    self.speichern(bild, "lern_laden")
                    gelesen = self.info_lesen(neu[0]) if neu else False
                    self.log(f"LERNKAUF {self._lern_n}/{LERN_MAX} R{rn}: unbekannte 5er-Einheit gekauft, "
                             f"Info {'gelesen' if gelesen else 'nicht gelesen (keine neue Bank-Einheit erkannt)'}")
                continue

            # --- 2) equipment on the strongest board unit (melee preferred)
            items = self.gegenstaende(bild)
            # open target buy (after VERKAUF FUER) goes first; item first meant a fight with 4/5
            if items and z.get("ziel") and time.time() - z["ziel"][2] < 12:
                items = []
            # Every pending swap before the item. Three UNSICHER swaps, two right after an item (info window + drop ~6 s); two freshly
            # bought bosses on the bench, the second never reached the board. The item also landed on a unit that might go to the
            # bench afterwards.
            if items and feld and z["items"] < 6 and self._item_fehl < 3 and not sz \
                    and not self._tausch_offen(z, frei, bank, feld):
                for u in feld:
                    if u.name is None and z["infos"] < 12:
                        z["infos"] += 1
                        self.info_lesen(u)
                typ, text = None, ""
                if self._item_fehl == 0:
                    # Tap the item -> read the window above the slot (y ~590-770) -> type
                    try:
                        self.g.tippe(items[0], self.ITEM_Y)
                        time.sleep(0.6)
                        ib = self.g.foto()
                        sx = items[0]
                        c = cv2.resize(ib[480:785, max(0, sx - 60):min(540, sx + 260)], None, fx=1.5, fy=1.5,
                                       interpolation=cv2.INTER_CUBIC)
                        text = " | ".join(self.ocr().readtext(c, detail=0))
                        typ = item_typ(text)
                        if typ is None and z["items"] == 0:
                            self.speichern(ib, "item_info")
                        self.g.tippe(*INFO_ZU); time.sleep(0.35)
                    except Exception as ex:
                        self.log(f"ITEM-INFO fehlgeschlagen ({ex})")
                if self._item_fehl == 0:
                    self._item_typ = typ
                else:
                    typ = getattr(self, "_item_typ", None)   # Typ vom ersten Versuch behalten
                # A unit carries only ONE item (super P.E.K.K.A 2x 'without effect')
                # -> remember units with an item / rejection and skip them
                voll = getattr(self, "_item_voll", set())
                ziele = self.item_ziele(typ, feld)
                frei_z = [u for u in ziele if (u.name or self._schluessel(u)) not in voll]
                ziel = (frei_z or ziele)[0 if frei_z else min(self._item_fehl, len(ziele) - 1)]
                self.log(f"ITEM-INFO slot_x={items[0]} typ={typ}: '{text[:90]}'")
                z["items"] += 1
                zx, zy = ablage(ziel)
                self.g.ziehe(items[0], self.ITEM_Y, zx, zy, 800)
                time.sleep(0.45)
                nach = self.g.foto()
                ok = len(self.gegenstaende(nach)) < len(items)
                voll.add(ziel.name or self._schluessel(ziel))
                self._item_voll = voll
                if not ok:
                    self._item_fehl += 1
                    self.info_schliessen(nach)
                self.log(f"AUSRUESTUNG slot_x={items[0]} wabe=({zx},{zy}) -> {ziel}: {'OK' if ok else 'ohne Wirkung'}")
                self._runde_akt.append(("item", ziel.name, ok))
                continue

            # --- 3) swap: team full, stronger bench unit for the weakest board unit
            if frei <= 0 and bank and feld and z["tausch"] < 4:
                # Shortly before the drag lock no more info windows (checked again before each window, one takes 2-4 s), otherwise the
                # swap comes too late
                def knapp():
                    rest = self._sperre_rest(start, rn)
                    if str(self.profil) not in TAUSCH_ZEIT_PROFILE or rest >= TAUSCH_KNAPP_SEK:
                        return False
                    if not z.get("knapp_log"):
                        z["knapp_log"] = 1
                        self.log(f"TAUSCH-ZEIT R{rn}: noch ~{rest:.1f} s bis zur Zieh-Sperre -> kein Infofenster mehr")
                    return True
                feldn = {v.name for v in feld if v.name}
                gelesen = z.setdefault("tausch_gelesen", set())
                for u in bank + feld:
                    if u.name is None and z["infos"] < 14:
                        if knapp():
                            break
                        z["infos"] += 1
                        self.info_lesen(u)
                    elif u.bank and u.name in feldn and (u.x // 20, u.y // 20) not in gelesen and z["infos"] < 18:
                        if knapp():
                            break
                        # check a supposed copy on the bench before the same-troop lock blocks it
                        gelesen.add((u.x // 20, u.y // 20))
                        z["infos"] += 1
                        alt_name = u.name
                        if self.info_lesen(u) and u.name != alt_name:
                            self.log(f"TAUSCH-PRUEFUNG: Bank {alt_name} ist {u}")
                b, f, stern_mehr, eb = self.tausch_wahl(bank, feld)
                if f is not None and f.name is None and knapp():
                    f = None  # never displace an unknown board unit without an info window
                if f is not None and (stern_mehr or self.staerke(b) + eb > self.staerke(f) + 0.75) \
                        and not self._tausch_gesperrt(z, b, f):
                    # Knowledge after swap/merge can be wrong (a 2-star super monk counted as a 1-star barbarian)
                    # -> read the board unit fresh once before the swap and decide again if the name differs
                    gelesen = z.setdefault("tausch_gelesen", set())
                    # Also read the copies the duplicate rule relies on (a "super P.E.K.K.A" was a magic archer -> the real P.E.K.K.A was
                    # swapped for the mega knight as a "duplicate")
                    pruef = [f] + [v for v in feld if v is not f and v.name and v.name in (f.name, b.name)]
                    falsch = None
                    for v in pruef:
                        if (v.x // 20, v.y // 20) in gelesen or z["infos"] >= 18 or knapp():
                            continue
                        gelesen.add((v.x // 20, v.y // 20))
                        alt_name = v.name
                        z["infos"] += 1
                        if self.info_lesen(v) and v.name != alt_name:
                            falsch = (alt_name, v)
                            break
                    if falsch:
                        self.log(f"TAUSCH-PRUEFUNG: Feld {falsch[0]} ist {falsch[1]} -> neu entscheiden")
                        continue
                    z["tausch"] += 1
                    bp = b.punkt()
                    # Forget knowledge BEFORE the capture; einheiten() used to read the old name right after the drag (the mini P.E.K.K.A kept
                    # the name of the swapped unit and was swapped out again at once, 3x in a row)
                    w_vor, ew_vor = dict(self.wissen), list(self.erwartet)
                    self.vergiss(b.x, b.y, True)
                    self.vergiss(f.x, f.y, False)
                    self.erwarte(f.x, f.y, False, {"name": b.name, "kosten": b.kosten, "eig": b.eig, "sterne": b.sterne})
                    self.erwarte(b.x, b.y, True, {"name": f.name, "kosten": f.kosten, "eig": f.eig, "sterne": f.sterne})
                    # Target = hex centre below the board unit (like the item drop point)
                    zx, zy = ablage(f) if str(self.profil) in TAUSCH_WABE_PROFILE else (f.x, f.y + 12)
                    self._zug(bp[0], b.y + 12, zx, zy, 600)
                    time.sleep(0.5)
                    nach = self.g.foto()
                    t_ok = self._tausch_pruefen(bild, nach, b, f, w_vor, ew_vor, z)
                    nb = self.einheiten(nach)
                    self.log(f"TAUSCH Bank {b} ({self.staerke(b):.1f}) <-> Feld {f} ({self.staerke(f):.1f})"
                             + (f" Eigenschaften {eb:+.1f}" if eb else "")
                             + f" (Zug {self._zug_t:.1f}s, Wabe {zx},{zy}, Rest {self._sperre_rest(start, rn):.0f}s)"
                             + f" gleich={self._tausch_gleich[0]:.2f}/{self._tausch_gleich[1]:.2f}"
                             + ("" if t_ok else " UNSICHER (Kampfbeginn) -> Wissen zurueck"
                                if self._tausch_unsicher else " OHNE WIRKUNG -> Wissen zurueck"))
                    self._runde_akt.append(("tausch", b.name, f.name) if t_ok else ("tausch_fehl", b.name, f.name))
                    if not t_ok:
                        if z.get("tausch_fehl", 0) >= 2:
                            z["tausch"] = 4  # no more swaps this round
                        continue
                    sperre = z.setdefault("tausch_sperre", {})  # name -> buy counter on swap
                    for u in (b, f):
                        if u.name:
                            sperre[u.name] = z["kaeufe"]
                    continue

            # --- 5) Engine: elixir gone or bench full -> sell one bench unit and keep buying
            if _V186["neu"] and not _V194["planer"] and rn >= MOTOR_AB and frei <= 0 and bank and z.get("motor", 0) < MOTOR_MAX \
                    and self._sperre_rest(start, rn) > MOTOR_REST_SEK:
                unbek_m = [u for u in bank if u.name is None]
                if unbek_m and z.get("motor_info", 0) < 3 and z["infos"] < 14:
                    z["motor_info"] = z.get("motor_info", 0) + 1
                    z["infos"] += 1
                    self.info_lesen(unbek_m[0])
                    continue
                drei = {v.name for v in feld + bank if v.name and v.sterne >= 3}
                namen_l = [karte_name(bild, i) if k else None for i, k in enumerate(kosten)]
                kaufbar = [k if n and (n == "Boss" or n not in drei) else None for n, k in zip(namen_l, kosten)]
                u = self._motor_wahl(feld, bank, elix, kaufbar)
                if u is not None:
                    z["motor"] = z.get("motor", 0) + 1
                    ok = self.verkaufen(u)
                    if ok:
                        deckel = elix + motor_erloes(u)
                    else:
                        z["motor"] += 3
                    self.log(f"MOTOR R{rn}: {u} verkauft (+{motor_erloes(u)}), Bank {len(bank)}, elixier={elix}: "
                             f"{'OK' if ok else 'Knopf fehlt'}")
                    self._runde_akt.append(("motor", u.name, u.sterne, ok))
                    continue
            # --- 5a) Bench air: sell useless bench units (full bench = no buy, no new shop)
            if str(self.profil) in BANK_LUFT_PROFILE and not _V194["planer"] and bank and z.get("luft", 0) < BANK_LUFT_MAX:
                unbek_b = [u for u in bank if u.name is None]
                if unbek_b and len(bank) >= BANK_LUFT_AB and z.get("luft_info", 0) < 2 and z["infos"] < 14:
                    z["luft_info"] = z.get("luft_info", 0) + 1
                    z["infos"] += 1
                    self.info_lesen(unbek_b[0])
                    continue
                w = self._bank_luft_wahl(feld, bank, rn, frei, elix)
                if w:
                    u, warum = w
                    z["luft"] = z.get("luft", 0) + 1
                    ok = self.verkaufen(u)
                    self.log(f"BANK-LUFT R{rn}: {u} verkauft ({warum}), Bank {len(bank)}, elixier={elix}: "
                             f"{'OK' if ok else 'Knopf fehlt'}")
                    self._runde_akt.append(("bank_luft", u.name, warum, ok))
                    continue
            # --- 5) bench full -> sell the weakest bench unit (room for copies/bosses)
            voll = len(bank) >= 5 or z.get("kauf_leer", 0) >= 2  # 2 bench buys without effect = bench full, unit not recognised
            if voll and not _V194["planer"] and z["verkauf"] < 3 and not (_V186["neu"] and (elix or 0) < 2):
                for u in bank:
                    if u.name is None and z["infos"] < 14:
                        z["infos"] += 1
                        self.info_lesen(u)
                feldnamen = {u.name for u in feld}
                kand = [u for u in bank if u.sterne == 1 and u.name not in feldnamen]
                if not kand and rn >= UMWAELZEN_AB and elix and elix >= UMWAELZEN_REST + 2:
                    kand = [u for u in bank if u.sterne == 1]  # only copies, but elixir for new shops is left: give up the weakest
                if _V192["drei"]:
                    kand = [u for u in kand if not kopie_von_2(u, feld + bank)] or kand
                if kand:
                    u = min(kand, key=lambda u: self.staerke(u))
                    z["verkauf"] += 1
                    z["kauf_leer"] = 0
                    ok = self.verkaufen(u)
                    self.log(f"AUFRAEUMEN Bank voll: {u} verkauft: {'OK' if ok else 'Knopf fehlt'}")
                    continue
            # --- 6) Arrange (buy/swap puts units in the front row -> the magic archer stood in front and fell first).
            #        Guide: melee/tanks in front, ranged at the back.
            if z.get("ordnen", 0) < 5:
                zug = self.aufstellung_zug(bild, feld)
                if zug and (zug[0].name, zug[1]) in self._ordnen_fehl:
                    # Four times super mini P.E.K.K.A -> (382, 600) without effect, ~3 s of shop time each
                    z["ordnen"] = 5
                    zug = None
                if zug:
                    z["ordnen"] = z.get("ordnen", 0) + 1
                    u, ziel = zug
                    px, py = u.punkt()
                    self._zug(px, py, ziel[0], ziel[1], 450)
                    time.sleep(0.5)
                    nach = [v for v in self.einheiten(self.g.foto()) if not v.bank]
                    ok = not any(abs(v.x - u.x) < 12 and abs(v.y - u.y) < 12 for v in nach)
                    if ok:
                        info = self.wissen.pop(self._schluessel(u), None)
                        if info:
                            self.erwarte(ziel[0], ziel[1] - 40, False, info)
                    else:
                        self._feld_fehl.add(ziel)
                        self._ordnen_fehl.add((u.name, ziel))
                    self.log(f"ORDNEN {u} ({'fern' if u.name in FERN else 'nah'}) -> {ziel}: {'OK' if ok else 'ohne Wirkung'}"
                             f" (Zug {self._zug_t:.1f}s)")
                    self._runde_akt.append(("ordnen", u.name, ok))
                    continue
            # nothing else to do but elixir left -> spend it (merge, boss, bench unit; the shop changes)
            besitz = {}
            for u in feld + bank:
                if u.name:
                    besitz[u.name] = max(besitz.get(u.name, 0), u.sterne)
            n_bosse = len({u.name for u in feld + bank if u.eig == "boss" or u.name in BOSSE})
            aufstieg_r3 = rn == 3 and "Aufstieg" in getattr(self, "_modi", [])  # right bench slot stays free
            self._kampf_stand = (5 if aufstieg_r3 else len(bank), besitz, n_bosse)
            _eg = {}
            for _n, _e in {(u.name, u.eig) for u in feld if u.name and u.eig and u.eig != "boss"}:
                _eg[_e] = _eg.get(_e, 0) + 1
            self._kampf_eig = _eg
            if (str(self.profil) in AUSGEBEN_PROFILE and not _V194["planer"] and elix and elix >= 2 and z.get("ausgeben", 0) < 10 and fehlkauf < 4
                    and not aufstieg_r3):
                n_b = 5 if z.get("kauf_leer", 0) >= 2 else len(bank)  # then only merges
                wahl = (self.ausgeben_wahl(bild, elix, list(kosten), n_b, besitz, n_bosse)
                        or self.umwaelzen_wahl(bild, rn, elix, kosten, n_b, frei, self._sperre_rest(start, rn)))
                if wahl:
                    i, grund, nm, eig, kk = wahl
                    z["ausgeben"] = z.get("ausgeben", 0) + 1
                    ok, nach = self.kaufen(bild, i)
                    self.log(f"AUSGEBEN slot={i} {nm or '?'} ({eig}, {kk}) grund={grund} elixier={elix} team={team} "
                             f"bank={len(bank)}: {'OK' if ok else 'ohne Wirkung'}")
                    self._runde_akt.append(("kauf", nm, grund, kk, ok))
                    if not ok:
                        fehlkauf += 1
                        if grund in ("bank", "boss", "umwaelzen") and len(bank) >= 4:
                            z["kauf_leer"] = z.get("kauf_leer", 0) + 1
                        deckel = min(deckel, kk - 1)
                        self.info_schliessen(nach)
                        continue
                    z["kaeufe"] += 1
                    deckel = max(0, elix - kk + (1 if grund in ("pfeil", "drei") else 0))
                    if grund not in ("pfeil", "drei"):
                        info = {"name": nm, "kosten": kk, "eig": eig, "sterne": 1, "t": time.time()}
                        neu = [u for u in self.einheiten(nach) if u.bank and all(abs(u.x - v.x) > 25 for v in bank)]
                        # Useless bench buys lay around and tied up elixir (6 elixir for three unneeded units in R3 -> only 5 in R4, place 4).
                        # Buy AND sell. Keep only a boss, a copy of an own troop or something stronger than the weakest board unit
                        behalten = grund == "boss" or (nm and nm in besitz) or (bool(feld) and self.karten_staerke(
                            nm, kk, eig, feld) > min(self.staerke(u) for u in feld) + 0.75)
                        if str(self.profil) in BANK_LUFT_PROFILE and nm and besitz.get(nm, 0) >= 3:
                            behalten = False  # copy of a 3-star unit only as cycle
                        if grund == "umwaelzen":
                            behalten = False
                        if behalten and grund == "bank" and not (nm and nm in besitz) and \
                                self._verein_reserve(z, rn, nm, kk, elix, "bank"):
                            behalten = False  # sell again in R2/R3 (shop changes) instead of tying up elixir
                        if not behalten and grund != "umwaelzen" and str(self.profil) in BEHALTEN_PROFILE \
                                and len(bank) + 1 <= bank_keep() \
                                and not (nm and besitz.get(nm, 0) >= 3):
                            behalten = True  # do not sell at once
                            self.log(f"AUSGEBEN-BEHALTEN (ki157) R{rn}: {nm or '?'} bleibt auf der Bank ({len(bank) + 1})")
                        if not behalten and z.get("az", 0) < 8:
                            if not neu:
                                time.sleep(0.5)
                                neu = [u for u in self.einheiten(self.g.foto()) if u.bank and all(abs(u.x - v.x) > 25 for v in bank)]
                            if neu:
                                z["az"] = z.get("az", 0) + 1
                                ok2 = self.verkaufen(neu[0])
                                z["zyklen"] += 1
                                deckel += kk - 1 if ok2 else 0
                                self.log(f"AUSGEBEN-ZYKLUS: {nm or '?'} wieder verkauft: {'OK' if ok2 else 'Knopf fehlt'}")
                                continue
                        if neu:
                            self.wissen[self._schluessel(neu[0])] = dict(info)
                        else:
                            self.vergiss(BANK[min(len(bank), 4)][0], 740, True)
                            self.erwarte(BANK[min(len(bank), 4)][0], 760, True, info)
                    continue
            # --- Clear mind mode -> empty the bench at round end (only units without a partner)
            if (str(self.profil) in KLAR_GEIST_PROFILE and bank and "Klarer Geist" in getattr(self, "_modi", [])
                    and z.get("klar", 0) < 6):
                unbek_k = [u for u in bank if u.name is None]
                if unbek_k and z.get("klar_info", 0) < 3 and z["infos"] < 14:
                    z["klar_info"] = z.get("klar_info", 0) + 1
                    z["infos"] += 1
                    self.info_lesen(unbek_k[0])
                    continue
                alle_k = feld + bank
                ohne_p = [u for u in bank if u.name and u.sterne == 1 and u.name != "Attrappe"
                          and not any(v is not u and v.name == u.name for v in alle_k)]
                if len(ohne_p) == len(bank):
                    u = min(ohne_p, key=lambda v: self.staerke(v))
                    z["klar"] = z.get("klar", 0) + 1
                    ok = self.verkaufen(u)
                    self.log(f"KLARER-GEIST R{rn}: {u} verkauft (ohne Partner, Bank leeren -> +2 Elixier naechste Runde), "
                             f"Bank {len(bank)}, elixier={elix}: {'OK' if ok else 'Knopf fehlt'}")
                    self._runde_akt.append(("klar", u.name, ok))
                    continue
                if not z.get("klar_log"):
                    z["klar_log"] = 1
                    self.log(f"KLARER-GEIST R{rn}: Bank bleibt {[str(u) for u in bank if u not in ohne_p]} "
                             f"(Kopie/2*/unbekannt) - kein Bonus")
            if _V186["neu"] and not any(kosten) and elix >= 2 and z.get("laden_flug", 0) < 25 \
                    and self._sperre_rest(start, rn) > 1.5:
                z["laden_flug"] = z.get("laden_flug", 0) + 1
                time.sleep(0.12)
                continue
            # nothing to do: keep looking briefly (orbs, shop), then back to lauf() (re-entry after 2 s)
            if idle == 0 and not z.get("ruhe_bild"):
                z["ruhe_bild"] = 1
                self.speichern(bild, f"ruhe_r{rn}")  # check leftover question marks
            if idle == 0:
                self.log(f"RUHE runde={rn} team={team} elixier={elix} laden={[(karte_name(bild, i), kosten[i], eigs[i]) for i in range(3)]} "
                         f"feld={feld} bank={bank}")
            idle += 1
            if idle >= 3:
                break
            time.sleep(0.8)
        if rn == 1 and self._abbruch and z["kaeufe"] == 0 and not z.get("r1_log"):
            z["r1_log"] = 1  # diagnosis: where did the R1 time go?
            self.log(f"R1-OHNE-KAUF nach {time.time() - start:.0f} s: still={still} infos={z['infos']} "
                     f"start_info={z.get('start_info', 0)} warte={z.get('unlesbar_warte', 0)}")
        self._team_bek = team_bek
        self._rest_elix = 99  # lauf(): re-entry after 2 s instead of a 15 s lock
        # round image for learning/analysis
        try:
            eintrag = {"runde": rn, "leben": getattr(self, "_leben", None),
                       "team": list(team_bek) if team_bek else None,
                       "akt": self._runde_akt[-30:],
                       "feld": [repr(u) for u in self.einheiten(self.g.foto())]}
            # Only the last state per round; runde() runs 3-5x per round and only the last 12 entries were stored -> early rounds
            # were missing in long games (skewed early-merge analysis)
            if self.runden_log and self.runden_log[-1].get("runde") == rn:
                self.runden_log[-1] = eintrag
            else:
                self.runden_log.append(eintrag)
        except Exception:
            pass
        return True

    def _motor_pool(self, feld, bank) -> list:
        """Bench units that may be turned into elixir, least useful first (never 3 stars, buildings, pending swaps, a tank that
        is still missing on the board)."""
        b, f, mehr, eb = self.tausch_wahl(bank, feld)
        tausch = b if f is not None and (mehr or self.staerke(b) + eb > self.staerke(f) + 0.75) else None
        fn = {u.name for u in feld}
        alle = feld + bank
        kand = [u for u in bank if u.name and u.name != "Attrappe" and not gebaeude(u) and u is not tausch and u.sterne <= 2
                and not (_V178["neu"] and u.name in TANK_KERN and u.name not in fn)]
        if _V192["drei"] and len(bank) < 5:
            kand = [u for u in kand if not kopie_von_2(u, alle)]
        return sorted(kand, key=lambda u: motor_wert(u, alle))

    def _motor_wahl(self, feld, bank, elix, kosten):
        """Bench unit to sell now, or None if the bench rest is reached or a sale would not pay for the next card."""
        zwei = [u for u in pool_alle if u.sterne == 2 and motor_wert(u, feld + bank)[0] == 0] \
            if (pool_alle := self._motor_pool(feld, bank)) else []
        if len(zwei) > BANK_ZWEI:
            return min(zwei, key=lambda u: self.staerke(u))
        halten = 3 if VEREIN_ELIX.get(str(self.profil), 1) > 1 else 2
        preise = [k for k in kosten if k]
        pool = pool_alle
        if len(bank) <= halten or not preise or not pool:
            return None
        if len(bank) < 5 and (elix or 0) >= min(preise):
            return None  # a card is affordable and fits: the buying rules decide
        u = pool[0]
        return u if (elix or 0) + motor_erloes(u) >= min(preise) else None

    def _bank_luft_wahl(self, feld, bank, rn, frei, elix=None):
        """Useless bench unit -> (unit, reason) or None. First copies of a troop that already has 3 stars, then with a full bench
        the weakest 1-star unit, otherwise units without a partner that are not stronger than the weakest board unit (from
        BANK_LUFT_AB bench units or from round 5; until round 4 the strongest stays as a replacement for the next team
        slot). Swap candidates (like step 3) and buildings stay.
        """
        alle = feld + bank
        b, f, mehr, eb = self.tausch_wahl(bank, feld)
        tausch = b if f is not None and (mehr or self.staerke(b) + eb > self.staerke(f) + 0.75) else None
        kand = [u for u in bank if u.name and u.name != "Attrappe" and not gebaeude(u) and u is not tausch]
        if _V178["neu"]:  # a tank that is not on the board yet is never "useless"
            fn = {u.name for u in feld}
            kand = [u for u in kand if u.name not in TANK_KERN or u.name in fn]
        partner = lambda u: [v for v in alle if v is not u and v.name == u.name]
        k3 = [u for u in kand if u.sterne < 3 and any(v.sterne >= 3 for v in partner(u))]
        if k3:
            return min(k3, key=lambda u: (u.sterne, self.staerke(u))), "Truppe hat schon 3*"
        schwach = min((self.staerke(u) for u in feld), default=0.0)
        if str(self.profil) in TAUSCH_KONSEQUENT_PROFILE:
            # "useless" = the swap would not let it onto the board (1 star only for 1 star, no building, no copy)
            ohne = [u for u in kand if not partner(u) and not self._tausch_gewinn(u, feld)[1]] if frei <= 0 else []
        else:
            ohne = [u for u in kand if not partner(u) and self.staerke(u) <= schwach + 0.75] if frei <= 0 else []
        if _V186["neu"] and len(bank) >= 5 and (elix or 0) < 2:
            return None
        if len(bank) >= 5:
            pool = ohne or [u for u in kand if u.sterne == 1]
            if _V192["drei"]:
                pool = [u for u in pool if not kopie_von_2(u, alle)] or pool
            if pool:
                return min(pool, key=lambda u: self.staerke(u)), "Bank voll"
        # Bench 3 + lots of elixir = space is needed (8/12 elixir unused in R4/R5 because the keep-bench rule blocks cycling with a
        # full bench). Then sell the weakest OLD unit without a partner (not the one just bought) and keep buying.
        platz_noetig = len(bank) >= bank_keep() and (elix or 0) >= BEHALTEN_ELIX_PLATZ
        if str(self.profil) in BEHALTEN_PROFILE and len(bank) < bank_voll() and not platz_noetig:
            return None  # sell only when space is needed
        if not ohne or (len(bank) < BANK_LUFT_AB and rn < 5):
            return None
        if str(self.profil) in BANK_POOL_PROFILE and rn <= BANK_POOL_BIS and len(bank) <= BANK_POOL_MAX:
            return None  # pair candidates stay until round 4
        if rn <= 4:
            ohne = sorted(ohne, key=lambda u: self.staerke(u))[:-1]  # the strongest stays as reserve (team grows)
        return (min(ohne, key=lambda u: self.staerke(u)), "ohne Partner") if ohne else None

    def _stern_zuerst(self, z, frei, bank, feld):
        """(bench, board) if, with a full team, a bench unit with more stars should displace a board unit. The swap then comes
        before buys without merge and before items. At most 6 passes per round.
        """
        if (str(self.profil) not in STERN_ZUERST_PROFILE or frei > 0 or not bank or not feld or z.get("tausch", 0) >= 4
                or z.get("tausch_fehl", 0) >= 2 or z.get("stern_zuerst", 0) >= 6):
            return None
        b, f, mehr, eb = self.tausch_wahl(bank, feld)
        if f is None or self._tausch_gesperrt(z, b, f):
            return None
        if str(self.profil) in TAUSCH_ZUERST_PROFILE:
            # every clearly better swap (condition as in step 3) before buys without merge
            if not (mehr or self.staerke(b) + eb > self.staerke(f) + 0.75):
                return None
        elif not mehr or b.sterne <= f.sterne:
            return None
        z["stern_zuerst"] = z.get("stern_zuerst", 0) + 1
        return b, f

    def _tausch_offen(self, z, frei, bank, feld) -> bool:
        """Is a swap pending by current knowledge (condition as in step 3)? Then the item waits.
        At most 6 passes per round so an item is never left lying entirely.
        """
        if frei > 0 or not bank or not feld or z.get("tausch", 0) >= 4 or z.get("item_warte", 0) >= 6:
            return False
        b, f, mehr, eb = self.tausch_wahl(bank, feld)
        if f is None or not (mehr or self.staerke(b) + eb > self.staerke(f) + 0.75) or self._tausch_gesperrt(z, b, f):
            return False
        z["item_warte"] = z.get("item_warte", 0) + 1
        return True

    def _tausch_gesperrt(self, z, b, f) -> bool:
        """A unit already swapped this round is only swapped again after a new buy (ping-pong)."""
        sperre = z.get("tausch_sperre", {})
        k = z.get("kaeufe", 0)
        if not any(u.name and sperre.get(u.name) == k for u in (b, f)):
            return False
        if not z.get("pingpong_log"):
            z["pingpong_log"] = 1
            self.log(f"TAUSCH-SPERRE: Bank {b} <-> Feld {f} waere Hin-und-her (seit dem letzten Tausch kein Kauf)")
            self._runde_akt.append(("tausch_sperre", b.name, f.name))
        return True

    def _luecke_log(self, z, rn, nm, art, kk, elix, frei, bedarf):
        """Log once per round and card when the gap rule defers a merge."""
        gesehen = z.setdefault("luecke_log", set())
        if (nm, art) in gesehen:
            return
        gesehen.add((nm, art))
        self.log(f"LUECKE-VORRANG R{rn}: {art} {nm or '?'} ({kk}) zurueckgestellt, elixier={elix} frei={frei} bedarf={bedarf}")
        self._runde_akt.append(("luecke_vorrang", nm, art, kk))

    def _verein_reserve(self, z, rn, nm, kk, elix, art) -> bool:
        """True = in R2/R3 less than VEREIN_RESERVE elixir for a merge would remain after this buy -> do not keep a stronger 1-star
        unit. Logs once per round, card and kind.
        """
        if str(self.profil) not in VEREIN_RESERVE_PROFILE or rn not in VEREIN_RESERVE_RUNDEN or elix - kk >= VEREIN_RESERVE:
            return False
        gesehen = z.setdefault("vr_log", set())
        if (nm, art) not in gesehen:
            gesehen.add((nm, art))
            self.log(f"VEREIN-RESERVE R{rn}: {art} {nm or '?'} ({kk}) nicht behalten, elixier={elix} -> Rest {elix - kk}"
                     f" < {VEREIN_RESERVE}")
            self._runde_akt.append(("verein_reserve", nm, art, kk))
        return True

    def ace_aktiv(self) -> bool:
        """Ace rule active in this game? (A/B: (game // 2) % 2 == 0)"""
        if str(self.profil) not in ACE_PROFILE:
            return False
        return not (str(self.profil) in ACE_AB and (getattr(self, "spiele", 0) // 2) % 2 == 1)

    def _ace_zyklus(self, z, rn, feld, bank, nm, kk, elix, kosten) -> bool:
        """True = no "staerker" in R2-R3 because a 2-star 2-cost troop needs copies as ace and a cycle is affordable. Logs once per
        round and card.
        """
        if rn not in ACE_RUNDEN or not self.ace_aktiv() or elix is None:
            return False
        ace = sorted({u.name for u in feld + bank if u.name and u.sterne == 2 and (u.kosten or KOSTEN.get(u.name)) == 2})
        if not ace:
            return False
        billig = min((k for k in kosten if k), default=None)
        if billig is None or elix - billig < self.param.get("jagd_rest", 2) or len(bank) >= 5:
            return False
        gesehen = z.setdefault("ace_namen", set())
        if nm not in gesehen:
            gesehen.add(nm)
            self.log(f"ACE R{rn}: {'/'.join(ace)} 2* -> {nm or '?'} ({kk}) nicht als staerker, Zyklus fuer Kopien "
                     f"(elixier={elix})")
            self._runde_akt.append(("ace", nm, kk, ace[0]))
        return True

    def _staerker_spaet(self, z, rn, nm, kk) -> bool:
        """True = no time left for buy and swap before the drag lock -> no "staerker". Logs once per round and card."""
        if str(self.profil) not in STAERKER_ZEIT_PROFILE:
            return False
        rest = self._sperre_rest(getattr(self, "_pstart", time.time()), rn)
        if rest >= STAERKER_ZEIT_SEK:
            return False
        # own key; "sz_log" is the STERN-ZUERST flag (= 1) -> TypeError
        gesehen = z.setdefault("stz_namen", set())
        if nm not in gesehen:
            gesehen.add(nm)
            self.log(f"STAERKER-ZEIT R{rn}: {nm or '?'} ({kk}) nicht gekauft, noch ~{rest:.1f} s bis zur Zieh-Sperre")
            self._runde_akt.append(("staerker_zeit", nm, kk, round(rest, 1)))
        return True

    def _planer_wahl(self, bild, kosten, elix, team, feld, bank, rn, z):
        """Planer wahl."""
        if elix is None:
            return None
        alle = [u for u in feld + bank if not gebaeude(u) and u.name != "Attrappe"]
        ein = [(u.name if u.name in KOSTEN else None, max(1, u.sterne)) for u in alle]
        laden = []
        for i in range(3):
            if kosten[i]:
                nm = karte_name(bild, i)
                nm = boss_name(bild, i) if nm == "Boss" else nm
                if nm in KOSTEN:
                    laden.append((i, nm, kosten[i]))
                    if (nm, 1) not in ein and (None, 1) in ein and self.pfeil(bild, i):
                        ein[ein.index((None, 1))] = (nm, 1)  # the green arrow proves the unread unit is this troop
                elif team[0] + len(bank) < team[1]:
                    laden.append((i, None, kosten[i]))  # unreadable card only for an empty slot
        leben = self._leben if getattr(self, "_leben", None) is not None else getattr(self, "_leben_alt", 10)
        # board units are only sold while there is time to move a replacement; units bought this round stay (no buy and sell)
        gekauft = {a[1] for a in getattr(self, "_runde_akt", []) if a and a[0] == "kauf" and a[1] and a[-1]}
        knapp = self._sperre_rest(getattr(self, "_pstart", time.time()), rn) < 7
        fest = [k for k, u in enumerate(alle) if u.name is None or u.name in gekauft or (knapp and not u.bank)
                or (u.sterne >= 3)]
        platz = max(team[1], 1)
        bank_max = 5 if z.get("kauf_leer", 0) < 2 else max(0, len(bank) - 1)
        # first only bench sales; a board unit is sold only for a clear gain (the empty slot costs time and may stay empty)
        feld_k = [k for k, u in enumerate(alle) if not u.bank]
        a = mt_planer.beste_aktion(ein, int(elix), laden, platz, rn, leben, bank_max, sorted(set(fest) | set(feld_k)))
        a2 = None if knapp else mt_planer.beste_aktion(ein, int(elix), laden, platz, rn, leben, bank_max, fest)
        if a2 and a2[0] > (a[0] if a else 0.0) + PLANER_FELD_MIN:
            a = a2
        if not a:
            if z.get("planer_log") != z["kaeufe"]:
                z["planer_log"] = z["kaeufe"]
                self.log(f"PLANER R{rn}: kein Kauf lohnt sich, elixier={elix} leben={leben} laden={[(n, k) for _, n, k in laden]}")
            return None
        g, i, opfer, merge = a
        nm, kk = next((n, k) for s, n, k in laden if s == i)
        eig = NAME_EIG.get(nm)
        self.log(f"PLANER R{rn}: {nm} ({kk}) +{g:.1f}{' vereinigt' if merge else ''}"
                 f"{' dafuer weg: ' + ', '.join(str(alle[k]) for k in opfer) if opfer else ''} elixier={elix} leben={leben}")
        if opfer:
            return (i, "verkauf_fuer", nm, eig, kk, g, [alle[k] for k in opfer])
        if merge:
            return (i, "drei" if (nm, 2) in ein else "pfeil", nm, eig, kk, g)
        return (i, "fuellen" if team[0] < team[1] else "plan", nm, eig, kk, g)

    def _planer_tausch(self, bank, feld):
        """Planer tausch."""
        b1 = [u for u in bank if not gebaeude(u) and u.name in KOSTEN]
        f1 = [u for u in feld if not gebaeude(u) and u.name != "Attrappe"]
        if not b1 or not f1:
            return (bank[0] if bank else None), None, False, 0.0
        k = lambda u: (u.name if u.name in KOSTEN else None, max(1, u.sterne))
        jetzt = mt_planer.feld_wert([k(u) for u in f1])
        wert, ziel = mt_planer.bestes_feld(tuple(sorted((k(u) for u in f1 + b1), key=str)), len(f1))
        if wert - jetzt < 0.6:
            return b1[0], None, False, 0.0
        soll = list(ziel)
        raus = []
        for u in f1:
            if k(u) in soll:
                soll.remove(k(u))
            else:
                raus.append(u)
        rein = []
        for u in b1:
            if k(u) in soll:
                soll.remove(k(u))
                rein.append(u)
        if not rein or not raus:
            return b1[0], None, False, 0.0
        return (max(rein, key=lambda u: mt_planer.kraft(*k(u))), min(raus, key=lambda u: mt_planer.kraft(*k(u))), True, 0.0)

    def kauf_wahl(self, bild, kosten, elix, team, feld, bank, rn, z):
        """Best shop card -> (slot, reason, name, trait, cost, value) or None."""
        # free board slots not already filled from the bench (copies of a board troop fill no slot)
        feldn_kw = {u.name for u in feld if u.name}
        frei = team[1] - team[0] - len([u for u in bank if u.name not in feldn_kw])
        self._haupt = self.haupt_ki(feld + bank)  # trait focus (bandit haupt_bonus)
        schwach = min((self.staerke(u) for u in feld), default=0.0)
        namen_besitz = {}
        for u in feld + bank:
            if u.name:
                namen_besitz[u.name] = max(namen_besitz.get(u.name, 0), u.sterne)
        best = None
        bosse = {u.name for u in feld + bank if u.eig == "boss" or u.name in BOSSE}
        eins = {u.name for u in feld + bank if u.name and u.sterne == 1}  # merge partner by name
        # Boss reserve (bandit): from round 3 hold back elixir for bosses while < 4 different ones
        # (boss 4 + clan/forest 2 boards; opponents with boss 3/4 win 45-60 %)
        boss_res = self.param.get("boss_reserve", 0) if rn >= 3 and len(bosse) < 4 else 0
        sp = str(self.profil) in STERNE_PLAN_PROFILE  # stars instead of bosses
        if sp:
            boss_res = 0
        luft = str(self.profil) in BANK_LUFT_PROFILE  # no copy of a 3-star unit
        # At <= 4 lives only the next round counts -> no boss reserve (bandit leben_alles). Seen: R3 with 2 lives, 6 elixir
        # unused, golden knight in the shop
        lv = self._leben if getattr(self, "_leben", None) is not None else getattr(self, "_leben_alt", 10)
        if boss_res and self.param.get("leben_alles", 0) and lv <= 4:
            if not z.get("leben_alles_log"):
                z["leben_alles_log"] = 1
                self.log(f"LEBEN-ALLES: {lv} Leben -> Boss-Reserve {boss_res} aus")
            boss_res = 0
        # Plan "boss4" (bandit vs "frei"): boss 4 + forest/clan 2.
        # Boss levels +25/+50/+100/+300 % HP -> the 4th different boss is worth the most.
        nutzer = self.param.get("plan") == "nutzer"  # comp plan (includes boss4)
        vm = [m for m in getattr(self, "_modi", []) if m in VEREIN_MODI or (m in VEREIN_MODI_TEST and versuch(self.profil))]
        vm = vm if str(self.profil) in VEREIN_PROFILE else []
        kb = 1 if "Kombobonus" in vm else 0  # a merge brings a unit = fills a slot
        vm_boost = set()
        vvb = self.param.get("verein_vor_boss", 0) and nutzer
        if str(self.profil) in VVB_AB_PROFILE and nutzer and getattr(self, "spiele", 0) % 2 == 0:
            vvb = 1  # A/B: even games merge before a new boss
        if str(self.profil) in VVB_FEST_PROFILE and nutzer:
            vvb = 1  # fixed (A/B 2.25 vs 2.94, p 0.05)
        b4 = self.param.get("plan") in ("boss4", "nutzer") and not sp
        boss_ab = self.param.get("boss_ab", 2)
        feldnamen = {u.name for u in feld if u.name}
        gekauft = {a[1] for a in getattr(self, "_runde_akt", []) if a and a[0] == "kauf" and a[1] and a[-1]}
        opfer_pool = sorted([u for u in bank if u.sterne == 1 and u.eig != "boss" and u.name not in BOSSE],
                            key=lambda u: (u.name in feldnamen, self.staerke(u)))
        if _V178["neu"]:
            opfer_pool = [u for u in opfer_pool if u.name not in TANK_KERN or u.name in feldnamen]
        if _V186["neu"] and rn >= MOTOR_AB:
            opfer_pool = self._motor_pool(feld, bank)
        opfer_alle = opfer_pool
        if _V192["drei"]:
            opfer_pool = [u for u in opfer_pool if not kopie_von_2(u, feld + bank)]
        ziel = z.get("ziel")
        if _V194["planer"] and not (ziel and time.time() - ziel[2] < 12):
            if TURBO and z.get("turbo") and not (rn == 3 and "Aufstieg" in getattr(self, "_modi", [])):
                return None  # mt_turbo has bought what is worth buying
            return self._planer_wahl(bild, kosten, elix, team, feld, bank, rn, z)
        if ziel and time.time() - ziel[2] < 12:  # 6 -> 12 s
            i, kk, _ = ziel
            if kosten[i] == kk and kk <= elix:
                z["ziel"] = None
                pf = self.pfeil(bild, i)
                nm = karte_name(bild, i)
                nm = boss_name(bild, i) if nm == "Boss" else nm
                pf = pf or bool(nm and nm in BOSSE and nm in eins)
                return (i, "pfeil" if pf else "ziel", nm, self.laden_eig(bild, i), kk, 2000)
        for i in range(3):
            kk = kosten[i]
            if not kk:
                continue
            if kk > elix:
                # Too expensive: is selling bench units worth it (arrow = merge, or new boss)?
                if kk - elix > 4:
                    continue
                pf = self.pfeil(bild, i)
                eg = self.laden_eig(bild, i) or self.eig_grau(bild[911:925, LADEN_X[i] - 7:LADEN_X[i] + 7])
                bnm = boss_name(bild, i) if eg == "boss" else None
                bv = bool(bnm) and bnm in eins  # same 1-star boss owned -> merge
                pf = pf or bv
                neu_boss = (eg == "boss" and not pf and rn >= boss_ab and len(bosse) < 4 and not (bnm and bnm in bosse)
                            and not sp)  # sell nothing for a new 1-star boss any more
                tnm = bnm or karte_name(bild, i)
                neu_tank = _V178["neu"] and not pf and rn >= TANK_AB and tnm in TANK_KERN and tnm not in namen_besitz
                kop2 = _V192["drei"] and not (pf or neu_boss or neu_tank) and rn >= 2 and frei <= 0 \
                    and namen_besitz.get(tnm, 0) == 2
                if not (pf or neu_boss or neu_tank or kop2):
                    continue
                # on an arrow never sell the merge partner (same name)
                ziel_nm = (bnm or karte_name(bild, i)) if pf else None
                pool = [u for u in opfer_pool if u.name not in gekauft and not (ziel_nm and u.name == ziel_nm)]
                if pf and ziel_nm and str(self.profil) in TAUSCH_KONSEQUENT_PROFILE:
                    # For a merge also bench units bought today (never the partner); unknown bench units only if the 1-star partner is known by
                    # name
                    partner_da = any(v.name == ziel_nm and v.sterne == 1 for v in feld + bank)
                    pool = [u for u in opfer_pool if u.name != ziel_nm and (u.name or partner_da)] \
                        or [u for u in opfer_alle if u.name != ziel_nm and (u.name or partner_da)]
                if (neu_boss or (pf and eg == "boss")) and (self.param.get("boss_feld", 0) or (b4 and neu_boss)) \
                        and frei <= 0 and z.get("feld_opfer", 0) < (2 if nutzer and neu_boss else 1):
                    # Bandit: also sacrifice a weak 1-star board unit for a NEW boss or for a 2-star boss (arrow). Boss 4 = +300 % HP; without
                    # arrow = new boss.
                    # At most 1 board unit per round, only with a full team, never one bought this round (2x two board units + a freshly
                    # bought royal ghost were sold -> fight with 4/7, place 3)
                    pool += sorted([u for u in feld if u.sterne == 1 and u.eig != "boss" and u.name not in BOSSE
                                    and not gebaeude(u) and u.name not in gekauft],
                                   key=lambda u: self.staerke(u))[:2 if nutzer and neu_boss else 1]
                if not pool:
                    continue
                opfer, summe = [], 0
                for u in pool:
                    if elix + summe >= kk:
                        break
                    opfer.append(u)
                    summe += motor_erloes(u)
                # The board must stay full after the buy. Two board sacrifices for one new boss (princess + firecracker, forest 2 active,
                # trait gift mode) -> fight with 4/5, 10 -> 5 -> 2 lives, place 4. Board afterwards = board - sacrifices + 1 boss + bench
                # rest.
                n_feld = sum(1 for u in opfer if not u.bank)
                bank_rest = sum(1 for u in bank if u not in opfer)
                # a merge brings no new unit onto the board
                if team[0] - n_feld + (0 if pf else 1) + bank_rest < team[1]:
                    continue
                if kop2 and (len(opfer) > 2 or any(v.name == u.name for u in opfer for v in feld + bank if v is not u)):
                    continue  # do not give up a pair or more than two units for one copy
                if elix + summe >= kk and opfer:
                    sc = (900 if pf else 500) - 50 * len(opfer)
                    if kop2:
                        sc = (890 if _V193["fokus"] else 620) - 20 * len(opfer)
                        if (rn, i, tnm) not in z.setdefault("kop2_log", set()):
                            z["kop2_log"].add((rn, i, tnm))
                            self.log(f"KI192 R{rn}: Kopie {tnm} ({kk}) fuer 3 Sterne mit elixier={elix} durch {len(opfer)} Verkauf")
                    if neu_tank:
                        sc = (560 if _V193["fokus"] else 860) - 50 * len(opfer)  # before normal merges and copies, they would reshuffle the shop
                        if not z.get("ki183_log"):
                            z["ki183_log"] = 1
                            self.log(f"KI183 R{rn}: fehlender Panzer {tnm} ({kk}) mit elixier={elix} durch {len(opfer)} Verkauf")
                    if b4 and neu_boss and len(bosse) == 3:
                        sc += 300   # 4. Boss: Boss-Stufe 4 = +300 % HP
                    if nutzer and neu_boss:
                        sc = max(sc, (540 if vvb else 940) - 30 * len(opfer))  # new boss before every merge except 3 stars
                    if vm and pf:
                        sc = max(sc, 985 - 30 * len(opfer)); vm_boost.add(i)  # merge mode
                    if bv:
                        sc = max(sc, 980 - 30 * len(opfer))  # 2-star boss
                    if best is None or sc > best[5]:
                        best = (i, "verkauf_fuer", bnm or karte_name(bild, i), eg, kk, sc, opfer)
                continue
            pf = self.pfeil(bild, i)
            drei = pf and self.gold_rahmen(bild, i)
            eig = self.laden_eig(bild, i)
            nm = karte_name(bild, i)
            bv = False
            if nm == "Boss":
                # Boss by name. Owning the same 1-star boss -> merge to 2 stars, ahead of everything except 3 stars (a 2-star P.E.K.K.A in
                # the first round is very strong)
                nm = boss_name(bild, i)
                eig = eig or ("boss" if nm else None)
                bv = bool(nm) and nm in eins
                if bv and (rn, i, nm) not in z.setdefault("bp_log", set()):
                    z["bp_log"].add((rn, i, nm))
                    self.log(f"BOSS-PFEIL R{rn}: {nm} ({kk}) per Name, gruener Pfeil {'ja' if pf else 'nein'}, elixier={elix}")
                pf = pf or bv
            # "new boss" only if this boss is not there yet (otherwise it is a copy)
            neu_b = eig == "boss" and not pf and len(bosse) < 4 and not (nm and nm in bosse) and not sp
            if eig is None and not pf:
                # (measurement): affordable but unreadable card; log once per round and shop slot, first 12 with a capture
                if kk <= elix and i not in z.setdefault("unlesbar_log", set()):
                    z["unlesbar_log"].add(i)
                    dt = time.time() - getattr(self, "_pstart", time.time())
                    self.log(f"UNLESBAR R{rn} slot={i} {nm or karte_name(bild, i) or '?'} ({kk}) elixier={elix} t={dt:.1f}s")
                    self._runde_akt.append(("unlesbar", nm or karte_name(bild, i), kk, round(dt, 1)))
                    if getattr(self, "_unlesbar_fotos", 0) < 12:
                        self._unlesbar_fotos = getattr(self, "_unlesbar_fotos", 0) + 1
                        self.speichern(bild, f"unlesbar_s{i}")
                if (str(self.profil) in LERN_PROFILE and kk == 5 and nm is None and rn >= LERN_AB and kk <= elix
                        and frei <= 0 and len(bank) < bank_voll() and getattr(self, "_lern_n", 0) < LERN_MAX and not z.get("lern")
                        and (best is None or best[5] < 100)):
                    best = (i, "lernen", None, None, kk, 100)  # learn an unknown 5-cost unit
                continue  # grey/unreadable card
            tank_neu = _V178["neu"] and not pf and nm in TANK_KERN and nm not in namen_besitz
            if eig == "boss" and not pf and rn < boss_ab and \
                    any(kosten[j] and kosten[j] <= elix and karte_name(bild, j) != "Boss" for j in range(3) if j != i):
                # The "other affordable card" must not be a boss: shop with 3x boss (5), 9 elixir, team 2/4; each boss counted as the
                # other's alternative -> nothing bought, 10 -> 6 -> ?
                continue  # too early for a 1-star boss (5 elixir) while something else is affordable
            ks = self.karten_staerke(nm, kk, eig, feld)
            if b4 and neu_b:
                ks += {0: 2.0, 1: 3.0, 2: 4.0, 3: 8.0}[len(bosse)]  # new, different boss (no arrow)
            res_ok = eig == "boss" or elix - kk >= boss_res
            # With zyklus_reserve=1 a stronger card may also go below the boss reserve. The musketeer (best unit value) was bought as
            # CYCLE and sold again at once because "staerker" failed the reserve but the cycle did not (weakest board unit: witch)
            res_st = res_ok or (self.param.get("zyklus_reserve", 0) and elix - kk >= self.param.get("jagd_rest", 2))
            # "staerker"/sale-for-buy by the swap rule: gain against the board unit tausch_wahl would displace
            if str(self.profil) in TAUSCH_KONSEQUENT_PROFILE:
                st_gew = self._karte_tausch_gewinn(nm, kk, eig, feld) if frei <= 0 and not pf else None
                st_gew = -99.0 if st_gew is None else st_gew
            else:
                st_gew = ks - schwach
            # Same card 2x in the shop and both affordable -> 2 stars at once + 1 elixir back (opponents already had two 2-star units
            # in round 1; good AI games = many early merges)
            paar = (nm is not None and eig != "boss" and 2 * kk <= elix
                    and sum(1 for j in range(3) if j != i and kosten[j] == kk and karte_name(bild, j) == nm) >= 1)
            # Empty team slots cost: round 1-2 full -> place 2.50 (n=24), with a gap -> 3.09 (n=11). A merge (arrow/pair) fills no
            # slot -> only before filling if 2 elixir per free slot remain afterwards (a merge returns +1)
            andere = [kosten[j] for j in range(3) if j != i and kosten[j]]
            # Need: cheapest other shop card for the first slot, 2 for each further one (a princess pair instead of princess +
            # musketeer left 2 elixir but only 3-cost cards in the shop, the slot stayed empty)
            bedarf = (min(andere) if andere else 2) + 2 * (frei - 1) if frei > 0 else 0
            ve = VEREIN_ELIX.get(str(self.profil), 1)
            if ve > 1 and sum(1 for a in getattr(self, "_runde_akt", []) if a[0] == "kauf" and a[4]
                              and a[2] in ("pfeil", "drei", "paar")) >= EMPRESS_MAX:
                ve = 1  # season 12: empress bonus capped at 5 merges per round
            luecke = frei > 0 and elix - kk + ve < bedarf
            if kb and frei > 0:
                luecke = frei > 1 and elix - kk + ve < (min(andere) if andere else 2) + 2 * (frei - 2)
            if drei:
                sc, gr = 1000 + kk, "drei"
            elif pf:
                sc, gr = 600 + 10 * kk + 10 * ks, "pfeil"
                if bv:
                    sc = max(sc, 995)  # 2-star boss (only 3 stars go first)
                elif luecke and str(self.profil) not in LUECKE_PFEIL_PROFILE:
                    if not z.get("pvl_log"):
                        z["pvl_log"] = 1
                        self.log(f"PFEIL-VOR-LUECKE R{rn}: {nm or '?'} ({kk}) nicht zurueckgestellt, elixier={elix} frei={frei} bedarf={bedarf}")
                        self._runde_akt.append(("pfeil_vor_luecke", nm, kk))
                elif luecke:
                    sc = 250 + 5 * ks
                    self._luecke_log(z, rn, nm, "pfeil", kk, elix, frei, bedarf)
            elif tank_neu and frei <= 0 and rn >= 2 and (len(bank) < bank_voll() or opfer_pool):
                sc = 585 if rn < TANK_AB or _V193["fokus"] else 970
                if len(bank) >= bank_voll():
                    opfer = [u for u in opfer_pool if u.name not in gekauft][:1]
                    if opfer and z.get("verkauf", 0) < 4 and (best is None or sc > best[5]):
                        best = (i, "verkauf_fuer", nm, eig, kk, sc, opfer)
                    continue
                gr = "ziel"
            elif paar and (frei > 0 or len(bank) < bank_voll()):
                sc, gr = 580 + 10 * ks, "paar"
                if _V193["fokus"] and namen_besitz.get(nm, 0) == 2:
                    sc = 960  # both copies = third star at once
                if frei > 1 + kb and elix - 2 * kk + ve < 2 * (frei - 1 - kb):
                    sc = 250 + 5 * ks
                    self._luecke_log(z, rn, nm, "paar", kk, elix, frei, 2 * (frei - 1 - kb))
            elif frei > 0:
                sc, gr = 300 + 10 * ks, "fuellen"
                if tank_neu and rn >= 2:
                    sc += 150 + (250 if rn >= TANK_AB else 0)
                # Ruler with +1 elixir per merge: R1 has only 2 slots; buying boss bandit (4) / golden knight (4) as fillers meant no merge
                # until R3, 10 -> 7 -> 2 lives. Cheap fillers leave elixir for arrow/pair (+2 per merge with this ruler)
                if (self.param.get("fuell_billig", 0) or str(self.profil) in VEREIN_ELIX) and rn <= 3:
                    # (bandit, experimental): cheap filler, elixir stays for refilled pairs
                    sc -= 15 * max(0, kk - 2)
                if _V186["neu"] and rn <= 4 and not ("Erste Wahl" in getattr(self, "_modi", []) and z["kaeufe"] == 0):
                    sc -= 30 * max(0, kk - 2)
                if rn == 1 and str(self.profil) in R1_WAHL_PROFILE and nm in R1_GUT + R1_SCHLECHT:
                    sc += 35 if nm in R1_GUT else -45
                    if (i, nm) not in z.setdefault("r1_wahl_log", set()):
                        z["r1_wahl_log"].add((i, nm))
                        self.log(f"R1-WAHL (ki150): {nm} ({kk}) {'+35' if nm in R1_GUT else '-45'}")
                if nm and nm in feldnamen:
                    # The same troop twice on the board is quite bad: a 1-star valkyrie was filled next to a 2-star valkyrie (no trait level
                    # gained). Another filler card goes first
                    sc -= 120
                # elixir must cover the remaining free slots (2 each)
                if frei >= 2 and elix - kk < 2 * (frei - 1):
                    sc -= 150
                elif frei >= 2 and elix - kk < 3 * (frei - 1) and str(self.profil) in REST3_PROFILE:
                    # new shop after the buy: with 2 left only 47 % an affordable card, with 3 left 97 %
                    sc -= 60
            elif sp and nm and namen_besitz.get(nm, 0) >= 2 and len(bank) < bank_voll() and elix >= kk \
                    and not (luft and namen_besitz[nm] >= 3):
                sc, gr = (590 if namen_besitz[nm] == 2 else 420) + 10 * kk, "kopie"
                if _V193["fokus"] and namen_besitz[nm] == 2:
                    sc = 900 + 10 * kk
            elif len(bank) < bank_voll() and st_gew > 0.75 and res_st and not (luft and namen_besitz.get(nm, 0) >= 3) \
                    and not self._staerker_spaet(z, rn, nm, kk) \
                    and not self._verein_reserve(z, rn, nm, kk, elix, "staerker")                     and not self._ace_zyklus(z, rn, feld, bank, nm, kk, elix, kosten):
                sc, gr = 200 + 10 * st_gew, "staerker"
                if _V178["neu"] and rn >= 3 and kk >= TANK_JAGD_KOSTEN and nm not in TANK_KERN \
                        and 2 <= len(TANK_KERN & set(namen_besitz)) < 4 \
                        and any(j != i and kosten[j] and kosten[j] <= 3 and elix - kosten[j] >= 2 for j in range(3)):
                    if not z.get("ki185_log"):
                        z["ki185_log"] = 1
                        self.log(f"KI185 R{rn}: {nm or '?'} ({kk}) ausgelassen, Panzer {len(TANK_KERN & set(namen_besitz))}/4 gesucht")
                    continue
            elif nm and namen_besitz.get(nm, 0) >= 2 and len(bank) < bank_voll() and elix - kk >= 1 and res_ok \
                    and not (luft and namen_besitz[nm] >= 3):
                sc, gr = 150 + 5 * kk, "kopie"
            elif len(bank) >= bank_voll() and res_ok and z.get("verkauf", 0) < 4 and \
                    ((b4 and neu_b) or st_gew > 1.5) and not (luft and namen_besitz.get(nm, 0) >= 3):
                # A full bench (1-star copies) blocked boss/stronger card; 6 elixir were left in the last life with a boss (5) in the shop.
                # Now: sell the weakest bench unit, then buy.
                opfer = [u for u in opfer_pool if u.name not in gekauft][:1]
                if opfer:
                    sc = 250 + 10 * ks
                    if nutzer and neu_b:
                        sc = 540 if vvb else 940
                    if best is None or sc > best[5]:
                        best = (i, "verkauf_fuer", nm, eig, kk, sc, opfer)
                continue
            # Search pairs like the old bot (buy+sell = 1 elixir, new shop) down to jagd_rest elixir (bandit 0/2; old bot 8.5
            # cycles/game, AI 0.6-1.1; 7-11 merges -> place 1-2)
            # Bandit zyklus_reserve=1 -> cycle despite the boss reserve (net 1 elixir, next round's income covers the boss). With
            # boss_reserve 5: full team and >= 2 elixir left in 37 of 77 rounds; AI 2.1 cycles/game vs old bot 8.5
            # No cycle with a full keep-bench (three units bought and sold again at once, exactly what should not happen). Elixir
            # carries over to the next round.
            elif rn >= self.param.get("zyklus_ab", 3) and z["zyklen"] < 30 and len(bank) < 5 and \
                    not (str(self.profil) in BEHALTEN_PROFILE and len(bank) >= bank_keep()) and \
                    ((_V186["neu"] and rn >= MOTOR_AB and nm and namen_besitz.get(nm, 0) < 3)
                     or elix - kk >= max(self.param.get("jagd_rest", 2), 0 if self.param.get("zyklus_reserve", 0) else boss_res)
                     or (str(self.profil) in ZYKLUS_FRUEH_PROFILE and rn <= 3 and kk <= elix
                         and elix - 1 >= self.param.get("jagd_rest", 2))):
                sc, gr = 10 - kk, "zyklus"
            else:
                continue
            if self.param.get("boss_vorrang", 0) and b4 and neu_b \
                    and gr in ("fuellen", "staerker") \
                    and not (frei >= 2 and elix - kk < 2 * (frei - 1)):
                sc = max(sc, 650 + 50 * len(bosse))
            # Comp plan: new, different boss before every merge (only 3 stars go first)
            if nutzer and neu_b and gr in ("fuellen", "staerker", "kopie", "zyklus") \
                    and not (frei >= 2 and elix - kk < 2 * (frei - 1)):
                sc, gr = max(sc, (560 if vvb else 950) + 10 * len(bosse)), ("fuellen" if gr == "fuellen" else "boss")
            if vm and gr in ("pfeil", "paar") and sc >= 580:  # not if the merge would leave slots empty
                sc = max(sc, 990); vm_boost.add(i)
            # Learned bonus per (reason, phase), drawn per game by Thompson sampling. A cycle with bonus <= 0 is skipped (the AI learned
            # that it costs lives here).
            if str(self.profil) in LERN_PROFILE and getattr(self, "kauf_lerner", None) is not None:
                lb = self.kauf_lerner.bonus(gr, rn)
                sc += lb if not (_V186["neu"] and gr == "zyklus") else 0
                if gr == "zyklus" and sc <= 0:
                    if not z.get("lern_zyk_log"):
                        z["lern_zyk_log"] = 1
                        self.log(f"KAUF-LERNER R{rn}: Zyklus {nm or '?'} ausgelassen (gelernt {lb:+.0f})")
                    continue
            if best is None or sc > best[5]:
                best = (i, gr, nm, eig, kk, sc)
        if best and best[1] == "fuellen" and frei >= 2 and elix - best[4] < 2 * (frei - 1) \
                and self.param.get("fuell_warte", 0) and z.get("fuell_warte", 0) < 3:
            unlesbar = [j for j in range(3) if j != best[0] and
                        (not kosten[j] or (kosten[j] <= elix and self.laden_eig(bild, j) is None and not self.pfeil(bild, j)))]
            if unlesbar:
                z["fuell_warte"] = z.get("fuell_warte", 0) + 1
                self.log(f"FUELL-WARTE {z['fuell_warte']}: {best[2] or '?'} ({best[4]}) liesse Platz leer, Slot {unlesbar} unlesbar")
                return None
        if best and best[0] in vm_boost and best[1] in ("pfeil", "paar", "verkauf_fuer"):
            self.log(f"MODUS-VEREINEN {vm}: {best[2] or '?'} ({best[1]}, Wert {best[5]}) vor Boss/Fuellen")
        return best


if __name__ == "__main__":
    profil = sys.argv[1]
    n = int(sys.argv[sys.argv.index("--spiele") + 1]) if "--spiele" in sys.argv else 999
    MTKI(profil).lauf(n)
