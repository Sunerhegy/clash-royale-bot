"""Features for the expert net, identical offline (replays) and live.

The older policy (policy_net.py) only sees elixir, hand and four coarse numbers and was never trained on expert
data. The replay dataset holds every card move of BOTH sides with time and tile, which allows reconstructing what
a player knew at any moment:

- **Elixir of both sides**: start 5, +1 per 2.8 s, double from 120 s, cap 10, minus card costs.
- **The own hand EXACTLY** after four moves: a deck has 8 cards, 4 in hand and 4 in the queue. A played card goes
  to the end of the queue, so the queue is the last four moves and the hand is the deck without them. The next
  card is the fourth-last move.
- **The last moves of both sides** with tile and age.

The same class `Zeitleiste` builds the features in training (from replay events) and in the bot (from own PLAY
moves and the cards seen by the enemy tracker), so what was learned matches the live situation.

Coordinates as in the bot: 18 columns x 32 rows, row 31 = own baseline. In the raw data "team" is on top; its
view is rotated by 180 degrees.
"""

from __future__ import annotations

import numpy as np

SPALTEN, REIHEN = 18, 32
K = 8  # the net sees this many last moves per side
SKALAR_DIM = 10
DOPPELT_AB = 120.0

# All 122 card keys of the replay dataset (card_key).
VOKABULAR = sorted([
    "skeletons", "barbarian-barrel", "berserker", "electro-spirit", "the-log",
    "elite-barbarians", "zap", "ice-spirit", "fireball", "cannon", "hog-rider",
    "ice-golem", "royal-ghost", "knight", "tornado", "giant-snowball", "battle-ram",
    "musketeer", "arrows", "baby-dragon", "bomber", "valkyrie", "zappies", "minions",
    "furnace", "miner", "princess", "heal-spirit", "bowler", "skeleton-barrel",
    "inferno-dragon", "dart-goblin", "skeleton-army", "goblin-barrel", "dark-prince",
    "tesla", "mother-witch", "balloon", "wizard", "royal-hogs", "firecracker", "mortar",
    "wall-breakers", "bats", "bandit", "giant-skeleton", "tombstone", "golden-knight",
    "goblin-gang", "vines", "mighty-miner", "fire-spirit", "mini-pekka", "giant",
    "skeleton-dragons", "cannon-cart", "archers", "goblin-drill", "electro-wizard",
    "freeze", "lightning", "mega-minion", "poison", "ice-wizard", "goblinstein",
    "lumberjack", "rage", "night-witch", "rascals", "golem", "bomb-tower", "goblin-hut",
    "executioner", "sparky", "goblins", "fisherman", "goblin-cage", "graveyard",
    "guards", "hunter", "earthquake", "minion-horde", "electro-dragon", "witch",
    "skeleton-king", "rocket", "pekka", "royal-giant", "goblin-demolisher",
    "magic-archer", "elixir-collector", "mega-knight", "suspicious-bush", "phoenix",
    "x-bow", "prince", "spear-goblins", "barbarians", "electro-giant", "rune-giant",
    "royal-delivery", "void", "lava-hound", "royal-recruits", "elixir-golem",
    "archer-queen", "three-musketeers", "monk", "ram-rider", "inferno-tower",
    "goblin-giant", "flying-machine", "goblin-curse", "little-prince", "spirit-empress",
    "ronin", "boss-bandit", "battle-healer", "clone", "goblin-machine", "mirror",
    "barbarian-hut",
])
KARTE_ID = {k: i + 1 for i, k in enumerate(VOKABULAR)}   # 0 = leer
ANZAHL_IDS = len(VOKABULAR) + 1

# Elixir costs. Those marked "geschaetzt" were missing in all local tables: estimated by regression from
# 500,000 sides (generated elixir up to the last move ~ sum of costs), calibrated on 105 known cards,
# mean error there 0.19 elixir.
KOSTEN = {
    "skeletons": 1, "ice-spirit": 1, "electro-spirit": 1, "heal-spirit": 1, "fire-spirit": 1,
    "the-log": 2, "zap": 2, "giant-snowball": 2, "barbarian-barrel": 2, "ice-golem": 2,
    "bats": 2, "bomber": 2, "wall-breakers": 2, "goblins": 2, "spear-goblins": 2, "rage": 2,
    "knight": 3, "archers": 3, "arrows": 3, "princess": 3, "ice-wizard": 3, "dart-goblin": 3,
    "firecracker": 3, "fisherman": 3, "mega-minion": 3, "guards": 3, "miner": 3, "bandit": 3,
    "royal-ghost": 3, "cannon": 3, "tombstone": 3, "goblin-barrel": 3, "skeleton-barrel": 3,
    "royal-delivery": 3, "earthquake": 3, "tornado": 3, "minions": 3, "goblin-gang": 3,
    "skeleton-army": 3, "elixir-golem": 3, "little-prince": 3, "clone": 3,
    "mini-pekka": 4, "musketeer": 4, "valkyrie": 4, "hog-rider": 4, "baby-dragon": 4,
    "dark-prince": 4, "electro-wizard": 4, "battle-healer": 4, "flying-machine": 4,
    "battle-ram": 4, "furnace": 4, "zappies": 4, "freeze": 4, "lumberjack": 4,
    "night-witch": 4, "mother-witch": 4, "golden-knight": 4, "skeleton-king": 4,
    "mighty-miner": 4, "skeleton-dragons": 4, "magic-archer": 4, "inferno-dragon": 4,
    "tesla": 4, "mortar": 4, "bomb-tower": 4, "poison": 4, "fireball": 4, "goblin-cage": 4,
    "goblin-drill": 4, "hunter": 4, "phoenix": 4,
    "giant": 5, "wizard": 5, "witch": 5, "executioner": 5, "bowler": 5, "cannon-cart": 5,
    "prince": 5, "balloon": 5, "electro-dragon": 5, "ram-rider": 5, "graveyard": 5,
    "archer-queen": 5, "barbarians": 5, "rascals": 5, "royal-hogs": 5, "goblin-hut": 5,
    "minion-horde": 5, "inferno-tower": 5, "monk": 5,
    "royal-giant": 6, "elite-barbarians": 6, "giant-skeleton": 6, "goblin-giant": 6,
    "lightning": 6, "rocket": 6, "x-bow": 6, "sparky": 6, "elixir-collector": 6,
    "pekka": 7, "electro-giant": 7, "mega-knight": 7, "lava-hound": 7, "royal-recruits": 7,
    "barbarian-hut": 7, "golem": 8, "three-musketeers": 9,
    # geschaetzt (Regressionswert in Klammern)
    "berserker": 2,          # (2,67)
    "suspicious-bush": 2,    # (1,97)
    "goblin-curse": 2,       # (1,89)
    "vines": 3,              # (2,95)
    "rune-giant": 4,         # (4,00)
    "goblin-demolisher": 4,  # (4,01)
    "goblin-machine": 5,     # (4,97)
    "goblinstein": 5,        # (5,55)
    "ronin": 5,              # (5,02)
    "spirit-empress": 5,     # (5,09)
    "void": 5,               # (5,19)
    "boss-bandit": 6,        # (6,55)
    "mirror": 4,  # (5.03, real cost = mirrored card + 1)
}

# bot card names -> IL key
BOT_ZU_IL = {
    "hog_rider": "hog-rider", "cannon": "cannon", "archer": "archers",
    "musketeer": "musketeer", "fireball": "fireball", "skeleton": "skeletons",
    "elite_barbarians_evo": "elite-barbarians", "zap": "zap", "ice_golem": "ice-golem",
    "ice_spirit": "ice-spirit", "the_log": "the-log", "giant": "giant", "arrows": "arrows",
}
IL_ZU_BOT = {v: k for k, v in BOT_ZU_IL.items()}

# Troop detection labels (katacr_classes) -> IL keys where the name does not already match.
# "-evolution" is cut off first.
_LABEL_AUSNAHMEN = {
    "skeleton": "skeletons", "goblin": "goblins", "spear-goblin": "spear-goblins",
    "bat": "bats", "barbarian": "barbarians", "wall-breaker": "wall-breakers",
    "archer": "archers", "minion": "minions", "royal-recruit": "royal-recruits",
    "elixir-golem-big": "elixir-golem", "guard": "guards",
    "skeleton-dragon": "skeleton-dragons", "hog": "hog-rider", "zappy": "zappies",
    "phoenix-big": "phoenix", "phoenix-egg": "phoenix", "phoenix-small": "phoenix",
    "rascal-boy": "rascals", "rascal-girl": "rascals", "royal-hog": "royal-hogs",
    "elite-barbarian": "elite-barbarians",
}


def label_zu_il(label: str) -> str | None:
    """Detection label -> IL key, None if it is not a card."""
    name = label[:-len("-evolution")] if label.endswith("-evolution") else label
    name = _LABEL_AUSNAHMEN.get(name, name)
    return name if name in KARTE_ID else None


def erzeugt_zwischen(t0: float, t1: float) -> float:
    """Elixir that regenerates between two match times (without cap)."""
    normal = max(0.0, min(t1, DOPPELT_AB) - min(t0, DOPPELT_AB)) / 2.8
    doppelt = max(0.0, max(t1, DOPPELT_AB) - max(t0, DOPPELT_AB)) / 1.4
    return normal + doppelt


def _auffuellen(ids, n=8):
    a = np.zeros(n, np.int16)
    ids = list(ids)[:n]
    a[:len(ids)] = ids
    return a


class Zeitleiste:
    """A match from the view of ONE player. Report moves in time order."""

    def __init__(self, deck=None):
        self.deck_ids = [KARTE_ID[k] for k in (deck or []) if k in KARTE_ID]
        self.t = 0.0
        self.elixier = {"eigen": 5.0, "gegner": 5.0}
        self.zuege = {"eigen": [], "gegner": []}   # (id, spalte, reihe, zeit)
        self.gegner_deck: list[int] = []

    def _vorlauf(self, t: float) -> None:
        if t > self.t:
            d = erzeugt_zwischen(self.t, t)
            for s in self.elixier:
                self.elixier[s] = min(10.0, self.elixier[s] + d)
            self.t = t

    def zug(self, seite: str, karte: str, t: float, spalte: int, reihe: int) -> None:
        self._vorlauf(t)
        kid = KARTE_ID.get(karte, 0)
        self.elixier[seite] = max(0.0, self.elixier[seite] - KOSTEN.get(karte, 3))
        self.zuege[seite].append((kid, spalte, reihe, t))
        if seite == "gegner" and kid and kid not in self.gegner_deck and len(self.gegner_deck) < 8:
            self.gegner_deck.append(kid)

    def hand_kandidaten(self):
        """(hand IDs, next card, sure). Exact from four own moves on."""
        eig = self.zuege["eigen"]
        if len(eig) >= 4:
            schlange = [z[0] for z in eig[-4:]]
            return [c for c in self.deck_ids if c not in schlange], schlange[0], True
        gespielt = {z[0] for z in eig}
        return [c for c in self.deck_ids if c not in gespielt], 0, False

    def _verlauf(self, seite: str, t: float):
        karten = np.zeros(K, np.int16)
        pos = np.zeros((K, 3), np.float32)
        for i, (kid, sp, re, tz) in enumerate(reversed(self.zuege[seite][-K:])):
            karten[i] = kid
            pos[i] = (sp / (SPALTEN - 1), re / (REIHEN - 1), min((t - tz) / 20.0, 1.0))
        return karten, pos

    def merkmale(self, t: float, hand=None, naechste=None, eigenes_elixier=None):
        """Features at time t. `hand`/`naechste` (IL keys) and `eigenes_elixier` come from the bot live;
        offline they are reconstructed.
        """
        self._vorlauf(t)
        if hand is None:
            hand_ids, naechste_id, sicher = self.hand_kandidaten()
        else:
            hand_ids = [KARTE_ID.get(k, 0) for k in hand]
            naechste_id = KARTE_ID.get(naechste, 0) if naechste else 0
            sicher = True
        elix = self.elixier["eigen"] if eigenes_elixier is None else eigenes_elixier
        eig, geg = self.zuege["eigen"], self.zuege["gegner"]
        geg_karten, geg_pos = self._verlauf("gegner", t)
        eig_karten, eig_pos = self._verlauf("eigen", t)
        skalar = np.array([
            min(t, 300.0) / 300.0,
            float(t >= DOPPELT_AB),
            elix / 10.0,
            self.elixier["gegner"] / 10.0,
            min(len(eig), 40) / 40.0,
            min(len(geg), 40) / 40.0,
            min(t - eig[-1][3] if eig else t, 20.0) / 20.0,
            min(t - geg[-1][3] if geg else t, 20.0) / 20.0,
            float(sicher),
            1.0,
        ], np.float32)
        return {
            "skalar": skalar,
            "hand": _auffuellen(hand_ids),
            "naechste": np.int16(naechste_id),
            "deck": _auffuellen(self.deck_ids),
            "gegner_deck": _auffuellen(self.gegner_deck),
            "geg_karten": geg_karten, "geg_pos": geg_pos,
            "eig_karten": eig_karten, "eig_pos": eig_pos,
        }


def kachel_index(spalte: int, reihe: int) -> int:
    return reihe * SPALTEN + spalte
