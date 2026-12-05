"""Placement logic: WHERE a card is played, using the detected troops/towers (GameState) instead of a random grid
position.

Rule-based on purpose: card choice (which card) learns via REINFORCE in policy_net.py, but its state vector has no
board information beyond a few coarse features. Learning WHERE properly would need a bigger extension of the policy
net (troop/tower features in the state, a grid position action space). These rules are the pragmatic step in between.

Fallback to random placement if no GameState is available (troop detector inactive, see learn.py).

Several rules here are adapted from CRBAB, an MIT-licensed open-source bot for the same game with hand-calibrated
scoring formulas per card (see the acknowledgements in the README). Its pipeline (detector, emulator automation, GUI)
was NOT taken over; only the placement strategy (the formulas below), applied to OUR GameState. Its tile grid happens to
have almost the same aspect ratio as ours (TILE_HEIGHT/TILE_WIDTH=27.6/34~0.81 there, ARENA_ROI cell height/width~0.81
here), so distance thresholds in tile units carry over directly; only the row axis is mirrored (there 0=own tower/up,
here 0=top/enemy, see the PLACEMENT_ROW_RANGE comment in config.py).
"""

from __future__ import annotations

import math
import random
import time

from . import config
from .card_knowledge import info as card_info
from .card_knowledge import threat_priority
from .state import GameState

SPELL_CARDS = {"arrows", "fireball", "zap", "the_log"}

# ROLLING SPELLS.
#
# The log is not a circle. Per game data: 3.9 tiles wide (radius_mt 1950), rolls 10.1 tiles from the drop point toward
# the enemy (rolling_range_mt 10100), hits ONLY ground units (hits_air False). Computed as a rectangle: +/- 1.95 tiles
# sideways, 10.1 rows forward from the drop point (smaller row = toward the enemy) and 0.6 rows back (radius_y_mt 600).
ROLLENDE_ZAUBER = {"the_log": (1.95, 10.1, 0.6)}

# The log only lands on the OWN side: a tap on tile (5,1) put it at the bridge (row ~17.6) and it rolled from there.
# Computing from the tap sent 133 of 256 logs to row <= 14, also at targets it never reaches. Range from the bridge:
# row 6.9 to 17.6.
ROLL_ABWURF_REIHE = 17


def _im_wirkbereich(card_name: str, mitte: tuple[int, int], pos: tuple[int, int],
                    label: str | None = None) -> bool:
    """Does the spell with drop point `mitte` hit tile `pos`?

    `label`: the unit hit; a pure ground spell hits nothing that flies. Without a label (tower) only the
    geometry is checked.
    """
    rollend = ROLLENDE_ZAUBER.get(card_name)
    if rollend is None:
        radius = _SPELL_HIT_RADIUS.get(card_name, _SPELL_HIT_RADIUS_DEFAULT)
        return _grid_distance(mitte, pos) <= radius
    if label is not None:
        from . import taktik
        if taktik.fliegt(label):
            return False
    halbe_breite, vorn, hinten = rollend
    abwurf = max(mitte[1], ROLL_ABWURF_REIHE)
    return (abs(pos[0] - mitte[0]) <= halbe_breite
            and abwurf - vorn <= pos[1] <= abwurf + hinten)

# Buildings must NEVER be treated like troops (a cannon landed right behind the own tower, the worst
# possible position: it neither intercepts troops early nor pulls them before they reach the tower).
# Buildings belong centred and clearly IN FRONT of the own tower so they pull enemies (kiting).
BUILDING_CARDS = {"cannon", "tesla", "inferno_tower", "bomb_tower", "mortar", "x_bow", "tombstone"}

# How long (seconds) an own card play still counts as an "active push" that a follow-up card should
# support (see choose_placement). Roughly the time a standard troop needs from the own half to the bridge;
# after that the original move is usually decided (dead or at the tower).
_PUSH_MEMORY_SECONDS = 8.0

# Buffer above the card cost from which a full bridge push is triggered (see choose_placement below):
# some reserve to stay able to act after the push, without waiting until just before the elixir cap.
_PUSH_ELIXIR_BUFFER = 2.0

# -- Constants ported from CRBAB (see module docstring) --
# Spell radius in tile units (there RADIUS-1, because their RADIUS is the limit BEFORE reduction): fireball hits
# tight, arrows wide. The zap has the same radius entry as the fireball (2.5 tiles), so only about half the area of the
# arrows (4 tiles): what arrows hit together must stand closer together for the zap.
# The fireball was at 1.5 although its real radius is 2.5 tiles. The "radius minus 1" convention from CRBAB was meant
# to absorb position errors; together with the minimum threshold of 4 it practically disabled the fireball (26
# fireballs in 8937 moves). 2.0 stays below the real radius, still cautious but no longer paralysing.
_SPELL_HIT_RADIUS = {"fireball": 2.0, "arrows": 3.0, "zap": 1.5}
_SPELL_HIT_RADIUS_DEFAULT = 1.5
# CRBAB uses MIN_SCORE=5 for both spells; copied 1:1 that was too timid: 2 normal troops only give value 4 (2x2), so
# NEVER enough (13x held back vs 1x played in a session). Threshold 3: 2 normal troops (4) or 3 skeletons (3) trigger
# now, a single skeleton (1) or single normal troop (2) still does not, without losing the position precision of the
# port (see _best_spell_target).
# The threshold is PER SPELL: arrows cost 3 and kill swarms completely; the fireball costs 4 and is worth it from two
# normal troops (value 4) or troop plus tower. At value 3 it hits a normal troop plus a skeleton, or a troop right at
# the tower (2 + 4 tower bonus). A fireball on a 4-elixir unit is a fair trade. At 4 the card was practically dead.
_SPELL_MIN_HIT_VALUE = {"arrows": 3, "fireball": 3, "zap": 3}
_SPELL_MIN_HIT_VALUE_DEFAULT = 3

# How much a spell must return relative to its cost.
#
# 0.9 instead of 1.0: a nearly neutral trade is fine, because the spell hits at once and leaves nothing on
# the field the opponent could turn around.
_MINDESTERTRAG = 0.9

# How much more a unit counts that is already walking toward our tower. It costs tower health, not only
# elixir, and tower health is what counts in the end.
_BEDROHUNGSFAKTOR = 2.0

# And if the tower is hit too, half is enough.
#
# A fireball's tower damage is about a quarter of a princess tower: real progress toward a crown, just not
# measurable in elixir. Half the threshold reflects that without a single target at the tower being enough.
_MIT_TURMTREFFER = 0.5

# Which spells are saved for the win condition.
#
# Only the expensive ones. Zap costs two elixir and is almost always affordable on top; holding it back
# would be stinginess without return. Fireball costs four, and four plus four is more than the bot usually has.
_SPARSAM_FUER_WINBEDINGUNG = {"fireball", "rocket", "arrows"}

# How much better the target must be while the win condition waits.
#
# A normal troop counts 2, a skeleton 1 (see _NORMAL_HIT_VALUE). The base value 3 already lets two troops
# through. With a surcharge of 4 it is 7, which needs FOUR troops hit, a real swarm.
#
# Deliberately not tighter: at 6 exactly three troops passed, and three troops are no reason for a 4-cost
# spell that then sends the hog out alone.
_AUFSCHLAG_WENN_WINBEDINGUNG_WARTET = 4

# FIREBALL EXPERIMENT (config.FEUERBALL_VERSUCH).
#
# The fireball sat in hand 77-84 % of the time (uniform would be 50 %) and made only 1.3-1.6 % of the moves; in
# 17,167 replays of the same deck archetype it is 6.6 %, 3.5 fireballs per match. Experts throw it 81 % in the second
# half (double elixir) and 54 % on the area of a princess tower: tower plus the troops in front. The bot held it back
# almost always, mainly because of the "win condition waiting" bonus (+4) and because a tower hit needed 1.8 elixir of
# troop value.
#
# Arm "zweite_haelfte", ONLY in double elixir and only for the fireball:
#   - no "win condition waiting" bonus (elixir for both comes back twice as fast),
#   - with a tower hit 1.26 instead of 1.8 elixir of troop value is enough: tower plus a ranged unit yes, tower plus a
#     single small unit no.
# Without a troop in the radius it stays forbidden ("no fireball into nothing").
# learn.py sets both: FEUERBALL_ARM per match, DOPPELT_JETZT per frame.
FEUERBALL_ARM = "alt"
DOPPELT_JETZT = False
_MIT_TURMTREFFER_ZWEITE_HAELFTE = 0.35

# A SPELL "FINISHES" A TOWER ONLY IF ITS TOWER DAMAGE IS ENOUGH.
#
# Every enemy tower at most 15 % used to count as "almost dead", and that alone allowed any spell, while the target
# was still the best TROOP (e.g. a fireball on a single skeleton). No fireball into nothing or on a single bat.
#
# And 15 % is a killing blow for no spell. Tower damage as a share of a princess tower (level 11: 3052 HP; spell values
# from data/kartendaten.json, tower reduction from the game's card texts):
#   fireball  689 x 30 % = 207  ->  6.8 %
#   arrows    366 x 25 % =  92  ->  3.0 %
#   zap       192 x 30 % =  58  ->  1.9 %
#   log       240 x 20 % =  48  ->  1.6 %
# The limits sit slightly below (level differences, bar reading errors). The king tower has 4824 HP, i.e. 0.63x.
_TURM_FINISH_ANTEIL = {"fireball": 0.06, "arrows": 0.025, "zap": 0.015,
                       "the_log": 0.012, "the-log": 0.012}
_KOENIGSTURM_FAKTOR = 0.63


def _sterbender_gegnerturm(card_name: str, state: GameState) -> tuple[int, int] | None:
    """Tile of the enemy tower THIS spell destroys with one hit, or None. With several, the weakest."""
    grenze = _TURM_FINISH_ANTEIL.get(card_name, 0.0)
    beste = None
    for slot, hp in (getattr(state, "tower_hp", None) or {}).items():
        if not slot.startswith("enemy") or slot not in config.TOWER_SLOTS:
            continue
        anteil = grenze * (_KOENIGSTURM_FAKTOR if slot.endswith("king") else 1.0)
        if 0.0 < hp <= anteil and (beste is None or hp < beste[0]):
            beste = (hp, slot)
    if beste is None:
        return None
    return _to_grid(*config.TOWER_SLOTS[beste[1]])


def _feuerball_zweite_haelfte(card_name: str) -> bool:
    return card_name == "fireball" and FEUERBALL_ARM == "zweite_haelfte" and DOPPELT_JETZT
_SKELETON_HIT_VALUE = 1  # only for old callers, see _einheitswert
_NORMAL_HIT_VALUE = 2

# What a unit counts whose cost the database does not know. Deliberately low: one spell too few rather
# than one into nothing.
_WERT_UNBEKANNT = 1.0



# Range band for ranged defenders (musketeer taken from the reference bot: its real range is 6 tiles,
# "5 < d < 6" keeps it just AT the edge of its range instead of getting needlessly close; archer added
# with its shorter real range).
_RANGE_BAND = {"musketeer": (5.0, 6.0), "archer": (4.0, 5.0)}

# Bridge/block row, translated from CRBAB's tile coordinates (their tile_y=15 "at the bridge" / tile_y=9 "block
# position mid field"; row axis mirrored, see module docstring: our_row = (GRID_ROWS-1) - their_tile_y).
#
# The translation gives row 16, which was OUTSIDE the allowed placement range at the time. Every "push to the bridge"
# landed in the forbidden area, the game rejected the move, and the bot still counted it as played (28 to 59 cards per
# match, while elixir only allows about 18).
#
# Since the real placement range was measured (see config.PLACEMENT_ROW_RANGE) the lower limit is 17, so BRIDGE_ROW is
# what the name says: the frontmost allowed row, right at the bridge.
BRIDGE_ROW = max(config.GRID_ROWS - 1 - 15, config.PLACEMENT_ROW_RANGE[0])

# Row of the enemy towers in the grid. Only for SPELLS: they may be cast anywhere, while troops are bound
# to PLACEMENT_ROW_RANGE.
_GEGNERTURM_ROW = 3
_MID_BLOCK_ROW = config.GRID_ROWS - 1 - 9


# How long after a defence a counter push still makes sense.
#
# Not earlier, because at the moment of placement the defenders have not fought yet; not later, because
# then they are dead or gone. Between 1.5 and 9 seconds they typically stand on the field as paid, living
# support.
KONTER_FRUEHESTENS = 1.5
KONTER_SPAETESTENS = 9.0


class PushMemory:
    """Remember which lane (left/right) we last sent a troop into ourselves, NOT by re-detecting the troop (an own troop
    already in the enemy half would not be recognisable as own by frame half). Instead every own move is booked here,
    reliably and without tracking across frames.

    Two more things are stored:

    * the ROW the leader stands in. Without it support landed on a fixed row: with a tank starting behind the own king
      tower (row 30) the ranged unit on row 23 walked seven rows AHEAD of the tank and got shot first, the opposite of
      a push.
    * the last DEFENCE. Whoever just repelled an attack still has living troops on the board while the enemy spent his
      elixir. The leader then belongs in exactly that lane so the defenders follow as support.
    """

    # Behind a FAST leader only a short follow-up is possible.
    #
    # Seen live: win condition at the bridge, five seconds later "push running -> ranged unit follows" on row 30. The
    # leader was long at the enemy tower; a unit from the very back arrives twenty seconds later when nothing is left of the
    # push. Three elixir for nothing, missing in the next defence.
    #
    # The eight seconds of push memory are meant for a slow tank starting from the king tower. A fast unit needs about
    # three from the bridge to the tower.
    NACHLEGEN_HINTER_SCHNELLEM = 3.0

    def __init__(self) -> None:
        self.lane: str | None = None
        self.timestamp: float = 0.0
        self.row: int | None = None
        self.karte: str | None = None
        self._verteidigung_zeit: float = 0.0
        self._verteidigung_spur: str | None = None
        self._verteidigung_gegen_tank: bool = False

    @staticmethod
    def _spur(col: int) -> str:
        return "left" if col < config.GRID_COLS / 2 else "right"

    def record(self, col: int, row: int | None = None,
               verteidigung: bool = False, fuehrt_push: bool = True,
               gegen_tank: bool = False, karte: str | None = None) -> None:
        spur = self._spur(col)
        if verteidigung:
            self._verteidigung_zeit = time.time()
            self._verteidigung_spur = spur
            self._verteidigung_gegen_tank = gegen_tank
            return
        if fuehrt_push:
            self.lane = spur
            self.timestamp = time.time()
            self.row = row
            self.karte = karte

    def anfuehrer_schnell(self) -> bool:
        """Is a fast card leading the running push?"""
        return (self.karte is not None
                and (card_info(self.karte).speed or 1.0) >= 1.2)

    def active_lane(self) -> str | None:
        if self.lane is None:
            return None
        grenze = (self.NACHLEGEN_HINTER_SCHNELLEM if self.anfuehrer_schnell()
                  else _PUSH_MEMORY_SECONDS)
        if time.time() - self.timestamp > grenze:
            return None
        return self.lane

    def push_row(self) -> int | None:
        """Row of the last placed leader while the push is running."""
        return self.row if self.active_lane() is not None else None

    def konter_spur(self) -> str | None:
        """Which lane does the counter attack belong in?

        Normally the same one that was just defended: the own survivors stand there and follow as support.

        EXCEPTION (cycle deck guides): if the repelled threat was a heavy tank, the counter attack goes into the OTHER
        lane. A tank push binds the enemy's whole defence on one side; the other side is empty at that moment and the
        win condition reaches the tower practically unopposed. After a cheap cycle attack the enemy still has
        everything in hand, and then the own surviving support counts more than the free lane.
        """
        if self._verteidigung_spur is None:
            return None
        alter = time.time() - self._verteidigung_zeit
        if not (KONTER_FRUEHESTENS <= alter <= KONTER_SPAETESTENS):
            return None
        if self._verteidigung_gegen_tank:
            return "right" if self._verteidigung_spur == "left" else "left"
        return self._verteidigung_spur

    def reset(self) -> None:
        self.lane = None
        self.timestamp = 0.0
        self.row = None
        self._verteidigung_zeit = 0.0
        self._verteidigung_spur = None
        self._verteidigung_gegen_tank = False


def _to_grid(x: float, y: float) -> tuple[int, int]:
    ax1, ay1, ax2, ay2 = config.ARENA_ROI
    col = int((x - ax1) / (ax2 - ax1) * config.GRID_COLS)
    row = int((y - ay1) / (ay2 - ay1) * config.GRID_ROWS)
    return max(0, min(col, config.GRID_COLS - 1)), max(0, min(row, config.GRID_ROWS - 1))


# When is an enemy tower "about to fall"?
#
# The counter push went into the lane that was just defended, against a tank push even into the other lane, and both
# rules outvoted "which tower is weaker".
#
# Wrong order. A tower at 25 % falls with two or three hits of the win condition; that is a crown, and crowns decide
# the match. Every lane heuristic is just a guess about where it is easier.
TURM_FAST_TOT = 0.25


def turm_zum_abschluss(state: GameState) -> int | None:
    """Column of an enemy tower about to fall.

    None if none is in range. Beats everything else.
    """
    links, rechts = config.PLACEMENT_COL_RANGE
    kandidaten = []
    for slot, spalte in (("enemy_left", links), ("enemy_right", rechts)):
        hp = state.tower_hp.get(slot)
        if hp is None:
            continue
        if 0.02 < hp <= TURM_FAST_TOT:
            kandidaten.append((hp, spalte))
    if not kandidaten:
        return None
    return min(kandidaten)[1]


def _weaker_enemy_tower_lane(state: GameState) -> int:
    """Column of the most rewarding enemy side tower.

    Two bugs in one line used to make it push only left:

    1. `left_hp <= right_hp`: on a TIE left always won. At match start both towers are at 1.0, so every attack went
       left (131 pushes left vs 16 right).
    2. A DESTROYED tower (hp 0.0) was the most attractive, it has the least health.

    Now: destroyed towers drop out, the weakest of the rest wins, and a real tie is decided by chance, otherwise the
    enemy learns within seconds where everything arrives.
    """
    left_hp = state.tower_hp.get("enemy_left", 1.0)
    right_hp = state.tower_hp.get("enemy_right", 1.0)
    # The columns of the TOWERS, not the arena edge.
    #
    # config.PLACEMENT_COL_RANGE (columns 1 and 16) put cards in the corner; the win condition was caught in _bruecken_spalte,
    # everything else that got this column still landed at the edge (e.g. a cycle card at (1,30), the rearmost corner).
    from . import platzierung
    spalten = sorted({platzierung._kachel(px, py)[0]
                      for slot, (px, py) in config.TOWER_SLOTS.items()
                      if slot.startswith("enemy") and not slot.endswith("king")})
    links, rechts = ((spalten[0], spalten[-1]) if len(spalten) >= 2
                     else config.PLACEMENT_COL_RANGE)

    # a tower with 0 HP no longer stands; walking there is pointless
    links_steht = left_hp > 0.02
    rechts_steht = right_hp > 0.02
    if links_steht and not rechts_steht:
        return links
    if rechts_steht and not links_steht:
        return rechts

    if abs(left_hp - right_hp) < 0.05:
        return random.choice((links, rechts))
    return links if left_hp < right_hp else rechts


def _grid_distance(a: tuple[int, int], b: tuple[int, int]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def gegnerische_einheiten(state: GameState) -> list:
    """All units that belong to the enemy, on BOTH halves of the frame.

    THIS IS WHY THE FIREBALL NEVER FLEW (26 fireballs in 8937 moves, 1766 spells held back).

    Own and enemy units used to be split only by frame half (see state._is_own_side):

        upper half -> `enemy_troops`
        lower half -> `own_troops`

    Spell targeting only searched `enemy_troops`, the upper half, where the targets you least want to hit stand. The
    targets that matter (the swarm walking at OUR tower) are in the lower half and thus in `own_troops`; for the spell
    logic they did not exist. The defence logic already uses `own_troops` (see taktik.bedrohungen).

    Here both halves are merged, minus what surely is ours: spells and buildings do not march, and what we just placed
    ourselves is known from our own bookkeeping.
    """
    from . import taktik  # imported late: avoids an import cycle

    # With real side assignment via health bars (see seiten.py) that answer beats any heuristic: it covers both halves of
    # the frame and separates reliably.
    if getattr(state, "seiten_bekannt", False):
        echte = list(getattr(state, "gegner_einheiten", []) or [])
        return [d for d in echte
                if card_info(d.label).role != "building"
                and not taktik.ist_zauber(d.label)]

    ziele = []
    # Upper half: everything there belongs to the opponent except our own attackers, which we placed ourselves.
    for d in state.enemy_troops:
        if card_info(d.label).role == "building":
            continue
        if taktik.ist_zauber(d.label):
            continue
        if taktik._ist_eigene(d.label, d.center[0]):
            continue
        ziele.append(d)

    # lower half: taktik.bedrohungen() already does the same check
    ziele.extend(taktik.bedrohungen(state))
    return ziele


def _spell_hit_value(card_name: str, center: tuple[int, int], state: GameState) -> int:
    """Adapted from CRBAB SpellAction.calculate_score (see module docstring): sum of the 'value' of all enemy
    troops within the spell radius around `center`; skeletons count less.
    """
    radius = _SPELL_HIT_RADIUS.get(card_name, _SPELL_HIT_RADIUS_DEFAULT)
    value = 0.0
    for d in gegnerische_einheiten(state):
        # Counted is where the unit stands at IMPACT, the same moment the centre is led to. Both must match, or the
        # hit is calculated at one spot and thrown at another.
        zx, zy = _zielpunkt(card_name, d)
        pos = _to_grid(zx, zy)
        # circle or rolling strip; flying targets only for spells that hit air (see _im_wirkbereich)
        if _im_wirkbereich(card_name, center, pos, d.label):
            wert = _einheitswert(card_name, d.label)
            # WHAT IS ALREADY HITTING OUR TOWER IS WORTH MORE THAN ITS PRICE.
            #
            # Pure elixir trade is the right measure for a unit still on the other side. Not for one already in the
            # approach strip: three skeletons cost the opponent one elixir but deal clearly more damage at the tower.
            # Calculating only "one elixir against two" lets the tower bleed to stay right on paper.
            #
            # So an approaching unit counts double. That flips exactly the cases where the cheap zap is the right
            # answer, without the expensive fireball going through on small stuff (three goblins: 1.5 x 2 = 3.0
            # against a fireball threshold of 3.6; it stays in hand).
            if _ist_bedrohung(d, state):
                wert *= _BEDROHUNGSFAKTOR
            value += wert
    return value


def _ist_bedrohung(d, state: GameState) -> bool:
    """Is this unit in the approach strip toward our tower?"""
    try:
        from . import taktik
        return any(x is d or x.center == d.center
                   for x in taktik.bedrohungen(state))
    except Exception:  # noqa: BLE001
        return False


def _einheitswert(zauber: str, ziel: str) -> float:
    """How much elixir is it worth to hit THIS unit with THIS spell?

    Every hit unit used to count the same (two points, skeletons one), so a fireball on three skeletons (one elixir
    together) was as "valuable" as one on three archers (four and a half).

    Now in elixir, what the single unit is really worth: card cost divided by the number of units the card brings.

        bat        2 elixir / 5 units  =  0.40
        skeleton   1 elixir / 3 units  =  0.33
        archer     3 elixir / 2 units  =  1.50
        musketeer  4 elixir / 1 unit   =  4.00

    A fireball on a single bat no longer fakes value: 0.40 vs 4 elixir spent is a loss of 3.6.

    AND: what the spell does not KILL counts almost nothing. A fireball takes an eighth of a heavy tank's HP, a scratch,
    not a trade (kartendaten.toetet_sicher, with the real card levels).
    """
    try:
        from . import kartendaten
        k = kartendaten.karte(ziel) or {}
        kosten = k.get("kosten")
        anzahl = k.get("anzahl") or 1
        wert = (kosten / anzahl) if kosten else _WERT_UNBEKANNT
        toetet = kartendaten.toetet_sicher(zauber, ziel)
    except Exception:  # noqa: BLE001 -- without data the old flat value
        return _WERT_UNBEKANNT

    if toetet:
        return wert

    # DOES THE TARGET SURVIVE, AND HOW CLOSELY?
    #
    # A flat value does not fit. A fireball on a heavy tank takes an eighth, worthless. The same fireball on a 4-elixir
    # ranged unit takes almost everything, and the tower finishes the rest in a second. A completely different move,
    # although both times "survives" comes out.
    #
    # So the actual DAMAGE SHARE counts: the percentage of hit points the spell takes is the share of the elixir value it
    # counts. What remains falls to the tower anyway.
    anteil = _schadensanteil(zauber, ziel)
    if anteil is None:
        return min(wert, _WERT_UNBEKANNT)
    return wert * anteil


def _schadensanteil(zauber: str, ziel: str):
    """Which share of hit points does the spell take? None without data."""
    try:
        from . import kartendaten
        dmg = kartendaten.schaden(zauber, kartendaten.deck_level(zauber))
        hp = kartendaten.leben(ziel, 11)
        if not dmg or not hp:
            return None
        return min(1.0, dmg / hp)
    except Exception:  # noqa: BLE001
        return None


# Lowest row a spell is still cast on. The own princess towers are on row 24, the king tower on 27.
ZAUBER_TIEFSTE_REIHE = 26

# Field in image pixels (x), derived from the tower positions, with ~8 px tolerance for jittering
# detection boxes. See _best_spell_target.
SPIELFELD_X = (36, 504)


# How far a spell must LEAD.
#
# Spells aimed at where the unit stood in the last evaluated frame and arrived late. Two delays add up:
#
#     detection age   ~0.6 s   (the loop runs at about 0.8 Hz)
#     cast to impact   see below
#
# The zap hits instantly, the fireball needs almost a second. A normal-speed troop covers about 1.5 tiles in 1.5 s; with
# a 2.5 tile radius that is the difference between "dead centre" and "missed at the edge".
#
# The direction is NOT assumed but measured (see bewegung.py): an enemy that stops to defend gets zero lead.
_ERKENNUNGSALTER = 0.6
_FLUGZEIT = {
    "zap": 0.0,          # trifft sofort
    "the_log": 0.4,      # rollt los
    "the-log": 0.4,
    "arrows": 0.9,
    "fireball": 0.9,
    "snowball": 0.5,
    "giant_snowball": 0.5,
    "rocket": 1.2,
}
_FLUGZEIT_STANDARD = 0.8


def vorhaltezeit(card_name: str) -> float:
    """How many seconds to aim ahead."""
    return _ERKENNUNGSALTER + _FLUGZEIT.get(card_name, _FLUGZEIT_STANDARD)


# Set by the loop (see learn.py). Without a tracker the spell aims at the current position.
_bewegung = None


def setze_bewegung(verfolger) -> None:
    """Store the movement tracker the loop runs."""
    global _bewegung
    _bewegung = verfolger


def _zielpunkt(card_name: str, d):
    """Where the spell must aim to hit the unit."""
    if _bewegung is None:
        return d.center
    return _bewegung.vorhersage(d, vorhaltezeit(card_name))


def _best_spell_target(card_name: str, state: GameState) -> tuple[tuple[int, int], int] | None:
    """Instead of aiming at the centroid of ALL troops (which can land between two separate groups, into
    nothing): try every single troop position as spell centre and take the one with the highest hit value.
    Enough instead of a full scan of all tiles, because the best point is almost always on/next to a real troop.
    """
    ziele = gegnerische_einheiten(state)

    # NO SPELL INTO THE OWN REARMOST ROW.
    #
    # Five of seventy spells went to row 31, behind the own king tower at the bottom edge.
    #
    # A spell there is always wasted. If an enemy really stands there the tower is lost anyway and two elixir change
    # nothing. Mostly it is no enemy but a false detection at the frame edge: everything not in our deck counts as enemy for
    # the side assignment (see seiten.py), and the card preview and other elements sit right there.
    ziele = [d for d in ziele if _to_grid(*d.center)[1] <= ZAUBER_TIEFSTE_REIHE]

    # DO NOT CAST AT THE ARENA WALL.
    #
    # In a higher arena one account kept zapping tile (17,4), pixel (515,119): a yellow-white wall decoration the detector
    # reads as a unit, twelve times an hour, mostly WHILE a real threat stood at our tower. The towers are at x=128/270/411,
    # so the board spans x~38 to x~502 (18 tiles of 25.7 px). The bot's tile grid splits the full frame width, so the wall
    # still lands in column 0 or 17.
    ziele = [d for d in ziele if SPIELFELD_X[0] <= d.center[0] <= SPIELFELD_X[1]]

    if not ziele:
        return None
    best_tile, best_value, best_rang = None, 0, 0
    for d in ziele:
        # LED, not aimed at the old position (see vorhaltezeit). The movement is measured, not assumed.
        zx, zy = _zielpunkt(card_name, d)
        candidate = _to_grid(zx, zy)
        # A rolling spell (log) is dropped one row BEHIND the target and rolls through; placed right on the unit,
        # the unit would already be at the edge of its strip.
        if card_name in ROLLENDE_ZAUBER:
            candidate = (candidate[0], max(min(candidate[1] + 1, config.GRID_ROWS - 1), ROLL_ABWURF_REIHE))
        # The box of the wall decoration lay just INSIDE SPIELFELD_X; only the tile (17,4) landed on the wall. In
        # the bot's grid (30 px per column) columns 0 and 17 are always wall; a real unit at the field edge
        # (x~489) is in column 16. So also check the TARGET TILE.
        if not (config.PLACEMENT_COL_RANGE[0] <= candidate[0] <= config.PLACEMENT_COL_RANGE[1]):
            continue
        value = _spell_hit_value(card_name, candidate, state)

        # THE TOWER BONUS ONLY DECIDES BETWEEN TARGETS, IT DOES NOT JUSTIFY A CAST.
        #
        # The idea: prefer a spot that hits tower and troops at the same time, as a tie-breaker between two equally good
        # targets.
        #
        # Built as a bonus ON the hit value it became a reason to cast: a single unit counts 2, the tower bonus 4, the threshold
        # is 3, so a BAT next to the enemy tower was enough for a fireball (6 % of 760 fireballs hit at most ONE enemy, at the
        # enemy tower tiles).
        #
        # So the bonus is kept SEPARATE: it improves the rank of a target, but `wert`, the number the threshold uses, stays the
        # pure troop hit.
        rang = value
        if _trifft_auch_turm(card_name, candidate, state):
            rang += _TURMTREFFER_BONUS

        if rang > best_rang:
            best_tile, best_value, best_rang = candidate, value, rang
    return (best_tile, best_value) if best_tile is not None else None


# How much an extra tower hit counts, about two normal troops, because tower damage is the only way to win.
_TURMTREFFER_BONUS = 4


def _trifft_auch_turm(card_name: str, tile: tuple[int, int], state: GameState) -> bool:
    """Liegt ein gegnerischer Turm im Wirkradius dieses Zauberziels?"""
    radius = _SPELL_HIT_RADIUS.get(card_name, _SPELL_HIT_RADIUS_DEFAULT)
    for slot, (px, py) in config.TOWER_SLOTS.items():
        if not slot.startswith("enemy"):
            continue
        # a destroyed tower no longer counts
        if state.tower_hp.get(slot, 1.0) <= 0.02:
            continue
        if _im_wirkbereich(card_name, tile, _to_grid(px, py)):
            return True
    return False


def zauber_bilanz(card_name: str, tile: tuple[int, int], state: GameState | None) -> str:
    """What does this spell hit at THIS tile? For the PLAY line in the log.

    `ziel=` alone is the most dangerous threat in OUR half, not the spell target, so an evaluation like "58 spells into
    nothing" was not reliable. Here the same calculation as in _spell_hit_value is done at the actually placed tile:

        zb=<count>/<value in elixir>/t<0|1 enemy tower in radius>/<targets>

    `zb=0/0.0/t0/-` is a spell into nothing.
    """
    if card_name not in SPELL_CARDS or state is None:
        return "-"
    anzahl, namen = 0, []
    for d in gegnerische_einheiten(state):
        zx, zy = _zielpunkt(card_name, d)
        if _im_wirkbereich(card_name, tile, _to_grid(zx, zy), d.label):
            anzahl += 1
            namen.append(str(d.label).replace(" ", ""))
    wert = _spell_hit_value(card_name, tile, state)
    turm = 1 if _trifft_auch_turm(card_name, tile, state) else 0
    ziele = "+".join(sorted(set(namen))) if namen else "-"
    return f"{anzahl}/{wert:.1f}/t{turm}/{ziele}"


def gegner_je_spur(state: GameState) -> tuple[int, int]:
    """How many enemy units stand left, how many right?

    Uses real side assignment (see seiten.py) if available; before, "enemy" only meant "stands in the upper
    half", which made this count worthless.
    """
    mid = config.GRID_COLS // 2
    if getattr(state, "seiten_bekannt", False):
        einheiten = state.gegner_einheiten
    else:
        einheiten = state.enemy_troops
    links = sum(1 for d in einheiten if _to_grid(*d.center)[0] < mid)
    rechts = sum(1 for d in einheiten if _to_grid(*d.center)[0] >= mid)
    return links, rechts


def _bruecken_spalte(state: GameState, wunsch: int) -> int:
    """The column of the nearer BRIDGE, not of the arena edge.

    Rounding to `PLACEMENT_COL_RANGE` meant columns 1 and 16, the outer edge of the arena:

        column  1  ->  x =  58 px   arena edge
        column  3  ->  x = 115 px   BRIDGE (tower at x=128)
        column 13  ->  x = 401 px   BRIDGE (tower at x=411)
        column 16  ->  x = 487 px   arena edge

    A fast unit at the edge first walks along the side line before it even reaches the bridge and loses seconds in
    which the enemy builds an answer.

    The bridges lie in front of the towers. The tower columns come from config.TOWER_SLOTS instead of being hard-coded,
    so it stays right after a recalibration.
    """
    from . import platzierung

    spalten = sorted({platzierung._kachel(px, py)[0]
                      for slot, (px, py) in config.TOWER_SLOTS.items()
                      if slot.startswith("enemy") and not slot.endswith("king")})
    if len(spalten) < 2:
        lo, hi = config.PLACEMENT_COL_RANGE
        spalten = [lo, hi]
    mitte = sum(spalten) / len(spalten)
    return spalten[0] if wunsch < mitte else spalten[-1]


def _geht_auf_koenigsturm(state: GameState) -> bool:
    """Have both enemy side towers fallen?

    Then, and only then, the middle is right: the king tower is the target and the way leads through the middle. Before
    that you stand between both crown towers and get shot by both.
    """
    hp = getattr(state, "tower_hp", None) or {}
    tot = 0
    for slot in ("enemy_left", "enemy_right"):
        wert = hp.get(slot)
        if wert is not None and wert <= 0.02:
            tot += 1
    return tot >= 2


def gegnerische_gebaeude(state: GameState) -> list:
    """Enemy buildings on the field - cannon, tesla, tombstone, ...

    Everywhere else buildings are filtered out of the enemy list: they do not walk, do not threaten the own
    tower and are rarely worth a spell. For a win condition that ONLY attacks buildings they matter most.
    """
    if getattr(state, "seiten_bekannt", False):
        einheiten = list(getattr(state, "gegner_einheiten", []) or [])
    else:
        einheiten = list(getattr(state, "enemy_troops", []) or [])
    return [d for d in einheiten if card_info(d.label).role == "building"]


# How far an enemy building must be from the centre for the other lane to be really safe.
#
# A defensive building pulls the hog rider over its whole range. Centred, it covers BOTH lanes and a lane
# switch does not help. Clearly on one side, the other is free.
_GEBAEUDE_MITTE = 3


def spur_ohne_gebaeude(state: GameState, wunsch: int) -> int | None:
    """Which lane is free of enemy buildings?

    WHY IT MATTERS: the hog rider attacks only buildings (`targets_buildings_only`). With an enemy cannon it
    walks there instead of to the tower, breaks it and dies: four elixir for nothing. That is the most common
    way to waste a hog, and the bot ignored enemy buildings everywhere because they do not attack.

    Returns None if no lane switch helps, either because no building stands (then `_freiere_spur` decides)
    or because it stands centred and covers both lanes.
    """
    gebaeude = gegnerische_gebaeude(state)
    if not gebaeude:
        return None

    mitte = config.GRID_COLS / 2
    lo, hi = config.PLACEMENT_COL_RANGE
    links = [d for d in gebaeude if _to_grid(*d.center)[0] < mitte]
    rechts = [d for d in gebaeude if _to_grid(*d.center)[0] >= mitte]

    # Built in the centre? Then it covers both sides, switching does nothing.
    if any(abs(_to_grid(*d.center)[0] - mitte) <= _GEBAEUDE_MITTE for d in gebaeude):
        return None

    if links and not rechts:
        return hi
    if rechts and not links:
        return lo
    return None  # one on each side - nothing helps


def _freiere_spur(state: GameState, wunsch: int) -> int:
    """Shift the attack away from the lane where the enemy stands.

    Lane choice ran on "which tower has less health" and on the counter push rules; where the enemy troops stood did not
    appear in any of it. A win condition walking into a group dies before it sees the tower; the same four elixir one
    lane over, where nothing stands, are one or two tower hits. So: if the desired lane holds clearly more (two units
    more) than the other, switch.

    "Clearly" matters: for a single unit the switch is not worth it, the weaker tower stays the better target.
    """
    links, rechts = gegner_je_spur(state)
    mitte = config.GRID_COLS / 2
    wunsch_links = wunsch < mitte
    hier = links if wunsch_links else rechts
    dort = rechts if wunsch_links else links
    if hier - dort < 2:
        return wunsch
    # Into the BRIDGE COLUMN of the other lane, not to the arena edge (PLACEMENT_COL_RANGE meant column 16 or 1).
    # _bruecken_spalte caught that later for the win condition, not for any other leader.
    return _lane_col("right" if wunsch_links else "left")


def _threat_heavier_lane_col(state: GameState) -> int:
    """Ported from CRBAB DefenseAction: count threats left/right of the centre line and build on the lane with more
    pressure instead of always in the middle. On a tie/no threat: middle.

    Counts over `gegnerische_einheiten`, not `state.enemy_troops` (same cause as in choose_placement): the latter only
    means "upper half of the frame", so an attacker that crossed the bridge did not appear here, exactly the one the
    building is placed against.
    """
    mid = config.GRID_COLS // 2
    einheiten = gegnerische_einheiten(state)
    left = sum(1 for d in einheiten if _to_grid(*d.center)[0] < mid)
    right = sum(1 for d in einheiten if _to_grid(*d.center)[0] >= mid)
    if left > right:
        return mid - 1
    return mid


def _ranged_defense_row(card_name: str, target_row: int) -> int | None:
    """Ported from the reference bot's musketeer action (archer added): move a ranged defence card just close
    enough to the threat that it is still in range, not closer, or it becomes a melee target too early.
    None if the card has no known range band (then the normal defence distance applies, see choose_placement).
    """
    band = _RANGE_BAND.get(card_name)
    if band is None:
        return None
    lo, hi = config.VERTEIDIGUNG_ROW_MIN, config.PLACEMENT_ROW_RANGE[1]
    # Larger row = further toward the own tower = further AWAY from the threat (row grows downward there, see
    # module docstring).
    desired = target_row + (band[0] + band[1]) / 2
    return max(lo, min(int(desired), hi))


# ---------------------------------------------------------------------------
# The zap is not a small fireball
# ---------------------------------------------------------------------------
# Its damage is secondary (at level 8 it just kills skeletons and bats). Its real value is the 0.5 s STUN, which
# resets:
#
#   * the damage ramp of inferno tower and inferno dragon (back to the lowest stage); for two elixir that saves a
#     win condition or tank that would burn otherwise,
#   * the charge of a charging unit, which then needs its full charge time again,
#   * the run-up of charging units (no double damage without it),
#   * every running attack animation, i.e. about half a second less damage on our tower.
#
# Against these cards the zap pays off even when it kills nothing and hits a single target. That is what sets it apart
# from all other spells in the deck.
BETAEUBUNG_LOHNT = {
    "inferno-tower", "inferno-dragon", "sparky",
    "prince", "dark-prince", "battle-ram", "bandit",
    "electro-giant", "goblin-machine",
}
BETAEUBUNG_LOHNT |= {n.replace("-", "_") for n in BETAEUBUNG_LOHNT}

# Only zap stuns. Fireball and arrows do not.
BETAEUBENDE_ZAUBER = {"zap", "the_log", "the-log", "snowball", "giant_snowball"}


def _im_spielfeld(d) -> bool:
    """Is the detection on the board and not on the arena wall?

    The wall filter used to sit only in _best_spell_target. The wall decoration at (515,119) is read as a unit that is
    in BETAEUBUNG_LOHNT, so the zap still went to (17,4) via _betaeubungsziel. Now ALL paths that put a spell directly
    on a detection check the same condition.
    """
    x = d.center[0]
    spalte = _to_grid(d.center[0], d.center[1])[0]
    return (SPIELFELD_X[0] <= x <= SPIELFELD_X[1]
            and config.PLACEMENT_COL_RANGE[0] <= spalte <= config.PLACEMENT_COL_RANGE[1])


def _betaeubungsziel(card_name: str, state: GameState):
    """Is there something on the field that makes a stun valuable?

    Returns the detection (or None). Deliberately over BOTH lists: an inferno tower stands in the enemy half
    and shoots our push from there, so it shows up in `enemy_troops` although it is our problem. An
    approaching prince stands in our half and lands in `own_troops` (see taktik.bedrohungen on this quirk
    of side assignment).
    """
    if card_name not in BETAEUBENDE_ZAUBER:
        return None
    # A zap went twice to row 31 (behind the own king tower), seconds after an own move: every unit of both frame halves
    # counted here, without side assignment and without the depth limit _best_spell_target already has. Now: only real
    # enemies, not deeper than ZAUBER_TIEFSTE_REIHE.
    kandidaten = (gegnerische_einheiten(state) if getattr(state, "seiten_bekannt", False)
                  else list(state.enemy_troops) + list(state.own_troops))
    for d in kandidaten:
        if (d.label in BETAEUBUNG_LOHNT and _im_spielfeld(d)
                and _to_grid(d.center[0], d.center[1])[1] <= ZAUBER_TIEFSTE_REIHE):
            return d
    return None


# How close an own unit must be to the enemy tower for the stun zap to pay off (tiles).
_AM_TURM = 4.0


def _eigener_angreifer_am_turm(state: GameState) -> bool:
    """Is an own win condition at an enemy tower right now?

    Needs real side assignment (see seiten.py); the image half alone cannot answer it, because an own hog
    rider at the enemy tower stands in the UPPER half and used to count as enemy.
    """
    if not getattr(state, "seiten_bekannt", False):
        return False
    for d in state.eigene_einheiten:
        if card_info(d.label).role not in ("win_condition", "tank"):
            continue
        kachel = _to_grid(d.center[0], d.center[1])
        for slot, (px, py) in config.TOWER_SLOTS.items():
            if not slot.startswith("enemy") or slot.endswith("king"):
                continue
            if state.tower_hp.get(slot, 1.0) <= 0.02:
                continue
            if _grid_distance(kachel, _to_grid(px, py)) <= _AM_TURM:
                return True
    return False


def _turm_am_eigenen_angreifer(state: GameState) -> tuple[int, int] | None:
    """The enemy tower our win condition is at right now."""
    if not getattr(state, "seiten_bekannt", False):
        return None
    for d in state.eigene_einheiten:
        if card_info(d.label).role not in ("win_condition", "tank"):
            continue
        kachel = _to_grid(d.center[0], d.center[1])
        for slot, (px, py) in config.TOWER_SLOTS.items():
            if not slot.startswith("enemy") or slot.endswith("king"):
                continue
            if state.tower_hp.get(slot, 1.0) <= 0.02:
                continue
            turm = _to_grid(px, py)
            if _grid_distance(kachel, turm) <= _AM_TURM:
                return turm
    return None


def _zauber_toetet(zauber: str, ziel_label: str) -> bool:
    """Does this spell kill the target with one hit?

    Without data the answer is NO: better hold a spell back than waste it.
    """
    try:
        from . import kartendaten
        return kartendaten.toetet_sicher(zauber, ziel_label) is True
    except Exception:  # noqa: BLE001 -- database missing: do not guess
        return False


# How close an enemy defender must stand to our own win condition for a spell on it to pay off,
# regardless of how far the attacker still is from the tower.
_VERTEIDIGER_NAH = 3.0

# Spells cheap enough to pay off against a single small defender when the gain is not the elixir trade but
# our attacker's extra tower hit. Fireball stays out: too expensive to waste on a single skeleton, even if
# it is holding up our hog.
_PUSH_SCHUTZ_ZAUBER = BETAEUBENDE_ZAUBER | {"arrows"}


def _verteidiger_gegen_angreifer(card_name: str, state: GameState):
    """An enemy defender trying to intercept our win condition/tank, no matter how far that is from the enemy tower.

    Pattern: place the win condition, wait for a small troop, zap it. `_eigener_angreifer_am_turm` required our win
    condition to be within 4 tiles of the enemy tower (`_AM_TURM`). From the bridge that is about ten tiles; the classic
    counter (a cheap defender placed right after the bridge) comes long before. Its elixir value alone (a skeleton:
    0.33) never passes the normal spell threshold, and without BETAEUBUNG_LOHNT cards present neither exception fired:
    the spell stayed in hand exactly when it is worth most.

    The gain here is not the elixir trade but the extra tower hit of our attacker, so only whether the spell surely
    kills the target counts (`_zauber_toetet`), not its elixir value.
    """
    if not getattr(state, "seiten_bekannt", False):
        return None
    angreifer = [
        d for d in state.eigene_einheiten
        if card_info(d.label).role in ("win_condition", "tank")
        and _to_grid(d.center[0], d.center[1])[1] < BRIDGE_ROW
    ]
    if not angreifer:
        return None
    angreifer_kacheln = [_to_grid(a.center[0], a.center[1]) for a in angreifer]
    for gegner in gegnerische_einheiten(state):
        if not _zauber_toetet(card_name, gegner.label) or not _im_spielfeld(gegner):
            continue
        gpos = _to_grid(gegner.center[0], gegner.center[1])
        if any(_grid_distance(gpos, apos) <= _VERTEIDIGER_NAH for apos in angreifer_kacheln):
            return gegner
    return None


def zauber_ueberschuss(card_name: str, state: GameState | None) -> float:
    """What is left if this spell goes to its best target now?

    Best hit value (in elixir, see _einheitswert) minus card cost. Without a rewarding troop target the result is
    negative (-cost); the cheaper spell then stays the better one if it is played for another reason (stun, dying
    tower).

    If several spells were worth it, the tactics always took the CHEAPEST. Against five approaching barbarians that was
    the zap (gain ~2.0 at 2 elixir, nothing left) instead of the fireball (gain ~9.6 at 4 elixir, 5.6 left); the zap
    takes a quarter of their HP and all five walk on. Experts with a similar deck answer barbarians 25 % with the
    fireball; the zap is not among the most common answers (replay data).
    """
    kosten = config.CARD_COSTS.get(card_name, 4)
    if card_name not in SPELL_CARDS or state is None:
        return -float(kosten)
    best = _best_spell_target(card_name, state)
    ertrag = best[1] if best is not None else 0.0
    return float(ertrag) - kosten


def is_spell_worth_playing(card_name: str, state: GameState | None) -> bool:
    """Prevents the classic beginner mistake of casting a spell on a single cheap skeleton. Without a GameState
    (no troop detector) no restriction, otherwise the card could never be played.
    """
    if card_name not in SPELL_CARDS or state is None:
        return True

    # Finish: an enemy tower this spell destroys always justifies it, even without troops; CRBAB has no tower HP signal,
    # this is our own addition. choose_placement then aims at the tower. See _TURM_FINISH_ANTEIL.
    if _sterbender_gegnerturm(card_name, state) is not None:
        return True

    # Ported from CRBAB SpellAction: more precise than counting troops, because it also checks whether the troops stand
    # close enough together to be hit together.
    # A SPELL MUST AT LEAST PAY FOR ITSELF.
    #
    # The hit value is in ELIXIR (see _einheitswert), the same unit as the price. So the threshold is no arbitrary number
    # but the question that counts in the game: does the spell gain more than it costs?
    #
    #     fireball (4) on 3 archers         = 4.5  -> yes
    #     fireball (4) on one bat           = 0.4  -> no
    #     fireball (4) on a heavy tank      = 0.75 -> no (survives)
    #     zap (2) on 3 skeletons            = 1.0  -> no
    #     zap (2) on 5 bats                 = 2.0  -> yes
    kosten = config.CARD_COSTS.get(card_name, 4)
    schwelle = kosten * _MINDESTERTRAG

    # SAVE THE FIREBALL FOR THE WIN CONDITION.
    #
    # Cycle deck rule: always hold the fireball when sending in an attack. In this deck the fireball is not the answer to
    # anything but the companion of the win condition: it clears the defenders the enemy puts in front of it. Spending it
    # earlier on a mediocre target sends the win condition in alone.
    #
    # So: if the win condition is ready in hand and elixir is not enough for both, the spell target must be clearly better
    # than usual. A really rewarding target (big swarm, dying tower) still goes through; the checks above and below handle
    # that.
    zweite_haelfte = _feuerball_zweite_haelfte(card_name)
    if card_name in _SPARSAM_FUER_WINBEDINGUNG and not zweite_haelfte:
        hand = list(getattr(state, "hand", None) or [])
        elixir = getattr(state, "elixir", None)
        win = [n for n in hand if card_info(n).role == "win_condition"]
        if win and elixir is not None:
            zusammen = config.CARD_COSTS.get(card_name, 4) + min(
                config.CARD_COSTS.get(n, 4) for n in win)
            if elixir < zusammen:
                schwelle += _AUFSCHLAG_WENN_WINBEDINGUNG_WARTET

    best = _best_spell_target(card_name, state)
    if best is not None:
        ertrag = best[1]
        # If the spell also hits a tower, the gain may be smaller (tower damage is the only way to win). But it
        # does NOT replace the gain: otherwise a single bat at the tower would be enough again.
        if _trifft_auch_turm(card_name, best[0], state):
            faktor = _MIT_TURMTREFFER_ZWEITE_HAELFTE if zweite_haelfte else _MIT_TURMTREFFER
            if ertrag >= schwelle * faktor:
                return True
        if ertrag >= schwelle:
            return True

    # A single but very dangerous troop justifies the spell, BUT only if it kills it.
    #
    # `threat >= 4` alone made the bot throw a fireball on a heavy tank (threat level 4): an eighth of its HP for four
    # elixir, the classic beginner mistake.
    #
    # A spell against a SINGLE unit is only worth it if the unit is dead afterwards (see kartendaten.toetet_sicher).
    # Everything else needs several targets, and the threshold above handles that.
    if any(card_info(d.label).threat >= 4 and _zauber_toetet(card_name, d.label)
           for d in gegnerische_einheiten(state)):
        return True

    # THE ZAP ON THE TOWER WHILE THE WIN CONDITION IS AT IT.
    #
    # Standard move in a cycle deck, three effects for two elixir: small defenders in front of the win condition die, the
    # tower resets its attack animation, and the win condition gets one more hit. Without this rule the bot held the zap
    # back exactly when it is worth most: if the enemy puts NOTHING in front, there is no rewarding troop target and no
    # other condition fires.
    if card_name in BETAEUBENDE_ZAUBER and _eigener_angreifer_am_turm(state):
        return True

    # THE PROTECTION SPELL, ALREADY ON THE WAY TO THE TOWER.
    #
    # Like above, but without requiring closeness to the tower: a defender that wants to intercept our hog right
    # behind the bridge is as good a reason as one at the tower (see _verteidiger_gegen_angreifer).
    if card_name in _PUSH_SCHUTZ_ZAUBER and _verteidiger_gegen_angreifer(card_name, state) is not None:
        return True

    # Stun is a reason of its own (see BETAEUBUNG_LOHNT above). A zap on an inferno tower that is burning our
    # hog rider is right even if it hits and kills nothing else.
    if _betaeubungsziel(card_name, state) is not None:
        return True

    # Otherwise do NOT cast.
    #
    # A spell into nothing makes no sense. The function used to end with an expression that gave False on an empty board,
    # but the spell was still played once the elixir emergency brake in the loop picked it as an "affordable card" and
    # landed somewhere via choose_placement. A spell without a target is wasted elixir that is missing in the next attack.
    return False


# When was the last building placed? A cannon lives about 30 seconds; placing a second one meanwhile is
# almost always wasted.
_letztes_gebaeude: dict[str, float] = {}
_GEBAEUDE_SPERRE_SEKUNDEN = 20.0


def merke_gebaeude(card_name: str) -> None:
    """Call from the loop as soon as a building was actually placed."""
    if card_name in BUILDING_CARDS:
        _letztes_gebaeude[card_name] = time.time()


def is_building_worth_playing(card_name: str, state: GameState | None) -> bool:
    """Prevent unnecessary second buildings.

    The check used to run only on `state.own_troops`, i.e. on whether the detector currently sees the own building.
    Unreliable: the detector runs concurrently with one to two seconds of delay, mixes up own and enemy buildings by
    frame half, and may miss a half-covered building (0 to 2 holds over a whole session; the lock practically never
    fired).

    Own bookkeeping is more reliable: we know when we last placed a building. A building lives about 30 s; in the first
    20 there is no need for a second.
    """
    if card_name not in BUILDING_CARDS:
        return True

    zuletzt = _letztes_gebaeude.get(card_name)
    if zuletzt is not None and time.time() - zuletzt < _GEBAEUDE_SPERRE_SEKUNDEN:
        return False

    if state is None:
        return True
    return not any(d.label == card_name for d in state.own_troops)


def role_ist_winbedingung(card_name: str) -> bool:
    """Cards that lead the attack and cannot defend."""
    return card_info(card_name).role == "win_condition"


def _bedrohungen_sortiert(state: GameState) -> list:
    """Approaching enemy units, most dangerous first."""
    from . import taktik
    gefahr = taktik.bedrohungen(state)
    return sorted(gefahr, key=lambda d: -card_info(d.label).threat)


def _eigener_anfuehrer(state: GameState):
    """The own tank/win condition unit currently walking in front.

    Only answerable since side assignment via health bars (see seiten.py): an own hog rider in the enemy
    half used to count as enemy.
    """
    if not getattr(state, "seiten_bekannt", False):
        return None
    kandidaten = [d for d in state.eigene_einheiten
                  if card_info(d.label).role in ("win_condition", "tank", "mini_tank")]
    if not kandidaten:
        return None
    # the front one, i.e. the smallest y
    return min(kandidaten, key=lambda d: d.center[1])


def _push_row_for_role(card_name: str, anfuehrer_row: int | None = None) -> int:
    """Tank/mini tank leads in front (takes the damage), everything else (support/swarm/splash) follows BEHIND it, see
    choose_placement().

    "Behind" used to be a fixed row (lo+3 = 23), ignoring where the leader really stands. A tank starts at the very back
    on purpose (row 30, behind the own king tower) so elixir for the support regrows during its long walk; the support
    then landed seven rows AHEAD of it.

    Larger row = further back (toward the own tower). Support belongs on a LARGER row than the leader.
    """
    lo, hi = config.PLACEMENT_ROW_RANGE
    role = card_info(card_name).role
    if role in ("tank", "mini_tank", "win_condition"):
        return anfuehrer_row if anfuehrer_row is not None else lo
    if anfuehrer_row is None:
        return min(lo + 3, hi)
    # two rows behind the leader: close enough to follow, far enough not to stand in front of it
    return max(lo, min(anfuehrer_row + 2, hi))


def _lane_col(lane: str) -> int:
    """A column in the desired lane.

    The lane border used to be defined differently in two places ((lo+hi)//2 = column 8 here, GRID_COLS/2 = 9 in
    PushMemory._spur): a card placed on column 8 for the RIGHT lane booked itself as a LEFT push, and the next support
    went into the other lane. Both places now use the same border.

    The column of this lane's BRIDGE, not a random one: rolling between column 1 and 8 (or 9 and 16) made the arena edge
    one of eight possible answers and the centre line another, so a counter push or support landed only rarely in front
    of the tower it should walk at.
    """
    from . import platzierung
    spalten = sorted({platzierung._kachel(px, py)[0]
                      for slot, (px, py) in config.TOWER_SLOTS.items()
                      if slot.startswith("enemy") and not slot.endswith("king")})
    if len(spalten) >= 2:
        return spalten[0] if lane == "left" else spalten[-1]
    lo, hi = config.PLACEMENT_COL_RANGE
    mid = config.GRID_COLS // 2  # same limit as PushMemory._spur
    return random.randint(lo, mid - 1) if lane == "left" else random.randint(mid, hi)


def choose_placement(
    card_name: str, state: GameState | None, push_memory: PushMemory | None = None
) -> tuple[int, int]:
    kachel = _choose_placement(card_name, state, push_memory)
    if card_name in ROLLENDE_ZAUBER and kachel[1] < ROLL_ABWURF_REIHE:
        return kachel[0], ROLL_ABWURF_REIHE
    return kachel


def _choose_placement(
    card_name: str, state: GameState | None, push_memory: PushMemory | None = None
) -> tuple[int, int]:
    if state is None:
        return (
            random.randint(*config.PLACEMENT_COL_RANGE),
            random.randint(*config.PLACEMENT_ROW_RANGE),
        )

    if card_name in SPELL_CARDS:
        # A stun target beats pure hit value: the zap on the inferno tower is the right move even if three
        # skeletons elsewhere would give more "value".
        betaeubung = _betaeubungsziel(card_name, state)
        if betaeubung is not None:
            return _to_grid(betaeubung.center[0], betaeubung.center[1])

        # Hog at the tower: the zap belongs on the TOWER, not anywhere else. It takes the tower's shot and clears
        # what stands around small.
        if card_name in BETAEUBENDE_ZAUBER and _eigener_angreifer_am_turm(state):
            ziel = _turm_am_eigenen_angreifer(state)
            if ziel is not None:
                return ziel

        # Defender in front of the attacker, already on the way (see _verteidiger_gegen_angreifer): aim straight at
        # it, not at the biggest value elsewhere. Otherwise a bigger but uninvolved pile further back pulls the
        # spell away from the real target.
        if card_name in _PUSH_SCHUTZ_ZAUBER:
            verteidiger = _verteidiger_gegen_angreifer(card_name, state)
            if verteidiger is not None:
                return _to_grid(verteidiger.center[0], verteidiger.center[1])

        best = _best_spell_target(card_name, state)

        # A tower this spell destroys goes before any troop target; the crown decides the game (see _TURM_FINISH_ANTEIL). If
        # the best troop target also hits the tower, it stays: tower AND troops.
        sterbend = _sterbender_gegnerturm(card_name, state)
        if sterbend is not None:
            if best is not None and _im_wirkbereich(card_name, best[0], sterbend):
                return best[0]
            return sterbend

        if best is not None:
            return best[0]
        # No troops visible (or none close enough together) -> aim at the weaker tower instead of casting into nothing.
        #
        # PLACEMENT_ROW_RANGE[0] (row 20, the front edge of the OWN half, y=489) made the spell land at our own feet. Meant was
        # the enemy tower in row 3 (y=95). Spells may be cast anywhere; the placement range for troops does not apply.
        return _weaker_enemy_tower_lane(state), _GEGNERTURM_ROW

    if card_name in BUILDING_CARDS:
        # NEVER at the very back (directly at/behind the own tower, see module docstring), and not mid-row either.
        # Row per cycle deck guides: 4 tiles back from the bridge. Two tiles decide for a building whether it still pulls a fast
        # unit in time or whether it walks past.
        # SCORED instead of fixed: what matters is the distance to the own tower and the lane the attacker comes from, see
        # platzierung.bewerte_gebaeude.
        from . import platzierung
        angreifer = None
        gefahr = _bedrohungen_sortiert(state)
        if gefahr:
            angreifer = gefahr[0]
        kachel = platzierung.beste_kachel(card_name, state, "gebaeude", ziel=angreifer)
        if kachel is not None:
            return kachel
        lo, hi = config.VERTEIDIGUNG_ROW_MIN, config.PLACEMENT_ROW_RANGE[1]
        return (_threat_heavier_lane_col(state), max(lo, min(lo + 4, hi)))

    # A WIN CONDITION IS NEVER PLACED DEFENSIVELY.
    #
    # `choose_placement` does not know WHY a card is played; it only sees whether enemies are on the board and then switches
    # to defensive placement. As soon as any enemy was visible, the attacking win condition got a defensive position too
    # (in tower protection, in the attacker's lane, three rows behind the bridge); only a third of logged moves were at the
    # bridge.
    #
    # The win condition CANNOT defend (it only targets buildings, see taktik.waehle_verteidigung). If the tactics pick it,
    # it is always an attack.
    # WHICH LIST STANDS HERE DECIDES EVERYTHING.
    #
    # `state.enemy_troops` only means "stands in the UPPER half of the frame" (see state._is_own_side and
    # taktik.bedrohungen). An attacker that crossed the bridge, exactly the one to defend against, is in `own_troops`.
    #
    # The list was wrong twice: it fired when the enemy had only just placed something in HIS half (too early), and it was
    # empty once he really approached (too late); then the card fell through to cycle placement and landed in the corner
    # (about a quarter of all ranged unit moves on row 30, six tiles BEHIND the own towers).
    #
    # The scoring function was right all along (row 30 against an attacker at the bridge gets -42.3 points, it picks
    # (3,23)); it was just never asked.
    #
    # USED IS taktik.bedrohungen(), NOT simply "all enemies".
    #
    # `gegnerische_einheiten` covers both halves: every enemy unit anywhere would trigger defensive placement, also one the
    # enemy is building up at the back, and the own attack would be suppressed as soon as the enemy has anything on the
    # board.
    #
    # `bedrohungen()` is exactly the approach strip between bridge and own towers, the same list the TACTICS use to decide
    # that a move is a defence. Placement and selection look at the same thing.
    from . import taktik  # imported late: avoids an import cycle
    angreifer = taktik.bedrohungen(state)
    if angreifer and role_ist_winbedingung(card_name):
        pass  # on to the attack placement below
    elif angreifer:
        # Defence first, but not just intercept the nearest troop: the MOST DANGEROUS one (see card_knowledge.py).
        # A hog rider running at the tower is more urgent than a single skeleton next to it, even if the skeleton
        # is closer to our base line.
        # SCORED instead of a fixed block row. The old way had two fixed answers: ranged units at range distance,
        # everything else on block row 22. That ignores where the own tower is, how many enemies stand together and
        # whether the unit faces the attacker at all or lands behind it.
        #
        # platzierung.bewerte_verteidigung weighs exactly these reasons, per card, in every situation.
        from . import platzierung
        candidates = [(d.label, d.center) for d in angreifer]
        threat = threat_priority(candidates)
        target = next(d for d in angreifer if d.center == threat[1])
        kachel = platzierung.beste_kachel(card_name, state, "verteidigen", ziel=target)
        if kachel is not None:
            return kachel

        col, target_row = _to_grid(target.center[0], target.center[1])
        col = max(config.PLACEMENT_COL_RANGE[0], min(col, config.PLACEMENT_COL_RANGE[1]))
        ranged_row = _ranged_defense_row(card_name, target_row)
        row = ranged_row if ranged_row is not None else max(
            config.VERTEIDIGUNG_ROW_MIN, min(_MID_BLOCK_ROW, config.PLACEMENT_ROW_RANGE[1])
        )
        return col, row

    # no threat visible -> play offensively
    active_lane = push_memory.active_lane() if push_memory is not None else None

    # Ported from CRBAB Giant/BridgeAction: commit a tank/mini tank/win condition card straight to the bridge toward the
    # weaker enemy tower instead of parking it somewhere in the own field: a real full push. Only if no own push is active
    # (otherwise "follow up on the push" below has priority).
    # The threshold is tied to the real card cost (+2 buffer so some elixir is left after the push) instead of a fixed high
    # value (9.0): a 5-cost tank pushes from 7 elixir.
    role = card_info(card_name).role
    push_threshold = config.CARD_COSTS.get(card_name, 5) + _PUSH_ELIXIR_BUFFER

    # Just defended? Then the elixir threshold does NOT apply.
    #
    # It is meant to prevent starting a push empty-handed. In a counter push it is the other way round: the own
    # defenders already stand paid on the field, and the opponent just spent elixir on the failed attack. NOW is
    # the moment; three seconds later the defenders are dead and the advantage is gone. (The tactics see it
    # the same way, see taktik.waehle_angriff.)
    konter = push_memory.konter_spur() if push_memory is not None else None

    # The elixir threshold does NOT apply to the win condition.
    #
    # The tactics play the win condition from 4.5 elixir (buffer 0.5 so it is spammed). Placement had its own threshold
    # (cost + 2 = 6.0); between 4.5 and 6.0 the tactics said "play it" and placement fell through to the last branch, which
    # puts cycle cards behind the own king tower (two of six landed on row 30).
    #
    # Two modules with the same decision and different thresholds are always a bug. If the tactics pick the win condition,
    # it is an attack; placement does not check that again.
    # Same class for a fast leader: the tactics send it from 7 elixir, the threshold here was cost + 2 = 8, and in between
    # it fell into the cycle branch behind the king tower (45 of 78 leader moves on row 27 or further back). A FAST leader
    # belongs at the bridge like the win condition; at the back it loses the speed it is in the deck for.
    schneller_anfuehrer = (role in ("tank", "mini_tank")
                           and (card_info(card_name).speed or 1.0) >= 1.2
                           and config.CARD_COSTS.get(card_name, 0) >= 4)
    if (
        active_lane is None
        and role in ("tank", "mini_tank", "win_condition")
        and (role == "win_condition"
             or schneller_anfuehrer
             or state.elixir >= push_threshold
             or konter is not None)
    ):
        # WHERE the push starts depends on the card's speed: a fast win condition straight at the bridge, a slow tank behind
        # the king tower so a big push with support can follow.
        #
        # That follows from walking time. A fast unit should run through before the enemy can answer; every second earlier at
        # the tower counts. A slow tank placed at the back needs ~10 s to the bridge, exactly the time in which elixir for the
        # support behind it regrows. Placed at the bridge it stands alone and gets cleared on its own.
        from . import platzierung

        # Counter push beats "weaker tower": after a defence the own defenders stand in THIS lane and follow as support.
        # Leaving them and starting fresh on the other side wastes exactly the advantage just paid for.
        # PRIORITY:
        #
        # 1. An almost dead tower beats everything. That is a crown.
        # 2. Otherwise: do not walk into the enemy push.
        abschluss = turm_zum_abschluss(state)
        if abschluss is not None:
            zielspalte = abschluss
        else:
            wunsch = (_lane_col(konter) if konter is not None
                      else _weaker_enemy_tower_lane(state))
            zielspalte = _freiere_spur(state, wunsch)

        # 3. A building targeter NEVER goes into the lane with the enemy building. This is down here because it is
        #    the strongest of the three rules: against a cannon the hog rider never reaches the tower, however weak
        #    it is.
        if card_info(card_name).targets_buildings_only:
            frei = spur_ohne_gebaeude(state, zielspalte)
            if frei is not None:
                zielspalte = frei

        # 4. A WIN CONDITION BELONGS AT THE BRIDGE, IN A LANE.
        #
        # It only makes sense at the bridge, unless going for 3 crowns.
        #
        # Over 1230 moves: 82.5 % were correctly on the outer lanes, 17.5 % in the middle. In the middle of the bridge it walks at
        # the king tower and stands between both crown towers, shot by both. Only right when both side towers have fallen,
        # because then the king tower IS the target.
        if role_ist_winbedingung(card_name) and not _geht_auf_koenigsturm(state):
            zielspalte = _bruecken_spalte(state, zielspalte)

        # The ROW no longer comes from a fixed preset but from scoring: card speed, distance to enemy troops,
        # closeness to the target lane. A fast attacker usually lands in front, a slow one at the back, but only
        # USUALLY, not blindly.
        kachel = platzierung.beste_kachel(card_name, state, "angreifen",
                                          zielspalte=zielspalte)
        if kachel is not None:
            return kachel

        schnell = (card_info(card_name).speed or 1.0) >= 1.2
        return zielspalte, (BRIDGE_ROW if schnell else config.PLACEMENT_ROW_RANGE[1])

    # A win condition is NEVER support. It leads even while a push is running, otherwise it lands behind the leader instead
    # of at the bridge.
    if active_lane is not None and role == "win_condition":
        from . import platzierung
        abschluss = turm_zum_abschluss(state)
        zielspalte = abschluss if abschluss is not None else _freiere_spur(
            state, _lane_col(active_lane))
        kachel = platzierung.beste_kachel(card_name, state, "angreifen",
                                          zielspalte=zielspalte)
        if kachel is not None:
            return kachel

    if active_lane is not None:
        # Role-aware follow-up instead of always the same spot: a tank (giant etc.) should lead at the FRONT, a
        # support/swarm card follow behind; otherwise the musketeer walks in front of the giant and gets shot first.
        # If we actually SEE the own leader (possible since side assignment via health bars), place behind it, not
        # behind the row remembered eight seconds ago.
        from . import platzierung
        anfuehrer = _eigener_anfuehrer(state)
        zielspalte = _lane_col(active_lane)
        if anfuehrer is not None:
            zielspalte = _to_grid(*anfuehrer.center)[0]
        kachel = platzierung.beste_kachel(card_name, state, "angreifen",
                                          zielspalte=zielspalte,
                                          anfuehrer=anfuehrer,
                                          nach_vorn=push_memory.anfuehrer_schnell())
        if kachel is not None:
            return kachel
        return (_lane_col(active_lane),
                _push_row_for_role(card_name, push_memory.push_row()
                                   if push_memory is not None else None))

    # Rest: a cheap cycle card without a threat and without a running push.
    #
    # This used to be a RANDOM row, so a cycle card landed at the bridge where it dies alone, or at the back.
    # The cycle card should only turn the hand without wasting elixir; it belongs at the back, where it survives
    # and can join a push later.
    return _weaker_enemy_tower_lane(state), config.PLACEMENT_ROW_RANGE[1]
