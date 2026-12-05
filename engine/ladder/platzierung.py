"""WHERE a card belongs: scored, not prescribed.

THE PROBLEM WITH THE OLD WAY
----------------------------
Placement had fixed rules: fast attackers always on the bridge row, slow ones always behind the king tower,
defenders always on the block row, buildings always four tiles behind the defence line. The column was random within
a half.

The same card belongs in very different places depending on the situation: a ranged unit behind the tank during a
push, in tower protection when something attacks, at range distance to the bridge when an enemy ranged unit stands
there. A fixed row cannot express that.

THE NEW WAY
-----------
Every allowed tile is scored and the best is taken. The score consists of reasons that can be named and checked one
by one: no learned weights, but game rules:

  Defence
    + in protection of the own tower (the tower helps)
    + on the path of the threat, not behind it
    + ranged units at their range, not in melee
    - in the splash of other enemies
    - so close to the edge that the unit reaches nothing

  Attack
    + close to the target tower (fast cards)
    + far back (slow cards that build elixir while walking)
    - in front of enemy troops (dodge into the other lane)
"""

from __future__ import annotations

import math

from . import config
from .card_knowledge import info as card_info

# roles that may lead a push - same list as taktik.PUSH_ROLLEN, here without an import cycle
_PUSH_ANFUEHRER = {"win_condition", "tank", "mini_tank"}

# Range of a princess tower in tiles. Defending inside it gets the tower damage for free, the most
# important single principle of defence.
TURM_REICHWEITE = 7.5

# How far a splash card spreads. Standing closer to an enemy group catches everything at once.
SPLASH_ABSTAND = 2.0


def _kachel(x: float, y: float) -> tuple[int, int]:
    ax1, ay1, ax2, ay2 = config.ARENA_ROI
    col = int((x - ax1) / (ax2 - ax1) * config.GRID_COLS)
    row = int((y - ay1) / (ay2 - ay1) * config.GRID_ROWS)
    return max(0, min(col, config.GRID_COLS - 1)), max(0, min(row, config.GRID_ROWS - 1))


def _abstand(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _reichweite(kartenname: str) -> float:
    """Attack range in tiles, from the card database."""
    try:
        from . import kartendaten
        k = kartendaten.karte(kartenname) or {}
        mt = k.get("reichweite_mt")
        if mt:
            return max(1.0, mt / 1000.0)
    except Exception:  # noqa: BLE001
        pass
    return 1.2   # Nahkampf


def _eigene_tuerme(state) -> list[tuple[float, float]]:
    tuerme = []
    for slot, (px, py) in config.TOWER_SLOTS.items():
        if not slot.startswith("own") or slot.endswith("king"):
            continue
        if state.tower_hp.get(slot, 1.0) <= 0.02:
            continue
        tuerme.append(_kachel(px, py))
    return tuerme


def erlaubte_kacheln(verteidigung: bool, vorn_erlaubt: bool = False):
    """Tiles that may be placed on.

    `vorn_erlaubt`: a cheap distraction may go up to the bridge (see _zieht). The VERTEIDIGUNG_ROW_MIN lock is
    meant for units that must stand under tower cover, not for one-elixir skeletons whose whole purpose is to
    pick up the attacker BEFORE it reaches the tower.
    """
    lo = (config.VERTEIDIGUNG_ROW_MIN if verteidigung and not vorn_erlaubt
          else config.PLACEMENT_ROW_RANGE[0])
    hi = config.PLACEMENT_ROW_RANGE[1]
    c_lo, c_hi = config.PLACEMENT_COL_RANGE
    for reihe in range(lo, hi + 1):
        for spalte in range(c_lo, c_hi + 1):
            yield spalte, reihe


def bewerte_verteidigung(kartenname: str, kachel, state, ziel) -> float:
    """How good is this tile to defend against `ziel`?

    `ziel` is the most dangerous enemy unit (detection).
    """
    punkte = 0.0
    zielkachel = _kachel(*ziel.center)
    eigene = card_info(kartenname)

    # 1. TOWER PROTECTION, at the RIGHT tower.
    #
    #    Fighting in range of the own tower means fighting two against one. The most important principle.
    #
    #    Distance is measured to the tower the ATTACKER threatens, not to the nearest one. A distance without direction
    #    once put a ranged unit at max range next to the wrong tower: it hardly hit, got no cover, and the threatened
    #    tower fell.
    #
    #    NOT WHEN DISTRACTING. A distraction unit should pick up the attacker where it is, not stand in tower protection
    #    itself. With the bonus skeletons landed right at the tower against every attacker; experts place them near the
    #    bridge (row 17 in the replay data).
    zieht = _zieht(kartenname, ziel)
    tuerme = _eigene_tuerme(state)

    # RANGED UNITS BETWEEN THE TOWERS, NOT ON THE TOWER TILE.
    #
    # The near rule below ("the closer to the threatened tower, the better") put ranged units 85-95 % of the time on
    # the princess tower tiles themselves. Experts place them 47-71 % CENTRED on rows 23-24 (replay data): there BOTH
    # towers cover them, and whoever attacks them walks across the fire of both.
    #
    # So for a ranged unit every tower that covers it counts.
    #
    # Exception: against a slow building-targeting tank experts stand 65 % in ITS lane: it only walks at the tower anyway,
    # and behind it the ranged unit shoots it longest.
    ziel_info = card_info(ziel.label)
    zwischen_den_tuermen = (_reichweite(kartenname) >= 4.0
                            and not (ziel_info.targets_buildings_only
                                     and ziel_info.role == "tank"))
    if tuerme and not zieht and zwischen_den_tuermen:
        gedeckt = [t for t in tuerme if _abstand(kachel, t) <= TURM_REICHWEITE]
        if gedeckt:
            punkte += 15.0 * len(gedeckt)
        else:
            punkte -= 12.0 * (min(_abstand(kachel, t) for t in tuerme) - TURM_REICHWEITE)
        # Between the towers, but on the SIDE OF THE ATTACK and not behind the tower line. Both towers still cover
        # row 28 and column 9, which put the musketeer on (9,28) against a mini P.E.K.K.A on the left. Strong
        # players stand on rows 23-24, slightly toward the attack side (IL_Replay).
        if (kachel[0] < config.GRID_COLS / 2) != (zielkachel[0] < config.GRID_COLS / 2):
            punkte -= 10.0
        turmreihe = min(t[1] for t in tuerme)
        if kachel[1] > turmreihe:
            punkte -= 6.0 * (kachel[1] - turmreihe)
    elif tuerme and not zieht:
        bedrohter = min(tuerme, key=lambda t: _abstand(zielkachel, t))
        naechster = _abstand(kachel, bedrohter)
        if naechster <= TURM_REICHWEITE:
            punkte += 30.0 * (1.0 - naechster / TURM_REICHWEITE)
        else:
            punkte -= 12.0 * (naechster - TURM_REICHWEITE)

    # 2. INTERCEPT instead of chasing. The unit should face the attacker, between it and our tower, not behind
    #    it. Larger row means further back.
    if kachel[1] > zielkachel[1]:
        punkte += 8.0
    else:
        punkte -= 15.0  # placed behind the attacker: it walks away

    # DISTRACT OR BLOCK? Two different intentions that need opposite placements.
    #
    # BLOCK: right in front so the attacker stops.
    # DISTRACT: offset to the side so it TURNS and walks across.
    #
    # With both in the same score the range penalty below (-8 per tile) crushed the pull wish (-3 per tile) and
    # skeletons kept landing right in front of the attacker.
    #
    # So the two branches now exclude each other.
    # (`zieht` is decided above before tower protection, see _zieht.)

    # 3. DISTANCE to match the range. A musketeer belongs six tiles away, a knight right in front. Both are
    #    rewarded when it fits the card.
    reich = _reichweite(kartenname)
    entfernung = _abstand(kachel, zielkachel)
    # ASYMMETRIC, and that matters: abs(distance - range) punished "too close" and "too far" the same, so a range-6 unit
    # defended a left-side attacker from the right tower (nine tiles is closer to 6 than one and a half).
    #
    # The cases are not equally bad: too close means the unit shoots at once but stands unprotected. Too far means it does
    # not shoot at all: it has to walk first while the attacker reaches the tower.
    if not zieht:
        if entfernung > reich:
            punkte -= 8.0 * (entfernung - reich)
        else:
            punkte -= 2.0 * (reich - entfernung)

    # 4. NOT INTO THE GROUP. If the enemy stands with several units, a unit in the middle catches every splash.
    if getattr(state, "seiten_bekannt", False):
        andere = [d for d in state.gegner_einheiten if d is not ziel]
    else:
        andere = [d for d in state.enemy_troops if d is not ziel]
    nah = sum(1 for d in andere if _abstand(kachel, _kachel(*d.center)) < SPLASH_ABSTAND)
    punkte -= 6.0 * nah

    # 5. Swarms may get closer than ranged units: they should surround, not shoot. Not when distracting: there
    #    the sideways offset is the whole point.
    if not zieht and eigene.role == "swarm" and entfernung < 2.0:
        punkte += 4.0

    # 6. PULL INSTEAD OF ONLY BLOCKING.
    #
    #    From common cycle-deck guides: a cheap distraction placed in the centre, one tile toward the opposite lane, makes
    #    melee tanks and support troops turn and follow it across the arena while BOTH princess towers shoot them.
    #
    #    Core idea: a melee unit attacks what is closest. Placing the distraction toward the MIDDLE makes the attacker turn
    #    and walk across, and on that way both towers hit it instead of one.
    #
    #    Cheap swarms work as well: they die fast, which does not matter; you pay for the time and the detour, not for the
    #    damage.
    #
    #    Only against MELEE units (a ranged unit does not follow, it keeps shooting) and only against single-target
    #    attackers (splash kills the swarm before it pulls).
    if zieht:
        # as far toward the centre line as possible without leaving the attacker's sight range
        mitte = sum(t[0] for t in tuerme) / len(tuerme) if tuerme else zielkachel[0]
        versatz = mitte - zielkachel[0]
        if abs(versatz) > _ZIEH_MAX_KACHELN:
            versatz = _ZIEH_MAX_KACHELN * (1.0 if versatz > 0 else -1.0)
        wunsch = zielkachel[0] + versatz
        # weighted strongly: when distracting this is the main reason, not an extra. The distraction should stand
        # SIDEWAYS, not in front.
        punkte -= 9.0 * abs(kachel[0] - wunsch)
        # and close enough to the attacker that it notices
        if entfernung > _ZIEH_MAX_KACHELN + 2.0:
            punkte -= 6.0 * (entfernung - _ZIEH_MAX_KACHELN - 2.0)
        # AT ITS HEIGHT, one row in front. Without the tower protection bonus the row needs its own target. Experts place
        # skeletons where the attacker is just leaving the bridge (replay data: median row 17-18, about three seconds after it
        # was deployed), so where it is NOW, not where it will be in five seconds.
        punkte -= 4.0 * abs(kachel[1] - (zielkachel[1] + 1))

    return punkte


def bewerte_angriff(kartenname: str, kachel, state, zielspalte: int,
                    anfuehrer=None, nach_vorn: bool = False) -> float:
    """How good is this tile for an attack toward `zielspalte`?"""
    punkte = 0.0
    eigene = card_info(kartenname)
    schnell = (eigene.speed or 1.0) >= 1.2

    # 1. into the right lane
    punkte -= 4.0 * abs(kachel[0] - zielspalte)

    # 2. Speed decides depth.
    #    Fast cards should be through before the opponent answers, so as far forward as allowed. Slow ones
    #    should let elixir build up on the way, so far back.
    vorn, hinten = config.PLACEMENT_ROW_RANGE
    if eigene.role == "win_condition" and schnell:
        # THE WIN CONDITION BELONGS AT THE BRIDGE.
        #
        # Measured from logged tiles: the win condition landed on row 17 in only 4 of 12 cases, six times on row 20 and TWICE
        # on row 30, behind the own king tower. From there it walks half the board and dies before it arrives.
        #
        # Cause: a penalty of only 5 points per row, outvoted by the "enemy troops nearby" malus (up to 20 points). That is the
        # wrong answer: you dodge enemies into the other LANE, not backwards. Lane choice already does that
        # (placement._freiere_spur).
        punkte -= 30.0 * (kachel[1] - vorn)
    elif schnell and anfuehrer is None and eigene.role in _PUSH_ANFUEHRER:
        # THE SAME HOLDS FOR EVERY FAST PUSH LEADER.
        #
        # 68 % of one fast unit landed on row 30 (the rearmost own row) and led a push from there: thirteen rows alone, and the
        # enemy has fifteen seconds to build an answer. Same error as above: the 5 points per row were outvoted by the
        # "enemy troops nearby" malus. Dodge into the other LANE, not backwards.
        #
        # Fast units exist for instant pressure at the bridge; placed at the back they become an expensive, slow card.
        punkte -= 30.0 * (kachel[1] - vorn)
    elif schnell or nach_vorn:
        # `nach_vorn`: follow up behind a fast leader. A slow card otherwise belongs at the back so it builds elixir while
        # walking, but behind a leader that reaches the tower in three seconds it would never arrive.
        punkte -= 5.0 * (kachel[1] - vorn)
    else:
        punkte -= 5.0 * (hinten - kachel[1])

    # 3. do not walk into enemy troops
    if getattr(state, "seiten_bekannt", False):
        gegner = state.gegner_einheiten
    else:
        gegner = state.enemy_troops
    # For the win condition this penalty is weaker: it should not back off from enemies but go into the free
    # lane, which placement._freiere_spur already picks.
    ausweichgewicht = 1.5 if eigene.role == "win_condition" else 5.0
    for d in gegner:
        abstand = _abstand(kachel, _kachel(*d.center))
        if abstand < 4.0:
            punkte -= ausweichgewicht * (4.0 - abstand)

    # 4. behind the own leader, if one is walking
    if anfuehrer is not None:
        af = _kachel(*anfuehrer.center)
        # behind means: larger row
        if kachel[1] >= af[1]:
            punkte += 10.0 - 2.0 * abs(kachel[1] - af[1] - 2)
        else:
            punkte -= 12.0
        punkte -= 3.0 * abs(kachel[0] - af[0])

    return punkte


# Where a defensive building belongs: three rows in front of the own tower line, centred.
#
# River on row 17, own towers on row 24; three in front is row 21, which is also four from the river.
# The column is the middle between both towers (column 8), see the reasoning in bewerte_gebaeude.
_GEBAEUDE_REIHEN_VOR_TURM = 3


# How far toward the centre a distraction may be pulled.
#
# Guides recommend placing a cheap distraction between the two crown towers so a melee attacker turns away
# from the tower. So as far toward the middle as possible: there the attacker walks across and both towers
# shoot.
#
# The limit is SIGHT RANGE. An attacker only switches target if it notices the distraction at all. If it is
# further away, the attacker keeps walking to the tower and the skeletons are wasted.
#
# Most ground troops see about 5.5 tiles. 4.5 keeps a safety margin: far enough for a real detour, close
# enough for a sure switch.
#
# A single tile of offset was too timid: the attacker barely turns and still reaches the tower.
_ZIEH_MAX_KACHELN = 4.5

# Who follows a distraction at all?
#
# Only melee units. A ranged unit stays and keeps shooting; for it the skeleton is no detour, just another target.
# Up to which range a unit counts as melee.
#
# 1500 made a classic melee unit (range 1600) count as ranged. On the real values 2000 separates cleanly:
#     melee   700-1600
#     ranged  5000-6500
# There is a gap from 1600 to 5000.
_NAHKAMPF_REICHWEITE_MT = 2000


# Roles whose carriers attack in melee: the fallback when the card database does not know the unit.
#
# 30 of 155 detector classes have no database entry even after the name mapping. For them the role is the best
# available information: mini tanks and tanks hit, ranged units do not.
#
# "support" and "splash" stay out on purpose. Better to miss a melee unit than to try to pull a ranged one: it does not
# follow and the skeletons would be wasted.
_NAHKAMPF_ROLLEN = {"mini_tank", "tank", "swarm", "win_condition"}


def _ist_nahkaempfer(label) -> bool:
    """Does this unit attack in melee?"""
    if not label:
        return False
    try:
        from . import kartendaten
        k = kartendaten.karte(label) or {}
        reich = k.get("reichweite_mt")
        if reich is not None:
            return reich <= _NAHKAMPF_REICHWEITE_MT
    except Exception:  # noqa: BLE001 -- database missing: then by role
        pass
    return card_info(label).role in _NAHKAMPF_ROLLEN


def _kosten_grob(name) -> int:
    return config.CARD_COSTS.get(name, 5)


def bewerte_gebaeude(kartenname: str, kachel, state, ziel) -> float:
    """A defensive building pulls attackers out of their lane.

    IT MUST STAND IN FRONT OF THE TOWER LINE, NOT BEHIND IT.

    Behind the princess towers (row 26, towers on 24, king tower on 27) it is useless: an attacker walking at the
    princess tower reaches it BEFORE the building pulls it, so the building only starts shooting when the attacker
    is already at the tower.

    Scoring the DISTANCE to the tower was the error: distance is symmetric, four tiles behind counted as much as four
    in front.

    Right: two to three tiles IN FRONT of the tower line, as central as possible. From there the building pulls from
    both lanes and still stands in protection of the own towers.
    """
    punkte = 0.0
    # The FIXED position of the towers, not the detected one.
    #
    # _eigene_tuerme(state) drops towers read at <= 0.02 health. Tower detection kept reporting false zeros (see
    # config.TOWER_TOT_NUR_UNTER), and then the "middle" between the towers lay on the ONE remaining tower: 337 of 1312
    # building placements (26 %) were on column 3 or 13 instead of 8, every time a tower was read as dead.
    #
    # The middle of the board does not depend on what detection sees right now.
    tuerme = [_kachel(px, py) for slot, (px, py) in config.TOWER_SLOTS.items()
              if slot.startswith("own") and not slot.endswith("king")]
    if not tuerme:
        return punkte

    # Which row is the own tower line on?
    turmreihe = min(t[1] for t in tuerme)

    # 1. NEVER BEHIND. Larger row means further back.
    if kachel[1] > turmreihe:
        punkte -= 25.0 * (kachel[1] - turmreihe)

    # 2. THE 4-3 POSITION.
    #
    #    From common cycle-deck guides: place the defensive building 4 tiles from the river and 3 from the centre; this
    #    pulls building-targeting tanks toward the centre while a ranged unit cleans up from behind.
    #
    #    On this grid:
    #
    #        river/bridge    row 17
    #        own towers      row 24
    #        centre line     column 8   (towers on 3 and 13)
    #
    #    4 tiles from the river is row 21, which is also 3 tiles in front of the tower line. Both phrasings mean the same
    #    tile, which confirms the reading.
    #
    #    Why the 3 columns matter: centred, the building pulls from both lanes but NOT FAR ENOUGH. Placed on the attack
    #    side it pulls the tank across the board while BOTH princess towers shoot it.
    punkte -= 7.0 * abs(kachel[1] - (turmreihe - _GEBAEUDE_REIHEN_VOR_TURM))

    # 3. INTO THE MIDDLE.
    #
    #    Offset toward the attack side ("4-3") landed the building on columns 5, 6 and 11 and did not hold up in play.
    #    Centred is the more robust choice: it pulls from BOTH lanes. The offset assumes the attack side is detected
    #    correctly, and for a bot reading the board from single frames that is a bet. A misplaced building pulls nothing.
    #
    #    The row stays 3 in front of the tower line (row 21): far enough forward to pull, far enough back to stand in
    #    tower protection.
    mitte = sum(t[0] for t in tuerme) / len(tuerme)
    punkte -= 4.0 * abs(kachel[0] - mitte)

    return punkte


def _zieht(kartenname: str, ziel) -> bool:
    """Should this card DISTRACT the attacker instead of blocking it?

    Only a cheap swarm against a melee unit that also attacks TROOPS. The reasoning of the pull rule is in
    bewerte_verteidigung, rule 6.

    Building-targeting units are excluded: they hit in melee but only attack buildings and walk past skeletons.
    Experts place skeletons IN their lane in front of the tower, only 20 % centred (replay data).
    """
    if ziel is None:
        return False
    eigene = card_info(kartenname)
    # A building-targeting tank also pulls. It only attacks buildings itself, but a melee unit attacks IT, and that is
    # what distracting is about. Experts place it 67 % centred at the bridge against fast melee units, most common tile
    # (9,17) (replay data).
    ablenkkoerper = (eigene.role == "swarm"
                     or (eigene.targets_buildings_only and eigene.role != "win_condition"))
    return (ablenkkoerper
            and _kosten_grob(kartenname) <= 2
            and _ist_nahkaempfer(ziel.label)
            and not card_info(ziel.label).targets_buildings_only)


def beste_kachel(kartenname: str, state, absicht: str, ziel=None,
                 zielspalte: int | None = None, anfuehrer=None,
                 nach_vorn: bool = False):
    """Best allowed tile for this card in this situation.

    `absicht`: 'verteidigen' | 'angreifen' | 'gebaeude'
    `nach_vorn`: follow up behind a fast leader (see bewerte_angriff).
    """
    verteidigung = absicht in ("verteidigen", "gebaeude")
    bester, bestwert = None, None
    vorn_erlaubt = absicht == "verteidigen" and _zieht(kartenname, ziel)
    for kachel in erlaubte_kacheln(verteidigung, vorn_erlaubt):
        if absicht == "verteidigen":
            wert = bewerte_verteidigung(kartenname, kachel, state, ziel)
        elif absicht == "gebaeude":
            wert = bewerte_gebaeude(kartenname, kachel, state, ziel)
        else:
            wert = bewerte_angriff(kartenname, kachel, state,
                                   zielspalte if zielspalte is not None
                                   else config.GRID_COLS // 2, anfuehrer,
                                   nach_vorn)
        if bestwert is None or wert > bestwert:
            bester, bestwert = kachel, wert
    return bester
