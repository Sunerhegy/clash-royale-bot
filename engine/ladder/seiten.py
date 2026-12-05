"""Who owns a detected unit?

THE PROBLEM
-----------
The project used to answer this by frame half: top is the enemy, bottom is ours (see state._is_own_side). That was
the root of several costly bugs: the bot defended against its own attackers, and spell targeting only looked at
the top half and practically never cast a fireball (26 casts in 8937 moves).

WHY NOT THE WALKING DIRECTION
-----------------------------
Knockback by spells pushes enemies up, and own troops walk down as soon as their target is behind them. A
structure built on that signal would be wrong.

WHAT INSTEAD
------------
Four features, from most to least reliable. The first that applies decides.

1. THE HEALTH BAR. The game colours it blue for own and red for enemy units; a human reads nothing else. The
   detector already finds the bars as objects ('bar', 'tower-bar', 'king-tower-bar'); only their colour had to be
   evaluated. On a live frame all six bars separate clearly:

       tower bars top      red 27 %, blue  0 %  -> enemy
       tower bars bottom   blue 19 %, red  0 %  -> own
       two bars at y=453/481 (OUR half)   red -> enemy
       two bars at y=704/710              blue -> own

   The two red ones in our half are exactly the case the half rule gets wrong.

2. OUR DECK. We play eight fixed cards. Anything else can only come from the enemy.

3. OUR OWN BOOKKEEPING. What we placed in the last seconds is known (see taktik.merke_eigenen_zug).

4. Only if none of this applies: the frame half as before.
"""

from __future__ import annotations

import cv2
import numpy as np

# how far above the unit its bar may sit (pixels)
_BALKEN_ABSTAND = 30

# how far the bar centre may deviate sideways from the unit
_BALKEN_VERSATZ = 40

# ratio from which a colour counts as clear
_FARB_VORSPRUNG = 1.5

# minimum share of strong colour pixels for a bar to count at all; otherwise random background would
# influence the decision
_MINDESTANTEIL = 0.04

BALKEN_LABELS = {"bar", "tower-bar", "king-tower-bar", "dagger-duchess-tower-bar",
                 "skeleton-king-bar"}

# EXPERIMENT "fluss" (config.SEITEN_VERSUCH, switched per match): the bot defended against its OWN unit just
# behind the bridge. Three causes found offline:
#   1. Without a bar the frame half at y=480 (FRAME_HEIGHT/2) decided. The river is at y=385 (row 16, config.py),
#      so rows 17-19 of OUR half counted as "top" = enemy. Own troops at full health show no bar; after the 8 s
#      own-move memory they turned into enemies there.
#   2. A red bar overlapping the top edge of the unit by more than 6 px was dropped (enemy unit -> "own").
#   3. The level badge ('bar-level', red for the enemy even at full health) was not evaluated.
SEITEN_ARM = "alt"
FLUSS_Y = 385
_UEBERLAPP_ALT = 6
_UEBERLAPP_FLUSS = 16

# EXPERIMENT "EigenOben" (config.EIGEN_OBEN_VERSUCH, switched every 8 matches): own attackers in the ENEMY half
# show no bar at full health. After the 8 s own-move memory they counted as enemies: the enemy tracker subtracted
# their cost from the enemy elixir and added them to the enemy deck (enemy_tracker.update). Measured: 0.9-1.6 such
# fake moves per match (2.6-5.3 elixir), peak at 8-12 s when the memory expires; 84 of 354 "enemy cannot answer"
# decisions came at most 20 s after such a fake move.
# Arm "30s": above the river the own-move memory lasts 30 s. In our half it stays 8 s: a missed enemy card there
# is dangerous, in the enemy half it only costs a less exact estimate.
EIGEN_OBEN_ARM = "30s"  # decided, see config.EIGEN_OBEN_VERSUCH
EIGEN_OBEN_SEKUNDEN = 30.0

# Below this the card bar starts; what is detected there is not on the board.
# At 780 detections from the bottom edge (card preview, emote button) slipped through and counted as enemy because
# they are not in our deck. The own king tower sits at y=661; everything below 760 is off the board.
UNTERE_ARENAKANTE = 760


def balkenfarbe(frame: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> str | None:
    """'eigen' (blue), 'gegner' (red) or None (not clear)."""
    xa, ya = max(0, int(x1)), max(0, int(y1))
    xb, yb = min(frame.shape[1], int(x2)), min(frame.shape[0], int(y2))
    if xb <= xa or yb <= ya:
        return None

    hsv = cv2.cvtColor(frame[ya:yb, xa:xb], cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    kraeftig = (s > 110) & (v > 70)
    blau = int(((h > 95) & (h < 135) & kraeftig).sum())
    rot = int((((h < 12) | (h > 168)) & kraeftig).sum())

    flaeche = (yb - ya) * (xb - xa)
    if flaeche == 0 or max(blau, rot) < flaeche * _MINDESTANTEIL:
        return None
    if blau > rot * _FARB_VORSPRUNG:
        return "eigen"
    if rot > blau * _FARB_VORSPRUNG:
        return "gegner"
    return None


def _balken_zu_einheit(einheit, balken: list, ueberlapp: int = _UEBERLAPP_ALT) -> str | None:
    """Finds the bar that belongs to this unit.

    The bar sits directly ABOVE the unit and is about as wide. The nearest one meeting both is chosen.
    `ueberlapp`: how far the bar may reach into the box (pixels).
    """
    ex = (einheit.x1 + einheit.x2) / 2
    bester, bester_abstand = None, None
    for b, seite in balken:
        if seite is None:
            continue
        abstand = einheit.y1 - b.y2          # Balkenunterkante bis Einheitsoberkante
        if not (-ueberlapp <= abstand <= _BALKEN_ABSTAND):
            continue
        bx = (b.x1 + b.x2) / 2
        if abs(bx - ex) > _BALKEN_VERSATZ:
            continue
        entfernung = abs(abstand) + abs(bx - ex) * 0.5
        if bester_abstand is None or entfernung < bester_abstand:
            bester, bester_abstand = seite, entfernung
    return bester


def zuordnen(detections: list, frame, eigenes_deck: set[str],
             ist_eigener_zug=None, ist_obere_haelfte=None, ist_eigener_setzpunkt=None) -> dict[int, str]:
    """Assigns a side to every troop detection.

    Returns: {id(detection): 'eigen' | 'gegner'}

    `ist_eigener_zug(label, x)` and `ist_obere_haelfte(detection)` are passed in so this module needs to know
    nothing about taktik or state.
    """
    from .card_knowledge import ist_zauber
    from .katacr_classes import troop_unit_list

    fluss = SEITEN_ARM == "fluss"
    balken_labels = BALKEN_LABELS | {"bar-level"} if fluss else BALKEN_LABELS
    ueberlapp = _UEBERLAPP_FLUSS if fluss else _UEBERLAPP_ALT
    balken = []
    if frame is not None:
        for d in detections:
            if d.label in balken_labels:
                balken.append((d, balkenfarbe(frame, d.x1, d.y1, d.x2, d.y2)))

    ergebnis: dict[int, str] = {}
    for d in detections:
        if d.label not in troop_unit_list or ist_zauber(d.label):
            continue
        # The detector also finds the card images in the hand at the bottom edge and reports them as units
        # (observed: a "dark-prince" at y=856, in the middle of the card bar). Nothing below the arena belongs
        # on the field.
        if d.center[1] > UNTERE_ARENAKANTE:
            continue

        # 1. health bar: the game's own information
        seite = _balken_zu_einheit(d, balken, ueberlapp)
        # 1b. ... unless we just placed exactly this card exactly here (see taktik.ist_eigener_setzpunkt): the bar read
        # "red" for own units 1-2 times per match.
        if (seite == "gegner" and ist_eigener_setzpunkt is not None
                and ist_eigener_setzpunkt(d.label, d.center[0], d.center[1])):
            seite = "eigen"

        # 2. not in our deck? then only the opponent can have placed it
        if seite is None and _grundname(d.label) not in eigenes_deck:
            seite = "gegner"

        # 3. did we just place this card ourselves?
        if seite is None and ist_eigener_zug is not None:
            if ist_eigener_zug(d.label, d.center[0]):
                seite = "eigen"
            elif (EIGEN_OBEN_ARM == "30s" and d.center[1] < FLUSS_Y
                  and ist_eigener_zug(d.label, d.center[0], sekunden=EIGEN_OBEN_SEKUNDEN)):
                seite = "eigen"

        # 4. fall back to the image half; in the "fluss" arm at the river instead of the image centre
        if seite is None and fluss:
            seite = "gegner" if d.center[1] < FLUSS_Y else "eigen"
        elif seite is None and ist_obere_haelfte is not None:
            seite = "gegner" if ist_obere_haelfte(d) else "eigen"

        if seite is not None:
            ergebnis[id(d)] = seite
    return ergebnis


def _grundname(label: str) -> str:
    """Map a detector name to our card names ('elite-barbarian' -> 'elite_barbarians_evo' would be too specific;
    the rough form is enough here).
    """
    n = label.lower().replace("-", "_")
    for zusatz in ("_evolution", "_ev1", "_evo"):
        if n.endswith(zusatz):
            n = n[: -len(zusatz)]
    return n


def deck_grundnamen(deck: list[str]) -> set[str]:
    """Our deck in the same rough form, plus singular/plural.

    The detector says 'skeleton', our deck 'skeleton'; it says 'elite-barbarian', our deck
    'elite_barbarians_evo'. Both forms go into the set so the comparison in zuordnen() works.
    """
    namen: set[str] = set()
    for k in deck:
        n = _grundname(k)
        namen.add(n)
        namen.add(n.rstrip("s"))
        namen.add(n + "s")
        if n.endswith("_barbarians"):
            namen.add(n[:-1])          # elite_barbarians -> elite_barbarian
            # Not an alias: a supposed second name of an own card turned out to be a REAL enemy unit (red level badge in 9 of
            # 9 readable crops). The entry could have hidden that enemy unit behind the own card.
    return namen
