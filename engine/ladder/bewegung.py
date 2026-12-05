"""Where is a unit moving? Measured, not assumed.

Spells aimed at the position where the unit STOOD in the last evaluated frame and arrived late. Two delays add
up:

    detection age          ~0.6 s   (loop runs at about 0.8 Hz)
    cast to impact         ~0.9 s   (fireball; lightning hits instantly)
    --------------------------------
    total                  ~1.5 s

A normal-speed troop covers about 1.5 tiles in that time; a fireball has a 2.5 tile radius.

No walking direction is assumed: enemies can retreat or walk up, own troops can walk down. The velocity is
MEASURED from two consecutive observations of the same unit. A unit that stops to defend gets velocity zero and
the spell aims right at it.

Matching units: the detector gives no IDs, only labelled boxes. Two frames are matched by label AND distance:
the nearest unit with the same label, at most `_MAX_SPRUNG` px away, is the same one. A wrong match (two
identical cards close together) costs little: the estimate still belongs to a unit that is really there.
"""

from __future__ import annotations

import time

# How far a unit can have moved at most between two frames.
#
# The fastest cards move about 120 mt/s, about 2.2 tiles per second or a good 60 pixels. With up to 1.5 s
# between two evaluated frames that is 90 pixels. 110 leaves room without merging two different units of
# the same type across the field.
_MAX_SPRUNG = 110.0

# An observation must not be older than this to still count as "the same unit"; otherwise a gap is
# bridged in which the unit died long ago and a new one appeared.
_MAX_ALTER = 2.5

# Below this speed a unit counts as standing. Detection noise moves a box a few pixels even when
# nothing moves.
_RAUSCHEN_PX_S = 8.0

# No troop is faster than this; such a value only comes from a wrong match. Then no prediction is
# better than a wrong one.
_MAX_TEMPO_PX_S = 90.0


class Bewegung:
    """Tracks positions across frames and estimates speeds."""

    def __init__(self):
        # label -> Liste von (x, y, zeitpunkt, geschwindigkeit_xy)
        self._letzte: list[tuple[str, float, float, float, float, float]] = []

    # ------------------------------------------------------------------
    def aktualisiere(self, erkennungen, jetzt=None):
        """Add a new frame and update speeds."""
        jetzt = time.time() if jetzt is None else jetzt
        alt = [e for e in self._letzte if jetzt - e[3] <= _MAX_ALTER]
        neu = []
        vergeben = set()

        for d in erkennungen or []:
            x, y = d.center
            label = d.label
            treffer = None
            beste = _MAX_SPRUNG
            for i, (l, ax, ay, at, _vx, _vy) in enumerate(alt):
                if i in vergeben or l != label:
                    continue
                abstand = ((x - ax) ** 2 + (y - ay) ** 2) ** 0.5
                if abstand < beste:
                    beste, treffer = abstand, i

            if treffer is None:
                # first seen: no statement about movement yet
                neu.append((label, x, y, jetzt, 0.0, 0.0))
                continue

            vergeben.add(treffer)
            _l, ax, ay, at, vx_alt, vy_alt = alt[treffer]
            dt = jetzt - at
            if dt <= 0.01:
                neu.append((label, x, y, jetzt, vx_alt, vy_alt))
                continue

            vx, vy = (x - ax) / dt, (y - ay) / dt
            tempo = (vx * vx + vy * vy) ** 0.5
            if tempo > _MAX_TEMPO_PX_S:
                # impossible speed -> the match was probably wrong
                # falsch. Lieber ohne Vorhersage weiterrechnen.
                vx = vy = 0.0
            elif tempo < _RAUSCHEN_PX_S:
                vx = vy = 0.0
            else:
                # smooth: a single shifted detection must not throw off the estimate
                vx = 0.6 * vx + 0.4 * vx_alt
                vy = 0.6 * vy + 0.4 * vy_alt
            neu.append((label, x, y, jetzt, vx, vy))

        self._letzte = neu

    # ------------------------------------------------------------------
    def geschwindigkeit(self, erkennung):
        """Measured speed in pixels per second, or (0, 0)."""
        x, y = erkennung.center
        beste, treffer = _MAX_SPRUNG, None
        for eintrag in self._letzte:
            label, ax, ay, _at, vx, vy = eintrag
            if label != erkennung.label:
                continue
            abstand = ((x - ax) ** 2 + (y - ay) ** 2) ** 0.5
            if abstand < beste:
                beste, treffer = abstand, (vx, vy)
        return treffer or (0.0, 0.0)

    # ------------------------------------------------------------------
    def vorhersage(self, erkennung, sekunden):
        """Where will the unit be in `sekunden`? Returns (x, y) in pixels.

        Without measured movement the current position is returned; then "no prediction" is the honest one.
        """
        x, y = erkennung.center
        vx, vy = self.geschwindigkeit(erkennung)
        return x + vx * sekunden, y + vy * sekunden

    # ------------------------------------------------------------------
    def bewegte_anteil(self):
        """Share of tracked units that move measurably.

        Diagnostics only: tells whether the measurement works at all.
        """
        if not self._letzte:
            return 0.0
        bewegt = sum(1 for e in self._letzte if abs(e[4]) + abs(e[5]) > 0.01)
        return bewegt / len(self._letzte)
