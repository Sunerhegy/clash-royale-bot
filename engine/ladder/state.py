"""Turns raw YOLO detections into a structured GameState for policy/RL environment."""

from __future__ import annotations

from dataclasses import dataclass, field

from . import config
from .detector import Detection
from .katacr_classes import tower_unit_list, troop_unit_list


@dataclass
class GameState:
    elixir: float
    hand: list[str]
    next_card: str | None
    own_troops: list[Detection] = field(default_factory=list)
    enemy_troops: list[Detection] = field(default_factory=list)
    own_towers: list[Detection] = field(default_factory=list)
    enemy_towers: list[Detection] = field(default_factory=list)
    tower_hp: dict[str, float] = field(default_factory=dict)

    # REAL side assignment (see seiten.py), unlike own_troops/enemy_troops, which are only sorted by image half.
    # Empty if build_state was called without an image; then the old way applies.
    gegner_einheiten: list = field(default_factory=list)
    eigene_einheiten: list = field(default_factory=list)
    # True once the assignment has actually run. Without this flag an EMPTY enemy list could not be told
    # apart from 'no information'; with zero enemies everything fell back to the old half rule, which then
    # reported the own troop as a threat.
    seiten_bekannt: bool = False

    def to_grid(self, detection: Detection) -> tuple[int, int]:
        """Converts pixel coordinates of a detection into arena grid coordinates."""
        ax1, ay1, ax2, ay2 = config.ARENA_ROI
        cx, cy = detection.center
        col = int((cx - ax1) / (ax2 - ax1) * config.GRID_COLS)
        row = int((cy - ay1) / (ay2 - ay1) * config.GRID_ROWS)
        return max(0, min(col, config.GRID_COLS - 1)), max(0, min(row, config.GRID_ROWS - 1))


def grid_to_pixel(col: int, row: int) -> tuple[int, int]:
    """Kehrfunktion zu GameState.to_grid -- Grid-Zelle in Pixelkoordinaten."""
    ax1, ay1, ax2, ay2 = config.ARENA_ROI
    x = int(ax1 + (col + 0.5) / config.GRID_COLS * (ax2 - ax1))
    y = int(ay1 + (row + 0.5) / config.GRID_ROWS * (ay2 - ay1))
    return x, y


def gegner_labels(state) -> list[str]:
    """Labels of the ENEMY units for the enemy tracker.

    Using only "upper half of the frame" counted own troops crossing the bridge as enemy moves and subtracted them
    from the enemy elixir: 13 of 26 "enemy has only X elixir" decisions came 4-15 s after an own attack.

    With known side assignment (health bars, see seiten.py) only real enemies count, also when there are none
    (empty list, no fallback to the frame half).

    River phantom: buildings can never stand on the river (rows 15/16, bridges included). In high arenas the
    detector reads bridge decoration as buildings (~680 of 3110 "enemy moves" on one account); each one
    subtracted 4 elixir from the enemy estimate and took one of the eight deck slots of the enemy tracker.
    """
    if getattr(state, "seiten_bekannt", False):
        dets = state.gegner_einheiten
    else:
        dets = state.enemy_troops
    if not getattr(config, "FLUSS_PHANTOM_FILTER", False):
        return [d.label for d in dets]
    return [d.label for d in dets if not fluss_phantom(state, d)]


# Building labels (KataCR): stationary, never cross the river. Not included: cannon-cart (drives),
# goblin-drill (digs), cannoneer-tower (tower).
GEBAEUDE_LABELS = frozenset({
    "barbarian-hut", "bomb-tower", "cannon", "elixir-collector", "furnace",
    "goblin-cage", "goblin-hut", "inferno-tower", "mortar", "mortar-evolution",
    "tesla", "tesla-evolution", "tombstone", "x-bow",
})
FLUSS_REIHEN = (15, 16)


def fluss_phantom(state, det) -> bool:
    """True: a building on the river cannot exist (false detection)."""
    if getattr(det, "label", None) not in GEBAEUDE_LABELS:
        return False
    try:
        _, reihe = state.to_grid(det)
    except Exception:  # noqa: BLE001 -- without a tile rather count than guess
        return False
    return reihe in FLUSS_REIHEN


def _is_own_side(det: Detection) -> bool:
    """Neither KataCR nor our detector marks 'own' vs. 'enemy' as a class; assignment goes by position: the own
    half is always at the bottom (fixed camera), like the arena orientation in ARENA_ROI/PLACEMENT_ROW_RANGE.
    """
    _, cy = det.center
    return cy > config.FRAME_HEIGHT / 2


def _is_own_side_oben(det: Detection) -> bool:
    """For seiten.zuordnen: is the unit in the UPPER half?"""
    return not _is_own_side(det)


SPIELFELD_OBEN_Y = 70


def build_state(detections: list[Detection], elixir: float, hand: list[str],
                next_card: str | None, frame=None) -> GameState:
    """`frame` is optional.

    With a frame the side assignment uses the HEALTH BARS (blue = own, red = enemy, see seiten.py) instead of the
    frame half. That is what the game itself shows, and it removes several errors that came from "top" not
    meaning "enemy".

    Without a frame everything stays as before, so existing callers and tests keep working.
    """
    # Above y=70 (rows 0-1) lies the top bar with name, clan and decoration. The detector read units there
    # (157 hits in 75 of 127 games), which skewed the enemy elixir estimate.
    detections = [d for d in detections if d.center[1] >= SPIELFELD_OBEN_Y or d.label in tower_unit_list]

    own_troops, enemy_troops = [], []
    own_towers, enemy_towers = [], []

    for det in detections:
        if det.label in tower_unit_list:
            (own_towers if _is_own_side(det) else enemy_towers).append(det)
        elif det.label in troop_unit_list:
            (own_troops if _is_own_side(det) else enemy_troops).append(det)
        # everything else (UI elements like 'clock', 'text', 'elixir', HP bars) is ignored here; HP bars are
        # evaluated separately by TowerTracker.update() (persistent tracking of 6 towers).

    gegner_einheiten, eigene_einheiten = [], []
    seiten_bekannt = False
    if frame is not None:
        try:
            from . import seiten, taktik
            deck = seiten.deck_grundnamen(getattr(config, "DECK_KARTEN", []))
            zuordnung = seiten.zuordnen(detections, frame, deck,
                                        taktik._ist_eigene, _is_own_side_oben,
                                        taktik.ist_eigener_setzpunkt)
            for det in detections:
                seite = zuordnung.get(id(det))
                if seite == "gegner":
                    gegner_einheiten.append(det)
                elif seite == "eigen":
                    eigene_einheiten.append(det)
            seiten_bekannt = True
        except Exception:  # noqa: BLE001 -- without assignment as before
            gegner_einheiten, eigene_einheiten = [], []
            seiten_bekannt = False

    return GameState(
        elixir=elixir,
        hand=hand,
        next_card=next_card,
        own_troops=own_troops,
        enemy_troops=enemy_troops,
        own_towers=own_towers,
        enemy_towers=enemy_towers,
        gegner_einheiten=gegner_einheiten,
        eigene_einheiten=eigene_einheiten,
        seiten_bekannt=seiten_bekannt,
    )
