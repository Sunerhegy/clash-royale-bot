"""Estimates two things we can NEVER see directly (the enemy hides the hand): how much elixir the enemy has,
and which cards are probably in hand.

Both are estimates, not reliable detection:
- Elixir generation is deterministic (fixed regeneration rate, see ElixirEstimator); that part is precise.
- Elixir spending is derived from newly appearing enemy units (card name -> cost table, see CARD_ELIXIR_COST).
  It is only as good as the troop detection: a missed or misclassified move shows up directly as an error,
  and the estimate drifts slightly. Do not take it to the decimal.
- "Probably in hand" uses the deck cycle rule: a played card is back in the cycle after 4 COUNTED further enemy
  moves (the 8-card deck is a fixed loop: 4 hand + 1 next + 3 hidden). Exact only if EVERY enemy move is
  detected; a missed move shifts the count.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

# Card name (for display) + elixir cost per detected unit class (see katacr_classes.py). Some cards spawn
# several units at once (e.g. barbarians = 5); the cost is given PER CARD PLAY, and dedup happens in
# EnemyTracker.update() via "new in this frame" instead of single units. Units spawned by another unit's
# death (e.g. golem -> golemite, lava hound -> lava pup, elixir golem split) are left out ON PURPOSE,
# otherwise their death would count as a new card play. Also left out: pure effect/projectile classes
# without card value (e.g. 'dirt', 'axe').
CARD_ELIXIR_COST: dict[str, tuple[str, int]] = {
    # Zyklus-/Billigkarten
    "skeleton": ("Skeletons", 1), "skeleton-evolution": ("Skeletons (Evo)", 1),
    "ice-spirit": ("Ice Spirit", 1), "ice-spirit-evolution": ("Ice Spirit (Evo)", 1),
    "electro-spirit": ("Electro Spirit", 1), "heal-spirit": ("Heal Spirit", 1),
    "fire-spirit": ("Fire Spirit", 2), "the-log": ("The Log", 2), "zap": ("Zap", 2),
    "zap-evolution": ("Zap (Evo)", 2), "giant-snowball": ("Giant Snowball", 2),
    "barbarian-barrel": ("Barbarian Barrel", 2), "goblin": ("Goblins", 2),
    "spear-goblin": ("Spear Goblins", 2), "bat": ("Bats", 2), "bat-evolution": ("Bats (Evo)", 2),
    "bomber": ("Bomber", 2), "bomber-evolution": ("Bomber (Evo)", 2),
    "wall-breaker": ("Wall Breakers", 2), "wall-breaker-evolution": ("Wall Breakers (Evo)", 2),
    "ice-golem": ("Ice Golem", 2), "rage": ("Rage", 2),
    # 3er
    "knight": ("Knight", 3), "knight-evolution": ("Knight (Evo)", 3),
    "archer": ("Archers", 3), "archer-evolution": ("Archers (Evo)", 3),
    "arrows": ("Arrows", 3), "princess": ("Princess", 3), "ice-wizard": ("Ice Wizard", 3),
    "dart-goblin": ("Dart Goblin", 3), "firecracker": ("Firecracker", 3),
    "firecracker-evolution": ("Firecracker (Evo)", 3), "fisherman": ("Fisherman", 3),
    "mega-minion": ("Mega Minion", 3), "guard": ("Guards", 3), "miner": ("Miner", 3),
    "bandit": ("Bandit", 3), "royal-ghost": ("Royal Ghost", 3), "cannon": ("Cannon", 3),
    "tombstone": ("Tombstone", 3), "goblin-barrel": ("Goblin Barrel", 3),
    "skeleton-barrel": ("Skeleton Barrel", 3), "royal-delivery": ("Royal Delivery", 3),
    "earthquake": ("Earthquake", 3), "tornado": ("Tornado", 3), "clone": ("Clone", 3),
    "little-prince": ("Little Prince", 3), "monk": ("Monk", 5),  # monk often confused with 3, is 5
    "elixir-golem-big": ("Elixir Golem", 3), "goblin-drill": ("Goblin Drill", 4),
    "goblin-cage": ("Goblin Cage", 4),
    # 4er
    "mini-pekka": ("Mini P.E.K.K.A", 4), "musketeer": ("Musketeer", 4),
    "valkyrie": ("Valkyrie", 4), "valkyrie-evolution": ("Valkyrie (Evo)", 4),
    "hog-rider": ("Hog Rider", 4), "hog": ("Hog Rider", 4),
    "baby-dragon": ("Baby Dragon", 4), "dark-prince": ("Dark Prince", 4),
    "electro-wizard": ("Electro Wizard", 4), "battle-healer": ("Battle Healer", 4),
    "flying-machine": ("Flying Machine", 4), "battle-ram": ("Battle Ram", 4),
    "battle-ram-evolution": ("Battle Ram (Evo)", 4), "furnace": ("Furnace", 4),
    "zappy": ("Zappy", 4), "freeze": ("Freeze", 4), "goblin-hut": ("Goblin Hut", 5),
    "lumberjack": ("Lumberjack", 4), "night-witch": ("Night Witch", 4),
    "mother-witch": ("Mother Witch", 4), "golden-knight": ("Golden Knight", 4),
    "skeleton-king": ("Skeleton King", 4), "mighty-miner": ("Mighty Miner", 4),
    "royal-guardian": ("Royal Guardian", 4), "skeleton-dragon": ("Skeleton Dragons", 4),
    "magic-archer": ("Magic Archer", 4), "inferno-dragon": ("Inferno Dragon", 4),
    "tesla": ("Tesla", 4), "tesla-evolution": ("Tesla (Evo)", 4),
    "mortar": ("Mortar", 4), "mortar-evolution": ("Mortar (Evo)", 4), "bomb-tower": ("Bomb Tower", 4),
    "poison": ("Poison", 4), "fireball": ("Fireball", 4), "mirror": ("Mirror", 4),
    # 5er
    "giant": ("Giant", 5), "wizard": ("Wizard", 5), "witch": ("Witch", 5),
    "executioner": ("Executioner", 5), "bowler": ("Bowler", 5), "cannon-cart": ("Cannon Cart", 5),
    "prince": ("Prince", 5), "balloon": ("Balloon", 5), "electro-dragon": ("Electro Dragon", 5),
    "ram-rider": ("Ram Rider", 5), "graveyard": ("Graveyard", 5), "archer-queen": ("Archer Queen", 5),
    "barbarian": ("Barbarians", 5), "barbarian-evolution": ("Barbarians (Evo)", 5),
    "rascal-boy": ("Rascals", 5), "rascal-girl": ("Rascals", 5), "royal-hog": ("Royal Hogs", 5),
    "elixir-collector": ("Elixir Collector", 6), "barbarian-hut": ("Barbarian Hut", 6),
    # 6er
    "royal-giant": ("Royal Giant", 6), "royal-giant-evolution": ("Royal Giant (Evo)", 6),
    "elite-barbarian": ("Elite Barbarians", 6), "giant-skeleton": ("Giant Skeleton", 6),
    "goblin-giant": ("Goblin Giant", 6), "lightning": ("Lightning", 6), "rocket": ("Rocket", 6),
    "x-bow": ("X-Bow", 6), "sparky": ("Sparky", 6),
    # 7er
    "pekka": ("P.E.K.K.A", 7), "electro-giant": ("Electro Giant", 7),
    "mega-knight": ("Mega Knight", 7), "lava-hound": ("Lava Hound", 7),
    "royal-recruit": ("Royal Recruits", 7), "royal-recruit-evolution": ("Royal Recruits (Evo)", 7),
    # 8er
    "golem": ("Golem", 8),
    "phoenix-egg": ("Phoenix", 4), "phoenix-small": ("Phoenix", 4), "phoenix-big": ("Phoenix", 4),
}

# Deliberately NOT in CARD_ELIXIR_COST (follow-up units from another card's death, no card play):
_IGNORE_LABELS = {"golemite", "lava-pup", "elixir-golem-mid", "elixir-golem-small", "dirt", "axe",
                   "skeleton-king-skill", "goblin-ball", "tesla-evolution-shock", "evolution-symbol",
                   "ice-spirit-evolution-symbol"}

STARTING_ELIXIR = 5.0
MAX_ELIXIR = 10.0
REGEN_SECONDS_NORMAL = 2.8   # 1 Elixir alle 2.8s (erste 2 Minuten)
REGEN_SECONDS_DOUBLE = 1.4  # last minute of regular time
REGEN_SECONDS_TRIPLE = 0.93  # overtime/sudden death (approximation)
DOUBLE_ELIXIR_AT_SECONDS = 120.0
OVERTIME_AT_SECONDS = 180.0

# Rule of thumb: a played card is guaranteed available again after 4 further distinct enemy moves
# (8-card cycle: 4 hand + 1 next + 3 hidden).
CYCLE_LENGTH = 4


@dataclass
class ElixirEstimator:
    elixir: float = STARTING_ELIXIR
    _match_start: float | None = field(default=None, repr=False)
    _last_update: float | None = field(default=None, repr=False)

    def reset(self) -> None:
        self.elixir = STARTING_ELIXIR
        self._match_start = None
        self._last_update = None

    def _regen_rate(self, elapsed: float) -> float:
        if elapsed >= OVERTIME_AT_SECONDS:
            return 1.0 / REGEN_SECONDS_TRIPLE
        if elapsed >= DOUBLE_ELIXIR_AT_SECONDS:
            return 1.0 / REGEN_SECONDS_DOUBLE
        return 1.0 / REGEN_SECONDS_NORMAL

    def tick(self, now: float | None = None) -> None:
        now = now if now is not None else time.time()
        if self._match_start is None:
            self._match_start = now
            self._last_update = now
            return
        dt = now - self._last_update
        elapsed = now - self._match_start
        self.elixir = min(MAX_ELIXIR, self.elixir + dt * self._regen_rate(elapsed))
        self._last_update = now

    def spend(self, cost: int) -> None:
        self.elixir = max(0.0, self.elixir - cost)


@dataclass
class EnemyDeckTracker:
    plays_since_last_seen: dict[str, int] = field(default_factory=dict)
    discovery_order: list[str] = field(default_factory=list)

    def reset(self) -> None:
        self.plays_since_last_seen.clear()
        self.discovery_order.clear()

    def record_play(self, card_name: str) -> None:
        if card_name not in self.plays_since_last_seen:
            self.discovery_order.append(card_name)
        for name in self.plays_since_last_seen:
            self.plays_since_last_seen[name] += 1
        self.plays_since_last_seen[card_name] = 0

    def likely_in_hand(self) -> list[str]:
        """Cards that should be available again by now (rule of thumb), only among cards seen at least once
        (everything else stays unknown until the opponent shows it).
        """
        return [name for name, n in self.plays_since_last_seen.items() if n >= CYCLE_LENGTH]

    def known_cards(self) -> list[str]:
        return list(self.discovery_order)


# A deck has EXACTLY 8 cards. After 8 different ones every further "new" detection must be a
# misclassification (YOLO mixes up similar units), not a real 9th card. Without this cap detection errors
# would drag the elixir counter down endlessly.
MAX_DECK_SIZE = 8

# A troop label must be missing this many frames IN A ROW before it counts as "gone from the field".
# A troop missed for 1-2 frames (overlap, animation, detector jitter) must NOT count as a new card play
# when it reappears; otherwise an 8-card deck showed up as 18 "known_cards".
_MISSING_FRAMES_BEFORE_GONE = 5


class EnemyTracker:
    def __init__(self) -> None:
        self.elixir_estimator = ElixirEstimator()
        self.deck_tracker = EnemyDeckTracker()
        self._missing_frames: dict[str, int] = {}

    def reset(self) -> None:
        self.elixir_estimator.reset()
        self.deck_tracker.reset()
        self._missing_frames = {}

    def update(self, enemy_troop_labels: list[str]) -> dict:
        """enemy_troop_labels: the .label values from GameState.enemy_troops of the current frame. Returns a
        small status dict for the dashboard.
        """
        self.elixir_estimator.tick()

        current = set(enemy_troop_labels) - _IGNORE_LABELS
        tracked = set(self._missing_frames)

        # labels already "known present" stay so: reset the counter instead of counting them as new
        for label in current & tracked:
            self._missing_frames[label] = 0

        # newly appeared labels: count as a new card play
        newly_appeared = current - tracked
        # For the expert advisor: which labels counted as a NEW enemy move in this frame (it needs the tile).
        gezaehlt = []
        for label in newly_appeared:
            self._missing_frames[label] = 0
            entry = CARD_ELIXIR_COST.get(label)
            if entry is None:
                continue  # unknown/unrated class: ignore instead of guessing
            if len(self.deck_tracker.plays_since_last_seen) >= MAX_DECK_SIZE and \
                    entry[0] not in self.deck_tracker.plays_since_last_seen:
                continue  # a 9th "new" card in an 8-card deck = misclassification
            card_name, cost = entry
            self.elixir_estimator.spend(cost)
            self.deck_tracker.record_play(card_name)
            gezaehlt.append(label)

        # Labels not visible right now: count up, forget as "gone" only after enough missed frames.
        for label in tracked - current:
            self._missing_frames[label] += 1
            if self._missing_frames[label] >= _MISSING_FRAMES_BEFORE_GONE:
                del self._missing_frames[label]

        return {
            "elixir_estimate": round(self.elixir_estimator.elixir, 1),
            "known_cards": self.deck_tracker.known_cards(),
            "likely_in_hand": self.deck_tracker.likely_in_hand(),
            "neu": gezaehlt,
        }
