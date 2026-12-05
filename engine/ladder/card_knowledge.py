"""Static knowledge of WHAT a card does: not learned, but explicit game logic (role, target type). Without it the
placement logic (placement.py) treats every enemy troop the same ("the nearest to our tower"), so a fast
building-targeting unit that must be stopped AT ONCE is handled like a single harmless skeleton.

Covers the cards of the configured decks plus common cycle-deck cards, so switching decks does not require
rebuilding this knowledge base.

Rule-based on purpose (see placement.py docstring): a neural net with real board understanding would be the next,
bigger step (new state vector, new training data, retraining); this is the immediately effective step in between.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CardInfo:
    role: str  # win_condition | tank | mini_tank | support | swarm | splash | spell | building
    targets_buildings_only: bool = False  # z.B. Hog Rider, Giant -- ignoriert Truppen
    # Rough threat level for target choice in defence (see threat_priority()): how urgent/dangerous, NOT how
    # strong in a 1v1. A hog rider is more dangerous than a single skeleton although both are "weak", because
    # it deals tower damage directly.
    threat: int = 1  # 1 (hardly dangerous) .. 5 (must be stopped at once)
    # Rough walking speed in tiles/second (slow ~0.6, normal ~1.0, fast ~1.3), ONLY for spell target
    # prediction in placement.py (see _predict_row): a spell itself needs almost a second of flight time,
    # during which a troop keeps walking. Values are rough estimates; a rough correction beats none.
    speed: float = 1.0


# keys = KataCR class names (see katacr_classes.py), so state.GameState.enemy_troops[i].label can be
# looked up directly
CARDS: dict[str, CardInfo] = {
    # -- current deck --
    "skeleton": CardInfo("swarm", threat=1, speed=1.0),
    "skeleton-evolution": CardInfo("swarm", threat=1, speed=1.0),
    "cannon": CardInfo("building", threat=1, speed=0.0),
    "archer": CardInfo("support", threat=2, speed=1.0),
    "arrows": CardInfo("spell", threat=1),
    "fireball": CardInfo("spell", threat=1),
    # Part of the default ladder deck.
    "zap": CardInfo("spell", threat=1),
    # War deck card: 2-elixir spell, missing in the card database.
    "goblin_curse": CardInfo("spell", threat=1),
    # War deck card, missing in the database. As a spell the bot would never play it (only SPELL_CARDS are
    # targetable); as a swarm it lands in front of the troop as defence.
    "goblin_barrel": CardInfo("swarm", threat=3),
    "musketeer": CardInfo("support", threat=2, speed=1.0),
    "giant": CardInfo("tank", targets_buildings_only=True, threat=4, speed=0.6),
    "elite-barbarian": CardInfo("mini_tank", threat=3, speed=1.3),
    # -- 2.6 hog cycle (for the planned deck change) --
    "hog-rider": CardInfo("win_condition", targets_buildings_only=True, threat=5, speed=1.3),
    "ice-spirit": CardInfo("swarm", threat=1, speed=1.3),
    "ice-golem": CardInfo("mini_tank", targets_buildings_only=True, threat=2, speed=1.0),
    "the-log": CardInfo("spell", threat=1),
    "tornado": CardInfo("spell", threat=1),
    "mega-minion": CardInfo("support", threat=2, speed=1.0),
    "valkyrie": CardInfo("mini_tank", threat=3, speed=1.0),
    # -- common enough in general to avoid misjudgements --
    "knight": CardInfo("mini_tank", threat=3, speed=1.0),
    "mini-pekka": CardInfo("mini_tank", threat=4, speed=1.0),
    "wizard": CardInfo("splash", threat=3, speed=1.0),
    "witch": CardInfo("splash", threat=3, speed=1.0),
    "baby-dragon": CardInfo("splash", threat=3, speed=1.0),
    "balloon": CardInfo("win_condition", targets_buildings_only=True, threat=5, speed=0.6),
    "royal-giant": CardInfo("win_condition", targets_buildings_only=True, threat=5, speed=1.0),
    "goblin": CardInfo("swarm", threat=1, speed=1.3),
    "spear-goblin": CardInfo("swarm", threat=1, speed=1.0),
    "minion": CardInfo("swarm", threat=2, speed=1.3),
    "bat": CardInfo("swarm", threat=1, speed=1.3),
    "prince": CardInfo("mini_tank", threat=4, speed=1.0),
    # Both are missing in the card database and fell back to "support, threat 2", so they counted as RANGED units and
    # skeletons were never placed to distract them. Both are fast melee units; experts answer them with skeletons
    # (thousands of answers in the replay data). Threat 3 like the knight on purpose: from 4 the tactics no longer
    # pick skeletons as an answer.
    "lumberjack": CardInfo("mini_tank", threat=3, speed=1.3),
    "bandit": CardInfo("mini_tank", threat=3, speed=1.3),
    "pekka": CardInfo("tank", threat=4, speed=1.0),
    "golem": CardInfo("tank", targets_buildings_only=True, threat=5, speed=0.6),
    "sparky": CardInfo("splash", threat=5, speed=0.6),
    "princess": CardInfo("support", threat=2, speed=1.0),
}

# KataCR troop detection uses hyphenated names ("elite-barbarian"), our CARD_COSTS vocabulary
# (config.py) underscores ("elite_barbarians_evo"). So that info()/threat_priority() work with BOTH
# (defence needs KataCR labels, push placement needs our card names), all entries are also registered
# under their underscore variant.
for _key in list(CARDS):
    CARDS.setdefault(_key.replace("-", "_"), CARDS[_key])
CARDS.setdefault("elite_barbarians_evo", CARDS["elite-barbarian"])

# Spells and effects that the detector reports as a "troop".
#
# KataCR's troop_unit_list contains them all: an earthquake, clone or rage spell appears next to real troops.
# For defence that is wrong: none of them walks at a tower and none can be stopped with a troop.
#
# Seen in the live log:
#   TAKTIK skeleton ...: against earthquake (threat 2)
#   TAKTIK skeleton ...: against clone (threat 2)
#
# Spells that spawn troops (goblin barrel, graveyard, barbarian barrel) are in the list on purpose: the detector
# finds the spawned units on their own under their own name; THEY are the threat, not the barrel.
ZAUBER_LABELS = {
    "arrows", "fireball", "zap", "the-log", "tornado", "rocket", "lightning",
    "poison", "freeze", "rage", "clone", "mirror", "earthquake", "graveyard",
    "goblin-barrel", "barbarian-barrel", "giant-snowball", "snowball",
    "heal-spirit", "royal-delivery", "void",
}
ZAUBER_LABELS |= {n.replace("-", "_") for n in ZAUBER_LABELS}

# Projectiles, fragments and indicator icons that the detector reports as a separate "troop".
#
# An "axe" is a thrown projectile, not a unit; it cannot be defended and three elixir for a cannon are wasted.
# enemy_tracker._IGNORE_LABELS keeps the same list for its elixir estimate.
KEINE_EINHEIT = {
    "axe", "dirt", "golemite", "lava-pup", "elixir-golem-mid",
    "elixir-golem-small", "skeleton-king-skill", "goblin-ball",
    "tesla-evolution-shock", "evolution-symbol", "ice-spirit-evolution-symbol",
    "bomb", "spear", "arrow", "cannonball", "boulder", "blank",
}
KEINE_EINHEIT |= {n.replace("-", "_") for n in KEINE_EINHEIT}


def ist_zauber(label: str) -> bool:
    """Is this a spell/effect object instead of a marching troop?"""
    return (label in ZAUBER_LABELS or label in KEINE_EINHEIT
            or info(label).role == "spell")


_UNKNOWN = CardInfo("support", threat=2)  # neutral default for unlisted cards


def _aus_datenbank(label: str) -> CardInfo | None:
    """Derive card knowledge from data/kartendaten.json.

    The CARDS table above is hand-maintained and covers 33 cards; the card database knows 183. If the
    opponent played one of the other 150, the estimate fell back to _UNKNOWN: "support, threat 2". A golem
    counted as harmless as an archer, and the defence chose accordingly.

    Here role and threat are derived from the real values instead. Coarser than a hand-maintained estimate,
    but far better than guessing.
    """
    from . import kartendaten  # imported late: avoids import cycles

    k = kartendaten.karte(label)
    if k is None:
        return None

    werte = k.get("level", {}).get("11", {})
    hp = werte.get("hp") or 0
    schaden = werte.get("schaden") or 0
    anzahl = k.get("anzahl") or 1
    kosten = k.get("kosten") or 4

    # Derive the role from the stats, in this order because the earlier features say more.
    if hp == 0:
        rolle = "spell"
    elif (k.get("geschwindigkeit_mt_s") or 0) == 0:
        # BUILDINGS. They do not move, and that is unambiguous: of 155 detector classes exactly nine have hit points AND
        # speed 0, and all nine are buildings.
        #
        # Without this rule only one class counted as a building (the one listed in CARDS by hand). Wrong in three places:
        #
        #   1. taktik.bedrohungen() filters buildings out; a tesla counted as an APPROACHING ATTACKER and the bot spent
        #      cards defending against a building that never moves.
        #   2. placement.gegnerische_einheiten() likewise: defence placement aligned to a building.
        #   3. placement.spur_ohne_gebaeude() only saw cannons, so the building-targeting win condition walked into every
        #      defensive building.
        #
        # The check comes BEFORE flaechenschaden, otherwise mortar and bomb tower would slip through as "splash".
        rolle = "building"
    elif k.get("nur_gebaeude"):
        # Anything that only attacks buildings is a win condition or a tank in front of one. Hit points decide which.
        rolle = "tank" if hp >= 2500 else "win_condition"
    elif k.get("flaechenschaden"):
        rolle = "splash"
    elif anzahl >= 3 or hp < 200:
        rolle = "swarm"
    elif hp >= 2000:
        rolle = "tank"
    elif (k.get("reichweite_mt") or 0) >= 4000:
        rolle = "support"
    else:
        rolle = "mini_tank"

    # Threat: whatever targets buildings must always be answered at once. Otherwise damage per elixir counts.
    if k.get("nur_gebaeude"):
        gefahr = 5
    elif schaden >= 300 or hp >= 3000:
        gefahr = 4
    elif schaden >= 150 or hp >= 1000:
        gefahr = 3
    elif kosten >= 4:
        gefahr = 2
    else:
        gefahr = 1

    # `or 60` would be wrong here: in Python `0 or 60` is 60, and speed 0 is exactly the value of EVERY
    # building. Buildings got speed 1.0 ("walks normally"); the spell leads its aim via `speed` (see
    # placement._predict_row) and would have aimed in front of a building that never moves.
    roh = k.get("geschwindigkeit_mt_s")
    tempo = (60.0 if roh is None else float(roh)) / 60.0
    return CardInfo(rolle, targets_buildings_only=bool(k.get("nur_gebaeude")),
                    threat=gefahr, speed=round(tempo, 2))


_abgeleitet: dict[str, CardInfo] = {}


def info(label: str) -> CardInfo:
    """Card knowledge: hand-maintained table first, then the database."""
    treffer = CARDS.get(label)
    if treffer is not None:
        return treffer

    if label in _abgeleitet:
        return _abgeleitet[label]
    try:
        abgeleitet = _aus_datenbank(label)
    except Exception:  # noqa: BLE001 -- Datenbank fehlt/kaputt: alter Weg
        abgeleitet = None
    _abgeleitet[label] = abgeleitet or _UNKNOWN
    return _abgeleitet[label]


def threat_priority(labels_and_positions: list[tuple[str, tuple[float, float]]]) -> tuple[str, tuple[float, float]] | None:
    """Picks the most dangerous instead of the nearest enemy troop (see module docstring). On a tie: the one
    closer to our tower (larger y in image coordinates, fixed camera).
    """
    if not labels_and_positions:
        return None
    return max(labels_and_positions, key=lambda lp: (info(lp[0]).threat, lp[1][1]))
