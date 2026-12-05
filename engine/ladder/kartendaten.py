"""Access to the card database so the bot can calculate instead of guess.

Answers "does my spell really kill this troop now?" by comparing damage and hit points at the real card levels.

Data quality:

  TROOPS are checked. The values come from the data tables of the installed app via sim.gamedata, which applies
  the rarity scaling correctly (spot checks match the in-game values, scaling over all 15 levels is complete).

  SPELLS: sim.gamedata knows only name, cost and rarity for spells, no damage. The damage comes from the
  projectile table, whose values are not plain level-1 base values; they were cross-checked and corrected
  separately (see zauberwerte_uebernehmen.py).

`toetet_sicher()` compares damage with hit points using ZAUBER_SICHERHEIT. A "no" only means "not sure
enough", not "surely does not kill".
"""

from __future__ import annotations

import json
import os
from functools import lru_cache

_PFAD = os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "runtime"),
                     "data", "kartendaten.json")

# Margin by which spell damage must exceed the hit points for "kills for sure".
#
# No margin anymore: the spell values were checked against the game data files and corrected (see
# zauberwerte_uebernehmen.py; six of eight spells had wrong values). With correct numbers a margin is not
# protection but an error: it stops the bot from casting a spell that really kills its target.
ZAUBER_SICHERHEIT = 1.0

# Cards without hit points in the data set are spells.
def _ist_zauber(eintrag: dict) -> bool:
    return "hp" not in eintrag.get("level", {}).get("11", {})


@lru_cache(maxsize=1)
def _daten() -> dict:
    try:
        with open(_PFAD, encoding="utf-8") as f:
            return json.load(f).get("karten", {})
    except (OSError, json.JSONDecodeError):
        return {}


# Cards that are named differently in the game than in this database.
#
# Without this, the most expensive deck card had no values at all (no hit points, damage, speed) because the
# database lists it under another name.
# How the detector class names are called in this database.
#
# 63 of 155 detector classes had NO entry, so the bot knew neither range nor damage nor hit points for them.
# The effects run through the whole project: platzierung._reichweite falls back to 1.2 (melee),
# taktik._schadenswert to "cost times ten", and card_knowledge derives no role or threat. A ranged unit counted as
# melee and the defence stood right in front of it.
#
# Only UNAMBIGUOUS name variants of the same card are listed. Where the database really does not know the card
# (evolutions, many spells) the gap stays: no data is better than wrong data.
_ALIASE = {
    # War cards: internal names differ from the display names (singular/plural, typos in the game data).
    "flying_machine": "dart_barrell",
    "fire_spirit": "fire_spirits",
    # guards are called SkeletonWarriors internally (3 elixir, epic, 3 units)
    "guards": "skeleton_warriors",
    "elite_barbarians_evo": "angry_barbarians",
    "elite_barbarians": "angry_barbarians",
    "elite_barbarian": "angry_barbarians",
    "skeletons_ev1": "skeletons",
    "skeleton_evolution": "skeletons",

    # --- each mapping checked individually ---
    "mini_pekka": "minipekka",
    "hog": "hog_rider",
    "x_bow": "xbow",
    "wall_breaker": "wallbreakers",
    "wall_breaker_evolution": "wallbreakers_ev1",
    "dart_goblin": "blowdart_goblin",
    "giant_snowball": "snowball",
    "elixir_collector": "elixir _collector",  # the space is like this in the data
    "elixir_golem_big": "elixir_golem",
    "elixir_golem_mid": "elixir_golem",
    "elixir_golem_small": "elixir_golem",
    "ice_golem": "ice_golemite",
    "golemite": "golem",
    "phoenix_big": "phoenix",
    "phoenix_small": "phoenix",
    "phoenix_egg": "phoenix",
    "zappy": "zap_machine",
    "mother_witch": "witch_mother",
    "royal_ghost": "ghost",

    # Evolutions: values differ, but role, range and target type match the base card, and the decisions
    # depend on exactly those. The base card is better than nothing.
    "barbarian_evolution": "barbarians_ev1",
    "battle_ram_evolution": "battle_ram_ev1",
    "firecracker_evolution": "firecracker_ev1",
    "ice_spirit_evolution": "ice_spirits_ev1",
    "royal_giant_evolution": "royal_giant_ev1",
    "royal_recruit_evolution": "royal_recruits_ev1",
    "valkyrie_evolution": "valkyrie_ev1",
    "archer_evolution": "archer_ev1",
    "bat_evolution": "bats_ev1",
    "bomber_evolution": "bomber_ev1",
    "knight_evolution": "knight_ev1",
    "mortar_evolution": "mortar_ev1",
    "tesla_evolution": "tesla_ev1",
    "zap_evolution": "zap",
}


def _normalisiere(name: str) -> str:
    """KataCR nutzt Bindestriche, unser Vokabular Unterstriche."""
    n = (name or "").strip().lower().replace("-", "_")
    return _ALIASE.get(n, n)


def karte(name: str) -> dict | None:
    d = _daten()
    n = _normalisiere(name)
    if n in d:
        return d[n]
    # "skeletons" vs "skeleton", "archers" vs "archer"
    for kandidat in (n.rstrip("s"), n + "s"):
        if kandidat in d:
            return d[kandidat]
    return None


def werte(name: str, level: int = 11) -> dict:
    """Hit points, damage and DPS at this level. Empty if unknown."""
    k = karte(name)
    if k is None:
        return {}
    stufen = k.get("level", {})
    return stufen.get(str(level)) or stufen.get("11") or {}


def leben(name: str, level: int = 11) -> int | None:
    return werte(name, level).get("hp")


def schaden(name: str, level: int = 11) -> int | None:
    return werte(name, level).get("schaden")


def deck_level(name: str, standard: int = 11) -> int:
    """Which level does this card have in our real decks?

    Without this everything uses tournament standard (11). No card in these decks is level 11; the range is
    6 to 10. Calculating with 11 systematically overrates own damage.
    """
    try:
        from . import config
        return config.DECK_LEVEL_VORSICHTIG.get(_normalisiere(name), standard)
    except Exception:  # noqa: BLE001 -- without configuration as before
        return standard


def kosten(name: str) -> int | None:
    k = karte(name)
    return k.get("kosten") if k else None


def toetet_sicher(angreifer: str, ziel: str,
                  angreifer_level: int | None = None,
                  ziel_level: int = 11) -> bool | None:
    """Does ONE hit kill the target?

    Returns None if data is missing; the caller should then not guess but decide another way.
    """
    # The ATTACKER is one of our own cards: we know its real level (see deck_level). The TARGET belongs to the
    # opponent; we do not know its level and keep the tournament standard. That is the cautious direction:
    # we would rather overrate the opponent than underrate.
    if angreifer_level is None:
        angreifer_level = deck_level(angreifer)
    dmg = schaden(angreifer, angreifer_level)
    hp = leben(ziel, ziel_level)
    if dmg is None or hp is None:
        return None
    k = karte(angreifer)
    if k is not None and _ist_zauber(k):
        return dmg >= hp * ZAUBER_SICHERHEIT
    return dmg >= hp


def was_toetet(zauber: str, zauber_level: int = 11, ziel_level: int = 11) -> list[str]:
    """All troops this spell surely kills at these levels.

    Meant for the knowledge base: it builds the tables that show at a glance what a spell is worth.
    """
    treffer = []
    for name, eintrag in _daten().items():
        if _ist_zauber(eintrag):
            continue
        if toetet_sicher(zauber, name, zauber_level, ziel_level):
            treffer.append(name)
    return sorted(treffer)


def bekannt() -> int:
    return len(_daten())
