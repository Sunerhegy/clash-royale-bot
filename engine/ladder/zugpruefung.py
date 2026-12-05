"""Did a played move arrive in the game?

After 27-33 % of all PLAY lines the elixir did NOT drop: the move never arrived. It hit mostly defence cards while
the win condition and cheap spells almost always arrived.

The consequences go beyond the one move:

- Tactics assume the defence is placed; the tower still falls.
- `zyklus.gespielt` books the card as played. For four moves it counts as "cannot be in hand", detection
  excludes it, and the bot treats the visible card as "unknown". 70 of 80 saved frames of "unreadable" cards
  showed exactly such a just "played" card.

The check is deliberately cautious: it reports "fizzled" only if the elixir after subtracting the cost rose more
than it could refill even in double elixir (1 elixir per 1.4 s), plus reading tolerance. Cheap cards are thus
reported too rarely rather than too often.
"""

from __future__ import annotations

# double elixir time: 1 elixir per 1.4 s, the fastest regeneration in the game
NACHLADEN_JE_SEKUNDE_MAX = 1 / 1.4
# reading tolerance of the elixir display (half steps, animation)
TOLERANZ = 0.6
# Check no earlier than this after the move (the game deducts only once the card is placed) and no later
# than this (after that the result is fuzzy).
PRUEFEN_AB_S = 1.0
PRUEFEN_BIS_S = 3.5


def verpufft(elixir_vorher: float, kosten: float, elixir_jetzt: float, sekunden: float) -> bool | None:
    """True = the move surely did not arrive, False = arrived,
    None = not checkable yet or anymore (time window).
    """
    if sekunden < PRUEFEN_AB_S or sekunden > PRUEFEN_BIS_S:
        return None
    if elixir_vorher is None or elixir_jetzt is None:
        return None
    erwartet_hoechstens = elixir_vorher - kosten + sekunden * NACHLADEN_JE_SEKUNDE_MAX + TOLERANZ
    # At the elixir cap (10) a high value says nothing: 10 before, card not played -> still 10; card played
    # -> drops. That stays valid.
    return elixir_jetzt > min(erwartet_hoechstens, 10.0) + 1e-9


def methode_fuer(zugnummer: int, versuch: tuple[str, ...]) -> str:
    """Which play method applies to this move? Switches per move so both methods run under the same conditions."""
    if not versuch:
        return "tippen"
    return versuch[zugnummer % len(versuch)]


# CARD EVIDENCE. The elixir probe alone reported "fizzled" too often: the display sometimes reads half to one unit
# too high, and with cheap cards in double elixir that is enough.
#
# Direct evidence: is the played card still in ITS slot more than a second later? On saved hand frames the right
# card scores 0.7-0.96, the best WRONG deck card at most ~0.55. In between there is no verdict and elixir decides.
NOCH_DA_FARBIG = 0.62
WEG_FARBIG = 0.45
NOCH_DA_GRAU = 0.30
WEG_GRAU = 0.12


def karte_noch_da(recognizer, frame, slot: int, karte: str) -> bool | None:
    """True = the card is still in the slot (move did not arrive), False = the slot shows something else,
    None = no reliable answer.
    """
    from . import config
    from .card_recognition import _DESATURATED_THRESHOLD, _avg_saturation

    if karte is None or slot is None or not (0 <= slot < len(config.HAND_CARD_ROIS)):
        return None
    if karte not in getattr(recognizer, "templates", {}):
        return None
    x1, y1, x2, y2 = config.HAND_CARD_ROIS[slot]
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    grau = _avg_saturation(crop) < _DESATURATED_THRESHOLD
    wert = recognizer._slot_scores(crop, {karte}).get(karte)
    if wert is None:
        return None
    hoch, tief = (NOCH_DA_GRAU, WEG_GRAU) if grau else (NOCH_DA_FARBIG, WEG_FARBIG)
    if wert >= hoch:
        return True
    if wert < tief:
        return False
    return None


def urteil(elixir_sagt: bool | None, karte_da: bool | None) -> bool | None:
    """The card evidence wins; elixir decides only when the slot gives no reliable answer."""
    if karte_da is not None:
        return karte_da
    return elixir_sagt


# REFILL LOCK. A move from the SAME hand slot that was just played fizzles in 61 % of cases (<= 1 s, 549 of 893)
# or 21 % (~2 s, 344 of 1653); after ~3 s only 2 % like any other move. From ANOTHER slot: 1 %. The refilled card
# is playable only after the slide-in animation, but the bot already knows it (cycle prediction) and played it
# into nothing. Mostly hit fast double defence moves.
# Measured with recording timestamps (move to move, same slot): 0.5-1.5 s 67-71 % fizzled, 1.5-2.0 s 37 %, from
# 2.0 s 2-3 %. Hits under 2 s are almost all cases where the move before had already fizzled.
NACHRUECK_SPERRE_S = 2.0


def gesperrte_plaetze(frei_ab: list[float], jetzt: float) -> set[int]:
    """Hand slots whose card has only just moved in."""
    return {i for i, t in enumerate(frei_ab) if jetzt < t}


def ohne_gesperrte(karten: list[str], hand: list[str], gesperrt: set[int]) -> list[str]:
    """`karten` without the cards in a locked slot."""
    weg = {hand[i] for i in gesperrt if 0 <= i < len(hand)}
    return [k for k in karten if k not in weg]


def wackel_plaetze(roh: list[str], vorher: list) -> set[int]:
    """Slots whose reading changed since the last pass.

    WOBBLE LOCK: at match start the hand cards fade in; for one or two frames detection misread a card and the
    opening move placed the wrong card. 23 misreads in the first move (2.4 %), in 22 of them the reading had
    shown something else just before. So a slot is playable only after showing the same card twice in a row.
    """
    vorher = list(vorher) + [None] * 4
    return {i for i in range(min(4, len(roh)))
            if roh[i] != "unknown" and roh[i] != vorher[i]}
