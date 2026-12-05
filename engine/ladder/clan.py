"""Clan tasks: request cards and play clan war.

1. **Request as soon as possible.** The game allows a new card request only after a cooldown, and sources
   disagree on its length, so the bot does NOT rely on a number: it checks whether the request button is free
   and otherwise reads the remaining time from the screen. `ANFRAGE_ABSTAND` is only the check interval.

2. **Check clan war once a day and then play all four battles.** Only ONE account may be in war at a time (see
   spielrecht.py); the others keep playing ladder in the meantime.

This module keeps the bookkeeping. The screen flows are in clan_ablauf.py so they can be tested on their own.
"""

from __future__ import annotations

import json
import os
import time

STATUS = os.path.join("data", "clan_aufgaben.json")

# How often the clan is checked at all for whether a request is allowed. Shorter than the shortest
# reported wait (7 h), so no free request stays unused for long.
ANFRAGE_ABSTAND = 30 * 60
# a read remaining time counts as binding this long (no check before)
ANFRAGE_SPERRE_PUFFER = 60
# once a day means: again after this many hours at the earliest
KRIEG_PRUEFUNG_ABSTAND = 6 * 3600
KRIEGSSPIELE_PRO_TAG = 4


def _pfad(pfad: str | None = None) -> str:
    pfad = pfad or STATUS
    if not os.path.isabs(pfad):
        pfad = os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "runtime"), pfad)
    return pfad


def laden(pfad: str | None = None) -> dict:
    try:
        with open(_pfad(pfad), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _sperre(p: str):
    """All bots write to the same file. Without a lock the rename fails on Windows with 'access denied' (three
    processes at the same time on start).
    """
    try:
        import filelock
        return filelock.FileLock(p + ".lock", timeout=10)
    except Exception:  # noqa: BLE001 -- without filelock as before
        import contextlib
        return contextlib.nullcontext()


def speichern(daten: dict, pfad: str | None = None) -> None:
    p = _pfad(pfad)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f"{p}.tmp.{os.getpid()}"
    with _sperre(p):
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(daten, f, ensure_ascii=False, indent=1)
        for versuch in range(5):
            try:
                os.replace(tmp, p)
                return
            except PermissionError:
                time.sleep(0.2 * (versuch + 1))
        raise


def _konto(daten: dict, konto: str) -> dict:
    return daten.setdefault(str(konto), {})


def _tag(jetzt: float) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(jetzt))


# ---------------------------------------------------------------------------
# Request cards
# ---------------------------------------------------------------------------

def anfrage_faellig(konto: str, jetzt: float | None = None, pfad: str | None = None) -> bool:
    """Check the clan now for whether a request is possible?"""
    jetzt = jetzt if jetzt is not None else time.time()
    eintrag = laden(pfad).get(str(konto), {})
    frei_ab = eintrag.get("anfrage_frei_ab")
    if frei_ab and jetzt < float(frei_ab):
        return False  # remaining time from the screen still running
    return jetzt - float(eintrag.get("zuletzt_nachgesehen", 0)) >= ANFRAGE_ABSTAND


def notiere_anfrage(konto: str, erfolg: bool, restzeit: float | None = None,
                    jetzt: float | None = None, pfad: str | None = None) -> dict:
    """Record the result of a request attempt.

    `restzeit` in seconds if the screen showed a countdown.
    """
    jetzt = jetzt if jetzt is not None else time.time()
    daten = laden(pfad)
    e = _konto(daten, konto)
    e["zuletzt_nachgesehen"] = jetzt
    if erfolg:
        e["letzte_anfrage"] = jetzt
        e["anfragen_gesamt"] = int(e.get("anfragen_gesamt", 0)) + 1
        e.pop("anfrage_frei_ab", None)
    if restzeit is not None:
        e["anfrage_frei_ab"] = jetzt + float(restzeit) + ANFRAGE_SPERRE_PUFFER
        e["zuletzt_gesehene_restzeit"] = float(restzeit)
    speichern(daten, pfad)
    return e


# ---------------------------------------------------------------------------
# Clankrieg
# ---------------------------------------------------------------------------

def krieg_faellig(konto: str, jetzt: float | None = None, pfad: str | None = None) -> bool:
    """Check once a day, and continue while games are open today and the last attempt found some."""
    jetzt = jetzt if jetzt is not None else time.time()
    e = laden(pfad).get(str(konto), {})
    # Countdown read until the next day section: checking earlier is pointless.
    if e.get("krieg_naechste") and jetzt < float(e["krieg_naechste"]):
        return False
    if e.get("krieg_naechste"):
        # Countdown expired: new section, check. Comes BEFORE the day count, because a battle day changes at noon, not at
        # midnight (otherwise a battle day would only be played after midnight).
        return True
    heute = e.get("krieg_tag") == _tag(jetzt)
    if heute and int(e.get("krieg_gespielt", 0)) >= KRIEGSSPIELE_PRO_TAG:
        return False        # alle vier erledigt
    if heute and e.get("krieg_nichts_zu_tun"):
        # Already checked today, nothing there: only again after the lock.
        return jetzt - float(e.get("krieg_zuletzt_gesehen", 0)) >= KRIEG_PRUEFUNG_ABSTAND
    if heute and e.get("krieg_nichts_zu_tun") is False:
        # War is running today and decks are open: next war battle right away, not after 6 h.
        return True
    return jetzt - float(e.get("krieg_zuletzt_gesehen", 0)) >= KRIEG_PRUEFUNG_ABSTAND or not heute


def offene_kriegsspiele(konto: str, jetzt: float | None = None, pfad: str | None = None) -> int:
    jetzt = jetzt if jetzt is not None else time.time()
    e = laden(pfad).get(str(konto), {})
    if e.get("krieg_tag") != _tag(jetzt):
        return KRIEGSSPIELE_PRO_TAG
    if e.get("krieg_naechste") and jetzt >= float(e["krieg_naechste"]):
        return KRIEGSSPIELE_PRO_TAG  # new section since the last look
    return max(0, KRIEGSSPIELE_PRO_TAG - int(e.get("krieg_gespielt", 0)))


def notiere_kriegspruefung(konto: str, etwas_zu_tun: bool, jetzt: float | None = None,
                           pfad: str | None = None, naechste_in: float | None = None,
                           art: str | None = None) -> dict:
    """`naechste_in`: seconds until the next day section (countdown at the top of the war screen); no check before.
    `art`: "training", "krieg" or "unklar".
    """
    jetzt = jetzt if jetzt is not None else time.time()
    daten = laden(pfad)
    e = _konto(daten, konto)
    if e.get("krieg_naechste") and jetzt >= float(e["krieg_naechste"]):
        # New section (battle day changed): counting starts over.
        e["krieg_gespielt"] = 0
    if naechste_in:
        e["krieg_naechste"] = jetzt + float(naechste_in) + 300
    elif etwas_zu_tun:
        # War game started: no old wait anymore, after the match go on with the next deck.
        e.pop("krieg_naechste", None)
    if art:
        e["krieg_art"] = art
    if e.get("krieg_tag") != _tag(jetzt):
        e["krieg_tag"] = _tag(jetzt)
        e["krieg_gespielt"] = 0
    e["krieg_zuletzt_gesehen"] = jetzt
    e["krieg_nichts_zu_tun"] = not etwas_zu_tun
    speichern(daten, pfad)
    return e


def notiere_krieg_erledigt(konto: str, naechste_in: float | None = None,
                           jetzt: float | None = None, pfad: str | None = None) -> dict:
    """All four war decks are used (clocks in the battle window). Check again only on the next battle day,
    which starts when the countdown on the war screen runs out, not at midnight.
    """
    jetzt = jetzt if jetzt is not None else time.time()
    daten = laden(pfad)
    e = _konto(daten, konto)
    e["krieg_tag"] = _tag(jetzt)
    e["krieg_gespielt"] = KRIEGSSPIELE_PRO_TAG
    e["krieg_zuletzt_gesehen"] = jetzt
    e["krieg_nichts_zu_tun"] = True
    e["krieg_naechste"] = jetzt + float(naechste_in if naechste_in else 6 * 3600) + 300
    speichern(daten, pfad)
    return e


def notiere_kriegsspiel(konto: str, jetzt: float | None = None, pfad: str | None = None) -> int:
    """Book a played war game. Returns today's count."""
    jetzt = jetzt if jetzt is not None else time.time()
    daten = laden(pfad)
    e = _konto(daten, konto)
    if e.get("krieg_tag") != _tag(jetzt):
        e["krieg_tag"] = _tag(jetzt)
        e["krieg_gespielt"] = 0
    e["krieg_gespielt"] = int(e.get("krieg_gespielt", 0)) + 1
    e["krieg_zuletzt_gesehen"] = jetzt
    e["krieg_nichts_zu_tun"] = False
    speichern(daten, pfad)
    return e["krieg_gespielt"]
