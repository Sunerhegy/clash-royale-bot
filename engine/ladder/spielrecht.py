"""Only ONE account plays at a time.

All profiles run in the same emulator on the same machine. Two simultaneous matches mean double troop
detection (~1.4 s CPU per frame each), laggy input and, at worst, two bots reading the same screen.

The play right is a small file with owner and timestamp:

- `anfordern(konto)` returns True if this account may play. The right is free if nobody holds it OR the
  owner has not reported for `FRIST` seconds (a crashed bot would block forever otherwise).
- `halten(konto)` renews the timestamp; call it every round during a match.
- `freigeben(konto)` releases it after the match.

Access uses the same lock file technique as the shared policy checkpoint (filelock).
"""

from __future__ import annotations

import json
import os
import time

DATEI = os.path.join("data", "dashboard", "spielrecht.json")
# How long a play right stays valid without a new sign of life. A match lasts at most about five
# minutes and the loop reports every second, so 90 s is far beyond any normal pause but short enough
# that a crashed bot does not hold up the others for long.
FRIST = 90.0


def _pfad(pfad: str | None = None) -> str:
    pfad = pfad or DATEI
    if not os.path.isabs(pfad):
        pfad = os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "runtime"), pfad)
    return pfad


def _lesen(pfad: str) -> dict:
    try:
        with open(pfad, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _schreiben(pfad: str, daten: dict) -> None:
    os.makedirs(os.path.dirname(pfad), exist_ok=True)
    tmp = f"{pfad}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(daten, f)
    os.replace(tmp, pfad)


def _mit_sperre(pfad: str):
    try:
        import filelock
        return filelock.FileLock(pfad + ".lock", timeout=5)
    except Exception:  # noqa: BLE001 -- without filelock it continues unsynchronised
        import contextlib
        return contextlib.nullcontext()


def inhaber(pfad: str | None = None, jetzt: float | None = None) -> tuple[str | None, float]:
    """(account, seconds since the last sign of life). Account None = free."""
    p = _pfad(pfad)
    daten = _lesen(p)
    konto = daten.get("konto")
    if not konto:
        return None, 0.0
    alter = (jetzt if jetzt is not None else time.time()) - float(daten.get("zeit", 0))
    if alter > FRIST:
        return None, alter
    return str(konto), alter


def anfordern(konto: str, pfad: str | None = None, jetzt: float | None = None) -> bool:
    """Darf dieser Account jetzt ein Match starten?"""
    konto = str(konto)
    p = _pfad(pfad)
    jetzt = jetzt if jetzt is not None else time.time()
    with _mit_sperre(p):
        daten = _lesen(p)
        alt = daten.get("konto")
        alter = jetzt - float(daten.get("zeit", 0) or 0)
        if alt and str(alt) != konto and alter <= FRIST:
            return False
        seit = daten.get("seit", jetzt) if str(alt) == konto else jetzt
        _schreiben(p, {"konto": konto, "zeit": jetzt, "seit": seit})
    return True


def halten(konto: str, pfad: str | None = None, jetzt: float | None = None) -> bool:
    """Sign of life during a match. False if the right now belongs to another account
    (then stop playing).
    """
    return anfordern(konto, pfad, jetzt)


def freigeben(konto: str, pfad: str | None = None) -> None:
    konto = str(konto)
    p = _pfad(pfad)
    with _mit_sperre(p):
        if _lesen(p).get("konto") == konto:
            _schreiben(p, {"konto": None, "zeit": 0, "zuletzt": konto, "ende": time.time()})
