"""Self-healing during a run: is the emulator running, is the game open in the account's profile?

Only for the own account (own Android profile on the own instance). Never an excluded instance, never another
profile, never "reload" (that logs the user out on the phone). In dry-run mode it only checks, nothing is started.
"""
from __future__ import annotations

from core import geraet as g
from core.laufzeit import rt


def bild():
    """Current image of the account (BGR) or None."""
    try:
        tok = g.display_token()
        return g.screencap(tok) if tok else None
    except Exception:
        return None


def vorbereiten() -> bool:
    """Before playing: get emulator and app ready. -> True if play can start."""
    rt.melde("start", "Prüfe Emulator und Spiel")
    if not g.emulator_starten():
        return False
    if not g.app_offen():
        rt.melde("selbstheilung", "Öffne Spiel im Profil des Accounts")
        if not g.app_oeffnen():
            return False
    return True


def heilen(grund: str) -> bool:
    """Engine stuck: check emulator/app and reopen if needed. The engine returns to the lobby itself."""
    rt.log(f"SELBSTHEILUNG: {grund}", level="warn", action="selbstheilung")
    rt.melde("selbstheilung", f"Selbstheilung: {grund}")
    if not g.emulator_starten():
        return False
    if not g.app_offen():
        return g.app_oeffnen()
    return True
