"""Account list and per-account play mode.

All account data lives in config.local.json next to main.py (git-ignored; config.example.json shows the format).
Nothing about a specific account is hard-coded.

Each account has a mode:
  ladder  ranked matches with the learning engine (engine/ladder)
  merge   merge auto-battler matches (engine/merge)
  off     the account is not played
The mode comes from the account's Control Center setting `allgemein.modus` when it is set, otherwise from the
config file. It is read again at every safe point between two matches, so switching needs no restart.

`protected: true` blocks ladder matches on that account for good, whatever the mode says.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

BOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_DATEI = Path(os.environ.get("CARD_ARENA_CONFIG") or BOT_DIR / "config.local.json")
MODI = ("ladder", "merge", "off")

_cache: dict = {"mtime": None, "daten": {}}


def laden() -> dict:
    """config.local.json (re-read when the file changes). Missing file = no accounts."""
    try:
        mt = CONFIG_DATEI.stat().st_mtime
    except OSError:
        _cache.update(mtime=None, daten={})
        return {}
    if mt != _cache["mtime"]:
        try:
            daten = json.loads(CONFIG_DATEI.read_text(encoding="utf-8-sig"))
        except ValueError as ex:
            raise SystemExit(f"{CONFIG_DATEI.name} is not valid JSON: {ex}")
        _cache.update(mtime=mt, daten=daten if isinstance(daten, dict) else {})
    return _cache["daten"]


def wert(pfad: str, default=None):
    """Top-level value by dotted path, e.g. wert('emulator.mumu_path')."""
    d = laden()
    for teil in pfad.split("."):
        if not isinstance(d, dict) or teil not in d:
            return default
        d = d[teil]
    return d


def konten() -> list[dict]:
    return [k for k in (laden().get("accounts") or []) if isinstance(k, dict) and k.get("id")]


def nutzer(meta: dict | None) -> str | None:
    emu = (meta or {}).get("emulator") or {}
    u = emu.get("android_user")
    return None if u is None else str(u)


def konto(account: str | None = None, meta: dict | None = None, android_user=None) -> dict:
    """Account entry by id, or by Android user (from meta or given). {} if unknown."""
    u = str(android_user) if android_user is not None else nutzer(meta)
    for k in konten():
        if account and k["id"] == account:
            return k
    if u is not None:
        for k in konten():
            ku = (k.get("emulator") or {}).get("android_user")
            if ku is not None and str(ku) == u:
                return k
    return {}


def _ladder(k: dict) -> dict:
    return k.get("ladder") or {}


def _merge(k: dict) -> dict:
    return k.get("merge") or {}


def geschuetzt(account: str, meta: dict | None) -> bool:
    """Ladder blocked for good: protected flag, no ladder section, or unknown account."""
    k = konto(account, meta)
    return not k or bool(k.get("protected")) or not _ladder(k)


def modus(account: str, meta: dict | None = None) -> str:
    """Current mode. Control Center setting wins over the config file; unknown -> off."""
    k = konto(account, meta)
    m = ""
    try:
        from core.laufzeit import rt
        if getattr(rt, "account", None) == account:
            m = str(rt.wert("allgemein.modus", "") or "")
    except Exception:
        m = ""
    if m not in MODI:
        m = str(k.get("mode") or "off")
    if m not in MODI:
        m = "off"
    if m == "ladder" and geschuetzt(account, meta):
        return "off"
    return m


def ladder_slot(account: str, meta: dict | None) -> str | None:
    """Engine slot of a ladder-capable account (ignores the current mode). Keys deck, card levels and trophy book."""
    if geschuetzt(account, meta):
        return None
    return str(_ladder(konto(account, meta)).get("slot") or konto(account, meta)["id"])


def pokal_slot(account: str, meta: dict | None) -> str | None:
    """Engine slot when the account plays ladder right now, else None."""
    return ladder_slot(account, meta) if modus(account, meta) == "ladder" else None


def ist_merge(account: str, meta: dict | None) -> bool:
    return modus(account, meta) == "merge"


def anfrage_karte(meta: dict | None, einstellung=None, account: str | None = None) -> tuple[str, str, str]:
    """-> (card id, display name, template in the request grid). The requests.karte setting wins."""
    if isinstance(einstellung, list):
        einstellung = einstellung[0] if einstellung else None
    karte = str(einstellung or konto(account, meta).get("request_card") or "")
    if not karte:
        return "", "", ""
    return karte, karte.replace("_", " ").title(), f"anfrage_{karte}.png"


def merge_option(profil, schluessel: str, default=None):
    """Option from the merge section of the account on Android user `profil`."""
    return _merge(konto(android_user=profil)).get(schluessel, default)


def ladder_option(slot: str, schluessel: str, default=None):
    """Option from the ladder section of the account with engine slot `slot`."""
    for k in konten():
        if not geschuetzt(k["id"], None) and str(_ladder(k).get("slot") or k["id"]) == str(slot):
            return _ladder(k).get(schluessel, default)
    return default


def ladder_konten() -> list[dict]:
    return [k for k in konten() if not geschuetzt(k["id"], None)]


# ---------------------------------------------------------------- derived tables (read once at import)
def _tabellen():
    slot, schutz, ziel, grenze = {}, {}, {}, {}
    for k in konten():
        u = (k.get("emulator") or {}).get("android_user")
        u = None if u is None else str(u)
        if geschuetzt(k["id"], None):
            if u is not None:
                schutz[u] = k.get("name") or k["id"]
            continue
        s = str(_ladder(k).get("slot") or k["id"])
        if u is not None:
            slot[u] = s
        ziel[s] = int(_ladder(k).get("trophy_goal") or 0)
        if int(_ladder(k).get("trophy_floor") or 0) > 0:
            grenze[s] = int(_ladder(k)["trophy_floor"])
    return slot, schutz, ziel, grenze


POKAL_SLOT, GESCHUETZT_NUTZER, POKAL_ZIEL, POKAL_UNTERGRENZE = _tabellen()
