"""Main loop of one account: modules in the configured order.

Ladder account: the order contains the ladder module; the engine runs continuously and handles requests/clan war
                in the lobby itself (the modules requests/clan_war only provide switches and commands).
Merge account:  requests and clan war when due; in between the merge mode until the next safe point.

The account mode (config.local.json or the dashboard setting allgemein.modus) picks the game module. A module that
is not allowed on the account (allowed_on) never runs, even if it is switched on in the dashboard (warning in the
log).
"""
from __future__ import annotations

import time

from core.laufzeit import rt

# Game-mode modules switched by the account mode (core/konten.modus).
MODUS_MODULE = {"ladder": "ladder", "merge": "merge"}


class ModusWechsel(BaseException):
    """The account mode changed: leave the running mode at the next safe point. BaseException so the engine's
    broad `except Exception` handlers let it through."""


_zustand = {"module": [], "account": "-", "meta": {}, "letzte_erkennung": 0.0}

# core nodes (for publish.py)
KERN_KNOTEN = [
    {"id": "start", "label": "Start", "kind": "start"},
    {"id": "startfenster", "label": "Startfenster (GPU)", "kind": "wait",
     "description": "Gestaffelter Start: zwischen zwei Bot-Starts liegt eine Mindestpause"},
    {"id": "selbstheilung", "label": "Selbstheilung", "kind": "action",
     "description": "Emulator/Spiel öffnen, zurück in die Lobby – sonst Frage mit Bild"},
    {"id": "lobby", "label": "Lobby – was ist dran?", "kind": "check",
     "description": "Sichere Stelle: Pause, Befehle, Accounts prüfen, dann das erste fällige Modul"},
    {"id": "discovery", "label": "Accounts prüfen", "kind": "action",
     "description": "Emulator-Profile nach Spiel-Accounts durchsuchen (nur lesen)"},
    {"id": "pause_lobby", "label": "Geparkt (Pause/Zeitfenster)", "kind": "wait",
     "description": "Laufendes Match fertig, dann in der Lobby warten"},
    {"id": "warten", "label": "Warten", "kind": "wait", "description": "Nichts fällig – kurz warten, dann neu prüfen"},
]


def einrichten(module, account: str, meta: dict) -> None:
    _zustand.update(module=module, account=account, meta=meta or {})


def erlaubte(module=None) -> list:
    module = module if module is not None else _zustand["module"]
    return [m for m in module if m.allowed_on(_zustand["account"], _zustand["meta"])]


def reihenfolge() -> list:
    """Enabled game modes in the configured order (allowed ones only; blocked -> warning)."""
    from modules import modi
    nach = {m.id: m for m in modi(_zustand["module"])}
    liste = rt.wert("allgemein.reihenfolge") or [{"id": m.id, "enabled": m.standard_an} for m in nach.values()]
    erlaubt = {m.id for m in erlaubte()}
    folge = []
    from core.konten import modus
    aktuell = modus(_zustand["account"], _zustand["meta"])
    ids = [it.get("id") if isinstance(it, dict) else str(it) for it in liste]
    liste = list(liste) + [{"id": m} for m in MODUS_MODULE if m not in ids and m in nach]
    # modules with their own on/off switch also run if a saved order does not know them yet
    liste = [{"id": m.id} for m in nach.values() if m.immer_dabei and m.id not in ids] + liste
    for it in liste:
        mid = it.get("id") if isinstance(it, dict) else str(it)
        an = it.get("enabled", True) if isinstance(it, dict) else True
        if mid in MODUS_MODULE:
            an = MODUS_MODULE[mid] == aktuell          # the account mode decides, not the list switch
        if not an or mid not in nach:
            continue
        if mid not in erlaubt:
            if mid not in _zustand.setdefault("gewarnt", set()):
                _zustand["gewarnt"].add(mid)
                rt.log(f"SPERRE: Modul {mid} ist auf {_zustand['account']} fest verboten – übersprungen "
                       f"(Schalter im Dashboard ändert das nicht)", level="warn", action="sperre")
            continue
        folge.append(nach[mid])
    return folge


def _kontext(m, befehl=False, aufgabe=None):
    from modules import Kontext
    ctx = Kontext(m, _zustand["account"], _zustand["meta"], befehl)
    ctx.aufgabe = aufgabe                                  # id of the forced task (a module may offer several)
    return ctx


def anderes_faellig(ausser: str) -> bool:
    """Is another module in the order due now? (for modules that hand over at safe points)"""
    for m in reihenfolge():
        if m.id != ausser and m.is_available(_kontext(m)):
            return True
    return False


def lobby_haken() -> None:
    """Safe point in the lobby: account check by command or interval."""
    laeuft = getattr(rt, "modul_id", None)
    if laeuft in MODUS_MODULE:
        from core.konten import modus
        neu = modus(_zustand["account"], _zustand["meta"])
        if MODUS_MODULE[laeuft] != neu:
            rt.log(f"MODE: {MODUS_MODULE[laeuft]} -> {neu} (takes effect now, no restart)", action="modus")
            raise ModusWechsel(f"mode is now {neu}")
    befehl = rt.nimm_aufgabe("discovery")
    takt = float(rt.wert("allgemein.erkennung_intervall_min", 30) or 0) * 60
    if befehl or (takt > 0 and time.time() - _zustand["letzte_erkennung"] > takt):
        _zustand["letzte_erkennung"] = time.time()
        rt.melde("discovery", "Prüfe Accounts (nur lesen)")
        try:
            from discovery import erkennen
            erkennen(rt.link, quelle="befehl" if befehl else "intervall")
        except Exception as ex:
            rt.log(f"DISCOVERY fehlgeschlagen: {ex}", level="warn", action="discovery")


def _knoten_modul(aufgabe: str):
    for m in erlaubte():
        if aufgabe == m.id or aufgabe in m.knoten_ids() or any(b["id"] == aufgabe for b in m.force_tasks):
            return m
    return None


def laufen() -> None:
    """Ends only by abort (stop) or error."""
    from core.selbstheilung import vorbereiten
    _zustand["letzte_erkennung"] = time.time()  # main.py already checked at start
    while not vorbereiten():
        rt.warte_bis(time.time() + 60, "selbstheilung", "Emulator/Spiel nicht bereit – neuer Versuch in 60 s")
    while True:
        rt.sicherer_punkt()
        rt.melde("lobby", "Lobby – was ist dran?")
        lobby_haken()
        aufgabe = rt.naechste_aufgabe()
        if aufgabe:
            m = _knoten_modul(aufgabe)
            if m is None:
                rt.log(f"BEFEHL {aufgabe}: auf diesem Account nicht möglich – ignoriert", level="warn",
                       action="force_task")
            else:
                ctx = _kontext(m, befehl=True, aufgabe=aufgabe)
                if m.is_available(ctx):
                    rt.modul_id = m.id
                    erg = m.run(ctx)
                    rt.log(f"BEFEHL {aufgabe} fertig: {erg.status} {erg.text}".strip(), action="force_task")
                else:
                    rt.log(f"BEFEHL {aufgabe}: gerade nicht möglich", action="force_task")
            continue
        if not rt.im_zeitfenster():
            rt.warte_bis(time.time() + 60, "pause_lobby", "Außerhalb des Spielzeitfensters – warte")
            continue
        lief = False
        for m in reihenfolge():
            rt.sicherer_punkt()
            ctx = _kontext(m)
            if not m.is_available(ctx):
                continue
            rt.modul_id = m.id
            erg = m.run(ctx)
            rt.modul_id = None
            lief = lief or erg.status != "nichts"
            if erg.status == "weiter" or rt.aufgabe_wartet():
                break
        if not lief:
            rt.warte_bis(time.time() + 120, "warten", "Nichts fällig – prüfe in 2 min wieder")
