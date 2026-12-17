"""Modules = game tasks of the bot.

Every file in modules/ (except __init__ and files starting with _) defines `MODUL = <class>()`.
A module describes itself; publish.py builds manifest, settings sections, metrics, commands, the flow
(mode_loop) in the preset and the line in data/modes.md from it:

    id            unique ID (= line in data/modes.md = node in the flow = section in the Custom tab)
    label, icon, description
    art           "modus" (part of the order) or "einstellung" (settings/metrics only, no step)
    position      default place in the order (smaller = earlier)
    standard_an   enabled in the default flow?
    settings      [{key, type, label, default, min, max, unit, help, options}]  key without module prefix
    metrics       [{key, label, unit, goal_key}]  metrics (header and account card)
    force_tasks   [{id, label, description}]  quick commands in the Live tab
    loop_nodes    [{id, label, kind, description, edges: [{to, kind, label}]}]  first node = entry (id = module id)
    allowed_on(account, meta)  FIXED rule: may the module run on this account at all? (code, not switchable)
    is_available(ctx)          useful/due now?
    apply(ctx)                 push settings into the engine (start and after reload_settings)
    run(ctx) -> result         plays; reacts to stop and pause via rt.schlaf/rt.sicherer_punkt

New module: add a file, run `python main.py --publish`, and it appears in the dashboard.
"""
from __future__ import annotations

import importlib
import pkgutil
import time
from dataclasses import dataclass

from core.laufzeit import rt


@dataclass
class Ergebnis:
    status: str = "fertig"  # fertig | nichts (nothing to do) | weiter (another module's turn) | halt (user needed)
    text: str = ""


class Kontext:
    """What a module gets while running."""

    def __init__(self, modul: "Modul", account: str, meta: dict, befehl: bool = False):
        self.modul = modul
        self.account = account
        self.meta = meta or {}
        self.rt = rt
        self.link = rt.link
        self.befehl = befehl
        self.start = time.time()

    @property
    def nutzer(self) -> str | None:
        from core.konten import nutzer
        return nutzer(self.meta)

    def wert(self, key: str, default=None):
        return self.modul.wert(key, default)

    def melde(self, activity: str, knoten: str | None = None, status: str = "running") -> None:
        rt.melde(knoten or self.modul.id, activity, status=status)

    def log(self, text: str, **kw) -> None:
        rt.log(text, **kw)

    @property
    def speicher(self) -> dict:
        """Persistent storage of the module (runtime/fortschritt/<account>.json)."""
        return rt.fortschritt.setdefault("module", {}).setdefault(self.modul.id, {})


class Modul:
    id = ""
    label = ""
    icon = "gamepad"
    description = ""
    art = "modus"
    position = 100
    standard_an = True
    immer_dabei = False  # True: runs even if a saved order does not list it (the module has its own switch)
    settings: list[dict] = []
    metrics: list[dict] = []
    force_tasks: list[dict] = []
    quick_toggles: list[dict] = []  # [{key, label, description}] switch in the account header of the dashboard
    loop_nodes: list[dict] = []

    # ------------------------------------------------------------------ description
    def knoten(self) -> list[dict]:
        if self.art != "modus":
            return []
        if self.loop_nodes:
            return self.loop_nodes
        return [{"id": self.id, "label": self.label, "kind": "mode", "edges": [{"to": "lobby"}]}]

    def knoten_ids(self) -> list[str]:
        return [k["id"] for k in self.knoten()]

    def wert(self, key: str, default=None):
        if default is None:
            default = next((s.get("default") for s in self.settings if s["key"] == key), None)
        return rt.wert(f"{self.id}.{key}", default)

    def start_kennzahlen(self, ctx: Kontext) -> dict:
        return {}

    # ------------------------------------------------------------------ Verhalten
    def allowed_on(self, account: str, meta: dict | None) -> bool:
        return True

    def is_available(self, ctx: Kontext) -> bool:
        return True

    def apply(self, ctx: Kontext) -> None:
        pass

    def run(self, ctx: Kontext) -> Ergebnis:
        return Ergebnis("nichts")

    def __repr__(self) -> str:
        return f"<Modul {self.id}>"


def alle() -> list[Modul]:
    """All modules from modules/*.py, sorted by default position."""
    gefunden = []
    for info in pkgutil.iter_modules(__path__):
        if info.name.startswith("_"):
            continue
        mod = importlib.import_module(f"{__name__}.{info.name}")
        m = getattr(mod, "MODUL", None)
        if isinstance(m, Modul) and m.id:
            gefunden.append(m)
    ids = [m.id for m in gefunden]
    doppelt = {i for i in ids if ids.count(i) > 1}
    if doppelt:
        raise SystemExit(f"Modul-IDs doppelt: {sorted(doppelt)}")
    return sorted(gefunden, key=lambda m: (m.position, m.id))


def modi(module: list[Modul]) -> list[Modul]:
    return [m for m in module if m.art == "modus"]
