"""Collect free rewards: Pass Royale, crown and event rewards. Off by default, one switch per account.

The switch is read straight from settings/<account>.yaml, so it works with every profile (also just_play) and at
once, without a restart. Rewards are collected in the lobby between two games. The steps and the safety rules (never
an offer, never a price button) are in engine/merge/belohnungen.py.
"""
from __future__ import annotations

import time

from core.konten import ist_merge
from core.laufzeit import RUNTIME, rt
from modules import Ergebnis, Kontext, Modul

ANSEHEN = "rewards_ansehen"
NEU_NACH_FEHLER_S = 3600


class Rewards(Modul):
    id = "rewards"
    label = "Belohnungen einsammeln"
    icon = "check"
    description = "Sammelt Pass-, Kronen- und Event-Belohnungen zwischen zwei Spielen ein. Kauft nie etwas."
    position = 5
    immer_dabei = True
    settings = [
        {"key": "aktiv", "type": "toggle", "label": "Belohnungen automatisch einsammeln", "default": False,
         "help": "An: Pass Royale, Kronen-Belohnungen, Events und der Pokal-Pfad werden zwischen zwei Spielen abgeholt. Gilt sofort, "
                 "auch mit Just Play. Ist das Inventar voll, wird der Rest in Juwelen umgewandelt. "
                 "„Wähle eine Belohnung“ bleibt für dich liegen. Kaufangebote werden nie angetippt."},
        {"key": "intervall_h", "type": "number", "label": "Nachsehen alle", "default": 4, "min": 1, "max": 24,
         "unit": "h"},
    ]
    metrics = [
        {"key": "belohnungen_heute", "label": "Belohnungen heute"},
    ]
    force_tasks = [
        {"id": "rewards", "label": "Belohnungen jetzt einsammeln",
         "description": "Nach dem laufenden Spiel einsammeln (nur wenn der Schalter an ist)"},
        {"id": ANSEHEN, "label": "Belohnungen nur ansehen",
         "description": "Probelauf: öffnet die Menüs und zählt, sammelt nichts ein"},
    ]
    quick_toggles = [
        {"key": "rewards.aktiv", "label": "Belohnungen",
         "description": "Pass-, Kronen- und Event-Belohnungen automatisch einsammeln (zwischen zwei Spielen)"},
    ]
    loop_nodes = [
        {"id": "rewards", "label": "Belohnungen einsammeln", "kind": "action",
         "description": "Pass Royale, Kronen und Events abholen, zurück in die Lobby", "edges": [{"to": "lobby"}]},
    ]
    _gelesen: tuple = (None, {})

    def allowed_on(self, account, meta) -> bool:
        return ist_merge(account, meta)

    def start_kennzahlen(self, ctx: Kontext) -> dict:
        return {"belohnungen_heute": rt.heute("belohnungen_heute")}

    def wert(self, key: str, default=None):
        """From the account's settings file whatever the profile is; without an entry the module default (off)."""
        std = next((s.get("default") for s in self.settings if s["key"] == key), default)
        if rt.link is None:
            return std
        try:
            pfad = rt.link.dir / "settings" / f"{rt.link.account}.yaml"
            stand = pfad.stat().st_mtime_ns
            if stand != self._gelesen[0]:
                import yaml
                d = yaml.safe_load(pfad.read_text(encoding="utf-8")) or {}
                self._gelesen = (stand, (d.get("values") or {}).get(self.id) or {})
            v = self._gelesen[1].get(key)
            return std if v is None else v
        except Exception:
            return std

    def _speicher(self) -> dict:
        return rt.fortschritt.setdefault("module", {}).setdefault(self.id, {})

    def faellig(self) -> bool:
        return self.wert("aktiv") is True and time.time() >= float(self._speicher().get("naechste", 0))

    def is_available(self, ctx: Kontext) -> bool:
        if not ist_merge(ctx.account, ctx.meta):
            return False
        if ctx.befehl:
            return getattr(ctx, "aufgabe", None) == ANSEHEN or self.wert("aktiv") is True
        return self.faellig()

    def run(self, ctx: Kontext) -> Ergebnis:
        from engine.merge.belohnungen import Sammler
        from engine.merge.mt_geraet import MTGeraet
        ansehen = getattr(ctx, "aufgabe", None) == ANSEHEN or self.wert("aktiv") is not True
        g = MTGeraet(ctx.nutzer)
        if not g.laeuft():
            return Ergebnis("nichts", "Spiel nicht offen")
        ctx.melde("Belohnungen ansehen (sammelt nichts ein)" if ansehen else "Belohnungen einsammeln")
        s = Sammler(g, lambda t: rt.log(t, action="rewards"), rt.schlaf, rt.pruefe, ansehen,
                    str(RUNTIME / "data" / "belohnungen" / f"p{ctx.nutzer}"))
        fehler = None
        try:
            z = s.lauf()
        except Exception as ex:                            # Stopp (Abbruch) geht durch
            z, fehler = dict(s.zahl, wahl_offen=s.wahl), str(ex)
            rt.log(f"BELOHNUNGEN: abgebrochen ({ex}) - Spiel wird neu geoeffnet", level="warn", action="rewards")
            g.schliessen()
            rt.schlaf(3)
            g.oeffnen()
            rt.schlaf(20)
        if not ansehen:
            self._speicher()["naechste"] = time.time() + (NEU_NACH_FEHLER_S if fehler
                                                           else float(self.wert("intervall_h") or 4) * 3600)
            for _ in range(z["pass"] + z["kronen_events"] + z["pokale"]):
                rt.heute_plus("belohnungen_heute")
            rt.speichere()
        text = (f"Pass {z['pass']}, Kronen/Events {z['kronen_events']}, Pokal-Pfad {z['pokale']}"
                + (", Wahl-Belohnungen liegen noch im Pass" if z["wahl_offen"] else "")
                + (f", Fehler: {fehler}" if fehler else ""))
        rt.log(f"BELOHNUNGEN {'gesehen' if ansehen else 'eingesammelt'}: {text}", action="rewards")
        return Ergebnis("fertig", text)


MODUL = Rewards()
