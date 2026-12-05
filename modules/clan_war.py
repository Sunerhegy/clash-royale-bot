"""Clan war.

Ladder accounts: the ladder engine checks the war day in the lobby and plays open war battles (only ONE account
at a time, play right in runtime/data/dashboard/spielrecht.json). This module switches that on/off and accepts
the command.
Merge accounts: war series - plays only the FREE war decks (never ladder matches), then back to the lobby.
"""
from __future__ import annotations

import time

from core.konten import ist_merge, pokal_slot
from core.laufzeit import rt
from modules import Ergebnis, Kontext, Modul


class ClanWar(Modul):
    id = "clan_war"
    label = "Clan-Krieg"
    icon = "flag"
    description = "Clan-Krieg: offene Kriegskämpfe spielen (nur freie Decks, kostet keine Pokale)."
    position = 20
    standard_an = False
    settings = [
        {"key": "aktiv", "type": "toggle", "label": "Clan-Krieg spielen", "default": False},
        {"key": "intervall_h", "type": "number", "label": "Merge accounts: check war every",
         "default": 3, "min": 1, "max": 24, "unit": "h",
         "help": "Auf den Pokal-Accounts prüft die Engine selbst (Kriegstag, offene Kämpfe)."},
    ]
    metrics = [
        {"key": "war_battles_left", "label": "Kriegskämpfe offen"},
    ]
    force_tasks = [
        {"id": "clan_war", "label": "Clan-Krieg jetzt prüfen",
         "description": "An der nächsten sicheren Stelle den Kriegstag prüfen und freie Kämpfe spielen"},
    ]
    loop_nodes = [
        {"id": "clan_war", "label": "Clan-Krieg", "kind": "action",
         "description": "Kriegstag prüfen, freie Kriegsdecks spielen, zurück in die Lobby",
         "edges": [{"to": "lobby"}]},
    ]

    def is_available(self, ctx: Kontext) -> bool:
        if pokal_slot(ctx.account, ctx.meta) is not None:
            return False  # done by the ladder engine in the lobby
        if not ist_merge(ctx.account, ctx.meta) or not self.wert("aktiv"):
            return False
        if ctx.befehl:
            return True
        return time.time() - float(ctx.speicher.get("zuletzt", 0)) > float(self.wert("intervall_h") or 3) * 3600

    def run(self, ctx: Kontext) -> Ergebnis:
        from core import bruecke
        from engine.ladder import clan_ablauf
        from engine.merge import krieg_serie
        from engine.merge.mt_geraet import MTGeraet
        bruecke.mt_einhaengen()
        bruecke.zeit_patchen(clan_ablauf)
        ctx.melde("Clan-Krieg: spiele freie Kriegsdecks")
        ctx.speicher["zuletzt"] = time.time()
        rt.speichere()
        try:
            krieg_serie.main(ctx.nutzer)
        except Exception as ex:                            # Stopp (Abbruch) geht durch
            rt.log(f"KRIEG: Serie abgebrochen ({ex})", level="warn", action="clan_war")
        ctx.melde("Clan-Krieg fertig – zurück in die Lobby")
        clan_ablauf.zurueck_zur_lobby(bruecke.MTSteuerung(MTGeraet(ctx.nutzer)), bruecke.engine_log)
        return Ergebnis("fertig", "Kriegsserie beendet")


MODUL = ClanWar()
