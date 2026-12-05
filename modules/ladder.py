"""Ladder matches with the learning engine (engine/ladder/learn.py), only on accounts in ladder mode.

The engine plays lobby -> battle -> match -> result/rewards -> lobby and handles the clan tasks in the lobby
(requests, clan war; controlled by the modules requests and clan_war). Protected accounts never play ladder.
"""
from __future__ import annotations

import time

from core.konten import POKAL_UNTERGRENZE, POKAL_ZIEL, pokal_slot
from core.laufzeit import rt
from modules import Ergebnis, Kontext, Modul


def _pokale(slot: str) -> int | None:
    try:
        from engine.ladder import pokale
        v = pokale.laden().get(slot, {}).get("pokale")
        return None if v is None else int(v)
    except Exception:
        return None


class Ladder(Modul):
    id = "ladder"
    label = "Pokalspiele"
    icon = "start"
    description = "Spielt Pokalspiele (Ladder) mit der lernenden KI; in der Lobby zuerst Anfrage und Clan-Krieg."
    position = 30
    settings = [
        {"key": "aktiv", "type": "toggle", "label": "Pokalspiele spielen", "default": True,
         "help": "Aus: der Bot tippt nie „Kämpfen“, erledigt aber weiter Anfrage und Clan-Krieg in der Lobby."},
        {"key": "ziel", "type": "number", "label": "Pokal-Ziel", "default": 0, "min": 0, "max": 10000,
         "unit": "Pokale", "help": "Nur Anzeige (Fortschrittsbalken). 0 = Standard des Accounts "
                                   "(config.local.json: ladder.trophy_goal)."},
        {"key": "untergrenze", "type": "number", "label": "Pokal-Untergrenze", "default": 0, "min": 0, "max": 10000,
         "unit": "Pokale", "help": "Darunter keine Pokalspiele mehr, nur noch Clan-Aufgaben. 0 = aus. "
                                   "Zusaetzlich gilt die Untergrenze aus config.local.json (ladder.trophy_floor)."},
        {"key": "neustart_nach_fehler_s", "type": "number", "label": "Neustart der Engine nach Fehler",
         "default": 30, "min": 5, "max": 600, "unit": "s"},
    ]
    metrics = [
        {"key": "trophies", "label": "Pokale", "goal_key": "trophies_goal"},
        {"key": "wins_today", "label": "Siege heute"},
        {"key": "losses_today", "label": "Niederlagen heute"},
        {"key": "unklar_heute", "label": "Ungewertet heute"},
    ]
    loop_nodes = [
        {"id": "ladder", "label": "Pokalspiel: Kämpfen", "kind": "mode",
         "description": "In der Lobby „Kämpfen“ tippen (nur Pokal-Accounts)", "edges": [{"to": "ladder_match"}]},
        {"id": "ladder_match", "label": "Match läuft", "kind": "action",
         "description": "Karten spielen: Taktik, Profi-Berater, Policy", "edges": [{"to": "ergebnis"}]},
        {"id": "ergebnis", "label": "Ergebnis + Belohnungen", "kind": "action",
         "description": "Sieg/Niederlage werten, lernen (TRAIN), Belohnungen wegtippen", "edges": [{"to": "lobby"}]},
    ]

    def allowed_on(self, account, meta) -> bool:
        return pokal_slot(account, meta) is not None

    def _slot(self, ctx: Kontext) -> str:
        return pokal_slot(ctx.account, ctx.meta)

    def ziel(self, slot: str) -> int:
        return int(self.wert("ziel") or 0) or POKAL_ZIEL.get(slot, 0)

    def start_kennzahlen(self, ctx: Kontext) -> dict:
        slot = self._slot(ctx)
        kz = {"trophies_goal": self.ziel(slot), "wins_today": rt.heute("wins_today"),
              "losses_today": rt.heute("losses_today"), "unklar_heute": rt.heute("unklar_heute")}
        p = _pokale(slot)
        if p is not None:
            kz["trophies"] = p
        return kz

    def apply(self, ctx: Kontext) -> None:
        from engine.ladder import config
        slot = self._slot(ctx)
        config.NUR_CLANKRIEG = not bool(self.wert("aktiv"))
        grenze = max(int(self.wert("untergrenze") or 0), POKAL_UNTERGRENZE.get(slot, 0))
        config.POKAL_UNTERGRENZE = {slot: grenze} if grenze > 0 else {}
        rt.kennzahl(trophies_goal=self.ziel(slot))

    def run(self, ctx: Kontext) -> Ergebnis:
        from core import bruecke, geraet as g, startfenster
        from core.ablauf import ModusWechsel, lobby_haken
        from core.selbstheilung import heilen, vorbereiten

        slot = self._slot(ctx)
        instanz = "" if slot == "1" else f"_{slot}"
        while True:
            if not vorbereiten():
                rt.warte_bis(time.time() + 60, "selbstheilung", "Emulator/Spiel nicht bereit – neuer Versuch in 60 s")
                continue
            startfenster.abwarten()  # on every (re)start of the engine: it loads the detector
            rt.melde("start", "Lade Erkennung und KI (Pokalspiele)")
            from engine.ladder import learn
            bruecke.cr_einhaengen(slot, lobby_haken)
            self.apply(ctx)
            try:
                learn.run(0, serial=g.geraet.adb_ziel, instance=instanz, use_fast_capture=False,
                          display_id=g.display_token(), android_user_id=ctx.nutzer)
                rt.log("ENGINE: Spiel-Loop beendet – starte neu", level="warn", action="engine")
            except ModusWechsel as w:
                return Ergebnis("weiter", str(w))
            except Exception as ex:  # abort (stop) is a BaseException and passes through
                import traceback
                rt.log(f"ENGINE-FEHLER: {ex}\n{traceback.format_exc(limit=6)}", level="error", action="engine")
                if rt.link is not None:
                    from core.selbstheilung import bild
                    rt.link.error(f"Engine-Fehler: {ex}", recoverable=True, image=rt.jpeg(bild(), 540, 70))
                heilen(f"Engine-Fehler: {ex}")
            finally:
                bruecke.cr_aufraeumen(slot)
            rt.warte_bis(time.time() + float(self.wert("neustart_nach_fehler_s") or 30), "selbstheilung",
                         "Engine wird neu gestartet")


MODUL = Ladder()
