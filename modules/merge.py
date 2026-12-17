"""Merge mode (auto-battler), only on accounts in merge mode.

Engine: engine/merge/mt_ki.py (MTKI on top of mt_bot.py). "Battle" is tapped only if the merge mode star is detected
next to it, otherwise no tap (never a ladder match). "Another device is connecting" = the user is on the phone:
the bot NEVER taps "reload" but waits until the user is done.
Between two games (merge lobby) is the safe point: pause, commands, requests/clan war, account checks.
"""
from __future__ import annotations

import os
import time

from core.konten import ist_merge
from core.laufzeit import rt
from modules import Ergebnis, Kontext, Modul

PHASE_KNOTEN = {
    "lobby_kombo": ("merge", "Merge-Lobby: Kämpfen"),
    "platzierung": ("mt_platzierung", "Platzierungsphase: Einheiten kaufen und stellen"),
    "kampf": ("mt_kampf", "Kampfphase läuft"),
    "ergebnis": ("mt_ergebnis", "Ergebnis – O.K."),
    "ausgeschieden": ("mt_ergebnis", "Ausgeschieden – Verlassen"),
    "lobby_falsch": ("mt_halt", "Lobby steht nicht auf Merge-Modus – kein Tipp"),
    "unbekannt": ("selbstheilung", "Unbekannter Bildschirm"),
}


class Wechsel(Exception):
    """Safe point in the merge lobby: another module's turn (or play window closed)."""


class MergeTactics(Modul):
    id = "merge"
    label = "Merge-Modus"
    icon = "flow"
    description = "Spielt Merge-Modus auf Merge-Accounts (nie Pokalspiele)."
    position = 40
    settings = [
        {"key": "handy_pruefen_s", "type": "number", "label": "Anderes Gerät: neu prüfen alle", "default": 60,
         "min": 15, "max": 900, "unit": "s",
         "help": "„Ein anderes Gerät verbindet sich“: der Bot tippt nie „Neu laden“. Er fragt dich und prüft in "
                 "diesem Abstand, ob du wieder frei gegeben hast."},
    ]
    metrics = [
        {"key": "kombo_spiele_heute", "label": "Kombo-Spiele heute"},
        {"key": "platz_letzter", "label": "Letzter Platz"},
        {"key": "platz_schnitt", "label": "Ø Platz (20)"},
    ]
    loop_nodes = [
        {"id": "merge", "label": "Merge-Modus: Kämpfen", "kind": "mode",
         "description": "Nur mit Merge-Stern neben „Kämpfen“", "edges": [{"to": "mt_platzierung"}]},
        {"id": "mt_platzierung", "label": "Platzierungsphase", "kind": "action",
         "description": "Einheiten kaufen, verkaufen und aufstellen", "edges": [{"to": "mt_kampf"}]},
        {"id": "mt_kampf", "label": "Kampfphase", "kind": "action",
         "edges": [{"to": "mt_platzierung", "kind": "if", "label": "nächste Runde"},
                   {"to": "mt_ergebnis", "kind": "else", "label": "Spiel vorbei"}]},
        {"id": "mt_ergebnis", "label": "Ergebnis / Platz", "kind": "action", "edges": [{"to": "lobby"}]},
        {"id": "mt_handy", "label": "Anderes Gerät verbunden", "kind": "wait",
         "description": "Nutzer spielt am Handy – nie „Neu laden“, warten", "edges": [{"to": "lobby"}]},
        {"id": "mt_halt", "label": "Falscher Modus", "kind": "wait",
         "description": "Lobby nicht auf Merge-Modus – Frage an dich", "edges": [{"to": "lobby"}]},
    ]

    def allowed_on(self, account, meta) -> bool:
        return ist_merge(account, meta)

    def start_kennzahlen(self, ctx: Kontext) -> dict:
        kz = {"kombo_spiele_heute": rt.heute("kombo_spiele_heute")}
        plaetze = ctx.speicher.get("plaetze") or []
        if plaetze:
            kz["platz_letzter"] = plaetze[-1]
            kz["platz_schnitt"] = round(sum(plaetze) / len(plaetze), 2)
        return kz

    def run(self, ctx: Kontext) -> Ergebnis:
        from core import bruecke, startfenster
        from core.ablauf import ModusWechsel, anderes_faellig, lobby_haken
        from core.selbstheilung import heilen
        from engine.merge.mt_ki import MTKI

        bruecke.mt_einhaengen()
        profil = ctx.nutzer
        modul = self
        self._ctx = ctx

        class Bot(MTKI):
            grund = None
            still = True

            def log(self, text: str) -> None:
                try:
                    super().log(text)                      # file log + learning after PLATZ
                except OSError:
                    pass
                if text.startswith("ANDERES GERAET"):
                    Bot.grund = "handy"
                elif text.startswith("FALSCHER MODUS"):
                    Bot.grund = "falsch"
                elif text.startswith("KAEMPFEN"):
                    rt.zaehle("matches_played")
                    rt.heute_plus("kombo_spiele_heute")
                elif text.startswith("PLATZ "):
                    modul._platz(modul._ctx, text)
                bruecke.engine_log(text)

            def lobby_gewuenscht(self) -> bool:
                """A pause, a dashboard command or the rewards module waits: go to the lobby after this game."""
                try:
                    from modules.rewards import MODUL as belohnung
                    return rt.pausiert or rt.aufgabe_wartet() or belohnung.faellig()
                except Exception:
                    return False

            def phase(self, bild):
                rt.pruefe()
                rt.live(bild)
                ph = super().phase(bild)
                knoten, satz = PHASE_KNOTEN.get(ph, ("selbstheilung", ph))
                bruecke.melde(knoten, satz, sofort=ph != self.letzte_phase)
                if ph == "lobby_kombo":
                    rt.sicherer_punkt()  # wait out a pause here (between two games)
                    lobby_haken()
                    if not rt.im_zeitfenster():
                        raise Wechsel("außerhalb des Spielzeitfensters")
                    if rt.aufgabe_wartet() or anderes_faellig(modul.id):
                        raise Wechsel("anderes Modul ist dran")
                return ph

        if not self._app_bereit(profil, heilen):
            return Ergebnis("nichts", "Spiel nicht bereit")
        if getattr(self, "_bot", None) is None:
            startfenster.abwarten()
            ctx.melde("Lade Merge-Erkennung")
            self._bot = Bot(profil)
        bot = self._bot
        while True:
            Bot.grund = None
            try:
                bot.lauf(10 ** 6)
            except ModusWechsel as w:
                rt.log(f"KOMBO: sichere Stelle – {w}", action="merge")
                return Ergebnis("weiter", str(w))
            except Wechsel as w:
                rt.log(f"KOMBO: sichere Stelle in der Lobby – {w}", action="merge")
                return Ergebnis("weiter", str(w))
            except Exception as ex:                        # Stopp (Abbruch) geht durch
                rt.log(f"KOMBO-FEHLER: {ex}", level="error", action="merge")
                heilen(f"Merge-Fehler: {ex}")
                rt.warte_bis(time.time() + 30, "selbstheilung", "Merge-Modus startet neu")
                continue
            if Bot.grund == "handy":
                self._warten_auf_nutzer(ctx, bot, "Merge-Modus: ein anderes Gerät ist verbunden (du am Handy?). "
                                        "Ich tippe nie „Neu laden“ – bitte selbst tippen, wenn du fertig bist.",
                                        "mt_handy")
            elif Bot.grund == "falsch":
                self._warten_auf_nutzer(ctx, bot, "Die Lobby steht nicht auf Merge-Modus (kein Stern neben "
                                        "„Kämpfen“). Ich tippe dort nichts – bitte den Modus umstellen.", "mt_halt")
            else:
                return Ergebnis("fertig", "Merge-Lauf beendet")

    # ------------------------------------------------------------------ Hilfen
    def _platz(self, ctx: Kontext, text: str) -> None:
        try:
            p = int(text.split()[1])
        except (IndexError, ValueError):
            return
        if not 1 <= p <= 8:
            return
        plaetze = (ctx.speicher.get("plaetze") or [])[-19:] + [p]
        ctx.speicher["plaetze"] = plaetze
        rt.kennzahl(platz_letzter=p, platz_schnitt=round(sum(plaetze) / len(plaetze), 2))

    def _app_bereit(self, profil: str, heilen) -> bool:
        from engine.merge.mt_geraet import MTGeraet
        g = MTGeraet(profil)
        try:
            if g.laeuft():
                return True
            if rt.trocken:
                return False
            rt.melde("selbstheilung", f"Öffne Spiel in Profil {profil}")
            g.oeffnen()
            rt.schlaf(15)
            return True
        except Exception as ex:
            return heilen(f"Profil {profil} nicht bereit ({ex})")

    def _warten_auf_nutzer(self, ctx: Kontext, bot, text: str, knoten: str) -> None:
        rt.melde(knoten, text, status="waiting")

        def frei() -> bool:
            try:
                return MergeTactics._phase_roh(bot) not in ("unbekannt", "lobby_falsch")
            except Exception:
                return False

        if rt.link is not None:
            bild = None
            try:
                bild = bot.g.foto()
            except Exception:
                pass
            rt.link.ask(text, ["Erledigt"], image=rt.jpeg(bild, 540, 70), context=rt.letzte_zeilen(6),
                        done=frei, done_every_s=float(self.wert("handy_pruefen_s") or 60))
            rt.pruefe()
        else:
            while not frei():
                rt.schlaf(float(self.wert("handy_pruefen_s") or 60))

    @staticmethod
    def _phase_roh(bot) -> str:
        from engine.merge.mt_bot import MTBot
        return MTBot.phase(bot, bot.g.foto())


MODUL = MergeTactics()
