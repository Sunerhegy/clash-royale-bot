"""Request cards in the clan.

Ladder accounts: the ladder engine requests in the lobby (this module only switches it on/off and accepts the
command). Merge accounts: the configured request card via the same flow (community -> chat -> request cards ->
card by template match -> request). This needs a template of the card in the request grid
(runtime/data/card_templates/clan/anfrage_<card>.png). If it is missing, nothing is requested: at the next chance
the module saves the card grid once (kandidaten/, nothing tapped except the way there), the crop is stored as
anfrage_<id>.vorschlag.png, and the bot shows it via link.ask with image. Only after a yes it becomes the template.
"""
from __future__ import annotations

import os
import time

from core.konten import anfrage_karte, ist_merge, pokal_slot
from core.laufzeit import RUNTIME, rt
from modules import Ergebnis, Kontext, Modul


class Requests(Modul):
    id = "requests"
    label = "Karten anfordern"
    icon = "chat"
    description = "Im Clan Karten anfordern (Karte je Account: request_card in config.local.json)."
    position = 10
    standard_an = False
    settings = [
        {"key": "aktiv", "type": "toggle", "label": "Karten anfordern", "default": False},
        {"key": "karte", "type": "troop-picker", "label": "Karte", "source": "troops", "multiple": False,
         "max_items": 1, "default": [],
         "empty_hint": "Standard des Accounts (request_card in config.local.json)",
         "help": "Für jede Karte braucht der Bot einmal eine Vorlage aus dem Anfrage-Gitter "
                 "(runtime/data/card_templates/clan/anfrage_<id>.png). Fehlt sie, fordert er nichts an."},
    ]
    metrics = [
        {"key": "anfragen_heute", "label": "Anfragen heute"},
    ]
    force_tasks = [
        {"id": "requests", "label": "Jetzt Karten anfordern",
         "description": "An der nächsten sicheren Stelle in der Lobby anfordern (falls das Spiel es erlaubt)"},
    ]
    loop_nodes = [
        {"id": "requests", "label": "Karten anfordern", "kind": "action",
         "description": "Community → Chat → Karte wählen → Anfordern, zurück in die Lobby",
         "edges": [{"to": "lobby"}]},
    ]

    def start_kennzahlen(self, ctx: Kontext) -> dict:
        return {"anfragen_heute": rt.heute("anfragen_heute")}

    def _vorlage(self, ctx: Kontext) -> tuple[str, str]:
        _, name, datei = anfrage_karte(ctx.meta, self.wert("karte"))
        return name, datei

    def is_available(self, ctx: Kontext) -> bool:
        if pokal_slot(ctx.account, ctx.meta) is not None:
            return False  # done by the ladder engine in the lobby
        if not ist_merge(ctx.account, ctx.meta) or not self.wert("aktiv"):
            return False
        name, datei = self._vorlage(ctx)
        if not datei:
            return False                                   # no request card configured
        from engine.ladder import clan
        if not (VORLAGEN / datei).exists():
            if (VORLAGEN / _vorschlag(datei)).exists():
                return not ctx.speicher.get("vorschlag_gefragt")  # show the crop for confirmation
            if not ctx.speicher.get("vorlage_gemeldet"):
                ctx.speicher["vorlage_gemeldet"] = True
                rt.log(f"ANFRAGE: Vorlage {datei} für {name} fehlt – nichts anfordern; das Kartengitter wird beim "
                       f"nächsten möglichen Anfordern einmal gesichert", level="warn", action="requests")
            if _gesammelt(ctx.nutzer, datei):
                return False  # images are ready for cropping
            return bool(ctx.befehl) or clan.anfrage_faellig(ctx.nutzer)
        if ctx.befehl:
            return True
        return clan.anfrage_faellig(ctx.nutzer)

    def run(self, ctx: Kontext) -> Ergebnis:
        from core import bruecke
        from engine.ladder import clan, clan_ablauf
        from engine.merge.mt_geraet import MTGeraet
        name, datei = self._vorlage(ctx)
        if not (VORLAGEN / datei).exists():
            if (VORLAGEN / _vorschlag(datei)).exists():
                return self._bestaetigen(ctx, name, datei)
            ctx.melde(f"Clan: Kartengitter für die {name}-Vorlage sichern (nichts anfordern)")
            bruecke.zeit_patchen(clan_ablauf)
            steuerung = bruecke.MTSteuerung(MTGeraet(ctx.nutzer))
            clan_ablauf.hog_anfordern(steuerung, ctx.nutzer, bruecke.engine_log, vorlage=datei, name=name,
                                      sammeln=str(_sammelordner(ctx.nutzer, datei)))
            ctx.speicher["zuletzt"] = time.time()
            n = len(list(_sammelordner(ctx.nutzer, datei).glob("*.png")))
            rt.log(f"VORLAGE: {n} Bilder des Kartengitters für {name} gesichert – wartet aufs Ausschneiden",
                   action="requests")
            return Ergebnis("nichts", f"Kartengitter für {name} gesichert ({n} Bilder)")
        ctx.melde(f"Clan: {name} anfordern")
        bruecke.zeit_patchen(clan_ablauf)
        steuerung = bruecke.MTSteuerung(MTGeraet(ctx.nutzer))
        ok = clan_ablauf.hog_anfordern(steuerung, ctx.nutzer, bruecke.engine_log, vorlage=datei, name=name)
        if ok:
            rt.heute_plus("anfragen_heute")
            rt.zaehle("anfragen")
        clan_ablauf.zurueck_zur_lobby(steuerung, bruecke.engine_log)
        ctx.speicher["zuletzt"] = time.time()
        return Ergebnis("fertig" if ok else "nichts", f"{name} {'angefordert' if ok else 'nicht angefordert'}")

    def _bestaetigen(self, ctx: Kontext, name: str, datei: str) -> Ergebnis:
        """Show the cut-out template to the user. It is used only after a yes."""
        ctx.speicher["vorschlag_gefragt"] = True
        vorschlag = VORLAGEN / _vorschlag(datei)
        ctx.melde(f"Frage: Vorlage {name} bestätigen")
        antwort = rt.link.ask(f"Neue Anfrage-Vorlage für {name}: zeigt der Ausschnitt genau die Karte {name}?",
                              ["Ja, passt", "Nein, verwerfen"], image=vorschlag.read_bytes(),
                              context=[f"Datei: runtime/data/card_templates/clan/{vorschlag.name}",
                                       "Bitte nur vom Nutzer beantworten. Bis zur Bestätigung wird nichts angefordert."])
        if antwort == "Ja, passt":
            os.replace(vorschlag, VORLAGEN / datei)
            rt.log(f"VORLAGE: {datei} für {name} bestätigt – Anfordern ab jetzt aktiv", action="requests")
            return Ergebnis("fertig", f"Vorlage {name} bestätigt")
        if antwort == "Nein, verwerfen":
            os.replace(vorschlag, vorschlag.with_name(vorschlag.stem + f".verworfen_{int(time.time())}.png"))
            rt.log(f"VORLAGE: Vorschlag für {name} verworfen – nichts angefordert", level="warn", action="requests")
            return Ergebnis("nichts", f"Vorlage {name} verworfen")
        rt.log(f"VORLAGE: keine Antwort zu {name} – Vorschlag bleibt, nächster Start fragt erneut", action="requests")
        return Ergebnis("nichts", "keine Antwort")


VORLAGEN = RUNTIME / "data" / "card_templates" / "clan"


def _vorschlag(datei: str) -> str:
    return datei.replace(".png", ".vorschlag.png")


def _sammelordner(nutzer: str, datei: str):
    return VORLAGEN / "kandidaten" / f"{datei[:-4]}_p{nutzer}"


def _gesammelt(nutzer: str, datei: str) -> bool:
    o = _sammelordner(nutzer, datei)
    return o.is_dir() and any(o.glob("*.png"))


MODUL = Requests()
