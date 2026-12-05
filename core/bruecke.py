"""Bridge: attach the proven game engines (engine/ladder = ladder, engine/merge = merge mode) to the dashboard without
rewriting their game logic.

What happens here (all by swapping module attributes before the engine runs):
- time.sleep of the engines -> rt.schlaf: STOP works in every wait (Abbruch is a BaseException, the many
                              `except Exception` handlers of the engine do not swallow it)
- learn.log / MTBot.log    -> rt.log: TRAIN -> action train, POKALE -> metric trophies, SCREEN -> loop_node_id
- dashboard.write_status   -> live image (540 px, JPEG 60, every 2 s) + activity
- record_match_result      -> progress.matches_played, wins_today/losses_today
- clan.anfrage_faellig/krieg_faellig -> only if the module (requests/clan war) is on; commands force them
- clan_ablauf.etwas_zu_tun -> safe point in the lobby: commands, account check, time window
- pause (dashboard) / outside the play window -> the engine's old pause file: it finishes the running match and
  then parks in the lobby (never stops in the middle of a match)
"""
from __future__ import annotations

import os
import threading
import time as _time

from core.laufzeit import RUNTIME, rt


# ====================================================================== Zeit
class ZeitProxy:
    """Replacement for the `time` module in the engines: sleep reacts to stop, everything else is the real time."""

    def sleep(self, s: float) -> None:
        if threading.get_ident() == rt._haupt:
            rt.schlaf(s)
        else:
            _time.sleep(s)

    def __getattr__(self, name):
        return getattr(_time, name)


ZEIT = ZeitProxy()


def zeit_patchen(*module) -> None:
    for m in module:
        if getattr(m, "time", None) is _time:
            m.time = ZEIT


# ====================================================================== Knoten / Melden
SCREEN_KNOTEN = {
    "lobby": ("lobby", "In der Lobby"),
    "in_game": ("ladder_match", "Match läuft"),
    "post_match": ("ergebnis", "Ergebnis und Belohnungen"),
    "exit_dialog": ("selbstheilung", "Beenden-Dialog – breche ab"),
    "info_dialog": ("selbstheilung", "Info-Fenster schließen"),
    "verbindung_weg": ("selbstheilung", "Verbindung weg – melde neu an"),
    "app_haengt": ("selbstheilung", "App hängt – Selbstheilung"),
    "unknown": ("selbstheilung", "Unbekannter Bildschirm – versuche Rückkehr"),
}


class _Melder:
    """Throttled report: the game loop runs several times per second."""

    def __init__(self):
        self.knoten = None
        self.text = None
        self._zuletzt = 0.0

    def __call__(self, knoten: str | None, text: str | None, sofort: bool = False) -> None:
        if knoten is not None:
            self.knoten = knoten
        if text is not None:
            self.text = text
        if not sofort and _time.time() - self._zuletzt < 1.0:
            return
        self._zuletzt = _time.time()
        if rt.pausiert:
            rt.melde(self.knoten, f"Pause angefordert – {self.text or ''}".strip(" –"), status="paused")
        else:
            rt.melde(self.knoten, self.text, status="running")


melde = _Melder()


# ====================================================================== Engine-Log
_AKTION = {"TRAIN": "train", "POKALE": "pokale", "CLAN": "clan", "CLANKRIEG": "clan_war", "KRIEG": "clan_war",
           "PLATZ": "platz", "KAEMPFEN": "match", "PHASE": "phase", "SCREEN": "screen", "VERSUCH": "versuch",
           "PAUSE": "pause", "QUEUE": "lobby", "START": "start", "DECK": "deck", "PROFI": "profi"}
_LEISE = ("VERSUCH", "SCREEN", "QUEUE", "PROFI", "PHASE", "ZUG", "SPIELE", "HAND", "ELIXIR", "BEDROHUNG")


_LIVE_LOG = None  # runtime/data/dashboard/learn*_output.log (ladder engine only)


def engine_log(text: str) -> None:
    """One engine line to the dashboard. Also evaluates metrics and screen changes."""
    text = str(text)
    erstes = text.split(" ", 1)[0].strip(":-").upper()
    aktion = _AKTION.get(erstes)
    level = "debug" if erstes in _LEISE else "info"
    if any(w in text for w in ("ABBRUCH", "FEHLER", "HAENGT", "abgebrochen")):
        level = "warn"
    if erstes == "SCREEN" and "->" in text:
        neu = text.rsplit("->", 1)[1].strip()
        knoten, satz = SCREEN_KNOTEN.get(neu, ("selbstheilung", f"Bildschirm {neu}"))
        melde(knoten, satz, sofort=True)
    elif erstes == "POKALE":
        try:
            rt.kennzahl(trophies=int(text.split()[1]))
        except (IndexError, ValueError):
            pass
    elif text.startswith("Kampf mit Deck") and "gestartet" in text:  # war series (merge accounts)
        aktion = "clan_war"
        rt.zaehle("matches_played")
        rt.zaehle("war_battles")
        melde("clan_war", text, sofort=True)
    elif erstes == "PAUSE" and "geparkt" in text:
        melde("pause_lobby", "Pausiert – in der Lobby geparkt", sofort=True)
    elif erstes == "TRAIN":
        try:
            rt.kennzahl(episoden=int(text.split("match=", 1)[1].split()[0]))
        except (IndexError, ValueError):
            pass
    if _LIVE_LOG is not None:
        try:
            with open(_LIVE_LOG, "a", encoding="utf-8") as f:
                f.write(f"{_time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")
        except OSError:
            pass
    rt.log(text, level=level, action=aktion)


# ====================================================================== Pause / Zeitfenster -> Pause-Datei
class Parken:
    """Engine pause file (runtime/data/dashboard/pause_<slot>.txt) from dashboard pause and time window."""

    def __init__(self, slot: str):
        self.pfad = RUNTIME / "data" / "dashboard" / f"pause_{slot}.txt"
        self.grund = None

    def abgleichen(self) -> None:
        if rt.pausiert:
            grund = "Pause (Dashboard)"
        elif not rt.im_zeitfenster():
            grund = "außerhalb des Spielzeitfensters"
        else:
            grund = None
        if grund and not self.pfad.exists():
            self.pfad.parent.mkdir(parents=True, exist_ok=True)
            self.pfad.write_text(grund, encoding="utf-8")
            rt.log(f"PARKEN: {grund} – spiele das laufende Match fertig, dann Lobby", action="pause")
        elif not grund and self.pfad.exists():
            try:
                self.pfad.unlink()
            except OSError:
                pass
            rt.log("PARKEN beendet – spiele weiter", action="pause")
            if not rt.pausiert and self.grund and "Pause" in self.grund:
                rt.melde("lobby", "Weiter nach Pause")
        self.grund = grund

    def loesen(self) -> None:
        try:
            self.pfad.unlink()
        except OSError:
            pass


# ====================================================================== Unbekannter Bildschirm
class Haenger:
    """How long has the engine been on an unknown screen? -> self-healing, then a question with image."""

    def __init__(self, heilen_nach: float = 180, fragen_nach: float = 420):
        self.seit = None
        self.geheilt = False
        self.neu_gestartet = False
        self.heilen_nach, self.fragen_nach = heilen_nach, fragen_nach

    def sehen(self, unbekannt: bool, bild, nochmal_unbekannt) -> None:
        if not unbekannt:
            self.seit, self.geheilt, self.neu_gestartet = None, False, False
            return
        if self.seit is None:
            self.seit = _time.time()
            return
        dauer = _time.time() - self.seit
        if dauer > self.heilen_nach and not self.geheilt:
            self.geheilt = True
            from core.selbstheilung import heilen
            heilen(f"seit {dauer:.0f} s unbekannter Bildschirm")
        elif dauer > self.fragen_nach and not self.neu_gestartet:
            # An account once sat for 6 h on a frozen result frame (taps no longer arrived) -> before asking, restart the
            # game in this profile once; only ask if it hangs again afterwards
            self.neu_gestartet = True
            from core import geraet as g
            rt.log(f"HAENGER: {dauer:.0f} s unbekannter Bildschirm – starte Spiel in diesem Profil neu",
                   level="warn", action="selbstheilung")
            g.app_schliessen()
            # Under load app_offen still reported the window 3 s after force-stop -> app_oeffnen did nothing and the app
            # stayed closed. Wait until it is really closed (max 30 s), then open.
            for _ in range(10):
                rt.schlaf(3)
                if not g.app_offen():
                    break
            if not g.app_oeffnen():
                rt.log("HAENGER: Spiel ging nach dem Neustart nicht wieder auf", level="warn", action="selbstheilung")
            self.seit, self.geheilt = _time.time(), False
        elif dauer > self.fragen_nach and rt.link is not None:
            rt.log(f"HAENGER: {dauer:.0f} s unbekannter Bildschirm – frage mit Bild", level="warn", action="frage")
            rt.link.ask("Spiel steht auf einem unbekannten Bildschirm und die Selbstheilung hat nicht "
                        "geholfen. Bitte einmal nachsehen.", ["Erledigt"], image=rt.jpeg(bild, 540, 70),
                        context=rt.letzte_zeilen(8), done=lambda: not nochmal_unbekannt(), done_every_s=10)
            rt.pruefe()
            self.seit, self.geheilt = _time.time(), False


# ====================================================================== Pokal-Engine (engine/ladder)
def cr_einhaengen(slot: str, lobby_haken) -> None:
    """Hook learn.py and its helpers to the dashboard. lobby_haken() runs at every safe point in the lobby."""
    from engine.ladder import clan, clan_ablauf, dashboard, learn, pokale

    global _LIVE_LOG  # live log in the old format for tools/
    _LIVE_LOG = RUNTIME / "data" / "dashboard" / ("learn_output.log" if slot == "1" else f"learn{slot}_output.log")
    if getattr(learn, "_bruecke", False):  # already hooked in (engine restart in the same process)
        return
    learn._bruecke = True
    zeit_patchen(learn, clan_ablauf, pokale)
    learn.log = engine_log

    # ---------- dashboard output of the engine
    def write_status(frame, screen, elixir, hand, action_card, action_slot, action_probs, reasoning,
                     plays_this_match, *a, **k):
        rt.live(frame)
        knoten = SCREEN_KNOTEN.get(str(screen), ("selbstheilung", ""))[0]
        melde(knoten, str(reasoning)[:140] if reasoning else None)

    def record_match_result(won, loss, episode, instance=""):
        rt.zaehle("matches_played")
        rt.heute_plus("wins_today" if won else "losses_today")
        karten_melden()
        return {}

    def record_card_play(card_name, instance=""):
        if card_name and card_name not in ("-", "unknown"):
            rt.fortschritt.setdefault("gesehen", {})[str(card_name)] = _time.strftime("%Y-%m-%d")
            gesehen_match.add(str(card_name))
        return {}

    gesehen_match: set = set()

    def karten_melden():
        """Seen cards -> watchdog (DB check) and new IDs in data/cards.md."""
        if not gesehen_match or rt.link is None:
            return
        try:
            rt.link.session_report({"cards": sorted(gesehen_match)})
            rt.link.append_data_rows("cards", [{"id": k, "name": k.replace("_", " ").title(),
                                                "zuletzt_gesehen": _time.strftime("%Y-%m-%d")} for k in gesehen_match])
        except Exception as ex:
            rt.log(f"KARTEN: Abgleich fehlgeschlagen ({ex})", level="debug", action="daten")
        gesehen_match.clear()
        rt.speichere()

    def record_abandoned_match(instance=""):
        rt.zaehle("matches_played")
        rt.heute_plus("unklar_heute")
        return {}

    dashboard.write_status = write_status
    dashboard.record_match_result = record_match_result
    dashboard.record_abandoned_match = record_abandoned_match
    dashboard.record_card_play = record_card_play
    dashboard.start_frame_streamer = lambda *a, **k: None

    # ---------- screen recognition: stop, pause/time window, hangs
    parken = Parken(slot)
    parken.abgleichen()
    haenger = Haenger()
    letzter = {"bild": None, "screen": None}
    orig_detect = learn.detect_screen

    def detect_screen(frame, *a, **k):
        rt.pruefe()
        screen = orig_detect(frame, *a, **k)
        letzter["bild"], letzter["screen"] = frame, screen
        parken.abgleichen()
        haenger.sehen(getattr(screen, "value", "") == "unknown", frame,
                      lambda: getattr(orig_detect(rt_bild()), "value", "") == "unknown")
        return screen

    def rt_bild():
        from core.selbstheilung import bild
        b = bild()
        return b if b is not None else letzter["bild"]

    learn.detect_screen = detect_screen

    # ---------- clan tasks only when the module is on; commands force them
    erzwungen = {"requests": False, "clan_war": False}
    o_anfrage, o_krieg, o_offen = clan.anfrage_faellig, clan.krieg_faellig, clan.offene_kriegsspiele
    o_n_anfrage, o_n_krieg = clan.notiere_anfrage, clan.notiere_kriegspruefung

    def anfrage_faellig(konto, *a, **k):
        if not rt.wert("requests.aktiv", True):
            return False
        return erzwungen["requests"] or o_anfrage(konto, *a, **k)

    def krieg_faellig(konto, *a, **k):
        if not rt.wert("clan_war.aktiv", True):
            return False
        return erzwungen["clan_war"] or o_krieg(konto, *a, **k)

    def offene_kriegsspiele(konto, *a, **k):
        n = o_offen(konto, *a, **k)
        return max(n, 1) if erzwungen["clan_war"] else n

    def notiere_anfrage(konto, erfolg, *a, **k):
        erzwungen["requests"] = False
        if erfolg:
            rt.heute_plus("anfragen_heute")
        return o_n_anfrage(konto, erfolg, *a, **k)

    def notiere_kriegspruefung(konto, *a, **k):
        erzwungen["clan_war"] = False
        return o_n_krieg(konto, *a, **k)

    o_n_erledigt = clan.notiere_krieg_erledigt

    def notiere_krieg_erledigt(konto, *a, **k):
        # "all 4 decks used" also ends the forced war, otherwise the bot keeps checking forever after a clan_war command.
        erzwungen["clan_war"] = False
        return o_n_erledigt(konto, *a, **k)

    clan.notiere_krieg_erledigt = notiere_krieg_erledigt
    clan.anfrage_faellig, clan.krieg_faellig, clan.offene_kriegsspiele = anfrage_faellig, krieg_faellig, offene_kriegsspiele
    clan.notiere_anfrage, clan.notiere_kriegspruefung = notiere_anfrage, notiere_kriegspruefung
    o_kriegsspiel = clan.notiere_kriegsspiel

    def notiere_kriegsspiel(konto, *a, **k):
        rt.zaehle("war_battles")
        n = o_kriegsspiel(konto, *a, **k)
        try:
            rt.kennzahl(war_battles_left=int(o_offen(konto)))
        except Exception:
            pass
        return n

    clan.notiere_kriegsspiel = notiere_kriegsspiel

    o_etwas = clan_ablauf.etwas_zu_tun

    def etwas_zu_tun(konto):
        melde("lobby", "In der Lobby – prüfe Aufgaben")
        for aufgabe in ("requests", "clan_war"):
            if rt.nimm_aufgabe(aufgabe):
                erzwungen[aufgabe] = True
                rt.log(f"BEFEHL {aufgabe}: läuft jetzt in der Lobby", action="force_task")
        lobby_haken()
        if erzwungen["requests"] or erzwungen["clan_war"]:
            return True
        ja = o_etwas(konto)
        if not ja and not rt.pausiert:
            if rt.wert("ladder.aktiv", True):
                melde("ladder", "Pokalspiel: Kämpfen")
            else:
                melde("warten", "Pokalspiele aus – nur Clan-Aufgaben, warte in der Lobby")
        return ja

    clan_ablauf.etwas_zu_tun = etwas_zu_tun
    o_hog, o_kriegstag = clan_ablauf.hog_anfordern, clan_ablauf.kriegstag_pruefen

    def hog_anfordern(controller, konto, log=print, *a, **k):
        from core.konten import anfrage_karte
        _, name, datei = anfrage_karte(rt.link.account_meta if rt.link else {}, rt.wert("requests.karte"))
        if not datei or not (RUNTIME / "data" / "card_templates" / "clan" / datei).exists():
            log(f"CLAN: Vorlage {datei} für {name} fehlt – Anfrage übersprungen")
            o_n_anfrage(konto, erfolg=False, restzeit=3600)
            return False
        melde("requests", f"Clan: {name} anfordern", sofort=True)
        k.setdefault("vorlage", datei)
        k.setdefault("name", name)
        return o_hog(controller, konto, log, *a, **k)

    def kriegstag_pruefen(controller, konto, log=print, *a, **k):
        melde("clan_war", "Clan-Krieg: prüfe Kriegstag", sofort=True)
        return o_kriegstag(controller, konto, log, *a, **k)

    clan_ablauf.hog_anfordern, clan_ablauf.kriegstag_pruefen = hog_anfordern, kriegstag_pruefen

    try:
        rt.kennzahl(war_battles_left=int(o_offen(slot)))
    except Exception:
        pass


def cr_aufraeumen(slot: str) -> None:
    Parken(slot).loesen()


# ====================================================================== merge engine (engine/merge)
def mt_einhaengen() -> None:
    from engine.merge import krieg_serie, krieg_spam, mt_bot
    zeit_patchen(mt_bot, krieg_serie, krieg_spam)
    krieg_serie.log = engine_log


class MTSteuerung:
    """MTGeraet (merge accounts) with the interface of the AdbController, so the clan flows of the ladder engine
    (request, back to the lobby) also run on merge accounts.
    """

    def __init__(self, g):
        self.g = g

    def screenshot(self):
        bild = self.g.foto()
        rt.live(bild)
        return bild

    def tap(self, x, y):
        self.g.tippe(int(x), int(y))

    def swipe(self, x1, y1, x2, y2, ms=300):
        self.g.wische(int(x1), int(y1), int(x2), int(y2), int(ms))
