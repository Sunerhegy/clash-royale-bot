"""War mode: one button in the Control Center plays the clan war on all accounts one after another and closes them
afterwards.

Two parts:
- Flow (``ablauf_laufen``, started via ``main.py --aktion clankrieg`` by the button in the Control Center): stops
  running bots of this game, starts the accounts ONE BY ONE in the order of
  runtime/data/clankrieg_modus/reihenfolge.json via the hub, waits until the account is done and stops it (stop =
  close the game in this profile).
- War run of one account (``auftrag_nehmen`` + ``laufen``, in the normal bot process): if a fresh order of the flow
  exists at start, the bot plays ONLY the clan war and exits afterwards.
  Merge accounts: war series (free war decks only). Ladder accounts: ladder engine with "clan war only" (never taps
  battle) and a forced war check; done as soon as the war book shows "nothing left to do" after the start and the
  engine waits in the lobby again.

Fixed: never ladder matches (protected accounts anyway, ladder accounts with ladder.aktiv=off), never buy.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.request
from pathlib import Path

ORDNER = Path(__file__).resolve().parents[1] / "runtime" / "data" / "clankrieg_modus"


def _standard_reihenfolge() -> list[str]:
    """Default order of the war mode: accounts as listed in config.local.json."""
    from core import konten
    return [k["id"] for k in konten.konten()]


AUFTRAG_GUELTIG_S = 600  # the order only applies to a start shortly after
KONTO_MAX_S = 45 * 60  # by then at the latest the account is stopped
POKAL_OHNE_PRUEFUNG_S = 10 * 60  # ladder account: no war check in this time -> done (nothing to do)
NACHHOLEN_MAX = 4  # re-check this often as long as not all 4 war battles are played


def _schreib_json(pfad: Path, daten: dict) -> None:
    pfad.parent.mkdir(parents=True, exist_ok=True)
    tmp = pfad.with_suffix(".tmp")
    tmp.write_text(json.dumps(daten, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(pfad)


def _lies_json(pfad: Path, standard=None):
    try:
        return json.loads(pfad.read_text(encoding="utf-8"))
    except Exception:
        return standard


# ====================================================================== war run of one account (bot process)
def auftrag_nehmen(account: str) -> bool:
    """Fresh order from the flow? It is consumed (one start = one war run)."""
    p = ORDNER / f"auftrag_{account}.json"
    if not p.exists():
        return False
    d = _lies_json(p, {}) or {}
    try:
        p.unlink()
    except OSError:
        pass
    return time.time() - float(d.get("zeit", 0)) < AUFTRAG_GUELTIG_S


def _ergebnis(account: str, status: str, text: str) -> None:
    _schreib_json(ORDNER / f"ergebnis_{account}.json", {"zeit": time.time(), "status": status, "text": text})


def laufen(link, alle_module, account: str, meta: dict) -> str:
    """Play clan war only, then close the game in this profile. -> reason for link.finish."""
    from core.geraet import app_schliessen
    from core.konten import geschuetzt, ladder_slot
    from core.laufzeit import Abbruch, rt
    from core.selbstheilung import vorbereiten
    from modules import Kontext

    nach = {m.id: m for m in alle_module}
    # war mode also requests cards, before the war, in the same lobby.
    ueber = {"clan_war.aktiv": True, "ladder.aktiv": False, "requests.aktiv": True}
    orig_wert = rt.wert
    rt.wert = lambda key, default=None: ueber[key] if key in ueber else orig_wert(key, default)
    rt.log("CLANKRIEGSMODUS: nur Clan-Krieg (nie Pokalspiele), danach wird Spiel geschlossen",
           action="clankrieg_modus")
    fertig = {"grund": None}
    status, text = "fertig", ""
    try:
        for versuch in range(5):
            if vorbereiten():
                break
            rt.warte_bis(time.time() + 30, "selbstheilung", "Emulator/Spiel nicht bereit – neuer Versuch")
        else:
            raise RuntimeError("Emulator/Spiel ließ sich nicht öffnen")
        if geschuetzt(account, meta):
            _lobby_abwarten()
            anfrage = _anfordern(nach["requests"], account, meta)
            m = nach["clan_war"]
            rt.modul_id = m.id
            erg = m.run(Kontext(m, account, meta, befehl=True))
            text = f"Kriegsserie: {erg.text}" + (f"; Anfrage: {anfrage}" if anfrage else "")
        else:
            slot = ladder_slot(account, meta)
            if slot is None:
                raise RuntimeError("weder geschützt noch Pokal-Account – nichts gespielt")
            text = _pokal_krieg(link, nach["ladder"], account, meta, slot, fertig)
    except Abbruch as ab:
        if fertig["grund"]:
            text = fertig["grund"]
        else:
            status, text = "abgebrochen", f"gestoppt ({ab})"
    except Exception as ex:
        status, text = "fehler", f"Fehler: {ex}"
        rt.log(f"CLANKRIEGSMODUS: {text}", level="error", action="clankrieg_modus")
    finally:
        rt.wert = orig_wert
        zu = app_schliessen()
        rt.log(f"CLANKRIEGSMODUS {status}: {text} – Spiel {'geschlossen' if zu else 'NICHT geschlossen'}",
               level="info" if status == "fertig" else "warn", action="clankrieg_modus")
        _ergebnis(account, status, text)
    return f"Clankriegsmodus {status}: {text}"


def _lobby_abwarten(max_s: float = 120) -> bool:
    """app_oeffnen waits only 10 s after the window appears; accounts were still on the loading screen when the
    request looked for the community screen. Continue only once the lobby is up; start windows are closed. The time
    limit never holds up the war.
    """
    from core.geraet import geraet
    from core.laufzeit import rt
    from engine.ladder import clan_ablauf
    from engine.ladder.screen_state import Screen, detect_screen
    from engine.merge.mt_geraet import MTGeraet
    g = MTGeraet(geraet.nutzer)
    ende = time.time() + max_s
    while time.time() < ende:
        try:
            bild = g.foto()
        except Exception:  # app has no window yet
            rt.schlaf(2)
            continue
        x = clan_ablauf.start_fenster_x(bild)
        if x:
            rt.log(f"CLANKRIEGSMODUS: Start-Fenster schliessen {x}", action="clankrieg_modus")
            g.tippe(*x)
        elif detect_screen(bild) is Screen.LOBBY:
            return True
        rt.schlaf(2)
    rt.log(f"CLANKRIEGSMODUS: Lobby nach {max_s:.0f} s nicht gesehen - weiter", level="warn", action="clankrieg_modus")
    return False


def _anfordern(modul, account: str, meta: dict) -> str:
    """Merge accounts: request cards (configured request card) before the war series. Errors never hold up the war."""
    from core.laufzeit import rt
    from modules import Kontext
    try:
        ctx = Kontext(modul, account, meta, befehl=True)
        if not modul.is_available(ctx):
            return ""
        rt.modul_id = modul.id
        return modul.run(ctx).text
    except Exception as ex:
        rt.log(f"CLANKRIEGSMODUS: Anfrage fehlgeschlagen ({ex}) – weiter mit dem Krieg", level="warn",
               action="clankrieg_modus")
        return f"Fehler: {ex}"


def _pokal_krieg(link, ladder, account: str, meta: dict, slot: str, fertig: dict) -> str:
    """Ladder engine with clan war only; a guard ends it as soon as the war is done."""
    from core.laufzeit import rt
    from engine.ladder import clan
    from modules import Kontext

    t0 = time.time()
    warten = {"t": 0.0}
    orig_melde = rt.melde

    def melde(knoten=None, activity=None, status="running"):
        # count "lobby" too: right after "lobby" the bridge also reports "ladder"/"warten", which the 1 s throttle
        # swallows every time.
        if knoten in ("warten", "ladder", "lobby"):
            warten["t"] = time.time()  # engine is in the lobby, nothing due anymore
        return orig_melde(knoten, activity, status)

    rt.melde = melde
    if link is not None:
        link._forced.put("requests")  # request cards (aufgaben(): request first, then war)
        link._forced.put("clan_war")  # force the war check (even if the book says "later")

    nachholen = {"n": 0, "gesehen": 0.0}

    def waechter():
        while not link.stop_requested:
            time.sleep(10)
            e = (clan.laden() or {}).get(str(slot), {})
            gesehen = float(e.get("krieg_zuletzt_gesehen", 0) or 0)
            jetzt = time.time()
            grund = None
            # after the 4th war battle the book holds krieg_nichts_zu_tun=False (notiere_kriegsspiel) and nothing is
            # checked anymore -> otherwise only the time limit ends it.
            gespielt = int(e.get("krieg_gespielt", 0) or 0)
            alle = gespielt >= clan.KRIEGSSPIELE_PRO_TAG
            neu_gesehen = gesehen >= t0 and gesehen > nachholen["gesehen"] and warten["t"] > gesehen
            if (neu_gesehen and e.get("krieg_nichts_zu_tun") and not alle and e.get("krieg_art") != "training"
                    and nachholen["n"] < NACHHOLEN_MAX and jetzt - t0 < KONTO_MAX_S - 300):
                # An account once stopped after war battle 1: "community screen not recognised" wrote nichts_zu_tun (kind
                # unclear) and 3 battles stayed open. Only a training day or 4/4 count as done; otherwise force the war check again.
                nachholen["n"] += 1
                nachholen["gesehen"] = gesehen
                rt.log(f"CLANKRIEGSMODUS: erst {gespielt}/{clan.KRIEGSSPIELE_PRO_TAG} Kriegsspiele (Art "
                       f"{e.get('krieg_art', '?')}) - pruefe erneut ({nachholen['n']}/{NACHHOLEN_MAX})",
                       action="clankrieg_modus")
                link._forced.put("clan_war")
                continue
            if (gesehen >= t0 and warten["t"] > gesehen and (e.get("krieg_nichts_zu_tun") or alle)
                    and (alle or gesehen > nachholen["gesehen"])):
                grund = f"Krieg erledigt (heute {e.get('krieg_gespielt', 0)} Kriegsspiele, Art {e.get('krieg_art', '?')})"
            elif gesehen < t0 and jetzt - t0 > POKAL_OHNE_PRUEFUNG_S:
                grund = "keine Kriegsprüfung möglich (10 min) – beendet"
            elif jetzt - t0 > KONTO_MAX_S - 120:
                grund = "Zeitlimit erreicht"
            if grund:
                fertig["grund"] = grund
                rt.log(f"CLANKRIEGSMODUS: {grund}", action="clankrieg_modus")
                link._stop.set()  # engine aborts at the next safe point
                link._resume.set()
                return

    threading.Thread(target=waechter, daemon=True, name="kriegsmodus-waechter").start()
    try:
        ladder.run(Kontext(ladder, account, meta, befehl=True))
    finally:
        rt.melde = orig_melde
    return fertig["grund"] or "Engine beendet"


# ====================================================================== flow over all accounts (button)
class _Hub:
    def __init__(self, spiel: str, cfg: dict):
        h = cfg.get("hub") or {}
        self.basis = f"http://{h.get('host', '127.0.0.1')}:{h.get('port', 4790)}/api/games/{spiel}"

    def _req(self, methode: str, pfad: str, body: dict | None = None) -> dict:
        daten = None if body is None else json.dumps(body).encode()
        r = urllib.request.Request(self.basis + pfad, data=daten, method=methode,
                                   headers={"content-type": "application/json"} if daten else {})
        with urllib.request.urlopen(r, timeout=20) as a:
            return json.loads(a.read().decode("utf-8") or "{}")

    def accounts(self) -> list[dict]:
        return self._req("GET", "")["accounts"]

    def zustand(self, acc: str) -> tuple[str, bool]:
        for a in self.accounts():
            if a["meta"]["id"] == acc:
                s = a.get("state") or {}
                return str(s.get("status") or "stopped"), bool(a.get("connected"))
        return "unbekannt", False

    def befehl(self, acc: str, aktion: str) -> str:
        return str(self._req("POST", f"/accounts/{acc}/command", {"action": aktion}).get("message", ""))


AKTIV = {"starting", "running", "paused", "waiting", "question"}


def _status(**kw) -> None:
    d = _lies_json(ORDNER / "status.json", {}) or {}
    d.update(kw, aktualisiert=time.time())
    _schreib_json(ORDNER / "status.json", d)


def _log(text: str) -> None:
    zeile = f"{time.strftime('%H:%M:%S')} {text}"
    print(zeile, flush=True)
    d = _lies_json(ORDNER / "status.json", {}) or {}
    d["log"] = (d.get("log") or [])[-40:] + [zeile]
    d["aktualisiert"] = time.time()
    _schreib_json(ORDNER / "status.json", d)


def _warte_gestoppt(hub: _Hub, acc: str, max_s: float = 90) -> bool:
    ende = time.time() + max_s
    while time.time() < ende:
        st, verb = hub.zustand(acc)
        if st not in AKTIV and not verb:
            return True
        time.sleep(3)
    return False


def reihenfolge(accounts: list[dict]) -> list[str]:
    p = ORDNER / "reihenfolge.json"
    if not p.exists():
        _schreib_json(p, {"_hinweis": "Reihenfolge des Clankriegsmodus (Account-IDs). Fehlende/deaktivierte "
                                      "Accounts werden übersprungen.", "reihenfolge": _standard_reihenfolge()})
    liste = (_lies_json(p, {}) or {}).get("reihenfolge") or _standard_reihenfolge()
    da = {a["meta"]["id"]: a["meta"] for a in accounts}
    return [x for x in liste if x in da and da[x].get("enabled", True) is not False]


def ablauf_laufen(spiel: str, cfg: dict) -> int:
    ORDNER.mkdir(parents=True, exist_ok=True)
    hub = _Hub(spiel, cfg)
    _schreib_json(ORDNER / "status.json", {"laeuft": True, "start": time.time(), "account": None, "log": [],
                                          "ergebnisse": {}})
    try:
        accs = hub.accounts()
        folge = reihenfolge(accs)
        _log(f"CLANKRIEGSMODUS gestartet – Reihenfolge: {', '.join(folge)}")
        laufend = [a["meta"]["id"] for a in accs if (a.get("state") or {}).get("status") in AKTIV or a.get("connected")]
        for acc in laufend:
            _log(f"{acc}: läuft noch – stoppe ihn zuerst")
            hub.befehl(acc, "stop")
        for acc in laufend:
            if not _warte_gestoppt(hub, acc):
                _log(f"{acc}: hat nicht gestoppt – Hub beendet ihn hart")
        if laufend:
            time.sleep(10)
        ergebnisse = {}
        for i, acc in enumerate(folge, 1):
            _status(account=acc, schritt=f"{i}/{len(folge)}")
            (ORDNER / f"ergebnis_{acc}.json").unlink(missing_ok=True)
            _schreib_json(ORDNER / f"auftrag_{acc}.json", {"zeit": time.time(), "von": "clankriegsmodus"})
            _log(f"{acc} ({i}/{len(folge)}): starte – nur Clan-Krieg")
            _log(f"{acc}: {hub.befehl(acc, 'start')}")
            t0 = time.time()
            gesehen = False
            while time.time() - t0 < KONTO_MAX_S:
                time.sleep(5)
                erg = _lies_json(ORDNER / f"ergebnis_{acc}.json")
                st, verb = hub.zustand(acc)
                gesehen = gesehen or verb or st == "running"
                if erg:
                    break
                if gesehen and st not in AKTIV and not verb:
                    erg = {"status": "beendet", "text": f"Bot beendet (Status {st})"}
                    break
                if not gesehen and time.time() - t0 > 180:
                    erg = {"status": "fehler", "text": "Bot hat sich nicht gemeldet"}
                    break
            else:
                erg = {"status": "zeitlimit", "text": f"nach {KONTO_MAX_S // 60} min abgebrochen"}
            _log(f"{acc}: {erg.get('status')} – {erg.get('text')}")
            st, verb = hub.zustand(acc)
            if st in AKTIV or verb:
                _log(f"{acc}: stoppe (schließt Spiel)")
                hub.befehl(acc, "stop")
                _warte_gestoppt(hub, acc)
            ergebnisse[acc] = f"{erg.get('status')}: {erg.get('text')}"
            _status(ergebnisse=ergebnisse)
            (ORDNER / f"auftrag_{acc}.json").unlink(missing_ok=True)
            time.sleep(10)                              # GPU/Emulator kurz durchatmen lassen
        _log("CLANKRIEGSMODUS fertig – alle Accounts gestoppt und geschlossen")
        return 0
    except Exception as ex:
        _log(f"CLANKRIEGSMODUS FEHLER: {ex}")
        return 1
    finally:
        _status(laeuft=False, account=None, ende=time.time())
