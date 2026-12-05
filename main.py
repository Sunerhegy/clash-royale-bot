"""Card arena bot: single entry point (one process = one account). Started by the dashboard only.

  main.py --game <game-id> --account <id> --profile just_play   bot run
  main.py --publish                    build manifest, settings schema, preset just_play and data/*.md from the modules
  main.py --discover                   find accounts (read-only) and write accounts/*.md
  main.py --account <id> --dry-run     dry run: load settings, report state/log/flow, no taps
  main.py --aktion clankrieg           war mode (button in the Control Center): all accounts one after another, clan
                                       war only, then closed (core/kriegsmodus.py)

Fixed in code: never gems or purchases; protected accounts never play ladder; never starts itself or other
accounts; STOP only ends the bot, game and emulator stay open; excluded MuMu instances are never touched.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))
def _dashboard_python() -> Path | None:
    """Python link of the Bot Control Center. The installer puts the bot into <dashboard>/bots/<game>."""
    kand = [HIER.parents[1] / "shared" / "python"]
    if os.environ.get("BCC_APP_ROOT"):
        kand.insert(0, Path(os.environ["BCC_APP_ROOT"]) / "shared" / "python")
    try:
        home = Path(os.environ.get("DASHBOARD_CONTROL_HOME") or Path.home() / ".bot-control-center")
        kand.append(Path(json.loads((home / "install.json").read_text(encoding="utf-8-sig"))["app_dir"]) / "shared" / "python")
    except Exception:
        pass
    return next((k for k in kand if (k / "dashboard_link.py").exists()), None)


_DP = _dashboard_python()
if _DP is None:
    print("FEHLER: Bot Control Center (Dashboard) nicht gefunden - bitte zuerst das Dashboard installieren.\n"
          "ERROR: Bot Control Center (dashboard) not found - please install the dashboard first.", file=sys.stderr)
    sys.exit(3)
sys.path.insert(0, str(_DP))

import kein_fenster  # noqa: E402,F401  (no console windows for subprocesses)
os.chdir(HIER / "runtime")  # the engines use paths relative to runtime/

SPIEL = "card-arena"
for _s in (sys.stdout, sys.stderr):  # umlauts in the Windows console too
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Card arena bot (Bot Control Center)")
    ap.add_argument("--game", default=os.environ.get("DASHBOARD_GAME", SPIEL))
    ap.add_argument("--account", default=os.environ.get("DASHBOARD_ACCOUNT"))
    ap.add_argument("--profile", default=os.environ.get("DASHBOARD_PROFILE", "custom"))
    ap.add_argument("--config", default=os.environ.get("DASHBOARD_CONFIG"))
    ap.add_argument("--publish", action="store_true", help="Dashboard-Dateien aus den Modulen erzeugen")
    ap.add_argument("--discover", action="store_true", help="Accounts suchen (nur lesen)")
    ap.add_argument("--dry-run", action="store_true", help="Trockenlauf ohne Spiel-Eingaben")
    ap.add_argument("--aktion", help="Spiel-Aktion aus dem Control Center (clankrieg)")
    return ap.parse_args()


def _config(pfad: str | None) -> tuple[dict, Path]:
    datei = Path(pfad or Path.home() / ".bot-control-center" / "config.json")
    cfg = json.loads(datei.read_text(encoding="utf-8-sig"))
    return cfg, Path(cfg["obsidian_vault"]) / cfg.get("vault_root_folder", "Bots")


# ====================================================================== --publish
def publish_cli(a) -> int:
    import publish
    _, root = _config(a.config)
    publish.veroeffentlichen(root)
    probleme = publish.pruefen(root)
    for p in probleme:
        print(f"PUBLISH-PRUEFUNG: {p}", flush=True)
    print("PUBLISH-PRUEFUNG: ok" if not probleme else f"PUBLISH-PRUEFUNG: {len(probleme)} Problem(e)", flush=True)
    return 1 if probleme else 0


# ====================================================================== --discover
def discover_cli(a) -> int:
    from core.geraet import geraet
    from core.laufzeit import rt
    from discovery import erkennen
    cfg, root = _config(a.config)
    rt.einrichten(None, "discovery", trocken=a.dry_run)
    geraet.einrichten(None, cfg)
    erg = erkennen(None, quelle="cli")
    if not a.dry_run:
        import publish
        publish.veroeffentlichen(root, still=True)  # settings migration for newly found accounts
    print(json.dumps(erg, ensure_ascii=False), flush=True)
    return 0


# ====================================================================== Bot-Lauf
def _einstellungen_anwenden(module, ctxs) -> None:
    from core.laufzeit import rt
    try:
        from engine.ladder import lastbremse
        grenze = min(80.0, float(rt.wert("allgemein.lastgrenze", 80) or 80))
        lastbremse.CPU_GRENZE = lastbremse.GPU_GRENZE = grenze
    except Exception as ex:
        rt.log(f"LASTGRENZE nicht gesetzt ({ex})", level="warn", action="settings")
    for m in module:
        try:
            m.apply(ctxs[m.id])
        except Exception as ex:
            rt.log(f"EINSTELLUNGEN {m.id}: {ex}", level="warn", action="settings")


def _kennzahlen_melden(module, ctxs) -> None:
    from core.laufzeit import rt
    kz = {}
    for m in module:
        kz.update(m.start_kennzahlen(ctxs[m.id]))
    if kz:
        rt.kennzahl(**kz)
    if rt.link is not None and rt.fortschritt.get("progress"):
        rt.link.update(progress=dict(rt.fortschritt["progress"]))


def trockenlauf(link, alle_module, erlaubt) -> None:
    """No taps, no start of emulator/game/engine: only read and report settings, flow and device."""
    from core import ablauf, geraet as g
    from core.ablauf import KERN_KNOTEN
    from core.laufzeit import rt
    import publish
    rt.melde("start", "Trockenlauf: Einstellungen laden")
    folge = ablauf.reihenfolge()
    rt.log("TROCKENLAUF Reihenfolge auf diesem Account: " + (" → ".join(m.label for m in folge) or "–"),
           action="trockenlauf")
    for m in alle_module:
        werte = {s["key"]: m.wert(s["key"]) for s in m.settings}
        rt.log(f"TROCKENLAUF Modul {m.id} ({m.art}, {'erlaubt' if m in erlaubt else 'nicht im aktuellen Modus'}): "
               f"{werte}", action="trockenlauf")
    bekannt = {k["id"] for k in KERN_KNOTEN} | {k for m in alle_module for k in m.knoten_ids()} \
        | {"ladder_match", "ergebnis"}
    knoten = [n["id"] for n in (link.mode_loop or {}).get("nodes") or []]
    fremd = [k for k in knoten if k not in bekannt]
    if fremd:
        rt.log(f"TROCKENLAUF: Ablauf-Knoten ohne Code: {fremd}", level="warn", action="trockenlauf")
    for k in knoten:  # run the flow highlight once
        rt.sicherer_punkt()
        rt.melde(k, f"Trockenlauf: Knoten {k}")
        rt.schlaf(0.25)
    info = g.emulator_info(g.geraet.instanz) or {}
    offen = g.app_offen() if info.get("is_android_started") else False
    rt.log(f"TROCKENLAUF Gerät: Instanz {g.geraet.instanz} ({info.get('name', '?')}), adb {g.geraet.adb_ziel}, "
           f"Android-Profil {g.geraet.nutzer}, Android {'läuft' if info.get('is_android_started') else 'aus'}, "
           f"Spiel {'offen' if offen else 'zu'} – nichts gestartet, nichts getippt", action="trockenlauf")
    for p in publish.pruefen(link.root):
        rt.log(f"TROCKENLAUF Publish-Prüfung: {p}", level="warn", action="trockenlauf")
    rt.log(f"TROCKENLAUF fertig: {len(erlaubt)}/{len(alle_module)} Module erlaubt, {len(knoten)} Ablauf-Knoten, "
           f"Profil {link.profile}", action="trockenlauf")


def bot(a) -> int:
    import publish
    from dashboard_link import DashboardLink

    if a.game != SPIEL:
        raise SystemExit(f"Falsches Spiel: {a.game} (dieser Bot ist {SPIEL})")
    if not a.account:
        raise SystemExit("--account fehlt (oder DASHBOARD_ACCOUNT)")
    _, root = _config(a.config)
    publish.veroeffentlichen(root)  # keep dashboard files current (only on change)

    link = DashboardLink(a.game, a.account, a.profile, publish.VERSION, a.config).start()
    grund, status, code = "Beendet", "stopped", 0
    from core.laufzeit import Abbruch, rt
    slot = None
    try:
        if link.account_meta.get("enabled") is False:
            grund = f"Account {a.account} ist nicht freigegeben (enabled: false) – nichts gespielt"
            link.log("warn", "start", grund)
            return 0
        from core import ablauf
        from core.geraet import geraet
        from core.konten import geschuetzt, modus, pokal_slot
        from modules import Kontext, alle

        from core import konten
        if not konten.wert("app_package"):
            raise SystemExit("app_package is empty in config.local.json – run the installer or set it by hand")
        rt.einrichten(link, a.account, trocken=a.dry_run)
        geraet.einrichten(link.account_meta, link.config)  # excluded instance -> SystemExit

        def befehl(aktion, _c):
            # Stop in the Control Center = close bot AND game in this profile. Done right here in the link thread, not in
            # finally: if the engine hangs, the dashboard kills the bot after 8 s.
            if aktion == "stop" and not a.dry_run:
                from core.geraet import app_schliessen
                zu = app_schliessen()
                link.log("info" if zu else "warn", "stop",
                         f"STOPP: Spiel in Android-Profil {geraet.nutzer} "
                         + ("geschlossen" if zu else "liess sich nicht schliessen"))
        link.on_command = befehl
        alle_module = alle()
        ablauf.einrichten(alle_module, a.account, link.account_meta)
        erlaubt = ablauf.erlaubte(alle_module)
        ctxs = {m.id: Kontext(m, a.account, link.account_meta) for m in alle_module}
        slot = pokal_slot(a.account, link.account_meta)
        rt.log(f"START {SPIEL} {publish.VERSION} – Account {a.account}, Profil {a.profile}"
               + (" (TROCKENLAUF)" if a.dry_run else "")
               + f", Android-Profil {geraet.nutzer}, "
               + f"Modus {modus(a.account, link.account_meta)}"
               + (" (protected: never ladder)" if geschuetzt(a.account, link.account_meta) else f" (slot {slot})")
               + f", {len(erlaubt)}/{len(alle_module)} Module erlaubt", action="start")
        _einstellungen_anwenden(erlaubt, ctxs)
        _kennzahlen_melden(erlaubt, ctxs)

        def neu_geladen(_werte=None):
            _einstellungen_anwenden(erlaubt, ctxs)
            _kennzahlen_melden(erlaubt, ctxs)
            rt.log("EINSTELLUNGEN neu geladen", action="settings")
        link.on_settings_reloaded = neu_geladen

        if a.dry_run:
            trockenlauf(link, alle_module, erlaubt)
            grund = "Trockenlauf fertig"
            return 0

        from core import kriegsmodus
        if kriegsmodus.auftrag_nehmen(a.account):  # started by war mode: war only, then end
            grund = kriegsmodus.laufen(link, alle_module, a.account, link.account_meta)
            return 0

        from discovery import erkennen
        try:
            rt.melde("discovery", "Prüfe Accounts (nur lesen)")
            erkennen(link, quelle="start")
        except Exception as ex:
            rt.log(f"DISCOVERY beim Start fehlgeschlagen: {ex}", level="warn", action="discovery")
        ablauf.laufen()  # ends only by abort (stop) or error
    except Abbruch as ab:
        grund = f"Gestoppt ({ab})"
    except KeyboardInterrupt:
        grund = "Abgebrochen (Strg+C)"
    except SystemExit as ex:
        grund, status, code = f"Beendet: {ex}", "error", 1
        rt.log(str(ex), level="error", action="start")
    except Exception as ex:
        grund, status, code = f"Absturz: {ex}", "error", 1
        rt.log(f"ABSTURZ: {ex}\n{traceback.format_exc()}", level="error", action="absturz")
        try:
            from core.selbstheilung import bild
            link.error(f"Absturz: {ex}", recoverable=False, image=rt.jpeg(bild(), 540, 70))
        except Exception:
            link.error(f"Absturz: {ex}", recoverable=False)
    finally:
        if slot:
            try:
                from core.bruecke import cr_aufraeumen
                cr_aufraeumen(slot)  # pause file gone: next start does not park
            except Exception:
                pass
        rt.speichere()
        link.finish(grund, status=status)  # the stop command already closes the game (befehl above)
    return code


def main() -> int:
    a = _args()
    if a.publish:
        return publish_cli(a)
    if a.discover:
        return discover_cli(a)
    if a.aktion:
        if a.aktion != "clankrieg":
            raise SystemExit(f"Unbekannte Aktion: {a.aktion}")
        from core import kriegsmodus
        cfg, _ = _config(a.config)
        return kriegsmodus.ablauf_laufen(SPIEL, cfg)
    return bot(a)


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)  # do not wait for engine background threads (detector, OCR)
