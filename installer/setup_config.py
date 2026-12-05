"""Interactive first-time setup: writes config.local.json and one account file per account in the vault.

  python installer/setup_config.py --bot-dir <bot> --vault-dir <vault>/Bots/card-arena --mumu <MuMu folder>

Asks for the game's Android package, then for each account: name, MuMu instance, Android user and mode.
The launch activity is read from the emulator (adb resolve-activity) when the instance is running.
An existing config.local.json is never overwritten; account files that exist are kept.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

MODI = ("ladder", "merge", "off")
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def frage(de: str, en: str, standard: str = "") -> str:
    print(f"  {de}\n  {en}")
    try:
        antwort = input(f"  [{standard}] " if standard else "  > ").strip()
    except EOFError:
        antwort = ""
    return antwort or standard


def ja(de: str, en: str, standard: bool) -> bool:
    a = frage(de + (" [J/n]" if standard else " [j/N]"), en + (" [Y/n]" if standard else " [y/N]"))
    return standard if not a else a.lower() in ("j", "ja", "y", "yes")


def adb_exe(mumu: str) -> str | None:
    for teil in ("nx_main", "shell"):
        p = Path(mumu) / teil / "adb.exe"
        if p.is_file():
            return str(p)
    return None


def aktivitaet_lesen(adb: str | None, ziel: str, nutzer: int, paket: str) -> str:
    """Launch activity of the package, '' if the instance is off or the game is not installed."""
    if not adb or not paket:
        return ""
    try:
        subprocess.run([adb, "connect", ziel], capture_output=True, timeout=15, creationflags=NOWIN)
        out = subprocess.run([adb, "-s", ziel, "shell", "cmd", "package", "resolve-activity", "--brief",
                              "--user", str(nutzer), paket],
                             capture_output=True, text=True, timeout=20, creationflags=NOWIN).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""
    zeile = (out.strip().splitlines() or [""])[-1].strip()
    if "/" not in zeile:
        return ""
    pkg, akt = zeile.split("/", 1)
    return pkg + akt if akt.startswith(".") else akt


def account_md(acc: dict) -> str:
    emu = acc["emulator"]
    return (
        "---\n"
        "schema_version: 1\n"
        f"id: {acc['id']}\n"
        f"name: {json.dumps(acc['name'], ensure_ascii=False)}\n"
        "game: card-arena\n"
        "enabled: true\n"
        f"emulator: {{ instance: {emu['instance']}, android_user: {emu['android_user']}, adb: \"{emu['adb']}\" }}\n"
        f"tags: [{acc['mode']}]\n"
        "---\n\n"
        f"# {acc['name']}\n\n"
        f"MuMu instance {emu['instance']}, Android user {emu['android_user']}. Mode and account data live in "
        "config.local.json next to main.py; the mode can also be switched in the Control Center.\n"
    )


def deck_abfragen() -> list[str]:
    """8 deck cards, lower case with underscores. Unknown elixir costs are reported, not refused."""
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from engine.ladder.config import karte_kosten
    except Exception:  # noqa: BLE001 -- without the engine only the format is checked
        karte_kosten = None
    while True:
        roh = frage("8 Deckkarten, mit Komma getrennt (z. B. hog_rider, musketeer, ...; leer = später in config.local.json)",
                    "8 deck cards, comma separated (e.g. hog_rider, musketeer, ...; empty = later in config.local.json)")
        if not roh:
            return []
        deck = [k.strip().lower().replace(" ", "_").replace("-", "_") for k in roh.split(",") if k.strip()]
        if len(deck) != 8:
            print(f"  {len(deck)} Karten statt 8 - bitte erneut. / {len(deck)} cards instead of 8 - try again.")
            continue
        if karte_kosten is not None:
            unbekannt = [k for k in deck if karte_kosten(k) is None]
            if unbekannt:
                print(f"  Elixierkosten unbekannt / unknown elixir cost: {', '.join(unbekannt)} -> "
                      "accounts[].ladder.card_costs in config.local.json")
        return deck


def pakete_lesen(adb: str | None, ziel: str, nutzer: int) -> list[str]:
    """Third-party packages installed for this Android user ('' list if the instance is off)."""
    if not adb:
        return []
    try:
        subprocess.run([adb, "connect", ziel], capture_output=True, timeout=15, creationflags=NOWIN)
        out = subprocess.run([adb, "-s", ziel, "shell", "pm", "list", "packages", "-3", "--user", str(nutzer)],
                             capture_output=True, text=True, timeout=20, creationflags=NOWIN).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    return sorted(z.split(":", 1)[1].strip() for z in out.splitlines() if z.startswith("package:"))


def paket_waehlen(pakete: list[str]) -> str:
    if pakete:
        print("\n  Installierte Apps auf der ersten Instanz / installed apps on the first instance:")
        for i, p in enumerate(pakete, 1):
            print(f"   {i:2}. {p}")
        wahl = frage("Nummer der Spiel-App (oder Paketname eintippen)", "Number of the game app (or type the package name)")
        if wahl.isdigit() and 1 <= int(wahl) <= len(pakete):
            return pakete[int(wahl) - 1]
        return wahl
    return frage("Android-Paketname des Spiels (Instanz aus? dann z. B. aus den App-Infos ablesen)",
                 "Android package name of the game (instance off? read it from the app info)")


def accounts_abfragen() -> list[dict]:
    konten: list[dict] = []
    while True:
        n = len(konten) + 1
        print()
        name = frage(f"Account {n}: Anzeigename (leer = fertig)" if konten else "Account 1: Anzeigename",
                     f"Account {n}: display name (empty = done)" if konten else "Account 1: display name",
                     "" if konten else "Account 1")
        if not name:
            return konten
        inst = frage("MuMu-Instanz (Zahl aus dem Multi-Instanz-Manager)",
                     "MuMu instance (number from the multi-instance manager)", "0")
        nutzer = frage("Android-Nutzer in der Instanz (0 = Hauptprofil)", "Android user in the instance (0 = main)", "0")
        modus = ""
        while modus not in MODI:
            modus = frage("Modus: ladder | merge | off", "Mode: ladder | merge | off", "off").lower()
        geschuetzt = ja("Geschützt (nie Ladder spielen)?", "Protected (never play ladder)?", modus == "merge")
        i, u = int(inst) if inst.isdigit() else 0, int(nutzer) if nutzer.isdigit() else 0
        deck: list[str] = []
        if modus == "ladder" and not geschuetzt:
            deck = deck_abfragen()
        acc = {
            "id": f"account-{n}", "name": name,
            "emulator": {"instance": i, "android_user": u, "adb": f"127.0.0.1:{16384 + 32 * i}"},
            "mode": modus, "protected": geschuetzt, "request_card": "",
            "ladder": {"slot": str(n), "trophy_goal": 0, "trophy_floor": 0, "deck": deck, "card_levels": {}, "card_costs": {},
                       "war_decks": {}, "war_levels": {}, "more_elite_barbarians": False, "window_title": ""},
            "merge": {"hero": "", "trophy_floor": 0, "trophy_goal": 0, "experimental": False,
                      "unit_levels": {}, "unit_level_default": 1},
        }
        konten.append(acc)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bot-dir", required=True)
    ap.add_argument("--vault-dir", required=True)
    ap.add_argument("--mumu", default="")
    a = ap.parse_args()
    bot, vault = Path(a.bot_dir), Path(a.vault_dir)
    lokal = bot / "config.local.json"
    if lokal.exists():
        cfg = json.loads(lokal.read_text(encoding="utf-8-sig"))
        print(f"  config.local.json existiert schon - bleibt unverändert. / already exists - left unchanged.")
    else:
        cfg = json.loads((bot / "config.example.json").read_text(encoding="utf-8-sig"))
        print()
        cfg.setdefault("emulator", {})["mumu_path"] = a.mumu
        cfg["accounts"] = accounts_abfragen()
        adb = adb_exe(a.mumu)
        erst = (cfg["accounts"] or [{"emulator": {"adb": "127.0.0.1:16384", "android_user": 0}}])[0]["emulator"]
        cfg["app_package"] = paket_waehlen(pakete_lesen(adb, erst["adb"], erst["android_user"]))
        for acc in cfg["accounts"]:
            akt = aktivitaet_lesen(adb, acc["emulator"]["adb"], acc["emulator"]["android_user"], cfg["app_package"])
            if akt:
                cfg["app_activity"] = akt
                break
        if not cfg.get("app_activity"):
            print("  Start-Activity nicht gefunden (Instanz aus?) - später in config.local.json eintragen (app_activity).")
            print("  Launch activity not found (instance off?) - set app_activity in config.local.json later.")
        lokal.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"  OK  {lokal}")
    ordner = vault / "accounts"
    ordner.mkdir(parents=True, exist_ok=True)
    for acc in cfg.get("accounts") or []:
        datei = ordner / f"{acc['id']}.md"
        if not datei.exists():
            datei.write_text(account_md(acc), encoding="utf-8")
            print(f"  OK  {datei.name}")
    if any(acc.get("mode") == "ladder" and not acc.get("protected") for acc in cfg.get("accounts") or []):
        print("\n  Ladder: einmal je Account die Handkarten aufnehmen (Trainingsspiel starten):")
        print("  Ladder: capture the hand cards once per account (start a training match):")
        print("    .venv\\Scripts\\python.exe installer\\capture_cards.py --account account-1")
    return 0


if __name__ == "__main__":
    sys.exit(main())
