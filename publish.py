"""Publish: build the files the dashboard reads from the module code.

Runs on `main.py --publish` and on every bot start. Only changed files are written (atomically, with the header
"generiert von main.py --publish").

Always:          manifest.yaml, settings-schema.yaml, presets/<game>_just_play.yaml,
                 data/modes.md, data/cards.md, data/troops.md
Once:            settings/<acc>.yaml (migration: active_profile custom, start values; only if no file kept by
                 bot/user exists yet)
Never touched:   settings/<acc>.yaml afterwards (belongs to the dashboard/user), other presets, existing rows in
                 data/*.md (only added/column zuletzt_gesehen; rows of removed modules -> 'abgelaufen', never deleted)
From the user:   name, icon, color, description in the manifest are set only the first time.
Afterwards the same as a template into obsidian/ (for new installs, without settings/state/logs).
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path

import yaml

from core.ablauf import KERN_KNOTEN
from core.dateien import KOPF, frontmatter_lesen, schreiben, yaml_text
from core.geraet import PAKET
from core.laufzeit import RUNTIME
from modules import Modul, alle, modi

SPIEL = "card-arena"
VERSION = "2.1.0"
HIER = Path(__file__).resolve().parent
VORLAGE = HIER / "obsidian"

ERSTMALS = {  # only on the first publish; afterwards the fields belong to the user
    "name": "Card Arena",
    "icon": "gamepad",
    "color": "#3b82f6",
    "description": "Ladder mit lernender KI oder Merge-Modus je Account, dazu Clan-Krieg und Anfragen – "
                   "nie Gems, nie Ladder auf geschützten Accounts.",
}
MAIN = "{bots_path}/{game}/main.py"

SICHERHEIT = [
    "Nie Gems ausgeben, nie etwas kaufen; Pass-, Kronen- und Event-Belohnungen nur mit eingeschaltetem Knopf",
    "Geschützte Accounts: nie Ladder-Spiele (nur Merge-Modus, Clan-Krieg mit freien Decks, Anfragen)",
    "Unter der Pokal-Untergrenze des Accounts (config.local.json) keine Ladder-Spiele",
    "„Ein anderes Gerät verbindet sich“: nie „Neu laden“ tippen",
    "Startet sich nie selbst und keine anderen Accounts; STOP beendet nur den Bot – Spiel und Emulator bleiben offen",
    "Ausgeschlossene MuMu-Instanzen werden nie angefasst; CPU/GPU höchstens 80 %",
]


# ====================================================================== Hilfen
def _vault() -> Path:
    import os
    cfg_file = Path(os.environ.get("DASHBOARD_CONFIG") or Path.home() / ".bot-control-center" / "config.json")
    cfg = json.loads(cfg_file.read_text(encoding="utf-8-sig"))
    return Path(cfg["obsidian_vault"]) / cfg.get("vault_root_folder", "Bots")


def _lesen(pfad: Path) -> dict | None:
    try:
        return yaml.safe_load(pfad.read_text(encoding="utf-8")) or {}
    except FileNotFoundError:
        return None


def _generiert(pfad: Path) -> bool:
    try:
        return KOPF in pfad.read_text(encoding="utf-8")
    except FileNotFoundError:
        return False


def _zelle(v) -> str:
    return str(v if v is not None else "").replace("|", "/").replace("\n", " ").strip()


def _python() -> str:
    """Own .venv of the bot; config.local.json "python" overrides it (e.g. a shared environment)."""
    from core.konten import wert
    eigen = wert("python")
    return str(eigen).replace("\\", "/") if eigen else "{bots_path}/{game}/.venv/Scripts/python.exe"


# ====================================================================== Einstellungen
def standard_reihenfolge(module: list[Modul], an: set[str] | None = None) -> list[dict]:
    return [{"id": m.id, "enabled": (m.id in an) if an is not None else bool(m.standard_an)} for m in modi(module)]


def _modul_feld(m: Modul, s: dict) -> dict:
    f = {k: v for k, v in s.items() if not k.startswith("_")}
    f["key"] = f"{m.id}.{s['key']}"
    return f


def schema(module: list[Modul]) -> dict:
    allgemein = {
        "id": "allgemein",
        "label": "Allgemein",
        "icon": "settings",
        "description": "Reihenfolge der Spielmodi und Grundverhalten. Der Modus des Accounts (Ladder, Merge oder Aus) "
                       "wählt das Spielmodul.",
        "fields": [
            {"key": "allgemein.modus", "type": "dropdown", "label": "Modus", "default": "",
             "options": [{"value": "", "label": "Aus Konfigurationsdatei"},
                         {"value": "ladder", "label": "Ladder", "description": "Pokalspiele"},
                         {"value": "merge", "label": "Merge", "description": "Merge-Auto-Battler"},
                         {"value": "off", "label": "Aus", "description": "Account wird nicht gespielt"}],
             "help": "Gilt ab dem nächsten Spiel, ohne Neustart. Geschützte Accounts spielen nie Ladder."},
            {"key": "allgemein.reihenfolge", "type": "ordered-list", "label": "Reihenfolge der Spielmodi",
             "items_from": {"source": "modes", "filter": {"art": "modus"}}, "allow_disable": True,
             "default": standard_reihenfolge(module),
             "help": "Von oben nach unten läuft das erste fällige Modul. Ladder und Merge-Modus laufen "
                     "dauerhaft und geben an sicheren Stellen (Lobby) ab."},
            {"key": "allgemein.start_staffelung_s", "type": "number", "label": "Start-Staffelung (GPU)",
             "default": 80, "min": 0, "max": 600, "unit": "s",
             "help": "Mindestabstand zwischen zwei Bot-Starts: drei Erkennungen gleichzeitig laden sprengt die GPU. "
                     "0 = aus."},
            {"key": "allgemein.lastgrenze", "type": "number", "label": "Lastgrenze CPU/GPU", "default": 80,
             "min": 30, "max": 80, "unit": "%",
             "help": "Darüber bremst der Bot. Höchstens 80 % (fest im Code)."},
            {"key": "allgemein.spielzeit_aktiv", "type": "toggle", "label": "Nur in einem Zeitfenster spielen",
             "default": False},
            {"key": "allgemein.spielzeit", "type": "time-range", "label": "Spielzeit",
             "default": {"from": "08:00", "to": "23:30"},
             "visible_if": {"field": "allgemein.spielzeit_aktiv", "truthy": True},
             "help": "Außerhalb spielt der Bot das laufende Match fertig und parkt in der Lobby."},
            {"key": "allgemein.erkennung_intervall_min", "type": "number", "label": "Accounts prüfen alle",
             "default": 30, "min": 0, "max": 1440, "unit": "min",
             "help": "Nur in der Lobby. 0 = nur beim Start und per Knopf."},
        ],
    }
    abschnitte = [allgemein]
    for m in module:
        if not m.settings:
            continue
        abschnitte.append({"id": m.id, "label": m.label, "icon": m.icon, "description": m.description,
                           "collapsed": True, "fields": [_modul_feld(m, s) for s in m.settings]})
    abschnitte.append({
        "id": "sicherheit",
        "label": "Sicherheit (fest im Code)",
        "icon": "lock",
        "description": "Diese Regeln sind keine Einstellungen – der Code erzwingt sie immer.",
        "collapsed": True,
        "fields": [{"key": "sicherheit._gesperrt", "type": "toggle", "label": "Feste Regeln aktiv", "default": True,
                    "disabled_if": {"field": "sicherheit._gesperrt", "truthy": False},
                    "help": " · ".join(SICHERHEIT)}],
    })
    return {"schema_version": 1, "game": SPIEL, "sections": abschnitte}


def werte(module: list[Modul], an: set[str] | None = None) -> dict:
    v: dict = {"allgemein": {}}
    for sec in schema(module)["sections"]:
        if sec["id"] == "sicherheit":
            continue
        for f in sec["fields"]:
            teile = f["key"].split(".")
            ziel = v
            for t in teile[:-1]:
                ziel = ziel.setdefault(t, {})
            ziel[teile[-1]] = f.get("default")
    v["allgemein"]["reihenfolge"] = standard_reihenfolge(module, an)
    return v


# ====================================================================== Ablauf (mode_loop)
def ablauf(module: list[Modul], an: list[str], alt: dict | None = None) -> dict:
    """mode_loop = the real main loop (core/ablauf.py + nodes of the enabled modules)."""
    nach = {m.id: m for m in module}
    aktiv = [nach[i] for i in an if i in nach and nach[i].art == "modus"]
    knoten = [dict(k) for k in KERN_KNOTEN]
    kanten: list[dict] = [
        {"from": "start", "to": "startfenster"},
        {"from": "startfenster", "to": "lobby", "kind": "if", "label": "Emulator und Spiel bereit"},
        {"from": "startfenster", "to": "selbstheilung", "kind": "else", "label": "nicht bereit"},
        {"from": "selbstheilung", "to": "lobby"},
        {"from": "lobby", "to": "discovery", "kind": "if", "label": "Prüfzeit / Befehl"},
        {"from": "discovery", "to": "lobby"},
        {"from": "lobby", "to": "pause_lobby", "kind": "if", "label": "Pause / außerhalb Zeitfenster"},
        {"from": "pause_lobby", "to": "lobby"},
    ]
    for nr, m in enumerate(aktiv, 1):
        for k in m.knoten():
            knoten.append({key: k[key] for key in ("id", "label", "kind", "description") if k.get(key)}
                          | ({"mode": m.id} if k["id"] == m.id else {}))
            for e in k.get("edges") or []:
                kante = {"from": k["id"], "to": e["to"]}
                if e.get("kind") and e["kind"] != "next":
                    kante["kind"] = e["kind"]
                if e.get("label"):
                    kante["label"] = e["label"]
                kanten.append(kante)
        kanten.append({"from": "lobby", "to": m.id, "kind": "if", "label": f"{nr}. fällig"})
    kanten += [
        {"from": "lobby", "to": "warten", "kind": "else", "label": "nichts fällig"},
        {"from": "warten", "to": "lobby"},
    ]
    ids = [k["id"] for k in knoten]
    doppelt = {i for i in ids if ids.count(i) > 1}
    if doppelt:
        raise SystemExit(f"Ablauf-Knoten doppelt: {sorted(doppelt)}")
    fehlt = [f"{e['from']}->{e['to']}" for e in kanten if e["to"] not in ids or e["from"] not in ids]
    if fehlt:
        raise SystemExit(f"Ablauf-Kanten zeigen ins Leere: {fehlt}")
    pos = {k.get("id"): k.get("pos") for k in ((alt or {}).get("nodes") or []) if k.get("pos")}
    for k in knoten:
        if k["id"] in pos:
            k["pos"] = pos[k["id"]]
    return {"start": "start", "nodes": knoten, "edges": kanten}


def just_play(module: list[Modul], alt: dict | None = None) -> dict:
    an = [m.id for m in modi(module) if m.standard_an]
    return {
        "schema_version": 1,
        "game": SPIEL,
        "name": "just_play",
        "label": "Just Play",
        "description": "Ladder-Accounts: Anfrage, Clan-Krieg, dann Ladder mit lernender KI. Merge-Accounts: Anfrage, "
                       "Clan-Krieg (freie Decks), dazwischen Merge-Modus. Nie Gems, nie Ladder auf geschützten "
                       "Accounts.",
        "highlights": ["allgemein.reihenfolge", "ladder.aktiv", "clan_war.aktiv", "requests.aktiv",
                       "allgemein.spielzeit_aktiv"],
        "values": werte(module, set(an)),
        "mode_loop": ablauf(module, an, (alt or {}).get("mode_loop")),
    }


# ====================================================================== Manifest
def manifest(module: list[Modul], alt: dict | None, presets: list[str]) -> dict:
    alt = alt or {}
    nutzer = {k: alt.get(k, v) for k, v in ERSTMALS.items()}
    start = {"command": _python(), "cwd": "{bots_path}/{game}", "env": {"PYTHONIOENCODING": "utf-8"}}
    from core.konten import konten
    schalter: list[dict] = []
    kennzahlen, befehle = [], [
        {"id": "discovery", "label": "Accounts prüfen",
         "description": "Emulator-Profile nach Spiel-Accounts durchsuchen (nur lesen)"},
    ]
    for m in module:
        kennzahlen += [{x: v for x, v in k.items() if not x.startswith("_")} for k in m.metrics]
        befehle += [dict(b) for b in m.force_tasks]
        schalter += [{**t, "accounts": wo} for t in m.quick_toggles
                     if (wo := [k["id"] for k in konten() if m.allowed_on(k["id"], k)])]
    for liste, was in ((kennzahlen, "key"), (befehle, "id")):
        ids = [k[was] for k in liste]
        if len(ids) != len(set(ids)):
            raise SystemExit(f"doppelt: {sorted({k for k in ids if ids.count(k) > 1})}")
    return {
        "schema_version": 1,
        "id": SPIEL,
        **nutzer,
        "game_package": PAKET,
        "bot": {
            "version": VERSION,
            "protocol_version": 1,
            "heartbeat_interval_s": 10,
            "compatible_schemas": {"settings": [1], "state": [1], "preset": [1], "data": [1]},
            "launch": {**start, "args": ["-u", MAIN, "--game", "{game}", "--account", "{account}",
                                         "--profile", "{profile}"]},
            "discover": {**start, "args": ["-u", MAIN, "--game", "{game}", "--discover"]},
        },
        "features": {"just_play": True, "custom": True, "live_control": True, "history": True, "debug": True,
                     "flow": True},
        "settings_schema": "settings-schema.yaml",
        "data_sources": {"modes": "data/modes.md", "cards": "data/cards.md", "troops": "data/troops.md"},
        "presets": presets,
        "force_tasks": befehle,
        "quick_toggles": schalter,
        "game_actions": [
            {"id": "clankrieg", "label": "Clankriegsmodus", "icon": "gamepad",
             "description": "Alle Accounts nacheinander starten, nur Clan-Krieg spielen (nie Ladder), "
                            "danach jeden wieder stoppen und das Spiel schließen. Laufende Bots werden vorher gestoppt.",
             "confirm": "Clankriegsmodus starten? Laufende Bots dieses Spiels (auch Merge) werden dafür gestoppt.",
             "args": ["-u", MAIN, "--game", "{game}", "--aktion", "clankrieg"]},
        ],
        "status_metrics": kennzahlen,
        "watchdog": {
            "heartbeat_timeout_s": 35,
            "stuck_after_s": 600,  # one match incl. rewards or one merge round
            "no_progress_after_s": 2700,  # clan war waits, merge game ~10 min
            "progress_keys": ["matches_played"],
            "max_restarts_per_hour": 3,
        },
        "emulator": {"adapter": "mumu", "package": PAKET},
    }


# ====================================================================== data/*.md
def _tabelle_lesen(pfad: Path) -> tuple[list[str], list[dict]]:
    try:
        zeilen = pfad.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return [], []
    tab = [z for z in zeilen if z.strip().startswith("|")]
    if len(tab) < 2:
        return [], []
    kopf = [c.strip() for c in tab[0].strip().strip("|").split("|")]
    reihen = []
    for z in tab[2:]:
        zellen = [c.strip() for c in z.strip().strip("|").split("|")]
        if len(zellen) == len(kopf):
            reihen.append(dict(zip(kopf, zellen)))
    return kopf, reihen


def _tabelle(kopf: list[str], reihen: list[dict]) -> str:
    out = ["| " + " | ".join(kopf) + " |", "| " + " | ".join("---" for _ in kopf) + " |"]
    out += ["| " + " | ".join(_zelle(r.get(k)) for k in kopf) + " |" for r in reihen]
    return "\n".join(out)


def _md(titel: str, text: str, kopf: list[str], reihen: list[dict], extra: str = "") -> str:
    return ("---\n" + KOPF + "\nschema_version: 1\nid_column: id\nlabel_column: name\n" + extra + "---\n\n"
            f"# {titel}\n\n{text}\n\n" + _tabelle(kopf, reihen) + "\n")


def _zusammen(neu: list[dict], alt_pfad: Path | None, kopf: list[str], markieren: dict | None = None) -> list[dict]:
    """New rows + old rows that no longer exist (never delete, never rename IDs)."""
    ids = {r["id"] for r in neu}
    if alt_pfad is not None:
        _, alte = _tabelle_lesen(alt_pfad)
        alt_nach = {r.get("id"): r for r in alte}
        for r in neu:  # values only the old file knows (e.g. zuletzt_gesehen)
            for k, v in (alt_nach.get(r["id"]) or {}).items():
                if k in kopf and not r.get(k) and v:
                    r[k] = v
        for r in alte:
            if r.get("id") and r["id"] not in ids:
                neu.append({**{k: r.get(k, "") for k in kopf}, **(markieren or {})})
                ids.add(r["id"])
    return neu


MODI_SPALTEN = ["id", "name", "art", "accounts", "description"]


def modes_md(module: list[Modul], alt: Path | None = None) -> str:
    def wo(m: Modul) -> str:
        return {"ladder": "ladder", "merge": "merge"}.get(m.id, "alle")
    reihen = [{"id": m.id, "name": m.label, "art": m.art, "accounts": wo(m), "description": m.description}
              for m in module]
    reihen = _zusammen(reihen, alt, MODI_SPALTEN, {"art": "abgelaufen"})
    return _md("Spielmodi", "Eine Zeile je Modul in `modules/` (art `modus` = in der Reihenfolge, `einstellung` = nur "
               "Einstellungen). `accounts` = wo das Modul laufen darf (fest im Code). Zeilen werden nie gelöscht – "
               "entfernte Module stehen als `abgelaufen` da.", MODI_SPALTEN, reihen)


KARTEN_SPALTEN = ["id", "name", "seltenheit", "elixier", "zuletzt_gesehen"]
TRUPPEN_SPALTEN = ["id", "name", "seltenheit", "elixier", "anforderbar", "zuletzt_gesehen"]
SELTENHEIT = {"Common": "gewöhnlich", "Rare": "selten", "Epic": "episch", "Legendary": "legendär",
              "Champion": "Champion"}


EXTRA_KARTEN = {  # missing in the engine card data, but requested
    "heal_spirit": {"seltenheit": "Rare", "kosten": 1, "geschwindigkeit_mt_s": 120},
}


def _karten() -> dict:
    try:
        k = json.loads((RUNTIME / "data" / "kartendaten.json").read_text(encoding="utf-8")).get("karten") or {}
    except (FileNotFoundError, ValueError):
        k = {}
    return {**EXTRA_KARTEN, **k}


def _gesehen() -> dict:
    """Card -> last seen in game (date), from runtime/fortschritt/*.json of all accounts."""
    aus: dict = {}
    for p in (RUNTIME / "fortschritt").glob("*.json"):
        try:
            for k, d in (json.loads(p.read_text(encoding="utf-8")).get("gesehen") or {}).items():
                aus[k] = max(aus.get(k, ""), str(d))
        except (OSError, ValueError):
            continue
    return aus


def _name(kid: str) -> str:
    basis, _, ev = kid.partition("_ev")
    return basis.replace("_", " ").title() + (" (Evolution)" if ev else "")


def cards_md(alt: Path | None = None) -> str:
    g = _gesehen()
    reihen = [{"id": k, "name": _name(k), "seltenheit": SELTENHEIT.get(v.get("seltenheit"), v.get("seltenheit")),
               "elixier": v.get("kosten"), "zuletzt_gesehen": g.get(k, "")} for k, v in sorted(_karten().items())]
    reihen = _zusammen(reihen, alt, KARTEN_SPALTEN)
    return _md("Karten", "Aus den Kartendaten der Engine (runtime/data/kartendaten.json). `zuletzt_gesehen` = Datum, an "
               "dem der Bot die Karte zuletzt auf der Hand erkannt hat. Neue Karten ergänzt der Bot; Zeilen werden nie "
               "gelöscht.", KARTEN_SPALTEN, reihen)


def troops_md(alt: Path | None = None) -> str:
    g = _gesehen()
    reihen = [{"id": k, "name": _name(k), "seltenheit": SELTENHEIT.get(v.get("seltenheit"), v.get("seltenheit")),
               "elixier": v.get("kosten"),
               "anforderbar": "nein" if v.get("seltenheit") in ("Legendary", "Champion") or "_ev" in k else "ja",
               "zuletzt_gesehen": g.get(k, "")}
              for k, v in sorted(_karten().items()) if (v.get("geschwindigkeit_mt_s") or 0) > 0]
    reihen = _zusammen(reihen, alt, TRUPPEN_SPALTEN)
    return _md("Truppen", "Einheiten aus den Kartendaten (bewegliche Karten, ohne Zauber und Gebäude). "
               "`anforderbar` = im Clan anforderbar (nicht legendär/Champion).", TRUPPEN_SPALTEN, reihen)


# ====================================================================== Migration settings/<acc>.yaml


def _migration(spiel: Path, module: list[Modul], raus) -> None:
    """Once: settings/<acc>.yaml (active_profile custom, start values incl. the request card) for every detected account
    without its own file. A simulator placeholder (old schema without `allgemein`) is replaced once. Afterwards the
    file belongs to the dashboard/user and is never written again.
    """
    jetzt = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    for acc in sorted((spiel / "accounts").glob("*.md")):
        aid = acc.stem
        st = spiel / "settings" / f"{aid}.yaml"
        alt = _lesen(st)
        if alt is not None and (alt.get("updated_by") == "migration" or "allgemein" in (alt.get("values") or {})):
            continue  # belongs to the user
        fm, _ = frontmatter_lesen(acc)
        if "beispiel" in (fm.get("tags") or []):
            continue  # only after --discover (real data)
        v = werte(module)
        from core.konten import konto
        karte = konto(aid, fm).get("request_card")
        if karte:
            v.setdefault("requests", {})["karte"] = [karte]
        erlaubt = {m.id for m in module if m.allowed_on(aid, fm)}
        for eintrag in (v.get("allgemein") or {}).get("reihenfolge") or []:
            if eintrag.get("id") not in erlaubt:  # fixed forbidden modes off right away (otherwise only a SPERRE warning)
                eintrag["enabled"] = False
        raus(st, "# Einmalig vom Bot angelegt (Migration). Danach gehört die Datei dem Dashboard/Nutzer.\n"
             + yaml_text({"schema_version": 1, "game": SPIEL, "account": aid, "active_profile": "custom",
                          "updated_at": jetzt, "updated_by": "migration", "values": v}, kopf=False))


# ====================================================================== Publish
def veroeffentlichen(root: Path | None = None, vorlage: bool = True, still: bool = False) -> list[str]:
    """Build everything. root = bots folder in the vault. Returns the changed files (relative to root)."""
    root = Path(root) if root else _vault()
    spiel = root / SPIEL
    module = alle()
    geaendert: list[str] = []

    def raus(pfad: Path, text: str) -> None:
        if schreiben(pfad, text):
            geaendert.append(str(pfad.relative_to(root)).replace("\\", "/"))

    jp = root / "presets" / f"{SPIEL}_just_play.yaml"
    raus(jp, yaml_text(just_play(module, _lesen(jp) if _generiert(jp) else None)))
    namen = sorted(p.stem[len(SPIEL) + 1:] for p in (root / "presets").glob(f"{SPIEL}_*.yaml"))
    presets = ["just_play"] + [n for n in namen if n != "just_play"]

    mf = spiel / "manifest.yaml"
    raus(mf, yaml_text(manifest(module, _lesen(mf) if _generiert(mf) else None, presets)))
    raus(spiel / "settings-schema.yaml", yaml_text(schema(module)))

    for name, bauen in (("modes", lambda a: modes_md(module, a)), ("cards", cards_md), ("troops", troops_md)):
        p = spiel / "data" / f"{name}.md"
        raus(p, bauen(p if _generiert(p) else None))

    _migration(spiel, module, raus)

    if vorlage:
        _vorlage(module)
    if not still:
        print(f"PUBLISH: {len(module)} Module, {len(geaendert)} Dateien geändert"
              + (": " + ", ".join(geaendert) if geaendert else ""), flush=True)
    return geaendert


VORLAGE_ACCOUNT = """---
schema_version: 1
id: account-1
name: "Account 1 (Pokal)"
game: card-arena
enabled: true
emulator: { instance: 0, android_user: 0, adb: "127.0.0.1:16384" }
tags: [pokal]
---

# Account 1 (Pokal)

Spiel auf MuMu-Instanz 0, Android-Profil 0. Die Felder `emulator`, Spieldaten, `discovered_at`, `last_seen`
und `discovery_status` pflegt der Bot (`main.py --discover`); `name`, `enabled`, `tags` und dieser Text gehören dir.
"""


def _vorlage(module: list[Modul]) -> None:
    """obsidian/ = template of the vault folder for new installs (without settings/state/logs)."""
    v = VORLAGE
    schreiben(v / "manifest.yaml", yaml_text(manifest(module, None, ["just_play"])))
    schreiben(v / "settings-schema.yaml", yaml_text(schema(module)))
    schreiben(v / "presets" / f"{SPIEL}_just_play.yaml", yaml_text(just_play(module)))
    schreiben(v / "data" / "modes.md", modes_md(module))
    schreiben(v / "data" / "cards.md", cards_md())
    schreiben(v / "data" / "troops.md", troops_md())
    schreiben(v / "accounts" / "account-1.md", VORLAGE_ACCOUNT)


def pruefen(root: Path | None = None) -> list[str]:
    """Quick self-check of the generated files (for --publish and tests). Returns problems."""
    root = Path(root) if root else _vault()
    spiel = root / SPIEL
    probleme = []
    mf = _lesen(spiel / "manifest.yaml") or {}
    sc = _lesen(spiel / "settings-schema.yaml") or {}
    for p in mf.get("presets") or []:
        if not (root / "presets" / f"{SPIEL}_{p}.yaml").exists():
            probleme.append(f"Preset fehlt: {p}")
    for name, rel in (mf.get("data_sources") or {}).items():
        kopf, _ = _tabelle_lesen(spiel / rel)
        if not kopf:
            probleme.append(f"Datenquelle {name}: keine Tabelle in {rel}")
    keys = [f["key"] for s in sc.get("sections") or [] for f in s.get("fields") or []]
    if len(keys) != len(set(keys)):
        probleme.append("Einstellungs-Keys doppelt")
    _, modi_reihen = _tabelle_lesen(spiel / "data" / "modes.md")
    bekannt = {r["id"] for r in modi_reihen if r.get("art") == "modus"}
    jp = _lesen(root / "presets" / f"{SPIEL}_just_play.yaml") or {}
    for it in ((jp.get("values") or {}).get("allgemein") or {}).get("reihenfolge") or []:
        if it["id"] not in bekannt:
            probleme.append(f"Reihenfolge enthält unbekannten Modus {it['id']} (Warnung im Dashboard)")
    ids = {n["id"] for n in (jp.get("mode_loop") or {}).get("nodes") or []}
    for m in modi(alle()):
        if m.standard_an:
            for k in m.knoten_ids():
                if k not in ids:
                    probleme.append(f"Knoten {k} fehlt im just_play-Ablauf")
    for acc in sorted((spiel / "settings").glob("*.yaml")):
        werte_acc = (_lesen(acc) or {}).get("values") or {}
        for it in (werte_acc.get("allgemein") or {}).get("reihenfolge") or []:
            if isinstance(it, dict) and it.get("id") not in bekannt:
                probleme.append(f"{acc.name}: Reihenfolge enthält unbekannten Modus {it.get('id')}")
    return probleme
