"""Discovery (read-only): which game accounts exist on this PC?

Sources: MuMuManager (running instances), adb `pm list users`, installed package per Android profile, window
display (`dumpsys`). Starts nothing, taps nothing. Excluded instances are never touched, not even read via adb.
Game data: trophies from the engine's trophy book (runtime/data/dashboard/pokale.json); name/tag only from
config.local.json (reading them in the game would need taps).

Result: accounts/<id>.md in the vault (bot fields only), mapping "instance:profile" -> id in runtime/accounts.json.
User fields (name, enabled, tags, text) are never overwritten, accounts never deleted. New accounts: enabled false +
tags [neu-erkannt] + question in the dashboard. Example files of the simulator (tags [beispiel]) are replaced once
by the real ones.
"""
from __future__ import annotations

import datetime
import json
import re
from pathlib import Path

from core import geraet as g
from core.dateien import frontmatter_lesen, frontmatter_text, schreiben
from core.konten import GESCHUETZT_NUTZER, POKAL_SLOT
from core.laufzeit import RUNTIME, rt

SPIEL = "card-arena"
NIE_ANFASSEN = g.NIE_ANFASSEN  # excluded instance (other software)

def _bekannte() -> tuple[dict, dict, dict]:
    """Accounts from config.local.json: {"instance:user": id}, {id: {name, tags}}, {id: text}."""
    from core.konten import konten
    standard, bekannt, text = {}, {}, {}
    for k in konten():
        emu = k.get("emulator") or {}
        if emu.get("android_user") is not None:
            standard[f"{int(emu.get('instance') or 0)}:{emu['android_user']}"] = k["id"]
        bekannt[k["id"]] = {"name": k.get("name") or k["id"], "tags": [str(k.get("mode") or "off")]}
        text[k["id"]] = (f"Mode from config.local.json: {k.get('mode') or 'off'}"
                       + (" (protected: never ladder)" if k.get("protected") else "") + ".")
    return standard, bekannt, text


STANDARD, BEKANNT, TEXT = _bekannte()
BOT_FELDER = ("emulator", "player_tag", "ingame_name", "trophies", "arena", "clan", "discovered_at", "last_seen",
              "discovery_status")
ZUORDNUNG = RUNTIME / "accounts.json"


def _jetzt() -> str:
    return datetime.datetime.now().isoformat(timespec="minutes")


def _spiel_ordner(link) -> Path:
    if link is not None:
        return Path(link.dir)
    cfg = json.loads((Path.home() / ".bot-control-center" / "config.json").read_text(encoding="utf-8-sig"))
    return Path(cfg["obsidian_vault"]) / cfg.get("vault_root_folder", "Bots") / SPIEL


def _zuordnung_laden() -> dict:
    try:
        z = json.loads(ZUORDNUNG.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        z = {}
    return {**STANDARD, **z}


def _instanzen() -> dict[int, dict]:
    roh = g.emulator_info("all") or {}
    if "index" in roh:  # only one instance -> single object
        roh = {roh["index"]: roh}
    aus = {}
    for k, v in roh.items():
        try:
            aus[int(k)] = v if isinstance(v, dict) else {}
        except (TypeError, ValueError):
            continue
    return aus


def _nutzer(ziel: str) -> list[int]:
    """Android profiles. First the directory /data/system/users (answers at once, even when the emulator is so
    busy that `pm`/`cmd user` time out), otherwise `pm list users`.
    """
    ids = sorted({int(t) for t in g.shell("ls /data/system/users", ziel=ziel, timeout=10).split() if t.isdigit()})
    if ids:
        return ids
    for zeile in g.shell("pm list users", ziel=ziel, timeout=20).splitlines():
        if "UserInfo{" in zeile:
            try:
                ids.append(int(zeile.split("UserInfo{", 1)[1].split(":", 1)[0]))
            except ValueError:
                pass
    return ids or [0]


def _paket_da(u: int, ziel: str) -> bool | None:
    """Game installed in the profile? None = not readable (package service does not answer)."""
    try:
        return f"package:{g.PAKET}" in g.shell(f"pm list packages --user {u} {g.PAKET}", ziel=ziel, timeout=8)
    except Exception:
        return None


def _laufend(ziel: str) -> set[int]:
    """Profiles in which the game is running (process list, fast; u<N>_a<M> = profile N)."""
    try:
        roh = g.shell("ps -A -o USER,NAME", ziel=ziel, timeout=10)
    except Exception:
        return set()
    return {int(m) for m in re.findall(rf"^u(\d+)_a\d+\s+{re.escape(g.PAKET)}\s*$", roh, re.M)}


def _pokale() -> dict:
    try:
        return json.loads((RUNTIME / "data" / "dashboard" / "pokale.json").read_text(encoding="utf-8")) or {}
    except (FileNotFoundError, ValueError):
        return {}


def suchen() -> tuple[dict[str, dict], set[int]]:
    """-> ({"inst:profil": {emulator: ..., game data...}}, checked instances, uncertain "inst:profil"). Read-only calls."""
    gefunden, geprueft, unsicher = {}, set(), set()
    pokale = _pokale()
    for inst, info in sorted(_instanzen().items()):
        if inst in NIE_ANFASSEN or not info.get("is_android_started"):
            continue
        ziel = f"{info.get('adb_host_ip') or '127.0.0.1'}:{info.get('adb_port') or 16384 + 32 * inst}"
        g.adb_verbinden(ziel)
        try:
            nutzer = _nutzer(ziel)
        except Exception as ex:
            rt.log(f"DISCOVERY: Instanz {inst} per adb nicht lesbar ({ex})", level="warn", action="discovery")
            continue
        geprueft.add(inst)
        laufend = _laufend(ziel)
        paket_lesbar = True
        for u in nutzer:
            da = _paket_da(u, ziel) if paket_lesbar else None
            if da is None:
                paket_lesbar = False  # one timeout -> stop waiting for this instance
                bekannt = f"{inst}:{u}" in STANDARD
                if u in laufend or bekannt:
                    da = True  # running right now or confirmed by the user
                else:
                    rt.log(f"DISCOVERY: Profil {u} auf Instanz {inst} gefunden, App-Status nicht lesbar (Emulator "
                           f"ausgelastet) – nächste Erkennung prüft erneut", level="warn", action="discovery")
                    unsicher.add(f"{inst}:{u}")
                    continue
            if not da:
                continue
            emu = {"instance": inst, "android_user": u, "adb": ziel}
            if u in laufend:  # display only if the game is open in that profile
                try:
                    tok = g.display_token(str(u), ziel=ziel)
                    if tok:
                        emu["display"] = tok
                except Exception:
                    pass
            daten = {"emulator": emu}
            slot = POKAL_SLOT.get(str(u))
            if slot and (pokale.get(slot) or {}).get("pokale") is not None:
                daten["trophies"] = int(pokale[slot]["pokale"])
            gefunden[f"{inst}:{u}"] = daten
    return gefunden, geprueft, unsicher


def _neue_id(schluessel: str, belegt: set[str]) -> str:
    inst, u = schluessel.split(":")
    basis = f"account-i{inst}-p{u}"
    kid, n = basis, 2
    while kid in belegt:
        kid, n = f"{basis}-{n}", n + 1
    return kid


def _account_schreiben(ordner: Path, aid: str, daten: dict | None, status: str) -> tuple[bool, bool]:
    """-> (geschrieben, neu angelegt)."""
    pfad = ordner / "accounts" / f"{aid}.md"
    fm, rest = frontmatter_lesen(pfad)
    jetzt = _jetzt()
    neu = False
    if not fm or "beispiel" in (fm.get("tags") or []):  # new file or simulator example: prefill once
        bekannt = BEKANNT.get(aid)
        emu = (daten or {}).get("emulator") or {}
        fm = {"schema_version": 1, "id": aid, "name": (bekannt or {}).get("name", f"Konto {aid}"), "game": SPIEL,
              "enabled": bekannt is not None, "tags": list((bekannt or {}).get("tags", ["neu-erkannt"]))}
        neu = bekannt is None
        rest = (f"\n# {fm['name']}\n\n{TEXT.get(aid) or ''}\n\n"
                f"Vom Bot erkannt am {jetzt}: MuMu-Instanz {emu.get('instance', '?')}, Android-Profil "
                f"{emu.get('android_user', '?')}.\n"
                + ("" if bekannt else "Noch nicht freigegeben – zum Spielen `enabled: true` setzen.\n")
                + "\nDie Felder `emulator`, Spieldaten, `discovered_at`, `last_seen` und `discovery_status` pflegt der "
                  "Bot (`main.py --discover`); `name`, `enabled`, `tags` und dieser Text gehören dir.\n")
    neu_fm = dict(fm)
    neu_fm.setdefault("schema_version", 1)
    neu_fm.setdefault("id", aid)
    neu_fm.setdefault("game", SPIEL)
    bekannt = BEKANNT.get(aid) or {}
    if daten is not None:
        neu_fm["emulator"] = {**(fm.get("emulator") or {}), **daten["emulator"]}
        if "trophies" in daten:
            neu_fm["trophies"] = daten["trophies"]
    for k in ("player_tag", "ingame_name", "trophies", "arena", "clan"):
        if neu_fm.get(k) is None:
            neu_fm[k] = bekannt.get(k)
    neu_fm["discovered_at"] = fm.get("discovered_at") or jetzt
    neu_fm["last_seen"] = jetzt if status == "gefunden" else fm.get("last_seen")
    neu_fm["discovery_status"] = status
    if rt.trocken:
        return False, neu
    return schreiben(pfad, frontmatter_text(neu_fm, rest)), neu


def erkennen(link=None, quelle: str = "bot") -> dict:
    """Find accounts and register them in the vault. -> {"gefunden": [...], "neu": [...], "nicht_gefunden": [...]}"""
    ordner = _spiel_ordner(link)
    zuordnung = _zuordnung_laden()
    with g.adb_sperre():
        gefunden, geprueft, unsicher = suchen()
    vorhandene = {p.stem for p in (ordner / "accounts").glob("*.md")}
    belegt = vorhandene | set(zuordnung.values())
    ergebnis = {"gefunden": [], "neu": [], "nicht_gefunden": []}
    for schluessel, daten in gefunden.items():
        aid = zuordnung.get(schluessel)
        if not aid:
            aid = _neue_id(schluessel, belegt)
            zuordnung[schluessel] = aid
            belegt.add(aid)
        _, neu = _account_schreiben(ordner, aid, daten, "gefunden")
        ergebnis["neu" if neu else "gefunden"].append(aid)
    for schluessel, aid in zuordnung.items():  # checked instance, but the account is gone
        inst = int(schluessel.split(":")[0])
        if schluessel not in gefunden and schluessel not in unsicher and inst in geprueft and aid in vorhandene:
            _account_schreiben(ordner, aid, None, "nicht_gefunden")
            ergebnis["nicht_gefunden"].append(aid)
    if not rt.trocken:
        schreiben(ZUORDNUNG, json.dumps(zuordnung, ensure_ascii=False, indent=1) + "\n")
    text = (f"DISCOVERY ({quelle}): Instanzen geprüft {sorted(geprueft) or '-'}; gefunden {ergebnis['gefunden']}; "
            f"neu {ergebnis['neu']}; nicht gefunden {ergebnis['nicht_gefunden']}"
            + (f"; App-Status offen {sorted(unsicher)}" if unsicher else "")
            + (" (Trockenlauf: nichts geschrieben)" if rt.trocken else ""))
    rt.log(text, action="discovery")
    if link is not None and rt.link is None:
        link.log("info", "discovery", text)
    for aid in ergebnis["neu"]:
        if link is not None and getattr(link, "connected", False):
            link.ask(f"Account {aid} ist neu und nicht freigegeben", ["Verstanden"], timeout_s=120,
                     context=[f"Datei: accounts/{aid}.md – zum Spielen enabled: true setzen."])
    return ergebnis
