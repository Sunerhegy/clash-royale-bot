"""Write vault files: predictable YAML, atomic, only when the content changes.

YAML rules (the dashboard reads YAML 1.2, Obsidian shows frontmatter):
- strings with special characters or a leading digit in "..." (e.g. "127.0.0.1:16416", "02:00", "#ef4444")
- booleans only true/false; times and dates always as strings
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import yaml

KOPF = "# generiert von main.py --publish – Struktur im Modul-Code ändern"
_RESERVIERT = {"true", "false", "yes", "no", "on", "off", "null", "~", "y", "n"}
_EINFACH = re.compile(r"^[A-Za-zÄÖÜäöüß_][\wÄÖÜäöüß .()/+–\-]*$")


def _text(s: str) -> str:
    if s == "" or s.lower() in _RESERVIERT or s != s.strip() or not _EINFACH.match(s) or s.endswith(" -"):
        return json.dumps(s, ensure_ascii=False)
    return s


def skalar(v) -> str:
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(v) if v != int(v) else str(int(v)) if abs(v) < 1e15 else repr(v)
    return _text(str(v))


def _schluessel(k) -> str:
    k = str(k)
    return k if re.fullmatch(r"[A-Za-z_][\w.\-]*", k) and k.lower() not in _RESERVIERT else json.dumps(k, ensure_ascii=False)


def _ist_skalar(v) -> bool:
    return not isinstance(v, (dict, list))


def _fluss(v) -> str:
    """Kurze Form: [a, b] bzw. { k: v }."""
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{_schluessel(k)}: {_fluss(x)}" for k, x in v.items()) + " }" if v else "{}"
    if isinstance(v, list):
        return "[" + ", ".join(_fluss(x) for x in v) + "]"
    return skalar(v)


def _flach(v) -> bool:
    if isinstance(v, dict):
        return all(_ist_skalar(x) or (isinstance(x, list) and all(_ist_skalar(y) for y in x))
                   or (isinstance(x, dict) and all(_ist_skalar(y) for y in x.values())) for x in v.values())
    if isinstance(v, list):
        return all(_ist_skalar(x) for x in v)
    return True


def dump(daten, einzug: int = 0) -> str:
    """dict/list -> YAML text (block style, short lists/objects on one line)."""
    pad = " " * einzug
    zeilen: list[str] = []
    if isinstance(daten, dict):
        for k, v in daten.items():
            if _ist_skalar(v):
                zeilen.append(f"{pad}{_schluessel(k)}: {skalar(v)}")
            elif isinstance(v, (list, dict)) and not v:
                zeilen.append(f"{pad}{_schluessel(k)}: {'[]' if isinstance(v, list) else '{}'}")
            elif isinstance(v, list) and _flach(v) and len(_fluss(v)) <= 100:
                zeilen.append(f"{pad}{_schluessel(k)}: {_fluss(v)}")
            else:
                zeilen.append(f"{pad}{_schluessel(k)}:")
                zeilen.append(dump(v, einzug + 2))
    elif isinstance(daten, list):
        for v in daten:
            if _ist_skalar(v):
                zeilen.append(f"{pad}- {skalar(v)}")
            elif _flach(v) and len(_fluss(v)) <= 150:
                zeilen.append(f"{pad}- {_fluss(v)}")
            elif isinstance(v, dict):
                innen = dump(v, einzug + 2).splitlines()
                zeilen.append(f"{pad}- {innen[0].lstrip()}")
                zeilen.extend(innen[1:])
            else:
                zeilen.append(f"{pad}-")
                zeilen.append(dump(v, einzug + 2))
    else:
        zeilen.append(pad + skalar(daten))
    return "\n".join(zeilen)


def yaml_text(daten: dict, kopf: bool = True) -> str:
    text = (KOPF + "\n" if kopf else "") + dump(daten) + "\n"
    if yaml.safe_load(text) != json.loads(json.dumps(daten)):  # self-check: reads back identically
        raise ValueError("YAML-Ausgabe liest sich nicht identisch zurueck")
    return text


def schreiben(pfad: Path, text: str) -> bool:
    """Write atomically, only if the content changes. True = written."""
    pfad = Path(pfad)
    try:
        if pfad.read_text(encoding="utf-8") == text:
            return False
    except FileNotFoundError:
        pass
    pfad.parent.mkdir(parents=True, exist_ok=True)
    tmp = pfad.with_name(f".{pfad.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    for _ in range(10):
        try:
            os.replace(tmp, pfad)
            return True
        except PermissionError:                       # Obsidian/Dashboard liest gerade
            time.sleep(0.1)
    os.replace(tmp, pfad)
    return True


def frontmatter_lesen(pfad: Path) -> tuple[dict, str]:
    """-> (frontmatter, rest of the file). Without frontmatter: ({}, whole text)."""
    try:
        text = Path(pfad).read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}, ""
    m = re.match(r"^---\r?\n(.*?)\r?\n---\r?\n?(.*)$", text, re.S)
    if not m:
        return {}, text
    return (yaml.safe_load(m.group(1)) or {}), m.group(2)


def frontmatter_text(fm: dict, rest: str) -> str:
    text = "---\n" + dump(fm) + "\n---\n" + rest
    if (yaml.safe_load(dump(fm)) or {}) != json.loads(json.dumps(fm, default=str)):
        raise ValueError("Frontmatter liest sich nicht identisch zurueck")
    return text
