"""Staggered start: three detectors loading at the same time overload the GPU.

Before loading the detector every process waits for a start window: at least `allgemein.start_staffelung_s`
seconds between two starts. Shared state in runtime/locks/startfenster.json, guarded by a lock file (msvcrt).
Meanwhile the status is waiting, "Wartet auf Startfenster (GPU)".
"""
from __future__ import annotations

import json
import os
import time

from core.laufzeit import RUNTIME, rt

DATEI = RUNTIME / "locks" / "startfenster.json"
LOCK = RUNTIME / "locks" / "startfenster.lock"


def _versuche(abstand: float) -> float:
    """Take the play window if free. -> 0 = taken, else seconds until the next free window."""
    import msvcrt
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK, "a+") as f:
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return 1.0
        try:
            try:
                letzter = float(json.loads(DATEI.read_text(encoding="utf-8")).get("letzter_start", 0))
            except (FileNotFoundError, ValueError):
                letzter = 0.0
            rest = letzter + abstand - time.time()
            if rest > 0:
                return rest
            tmp = DATEI.with_name(f".{DATEI.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps({"letzter_start": time.time(), "account": rt.account}), encoding="utf-8")
            os.replace(tmp, DATEI)
            return 0.0
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def abwarten() -> None:
    abstand = float(rt.wert("allgemein.start_staffelung_s", 80) or 0)
    if abstand <= 0 or rt.trocken:
        return
    gemeldet = False
    while True:
        rest = _versuche(abstand)
        if rest <= 0:
            if gemeldet:
                rt.log("STARTFENSTER frei – lade die Erkennung", action="start")
            return
        if not gemeldet:
            rt.log(f"STARTFENSTER: anderer Account lädt gerade – warte {rest:.0f} s (GPU)", action="start")
            gemeldet = True
        rt.melde("startfenster", "Wartet auf Startfenster (GPU)", status="waiting")
        rt.schlaf(min(5.0, max(0.5, rest)))
