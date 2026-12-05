"""Runtime: everything a bot step reports to or asks from the dashboard link.

One object `rt` per process (= one account). Also works without the dashboard link (tools, --dry-run,
--discover): console only then.

- schlaf(s)        pause that reacts to stop at once (main thread only; background threads: time.sleep)
- pruefe()         stop requested -> abort
- sicherer_punkt() also wait out a pause (between two actions)
- melde()          report loop_node_id + activity + status
- log()            console + dashboard log
- kennzahl/zaehle/heute_plus   metrics, progress (watchdog), daily counters
- fortschritt      persistent counters in runtime/fortschritt/<account>.json (survive restarts, per account)
"""
from __future__ import annotations

import collections
import datetime
import json
import os
import threading
import time
from pathlib import Path

HIER = Path(__file__).resolve().parent.parent          # bots/card-arena
RUNTIME = HIER / "runtime"
SPIEL = "card-arena"


class Abbruch(BaseException):
    """Stop from the user (dashboard). BaseException so the many `except Exception` handlers of the engine do not
    swallow it. The bot exits, game and emulator stay open.
    """


class _Laufzeit:
    def __init__(self):
        self.link = None
        self.account = "-"
        self.trocken = False
        self.modul_id: str | None = None          # gerade laufendes Modul
        self.knoten_ids: set[str] = set()         # alle Knoten des Ablaufs
        self._haupt = threading.get_ident()
        self._ring: collections.deque[str] = collections.deque(maxlen=200)
        self._aufgaben: collections.deque[str] = collections.deque()
        self._lock = threading.RLock()
        self._fs: dict = {}
        self._fs_geladen = False

    # ------------------------------------------------------------------ setup
    def einrichten(self, link=None, account: str = "-", trocken: bool = False) -> None:
        self.link, self.account, self.trocken = link, account, trocken
        self._haupt = threading.get_ident()
        self._fs_laden()

    @property
    def im_haupt(self) -> bool:
        return threading.get_ident() == self._haupt

    # ------------------------------------------------------------------ Einstellungen
    def wert(self, key: str, default=None):
        if self.link is None:
            return default
        v = self.link.get(key, default)
        return default if v is None else v

    def im_zeitfenster(self, jetzt: datetime.datetime | None = None) -> bool:
        """General -> play time window. Off = always. Past midnight allowed (from > to)."""
        if not self.wert("allgemein.spielzeit_aktiv", False):
            return True
        fenster = self.wert("allgemein.spielzeit", {}) or {}
        try:
            von = datetime.time.fromisoformat(str(fenster.get("from", "00:00")))
            bis = datetime.time.fromisoformat(str(fenster.get("to", "23:59")))
        except ValueError:
            return True
        t = (jetzt or datetime.datetime.now()).time()
        return von <= t < bis if von <= bis else (t >= von or t < bis)

    # ------------------------------------------------------------------ control
    @property
    def stopp(self) -> bool:
        return self.link is not None and self.link.stop_requested

    @property
    def pausiert(self) -> bool:
        return self.link is not None and self.link.paused

    def pruefe(self) -> None:
        if self.im_haupt and self.stopp:
            raise Abbruch("Stopp angefordert")

    def schlaf(self, s: float) -> None:
        if s <= 0:
            return
        if not self.im_haupt or self.link is None:
            time.sleep(s)
            return
        self.pruefe()
        if not self.link.sleep(s):
            raise Abbruch("Stopp angefordert")

    def sicherer_punkt(self) -> None:
        """Between two actions: stop at once, wait out a pause here."""
        self.pruefe()
        if self.pausiert:
            self.log("Pausiert – warte auf Weiter", action="pause")
            self.melde(None, "Pausiert", status="paused")
            if not self.link.wait_if_paused():
                raise Abbruch("Stopp angefordert")
            self.log("Weiter nach Pause", action="pause")
        self.pruefe()

    def warte_bis(self, ende: float, knoten: str, text: str) -> None:
        """Long wait with status waiting. Reacts to stop, pause and commands."""
        self.melde(knoten, text, status="waiting")
        while time.time() < ende:
            self.sicherer_punkt()
            if self.aufgabe_wartet():
                return
            self.schlaf(min(5.0, max(0.1, ende - time.time())))

    # ------------------------------------------------------------------ Befehle (Force-Tasks)
    def _hole_aufgaben(self) -> None:
        if self.link is None:
            return
        while True:
            a = self.link.next_force_task()
            if a is None:
                return
            self._aufgaben.append(a)
            self.log(f"BEFEHL erhalten: {a} – läuft an der nächsten sicheren Stelle", action="force_task")

    def aufgabe_wartet(self) -> bool:
        self._hole_aufgaben()
        return bool(self._aufgaben)

    def naechste_aufgabe(self) -> str | None:
        self._hole_aufgaben()
        return self._aufgaben.popleft() if self._aufgaben else None

    def nimm_aufgabe(self, aufgabe: str) -> bool:
        self._hole_aufgaben()
        if aufgabe in self._aufgaben:
            self._aufgaben.remove(aufgabe)
            return True
        return False

    # ------------------------------------------------------------------ Melden
    def melde(self, knoten: str | None, activity: str | None = None, status: str = "running") -> None:
        if self.link is None:
            if activity:
                print(f"[{status}] {knoten}: {activity}", flush=True)
            return
        patch = {"status": status}
        if knoten is not None:
            patch["loop_node_id"] = knoten
        if activity is not None:
            patch["activity"] = activity
        st = self.link.state
        if all(st.get(k) == v for k, v in patch.items()):
            return
        self.link.update(**patch)

    def kennzahl(self, **werte) -> None:
        with self._lock:
            self._fs.setdefault("kennzahlen", {}).update(werte)
            self._fs_speichern()
        if self.link is not None:
            self.link.update(metrics=werte)

    def zaehle(self, key: str, n: int = 1) -> None:
        """Progress for the watchdog (progress), only counts up."""
        with self._lock:
            p = self._fs.setdefault("progress", {})
            p[key] = int(p.get(key, 0)) + n
            wert = p[key]
            self._fs_speichern()
        if self.link is not None:
            self.link.update(progress={key: wert})

    def heute_plus(self, key: str, n: int = 1) -> int:
        """Daily counter (reset at midnight), reported as a metric right away."""
        with self._lock:
            tag = datetime.date.today().isoformat()
            h = self._fs.setdefault("heute", {})
            if h.get("_tag") != tag:
                h.clear()
                h["_tag"] = tag
            h[key] = int(h.get(key, 0)) + n
            wert = h[key]
            self._fs_speichern()
        self.kennzahl(**{key: wert})
        return wert

    def heute(self, key: str) -> int:
        h = self._fs.get("heute", {})
        return int(h.get(key, 0)) if h.get("_tag") == datetime.date.today().isoformat() else 0

    # ------------------------------------------------------------------ Log
    def log(self, text: str, level: str = "info", action: str | None = None, mode: str | None = None) -> None:
        zeile = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {text}"
        self._ring.append(zeile)
        if self.link is not None:
            if action is None:
                erstes = text.split(" ", 1)[0].strip(":-").lower()
                action = "".join(c for c in erstes if c.isalnum() or c in "_-") or "info"
            try:
                self.link.log(level, action, text, mode=mode or self.modul_id)  # prints to stdout itself
                return
            except Exception:
                pass
        try:
            print(zeile, flush=True)
        except UnicodeEncodeError:
            print(zeile.encode("ascii", "replace").decode(), flush=True)

    def letzte_zeilen(self, n: int = 12) -> list[str]:
        return list(self._ring)[-n:]

    # ------------------------------------------------------------------ Bilder
    @staticmethod
    def jpeg(bild, breite: int = 540, qualitaet: int = 60) -> bytes | None:
        import cv2
        if bild is None:
            return None
        h = bild.shape[0] * breite // bild.shape[1]
        ok, jpg = cv2.imencode(".jpg", cv2.resize(bild, (breite, h), interpolation=cv2.INTER_AREA),
                               [cv2.IMWRITE_JPEG_QUALITY, qualitaet])
        return jpg.tobytes() if ok else None

    def live(self, bild) -> None:
        """Live image to the dashboard (dashboard_link throttles to 2 s itself)."""
        if self.link is None or bild is None:
            return
        try:
            jpg = self.jpeg(bild, 540, 60)
            if jpg:
                self.link.screenshot(jpg)
        except Exception:
            pass

    # ------------------------------------------------------------------ persistent progress
    @property
    def fortschritt(self) -> dict:
        return self._fs

    def _fs_pfad(self) -> Path:
        return RUNTIME / "fortschritt" / f"{self.account}.json"  # one file per account: no race

    def _fs_laden(self) -> None:
        with self._lock:
            try:
                self._fs = json.loads(self._fs_pfad().read_text(encoding="utf-8")) or {}
            except (FileNotFoundError, ValueError):
                self._fs = {}
            self._fs_geladen = True

    def _fs_speichern(self) -> None:
        if not self._fs_geladen or self.trocken:
            return
        with self._lock:
            p = self._fs_pfad()
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(self._fs, ensure_ascii=False, indent=1), encoding="utf-8")
            for _ in range(10):
                try:
                    os.replace(tmp, p)
                    return
                except PermissionError:
                    time.sleep(0.05)
            os.replace(tmp, p)

    def speichere(self) -> None:
        self._fs_speichern()


rt = _Laufzeit()
