"""Device control for merge accounts.

The ladder controller (engine/ladder/adb_controller.py) refuses accounts that are not ladder accounts on purpose.
This module is the counterpart: it only talks to the configured merge accounts (Android profiles) on the bot
emulator and nothing else.

It only taps what the caller says. Whether a tap is safe (never a ladder match!) is decided by mt_bot.py from the
image.

Command line (from the project folder, with .venv):
    python -m engine.merge.mt_geraet <android_user> oeffnen
    python -m engine.merge.mt_geraet <android_user> foto NAME          -> data/merge/bilder/NAME.png
    python -m engine.merge.mt_geraet <android_user> tippe X Y          (540x960 coordinates)
    python -m engine.merge.mt_geraet <android_user> wische X1 Y1 X2 Y2 [MS]
    python -m engine.merge.mt_geraet <android_user> schliessen
"""
from __future__ import annotations

import json
import os
import re
import sys
import time

import adbutils
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from core import konten as _konten  # noqa: E402

SERIAL = str(next(((k.get("emulator") or {}).get("adb") for k in _konten.konten()
                   if (k.get("emulator") or {}).get("adb")), "127.0.0.1:16384"))
# Every configured account may run the merge engine; unknown Android users are rejected.
ERLAUBT = {str(k["emulator"]["android_user"]): k.get("name") or k["id"] for k in _konten.konten()
           if (k.get("emulator") or {}).get("android_user") is not None}
PAKET = str(_konten.wert("app_package") or "")
AKTIVITAET = str(_konten.wert("app_activity") or "")
BREITE, HOEHE = 540, 960

_HIER = os.path.dirname(os.path.abspath(__file__))
PROJEKT = os.path.join(os.path.dirname(os.path.dirname(_HIER)), "runtime")  # runtime data lives in runtime/
ZUORDNUNG = os.path.join(PROJEKT, "data", "merge", "displays.json")
BILDER = os.path.join(PROJEKT, "data", "merge", "bilder")


def _jetzt() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


class _AdbSicher:
    """An AdbTimeout in ziehe() once ended the bot. A shell call is retried once with a fresh connection after a
    timeout/connection error.
    """
    def __init__(self):
        self._d = adbutils.AdbClient(host="127.0.0.1", port=5037).device(SERIAL)

    def shell(self, *a, **k):
        try:
            return self._d.shell(*a, **k)
        except (adbutils.errors.AdbTimeout, adbutils.errors.AdbError, ConnectionError, OSError) as ex:
            print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} ADB-WIEDERHOLUNG nach {type(ex).__name__}", flush=True)
            time.sleep(2)
            self._d = adbutils.AdbClient(host="127.0.0.1", port=5037).device(SERIAL)
            return self._d.shell(*a, **k)

    def __getattr__(self, n):
        return getattr(self._d, n)


class MTGeraet:
    def __init__(self, profil: str | int):
        profil = str(profil)
        if profil not in ERLAUBT:
            raise RuntimeError(f"Profil {profil} ist nicht erlaubt (nur {list(ERLAUBT)}).")
        self.profil = profil
        self.d = _AdbSicher()
        self._wm: str | None = None
        self._sf: str | None = None
        self._f: float | None = None  # real display width / 540 (after a restart possibly 2160x3840)
        self.schnell = False  # True only during mt_ki.runde() -> fast frame (mt_nemu) allowed
        self.nemu = None  # mt_nemu.NemuFoto (set by mt_ki); None -> always ADB

    # ---------------------------------------------------------- Displays
    def _sf_tokens(self) -> list[str]:
        out = self.d.shell("dumpsys SurfaceFlinger --display-id")
        return re.findall(r"Display (\d+) \(HWC display \d+\)", out)

    def wm_id(self, neu: bool = False) -> str | None:
        if self._wm and not neu:
            return self._wm
        zeilen = self.d.shell("dumpsys window windows").splitlines()
        for i, z in enumerate(zeilen):
            if f"u{self.profil} {PAKET}/" in z and "Window{" in z:
                for f in zeilen[i + 1:i + 6]:
                    m = re.search(r"mDisplayId=(\d+)", f)
                    if m:
                        self._wm = m.group(1)
                        return self._wm
        return None

    def _lade_zuordnung(self) -> dict:
        try:
            with open(ZUORDNUNG, encoding="utf-8") as f:
                return json.load(f)
        except Exception:  # noqa: BLE001
            return {}

    def sf_token(self, neu: bool = False) -> str:
        """SurfaceFlinger display of the window: HWC number = WM number - 1.

        Determined fresh on every rebuild, because opening/closing other profiles renumbers the displays.
        """
        if self._sf and not neu:
            return self._sf
        wm = self.wm_id(neu=True)
        # exact mapping from "dumpsys display" (mDisplayId -> local:TOKEN); the rule of thumb HWC = WM-1 was wrong
        # after emulator restarts and caused a crash loop.
        if wm:
            paare = re.findall(r"mDisplayId=(\d+)\s*\n\s*mPrimaryDisplayDevice=.*\(local:(\d+)\)",
                               self.d.shell("dumpsys display"))
            for did, tok in paare:
                if did == wm:
                    self._sf = tok
                    return tok
        z = self._lade_zuordnung().get(self.profil)
        # after a restart HWC = WM-1 did not hold (WM 10 -> HWC 15); a hand-checked mapping with the same WM number
        # therefore wins.
        if wm and z and z.get("wm") == wm and z.get("geprueft") and z["sf"] in self._sf_tokens():
            self._sf = z["sf"]
            return self._sf
        if wm:
            out = self.d.shell("dumpsys SurfaceFlinger --display-id")
            for tok, hwc in re.findall(r"Display (\d+) \(HWC display (\d+)\)", out):
                if int(hwc) == int(wm) - 1:
                    self._sf = tok
                    return tok
        z = self._lade_zuordnung().get(self.profil)
        if not z:
            raise RuntimeError(f"Kein Display fuer Profil {self.profil} bekannt - erst 'oeffnen'.")
        self._sf = z["sf"]
        return self._sf

    # ---------------------------------------------------------- Oeffnen
    def laeuft(self) -> bool:
        out = self.d.shell(f"pidof {PAKET}") or ""
        # pidof shows all profiles, so check via the window
        return bool(out.strip()) and self.wm_id(neu=True) is not None

    def oeffnen(self, warten_s: float = 60.0) -> dict:
        vorher = set(self._sf_tokens())
        self.d.shell(f"am start-user {self.profil}")
        self.d.shell(f"am start --user {self.profil} -n {PAKET}/{AKTIVITAET}")
        ende = time.time() + warten_s
        neu: list[str] = []
        wm = None
        while time.time() < ende:
            time.sleep(2)
            wm = self.wm_id(neu=True)
            neu = [t for t in self._sf_tokens() if t not in vorher]
            if wm and neu:
                break
        if not wm:
            raise RuntimeError("Spiel hat in diesem Profil kein Fenster bekommen.")
        time.sleep(3)
        sf = self.sf_token(neu=True)
        if not sf:
            raise RuntimeError("Display zum Fenster nicht gefunden - Abbruch.")
        z = self._lade_zuordnung()
        # small resolution like the bots: faster captures, taps in 540x960
        self.d.shell(f"wm size {BREITE}x{HOEHE} -d {wm}")
        z[self.profil] = {"wm": wm, "sf": sf, "zeit": _jetzt()}
        os.makedirs(os.path.dirname(ZUORDNUNG), exist_ok=True)
        with open(ZUORDNUNG, "w", encoding="utf-8") as f:
            json.dump(z, f, indent=1)
        self._wm, self._sf = wm, sf
        return z[self.profil]

    def schliessen(self) -> None:
        self.d.shell(f"am force-stop --user {self.profil} {PAKET}")

    # ---------------------------------------------------------- Bild
    def _override_pruefen(self) -> None:
        """Before the first frame per window check that the 'wm size' override 540x960 applies; without it the raw frame
        is 2160x3840 (33 MB) and every frame takes ~70 s.
        """
        try:
            wm = self.wm_id()
        except Exception:  # noqa: BLE001
            return
        if not wm or getattr(self, "_override_wm", None) == wm:
            return
        self._override_wm = wm
        ist = self.d.shell(f"wm size -d {wm}") or ""
        if f"Override size: {BREITE}x{HOEHE}" not in ist and "Physical size: 0x0" not in ist:
            self.d.shell(f"wm size {BREITE}x{HOEHE} -d {wm}")
            time.sleep(1.5)
            self._f = None
            print(time.strftime("%Y-%m-%d %H:%M:%S") + f" AUFLOESUNG Profil {self.profil} Display {wm}: "
                  f"'{' | '.join(ist.split(chr(10))).strip()}' -> Override {BREITE}x{HOEHE} gesetzt", flush=True)

    def foto(self) -> np.ndarray:
        """Fast frame via the MuMu interface (mt_nemu) if allowed and checked against ADB; otherwise ADB.
        During an ADB frame mt_nemu checks the display if needed (own thread).
        """
        n = self.nemu
        if n is None:
            return self._foto_adb()
        try:
            wm = self.wm_id()
            did = int(wm) if wm else None
        except Exception:  # noqa: BLE001
            did = None
        if self.schnell:
            b = n.bild(did)
            if b is not None:
                return b
        pruef = n.pruef_start(did)
        bild = None
        try:
            bild = self._foto_adb()
            return bild
        finally:
            if pruef:
                n.pruef_ende(bild)

    def _foto_adb(self) -> np.ndarray:
        self._override_pruefen()
        raw = self.d.shell(f"screencap -d {self.sf_token()}", encoding=None)
        w = int.from_bytes(raw[0:4], "little")
        h = int.from_bytes(raw[4:8], "little")
        kopf = len(raw) - w * h * 4
        if 0 < w < 5000 and 0 < h < 5000 and kopf in (12, 16):
            px = np.frombuffer(raw, np.uint8, count=w * h * 4, offset=kopf).reshape(h, w, 4)
            bild = cv2.cvtColor(px, cv2.COLOR_RGBA2BGR)
        else:
            raw = self.d.shell(f"screencap -d {self.sf_token()} -p", encoding=None)
            bild = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if bild is None:  # e.g. display token stale after an emulator restart
            if getattr(self, "_neu_versucht", False):
                self._neu_versucht = False  # otherwise the display is never looked up again (endless restart loop)
                raise RuntimeError("screencap liefert kein Bild")
            bild = np.zeros((HOEHE, BREITE, 3), np.uint8)
        if bild.mean() < 3 and not getattr(self, "_neu_versucht", False):
            self._neu_versucht = True
            self.sf_token(neu=True)
            bild = self._foto_adb()
        self._neu_versucht = False
        if bild.shape[1] > 2 * BREITE and not getattr(self, "_override_versucht", False):
            # A display at 2160x3840 without the 'wm size' override made every frame take 70 s (bot nearly blind). Like
            # AdbController._aufloesung_sichern: set the override, recompute the tap factor, repeat the frame.
            self._override_versucht = True
            try:
                wm = self._wm_pflicht()
                self.d.shell(f"wm size {BREITE}x{HOEHE} -d {wm}")
                time.sleep(1.5)
                self._f = None
                print(time.strftime("%Y-%m-%d %H:%M:%S") + f" AUFLOESUNG Profil {self.profil} Display {wm}: "
                      f"{bild.shape[1]}x{bild.shape[0]} -> Override {BREITE}x{HOEHE} gesetzt, Faktor {self.faktor()}", flush=True)
                return self._foto_adb()
            finally:
                self._override_versucht = False
        if bild.shape[1] != BREITE:
            bild = cv2.resize(bild, (BREITE, HOEHE), interpolation=cv2.INTER_AREA)
        return bild

    def foto_speichern(self, name: str) -> str:
        os.makedirs(BILDER, exist_ok=True)
        pfad = os.path.join(BILDER, f"{name}.png")
        cv2.imwrite(pfad, self.foto())
        return pfad

    # ---------------------------------------------------------- Eingabe
    def _wm_pflicht(self) -> str:
        wm = self.wm_id()
        if not wm:
            raise RuntimeError(f"Profil {self.profil}: kein Spiel-Fenster.")
        return wm

    def faktor(self) -> float:
        """After a PC restart the MuMu displays can be 2160x3840 instead of 540x960: frames were scaled down but taps not
        scaled up (every tap landed top left). So all input is scaled.
        """
        if self._f is None:
            # with 'Override size' (wm size 540x960 -d N) the last value counts
            m = re.findall(r"(\d+)x\d+", self.d.shell(f"wm size -d {self._wm_pflicht()}"))
            self._f = int(m[-1]) / BREITE if m else 1.0
        return self._f

    def _s(self, v: float) -> int:
        return int(round(v * self.faktor()))

    def _finger(self, punkte) -> bool:
        """Direct finger (mt_nemu) while the fast frame is allowed and checked, only at display width 540."""
        if not self.schnell or self.nemu is None or self._wm is None or self.faktor() != 1.0:
            return False
        did = int(self._wm)
        return self.nemu.finger_pruefen(did, self.d.shell) and self.nemu.finger(did, punkte)

    def tippe(self, x: int, y: int) -> None:
        if self._finger([(x, y, 0.03)]):
            return
        self.d.shell(f"input -d {self._wm_pflicht()} tap {self._s(x)} {self._s(y)}")

    def wische(self, x1: int, y1: int, x2: int, y2: int, ms: int = 300) -> None:
        self.d.shell(f"input -d {self._wm_pflicht()} swipe {self._s(x1)} {self._s(y1)} {self._s(x2)} {self._s(y2)} {int(ms)}")

    def ziehe(self, x1: int, y1: int, x2: int, y2: int, ms: int = 400, schritte: int = 8, nachfassen: bool = True) -> None:
        """Drag troops from the bench to the board as a real finger move.

        'input draganddrop' moved nothing and only opened the unit's info panel. So DOWN, hold briefly, MOVE in steps,
        UP, all in ONE shell call.
        """
        n = 6
        weg = [(x1, y1, 0.05)] + [(x1 + (x2 - x1) * k / n, y1 + (y2 - y1) * k / n, 0.016) for k in range(1, n)]
        if self._finger(weg + [(x2, y2 - 2, 0.03), (x2, y2, 0.05)]):
            return
        d = f"input -d {self._wm_pflicht()} motionevent"
        # every 'input motionevent' is its own process (~0.17 s) -> steps/regrab are configurable
        cmds = [f"{d} DOWN {self._s(x1)} {self._s(y1)}", "sleep 0.15"]
        for s in range(1, schritte + 1):
            x = x1 + (x2 - x1) * s / schritte
            y = y1 + (y2 - y1) * s / schritte
            cmds += [f"{d} MOVE {self._s(x)} {self._s(y)}", f"sleep {ms / 1000 / schritte:.3f}"]
        # the unit lags behind the finger -> regrab at the target and hold, then release
        if nachfassen:
            cmds += ["sleep 0.15", f"{d} MOVE {self._s(x2)} {self._s(y2 - 2)}", "sleep 0.15",
                     f"{d} MOVE {self._s(x2)} {self._s(y2)}", "sleep 0.25", f"{d} UP {self._s(x2)} {self._s(y2)}"]
        else:
            cmds += ["sleep 0.12", f"{d} MOVE {self._s(x2)} {self._s(y2 - 2)}", "sleep 0.08", f"{d} UP {self._s(x2)} {self._s(y2)}"]
        self.d.shell("; ".join(cmds))


def main(argv: list[str]) -> None:
    if len(argv) < 2:
        print(__doc__)
        return
    g = MTGeraet(argv[0])
    cmd = argv[1]
    if cmd == "oeffnen":
        print(g.oeffnen())
    elif cmd == "foto":
        print(g.foto_speichern(argv[2] if len(argv) > 2 else f"p{g.profil}_{int(time.time())}"))
    elif cmd == "tippe":
        g.tippe(int(argv[2]), int(argv[3]))
    elif cmd == "wische":
        g.wische(*map(int, argv[2:6]), int(argv[6]) if len(argv) > 6 else 300)
    elif cmd == "ziehe":
        g.ziehe(*map(int, argv[2:6]), int(argv[6]) if len(argv) > 6 else 400)
    elif cmd == "schliessen":
        g.schliessen()
    else:
        print("unbekannt:", cmd)


if __name__ == "__main__":
    main(sys.argv[1:])
