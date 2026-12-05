"""Device: MuMu emulator, adb and the game app in one Android profile.

Values come from config.local.json / accounts/<id>.md (emulator.instance / adb / android_user) and
~/.bot-control-center/config.json (mumu_path). Several accounts can share one MuMu instance as Android profiles.
Instances listed in emulator.excluded_instances are never touched.

- adb_sperre()     cross-process lock (runtime/locks/adb.lock) for profile/app switches and detection
- emulator_*       MuMuManager (only the account's instance)
- app_offen/app_oeffnen   the game in the account's profile
- display_token()  SurfaceFlinger display of the profile's window (exact via `dumpsys display`)
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

from core.laufzeit import RUNTIME, rt

from core import konten as _konten

PAKET = str(_konten.wert("app_package") or "")
AKTIVITAET = f"{PAKET}/{_konten.wert('app_activity') or ''}"
NIE_ANFASSEN = {int(i) for i in (_konten.wert("emulator.excluded_instances") or [])}   # never touched
_NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class _Geraet:
    def __init__(self):
        self.mumu = str(_konten.wert("emulator.mumu_path") or r"C:\Program Files\Netease\MuMuPlayer")
        self.instanz = 0
        self.adb_ziel = "127.0.0.1:16384"
        self.nutzer = "0"

    def einrichten(self, account_meta: dict | None = None, config: dict | None = None) -> None:
        if config is None:
            try:
                config = json.loads((Path.home() / ".bot-control-center" / "config.json").read_text(encoding="utf-8-sig"))
            except (FileNotFoundError, ValueError):
                config = {}
        self.mumu = str(_konten.wert("emulator.mumu_path") or config.get("mumu_path") or self.mumu)
        emu = (account_meta or {}).get("emulator") or {}
        if emu.get("instance") is not None:
            self.instanz = int(emu["instance"])
        if self.instanz in NIE_ANFASSEN:
            raise SystemExit(f"Emulator instance {self.instanz} is excluded in config.local.json – not touched.")
        self.adb_ziel = str(emu.get("adb") or f"127.0.0.1:{16384 + 32 * self.instanz}")
        self.nutzer = str(emu.get("android_user") if emu.get("android_user") is not None else 0)

    @property
    def manager_exe(self) -> str:
        return os.path.join(self.mumu, "nx_main", "MuMuManager.exe")


geraet = _Geraet()


# ---------------------------------------------------------------------- Lock
@contextlib.contextmanager
def adb_sperre(timeout: float = 120.0):
    """Across processes: only one bot switches profiles/apps or reads all displays at a time."""
    import msvcrt
    pfad = RUNTIME / "locks" / "adb.lock"
    pfad.parent.mkdir(parents=True, exist_ok=True)
    f = open(pfad, "a+")
    ende = time.time() + timeout
    while True:
        try:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            break
        except OSError:
            if time.time() > ende:
                f.close()
                raise TimeoutError("adb-Lock nicht frei")
            rt.schlaf(0.5)
    try:
        yield
    finally:
        try:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        finally:
            f.close()


# ---------------------------------------------------------------------- adb
def _client():
    import adbutils
    return adbutils.AdbClient(host="127.0.0.1", port=5037)


def adb_verbinden(ziel: str | None = None) -> bool:
    try:
        _client().connect(ziel or geraet.adb_ziel, timeout=20)
    except Exception:
        pass
    try:
        return "ok" in shell("echo ok", ziel=ziel, timeout=10)
    except Exception:
        return False


def shell(cmd: str, ziel: str | None = None, timeout: float = 30) -> str:
    return _client().device(ziel or geraet.adb_ziel).shell(cmd, timeout=timeout)


# ---------------------------------------------------------------------- Emulator
def emulator_info(instanz: int | str | None = None) -> dict:
    """MuMuManager info (read only). {} if the manager is missing."""
    ziel = "all" if instanz == "all" else str(geraet.instanz if instanz is None else instanz)
    try:
        r = subprocess.run([geraet.manager_exe, "info", "-v", ziel], capture_output=True, timeout=30,
                           stdin=subprocess.DEVNULL, creationflags=_NOWIN)
        return json.loads(r.stdout.decode("utf-8", errors="ignore") or "{}")
    except Exception as e:
        rt.log(f"GERAET: MuMuManager info fehlgeschlagen ({e})", level="warn", action="geraet")
        return {}


def emulator_laeuft() -> bool:
    return bool(emulator_info().get("is_android_started"))


def emulator_starten(warte_s: float = 300) -> bool:
    """Self-healing: start the account's instance and wait until Android has booted."""
    if emulator_laeuft() and adb_verbinden():
        return True
    if rt.trocken:
        rt.log(f"GERAET: Emulator-Instanz {geraet.instanz} ist aus (Trockenlauf: nicht starten)", action="geraet")
        return False
    rt.log(f"GERAET: Emulator-Instanz {geraet.instanz} antwortet nicht -> starte sie", action="geraet")
    try:
        subprocess.run([geraet.manager_exe, "control", "-v", str(geraet.instanz), "launch"], capture_output=True,
                       timeout=60, stdin=subprocess.DEVNULL, creationflags=_NOWIN)
    except Exception as e:
        rt.log(f"GERAET: Start fehlgeschlagen ({e})", level="error", action="geraet")
        return False
    ende = time.time() + warte_s
    while time.time() < ende:
        rt.schlaf(5)
        if adb_verbinden() and "1" in shell("getprop sys.boot_completed", timeout=10):
            rt.schlaf(20)  # services still need a moment after boot
            rt.log(f"GERAET: Emulator-Instanz {geraet.instanz} laeuft", action="geraet")
            return True
    rt.log(f"GERAET: Emulator nach {warte_s:.0f} s nicht bereit", level="error", action="geraet")
    return False


# ---------------------------------------------------------------------- Profil / App
def wm_display(nutzer: str | None = None, ziel: str | None = None) -> str | None:
    """Logical display ID (WindowManager) of the game window of this profile, else None."""
    u = geraet.nutzer if nutzer is None else str(nutzer)
    zeilen = shell("dumpsys window windows", ziel=ziel).splitlines()
    for i, z in enumerate(zeilen):
        if f"u{u} {PAKET}/" in z and "Window{" in z:
            for f in zeilen[i + 1:i + 6]:
                m = re.search(r"mDisplayId=(\d+)", f)
                if m:
                    return m.group(1)
    return None


def display_token(nutzer: str | None = None, ziel: str | None = None) -> str | None:
    """SurfaceFlinger token (for screencap -d) of the profile's window, exactly from `dumpsys display`
    (mDisplayId -> local:TOKEN). The old rule of thumb HWC = WM-1 was wrong after emulator restarts.
    """
    wm = wm_display(nutzer, ziel)
    if wm is None:
        return None
    for did, tok in re.findall(r"mDisplayId=(\d+)\s*\n\s*mPrimaryDisplayDevice=.*\(local:(\d+)\)",
                               shell("dumpsys display", ziel=ziel)):
        if did == wm:
            return tok
    return None


def app_offen(nutzer: str | None = None) -> bool:
    try:
        return wm_display(nutzer) is not None
    except Exception:                                  # dumpsys im Timeout (Emulator ausgelastet): Prozessliste
        u = geraet.nutzer if nutzer is None else str(nutzer)
        try:
            roh = shell("ps -A -o USER,NAME", timeout=10)
        except Exception:
            return False
        return re.search(rf"^u{u}_a\d+\s+{re.escape(PAKET)}\s*$", roh, re.M) is not None


def app_oeffnen(nutzer: str | None = None, warte_s: float = 60) -> bool:
    """Self-healing: start the profile and open the game in it (only this profile, nothing else)."""
    u = geraet.nutzer if nutzer is None else str(nutzer)
    if app_offen(u):
        return True
    if rt.trocken:
        rt.log(f"GERAET: Spiel in Profil {u} ist zu (Trockenlauf: nicht oeffnen)", action="geraet")
        return False
    rt.log(f"GERAET: oeffne Spiel in Android-Profil {u}", action="geraet")
    with adb_sperre():
        shell(f"am start-user {u}")
        shell(f"am start --user {u} -n {AKTIVITAET}")
    ende = time.time() + warte_s
    while time.time() < ende:
        rt.schlaf(2)
        if app_offen(u):
            rt.schlaf(10)                              # Ladebildschirm
            return True
    rt.log(f"GERAET: Spiel in Profil {u} hat kein Fenster bekommen", level="warn", action="geraet")
    return False


def app_schliessen(nutzer: str | None = None) -> bool:
    """Stop in the Control Center: close the game ONLY in this profile.
    Without adb_sperre: the engine may hold it for minutes, and the dashboard kills the bot after 8 s.
    The emulator stays on: other accounts may run on the same instance.
    """
    u = geraet.nutzer if nutzer is None else str(nutzer)
    if geraet.instanz in NIE_ANFASSEN:
        return False
    try:
        shell(f"am force-stop --user {u} {PAKET}", timeout=5)
        return True
    except Exception:
        return False


def screencap(token: str | None = None):
    """Image (BGR) of the display; without a token the default display."""
    import cv2
    import numpy as np
    cmd = f"screencap -d {token} -p" if token else "screencap -p"
    raw = _client().device(geraet.adb_ziel).shell(cmd, encoding=None, timeout=20)
    if not raw:
        return None
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
