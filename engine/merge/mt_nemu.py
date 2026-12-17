"""Fast frame via the MuMu renderer interface: READ-ONLY, only the configured instance.

ADB screencap costs 1.4-3.4 s per frame under load and shows a state 0.7-1.5 s old on arrival. The MuMu
installation ships external_renderer_ipc.dll: nemu_capture_display returns the frame of an Android display
directly from the renderer in ~60 ms (RGBA, vertically flipped, 2160x3840 or 3840x2160).

nemu display = Android display (wm_id). A landscape display matches when rotated clockwise; another display once
returned the same frame for minutes (frozen). So a display only counts after a check: during an ADB frame a
thread collects nemu frames, the best one must match the ADB frame (orientation is determined there). The check is
valid for NEMU_GUELTIG_S and renewed on ADB frames once less than NEMU_ERNEUERN_S is left. Frame unchanged for
NEMU_STILL_S -> re-check; error or failed check -> NEMU_SPERRE_S ADB only. The fast frame is used only if the
caller allows it (MTGeraet.schnell, mt_ki: only in the placement phase); menus, lobby and the mode star stay ADB.
"""
from __future__ import annotations

import ctypes
import os
import re
import threading
import time

import cv2
import numpy as np

import sys  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from core import konten as _konten  # noqa: E402

MUMU = str(_konten.wert("emulator.mumu_path") or r"C:\Program Files\Netease\MuMuPlayer")
DLL = os.path.join(MUMU, "nx_device", "12.0", "shell", "sdk", "external_renderer_ipc.dll")
INSTANZ = int(next(((k.get("emulator") or {}).get("instance") for k in _konten.konten()
                    if (k.get("emulator") or {}).get("instance") is not None), 0))
BREITE, HOEHE = 540, 960
NEMU_GUELTIG_S = 90.0  # a passed check stays valid this long
NEMU_ERNEUERN_S = 45.0  # ADB captures check again when less validity is left
NEMU_SPERRE_S = 300.0  # after a failed check / error only ADB for this long
NEMU_SPERRE_KURZ_S = 20.0  # check without a clear result (e.g. orientation not distinguishable)
NEMU_STILL_S = 4.0  # fast frame unchanged this long -> re-check (a display can freeze)
NEMU_MAD_MAX = 3.0  # check: mean deviation (grey 135x240) from the ADB capture at most
NEMU_MAD_KLAR = 9.0  # above: display surely does not match -> long lock
NEMU_PRUEF_TAKT = 0.05  # pause between nemu images during the ADB capture (each image adds ~40 ms)
NEMU_STAT_ALLE = 500        # Statistikzeile alle n Schnellfotos
# The buffer is the bilinear 4x upscale of the 540x960 frame (wm size override; the model matches the buffer up
# to rounding, deviation 0.18). Inverse filter for [1/16, 7/8, 1/16], DC gain 1: deviation to the ADB frame
# 1.09 -> 0.16, sharpness 0.59 -> 1.00, bot detection identical on 11 pairs (1 borderline case)
NEMU_SCHAERFE = np.array([0.0059, -0.0828, 1.1538, -0.0828, 0.0059], np.float32)
_DREH = {"cw": cv2.ROTATE_90_CLOCKWISE, "ccw": cv2.ROTATE_90_COUNTERCLOCKWISE}


def _jetzt() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


class NemuFoto:
    def __init__(self, log=None):
        self.log = log or (lambda t: print(f"{_jetzt()} {t}", flush=True))
        self._lib = None
        self._h = 0
        self._puf = None
        self._sperre = threading.Lock()  # never DLL + buffer from two threads at once
        self._dreh = None  # "so" | "cw" | "ccw" after a passed check
        self._did = None  # checked display number
        self._ok_bis = 0.0
        self._aus_bis = 0.0
        self._still = None  # (grey image, since) for freeze detection
        self._faden = None
        self._halt = None
        self._proben: list = []
        self._p_did = None
        self._fkal = None  # confirmed mapping 540x960 -> input of the DLL
        self._fkal_did = None
        self.n_nemu = 0
        self.t_nemu = 0.0
        self.n_pruef = 0
        self.n_pruef_ok = 0

    # ------------------------------------------------------------ DLL
    def _verbinden(self) -> bool:
        if self._h:
            return True
        if self._lib is None:
            os.add_dll_directory(os.path.dirname(DLL))
            lib = ctypes.CDLL(DLL)
            lib.nemu_connect.argtypes = [ctypes.c_wchar_p, ctypes.c_int]
            lib.nemu_connect.restype = ctypes.c_int
            lib.nemu_disconnect.argtypes = [ctypes.c_int]
            lib.nemu_disconnect.restype = None
            lib.nemu_capture_display.argtypes = [ctypes.c_int, ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                                                 ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_ubyte)]
            lib.nemu_capture_display.restype = ctypes.c_int
            i = ctypes.c_int
            lib.nemu_input_event_finger_touch_down.argtypes = [i, i, i, i, i]
            lib.nemu_input_event_finger_touch_down.restype = i
            lib.nemu_input_event_finger_touch_up.argtypes = [i, i, i]
            lib.nemu_input_event_finger_touch_up.restype = i
            self._lib = lib
        self._h = int(self._lib.nemu_connect(MUMU, INSTANZ) or 0)
        return bool(self._h)

    def finger_pruefen(self, did, shell) -> bool:
        """Once per window: where does Android really see the finger? MuMu treats the display as landscape. Tries the known mappings at a neutral spot."""
        if did is None or self._fkal_did == did:
            return bool(self._fkal)
        self._fkal_did, self._fkal = did, None
        m = re.findall(r"Physical size: (\d+)x(\d+)", shell(f"wm size -d {did}") or "")
        if not m:
            return False
        w, h = (int(v) for v in m[0])
        f = w / BREITE
        arten = {"gedreht": lambda x, y: (y * f, w - x * f), "gerade": lambda x, y: (x * f, y * f), "klein": lambda x, y: (x, y)}
        px, py = 60, 230
        try:
            with self._sperre:
                if not self._verbinden():
                    return False
            for na, kal in arten.items():
                a, b = kal(px, py)
                with self._sperre:
                    self._lib.nemu_input_event_finger_touch_down(self._h, did, 1, int(a), int(b))
                try:
                    time.sleep(0.05)
                    aus = shell("dumpsys input | grep -A1 'Last Cooked Touch: pointerCount=1'") or ""
                finally:
                    with self._sperre:
                        self._lib.nemu_input_event_finger_touch_up(self._h, did, 1)
                orte = [(float(u), float(v)) for u, v in re.findall(r"x=(-?[\d.]+), y=(-?[\d.]+)", aus)]
                if any(abs(u - px * f) < 12 and abs(v - py * f) < 12 for u, v in orte):
                    self._fkal = kal
                    self.log(f"FINGER direkt an: D{did} {w}x{h}, Umrechnung '{na}' bestaetigt")
                    return True
                time.sleep(0.1)
            self.log(f"FINGER direkt aus: D{did} {w}x{h}, keine Umrechnung passt ({orte})")
        except Exception as ex:  # noqa: BLE001
            self.log(f"FINGER direkt aus: {type(ex).__name__}: {ex}")
        return False

    def finger(self, did, punkte) -> bool:
        """Direct touch through the emulator interface: punkte = [(x, y, seconds to stay)], down at the first, up after the last.
        A tap takes ~30 ms instead of a process start per event. Only on a checked portrait display; else False (-> ADB)."""
        if did is None or not self._h or did != self._fkal_did or not self._fkal:
            return False
        punkte = [(*self._fkal(x, y), s) for x, y, s in punkte]
        ok = True
        try:
            for x, y, s in punkte:
                with self._sperre:
                    ok = self._lib.nemu_input_event_finger_touch_down(self._h, did, 1, int(x), int(y)) == 0 and ok
                time.sleep(s)
        except Exception as ex:  # noqa: BLE001
            self.log(f"FINGER fehlgeschlagen ({type(ex).__name__}: {ex})")
            ok = False
        finally:
            try:
                with self._sperre:
                    ok = self._lib.nemu_input_event_finger_touch_up(self._h, did, 1) == 0 and ok
            except Exception:  # noqa: BLE001
                ok = False
        return ok

    def _trennen(self) -> None:
        h, self._h = self._h, 0
        if h and self._lib is not None:
            try:
                self._lib.nemu_disconnect(h)
            except Exception:  # noqa: BLE001
                pass

    def _klein(self, did: int):
        """Display image shrunk + flipped (RGBA; landscape stays landscape) or None. Caller holds self._sperre."""
        w, h = ctypes.c_int(0), ctypes.c_int(0)
        lib = self._lib
        if lib.nemu_capture_display(self._h, did, 0, ctypes.byref(w), ctypes.byref(h), None) != 0 \
                or w.value <= 0 or h.value <= 0:
            return None
        n = w.value * h.value * 4
        if self._puf is None or len(self._puf) != n:
            self._puf = (ctypes.c_ubyte * n)()
        if lib.nemu_capture_display(self._h, did, n, ctypes.byref(w), ctypes.byref(h), self._puf) != 0:
            return None
        px = np.ctypeslib.as_array(self._puf).reshape(h.value, w.value, 4)
        hoch = h.value > w.value
        ziel = (BREITE, HOEHE) if hoch else (HOEHE, BREITE)
        if (w.value, h.value) != (4 * ziel[0], 4 * ziel[1]):
            # unknown factor: box mean (blurrier; the check against the ADB capture decides)
            return cv2.flip(cv2.resize(px, ziel, interpolation=cv2.INTER_AREA), 0)
        # shrink first (33 MB -> 2 MB), then sharpen + flip. Factor 4: INTER_LINEAR averages pixels
        # 4i+1/4i+2 (blur [1/16, 7/8, 1/16]), NEMU_SCHAERFE cancels it
        k = cv2.resize(px, ziel, interpolation=cv2.INTER_LINEAR).astype(np.float32)
        k = cv2.sepFilter2D(k, -1, NEMU_SCHAERFE, NEMU_SCHAERFE, borderType=cv2.BORDER_REPLICATE)
        return cv2.flip(np.clip(k + 0.5, 0, 255).astype(np.uint8), 0)

    @staticmethod
    def _bgr(k, dreh: str):
        if dreh != "so":
            k = cv2.rotate(k, _DREH[dreh])
        return cv2.cvtColor(k, cv2.COLOR_RGBA2BGR)

    @staticmethod
    def _grau(b):
        return cv2.resize(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), (135, 240), interpolation=cv2.INTER_AREA).astype(np.float32)

    def _aus(self, grund: str, lang: bool = True) -> None:
        dauer = NEMU_SPERRE_S if lang else NEMU_SPERRE_KURZ_S
        war = self._dreh is not None and time.time() < self._ok_bis
        self._ok_bis = 0.0
        self._aus_bis = time.time() + dauer
        self._still = None
        if lang or war:
            self.log(f"FOTO-NEMU aus: {grund} - {dauer:.0f} s nur ADB")

    # ------------------------------------------------------------ Schnellfoto
    def bild(self, did):
        """BGR 540x960 from the renderer if display did is checked and the check is still valid; else None (-> ADB)."""
        jetzt = time.time()
        if did is None or self._dreh is None or did != self._did or jetzt > self._ok_bis:
            return None
        t0 = time.perf_counter()
        try:
            with self._sperre:
                if not self._verbinden():
                    raise RuntimeError("keine Verbindung")
                k = self._klein(did)
            if k is None:
                raise RuntimeError("kein Bild")
            if (k.shape[0] > k.shape[1]) != (self._dreh == "so"):
                raise RuntimeError("Ausrichtung des Puffers gewechselt")
            b = self._bgr(k, self._dreh)
        except Exception as ex:  # noqa: BLE001
            self._trennen()
            self._aus(f"D{did} {type(ex).__name__}: {ex}")
            return None
        g = self._grau(b)
        if self._still is None or float(np.abs(g - self._still[0]).mean()) > 0.01:
            self._still = (g, jetzt)
        elif jetzt - self._still[1] > NEMU_STILL_S:
            # no error (an image may stand still) - but use again only once an ADB capture confirms it
            self.log(f"FOTO-NEMU: D{did} seit {jetzt - self._still[1]:.1f} s unveraendert -> neu pruefen (ADB)")
            self._ok_bis = 0.0
            self._still = None
            return None
        self.n_nemu += 1
        self.t_nemu += time.perf_counter() - t0
        if self.n_nemu % NEMU_STAT_ALLE == 0:
            self.log(f"FOTO-NEMU: {self.n_nemu} Schnellfotos (je {self.t_nemu / self.n_nemu * 1000:.0f} ms), "
                     f"Pruefungen {self.n_pruef_ok}/{self.n_pruef} bestanden (seit Start)")
        return b

    # ------------------------------------------------------------ check against ADB
    def pruef_start(self, did) -> bool:
        """Before an ADB capture: start the thread that collects nemu images meanwhile, if needed."""
        jetzt = time.time()
        if did is None or jetzt < self._aus_bis or self._faden is not None:
            return False
        if self._dreh is not None and did == self._did and self._ok_bis - jetzt > NEMU_ERNEUERN_S:
            return False
        try:
            with self._sperre:
                ok = self._verbinden()
        except Exception as ex:  # noqa: BLE001
            self._aus(f"DLL nicht nutzbar ({type(ex).__name__}: {ex})")
            return False
        if not ok:
            self._aus("keine Verbindung zu MuMu")
            return False
        self._proben = []
        self._p_did = did
        self._halt = threading.Event()
        self._faden = threading.Thread(target=self._sammeln, args=(did, self._halt, self._proben), daemon=True)
        self._faden.start()
        return True

    def _sammeln(self, did, halt, proben) -> None:
        while not halt.is_set():
            t = time.time()
            try:
                with self._sperre:
                    k = self._klein(did) if self._h else None
                if k is not None:
                    arten = ("so",) if k.shape[0] > k.shape[1] else ("cw", "ccw")
                    proben.append((t, {d: self._grau(self._bgr(k, d)) for d in arten}))
            except Exception:  # noqa: BLE001
                pass
            halt.wait(NEMU_PRUEF_TAKT)

    def pruef_ende(self, adb_bild) -> None:
        """After the ADB capture: stop the thread, best nemu image vs. ADB capture -> check passed or lock."""
        f, self._faden = self._faden, None
        if f is None:
            return
        self._halt.set()
        f.join(2.0)
        did = self._p_did
        proben = list(self._proben)
        if adb_bild is None:
            return
        self.n_pruef += 1
        if not proben:
            self._trennen()
            self._aus(f"D{did}: kein nemu-Bild waehrend des ADB-Fotos")
            return
        try:
            a = self._grau(adb_bild)
        except Exception as ex:  # noqa: BLE001
            self._aus(f"ADB-Bild unlesbar ({ex})", lang=False)
            return
        best: dict = {}
        for _, vs in proben:
            for d, g in vs.items():
                m = float(np.abs(g - a).mean())
                if m < best.get(d, 1e9):
                    best[d] = m
        d, m = min(best.items(), key=lambda kv: kv[1])
        andere = min((v for k, v in best.items() if k != d), default=1e9)
        if m <= NEMU_MAD_MAX and andere >= m + 3.0:
            neu = self._dreh != d or self._did != did or time.time() > self._ok_bis
            self._dreh, self._did = d, did
            self._ok_bis = time.time() + NEMU_GUELTIG_S
            self.n_pruef_ok += 1
            if neu:
                self.log(f"FOTO-NEMU an: D{did} ({d}) passt zum ADB-Foto (Abweichung {m:.1f}, "
                         f"{len(proben)} Bilder) - Schnellfoto {NEMU_GUELTIG_S:.0f} s")
        elif m <= NEMU_MAD_MAX:
            self._aus(f"D{did}: Ausrichtung nicht eindeutig ({best})", lang=False)
        else:
            self._aus(f"D{did} passt nicht zum ADB-Foto (beste Abweichung {m:.1f} {d}, {len(proben)} Bilder)",
                      lang=m > NEMU_MAD_KLAR)
