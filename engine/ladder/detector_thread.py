"""Troop detection in the background so it does not slow the game loop.

  * One detection takes 1.43 s on the CPU (two YOLO models in a row).
  * On the GPU it would be milliseconds, but only ~121 of 8192 MiB were free while the emulator renders several
    Android profiles.
  * Called directly in the game loop the bot stopped playing: it stood in the match and placed no card.

Without detection the bot plays smoothly but blind: it sees no enemy troops and cannot defend (2 wins vs 9
losses in a test).

The way out is the same as for the tower HP reader: the expensive work runs in its own thread, the loop always
reads the last finished result. That is one or two seconds old, enough for "is something there I have to stop",
because a unit walks at most two tiles in that time.
"""

from __future__ import annotations

import threading
import time

import numpy as np

from . import lastbremse


class HintergrundDetector:
    """Detects troops in parallel and keeps the last result ready."""

    def __init__(self, detector, reserve_fabrik=None) -> None:
        self._detector = detector
        # Provides a second detector on the CPU when needed (see _reserve_schleife). None = no reserve.
        self._reserve_fabrik = reserve_fabrik
        self._laeuft_seit: float | None = None
        self._detections: list = []
        self._stand: float = 0.0
        self._dauer: float = 0.0
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = False
        self._fehler = 0
        self._verworfen = 0
        # Fallback on GPU overload, see _geraet_regeln().
        self._cpu_wegen_last_seit: float | None = None
        self._meldungen: list[str] = []

    def start(self, hole_frame, laeuft_match=None) -> None:
        """`hole_frame` returns the frame last pulled by the loop.

        Deliberately NO own screenshot: ADB handles requests one after another, and a second capturer would take
        the connection away from the bot.
        """
        if self._thread is not None:
            return

        def schleife() -> None:
            while not self._stop:
                # ONLY COMPUTE DURING A MATCH.
                #
                # The detector used to run all the time, also in the lobby, on the result screen and in matchmaking where there
                # are no troops. On the GPU that kept several bots at 100 %. Pausing outside a match costs nothing: there is
                # nothing to see, and at match start the first picture is back after half a cycle.
                if laeuft_match is not None and not laeuft_match():
                    time.sleep(0.5)
                    continue

                frame = hole_frame()
                if frame is None:
                    time.sleep(0.3)
                    continue
                begonnen = time.time()
                self._laeuft_seit = begonnen
                try:
                    ergebnis = self._detector.detect(frame)
                    self._fehler = 0
                    self._laeuft_seit = None
                except Exception as fehler:  # noqa: BLE001 -- never lose the thread
                    self._laeuft_seit = None
                    self._fehler += 1
                    if self._fehler in (1, 5, 20) or self._fehler % 100 == 0:
                        print(f"Erkennung fehlgeschlagen ({self._fehler}. Mal): "
                              f"{str(fehler)[:110]}", flush=True)
                    # After five failures fall back to the CPU. Otherwise the thread runs forever and the bot plays blind
                    # without anyone noticing.
                    if self._fehler == 5:
                        umschalten = getattr(self._detector, "auf_cpu_zurueckfallen", None)
                        if umschalten is not None and umschalten():
                            self._fehler = 0
                    time.sleep(1.0)
                    continue
                with self._lock:
                    self._detections = ergebnis
                    self._stand = time.time()
                    self._dauer = time.time() - begonnen
                self._geraet_regeln(self._dauer)
                # Short pause so the game loop gets CPU, and much longer when the machine is at its limit anyway.
                #
                # On the CPU detection is by far the most expensive part (1.4 s per frame per bot), so it is the right place to
                # brake: a result that is 4 s instead of 1.6 s old still answers "is something walking at my tower".
                #
                # On the GPU detection takes 74 ms. Measured: 0.1 s base pause -> 99 % GPU with three detectors, 0.25 s -> 100 %
                # and only 65 MiB left (model loading took four minutes). 74 ms on a 0.4 s cycle is 16 % per bot, about 47 % for
                # three, with the emulator about 60 %, under the 80 % limit. The price is one picture every 0.47 s instead of
                # 0.32 s; on the CPU it was up to three seconds.
                lastbremse.bremse(0.4, hoechstens=0.8)

        self._thread = threading.Thread(target=schleife, daemon=True)
        self._thread.start()
        if self._reserve_fabrik is not None:
            threading.Thread(target=self._reserve_schleife, args=(hole_frame, laeuft_match),
                             daemon=True).start()

    def _reserve_schleife(self, hole_frame, laeuft_match) -> None:
        """CPU RESERVE: a single GPU call once hung for over three minutes (GPU 99 %, memory full). The switch in
        _geraet_regeln() only acts when the call returns; until then the bot was blind. If the main call hangs longer
        than LANGSAM_S, a separate CPU detector (own model copy, loaded on demand) keeps working on the current frame.
        """
        reserve = None
        while not self._stop:
            time.sleep(0.5)
            seit = self._laeuft_seit
            if seit is None or time.time() - seit < self.LANGSAM_S:
                continue
            if laeuft_match is not None and not laeuft_match():
                continue
            frame = hole_frame()
            if frame is None:
                continue
            try:
                if reserve is None:
                    reserve = self._reserve_fabrik()
                    self._meldungen.append(
                        f"ERKENNUNG-RESERVE: GPU-Aufruf haengt seit {time.time() - seit:.0f}s "
                        f"- CPU-Reserve rechnet weiter")
                begonnen = time.time()
                ergebnis = reserve.detect(frame)
            except Exception as fehler:  # noqa: BLE001 -- Reserve darf nie sterben
                self._meldungen.append(f"ERKENNUNG-RESERVE Fehler: {str(fehler)[:100]}")
                time.sleep(5.0)
                continue
            if self._laeuft_seit is None:
                continue  # main call has finished meanwhile, its result is newer
            with self._lock:
                self._detections = ergebnis
                self._stand = time.time()
                self._dauer = time.time() - begonnen

    # GPU OVERLOAD: GPU 99 %, 7.6 of 8 GB used. One pass took 52.9 s instead of 0.2 s, the bot was blind for whole
    # matches. The CPU reliably needs 1-2 s: slower, but not blind. Back to the GPU only after 3 min and only if the
    # GPU is under 85 % then.
    LANGSAM_S = 2.5
    GPU_WIEDER_NACH_S = 180.0
    GPU_WIEDER_UNTER = 85.0

    def _geraet_regeln(self, dauer: float) -> None:
        det = self._detector
        geraet = getattr(det, "device", "cpu")
        if geraet != "cpu" and dauer > self.LANGSAM_S:
            umschalten = getattr(det, "auf_cpu_zurueckfallen", None)
            if umschalten is not None and umschalten():
                self._cpu_wegen_last_seit = time.time()
                self._meldungen.append(f"ERKENNUNG-CPU: GPU-Durchlauf dauerte {dauer:.1f}s "
                                       f"(GPU {lastbremse.auslastung()[1]:.0f} %) - weiche auf die CPU aus")
            return
        if geraet == "cpu" and self._cpu_wegen_last_seit is not None \
                and time.time() - self._cpu_wegen_last_seit > self.GPU_WIEDER_NACH_S:
            gpu_last = lastbremse.auslastung()[1]
            if gpu_last >= self.GPU_WIEDER_UNTER:
                self._cpu_wegen_last_seit = time.time()  # check again in 3 min
                return
            zurueck = getattr(det, "zurueck_auf_gpu", None)
            if zurueck is not None and zurueck():
                self._cpu_wegen_last_seit = None
                self._meldungen.append(f"ERKENNUNG-GPU: zurueck auf die GPU (Last {gpu_last:.0f} %)")

    def meldungen(self) -> list[str]:
        """Device switches since the last call; learn.py writes them to the log (print() reaches no dashboard)."""
        neu, self._meldungen = self._meldungen, []
        return neu

    def hole(self, hoechstalter: float = 3.5) -> list:
        """Last detection if it is not too old.

        A result that is too old is worse than none: the bot would defend against troops that are long dead.

        A 1.5 s limit (one GPU detection alone takes 74 ms) discarded EVERY result once three bots shared the GPU
        and the cycle grew; all accounts reported zero units and nothing in the log said so. 3.5 s is safely above
        the cycle and still well below the 5 s needed on the CPU.
        """
        # On the CPU one pass takes 1-2 s; with a pause a result would be just over 3.5 s and get discarded.
        if getattr(self._detector, "device", "") == "cpu":
            hoechstalter = max(hoechstalter, 5.5)
        with self._lock:
            if not self._stand:
                return []
            alter = time.time() - self._stand
            if alter > hoechstalter:
                # Make it visible instead of silently returning nothing; that is how the error above went unnoticed.
                self._verworfen += 1
                if self._verworfen in (1, 10, 100) or self._verworfen % 500 == 0:
                    print(f"Erkennung verworfen, {alter:.1f}s alt "
                          f"(Grenze {hoechstalter}s, {self._verworfen}. Mal) - "
                          f"der Bot spielt gerade blind.", flush=True)
                return []
            return list(self._detections)

    @property
    def alter(self) -> float:
        with self._lock:
            return time.time() - self._stand if self._stand else float("inf")

    @property
    def dauer(self) -> float:
        with self._lock:
            return self._dauer

    def stoppen(self) -> None:
        self._stop = True
