"""Live video stream from the emulator instead of single screenshots.

Android's built-in `screenrecord` can stream raw H264 to stdout (undocumented `--output-format=h264 -`), which
is decoded continuously with PyAV in a background thread. Frame access drops from ~0.3 s (ADB screenshot
round trip) to ~0 ms (read the last decoded frame from memory).

`screenrecord` stops after at most 180 s per call, so a loop on the device restarts it every 179 s
(base64-encoded shell script, because `adb shell` mangles multi-line scripts and quotes).

Windows quirk: adb.exe's stdout pipe turns
 into
, which corrupts the binary H264 stream; this is undone
before parsing (see _update_frame).
"""

from __future__ import annotations

import base64
import subprocess
import threading
import time

import av
import cv2
import numpy as np

from . import config


def _find_adb_path() -> str:
    import adbutils

    # adbutils starts an adb server itself if needed; its binary path is also right for our subprocess.
    return adbutils.adb_path()


class LiveCapture:
    """Keeps the newest decoded frame from the emulator ready. get_frame() returns the last known frame at once
    (no waiting for a new ADB round trip).
    """

    # If no new frame was decoded for longer than this, the stream counts as dead and get_frame() raises
    # instead of returning the same frozen frame forever (the background thread can die silently; Python
    # reports errors in daemon threads nowhere). AdbController.screenshot() catches it and falls back to a
    # single screenshot.
    STALE_AFTER_SECONDS = 2.5

    def __init__(self, serial: str = config.ADB_SERIAL, width: int = config.FRAME_WIDTH, height: int = config.FRAME_HEIGHT):
        self.serial = serial
        self.width = width
        self.height = height
        self.adb_path = _find_adb_path()

        self._frame: np.ndarray | None = None
        self._last_update: float = 0.0
        self._frame_lock = threading.Lock()
        self._stop = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._codec = av.codec.CodecContext.create("h264", "r")

        self._start_stream_process()
        self._thread = threading.Thread(target=self._update_loop, daemon=True)
        self._thread.start()

    def _kill_device_side(self) -> None:
        """Ends the endless loop + screenrecord ON THE DEVICE.

        Critical: `self._proc.kill()` only ends the local adb.exe client on Windows; the
        `while true; do screenrecord; done` script started via `adb shell` keeps running, orphaned, forever
        (Android does not kill shell children on disconnect). Every crash/restart piled up competing screenrecord
        processes that broke each other's video encoder and caused frozen/corrupt frames (see also
        STALE_AFTER_SECONDS). So ALWAYS clean up on the device, not only locally.
        """
        try:
            subprocess.run(
                [self.adb_path, "-s", self.serial, "shell", "pkill -9 -f screenrecord"],
                capture_output=True, timeout=5,
            )
        except Exception:  # noqa: BLE001 -- best effort, pkill reports an error when there is nothing to kill
            pass

    def _start_stream_process(self) -> None:
        if self._proc is not None:
            try:
                self._proc.kill()
            except Exception:  # noqa: BLE001 -- old process may already be dead
                pass
        self._kill_device_side()

        # endless loop on the device: restart screenrecord before its internal 180 s limit so the stream never
        # breaks
        script = (
            "while true; do "
            f'screenrecord --output-format=h264 --time-limit 179 --size {self.width}x{self.height} --bit-rate 5M -; '
            "done\n"
        )
        b64 = base64.standard_b64encode(script.encode("utf-8")).decode("utf-8")
        shell_cmd = f"echo {b64} | base64 -d | sh"
        self._codec = av.codec.CodecContext.create("h264", "r")  # fresh decoder for a fresh stream
        self._proc = subprocess.Popen(
            [self.adb_path, "-s", self.serial, "shell", shell_cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            bufsize=0,
        )

    def _update_loop(self) -> None:
        # The whole loop is wrapped in try/except on purpose: a daemon thread dying from an unexpected exception
        # shows up NOWHERE otherwise (no traceback, no log). That caused a hard-to-find bug (frozen frame, the
        # bot kept thinking the same match had just ended).
        while not self._stop.is_set():
            try:
                if self._proc is None or self._proc.stdout is None or self._proc.poll() is not None:
                    time.sleep(0.5)
                    self._start_stream_process()
                    continue

                line = self._proc.stdout.readline()
                if not line:
                    if self._stop.is_set():
                        return
                    time.sleep(0.5)
                    self._start_stream_process()
                    continue

                line = line.replace(b"\r\n", b"\n")  # Windows ADB pipe quirk, see module docstring
                packets = self._codec.parse(line)
                for packet in packets:
                    frames = self._codec.decode(packet)
                    if frames:
                        img = frames[-1].to_ndarray(format="bgr24")
                        with self._frame_lock:
                            self._frame = img
                            self._last_update = time.time()
            except Exception as exc:  # noqa: BLE001 -- the thread must NEVER die silently, see above
                print(f"[live_capture] Fehler im Update-Thread, versuche Neustart: {exc}", flush=True)
                time.sleep(0.5)
                try:
                    self._start_stream_process()
                except Exception as exc2:  # noqa: BLE001
                    print(f"[live_capture] Neustart fehlgeschlagen: {exc2}", flush=True)

    def get_frame(self, timeout: float = 5.0) -> np.ndarray:
        """Return the last known frame. Blocks briefly only on the very first call until the first frame is
        decoded. Raises if the stream is frozen/dead (see STALE_AFTER_SECONDS).
        """
        start = time.time()
        while self._frame is None:
            if time.time() - start > timeout:
                raise RuntimeError("LiveCapture: kein Frame innerhalb des Timeouts erhalten.")
            time.sleep(0.05)

        with self._frame_lock:
            age = time.time() - self._last_update
            if age > self.STALE_AFTER_SECONDS:
                raise RuntimeError(f"LiveCapture: Frame ist {age:.1f}s alt (Stream haengt) -- gilt als tot.")
            return self._frame.copy()

    def stop(self) -> None:
        self._stop.set()
        if self._proc is not None:
            try:
                self._proc.kill()
            except Exception:  # noqa: BLE001
                pass
        self._kill_device_side()


if __name__ == "__main__":
    # Schneller Test: python -m engine.ladder.live_capture
    cap = LiveCapture()
    print("Warte auf ersten Frame...")
    frame = cap.get_frame()
    print("Frame erhalten:", frame.shape)
    cv2.imwrite("data/raw_frames/live_capture_test.png", frame)
    print("Gespeichert: data/raw_frames/live_capture_test.png")
    time.sleep(2)
    frame2 = cap.get_frame()
    cv2.imwrite("data/raw_frames/live_capture_test2.png", frame2)
    print("Zweiter Frame gespeichert (zum manuellen Vergleich, sollte neuer sein).")
    cap.stop()
