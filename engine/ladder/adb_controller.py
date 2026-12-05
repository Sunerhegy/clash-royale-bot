"""Wraps all emulator interaction over ADB: pull screenshots, run taps and swipes (play a card = tap on the
hand card + tap/swipe on the target).
"""

from __future__ import annotations

import time

import adbutils
import cv2
import numpy as np

from . import config
from . import schnellfoto_pruefung


class AdbController:
    # Priority of frame sources (fastest/most reliable first):
    # 1. mumu_ipc_capture.py -- MuMu Player's own IPC interface, reads the emulator framebuffer directly
    #    (~29 ms, native resolution, no window handling, works with a minimised/covered window).
    # 2. desktop_capture.py -- Windows window screenshot via mss (~18 ms, needs a visible, not minimised
    #    MuMu window).
    # 3. live_capture.py -- H264 video stream via ADB screenrecord (see the instability warning there), only
    #    if explicitly requested.
    # 4. Single ADB screenshot (~0.3 s) as last fallback if none of the above is available.
    def __init__(
        self,
        serial: str = config.ADB_SERIAL,
        fast_resolution: bool = True,
        live_capture: bool = False,
        desktop_capture: bool = True,
        mumu_ipc: bool = True,
        display_id: str | None = None,
        android_user_id: str | None = None,
    ):
        # LOCK: only the configured ladder profiles on the bot emulator. Protected accounts must never be driven by this
        # controller, see config.BOT_PROFILE_ERLAUBT.
        if serial not in config.BOT_SERIALS_ERLAUBT:
            raise RuntimeError(f"ADB-Adresse {serial} gehoert nicht zum Bot (erlaubt: "
                               f"{config.BOT_SERIALS_ERLAUBT}). Abbruch ohne einen Befehl.")
        if android_user_id is not None and str(android_user_id) not in config.BOT_PROFILE_ERLAUBT:
            raise RuntimeError(f"Android-Profil {android_user_id} gehoert nicht zum Bot (erlaubt: "
                               f"{config.BOT_PROFILE_ERLAUBT}). Abbruch ohne einen Befehl.")
        self.serial = serial
        self.device = self._connect(serial)
        self._android_user_id = android_user_id  # see relaunch_app(): Android user profile for app-cloner setups

        # If an Android user profile is given, ALWAYS re-discover its display ID live (see _discover_display_id_for_user)
        # instead of trusting the passed `display_id`: display IDs shift on every restart of the profile session, so a static
        # value goes wrong sooner or later and once hit a completely different profile.
        self._input_display_id: str | None = None  # small "HWC display N" number for input/tap/swipe (see below)
        self._nemu = None  # mt_nemu.NemuFoto (set by nemu_an); None -> always ADB
        self._nemu_did: str | None = None  # WM mDisplayId; _input_display_id is the HWC number until the first tap
        self.schnell = False  # True only in a match -> fast capture allowed; menus and lobby stay ADB
        self._kopf_vorbild = None  # enemy head from the last ADB frame in the match (schnellfoto_pruefung)
        self._nemu_log = None
        self._n_verworfen = 0
        self._verworfen_log_t = 0.0
        if android_user_id is not None:
            resolved = self._discover_display_id_for_user(android_user_id)
            if resolved is None:
                raise RuntimeError(
                    f"Konnte kein Spiel-Fenster fuer Android-Nutzerprofil {android_user_id} finden "
                    f"(auch nicht nach 'am start --user {android_user_id}'). Ist das Profil per App-Kloner eingerichtet?"
                )
            display_id, self._input_display_id = resolved
        self._display_id: str | None = display_id  # set explicitly = multi-profile device (see below), else lazily via _discover_display_id

        # `display_id` is meant for ONE physical device rendering several independent user profiles/app clones on their
        # own virtual displays at the same time (MuMu app cloner, see learn.py --display-id): every profile needs its own
        # screenshot/tap commands with `-d <id>`, NEVER the global `wm size` override (it only applies to the default profile)
        # and NONE of the fast capture paths (IPC/window are calibrated per device, not per virtual display).
        if display_id is not None:
            fast_resolution = False
            mumu_ipc = False
            desktop_capture = False
            live_capture = False

        if fast_resolution:
            # A screenshot at native 4x resolution (2160x3840) takes ~2-2.5 s, pure ADB transfer/decode overhead of
            # the big PNG. Shrinking the virtual display to FRAME_WIDTH x FRAME_HEIGHT via "wm size" brings the same
            # screenshot to ~0.3 s (7-8x faster) with an identical UI layout (Android scales the app cleanly). Set at
            # every start in case an emulator restart reset the override. Still matters with desktop capture:
            # taps/swipes keep going through ADB in this coordinate system.
            self.set_display_override(config.FRAME_WIDTH, config.FRAME_HEIGHT)

        if display_id is not None:
            # `wm size` CAN be set per display with `-d <WM display ID>`. Without it every screenshot was a 6-8 MB PNG at
            # 2160x3840 that took eight to sixteen seconds over ADB, and the bots played only four to eleven cards per match.
            #
            # The override must happen HERE: the WM display ID changes on every app restart (seen: 5/6/7 -> 13/15/16) and a
            # manual override gets lost. Afterwards take the probe screenshot so scale_x/scale_y match the NEW resolution,
            # otherwise all taps miss by a factor of 4.
            # `wm size -d` expects, like `input -d`, WindowManager's own mDisplayId, NOT the HWC number from SurfaceFlinger that
            # `_discover_display_id_for_user` returns (with the SurfaceFlinger number the command did nothing).
            if android_user_id is not None:
                wm_id = self._find_hwc_display_for_user(android_user_id)
                if wm_id:
                    try:
                        self.device.shell(
                            f"wm size {config.FRAME_WIDTH}x{config.FRAME_HEIGHT} -d {wm_id}"
                        )
                        time.sleep(1.5)
                    except Exception:  # noqa: BLE001 -- without the override only slower, not wrong
                        pass
            probe = self._raw_screenshot()
            self.native_height, self.native_width = probe.shape[:2]
        else:
            self.native_width, self.native_height = self._get_native_resolution()
        self.scale_x = self.native_width / config.FRAME_WIDTH
        self.scale_y = self.native_height / config.FRAME_HEIGHT

        self._mumu_ipc = None
        if mumu_ipc:
            try:
                from .mumu_ipc_capture import MumuIpcCapture

                ipc = MumuIpcCapture()
                ipc.grab()  # test once before relying on it
                self._mumu_ipc = ipc
            except Exception:  # noqa: BLE001 -- IPC capture is an extra, not required
                self._mumu_ipc = None

        self._desktop_capture = None

        # For an app-cloner profile the cloner's own Windows window would be a faster source than the ADB display search
        # (~500x faster, and the title is unique). It is OFF because the window image FREEZES as soon as the window is not
        # visible: GDI reads the screen content and MuMu stops rendering a covered window. Two captures two seconds apart were
        # bit-identical while the game finished a match; the bots took a still frame for the present.
        #
        # The ADB path is slower but reads the real framebuffer regardless of what is in the foreground. The mapping is unique
        # now, see _profil_displays(). Only set True if all windows stay uncovered permanently.
        FENSTER_CAPTURE_ERLAUBT = False

        fenster_titel = (
            config.WINDOW_TITLE_BY_ANDROID_USER.get(android_user_id)
            if (android_user_id is not None and FENSTER_CAPTURE_ERLAUBT) else None
        )
        if fenster_titel is not None and self._mumu_ipc is None:
            try:
                from .desktop_capture import DesktopCapture

                dc = DesktopCapture(exact_title=fenster_titel)
                if dc.available:
                    dc.grab()  # test once before relying on it
                    self._desktop_capture = dc
            except Exception:  # noqa: BLE001 -- falls back to ADB below
                self._desktop_capture = None

        if desktop_capture and self._mumu_ipc is None and self._desktop_capture is None:
            try:
                from .desktop_capture import DesktopCapture

                dc = DesktopCapture()
                if dc.available:
                    dc.grab()  # test once before relying on it
                    self._desktop_capture = dc
            except Exception:  # noqa: BLE001 -- desktop capture is an extra, not required
                self._desktop_capture = None

        self._live_capture = None
        if live_capture and self._desktop_capture is None:
            try:
                from .live_capture import LiveCapture

                self._live_capture = LiveCapture(serial, config.FRAME_WIDTH, config.FRAME_HEIGHT)
                self._live_capture.get_frame(timeout=8.0)  # wait for the first frame, else fallback
            except Exception:  # noqa: BLE001 -- live stream is an extra, not required
                self._live_capture = None

    @property
    def has_live_capture(self) -> bool:
        return self._mumu_ipc is not None or self._desktop_capture is not None or self._live_capture is not None

    def close(self) -> None:
        if self._mumu_ipc is not None:
            self._mumu_ipc.close()
        if self._desktop_capture is not None:
            self._desktop_capture.close()
        if self._live_capture is not None:
            self._live_capture.stop()

    def _connect(self, serial: str) -> adbutils.AdbDevice:
        adb = adbutils.AdbClient(host="127.0.0.1", port=5037)
        self._adb_client = adb
        devices = adb.device_list()
        matching = [d for d in devices if d.serial == serial]

        if not matching:
            # TCP connections (127.0.0.1:PORT) sometimes drop out of the device list after a while of inactivity
            # although the emulator keeps running; reconnect automatically before giving up.
            try:
                adb.connect(serial)
                time.sleep(0.5)
            except Exception:  # noqa: BLE001 -- reconnect is best effort
                pass
            devices = adb.device_list()
            matching = [d for d in devices if d.serial == serial]

        if not matching and len(devices) == 1:
            # Fallback: MuMu registers the SAME device under two names, "emulator-5554" (local emulator entry) and
            # "127.0.0.1:16384" (TCP). Which one is listed depends on how the ADB server was last started; after a server restart
            # only the TCP entry was left and accounts configured on "emulator-5554" could not start.
            #
            # If exactly ONE device is connected, there is nothing to mix up.
            ersatz = devices[0]
            print(f"ADB: '{serial}' nicht in der Liste, nehme das einzige "
                  f"angeschlossene Geraet '{ersatz.serial}'.", flush=True)
            matching = [ersatz]

        if not matching:
            available = ", ".join(d.serial for d in devices) or "keine"
            raise RuntimeError(
                f"Kein ADB-Geraet mit Serial '{serial}' gefunden (verfuegbar: {available}). "
                f"Ist MuMu Player gestartet? Passe sonst ADB_SERIAL in src/config.py an."
            )
        return matching[0]

    def reconnect(self) -> None:
        """Reconnect if the ADB connection dropped meanwhile (e.g. TCP timeout after long inactivity)."""
        self.device = self._connect(self.serial)

    def _profil_displays(self) -> dict[str, tuple[str, str]] | None:
        """Map EVERY running profile to its display in one go.

        Replaces content-based guessing. Measured:

          WindowManager   SurfaceFlinger    state
          u0  -> 2        HWC 1             alive, 540x960
          u10 -> 3        HWC 2             alive, 540x960
          u11 -> 4        HWC 3             alive, 540x960
                          HWC 0             app-cloner start, landscape
                          HWC 4             black, dead

        The two numberings are shifted by exactly one (the known WM/SF divergence). Proven by tap: a tap via
        `input -d 2` (u0) changed HWC 1 by 95.8, the others by 0.5 and 0.4.

        Instead of hard-coding the offset (it can change on the next start) the ORDER is used: the running profiles
        sorted by WM number match the live portrait displays sorted by HWC number, because both lists come from the
        order in which the profiles were started.

        Returns {android_user_id: (long_sf_id, small_hwc_number)} or None if the lists do not match; then the caller
        should fall back to the slower paths.
        """
        import re as _re

        # 1. which profiles run, and on which WM number?
        zeilen = self.device.shell("dumpsys window windows").splitlines()
        wm: dict[str, int] = {}
        for i, z in enumerate(zeilen):
            m = _re.search(r"u(\d+) " + _re.escape(config.APP_PACKAGE) + "/", z)
            if not m or "Window{" not in z:
                continue
            for f in zeilen[i + 1:i + 6]:
                md = _re.search(r"mDisplayId=(\d+)", f)
                if md:
                    wm[m.group(1)] = int(md.group(1))
                    break
        if not wm:
            return None

        # 2. which displays are alive and portrait?
        out = self.device.shell("dumpsys SurfaceFlinger --display-id")
        lebende: list[tuple[int, str]] = []
        for z in out.splitlines():
            m = _re.match(r"\s*Display (\d+) \(HWC display (\d+)\)", z)
            if not m:
                continue
            token, hwc = m.group(1), int(m.group(2))
            try:
                probe = self._shell_screencap(token)
            except Exception:  # noqa: BLE001 -- dead display, skip
                continue
            h, w = probe.shape[:2]
            if h > w and probe.mean() > 1.0:
                lebende.append((hwc, token))

        if len(lebende) != len(wm):
            return None

        lebende.sort()
        reihenfolge = sorted(wm, key=lambda u: wm[u])
        return {
            user: (token, str(hwc))
            for user, (hwc, token) in zip(reihenfolge, lebende)
        }

    def _display_aus_dumpsys(self, android_user_id: str) -> tuple[str, str] | None:
        """Fastest way: Android tells the mapping itself, without any screenshot.

        `dumpsys window windows` -> WM number of the profile, `dumpsys display` -> which device (local:<long ID>) is
        behind that WM number, `dumpsys SurfaceFlinger --display-id` -> HWC number. _profil_displays() pulled a 4K raw
        frame (33 MB) from EVERY display; with five profiles and three bots that took 7-9 minutes per display change.
        """
        import re as _re

        wm_id = self._find_hwc_display_for_user(android_user_id)
        if not wm_id:
            return None
        token = None
        aktuell = None
        for z in self.device.shell("dumpsys display").splitlines():
            m = _re.match(r"\s+mDisplayId=(\d+)\s*$", z)
            if m:
                aktuell = m.group(1)
                continue
            m = _re.match(r"\s+mPrimaryDisplayDevice=.*\(local:(\d+)\)", z)
            if m and aktuell == wm_id:
                token = m.group(1)
                break
        if not token:
            return None
        for z in self.device.shell("dumpsys SurfaceFlinger --display-id").splitlines():
            m = _re.match(r"\s*Display (\d+) \(HWC display (\d+)\)", z)
            if m and m.group(1) == token:
                return token, m.group(2)
        return None

    def _discover_display_id_for_user(self, android_user_id: str) -> tuple[str, str] | None:
        # Android's own mapping first (_display_aus_dumpsys, no screenshot), then probe images (_profil_displays),
        # last the old content-based way.
        try:
            schnell = self._display_aus_dumpsys(android_user_id)
        except Exception:  # noqa: BLE001
            schnell = None
        if schnell:
            return schnell
        try:
            zuordnung = self._profil_displays()
        except Exception:  # noqa: BLE001
            zuordnung = None
        if zuordnung and android_user_id in zuordnung:
            return zuordnung[android_user_id]
        return self._discover_display_id_for_user_alt(android_user_id)

    def _discover_display_id_for_user_alt(self, android_user_id: str) -> tuple[str, str] | None:
        """For multi-profile devices (app cloner): find the virtual display ID of one Android user profile. Returns
        (long_id, small_hwc_number): the FIRST for screencap, the SECOND for input/tap/swipe/keyevent.

        Display IDs are NOT stable: they are reassigned on every (re)start of the app session. A value fixed in
        config.py goes wrong sooner or later, with the risk of hitting a COMPLETELY DIFFERENT profile. So on every
        start look up live via `dumpsys window windows` on which HWC display number EXACTLY THIS user profile has its
        game window (`u<id> <package>/...:` / `mDisplayId=<hwc_nr>`), then translate that HWC number via
        `dumpsys SurfaceFlinger --display-id` into the long display ID that screencap/input expect. If the app is not
        running for this profile: nudge it once via `am start --user` and retry.
        """
        # With several profiles running at once two independent instabilities were seen live:
        #   1. `dumpsys window windows` (WindowManager) and `dumpsys SurfaceFlinger --display-id` (compositor) drift apart:
        #      WindowManager keeps reporting an HWC number the compositor has long replaced (a "ghost" entry). So HWC number
        #      AND long display ID are always re-discovered TOGETHER in one attempt.
        #   2. A freshly created display slot returns pure black at first (snapshot BEFORE the first real frame). So content
        #      is confirmed by screenshot first (mean brightness > 0), otherwise keep trying.
        # Total budget generous on purpose (~70 s): shorter budgets did not survive loading phases and caused a restart loop.
        # WindowManager can even report the same HWC number for a window PERMANENTLY while SurfaceFlinger keeps assigning new
        # numbers, which no retry budget can catch up with. More robust: ignore WM, screenshot ALL displays registered with
        # SurfaceFlinger and take the one that is a) not black and b) portrait (the shared app-cloner start screen is
        # landscape 960x540, a real game profile is always portrait).
        #
        # SAFETY: this content-based approach CANNOT tell WHOSE profile a portrait display shows. With only ONE game process
        # that is unique; with several active profiles it could hit the WRONG one, including protected accounts. So only use
        # it when `ps` shows exactly ONE game process; otherwise fall back to the stricter WM-based mapping that only searches
        # for THIS user profile.
        ps_out = self.device.shell("ps -A")
        active_profiles = {line.split()[0] for line in ps_out.splitlines() if config.APP_PACKAGE in line}

        # IS THE GAME RUNNING ON THIS PROFILE AT ALL?
        #
        # Incident: the game ran only on one profile, on the others it had crashed or closed. Still ALL bots got a display,
        # the one of the remaining profile: they read the same match and probably all tapped into it.
        #
        # The gap was here: `len(active_profiles) <= 1` counted as "safe, only one can be meant". That answers "WHICH game do
        # I see" but not "is it MINE". If exactly one game runs and it belongs to another profile, the content-based way is
        # maximally unsafe.
        #
        # A bot without its own game must not attach to any display. It exits, and the user opens the profile.
        eigenes_profil = "u%s_" % android_user_id
        laeuft_eigenes = any(p.startswith(eigenes_profil) for p in active_profiles)
        if active_profiles and not laeuft_eigenes:
            raise RuntimeError(
                f"Spiel laeuft auf Android-Profil {android_user_id} nicht "
                f"(gefunden: {sorted(active_profiles) or 'keins'}). Der Bot haengt "
                f"sich NICHT an ein fremdes Profil - bitte das Profil oeffnen."
            )

        content_based_is_safe = len(active_profiles) <= 1 and laeuft_eigenes

        attempted_restart = False
        for attempt in range(20):
            if content_based_is_safe:
                out = self.device.shell("dumpsys SurfaceFlinger --display-id")
                candidate_pairs = [
                    (line.split()[1], self._parse_hwc_number(line))
                    for line in out.splitlines() if line.strip().startswith("Display ")
                ]
            else:
                # With several profiles running the content approach would otherwise fall back COMPLETELY to the (provably
                # unreliable) WM mapping, even if only ONE other profile is active. Better: keep brute-forcing by content, but exclude
                # the CURRENT tokens of all OTHER profiles via WM lookup first. Even if that lookup fails for a profile (known to be
                # unreliable), the result is never worse than the old pure WM path; when it SUCCEEDS the risk is actively reduced.
                excluded_tokens: set[str] = set()
                andere = [uid.split("_")[0].replace("u", "") for uid in active_profiles]
                andere = sorted(u for u in andere if u != android_user_id)
                for other_user in andere:
                    other_hwc = self._find_hwc_display_for_user(other_user)
                    if other_hwc is None:
                        continue
                    sf_out = self.device.shell("dumpsys SurfaceFlinger --display-id")
                    for line in sf_out.splitlines():
                        if f"(HWC display {other_hwc})" in line:
                            excluded_tokens.add(line.split()[1])
                            break

                # WITHOUT A COMPLETE EXCLUSION THERE IS NO GUESSING.
                #
                # Incident: after an "app isn't responding" hang a profile's display was recreated and briefly returned black. The
                # unique mapping (_profil_displays) needs as many live portrait displays as running profiles, found only two of three
                # and returned None. The exclusion lookup below failed too, and the content approach gave ALL bots the same display
                # (their dashboard images differed by 0.03 px): every bot read another account's game and tapped blindly on its own.
                #
                # That is worse than not playing. A bot that cannot identify its own image must not tap; it exits, and the supervisor
                # retries later when the displays have settled.
                if len(excluded_tokens) < len(andere):
                    time.sleep(2.0)
                    continue

                out = self.device.shell("dumpsys SurfaceFlinger --display-id")
                candidate_pairs = [
                    (line.split()[1], self._parse_hwc_number(line))
                    for line in out.splitlines()
                    if line.strip().startswith("Display ") and line.split()[1] not in excluded_tokens
                ]
            for token, hwc_number in candidate_pairs:
                if hwc_number is None:
                    continue
                try:
                    probe = self._shell_screencap(token)
                except Exception:  # noqa: BLE001 -- slot exists briefly, but capture still fails
                    continue
                h, w = probe.shape[:2]
                if h > w and probe.mean() > 1.0:  # portrait + not (almost) pure black
                    # `screencap -d` and `input -d` expect DIFFERENT ID formats: `screencap -d` wants the long SurfaceFlinger display ID
                    # (the 19-digit `token`), `input -d` the small "HWC display N" number. With the long token `input` throws a silent
                    # Java exception ("Invalid arguments for display ID") that adbutils does NOT raise, it only returns it as text from
                    # .shell(). Taps/swipes/back did nothing while screenshots worked ("the bot sees everything but does nothing").
                    # So BOTH IDs are returned and stored separately.
                    return token, hwc_number
            # Fixed rule: the bot never opens the game itself (see config.APP_START_ERLAUBT). Without a window the search ends
            # without a result; the user opens the profile.
            if attempt == 9 and not attempted_restart and getattr(config, "APP_START_ERLAUBT", False):
                # After ~10 failed attempts (~20 s) the app may really not run for this profile, not just a slow compositor: nudge
                # it once.
                # Sometimes not only the APP but the whole Android user profile is stopped (`pm list users` shows it without
                # "running"); `am start --user X` then does nothing WITHOUT an error. So ALWAYS `am start-user` first (starts the
                # profile session), then start the app in it.
                attempted_restart = True
                self.device.shell(f"am start-user {android_user_id}")
                time.sleep(2.0)
                self.device.shell(f"am start --user {android_user_id} -n {config.APP_PACKAGE}/{config.APP_ACTIVITY}")
            time.sleep(2.0)
        return None

    @staticmethod
    def _parse_hwc_number(surfaceflinger_line: str) -> str | None:
        """Extracts the small 'HWC display N' number from a line of `dumpsys SurfaceFlinger --display-id`; this is
        the ID `input -d` expects (see _discover_display_id_for_user), NOT the long display ID `screencap -d`
        expects.
        """
        marker = "(HWC display "
        if marker not in surfaceflinger_line:
            return None
        return surfaceflinger_line.split(marker, 1)[1].split(")", 1)[0].strip()

    def _find_hwc_display_for_user(self, android_user_id: str) -> str | None:
        out = self.device.shell("dumpsys window windows")
        lines = out.splitlines()
        marker = f"u{android_user_id} {config.APP_PACKAGE}/{config.APP_ACTIVITY}}}:"
        for i, line in enumerate(lines):
            if marker in line:
                for follow in lines[i + 1 : i + 4]:
                    if "mDisplayId=" in follow:
                        for token in follow.split():
                            if token.startswith("mDisplayId="):
                                return token.split("=", 1)[1]
        return None

    def _discover_display_id(self) -> str | None:
        """For devices with several registered displays (e.g. a second MuMu account/clone): `screencap -p` without a display
        returns NOT the PNG bytes but a warning line ("[Warning] Multiple displays were found, but no display id was
        specified... using the first, ...") followed by the image. Parsable in theory, but fragile. More robust: find
        the actual display ID once and pass it on every screenshot. `dumpsys SurfaceFlinger --display-id` lists all;
        take the first (usually the main display).
        """
        try:
            out = self.device.shell("dumpsys SurfaceFlinger --display-id")
            for line in out.splitlines():
                line = line.strip()
                if line.startswith("Display "):
                    return line.split()[1]
        except Exception:  # noqa: BLE001 -- best effort, the caller falls back to an error otherwise
            pass
        return None

    def _shell_screencap(self, display_id: str) -> np.ndarray:
        """Screenshot of a profile display.

        RAW FORMAT: `screencap -p` makes the device encode every frame as PNG. Measured on a profile display with three
        bots running: PNG 606 ms, raw 433 ms (median of 8 each). The frame is the biggest cost in the game loop, every
        saved tenth of a second is reaction time. Raw format: 16 byte header (width, height, format, colour space),
        then RGBA. Falls back to PNG if something does not fit.
        """
        import io

        from PIL import Image

        if not getattr(self, "_roh_kaputt", False):
            try:
                raw = self.device.shell(f"screencap -d {display_id}", encoding=None)
                w = int.from_bytes(raw[0:4], "little")
                h = int.from_bytes(raw[4:8], "little")
                fmt = int.from_bytes(raw[8:12], "little")
                kopf = len(raw) - w * h * 4
                if fmt == 1 and 0 < w < 5000 and 0 < h < 5000 and kopf in (12, 16):
                    px = np.frombuffer(raw, np.uint8, count=w * h * 4, offset=kopf).reshape(h, w, 4)
                    return cv2.cvtColor(px, cv2.COLOR_RGBA2BGR)
                self._roh_kaputt = True
            except Exception:  # noqa: BLE001 -- then PNG
                pass
        raw = self.device.shell(f"screencap -d {display_id} -p", encoding=None)
        pil_img = Image.open(io.BytesIO(raw))
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    def _raw_screenshot(self) -> np.ndarray:
        """Pull a PIL image via ADB.

        If `display_id` was set explicitly in the constructor (multi-profile device, see __init__), ALWAYS capture
        with it; the simple way (`self.device.screenshot()`) would hit another display (e.g. the shared app cloner
        home screen instead of the game profile). Otherwise: simple way first, with fallback to an automatically
        found display ID (see _discover_display_id) if that fails on a multi-display device that was NOT
        configured as such.
        """
        if self._display_id:
            try:
                frame = self._shell_screencap(self._display_id)
                # A freshly created display slot returns pure black before the first real frame; without this check the bot would
                # run against a dead image for minutes (screen_state reports UNKNOWN, but the real cause, a stale display ID, stays
                # hidden).
                if self._android_user_id and frame.mean() < 1.0:
                    raise RuntimeError("Display liefert (fast) reines Schwarz -- vermutlich veraltete Display-ID")
                return frame
            except Exception:
                # The long display ID can change even WITHIN a running session (without app restart); a value resolved once in
                # __init__ becomes invalid after a few minutes ("Failed to take screenshot. Status: -2"). For app-cloner devices
                # re-resolve live on every failure instead of hanging.
                if self._android_user_id:
                    refreshed = self._discover_display_id_for_user(self._android_user_id)
                    if refreshed:
                        self._display_id, self._input_display_id = refreshed
                        return self._shell_screencap(self._display_id)
                raise
        try:
            pil_img = self.device.screenshot()
            return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception:
            discovered = self._discover_display_id()
            if not discovered:
                raise
            self._display_id = discovered
            return self._shell_screencap(discovered)

    def set_display_override(self, width: int, height: int) -> None:
        self.device.shell(f"wm size {width}x{height}")

    def reset_display_override(self) -> None:
        self.device.shell("wm size reset")

    def _get_native_resolution(self) -> tuple[int, int]:
        """Reads the real device resolution (e.g. 2160x3840 at 4x scaling). All coordinates in this project (ROIs,
        grid, taps) use FRAME_WIDTH x FRAME_HEIGHT; tap()/swipe() convert to native resolution only when sending
        to ADB.
        """
        output = self.device.shell("wm size")
        # Erwartetes Format: "Physical size: 2160x3840"
        size_part = output.strip().split(":")[-1].strip()
        width_str, height_str = size_part.split("x")
        return int(width_str), int(height_str)

    def screenshot(self, retries: int = 3) -> np.ndarray:
        """Returns a BGR frame (OpenCV format) of FRAME_WIDTH x FRAME_HEIGHT.

        Prefers MuMu's own IPC interface (mumu_ipc_capture.py, ~29 ms, reads the framebuffer directly, independent
        of window visibility), else desktop capture (desktop_capture.py, ~8 ms, needs a visible window), else the
        H264 live stream (if explicitly enabled), last single ADB screenshots.

        ADB screenshots sometimes fail with a corrupt data stream (timing race during screen transitions),
        hence retry instead of crash.
        """
        if self._mumu_ipc is not None:
            try:
                frame = self._mumu_ipc.grab()
                return cv2.resize(frame, (config.FRAME_WIDTH, config.FRAME_HEIGHT))
            except Exception:  # noqa: BLE001 -- on problems fall back to the next frame source
                pass

        if self._desktop_capture is not None:
            try:
                return self._desktop_capture.grab()
            except Exception:  # noqa: BLE001 -- on problems fall back to an ADB screenshot
                pass

        if self._live_capture is not None:
            try:
                return self._live_capture.get_frame(timeout=2.0)
            except Exception:  # noqa: BLE001 -- on problems fall back to a single screenshot
                pass

        nemu = self._nemu
        if nemu is None:
            return self._screenshot_adb(retries)
        try:
            did = int(self._nemu_did) if self._nemu_did else None
        except ValueError:
            did = None
        # FAST FRAME CHECK (see schnellfoto_pruefung.py): every fast frame in the match must show the same enemy head top
        # left as the last ADB frame (surely the own display) and must be neither smeared nor mixed from two displays. Without
        # a reference (match start) take an ADB frame first.
        if self.schnell:
            vorbild = self._kopf_vorbild if config.SCHNELLFOTO_PRUEFUNG else False
            frame = nemu.bild(did) if vorbild is not None else None
            if frame is not None:
                if vorbild is False:
                    return frame
                grund, _ = schnellfoto_pruefung.pruefe(frame, vorbild)
                if grund is None:
                    return frame
                self._schnellfoto_verworfen(nemu, did, grund)
        else:
            self._kopf_vorbild = None
        pruef = nemu.pruef_start(did)
        frame = None
        try:
            frame = self._screenshot_adb(retries)
            return frame
        finally:
            if pruef:
                nemu.pruef_ende(frame)
            if frame is not None and self.schnell:
                try:
                    self._kopf_vorbild = schnellfoto_pruefung.kopf(schnellfoto_pruefung.grau_klein(frame))
                except Exception:  # noqa: BLE001 -- without a reference only ADB, never an error in the game loop
                    self._kopf_vorbild = None

    def _schnellfoto_verworfen(self, nemu, did, grund: str) -> None:
        """Fast capture discarded: invalidate the mt_nemu check -> next capture via ADB, with a new check."""
        nemu._ok_bis = 0.0
        nemu._still = None
        self._n_verworfen += 1
        jetzt = time.time()
        if jetzt - self._verworfen_log_t >= 10.0:
            self._verworfen_log_t = jetzt
            text = (f"SCHNELLFOTO VERWORFEN D{did}: {grund} - ADB-Foto + neue Pruefung "
                    f"({self._n_verworfen} seit Start)")
            log = self._nemu_log or (lambda t: print(t, flush=True))
            try:
                log(text)
            except Exception:  # noqa: BLE001
                print(text, flush=True)

    def nemu_an(self, log) -> None:
        """Fast frame for ladder accounts: ADB screencap costs 1.4-3.4 s under load and shows a state 0.7-1.5 s old, so the
        bot decided only every 1-4 s. MuMu displays match the ADB frame (deviation 0.0-0.3), fast frame 75-91 ms.
        Read-only, only the configured instance and ladder profiles; mt_nemu does the check and the ADB fallback.
        """
        if str(self._android_user_id) not in config.BOT_PROFILE_ERLAUBT:
            return
        from engine.merge.mt_nemu import NemuFoto
        self._nemu_did = self._find_hwc_display_for_user(self._android_user_id)
        self._nemu = NemuFoto(log)
        self._nemu_log = log

    def _screenshot_adb(self, retries: int = 3) -> np.ndarray:
        last_error: Exception | None = None
        for attempt in range(retries):
            try:
                frame = self._raw_screenshot()
                return cv2.resize(frame, (config.FRAME_WIDTH, config.FRAME_HEIGHT))
            except Exception as exc:  # noqa: BLE001 -- deliberately broad, ADB errors are varied
                last_error = exc
                if attempt == retries - 2:
                    # second to last attempt: may be a broken TCP connection (see _connect), reconnect once
                    try:
                        self.reconnect()
                    except Exception:  # noqa: BLE001 -- reconnect is best effort
                        pass
                time.sleep(0.3)
        raise RuntimeError(f"Screenshot nach {retries} Versuchen fehlgeschlagen: {last_error}")

    def _refresh_input_display_id(self) -> bool:
        """`input -d` expects NEITHER the long SurfaceFlinger ID NOR its "HWC display N" short form, but WindowManager's own
        `mDisplayId` (from `dumpsys window windows`, the number _find_hwc_display_for_user() returns). A/B test on the
        same screen: `input -d <HWC number>` -> no effect; `input -d <WM mDisplayId>` (queried fresh the same second)
        -> the screen changes at once. WM's mDisplayId drifts away from SurfaceFlinger's bookkeeping over time, but as
        the current value FOR INPUT it is exactly what Android expects. So query it fresh before EVERY input command
        instead of reusing a cached value.
        """
        if not self._android_user_id:
            return True
        fresh = self._find_hwc_display_for_user(self._android_user_id)
        # DOUBLE IMAGE PROTECTION: when the game vanished on one profile, the OLD display number stayed here, and after the
        # game restart it belonged to another account's window: the bot tapped into that account for an hour. If the own window
        # is missing longer than FENSTER_WEG_MAX_S, no more input is sent (WM numbers flicker briefly, hence the tolerance).
        #
        # Also WITHIN the tolerance no input goes to the old number: input in the gap is dropped (returns False). Short flicker
        # costs one tap, which the move check retries anyway.
        if fresh is None:
            weg_seit = getattr(self, "_fenster_weg_seit", 0.0)
            if not weg_seit:
                self._fenster_weg_seit = time.time()
            elif time.time() - weg_seit > self.FENSTER_WEG_MAX_S:
                raise RuntimeError(
                    f"Kein Spiel-Fenster mehr fuer Profil {self._android_user_id} seit "
                    f"{time.time() - weg_seit:.0f} s - keine Eingabe (Doppelbild-Schutz)")
            print(f"EINGABE VERWORFEN: kein Spiel-Fenster fuer Profil {self._android_user_id} "
                  f"(Luecke seit {time.time() - self._fenster_weg_seit:.1f} s)", flush=True)
            return False
        weg_seit = getattr(self, "_fenster_weg_seit", 0.0)
        if weg_seit:
            # measurement: how long are the gaps in normal operation really?
            print(f"FENSTER-LUECKE Profil {self._android_user_id}: {time.time() - weg_seit:.1f} s, "
                  f"Display jetzt {fresh}", flush=True)
        self._fenster_weg_seit = 0.0
        if fresh is not None:
            gewechselt = fresh != self._input_display_id
            self._input_display_id = fresh
            self._nemu_did = fresh
            try:
                self._aufloesung_sichern(fresh, erzwingen=gewechselt)
            except Exception:  # noqa: BLE001 -- the check must never prevent a tap
                pass
        return True

    # AFTER A GAME RESTART ALL BOTS TAPPED OFF TARGET.
    #
    # The game came back on NEW virtual displays (WM ID 6/7) at 2160x3840 without the `wm size` override from __init__.
    # The input ID followed silently, but scale_x/scale_y stayed at 1.0: screenshots were still scaled to 540x960 (the bot
    # SAW correctly), taps landed at a quarter of the coordinate ("battle" hit the player name and opened the profile).
    #
    # So: on every display change and otherwise once per minute check whether the override still applies; if not, set it
    # as at start and recompute the scaling from a probe frame.
    FENSTER_WEG_MAX_S = 10.0
    AUFLOESUNG_PRUEFEN_S = 60.0
    AUFLOESUNG_WECHSEL_MIN_S = 10.0  # WM IDs flicker occasionally

    def _aufloesung_sichern(self, wm_id: str, erzwingen: bool = False) -> None:
        jetzt = time.time()
        zuletzt = getattr(self, "_aufloesung_geprueft", 0.0)
        warten = self.AUFLOESUNG_WECHSEL_MIN_S if erzwingen else self.AUFLOESUNG_PRUEFEN_S
        if jetzt - zuletzt < warten:
            return
        self._aufloesung_geprueft = jetzt
        soll = f"{config.FRAME_WIDTH}x{config.FRAME_HEIGHT}"
        ist = self.device.shell(f"wm size -d {wm_id}") or ""
        override_da = f"Override size: {soll}" in ist
        if override_da and not erzwingen:
            return
        if not override_da:
            self.device.shell(f"wm size {soll} -d {wm_id}")
            time.sleep(1.5)
        probe = self._raw_screenshot()
        vorher = (round(self.scale_x, 2), round(self.scale_y, 2))
        self.native_height, self.native_width = probe.shape[:2]
        self.scale_x = self.native_width / config.FRAME_WIDTH
        self.scale_y = self.native_height / config.FRAME_HEIGHT
        if not override_da or vorher != (round(self.scale_x, 2), round(self.scale_y, 2)):
            print(time.strftime("%Y-%m-%d %H:%M:%S")
                  + f" AUFLOESUNG Display {wm_id}: '{' | '.join(ist.split(chr(10))).strip()}'"
                  + ("" if override_da else f" -> Override {soll} gesetzt")
                  + f", Tipp-Faktor {vorher} -> ({self.scale_x:.2f}, {self.scale_y:.2f})", flush=True)

    def tap(self, x: int, y: int) -> None:
        """x, y in FRAME_WIDTH/FRAME_HEIGHT coordinates (like screenshots/ROIs).

        With an explicit `display_id` (multi-profile device, see __init__) `input -d <id> tap` MUST be used; a
        normal tap without a display lands on the wrong display (e.g. the shared app cloner home screen), not in
        the profile. See _refresh_input_display_id() for the right ID source.
        """
        if not self._refresh_input_display_id():
            return
        tx, ty = int(x * self.scale_x), int(y * self.scale_y)
        if self._input_display_id:
            self.device.shell(f"input -d {self._input_display_id} tap {tx} {ty}")
        else:
            self.device.click(tx, ty)

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 150) -> None:
        if not self._refresh_input_display_id():
            return
        sx1, sy1 = int(x1 * self.scale_x), int(y1 * self.scale_y)
        sx2, sy2 = int(x2 * self.scale_x), int(y2 * self.scale_y)
        if self._input_display_id:
            self.device.shell(f"input -d {self._input_display_id} swipe {sx1} {sy1} {sx2} {sy2} {duration_ms}")
        else:
            self.device.swipe(sx1, sy1, sx2, sy2, duration_ms / 1000)

    def press_back(self) -> None:
        if not self._refresh_input_display_id():
            return
        if self._input_display_id:
            self.device.shell(f"input -d {self._input_display_id} keyevent 4")
        else:
            self.device.keyevent(4)  # Android KEYCODE_BACK

    def relaunch_app(self) -> None:
        """Force a restart of the game itself (force-stop + start).

        Escalation step after tap/back did nothing for long enough: an unhandled quit dialog once closed the game and
        the bot circled through the UNKNOWN branch for hours with no way back. Restarting the app package via ADB always
        ends on the app start screen, whether it was still running or not.

        On a multi-profile device (app cloner, see __init__ `display_id`) `--user <profil_id>` MUST be passed, otherwise
        force-stop could hit ALL profiles on the device, protected accounts included.

        Under heavy load not only the app but the whole Android user profile can be stopped (`pm list users` shows it
        without "running"); `am start --user X` then does nothing without an error. So on a user-profile device ALWAYS
        `am start-user` first (starts the profile session), then restart the app.
        """
        user_flag = f"--user {self._android_user_id} " if self._android_user_id else ""
        if self._android_user_id:
            self.device.shell(f"am start-user {self._android_user_id}")
            time.sleep(2.0)
        self.device.shell(f"am force-stop {user_flag}{config.APP_PACKAGE}")
        time.sleep(1.0)
        self.device.shell(f"am start {user_flag}-n {config.APP_PACKAGE}/{config.APP_ACTIVITY}")

    def play_card(self, slot_index: int, target_x: int, target_y: int, methode: str = "tippen") -> None:
        """Tap the hand card first (select), then the target position on the board.

        A 0.1 s pause was not enough over ADB on a multi-profile device with three bots: the second tap arrived before
        the game had processed the card selection ("no card selected!", move lost although both taps were right).
        0.35 s is still fast enough for fluid play and survives the latency.
        """
        roi = config.HAND_CARD_ROIS[slot_index]
        card_x = (roi[0] + roi[2]) // 2
        card_y = (roi[1] + roi[3]) // 2
        if methode == "ziehen":
            # DRAG INSTEAD OF TWO TAPS (experiment): one gesture from the card onto the board. No second command that can arrive
            # before the selection, and no toggling of the selection if a card from a fizzled move is still selected.
            # See zugpruefung.py.
            self.swipe(card_x, card_y, target_x, target_y, duration_ms=260)
            return
        if methode == "halten":
            # HOLD INSTEAD OF TAP (experiment): `input tap` presses and releases at the same instant. If the game renders slower
            # under load, such a tap falls between two frames and is lost ("no card selected"). Here card and board are pressed
            # ~0.1 s each (swipe in place), both in ONE shell call: one display query and one ADB round trip fewer than tapping.
            if not self._refresh_input_display_id():
                return
            cx, cy = int(card_x * self.scale_x), int(card_y * self.scale_y)
            zx, zy = int(target_x * self.scale_x), int(target_y * self.scale_y)
            d = f"-d {self._input_display_id} " if self._input_display_id else ""
            self.device.shell(f"input {d}swipe {cx} {cy} {cx} {cy} 90; sleep 0.12; "
                              f"input {d}swipe {zx} {zy} {zx} {zy} 60")
            return
        self.tap(card_x, card_y)
        time.sleep(0.35)
        self.tap(target_x, target_y)


if __name__ == "__main__":
    # Schneller Verbindungstest: python -m engine.ladder.adb_controller
    ctrl = AdbController()
    frame = ctrl.screenshot()
    cv2.imwrite("data/raw_frames/test_screenshot.png", frame)
    print(f"Verbunden mit {ctrl.serial}. Screenshot gespeichert: data/raw_frames/test_screenshot.png")
