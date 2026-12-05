"""Self-contained learning loop: plays matches, recognises win/loss and then updates the policy by REINFORCE
automatically, without manual work.

Start:
    python -m engine.ladder.learn --hours 8

Ctrl+C to stop; the training state is saved to models/checkpoints/policy_net.pt continuously, so you can
stop any time and continue later (the loop loads the last checkpoint automatically).
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import os
import random
import re
import time
from datetime import datetime
from functools import partial

import cv2

from . import config, dashboard
from .adb_controller import AdbController
from .card_recognition import CardRecognizer
from .elixir_reader import read_elixir
from .enemy_tracker import EnemyTracker
from .placement import (
    BUILDING_CARDS,
    setze_bewegung as placement_setze_bewegung,
    SPELL_CARDS,
    PushMemory,
    choose_placement,
    gegnerische_gebaeude,
    is_building_worth_playing,
    is_spell_worth_playing,
    merke_gebaeude,
    zauber_ueberschuss,
)
from .policy_net import action_probabilities, board_features_from_state, load_or_create, reinforce_update, save, select_action
from .screen_state import (EXIT_DIALOG_CANCEL_POINT, INFO_DIALOG_CLOSE_POS, Screen, info_dialog_x,
                           VERBINDUNG_ERNEUT_POS, app_haengt_wegklicken,
                           detect_match_outcome, detect_screen, doppeltes_elixir,
                           ergebnis_aus_kronen, kronen_zaehlen, match_outcome_debug)
from . import taktik
from .. import truhe, viel_glueck
from . import placement
from . import lastbremse
from . import clan
from . import clan_ablauf
from . import spielrecht
from . import zyklus
from . import zugpruefung
from . import bewegung as bewegungsmodul
from . import pokale as pokal_leser
from .detector_thread import HintergrundDetector
from .state import build_state, grid_to_pixel
from .tower_hp_reader import TowerHPReader
from .troop_detector import TowerTracker, TroopDetector


# On a hard crash (segfault in torch/easyocr/OpenCV) Python normally prints NOTHING; the log stops mid-sentence and
# you guess. Two accounts once vanished after about a minute without a single error line. faulthandler at least writes
# the Python call stack in that case.
faulthandler.enable()


def log(msg: str) -> None:
    print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)


def _eb_reserve_fuer(episode: int) -> str:
    """Arm of the reserve experiment (config.EB_RESERVE_VERSUCH). Switches every FOUR matches, crossing with
    fireball (every match) and expert tile (every two).
    """
    arme = getattr(config, "EB_RESERVE_VERSUCH", None) or ("alt",)
    return arme[(episode // 4) % len(arme)]


def _profi_kachel_ab_fuer(episode: int) -> float:
    """Threshold for the expert tile of cheap troops in this match (see config.PROFI_KACHEL_VERSUCH). Switches
    every TWO matches so it crosses cleanly with the fireball experiment (every match).
    """
    arme = getattr(config, "PROFI_KACHEL_VERSUCH", None)
    if not arme:
        return config.PROFI_KACHEL_AB
    return float(arme[(episode // 2) % len(arme)])


def _gedaechtnis_fuer(episode: int) -> float:
    """Own memory for this match (see config.EIGENE_GEDAECHTNIS_VERSUCH). Switches every TWO matches so it
    crosses cleanly with the elixir threshold experiment (every match).
    """
    arme = getattr(config, "EIGENE_GEDAECHTNIS_VERSUCH", None)
    if not arme:
        return taktik.EIGENE_GEDAECHTNIS_SEKUNDEN
    return float(arme[(episode // 2) % len(arme)])


def _schwelle_fuer(episode: int) -> float:
    """Which elixir threshold applies in this match?

    The switch goes by match number instead of chance. Two reasons: the split is exactly half instead of only
    in expectation, and the same match number gives the same variant on every account; both make the
    comparison cleaner without storing any state.

    See config.ELIXIR_SCHWELLE_VERSUCH for the why.
    """
    arme = getattr(config, "ELIXIR_SCHWELLE_VERSUCH", None)
    if not arme:
        return config.ELIXIR_FORCE_PLAY_THRESHOLD
    return float(arme[episode % len(arme)])


# Result of a war game: a single centred OK button.
KRIEG_ERGEBNIS_OK = (270, 870)


def clear_post_match_rewards(
    controller: AdbController, deadline_seconds: float = 6.0, tap_gap: float = 0.1, instance: str = "",
    zur_lobby: bool = False, krieg: bool = False,
) -> bool:
    """Taps "Play again" at once and then, if reward screens follow (chest, gold, cards), keeps going quickly until the lobby
    or a new match is detected. Stops as soon as that happens; with nothing to collect this takes <1 s.

    Since the screenshot resolution was reduced to FRAME_WIDTH x FRAME_HEIGHT (see AdbController.set_display_override) a
    screenshot costs only ~0.3 s instead of ~2.3 s, so the screen can be rechecked after EVERY tap instead of tapping in
    blind rounds. Hard time limit `deadline_seconds` so a single stuck screen does not delay the next matches.

    There are SEVERAL result screen variants: some show "Play again" + "O.K." side by side, others ONLY a centred "O.K."
    without "Play again". The earlier phase strategy (first several seconds of only "Play again", THEN O.K.) tapped into
    nothing for several seconds on the O.K.-only variant before even trying the right button; noticeably slower than
    needed, and a new game should start as fast as possible.

    "Play again" has clear priority. It leads straight into the next match without the detour via the lobby, and that
    detour is exactly where accounts drift off.

    Two concrete points:

    1. The screen centre (270, 480) is OUT. It was meant to dismiss button-less chest pop-ups, but in the lobby it lies
       in the middle of the arena image; a tap there opens the arena overview. A blind tap in the screen centre can only
       ever open something in this game, never close it.
    2. Instead of blunt rotation, levels: first several "Play again", then also "O.K.", last "battle". Within a level the
       screen is still checked after every tap, so it costs no time when the other variant is showing.
    """
    start = time.time()

    def stufe(verstrichen: float) -> tuple[tuple[int, int], ...]:
        """Which buttons may be tried at this point?"""
        # The variant with ONLY a centred "O.K." (after some losses) was hit by neither button: (185,870) and (352,870) lie left
        # and right of it, and the bot hung for ~25 s five times. GENERIC_BOTTOM_OK_POS (270,880) hits it; in the "Play again" +
        # "O.K." variant only the gap lies there.
        # CLAN TASK DUE: then O.K. instead of "Play again". Clan tasks run in the lobby, which the bot otherwise hardly sees
        # because it requeues right after every match.
        if zur_lobby:
            return (config.RESULT_OK_BUTTON_POS, config.GENERIC_BOTTOM_OK_POS)
        if verstrichen < 1.5:
            return (config.REPLAY_BUTTON_POS,)
        if verstrichen < 3.5:
            return (config.REPLAY_BUTTON_POS, config.RESULT_OK_BUTTON_POS, config.GENERIC_BOTTOM_OK_POS)
        return (config.REPLAY_BUTTON_POS, config.RESULT_OK_BUTTON_POS,
                config.GENERIC_BOTTOM_OK_POS, config.BATTLE_BUTTON_POS)

    if krieg:
        # result of a war game: only a centred OK (see below)
        controller.tap(*KRIEG_ERGEBNIS_OK)
    else:
        controller.tap(*(config.RESULT_OK_BUTTON_POS if zur_lobby else config.REPLAY_BUTTON_POS))

    taps = 1
    vs_hier_gelesen = False
    while time.time() - start < deadline_seconds:
        time.sleep(tap_gap)
        try:
            frame = controller.screenshot()
        except RuntimeError:
            continue

        screen = detect_screen(frame)
        # LUCKY CHEST: do not tap buttons until the time limit and then press Back; the main loop taps it open at a 0.25 s
        # pace (unknown branch).
        if screen is not Screen.IN_GAME and truhe.ist_glueckstruhe(frame):
            log(f"GLUECKSTRUHE nach {time.time() - start:.1f}s ({taps} Taps) -> schnell auftippen")
            return True
        # War deck editor: looks like a match to detect_screen. Close it; the war map is behind it.
        if clan_ablauf.ist_kriegsdeck_editor(frame):
            log("KRIEGSDECK-EDITOR in der Belohnungsphase -> schliesse ueber den Pfeil oben")
            controller.tap(*clan_ablauf.KRIEG_EDITOR_ZU)
            time.sleep(1.0)
            continue
        if screen in (Screen.LOBBY, Screen.IN_GAME):
            log(f"Belohnungen erledigt nach {time.time() - start:.2f}s ({taps} Taps) -> {screen.value}")
            return True
        # After a war game the O.K. leads back to the war map; done, the main loop starts the next deck there.
        if clan_ablauf.ist_kriegsbildschirm(frame):
            log(f"Belohnungen erledigt nach {time.time() - start:.2f}s ({taps} Taps) -> Kriegsbildschirm")
            return True

        # Read the VS SCREEN here too: after "Play again" it passes in THIS loop, not in the main loop. While it shows, do not
        # keep tapping, or a tap already hits the board.
        if pokal_leser.ist_vs_bildschirm(frame):
            if not vs_hier_gelesen:
                vs_hier_gelesen = True
                try:
                    _eigen, _gegner = pokal_leser.lies_vs(frame)
                    if _eigen is not None:
                        pokal_leser.speichern(instance.lstrip("_") or "1", _eigen)
                        log(f"POKALE {_eigen} (VS-Bildschirm, Gegner {_gegner})")
                except Exception as exc:  # noqa: BLE001 -- reine Anzeige
                    log(f"VS-Bildschirm nicht lesbar: {exc}")
            continue

        # If an info overlay got in between: close it on purpose instead of tapping buttons below it.
        if screen is Screen.INFO_DIALOG:
            log("Info-Overlay waehrend der Belohnungsphase -> schliessen")
            controller.tap(*(info_dialog_x(frame) or INFO_DIALOG_CLOSE_POS))
            time.sleep(0.4)
            continue

        empty_hand = [("-", 0.0)] * len(config.HAND_CARD_ROIS)
        dashboard.write_status(
            frame, screen.value, 0.0, empty_hand, None, None, {}, "Sammle Match-Belohnungen ein...", 0, instance=instance
        )

        # AFTER A WAR GAME: only tap while the result screen really shows, and only its centred O.K. Afterwards the war map
        # fades in; tapping on there hits the third deck card at (352,870) and opens the editor.
        if krieg:
            if screen is Screen.POST_MATCH:
                controller.tap(*KRIEG_ERGEBNIS_OK)
                taps += 1
            continue

        moeglich = stufe(time.time() - start)
        controller.tap(*moeglich[taps % len(moeglich)])
        taps += 1

    log(f"Belohnungs-Screens nach {deadline_seconds}s Zeitlimit nicht geklaert -> Zurueck-Taste, mache trotzdem weiter")
    controller.press_back()
    return False


def run(
    hours: float,
    serial: str = config.ADB_SERIAL,
    instance: str = "",
    use_fast_capture: bool = True,
    display_id: str | None = None,
    android_user_id: str | None = None,
) -> None:
    """Pure training/game loop, no own HTTP server (see control_server.py). The dashboard server runs separately so the
    dashboard is visible even when the AI is not (yet) running.

    Multi-account: `serial` selects the ADB device (one account/emulator per running process), `instance` is the
    dashboard file suffix (see dashboard.py, e.g. "" for the first account, "_2" for the second); the policy checkpoint
    stays the same shared path regardless, that is the point. For a second/third device use `use_fast_capture=False`:
    the fast paths (native MuMu IPC, window screenshot by window title search) are calibrated to EXACTLY ONE device/window
    (IPC always vm_index=0, the window search takes the first window with a matching title); with two emulators open at
    once both would read the same (wrong) frame. Plain ADB screenshots are unambiguous (always exactly the requested
    device), just slower.
    """
    # Limit load first, THEN load everything heavy. Core binding and the PyTorch thread limit must be in place
    # before the YOLO models create their threads; afterwards it no longer applies.
    log(lastbremse.starten(f"Bot{instance or '_1'}"))

    # DECK OF THIS ACCOUNT (from the account list). Must come BEFORE recognition, cycle and side assignment; they read
    # config.DECK_KARTEN.
    _konto = instance.lstrip("_") or "1"
    config.aktiviere_account(_konto)
    log(f"DECK Account {_konto}: {', '.join(config.DECK_KARTEN)}")
    # A deck card without a hand template is never recognised; say so instead of playing half blind.
    _ohne_bild = [k for k in config.DECK_KARTEN
                  if not os.path.exists(os.path.join("data", "card_templates", f"{k}.png"))
                  and not any(f.startswith(f"{k}_variant") for f in os.listdir(os.path.join("data", "card_templates")))]
    if _ohne_bild:
        log(f"DECK WARNUNG: keine Kartenvorlage fuer {', '.join(_ohne_bild)} - erst "
            f"installer/capture_cards.py --account <id> ausfuehren (Trainingsspiel offen)")
    _ohne_kosten = [k for k in config.DECK_KARTEN if k not in config.CARD_COSTS]
    if _ohne_kosten:
        log(f"DECK WARNUNG: Elixierkosten unbekannt fuer {', '.join(_ohne_kosten)} - wird nie gespielt, "
            f"ladder.card_costs in config.local.json ergaenzen")

    controller = AdbController(
        serial=serial, mumu_ipc=use_fast_capture, desktop_capture=use_fast_capture,
        display_id=display_id, android_user_id=android_user_id,
    )
    if getattr(config, "NEMU_POKAL", False):
        controller.nemu_an(log)
    recognizer = CardRecognizer()
    model, optimizer, episode = load_or_create()
    log(f"Policy geladen, bisherige Episoden (Matches): {episode}")

    # Instance-bound dashboard helpers: write/read under the right file suffix automatically (see
    # dashboard.py), so no call in the loop below has to carry `instance=instance`.
    write_status = partial(dashboard.write_status, instance=instance)
    record_card_play = partial(dashboard.record_card_play, instance=instance)
    record_match_result = partial(dashboard.record_match_result, instance=instance)
    record_abandoned_match = partial(dashboard.record_abandoned_match, instance=instance)

    # Frame store for background threads (OCR, dashboard streamer): they must NOT call controller.screenshot() themselves;
    # the native MuMu IPC capture is not built for parallel calls from several threads (each call is a real ~30 ms DLL call,
    # concurrent calls block each other). Instead they read the frame last pulled by the main loop here.
    _latest_frame_holder: dict = {"frame": None}
    # the detector reads here whether a match is running; it should only compute then (see detector_thread.py)
    _lage: dict = {"im_match": False, "im_krieg": False, "krieg_serie": False,
                   "krieg_deck": None, "spielrecht_gemeldet": 0.0}

    if controller.has_live_capture:
        # 5 instead of 15 frames per second: every frame costs drawing and JPEG encoding, three times in parallel.
        # 5 fps is more than enough for the display.
        dashboard.start_frame_streamer(lambda: _latest_frame_holder["frame"], fps=5.0, instance=instance)
        log("Frame-Streamer gestartet (liest denselben Frame wie der Haupt-Loop, kein eigener Capture-Aufruf mehr).")
    else:
        log("Kein Live-Videostream aktiv -- Dashboard-Bild aktualisiert sich im Takt des Entscheidungs-Loops (stabiler, aber langsamer).")

    # The detector can be switched off (config.DETECTOR_AKTIV). Measured: 1.43 seconds per detection on the CPU, and on the
    # GPU only 121 of 8192 MiB were free because the emulator renders several profiles. With three bots the game loop sat
    # BEFORE its first log line and placed not a single card in the match; it looked as if the bot was just watching.
    if not getattr(config, "DETECTOR_AKTIV", True):
        troop_detector = None
        log("Truppen-Detector bewusst AUS (config.DETECTOR_AKTIV=False) -- "
            "der Bot spielt ohne Gegnererkennung, dafuer fluessig.")
    else:
        try:
            _roher_detector = TroopDetector()
            # Detection runs CONCURRENTLY (see detector_thread.py): called directly in the loop it costs 1.43 s and the bot no longer
            # gets to play. In the background it delivers a one to two second old picture; enough to see whether something needs
            # defending, and the loop stays fast.
            # CPU fallback: steps in when a GPU call hangs.
            troop_detector = HintergrundDetector(_roher_detector,
                                                 reserve_fabrik=lambda: TroopDetector(geraet="cpu"))
            troop_detector.start(lambda: _latest_frame_holder.get("frame"),
                                 laeuft_match=lambda: _lage["im_match"])
            log(f"Truppen-Detector laeuft im Hintergrund auf '{config.DETECTOR_DEVICE}' "
                f"-- der Spiel-Loop wartet nicht mehr darauf.")
        except FileNotFoundError as exc:
            troop_detector = None
            log(f"Truppen-/Turm-Detector NICHT aktiv (Gewichte fehlen): {exc}")

    tower_tracker = TowerTracker()  # persistent tracking of 6 towers, see reset() at every match start
    push_memory = PushMemory()  # remembers the last lane played to reinforce pushes instead of scattering
    enemy_tracker = EnemyTracker()  # estimates enemy elixir + likely hand cards, see enemy_tracker.py

    # Strong-player advisor: net trained on replay data, see profi_berater.py. If it fails (model missing, error), everything
    # runs as before.
    profi = None
    if getattr(config, "PROFI_BERATER", "aus") != "aus":
        try:
            from .profi_berater import ProfiBerater
            if ProfiBerater.verfuegbar():
                profi = ProfiBerater(list(getattr(config, "DECK_KARTEN", [])))
                log(f"PROFI-BERATER geladen ({config.PROFI_BERATER}), Pruefwerte: {profi.info}")
            else:
                log("PROFI-BERATER: kein Modell unter models/checkpoints/profi_netz.pt")
        except Exception as exc:  # noqa: BLE001
            profi = None
            log(f"PROFI-BERATER NICHT aktiv: {exc}")

    tower_hp_reader = None
    if troop_detector is not None:
        try:
            tower_hp_reader = TowerHPReader()
            tower_hp_reader.start(
                get_frame=lambda: _latest_frame_holder["frame"],
                get_fill=lambda slot: tower_tracker.hp.get(slot),
            )
            log("Turm-HP-OCR geladen -- liest echte HP-Zahlen im Hintergrund-Thread "
                "(blockiert den Spiel-Loop nicht mehr).")
        except Exception as exc:
            tower_hp_reader = None
            log(f"Turm-HP-OCR NICHT aktiv (easyocr fehlt oder Fehler beim Laden): {exc}")

    os.makedirs(config.RECORDING_DIR, exist_ok=True)
    # The name used to be only the start second. Two accounts started in the same second and both wrote to
    # learn_1789331159.jsonl; the moves of both matches got mixed into one file and any analysis on it would have been
    # nonsense. The instance belongs in the name.
    log_path = os.path.join(config.RECORDING_DIR,
                            f"learn{instance or '_1'}_{int(time.time())}.jsonl")

    # Accounts run without a time limit until stopped by hand. `--hours 0` (or less) therefore explicitly means "no end".
    # This used to be 999, i.e. 41 days: practically unlimited, but still a silent end point where the bot would have stopped
    # for no visible reason.
    end_time = float("inf") if hours <= 0 else time.time() + hours * 3600
    # The user opens the games and wants to see which account runs. So the bot no longer touches the app: no force-stop, no
    # restart. Set to True to get that back.
    RELAUNCH_ERLAUBT = False

    # After this many seconds without a played card the fallback kicks in and plays blind (see below). Short
    # enough that no half match passes; long enough that the normal decision has priority.
    NOTNAGEL_SEKUNDEN = 6.0
    letzter_zug = time.time()
    # Refill lock (see zugpruefung.NACHRUECK_SPERRE_S): until when the card in each hand slot is not yet playable.
    slot_frei_ab = [0.0, 0.0, 0.0, 0.0]
    sperre_gemeldet = set()
    # PUSH PLAN: running multi-step push (ice golem -> hog -> ice spirit).
    push_plan = None
    plan_kachel = None
    plan_wartet = False
    # Strong-player tile experiment: set anew at every match start.
    profi_kachel_ab_billig = config.PROFI_KACHEL_AB
    # Measurement V3: when was each threat last seen?
    bedrohung_zuletzt = {}
    # Move check (see zugpruefung.py): the last move waits here until an elixir reading shows whether it landed.
    zug_nr = 0
    _pruefzug = None
    verpufft_gesichert = 0
    gegen_eigene_gesichert = 0
    unbekannt_vollbild_gesichert = 0
    blind_gesichert = 0
    letzte_pokalmessung = 0.0

    last_screen = None
    # The last screen recognised FOR SURE (never 'unknown'). Needed because `last_screen` itself becomes
    # UNKNOWN after the first unknown frame and no longer tells where the bot came from. The lobby guard
    # failed on exactly that: the bot tapped battle, the search screen was unknown, and the escalation
    # pressed back, which cancels matchmaking. Result: ten minutes without a single match.
    last_known_screen = None
    plays_this_match = 0
    # start value until the first match begins
    schwelle = _schwelle_fuer(0)
    # to tell flicker from a real match change (see below)
    zuletzt_im_match = 0.0
    weg_ueber_ende = True
    from .matchgrenze import Matchgrenze
    matchgrenze = Matchgrenze(config.FLACKER_GRENZE)
    # Track the own card queue (see zyklus.py). It gives two things image recognition cannot: which cards
    # cannot be in the hand right now, and how far away the hog rider is.
    kartenzyklus = zyklus.Zyklus(getattr(config, "DECK_KARTEN", None))

    # CLAN WAR: every war game uses one of the four war decks. For the duration of the match deck, card costs, hand
    # templates and cycle switch to it, then back.
    def _kriegsdeck_setzen(nummer):
        deck = config.aktiviere_kriegsdeck(_konto, nummer) if nummer else None
        if deck:
            geladen = recognizer.zusatzvorlagen_laden(config.KRIEG_VORLAGEN)
            log(f"CLANKRIEG: Deck {nummer} aktiv: {', '.join(deck)} ({geladen} Kriegsvorlagen geladen)")
        else:
            log(f"CLANKRIEG: fuer Deck {nummer} ist nichts eingetragen - Karten bleiben unbekannt")
        kartenzyklus.deck = list(config.DECK_KARTEN)
        kartenzyklus.neues_match()
        _lage["krieg_deck"] = nummer

    def _normaldeck_zurueck():
        if _lage.get("krieg_deck") is None:
            return
        config.aktiviere_account(_konto)
        recognizer.grundvorlagen()
        kartenzyklus.deck = list(config.DECK_KARTEN)
        kartenzyklus.neues_match()
        _lage["krieg_deck"] = None
        log(f"CLANKRIEG: zurueck zum normalen Deck ({', '.join(config.DECK_KARTEN)})")

    def _krieg_serie_beenden(grund):
        if _lage.get("krieg_serie"):
            log(f"CLANKRIEG: Kriegsserie beendet ({grund}) - Spielrecht frei fuer den naechsten Account")
        _lage["krieg_serie"] = False
        _lage["im_krieg"] = False
        spielrecht.freigeben(_konto)
        _normaldeck_zurueck()
    # Movement tracking to lead spells (see bewegung.py). Without it the fireball aims where the troop stood
    # BEFORE.
    bewegungen = bewegungsmodul.Bewegung()
    placement_setze_bewegung(bewegungen)
    log_probs: list = []
    # IMPORTANT: starts as True, not False. After a restart (e.g. for a deploy) the FIRST detected screen was sometimes a
    # leftover POST_MATCH screen from the previous process, already scored once before this process restarted. With
    # match_scored=False the new process would have scored the same match a second time (steps=0, but episode+1 and another
    # win/loss count). Only a REAL IN_GAME entry IN THIS process (see the reset further down) sets match_scored back to False.
    match_scored = True
    # A result screen that could not be scored is saved as an image once per match (see the POST_MATCH branch).
    ungewertet_gesichert = False
    unknown_since: float | None = None
    # hand reading of the previous pass (raw, without cycle fill), for the WACKEL lock below
    hand_vorher: list = [None] * 4
    unknown_recovery_attempts = 0
    # Count the exit dialog loop (see the EXIT_DIALOG branch).
    exit_folge, exit_zuletzt = 0, 0.0
    last_lobby_tap = 0.0
    vs_gelesen = False
    pause_pfad = os.path.join("data", "dashboard", f"pause_{_konto}.txt")
    pause_aktiv = False
    unbekannt_serie: dict = {}
    unbekannt_gesichert = 0
    post_match_stuck_count = 0
    UNKNOWN_TIMEOUT_SECONDS = 1.5
    # No taps on UNKNOWN for this long after the last IN_GAME (see the condition below). Longest measured
    # flicker: 9 seconds.
    IM_MATCH_GEDULD = 10.0
    # SHORT MATCH DIAGNOSIS: 6-10 % of matches end after less than 75 s per the log, almost always 0:3 or 1:3, hardly
    # possible in normal play. During the match a small image is buffered every 2 s; if a match ends that early, the images
    # go to raw_frames/kurzmatch.
    import collections as _collections
    _kurzdiag = {"start": 0.0, "letztes": 0.0, "bilder": _collections.deque(maxlen=25)}

    def _kurzmatch_sichern(outcome_str: str) -> None:
        dauer = time.time() - _kurzdiag["start"]
        if not (0 < dauer < 75) or not _kurzdiag["bilder"]:
            return
        ordner = os.path.join("data", "raw_frames", "kurzmatch")
        os.makedirs(ordner, exist_ok=True)
        stempel = time.strftime("%Y%m%d_%H%M%S")
        for i, (t, jpg) in enumerate(_kurzdiag["bilder"]):
            with open(os.path.join(ordner, f"{stempel}_konto_{_konto}_{outcome_str}_{i:02d}_"
                                           f"{t - _kurzdiag['start']:04.0f}s.jpg"), "wb") as f:
                f.write(jpg)
        log(f"KURZMATCH {outcome_str} nach {dauer:.0f} s - {len(_kurzdiag['bilder'])} Bilder in {ordner}")

    def werte_match(won, frame, quelle: str = "Ergebnisbildschirm") -> bool:
        """Scores a match, trains and updates everything.

        Split out because scoring is needed in TWO places: on the detected result screen and when the screen is not
        detected as such but the crowns are unambiguous (see screen_state.ergebnis_aus_kronen).

        Returns True if a score was actually recorded.
        """
        nonlocal episode, log_probs
        if won is None:
            return False

        reward = 1.0 if won else -1.0
        # Suspended while result detection is not verified (see config.ERGEBNIS_TRAINING). Counting and logging continue.
        # Only train on results from the REAL result screen; detection there is verified (31/31 outcomes, see
        # ergebnis_pruefen.py). Crown-only scoring is not verified.
        darf_lernen = config.ERGEBNIS_TRAINING and quelle == "Ergebnisbildschirm"
        # War games run with other decks and other opponents: neither training nor trophy counting (the +100
        # medals of the result screen would otherwise be read as trophies).
        krieg_deck = _lage.get("krieg_deck") if _lage.get("im_krieg") else None
        if krieg_deck is not None or _lage.get("im_krieg"):
            darf_lernen = False
        if darf_lernen:
            loss = reinforce_update(model, optimizer, log_probs, reward)
        else:
            loss = 0.0
        episode += 1
        save(model, optimizer, episode)

        outcome_str = "SIEG" if won else "NIEDERLAGE"
        # `schwelle=` belongs IN this line: only then can the comparison experiment be evaluated later. The match
        # that just ended ran with the threshold of the OLD match number; episode was already incremented above.
        log(f"TRAIN match={episode} outcome={outcome_str} [{quelle}] reward={reward:+.0f} "
            f"steps={len(log_probs)} loss={loss:.4f} "
            f"schwelle={_schwelle_fuer(episode - 1)} -> Checkpoint gespeichert"
            f"{f' krieg={krieg_deck or 0}' if _lage.get('im_krieg') else ''}"
            f"{'' if darf_lernen else ' [TRAINING AUSGESETZT, Ergebnis ungeprueft]'}")
        from . import ergebnisbilder
        ergebnisbilder.sichern(frame, instance, f"{outcome_str}_{quelle}")
        try:
            _kurzmatch_sichern(outcome_str)
        except Exception:  # noqa: BLE001 -- reine Diagnose
            pass

        # UPDATE TROPHIES WITHOUT THE LOBBY: with "Play again" the bot hardly sees the lobby any more; the result screen shows
        # the change (see pokale.lies_aenderung, 14/15 correct).
        if quelle == "Ergebnisbildschirm" and not _lage.get("im_krieg"):
            try:
                aenderung = pokal_leser.lies_aenderung(frame, bool(won))
                konto = instance.lstrip("_") or "1"
                vorher = pokal_leser.laden().get(konto, {}).get("pokale")
                if aenderung is not None and vorher is not None:
                    pokal_leser.speichern(konto, vorher + aenderung)
                    log(f"POKALE {vorher + aenderung} ({aenderung:+d} laut Ergebnisbildschirm)")
            except Exception as exc:  # noqa: BLE001 -- reine Anzeige
                log(f"Pokalaenderung nicht lesbar: {exc}")

        # Diagnosis in case the result is rated wrong again: keep frame + all raw signals instead of guessing
        # later. Fixed file names (overwritten per match) + a growing JSONL history of the numbers (images are
        # NOT accumulated, too big).
        debug_info = match_outcome_debug(frame)
        log(f"OUTCOME-DEBUG {debug_info}")
        os.makedirs(config.RAW_FRAMES_DIR, exist_ok=True)
        cv2.imwrite(os.path.join(config.RAW_FRAMES_DIR, f"last_result_{outcome_str}.png"), frame)
        with open(os.path.join(config.RAW_FRAMES_DIR, "outcome_debug.jsonl"), "a", encoding="utf-8") as dbgf:
            dbgf.write(json.dumps({
                "timestamp": time.time(), "episode": episode, "won": won, **debug_info,
            }) + "\n")

        logfile.write(json.dumps({
            "timestamp": time.time(), "episode": episode, "type": "match_end",
            "won": won, "steps": len(log_probs), "loss": loss,
        }) + "\n")
        logfile.flush()

        # Was this a clan war game? Then book it and return the play right; the next account may go to war.
        if _lage.get("im_krieg"):
            heute = clan.notiere_kriegsspiel(_konto)
            _lage["im_krieg"] = False
            # The play right stays with the account until all four decks are done (only ONE account at war at a time);
            # it is released in clan_ablauf.kriegsspiel_starten or _krieg_serie_beenden.
            _lage["krieg_serie"] = True
            log(f"CLANKRIEG: Spiel {heute} von {clan.KRIEGSSPIELE_PRO_TAG} erledigt "
                f"(Deck {_lage.get('krieg_deck')}, {'Sieg' if won else 'Niederlage'})")
            _normaldeck_zurueck()

        record_match_result(won, loss, episode)
        empty_hand = [("-", 0.0)] * len(config.HAND_CARD_ROIS)
        write_status(
            frame, screen.value, 0.0, empty_hand, None, None, {},
            f"Match {episode} beendet: {outcome_str} (reward={reward:+.0f}, "
            f"{len(log_probs)} Aktionen, Trainings-Loss={loss:.2f}). Sammle Belohnungen ein...",
            plays_this_match,
        )

        log_probs = []
        return True


    log(f"START Lern-Loop fuer {hours} Stunden. Log: {log_path}")

    with open(log_path, "a", encoding="utf-8") as logfile:
        while time.time() < end_time:
            try:
                frame = controller.screenshot()
            except RuntimeError as exc:
                log(f"SCREENSHOT-FEHLER, ueberspringe Zyklus: {exc}")
                # After an "app not responding" dialog the app was closed and the bot reported only this error for 40 s without opening
                # anything. From the 3rd error in a row: open the own profile.
                _lage["shot_fehl"] = _lage.get("shot_fehl", 0) + 1 if "laeuft auf Android-Profil" in str(exc) else 0
                if _lage["shot_fehl"] >= 3:
                    _lage["shot_fehl"] = 0
                    try:
                        from core.selbstheilung import heilen
                        heilen("Spiel im eigenen Profil zu (Screenshot-Fehler)")
                    except Exception as err:
                        log(f"SELBSTHEILUNG fehlgeschlagen: {err}")
                time.sleep(1.0)
                continue
            _lage["shot_fehl"] = 0

            _latest_frame_holder["frame"] = frame
            screen = detect_screen(frame)
            if _lage.get("truhe_seit") and screen is not Screen.UNKNOWN:
                log(f"GLUECKSTRUHE erledigt nach {time.time() - _lage['truhe_seit']:.1f}s "
                    f"({_lage.get('truhe_tipps', 0)} Tipps) -> {screen.value}")
                _lage["truhe_seit"] = None

            # WAR DECK EDITOR instead of a match: detect_screen reported "in_game" and the bot waited three minutes for elixir.
            if screen is Screen.IN_GAME and clan_ablauf.ist_kriegsdeck_editor(frame):
                log("KRIEGSDECK-EDITOR offen (kein Match) -> schliesse ueber den Pfeil oben")
                controller.tap(*clan_ablauf.KRIEG_EDITOR_ZU)
                time.sleep(1.5)
                continue

            # Hold the play right for the war (90 s window in spielrecht.py) while this account is in the middle of
            # its four war games.
            if (_lage.get("krieg_serie") or _lage.get("im_krieg")) and \
                    time.time() - _lage.get("spielrecht_gemeldet", 0.0) > 20:
                try:
                    spielrecht.halten(_konto)
                except Exception:  # noqa: BLE001
                    pass
                _lage["spielrecht_gemeldet"] = time.time()

            # PAUSE IN THE LOBBY. If data/dashboard/pause_<konto>.txt exists, the bot goes to the lobby via O.K. after the match
            # (see clear_post_match_rewards) and stays idle until the file is gone, for safely exploring menus. Before, only
            # stopping helped, and that was a race: the bot requeues within a second of the result, and twice a match ran without a
            # player.
            _pause = os.path.exists(pause_pfad)
            if _pause and (pause_aktiv or screen is Screen.LOBBY):
                if not pause_aktiv:
                    pause_aktiv = True
                    log(f"PAUSE: in der Lobby geparkt ({pause_pfad}) - tippe nichts, bis die Datei weg ist")
                time.sleep(2.0)
                continue
            if pause_aktiv and not _pause:
                pause_aktiv = False
                log("PAUSE beendet - spiele weiter")

            # Second way to "match running".
            #
            # detect_screen infers a running match from the elixir level. That is wrong exactly when there is NO elixir: at match
            # start and right after an expensive move. The screen then counted as "unknown", the bot went into the emergency
            # escalation and tapped around blindly although a match was running.
            #
            # Measured: the bots switched to "unknown" more often (47x) than to "in_game" (32x), and the collected unknown screens
            # included real running matches with a visible hand.
            #
            # The hand cards are the more reliable feature: in a match they are recognised (4 of 4), in lobby, result and loading
            # screens not a single one. The comparison costs only milliseconds.
            if screen is Screen.UNKNOWN:
                probe = recognizer.identify_hand(frame)
                erkannt = sum(1 for n, _ in probe if n != "unknown")
                if erkannt >= 3:
                    screen = Screen.IN_GAME

            # RECORD PATH AND DURATION OF THE INTERRUPTION.
            #
            # Together they separate FLICKER from a real match change; see the long explanation below and matchgrenze.py.
            #
            # The state used to be updated BEFORE it was queried further down, so every match entry counted as flicker and no match
            # was scored. The query now happens in one step with the update, in the right order.
            unterbrechung, echter_start = matchgrenze.beobachte(
                screen is Screen.IN_GAME,
                screen in (Screen.POST_MATCH, Screen.LOBBY),
                time.time())
            zuletzt_im_match = matchgrenze.zuletzt_im_match
            weg_ueber_ende = matchgrenze.weg_ueber_ende

            if screen != last_screen:
                log(f"SCREEN {last_screen}->{screen.value}")

                # IS THIS REALLY A NEW MATCH?
                #
                # Of 341 matches counted as "never scored", 179 on a single account followed this pattern:
                #
                #     PLAY -> IN_GAME->unknown -> UNKNOWN->in_game
                #
                # The screen flickers briefly to "unknown" and back IN THE MIDDLE OF A MATCH. Until then every transition to IN_GAME
                # counted as a match start, so one game was counted as several.
                #
                # The side effect is worse than the miscount: on every flicker the bot threw away the whole game state (card cycle,
                # counted enemy cards, elixir estimate, tower values, running push), exactly the knowledge its decisions come from.
                #
                # Separation is by PATH, not duration. Measured over 1123 interruptions:
                #
                #     flicker (never via result/lobby)       median  5 s, max  9 s
                #     real change (via result/lobby)         median 17 s, min  2 s
                #
                # Duration alone does not separate (2 s vs 9 s overlap), the path does: a real match ALWAYS ends via the result screen
                # or the lobby.
                #
                # The time limit stays as a safety net in case the result screen is missed (it has several variants, see screen_state);
                # 15 seconds is well above the longest observed flicker of 9.
                #
                # `unterbrechung` and `echter_start` come from matchgrenze.beobachte() above; do NOT recompute them here: the local values
                # are already updated at this point (exactly the earlier bug).

                if (screen == Screen.IN_GAME and last_screen != Screen.IN_GAME
                        and not echter_start):
                    log(f"Kurzes Flackern ({unterbrechung:.0f}s, nie ueber "
                        f"Ergebnis/Lobby) - dasselbe Match laeuft weiter, "
                        f"Spielzustand bleibt erhalten")

                if screen == Screen.IN_GAME and last_screen != Screen.IN_GAME and echter_start:
                    # FALLBACK VS DIFFERENCE: if the result image was unreadable (emote over the crown), the VS screen of this match start
                    # shows the new trophy count. Not in war (the VS screen shows no ladder trophies there).
                    try:
                        _vs_jetzt = pokal_leser.laden().get(_konto, {}).get("pokale")
                    except Exception:  # noqa: BLE001 -- measurement only
                        _vs_jetzt = None
                    if (not match_scored and not _lage.get("im_krieg") and not _lage.get("krieg_serie")
                            and plays_this_match > 0):
                        _won_vs = pokal_leser.wertung_aus_vs(_lage.get("vs_matchstart"), _vs_jetzt)
                        if _won_vs is not None:
                            log(f"ERGEBNIS AUS VS-DIFFERENZ: {_lage.get('vs_matchstart')} -> {_vs_jetzt}")
                            if werte_match(_won_vs, frame, "VS-Differenz"):
                                match_scored = True
                    _lage["vs_matchstart"] = _vs_jetzt
                    if not match_scored:
                        # The previous match was never rated (the process went straight into the next match start without ever
                        # seeing a result screen); count it visibly as "unclear" instead of letting it vanish. See the
                        # dashboard.record_abandoned_match() docstring: this is the main reason for a win rate in the statistics
                        # that looks higher than the real trophy trend.
                        log("VORHERIGER MATCH NIE GEWERTET -- zaehlt als unklar, nicht als Sieg/Niederlage")
                        record_abandoned_match()
                    # IMPORTANT (multi-account): reload the shared checkpoint at EVERY new match start, not only once at process start;
                    # otherwise this process would never see what another account process has learned/saved meanwhile (and would simply
                    # overwrite its progress at the next save()). "Eventually consistent" per match is enough for REINFORCE (one update per
                    # whole match, no intermediate steps). With only one running account this is a cheap no-op (the checkpoint simply has
                    # not changed since the last load).
                    model, optimizer, episode = load_or_create()
                    plays_this_match = 0
                    log_probs = []
                    match_scored = False
                    ungewertet_gesichert = False
                    # Between two matches the deck is reshuffled; what the cycle knows about the old order is worthless and
                    # would be harmful from now on.
                    kartenzyklus.neues_match()
                    vs_gelesen = False
                    # Send the good-luck chat message at match start (also in clan war), but only after the first move: sending costs 4.5 s
                    # (up to 13.9 s), and in 77 of 127 games elixir was already at 10 at the first move. See IN_GAME.
                    _lage["glueck_offen"] = time.time()
                    # Comparison experiment for the elixir threshold (see config.ELIXIR_SCHWELLE_VERSUCH). The switch goes by
                    # match number, not chance: the split is exactly half and the same match number gives the same variant on
                    # every account.
                    schwelle = _schwelle_fuer(episode)
                    log(f"VERSUCH Elixirschwelle={schwelle} fuer match={episode}")
                    taktik.EIGENE_GEDAECHTNIS_SEKUNDEN = _gedaechtnis_fuer(episode)
                    log(f"VERSUCH Eigengedaechtnis={taktik.EIGENE_GEDAECHTNIS_SEKUNDEN:.0f}s fuer match={episode}")
                    _fb_arme = getattr(config, "FEUERBALL_VERSUCH", ("alt",)) or ("alt",)
                    placement.FEUERBALL_ARM = _fb_arme[episode % len(_fb_arme)]
                    log(f"VERSUCH Feuerball={placement.FEUERBALL_ARM} fuer match={episode}")
                    profi_kachel_ab_billig = _profi_kachel_ab_fuer(episode)
                    log(f"VERSUCH ProfiKachel={profi_kachel_ab_billig:.2f} fuer match={episode}")
                    taktik.TEURE_RESERVE_ARM = _eb_reserve_fuer(episode)
                    log(f"VERSUCH EBReserve={taktik.TEURE_RESERVE_ARM} fuer match={episode}")
                    from . import troop_detector as _td_modul
                    _balken_arme = getattr(config, "TURM_BALKEN_VERSUCH", None) or ("alt",)
                    _td_modul.BALKEN_ARM = _balken_arme[(episode // 2) % len(_balken_arme)]
                    log(f"VERSUCH TurmBalken={_td_modul.BALKEN_ARM} fuer match={episode}")
                    # "Human" experiment: switch every FOUR matches so it does not coincide with the tower bar arm.
                    _mensch_arme = getattr(config, "MENSCH_VERSUCH", None) or ("alt",)
                    taktik.MENSCH_ARM = _mensch_arme[(episode // 4) % len(_mensch_arme)]
                    log(f"VERSUCH Mensch={taktik.MENSCH_ARM} fuer match={episode}")
                    # Sides experiment: per match, see config.SEITEN_VERSUCH.
                    from . import seiten as _seiten_modul
                    _seiten_arme = getattr(config, "SEITEN_VERSUCH", None) or ("alt",)
                    _seiten_modul.SEITEN_ARM = _seiten_arme[episode % len(_seiten_arme)]
                    log(f"VERSUCH Seiten={_seiten_modul.SEITEN_ARM} fuer match={episode}")
                    # EigenOben experiment: switch every EIGHT matches.
                    _oben_arme = getattr(config, "EIGEN_OBEN_VERSUCH", None) or ("alt",)
                    _seiten_modul.EIGEN_OBEN_ARM = _oben_arme[(episode // 8) % len(_oben_arme)]
                    log(f"VERSUCH EigenOben={_seiten_modul.EIGEN_OBEN_ARM} fuer match={episode}")
                    # Log cycle experiment: switch every EIGHT matches, see config.LOG_ZYKLUS_VERSUCH.
                    _log_arme = getattr(config, "LOG_ZYKLUS_VERSUCH", None) or ("alt",)
                    taktik.LOG_ZYKLUS_ARM = _log_arme[(episode // 8) % len(_log_arme)]
                    log(f"VERSUCH LogZyklus={taktik.LOG_ZYKLUS_ARM} fuer match={episode}")
                    # Push plan experiment: switch every FOUR matches, only PUSH_PLAN_KONTEN.
                    _plan_arme = getattr(config, "PUSH_PLAN_VERSUCH", None) or ("alt",)
                    if _konto not in getattr(config, "PUSH_PLAN_KONTEN", ()):
                        _plan_arme = ("alt",)
                    taktik.PUSH_PLAN_ARM = _plan_arme[(episode // 4) % len(_plan_arme)]
                    push_plan = None
                    log(f"VERSUCH PushPlan={taktik.PUSH_PLAN_ARM} fuer match={episode}")
                    _kurzdiag["start"] = time.time()
                    _kurzdiag["bilder"].clear()
                    bedrohung_zuletzt = {}
                    tower_tracker.reset()
                    push_memory.reset()
                    letzter_zug = time.time()
                    enemy_tracker.reset()
                    if profi is not None:
                        profi.neues_match()
                    if tower_hp_reader is not None:
                        tower_hp_reader.reset()
                last_screen = screen
                if screen is not Screen.UNKNOWN:
                    last_known_screen = screen

            if screen == Screen.LOBBY:
                controller.schnell = False
                # After the hang restart the clock of the old search was still here: the new search immediately counted as over 300 s,
                # and Back and X ran from the first second.
                _lage["gegnersuche_seit"] = None
                # The pass advert after app start counts as LOBBY, and the battle tap (270,750) would hit the buy button (270,765) there.
                # Only the close X, never the button.
                _start_x = clan_ablauf.start_fenster_x(frame)
                if _start_x:
                    log(f"START-FENSTER: schliesse es {_start_x}")
                    controller.tap(*_start_x)
                    time.sleep(1.5)
                    continue
                log(f"QUEUE match={episode + 1}")

                # Record the trophy count, the number that matters. Only visible in the lobby and read at most every
                # three minutes: OCR runs on the CPU and must not slow down the game loop.
                if time.time() - letzte_pokalmessung > 180:
                    letzte_pokalmessung = time.time()
                    try:
                        stand = pokal_leser.lies_pokale(frame)
                        # PLAUSIBILITY: the lobby reading was far off several times live (1120, while opponents were around 1350 and +87 had been
                        # counted since the last reading). If it differs by more than 150 from the counted value it is discarded. Every lobby
                        # reading is saved as an image so it can be checked.
                        if stand is not None:
                            konto_lobby = instance.lstrip("_") or "1"
                            try:
                                import cv2 as _cv2_lobby
                                _ordner = os.path.join("data", "raw_frames", "lobby_pokale")
                                os.makedirs(_ordner, exist_ok=True)
                                _cv2_lobby.imwrite(os.path.join(
                                    _ordner, time.strftime("%Y%m%d_%H%M%S")
                                    + f"_konto_{konto_lobby}_{stand}.jpg"), frame)
                            except Exception:  # noqa: BLE001 -- evidence only
                                pass
                            bisher = pokal_leser.laden().get(konto_lobby, {}).get("pokale")
                            if bisher is not None and abs(stand - bisher) > 150:
                                # The saved lobby images showed the LOBBY was right and the count from the result screen was off: the lobby counts.
                                # REVERSED: the lobby number is often read mid count-up animation (1479 instead of 1699, proven on the VS screen). If it
                                # differs strongly, the counted value counts.
                                log(f"POKALE-LOBBY {stand} weicht ab (mitgezaehlt {bisher}) - "
                                    f"Lobby verworfen, VS-Bildschirm/Zaehlung gilt")
                                stand = None
                        if stand is not None:
                            # Uniform key "1"/"2"/"3": the bot knows itself as instance ""/"_2"/"_3", the control centre as slot
                            # 1/2/3. Without conversion both write into different slots and the display stays empty.
                            pokal_leser.speichern(instance.lstrip("_") or "1", stand)
                            log(f"POKALE {stand}")
                    except Exception as exc:  # noqa: BLE001 -- reine Anzeige
                        log(f"Pokalstand nicht lesbar: {exc}")
                empty_hand = [("-", 0.0)] * len(config.HAND_CARD_ROIS)
                write_status(frame, screen.value, 0.0, empty_hand, None, None, {}, "In der Lobby, queue naechstes Match...", 0)
                # IMPORTANT: the bot used to tap battle EVERY second while screen==LOBBY was detected. That only checks a fixed pixel
                # (battle banner colour), not whether an overlay lies over the screen (e.g. the "searching opponent" transition).
                # Constant re-tapping in such a transition tapped the bot into a trophy road screen where it hung for an hour. So now at
                # most every 2.5 s instead of every loop pass: still enough for a quick queue, but the game gets time to react to the
                # previous tap.
                # CLAN TASKS FIRST: request the configured card, then start clan war per account if possible, otherwise normal ladder
                # games. The pre-check only reads timestamps, so it costs nothing when nothing is due.
                if clan_ablauf.etwas_zu_tun(_konto):
                    try:
                        was = clan_ablauf.aufgaben(controller, _konto, log)
                    except Exception as exc:  # noqa: BLE001 -- clan must never stop the loop
                        log(f"CLAN-AUFGABEN abgebrochen: {exc}")
                        was = "nichts"
                    if was == "krieg_laeuft":
                        _lage["im_krieg"] = True
                        _lage["krieg_serie"] = True
                        _kriegsdeck_setzen(clan_ablauf.zuletzt_gestartet.get("deck"))
                    elif _lage.get("krieg_serie"):
                        _krieg_serie_beenden("in der Lobby kein weiteres Kriegsspiel gestartet")
                    if was != "nichts":
                        time.sleep(1.0)
                        continue

                if _lage.get("krieg_serie") and not _lage.get("im_krieg"):
                    _krieg_serie_beenden("zurueck in der Lobby")
                # CLAN WAR ONLY (config.NUR_CLANKRIEG): never tap battle, that would be a ladder game.
                if getattr(config, "NUR_CLANKRIEG", False):
                    if time.time() - _lage.get("nur_krieg_log", 0.0) > 300:
                        _lage["nur_krieg_log"] = time.time()
                        try:
                            _offen = clan.offene_kriegsspiele(_konto)
                        except Exception:  # noqa: BLE001 -- display only
                            _offen = "?"
                        log(f"NUR-CLANKRIEG: keine Pokalspiele, warte in der Lobby "
                            f"(offene Kriegsspiele laut Buch: {_offen})")
                    time.sleep(5.0)
                    continue
                # TROPHY FLOOR (config.POKAL_UNTERGRENZE): below it no more ladder games. The clan tasks above (war games, card request)
                # continue; war games cost no trophies.
                _grenze = getattr(config, "POKAL_UNTERGRENZE", {}).get(_konto)
                if _grenze is not None:
                    try:
                        _stand_grenze = pokal_leser.laden().get(_konto, {}).get("pokale")
                    except Exception:  # noqa: BLE001 -- im Zweifel weiterspielen
                        _stand_grenze = None
                    if _stand_grenze is not None and int(_stand_grenze) < _grenze:
                        if time.time() - _lage.get("untergrenze_log", 0.0) > 600:
                            _lage["untergrenze_log"] = time.time()
                            log(f"POKAL-UNTERGRENZE: {_stand_grenze} < {_grenze} - keine "
                                f"Pokalspiele mehr, nur noch Clan-Aufgaben")
                        time.sleep(5.0)
                        continue
                if time.time() - last_lobby_tap > 2.5:
                    controller.tap(*config.BATTLE_BUTTON_POS)
                    last_lobby_tap = time.time()
                    # VS screen until game start took 5 s (median) with ADB captures. If the lobby stays, the LOBBY branch switches back to
                    # ADB.
                    controller.schnell = True
                time.sleep(1.0)

            elif screen == Screen.IN_GAME:
                _lage["im_match"] = True
                controller.schnell = True
                _glueck = _lage.get("glueck_offen")
                if _glueck and (time.time() - _glueck >= 15.0
                                or (plays_this_match > 0 and time.time() - letzter_zug >= 3.0)):
                    _lage["glueck_offen"] = None
                    viel_glueck.senden("cr", controller.tap, controller.screenshot, log)
                    continue
                if time.time() - _kurzdiag["letztes"] >= 2.0:
                    try:
                        _ok, _jpg = cv2.imencode(".jpg", cv2.resize(frame, (270, 480)),
                                                 [cv2.IMWRITE_JPEG_QUALITY, 70])
                        if _ok:
                            _kurzdiag["bilder"].append((time.time(), _jpg.tobytes()))
                        _kurzdiag["letztes"] = time.time()
                    except Exception:  # noqa: BLE001 -- reine Diagnose
                        pass
                elixir = read_elixir(frame)
                try:
                    placement.DOPPELT_JETZT = doppeltes_elixir(frame)
                except Exception:  # noqa: BLE001 -- when in doubt the old rules
                    placement.DOPPELT_JETZT = False
                # DID THE LAST MOVE LAND? (see zugpruefung.py)
                if _pruefzug is not None:
                    _dt = time.time() - _pruefzug["t"]
                    _beleg = "elixir"
                    try:
                        _el_urteil = zugpruefung.verpufft(_pruefzug["e0"], _pruefzug["kosten"], elixir, _dt)
                        _karte_da = None
                        if _el_urteil is not None:
                            # card evidence wins (see zugpruefung.karte_noch_da)
                            _karte_da = zugpruefung.karte_noch_da(
                                recognizer, frame, _pruefzug["slot"], _pruefzug["karte"])
                        _urteil = zugpruefung.urteil(_el_urteil, _karte_da)
                        if _karte_da is not None:
                            _beleg = "karte"
                    except Exception:  # noqa: BLE001 -- check only
                        _urteil, _dt = None, 99.0
                    if _urteil is not None:
                        log(f"ZUGPRUEFUNG {'verpufft' if _urteil else 'ok'} methode={_pruefzug['methode']} "
                            f"karte={_pruefzug['karte']} slot={_pruefzug['slot']} "
                            f"e0={_pruefzug['e0']} e1={elixir} dt={_dt:.1f} beleg={_beleg}")
                        if _urteil:
                            # The card is still in the hand: undo the booking, otherwise it is discarded as "unknown" for four moves.
                            # Its slot is then not freshly refilled either.
                            if 0 <= _pruefzug["slot"] < len(slot_frei_ab):
                                slot_frei_ab[_pruefzug["slot"]] = 0.0
                            if _pruefzug["karte"]:
                                kartenzyklus.zurueck(_pruefzug["karte"], _pruefzug["slot"])
                            if verpufft_gesichert < 150:
                                try:
                                    _ordner_vp = os.path.join("data", "raw_frames", "verpufft")
                                    os.makedirs(_ordner_vp, exist_ok=True)
                                    cv2.imwrite(os.path.join(_ordner_vp, f"{_konto}_{time.strftime('%H%M%S')}_"
                                                f"{_pruefzug['methode']}_{_pruefzug['karte']}.jpg"), frame)
                                    verpufft_gesichert += 1
                                except Exception:  # noqa: BLE001 -- evidence only
                                    pass
                    if _urteil is not None or _dt > zugpruefung.PRUEFEN_BIS_S:
                        _pruefzug = None
                # Elixir limits which cards can be in a slot at all: greyed cards are exactly the too expensive ones (see
                # card_recognition._moegliche_karten). What was played fewer than four own moves ago CANNOT be in the
                # hand, a game rule, not an estimate. This cuts the candidates from eight to five before any image is
                # compared.
                hand = recognizer.identify_hand(
                    frame, elixir=elixir,
                    ausgeschlossen=set(kartenzyklus.gespielte[-3:]) or None,
                    aufhebbar=kartenzyklus.aufhebbar() or None)
                # IMAGE BEATS LOCK: a card that is surely visible but booked as played -> the move never landed, undo the booking.
                for _slot, _karte, _wert, _rest in getattr(recognizer, "sperre_aufgehoben", ()):
                    kartenzyklus.sperre_aufheben(_karte, _slot)
                    log(f"BILD-SCHLAEGT-SPERRE {_karte} slot={_slot} wert={_wert} rest={_rest}: "
                        f"Zug kam nie an, Karte wieder spielbar")
                # Fill gaps from the queue. Measured over 116 matches: lowers the share of unknown hand slots from 16.4 % to 10.1 %
                # without claiming a single provably wrong card.
                hand_names = kartenzyklus.beobachte([n for n, _ in hand])
                # WOBBLE LOCK. At match start the hand cards fade in; for one or two frames recognition read the cannon as "skeleton".
                # The opening move (skeletons to the back, (13,30)) thus put the CANNON in the corner (hand 4x unknown before,
                # "skeleton slot=2", elixir 8.0 -> 4.5; skeletons cost 1, cannon 3). So a slot is only playable once it shows the same
                # card in TWO consecutive passes.
                _roh = [n for n, _ in hand]
                wackel_slots = zugpruefung.wackel_plaetze(_roh, hand_vorher)
                hand_vorher = (_roh + [None] * 4)[:4]

                # DIAGNOSIS: if a card slot stays "unknown" for 4 passes in a row, save the crop. Measured: ~85 % of unknown readings are
                # the draw animation (1-2 passes), but per account ~100-130 times in 2.5 h a card stayed unreadable for 3 s or longer,
                # and thus unplayable.
                try:
                    for _i, (_n, _conf) in enumerate(hand):
                        if _n == "unknown":
                            unbekannt_serie[_i] = unbekannt_serie.get(_i, 0) + 1
                            if unbekannt_serie[_i] == 4 and unbekannt_gesichert < 200:
                                _x1, _y1, _x2, _y2 = config.HAND_CARD_ROIS[_i]
                                _ordner = os.path.join("data", "raw_frames", "unbekannte_karten")
                                os.makedirs(_ordner, exist_ok=True)
                                cv2.imwrite(os.path.join(_ordner, f"{_konto}_{time.strftime('%H%M%S')}_slot{_i}"
                                                         f"_el{elixir:.0f}.png"), frame[_y1:_y2, _x1:_x2])
                                unbekannt_gesichert += 1
                        else:
                            unbekannt_serie[_i] = 0
                except Exception:  # noqa: BLE001 -- reine Diagnose
                    pass

                game_state = None
                if troop_detector is not None:
                    troop_detections = troop_detector.hole()
                    # BLIND WARNING WITH TIMESTAMP: detection delivered nothing for two matches and a P.E.K.K.A walked through unhindered
                    # (3 crowns after 46 s). The warning in detector_thread.hole() is a print() and ends up nowhere in the dashboard bot;
                    # here it goes to the log.
                    try:
                        for _meldung in troop_detector.meldungen():
                            log(_meldung)
                        _alter = troop_detector.alter
                        # only from 8 s match time: before that the situation image is still from the last match, which is normal
                        if (_alter > 3.5 and time.time() - _kurzdiag["start"] > 8.0
                                and time.time() - _lage.get("blind_log", 0.0) > 15.0):
                            _lage["blind_log"] = time.time()
                            log(f"ERKENNUNG-BLIND letztes Lagebild {_alter:.1f}s alt "
                                f"(Rechendauer zuletzt {troop_detector.dauer:.2f}s) - keine Abwehr moeglich")
                    except Exception:  # noqa: BLE001 -- reine Diagnose
                        pass
                    # pass the image: then side assignment uses the health bars instead of the image half (see seiten.py)
                    game_state = build_state(troop_detections, elixir, hand_names,
                                             next_card=None, frame=frame)
                    # Persistent 6-tower HP instead of raw per-frame values: a tower whose bar is no longer detected counts as
                    # destroyed (0 %) after a few missed frames instead of just vanishing from the display.
                    game_state.tower_hp = tower_tracker.update(frame, troop_detections)
                    # Update positions so spells can lead their aim. Only ENEMY units are fed; only those are targeted.
                    bewegungen.aktualisiere(
                        list(getattr(game_state, "gegner_einheiten", []) or [])
                        or list(game_state.enemy_troops))
                    # Only real enemies (health bars), not "upper frame half"; otherwise own attackers count as enemy moves (see
                    # state.gegner_labels).
                    from .state import gegner_labels
                    enemy_status = enemy_tracker.update(gegner_labels(game_state))
                    # new enemy moves with tile to the expert advisor; it needs WHERE the opponent placed, not only what
                    if profi is not None and enemy_status.get("neu"):
                        try:
                            _gegner = (list(game_state.gegner_einheiten) if game_state.seiten_bekannt
                                       else list(game_state.enemy_troops))
                            for _label in enemy_status["neu"]:
                                _det = next((d for d in _gegner if d.label == _label), None)
                                if _det is not None:
                                    profi.gegner_zug(_label, *game_state.to_grid(_det))
                        except Exception as exc:  # noqa: BLE001 -- the advisor must never stop the loop
                            log(f"PROFI Gegnerzug nicht verbucht: {exc}")
                    # MEASUREMENT V3: when does the enemy place, and when does an attacker enter our approach strip? Without these lines the
                    # reaction time of the defence cannot be measured; the PLAY line only shows where the attacker already stood at the
                    # answer (median row 20-21, strong players intercept at the bridge). A label counts as new if it did not threaten for 3 s
                    # (detection flickers).
                    try:
                        _jetzt = time.time()
                        _gegner = (list(game_state.gegner_einheiten) if game_state.seiten_bekannt
                                   else list(game_state.enemy_troops))
                        for _label in enemy_status.get("neu") or []:
                            _det = next((d for d in _gegner if d.label == _label), None)
                            if _det is not None:
                                _c, _r = game_state.to_grid(_det)
                                log(f"GEGNER-ZUG {_label}@({_c},{_r}) elixir={elixir}")
                        for _det in taktik.bedrohungen(game_state):
                            if _jetzt - bedrohung_zuletzt.get(_det.label, 0.0) > 3.0:
                                _c, _r = game_state.to_grid(_det)
                                log(f"BEDROHUNG-NEU {_det.label}@({_c},{_r}) elixir={elixir}")
                            bedrohung_zuletzt[_det.label] = _jetzt
                    except Exception:  # noqa: BLE001 -- measurement only
                        pass
                else:
                    enemy_status = enemy_tracker.update([])

                # Cheap read; the actual OCR work runs independently in the background thread (see above) and does not
                # block the decision loop here.
                tower_hp_absolute = tower_hp_reader.get_all() if tower_hp_reader is not None else {}

                board_features = board_features_from_state(game_state)
                action_idx, log_prob, policy_karte = select_action(
                    model, elixir, hand_names, board_features)
                probs = action_probabilities(model, elixir, hand_names, board_features)

                # THE POLICY IS NO LONGER REWARDED FOR OTHER MODULES' MOVES.
                #
                # This used to be `log_probs.append(log_prob)` in EVERY pass, regardless of whether the policy's card was played in the
                # end. REINFORCE thus credited the policy with moves the TACTICS made.
                #
                # That explains why it never learned anything: it got feedback on actions it did not cause. A learning signal unrelated to
                # its own behaviour is noise, and a net trained on noise falls into the safest answer. Exactly that happened: the policy
                # almost always picks "skip".
                #
                # From now on the log_prob is only kept if the policy's decision was actually executed.
                card_name = None

                affordable = [n for n in hand_names if n in config.CARD_COSTS and config.CARD_COSTS[n] <= elixir]
                # REFILL LOCK: the card that just moved into a slot is not playable for ~2 s; a move on it fizzled in 61 % of cases.
                gesperrte_slots = zugpruefung.gesperrte_plaetze(slot_frei_ab, time.time())
                if gesperrte_slots:
                    _vor_sperre = affordable
                    affordable = zugpruefung.ohne_gesperrte(affordable, hand_names, gesperrte_slots)
                    for _i in gesperrte_slots:
                        _kenn = (_i, slot_frei_ab[_i])
                        if (_kenn not in sperre_gemeldet and _i < len(hand_names)
                                and hand_names[_i] in _vor_sperre):
                            sperre_gemeldet.add(_kenn)
                            log(f"NACHRUECK-SPERRE {hand_names[_i]} slot={_i}: erst in "
                                f"{slot_frei_ab[_i] - time.time():.1f}s spielbar")
                if wackel_slots:
                    _wackel_karten = [hand_names[i] for i in sorted(wackel_slots) if i < len(hand_names)]
                    affordable = zugpruefung.ohne_gesperrte(affordable, hand_names, wackel_slots)
                    if any(k in config.CARD_COSTS for k in _wackel_karten):
                        log(f"WACKEL-SPERRE {_wackel_karten} slots={sorted(wackel_slots)}: "
                            f"erst nach zweiter gleicher Lesung spielbar")
                    gesperrte_slots = set(gesperrte_slots) | wackel_slots

                # PUSH PLAN: running plans first. A follow-up step (hog after the ice golem, ice spirit after the hog) bypasses the
                # elixir threshold, which is exactly what used to send the hog alone. While a MANDATORY step is pending nothing else
                # plays (not even advisor/fallback), so the elixir for the hog does not go into a cannon. An acute threat aborts.
                plan_kachel = None
                plan_wartet = False
                if push_plan is not None:
                    _jetzt = time.time()
                    if _jetzt > push_plan["ende"]:
                        log(f"PUSH-PLAN {push_plan['name']} abgelaufen, offen: "
                            f"{[s[0] for s in push_plan['schritte']]} elixir={elixir}")
                        push_plan = None
                    elif taktik.akute_bedrohung(game_state):
                        log(f"PUSH-PLAN {push_plan['name']} abgebrochen: akute Bedrohung, offen: "
                            f"{[s[0] for s in push_plan['schritte']]}")
                        push_plan = None
                    else:
                        while push_plan["schritte"]:
                            _pk_plan, _verz, _fenster, _optional = push_plan["schritte"][0]
                            _ab = push_plan["t_letzt"] + _verz
                            if _jetzt < _ab:
                                plan_wartet = not _optional
                                break
                            if _pk_plan in affordable:
                                card_name = _pk_plan
                                plan_kachel = push_plan["kachel"]
                                push_plan["schritte"].pop(0)
                                push_plan["t_letzt"] = _jetzt
                                log(f"PUSH-PLAN {push_plan['name']} schritt={_pk_plan} bei elixir={elixir} "
                                    f"auf {plan_kachel} (+{_jetzt - push_plan['t_start']:.1f}s)")
                                break
                            if _optional and _jetzt > _ab + _fenster:
                                push_plan["schritte"].pop(0)
                                log(f"PUSH-PLAN {push_plan['name']} {_pk_plan} entfaellt "
                                    f"(nicht spielbar, elixir={elixir})")
                                continue
                            plan_wartet = not _optional
                            break
                        if not push_plan["schritte"]:
                            push_plan = None


                # Second condition: with an acute threat (hog, giant, prince ... anything with threat level >= 3) the bot also plays
                # BELOW the elixir threshold. Saving while a win condition walks at the tower costs a tower; that was the most expensive
                # silent mistake.
                if card_name is None and not plan_wartet and (
                    elixir >= schwelle
                    or taktik.akute_bedrohung(game_state)
                    or (any(k in BUILDING_CARDS for k in affordable)
                        and taktik.gebaeudesucher_vor_bruecke(game_state))
                ):
                    # Elixir leak brake: with almost full elixir (capped at 10) NEVER just wait when something affordable is in hand; every
                    # second at the cap is wasted elixir.
                    #
                    # IMPORTANT: this used to always take the card with the highest policy preference. That is wrong exactly when the policy
                    # has degenerated, and it had: for 429 matches it was trained with a detector that never loaded (see troop_detector,
                    # KataCR weights missing), i.e. without any information about troops on the board. The result was a policy that ALWAYS
                    # picks 'skip': in the live log every single played card came from this brake, four to eleven per match instead of the
                    # usual thirty, and always the same card, because `max()` returns the same name deterministically for flat
                    # probabilities.
                    #
                    # So: weighted random choice instead of argmax. The policy still has a say where it has an opinion, but a flat
                    # distribution now leads to variety instead of four cannons in a row.
                    # Do NOT filter out spells any more: the tactics decide 66 % of all moves and could not pick a spell because it vanished
                    # here. Only 6.8 % of all played cards were spells, about 25 % would be expected.
                    affordable_troops = list(affordable)
                    if affordable_troops:
                        # This used to roll dice: cannon against air, musketeer against a swarm. taktik.waehle() applies the counter rules
                        # instead (building against building targeters, splash against swarm, nothing ground-only against air, otherwise the
                        # cheapest matching answer). Only if no rule applies does it fall back to the old weighted random choice.
                        # `hand_names` instead of only the affordable cards: for the backup check what is in HAND counts; support only comes
                        # when the tank has arrived, and by then elixir has regrown (see taktik.backup_moeglich).
                        entscheidung = taktik.waehle(
                            affordable_troops, game_state, elixir,
                            push_memory.active_lane(),
                            hand=hand_names,
                            konter_spur=push_memory.konter_spur(),
                            # the estimate now decides whether to attack at all (see taktik)
                            gegner_elixir=(enemy_status or {}).get("elixir_estimate"),
                            # second half? then more risk is allowed (see screen_state.doppeltes_elixir)
                            doppelt=doppeltes_elixir(frame),
                            # the full spell check from placement.py; it knows hit value, dying towers and stun targets
                            zauber_lohnt=lambda n: is_spell_worth_playing(n, game_state),
                            # If several spells pay off, the biggest surplus wins instead of the cheapest.
                            zauber_ertrag=lambda n: zauber_ueberschuss(n, game_state),
                            # Which cards did the opponent play when? (see taktik.konter_gerade_weg)
                            gegner_deck=dict(
                                enemy_tracker.deck_tracker.plays_since_last_seen),
                            # OPENING: neither we nor the opponent have played anything. Whoever moves first loses the information
                            # advantage (see taktik).
                            eroeffnung=(
                                plays_this_match == 0
                                and not enemy_tracker.deck_tracker.plays_since_last_seen
                                and not taktik.bedrohungen(game_state)),
                        )
                        if entscheidung is not None:
                            card_name, begruendung = entscheidung
                            log(f"TAKTIK {card_name} bei elixir={elixir}: {begruendung}")
                            # PUSH PLAN: if the tactics pick the hog as an ATTACK, the ice golem goes first on the same tile (tank), the hog 1.0 s
                            # later, then ice spirit/skeleton 0.4 s after. Without an affordable golem: hog + companion.
                            if (taktik.PUSH_PLAN_ARM == "plan" and push_plan is None
                                    and card_name == "hog_rider"
                                    and not begruendung.startswith("gegen")):
                                _hk = choose_placement("hog_rider", game_state, push_memory)
                                _jetzt = time.time()
                                _begleit = next((k for k in ("ice_spirit", "skeleton") if k in hand_names), None)
                                _schritte = []
                                if "ice_golem" in affordable_troops and elixir >= 6.0:
                                    _schritte.append(("hog_rider", 1.0, 0.0, False))
                                    _name_plan = "golem_hog"
                                    card_name = "ice_golem"
                                    begruendung = "PUSH-PLAN golem_hog: Eisgolem als Tank vor den Hog"
                                else:
                                    _name_plan = "hog_begleit"
                                if _begleit:
                                    _schritte.append((_begleit, 0.4, 1.5, True))
                                if _schritte:
                                    push_plan = {"name": _name_plan, "kachel": _hk, "schritte": _schritte,
                                                 "t_start": _jetzt, "t_letzt": _jetzt, "ende": _jetzt + 9.0}
                                plan_kachel = _hk
                                log(f"PUSH-PLAN {_name_plan} start: {card_name} auf {_hk}, danach "
                                    f"{[s[0] for s in _schritte]}, elixir={elixir}, hand={hand_names}")
                            # DIAGNOSIS: defence against a unit of the same card WE played shortly before; own troop or a real enemy copy? The image
                            # with the marked target unit decides.
                            try:
                                _mg = re.match(r"gegen ([\w-]+) \(Bedrohung", begruendung)
                                if _mg and gegen_eigene_gesichert < 80:
                                    _ziel_g = taktik._vergleichbar(_mg.group(1))
                                    _grenze_g = time.time() - 25
                                    if any(n == _ziel_g and t >= _grenze_g for n, _s, t in taktik._eigene_zuege):
                                        _bild_g = frame.copy()
                                        for _d in taktik.bedrohungen(game_state):
                                            if taktik._vergleichbar(_d.label) == _ziel_g:
                                                cv2.rectangle(_bild_g, (int(_d.x1), int(_d.y1)), (int(_d.x2), int(_d.y2)),
                                                              (0, 0, 255), 2)
                                        _ordner_g = os.path.join("data", "raw_frames", "gegen_eigene")
                                        os.makedirs(_ordner_g, exist_ok=True)
                                        cv2.imwrite(os.path.join(_ordner_g, f"{_konto}_{time.strftime('%H%M%S')}_"
                                                    f"{card_name}_gegen_{_mg.group(1)}.jpg"), _bild_g)
                                        gegen_eigene_gesichert += 1
                            except Exception:  # noqa: BLE001 -- reine Diagnose
                                pass
                        elif elixir >= 9.0:
                            # The emergency brake now only fires at REALLY full elixir, and it must not override the basic rules.
                            #
                            # Seen in the live log:
                            #   IDLE elixir=4.5 hand=['giant', ...]
                            #   ELIXIR-CAP-BREMSE: erzwinge 'giant' bei 5.5
                            #
                            # The tactics had deliberately held the giant back (no backup, too little elixir), and the brake placed it a second
                            # later anyway: alone, with 0.5 elixir left. A pointless move.
                            #
                            # Cause was the threshold of 5.0: at 5.5 elixir nothing "overflows", the cap is at 10. Between 5 and 9 waiting is no loss
                            # but building a push.
                            #
                            # And even at the cap: better cycle a cheap card than waste the win condition alone.
                            ohne_alleingang = [
                                n for n in affordable_troops
                                if taktik.info(n).role not in ("win_condition", "tank")
                                or taktik.backup_moeglich(hand_names, elixir, n)[0]
                            ] or affordable_troops
                            weights = [max(probs.get(n, 0.0), 1e-3) for n in ohne_alleingang]
                            forced = random.choices(ohne_alleingang, weights=weights, k=1)[0]
                            log(f"ELIXIR-CAP-BREMSE: erzwinge '{forced}' bei elixir={elixir} statt Leak")
                            card_name = forced

                # STRONG-PLAYER ADVISOR instead of the old policy.
                #
                # The old policy only saw elixir, hand and four numbers, and in the end was only allowed cycle cards. The advisor net sees
                # the last moves of both sides with tile and age and was trained on 2.5 million strong-player moves. It fills the gaps
                # where the tactics have no opinion, with the same safety rules: spells only when worth it, buildings only against a
                # threat, win condition/tank only with backup or when the advisor is very sure.
                profi_rat = None
                profi_kachel = None
                if profi is not None and _lage.get("krieg_deck") in (None, 1):
                    try:
                        profi_rat = profi.bewerten(hand_names, elixir)
                    except Exception as exc:  # noqa: BLE001
                        log(f"PROFI Bewertung fehlgeschlagen: {exc}")
                profi_fuellt = profi_rat is not None and config.PROFI_BERATER == "rueckfall"
                if (card_name is None and profi_fuellt and not plan_wartet
                        and profi_rat.p_spielen >= config.PROFI_SPIELEN_AB):
                    _pk = profi_rat.beste_karte(erlaubt=affordable)
                    _pp = profi_rat.karten.get(_pk, 0.0) if _pk else 0.0
                    _gefahr_jetzt = taktik.bedrohungen(game_state) if game_state is not None else []
                    _bedroht = bool(_gefahr_jetzt)
                    _ernst = [d for d in _gefahr_jetzt if taktik.info(d.label).threat >= 2]
                    _aufbau = taktik.schwerer_push_im_aufbau(game_state) if game_state is not None else []
                    if _pk is None or _pp < config.PROFI_KARTE_AB:
                        pass
                    # NO SPELLS FROM THE ADVISOR: its spells mostly flew at the enemy tower without a target (13 of 18, 11 of 14, 5 of 6).
                    # The tactics decide spells; they check targets.
                    elif _pk in SPELL_CARDS:
                        pass
                    # heavy enemy push building up: do not cycle, save
                    elif _aufbau:
                        log(f"PROFI ZURUECKGEHALTEN {_pk}: {_aufbau[0].label} rollt an - Elixir sparen")
                    # UNDER PRESSURE NO ATTACK AND NO SPELL: the same rule as in taktik.waehle, defend first. choose_placement would often put
                    # the spell on the enemy tower while ours falls.
                    elif _ernst and (taktik.info(_pk).role in ("win_condition", "tank")
                                     or _pk in SPELL_CARDS):
                        log(f"PROFI-ANGRIFF ZURUECKGEHALTEN {_pk}: "
                            f"{', '.join(d.label for d in _ernst)} im Anmarsch")
                    # The cannon does not hit air; the expert set it 6x against bats, minions, skeleton dragons.
                    elif (_pk in BUILDING_CARDS and _ernst and not taktik.trifft_luft(_pk)
                          and all(taktik.fliegt(d.label) for d in _ernst)):
                        log(f"PROFI-GEBAEUDE ZURUECKGEHALTEN {_pk}: nur Luftziele im Anmarsch")
                    elif _pk in SPELL_CARDS and not is_spell_worth_playing(_pk, game_state):
                        log(f"PROFI-ZAUBER ZURUECKGEHALTEN {_pk} ({profi_rat.kurz()})")
                    elif _pk in BUILDING_CARDS and (not _bedroht
                                                    or not is_building_worth_playing(_pk, game_state)):
                        log(f"PROFI-GEBAEUDE ZURUECKGEHALTEN {_pk} ({profi_rat.kurz()})")
                    elif (taktik.info(_pk).role in ("win_condition", "tank") and _pp < 0.5
                          and not taktik.backup_moeglich(hand_names, elixir, _pk)[0]):
                        pass
                    # "Human" experiment: do not dribble elixir without a reason; without a threat a human plays from 6-7 elixir; elite
                    # barbarians only against something serious.
                    elif (taktik.MENSCH_ARM == "mensch" and not _bedroht
                          and elixir < config.MENSCH_FUELLEN_AB):
                        log(f"MENSCH: PROFI ZURUECKGEHALTEN {_pk} bei elixir={elixir} "
                            f"- ohne Anlass erst ab {config.MENSCH_FUELLEN_AB}")
                    elif (taktik.MENSCH_ARM == "mensch" and _pk == "elite_barbarians_evo"
                          and not _ernst and not taktik._eb_mehr()):
                        log(f"MENSCH: PROFI ZURUECKGEHALTEN {_pk} - Elitebarbaren nur zur Verteidigung")
                    else:
                        card_name = _pk
                        # Buildings stay on the rule position: the cannon stands where 80 % of strong players place it (8,21-22).
                        # The expert tile had moved it into the corner (1,22) live, a median shift of 8-9 tiles.
                        if (_pk not in SPELL_CARDS and _pk not in BUILDING_CARDS
                                and taktik.profi_kachel_erlaubt(_pk)):
                            _zeilen = config.PLACEMENT_ROW_RANGE
                            _spalten = config.PLACEMENT_COL_RANGE
                            profi_kachel = profi_rat.beste_kachel(
                                _pk, zulaessig=lambda c, r: _zeilen[0] <= r <= _zeilen[1]
                                and _spalten[0] <= c <= _spalten[1])
                            # Only a CONFIDENT advisor tile replaces the rule: half of the adopted tiles were below 10 % and moved the card 8 tiles
                            # away in the median.
                            _kachel_ab = (profi_kachel_ab_billig
                                          if _pk in getattr(config, "PROFI_KACHEL_BILLIG", ())
                                          else config.PROFI_KACHEL_AB)
                            if profi_kachel is not None and profi_kachel[2] < _kachel_ab:
                                profi_kachel = None
                        log(f"PROFI {card_name} bei elixir={elixir} ({profi_rat.kurz()}) "
                            f"- die Taktik hatte keine Meinung")

                # ONLY NOW the policy, as fallback, not as first instance.
                #
                # Before, it decided first and the tactics only ran when it said "skip". Measured: 16 % of all moves
                # bypassed every checked rule, from a net that is provably degenerate.
                #
                # The order is now reversed: the tactics decide, the policy fills the gaps. Only if its card is actually
                # played does it go into training. With an active expert advisor the old policy stays out.
                if card_name is None and policy_karte is not None and not profi_fuellt and not plan_wartet:
                    if policy_karte not in affordable:
                        pass  # e.g. just moved up (refill lock)
                    elif not taktik.policy_darf(policy_karte):
                        # The tactics wait deliberately: no hog, no cannon, no spell from the policy (see taktik.policy_darf).
                        pass
                    elif (taktik.MENSCH_ARM == "mensch" and elixir < config.MENSCH_FUELLEN_AB
                          and not (taktik.bedrohungen(game_state) if game_state is not None else [])):
                        pass    # Versuch "Mensch": ohne Anlass nichts verkleckern
                    elif not is_spell_worth_playing(policy_karte, game_state):
                        log(f"ZAUBER ZURUECKGEHALTEN {policy_karte} elixir={elixir} "
                            f"(zu wenig Ziele/kein sterbender Turm)")
                    elif not is_building_worth_playing(policy_karte, game_state):
                        log(f"GEBAEUDE ZURUECKGEHALTEN {policy_karte} elixir={elixir} "
                            f"(schon eins aktiv auf dem Feld)")
                    else:
                        card_name = policy_karte
                        log_probs.append(log_prob)
                        log(f"POLICY {card_name} bei elixir={elixir} "
                            f"(die Taktik hatte keine Meinung)")

                # FALLBACK: once a game starts, the bot must actually play.
                #
                # Everything above can come to nothing if the hand cards are not recognised: about every fifth hand contains an
                # 'unknown', and an unknown card counts as unaffordable, so it is never played. In the worst case the bot stands by for a
                # whole match although elixir is there.
                #
                # So: if nothing happened for more than a few seconds and there is enough elixir, play a slot BLIND. The card does not
                # need to be recognised; if in doubt the game rejects the move, and that costs nothing. Doing nothing costs the match.
                unbekannte = [i for i, n in enumerate(hand_names)
                              if n not in config.CARD_COSTS and i not in gesperrte_slots]
                # ONLY WITH UNRECOGNISED CARDS.
                #
                # The fallback exists so the bot does not stand by because recognition failed. With a FULLY recognised hand, holding back
                # is a deliberate decision of the tactics, and overriding it blindly breaks it.
                #
                # Seen: with a recognised hand and 7 elixir the fallback played a random slot while the tactics were waiting for elixir
                # for the push.
                if (card_name is None and not plan_wartet
                        and unbekannte
                        and elixir >= 6.0
                        and time.time() - letzter_zug > NOTNAGEL_SEKUNDEN
                        and taktik.blindzug_erlaubt(plays_this_match, elixir)):
                    blind_slot = random.choice(unbekannte or range(len(hand_names)))
                    # Never into the corner again, see taktik.BLINDZUG_KACHEL.
                    col, row = taktik.BLINDZUG_KACHEL
                    x, y = grid_to_pixel(col, row)
                    _methode = zugpruefung.methode_fuer(zug_nr, getattr(config, "ZUG_METHODE_VERSUCH", ()))
                    zug_nr += 1
                    controller.play_card(blind_slot, x, y, methode=_methode)
                    slot_frei_ab[blind_slot] = time.time() + zugpruefung.NACHRUECK_SPERRE_S
                    # Blind: cost unknown -> the cheapest assumption (1), so only a clearly missing move counts as wasted.
                    _pruefzug = {"t": time.time(), "e0": elixir, "kosten": 1.0, "karte": None,
                                 "slot": blind_slot, "methode": _methode}
                    plays_this_match += 1
                    letzter_zug = time.time()
                    log(f"NOTNAGEL: spiele Slot {blind_slot} blind auf ({col},{row}) bei elixir={elixir} "
                        f"(seit {NOTNAGEL_SEKUNDEN}s nichts gespielt, Hand={hand_names})")
                    # EVIDENCE: four blind moves with a completely unknown hand; no match was running, a question mark chest was being opened
                    # and counted as IN_GAME for a while (elixir bar read). Only the UNKNOWN images were saved, not the ones wrongly read as a
                    # match. Without exactly this image recognition cannot be sharpened safely (the VS loading screen shows an elixir bar
                    # too).
                    if blind_gesichert < 40 and all(n not in config.CARD_COSTS for n in hand_names):
                        try:
                            _ordner_b = os.path.join("data", "raw_frames", "blindzug")
                            os.makedirs(_ordner_b, exist_ok=True)
                            cv2.imwrite(os.path.join(_ordner_b, f"{_konto}_{time.strftime('%Y%m%d_%H%M%S')}"
                                        f"_e{elixir}.jpg"), frame)
                            blind_gesichert += 1
                        except Exception:  # noqa: BLE001 -- evidence only
                            pass
                    reasoning = (
                        f"Seit {NOTNAGEL_SEKUNDEN}s kein Zug moeglich, weil keine Handkarte "
                        f"erkannt wurde ({hand_names}). Bei {elixir} Elixir ist Nichtstun teurer "
                        f"als ein blinder Versuch - Slot {blind_slot} gespielt."
                    )
                    slot = blind_slot
                    card_name = None
                elif card_name is None:
                    reasoning = (
                        f"Leistbare Karten: {affordable or 'keine'} -- Policy hat 'skip' gewaehlt "
                        f"(Wahrscheinlichkeit {probs.get('skip', 0) * 100:.0f}%), oder ein Zauber wurde "
                        f"zurueckgehalten, weil er sich gerade nicht lohnt (zu wenig gebuendelte gegnerische "
                        f"Truppen und kein fast zerstoerter gegnerischer Turm in Reichweite)."
                    )
                    log(f"IDLE elixir={elixir} hand={hand_names}")
                    slot = None
                else:
                    slot = hand_names.index(card_name)
                    col, row = choose_placement(card_name, game_state, push_memory)
                    # troop chosen by the expert advisor: onto the expert tile (only in the safe placement area, see fallback above)
                    if profi_kachel is not None:
                        log(f"PROFI-KACHEL {card_name}: ({profi_kachel[0]},{profi_kachel[1]}) "
                            f"p={profi_kachel[2]:.2f} statt Regel ({col},{row})")
                        col, row = profi_kachel[0], profi_kachel[1]
                    # PUSH PLAN: all steps on the hog tile (golem in front, companions behind)
                    if plan_kachel is not None:
                        col, row = plan_kachel
                    x, y = grid_to_pixel(col, row)
                    _methode = zugpruefung.methode_fuer(zug_nr, getattr(config, "ZUG_METHODE_VERSUCH", ()))
                    zug_nr += 1
                    controller.play_card(slot, x, y, methode=_methode)
                    if 0 <= slot < len(slot_frei_ab):
                        slot_frei_ab[slot] = time.time() + zugpruefung.NACHRUECK_SPERRE_S
                    _pruefzug = {"t": time.time(), "e0": elixir,
                                 "kosten": float(config.CARD_COSTS.get(card_name, 1)),
                                 "karte": card_name, "slot": slot, "methode": _methode}
                    plays_this_match += 1
                    letzter_zug = time.time()
                    if profi is not None:
                        profi.eigener_zug(card_name, col, row)
                    # The queue moves up: this slot gets the card played four moves ago.
                    kartenzyklus.gespielt(card_name, slot)
                    # own bookkeeping of placed buildings, more reliable than recognition (see is_building_worth_playing)
                    if card_name in BUILDING_CARDS:
                        merke_gebaeude(card_name)
                    # Bookkeeping for push and counter push.
                    #
                    # If something was approaching at this moment, the move was a defence, and the counter push follows: the own
                    # defenders still stand, the opponent has spent elixir.
                    #
                    # Determined via taktik.bedrohungen() instead of the tactics' reason, because the card can also come from
                    # the policy or the elixir emergency brake; the field situation applies in all three cases.
                    _gefahr = taktik.bedrohungen(game_state)
                    war_verteidigung = bool(_gefahr)
                    # Was it a heavy tank push? Then the counter attack belongs in the other lane (see PushMemory.konter_spur).
                    _gegen_tank = any(
                        taktik.info(d.label).role in ("tank", "win_condition")
                        or taktik.info(d.label).threat >= 4
                        for d in _gefahr
                    )
                    # report only AFTER the threat question, otherwise the own move would remove itself from the rating
                    taktik.merke_eigenen_zug(card_name, x, y)
                    push_memory.record(
                        col,
                        row=row,
                        verteidigung=war_verteidigung,
                        # ONLY real leaders open a push.
                        #
                        # Observed:
                        #
                        #     9 s  cycling with archer
                        #    12 s  "push running in lane left -> musketeer follows up"
                        #
                        # The archer was a CYCLE card, played to turn the hand. It was still booked as push leader, and three seconds later the
                        # bot "followed up" with a musketeer. Seven elixir for a push that never existed.
                        #
                        # Only a card that can lead a push opens one: win condition, tank, mini tank.
                        fuehrt_push=(card_name not in SPELL_CARDS
                                     and card_name not in BUILDING_CARDS
                                     and taktik.kann_push_fuehren(card_name)),
                        gegen_tank=_gegen_tank,
                        karte=card_name,
                    )
                    placement_note = (
                        "regelbasiert per Truppen-/Turm-Erkennung (Verteidigung/Zielwahl)"
                        if game_state is not None else "zufaellig (kein Truppen-Detector aktiv)"
                    )
                    reasoning = (
                        f"Unter den leistbaren Karten {affordable} hat die Policy '{card_name}' "
                        f"per Sampling gewaehlt (Wahrscheinlichkeit {probs.get(card_name, 0) * 100:.0f}%). "
                        f"Platzierung: {placement_note}. Gewichte kommen aus "
                        f"{episode} bisher trainierten Matches."
                    )
                    # Log tile and pixel. Without them there is no way to check afterwards WHERE the bot placed, which is exactly the
                    # question when attacks never reach the tower.
                    # hog= says in how many moves the win condition is back in hand (0 = now). Logged so it can be measured whether the cycle
                    # is right.
                    hog_ab = kartenzyklus.zuege_bis("hog_rider")
                    # ziel=: WHERE did the most dangerous threat stand at placement? Without it there was no way to check whether the defence
                    # against the prince comes too deep or the prince was already at the tower.
                    try:
                        from .placement import _to_grid as _kachel_von
                        _gefahr = taktik.bedrohungen(game_state) if game_state else []
                        _haupt = max(_gefahr, key=lambda d: taktik.info(d.label).threat) if _gefahr else None
                        _ziel = (f"{_haupt.label}@{_kachel_von(*_haupt.center)}".replace(" ", "")
                                 if _haupt is not None else "-")
                    except Exception:  # noqa: BLE001 -- logging only
                        _ziel = "?"
                    # zb=: what the spell really hits at this tile, see placement.zauber_bilanz.
                    # sp=: how many heavy enemy units are building a push in HIS half right now? Basis for measuring P7 (cycling during a push
                    # build-up).
                    try:
                        _sp = len(taktik.schwerer_push_im_aufbau(game_state)) if game_state else 0
                    except Exception:  # noqa: BLE001 -- logging only
                        _sp = -1
                    _zb = ""
                    if card_name in ("zap", "fireball", "the_log", "arrows"):
                        try:
                            from .placement import zauber_bilanz as _zauber_bilanz
                            _zb = f" zb={_zauber_bilanz(card_name, (col, row), game_state)}"
                        except Exception:  # noqa: BLE001 -- logging only
                            _zb = " zb=?"
                    log(f"PLAY #{plays_this_match} {card_name} slot={slot} "
                        f"elixir={elixir} kachel=({col},{row}) px=({x},{y}) "
                        f"hog={hog_ab if hog_ab is not None else '?'} "
                        f"stand={taktik.kronenstand(game_state) if game_state else '?'} "
                        f"zyk={kartenzyklus.gefuellt}/{kartenzyklus.guete():.2f} ziel={_ziel}{_zb} sp={_sp}"
                        # What would the expert have played here? For comparing tactics vs. expert in the next evaluation.
                        f" profi={profi_rat.kurz() if profi_rat is not None else '-'}")
                    # WITH BOARD STATE.
                    #
                    # Until here only time, elixir, hand and card were logged. That allows counting WHAT was played but never answering
                    # whether it was right; the situation is missing. Concretely: how often the win condition walks into an enemy building
                    # could not be reconstructed from months of logs.
                    _gebaeude = gegnerische_gebaeude(game_state) if game_state else []
                    logfile.write(json.dumps({
                        "timestamp": time.time(), "episode": episode, "elixir": elixir,
                        "hand": hand_names, "card": card_name,
                        "kachel": [col, row],
                        "hog_abstand": kartenzyklus.zuege_bis("hog_rider"),
                        "bedrohungen": len(taktik.bedrohungen(game_state)) if game_state else 0,
                        "gegner_gebaeude": [d.label for d in _gebaeude],
                        "gegner_elixir": (enemy_status or {}).get("elixir_estimate"),
                        "turm_hp": dict(game_state.tower_hp) if game_state else {},
                        # Whether real side assignment via health bars worked (see seiten.py). SEVERAL RULES DEPEND ON IT and do
                        # nothing otherwise, among them the zap on the tower while the hog is there.
                        "seiten_bekannt": bool(getattr(game_state, "seiten_bekannt", False)),
                        "eigene_am_feld": len(getattr(game_state, "eigene_einheiten", []) or []),
                        "gegner_am_feld": len(getattr(game_state, "gegner_einheiten", []) or []),
                    }) + "\n")
                    logfile.flush()
                    record_card_play(card_name)

                write_status(
                    frame, screen.value, elixir, hand, card_name, slot, probs, reasoning, plays_this_match,
                    game_state, tower_hp_absolute, enemy_status,
                )
                # instead of a fixed pause: wait longer while CPU or GPU are over the limit (see lastbremse.py)
                lastbremse.bremse(config.LOOP_INTERVAL_SECONDS, hoechstens=0.6)

            elif screen == Screen.POST_MATCH:
                _lage["im_match"] = False
                controller.schnell = False
                # IMPORTANT: this branch used to run on EVERY loop pass while detect_screen() kept returning POST_MATCH, not only once
                # per real match. If clear_post_match_rewards() did not tap the result screen away at once (extra reward screens, event
                # pop-ups, or a watchdog restart mid reward phase), the loop scored the same outcome several times as a NEW episode;
                # e.g. 88 counted "episodes" for only ~67 actually played matches, with a clear bias towards low-action phantom reads.
                # The match_scored gate makes sure scoring happens exactly ONCE per match (reset only at the next real IN_GAME entry, see
                # above).
                if not match_scored:
                    if werte_match(detect_match_outcome(frame), frame):
                        match_scored = True
                    elif not ungewertet_gesichert:
                        # EVIDENCE: one account reached the result screen four times in a row and nothing was scored ("VORHERIGER MATCH NIE
                        # GEWERTET"). Only scored images used to be saved; the unscored ones could not be checked.
                        try:
                            from . import ergebnisbilder as _eb
                            _eb.sichern(frame, instance, "UNGEWERTET_Ergebnisbildschirm")
                            log(f"ERGEBNIS NICHT LESBAR - Bild gesichert (Kronen {kronen_zaehlen(frame)})")
                        except Exception as exc:  # noqa: BLE001 -- evidence only
                            log(f"Ungewertetes Ergebnisbild nicht gesichert: {exc}")
                        ungewertet_gesichert = True
                else:
                    # Report where the bot is even without scoring. Before, only werte_match() wrote the status; if the match was already
                    # scored (or, as once for four days, never released), the control centre still showed "in_game" during the whole result
                    # screen.
                    empty_hand = [("-", 0.0)] * len(config.HAND_CARD_ROIS)
                    write_status(frame, screen.value, 0.0, empty_hand, None, None, {},
                                 "Ergebnisbildschirm, raeume auf...", 0)

                try:
                    _clan_wartet = clan_ablauf.etwas_zu_tun(_konto)
                except Exception:  # noqa: BLE001 -- when in doubt keep playing as before
                    _clan_wartet = False
                if _clan_wartet:
                    log("CLAN-AUFGABE faellig -> nach dem Match in die Lobby statt 'Erneut spielen'")
                cleared = clear_post_match_rewards(
                    controller, instance=instance,
                    zur_lobby=(_clan_wartet or os.path.exists(pause_pfad) or bool(_lage.get("krieg_serie"))
                               or getattr(config, "NUR_CLANKRIEG", False)),
                    krieg=bool(_lage.get("krieg_serie")))
                if cleared:
                    post_match_stuck_count = 0
                else:
                    post_match_stuck_count += 1
                    # IMPORTANT: a result screen ("Play again"/"O.K.") permanently did NOT react despite taps on the right coordinates;
                    # probably a focus/routing problem on app cloner profiles where the window renders but receives no touch events.
                    # clear_post_match_rewards() alone gives up after 6 s and "carries on", but the screen stays POST_MATCH; without
                    # escalation the loop would repeat that forever. After several failed back rounds (~24-30 s) take the same hard way as
                    # for UNKNOWN: app restart.
                    if post_match_stuck_count >= 4:
                        if RELAUNCH_ERLAUBT:
                            log(f"POST_MATCH seit {post_match_stuck_count} Versuchen nicht geklaert -> "
                                "erzwinge Spiel-Neustart")
                            controller.relaunch_app()
                            time.sleep(3.0)
                        else:
                            # No restart (see RELAUNCH_ERLAUBT): instead try the known button positions once more and keep running. If
                            # it stays stuck, it shows in the log and on the dashboard.
                            log(f"POST_MATCH seit {post_match_stuck_count} Versuchen nicht geklaert -> "
                                "tippe Knopfpositionen erneut (kein Neustart, siehe RELAUNCH_ERLAUBT)")
                            _knoepfe = ((config.REPLAY_BUTTON_POS, config.RESULT_OK_BUTTON_POS)
                                        + config.GENERIC_BOTTOM_OK_POSITIONS
                                        + (config.BATTLE_BUTTON_POS,))
                            if getattr(config, "NUR_CLANKRIEG", False):
                                # Neither "Play again" nor battle.
                                _knoepfe = tuple(p for p in _knoepfe if p not in
                                                 (config.REPLAY_BUTTON_POS, config.BATTLE_BUTTON_POS))
                            for pos in _knoepfe:
                                controller.tap(*pos)
                                time.sleep(0.4)
                        post_match_stuck_count = 0

            elif screen == Screen.VERBINDUNG_WEG:
                # "Connection lost! Please try to log in again!", see screen_state._ist_verbindungsdialog.
                #
                # Seen on two accounts at the same time, both mid match. The dialog was unknown and the bot pressed Back and the close X
                # for four minutes, but the dialog has only one button and both bounced off.
                #
                # The running match is lost, nothing to save there. What matters is getting back in quickly: every minute in the dialog
                # is a minute without play.
                log("VERBINDUNG_WEG erkannt -> tippe 'Anmeldung erneut versuchen'")
                empty_hand = [("-", 0.0)] * len(config.HAND_CARD_ROIS)
                write_status(frame, screen.value, 0.0, empty_hand, None, None, {},
                             "Verbindung unterbrochen, melde neu an...", 0)
                controller.tap(*VERBINDUNG_ERNEUT_POS)
                # The rebuild takes time; tapping again at once does nothing and risks hitting the following screen.
                time.sleep(3.0)

            elif screen == Screen.APP_HAENGT:
                # "App not responding", the Android system dialog.
                #
                # NOTHING IS TAPPED HERE, on purpose. The dialog has a "close app" button; closing the game is the one thing this bot must
                # never do.
                #
                # Waiting is right anyway: "not responding" means the app is busy for a moment, not broken. It usually recovers by
                # itself.
                # Only the dismiss cross is tapped, and only if it is proven pixel-exact (see screen_state.app_haengt_wegklicken: four
                # colour samples, two per button). If it is not found, wait.
                #
                # Dismissing means "keep waiting"; the app keeps running. The second button, "close app", is NEVER tapped.
                kreuz = app_haengt_wegklicken(frame)
                empty_hand = [("-", 0.0)] * len(config.HAND_CARD_ROIS)
                write_status(frame, screen.value, 0.0, empty_hand, None, None, {},
                             "Spiel reagiert nicht - klicke den Hinweis weg", 0)
                if kreuz is not None:
                    log(f"APP_HAENGT: 'App reagiert nicht' -> klicke das "
                        f"Kreuz bei {kreuz} weg (NICHT 'App schliessen')")
                    controller.tap(*kreuz)
                else:
                    log("APP_HAENGT: 'App reagiert nicht', aber das "
                        "Wegklick-Kreuz ist nicht sicher zu finden -> warte ab, "
                        "tippe NICHTS")
                time.sleep(3.0)

            elif screen == Screen.EXIT_DIALOG:
                # IMPORTANT: the generic UNKNOWN escalation (Back, then blind tap on battle) needed 40-60+ seconds live to get out of this
                # exit dialog by chance: the dialog ignores Back, and the blind tap lies below the dialog. Tap "Cancel" directly (see
                # screen_state.EXIT_DIALOG_CANCEL_POINT), NEVER "O.K.", which would really close the game.
                log("EXIT_DIALOG erkannt ('Spiel beenden?') -> tippe gezielt auf Abbr.")
                empty_hand = [("-", 0.0)] * len(config.HAND_CARD_ROIS)
                write_status(frame, screen.value, 0.0, empty_hand, None, None, {}, "Beenden-Dialog erkannt, breche ab...", 0)
                controller.tap(*EXIT_DIALOG_CANCEL_POINT)
                time.sleep(0.5)
                # An account stood on the cards/decks tab for 39 min. detect_screen reads it as UNKNOWN -> Back -> exit dialog -> Cancel
                # -> UNKNOWN ... The UNKNOWN escalation counter restarted at 0 after every dialog (always only Back). If the dialog comes
                # back within 30 s we are on a main menu tab -> after cancelling, tap the battle tab of the bottom bar. Its position
                # depends on the selected tab (cards/shop selected: x 313, community/events selected: x 230, battle selected: both points
                # are on battle) -> alternate. Pure tab change, never confirms anything.
                _jetzt = time.time()
                exit_folge = exit_folge + 1 if _jetzt - exit_zuletzt < 30 else 1
                exit_zuletzt = _jetzt
                if exit_folge >= 2:
                    _ziel = (313, 905) if exit_folge % 2 == 0 else (230, 905)
                    log(f"EXIT_DIALOG zum {exit_folge}. Mal in Folge -> tippe Kampf-Reiter {_ziel}")
                    controller.tap(*_ziel)
                    time.sleep(1.0)

            elif screen == Screen.INFO_DIALOG:
                # Card info ("Rocket level 11"), arena overview, profile: all with a red close X top right. They used to be classed as
                # LOBBY or UNKNOWN: as LOBBY the bot tapped "battle" and hit something else in the dialog, often the next card info. That
                # is how all accounts once ended up stuck in the same loop at the same time.
                #
                # Tap the X, then for safety the two measured O.K. heights; some of these overlays only have an O.K. button at the bottom
                # and no X.
                log("INFO_DIALOG erkannt (Karteninfo/Arena/Profil) -> schliessen")
                empty_hand = [("-", 0.0)] * len(config.HAND_CARD_ROIS)
                write_status(frame, screen.value, 0.0, empty_hand, None, None, {},
                             "Info-Overlay erkannt, schliesse es...", 0)
                controller.tap(*(info_dialog_x(frame) or INFO_DIALOG_CLOSE_POS))
                time.sleep(0.5)
                for ok_pos in config.GENERIC_BOTTOM_OK_POSITIONS:
                    controller.tap(*ok_pos)
                    time.sleep(0.4)

            else:
                empty_hand = [("-", 0.0)] * len(config.HAND_CARD_ROIS)
                write_status(frame, screen.value, 0.0, empty_hand, None, None, {}, "Unbekannter Screen, warte/versuche Rueckkehr...", 0)

                # SAVE THE RESULT FIRST, THEN CLEAN UP.
                #
                # 36 % of all matches were never scored. The result screen is detected by the colour of the O.K. button; if a reward or
                # event overlay lies over it, that fails, the screen counts as UNKNOWN, and the clean-up taps below dismiss it before
                # anyone read it.
                #
                # For the policy that means: it learns nothing from every third game. Crowns are only shown on the result screen, so a
                # clear difference is reliable even without the button check.
                # Condition adjusted: this used to be `log_probs`. Since the policy only decides as a fallback this list stays empty in
                # many matches; crown scoring would have failed exactly where it is needed.
                #
                # What matters is whether a match was played at all, and the number of placed cards says that.
                # Not during the end animation right after the match: crown scoring there almost always gave WIN while trophies dropped.
                # See Matchgrenze.kronenwertung_erlaubt.
                if (not match_scored and plays_this_match > 0
                        and matchgrenze.kronenwertung_erlaubt(time.time(), IM_MATCH_GEDULD)):
                    if werte_match(ergebnis_aus_kronen(frame), frame, "nur Kronen"):
                        match_scored = True

                # VS SCREEN: shows the real trophies before every match, more reliable than the lobby number. Read once, and do not
                # escalate while it shows (no Back key).
                if pokal_leser.ist_vs_bildschirm(frame):
                    if not vs_gelesen:
                        vs_gelesen = True
                        try:
                            _eigen, _gegner = pokal_leser.lies_vs(frame)
                            if _eigen is not None:
                                pokal_leser.speichern(_konto, _eigen)
                                log(f"POKALE {_eigen} (VS-Bildschirm, Gegner {_gegner})")
                        except Exception as exc:  # noqa: BLE001 -- reine Anzeige
                            log(f"VS-Bildschirm nicht lesbar: {exc}")
                    time.sleep(0.3)
                    continue

                # OPPONENT SEARCH: in war it takes minutes. Do not escalate; Back/X never help here. After 5 minutes the normal handling
                # applies again.
                try:
                    _suche = clan_ablauf.ist_gegnersuche(frame)
                except Exception:  # noqa: BLE001
                    _suche = False
                if _suche:
                    if _lage.get("gegnersuche_seit") is None:
                        _lage["gegnersuche_seit"] = time.time()
                        log("GEGNERSUCHE laeuft - warte")
                    if time.time() - _lage["gegnersuche_seit"] < 300:
                        unknown_since = None
                        time.sleep(1.0)
                        continue
                else:
                    _lage["gegnersuche_seit"] = None

                # WAR MAP AFTER A WAR GAME: start the next deck right away. If all four are done or something goes wrong,
                # kriegsspiel_starten releases the play right and leads to the lobby.
                if _lage.get("krieg_serie") and not _lage.get("im_krieg"):
                    try:
                        _auf_karte = clan_ablauf.ist_kriegsbildschirm(frame)
                    except Exception:  # noqa: BLE001
                        _auf_karte = False
                    if _auf_karte:
                        try:
                            _deck = clan_ablauf.weiteres_kriegsspiel(controller, _konto, log)
                        except Exception as exc:  # noqa: BLE001
                            log(f"CLANKRIEG: naechstes Kriegsspiel fehlgeschlagen: {exc}")
                            _deck = None
                        if _deck:
                            _lage["im_krieg"] = True
                            _kriegsdeck_setzen(_deck)
                        else:
                            _krieg_serie_beenden("kein weiteres Deck gestartet")
                            clan_ablauf.zurueck_zur_lobby(controller, log)
                        unknown_since = None
                        continue

                # CLAN MENU: community, chat or card selection, e.g. after a restart in the middle of the request flow. The Back key only
                # opens the exit dialog there; the way back is via the battle tab.
                try:
                    _im_clan = clan_ablauf.ist_clan_menue(frame)
                except Exception:  # noqa: BLE001
                    _im_clan = False
                if _im_clan:
                    log("CLAN-MENUE erkannt -> zurueck in die Lobby ueber den Kampf-Reiter")
                    clan_ablauf.zurueck_zur_lobby(controller, log)
                    unknown_since = None
                    continue

                # LUCKY CHEST: open chests and rewards with fast taps. It used to spend ~60 s pressing Back/X on the chest after a war
                # game. Now tap the chest at a 0.25 s pace, then 3 s more (reveal cards, "tap to open").
                _truhe = truhe.ist_glueckstruhe(frame)
                if _truhe or (_lage.get("truhe_seit") and time.time() - _lage.get("truhe_zuletzt", 0) < 3.0
                              and _lage.get("truhe_tipps", 0) < 80):
                    if not _lage.get("truhe_seit"):
                        _lage.update(truhe_seit=time.time(), truhe_tipps=0)
                        log("GLUECKSTRUHE -> tippe schnell, bis sie offen ist")
                    if _truhe:
                        _lage["truhe_zuletzt"] = time.time()
                    controller.tap(*truhe.TIPP)
                    _lage["truhe_tipps"] = _lage.get("truhe_tipps", 0) + 1
                    unknown_since = None
                    time.sleep(truhe.TIPP_ABSTAND_S)
                    continue
                if _lage.get("truhe_seit"):
                    log(f"GLUECKSTRUHE erledigt nach {time.time() - _lage['truhe_seit']:.1f}s "
                        f"({_lage.get('truhe_tipps', 0)} Tipps)")
                    _lage["truhe_seit"] = None

                if unknown_since is None:
                    unknown_since = time.time()
                    unknown_recovery_attempts = 0
                elif (time.time() - unknown_since > UNKNOWN_TIMEOUT_SECONDS
                      # Do not tap right after leaving a match. Seen in the log: IN_GAME -> unknown, Back after 1.5 s, tap top right after 3 s,
                      # and a second later it was IN_GAME again. That was recognition flicker, not a stuck menu. Tapping blindly mid match is
                      # never needed: real in-match dialogs (connection lost, app not responding) have their own, checked handling.
                      and (weg_ueber_ende
                           or time.time() - zuletzt_im_match > IM_MATCH_GEDULD)):
                    # IMPORTANT: from here (~30 s of failed tap/Back) the game is assumed to be no longer in the foreground/closed; tapping
                    # battle and Back structurally CANNOT fix that when the app is closed (see the relaunch_app() docstring: that once kept the
                    # bot circling uselessly for 9+ hours). App restart via ADB as hard escalation, then keep trying tap/Back in case it still
                    # is the actual in-game screen.
                    # IMPORTANT: NO app restarts by default. The user opens the games and wants to keep track of which account runs; a bot
                    # that restarts apps on its own breaks that. The bot only works with taps and Back on what is there; if it gets stuck it
                    # reports and waits instead of touching the app.
                    if RELAUNCH_ERLAUBT and unknown_recovery_attempts >= 20 and unknown_recovery_attempts % 10 == 0:
                        log(f"UNKNOWN screen seit {unknown_recovery_attempts * UNKNOWN_TIMEOUT_SECONDS:.0f}s -> "
                            "erzwinge Spiel-Neustart (App vermutlich nicht mehr im Vordergrund)")
                        controller.relaunch_app()
                        # IMPORTANT: this used to be 3 seconds. After a cold start the game needs 20-40 s to the lobby and shows a loading
                        # screen meanwhile, which detect_screen reads as UNKNOWN. The counter kept running, so after ten more attempts the next
                        # restart was due, mid loading. That was the observed loop: 159 UNKNOWN reports and 14 forced restarts for eight match
                        # entries, because the bot kept aborting its own loading. Now: wait long enough AND reset the counter so escalation starts
                        # from scratch after the restart instead of striking again at once.
                        time.sleep(35.0)
                        unknown_recovery_attempts = 0
                        unknown_since = time.time()
                        continue
                    # IMPORTANT: the Back key MUST be tried first, not the tap. By Android convention Back is always safe; it only cancels
                    # dialogs, never confirms them.
                    #
                    # IMPORTANT: the bot hung in "QUEUE match=N" for over an hour because a trophy road/reward path overlay with an "O.K."
                    # button NEAR THE BOTTOM EDGE opened (probably triggered by repeated battle taps); neither Back nor the battle tap
                    # (270,750, too high) ever solved it. So THREE alternating escalation levels instead of two: Back, then a lower generic
                    # "O.K." tap (for exactly such bottom-anchored overlays), only then the battle tap.
                    # REBUILD: the most expensive standstill so far.
                    #
                    # One account stood in the "choose decoration" screen, another in its own player profile. Both spent THREE AND A HALF HOURS
                    # there without playing a single card (the history log shows the same card count eight times in a row).
                    #
                    # Cause was the condition `last_known_screen is not Screen.LOBBY` on the Back key. The path: lobby -> battle tap misses ->
                    # a menu opens -> detect_screen reads UNKNOWN. `last_known_screen` is LOBBY at that moment, so Back was NEVER pressed; the
                    # bot only tapped. And in this game tapping is the one thing that never closes a menu but opens the next.
                    #
                    # The original reasoning was right: Back from the lobby opens the exit dialog. But that is no problem; the EXIT_DIALOG
                    # branch above cancels it. A dialog dismissed in the next pass costs two seconds. Three and a half hours of standstill
                    # cost trophies.
                    #
                    # So Back is ALWAYS pressed, and the blind tap on the battle button is gone completely: it brought the bot into these
                    # menus in the first place. The rotation is Back -> bottom "O.K." -> Back -> close X.
                    elif unknown_recovery_attempts % 2 == 0:
                        log("UNKNOWN screen zu lange -> druecke Zurueck-Taste")
                        # EVIDENCE: an account hung in an unknown screen for two minutes, the card bar covered by a magenta banner. Without a full
                        # frame the screen cannot be learned.
                        try:
                            if unbekannt_vollbild_gesichert < 60:
                                _ordner_u = os.path.join("data", "raw_frames", "unbekannte_bildschirme")
                                os.makedirs(_ordner_u, exist_ok=True)
                                cv2.imwrite(os.path.join(_ordner_u, f"{_konto}_{time.strftime('%Y%m%d_%H%M%S')}.jpg"), frame)
                                unbekannt_vollbild_gesichert += 1
                        except Exception:  # noqa: BLE001 -- evidence only
                            pass
                        controller.press_back()
                    else:
                        # THE BLIND O.K. TAPS ARE GONE.
                        #
                        # They closed the game. The sequence in the log:
                        #
                        #   tap the known O.K. positions
                        #   press Back
                        #   ...       game gone
                        #
                        # Back on the main screen opens the exit dialog. The next step of the rotation was a blind tap on the lower O.K.
                        # positions, and that CONFIRMS it.
                        #
                        # That was a regression: the original version spared the Back key from the lobby for exactly this reason. The lock was
                        # removed because it caused a three and a half hour standstill elsewhere, overlooking what it protected against.
                        #
                        # The rule is clear and takes priority: the game must NEVER be closed.
                        #
                        # Only actions remain that can CLOSE something and confirm nothing: the Back key and the red X top right. If the bot gets
                        # stuck on an overlay with only an O.K. button, supervision steps in after six minutes. Hanging can be fixed, a closed game
                        # cannot.
                        log("UNKNOWN screen zu lange -> tippe das Schliess-X oben rechts")
                        controller.tap(*(info_dialog_x(frame) or INFO_DIALOG_CLOSE_POS))
                    unknown_recovery_attempts += 1
                    unknown_since = time.time()
                else:
                    log("UNKNOWN screen, warte...")
                time.sleep(0.4)
                continue

            unknown_since = None

    log(f"ENDE Lern-Loop. {episode} Matches trainiert.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=float, default=1.0)
    parser.add_argument("--serial", type=str, default=config.ADB_SERIAL, help="ADB-Geraet fuer diesen Account (siehe adb devices).")
    parser.add_argument("--instance", type=str, default="", help='Dashboard-Datei-Suffix, z.B. "_2" fuer das zweite Konto.')
    parser.add_argument(
        "--slow-capture", action="store_true",
        help="Erzwingt reinen ADB-Screenshot statt MuMu-IPC/Fenster-Capture -- noetig fuer jeden Account "
             "ausser dem primaeren (die schnellen Pfade sind auf genau EIN Geraet/Fenster kalibriert).",
    )
    parser.add_argument(
        "--display-id", type=str, default=None,
        help="Virtuelle Display-ID fuer Mehrfach-Profil-Geraete (App-Kloner, siehe config.ACCOUNT_2/3_DISPLAY_ID).",
    )
    parser.add_argument(
        "--android-user-id", type=str, default=None,
        help="Android-Nutzerprofil-ID fuer denselben Fall (aus der Account-Liste).",
    )
    args = parser.parse_args()
    run(
        args.hours, serial=args.serial, instance=args.instance, use_fast_capture=not args.slow_capture,
        display_id=args.display_id, android_user_id=args.android_user_id,
    )
