"""Live view: the current frame with detection overlays (hand card boxes + confidence, elixir value) and
statistics that explain decisions (probabilities per card, win/loss history, card distribution).

learn.py writes a new image + status.json here at every step.
"""

from __future__ import annotations

import json
import os
import threading
import time

import cv2
import numpy as np

from . import config


def _atomic_imwrite(path: str, img: np.ndarray) -> None:
    """Write via a temp file + os.replace() instead of directly to the target. Otherwise write_status() (main loop)
    and the frame streamer thread write the same frame.jpg uncoordinated, and a browser request can get a broken,
    half (often black) image. os.replace() is atomic (Windows and POSIX), so the browser always sees the old or the
    new complete file.

    Falls back to a direct write on any error: cv2.imwrite() can fail silently on Windows now and then (e.g. a short
    lock by a real-time virus scan), which made os.replace() crash with FileNotFoundError and took the whole loop
    down. A missed frame is harmless, a process crash is not.
    """
    tmp_path = f"{path}.tmp.{threading.get_ident()}"
    try:
        ok = cv2.imwrite(tmp_path, img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            raise RuntimeError("cv2.imwrite gab False zurueck")
        os.replace(tmp_path, path)
    except Exception:  # noqa: BLE001 -- a missed frame must never crash the loop
        try:
            cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        except Exception:  # noqa: BLE001
            pass
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass


# Updated by write_status() at every decision and read by the frame streamer thread
# (start_frame_streamer), so the image can refresh much more often than the decision loop runs.
# Plain dict reads are safe enough under the GIL for this purely visual purpose (no locking).
_latest_annotation_args: dict = {
    "hand": [], "elixir": 0.0, "screen": "unknown", "chosen_slot": None,
    "own_troops": None, "enemy_troops": None, "own_towers": None, "enemy_towers": None,
}

DASHBOARD_DIR = "data/dashboard"
# Every learn.py instance runs as its own process, so module globals such as _latest_annotation_args do NOT
# collide between accounts. Files on disk would, so frame/status/session_stats get an optional `instance` suffix
# ("" for the first account, "_2" for the second). The policy checkpoint stays WITHOUT suffix on purpose, it is
# shared (see policy_net.py).
def _frame_path(instance: str = "") -> str:
    return os.path.join(DASHBOARD_DIR, f"frame{instance}.jpg")


def _status_path(instance: str = "") -> str:
    return os.path.join(DASHBOARD_DIR, f"status{instance}.json")


def _session_stats_path(instance: str = "") -> str:
    return os.path.join(DASHBOARD_DIR, f"session_stats{instance}.json")


# Backward-compatible names for the first account / single-instance use.
FRAME_PATH = _frame_path()
STATUS_PATH = _status_path()
SESSION_STATS_PATH = _session_stats_path()

_BOX_COLOR = (0, 220, 255)
_TEXT_COLOR = (255, 255, 255)


_OWN_COLOR = (255, 180, 0)  # blue-ish (BGR) for own units
_ENEMY_COLOR = (0, 60, 255)  # red-ish for enemy units
_TOWER_COLOR = (0, 215, 255)  # gold for towers


def draw_annotations(
    frame: np.ndarray,
    hand: list[tuple[str, float]],
    elixir: float,
    screen: str,
    chosen_slot: int | None,
    own_troops: list | None = None,
    enemy_troops: list | None = None,
    own_towers: list | None = None,
    enemy_towers: list | None = None,
) -> np.ndarray:
    """Draws detection boxes on a copy of the frame; this is the image shown in the dashboard. Hand cards always,
    troops/towers only when the KataCR detector is loaded (see learn.py).
    """
    annotated = frame.copy()

    for i, (roi, (name, conf)) in enumerate(zip(config.HAND_CARD_ROIS, hand)):
        x1, y1, x2, y2 = roi
        is_chosen = i == chosen_slot
        color = (0, 255, 120) if is_chosen else _BOX_COLOR
        thickness = 3 if is_chosen else 1
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
        label = f"{name} {conf:.2f}"
        cv2.putText(annotated, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

    ex1, ey1, ex2, ey2 = config.ELIXIR_BAR_ROI
    cv2.rectangle(annotated, (ex1, ey1), (ex2, ey2), (255, 0, 255), 1)
    cv2.putText(annotated, f"elixir={elixir}", (ex1, ey1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1, cv2.LINE_AA)

    def _draw_unit_boxes(dets, color):
        for det in dets or []:
            x1, y1, x2, y2 = int(det.x1), int(det.y1), int(det.x2), int(det.y2)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 1)
            cv2.putText(annotated, f"{det.label} {det.confidence:.2f}", (x1, max(10, y1 - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)

    _draw_unit_boxes(own_troops, _OWN_COLOR)
    _draw_unit_boxes(enemy_troops, _ENEMY_COLOR)
    _draw_unit_boxes(own_towers, _TOWER_COLOR)
    _draw_unit_boxes(enemy_towers, _TOWER_COLOR)

    cv2.rectangle(annotated, (0, 0), (150, 22), (0, 0, 0), -1)
    cv2.putText(annotated, f"screen={screen}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, _TEXT_COLOR, 1, cv2.LINE_AA)
    return annotated


def _load_session_stats(instance: str = "") -> dict:
    path = _session_stats_path(instance)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            stats = json.load(f)
            stats.setdefault("unclear_matches", 0)
            return stats
    return {"episode": 0, "wins": 0, "losses": 0, "unclear_matches": 0, "recent_outcomes": [], "card_mix": {}, "loss_history": []}


def record_match_result(won: bool, loss: float, episode: int, instance: str = "") -> dict:
    stats = _load_session_stats(instance)
    stats["episode"] = episode
    stats["wins"] += 1 if won else 0
    stats["losses"] += 0 if won else 1
    stats["recent_outcomes"] = (stats["recent_outcomes"] + [("S" if won else "N")])[-20:]
    stats["loss_history"] = (stats["loss_history"] + [round(loss, 4)])[-50:]
    os.makedirs(DASHBOARD_DIR, exist_ok=True)
    with open(_session_stats_path(instance), "w", encoding="utf-8") as f:
        json.dump(stats, f)
    return stats


def record_abandoned_match(instance: str = "") -> dict:
    """A match was started (IN_GAME detected) but never scored: the process ran into a new match start without ever
    seeing a result screen (stuck, app closed, restart in between, ...). This does NOT count as a loss (the real
    outcome is unknown), but it is counted visibly instead of vanishing. These invisible matches (about 40 % of
    all started matches in one analysis) are the main reason the win/loss statistics showed higher win rates than
    the real trophy movement: not misread crowns, but matches that never reach scoring (probably more often the
    hard/lost ones).
    """
    stats = _load_session_stats(instance)
    stats["unclear_matches"] = stats.get("unclear_matches", 0) + 1
    os.makedirs(DASHBOARD_DIR, exist_ok=True)
    with open(_session_stats_path(instance), "w", encoding="utf-8") as f:
        json.dump(stats, f)
    return stats


def record_card_play(card_name: str, instance: str = "") -> dict:
    stats = _load_session_stats(instance)
    stats["card_mix"][card_name] = stats["card_mix"].get(card_name, 0) + 1
    os.makedirs(DASHBOARD_DIR, exist_ok=True)
    with open(_session_stats_path(instance), "w", encoding="utf-8") as f:
        json.dump(stats, f)
    return stats


def write_status(
    frame: np.ndarray,
    screen: str,
    elixir: float,
    hand: list[tuple[str, float]],
    action_card: str | None,
    action_slot: int | None,
    action_probs: dict[str, float],
    reasoning: str,
    plays_this_match: int,
    game_state=None,
    tower_hp_absolute: dict[str, float] | None = None,
    enemy_status: dict | None = None,
    instance: str = "",
) -> None:
    os.makedirs(DASHBOARD_DIR, exist_ok=True)
    own_troops = game_state.own_troops if game_state else None
    enemy_troops = game_state.enemy_troops if game_state else None
    own_towers = game_state.own_towers if game_state else None
    enemy_towers = game_state.enemy_towers if game_state else None

    # Remember for the optional frame streamer (only relevant while start_frame_streamer runs). Also write the frame
    # HERE: without an active live video stream (default, see AdbController) a separate streamer thread would only be a
    # second, competing ADB screenshot request and slow the main loop down.
    _latest_annotation_args.update(
        hand=hand, elixir=elixir, screen=screen, chosen_slot=action_slot,
        own_troops=own_troops, enemy_troops=enemy_troops, own_towers=own_towers, enemy_towers=enemy_towers,
    )
    annotated = draw_annotations(
        frame, hand, elixir, screen, action_slot, own_troops, enemy_troops, own_towers, enemy_towers
    )
    _atomic_imwrite(_frame_path(instance), annotated)

    stats = _load_session_stats(instance)
    total_matches = stats["wins"] + stats["losses"]
    win_rate = stats["wins"] / total_matches if total_matches else 0.0

    status = {
        "timestamp": time.time(),
        "screen": screen,
        "elixir": elixir,
        "hand": [{"slot": i, "name": n, "confidence": round(c, 2)} for i, (n, c) in enumerate(hand)],
        "action": {"card": action_card, "slot": action_slot, "reasoning": reasoning},
        "action_probs": {k: round(v, 3) for k, v in sorted(action_probs.items(), key=lambda kv: -kv[1])},
        "plays_this_match": plays_this_match,
        "units": {
            "own_troops": [{"label": d.label, "confidence": round(d.confidence, 2)} for d in (own_troops or [])],
            "enemy_troops": [{"label": d.label, "confidence": round(d.confidence, 2)} for d in (enemy_troops or [])],
            "own_towers": [{"label": d.label, "confidence": round(d.confidence, 2)} for d in (own_towers or [])],
            "enemy_towers": [{"label": d.label, "confidence": round(d.confidence, 2)} for d in (enemy_towers or [])],
            "tower_hp": game_state.tower_hp if game_state else {},
            "tower_hp_absolute": tower_hp_absolute or {},
            "detector_active": game_state is not None,
        },
        "enemy": {
            "elixir_estimate": (enemy_status or {}).get("elixir_estimate"),
            "known_cards": (enemy_status or {}).get("known_cards", []),
            "likely_in_hand": (enemy_status or {}).get("likely_in_hand", []),
        },
        "session": {
            "episode": stats["episode"],
            "wins": stats["wins"],
            "losses": stats["losses"],
            "unclear_matches": stats.get("unclear_matches", 0),
            "win_rate": round(win_rate, 3),
            "recent_outcomes": stats["recent_outcomes"],
            "loss_history": stats["loss_history"],
        },
        "card_mix": stats["card_mix"],
    }
    with open(_status_path(instance), "w", encoding="utf-8") as f:
        json.dump(status, f)


def start_frame_streamer(get_frame, fps: float = 8.0, instance: str = "") -> threading.Thread:
    """Write frame.jpg independently of the decision loop in its own background thread, as often as possible (limited
    by `fps`).

    This used to take `controller` and call `controller.screenshot()` itself. With the native MuMu IPC capture
    (see mumu_ipc_capture.py) every screenshot() call is a real ~30 ms DLL call, and this thread competed with the
    main loop, which also calls screenshot() constantly. Competing capture calls from several threads block each
    other (dashboard image updated only every 1-2 s). Fix: like TowerHPReader, only read the last frame pulled by
    the main loop (`get_frame` callable) instead of capturing, which makes this thread independent of capture speed.
    """
    os.makedirs(DASHBOARD_DIR, exist_ok=True)
    interval = 1.0 / fps

    def _loop():
        while True:
            t0 = time.time()
            try:
                frame = get_frame()
                if frame is None:
                    time.sleep(0.05)
                    continue
                args = _latest_annotation_args
                annotated = draw_annotations(
                    frame, args["hand"], args["elixir"], args["screen"], args["chosen_slot"],
                    args["own_troops"], args["enemy_troops"], args["own_towers"], args["enemy_towers"],
                )
                _atomic_imwrite(_frame_path(instance), annotated)
            except Exception:
                pass
            elapsed = time.time() - t0
            # Draw less often under high system load (see lastbremse.py).
            # The image is only a display; it may stutter if the bot plays smoothly and the PC stays usable.
            from . import lastbremse
            lastbremse.bremse(max(0.0, interval - elapsed), hoechstens=1.0)

    thread = threading.Thread(target=_loop, daemon=True)
    thread.start()
    return thread
