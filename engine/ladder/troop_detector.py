"""Troop/tower detector based on the KataCR YOLO weights (github.com/wty-yy/KataCR, MIT licence). Detects
all 137 unit classes (troops, spells, towers, HP bars).

KataCR uses two specialised models internally (detector1/detector2, by object size) and combines their
output. We do the same simply here: run both, merge the results.

Setup: download the weights (see README) to config.KATACR_DETECTOR_PATHS. Without the files TroopDetector
raises a clear error instead of crashing cryptically.
"""

from __future__ import annotations

import os
import sys

import numpy as np

from . import config
from .detector import Detection
from .katacr_classes import tower_bar_unit_list, tower_unit_list

# The KataCR checkpoints are normal Ultralytics YOLO files, but the pickle references a few metadata
# objects from the KataCR source itself (e.g. custom trainer class in train_args); to unpickle, its source
# folder must be on sys.path, else ModuleNotFoundError. NONE of its heavy dependencies (JAX, PaddlePaddle)
# are needed; plain PyTorch/Ultralytics is enough.
_KATACR_SRC = os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "runtime"), "third_party", "KataCR")
if os.path.isdir(_KATACR_SRC) and _KATACR_SRC not in sys.path:
    sys.path.insert(0, _KATACR_SRC)

from ultralytics import YOLO  # noqa: E402 -- must be imported after the sys.path entry


class TroopDetector:
    def __init__(self, weight_paths: list[str] = config.KATACR_DETECTOR_PATHS, geraet: str | None = None):
        missing = [p for p in weight_paths if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(
                f"KataCR-Gewichte fehlen: {missing}. Erst herunterladen (siehe README, "
                f"Abschnitt 'Truppen-/Turmerkennung') und nach models/checkpoints/ legen."
            )
        # Set the device explicitly, otherwise ultralytics picks the GPU even when it has no memory left
        # (see config.DETECTOR_DEVICE).
        # `geraet` forces a device (CPU reserve) without a GPU probe, because exactly that probe hangs on an overloaded GPU.
        gewuenscht = geraet or getattr(config, 'DETECTOR_DEVICE', 'cpu')
        self.wunsch_geraet = gewuenscht
        self.models = [YOLO(p) for p in weight_paths]
        self.device = self._geraet_waehlen(gewuenscht)

    def _geraet_waehlen(self, gewuenscht: str) -> str:
        """Tries the requested device and falls back to the CPU otherwise.

        The GPU is about nineteen times faster (74 ms instead of 1400 ms), but shares memory with the emulator.
        If memory gets tight the bot must not just fail: playing blind is worse than playing slowly.
        """
        for geraet in (gewuenscht, "cpu"):
            try:
                for m in self.models:
                    m.to(geraet)
                if geraet != "cpu":
                    # Run one real inference. A plain .to() does not reserve memory for intermediate results yet; the error
                    # would otherwise come mid-game.
                    probe = np.zeros((config.FRAME_HEIGHT, config.FRAME_WIDTH, 3), np.uint8)
                    for m in self.models:
                        m.predict(probe, verbose=False, device=geraet)
                print(f"Truppen-Detector laeuft auf '{geraet}'.", flush=True)
                return geraet
            except Exception as fehler:  # noqa: BLE001
                if geraet == "cpu":
                    raise
                print(f"Detector auf '{geraet}' nicht moeglich ({str(fehler)[:90]}) "
                      f"- weiche auf die CPU aus.", flush=True)
        return "cpu"

    def auf_cpu_zurueckfallen(self) -> bool:
        """Switches to the CPU while running.

        Needed because GPU memory is tight: three detectors take about 1.1 GB next to the emulator. If the emulator
        needs more, detection fails mid-game, and the background thread catches every exception and keeps
        trying. The bot would be blind for good without any message.
        """
        if self.device == "cpu":
            return False
        try:
            for m in self.models:
                m.to("cpu")
            self.device = "cpu"
            print("Detector auf die CPU umgeschaltet (GPU nicht mehr nutzbar). "
                  "Langsamer, aber nicht blind.", flush=True)
            return True
        except Exception:  # noqa: BLE001
            return False

    def zurueck_auf_gpu(self) -> bool:
        """Counterpart to auf_cpu_zurueckfallen: after falling back because of overload, return to the desired device."""
        if self.device != "cpu" or self.wunsch_geraet == "cpu":
            return False
        try:
            for m in self.models:
                m.to(self.wunsch_geraet)
            self.device = self.wunsch_geraet
            return True
        except Exception:  # noqa: BLE001 -- then keep running on the CPU
            for m in self.models:
                m.to("cpu")
            self.device = "cpu"
            return False

    def detect(self, frame: np.ndarray, conf_threshold: float = config.TROOP_DETECTION_CONFIDENCE) -> list[Detection]:
        detections: list[Detection] = []
        for model in self.models:
            results = model.predict(frame, conf=conf_threshold, verbose=False,
                                    device=self.device)
            for result in results:
                names = result.names
                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    label = names[int(box.cls[0])]
                    if label.startswith("padding"):
                        continue  # internal unused classification slots, no real objects
                    confidence = float(box.conf[0])
                    detections.append(Detection(label, confidence, x1, y1, x2, y2))
        return _deduplicate(detections)


def _iou(a: Detection, b: Detection) -> float:
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = (a.x2 - a.x1) * (a.y2 - a.y1)
    area_b = (b.x2 - b.x1) * (b.y2 - b.y1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _deduplicate(detections: list[Detection], iou_threshold: float = 0.5) -> list[Detection]:
    """Both models can detect the same object: merge duplicates (same class, high overlap), keep the highest
    confidence.
    """
    detections = sorted(detections, key=lambda d: -d.confidence)
    kept: list[Detection] = []
    for det in detections:
        if not any(det.label == k.label and _iou(det, k) > iou_threshold for k in kept):
            kept.append(det)
    return kept


def split_by_category(detections: list[Detection]) -> tuple[list[Detection], list[Detection]]:
    """Separates towers from everything else (troops/spells)."""
    towers = [d for d in detections if d.label in tower_unit_list]
    others = [d for d in detections if d.label not in tower_unit_list]
    return towers, others


# How much of the bar box's left edge the level badge takes. Measured on enlarged bar crops: the yellow
# box with the level number is always on the left and about a fifth of the box wide.
_ABZEICHEN_ANTEIL = 0.22


def _bar_fill_ratio(frame: np.ndarray, det: Detection) -> float | None:
    """Fill level of a tower health bar, 0.0 to 1.0.

    Counting the share of strongly coloured pixels in the whole box (frame, level badge and background included)
    never reached 1.0 for an undamaged tower (0.42 to 0.85 depending on the box). Those numbers measured
    "how colourful is this crop", not health, and rules built on them could not work (lane choice by weaker
    tower, finishing a tower under 25 %, spell on a dying tower under 15 %).

    NOW it measures how far the bar colour reaches to the RIGHT, which is how the bar empties. Two details:

      * The level badge on the left is not part of the bar and is cut off.
      * The HP value is a white number ON the bar and leaves gaps. So the position of the last coloured column
        counts, not the share of coloured columns.

    Re-measured on the same frames: full towers now reach 0.95 to 1.00.
    """
    import cv2

    x1, y1, x2, y2 = max(0, int(det.x1)), max(0, int(det.y1)), int(det.x2), int(det.y2)
    if x2 <= x1 or y2 <= y1:
        return None
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0 or crop.shape[1] < 10:
        return None

    crop = crop[:, int(crop.shape[1] * _ABZEICHEN_ANTEIL):]
    if crop.shape[1] < 6:
        return None

    hoehe = crop.shape[0]
    band = crop[max(0, hoehe // 2 - 3): hoehe // 2 + 4, :]
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    kraeftig = (s > 90) & (v > 80)
    blau = (h > 95) & (h < 135) & kraeftig
    rot = ((h < 12) | (h > 168)) & kraeftig

    gefuellt = (blau | rot).mean(axis=0) > 0.35
    treffer = np.nonzero(gefuellt)[0]
    if treffer.size == 0:
        return 0.0
    return float((treffer[-1] + 1) / len(gefuellt))


# EXPERIMENT: TOWER BAR BY BRIGHTNESS (config.TURM_BALKEN_VERSUCH).
#
# _bar_fill_ratio above read damaged towers almost always as FULL. The EMPTY part of the bar is dark blue/red
# (saturation ~140, value ~100) and thus "strong" enough; the HP number also sits bright over the middle of the
# bar. Checked on live frames (HP numbers checked by eye):
#     own tower 11 HP           old 0.97   bright 0.00
#     enemy tower 212 HP        old 0.97   bright 0.08
#     own tower 376 / 2184      old 0.97   bright 0.15
#     own tower 1094 / 2534     old 0.98   bright 0.38
# Mean error on 16 bars with known number: old 0.205, bright 0.036.
# Filled is only what is BRIGHT and SATURATED (the fill level); the number is pale, the empty rest dark. Measured
# over the full bar height, because the fill stays visible at the top for own towers and at the bottom for enemy ones.
BALKEN_ARM = "alt"
_BALKEN_S_MIN = 130
_BALKEN_V_MIN = 150


def _bar_fill_ratio_hell(frame: np.ndarray, det: Detection) -> float | None:
    import cv2

    x1, y1, x2, y2 = max(0, int(det.x1)), max(0, int(det.y1)), int(det.x2), int(det.y2)
    if x2 <= x1 or y2 <= y1:
        return None
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0 or crop.shape[1] < 10:
        return None
    crop = crop[:, int(crop.shape[1] * _ABZEICHEN_ANTEIL):]
    if crop.shape[1] < 6:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0].astype(int)
    s = hsv[:, :, 1].astype(int)
    v = hsv[:, :, 2].astype(int)
    farbton = ((h > 90) & (h < 125)) | (h < 10) | (h > 165)
    balken = farbton & (s > 90) & (v > 70)  # light or dark
    voll = farbton & (s > _BALKEN_S_MIN) & (v > _BALKEN_V_MIN)  # fill level only
    spalten_balken = np.nonzero(balken.sum(axis=0) >= 2)[0]
    spalten_voll = np.nonzero(voll.sum(axis=0) >= 2)[0]
    if spalten_balken.size == 0:
        return None
    if spalten_voll.size == 0:
        return 0.0
    start = spalten_balken[0]
    breite = max(1, spalten_balken[-1] + 1 - start)
    return float(min(1.0, max(0.0, (spalten_voll[-1] + 1 - start) / breite)))


def _nearest_tower_slot(x: float, y: float) -> str:
    best_slot, best_dist = None, float("inf")
    for slot, (sx, sy) in config.TOWER_SLOTS.items():
        dist = (x - sx) ** 2 + (y - sy) ** 2
        if dist < best_dist:
            best_dist, best_slot = dist, slot
    return best_slot


class TowerTracker:
    """Tracks all 6 towers (3 own, 3 enemy) persistently over a match: fixed position slots instead of raw
    per-frame detections. If a tower's HP bar is missing for several frames in a row, the tower counts as
    destroyed (0 %) instead of just vanishing from the display. Call reset() at every new match.
    """

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.hp: dict[str, float] = dict.fromkeys(config.TOWER_SLOTS, 1.0)
        self._missed_frames: dict[str, int] = dict.fromkeys(config.TOWER_SLOTS, 0)
        # last actually READ bar level per tower (see update)
        self._letzter_balken: dict[str, float] = dict.fromkeys(config.TOWER_SLOTS, 1.0)
        # Arm "hell": median of the last three readings per tower, so a single covered reading does not count as
        # a crash.
        self._lesungen: dict[str, list[float]] = {slot: [] for slot in config.TOWER_SLOTS}

    def update(self, frame: np.ndarray, detections: list[Detection]) -> dict[str, float]:
        # Important: a tower counts as destroyed only if NEITHER its HP bar NOR the tower body is detected. The bar
        # (especially on the king tower, often covered by level number/crown) is missing in single frames far more
        # often than the body; looking only at the bar reported full, intact towers as 0 %.
        present_this_frame: set[str] = set()

        for det in detections:
            if det.label in tower_unit_list:
                cx, cy = det.center
                present_this_frame.add(_nearest_tower_slot(cx, cy))

        for det in detections:
            if det.label not in tower_bar_unit_list:
                continue
            cx, cy = det.center
            slot = _nearest_tower_slot(cx, cy)
            if BALKEN_ARM == "hell":
                fill = _bar_fill_ratio_hell(frame, det)
                if fill is not None and fill > 0.02:
                    lesungen = self._lesungen[slot]
                    lesungen.append(fill)
                    del lesungen[:-3]
                    fill = sorted(lesungen)[len(lesungen) // 2]
            else:
                fill = _bar_fill_ratio(frame, det)
            # A BAR READ AS EMPTY IS NOT A DEAD TOWER.
            #
            # _bar_fill_ratio returns 0.0 as soon as no strongly blue/red column is in the crop, also when a unit stands in
            # front or the box slipped. Seen live: the own right tower jumped from 1.0 to 0.0 20 s after match start and the
            # bot thought it was behind, bypassing the rule for vanished bars (config.TOWER_TOT_NUR_UNTER).
            #
            # So the same rule applies here: read as empty only counts if the tower was already low. Otherwise the value is
            # dropped and the bar does not count as "seen".
            if (fill is not None and fill <= 0.02
                    and self._letzter_balken[slot] > config.TOWER_TOT_NUR_UNTER):
                continue
            present_this_frame.add(slot)
            if fill is not None:
                self.hp[slot] = round(fill, 2)
                self._letzter_balken[slot] = self.hp[slot]

        for slot in config.TOWER_SLOTS:
            if slot in present_this_frame:
                self._missed_frames[slot] = 0
                continue
            self._missed_frames[slot] += 1
            # Dead only if the tower was already low before (see config.TOWER_TOT_NUR_UNTER). A full tower covered
            # for a few frames stays what it was.
            verpasst = self._missed_frames[slot]
            zuletzt = self._letzter_balken[slot]
            if ((verpasst >= config.TOWER_DEAD_AFTER_MISSED_FRAMES
                 and zuletzt <= config.TOWER_TOT_NUR_UNTER)
                    or (verpasst >= config.TOWER_TOT_SPAET_FRAMES
                        and zuletzt <= config.TOWER_TOT_SPAET_UNTER)):
                self.hp[slot] = 0.0

        return dict(self.hp)
