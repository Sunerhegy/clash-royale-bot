"""Roughly detects which screen the game is on, without YOLO, by a simple colour heuristic on fixed
reference points. Enough to drive the autoplay loop (when to queue, when to play cards, when the match
is over).
"""

from __future__ import annotations

from enum import Enum

import cv2
import numpy as np

from . import config
from .elixir_reader import read_elixir

# Reference point on the "battle" button of the home screen (strong orange).
# In game the same spot is always terrain, never this orange.
LOBBY_BANNER_POINT = (270, 700)
LOBBY_BANNER_BGR = np.array([77, 194, 220])  # BGR
LOBBY_COLOR_TOLERANCE = 40

# The "quit game?" confirmation dialog. The generic UNKNOWN fallback (back key, then a blind tap on the battle
# position) needed 40-60+ s to get out of it by chance: the dialog ignores the back key and the blind tap lies
# below it. So: own detection + a targeted tap on "cancel" (never "O.K.", which really closes the game).
# Calibrated on a live frame: "cancel" (red) at (170,610), "O.K." (blue) at (370,610); both must match their colour
# at the same time to rule out false alarms from a single red/blue UI element.
EXIT_DIALOG_CANCEL_POINT = (170, 610)  # "Cancel" -- tap HERE to cancel
EXIT_DIALOG_CANCEL_BGR = np.array([72, 64, 255])  # BGR, strong red
EXIT_DIALOG_CONFIRM_POINT = (370, 610)  # "O.K." -- NIEMALS antippen
EXIT_DIALOG_CONFIRM_BGR = np.array([255, 175, 81])  # BGR, strong blue
EXIT_DIALOG_COLOR_TOLERANCE = 30


# "Connection lost! Please try to log in again!"
#
# Seen on two accounts at once in the middle of a match (both profiles run on the same device, a network drop hits
# both). Unhandled, the bot landed in UNKNOWN and pressed back and the close X for minutes without effect, because
# the dialog has only ONE button.
#
# Detected by its area, not by text: it is an almost black box (BGR 37,32,29) over half the screen. On 400 real
# match frames this colour share reaches at most 0.008 there, in the dialog 0.891.
_VERBINDUNG_BGR = np.array([37, 32, 29])
_VERBINDUNG_TOLERANZ = 14

# THREE AREAS, NOT ONE, and that is not fine-tuning.
#
# Checking a single area (80,100,460,650) also matched the ANDROID SYSTEM DIALOG "app isn't responding", which has
# exactly the same colour and a button "close app". A blind tap on the reconnect button position could have closed
# the game.
#
# Measured on both real frames:
#
#     area                        connection    ANR
#     top    (100,110,440,240)         0.853   0.021
#     middle (100,300,440,600)         0.880   0.892
#     bottom (100,700,440,830)         0.669   0.008
#     button text bottom               0.246   0.000
#
# The middle alone separates NOTHING. So the top box area AND the button text are required: two independent
# features with a factor of 40 between them.
_VERBINDUNG_OBEN_ROI = (100, 110, 440, 240)
_VERBINDUNG_OBEN_ANTEIL = 0.50
_VERBINDUNG_MITTE_ROI = (100, 300, 440, 600)
_VERBINDUNG_MITTE_ANTEIL = 0.50
_VERBINDUNG_KNOPF_ROI = (130, 690, 410, 840)
_VERBINDUNG_KNOPF_ANTEIL = 0.10

# The dialog's only button: "RETRY LOGIN", light blue text over three lines (y 690..840). The first line
# is tapped.
VERBINDUNG_ERNEUT_POS = (270, 715)


class Screen(Enum):
    LOBBY = "lobby"
    IN_GAME = "in_game"
    POST_MATCH = "post_match"
    EXIT_DIALOG = "exit_dialog"
    INFO_DIALOG = "info_dialog"
    VERBINDUNG_WEG = "verbindung_weg"
    APP_HAENGT = "app_haengt"
    UNKNOWN = "unknown"


def _dunkelanteil(frame: np.ndarray, roi) -> float:
    """How much of the area has the colour of the Android dialog box?"""
    x1, y1, x2, y2 = roi
    kasten = frame[y1:y2, x1:x2].astype(int)
    if kasten.size == 0:
        return 0.0
    treffer = np.abs(kasten - _VERBINDUNG_BGR).max(axis=2) < _VERBINDUNG_TOLERANZ
    return float(treffer.mean())


def _knopfschrift(frame: np.ndarray, roi) -> float:
    """Share of bright/light blue text: the re-login button."""
    x1, y1, x2, y2 = roi
    aus = frame[y1:y2, x1:x2]
    if aus.size == 0:
        return 0.0
    hsv = cv2.cvtColor(aus, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    hell = ((h > 95) & (h < 120) & (s > 40) & (v > 150)) | ((s < 60) & (v > 190))
    return float(hell.mean())


def _ist_verbindungsdialog(frame: np.ndarray) -> bool:
    """Is the connection-lost dialog over the frame?

    BOTH features are required, the tall box and the button text. See the constants above: with only one feature the
    check also matches the system dialog "app isn't responding", whose second button closes the game.
    """
    return (_dunkelanteil(frame, _VERBINDUNG_OBEN_ROI) >= _VERBINDUNG_OBEN_ANTEIL
            and _dunkelanteil(frame, _VERBINDUNG_MITTE_ROI) >= _VERBINDUNG_MITTE_ANTEIL
            and _knopfschrift(frame, _VERBINDUNG_KNOPF_ROI) >= _VERBINDUNG_KNOPF_ANTEIL)


def _ist_app_haengt_dialog(frame: np.ndarray) -> bool:
    """The Android system dialog "app isn't responding".

    Dark box in the middle, but NOT at the top and bottom: it is clearly smaller than the connection dialog.

    NOTHING IS TAPPED HERE. The dialog has a button "close app", and closing the game is the one thing this bot must
    never do. The other button dismisses it, but the two positions cannot be told apart reliably enough to aim.

    Waiting is right anyway: "not responding" means the app is busy for a moment, not broken. It usually recovers.
    """
    return (_dunkelanteil(frame, _VERBINDUNG_MITTE_ROI) >= _VERBINDUNG_MITTE_ANTEIL
            and _dunkelanteil(frame, _VERBINDUNG_OBEN_ROI) < 0.20
            and not _ist_verbindungsdialog(frame))


# The dismiss cross of the "not responding" dialog.
#
# The dialog has two buttons, and one of them CLOSES THE GAME. So we do not tap by position, but first prove
# that the image looks exactly as measured, at BOTH buttons:
#
#     feature                        left (130-230)   right (300-480)
#     light blue cross                       0.077              0.000
#     white text "close app"                 0.001              0.127
#
# The cross is light blue/lavender (BGR ~255,221,213), the close button text pure white. Each colour occurs
# ONLY on its side. If either probe does not match, nothing is tapped: then it is another dialog, and
# waiting is the only safe answer.
_ANR_KREUZ_ROI = (130, 560, 230, 650)
_ANR_SCHLIESSEN_ROI = (300, 540, 480, 660)
_ANR_KREUZ_MIN = 0.03
_ANR_SCHLIESSEN_MIN = 0.05


def _maske_kreuz(aus: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(aus, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    return (h > 100) & (h < 130) & (s > 18) & (s < 90) & (v > 190)


def _maske_weiss(aus: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(aus, cv2.COLOR_BGR2HSV)
    s, v = hsv[:, :, 1], hsv[:, :, 2]
    return (s < 18) & (v > 200)


def app_haengt_wegklicken(frame: np.ndarray):
    """Where is the dismiss cross? None if it cannot be proven for sure.

    Returns a position only if the image matches the measurement in ALL four probes: light blue cross on the
    left, not on the right; white text on the right, not on the left. At the slightest deviation tap
    nothing: the second button closes the game, the one thing this bot must never do.
    """
    kx1, ky1, kx2, ky2 = _ANR_KREUZ_ROI
    sx1, sy1, sx2, sy2 = _ANR_SCHLIESSEN_ROI
    links, rechts = frame[ky1:ky2, kx1:kx2], frame[sy1:sy2, sx1:sx2]
    if links.size == 0 or rechts.size == 0:
        return None

    kreuz_links = _maske_kreuz(links)
    if kreuz_links.mean() < _ANR_KREUZ_MIN:
        return None  # no cross where it should be
    if _maske_kreuz(rechts).mean() >= _ANR_KREUZ_MIN:
        return None  # cross colour on the right too: different image
    if _maske_weiss(rechts).mean() < _ANR_SCHLIESSEN_MIN:
        return None  # no close button: different dialog
    if _maske_weiss(links).mean() >= _ANR_SCHLIESSEN_MIN:
        return None                       # weisse Schrift links: anderes Bild

    ys, xs = np.where(kreuz_links)
    return int(xs.mean()) + kx1, int(ys.mean()) + ky1


def _is_exit_dialog(frame: np.ndarray) -> bool:
    cancel_px = frame[EXIT_DIALOG_CANCEL_POINT[1], EXIT_DIALOG_CANCEL_POINT[0]].astype(int)
    confirm_px = frame[EXIT_DIALOG_CONFIRM_POINT[1], EXIT_DIALOG_CONFIRM_POINT[0]].astype(int)
    return bool(
        np.all(np.abs(cancel_px - EXIT_DIALOG_CANCEL_BGR) < EXIT_DIALOG_COLOR_TOLERANCE)
        and np.all(np.abs(confirm_px - EXIT_DIALOG_CONFIRM_BGR) < EXIT_DIALOG_COLOR_TOLERANCE)
    )


# Red close X of the info overlays (card info, arena overview, profile). Measured by colour mask: the button is at
# x=470..504, y=263..295, centre (487, 279), identical on all accounts.
#
# Why this needs its own screen class: these overlays were classified as LOBBY or UNKNOWN. As LOBBY the bot taps
# "battle" and hits something else in the dialog, so it never got out.
INFO_DIALOG_CLOSE_POS = (487, 279)
_INFO_X_ROI = (465, 255, 512, 302)
_ROT_HSV = ((0, 150, 120), (10, 255, 255))
_ROT_HSV_HIGH = ((170, 150, 120), (180, 255, 255))


# "Cards received!" (cards donated by the clan): the window is taller, the red X sits at (483,326) instead of
# (487,279), outside _INFO_X_ROI; the bot treated it as UNKNOWN and got stuck. So this second height is searched too.
_INFO_X_ROI_TIEF = (460, 302, 512, 350)


def info_dialog_x(frame: np.ndarray):
    """Centre of the red close X top right, or None.

    By SHAPE, not colour share. A plain red share does not separate here: dialogs measured 0.22-0.23 and
    dialog-free frames 0.16-0.21, no usable threshold because red UI elements are always in this corner.
    The connected, roughly square red area of ~33x31 pixels is clearly the button.
    """
    for x1, y1, x2, y2 in (_INFO_X_ROI, _INFO_X_ROI_TIEF):
        hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
        maske = cv2.inRange(hsv, np.array(_ROT_HSV[0]), np.array(_ROT_HSV[1]))
        maske |= cv2.inRange(hsv, np.array(_ROT_HSV_HIGH[0]), np.array(_ROT_HSV_HIGH[1]))
        konturen, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for k in konturen:
            x, y, w, h = cv2.boundingRect(k)
            if 22 <= w <= 45 and 22 <= h <= 45 and 0.7 <= w / h <= 1.4:
                cx, cy = x1 + x + w // 2, y1 + y + h // 2
                if _x_weiss_mitte(frame, cx, cy) >= 0.4:
                    return (cx, cy)
    return None


def _x_weiss_mitte(frame: np.ndarray, cx: int, cy: int) -> float:
    """Share of white pixels in the 7x7 field around the centre, where the bars of the white X cross.

    A pink lobby icon sits exactly at (483,326) where the X of "cards received!" is and has the same red square shape.
    The lobby counted as INFO_DIALOG, the bot tapped the icon, opened the event window and could not get out of the
    loop. Measured: real X 0.69-0.82, icon, target, result and match frames 0.00.
    """
    hsv = cv2.cvtColor(frame[max(cy - 3, 0):cy + 4, max(cx - 3, 0):cx + 4], cv2.COLOR_BGR2HSV)
    if hsv.size == 0:
        return 0.0
    return float(((hsv[..., 1] < 80) & (hsv[..., 2] > 180)).mean())


def _is_info_dialog(frame: np.ndarray) -> bool:
    return info_dialog_x(frame) is not None


def _color_ratio(frame: np.ndarray, roi: tuple[int, int, int, int], ranges) -> float:
    x1, y1, x2, y2 = roi
    crop = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    combined = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for low, high in ranges:
        combined |= cv2.inRange(hsv, np.array(low), np.array(high))
    return float((combined > 0).sum()) / combined.size


# pink+turquoise+gold used to be OR-ed into ONE mask before the pixel share per ROI was computed, which threw away
# WHICH colour was found. Every golden UI element (chests, coins, the trophy delta badge next to the own banner)
# counted as a generic "winner" signal. Now: first check only the unambiguous colour (pink = enemy wins,
# turquoise = you win); gold stays a separate last fallback.
_PINK_RANGES = (config.RESULT_TEXT_HSV_RANGES[0],)
_TURQUOISE_RANGES = (config.RESULT_TEXT_HSV_RANGES[1],)
_GOLD_TEXT_RANGES = (config.RESULT_TEXT_HSV_RANGES[2],)


def _is_result_screen(frame: np.ndarray) -> bool:
    """Second, colour-based signal: the OK button on the result screen (win or loss) always has the same
    colour. Scanned as a band instead of single pixels because several layout variants shift the button
    slightly (see config.py).
    """
    x1, y1, x2, y2 = config.RESULT_OK_BUTTON_SEARCH_ROI
    crop = frame[y1:y2, x1:x2].astype(int)
    for bgr in config.RESULT_OK_BUTTON_BGR_VARIANTS:
        diff = np.abs(crop - np.array(bgr))
        mask = np.all(diff < config.RESULT_OK_BUTTON_TOLERANCE, axis=-1)
        ratio = float(mask.sum()) / mask.size if mask.size else 0.0
        if ratio > config.RESULT_OK_BUTTON_MIN_PIXEL_RATIO:
            return True
    return False


def _gold_crown_ratio(frame: np.ndarray, roi: tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = roi
    crop = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(config.CROWN_GOLD_HSV_LOW), np.array(config.CROWN_GOLD_HSV_HIGH))
    return float((mask > 0).sum()) / mask.size if mask.size else 0.0


# COUNT CROWNS INSTEAD OF COMPARING GOLD.
#
# The old detection compared the gold share over the FULL width of two strips (CROWN_TOP_ROI y 140-235,
# CROWN_BOTTOM_ROI y 450-545). The lower strip only cuts half of our crowns (y 410-510), so three own crowns gave less
# gold than two enemy crowns: 2 of 5 outcomes right on real result frames.
#
# On the FINAL result screen (with O.K. button) everything is at fixed positions, measured on 14 hand-labelled
# frames, win and loss, normal and event arena:
#
#     enemy crowns    y 130-230        enemy banner  y 240-320
#     our crowns      y 410-510        our banner    y 520-600
#     three slots     x 95-195, 215-325, 340-450
#
# Per slot it is decided whether a crown is in it:
#
#     filled crown      bright (V>215) 0.49-0.65, gold 0.22-0.43
#                       (event arena: blue crown, "blue metal" ~0.50)
#     empty cushion     bright 0.04-0.21 (lit up to 0.35)
#     chest screen      gold 1.00, never on a result frame (max 0.43)
#
# Result on all 14 frames: 14 exact scores. On 90 other frames (decks, lobby, match scenes) 17 false alarms, none with
# an O.K. button and all with a pale enemy banner (<= 0.66 vs >= 0.84 on real result frames). Both checks together
# separate cleanly.
_KRONEN_PLAETZE_X = ((95, 195), (215, 325), (340, 450))
_KRONEN_REIHE_WIR_Y = (415, 505)
_KRONEN_REIHE_GEGNER_Y = (135, 225)
_BANNER_GEGNER_Y = (245, 315)
_BANNER_WIR_Y = (525, 595)
# 0.70 instead of 0.80: four real result screens were at 0.76-0.79 (emote bubble, blossoms, clan lettering over the
# enemy banner) and were not scored. The banner check does not separate alone anyway (many non-result frames have
# 1.00); _is_result_screen, _handleiste_sichtbar and the false-alarm scenarios protect against that.
_BANNER_GEGNER_MIN = 0.70
_BANNER_WIR_MIN = 0.50


def kronen_zaehlen(frame: np.ndarray) -> tuple[int, int] | None:
    """(our crowns, enemy crowns) on the final result screen, None if the image does not look like it.

    Does NOT say whether a result screen is present (that is _is_result_screen), but checks the banners so
    deck and lobby screens do not pass as a score. In the end animation the crowns are elsewhere; no score
    comes out there, on purpose: better unrated than rated wrong.
    """
    if frame is None or frame.shape[0] < 600 or frame.shape[1] < 460:
        return None
    # Chest opening: the blue chest sits on the crown slots and gave "3:0" twice live (see ist_truhe_oeffnen).
    if ist_truhe_oeffnen(frame):
        return None
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h = hsv[..., 0].astype(int)
    s = hsv[..., 1]
    v = hsv[..., 2]

    satt = (s > 100) & (v > 80)
    if satt[_BANNER_GEGNER_Y[0]:_BANNER_GEGNER_Y[1], 60:480].mean() < _BANNER_GEGNER_MIN:
        return None
    if satt[_BANNER_WIR_Y[0]:_BANNER_WIR_Y[1], 60:480].mean() < _BANNER_WIR_MIN:
        return None

    stand = []
    for y1, y2 in (_KRONEN_REIHE_WIR_Y, _KRONEN_REIHE_GEGNER_Y):
        plaetze = []
        for x1, x2 in _KRONEN_PLAETZE_X:
            hh, ss, vv = h[y1:y2, x1:x2], s[y1:y2, x1:x2], v[y1:y2, x1:x2]
            gold = float(((hh >= 15) & (hh <= 35) & (ss >= 120) & (vv >= 150)).mean())
            if gold > 0.6:
                return None  # chest screen or similar, no crown
            blaumetall = float(((hh >= 85) & (hh <= 110) & (ss >= 60) & (vv >= 170)).mean())
            hell = float((vv > 215).mean())
            plaetze.append(hell >= 0.40 and (gold >= 0.18 or blaumetall >= 0.40))
        # CROWNS FILL FROM LEFT TO RIGHT. If slot 2 or 3 is filled, slot 1 is too, even if an emote bubble lies right
        # above it. Before, a 1:2 was read as 1:1 (draw, not scored) and a 0:3 as 0:2.
        stand.append(max((i + 1 for i, voll in enumerate(plaetze) if voll), default=0))
    return stand[0], stand[1]


def detect_match_outcome(frame: np.ndarray) -> bool | None:
    """True=win, False=loss, None=not reliably detectable.

    Via kronen_zaehlen (see there, with measurements). The older pink/turquoise distinction and the gold text fallback
    are gone: the team colour changes per match (event arena: enemy blue, us orange), and the text "winner!" could not
    be found reliably on 2 of 14 frames. A crown draw is not scored.
    """
    if not _is_result_screen(frame):
        return None
    stand = kronen_zaehlen(frame)
    if stand is None or stand[0] == stand[1]:
        return None
    return stand[0] > stand[1]


# How clear the crown difference must be when it is NOT certain that a result screen is shown.
#
# On a confirmed result screen 0.02 is enough (see detect_match_outcome). Without that confirmation it needs more, so
# that no golden element passes as a crown. Measured over 1610 scored matches:
#
#     loss:  top 0.249   bottom 0.045
#     win:   top 0.059   bottom 0.132
#
# The gap is typically 0.07 to 0.20. 0.05 leaves room below and a clear distance to noise.
KRONEN_MINDESTUNTERSCHIED = 0.05


# Gold share in the centre from which the start animation is assumed. Measured:
#     start animation       0.330
#     result screens        0.020 to 0.028
#     running game          0.050 to 0.106
# 0.20 lies well between both groups.
_STARTLOGO_SCHWELLE = 0.20


def _startanimation(frame: np.ndarray) -> bool:
    """Does the image show the big crown logo at match start?"""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = int(w * 0.30), int(h * 0.28), int(w * 0.70), int(h * 0.52)
    hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    gold = cv2.inRange(hsv, np.array(config.CROWN_GOLD_HSV_LOW),
                       np.array(config.CROWN_GOLD_HSV_HIGH))
    return float((gold > 0).mean()) >= _STARTLOGO_SCHWELLE


def ergebnis_aus_kronen(frame: np.ndarray,
                        mindestunterschied: float = KRONEN_MINDESTUNTERSCHIED) -> bool | None:
    """Win/loss ONLY from the crowns, without checking whether a result screen is shown.

    36 % of all matches were never scored. Cause: `_is_result_screen` depends on the O.K. button; with a reward or
    event overlay on top it fails, the screen counts as UNKNOWN, and the cleanup taps dismiss the result before it is
    read. The policy learned nothing from every third game.

    Crowns are shown only on the result screen, so a clear difference between top and bottom is a reliable sign even
    without the button check.
    """
    # FIRST RULE OUT THE START ANIMATION.
    #
    # At match start the game shows a big golden crown logo in the middle that reaches into the lower crown ROI (0.115
    # bottom vs 0.000 top, a clear "win" while the match is just STARTING).
    #
    # An invented win is worse than an unscored match: the policy learns the wrong thing and the win rate is inflated.
    if _startanimation(frame):
        return None

    # And not on the chest screen (was scored as WIN twice).
    if ist_truhe_oeffnen(frame):
        return None

    # AND NOT WHEN OPENING A CHEST WITH STARS. This variant (question-mark chest, pink sky, green ground) is not caught
    # by ist_truhe_oeffnen and was scored as "WIN crowns only" while the real result of the match got lost. The green
    # ground makes the strip y 915-955 bright (161); on all real result screens it is dark (at most 36).
    if _handleiste_sichtbar(frame):
        return None

    # AND NOT DURING A RUNNING MATCH.
    #
    # The crown ROIs cover large parts of the arena (y 140..235 and y 450..545) with golden elements (tower crowns, unit
    # auras): top 0.062, bottom 0.122 on a running match, a "win".
    #
    # The crown score is only called in the UNKNOWN branch, not in game. But a single misclassified screen would invent a
    # win, and the check costs nothing.
    if detect_screen(frame) is Screen.IN_GAME:
        return None

    # NOW VIA KRONEN_ZAEHLEN. The gold share of two fixed strips was wrong on real frames. `mindestunterschied` stays in
    # the signature for existing callers only and has no effect.
    stand = kronen_zaehlen(frame)
    if stand is None or stand[0] == stand[1]:
        return None
    return stand[0] > stand[1]


# Red share in the time box above which double elixir is assumed.
#
# Measured over 68 frames of running matches, clearly two groups:
#
#     50 measurements at 0.005   (green box, "time left:")
#     18 measurements at 0.291   (red box, "extra time:")
#
# Nothing in between. 0.15 separates with a big margin on both sides.
_DOPPELELIXIR_ROTANTEIL = 0.15


def doppeltes_elixir(frame: np.ndarray) -> bool:
    """Is the double elixir phase running?

    WHY IT MATTERS: in the first half thrift is right, there are only two or three attacks and they must not
    be wasted. In the second the same restraint is a mistake: elixir comes twice as fast, and saving it
    wastes it.

    Detected by the COLOUR of the time box top right, not by text recognition. The game colours it red and
    changes the label. The digits are stylised and were read unreliably by OCR; the colour is clear.
    """
    x1, y1, x2, y2 = config.RESTZEIT_ROI
    ausschnitt = frame[y1:y2, x1:x2]
    if ausschnitt.size == 0:
        return False
    hsv = cv2.cvtColor(ausschnitt, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    rot = ((h < 12) | (h > 165)) & (s > 90) & (v > 80)
    return float(rot.mean()) >= _DOPPELELIXIR_ROTANTEIL


def match_outcome_debug(frame: np.ndarray) -> dict:
    """ONLY for diagnosis (see learn.py, logged at every match rating with the frame saved): all raw signals
    separately, so a wrongly rated loss/win can be traced on the saved image later instead of guessing.
    """
    return {
        "top_crowns": round(_gold_crown_ratio(frame, config.CROWN_TOP_ROI), 4),
        "bottom_crowns": round(_gold_crown_ratio(frame, config.CROWN_BOTTOM_ROI), 4),
        "top_pink_text": round(_color_ratio(frame, config.RESULT_TEXT_TOP_ROI, _PINK_RANGES), 4),
        "bottom_turquoise_text": round(_color_ratio(frame, config.RESULT_TEXT_BOTTOM_ROI, _TURQUOISE_RANGES), 4),
        "top_gold_text": round(_color_ratio(frame, config.RESULT_TEXT_TOP_ROI, _GOLD_TEXT_RANGES), 4),
        "bottom_gold_text": round(_color_ratio(frame, config.RESULT_TEXT_BOTTOM_ROI, _GOLD_TEXT_RANGES), 4),
    }


# The yellow "battle" button. Measured on all accounts at once: x=182..366, y=701..796, centre (274, 748), area
# ~17000 px.
_KAEMPFEN_BAND = (150, 680, 400, 820)


def _lila_unten(frame: np.ndarray) -> float:
    """Share of purple pixels in the bottom strip (where the lobby navigation bar is)."""
    hsv = cv2.cvtColor(frame[880:958, :], cv2.COLOR_BGR2HSV)
    return float(cv2.inRange(hsv, np.array([125, 80, 60]), np.array([160, 255, 255])).mean() / 255)


def _is_lobby(frame: np.ndarray) -> bool:
    """Is the yellow battle button there?

    This used to depend on ONE pixel: LOBBY_BANNER_POINT = (270, 700). The button starts at y=701, so the point lay one
    pixel too high in the shadow above it, and the lobby was ALWAYS classified as "unknown". The bot then went into
    the emergency escalation and tapped around blindly into arena overview and card info.

    Now via the connected yellow area instead of a point: robust against a few pixels of offset, and the button is the
    most distinctive lobby feature of all.
    """
    # OFFER WINDOW: an offer window with a yellow tile over the whole battle band counted as lobby (27 min "QUEUE",
    # battle taps landed on the tile). Such windows have purple at the bottom instead of the navigation bar: 0.81, all
    # 1786 real lobby frames <= 0.06.
    if _lila_unten(frame) > 0.3:
        return False
    x1, y1, x2, y2 = _KAEMPFEN_BAND
    hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    maske = cv2.inRange(hsv, np.array([18, 140, 150]), np.array([32, 255, 255]))
    konturen, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for k in konturen:
        _, _, w, h = cv2.boundingRect(k)
        if w >= 140 and h >= 60 and cv2.contourArea(k) >= 8000:
            return True
    return False


# The two buttons of the result screen: "play again" (yellow) and "OK" (blue). Measured on real result
# screens: the yellow area is 61 %, the blue 84 % in its colour.
_ERNEUT_ROI = (115, 841, 258, 905)
_OK_ROI = (283, 840, 425, 905)
_GELB = ((15, 140, 140), (32, 255, 255))
_BLAU = ((85, 120, 120), (115, 255, 255))


def _hat_ergebnis_knoepfe(frame: np.ndarray) -> bool:
    """Are "play again" and "O.K." next to each other at the bottom?

    The result screen has several variants. `detect_match_outcome` reads crowns and text; with the reward variant
    ("x4" chest in the middle) that fails and the screen counted as "unknown" (more switches to "unknown" than to
    "in_game"). The bot went into the emergency escalation although "play again" was right in front of it.

    The two buttons are the most reliable feature: always at the same place, regardless of what is shown above.
    """
    return (_color_ratio(frame, _ERNEUT_ROI, (_GELB,)) > 0.35
            and _color_ratio(frame, _OK_ROI, (_BLAU,)) > 0.45)


def _handleiste_sichtbar(frame: np.ndarray) -> bool:
    """Are the hand cards still at the bottom? Then the match is still running.

    Strip y 915-955, x 110-530: in the match (also during crown animation, "30 seconds", "battle over!") brightness
    139-164, on all 17 labelled result screens at most 36.
    """
    if frame is None or frame.shape[0] < 960 or frame.shape[1] < 530:
        return False
    streifen = cv2.cvtColor(frame[915:955, 110:530], cv2.COLOR_BGR2HSV)
    return float(streifen[:, :, 2].mean()) > 90.0


def ist_truhe_oeffnen(frame: np.ndarray) -> bool:
    """The screen where a chest is opened.

    Two such screens were first read as IN_GAME (the fallback tapped slots blindly) and then as a result screen with
    crowns 3:0, scored as WIN. The blue chest stands exactly where the own crowns usually are.

    Measured: chest screen 88-89 % strong blue, all 180 other saved frames (result, match, lobby, dialogs) at most
    63 %. Plus the golden question-mark coins at the bottom (46 %).
    """
    if frame is None or frame.shape[0] < 920 or frame.shape[1] < 420:
        return False
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    blau = float(((h >= 95) & (h <= 118) & (s > 120) & (v > 60)).mean())
    if blau < 0.80:
        return False
    band = hsv[870:915, 195:415]
    gold = float(((band[:, :, 0] >= 12) & (band[:, :, 0] <= 30)
                  & (band[:, :, 1] > 140) & (band[:, :, 2] > 170)).mean())
    return gold >= 0.25


def detect_screen(frame: np.ndarray) -> Screen:
    # Chest opening: neither match nor result, see ist_truhe_oeffnen. Treated as unknown; the unknown branch only taps
    # back and the close X.
    if ist_truhe_oeffnen(frame):
        return Screen.UNKNOWN

    # FIRST OF ALL: the connection dialog lies ABOVE everything, even a running match. The elixir bar stays
    # visible below and would keep reporting IN_GAME; the bot would play against a dialog.
    if _ist_verbindungsdialog(frame):
        return Screen.VERBINDUNG_WEG

    # "App isn't responding": the same dark box, but smaller, with a button "close app". Only detected and waited out,
    # NEVER tapped (see _ist_app_haengt_dialog).
    if _ist_app_haengt_dialog(frame):
        return Screen.APP_HAENGT

    # in game: the elixir bar shows a plausible value AND is present in colour at all (the lobby has no
    # elixir bar at the ROI)
    elixir = read_elixir(frame)
    if elixir > 0:
        return Screen.IN_GAME

    # HAND BAR VISIBLE = STILL IN THE MATCH.
    #
    # 6 of 14 "unscored result screens" were none: crown animation after a fallen tower, "30 seconds left", "battle
    # over!". The elixir bar is briefly missing there, _is_result_screen fired on the blue areas, and the result branch
    # tapped hand cards and the own board in the middle of the match. Strip y 915-955: hand cards in the match
    # (brightness 139-164), dark on all 17 labelled real result screens (at most 36).
    # This check must not run BEFORE the lobby check: in the lobby that strip is the bottom navigation bar (brightness
    # 135), so EVERY lobby counted as unknown, the bot tapped back into the quit dialog, and so on in circles. The hand bar
    # may only block the RESULT detection, not the lobby.
    leiste_sichtbar = _handleiste_sichtbar(frame)

    if not leiste_sichtbar and detect_match_outcome(frame) is not None:
        return Screen.POST_MATCH

    # Second way to the result screen: the two buttons. Covers variants where crowns or text are hidden
    # (see _hat_ergebnis_knoepfe).
    if not leiste_sichtbar and _hat_ergebnis_knoepfe(frame):
        return Screen.POST_MATCH

    # THIRD WAY, and the most important: the O.K. button alone is enough.
    #
    # WHETHER A SCREEN IS THE RESULT, AND WHO WON, ARE TWO QUESTIONS. Mixing them meant that a result screen whose outcome
    # was not readable counted as "unknown" although _is_result_screen had recognised it.
    #
    # Seen live: a win screen with an extra quest overlay, only an O.K. button, crowns too close (0.1015 vs 0.0954) to
    # decide, while _is_result_screen was clear (0.19 vs a needed 0.05). The bot pressed back and the close X for 15
    # minutes and was restarted three times into the same screen. Not knowing who won costs one training signal; not
    # recognising the screen costs unlimited time.
    if not leiste_sichtbar and _is_result_screen(frame):
        return Screen.POST_MATCH

    # SNOW ARENA: bright snow at the bottom makes the strip y 915-955 look like the hand bar and blocked all three ways
    # above; the win screen counted as "unknown" for hours. If ALL THREE result signals say yes (outcome readable, both
    # buttons, O.K. colour), it is the result anyway: on 6479 saved frames this matched only real result screens.
    if (leiste_sichtbar and _hat_ergebnis_knoepfe(frame) and _is_result_screen(frame)
            and detect_match_outcome(frame) is not None):
        return Screen.POST_MATCH
    # SNOW LOSS: "winner!" on top belongs to the enemy, the outcome is unreadable -> "unknown" again. Both buttons + O.K.
    # colour (elixir is already 0 here, see above): 34 new hits on 6628 frames, all this loss screen, no match.
    if leiste_sichtbar and _hat_ergebnis_knoepfe(frame) and _is_result_screen(frame):
        return Screen.POST_MATCH

    if _is_exit_dialog(frame):
        return Screen.EXIT_DIALOG

    # BEFORE the lobby check: these overlays lie above the lobby and the lobby banner point can stay
    # visible. Checking the lobby first would miss the dialog and tap "battle".
    if _is_info_dialog(frame):
        return Screen.INFO_DIALOG

    if _is_lobby(frame):
        return Screen.LOBBY

    return Screen.UNKNOWN


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/raw_frames/current_screen.png"
    frame = cv2.imread(path)
    print(detect_screen(frame))
