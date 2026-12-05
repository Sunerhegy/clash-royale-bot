"""Clan flows on screen: request cards, play clan war.

Order, every time the bot is in the lobby and something is due (see clan.py for the bookkeeping):

1. **Request** as soon as the game allows it. If a countdown is shown, it is read and checked again only afterwards.
2. **Clan war**: check once a day; if there are war battles, all four are played, but only ONE account at a time
   (spielrecht.py). The others keep playing ladder meanwhile.
3. Nothing due: do nothing, the bot taps battle as usual.

CALIBRATION: the button positions below come from screenshots of the real game (erkunde.py). As long as
`KALIBRIERT` is False this module does NOT touch the screen and only logs. Better do nothing than tap blindly: a
mistap in the clan can donate cards or leave the clan.
"""

from __future__ import annotations

import os
import time

import cv2
import numpy as np

from . import clan, spielrecht

# ---------------------------------------------------------------------------
# Calibration (from real screenshots, 540x960)
# ---------------------------------------------------------------------------
# Requesting is explored and measured.
ANFORDERN_KALIBRIERT = True
# The bot recognises the day (training day / war day) from the war screen header. At a day it does not know yet it
# saves a frame and reports it.
KRIEG_ERKENNUNG_KALIBRIERT = True
# Battle start: war map -> building top right -> window with deck choice 1-4 -> "battle".
KRIEG_KALIBRIERT = True
KALIBRIERT = KRIEG_KALIBRIERT  # old name, only for the war now

# bottom bar in the lobby: shop (45) | cards (135) | BATTLE (270) | season (405) | community (495).
# The season tab came with a game update and pushed community from 400 to the far right; community is the
# rightmost tab whichever tab is selected, so 495 hits it in every state.
CLAN_TAB = (495, 905)
# with community selected the icons shift: battle is then at 225
KAMPF_TAB = (230, 905)
# Community-Bildschirm: Reiter oben
CHAT_REITER = (420, 168)
KRIEG_TAB: tuple[int, int] | None = (272, 168)
# Clan chat: bottom left "request cards" (free) or "trade cards" (locked, countdown above), at the very
# bottom OK (closes the chat)
ANFORDERN_KNOPF = (75, 813)
ANFORDERN_ROI = (5, 752, 160, 790)
CHAT_OK = (270, 925)
# card selection: swipe once, then the rare cards are at the top; close X top right
AUSWAHL_WISCH = (270, 700, 270, 400)
AUSWAHL_ZU = (505, 111)
KARTENGITTER = (15, 290, 525, 870)

VORLAGEN = "data/card_templates/clan/"
SCHWELLE = 0.85  # buttons: 1.00 on its own, at most 0.71 on the other
HOG_SCHWELLE = 0.75  # hog card in the selection grid

# War screen (river race): title "training day 1" / "war day N", below it the countdown to the next
# section, OK at the bottom.
KRIEG_UEBERSCHRIFT_ROI = (150, 18, 395, 52)
# Wide enough for both header bars: battle day (purple, text at x~300-400) and training day (green, text at
# x~215-305).
KRIEG_COUNTDOWN_ROI = (205, 82, 420, 112)
KRIEG_OK = (270, 925)
# Text "tap to continue" in the window "battle day results".
FORTFAHREN_TIPP = (270, 835)

# START A WAR BATTLE.
#
# On the war map buildings stand on the islands. The building TOP RIGHT (tower with sword and barrel) opens a window
# with the battle mode (the title changes after the first game), a deck choice 1-4 and the button "battle". This
# mode is played with all 4 decks. A used deck shows a clock instead of its number; the game preselects the next free
# one. "Battle" leads to matchmaking (took 1.5 minutes the first time).
KRIEG_KAMPF_GEBAEUDE = (465, 205)
KRIEG_KAMPF_KNOPF: tuple[int, int] | None = (358, 632)
KRIEG_FENSTER_ZU = (478, 237)
KRIEG_DECK_KNOEPFE = ((228, 537), (291, 537), (353, 537), (416, 537))
# Measured on both windows: clock template 1.00 on the used deck, at most 0.12 otherwise. The selected
# deck is bright (V 204-229), the others dark brown (V 124-133), the used one with clock V 157.
UHR_SCHWELLE = 0.8
GEWAEHLT_HELL = 180
KRIEG_ROI: tuple[int, int, int, int] | None = None

WARTEN = 1.6  # seconds after each tap until the screen settles
MAX_SCHRITTE = 12  # emergency brake: never tap through menus endlessly


_vorlagen_cache: dict = {}


def _vorlage(name: str):
    if name not in _vorlagen_cache:
        pfad = os.path.normpath(os.path.join(VORLAGEN, name))
        if not os.path.isabs(pfad):
            pfad = os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "runtime"), pfad)
        _vorlagen_cache[name] = cv2.imread(pfad)
    return _vorlagen_cache[name]


def _passt(frame, name: str, bereich=None) -> tuple[float, tuple[int, int] | None]:
    """Best match of a template: (score, centre in the full image)."""
    v = _vorlage(name)
    if v is None or frame is None:
        return 0.0, None
    x0, y0 = 0, 0
    bild = frame
    if bereich is not None:
        x0, y0, x1, y1 = bereich
        bild = frame[y0:y1, x0:x1]
    if bild.shape[0] < v.shape[0] or bild.shape[1] < v.shape[1]:
        return 0.0, None
    r = cv2.matchTemplate(bild, v, cv2.TM_CCOEFF_NORMED)
    _, wert, _, ort = cv2.minMaxLoc(r)
    return float(wert), (x0 + ort[0] + v.shape[1] // 2, y0 + ort[1] + v.shape[0] // 2)


def _bild(controller) -> np.ndarray:
    return controller.screenshot()


def _tippe(controller, punkt, warten: float = WARTEN):
    controller.tap(*punkt)
    time.sleep(warten)


def ist_kampftag_ergebnis(frame) -> bool:
    """Window "battle day results" over the war screen.

    After a battle day the game puts this window over the war screen; it covers the detection point top left and
    must be confirmed with O.K. Template score 0.98-1.00 on both frames, at most 0.21 on all other clan frames.
    """
    return frame is not None and _passt(frame, "krieg_ergebnis_banner.png", (0, 200, 540, 400))[0] >= 0.8


# PLAY TRAINING DAYS: they give gold too. On training days the bot starts the same war battles as on battle days, at
# most KRIEGSSPIELE_PRO_TAG per section, always only one account at a time.
TRAINING_SPIELEN = True
# Tutorial character over the war map (last war week). The speech bubble covers the battle marker on the right
# (score 0.49 instead of >= 0.8). The tap goes on the speech bubble.
TUTORIAL_TIPP = (355, 560)


# Window "final results": own purple OK button in the middle of the window (x 200-345, y 772-843),
# appears only after the trophy animation (+20).
KRIEG_OK_LILA = (272, 808)
# War chest at the end of the river race.
KRIEG_TRUHE_KNOPF = (270, 624)
KRIEG_TRUHE_WEITER = (270, 870)
# Start window after the app start.
PASS_WERBUNG_X = (484, 133)
KARTEN_ERHALTEN_X = (484, 323)
# Banner "training days have begun!": no button of its own, the blue OK at the bottom does not react.
# Tried in order: "week N", empty area below, crest.
BANNER_TIPPS = [(270, 545), (270, 700), (270, 300)]


def ist_training_banner(frame) -> bool:
    """Window "training days have begun! week N".
    Feature is the green band across the whole frame (y 455-515): a shine effect runs over crest and text, a
    template only reached 0.50 there. Band share 0.96-1.00 on all 7 banner frames, at most 0.47 on 224 other
    clan/exploration frames.
    """
    return _band_anteil(frame, (45, 90, 90), (80, 255, 255)) >= 0.8


def ist_kampf_banner(frame) -> bool:
    """Window "battle days have begun! week N": the same banner with a PURPLE band. Share 1.00 on all 18 banner frames,
    at most 0.80 on 5674 others.
    """
    return _band_anteil(frame, (122, 120, 150), (140, 255, 255)) >= 0.95


def _band_anteil(frame, unten, oben) -> float:
    if frame is None or frame.shape[0] < 515:
        return 0.0
    hsv = cv2.cvtColor(frame[455:515], cv2.COLOR_BGR2HSV)
    zeilen = (cv2.inRange(hsv, unten, oben) > 0).mean(axis=1)
    return float(np.sort(zeilen)[-10:].mean())


def ist_kriegstruhe_fenster(frame) -> bool:
    """Window "your clan reached place N!" with a yellow button "open war chest": comes before "final results" on the
    first open after a river race. The blue O.K. only leads back and the window returns, so the war map was never
    reached.
    """
    return frame is not None and _passt(frame, "krieg_truhe_knopf.png", (100, 520, 440, 730))[0] >= 0.85


def kriegstruhe_oeffnen(foto, tippe, log=print) -> bool:
    """Open the free river race reward and tap through quickly until "final results", a banner or the map is up. The
    tap spot is free on all pages.
    """
    tippe(*KRIEG_TRUHE_KNOPF)
    time.sleep(1.5)
    for _ in range(30):
        frame = foto()
        if ist_ok_lila(frame) or ist_kriegsbildschirm(frame) or ist_training_banner(frame) or ist_kampf_banner(frame):
            log("CLANKRIEG: Kriegstruhe geoeffnet")
            return True
        tippe(*KRIEG_TRUHE_WEITER)
        time.sleep(0.4)
    log("CLANKRIEG: Kriegstruhe - Ende nicht erkannt")
    return False


def start_fenster_x(frame):
    """Window at app start -> close X or None. The pass ad counts as LOBBY in detect_screen; there only the X, never
    "GO!".
    """
    if frame is None:
        return None
    if _passt(frame, "start_pass_werbung.png", (20, 470, 520, 570))[0] >= 0.85:
        return PASS_WERBUNG_X
    if _passt(frame, "start_karten_erhalten.png", (100, 290, 440, 360))[0] >= 0.85:
        return KARTEN_ERHALTEN_X
    return None


def ist_endergebnis_titel(frame) -> bool:
    """Title 'Endergebnisse' (final results of the war week). The list builds up animated; the purple O.K. is not
    there yet on the first frame, which used to end the check as 'unerkannt'."""
    if frame is None:
        return False
    try:
        from .pokale import _ocr  # easyocr on the CPU, already loaded
        return "endergebnis" in " ".join(_ocr().readtext(frame[210:270, 100:440], detail=0)).lower()
    except Exception:  # noqa: BLE001 -- no OCR, no title
        return False


def ist_ok_lila(frame) -> bool:
    """Purple O.K. in the window "final results". Template 1.00 on all 8 frames with the button, at most 0.61 on the
    other 223.
    """
    return frame is not None and _passt(frame, "krieg_ok_lila.png", (150, 740, 390, 880))[0] >= 0.85


def ist_ok_unten(frame) -> bool:
    """Blue O.K. button bottom centre (template from "final results"). Matches every window with O.K. at the bottom,
    war map and chat included, so only use together with "no war map".
    """
    return frame is not None and _passt(frame, "krieg_ok_unten.png", (150, 860, 390, 960))[0] >= 0.8


def ist_krieg_tutorial(frame) -> bool:
    """Character with speech bubble over the war map. Template (crown and face) 1.00 on both frames, at most 0.44
    otherwise.
    """
    return frame is not None and _passt(frame, "krieg_tutorial_koenig.png", (0, 480, 540, 800))[0] >= 0.8


def _tutorial_wegtippen(controller, frame, konto: str, log=print):
    """Taps away the king speech bubble (up to 4 times) and returns the new image. Every step is saved."""
    for schritt in range(4):
        if not ist_krieg_tutorial(frame):
            return frame
        log(f"CLANKRIEG: Tutorial des Koenigs ueber der Kriegskarte - tippe weg ({schritt + 1}/4)")
        _kriegsbild_sichern(frame, konto, f"tutorial{schritt + 1}")
        _tippe(controller, TUTORIAL_TIPP, warten=2.0)
        frame = _bild(controller)
    return frame


def ist_kriegsbildschirm(frame) -> bool:
    """River race screen (purple clan button top left)."""
    return frame is not None and _passt(frame, "krieg_links_oben.png", (0, 0, 140, 130))[0] >= 0.8


def ist_gegnersuche(frame) -> bool:
    """Screen "matchmaking" with red cancel button.

    Unknown before, the bot pressed back and the close X for 1.5 minutes (luckily without effect). Template 1.00 on
    both matchmaking frames, at most 0.44 on 66 other exploration frames.
    """
    return frame is not None and _passt(frame, "gegnersuche_titel.png", (0, 60, 540, 220))[0] >= 0.8


def ist_kampf_fenster(frame) -> bool:
    """War battle window with the yellow "battle" button (1.00 on both windows, at most 0.32 otherwise). The
    title changes per mode and is therefore no feature.
    """
    return frame is not None and _passt(frame, "krieg_kaempfen_knopf.png", (200, 560, 540, 720))[0] >= 0.8


def deck_lage(frame) -> tuple[list[bool], int | None]:
    """(used per deck 1-4, selected deck 1-4 or None)."""
    uhr = _vorlage("krieg_deck_uhr.png")
    benutzt, gewaehlt = [], None
    for i, (x, y) in enumerate(KRIEG_DECK_KNOEPFE):
        feld = frame[y - 20:y + 20, x - 20:x + 20]
        wert = 0.0
        if uhr is not None and feld.shape[0] >= uhr.shape[0] and feld.shape[1] >= uhr.shape[1]:
            wert = float(cv2.matchTemplate(feld, uhr, cv2.TM_CCOEFF_NORMED).max())
        ist_benutzt = wert >= UHR_SCHWELLE
        benutzt.append(ist_benutzt)
        hell = float(cv2.cvtColor(frame[y - 12:y + 12, x - 12:x + 12], cv2.COLOR_BGR2HSV)[..., 2].mean())
        if not ist_benutzt and hell >= GEWAEHLT_HELL and gewaehlt is None:
            gewaehlt = i + 1
    return benutzt, gewaehlt


# War deck editor: the arrow at the top closes it (back to the war map).
KRIEG_EDITOR_ZU = (270, 65)


def ist_kriegsdeck_editor(frame) -> bool:
    """Is the war deck editor open?

    After a war battle the reward tapper tapped the war map at (352,870), where the third deck card lies, and opened
    the editor. detect_screen took it for a match ("in_game", hand 4x unknown) and the bot stood still for three
    minutes. The back key there leads straight to the quit dialog.
    Feature: the white arrow top centre. 0.95-1.00 on 14 editor frames, at most 0.51 on 763 other frames.
    """
    if frame is None:
        return False
    return _passt(frame, "krieg_editor_pfeil.png", (180, 20, 360, 120))[0] >= 0.8


def kampf_gebaeude(frame) -> tuple[int, int]:
    """Where is the building for the battle mode?

    The war map does not always show the same section: freshly opened from the community the battle tower is top
    right under the header bar (the bar covers its icon), after a match the map is scrolled up to the finish line and
    the tower is at y~640. A fixed tap hit nothing there, or in the half-scrolled view the neighbouring building.
    So: find the icon (shield with crossed swords) and tap THE ICON ITSELF; if it is not visible, the start view
    applies. Template 1.00 / 0.91 in both scrolled views, at most 0.40 on 47 other war and clan frames.

    Tapping 90 px below the icon onto the building once nearly hit the spectator eye of a clan member fighting in
    this mode (it would have opened the spectator view). Tapping the icon opens the battle window just as well.
    """
    wert, ort = _passt(frame, "krieg_marker_kampf.png", (0, 130, 540, 880))
    if wert >= 0.8 and ort is not None:
        return ort[0], ort[1]
    return KRIEG_KAMPF_GEBAEUDE


def kampf_gebaeude_suchen(frame, foto, wische, log=print) -> tuple[int, int]:
    """Find the battle building, scroll the map up if needed.

    On battle day 1 the boats are still at the start: the map opens at the very bottom (boats + defence deck) and the
    battle tower is outside the frame. The fixed tap top right only hit houses and war mode played nothing. One swipe
    from y=250 to y=700 puts the icon at (487,629) with 0.89; in the start view at most 0.39.
    """
    for versuch in range(4):
        wert, ort = _passt(frame, "krieg_marker_kampf.png", (0, 130, 540, 880))
        if wert >= 0.8 and ort is not None:
            if versuch:
                log(f"CLANKRIEG: Kampf-Gebaeude nach {versuch}x Hochscrollen gefunden ({wert:.2f})")
            return ort[0], ort[1]
        if versuch == 3:
            break
        wische(270, 250, 270, 700, 700)
        time.sleep(1.5)
        frame = foto()
    log("CLANKRIEG: Kampf-Gebaeude auch nach Hochscrollen nicht gefunden - feste Stelle")
    return KRIEG_KAMPF_GEBAEUDE


def _kriegsbild_sichern(frame, konto: str, was: str) -> None:
    try:
        ordner = os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "runtime"),
                              "data", "raw_frames", "clan")
        os.makedirs(ordner, exist_ok=True)
        cv2.imwrite(os.path.join(ordner, f"{konto}_krieg_{time.strftime('%Y%m%d_%H%M%S')}_{was}.jpg"), frame)
    except Exception:  # noqa: BLE001 -- evidence only
        pass


def _text(frame, roi) -> str:
    x1, y1, x2, y2 = roi
    try:
        from .pokale import _ocr
        return " ".join(_ocr().readtext(frame[y1:y2, x1:x2], detail=0))
    except Exception:  # noqa: BLE001
        return ""


def kriegstag_art(frame) -> tuple[str, float | None, str]:
    """("training" | "krieg" | "unklar", seconds until the next section, read title)."""
    kopf = _text(frame, KRIEG_UEBERSCHRIFT_ROI)
    k = kopf.upper()
    art = "training" if "TRAIN" in k else ("krieg" if "KRIEG" in k or "KAMPF" in k else "unklar")
    return art, krieg_countdown_sekunden(_text(frame, KRIEG_COUNTDOWN_ROI)), kopf


def krieg_countdown_sekunden(text: str | None) -> float | None:
    """War countdown ("10h 51min", "1h 44min", "23min") -> seconds.

    Own reader: text_zu_sekunden is built for the request timer (at most 7 h, single-digit hour). The war countdown
    goes up to 24 h and OCR returns "IOh SImin" (10h 51min), "I5h 8min", "Ilh AAmin" (11h 44min). The old reader
    made 0 s or nothing of it, and the bot checked again only after a flat 6 h instead of at the day change.
    """
    if not text:
        return None
    import re
    t = text.upper()
    ziffer = "0-9OILSZBAGT|J"
    ersatz = str.maketrans({"O": "0", "J": "1"})

    def _zahl(zeichen: str) -> int:
        return int(zeichen.translate(ersatz).translate(_ZIFFERN_ERSATZ))

    stunden = re.search(r"(?<![0-9A-Z])([" + ziffer + r"]{1,2})\s*H(?![A-Z])", t)
    minuten = re.search(r"(?<![0-9A-Z])([" + ziffer + r"]{1,2})\s*M(?:IN)?(?![A-Z])", t)
    try:
        h = _zahl(stunden.group(1)) if stunden else 0
        m = _zahl(minuten.group(1)) if minuten else 0
    except ValueError:
        return None
    if not stunden and not minuten:
        return None
    if h > 24 or m > 59:
        return None
    return h * 3600.0 + m * 60.0


COMMUNITY_VERSUCHE = 3


def _community_offen(controller, konto: str, log=print) -> bool:
    """Tap the community tab and check, up to COMMUNITY_VERSUCHE times.

    Right after a game end/app start the first tap can go nowhere (war stopped after 1/4, no request). Now tap again
    and save the failure frame. If the window "battle days/training days have begun" is on top (first open on a
    battle day), tap the middle first: O.K. at the bottom does not react there (see krieg_serie).
    """
    frame = None
    for n in range(COMMUNITY_VERSUCHE):
        if frame is not None and (ist_kampf_banner(frame) or ist_training_banner(frame)):
            log("CLAN: Hinweis 'Kampftage/Trainingstage haben begonnen' - tippe in die Mitte")
            _tippe(controller, (270, 480), 2.5)
        else:
            _tippe(controller, CLAN_TAB, WARTEN if n == 0 else 2.5)
        frame = _bild(controller)
        if _passt(frame, "community_chat_knopf.png", (300, 90, 540, 260))[0] >= 0.8:
            if n:
                log(f"CLAN: Community erst beim {n + 1}. Versuch erkannt")
            return True
        _kriegsbild_sichern(frame, konto, f"community_fehl{n + 1}")
    return False


def kriegstag_pruefen(controller, konto: str, log=print, offen_lassen: bool = False) -> str:
    """Community -> clan war: which day is today? Returns the kind.

    Training day: nothing to play, check again only after the countdown.
    War day: with `offen_lassen` the war screen stays open so kriegsspiel_starten can continue directly.
    """
    if not _community_offen(controller, konto, log):
        log("CLANKRIEG: Community-Bildschirm nicht erkannt - Pruefung abgebrochen")
        clan.notiere_kriegspruefung(konto, etwas_zu_tun=False, naechste_in=1800, art="unklar")
        zurueck_zur_lobby(controller, log)
        return "unklar"
    _tippe(controller, KRIEG_TAB, warten=3.0)
    frame = _bild(controller)
    if not ist_kriegsbildschirm(frame) and ist_kampftag_ergebnis(frame):
        # "TAP TO CONTINUE": the O.K. only led back to the community and the window came back on the next open. The game
        # wants a tap INTO the window. Up to three times, then O.K. as fallback.
        # SECOND PAGE: after the first tap comes "daily ranking / defences", after the second the boats move over the map.
        # The loop stopped after the first page because the banner was gone and reported the war screen as unrecognised.
        # Now: tap until the map is up.
        for versuch in range(5):
            log(f"CLANKRIEG: 'Ergebnisse des Kampftages' - tippe zum Fortfahren ({versuch + 1}/5)")
            _tippe(controller, FORTFAHREN_TIPP, warten=2.5)
            frame = _bild(controller)
            if ist_kriegsbildschirm(frame):
                break
        for _ in range(4):
            if ist_kriegsbildschirm(frame):
                break
            time.sleep(1.5)  # boats still moving
            frame = _bild(controller)
        if not ist_kriegsbildschirm(frame) and ist_kampftag_ergebnis(frame):
            log("CLANKRIEG: Fenster bleibt - bestaetige mit O.K. und oeffne den Reiter erneut")
            _tippe(controller, KRIEG_OK, warten=3.0)
            _tippe(controller, KRIEG_TAB, warten=3.0)
            frame = _bild(controller)
    # WINDOWS AT THE START OF THE WEEK: "final results" (clan ranking) and "training days have begun! week N". The blue
    # O.K. at the very bottom belongs to the war map (closes it) and does NOT react under these windows. So: final results
    # -> purple O.K. in the window; banner -> tap spots in the banner in turn; other window with O.K. at the bottom -> wait
    # (animation). Taps only while the war map is NOT up; every step is saved.
    banner_tipp = 0
    for versuch in range(6):
        if ist_kriegsbildschirm(frame):
            break
        if ist_kriegstruhe_fenster(frame):
            log(f"CLANKRIEG: Fenster 'Kriegstruhe oeffnen' - Gratis-Belohnung ({versuch + 1}/6)")
            _kriegsbild_sichern(frame, konto, f"truhe{versuch + 1}")
            kriegstruhe_oeffnen(lambda: _bild(controller), controller.tap, log)
        elif ist_ok_lila(frame):
            log(f"CLANKRIEG: Fenster 'Endergebnisse' - lila O.K. ({versuch + 1}/6)")
            _kriegsbild_sichern(frame, konto, f"fenster{versuch + 1}")
            _tippe(controller, KRIEG_OK_LILA, warten=3.0)
        elif ist_endergebnis_titel(frame):
            # button not drawn yet: only wait for the list animation; the branch above taps the purple O.K. once it shows
            log(f"CLANKRIEG: Fenster 'Endergebnisse' baut sich auf - warte auf lila O.K. ({versuch + 1}/6)")
            _kriegsbild_sichern(frame, konto, f"endergebnis{versuch + 1}")
            time.sleep(2.5)
        elif ist_training_banner(frame) or ist_kampf_banner(frame):
            ort = BANNER_TIPPS[banner_tipp % len(BANNER_TIPPS)]
            banner_tipp += 1
            was = "Trainingstage" if ist_training_banner(frame) else "Kampftage"
            log(f"CLANKRIEG: Fenster '{was} haben begonnen' - tippe {ort} ({versuch + 1}/6)")
            _kriegsbild_sichern(frame, konto, f"fenster{versuch + 1}")
            _tippe(controller, ort, warten=3.0)
        elif ist_ok_unten(frame):
            log(f"CLANKRIEG: Fenster ohne bekannten Knopf - warte auf Animation ({versuch + 1}/6)")
            _kriegsbild_sichern(frame, konto, f"fenster{versuch + 1}")
            time.sleep(2.5)
        else:
            break
        frame = _bild(controller)
        if not ist_kriegsbildschirm(frame) and                 _passt(frame, "community_chat_knopf.png", (300, 90, 540, 260))[0] >= 0.8:
            _tippe(controller, KRIEG_TAB, warten=3.0)
            frame = _bild(controller)
    if not ist_kriegsbildschirm(frame):
        log("CLANKRIEG: Kriegsbildschirm nicht erkannt - Pruefung abgebrochen")
        # EVIDENCE: the war day screen can look different; without a frame it cannot be calibrated.
        try:
            ordner = os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "runtime"),
                                  "data", "raw_frames", "clan")
            os.makedirs(ordner, exist_ok=True)
            cv2.imwrite(os.path.join(ordner, f"{konto}_krieg_{time.strftime('%Y%m%d_%H%M%S')}_unerkannt.jpg"), frame)
        except Exception:  # noqa: BLE001 -- evidence only
            pass
        clan.notiere_kriegspruefung(konto, etwas_zu_tun=False, naechste_in=1800, art="unklar")
        zurueck_zur_lobby(controller, log)
        return "unklar"
    art, rest, kopf = kriegstag_art(frame)
    try:
        ordner = os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "runtime"),
                              "data", "raw_frames", "clan")
        os.makedirs(ordner, exist_ok=True)
        cv2.imwrite(os.path.join(ordner, f"{konto}_krieg_{time.strftime('%Y%m%d_%H%M%S')}_{art}.jpg"), frame)
    except Exception:  # noqa: BLE001 -- evidence only
        pass
    if art == "training" and TRAINING_SPIELEN and KRIEG_KALIBRIERT and offen_lassen:
        _krieg_rest["sekunden"] = rest
        log(f"CLANKRIEG: '{kopf}' - TRAININGSTAG, spiele die Kriegsdecks (Gold), "
            f"noch {(rest or 0) / 3600:.1f} h")
        return art
    if art == "training":
        log(f"CLANKRIEG: '{kopf}' - keine Kriegsspiele, naechster Abschnitt in "
            f"{(rest or 0) / 3600:.1f} h - spiele Pokalspiele")
        clan.notiere_kriegspruefung(konto, etwas_zu_tun=False, naechste_in=rest or 3 * 3600, art=art)
    elif art == "krieg":
        _krieg_rest["sekunden"] = rest
        if KRIEG_KALIBRIERT and offen_lassen:
            log(f"CLANKRIEG: '{kopf}' - KRIEGSTAG, noch {(rest or 0) / 3600:.1f} h")
            return art
        log(f"CLANKRIEG: '{kopf}' - KRIEGSTAG erkannt, Bild gesichert")
        clan.notiere_kriegspruefung(konto, etwas_zu_tun=True, naechste_in=2 * 3600, art=art)
    else:
        log(f"CLANKRIEG: Ueberschrift nicht lesbar ('{kopf}') - Bild gesichert")
        clan.notiere_kriegspruefung(konto, etwas_zu_tun=False, naechste_in=1800, art=art)
    zurueck_zur_lobby(controller, log)
    return art


# Remaining battle day time from the last check (for "all decks used").
_krieg_rest: dict = {"sekunden": None}
# Welches Deck zuletzt gestartet wurde - learn.py stellt danach sein Deck um.
zuletzt_gestartet: dict = {"deck": None}


def ist_clan_menue(frame) -> bool:
    """Is the screen in one of the clan menus (community, chat, card selection)?

    A bot restarted in the middle of the request flow found itself on the community screen, did not know it and
    pressed back for 13 minutes -> quit dialog -> cancel. From there only the battle tab leads back.
    """
    if frame is None:
        return False
    return (_passt(frame, "community_chat_knopf.png", (300, 90, 540, 260))[0] >= 0.8
            or ist_kriegsbildschirm(frame)
            or ist_kriegsdeck_editor(frame)
            or _passt(frame, "auswahl_titel.png", (100, 70, 440, 150))[0] >= 0.8
            or max(_passt(frame, "chat_bitten_knopf.png", (0, 740, 170, 870))[0],
                   _passt(frame, "chat_tauschen_knopf.png", (0, 740, 170, 870))[0]) >= SCHWELLE)


def zurueck_zur_lobby(controller, log=print, versuche: int = 4) -> bool:
    """Back to the lobby, never via the back key, which opens the quit dialog in the main menu.

    Order: close an open card selection (X), close an open chat (O.K. at the bottom), then the battle tab of the bottom
    bar.
    """
    from .screen_state import Screen, detect_screen
    for _ in range(versuche):
        frame = _bild(controller)
        if detect_screen(frame) is Screen.LOBBY:
            return True
        if _passt(frame, "auswahl_titel.png")[0] >= SCHWELLE:
            _tippe(controller, AUSWAHL_ZU)
        elif ist_kriegsdeck_editor(frame):
            _tippe(controller, KRIEG_EDITOR_ZU)
        elif ist_kampf_fenster(frame):
            _tippe(controller, KRIEG_FENSTER_ZU)
        elif ist_kriegsbildschirm(frame):
            _tippe(controller, KRIEG_OK)
        elif max(_passt(frame, "chat_bitten_knopf.png")[0],
                 _passt(frame, "chat_tauschen_knopf.png")[0]) >= SCHWELLE:
            _tippe(controller, CHAT_OK)
        else:
            _tippe(controller, KAMPF_TAB)
    frame = _bild(controller)
    ok = detect_screen(frame) is Screen.LOBBY
    if not ok:
        log("CLAN: komme nicht in die Lobby zurueck")
    return ok


# ---------------------------------------------------------------------------
# Bildschirm lesen
# ---------------------------------------------------------------------------

def restzeit_lesen(frame, roi=None) -> float | None:
    """Countdown in the request area as seconds, None if there is none.

    In-game format: "7h 12m" or "12m" or "58s".
    """
    roi = roi or ANFORDERN_ROI
    if roi is None:
        return None
    x1, y1, x2, y2 = roi
    ausschnitt = frame[y1:y2, x1:x2]
    try:
        from .pokale import _ocr  # easyocr on the CPU, already loaded
        stuecke = _ocr().readtext(ausschnitt, detail=0)
    except Exception:  # noqa: BLE001 -- no OCR, no remaining time, no drama
        return None
    return text_zu_sekunden(" ".join(stuecke))


# Digit-like letters of the game font -> digit (see text_zu_sekunden).
_ZIFFERN_ERSATZ = str.maketrans({"I": "1", "L": "1", "|": "1", "S": "5", "Z": "2", "B": "8",
                                  "A": "4", "G": "6", "T": "7"})


def text_zu_sekunden(text: str | None) -> float | None:
    """Countdown text -> seconds, otherwise None.

    '7h 12m' -> 25920, '12m' -> 720, '58s' -> 58.

    On a real clan screen OCR reads "6H 59MIN" as "60 59MIN" (the H of the game font becomes a zero). The wait is at
    most 7 hours, so the hour is always single-digit: one digit directly followed by H/0/O and then minutes is
    "<h>H <m>MIN".
    """
    if not text:
        return None
    import re
    # Second case: "1H 59MIN" came as "IM 59MIN" (the 1 as I, the H as M). Hour = one digit-like character (0-9, I, L,
    # |), followed by an H-like one (H, 0, M, N), then the minutes.
    t = text.upper().replace("STD", "H").replace("O", "0")
    # Third case: the game font is also misread in the DIGITS: "AM 50MIN" (4H 50MIN), "3M 5BMIN" (3H 58MIN), "SM ZZMIN"
    # (5H 22MIN), "40 S7MIN" (4H 57MIN). The bot read 0.8 h or 0.1 h instead of ~4 h and went to the lobby every hour for
    # nothing. So digit-like letters are remapped at digit positions.
    ziffer = "0-9ILSZBAGT|"
    m = re.search(r"(?<![0-9A-Z])([" + ziffer + r"])\s*[H0MN]\s+([" + ziffer + r"]{1,2})\s*M", t)
    if m:
        def _zahl(zeichen: str) -> int:
            return int(zeichen.translate(_ZIFFERN_ERSATZ))
        try:
            return _zahl(m.group(1)) * 3600.0 + _zahl(m.group(2)) * 60.0
        except ValueError:
            pass
    gefunden = re.findall(r"(\d+)\s*([HMS])", t)
    if not gefunden:
        return None
    faktor = {"H": 3600.0, "M": 60.0, "S": 1.0}
    return float(sum(int(z) * faktor[e] for z, e in gefunden))


# ---------------------------------------------------------------------------
# flows
# ---------------------------------------------------------------------------

def hog_anfordern(controller, konto: str, log=print, vorlage: str = "anfrage_hog_rider.png",
                  name: str = "Hog Rider", sammeln: str | None = None) -> bool:
    """Request the configured card in the clan. Returns True on success.

    Path: community -> chat -> "request cards" -> swipe -> card by template match -> "request" in the menu. The screen
    is checked after EVERY tap; if something does not fit, the flow aborts and returns to the lobby.
    """
    if not ANFORDERN_KALIBRIERT:
        log("CLAN: Anfordern noch nicht kalibriert - uebersprungen")
        clan.notiere_anfrage(konto, erfolg=False, restzeit=3600)
        return False

    def abbruch(grund: str, restzeit=None) -> bool:
        log(f"CLAN: Anfordern abgebrochen - {grund}")
        clan.notiere_anfrage(konto, erfolg=False, restzeit=restzeit)
        zurueck_zur_lobby(controller, log)
        return False

    if not _community_offen(controller, konto, log):
        return abbruch("Community-Bildschirm nicht erkannt")

    _tippe(controller, CHAT_REITER, warten=2.2)
    frame = _bild(controller)
    frei = _passt(frame, "chat_bitten_knopf.png", (0, 740, 170, 870))[0]
    gesperrt = _passt(frame, "chat_tauschen_knopf.png", (0, 740, 170, 870))[0]
    # Evidence for every decision (the first live attempt saw the button locked although the last request was 2 days
    # ago).
    try:
        ordner = os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "runtime"),
                              "data", "raw_frames", "clan")
        os.makedirs(ordner, exist_ok=True)
        cv2.imwrite(os.path.join(ordner, f"{konto}_chat_{time.strftime('%Y%m%d_%H%M%S')}"
                                 f"_frei{frei:.2f}_gesperrt{gesperrt:.2f}.jpg"), frame)
    except Exception:  # noqa: BLE001 -- evidence only
        pass
    log(f"CLAN: Chat-Knopf frei={frei:.2f} gesperrt={gesperrt:.2f}")
    if gesperrt >= SCHWELLE and gesperrt > frei:
        rest = restzeit_lesen(frame)
        if rest:
            log(f"CLAN: Anfordern gesperrt, wieder moeglich in {rest / 3600:.1f} h")
        else:
            log("CLAN: Anfordern gesperrt (Restzeit nicht lesbar)")
        clan.notiere_anfrage(konto, erfolg=False, restzeit=rest)
        zurueck_zur_lobby(controller, log)
        return False
    if frei < SCHWELLE:
        return abbruch(f"Chat-Knopf nicht erkannt (frei {frei:.2f}, gesperrt {gesperrt:.2f})")

    _tippe(controller, ANFORDERN_KNOPF, warten=2.2)
    frame = _bild(controller)
    if _passt(frame, "auswahl_titel.png", (100, 70, 440, 150))[0] < 0.8:
        return abbruch("Kartenauswahl nicht erkannt")

    # Search: first the frame without swiping, then down, then back up. Swiping only down left short lists (low arenas)
    # at the end with the card above, so no request was made anymore.
    if sammeln:
        # Template missing -> only save the card grid in every swipe position, tap NOTHING and request nothing. Cut out
        # offline, confirmed by the user.
        os.makedirs(sammeln, exist_ok=True)
        stempel = time.strftime('%Y%m%d_%H%M%S')
        # 3 fast swipes (400 ms) pushed whole rows past the frame and the card was in none of the 4 frames. Now 12 short,
        # slow swipes with overlapping frames
        x1, y1, x2, y2 = AUSWAHL_WISCH
        for i, wisch in enumerate([None] + [(x1, y1, x2, y1 - 180)] * 12):
            if wisch is not None:
                controller.swipe(*wisch, 1000)
                time.sleep(1.4)
                frame = _bild(controller)
            if frame is not None:
                cv2.imwrite(os.path.join(sammeln, f"{konto}_gitter_{stempel}_{i}.png"), frame)
        log(f"CLAN: Kartengitter fuer {name} gesichert ({sammeln}) - nichts angefordert")
        clan.notiere_anfrage(konto, erfolg=False)
        zurueck_zur_lobby(controller, log)
        return False

    wert, ort = _passt(frame, vorlage, KARTENGITTER)
    x1, y1, x2, y2 = AUSWAHL_WISCH
    # short, slow swipes like when collecting; fast ones pushed rows past unseen
    for wisch in [(x1, y1, x2, y1 - 180)] * 12 + [(x2, y1 - 180, x1, y1)] * 12:
        if wert >= HOG_SCHWELLE:
            break
        controller.swipe(*wisch, 1000)
        time.sleep(1.4)
        frame = _bild(controller)
        wert, ort = _passt(frame, vorlage, KARTENGITTER)
    if wert < HOG_SCHWELLE or ort is None:
        # Special weekday events change the selection screen (score 0.38). Save the frame so the template can be updated
        # specifically.
        try:
            ordner = os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "runtime"),
                                  "data", "raw_frames", "clan")
            os.makedirs(ordner, exist_ok=True)
            cv2.imwrite(os.path.join(ordner, f"{konto}_auswahl_{time.strftime('%Y%m%d_%H%M%S')}"
                                     f"_hog{wert:.2f}.jpg"), frame)
        except Exception:  # noqa: BLE001 -- evidence only
            pass
        return abbruch(f"{name} in der Auswahl nicht gefunden (bester Wert {wert:.2f})")

    _tippe(controller, ort)
    frame = _bild(controller)
    wert_k, ort_k = _passt(frame, "knopf_anfordern.png")
    if wert_k < 0.8 or ort_k is None:
        return abbruch(f"Knopf 'Anfordern' nicht erkannt ({wert_k:.2f})")

    _tippe(controller, ort_k, warten=2.5)
    frame = _bild(controller)
    ok = _passt(frame, "chat_tauschen_knopf.png", (0, 740, 170, 870))[0] >= SCHWELLE
    rest = restzeit_lesen(frame) if ok else None
    log(f"CLAN: {name} angefordert ({'bestaetigt' if ok else 'nicht bestaetigt'})"
        + (f", naechste Anfrage in {rest / 3600:.1f} h" if rest else ""))
    clan.notiere_anfrage(konto, erfolg=ok, restzeit=rest if rest else (7 * 3600 if ok else None))
    zurueck_zur_lobby(controller, log)
    return ok


def kriegsspiel_starten(controller, konto: str, log=print) -> int | None:
    """Start a war battle. Expects the open war screen.

    Returns the number of the started deck (1-4), then matchmaking runs and the game loop takes over, or None.
    The play right (only ONE account at war) is taken here and released only when all four decks are used
    or something goes wrong; between two war games learn.py holds it.
    """
    zuletzt_gestartet["deck"] = None
    if not KRIEG_KALIBRIERT or KRIEG_KAMPF_KNOPF is None:
        log("CLAN: Clankrieg noch nicht kalibriert - uebersprungen")
        clan.notiere_kriegspruefung(konto, etwas_zu_tun=False)
        return None
    if not spielrecht.anfordern(konto):
        wer, _ = spielrecht.inhaber()
        log(f"CLANKRIEG: Account {wer} ist gerade im Krieg - spiele solange Pokalspiele")
        clan.notiere_kriegspruefung(konto, etwas_zu_tun=True, naechste_in=15 * 60)
        zurueck_zur_lobby(controller, log)
        return None

    def abbruch(grund: str, frame=None, naechste_in: float = 1800) -> None:
        log(f"CLANKRIEG: {grund}")
        if frame is not None:
            _kriegsbild_sichern(frame, konto, "abbruch")
        clan.notiere_kriegspruefung(konto, etwas_zu_tun=False, naechste_in=naechste_in)
        spielrecht.freigeben(konto)
        zurueck_zur_lobby(controller, log)

    # Cap per section: on training days used decks may show no clock; without this lock the bot played training battles
    # endlessly instead of ladder.
    if clan.offene_kriegsspiele(konto) <= 0:
        rest = _krieg_rest.get("sekunden")
        log(f"CLANKRIEG: heute schon {clan.KRIEGSSPIELE_PRO_TAG} Kriegs-/Trainingsspiele - weiter mit Pokalspielen"
            + (f", naechster Abschnitt in {rest / 3600:.1f} h" if rest else ""))
        clan.notiere_krieg_erledigt(konto, naechste_in=rest)
        spielrecht.freigeben(konto)
        zurueck_zur_lobby(controller, log)
        return None
    frame = _bild(controller)
    if not ist_kriegsbildschirm(frame):
        abbruch("Kriegsbildschirm nicht offen - kein Kampfstart", frame)
        return None
    frame = _tutorial_wegtippen(controller, frame, konto, log)
    if not ist_kriegsbildschirm(frame) or ist_krieg_tutorial(frame):
        abbruch("Tutorial des Koenigs liess sich nicht wegtippen", frame)
        return None
    _tippe(controller, kampf_gebaeude_suchen(frame, lambda: _bild(controller), controller.swipe, log), warten=2.5)
    frame = _bild(controller)
    if not ist_kampf_fenster(frame):
        abbruch("Kampf-Fenster nach Tipp auf das Kampf-Gebaeude nicht erkannt", frame)
        return None
    benutzt, gewaehlt = deck_lage(frame)
    frei = [i + 1 for i, b in enumerate(benutzt) if not b]
    if not frei:
        rest = _krieg_rest.get("sekunden")
        log("CLANKRIEG: alle 4 Kriegsdecks heute gespielt - weiter mit Pokalspielen"
            + (f", naechster Kampftag in {rest / 3600:.1f} h" if rest else ""))
        _tippe(controller, KRIEG_FENSTER_ZU)
        clan.notiere_krieg_erledigt(konto, naechste_in=rest)
        spielrecht.freigeben(konto)
        zurueck_zur_lobby(controller, log)
        return None
    deck = gewaehlt if gewaehlt in frei else frei[0]
    if not any(benutzt):
        # No clock visible (first game of the day or training day without clocks): cycle through the four decks
        # instead of always deck 1.
        deck = min(4, clan.KRIEGSSPIELE_PRO_TAG - clan.offene_kriegsspiele(konto) + 1)
    if gewaehlt != deck:
        _tippe(controller, KRIEG_DECK_KNOEPFE[deck - 1], warten=1.2)
    _tippe(controller, KRIEG_KAMPF_KNOPF, warten=2.5)
    frame = _bild(controller)
    if ist_kampf_fenster(frame):
        abbruch(f"'Kaempfen' (Deck {deck}) hat nichts ausgeloest", frame, naechste_in=600)
        return None
    log(f"CLANKRIEG: Kampf mit Deck {deck} gestartet (frei waren {frei}) - "
        f"{'Gegnersuche laeuft' if ist_gegnersuche(frame) else 'Gegnersuche nicht gesehen'}")
    clan.notiere_kriegspruefung(konto, etwas_zu_tun=True, naechste_in=None)
    zuletzt_gestartet["deck"] = deck
    return deck


def kriegsspiel_moeglich(frame) -> bool:
    """Old (before exploration): is a playable battle ready on the war screen? Replaced by
    ist_kampf_fenster/deck_lage.
    """
    if KRIEG_ROI is None:
        return False
    x1, y1, x2, y2 = KRIEG_ROI
    hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    gelb = cv2.inRange(hsv, np.array([18, 140, 150]), np.array([32, 255, 255]))
    return float(gelb.mean()) > 40.0


def weiteres_kriegsspiel(controller, konto: str, log=print) -> int | None:
    """After a war game the game is back on the war map: start the next deck right away, without a detour via
    the lobby.
    """
    frame = _bild(controller)
    if not ist_kriegsbildschirm(frame):
        return None
    return kriegsspiel_starten(controller, konto, log)


def etwas_zu_tun(konto: str) -> bool:
    """Cheap pre-check for the game loop (timestamps only). Counts only what is calibrated; otherwise the
    detour to the lobby leads nowhere.
    """
    anfrage = ANFORDERN_KALIBRIERT and clan.anfrage_faellig(konto)
    krieg = (KRIEG_ERKENNUNG_KALIBRIERT and clan.krieg_faellig(konto)
             and clan.offene_kriegsspiele(konto) > 0)
    if krieg and KRIEG_KALIBRIERT:
        # If another account is at war right now, do not even look.
        wer, _ = spielrecht.inhaber()
        krieg = wer in (None, str(konto))
    return bool(anfrage or krieg)


def aufgaben(controller, konto: str, log=print) -> str:
    """Request hog first, then clan war. Returns what happened:
    "nichts", "angefordert", "versucht", "krieg_geprueft", "krieg_laeuft".
    """
    ergebnis = "nichts"
    if ANFORDERN_KALIBRIERT and clan.anfrage_faellig(konto):
        ergebnis = "angefordert" if hog_anfordern(controller, konto, log) else "versucht"
    if KRIEG_ERKENNUNG_KALIBRIERT and clan.krieg_faellig(konto) and clan.offene_kriegsspiele(konto) > 0:
        wer, _ = spielrecht.inhaber()
        if KRIEG_KALIBRIERT and wer not in (None, str(konto)):
            log(f"CLANKRIEG: Account {wer} ist gerade im Krieg - spiele solange Pokalspiele")
            clan.notiere_kriegspruefung(konto, etwas_zu_tun=True, naechste_in=15 * 60)
            return ergebnis
        art = kriegstag_pruefen(controller, konto, log, offen_lassen=True)
        ergebnis = "krieg_geprueft"
        if KRIEG_KALIBRIERT and (art == "krieg" or (art == "training" and TRAINING_SPIELEN)):
            if kriegsspiel_starten(controller, konto, log):
                return "krieg_laeuft"
    return ergebnis
