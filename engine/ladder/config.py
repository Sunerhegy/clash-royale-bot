"""Central configuration of the ladder engine.

Account-specific values (ADB address, Android users, decks, card levels, war decks, window titles) come from
config.local.json via core.konten. Everything else here is tuning for the engine.
"""
from core import konten as _konten

_LADDER = _konten.ladder_konten()


def _emu(k: dict) -> dict:
    return k.get("emulator") or {}


def _lad(k: dict) -> dict:
    return k.get("ladder") or {}


def _slot(k: dict) -> str:
    return str(_lad(k).get("slot") or k["id"])


# ADB address of the emulator (MuMu Player 12 default for instance 0). Each ladder account passes its own address.
ADB_SERIAL = str(next((_emu(k).get("adb") for k in _LADDER if _emu(k).get("adb")), "127.0.0.1:16384"))
ADB_SERIAL_2 = ADB_SERIAL

# Legacy names used by local helper scripts: second and third ladder account.
_ZWEITER = _LADDER[1] if len(_LADDER) > 1 else {}
_DRITTER = _LADDER[2] if len(_LADDER) > 2 else {}
ACCOUNT_2_DISPLAY_ID = str(_emu(_ZWEITER).get("display_id") or "")
ACCOUNT_2_ANDROID_USER = str(_emu(_ZWEITER).get("android_user", ""))
ACCOUNT_3_DISPLAY_ID = str(_emu(_DRITTER).get("display_id") or "")
ACCOUNT_3_ANDROID_USER = str(_emu(_DRITTER).get("android_user", ""))

# The bot never opens or restarts the game app on its own in the ladder engine.
APP_START_ERLAUBT = False

# Safety gate in AdbController: only ladder-capable accounts (not protected) and their ADB addresses are accepted.
# Anything else is rejected before a single command is sent.
BOT_PROFILE_ERLAUBT = tuple(str(_emu(k)["android_user"]) for k in _LADDER if _emu(k).get("android_user") is not None)
# App to control. Set in config.local.json (empty default: the user enters the package name).
APP_PACKAGE = str(_konten.wert("app_package") or "")
APP_ACTIVITY = str(_konten.wert("app_activity") or "")
BOT_SERIALS_ERLAUBT = tuple(dict.fromkeys([ADB_SERIAL] + [str(_emu(k)["adb"]) for k in _LADDER if _emu(k).get("adb")]))

# Resolution screenshots are scaled to before processing.
# MuMu Player can be set to a fixed resolution; 540x960 (portrait) is a good trade-off between detail and inference
# speed.
# Fast frame in the match for ladder accounts (AdbController.nemu_an). False -> ADB only.
NEMU_POKAL = True
FRAME_WIDTH = 540
FRAME_HEIGHT = 960

# Region-of-interest boxes (x1, y1, x2, y2) in FRAME_WIDTH/HEIGHT coordinates.
# Calibrated on a real match screenshot (data/raw_frames/match_calibration_grid.png).
# Recalibrate when the emulator resolution changes!
ELIXIR_BAR_ROI = (175, 920, 520, 945)
# Recalibrated on a live match frame (data/raw_frames/diag_current.png) by edge detection on the hand card row;
# the old values were consistently ~110-115 px too far left (boxes overlapped the wrong neighbouring card).
HAND_CARD_ROIS = [
    (122, 800, 221, 915),  # Slot 1 (direkt rechts vom Chat/Emote-Button)
    (221, 800, 320, 915),  # Slot 2
    (320, 800, 414, 915),  # Slot 3
    (414, 800, 517, 915),  # Slot 4
]
NEXT_CARD_ROI = (10, 895, 90, 960)

# the arena is split into a grid for card placement (grid=(9,19) etc.)
GRID_COLS = 18
GRID_ROWS = 32
ARENA_ROI = (15, 15, 530, 755)  # Spielfeld-Bereich von Basislinie bis Basislinie, ohne UI-Leisten

# Path to trained YOLO weights for hand card pipeline tests (COCO base model, detects no game objects,
# pipeline test only).
YOLO_WEIGHTS_PATH = "models/checkpoints/yolov8n.pt"

# Troop/tower detector (KataCR, github.com/wty-yy/KataCR, MIT licence).
# The weights are downloaded by the installer (see README) to this place.
KATACR_DETECTOR_PATHS = [
    "models/checkpoints/katacr_detector1.pt",
    "models/checkpoints/katacr_detector2.pt",
]
# KataCR was trained at 1080x2400 (aspect 0.45), this setup runs at 540x960 (aspect 0.5625) for fast screenshots.
# If detection quality is poor at 540x960: try MuMu at 1080x2400 (AdbController.set_display_override) and recalibrate
# ALL ROIs above.
#
# The value decides from which confidence a detected unit is reported at all. At 0.5 the bot simply missed real units.
# Counted over three live frames:
#
#     threshold 0.50 ->  8 troops
#     threshold 0.30 -> 11 troops  (+38 %)
#     threshold 0.25 -> 12 troops  (+50 %)
#
# The extra ones are real units (scores 0.42-0.48), not ghosts. A missed enemy win condition costs a tower, a false
# detection three elixir. Side assignment via health bars sorts out own units anyway.
#
# 0.30 instead of 0.25, because between the two only one building at 0.31 was gained; the gain flattens, the risk
# does not.
TROOP_DETECTION_CONFIDENCE = 0.30

# Fixed positions of the 6 towers (3 own, 3 enemy) in FRAME_WIDTH/HEIGHT coordinates. Towers never move, so one fixed
# slot per tower is enough to map detections across frames to the same tower (persistent HP tracking: no detected bar
# means "tower destroyed" = 0 % instead of just vanishing).
# Calibrated on data/raw_frames/troop_overlay_test.png.
TOWER_SLOTS = {
    "enemy_king": (270, 113),
    "enemy_left": (128, 195),
    "enemy_right": (411, 195),
    "own_king": (269, 661),
    "own_left": (128, 587),
    "own_right": (411, 586),
}
# After this many consecutive frames WITHOUT a detected HP bar the tower counts as destroyed (0 %);
# small tolerance against single missed frames.
TOWER_DEAD_AFTER_MISSED_FRAMES = 3

# BUT ONLY IF THE TOWER WAS ALREADY LOW.
#
# Over 9048 moves a tower fell to 0 and was later read with health again in the same match 4168 times, against 4 zeros
# that stayed. Before 99.8 % of these false zeros the bar was above 0.35 (median 1.0).
#
# Cause: units in front of the tower hide the bar AND the tower body; three missed frames were enough. A full tower does
# not vanish in three seconds. So:
#   - last read <= TOWER_TOT_NUR_UNTER   -> dead after 3 missed frames
#   - last read <= TOWER_TOT_SPAET_UNTER -> only after TOWER_TOT_SPAET_FRAMES
#   - last read higher                   -> never from absence alone
# 0.15 instead of 0.35: a tower under fire at 0.31 would have been "destroyed" by one bar read as empty. A real tower
# death almost always passes visible values under 0.15; otherwise TOWER_TOT_SPAET_UNTER catches it.
TOWER_TOT_NUR_UNTER = 0.15
TOWER_TOT_SPAET_UNTER = 0.60
TOWER_TOT_SPAET_FRAMES = 20

# Fixed, TIGHT ROIs (x1,y1,x2,y2) only around the HP number itself, WITHOUT the level badge next to it, which merged
# into earlier OCR reads (e.g. "4"+"1750" -> "11250"). The number is always at the same place relative to its tower.
# Calibrated on a live match frame (data/raw_frames/diag_bugcheck.png).
# own_right and enemy_king are estimates (not visible/undamaged in that frame), derived from the other 4 slots and not
# yet verified on a real frame.
TOWER_HP_TEXT_ROIS = {
    "enemy_left": (93, 135, 158, 153),
    "enemy_right": (400, 135, 455, 153),
    "enemy_king": (246, 177, 311, 194),  # estimate, still to verify (undamaged in the calibration frame)
    "own_left": (115, 588, 175, 604),
    "own_right": (398, 587, 458, 603),  # estimate, still to verify (covered in the calibration frame)
    "own_king": (245, 725, 310, 742),
}

# The time left top right ("time left: 2:25"). The box sits at x=445..540, the digits in its lower half.
#
# Without the time the bot does not know whether double elixir is running, and that changes half the strategy: saving
# is right in the first half, a mistake in the second.
RESTZEIT_ROI = (448, 30, 540, 62)

# remaining seconds from which double elixir runs (regular time)
DOPPELTES_ELIXIR_AB = 60

# how often (seconds) the main loop pulls a new screenshot
LOOP_INTERVAL_SECONDS = 0.3

# recording folder for the behaviour cloning data set
RECORDING_DIR = "data/recordings"
RAW_FRAMES_DIR = "data/raw_frames"
LABELS_DIR = "data/labels"

# Elixir cost of the cards in the current battle deck (for the autoplay policy).
# When the deck changes, update here AND in data/card_templates/ (see card_recognition.py).
CARD_COSTS = {
    "skeleton": 1,
    "cannon": 3,
    "archer": 3,
    "arrows": 3,
    "fireball": 4,
    "musketeer": 4,
    "giant": 5,
    "elite_barbarians_evo": 6,
    # Win condition card: without an entry here the card counts as unaffordable and is never played, even if detection
    # reads it correctly.
    "hog_rider": 4,
    # Spell replacement in the default deck. See DECK_KARTEN below.
    "zap": 2,
    # Cycle deck cards. Without an entry taktik._kosten used 5 and a 1-elixir card counted as expensive.
    "ice_golem": 2,
    "ice_spirit": 1,
    "the_log": 2,
}

# ---------------------------------------------------------------------------
# Default deck (read from the battle deck screen of every profile, not guessed)
# ---------------------------------------------------------------------------
# Average cost 3.4. Only templates of deck cards belong in data/card_templates/ (others are kept elsewhere),
# so detection never offers a card that is not in the hand.
DECK_KARTEN = [
    "hog_rider", "cannon", "archer", "musketeer",
    "fireball", "skeleton", "elite_barbarians_evo", "zap",
]

# ONE DECK PER ACCOUNT.
#
# Every bot is its own process and sets its deck at start (aktiviere_account, called in learn.run); afterwards hand
# detection, cycle and side assignment read config.DECK_KARTEN as before. Decks come from config.local.json
# (ladder.deck).
DECK_BISHER = list(DECK_KARTEN)
DECK_26 = [
    "hog_rider", "musketeer", "cannon", "ice_golem",
    "ice_spirit", "skeleton", "fireball", "the_log",
]
# The configured deck must match the real one: with a wrong deck 19.8 % of the hand slots were "unknown" (4 %
# with the right one), three times the whole hand, and the fallback played slots blindly.
DECK_3_MISCH = [
    "hog_rider", "musketeer", "cannon", "ice_golem",
    "ice_spirit", "skeleton", "fireball", "elite_barbarians_evo",
]
# Cycle deck variant (DECK_26).
DECK_JE_ACCOUNT = {_slot(k): list(_lad(k).get("deck") or DECK_BISHER) for k in _LADDER}

# More of one strong card on selected slots (ladder.more_elite_barbarians, see taktik._eb_mehr):
#   - rule 2 (that card only for defence) and 3 (win condition before it in the counter) off,
#   - in the counter push it goes before the win condition (the defenders follow as support),
#   - out of nothing it leads from EB_MEHR_AB elixir (double elixir: -1), otherwise the win condition stays first.
# Measure: karte=elite_barbarians_evo per match in the ladder log, trophies before/after.
EB_MEHR_SLOTS = ("1", "2")
# 9.0 almost never fired (the bot plays from threshold 7) -> 7.0 (double elixir 6.0).
EB_MEHR_AB = 7.0
AKTIVER_SLOT = ""

# The REAL card levels per account.
#
# Why it matters: the tactics used to calculate with level 11 everywhere (tournament standard). A zap at
# level 8 deals 133 damage, at level 11 192; calculating with 192 takes units for dead that still stand.
# For a card whose whole point is killing cheap troops just barely, that decides success or failure.
DECK_LEVEL = {_slot(k): {c: int(v) for c, v in (_lad(k).get("card_levels") or {}).items()} for k in _LADDER}

# What level do the tactics use when they do not know the account? The LOWEST of all. Underrating is the
# benign error here: the bot wrongly thinks a unit survives and plays one card more. Overrating means
# casting a spell that kills nothing, wasted elixir.
DECK_LEVEL_VORSICHTIG = {
    karte: min([werte[karte] for werte in DECK_LEVEL.values() if karte in werte] or [7])
    for karte in DECK_KARTEN
}

# READ LEVELS take precedence.
#
# Card levels are individual and change with every upgrade, so the fixed list above goes stale. kartenlevel.py reads the
# levels from the battle deck screen (kartenlevel_lesen.py), stored in data/kartenlevel.json, and they are laid over
# the list at every bot start.
KARTENLEVEL_DATEI = "data/kartenlevel.json"


def _abgelesene_level_einspielen(pfad: str = KARTENLEVEL_DATEI) -> None:
    import json
    import os
    if not os.path.isabs(pfad):
        pfad = os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "runtime"), pfad)
    try:
        with open(pfad, encoding="utf-8") as f:
            daten = json.load(f)
    except (OSError, ValueError):
        return
    for konto, eintrag in daten.items():
        stufen = eintrag.get("level", {}) if isinstance(eintrag, dict) else {}
        DECK_LEVEL.setdefault(str(konto), {}).update(
            {karte: int(stufe) for karte, stufe in stufen.items()})


_abgelesene_level_einspielen()


def _ersatzlevel(karte: str, standard: int) -> int:
    """Level for a card that has not been read (yet).

    The lowest level of the account, but never below the start level of the rarity (a legendary starts at level 9; a
    placeholder of 7 is a level that does not exist for it).
    """
    try:
        from .kartendaten import karte as _karte
        from .kartenlevel import MINDESTLEVEL
        seltenheit = (_karte(karte) or {}).get("seltenheit")
        return max(standard, MINDESTLEVEL.get(seltenheit, 1))
    except Exception:  # noqa: BLE001 -- without card data as before
        return standard


def aktiviere_account(slot: str) -> None:
    """Set deck and card levels of this account for the running process.

    Every bot runs as its own process (one account per learn.py). After the call, hand recognition, cycle,
    side assignment and kartendaten.deck_level read exactly this account's deck and levels.
    """
    global DECK_KARTEN, DECK_LEVEL_VORSICHTIG, AKTIVER_SLOT
    AKTIVER_SLOT = str(slot)  # see taktik._eb_mehr
    DECK_KARTEN = list(DECK_JE_ACCOUNT.get(slot, DECK_BISHER))
    stufen = DECK_LEVEL.get(slot, {})
    standard = min(stufen.values()) if stufen else 7
    DECK_LEVEL_VORSICHTIG = {karte: stufen[karte] if karte in stufen
                             else _ersatzlevel(karte, standard)
                             for karte in DECK_KARTEN}
    # remove the war card costs again (see aktiviere_kriegsdeck)
    for karte in list(CARD_COSTS):
        if karte not in _GRUNDKOSTEN:
            del CARD_COSTS[karte]
    # Deck cards outside the base table (any other deck): cost from ladder.card_costs, else KARTEN_KOSTEN. Without
    # an entry a card counts as unaffordable and is never played. The policy vocabulary stays fixed (see policy_net).
    for karte in DECK_KARTEN:
        kosten = karte_kosten(karte, slot)
        if kosten is not None:
            CARD_COSTS.setdefault(karte, kosten)


# CLAN WAR DECKS.
#
# In clan war every account plays four own war decks, each once per day (read in the war deck editor). Deck 1 is the
# normal deck; the game filled decks 2-4 with low cards.
#
# The hand templates of these cards live separately in data/card_templates/krieg/ and are only loaded for a war
# battle, so they do not get in the way of ladder detection.
#
# Names follow the card database (role, cost and values come from there). Unsure: "berserker" (2 elixir, hero slot)
# and "stein_werfer" (4 elixir, rare, carries a boulder; name unknown, not in the database).
KRIEGSDECKS: dict[str, dict[int, list[str]]] = {
    _slot(k): {int(n): list(deck) for n, deck in (_lad(k).get("war_decks") or {}).items()} for k in _LADDER}
# cost as read in the editor (the drop number top left on the card)
KRIEG_KOSTEN = {
    "arrows": 3, "prince": 5, "goblin_curse": 2, "valkyrie": 4,
    "spear_goblins": 2, "flying_machine": 4, "bomb_tower": 4, "goblin_cage": 4,
    "inferno_tower": 5, "giant": 5, "mini_pekka": 4, "stein_werfer": 4,
    "wizard": 5, "tombstone": 3, "mega_minion": 3, "goblin_hut": 4,
    "rocket": 6, "berserker": 2, "barbarians": 5, "electro_spirit": 1,
    "fire_spirit": 1, "minions": 3, "skeleton_dragons": 4, "knight": 3,
    "goblins": 2, "bomber": 2,
    "pekka": 7, "goblin_barrel": 3, "guards": 3, "dark_prince": 4,
    "skeleton_army": 3, "witch": 5, "baby_dragon": 4,
}
KRIEG_LEVEL = {_slot(k): {c: int(v) for c, v in (_lad(k).get("war_levels") or {}).items()} for k in _LADDER}
# Elixir cost of common cards, so any deck can be configured without code changes. ladder.card_costs in
# config.local.json overrides or adds entries per account. Evolution cards use the base card's cost ("_evo" suffix).
KARTEN_KOSTEN = {
    "skeleton": 1, "skeletons": 1, "ice_spirit": 1, "fire_spirit": 1, "electro_spirit": 1, "heal_spirit": 1,
    "zap": 2, "the_log": 2, "giant_snowball": 2, "barbarian_barrel": 2, "rage": 2, "goblins": 2, "spear_goblins": 2,
    "bomber": 2, "ice_golem": 2, "bats": 2, "wall_breakers": 2, "goblin_curse": 2, "berserker": 2,
    "arrows": 3, "archer": 3, "archers": 3, "knight": 3, "minions": 3, "mega_minion": 3, "goblin_gang": 3,
    "skeleton_army": 3, "guards": 3, "tombstone": 3, "cannon": 3, "firecracker": 3, "princess": 3,
    "ice_wizard": 3, "miner": 3, "bandit": 3, "royal_ghost": 3, "dart_goblin": 3, "goblin_barrel": 3,
    "elixir_golem": 3, "royal_delivery": 3, "skeleton_barrel": 3, "earthquake": 3, "tornado": 3, "little_prince": 3,
    "void": 3,
    "fireball": 4, "musketeer": 4, "valkyrie": 4, "mini_pekka": 4, "hog_rider": 4, "baby_dragon": 4,
    "dark_prince": 4, "hunter": 4, "lumberjack": 4, "magic_archer": 4, "electro_wizard": 4, "night_witch": 4,
    "inferno_dragon": 4, "flying_machine": 4, "zappies": 4, "battle_healer": 4, "furnace": 4, "bomb_tower": 4,
    "tesla": 4, "mortar": 4, "goblin_cage": 4, "freeze": 4, "poison": 4, "skeleton_dragons": 4, "phoenix": 4,
    "mother_witch": 4, "goblin_drill": 4, "battle_ram": 4, "golden_knight": 4, "skeleton_king": 4, "mighty_miner": 4,
    "giant": 5, "prince": 5, "wizard": 5, "witch": 5, "executioner": 5, "bowler": 5, "barbarians": 5,
    "minion_horde": 5, "rascals": 5, "balloon": 5, "graveyard": 5, "ram_rider": 5, "cannon_cart": 5,
    "electro_dragon": 5, "royal_hogs": 5, "inferno_tower": 5, "goblin_hut": 5, "archer_queen": 5, "monk": 5,
    "royal_giant": 6, "elite_barbarians": 6, "giant_skeleton": 6, "sparky": 6, "rocket": 6, "lightning": 6,
    "x_bow": 6, "elixir_collector": 6, "goblin_giant": 6,
    "pekka": 7, "mega_knight": 7, "electro_giant": 7, "lava_hound": 7, "royal_recruits": 7, "barbarian_hut": 7,
    "golem": 8, "three_musketeers": 9,
}
DECK_KOSTEN = {_slot(k): {c: int(v) for c, v in (_lad(k).get("card_costs") or {}).items()} for k in _LADDER}


def karte_kosten(karte: str, slot: str | None = None) -> int | None:
    """Elixir cost of a card: account override, war table, general table; None if unknown."""
    eigene = DECK_KOSTEN.get(str(slot), {}) if slot is not None else {}
    for name in (karte, karte.removesuffix("_evo")):
        for tabelle in (eigene, KRIEG_KOSTEN, KARTEN_KOSTEN):
            if name in tabelle:
                return int(tabelle[name])
    return None


KRIEG_VORLAGEN = "data/card_templates/krieg"
_GRUNDKOSTEN = frozenset(CARD_COSTS)


def aktiviere_kriegsdeck(slot: str, nummer: int) -> list[str] | None:
    """Set war deck `nummer` (1-4) for the next match. None if no war deck is configured for this account; then
    everything stays as it is. Back to the normal deck with aktiviere_account(slot).

    The war card costs go into CARD_COSTS ONLY for the duration of the war game (without an entry a card counts
    as unaffordable and is never played). The policy vocabulary is not affected; it is fixed once at import
    of policy_net.
    """
    global DECK_KARTEN, DECK_LEVEL_VORSICHTIG
    deck = KRIEGSDECKS.get(str(slot), {}).get(int(nummer))
    if not deck:
        return None
    DECK_KARTEN = list(deck)
    for karte in DECK_KARTEN:
        if karte in KRIEG_KOSTEN:
            CARD_COSTS.setdefault(karte, KRIEG_KOSTEN[karte])
    stufen = {**DECK_LEVEL.get(str(slot), {}), **KRIEG_LEVEL.get(str(slot), {})}
    standard = min(stufen.values()) if stufen else 7
    DECK_LEVEL_VORSICHTIG = {karte: stufen[karte] if karte in stufen
                             else _ersatzlevel(karte, standard)
                             for karte in DECK_KARTEN}
    return DECK_KARTEN

# Placeholder: must be calibrated from a real lobby screenshot. Until then the bot does not queue
# automatically but waits.
BATTLE_BUTTON_POS = (270, 750)  # "battle" button on the main screen

# Second generic tap point lower down for bottom-anchored confirmation overlays (reward path, some chest/event
# popups) as the third escalation step: the battle tap (270,750) is too high for them. The bot once sat in "QUEUE" for
# over an hour behind such an overlay.
# (270, 925) hit the background instead of the button on one dialog type: its O.K. spans y=860..905 (yellow/orange,
# BGR ~50,190,250), at y=925 there is dark blue background (BGR ~109,28,31).
GENERIC_BOTTOM_OK_POS = (270, 880)

# There are at least two dialog types with buttons at different heights:
#
#   "choose decoration"          O.K. from y=860 to y=905  -> centre 880
#   card info / arena overview   O.K. from y=896 to y=954  -> centre 925
#
# Measured by colour mask on a live frame where all accounts were stuck. With one fixed value none of them got out.
#
# So do not guess ONE position but tap both known ones in turn. A mistap costs nothing, a dialog left open costs the
# whole account until the next check.
GENERIC_BOTTOM_OK_POSITIONS = ((270, 925), (270, 880))

# Grid rows where the bot may place (own half, without the king tower field). row 0 = top (enemy), row GRID_ROWS-1 =
# bottom (own). Measured with setzbereich_testen.py, not estimated.
#
# With (20, 30) attackers were placed about four and a half tiles BEHIND the bridge, about two and a half seconds of
# walking in which the enemy sees them coming.
#
# The test placed a card in every row and checked whether the elixir dropped (move accepted):
#
#     row 20 (y=489)  elixir 7.0 -> 3.5   ACCEPTED
#     row 19 (y=465)  elixir 4.5 -> 4.5   rejected (hand card too expensive, no evidence against the row)
#     row 18 (y=442)  elixir 5.5 -> 2.5   ACCEPTED
#     row 17 (y=419)  elixir 3.5 -> 1.5   ACCEPTED
#     row 16 (y=396)  elixir 3.5 -> 1.5   ACCEPTED
#
# Row 16 is the river line itself; the game probably snaps to the next allowed tile. That is not relied on: 17 is the
# frontmost row that counts as safe.
PLACEMENT_ROW_RANGE = (17, 30)

# How far forward may a DEFENDER stand?
#
# Allowed from row 17, but not sensible: a musketeer at the bridge is out of range of the own tower and
# gets picked off alone. So defence happens further back, under tower cover.
VERTEIDIGUNG_ROW_MIN = 20
PLACEMENT_COL_RANGE = (1, GRID_COLS - 2)

# Post-match result screen: position of the "WINNER!" lettering.
# It is ALWAYS above the banner of the winning side: top = enemy (loss), bottom = you (win).
# Calibrated on data/raw_frames/live_check.png.
RESULT_TEXT_TOP_ROI = (130, 85, 400, 125)     # -> falls hier: Niederlage
RESULT_TEXT_BOTTOM_ROI = (130, 370, 400, 400)  # -> falls hier: Sieg
# "WINNER!" is coloured by team side: pink when the enemy (red side) wins, turquoise when you (blue side) win. Both
# colours are captured as separate ranges (a hue-independent test also fires on golden UI elements).
RESULT_TEXT_HSV_RANGES = [
    ((130, 20, 180), (170, 120, 255)),   # pink (Gegner gewinnt)
    ((80, 80, 180), (110, 255, 255)),    # tuerkis (du gewinnst)
    ((10, 140, 220), (30, 255, 255)),  # gold/orange (variant with crown chest reward)
]
RESULT_TEXT_MIN_PIXEL_RATIO = 0.15  # share of matching pixels from which text counts as recognised
RESULT_OK_BUTTON_POS = (352, 870)  # "OK" button, NOT the screen centre (in the "play again"+"OK" variant there is a gap between both buttons)
# "Play again" requeues directly (skips the lobby navigation), so it is the more reliable/faster way into the next
# match than O.K. + battle. Calibrated on the same frame as RESULT_OK_BUTTON_POS.
REPLAY_BUTTON_POS = (185, 870)  # "Erneut spielen"-Button
# Second, independent signal against false alarms (e.g. the battle deck screen has similar pink shares as the loss
# text): the colour of the O.K. button, which only appears on the result screen. Checked as a BAND instead of a single
# pixel, because there are at least 2 layouts (only "O.K." centred, or "play again" + "O.K." next to each other).
# SEVERAL colours instead of one: the game re-themes the UI for seasonal events (e.g. an ice theme with red/blue
# swapped). With only ONE fixed colour the bot got stuck on the result screen. Known variants are collected here
# instead of recalibrating for every event.
RESULT_OK_BUTTON_BGR_VARIANTS = [
    (255, 175, 78),  # normal colouring
    (78, 175, 255),  # ice/seasonal event (red/blue swapped)
]
RESULT_OK_BUTTON_TOLERANCE = 25
RESULT_OK_BUTTON_SEARCH_ROI = (60, 855, 480, 895)
RESULT_OK_BUTTON_MIN_PIXEL_RATIO = 0.05

# Fallback signal for win/loss if no "WINNER!" text is found (e.g. the variant with a "good game!" speech bubble
# instead of text): count golden crowns above each banner; the winning side always has more filled (golden) crowns.
# Calibrated on data/raw_frames/wait_check.png.
CROWN_TOP_ROI = (60, 140, 480, 235)
CROWN_BOTTOM_ROI = (60, 450, 480, 545)
CROWN_GOLD_HSV_LOW = (15, 120, 150)
CROWN_GOLD_HSV_HIGH = (35, 255, 255)

# where the trained policy is stored
POLICY_CHECKPOINT_PATH = "models/checkpoints/policy_net.pt"

# TRAINING ON MATCH RESULTS.
#
# The win/loss detection was once provably unreliable (two real result frames scored the wrong way round). Learning
# with a flipped sign hurts more than not learning, so training can be switched off here while matches are still
# counted and logged.
# On again after 31/31 labelled result frames were scored correctly (ergebnis_pruefen.py). Training only uses results
# from the result screen (see learn.py).
ERGEBNIS_TRAINING = True

# EXPERT ADVISOR (see profi_berater.py).
#
# A net trained on 2.5 M moves from 60,000 replay sides of a cycle deck. It sees the last moves of both sides with tile
# and age, elixir and hand and says: play now? which card? where?
#
#   "aus"       - do not load
#   "protokoll" - only log (PROFI lines in the log), change nothing
#   "rueckfall" - replaces the old policy where the tactics have no opinion; the card then goes on the expert tile
PROFI_BERATER = "rueckfall"
PROFI_SPIELEN_AB = 0.5  # P(expert plays within the next 1.5 s)
PROFI_KARTE_AB = 0.35  # minimum share of the card among the hand cards
PROFI_KACHEL_AB = 0.25  # expert tile only if the net is this sure

# EXPERIMENT: EXPERT TILE FOR CHEAP TROOPS FROM 10 %.
# If the expert fallback picks a troop and its tile is under 25 %, the rule put it in the back corner without a threat,
# for about half of all expert troops, although the expert wanted them forward in ~75 % of those cases. Experts play
# cheap troops only 5-11 % at the very back (bot 20-29 %), at the bridge 41-51 % (bot 8-17 %).
# Arm per match: (episode // 2) % 2, crosses cleanly with the fireball experiment (episode % 2). The threshold only
# applies to PROFI_KACHEL_BILLIG.
# DECIDED: 0.10 won 28 of 51 (55 %), 0.25 28 of 60 (47 %), 8.2 points, just above the limit. Cheap troops at the very
# back 27 % instead of 32 % (the mechanism works). Fall back to (0.25, 0.10) if the new state is >= 10 points worse
# after >= 30 matches.
PROFI_KACHEL_VERSUCH = (0.10,)
PROFI_KACHEL_BILLIG = frozenset({"skeleton", "ice_spirit", "ice_golem", "archer", "musketeer"})

# EXPERIMENT: RESERVE AFTER EXPENSIVE LEADERS (6 elixir).
# After such an attack the bot faced a serious threat (level >= 3) within 12 s with < 3 elixir in 33 % of cases, after a
# win condition attack in 17 %; 80 % of unanswered serious threats came at < 3 elixir. "reserve": leaders from 5 elixir
# (no win condition) need 3 instead of 1 elixir reserve, as a counter 2 instead of 0.
# Arm per match: (episode // 4) % 2, crosses fireball (episode % 2) and expert tile ((episode // 2) % 2).
# DECIDED: old 25 of 47 (53 %), reserve 22 of 43 (51 %), 2 points, no evidence. The old reserve stays.
EB_RESERVE_VERSUCH = ("alt",)

# EXPERIMENT: TOWER BAR BY BRIGHTNESS (troop_detector.BALKEN_ARM).
# The old reader took almost dead towers for full (11 HP -> 0.97, 212 HP -> 0.97); rules like "finish a tower under
# 25 %" or "a dying tower is worth the spell" could never fire. Because they fire now for the first time, as A/B:
# arm per match (episode // 2) % 2, crosses the reserve experiment ((episode // 4) % 2).
TURM_BALKEN_VERSUCH = ("alt", "hell")

# EXPERIMENT "MENSCH": three rules taken from human play (13 human vs 40 bot matches on the same account):
#   1. without a reason no filler move of the expert advisor under MENSCH_FUELLEN_AB elixir (human plays at a median
#      of 6.0, the bot at 4.5),
#   2. the expensive leader does not lead a push out of nothing (human 0.2 per match, all for defence; bot ~3 per
#      match, 77 % without a threat),
#   3. in the counter push the win condition goes before the more expensive leader.
# The bot data alone does NOT prove this (matches with many such attacks are won more often, probably because there
# is room for them only against weak enemies). So A/B: 2/3 of the matches "mensch", 1/3 "alt", switching every four
# matches (decoupled from the tower bar experiment, which switches every two).
MENSCH_VERSUCH = ("mensch", "mensch", "alt")

# EXPERIMENT: SIDE ASSIGNMENT AT THE RIVER (seiten.SEITEN_ARM).
# The bot took own troops just behind the bridge (rows 17-19) for enemies and defended against them: fallback to the
# frame middle y=480 instead of the river y=385, a too narrow bar window, level badge unused. Evidence and measurement:
# seiten.py. Arm per match (episode % 2), so it coincides neither with tower bar ((e//2)%2) nor with Mensch ((e//4)%3).
# Risk in arm "fluss": an enemy unit without a detected bar or badge counts as own in rows 17-19.
# Decision: >= 40 scored matches per arm; < 8 points = no evidence.
SEITEN_VERSUCH = ("alt", "fluss")

# EXPERIMENT "EigenOben" (seiten.EIGEN_OBEN_ARM): an own deck card in the ENEMY half counts as own up to 30 s after the
# own move of the same card in the same lane (otherwise 8 s). Findings and numbers: seiten.py.
# Switch every EIGHT matches ((match // 8) % 2) so it coincides with none of the other experiments. Metric: auswertung.py,
# table EigenOben, column FalOb/M (enemy moves of an own card on top, same lane, 8-30 s after the own move) and win rate.
#
# DECIDED (102 matches):
#   arm 30s: 49 matches, 39 % wins, FalOb/M 2.10, Leer/M 0.88
#   arm old: 53 matches, 32 % wins, FalOb/M 4.45, Leer/M 0.85
# Fake moves on top are halved, the win rate does not get worse (+7 points, under 8 = no evidence of better, but surely
# no harm). Always 30s from now on.
EIGEN_OBEN_VERSUCH = ("30s",)
MENSCH_FUELLEN_AB = 7.0

# TROPHY FLOOR: below it no more ladder matches, only clan tasks (per account: ladder.trophy_floor in
# config.local.json).
POKAL_UNTERGRENZE = dict(_konten.POKAL_UNTERGRENZE)

# CLAN WAR ONLY: with True the bot starts NO ladder match (no battle tap in the lobby, no "play again" and no battle
# tap on the result screen). It only does the clan tasks (war battles, requests) and then waits in the lobby. Set back
# to False for normal ladder matches.
NUR_CLANKRIEG = False
TEURE_RESERVE_PUSH = 3.0
TEURE_RESERVE_KONTER = 2.0

# Every rated result screen is stored here with time, account and rating, the basis for recognition and
# its tests.
ERGEBNIS_BILDER_DIR = "data/raw_frames/ergebnisse"
ERGEBNIS_BILDER_MAX = 2000

# From this elixir level an affordable non-spell card is ALWAYS forced instead of letting the policy "skip", to
# prevent leaking elixir at the cap (10).
# 5.0 because the policy picked 'skip' without exception after blind training, so every card came only from this
# threshold (four to eleven cards per match, all at 9-10 elixir). At 5.0 something is played after every cycle as soon
# as it is affordable, which matches the normal flow.
# From when an interruption of the match screen counts as a real match change and not as short flicker.
#
# Over 1123 interruptions flicker lasted at most 9 s, real changes 17 s in the median. 15 lies in between and only
# serves as a safety net; the actual feature is the PATH (via result screen or lobby), see learn.py.
FLACKER_GRENZE = 15.0

ELIXIR_FORCE_PLAY_THRESHOLD = 5.0

# ---------------------------------------------------------------------------
# EXPERIMENT: from which elixir level should the tactics be asked at all?
# ---------------------------------------------------------------------------
#
# The 5.0 above is a stopgap from when the policy decided first and always said "skip". Now the tactics decide first;
# the reason is gone, the side effect stayed. Over 17,855 observations:
#
#     elixir when the bot does nothing     share
#     0.5 - 1.5                            21.6 %
#     2.5 - 3.5                            52.1 %
#     above 5.5                            almost none
#     mean                                 3.06
#
# The bot was chronically broke: it could neither absorb a counter attack nor build a real push.
#
# Whether a higher threshold plays better is NOT proven by that (a bot acting less often also puts less pressure). So
# the threshold is chosen PER MATCH from this list, alternating by match number; every account plays both variants
# against the same enemy pool.
#
# Defence does NOT depend on it: taktik.akute_bedrohung() acts from threat level 3 at any elixir, and the emergency
# brake at 9.0 still prevents elixir from leaking at the cap.
#
# Evaluation: `.venv\Scripts\python.exe schwellenversuch.py`
# RESULT: 7.0 beat 5.0 (40 % vs 32 % wins, every account in the same direction). 7.0 vs 9.0: 35 % vs 30 % (218
# matches), under 8 points = no evidence for 9. 7.0 is the default; the VERSUCH line in the log stays so the
# evaluations keep running.
ELIXIR_SCHWELLE_VERSUCH = (7.0,)

# EXPERIMENT: HOW IS A CARD PLAYED? Alternating PER MOVE.
# "tippen" = tap the card, wait 0.35 s, tap the board.
# "ziehen" = one swipe from the card onto the board.
# Reason: 27-33 % of all moves did not arrive in the game (elixir did not drop, the card was still in hand). Measured
# with the ZUGPRUEFUNG lines in the log (zugpruefung.py). Per move instead of per match so it does not overlap with
# ELIXIR_SCHWELLE_VERSUCH.
# "ziehen" was not better (42/187 vs 41/199 fizzled) and was replaced by "halten": card and board pressed ~0.1 s each,
# one shell call (see AdbController.play_card).
ZUG_METHODE_VERSUCH = ("tippen", "halten")

# EXPERIMENT: HOW LONG DOES THE BOT REMEMBER ITS OWN MOVES? (taktik.EIGENE_GEDAECHTNIS_SEKUNDEN, 8 s.)
# Without a health bar the frame half decides after 8 s, and its border is at y=480 (row ~20) while the river is at
# y=397. Everything own between rows 17 and 20 then counts as an approaching enemy (73 defences against a unit of a card
# we had played ourselves at most 20 s before).
# Risk of 20 s: an IDENTICAL enemy card in the same lane is missed. Split via (match // 2) % 2.
# DECIDED: 8 s 18/46 (39 %), 20 s 14/39 (36 %), and defences 'against own' did not drop with 20 s. No evidence for
# 20 s, 8 s stays.
EIGENE_GEDAECHTNIS_VERSUCH = (8.0,)

# EXPERIMENT: FIREBALL IN THE SECOND HALF (placement.FEUERBALL_ARM).
# Alternating per match: "alt" (old rules) vs "zweite_haelfte" (in double elixir no win-condition bonus, tower + 0.9
# elixir of troop value is enough). Decided after >= 40 scored matches per arm on win rate, 3-crown losses and
# fireballs per match.
# DECIDED: old 87 of 224 (39 %), second half 83 of 226 (37 %), 2 points, no evidence. The old rules stay.
FEUERBALL_VERSUCH = ("alt",)

# EXPERIMENT: LOG CYCLE (taktik.log_zyklus, cycle deck). At full elixir (9.0) without the win condition, throw the
# log at the tower instead of placing a building/ranged unit into nothing. Arm every EIGHT matches ((episode // 8) % 2)
# so it coincides neither with sides (episode % 2) nor with tower bar ((episode // 2) % 2).
# Metric: crowns and tower damage per match, wins.
LOG_ZYKLUS_VERSUCH = ("log", "alt")

# EXPERIMENT: PUSH PLAN (cycle deck, plan "golem_hog").
# The win condition almost always walked ALONE (only 5 of ~190 got support within 3 s, because the 7.0 elixir threshold
# blocked every follow-up move), and the tank was wasted "for cycling" 121 times in 52 games.
# Arm "plan": tank on the win-condition tile, 1.0 s later the win condition, 0.4 s after that a cheap support card
# (optional); the follow-up steps bypass the elixir threshold. The tank is never cycled anymore.
# Arm every FOUR matches ((episode // 4) % 2), independent of the other experiments.
# Only on the accounts in PUSH_PLAN_KONTEN (decks with both cards).
# Only "plan": the old arm was measured already (1 win in 46 games); playing it in every other block would only cost
# trophies. Comparison before/after; "alt" stays as the way back: PUSH_PLAN_VERSUCH = ("plan", "alt").
PUSH_PLAN_VERSUCH = ("plan",)
PUSH_PLAN_KONTEN = tuple(s for s, deck in DECK_JE_ACCOUNT.items() if {"hog_rider", "ice_golem"} <= set(deck))


# ---------------------------------------------------------------------------
# Window mapping for the MuMu app cloner
# ---------------------------------------------------------------------------
# Without it ALL bots read the same screen (identical towers, time and hand in the frames the bots render): every bot
# reacted to another account's game and tapped blindly on its own.
#
# Cause: `_discover_display_id_for_user` finds the display by content ("first portrait display with an image") and
# cannot know WHOSE profile it sees. With three active profiles it returned the same ID for all. In addition
# WindowManager and SurfaceFlinger diverge.
#
# The WINDOWS window is unique: the app cloner gives every profile its own window with its own title. The mapping comes
# from config.local.json (ladder.window_title) and was verified by image comparison.
#
# Taps still go via ADB with WindowManager's mDisplayId, which is per profile and correct.
#
# The windows must stay visible (not minimised, not covered): GDI reads the screen content. If a window is minimised the
# path fails clearly and the bot falls back to ADB.
WINDOW_TITLE_BY_ANDROID_USER = {str(_emu(k)["android_user"]): str(_lad(k).get("window_title") or "")
                                for k in _LADDER if _emu(k).get("android_user") is not None}


# Which device runs the troop detector?
#
# Without a setting ultralytics picks CUDA. With the GPU full of the emulator (121 of 8192 MiB free) three bots with one
# YOLO model each fought over it: the call never returned and no card was placed.
#
# "cpu" is the safe default. Set "cuda" only if the GPU really has room.
# Measured:
#
#     CPU:  ~1400 ms per detection
#     GPU:     74 ms per detection        (19x faster, 381 MiB)
#
# With ~1.4 GB free on the GPU it is enough for three bots, and the gain is large: on the CPU the bot reacted to the
# situation of three seconds ago (1.4 s compute plus up to 1.5 s brake), enough for a fast unit to walk from the bridge
# to the tower.
#
# If the GPU fails (no memory left), the detector falls back to the CPU automatically, see TroopDetector.__init__.
# Better slow than blind.
DETECTOR_DEVICE = "cuda"

# Does the troop detector run at all?
#
# On the CPU one detection takes 1.43 s (two YOLO models in a row); called directly in the loop the bot stopped placing
# cards. Without the detector the bot keeps playing but sees no enemy troops, so the counter rules in taktik.py do not
# fire (the elixir brake, card cycle and push building work independently).
# The detector now runs concurrently (detector_thread.py) and no longer blocks the game loop. Without it the bot cannot
# defend (2 wins vs 9 losses in a test).
DETECTOR_AKTIV = True

# FAST FRAME CHECK (adb_controller.screenshot + schnellfoto_pruefung.py). Ladder bots read the MuMu fast frame in the
# match, and a passed check used to be valid for 90 s without cross-check. Foreign matches, foreign result screens,
# mixed frames and renderer smear appeared on ~2 % of the match frames (0 of 3429 with plain ADB). Every fast frame is
# now checked against the enemy head of the last ADB frame and for smear/seam; rejected -> ADB + new check.
# Way back: False.
SCHNELLFOTO_PRUEFUNG = True

# RIVER PHANTOM FILTER (state.gegner_labels). Buildings on the river (rows 15/16) are false detections; in some arenas
# bridge decoration is read as buildings (~680 of 3110 "enemy moves" on one account, 4 elixir each off the enemy
# estimate). Way back: False.
FLUSS_PHANTOM_FILTER = True
# COUNTER TIMING (taktik._konter_verbraucht). The rule "enemy counter to the win condition just used -> play it now"
# never fired because of display name vs label. Now with name matching and only if the counter is no longer on the
# board. Way back: False (= old, dead rule).
KONTER_ZEITPUNKT = True
