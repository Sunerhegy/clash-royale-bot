"""Recognises hand cards by template matching instead of a trained YOLO model.

Advantage: no labelled training set; the card images from the own battle deck screen
(data/card_templates/) are enough as reference.
Drawback: needs new templates when the deck changes (see build_templates_from_deck_screen()).
"""

from __future__ import annotations

import glob
import os

import cv2
import numpy as np

from . import config

TEMPLATE_DIR = "data/card_templates"
TEMPLATE_SIZE = (64, 64)


# inner crop without blue card frame/cost bubble; those look alike on all cards and would dilute the
# colour comparison
_INNER_MARGIN = 0.14


def _inner_crop(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    mx, my = int(w * _INNER_MARGIN), int(h * _INNER_MARGIN)
    return img[my:h - my, mx:w - mx]


def _features(img: np.ndarray) -> np.ndarray:
    resized = cv2.resize(_inner_crop(img), TEMPLATE_SIZE)
    hsv_hist = cv2.calcHist([cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)], [0, 1], None, [30, 32], [0, 180, 0, 256])
    cv2.normalize(hsv_hist, hsv_hist)
    return hsv_hist


def _gray_features(img: np.ndarray) -> np.ndarray:
    """Normalised greyscale image of the card art (no histogram). Cards that are not affordable right now are
    shown desaturated, so a hue/saturation comparison (see _features) is meaningless (hue is undefined at
    sat=0). A plain grey HISTOGRAM (no spatial information) is too weak: many portrait cards have similar
    brightness distributions and were confused reliably (e.g. giant read as barbarian). Instead the
    greyscale card itself (layout kept, crop+resize identical for template and live image) is compared by
    cross-correlation, which captures silhouette and face shape instead of only tone.
    """
    resized = cv2.resize(_inner_crop(img), TEMPLATE_SIZE)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray -= gray.mean()
    norm = np.linalg.norm(gray)
    if norm > 1e-6:
        gray /= norm
    return gray


def _avg_saturation(img: np.ndarray) -> float:
    hsv = cv2.cvtColor(_inner_crop(img), cv2.COLOR_BGR2HSV)
    return float(hsv[:, :, 1].mean())


# Below this mean saturation a card counts as "desaturated / not affordable"; calibrated on a live crop
# of a greyed card (~15-25) vs. coloured cards (~90-160).
_DESATURATED_THRESHOLD = 45.0

# IMAGE BEATS LOCK (see identify_hand): from this coloured score and margin on, a card booked as played counts as
# still in hand.
BILD_SCHLAEGT_SPERRE = 0.75
BILD_SPERRE_VORSPRUNG = 0.25


def _base_name(filename: str) -> str:
    """'cannon.png' -> 'cannon', 'elite_barbarians_evo_glow.png' -> 'elite_barbarians_evo'.
    Allows several template images per card (see _load_templates): some cards look different depending on
    state (e.g. evolution cards: glowing frame while evolution charges are available, normal art after;
    a single template only matches one of the two).
    """
    stem = os.path.splitext(os.path.basename(filename))[0]
    return stem.rsplit("_variant", 1)[0]


def _load_templates(template_dir: str = TEMPLATE_DIR) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    templates: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for path in glob.glob(os.path.join(template_dir, "*.png")):
        name = _base_name(path)
        img = cv2.imread(path)
        templates.setdefault(name, []).append((_features(img), _gray_features(img)))
    return templates


class CardRecognizer:
    def __init__(self, template_dir: str = TEMPLATE_DIR):
        self.template_dir = template_dir
        self.templates = _load_templates(template_dir)
        if not self.templates:
            raise RuntimeError(
                f"Keine Kartentemplates in {template_dir} gefunden. "
                f"Erst build_templates_from_deck_screen() ausfuehren."
            )
        self.sperre_aufgehoben: list[tuple[int, str, float, float]] = []

    def zusatzvorlagen_laden(self, ordner: str) -> int:
        """Add templates from a subfolder (clan war).

        War decks contain cards that never appear in ladder decks. Their templates live separately and are only
        loaded for a war battle; grundvorlagen() restores the old state. Returns the number of loaded cards.
        """
        if not os.path.isabs(ordner):
            ordner = os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "runtime"), ordner)
        dazu = _load_templates(ordner)
        for name, varianten in dazu.items():
            self.templates.setdefault(name, []).extend(varianten)
        return len(dazu)

    def grundvorlagen(self) -> None:
        self.templates = _load_templates(self.template_dir)

    def identify_ranked(self, crop: np.ndarray,
                        erlaubt: set[str] | None = None) -> tuple[str, float, float]:
        """Like identify(), additionally returns the margin to the second-best match.

        On a live frame detection was RIGHT in all four hand slots, but one slot (desaturated card) only reached
        0.232 and fell under the fixed greyscale threshold of 0.28, so it was rejected as 'unknown'. The second-best
        match was 0.141, a clear margin.

        An absolute threshold alone is the wrong criterion: what matters is whether ONE candidate is clearly ahead.
        identify_hand() evaluates this margin.
        """
        use_gray = _avg_saturation(crop) < _DESATURATED_THRESHOLD
        kandidaten = {n: v for n, v in self.templates.items()
                      if erlaubt is None or n in erlaubt} or self.templates
        scores: list[tuple[float, str]] = []
        if use_gray:
            feat = _gray_features(crop)
            for name, variants in kandidaten.items():
                scores.append((max(float(np.dot(feat.ravel(), g.ravel())) for _, g in variants), name))
        else:
            hist = _features(crop)
            for name, variants in kandidaten.items():
                scores.append((max(cv2.compareHist(hist, t, cv2.HISTCMP_CORREL) for t, _ in variants), name))
        if not scores:
            return "unknown", -1.0, 0.0
        scores.sort(reverse=True)
        vorsprung = scores[0][0] - scores[1][0] if len(scores) > 1 else scores[0][0]
        return scores[0][1], scores[0][0], vorsprung

    def identify(self, crop: np.ndarray) -> tuple[str, float]:
        """Returns (card name, confidence 0-1) for a hand card crop. Desaturated (unaffordable) cards are compared
        in greyscale instead of colour, see _gray_features().
        """
        use_gray = _avg_saturation(crop) < _DESATURATED_THRESHOLD

        best_name, best_score = "unknown", -1.0
        if use_gray:
            feat = _gray_features(crop)
            for name, variants in self.templates.items():
                score = max(float(np.dot(feat.ravel(), gray_t.ravel())) for _, gray_t in variants)
                if score > best_score:
                    best_name, best_score = name, score
        else:
            hist = _features(crop)
            for name, variants in self.templates.items():
                score = max(cv2.compareHist(hist, hsv_t, cv2.HISTCMP_CORREL) for hsv_t, _ in variants)
                if score > best_score:
                    best_name, best_score = name, score
        return best_name, best_score

    # (the assignment solver is a free function below the class)

    def _slot_scores(self, crop: np.ndarray, erlaubt: set[str] | None) -> dict[str, float]:
        """Score of EVERY allowed candidate for a hand slot."""
        use_gray = _avg_saturation(crop) < _DESATURATED_THRESHOLD
        kandidaten = {n: v for n, v in self.templates.items()
                      if erlaubt is None or n in erlaubt} or self.templates
        if use_gray:
            feat = _gray_features(crop)
            return {name: max(float(np.dot(feat.ravel(), g.ravel())) for _, g in variants)
                    for name, variants in kandidaten.items()}
        hist = _features(crop)
        return {name: max(cv2.compareHist(hist, t, cv2.HISTCMP_CORREL) for t, _ in variants)
                for name, variants in kandidaten.items()}

    def identify_hand(
        self, frame: np.ndarray, min_confidence: float = 0.55, min_confidence_gray: float = 0.28,
        elixir: float | None = None, ausgeschlossen: set[str] | None = None,
        aufhebbar: set[str] | None = None
    ) -> list[tuple[str, float]]:
        """Two thresholds, because colour histogram correlation (min_confidence) and greyscale cross-correlation
        (min_confidence_gray, see _gray_features) use different scales; the latter rarely exceeds ~0.4 even for a
        clear match.

        THE FOUR SLOTS ARE DECIDED TOGETHER, NOT ONE BY ONE.

        The hand is not four independent images but a choice of FOUR DIFFERENT cards out of eight. If a card is
        surely in slot 2, it drops out for slot 3, and there the second-best candidate wins instead of nothing.

        So the best of all assignments of four slots to four different cards is searched. With eight cards that is
        1680 options, nothing for the computer.

        `ausgeschlossen` are cards that CANNOT be in hand right now because they were played less than four moves
        ago (see zyklus.py). That is a game rule, not an estimate, and cuts the candidates from eight to five.
        """
        crops, grau_flags, erlaubte, scores, gesperrt_scores = [], [], [], [], []
        for roi in config.HAND_CARD_ROIS:
            x1, y1, x2, y2 = roi
            crop = frame[y1:y2, x1:x2]
            grau = _avg_saturation(crop) < _DESATURATED_THRESHOLD
            moeglich = _moegliche_karten(grau, elixir)
            # IMAGE BEATS LOCK: locked cards whose move is long enough ago are scored as well, see below.
            pruefen = {n for n in (aufhebbar or ())
                       if n in self.templates and (moeglich is None or n in moeglich)}
            gesperrt_scores.append(self._slot_scores(crop, pruefen) if pruefen and not grau else {})
            if ausgeschlossen:
                gekuerzt = {n for n in (moeglich or set(self.templates))
                            if n not in ausgeschlossen}
                # An empty set would be worse than no restriction; then the move bookkeeping went wrong.
                moeglich = gekuerzt or moeglich
            crops.append(crop)
            grau_flags.append(grau)
            erlaubte.append(moeglich)
            scores.append(self._slot_scores(crop, moeglich))

        zuordnung = _beste_zuordnung(scores)

        results = []
        for i, name in enumerate(zuordnung):
            grau = grau_flags[i]
            if name is None:
                results.append(("unknown", 0.0))
                continue
            score = scores[i].get(name, -1.0)
            # lead over the best NOT assigned candidate of the same slot
            andere = [v for n, v in scores[i].items()
                      if n != name and n not in zuordnung]
            vorsprung = score - max(andere) if andere else score
            threshold = min_confidence_gray if grau else min_confidence

            # Second way to accept: the match is accepted even below the absolute threshold if it has a clear margin over the
            # second-best candidate. The candidates are limited to the eight cards of the own deck anyway (templates exist only
            # for those), so a clear margin is meaningful there.
            #
            # Why it matters: a hand card rejected as 'unknown' cannot be played. With half a hand the bot kept playing the one
            # recognised card.
            untergrenze, min_vorsprung = (0.15, 0.05) if grau else (0.35, 0.10)
            akzeptiert = score >= threshold or (score >= untergrenze and vorsprung >= min_vorsprung)
            results.append((name if akzeptiert else "unknown", score))

        # IMAGE BEATS LOCK. The lock "played less than four moves ago" only holds if the move really arrived. If it did
        # not and the move check missed it, the card sat unplayable as "unknown" in the slot and the cycle model filled in
        # the next card there (the next play put a spell on the own side). For 2-23 % of "ok" moves of expensive cards the
        # elixir did not drop. A coloured score >= 0.75 with a 0.25 margin over every allowed card is safe (right card
        # 0.7-0.96, best wrong one <= 0.55).
        self.sperre_aufgehoben = []
        for i, extra in enumerate(gesperrt_scores):
            if not extra:
                continue
            karte, wert = max(extra.items(), key=lambda kv: kv[1])
            rest = max(scores[i].values()) if scores[i] else 0.0
            if (wert >= BILD_SCHLAEGT_SPERRE and wert - rest >= BILD_SPERRE_VORSPRUNG
                    and karte not in [n for n, _ in results]):
                results[i] = (karte, wert)
                self.sperre_aufgehoben.append((i, karte, round(wert, 2), round(rest, 2)))

        return _ohne_dopplungen(results)


def _beste_zuordnung(scores: list[dict[str, float]]) -> list[str | None]:
    """Assigns four DIFFERENT cards to four hand slots.

    Wanted is the assignment with the highest total score. The method is deliberately brute force, trying
    all options, because the set is tiny: eight cards on four slots are 1680 combinations, and elixir and
    cycle limits leave far fewer candidates in practice. A Hungarian algorithm would not be faster here,
    only harder to read.

    Slots without any candidate get None.
    """
    n = len(scores)
    bestes = [None] * n
    beste_summe = float("-inf")

    def suche(i: int, belegt: frozenset, gewaehlt: list, summe: float) -> None:
        nonlocal bestes, beste_summe
        if i == n:
            if summe > beste_summe:
                beste_summe = summe
                bestes = list(gewaehlt)
            return
        # upper bound: not reachable even with the best remainder? then prune this branch
        rest = sum(max(s.values()) if s else 0.0 for s in scores[i:])
        if summe + rest <= beste_summe:
            return
        kandidaten = sorted(((v, k) for k, v in scores[i].items()
                             if k not in belegt), reverse=True)
        if not kandidaten:
            gewaehlt.append(None)
            suche(i + 1, belegt, gewaehlt, summe)
            gewaehlt.pop()
            return
        for wert, name in kandidaten:
            gewaehlt.append(name)
            suche(i + 1, belegt | {name}, gewaehlt, summe + wert)
            gewaehlt.pop()

    suche(0, frozenset(), [], 0.0)
    return bestes


# How much uncertainty is in the read elixir value.
#
# The elixir bar is estimated from the image, accurate to about half an elixir. Without this margin the
# restriction below would decide wrongly right at the edge, at 4.0 elixir and a 4-cost card.
_ELIXIR_UNSCHAERFE = 0.5


def _moegliche_karten(grau: bool, elixir: float | None) -> set[str] | None:
    """Which cards can be in this slot at all?

    THE STRONGEST LEVER OF THE RECOGNITION.

    The game greys out a card you cannot afford right now. The colouring of the crop thus says something hard about
    the cost:

        greyed out  ->  cost > current elixir
        coloured    ->  cost <= current elixir

    The loop reads the elixir right before hand recognition anyway, so half of the candidates drop out before any
    comparison.

    Why it is needed: COLOURED cards are recognised practically always right (scores 0.6 to 0.9). All errors happen
    on greyed-out cards, where normalised greyscale images are compared and a card with a big bright spot correlates
    with almost any bright spot (one card showed up in 23 % of all slots instead of the expected 12.5 %).

    Returns None if no elixir value is available; then everything stays as before.
    """
    if elixir is None:
        return None
    # Only cards from the actual deck. CARD_COSTS also lists giant and arrows for historical reasons; neither
    # is in a deck anymore, so they cannot appear in a hand.
    deck = set(getattr(config, "DECK_KARTEN", config.CARD_COSTS))
    if grau:
        moeglich = {n for n in deck
                    if config.CARD_COSTS.get(n, 5) > elixir - _ELIXIR_UNSCHAERFE}
    else:
        moeglich = {n for n in deck
                    if config.CARD_COSTS.get(n, 5) <= elixir + _ELIXIR_UNSCHAERFE}
    # an empty set would be worse than no restriction
    return moeglich or None


def _ohne_dopplungen(ergebnisse: list[tuple[str, float]]) -> list[tuple[str, float]]:
    """The same card cannot be in hand twice.

    Not a heuristic but a game rule: four of eight different cards are in hand, never the same one twice. Every
    duplicate is surely a misrecognition.

    Over 297 hands 8.1 % contained a duplicate, 20 of the 24 cases the same "magnet" template whose bright image
    correlates with slots holding something else. The damage is concrete: the bot taps the slot and plays something
    else at a spot chosen for a spell.

    Handling: of two equal matches the higher score stays, the other counts as unrecognised. Better one card fewer
    that can be played safely than one that is not there. If too much drops out, the fallback in the game loop
    applies (see learn.py).
    """
    bester_slot: dict[str, int] = {}
    for i, (name, score) in enumerate(ergebnisse):
        if name == "unknown":
            continue
        vorher = bester_slot.get(name)
        if vorher is None or score > ergebnisse[vorher][1]:
            if vorher is not None:
                ergebnisse[vorher] = ("unknown", ergebnisse[vorher][1])
            bester_slot[name] = i
        else:
            ergebnisse[i] = ("unknown", score)
    return ergebnisse


def build_templates_from_deck_screen(
    deck_screenshot_path: str, card_boxes: dict[str, tuple[int, int, int, int]], out_dir: str = TEMPLATE_DIR
) -> None:
    """Helper to rebuild templates from a battle deck screenshot when the deck changes.
    card_boxes: {card name: (x1,y1,x2,y2)}.
    """
    os.makedirs(out_dir, exist_ok=True)
    img = cv2.imread(deck_screenshot_path)
    for name, (x1, y1, x2, y2) in card_boxes.items():
        cv2.imwrite(os.path.join(out_dir, f"{name}.png"), img[y1:y2, x1:x2])


if __name__ == "__main__":
    # Tests card recognition on a real match screenshot:
    # python -m engine.ladder.card_recognition data/raw_frames/match_calibration.png
    import sys

    recognizer = CardRecognizer()
    frame = cv2.imread(sys.argv[1] if len(sys.argv) > 1 else "data/raw_frames/match_calibration.png")
    for i, (name, score) in enumerate(recognizer.identify_hand(frame), start=1):
        print(f"Slot {i}: {name} (confidence={score:.2f})")
