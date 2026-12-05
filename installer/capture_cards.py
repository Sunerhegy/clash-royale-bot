"""Capture hand card templates for your own ladder deck.

The ladder engine recognises hand cards by comparing them with small images of your deck's cards. The repo only
ships images for a few cards, so run this once per ladder account (and again after changing the deck):

  .venv\\Scripts\\python.exe installer\\capture_cards.py --account account-1

Start a training match or a friendly battle in the game on that account. The tool takes a frame the same way the
bot does, cuts out the 4 hand cards and asks which deck card each slot shows. Repeat with new hands until all
8 cards are captured. It only reads the screen and never taps.

  --frame <png>   use a saved 540x960 frame instead of the emulator (for testing)
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

BOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOT))
os.chdir(BOT / "runtime")  # the engine uses paths relative to runtime/

import cv2  # noqa: E402

from core import konten  # noqa: E402
from engine.ladder import card_recognition as cr  # noqa: E402
from engine.ladder import config  # noqa: E402

ZIEL = Path(cr.TEMPLATE_DIR)


def frage(text: str) -> str:
    try:
        return input(text).strip()
    except EOFError:
        return "q"


def konto_waehlen(account: str | None) -> dict:
    ladder = konten.ladder_konten()
    if not ladder:
        raise SystemExit("No ladder account in config.local.json (mode ladder, not protected).")
    if account is None:
        return ladder[0]
    for k in ladder:
        if k["id"] == account:
            return k
    raise SystemExit(f"{account} is not a ladder account. Ladder accounts: {', '.join(k['id'] for k in ladder)}")


def deck_pruefen(deck: list[str]) -> None:
    if len(deck) != 8:
        raise SystemExit("Put your 8 deck cards into config.local.json first (accounts[].ladder.deck), e.g.\n"
                         '  "deck": ["hog_rider", "musketeer", "cannon", "ice_golem", "ice_spirit", "skeleton", '
                         '"fireball", "the_log"]\n'
                         "Names: lower case with underscores, evolution cards end in _evo.")
    unbekannt = [k for k in deck if config.karte_kosten(k) is None]
    if unbekannt:
        print(f"Note: no elixir cost known for {', '.join(unbekannt)}. Add it under accounts[].ladder.card_costs, "
              'e.g. "card_costs": {"' + unbekannt[0] + '": 4}, or the bot never plays that card.')


def frame_holen(konto: dict, datei: str | None):
    if datei:
        bild = cv2.imread(datei)
        if bild is None:
            raise SystemExit(f"Cannot read {datei}")
        return lambda: cv2.resize(bild, (config.FRAME_WIDTH, config.FRAME_HEIGHT))
    from core import geraet as g
    from engine.ladder.adb_controller import AdbController
    g.geraet.einrichten(konto)
    ctrl = AdbController(serial=g.geraet.adb_ziel, mumu_ipc=False, desktop_capture=False,
                         display_id=g.display_token(), android_user_id=g.geraet.nutzer)
    return ctrl.screenshot


def vorhanden(deck: list[str]) -> dict[str, int]:
    return {k: len(list(ZIEL.glob(f"{k}.png")) + list(ZIEL.glob(f"{k}_variant*.png"))) for k in deck}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--account")
    ap.add_argument("--frame")
    a = ap.parse_args()
    konto = konto_waehlen(a.account)
    deck = list((konto.get("ladder") or {}).get("deck") or [])
    deck_pruefen(deck)
    hole = frame_holen(konto, a.frame)
    ZIEL.mkdir(parents=True, exist_ok=True)
    print(f"\nAccount {konto['id']} ({konto.get('name', '')}), deck:")
    for i, k in enumerate(deck, 1):
        print(f"  {i}. {k}")
    while True:
        fehlt = [k for k, n in vorhanden(deck).items() if n == 0]
        print("\nStill missing: " + (", ".join(fehlt) if fehlt else "nothing, all 8 cards have a template"))
        a_ = frage("Show 4 hand cards in a match, then press Enter (q = quit): ").lower()
        if a_ == "q":
            break
        bild = hole()
        for slot, (x1, y1, x2, y2) in enumerate(config.HAND_CARD_ROIS, 1):
            ausschnitt = bild[y1:y2, x1:x2]
            if cr._avg_saturation(ausschnitt) < cr._DESATURATED_THRESHOLD:
                print(f"  Slot {slot}: card is greyed out (not enough elixir) - skipped, try again later")
                continue
            antwort = frage(f"  Slot {slot}: which card? number 1-8, Enter = skip: ")
            if not antwort.isdigit() or not 1 <= int(antwort) <= 8:
                continue
            name = deck[int(antwort) - 1]
            datei = ZIEL / f"{name}_variant_cap{time.strftime('%H%M%S')}{slot}.png"
            cv2.imwrite(str(datei), ausschnitt)
            print(f"    saved {datei.name}")
        if a.frame:
            break
    fehlt = [k for k, n in vorhanden(deck).items() if n == 0]
    if fehlt:
        print(f"\nStill without template: {', '.join(fehlt)}. Run the tool again before playing ladder.")
        return 1
    print("\nAll deck cards have a template. You can start the account in the dashboard.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
