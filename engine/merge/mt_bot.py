"""Merge auto-battler bot, version 0; only for accounts configured with mode "merge".

Safety rule: NEVER a ladder or ranked game. "Battle" is only pressed when the merge mode star is recognised right next
to it (template data/merge/vorlagen/modus_kombo_stern.png). Otherwise no tap, save the image, the bot stops.

Start:  python -m engine.merge.mt_bot <profile> [--spiele N]
Stop:   create data/merge/stop_<profile>.txt (or end the process)
"""
from __future__ import annotations

import os
import sys
import threading
import time

import cv2
import numpy as np

from engine import truhe
from engine.merge.mt_geraet import BILDER, PROJEKT, MTGeraet
from engine.merge.mt_elixier import elixier as elixier_lesen
from engine.merge.mt_karten import karte_name
from engine.merge.mt_eigenschaften import eigenschaften

BOSS_BUILD_AN = False
ZYK_TEST_PROFIL = ""  # A/B: only this profile cycles at 1 elixir left (more shop images -> more merges)
from engine.merge.merkmale import Merkmal, versuch  # noqa: E402
SPAR_PROFILE = Merkmal("spar_profile", "off")
KOBOLD_PROFILE = Merkmal("kobold_profile", "off")
EIG_WERT_KOBOLD = {"adel": 5, "wald": 4, "boss": 4, "kobold": 5, "clan": 2, "untot": -5}
JAGD_STARK = Merkmal("jagd_stark", "off")
JAGD_PROFILE = Merkmal("jagd_profile", "all")
KOPIE_AN = True  # buy copies of merged units
BOSS_MIN_ANTEIL = 0.15
# Comp "Universal Empress" (public build list): giant, dark prince, golden knight, baby dragon, archer queen, boss
# bandit; they harmonise (clan/noble/forest). The units must harmonise as a comp, not be picked as six individually
# best units. Test on ZIEL_PROFIL first.
ZIEL_PROFIL = ""
ZIEL = {"Riese", "Dunkler Prinz", "Goldener Ritter", "Drachenbaby", "Bogenschuetzen-Koenigin", "Boss-Banditin"}
# Fixed comps: play only the two comps, adjusted to the troops offered and those blocked by opponents.
#  boss    = boss 4: P.E.K.K.A, mega knight, monk, mini P.E.K.K.A + baby dragon, boss bandit (forest 2)
#  empress = Universal Empress: giant, golden knight, baby dragon, archer queen, boss bandit (clan/noble/forest)
# Baby dragon + boss bandit fit both -> rounds 1-2 "open", decided with the first lead unit.
ZWEI_TAKTIKEN = True
ZWEI_PROFILE = Merkmal("zwei_profile", "off")
ZIELE = {"boss": {"Boss", "Drachenbaby", "Boss-Banditin"},
         "empress": {"Riese", "Goldener Ritter", "Drachenbaby", "Bogenschuetzen-Koenigin", "Boss-Banditin", "Dunkler Prinz"}}
ZIELE["offen"] = ZIELE["boss"] | ZIELE["empress"]
LEIT = {"boss": {"Boss"}, "empress": {"Riese", "Goldener Ritter", "Bogenschuetzen-Koenigin", "Dunkler Prinz"}}
TAKTIK_EIG = {"boss": {"boss", "wald"}, "empress": {"clan", "adel", "wald"}, "offen": {"boss", "wald", "clan", "adel"}}
# Third comp "ranged". Analysis of 1133 games, ranged units in front: carriers (>=3 copies) musketeer 1.74 (n=31), archer
# queen 1.92, dart goblin 2.09, archers 2.21; best pair firecracker+musketeer 2.18 (n=73). Weak: boss bandit and golden
# knight among the first buys (2.9). Only on FERN_PROFILE first (A/B).
FERN_PROFILE = Merkmal("fern_profile", "off")  # off: fixed comps only
ZIELE["fern"] = {"Musketierin", "Feuerwerkerin", "Bogenschuetzin", "Bogenschuetzen-Koenigin", "Drachenbaby", "Blasrohrkobold"}
LEIT_FERN = {"Musketierin", "Feuerwerkerin", "Bogenschuetzin", "Blasrohrkobold"}
TAKTIK_EIG["fern"] = {"adel", "wald", "clan", "kobold"}
# "Strict" mode: follow the worked-out comps, buy exactly the troops needed, sell everything on the bench that is not
# needed, place troops as specified. Seen live in round 3: 5 units from 4 traits, only forest 2/4 active.
#  - buy only target units of the comp (+ their merges/copies); others only if board and bench are empty
#  - dice buys (shop refresh) are always sold again at once, also from the board
#  - bench: every unit without a comp trait is sold (also with free team slots)
#  - placement: range >= 2 to the back, melee/tanks to the front (when placing and rearranging)
STUR_PROFILE = Merkmal("stur_profile", "all")
RESERVE_PROFILE = Merkmal("reserve_profile", "experimental")  # hunt from round 3 with reserve 2
KOPIE_PROFILE = Merkmal("kopie_profile", "stable")  # copies for 3 stars higher (endgame)
NAMEN_PROFILE = Merkmal("namen_profile", "all")
NAME_WERT = {'Musketierin': 40, 'Bogenschuetzin': 26, 'Walkuere': 19, 'Blasrohrkobold': 14, 'Prinzessin': 12, 'Bogenschuetzen-Koenigin': 11, 'Drachenbaby': 1, 'Ritter': 0, 'Koboldkaefig': -1, 'Boss': -6, 'Feuerwerkerin': -7, 'Boss-Banditin': -7, 'Barbar': -7, 'Speerkobold': -8, 'Banditin': -10, 'Koenigsriese': -16, 'Goldener Ritter': -16, 'Bomber': -17, 'Koenigsgeist': -20, 'Riese': -22, 'Koboldvernichter': -30, 'Riesenskelett': -32, 'Hexe': -60, 'Koboldmaschine': -60}
KERN_NAMEN = {"Musketierin", "Bogenschuetzin", "Walkuere", "Blasrohrkobold", "Prinzessin", "Bogenschuetzen-Koenigin"}
KERN = {"Bogenschuetzen-Koenigin", "Musketierin", "Riese", "Drachenbaby", "Boss-Banditin", "Walkuere", "Goldener Ritter"}

VORLAGEN = os.path.join(PROJEKT, "data", "merge", "vorlagen")
LOGDIR = os.path.join(PROJEKT, "data", "merge")

# Koordinaten im 540x960-Bild
_GOLD = {"pts": [], "t": 0.0}  # last gold orb candidates (confirmed in the 2nd frame)
LADEN_X = (168, 258, 350)  # card centre of the three offers
# loose shop symbol recognition for fast captures (see eig_aus)
EIG_LOCKER_ABST, EIG_LOCKER_VERH, EIG_LOCKER_DH, EIG_LOCKER_PIX = 15.0, 2.0, 8.0, 120
FINANZ_AN = False  # A/B (8-10 games each): with finance sale 2.8 / without 2.5 -> off
AUFSTELLUNG_PROFILE = Merkmal("aufstellung_profile", "off")  # A/B placement 3.08 (n=13) vs without 2.45 (n=11) -> off
AUFSTELLUNG_AN = False  # A/B placement by range: 2.75 in 8 games vs ~2.6 -> off
LADEN_Y = 885
KOSTEN_BOX = [(x - 46, 832, x - 18, 862) for x in LADEN_X]   # x1,y1,x2,y2
ELIXIER_BOX = (408, 880, 458, 932)
TEAM_BOX = (255, 352, 335, 392)
BANK = [(130, 765), (185, 765), (240, 765), (295, 765), (350, 765)]
# target fields in the own half: front centre first, then fan out
FELDER = [(270, 600), (214, 600), (326, 600), (242, 650), (298, 650),
          (158, 600), (382, 600), (186, 650), (354, 650), (270, 700),
          (214, 700), (326, 700)]
# Placement (guides: tanks/melee in front, ranged at the back)
VORNE = [(270, 600), (214, 600), (326, 600), (158, 600), (382, 600),
         (242, 650), (298, 650), (186, 650), (354, 650)]
HINTEN = [(270, 700), (214, 700), (326, 700), (158, 700), (382, 700),
          (242, 650), (298, 650), (186, 650), (354, 650), (130, 650), (410, 650)]
KAEMPFEN = (270, 748)
STERN_BOX = (385, 700, 475, 800)    # x1,y1,x2,y2


def _jetzt() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


# Shop price per card (checked on game images, same table as KOSTEN in mt_ki.py)
PREIS = {"Barbar": 2, "Blasrohrkobold": 2, "Bogenschuetzin": 2, "Bomber": 2, "Feuerwerkerin": 2,
         "Koenigsgeist": 2, "Prinzessin": 2, "Ritter": 2, "Speerkobold": 2, "Magieschuetze": 2,
         "Koboldvernichter": 3, "Koenigsriese": 3, "Musketierin": 3, "Riese": 3, "Riesenskelett": 3,
         "Banditin": 3, "Drachenbaby": 3, "Hexe": 3, "Koboldkaefig": 3, "Walkuere": 3,
         "Bogenschuetzen-Koenigin": 4, "Boss-Banditin": 4, "Goldener Ritter": 4, "Koboldmaschine": 4,
         "Skelettkoenig": 4,
         "Super-Megaritter": 5, "Super-PEKKA": 5, "Super-Mini-PEKKA": 5, "Super-Moench": 5}
# Price from the name only for these profiles. The rules of the old bot are tuned WITH the reading error; with name
# price 3.0 (n=5) vs 2.64 (n=14) before -> off until A/B data exists
PREIS_PROFILE = Merkmal("preis_profile", "off")


# Captures only serve troubleshooting; the AI learns from logged numbers, never from images. Keep one day (50 GB before).
BILDER_STUNDEN = 24
UNNOETIG = ("unbekannt",)  # transitions without content
BILDER_HALT = ()  # name prefixes of captures to keep
SELTEN = ("anderes_geraet", "unbekannt_lang", "lobby_pokal", "spielmodi_fehlt")  # endless repeats: one per 5 min
_zuletzt: dict = {}
_aufgeraeumt = [0.0]


def bilder_aufraeumen() -> None:
    """Delete captures older than BILDER_STUNDEN (at most every 30 min, in the background)."""
    if time.time() - _aufgeraeumt[0] < 1800:
        return
    _aufgeraeumt[0] = time.time()

    def lauf():
        grenze = time.time() - BILDER_STUNDEN * 3600
        try:
            for e in list(os.scandir(BILDER)):
                try:
                    if (e.name.endswith(".png") and not e.name.startswith(BILDER_HALT)
                            and e.is_file(follow_symlinks=False) and e.stat().st_mtime < grenze):
                        os.remove(e.path)
                except OSError:
                    pass  # the other account was faster
        except OSError:
            pass
    threading.Thread(target=lauf, daemon=True).start()


class MTBot:
    def __init__(self, profil: str):
        self.g = MTGeraet(profil)
        self.zwei = ZWEI_TAKTIKEN and str(profil) in ZWEI_PROFILE
        self.fern = self.zwei and str(profil) in FERN_PROFILE
        self.stur = self.zwei and str(profil) in STUR_PROFILE
        self.profil = profil
        self.clan_orte = []
        self.log_pfad = os.path.join(LOGDIR, f"mt_bot_{profil}.log")
        self.v = {n[:-4]: cv2.imread(os.path.join(VORLAGEN, n))
                  for n in os.listdir(VORLAGEN) if n.endswith(".png")}
        self._ocr = None
        self.letzte_phase = None
        self.runde_aktion = 0.0
        self.spiele = 0
        self.unbekannt_seit = None
        self.besitz: list = []
        self.orb_sperre: list = []
        self.eigen: list = []
        self.eig_zahl: dict = {}

    # ------------------------------------------------------------ Hilfen
    def log(self, text: str) -> None:
        zeile = f"{_jetzt()} {text}"
        if not getattr(self, "still", False):          # under the Control Center the log goes to the hub
            print(zeile, flush=True)
        with open(self.log_pfad, "a", encoding="utf-8") as f:
            f.write(zeile + "\n")

    def ocr(self):
        if self._ocr is None:
            import easyocr
            self._ocr = easyocr.Reader(["en"], gpu=False, verbose=False)
        return self._ocr

    def zahl(self, bild, box) -> int | None:
        x1, y1, x2, y2 = box
        crop = cv2.resize(bild[y1:y2, x1:x2], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        t = "".join(self.ocr().readtext(crop, detail=0, allowlist="0123456789"))
        if not t.isdigit():
            return None
        # the drop edge is often read as a leading '1' ("117" instead of 17)
        while len(t) > 1 and int(t) > 60:
            t = t[1:]
        return int(t)

    def kosten(self, bild, i) -> int | None:
        """Price by comparison with the digit templates kosten_N.png."""
        x1, y1, x2, y2 = KOSTEN_BOX[i]
        c = bild[y1 - 4:y2 + 4, x1 - 4:x2 + 4]
        beste, wert = None, 0.7
        for n in range(1, 8):
            v = self.v.get(f"kosten_{n}")
            if v is None:
                continue
            w = float(cv2.matchTemplate(c, v, cv2.TM_CCOEFF_NORMED).max())
            if w > wert:
                beste, wert = n, w
        return beste

    def preise(self, bild) -> list:
        """Price from the recognised card name, otherwise digit template. The digit read 2 or 3 for some cards and nothing in
        ~8 %; a card without a price was never bought, not even as a merge (arrow).
        """
        kosten = [self.kosten(bild, i) for i in range(3)]
        if str(self.g.profil) not in PREIS_PROFILE:
            return kosten
        for i in range(3):
            nm = karte_name(bild, i)
            if nm in PREIS:
                kosten[i] = PREIS[nm]
        return kosten

    @staticmethod
    def pfeil(bild, i) -> bool:
        """Green up arrow top right on the shop card = merges with an own troop."""
        x = LADEN_X[i]
        hsv = cv2.cvtColor(bild[826:852, x + 18:x + 50], cv2.COLOR_BGR2HSV)
        gruen = ((hsv[..., 0] > 35) & (hsv[..., 0] < 75) & (hsv[..., 1] > 150) & (hsv[..., 2] > 170)).mean()
        return gruen > 0.18

    @staticmethod
    def gold_rahmen(bild, i) -> bool:
        """Golden card frame (+ green arrow) = buying merges to 3 STARS; white frame = 2 stars. 3-star troops always have priority.
        """
        x = LADEN_X[i]
        hsv = cv2.cvtColor(bild[845:965, x - 48:x + 48], cv2.COLOR_BGR2HSV)
        m = (hsv[..., 0] >= 15) & (hsv[..., 0] <= 32) & (hsv[..., 1] > 110) & (hsv[..., 2] > 200)
        rand = np.concatenate([m[:, :9], m[:, -9:]], axis=1)
        return float(rand.mean()) > 0.12

    @staticmethod
    def karte(bild, i):
        x = LADEN_X[i]
        return bild[852:905, x - 28:x + 28].copy()

    def gleich(self, a, b) -> float:
        return float(cv2.matchTemplate(a, b[4:-4, 4:-4], cv2.TM_CCOEFF_NORMED).max())

    def team(self, bild) -> tuple[int, int] | None:
        x1, y1, x2, y2 = TEAM_BOX
        # digit / slash / digit as three bright blobs -> read digits individually
        hsv = cv2.cvtColor(bild[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
        m = ((hsv[..., 2] > 140) & (hsv[..., 1] < 75)).astype(np.uint8)
        m[:10] = 0   # Brettkante oben
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        teile = sorted([i for i in range(1, n) if st[i, 4] > 40 and 15 <= st[i, 3] <= 26], key=lambda i: st[i, 0])
        if len(teile) == 3:
            z = []
            for i in (teile[0], teile[2]):
                x, y, w, h = st[i, :4]
                g = np.full((h + 16, w + 16), 255, np.uint8)
                g[8:8 + h, 8:8 + w][lab[y:y + h, x:x + w] == i] = 0
                z.append(self.team_ziffer(g))  # own method (mt_ki reads via template)
            # team full = display grey/semi-transparent (V-p90 ~200), free slots = white (255); 17 live captures
            v = np.concatenate([hsv[..., 2][lab == i] for i in teile])
            grau = float(np.percentile(v, 90)) < 230
            a = int(z[0]) if len(z[0]) == 1 else None
            b = int(z[1]) if len(z[1]) == 1 else None
            if a is not None and b is not None and 0 <= a <= b <= 9 and b >= 2 and (a == b) == grau:
                return a, b
            if grau:
                k = b if b is not None else a if a is not None else max(1, len([e for e in self.eigene_einheiten(bild) if e[1] <= 728]))
                return k, k
            if b is not None and b >= 2:
                return (a if a is not None and a < b else b - 1), b
            if a is not None:
                return a, a + 1
        if not self.team_ganz(len(teile)):
            return None
        crop = cv2.resize(bild[y1:y2, x1:x2], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        t = "".join(self.ocr().readtext(crop, detail=0, allowlist="0123456789/"))
        if "/" in t:
            a, b = t.split("/", 1)
            if a.isdigit() and b.isdigit() and len(a) == 1 and len(b) == 1 and int(a) <= int(b):  # discard nonsense like 954628/64
                return int(a), int(b)
        # The slash is mostly read as '7' or '1' ("6/6" -> "676"); 52 of 57 captures gave None -> the bot almost never knew
        # whether a slot was free.
        if len(t) == 3 and t[1] in "71" and t.isdigit():
            a, b = int(t[0]), int(t[2])
            if 0 <= a <= b <= 9 and b >= 2:
                return a, b
        return None

    def team_ziffer(self, g) -> str:
        """One digit of the team display (black on white, 8 px border) via EasyOCR, 4x upscaled."""
        g = cv2.resize(g, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
        return "".join(self.ocr().readtext(g, detail=0, allowlist="0123456789"))

    def team_ganz(self, flecken: int) -> bool:
        """Try a whole-image reading of the team display when there are not exactly three digit blobs?"""
        return True

    def passt(self, bild, name, box, schwelle=0.75) -> float:
        v = self.v.get(name)
        if v is None:
            return 0.0
        x1, y1, x2, y2 = box
        ausschnitt = bild[max(0, y1 - 10):y2 + 10, max(0, x1 - 10):x2 + 10]
        if ausschnitt.shape[0] < v.shape[0] or ausschnitt.shape[1] < v.shape[1]:
            return 0.0
        return float(cv2.matchTemplate(ausschnitt, v, cv2.TM_CCOEFF_NORMED).max())

    @staticmethod
    def ist_gras(bild, p) -> bool:
        x, y = p
        hsv = cv2.cvtColor(bild[y - 8:y + 8, x - 10:x + 10], cv2.COLOR_BGR2HSV)
        gruen = ((hsv[..., 0] > 30) & (hsv[..., 0] < 75) & (hsv[..., 1] > 90)).mean()
        return gruen > 0.85

    @staticmethod
    def bank_belegt(bild, p) -> bool:
        x, y = p
        hsv = cv2.cvtColor(bild[y - 14:y + 6, x - 16:x + 16], cv2.COLOR_BGR2HSV)
        holz = ((hsv[..., 0] >= 5) & (hsv[..., 0] <= 25) & (hsv[..., 1] > 80) & (hsv[..., 2] > 90)).mean()
        return holz < 0.55

    def speichern(self, bild, name) -> None:
        os.makedirs(BILDER, exist_ok=True)
        if name in UNNOETIG:
            return
        if name in SELTEN:
            if time.time() - _zuletzt.get((self.profil, name), 0) < 300:
                return
            _zuletzt[(self.profil, name)] = time.time()
        bilder_aufraeumen()
        cv2.imwrite(os.path.join(BILDER, f"p{self.profil}_{time.strftime('%m%d_%H%M%S')}_{name}.png"), bild)

    # ------------------------------------------------------------ Phasen
    def phase(self, bild) -> str:
        box = (10, 128, 160, 152)
        p = self.passt(bild, "phase_platzierung", box)
        k = self.passt(bild, "phase_kampf", box)
        if max(p, k) > 0.7:
            return "platzierung" if p >= k else "kampf"
        if self.passt(bild, "knopf_verlassen", (290, 862, 448, 905)) > 0.8:
            return "ausgeschieden"
        if self.passt(bild, "knopf_ok_ergebnis", (290, 862, 448, 905)) > 0.8:
            return "ergebnis"
        # New lobby ("duel" banner above the mode button) -> additional templates from the lower part of the button
        stern = max(self.passt(bild, "modus_kombo_stern", STERN_BOX), self.passt(bild, "modus_kombo_stern_neu", STERN_BOX))
        schwert = self.passt(bild, "modus_liga_schwerter", STERN_BOX)
        if stern > 0.8 and stern > schwert:
            return "lobby_kombo"
        if schwert > 0.8:
            # Ranked lobby (after clan war): switch via the "game modes" menu like the trophy lobby, never "battle"
            return "lobby_pokal" if self.rotes_x(bild) is None else "unbekannt"
        if max(self.passt(bild, "modus_pokal_pokal", STERN_BOX), self.passt(bild, "modus_pokal_pokal_neu", STERN_BOX),
               self.passt(bild, "modus_pokal_pokal_s12", STERN_BOX)) > 0.85:
            return "lobby_pokal"
        # New league lobby ("league 3", red swords with a number) was not recognised -> tapped into nothing for 20 min. Treat it
        # like the ladder lobby: switch the mode to merge via the "game modes" menu, never "battle". If a pop-up with a red X
        # is still on top it stays "unknown" (the X is tapped there first).
        if self.passt(bild, "modus_liga_neu", STERN_BOX) > 0.85 and self.rotes_x(bild) is None:
            return "lobby_pokal"
        return "unbekannt"

    def modus_auf_kombo(self, bild) -> bool:
        """After clan war the account stood in the ladder lobby (trophy instead of star next to "battle") and tapped into nothing
        for 9 min. Switch the mode to merge via the "game modes" menu. "Battle" is never tapped here; play only starts once
        the star is recognised afterwards (lobby_kombo).
        """
        self.speichern(bild, "lobby_pokal")
        self.g.tippe(428, 745)  # mode button right of "battle" (shows the trophy)
        time.sleep(2.5)
        menue = self.g.foto()
        titel = max(self.passt(menue, "titel_spielmodi", (150, 180, 390, 260)),
                    self.passt(menue, "titel_spielmodi_neu", (150, 180, 390, 260)))
        if titel < 0.85:
            self.speichern(menue, "spielmodi_fehlt")
            self.log("MODUS-WAHL: Menue 'Spielmodi' nicht erkannt - nichts gewaehlt")
            return False
        v = self.v.get("modus_eintrag_kombo")
        _, wert, _, ort = cv2.minMaxLoc(cv2.matchTemplate(menue, v, cv2.TM_CCOEFF_NORMED))
        if wert < 0.85:
            self.speichern(menue, "kombo_eintrag_fehlt")
            self.log(f"MODUS-WAHL: Eintrag Merge-Modus nicht gefunden ({wert:.2f}) - Menue zu, nichts gewaehlt")
            self.g.tippe(270, 150)  # arrow at the top closes the menu
            return False
        self.g.tippe(ort[0] + 150, ort[1] + 20)
        time.sleep(2.5)
        f2 = self.g.foto()
        ok = max(self.passt(f2, "modus_kombo_stern", STERN_BOX), self.passt(f2, "modus_kombo_stern_neu", STERN_BOX)) > 0.8
        self.log(f"MODUS-WAHL: Pokal-Lobby -> Merge-Modus ({'Stern erkannt' if ok else 'Stern fehlt'})")
        return ok

    def lobby_gewuenscht(self) -> bool:
        """Overridden by the module: something waits for the lobby, so do not tap 'play again'."""
        return False

    @staticmethod
    def belohnung(bild) -> bool:
        """Chest/reward screen: almost fully dark blue, no board, no lobby bar. (The bot used to hang in front of it with the
        chest closed.)
        """
        hsv = cv2.cvtColor(bild, cv2.COLOR_BGR2HSV)
        blau = ((hsv[..., 0] > 95) & (hsv[..., 0] < 125) & (hsv[..., 2] < 140)).mean()
        # Chests also come with an orange background (2-star chest)
        orange = ((hsv[..., 0] >= 5) & (hsv[..., 0] <= 25) & (hsv[..., 1] > 150)).mean()
        # general (purple 3-star chest etc.): upper area plain and saturated
        oben = hsv[30:200]
        satt = oben[..., 1] > 110
        if satt.mean() > 0.8:
            h = oben[..., 0][satt]
            if (np.abs(h.astype(int) - int(np.median(h))) < 12).mean() > 0.85:
                return True
        return blau > 0.55 or orange > 0.55

    def zwei_wert(self, nm, e, pf, kk, team, voll, frei, bank, elix, feld):
        """Buy value only for the two fixed comps. None = do not buy."""
        tk = getattr(self, "taktik", "offen")
        ziele = ZIELE[tk] | (ZIELE["fern"] if tk == "offen" and getattr(self, "fern", False) else set())
        ziel = nm in ziele or (nm is None and e == "boss" and tk in ("boss", "offen"))
        namen = getattr(self, "namen", {})
        # 3-star focus. 114 games: max copies of one unit 2 -> place 3.33 (n=54), 3 -> 2.96, 4 -> 2.14, 5-6 -> 1.9; only 23/114
        # games with 3 stars. Guides: merge early, bring one carrier to 3 stars. "Boss" is a collective name for several
        # bosses -> does not count.
        n = namen.get(nm, 0) if nm and nm != "Boss" else 0
        if getattr(self, "stur", False) and not ziel:
            # Better an unneeded troop on the board than none at all; use all elixir and cycle. Free slot -> cheapest other unit
            # (replaced via TAKTIKTAUSCH as soon as a comp troop arrives). Team full -> dice down to 0 (buy + instant sale, net 1).
            if pf:
                return (110 if voll else 150) + 40 * (n >= 1) - kk, "pfeil"  # merge = free strength, +1 elixir
            if not voll and len(bank) == 0:
                return 20 - 3 * kk, "fueller"  # always below a target unit (also with round 1 offset: 30)
            if len(bank) < 5 and elix < 30 and elix >= kk:
                return 5 - 3 * kk, "zyklus"
            return None
        if pf:
            if n >= 3:
                return 320 - kk, "pfeil"     # 4. Kopie = 3 Sterne
            if ziel:
                return 260 - kk, "pfeil"
            return (110 if voll else 150) + 40 * (n >= 1) - kk, "pfeil"  # merge = free strength, target first
        if n >= 2 and len(bank) < 5:
            # 3rd copy: 2 stars already stand, the 4th makes 3 stars
            return 240 + (20 if ziel else 0) - kk, "kopie"
        if ziel and len(bank) < (4 if voll else 5):
            w = 180 + (20 if namen.get(nm, 0) >= 1 else 0) - kk
            if tk == "offen" and nm in ("Drachenbaby", "Boss-Banditin"):
                w += 15   # passt in beide Taktiken
            fr = frei if team else max(1, 3 - len(feld))
            # elix=30 is the "unknown" placeholder (cap) -> bosses for 5 were bought in round 1 and the bot went into the fight at
            # 2/3. Unknown = assume 4 to be careful; penalty also with an unreadable team display (team None) in early rounds.
            el = 4 if elix >= 30 else elix
            frueh = (team[1] <= 3) if team else len(feld) <= 2
            if (frueh or getattr(self, "stur", False)) and fr >= 2 and el - kk < 2 * (fr - 1):  # a bandit for 4 left 3/4 with 1 elixir
                w = (8 - kk) if getattr(self, "stur", False) else w - 150  # -150 was not enough (30 > filler 14) -> below every filler
            return w, "ziel"
        if not voll and (frei > 0 or team is None) and not bank:
            return 40 - kk, "fueller"  # placeholder only, replaced via TAKTIKTAUSCH
        jagd = any(v >= 2 for k, v in namen.items() if k != "Boss")
        if len(bank) < 5 and elix - kk >= (1 if jagd else 2):
            return 5 - 3 * kk, "zyklus"  # with a 2-star carrier also dice with 1 left (look for copies)
        return None

    def taktik_waehlen(self, team) -> None:
        """Open -> boss/empress by lead units; switch later if the other comp has clearly more own lead units (pool blocked by
        opponents).
        """
        namen = getattr(self, "namen", {})
        leit = dict(LEIT)
        if getattr(self, "fern", False):
            leit["fern"] = LEIT_FERN  # on a tie ranged first (A/B test)
        z = {t: sum(namen.get(n, 0) for n in leit[t]) for t in leit}
        reihe = sorted(z, key=lambda t: (-z[t], t != "fern", t != "boss"))
        alt = getattr(self, "taktik", "offen")
        neu = alt
        if alt == "offen":
            if z[reihe[0]]:
                neu = reihe[0]
        else:
            beste = max((t for t in z if t != alt), key=lambda t: z[t])
            if z[beste] >= z[alt] + 2:
                neu = beste
        if neu != alt:
            self.taktik = neu
            lt = " ".join(f"{t}={z[t]}" for t in z)
            self.log(f"TAKTIK: {alt} -> {neu} (Leit-Einheiten {lt}, team={team})")

    @staticmethod
    def rotes_x(bild):
        """Red close button top right (advert pop-up). Now search y 100-420; returns the y centre of the X (strongest red share) or None. Test: 303 images without false alarm, both donation windows found.
        """
        from engine.merge.belohnungen import seite
        if seite(bild) in ("lobby", "saison"):
            return None
        best = None
        for y0 in range(100, 421, 4):
            a = bild[y0:y0 + 37, 465:505].astype(int)
            rot = ((a[..., 2] > 200) & (a[..., 2] - a[..., 1] > 110) & (a[..., 0] < 150)).mean()
            weiss = ((a[..., 0] > 215) & (a[..., 1] > 215) & (a[..., 2] > 215)).mean()
            if rot > 0.3 and weiss > 0.06 and (best is None or rot > best[0]):
                best = (rot, y0 + 18)
        return best[1] if best else None

    def saison_reiter(self, bild) -> bool:
        """Season tab open by mistake: back to the battle tab (never taps anything inside the tab)."""
        from engine.merge.belohnungen import KAMPF_REITER, seite
        if seite(bild) != "saison":
            return False
        self.log("SAISON-REITER offen: zurueck zum Kampf-Reiter")
        self.g.tippe(*KAMPF_REITER)
        time.sleep(1.5)
        return True

    def pass_bildschirm(self, bild) -> bool:
        """Merge pass progress after the game: first the free 'collect' (collect the reward, costs nothing), then 'O.K.' at the
        bottom.
        """
        for name in ("knopf_abholen", "knopf_ok_pass"):
            v = self.v.get(name)
            if v is None:
                continue
            r = cv2.matchTemplate(bild, v, cv2.TM_CCOEFF_NORMED)
            _, w, _, (x, y) = cv2.minMaxLoc(r)
            if w > 0.85:
                cx, cy = x + v.shape[1] // 2, y + v.shape[0] // 2
                self.log(f"PASS: tippe {name} bei ({cx},{cy}) ({w:.2f})")
                self.g.tippe(cx, cy)
                time.sleep(1.5)
                return True
        return False

    def info_schliessen(self, bild) -> bool:
        """Unit info window (with 'sell' button) open? Then close it with a tap on the neutral roof area top left.
        The sell button itself is NEVER tapped.
        """
        v = self.v.get("knopf_verkaufen")
        if v is None:
            return False
        w = float(cv2.matchTemplate(bild[100:720, :], v, cv2.TM_CCOEFF_NORMED).max())  # super window (phase 1/2 text) has its button at y~620 -> 13 buys blocked
        if w < 0.8:
            return False
        self.log(f"INFOFENSTER offen ({w:.2f}) - schliesse per Tipp auf (60,230)")
        self.g.tippe(60, 230)
        time.sleep(0.6)
        return True

    @staticmethod
    def orbs(bild) -> list[tuple[int, int]]:
        """Find dropped orbs ('?'/'!', cyan/purple/green) on the board. The bot used to never collect them."""
        x0, y0 = 95, 380
        g = cv2.medianBlur(cv2.cvtColor(bild[y0:745, x0:445], cv2.COLOR_BGR2GRAY), 5)
        c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.2, minDist=30, param1=80,
                             param2=28, minRadius=17, maxRadius=28)
        return [] if c is None else [(int(x) + x0, int(y) + y0) for x, y, _ in c[0]]

    def orbs_einsammeln(self, bild):
        for o in self.orbs(bild)[:4]:
            self.g.tippe(*o)
            self.log(f"ORB getippt bei {o}")
            time.sleep(1.0)
            bild = self.g.foto()
            self.speichern(bild, f"orb_{o[0]}_{o[1]}")
            if self.info_schliessen(bild):
                bild = self.g.foto()
        return bild


    # ------------------------------------------------------------ v2
    # Dragging on the board works; from the bench only when the team is not full. Orbs (? / !) are bright (V>220); tapping
    # collects them (elixir + equipment). Equipment appears in slots above the shop (y~805) and must be dragged onto an own
    # unit.
    # Modifier 'trait training': trait level 2/3/4 -> 5/10/20 elixir.
    ITEM_X = (152, 200, 248, 296)
    ITEM_Y = 805

    @staticmethod
    def orbs_hell(bild) -> list[tuple[int, int]]:
        x0, y0 = 95, 380
        g = cv2.medianBlur(cv2.cvtColor(bild[y0:745, x0:445], cv2.COLOR_BGR2GRAY), 5)
        c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.2, minDist=30, param1=80,
                             param2=26, minRadius=17, maxRadius=30)
        if c is None:
            return []
        hsv = cv2.cvtColor(bild, cv2.COLOR_BGR2HSV)
        aus = []
        for x, y, _ in c[0]:
            x, y = int(x) + x0, int(y) + y0
            m = np.zeros(bild.shape[:2], np.uint8)
            cv2.circle(m, (x, y), 14, 255, -1)
            if cv2.mean(hsv, m)[2] > 220:
                aus.append((x, y))
        return aus

    def gegenstaende(self, bild) -> list[int]:
        aus = []
        for x in self.ITEM_X:
            r = bild[787:825, x - 20:x + 20]
            if r.std() > 55:  # crown (yellow) failed the old blue check
                aus.append(x)
        return aus

    @staticmethod
    def eigene_einheiten(bild) -> list[tuple[int, int]]:
        """Blue health bars of own troops -> unit position."""
        roi = bild[380:745, 95:445].astype(int)
        b, g, r = roi[..., 0], roi[..., 1], roi[..., 2]
        maske = ((b > 200) & (g > 130) & (g < 185) & (r < 60)).astype(np.uint8)
        maske = cv2.dilate(maske, np.ones((3, 7), np.uint8))   # Balken-Segmente verbinden
        n, _, st, cen = cv2.connectedComponentsWithStats(maske)
        aus = []
        for i in range(1, n):
            x = int(cen[i][0]) + 95
            if st[i, cv2.CC_STAT_WIDTH] >= 18 and st[i, cv2.CC_STAT_HEIGHT] <= 12 and x < 410:
                aus.append((x, int(cen[i][1]) + 380 + 30))   # x>=410: Turm-Balken
        return aus

    def symbol(self, bild, i):
        x = LADEN_X[i]
        # Only the inside of the symbol; the old 26 px crop contained the card background (colour per rarity) -> same trait
        # only 0.72
        return bild[911:925, x - 7:x + 7].copy()

    def ist_clan(self, bild, i) -> bool:
        """Ist clan."""
        v = self.v.get("eig_clan")
        if v is None:
            return False
        return float(cv2.matchTemplate(self.symbol(bild, i), v[1:-1, 1:-1], cv2.TM_CCOEFF_NORMED).max()) > 0.8

    def passt_eigenschaft(self, bild, i) -> int:
        s = self.symbol(bild, i)
        return sum(1 for e in self.eigen if float(cv2.matchTemplate(s, e[1:-1, 1:-1], cv2.TM_CCOEFF_NORMED).max()) > 0.8)

    @staticmethod
    def eigenschaft_aktiv(bild) -> bool:
        """Compare the symbol in the info window (top right, fixed at 385,184) with the trait symbols on the left (x~30); active =
        green number below. Otherwise a goblin was sold at goblin 3/4 and bought again at once (loop).
        """
        p = cv2.cvtColor(bild[172:197, 373:398], cv2.COLOR_BGR2GRAY)[2:-2, 2:-2]
        gr = cv2.medianBlur(cv2.cvtColor(bild[560:760, 5:60], cv2.COLOR_BGR2GRAY), 3)
        c = cv2.HoughCircles(gr, cv2.HOUGH_GRADIENT, dp=1.2, minDist=25, param1=80,
                             param2=18, minRadius=10, maxRadius=16)
        if c is None:
            return False
        for cx, cy, _ in c[0]:
            cx, cy = int(cx) + 5, int(cy) + 560
            if cy < 576 or cy > 742 or cx < 16:
                continue
            links = cv2.cvtColor(bild[cy - 16:cy + 16, cx - 16:cx + 16], cv2.COLOR_BGR2GRAY)
            if float(cv2.matchTemplate(links, p, cv2.TM_CCOEFF_NORMED).max()) < 0.7:
                continue
            hsv = cv2.cvtColor(bild[cy + 2:cy + 18, 36:60], cv2.COLOR_BGR2HSV)
            gruen = ((hsv[..., 0] > 35) & (hsv[..., 0] < 85) & (hsv[..., 1] > 120) & (hsv[..., 2] > 150)).mean()
            if gruen > 0.03:
                return True
        return False

    def verkaufe(self, orte, wo="bank", dy=-8, max_n=3) -> tuple[bool, int]:
        """Tap unit -> info window -> read trait by OCR.
        Clan and active traits stay, otherwise sell.
        Returns: (sold?, number of clan units seen).
        """
        v = self.v.get("knopf_verkaufen")
        if v is None:
            return False, 0
        clan_n = 0
        for b in orte[:max_n]:
            self.g.tippe(b[0], b[1] + dy)
            time.sleep(0.7)
            bild = self.g.foto()
            r = cv2.matchTemplate(bild, v, cv2.TM_CCOEFF_NORMED)
            _, w, _, (x, y) = cv2.minMaxLoc(r)
            if w < 0.8:
                self.g.tippe(60, 230); time.sleep(0.4)
                continue
            x1, y1 = max(0, x - 100), max(100, y - 440)  # from y=100: do not read player names at the top
            text = " ".join(self.ocr().readtext(bild[y1:y, x1:min(540, x + 200)], detail=0)).lower()
            # Bench units do not count for traits -> keep at most 2 clan units on the bench, sell the rest.
            if "clan" in text and not (wo == "bank" and clan_n >= 2):
                clan_n += 1
                if wo == "bank":
                    self.clan_orte.append(b)
                self.log(f"VERKAUF nein: {wo}={b} ist Clan ({text[-60:]})")
                self.speichern(bild, f"verkauf_nein_{wo}")
                self.g.tippe(60, 230); time.sleep(0.4)
                continue
            if wo != "bank" and self.eigenschaft_aktiv(bild):
                self.log(f"VERKAUF nein: {wo}={b} gehoert zu aktiver Eigenschaft")
                self.speichern(bild, f"verkauf_nein_aktiv_{wo}")
                self.g.tippe(60, 230); time.sleep(0.4)
                continue
            self.g.tippe(x + v.shape[1] // 2, y + v.shape[0] // 2)
            time.sleep(0.6)
            self.log(f"VERKAUFT {wo}={b} ({text[-60:]})")
            self.speichern(bild, f"verkauf_{wo}")
            return True, clan_n
        return False, clan_n

    def reichweite(self, b, dy=-8) -> int | None:
        """Tap a unit, read the range (arc symbol) in the info window (tested on 14 captures: valkyrie 1, bomber 2, archers 3),
        close the window.
        """
        v = self.v.get("knopf_verkaufen")
        self.g.tippe(b[0], b[1] + dy)
        time.sleep(0.6)
        bild = self.g.foto()
        rw = None
        if v is not None and float(cv2.matchTemplate(bild, v, cv2.TM_CCOEFF_NORMED).max()) > 0.8:
            crop = cv2.resize(bild[280:306, 505:530], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)  # the arc edge read 3 as 8 (14/14 captures correct now)
            t = "".join(self.ocr().readtext(crop, detail=0, allowlist="0123456789"))
            rw = int(t[0]) if t[:1].isdigit() else None
        self.g.tippe(60, 230); time.sleep(0.4)
        return rw

    def verkaufe_schnell(self, b, dy=-8) -> bool:
        """Tap the unit -> find the sell button -> tap it. Without OCR (~1.5 s)."""
        v = self.v.get("knopf_verkaufen")
        if v is None:
            return False
        self.g.tippe(b[0], b[1] + dy)
        time.sleep(0.6)
        bild = self.g.foto()
        r = cv2.matchTemplate(bild, v, cv2.TM_CCOEFF_NORMED)
        _, w, _, (x, y) = cv2.minMaxLoc(r)
        if w < 0.8:
            self.g.tippe(60, 230); time.sleep(0.3)
            return False
        self.g.tippe(x + v.shape[1] // 2, y + v.shape[0] // 2)
        time.sleep(0.5)
        return True

    # ------------------------------------------------------------ noble meta
    # Source: the game's official help pages:
    #  Noble 2/4/6: ALL allies +15/30/60 % damage and -15/30/60 % damage taken
    #  Forest 2/4/6: all +15/30/60 % attack speed, weakest unit briefly invisible
    #  Boss 1-4: +25/50/100/300 % HP, fear radius   (supers, 5 elixir)
    #  Goblin 2/4/6: free goblin unit per round (economy, strong early)
    #  Clan 2/4/6: only once per round below 50 % HP heal + speed for 3 s
    #  Undead 2/4/6: +1/2/6 % per fallen ally (weak)
    # Merge = +1 elixir; sale = total cost - 1; bench does not count.
    EIG_FARBE = {"adel": (20, 181, 230), "untot": (75, 144, 234), "kobold": (51, 210, 219),
                 "clan": (100, 172, 237), "wald": (72, 228, 184), "boss": (158, 174, 210)}
    EIG_WERT = {"adel": 5, "wald": 4, "boss": 4, "kobold": 3, "clan": 2, "untot": 1}

    @classmethod
    def eig_aus(cls, crop, locker: bool = False) -> str | None:
        """Trait of a symbol by colour (tested: 40/40 info windows, ~1900 shop cards clearly separated; distance match <= 1.3,
        otherwise >= 20).
        locker=True for shop symbols. Since the fast capture the symbols are slightly darker/paler -> distance 5-15
        instead of <= 1.3, 1.4-10 shop cards per game were skipped as UNREADABLE. Loose: distance < 15, second-best colour
        >= 2x as far, hue <= 8 off and at most 120 coloured pixels (real symbols 50-99; the blue intro before the shop
        fills all 196 pixels).
        Check: 88/94 UNREADABLE captures right, 0 wrong; old matches stay the same.
        """
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float)
        m = (hsv[:, 1] > 100) & (hsv[:, 2] > 130)
        if m.sum() < 10:
            return None
        v = hsv[m].mean(0)
        abst = sorted((float(np.linalg.norm((v - np.array(r)) * (1, 0.3, 0.3))), n) for n, r in cls.EIG_FARBE.items())
        if abst[0][0] < 5.0:
            return abst[0][1]
        if (locker and m.sum() <= EIG_LOCKER_PIX and abst[0][0] < EIG_LOCKER_ABST
                and abst[1][0] >= EIG_LOCKER_VERH * abst[0][0]
                and abs(v[0] - cls.EIG_FARBE[abst[0][1]][0]) <= EIG_LOCKER_DH):
            return abst[0][1]
        return None

    def laden_eig(self, bild, i) -> str | None:
        x = LADEN_X[i]
        return self.eig_aus(bild[911:925, x - 7:x + 7], locker=True)

    @staticmethod
    def eig_grau(crop) -> str | None:
        """Grey (too expensive) shop card: symbol only V~100, the hue stays.
        536 grey cards: 15-36 noble, 44-62 goblin, 96-112 clan, 128-156 boss; 64-90 mixes forest and undead (not separable)
        -> None.
        """
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float)
        m = (hsv[:, 1] > 90) & (hsv[:, 2] > 55) & (hsv[:, 2] <= 135)
        if m.sum() < 10:
            return None
        h = hsv[m].mean(0)[0]
        for a, b, n in ((15, 37, "adel"), (44, 63, "kobold"), (96, 113, "clan"), (128, 157, "boss")):
            if a <= h < b:
                return n
        return None

    @staticmethod
    def sterne(bild) -> int:
        """Sterne im Infofenster (1 orange, 2 silber, 3 gold) - 298 Fotos: 233/63/2."""
        hsv = cv2.cvtColor(bild[140:168, 362:450], cv2.COLOR_BGR2HSV)
        m = ((hsv[..., 2] > 150) & ((hsv[..., 1] > 120) | (hsv[..., 1] < 60))).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n, _, st, _ = cv2.connectedComponentsWithStats(m)
        return max(1, sum(1 for i in range(1, n) if 25 <= st[i, 4] <= 200))

    @staticmethod
    def _schaden_panel(bild) -> bool:
        """Red X (201,124) of the 'damage dealt' panel (red 0.36 / white 0.15)."""
        r = bild[112:138, 188:214].astype(int)
        rot = ((r[..., 2] > 170) & (r[..., 1] < 90) & (r[..., 0] < 90)).mean()
        weiss = ((r[..., 0] > 200) & (r[..., 1] > 200) & (r[..., 2] > 200)).mean()
        return rot >= 0.2 and weiss >= 0.06

    @staticmethod
    def goldkugeln(bild) -> list[tuple[int, int]]:
        """GOLDEN ?/! orb, in placement AND fight. The disc is ~46x46 with a very constant
        saturation of 151-163; dust clouds and flashes in the fight stay at <= 145.
        """
        hsv = cv2.cvtColor(bild[330:745, 95:470], cv2.COLOR_BGR2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        m = ((h >= 18) & (h <= 30) & (s > 80) & (v > 215)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        aus = []
        for i in range(1, n):
            x, y, w, hh, a = (int(q) for q in st[i])
            px, py = x + w // 2 + 95, y + hh // 2 + 330
            if (px > 385 and py > 640) or (px < 160 and py < 400):  # own ruler / opponent's ruler
                continue
            if 36 <= w <= 64 and 34 <= hh <= 64 and 0.75 < w / hh < 1.35 and a >= 800 and 148 <= s[lab == i].mean() <= 172:
                aus.append((px, py))
        return aus

    @staticmethod
    def kugeln(bild, gold: bool = False) -> list[tuple[int, int]]:
        """Orbs (?/!) are turquoise or purple and half transparent; the old brightness search did not find them over units (an
        orb lay there for 4 rounds). Only big blobs (>= 900 px) on the board.
        gold=True (placement phase only): also the GOLDEN quest orb level 3.
        """
        hsv = cv2.cvtColor(bild[380:745, 95:445], cv2.COLOR_BGR2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        aus = MTBot.goldkugeln(bild)
        if gold:
            # Golden ?-orb = ruler quest level 3 (3-star troop or 24 elixir) lay above the mega knight and was never tapped. Colour
            # H 20-30, S > 80, V > 220, blob ~50x50. Unique in the placement phase (many golden effects in the fight); it must also
            # have been at the same spot in the previous call (< 5 s).
            m = ((h >= 20) & (h <= 30) & (s > 80) & (v > 220)).astype(np.uint8)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            n, lab_g, st, cen = cv2.connectedComponentsWithStats(m)
            jetzt, neu = time.time(), []
            for i in range(1, n):
                w, hh, a = st[i, 2], st[i, 3], st[i, 4]
                x, y = int(cen[i][0]) + 95, int(cen[i][1]) + 380
                if x > 385 and y > 640:
                    continue   # eigener Herrscher unten rechts
                if 38 <= w <= 80 and 38 <= hh <= 80 and a >= 1000 and a / (w * hh) >= 0.45:  # 70 -> 80 (pulses, 73x69)
                    if any(abs(x - q[0]) < 25 and abs(y - q[1]) < 25 for q in aus):
                        continue
                    neu.append((x, y))
                    # Orb S ~156, almost square; 3-star flash S 111, 78x46 -> only saturated round blobs immediately
                    if a >= 1500 and 0.7 <= w / hh <= 1.4 and s[lab_g == i].mean() >= 135:
                        aus.append((x, y))  # big gold orb immediately (was tapped only after 8 s)
            alt = _GOLD["pts"] if jetzt - _GOLD["t"] < 5 else []
            aus += [p for p in neu if p not in aus and any(abs(p[0] - q[0]) < 15 and abs(p[1] - q[1]) < 15 for q in alt)]
            _GOLD["pts"], _GOLD["t"] = neu, jetzt
        for m in (((h > 80) & (h < 100) & (s > 90) & (v > 170)),
                  ((h > 130) & (h < 160) & (s > 90) & (v > 150))):
            m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            n, _, st, cen = cv2.connectedComponentsWithStats(m)
            for i in range(1, n):
                w, hh, a = st[i, 2], st[i, 3], st[i, 4]
                if 25 <= w <= 70 and 25 <= hh <= 70 and a >= 900:
                    aus.append((int(cen[i][0]) + 95, int(cen[i][1]) + 380))
                elif a >= 1800 and w <= 150 and hh <= 150 and min(w, hh) >= 25:
                    # two purple ?-orbs touch -> one blob 86x58 (orbs were still there at round end) -> tap the maxima of the distance
                    # transform individually
                    maske = (_ == i).astype(np.uint8)
                    d = cv2.distanceTransform(cv2.morphologyEx(maske, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)), cv2.DIST_L2, 5)
                    spitzen = (d >= 12) & (d >= cv2.dilate(d, np.ones((31, 31), np.uint8)) - 0.5)
                    pts = []
                    for y, x in zip(*np.nonzero(spitzen)):
                        if all(abs(x - px) > 22 or abs(y - py) > 22 for px, py in pts):
                            pts.append((x, y))
                    aus += [(int(x) + 95, int(y) + 380) for x, y in pts] or [(int(cen[i][0]) + 95, int(cen[i][1]) + 380)]
        # The most common ?-orbs are LIGHT GREEN (H 42-50, S 95-165, V > 210; grass: H 37-41, V < 200); never detected, 3 orbs
        # lay there at once. Two touching orbs form one blob -> maxima of the distance transform.
        g = ((h >= 42) & (h <= 50) & (s > 95) & (s < 165) & (v > 210)).astype(np.uint8)
        g = cv2.morphologyEx(g, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(g)
        for i in range(1, n):
            w, hh, a = st[i, 2], st[i, 3], st[i, 4]
            if w < 25 or hh < 25 or a < 500:
                continue
            if w <= 70 and hh <= 70:
                aus.append((int(cen[i][0]) + 95, int(cen[i][1]) + 380))
                continue
            maske = (lab == i).astype(np.uint8)
            d = cv2.distanceTransform(cv2.morphologyEx(maske, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)), cv2.DIST_L2, 5)
            spitzen = (d >= 12) & (d >= cv2.dilate(d, np.ones((31, 31), np.uint8)) - 0.5)
            pts = []
            for y, x in zip(*np.nonzero(spitzen)):
                if all(abs(x - px) > 22 or abs(y - py) > 22 for px, py in pts):
                    pts.append((x, y))
            aus += [(int(x) + 95, int(y) + 380) for x, y in pts] or [(int(cen[i][0]) + 95, int(cen[i][1]) + 380)]
        return aus

    def selbst_tot(self, bild) -> bool:
        """Own player field at the top = turquoise background; a skull in it = eliminated (spectator)."""
        t = self.v.get("eigen_tot")
        if t is None:
            return False
        for k in range(4):
            x1 = 135 * k
            hsv = cv2.cvtColor(bild[5:40, x1 + 5:x1 + 130], cv2.COLOR_BGR2HSV)
            if float(((hsv[..., 0] > 85) & (hsv[..., 0] < 105) & (hsv[..., 1] > 120) & (hsv[..., 2] > 150)).mean()) > 0.3:
                return float(cv2.matchTemplate(bild[40:86, x1 + 40:x1 + 100], t, cv2.TM_CCOEFF_NORMED).max()) > 0.8
        return False

    @staticmethod
    def kugel_tuerkis(bild, p) -> bool:
        """Turquoise (H 80-100) = blue flash floor tile (jump tile), not an orb."""
        x, y = p
        hsv = cv2.cvtColor(bild[max(0, y - 6):y + 7, max(0, x - 6):x + 7], cv2.COLOR_BGR2HSV)
        hh = hsv[..., 0][(hsv[..., 1] > 90) & (hsv[..., 2] > 150)]
        return hh.size > 10 and 80 < float(np.median(hh)) < 100

    def reichweite(self, b, dy=-8) -> int | None:
        """Tap a unit, read the range (arc symbol) in the info window (tested on 14 captures: valkyrie 1, bomber 2, archers 3),
        close the window.
        """
        v = self.v.get("knopf_verkaufen")
        self.g.tippe(b[0], b[1] + dy)
        time.sleep(0.45)
        bild = self.g.foto()
        rw = None
        if v is not None and float(cv2.matchTemplate(bild, v, cv2.TM_CCOEFF_NORMED).max()) > 0.8:
            crop = cv2.resize(bild[280:306, 505:530], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)  # the arc edge read 3 as 8 (14/14 captures correct now)
            t = "".join(self.ocr().readtext(crop, detail=0, allowlist="0123456789"))
            rw = int(t[0]) if t[:1].isdigit() else None
        self.g.tippe(60, 230); time.sleep(0.3)
        return rw

    def infofenster(self, b, dy=-8):
        """Tap a unit -> (image, sell button position) or (image, None)."""
        v = self.v.get("knopf_verkaufen")
        self.g.tippe(b[0], b[1] + dy)
        time.sleep(0.45)
        bild = self.g.foto()
        r = cv2.matchTemplate(bild, v, cv2.TM_CCOEFF_NORMED)
        _, w, _, (x, y) = cv2.minMaxLoc(r)
        if w < 0.8:
            return bild, None
        self.merken(b, self.eig_aus(bild[172:197, 373:398]), self.sterne(bild))
        return bild, (x + v.shape[1] // 2, y + v.shape[0] // 2)

    def _ausschnitt(self, p):
        """Unit in the frame from the start of the loop (no open window), below the health bar."""
        b = getattr(self, "_bild", None)
        if b is None:
            return None
        x, y = p
        c = b[max(0, y - 24):y + 20, max(0, x - 18):x + 18]
        return cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) if c.size else None

    def merken(self, p, e, st) -> None:
        a = self._ausschnitt(p)
        if a is None or e is None:
            return
        mc = getattr(self, "info_cache", {})
        for q in [q for q in mc if abs(q[0] - p[0]) < 15 and abs(q[1] - p[1]) < 15]:
            del mc[q]
        mc[p] = (e, st, a)
        self.info_cache = mc

    def vorab(self, p):
        """(trait, stars) of a unit already looked at, if it still looks the same, otherwise None."""
        a = self._ausschnitt(p)
        if a is None:
            return None
        for q, (e, st, c) in getattr(self, "info_cache", {}).items():
            if abs(q[0] - p[0]) < 15 and abs(q[1] - p[1]) < 15:
                if c.shape == a.shape and float(cv2.matchTemplate(a, c, cv2.TM_CCOEFF_NORMED)[0, 0]) > 0.75:
                    self.cache_treffer = getattr(self, "cache_treffer", 0) + 1
                    return e, st
                return None
        return None

    def haupt_eig(self) -> str:
        """Main trait: what we already have (2 points per unit) + base value."""
        # Boss is never the main trait (haupt=boss: 8 games average 2.75; board swap sold noble/goblin for bosses)
        return max((e for e in self.EIG_WERT if e != "boss"), key=lambda e: 2 * self.eig_zahl.get(e, 0) + self.EIG_WERT[e])

    def runde(self) -> bool:
        """Orbs -> buy (merge > main trait > value) -> bench to board -> equipment -> board swap (1-star others for main trait)
        -> clean up the bench. Fast: short pauses.
        """
        # Remember the start time of the placement phase; runde() is entered several times per phase, and with a fresh start
        # 'time.time() - start < 19' always stayed true.
        ps = getattr(self, "_pstart", 0.0)
        gleiche_phase = time.time() - ps < 70  # was 35
        start = ps if gleiche_phase else time.time()
        if not gleiche_phase:
            self.runde_nr = getattr(self, "runde_nr", 0) + 1
        self._pstart = start
        ende = start + 60  # was entry + 24 s (phase lasts up to 68 s)
        self._abbruch = False
        kaeufe = item_versuche = 0
        # Limits apply per placement phase; resetting them on every re-entry meant unlimited dicing/board swaps/clean-up.
        zyklen, verkauft, tausch = getattr(self, "_zaehler", (0, 0, 0)) if gleiche_phase else (0, 0, 0)
        bank_versucht = bank_fehl = fehlkaeufe = leer = 0
        feld_fehl = set()  # tiles where placing failed
        kugel_tipps = finanz = intro = nachschau = 0
        stur_n = umstellen = 0
        bank_ok = []  # bench units that fit the comp (checked this round)
        drei_gemeldet = set()  # shop slots with a 3-star gold frame (log only once)
        stern_n = 0  # bench star checks this phase
        stern_gepr = []  # bench positions already checked
        stern_paare = []  # (bench, board) pairs already dragged this phase
        unnoetig_n = 0  # board checks for UNNOETIG-VERKAUF this phase
        fz = None  # shop slot something was just sold for
        team_bek = None
        # easyOCR mostly fails to read the elixir digit in the drop (single digits not at all, otherwise often '0'/'1') -> no
        # buys, place 4. Now: estimate an upper bound; buy until a buy has no effect, then cap = price - 1.
        dk = getattr(self, "_deckel", (30, 0.0))
        probe_grau = False  # trait unreadable = card grey (too expensive): 104 of 127 buys failed
        deckel = dk[0] if time.time() - dk[1] < 20 else 30  # runde() is sometimes re-entered mid-phase
        zuerst = None  # bench unit of the main trait after a board swap
        geprueft = []  # board positions already inspected this round
        while time.time() < ende:
            bild = self.g.foto()
            self._bild = bild
            ph = self.phase(bild)
            if ph != "platzierung":
                # VS intro (round 1) covers the shop -> 'unknown' -> abort + 15 s lock: the second unit in round 1 was never bought. Wait
                # briefly instead of aborting.
                if ph == "unbekannt" and intro < 12:
                    intro += 1; time.sleep(0.5); continue
                self._abbruch = True  # phase gone (intro/fight) -> no 15 s lock
                break
            if self.info_schliessen(bild):
                continue
            if self.selbst_tot(bild):
                if not getattr(self, "_tot_gemeldet", False):
                    self._tot_gemeldet = True
                    self.speichern(bild, "selbst_tot")
                    self.log("SELBST AUSGESCHIEDEN (Totenkopf im eigenen Feld) - keine Aktionen mehr")
                self._abbruch = True
                time.sleep(2)
                break
            # --- 0) Orbs: tap the upper edge (the centre often hits the unit below)
            # If a unit lies behind the orb, the tap opens its info window -> next try at another spot of the orb (bottom, left,
            # right, centre).
            VERSATZ = ((0, -14), (0, 14), (-18, 0), (18, 0), (0, 0))
            def fehl(p):
                return sum(abs(p[0] - q[0]) < 25 and abs(p[1] - q[1]) < 25 for q in self.orb_sperre)
            k = [p for p in self.kugeln(bild, gold=True) if fehl(p) < len(VERSATZ)]
            if k and kugel_tipps < 14:
                kugel_tipps += 1
                p = k[0]
                dx, dy = VERSATZ[fehl(p)]
                self.g.tippe(p[0] + dx, p[1] + dy)
                time.sleep(0.5)
                nb = self.g.foto()
                if self.info_schliessen(nb):
                    self.orb_sperre.append(p)
                elif any(abs(p[0] - q[0]) < 25 and abs(p[1] - q[1]) < 25 for q in self.kugeln(nb, gold=True)):  # 10 px let flash tiles be tapped twice
                    # Turquoise hexagon floor tiles (new map) counted as orbs -> 14 taps per round, no buy, out after 3 rounds. If the 'orb'
                    # stays after the tap, it is none -> lock it for this game after 2 tries.
                    # Blue flash hexagons were tapped 3x each (~12 s in round 1) -> lock at once.
                    # Only lock turquoise at once; a green orb behind the giant was locked after one tap and lay there for 3 rounds;
                    # green/purple -> next VERSATZ spot
                    if self.kugel_tuerkis(bild, p):
                        self.orb_sperre.extend([p] * len(VERSATZ))
                    else:
                        self.orb_sperre.append(p)
                self.log(f"KUGEL bei {p} getippt (Versatz {dx},{dy})")
                continue
            einheiten = self.eigene_einheiten(bild)
            bank = [e for e in einheiten if e[1] > 728]
            feld = [e for e in einheiten if e[1] <= 728]
            team = self.team(bild)
            frisch = team is not None  # team display read in THIS frame (otherwise old value)
            if team:
                team_bek = team
            elif team_bek:
                team = team_bek
            frei = (team[1] - team[0]) if team else 0
            voll = (team is not None and frei <= 0) or (bank_fehl > 0 and not frisch)
            # Round 2 went into the fight with 3/4 units, 3 elixir + barbarian (2) in the shop: team display unreadable (21 % of all
            # buys team=None), the old value counted as full -> nothing bought. Uncertain full + empty bench + elixir >= 2 -> try one
            # filler anyway; if it lands on the bench, placing fails (bank_fehl) and 'full' is confirmed.
            unsicher_voll = voll and not frisch and bank_fehl == 0
            kosten = self.preise(bild)
            self._deckel = (deckel, time.time())
            elix = deckel if any(kosten) else None
            if elix is not None:
                # Digit templates read the drop (2638 captures: 0 misreads, 25 % None)
                el = elixier_lesen(bild)
                if el is not None:
                    elix = deckel = el
                    self._el_gelesen = el
            if elix is None:
                leer += 1
                if leer in (2, 5):
                    self.g.tippe(60, 230); self.log("POPUP? Laden unlesbar - tippe neutral (60,230)")
                time.sleep(0.4); continue
            haupt = self.haupt_eig()
            # Trait bar: grey = 1/2 (half, does nothing), coloured = active.
            # 105 games: 1 active trait place 2.85 / 2: 2.52 / 3: 2.31 -> complete traits
            syn = eigenschaften(bild)
            halb = {t for t, a in syn.items() if not a}
            aktiv = {t for t, a in syn.items() if a}
            # Boss build situational: share of shop images with a boss card (pool availability)
            build = getattr(self, "build", "kern")
            le = [self.laden_eig(bild, i) if kosten[i] else None for i in range(3)]
            self.laden_bilder = getattr(self, "laden_bilder", 0) + 1
            self.boss_bilder = getattr(self, "boss_bilder", 0) + ("boss" in le)
            # Only from round 4 and >= 15 shop images; in rounds 1-2 the boss build buys nothing (the shop hardly refreshes) and
            # 5-cost cards are rare early (1/10, 0/6)
            if build == "boss" and team and team[1] >= 5 and self.eig_zahl.get("boss", 0) < 1                     and self.laden_bilder >= 15 and self.boss_bilder / self.laden_bilder < BOSS_MIN_ANTEIL:
                self.build = build = "kern"
                self.log(f"BUILD: Boss -> Kern (Boss nur in {self.boss_bilder}/{self.laden_bilder} Ladenbildern - Pool vergeben)")
            fruh_sparen = build == "boss" and team is not None and team[1] <= 3 and team[0] >= 1
            jagd_stark = str(self.g.profil) in JAGD_STARK
            jagd_frueh = str(self.g.profil) in JAGD_PROFILE and getattr(self, "runde_nr", 9) <= (5 if jagd_stark else 4)
            spar_frueh = str(self.g.profil) in SPAR_PROFILE and getattr(self, "runde_nr", 9) <= 3
            # --- 1) Kaufen
            beste, wert, grund, beig, bname = None, -1e9, "", None, None
            if elix is not None and fehlkaeufe < 4:
                for i in range(3):
                    kk = kosten[i]
                    if not kk or kk > elix:
                        continue
                    pf = self.pfeil(bild, i)
                    drei = pf and self.gold_rahmen(bild, i)
                    e = self.laden_eig(bild, i)
                    nm = karte_name(bild, i)
                    namen_an = str(self.g.profil) in NAMEN_PROFILE
                    kern = nm in (KERN_NAMEN if namen_an else KERN)
                    ziel = str(self.g.profil) == ZIEL_PROFIL and nm in ZIEL
                    zprof = str(self.g.profil) == ZIEL_PROFIL
                    if e is None and probe_grau and i != fz:
                        continue
                    ew = self.EIG_WERT.get(e, 2)
                    if self.zwei:
                        if drei:
                            # 3 stars beat everything (a merge needs no free slot)
                            r = (500 - kk, "pfeil")
                            if i not in drei_gemeldet:
                                drei_gemeldet.add(i)
                                self.log(f"3 STERNE im Laden: slot={i} name={nm} eig={e} kosten={kk} (Goldrahmen) - Vorrang")
                        else:
                            r = self.zwei_wert(nm, e, pf, kk, team, voll and not unsicher_voll, max(frei, 1 if unsicher_voll else 0), bank, elix, feld)
                        if r is None:
                            continue
                        w, gr = r
                        if gr == "zyklus" and spar_frueh:
                            continue
                        if gr == "zyklus" and zyklen >= (25 if getattr(self, "stur", False) or elix >= 12 else 10):
                            continue
                        if gr in ("zyklus", "fueller") and bank and frei > 0 and bank_versucht < 4 and bank_fehl < 2:
                            continue  # bench to board first (round 3: 3/5 with 2 units on the bench)
                        if i == fz:
                            w += 300
                        if w > wert:
                            beste, wert, grund, beig, bname = i, w, gr, e, nm
                        continue
                    if drei:
                        # 3 stars beat everything in flex mode too
                        if i not in drei_gemeldet:
                            drei_gemeldet.add(i)
                            self.log(f"3 STERNE im Laden: slot={i} name={nm} eig={e} kosten={kk} (Goldrahmen) - Vorrang")
                        w, gr = 500 - kk, "pfeil"
                        if i == fz:
                            w += 300
                        if w > wert:
                            beste, wert, grund, beig, bname = i, w, gr, e, nm
                        continue
                    if build == "boss" and not pf and fruh_sparen:
                        continue  # save in rounds 1-2 (the king gives elixir on defeat)
                    if build == "boss" and e == "boss" and len(bank) < 5:
                        w, gr = 180 - kk, "boss"  # boss build: take every boss
                        if i == fz:
                            w += 300
                        if w > wert:
                            beste, wert, grund, beig, bname = i, w, gr, e, nm
                        continue
                    if build == "boss" and not pf and e != "wald" and voll:
                        continue  # save elixir for bosses (no cycle/other bench units)
                    if pf:
                        # merge: +1 elixir back and double stats, always
                        w, gr = 200 + (30 if e == haupt else 0) + (20 if kern else 0) + (40 if ziel else 0) + ew - kk, "pfeil"
                    elif KOPIE_AN and nm and getattr(self, "namen", {}).get(nm, 0) in (2, 3) and len(bank) < 4                             and team and team[1] >= 4:
                        # Copy of an already merged unit (2 stars) -> prepare the next merge
                        # (33 games: 7-11 merges -> place 1-2, 1-4 -> place 3-4)
                        w, gr = (170 if str(self.g.profil) in KOPIE_PROFILE else 95) + (20 if kern else 0) + (40 if ziel else 0) - kk, "kopie"
                    elif bank and frei > 0 and bank_versucht < 4 and bank_fehl < 2:
                        continue  # free slot + bench -> place first (dicing ran 10x before, round with 5/6)
                    elif not voll and len(bank) < (5 if team else 2):  # round 1 (team display often unreadable) bought only 1 of 2
                        # first bench units (often main trait) to the board, then buy new
                        sb = 70 if e in halb else (30 if e in aktiv else 0)  # activates/extends a trait
                        if build == "boss":
                            sb = 60 if e == "wald" else -40  # next to bosses only forest
                        w, gr = 100 + sb + (20 if e == haupt else 0) + (30 if kern else 0) + 6 * ew - kk, "team"  # meta unit
                        if zprof:  # prefer the target comp; others from team 4 only if they complete a trait
                            if ziel:
                                w += 60
                            elif team and team[1] >= 4 and sb < 70:
                                w -= 40
                        # (test profile only): elixir must suffice for the remaining free slots (round 1 boss bandit for 4 instead of 2x 2-cost
                        # -> 2/3, 3/4, 4/5, 3 HP after 2 fights, place 4)
                        if elix < 30:  # on all profiles (round 1 boss bandit 4 -> 2/3, out after 3 rounds)
                            fr = frei if team else max(1, 3 - len(feld))
                            if fr >= 2 and elix - kk < 2 * (fr - 1):
                                w -= 150  # -60 was not enough (golden knight 4 in round 1, 2/3, place 4 after 3 rounds)
                    elif e is not None and e != "boss" and (e in halb or e == haupt) and len(halb - {e}) >= 1 and len(bank) < 4 and elix - kk >= 1:
                        # Team full, but a lone unit (grey trait) on the board -> swap candidate
                        w, gr = 80 + (10 if e in halb else 0) - kk, "haupt-bank"  # for the board swap
                    elif e == "boss" and len(bank) < 4 and elix - kk >= 0 and (
                            (team and team[1] >= 5) or self.eig_zahl.get("boss", 0) < 1) and (not voll or not bank):
                        # Team full + bench occupied -> a boss would never reach the board (clean-up sold it again at once)
                        # Early (team <= 4) at most 1 boss; 2+ bosses in rounds 1-3: average 2.76 (17 games), 0-1: 2.2/2.27
                        # Boss supers (P.E.K.K.A, mega knight, mini P.E.K.K.A, monk = S/A tier) were bought as cycle and sold again at once ->
                        # keep
                        w, gr = 85 - kk, "boss"
                    elif voll and bank and halb and tausch < 1 and time.time() - start < 5:  # was 12; only if a swap is possible (23 elixir were left unused)
                        continue  # check board swap first, otherwise the bot dices the time away
                    elif not spar_frueh and len(bank) < 5 and elix - kk >= (0 if jagd_frueh and not (str(self.g.profil) in RESERVE_PROFILE and getattr(self, 'runde_nr', 9) >= 3) else 2) and zyklen < (30 if elix >= 12 else (20 if jagd_stark else 14) if jagd_frueh else 10):  # dicing costs net 1 (sale = price - 1); cycling at 1 left was dropped
                        w, gr = 20 - 3 * kk + ew - (10 if kern else 0), "zyklus"
                    else:
                        continue
                    if namen_an and gr in ("team", "haupt-bank", "boss", "kopie", "fueller") and nm:
                        w += NAME_WERT.get(nm, 0)
                    if i == fz:
                        w += 300  # after FINANZ it bought another card first (forest instead of noble)
                    if w > wert:
                        beste, wert, grund, beig, bname = i, w, gr, e, nm
            if beste is not None and kaeufe < 30:
                vorher = [self.karte(bild, i) for i in range(3)]
                self.g.tippe(LADEN_X[beste], LADEN_Y)
                time.sleep(0.35)
                nach = self.g.foto()
                ok = not all(self.gleich(self.karte(nach, i), vorher[i]) > 0.9 for i in range(3))
                self.log(f"KAUF slot={beste} kosten={kosten[beste]} eig={beig} name={bname} haupt={haupt} build={build} grund={grund} "
                         f"elixier={elix} team={team} bank={len(bank)}: {'OK' if ok else 'ohne Wirkung'}")
                if not ok:
                    fehlkaeufe += 1; fz = None
                    if beig is None:  # only a FAILED buy with unreadable trait shows 'grey'
                        probe_grau = True
                    if beig is not None:  # shop visible (not VS intro) -> real elixir shortage
                        deckel = min(deckel, kosten[beste] - 1)
                    self.info_schliessen(nach)
                    continue
                kaeufe += 1
                fz = None
                if deckel < 30:
                    deckel = deckel - kosten[beste] + (1 if grund == "pfeil" else 0)
                if grund in ("team", "haupt-bank", "boss", "pfeil", "kopie", "ziel", "fueller") and bname:
                    self.namen = getattr(self, "namen", {}); self.namen[bname] = self.namen.get(bname, 0) + 1
                if grund in ("team", "haupt-bank", "boss") and beig:
                    self.eig_zahl[beig] = self.eig_zahl.get(beig, 0) + 1
                if self.zwei and grund in ("ziel", "pfeil", "fueller", "kopie"):
                    if grund == "ziel" and bname is None and beig == "boss":
                        self.namen = getattr(self, "namen", {}); self.namen["Boss"] = self.namen.get("Boss", 0) + 1
                    self.taktik_waehlen(team)
                if grund == "team" and team_bek and team_bek[0] < team_bek[1]:
                    team_bek = (team_bek[0] + 1, team_bek[1])
                if grund == "zyklus":
                    zyklen += 1
                    nb = [e for e in self.eigene_einheiten(nach) if e[1] > 728]
                    neu = [e for e in nb if all(abs(e[0] - a[0]) > 25 for a in bank)]
                    behalte = (beig == haupt and len(nb) <= 3)  # holding seeds (A/B) = 4.4 out after 3 rounds (elixir tied up) -> dropped
                    if getattr(self, "stur", False):
                        behalte = False  # always sell dice units from the bench again (shop refresh)
                    if neu and not behalte:
                        _, knopf = self.infofenster(neu[0])
                        if knopf:
                            self.g.tippe(*knopf); time.sleep(0.35)
                        else:
                            self.g.tippe(60, 230); time.sleep(0.3)
                        self.log(f"ZYKLUS: {neu[0]} wieder verkauft: {'OK' if knopf else 'Knopf fehlt'}")
                continue
            # --- 1b) Finance sale: main card (or merge) grey in the shop = too expensive
            # -> sell another unit (bench, otherwise a 1-star board unit with a full team).
            # A final (place 2) was lost with noble 5/6, 1 elixir, princess grey in the shop.
            # In round 1 (team 1/2) two board units were sold and the card still not paid -> only from team size 4, once per round,
            # board only with a really full team.
            if FINANZ_AN and beste is None and finanz < 1 and team and team[1] >= 4 and time.time() - start < 20:  # A/B: only 12 with FINANZ
                ziel = None
                for i in range(3):
                    if kosten[i] and self.laden_eig(bild, i) is None:
                        eg = self.eig_grau(bild[911:925, LADEN_X[i] - 7:LADEN_X[i] + 7])
                        if eg and (eg == haupt or self.pfeil(bild, i)):
                            ziel = (i, eg); break
                if ziel:
                    finanz += 1
                    kand = sorted(bank, key=lambda p: -p[0])[:3]
                    if team[0] >= team[1]:
                        kand += [f for f in sorted(feld, key=lambda p: -p[1])
                                 if not any(abs(f[0] - g[0]) < 20 and abs(f[1] - g[1]) < 20 for g in geprueft)][:3]
                    for u in kand:
                        istfeld = u[1] <= 728
                        if istfeld:
                            geprueft.append(u)
                        ib, knopf = self.infofenster(u, 12 if istfeld else -8)
                        if not knopf:
                            self.g.tippe(60, 230); time.sleep(0.3); continue
                        e = self.eig_aus(ib[172:197, 373:398]); st = self.sterne(ib)
                        if e not in (haupt, ziel[1], "boss", None) and st == 1:
                            self.g.tippe(*knopf); time.sleep(0.35)
                            self.log(f"FINANZ: {u} ({e}) verkauft fuer graue Karte slot={ziel[0]} ({ziel[1]}, kosten={kosten[ziel[0]]})")
                            deckel, probe_grau, fehlkaeufe = 30, False, 0
                            fz = ziel[0]
                            if istfeld and team_bek:
                                team_bek = (team_bek[0] - 1, team_bek[1])
                            break
                        self.g.tippe(60, 230); time.sleep(0.3)
                    continue
            # --- 1c) strict: team full -> sell every bench unit without a comp trait. With a free team slot it goes to the board
            # first.
            if getattr(self, "stur", False) and voll and frisch and bank and stur_n < 6:
                tr = TAKTIK_EIG[getattr(self, "taktik", "offen")]
                offen_b = [b for b in bank if all(abs(b[0] - q[0]) > 25 for q in bank_ok)]
                if offen_b:
                    b = max(offen_b, key=lambda p: p[0])
                    stur_n += 1
                    ib, knopf = self.infofenster(b)
                    e = self.eig_aus(ib[172:197, 373:398]) if knopf else None
                    if knopf and e is not None and e not in tr:
                        self.g.tippe(*knopf); time.sleep(0.35)
                        self.log(f"STUR-VERKAUF: Bank {b} ({e}) passt nicht zu {getattr(self, 'taktik', 'offen')} {sorted(tr)}")
                    else:
                        bank_ok.append(b)
                        self.g.tippe(60, 230); time.sleep(0.3)
                    continue
            # --- 1d) UNNOETIG-VERKAUF: sell units not needed by the active traits. Team full + something useful in the shop -> sell
            # a lone 1-star board unit, buy the slot
            if voll and frisch and feld and unnoetig_n < 5 and time.time() - start < 17 and not bank:
                stur_m = getattr(self, "stur", False)
                tr = TAKTIK_EIG[getattr(self, "taktik", "offen")] if self.zwei else set()
                zl = ZIELE[getattr(self, "taktik", "offen")] if self.zwei else set()
                kand_l = []
                for i in range(3):
                    kk = kosten[i]
                    if not kk or le[i] is None:
                        continue
                    pf_i = self.pfeil(bild, i)
                    if pf_i:
                        if elix < kk <= elix + 1:  # merge/3 stars missing 1 elixir
                            kand_l.append((i, le[i]))
                        continue
                    nm_i = karte_name(bild, i)
                    gut = (nm_i in zl) if (self.zwei and stur_m) else (le[i] in aktiv or le[i] == haupt or nm_i in KERN)
                    if gut and kk <= elix + 1:
                        kand_l.append((i, le[i]))
                gesehen = False
                if kand_l:
                    li, le_i = kand_l[0]
                    for f in sorted(feld, key=lambda p: -p[1]):
                        if unnoetig_n >= 5:
                            break
                        if any(abs(f[0] - g[0]) < 20 and abs(f[1] - g[1]) < 20 for g in geprueft):
                            continue
                        geprueft.append(f)
                        c = self.vorab(f)
                        if c and (c[1] >= 2 or c[0] in aktiv or c[0] == le_i or (c[0] in tr if self.zwei else (c[0] == haupt or c[0] == "boss"))):
                            continue
                        unnoetig_n += 1
                        gesehen = True
                        ib, knopf = self.infofenster(f, 12)
                        if not knopf:
                            self.g.tippe(60, 230); time.sleep(0.3); continue
                        e = self.eig_aus(ib[172:197, 373:398]); st = self.sterne(ib)
                        brauchen = e is None or st >= 2 or e in aktiv or e == le_i or (e in tr if self.zwei else (e == haupt or e == "boss"))
                        if not brauchen:
                            self.g.tippe(*knopf); time.sleep(0.4)
                            self.log(f"UNNOETIG-VERKAUF: Feld {f} ({e}, 1 Stern, Eigenschaft inaktiv) fuer Laden slot={li} ({le_i}, "
                                     f"kosten={kosten[li]}) aktiv={sorted(aktiv)} halb={sorted(halb)}")
                            fz, deckel, fehlkaeufe = li, 30, 0
                            if team_bek:
                                team_bek = (team_bek[0] - 1, team_bek[1])
                            break
                        self.g.tippe(60, 230); time.sleep(0.3)
                if gesehen:
                    continue
            # --- 2) bench to board if there is room
            if (frei > 0 or ((team is None or not frisch) and bank_fehl < 2)) and bank and bank_versucht < 4 and bank_fehl < 2:
                felder = [f for f in FELDER if self.ist_gras(bild, f) and f not in feld_fehl]
                if felder:
                    b = min(bank, key=lambda e: abs(e[0] - zuerst[0])) if zuerst else bank[0]
                    bank_versucht += 1
                    if (AUFSTELLUNG_AN or str(self.g.profil) in AUFSTELLUNG_PROFILE or getattr(self, "stur", False)) and time.time() - start < 20:
                        # A/B 07:00: Nahkampf vorn, Fernkampf (Reichweite >= 2) hinten
                        rw = self.reichweite(b)
                        reihe = HINTEN if (rw or 1) >= 2 else VORNE
                        frei_r = [f for f in reihe if self.ist_gras(bild, f) and f not in feld_fehl]
                        if frei_r:
                            felder = frei_r
                        self.log(f"AUFSTELLUNG: Reichweite {rw} -> {felder[0]}")
                    self.g.ziehe(b[0], b[1] + 12, felder[0][0], felder[0][1], 350)  # -8 was above the bench
                    time.sleep(0.4)
                    nb = [e for e in self.eigene_einheiten(self.g.foto()) if e[1] > 728]
                    ok = len(nb) < len(bank)
                    if not ok:
                        bank_fehl += 1
                        feld_fehl.add(felder[0])
                        if frisch and frei > 0:
                            self.setz_klemmt = getattr(self, "setz_klemmt", 0) + 1  # the same tile (242,650) twice without effect, board stayed 6/7
                    self.log(f"SETZE bank={b} -> feld={felder[0]} team={team}: {'OK' if ok else 'ohne Wirkung'}")
                    continue
            # --- 3) equipment
            items = self.gegenstaende(bild)
            feld_s = sorted(feld, key=lambda p: p[1])
            if items and feld_s and item_versuche < min(4, len(feld_s)):
                ziel = feld_s[item_versuche % len(feld_s)]; item_versuche += 1
                self.g.ziehe(items[0], self.ITEM_Y, ziel[0], ziel[1] + 12, 800)
                time.sleep(0.45)
                nachher = self.g.foto()
                ok = len(self.gegenstaende(nachher)) < len(items)
                self.log(f"AUSRUESTUNG slot_x={items[0]} -> einheit {ziel}: {'OK' if ok else 'ohne Wirkung'}")
                if not ok:
                    self.info_schliessen(nachher)
                continue
            # --- 3b) A unit with stars does nothing on the bench: play it or sell it. Team full + bench unit with >= 2 stars -> drag
            # onto a board unit with fewer stars (the game swaps); if there is no weaker one, sell and use the elixir.
            if voll and bank and stern_n < 3 and time.time() - start < 22:
                kand = [b for b in bank if all(abs(b[0] - q[0]) > 25 for q in stern_gepr)]
                if kand:
                    b = kand[0]
                    stern_n += 1
                    stern_gepr.append(b)
                    c = self.vorab(b)
                    if c and c[1] < 2:
                        sb = c[1]
                    else:
                        ib, knopf = self.infofenster(b)
                        sb = self.sterne(ib) if knopf else 0
                    if sb >= 2:
                        self.g.tippe(60, 230); time.sleep(0.3)
                        ziel_f = sf = None
                        schon = False
                        for f in sorted(feld, key=lambda p: -p[1])[:5]:
                            if any(abs(bq[0] - b[0]) < 25 and abs(fq[0] - f[0]) < 20 and abs(fq[1] - f[1]) < 20
                                   for bq, fq in stern_paare):
                                schon = True
                                continue
                            c2 = self.vorab(f)
                            if c2 and c2[1] >= sb:
                                continue
                            ib2, k2 = self.infofenster(f, 12)
                            st2 = self.sterne(ib2) if k2 else None
                            self.g.tippe(60, 230); time.sleep(0.3)
                            if st2 is not None and st2 < sb:
                                ziel_f, sf = f, st2
                                break
                        if ziel_f:
                            self.g.ziehe(b[0], b[1] + 12, ziel_f[0], ziel_f[1] + 12, 600)
                            time.sleep(0.5)
                            stern_paare.append((b, ziel_f))
                            bank_ok = [q for q in bank_ok if abs(q[0] - b[0]) > 25]
                            stern_gepr = [q for q in stern_gepr if abs(q[0] - b[0]) > 25]
                            self.log(f"STERNE-TAUSCH: Bank {b} ({sb} Sterne) auf Feld {ziel_f} ({sf} Stern) gezogen")
                        elif schon:
                            self.log(f"STERNE-TAUSCH: Bank {b} - Zug schon versucht, Einheit fuer diese Phase gesperrt")
                        else:
                            ib, knopf = self.infofenster(b)
                            if knopf:
                                self.g.tippe(*knopf); time.sleep(0.35)
                                self.log(f"BANK-VERKAUF: {b} ({sb} Sterne) - Feld hat nichts Schwaecheres")
                            else:
                                self.g.tippe(60, 230); time.sleep(0.3)
                    else:
                        self.g.tippe(60, 230); time.sleep(0.3)
                    continue
            # --- 4) Board swap: main trait on the bench, team full -> sell a 1-star board unit of ANOTHER trait (2/3 stars stay!).
            # Never sacrifice strong units; only early in the phase.
            if bank_fehl == 0 and getattr(self, 'setz_klemmt', 0) < 2 and self.zwei and voll and bank and tausch < 3 and time.time() - start < 20:
                tausch += 1
                tr = TAKTIK_EIG[getattr(self, "taktik", "offen")]
                bb = None
                for b in bank[:3]:
                    c = self.vorab(b)
                    if c:
                        e = c[0]
                    else:
                        ib, knopf = self.infofenster(b)
                        e = self.eig_aus(ib[172:197, 373:398]) if knopf else None
                        self.g.tippe(60, 230); time.sleep(0.3)
                    if e in tr:
                        bb = b; break
                if bb:
                    for f in sorted(feld, key=lambda p: -p[1]):
                        if any(abs(f[0] - g[0]) < 20 and abs(f[1] - g[1]) < 20 for g in geprueft):
                            continue
                        geprueft.append(f)
                        c = self.vorab(f)
                        if c and not (c[0] not in tr and c[0] is not None and c[1] == 1):
                            continue
                        ib, knopf = self.infofenster(f, 12)
                        if not knopf:
                            self.g.tippe(60, 230); time.sleep(0.3); continue
                        e = self.eig_aus(ib[172:197, 373:398]); st = self.sterne(ib)
                        if e not in tr and e is not None and st == 1 and getattr(self, "stur", False):
                            self.g.tippe(60, 230); time.sleep(0.3)
                            self.g.ziehe(bb[0], bb[1] + 12, f[0], f[1] + 12, 600)
                            time.sleep(0.5)
                            bank_ok = [q for q in bank_ok if abs(q[0] - bb[0]) > 25]
                            self.log(f"STUR-TAUSCH ({self.taktik}): Bank {bb} auf Feld {f} ({e}, 1 Stern) gezogen")
                            break
                        if e not in tr and e is not None and st == 1:
                            self.g.tippe(60, 230); time.sleep(0.3)
                            self.g.ziehe(bb[0], bb[1] + 12, f[0], f[1] + 12, 600)  # swap instead of sell
                            time.sleep(0.5)
                            self.log(f"TAKTIKTAUSCH ({self.taktik}): Bank {bb} auf Feld {f} ({e}, 1 Stern) gezogen")
                            break
                        self.g.tippe(60, 230); time.sleep(0.3)
                continue
            if bank_fehl == 0 and getattr(self, 'setz_klemmt', 0) < 2 and build == "boss" and voll and bank and tausch < 3 and time.time() - start < 20 and self.eig_zahl.get("boss", 0) > 0:
                tausch += 1
                bb = None
                for b in bank[:3]:
                    c = self.vorab(b)
                    if c:
                        e = c[0]
                    else:
                        ib, knopf = self.infofenster(b)
                        e = self.eig_aus(ib[172:197, 373:398]) if knopf else None
                        self.g.tippe(60, 230); time.sleep(0.3)
                    if e == "boss":
                        bb = b; break
                if bb:
                    for f in sorted(feld, key=lambda p: -p[1]):
                        if any(abs(f[0] - g[0]) < 20 and abs(f[1] - g[1]) < 20 for g in geprueft):
                            continue
                        geprueft.append(f)
                        c = self.vorab(f)
                        if c and not (c[0] not in ("boss", "wald", None) and c[1] == 1):
                            continue
                        ib, knopf = self.infofenster(f, 12)
                        if not knopf:
                            self.g.tippe(60, 230); time.sleep(0.3); continue
                        e = self.eig_aus(ib[172:197, 373:398]); st = self.sterne(ib)
                        if e not in ("boss", "wald", None) and st == 1:
                            self.g.tippe(60, 230); time.sleep(0.3)
                            self.g.ziehe(bb[0], bb[1] + 12, f[0], f[1] + 12, 600)
                            time.sleep(0.5)
                            self.log(f"BOSSTAUSCH: Bank {bb} auf Feld {f} ({e}, 1 Stern) gezogen")
                            break
                        self.g.tippe(60, 230); time.sleep(0.3)
                continue
            if bank_fehl == 0 and getattr(self, 'setz_klemmt', 0) < 2 and voll and bank and halb and tausch < 3 and time.time() - start < 20:
                # only swap lone board units (grey trait) for bench units that activate/extend a trait -> never lose an active trait
                haupt_bank = None
                bank_eig = None
                tausch += 1
                for b in bank[:3]:
                    c = self.vorab(b)
                    if c:
                        e = c[0]
                    else:
                        ib, knopf = self.infofenster(b)
                        e = self.eig_aus(ib[172:197, 373:398]) if knopf else None
                        self.g.tippe(60, 230); time.sleep(0.3)
                    if e is not None and (e in halb or e in aktiv or e == haupt) and len(halb - {e}) >= 1:
                        haupt_bank, bank_eig = b, e
                        break
                if haupt_bank:
                    for f in sorted(feld, key=lambda p: -p[1]):
                        if any(abs(f[0] - g[0]) < 20 and abs(f[1] - g[1]) < 20 for g in geprueft):
                            continue
                        geprueft.append(f)
                        c = self.vorab(f)
                        if c and not (c[0] not in aktiv and c[0] != bank_eig and c[0] not in ("boss", None) and c[1] == 1):
                            continue
                        ib, knopf = self.infofenster(f, 12)
                        if not knopf:
                            self.g.tippe(60, 230); time.sleep(0.3); continue
                        e = self.eig_aus(ib[172:197, 373:398]); st = self.sterne(ib)
                        if e not in aktiv and e != bank_eig and e not in ("boss", None) and st == 1:  # was 'e in halb'
                            self.g.tippe(60, 230); time.sleep(0.3)
                            self.g.ziehe(haupt_bank[0], haupt_bank[1] + 12, f[0], f[1] + 12, 600)
                            time.sleep(0.5)
                            self.log(f"FELDTAUSCH: Bank {haupt_bank} ({bank_eig}) auf Feld {f} ({e}, 1 Stern, allein) gezogen (aktiv={sorted(aktiv)} halb={sorted(halb)})")
                            break
                        self.g.tippe(60, 230); time.sleep(0.3)
                continue
            # --- 5) clean up the bench: team full -> keep at most 2 seeds
            if voll and len(bank) >= 3 and verkauft < 4:
                verkauft += 1
                ziel = sorted(bank, key=lambda p: -p[0])[0]
                ib, knopf = self.infofenster(ziel)
                e = self.eig_aus(ib[172:197, 373:398]) if knopf else None
                st = self.sterne(ib) if knopf else 1
                # Never sell merged units or bosses (a freshly merged 2-star boss was sold)
                if knopf and st == 1 and e != "boss" and not (self.zwei and e in TAKTIK_EIG[getattr(self, "taktik", "offen")] and len(bank) < 4) and ((e not in halb and e not in aktiv and e != haupt) or len(bank) >= 4):  # keep useful traits
                    self.g.tippe(*knopf); time.sleep(0.35)
                    self.log(f"AUFRAEUMEN: Bank {ziel} ({e}) verkauft")
                    continue
                self.g.tippe(60, 230); time.sleep(0.3)
                continue
            # --- 6) strict: arrange the board; ranged (range >= 2) at the back, melee/tanks in front
            if getattr(self, "stur", False) and feld and umstellen < 3 and time.time() - start < 17:
                auf = getattr(self, "aufgestellt", [])
                kand = [f for f in feld if all(abs(f[0] - q[0]) > 20 or abs(f[1] - q[1]) > 20 for q in auf)]
                if kand:
                    f = kand[0]
                    umstellen += 1
                    rw = self.reichweite(f, 12)
                    ziel_r = None
                    if rw is not None and rw >= 2 and f[1] < 640:
                        ziel_r = HINTEN
                    elif rw == 1 and f[1] > 680:
                        ziel_r = VORNE
                    frei_r = [p for p in (ziel_r or []) if self.ist_gras(self.g.foto(), p)][:1]
                    if frei_r:
                        self.g.ziehe(f[0], f[1] + 12, frei_r[0][0], frei_r[0][1], 350)
                        time.sleep(0.4)
                        auf.append((frei_r[0][0], frei_r[0][1] - 45))
                        self.log(f"AUFSTELLEN: {f} Reichweite {rw} -> {'hinten' if ziel_r is HINTEN else 'vorn'} {frei_r[0]}")
                    else:
                        auf.append(f)
                    self.aufgestellt = auf
                    continue
            # Round 1 ended after 1 buy (1/3, 5 elixir, 13 s left): capture mid shop animation -> nothing buyable -> break + 15 s
            # lock (14x in a few hours).
            if not voll and nachschau < 6 and time.time() - start < 25:
                nachschau += 1; time.sleep(0.4); continue
            break
        self._zaehler = (zyklen, verkauft, tausch)
        self._rest_elix = min(deckel, getattr(self, "_el_gelesen", 0))  # last read elixir minus estimated buys
        if getattr(self, "cache_treffer", 0):
            self.log(f"MERKLISTE: {self.cache_treffer} Infofenster gespart")
            self.cache_treffer = 0
        self.speichern(self.g.foto(), "runde_ende")
        return kaeufe > 0 or bank_versucht > 0 or item_versuche > 0

    def platzieren(self, bild) -> None:
        if self.info_schliessen(bild):
            bild = self.g.foto()
        bild = self.orbs_einsammeln(bild)
        elix = self.zahl(bild, ELIXIER_BOX)
        kosten = self.preise(bild)
        team = self.team(bild)
        self.log(f"PLATZIERUNG elixier={elix} kosten={kosten} team={team}")
        if elix is None and not any(kosten):
            return False
        # 1) Buy. Measured: after EVERY buy the shop rerolls all three cards -> capture and decide again after each buy.
        #    Priority: card with green arrow (merges) > fill the team > fill the bench (more copies = more merges), keep 2.
        for _ in range(10):
            if elix is None:
                break
            frei = (team[1] - team[0]) if team else 0
            bank_frei = sum(not self.bank_belegt(bild, b) for b in BANK)
            leistbar = [i for i in range(3) if kosten[i] and kosten[i] <= elix]
            pfeile = [i for i in leistbar if self.pfeil(bild, i)]
            wahl, grund = None, ""
            if pfeile:
                wahl, grund = min(pfeile, key=lambda j: kosten[j]), "pfeil"
            elif leistbar and frei > 0:
                wahl, grund = min(leistbar, key=lambda j: kosten[j]), "team"
            elif leistbar and bank_frei > 1:
                billig = min(leistbar, key=lambda j: kosten[j])
                if elix - kosten[billig] >= 2:
                    wahl, grund = billig, "bank"
            if wahl is None:
                break
            vorher = [self.karte(bild, i) for i in range(3)]
            self.g.tippe(LADEN_X[wahl], LADEN_Y)
            self.log(f"KAUF slot={wahl} kosten={kosten[wahl]} grund={grund} elixier={elix} team={team} bank_frei={bank_frei}")
            time.sleep(0.6)
            bild = self.g.foto()
            if self.phase(bild) != "platzierung":
                return True
            # success = the shop rerolled (elixir OCR is too unreliable for this)
            if all(self.gleich(self.karte(bild, i), vorher[i]) > 0.9 for i in range(3)):
                if self.info_schliessen(bild):
                    bild = self.g.foto()
                else:
                    self.log("KAUF ohne Wirkung (Laden unveraendert) - Abbruch")
                    self.speichern(bild, "kauf_ohne_wirkung")
                    break
            # Stay fast (OCR costs seconds per call): track elixir and team ourselves, only re-read the prices
            # (templates, fast).
            elix -= kosten[wahl]
            if grund == "team" and team:
                team = (team[0] + 1, team[1])
            kosten = self.preise(bild)
        time.sleep(0.3)
        # 2) Aufstellen: Bank -> freie Felder, bis Team voll
        bild = self.g.foto()
        team = self.team(bild) or team
        frei = (team[1] - team[0]) if team else 2
        felder = [f for f in FELDER if self.ist_gras(bild, f)]
        for b in BANK:
            if frei <= 0 or not felder:
                break
            if self.bank_belegt(bild, b):
                ziel = felder.pop(0)
                self.g.ziehe(b[0], b[1], ziel[0], ziel[1], 500)
                self.log(f"SETZE bank={b} -> feld={ziel}")
                frei -= 1
                time.sleep(0.3)
        bild = self.g.foto()
        if self.info_schliessen(bild):
            bild = self.g.foto()
        self.log(f"NACHHER bank_belegt={sum(self.bank_belegt(bild, b) for b in BANK)} team={self.team(bild)}")
        self.speichern(bild, "nach_platzierung")
        return True

    # ------------------------------------------------------------ Schleife
    def neues_spiel(self, grund: str) -> None:
        """Reset per-game state (lobby battle button or 'play again')."""
        self.spiele += 1
        self.besitz = []
        self.eigen = []
        self.orb_sperre = []
        self.eig_zahl = {}
        self.build = "boss" if BOSS_BUILD_AN else "kern"
        self.namen = {}
        self.taktik = "offen"
        self.aufgestellt = []
        self.laden_bilder = self.boss_bilder = 0
        self.setz_klemmt = 0  # failed bench->board attempts with a free slot
        self.info_cache = {}  # position -> (trait, stars, crop)
        self._tot_gemeldet = False
        self.runde_nr = 0
        if str(self.g.profil) in KOBOLD_PROFILE:
            self.EIG_WERT = dict(EIG_WERT_KOBOLD)
        self.log(f"{grund} Spiel {self.spiele}")

    @staticmethod
    def erneut_knopf(bild) -> bool:
        """Orange 'play again' button bottom left on the result screen (BGR ~42,188,252)."""
        b, g, r = (int(v) for v in bild[883, 171])
        return b < 110 and 140 < g < 225 and r > 220

    def lauf(self, max_spiele: int = 999) -> None:
        stop = os.path.join(LOGDIR, f"stop_{self.profil}.txt")
        self.log(f"START Merge-Bot Profil {self.profil}")
        self.ocr()
        while not os.path.exists(stop):
            bild = self.g.foto()
            # 'Another device is connecting' = the user plays on the phone. NEVER tap 'reload' (kicks them out); the bot stops at
            # once.
            v = self.v.get("knopf_neu_laden")
            if v is not None and float(cv2.matchTemplate(bild[700:900], v, cv2.TM_CCOEFF_NORMED).max()) > 0.85:
                self.speichern(bild, "anderes_geraet")
                self.log("ANDERES GERAET verbunden (User am Handy) - kein Tipp, Bot haelt an")
                break
            # 'Connection lost - try logging in again' (network briefly gone) blocked both bots for 40 min. Logging in again is
            # harmless (unlike 'reload' on 'other device').
            v = self.v.get("dialog_verbindung")
            if v is not None:
                r = cv2.matchTemplate(bild[300:700], v, cv2.TM_CCOEFF_NORMED)
                _, w, _, (x, y) = cv2.minMaxLoc(r)
                if w > 0.85:
                    self.speichern(bild, "verbindung")
                    self.log(f"VERBINDUNG unterbrochen ({w:.2f}) - tippe 'Anmeldung erneut versuchen'")
                    self.g.tippe(x + 100, y + 300 + 97)
                    time.sleep(8)
                    continue
            # The same dialog in LARGE print (dark panel over almost the whole screen); the template did not match and both bots hung
            # for 30 min. Detection via dark area + text recognition. 'Reload'/'device' (user on the phone) is NEVER tapped -> the
            # bot stops as above.
            a = bild[100:900, 60:480].astype(int)
            dunkel = ((abs(a[..., 0] - 36) < 14) & (abs(a[..., 1] - 34) < 14) & (abs(a[..., 2] - 32) < 14)).mean()
            if dunkel > 0.6:
                treffer = self.ocr().readtext(bild[100:900, 60:480])
                text = " ".join(t for _, t, _ in treffer).lower()
                if "laden" in text or "gerat" in text or "gerät" in text or "verbindet" in text:
                    self.speichern(bild, "anderes_geraet_gross")
                    self.log(f"ANDERES GERAET? grosser Dialog '{text[:60]}' - kein Tipp, Bot haelt an")
                    break
                knopf = [bx for bx, t, _ in treffer if "anmeld" in t.lower() or "versuchen" in t.lower()]
                if knopf and ("verbindung" in text or "anzu" in text):
                    bx = knopf[0]
                    x = int(sum(q[0] for q in bx) / 4) + 60; y = int(sum(q[1] for q in bx) / 4) + 100
                    self.speichern(bild, "verbindung_gross")
                    self.log(f"VERBINDUNG unterbrochen (grosse Schrift) - tippe Anmeldung bei ({x},{y})")
                    self.g.tippe(x, y)
                    time.sleep(8)
                    continue
            ph = self.phase(bild)
            # The frame froze for 3 min (time left 30, every buy 'without effect') -> reopen the app
            klein = cv2.resize(bild, (54, 96), interpolation=cv2.INTER_AREA).astype(np.int16)
            if ph in ("platzierung", "kampf") and getattr(self, "_still_bild", None) is not None \
                    and float(np.abs(klein - self._still_bild).mean()) < 0.02:
                if time.time() - self._still_seit > 75:
                    self.speichern(bild, "eingefroren")
                    self.log("BILD EINGEFROREN seit 75 s - App wird neu geoeffnet")
                    try:
                        self.g.schliessen(); time.sleep(5); self.g.oeffnen(90.0); time.sleep(10)
                    except Exception as ex:
                        self.log(f"NEU OEFFNEN fehlgeschlagen ({ex})")
                    self._still_bild = None
                    continue
            else:
                self._still_bild, self._still_seit = klein, time.time()
            if ph in ("kampf", "ausgeschieden", "ergebnis", "lobby_kombo"):
                # The elixir cap only applies within ONE placement phase; before, it stuck across rounds after a failed buy (cap 1).
                self._deckel = (30, 0.0)
                self._el_gelesen = 0
                self._pstart = 0.0
            if ph != self.letzte_phase:
                self.log(f"PHASE {ph}")
                if ph == "unbekannt":
                    self.speichern(bild, "unbekannt")
            if ph == "platzierung":
                self.kampf_tipps = 0
            if ph == "platzierung" and time.time() - self.runde_aktion > (2 if getattr(self, "_rest_elix", 0) >= 4 else 15):
                # Lock only after a real action; in round 1 the VS intro briefly covers the board, otherwise the whole round was lost.
                # runde() aborted because the VS intro (round 1) covered the board and locked for 15 s -> round 1 lost with 1/2 units
                # and 4 elixir.
                if self.runde() and not self._abbruch:
                    self.runde_aktion = time.time()
            elif ph == "kampf":
                # after the orbs (max. 6 taps) the AI also buys during the fight (kampf_kauf in mt_ki)
                k = [p for p in self.kugeln(bild)
                     if sum(abs(p[0] - q[0]) < 25 and abs(p[1] - q[1]) < 25 for q in self.orb_sperre) < 5] \
                    if getattr(self, "kampf_tipps", 0) < 6 else []
                if k:
                    p = k[0]
                    self.kampf_tipps = getattr(self, "kampf_tipps", 0) + 1
                    nf = sum(abs(p[0] - q[0]) < 25 and abs(p[1] - q[1]) < 25 for q in self.orb_sperre)
                    dx, dy = ((0, -14), (0, 14), (-18, 0), (18, 0), (0, 0))[min(nf, 4)]
                    self.g.tippe(p[0] + dx, p[1] + dy)
                    time.sleep(0.5)
                    nb = self.g.foto()
                    zu = self.info_schliessen(nb)
                    if zu or any(abs(p[0] - q[0]) < 25 and abs(p[1] - q[1]) < 25 for q in self.kugeln(nb)):
                        # turquoise = floor tile -> lock; green/purple -> try the next spot
                        self.orb_sperre.extend([p] * (5 if self.kugel_tuerkis(bild, p) else 1))
                    self.log(f"KUGEL im Kampf bei {p} getippt (Versatz {dx},{dy})")
                elif hasattr(self, "kampf_kauf"):
                    try:
                        self.kampf_kauf(bild)
                    except Exception as ex:  # noqa: BLE001
                        self.log(f"KAMPF-KAUF fehlgeschlagen ({ex})")
            elif ph == "lobby_kombo":
                if self.spiele >= max_spiele:
                    self.log("Spielzahl erreicht - Ende")
                    break
                if os.path.exists(os.path.join(LOGDIR, f"neustart_{self.profil}.txt")):
                    # restart requested -> wait in the lobby (do not start a new game)
                    if self.letzte_phase != ph:
                        self.log("NEUSTART angefordert - warte in der Lobby")
                    time.sleep(2)
                    self.letzte_phase = ph
                    continue
                self.speichern(bild, "lobby")
                self.g.tippe(*KAEMPFEN)
                self.neues_spiel("KAEMPFEN (Merge-Modus, Stern erkannt)")
                time.sleep(6)
            elif ph in ("ausgeschieden", "ergebnis"):
                self.speichern(bild, ph)
                if ph == "ergebnis":
                    try:
                        from engine.merge.mt_platz import platz, platz_lorbeer
                        pl = platz(bild) or platz_lorbeer(bild)
                        if pl is None:  # laurel still flying in
                            time.sleep(1.2); b2 = self.g.foto(); pl = platz(b2) or platz_lorbeer(b2)
                        self.log(f"PLATZ {pl} ({'v33s' if getattr(self, 'stur', False) else ('v35kobold' if str(self.g.profil) in KOBOLD_PROFILE else ('v38jagdstark' if str(self.g.profil) in JAGD_STARK else ((('v40preis' if str(self.g.profil) in PREIS_PROFILE else 'v40kopie') if str(self.g.profil) in KOPIE_PROFILE else ('v41reserve' if str(self.g.profil) in RESERVE_PROFILE else 'v39namen')) if str(self.g.profil) in NAMEN_PROFILE else 'v38jagd'))) if not self.zwei else ('v30f' if getattr(self, 'fern', False) else 'v29b')}{'A' if str(self.g.profil) in AUFSTELLUNG_PROFILE else ''} {getattr(self, 'taktik', '-') if self.zwei else 'flex-' + getattr(self, 'build', '-')})")
                    except Exception as ex:
                        self.log(f"PLATZ unbekannt ({ex})")
                neustart = os.path.join(LOGDIR, f"neustart_{self.profil}.txt")  # restart request -> to the lobby instead of play again
                if ph == "ergebnis" and self.erneut_knopf(bild) and self.spiele < max_spiele and not os.path.exists(neustart) and not self.lobby_gewuenscht():
                    self.g.tippe(171, 883)
                    self.neues_spiel("ERNEUT SPIELEN (Merge-Modus)")
                    time.sleep(6)
                else:
                    self.g.tippe(368, 883)
                    self.log(f"{ph.upper()}: tippe {'Verlassen' if ph == 'ausgeschieden' else 'O.K.'}")
                    time.sleep(3)
            elif ph == "lobby_falsch":
                self.speichern(bild, "FALSCHER_MODUS")
                self.log("FALSCHER MODUS in der Lobby (kein Stern) - kein Tipp, Bot haelt an")
                break
            elif ph == "lobby_pokal":
                self._modus_wahl = getattr(self, "_modus_wahl", 0) + 1
                if not self.modus_auf_kombo(bild) and self._modus_wahl >= 3:
                    self.log("FALSCHER MODUS: Pokal-Lobby, Umstellen 3x gescheitert - Bot haelt an")
                    break
            elif ph == "unbekannt":
                if self.unbekannt_seit is None:
                    self.unbekannt_seit = time.time()
                    self._vor_unbekannt = self.letzte_phase
                if truhe.ist_glueckstruhe(bild):
                    # Open chests and rewards with fast taps: tap the lucky chest at once at a 0.25 s pace instead of every 2 s after 6 s
                    self.g.tippe(*truhe.TIPP)
                    if time.time() - getattr(self, "_truhe_log", 0) > 30:
                        self._truhe_log = time.time()
                        self.log("GLUECKSTRUHE: tippe schnell auf")
                    time.sleep(truhe.TIPP_ABSTAND_S)
                    self.unbekannt_seit = time.time()
                    self.letzte_phase = ph
                    continue
                elif self.passt(bild, "knopf_ok_ergebnis", (120, 840, 420, 920)) > 0.8:
                    # 2nd result page (player list), O.K. centred
                    self.speichern(bild, "ergebnis_liste")
                    try:  # win page (only O.K.) -> log the place anyway
                        from engine.merge.mt_platz import platz_lorbeer
                        pl = platz_lorbeer(bild)
                        if pl:
                            self.log(f"PLATZ {pl} ({'v33s' if getattr(self, 'stur', False) else ('v35kobold' if str(self.g.profil) in KOBOLD_PROFILE else ('v38jagdstark' if str(self.g.profil) in JAGD_STARK else ((('v40preis' if str(self.g.profil) in PREIS_PROFILE else 'v40kopie') if str(self.g.profil) in KOPIE_PROFILE else ('v41reserve' if str(self.g.profil) in RESERVE_PROFILE else 'v39namen')) if str(self.g.profil) in NAMEN_PROFILE else 'v38jagd'))) if not self.zwei else ('v30f' if getattr(self, 'fern', False) else 'v29b')}{'A' if str(self.g.profil) in AUFSTELLUNG_PROFILE else ''} {getattr(self, 'taktik', '-') if self.zwei else 'flex-' + getattr(self, 'build', '-')}) [Sieg-Seite]")
                    except Exception as ex:
                        self.log(f"PLATZ unbekannt ({ex})")
                    self.log("ERGEBNISLISTE: tippe O.K. (mittig)")
                    self.g.tippe(270, 883)
                    time.sleep(2)
                    self.unbekannt_seit = time.time()
                elif self.v.get("knopf_erneut_versuchen") is not None and                         self.passt(bild, "knopf_erneut_versuchen", (80, 700, 460, 900)) > 0.8:
                    # 'Connection error - cannot connect to server' -> RETRY
                    self.speichern(bild, "verbindungsfehler")
                    self.log("VERBINDUNGSFEHLER: tippe ERNEUT VERSUCHEN (270,800)")
                    self.g.tippe(270, 800)
                    time.sleep(8)
                    self.unbekannt_seit = time.time()
                elif time.time() - self.unbekannt_seit > 2 and self._schaden_panel(bild):
                    # The 'damage dealt' panel top left covers the phase display -> rounds 2-4 without placement, eliminated; a centre tap
                    # never closed it
                    self.speichern(bild, "schaden_panel")
                    self.log("SCHADEN-PANEL: tippe rotes X (201,124)")
                    self.g.tippe(201, 124)
                    time.sleep(0.6)
                    self.unbekannt_seit = time.time()
                elif time.time() - self.unbekannt_seit > 2 and self.saison_reiter(bild):
                    self.unbekannt_seit = time.time()  # wrong tab or hero window -> back to the battle tab
                elif self.pass_bildschirm(bild):
                    pass  # check before the chest; the pass screen is purple too
                elif time.time() - self.unbekannt_seit > 4 and self.rotes_x(bild) is not None:
                    # Advert pop-up (pass "GO!") with a red X top right blocked a profile for 15 min; only tap the X, never "GO!"
                    self.speichern(bild, "popup_rotes_x")
                    _xy = self.rotes_x(bild)
                    self.log(f"POPUP mit rotem X - tippe X (484,{_xy})")
                    self.g.tippe(484, _xy)
                    time.sleep(1.5)
                    self.unbekannt_seit = time.time()
                elif time.time() - self.unbekannt_seit > 90:
                    # 30 min of 'BELOHNUNG' taps on a dialog -> make it visible
                    self.speichern(bild, "unbekannt_90s")
                    self.log("HAENGT LANG: 90 s unbekannt (Foto gesichert)")
                    self.unbekannt_seit = time.time()
                elif time.time() - self.unbekannt_seit > \
                        (1.5 if getattr(self, "_vor_unbekannt", None) in (None, "ergebnis", "ausgeschieden", "lobby_kombo")
                         else 6) and self.belohnung(bild):
                    # Reward chest / card reveal after the game: tap the centre.
                    # Outside a game after 1.5 s instead of 6 s, pace 0.4 s instead of 1.2 s. In the game it stays 6 s; belohnung() also
                    # matches round 1 images (23/128).
                    self.g.tippe(270, 480)
                    if time.time() - getattr(self, "_bel_log", 0) > 10:
                        self._bel_log = time.time()
                        self.log("BELOHNUNG: tippe Mitte (Truhe/Karten aufdecken)")
                    time.sleep(0.4)
                elif time.time() - self.unbekannt_seit > 20:
                    self.speichern(bild, "unbekannt_lang")
                    self.log("HAENGT: Bildschirm seit 20 s unbekannt (Foto gesichert) - tippe Mitte")
                    # The lobby is always recognised, so a tap in the centre cannot start a ladder match; triggers new chest
                    # colours etc.
                    self.g.tippe(270, 480)
                    self.unbekannt_seit = time.time()
            if ph != "unbekannt":
                self.unbekannt_seit = None
            self.letzte_phase = ph
            time.sleep(0.8)
        self.log("ENDE")


if __name__ == "__main__":
    profil = sys.argv[1]
    n = int(sys.argv[sys.argv.index("--spiele") + 1]) if "--spiele" in sys.argv else 999
    MTBot(profil).lauf(n)
