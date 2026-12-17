"""Collect free rewards in the menus: Pass Royale, crown/event tracks in the season hub.

Only these things are ever tapped: the pass button in the lobby, the season tab, event circles that show the green
"claim" flag, "claim"/"collect reward" labels found by template, the "accept" button of the full-inventory dialog
(surplus becomes gems) and the close/OK buttons. Never the round icons on the left of the lobby (paid offers), never
"upgrade", never a price button. Choice rewards ("choose a reward") are left alone and reported.

nur_ansehen=True walks the same way, taps no reward and returns what would be collected.
Coordinates: 540x960.
"""
from __future__ import annotations

import os
import time

import cv2
import numpy as np

_PROJEKT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "runtime")
VORLAGEN = os.path.join(_PROJEKT, "data", "merge", "vorlagen", "belohnung")

PASS_KNOPF, SAISON_REITER, KAMPF_REITER = (400, 200), (405, 905), (227, 905)
PFAD_BALKEN = (250, 589)  # trophy bar in the Merge Tactics lobby
OK_KNOPF, SCHLIESSEN, UEBERSPRINGEN = (270, 911), (270, 911), (445, 130)
SERIE_BOX = (290, 0, 470, 50)  # "series reward" flag above the paid pass
KISTE, KOPF, AUFDECK_MAX = (270, 500), (270, 110), 160
EREIGNIS_WISCHE = 40
MAX_FOTOS, MAX_S = 2500, 2400

_cache: dict = {}


def vorlage(name: str):
    if name not in _cache:
        _cache[name] = cv2.imread(os.path.join(VORLAGEN, name + ".png"), cv2.IMREAD_GRAYSCALE)
        if _cache[name] is None:
            raise RuntimeError(f"Vorlage belohnung/{name}.png fehlt")
    return _cache[name]


def treffer(bild, name: str, box=None, schwelle: float = 0.85) -> list[tuple[int, int, float]]:
    """All matches of a template: (centre x, centre y, score), top to bottom."""
    v = vorlage(name)
    x0, y0, x1, y1 = box or (0, 0, bild.shape[1], bild.shape[0])
    r = cv2.matchTemplate(cv2.cvtColor(bild[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), v, cv2.TM_CCOEFF_NORMED)
    aus = []
    while True:
        _, w, _, (x, y) = cv2.minMaxLoc(r)
        if w < schwelle or len(aus) >= 20:
            break
        aus.append((x0 + x + v.shape[1] // 2, y0 + y + v.shape[0] // 2, float(w)))
        r[max(0, y - v.shape[0]):y + v.shape[0], max(0, x - v.shape[1]):x + v.shape[1]] = -1
    return sorted(aus, key=lambda t: t[1])


def seite(bild) -> str:
    """lobby | saison | pass | ereignis | inventar_voll | intro | anders"""
    if treffer(bild, "annehmen", (200, 550, 480, 760)):
        return "inventar_voll"
    if bild[935:955, 241:395].max() > 200:  # darker = a window lies on top
        if treffer(bild, "reiter_kampf", (225, 925, 315, 960)):
            return "lobby"
        if treffer(bild, "reiter_saison", (310, 925, 415, 960)):
            return "saison"
    if treffer(bild, "ok_knopf", (200, 880, 340, 945)) and treffer(bild, "pass_titel", (10, 40, 170, 80)):
        return "pass"
    if treffer(bild, "schliessen", (195, 880, 345, 945)):
        return "ereignis"
    if treffer(bild, "ok_knopf", (200, 880, 340, 945)) and _pfad_grund(bild):
        return "pfad"
    if treffer(bild, "ok_knopf", (200, 880, 340, 945)):  # e.g. the leaderboard at the top end of the trophy road
        return "liste"
    b = bild[112:150, 382:508].astype(int)
    if ((b[..., 0] > 200) & (b[..., 0] - b[..., 2] > 100)).mean() > 0.35 and fenster_x(bild) is None:
        return "intro"
    return "anders"


def muenzen(bild) -> int:
    """Gold coins left below a lucky chest (0-4)."""
    hsv = cv2.cvtColor(bild[850:930, 100:440], cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 0] > 12) & (hsv[..., 0] < 32) & (hsv[..., 1] > 130) & (hsv[..., 2] > 150)).astype(np.uint8)
    if m.mean() > 0.6:  # golden background
        return 0
    n, _, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)))
    return min(4, sum(1 for x, y, w, h, a in st[1:n] if 38 <= w <= 66 and 38 <= h <= 66))


def fenster_x(bild) -> tuple[int, int] | None:
    """Red X of a window (top right). Closing with it is always safe."""
    hsv = cv2.cvtColor(bild[60:420, 420:540], cv2.COLOR_BGR2HSV)
    m = (((hsv[..., 0] < 6) | (hsv[..., 0] > 172)) & (hsv[..., 1] > 170) & (hsv[..., 2] > 150)).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    for x, y, w, h, a in st[1:n]:
        if 24 <= w <= 48 and 24 <= h <= 48 and a > 350:
            return 420 + x + w // 2, 60 + y + h // 2
    return None


def pass_fahnen(bild) -> list[tuple[int, int]]:
    """Green claim flags in both columns and above the pass."""
    f = treffer(bild, "einfordern_klein", SERIE_BOX, 0.5)[:1] + treffer(bild, "einfordern_klein", (0, 285, 540, 800))
    return [(x, y) for x, y, _ in f if _gruen(bild, x, y)]


def _pfad_grund(bild) -> bool:
    """Purple ground of the Merge Tactics trophy road right of the tiers."""
    hsv = cv2.cvtColor(bild[450:860, 490:535], cv2.COLOR_BGR2HSV)
    return ((hsv[..., 0] > 122) & (hsv[..., 0] < 145) & (hsv[..., 1] > 120)).mean() > 0.8


def pfad_knopf(bild) -> tuple[int, int] | None:
    """Green "claim" button below a reward card on the trophy road (only the next open tier has one)."""
    hsv = cv2.cvtColor(bild[90:870, 130:490], cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 0] > 45) & (hsv[..., 0] < 75) & (hsv[..., 1] > 120) & (hsv[..., 2] > 150)).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)))
    k = [(130 + x + w // 2, 90 + y + h // 2) for x, y, w, h, a in st[1:n] if 90 <= w <= 120 and 38 <= h <= 66]
    return max(k, key=lambda q: q[1]) if k else None


def pfad_karte(bild) -> tuple[int, int] | None:
    """A bright (reached, not yet claimed) reward card on the trophy road; tapping it scrolls to the next open tier."""
    hsv = cv2.cvtColor(bild[90:860, 130:490], cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 1] < 45) & (hsv[..., 2] > 215)).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    k = [(130 + x + w // 2, 90 + y + h // 2) for x, y, w, h, a in st[1:n] if 90 <= w <= 115 and 100 <= h <= 130 and a > 3000]
    return max(k, key=lambda q: q[1]) if k else None


def ereignis_zeilen(bild) -> list[tuple[int, int]]:
    """Claimable rows of an event by their yellow face: the last, pulsing row is larger than the template."""
    hsv = cv2.cvtColor(bild[385:865, 50:500], cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 0] > 17) & (hsv[..., 0] < 36) & (hsv[..., 1] > 60) & (hsv[..., 2] > 225)).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)))
    return [(50 + x + w // 3, 385 + y + h // 2) for x, y, w, h, a in st[1:n] if 260 <= w <= 440 and 55 <= h <= 150]


def _gruen(bild, x: int, y: int) -> bool:
    hsv = cv2.cvtColor(bild[max(0, y - 14):y + 18, max(0, x - 45):x + 45], cv2.COLOR_BGR2HSV)
    return ((hsv[..., 0] > 40) & (hsv[..., 0] < 80) & (hsv[..., 1] > 110) & (hsv[..., 2] > 110)).mean() > 0.3


class Sammler:
    def __init__(self, geraet, log, schlaf=time.sleep, pruefe=lambda: None, nur_ansehen: bool = False, ablage: str | None = None):
        self.g, self.log, self.schlaf, self.pruefe = geraet, log, schlaf, pruefe
        self.nur, self.ablage = nur_ansehen, ablage
        self.ende = time.time() + MAX_S
        self.fotos = 0
        self.zahl = {"pass": 0, "kronen_events": 0, "gems_statt_voll": 0, "pokale": 0}
        self.wahl = False

    # ------------------------------------------------------------ device
    def foto(self):
        self.pruefe()
        self.fotos += 1
        if self.fotos > MAX_FOTOS or time.time() > self.ende:
            raise TimeoutError("zu lange in den Belohnungs-Menues")
        return self.g.foto()

    def tippe(self, p, warten: float = 1.2):
        self.pruefe()
        self.g.tippe(int(p[0]), int(p[1]))
        self.schlaf(warten)

    def sichern(self, bild, name: str):
        if self.ablage:
            os.makedirs(self.ablage, exist_ok=True)
            cv2.imwrite(os.path.join(self.ablage, f"{time.strftime('%m%d_%H%M%S')}_{name}.png"), bild)

    def warte_auf(self, ziel: str, versuche: int = 6):
        for _ in range(versuche):
            b = self.foto()
            s = seite(b)
            if s == ziel:
                return b
            if s == "intro":
                self.tippe(UEBERSPRINGEN, 2.0)
            self.schlaf(0.8)
        return None

    def aufdecken(self, ziel: str) -> bool:
        """After a claim: tap through chest/card screens until the menu is back."""
        ohne = zu = 0
        for _ in range(AUFDECK_MAX):
            b = self.foto()
            s = seite(b)
            if s == ziel:
                return True
            if s == "anders" and fenster_x(b):  # card info or offer window opened by a stray tap: only ever close it
                self.schlaf(0.4)
                b = self.foto()
                x = fenster_x(b)
                if x and seite(b) == "anders":
                    zu += 1
                    if zu > 4:  # taps keep opening windows: this is a menu, not a reward
                        return False
                    self.log("BELOHNUNGEN: Fenster geschlossen (nichts angetippt)")
                    self.tippe(x, 1.0)
                continue
            if s == "inventar_voll":
                x, y, _ = treffer(b, "annehmen", (200, 550, 480, 760))[0]
                self.log("BELOHNUNGEN: Inventar voll -> Annehmen (Umwandlung in Juwelen)")
                self.zahl["gems_statt_voll"] += 1
                self.tippe((x, y))
                continue
            if s != "anders":
                return False
            from engine.merge.mt_bot import MTBot
            if not MTBot.belohnung(b):
                self.schlaf(0.6)
                b = self.foto()
                if seite(b) != "anders":
                    continue
                if not MTBot.belohnung(b) and fenster_x(b):
                    self.sichern(b, "unbekannter_dialog")
                    return False
            # lucky chests only react to a tap on the chest itself, one tap per coin below it; several chests in a row
            n = muenzen(b)
            for _ in range(n):
                self.g.tippe(*KISTE)
                self.schlaf(0.25)
            ohne = 0 if n else ohne + 1
            if not n:  # the last tap can land on the menu below: first tap the dead header, the chest only if nothing moves
                self.g.tippe(*(KISTE if ohne % 3 == 0 else KOPF))
            self.schlaf(0.6)
        return False

    # ------------------------------------------------------------ pass
    def pass_royale(self) -> None:
        self.tippe(PASS_KNOPF, 2.0)
        b = self.warte_auf("pass")
        if b is None:
            raise RuntimeError("Pass Royale nicht geoeffnet")
        self.sichern(b, "pass")
        letzt, gleich, leer, hinweise = None, 0, 0, 0
        tot: set = set()
        while True:
            b = self.foto()
            if seite(b) != "pass" and not self.aufdecken("pass"):
                raise RuntimeError("Pass: unbekannter Bildschirm")
            if treffer(b, "waehle", (280, 285, 470, 800), 0.8):
                self.wahl = True
            f = pass_fahnen(b)
            if self.nur:
                h = treffer(b, "abholen_hinweis", (0, 290, 540, 860), 0.85)
                if not f and h and hinweise < 3:  # the bubble hides the flag; tapping it only scrolls to the open tier
                    hinweise += 1
                    self.tippe(h[0][:2], 1.5)
                    continue
                self.zahl["pass"] = len(f)
                self.sichern(b, "pass_offen")
                self.log(f"BELOHNUNGEN ANSEHEN: Pass, {len(f)} 'Einfordern' im Bild: {f}")
                break
            f = [p for p in f if (p[0] // 30, p[1] // 12) not in tot]
            if f:
                p = f[0]
                gleich = gleich + 1 if letzt and abs(letzt[0] - p[0]) < 15 and abs(letzt[1] - p[1]) < 15 else 0
                letzt = p
                if gleich >= 3:  # reacts neither on the flag nor on the reward below
                    self.log(f"BELOHNUNGEN: Pass-Belohnung bei {p} reagiert nicht - ausgelassen")
                    tot.add((p[0] // 30, p[1] // 12))
                    continue
                self.tippe(p if gleich == 0 else (p[0], min(p[1] + 85, 790)), 0.9)
                if seite(self.foto()) != "pass":
                    if not self.aufdecken("pass"):
                        raise RuntimeError("Pass: Belohnung nicht zu Ende aufgedeckt")
                    letzt = None
                    self.zahl["pass"] += 1
                elif not any(abs(q[0] - p[0]) < 15 and abs(q[1] - p[1]) < 15 for q in pass_fahnen(self.foto())):
                    letzt = None
                    self.zahl["pass"] += 1
                leer = hinweise = 0
                continue
            h = treffer(b, "abholen_hinweis", (0, 290, 540, 860), 0.85)
            if h and hinweise < 3:
                hinweise += 1
                self.tippe(h[0][:2], 2.0)  # only scrolls to the next open tier; its flag is readable once it stands still
                tot.clear()
                continue
            leer += 1
            if leer > (16 if h else 4):  # the bubble names a tier that is still open: keep looking
                break
            runter = (leer - 1) // 2 % 2 == 0
            self.g.wische(270, 380 if runter else 740, 270, 740 if runter else 380, 500)
            tot.clear()
            hinweise = 0
            self.schlaf(1.2)
        self.tippe(OK_KNOPF, 1.5)

    # ------------------------------------------------------------ crowns and events
    def saison(self) -> None:
        self.tippe(SAISON_REITER, 2.0)
        if self.warte_auf("saison", 10) is None:
            raise RuntimeError("Saison-Reiter nicht geoeffnet")
        for _ in range(3):
            self.g.wische(270, 300, 270, 780, 300)
            self.schlaf(0.7)
        self.schlaf(0.8)
        besucht = 0
        for nr in range(9):
            b = self.foto()
            f = [t for t in treffer(b, "einfordern_gross", (0, 20, 540, 840), 0.82) if _gruen(b, t[0], t[1])]
            if f and besucht < (2 if self.nur else 6):
                besucht += 1
                self.sichern(b, "saison")
                x, y, _ = f[0]
                self.tippe((x, y + 120), 2.0)  # picture below the flag: opens the event, claims nothing
                if self.warte_auf("ereignis") is None:
                    self.log("BELOHNUNGEN: Ereignis hat einen unbekannten Aufbau - ausgelassen")
                    self.sichern(self.foto(), "ereignis_unbekannt")
                    raise RuntimeError("Ereignis-Bildschirm unbekannt")
                self._ereignis()
                self.tippe(SCHLIESSEN, 1.8)
                if self.warte_auf("saison") is None:
                    raise RuntimeError("Saison-Reiter nach Ereignis nicht erreicht")
                if not self.nur:
                    continue  # look at the same spot again
            self.g.wische(270, 720, 270, 400, 500)
            self.schlaf(1.0)

    def _ereignis(self) -> None:
        leer = 0
        gleich, letzt, vorher, steht = 0, None, None, 0
        while leer < EREIGNIS_WISCHE and steht < 3:  # down to the end of the list: claimed rows stay in it
            b = self.foto()
            liste = cv2.cvtColor(b[400:860, 90:340], cv2.COLOR_BGR2GRAY)
            steht = steht + 1 if vorher is not None and cv2.absdiff(liste, vorher).mean() < 4 else 0
            vorher = liste
            t = treffer(b, "belohnung_abholen", (60, 385, 480, 870), 0.82) or ereignis_zeilen(b)
            if t and not self.nur:
                p = t[0][:2]
                gleich = gleich + 1 if letzt and abs(letzt[1] - p[1]) < 15 else 0
                letzt = p
                if gleich >= 2:
                    self.log("BELOHNUNGEN: Ereignis-Belohnung reagiert nicht - ausgelassen")
                    return
                self.tippe(p, 1.2)
                if seite(self.foto()) != "ereignis":
                    if not self.aufdecken("ereignis"):
                        raise RuntimeError("Ereignis: Belohnung nicht zu Ende aufgedeckt")
                    letzt = None
                    self.zahl["kronen_events"] += 1
                leer = steht = 0
                vorher = None
                continue
            if t:
                self.zahl["kronen_events"] = max(self.zahl["kronen_events"], len(t))
                self.log(f"BELOHNUNGEN ANSEHEN: Ereignis, {len(t)} 'Belohnung abholen' im Bild")
                self.sichern(b, "ereignis")
            leer += 1
            self.g.wische(270, 780, 270, 560, 500)
            self.schlaf(0.9)

    # ------------------------------------------------------------ trophy road of Merge Tactics
    def pokalpfad(self) -> None:
        self.tippe(PFAD_BALKEN, 2.0)
        if self.warte_auf("pfad") is None:
            raise RuntimeError("Pokal-Pfad nicht geoeffnet")
        leer = gleich = 0
        letzt = None
        while leer < 10 and gleich < 4:
            b = self.foto()
            if seite(b) == "liste":  # scrolled past the last tier: nothing open any more
                break
            if seite(b) != "pfad" and not self.aufdecken("pfad"):
                raise RuntimeError("Pokal-Pfad: unbekannter Bildschirm")
            k = pfad_knopf(b)
            if k is None:  # it scrolls to the next tier by itself, else look further up
                leer += 1
                karte = pfad_karte(b)
                if karte and leer > 1:
                    self.tippe(karte, 1.0)
                elif leer > 2:
                    self.g.wische(60, 400, 60, 700, 500)  # the next open tier is always further up
                self.schlaf(1.2)
                continue
            leer = 0
            if self.nur:
                self.zahl["pokale"] = 1
                break
            gleich = gleich + 1 if k == letzt else 0
            letzt = k
            self.tippe(k, 1.2)
            if seite(self.foto()) not in ("pfad", "liste"):
                if not self.aufdecken("pfad"):
                    raise RuntimeError("Pokal-Pfad: Belohnung nicht zu Ende aufgedeckt")
                self.zahl["pokale"] += 1
                gleich = 0
                self.schlaf(1.0)
        self.tippe(OK_KNOPF, 1.5)

    # ------------------------------------------------------------ all
    def zur_lobby(self) -> bool:
        """Leave every menu without tapping anything unknown."""
        for _ in range(12):
            b = self.foto()
            s = seite(b)
            if s == "lobby":
                return True
            if s == "saison":
                self.tippe(KAMPF_REITER, 1.5)
            elif s in ("pass", "ereignis", "pfad", "liste"):
                self.tippe(OK_KNOPF, 1.5)
            elif s == "intro":
                self.tippe(UEBERSPRINGEN, 2.0)
            elif fenster_x(b):  # any window, also an offer: close it
                self.tippe(fenster_x(b), 1.5)
            else:
                self.schlaf(1.5)
        return False

    def lauf(self) -> dict:
        if not self.zur_lobby():
            raise RuntimeError("nicht in der Lobby")
        for name, teil in (("Pass", self.pass_royale), ("Kronen/Ereignisse", self.saison), ("Pokal-Pfad", self.pokalpfad)):
            try:
                teil()
            except (RuntimeError, cv2.error) as ex:
                self.log(f"BELOHNUNGEN: {name} abgebrochen ({ex})")
            if not self.zur_lobby():
                self.sichern(self.foto(), "keine_lobby")
                raise RuntimeError(f"nach {name} nicht zurueck in der Lobby")
        return dict(self.zahl, wahl_offen=self.wahl)
