"""War series for merge accounts: play all free war decks one after another. Every tap checks the frame first
(templates from clan_ablauf); unknown screen -> photo + abort.

Start point: war map, battle window or result screen of a war battle.
    python -m engine.merge.krieg_serie <android_user>
"""
from __future__ import annotations
import sys
import time
from engine.merge.mt_geraet import MTGeraet
from engine import truhe
from engine.merge import geschenk, krieg_spam
from engine.ladder import clan_ablauf as c
from engine.ladder.screen_state import Screen, detect_screen

ERGEBNIS_OK = (270, 868)
ENDERGEBNIS_OK = (270, 805)   # lila O.K. im Fenster "Endergebnisse"


def log(t: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {t}", flush=True)


_OCR = None


def _knopf_clankrieg(b) -> bool:
    global _OCR
    if _OCR is None:
        import easyocr
        _OCR = easyocr.Reader(["de"], gpu=False, verbose=False)
    t = " ".join(x for _, x, _ in _OCR.readtext(b[180:240, 200:345])).lower()
    return "clankrieg" in t


def _clan_chat(b) -> bool:
    _knopf_clankrieg(b)   # OCR laden
    t = " ".join(x for _, x, _ in _OCR.readtext(b[20:100, 60:440])).lower()
    return "mitglieder" in t


def _endergebnisse(b) -> bool:
    _knopf_clankrieg(b)   # OCR laden
    return "endergebnis" in " ".join(x for _, x, _ in _OCR.readtext(b[210:270, 100:440])).lower()


def _kampftage_begonnen(b) -> bool:
    _knopf_clankrieg(b)   # OCR laden
    return "begonnen" in " ".join(x for _, x, _ in _OCR.readtext(b[450:515, 20:520])).lower()


def glueckstruhe(g, b) -> int:
    """Tap through the lucky chest after the war battle every 0.25 s, then up to 4 s more (card reveal). Never tap in
    the lobby/war map: the middle of the screen opens other windows there.
    """
    t0 = time.time()
    n, bis = 0, time.time() + 4
    while time.time() < bis and n < 80:
        if truhe.ist_glueckstruhe(b):
            bis = time.time() + 4
        elif c.ist_kriegsbildschirm(b) or detect_screen(b) is not Screen.UNKNOWN:
            break
        g.tippe(*truhe.TIPP)
        n += 1
        time.sleep(truhe.TIPP_ABSTAND_S)
        b = g.foto()
    log(f"GLUECKSTRUHE aufgetippt ({n} Tipps, {time.time() - t0:.1f}s)")
    return n


def zur_karte(g) -> bool:
    """From the result back to the war map. After the battle the game lands in the lobby (not on the map); blind taps
    opened the friends window and other paths there. Now: wait for the battle, result O.K., then community -> clan war.
    """
    for _ in range(60):   # Kampf zu Ende abwarten
        b = g.foto()
        if krieg_spam.im_kampf(b) <= 0.05:
            break
        time.sleep(2)
    for i in range(14):
        b = g.foto()
        for _ in range(8):  # result page: choose the gift, then O.K. until it is gone (the first tap often has no effect)
            if not geschenk.ist_ergebnis(b):
                break
            geschenk.waehle(g, log)
            g.tippe(*ERGEBNIS_OK); time.sleep(3)
            b = g.foto()
        if truhe.ist_glueckstruhe(b):
            glueckstruhe(g, b)
            continue
        if c.ist_kriegstruhe_fenster(b):
            # "Your clan reached 1st place!" - without opening it the war map was never reached
            log("Kriegstruhe des Flussrennens - oeffne die Gratis-Belohnung")
            c.kriegstruhe_oeffnen(g.foto, g.tippe, log)
            continue
        if c.ist_kriegsbildschirm(b) and not c.ist_kampf_fenster(b):
            return True
        if c.ist_kampf_fenster(b):
            g.tippe(*c.KRIEG_FENSTER_ZU); time.sleep(1.5); continue
        _knopf_clankrieg(b)   # OCR laden
        if _endergebnisse(b):
            # "final results" of the last war week (first open afterwards) -> purple O.K.
            log("Endergebnisse der Kriegswoche - bestaetige mit O.K.")
            g.tippe(*ENDERGEBNIS_OK); time.sleep(3); continue
        if _kampftage_begonnen(b):
            # notice "battle days have begun!" (week N) -> tap the middle, then the map.
            # O.K. at the bottom does not react, a tap in the middle does.
            log("Hinweis 'Kampftage haben begonnen' - tippe in die Mitte")
            g.tippe(270, 480); time.sleep(3); continue
        if i == 0:
            g.tippe(*ERGEBNIS_OK); time.sleep(4); continue
        if "fortfahren" in " ".join(x for _, x, _ in _OCR.readtext(b[800:870, 100:440])).lower():
            # "battle day results" + "daily ranking" (several pages).
            # O.K. at the bottom sometimes does not react (14 taps -> abort); middle like for 'Kampftage'
            g.tippe(270, 480); time.sleep(2.5); g.tippe(270, 922); time.sleep(2.5); continue
        if _clan_chat(b):                     # Clan-Chat: Kriegs-Knopf oben rechts
            g.tippe(493, 58); time.sleep(5); continue
        g.tippe(270, 922); time.sleep(2.5)    # evtl. offenes Pfad-/Info-Fenster schliessen
        if c.ist_kriegsbildschirm(g.foto()):  # that was only a notice before the map
            continue
        g.tippe(495, 905)                     # community tab, far right since the season tab was added
        for _ in range(10):  # tap only once the war title is readable
            time.sleep(1)
            if _knopf_clankrieg(g.foto()):
                g.tippe(272, 175); time.sleep(5); break
    return False


def main(profil: str) -> None:
    g = MTGeraet(profil)
    grau = 0
    for runde in range(40):
        if not zur_karte(g):
            log("ABBRUCH: Kriegskarte nicht erreicht"); g.foto_speichern(f"serie{profil}_abbruch_karte"); return
        b = g.foto()
        g.tippe(*c.kampf_gebaeude_suchen(b, g.foto, g.wische, log)); time.sleep(2.5)
        b = g.foto()
        if not c.ist_kampf_fenster(b):
            log("ABBRUCH: Kampf-Fenster nicht erkannt"); g.foto_speichern(f"serie{profil}_abbruch_fenster"); return
        benutzt, gewaehlt = c.deck_lage(b)
        frei = [i + 1 for i, x in enumerate(benutzt) if not x]
        log(f"Decks benutzt={benutzt} gewaehlt={gewaehlt} frei={frei}")
        if not frei:
            g.tippe(*c.KRIEG_FENSTER_ZU); time.sleep(1.5)
            log("FERTIG: alle 4 Kriegsdecks gespielt"); return
        deck = gewaehlt if gewaehlt in frei else frei[0]
        if gewaehlt != deck:
            g.tippe(*c.KRIEG_DECK_KNOEPFE[deck - 1]); time.sleep(1.2)
        g.tippe(*c.KRIEG_KAMPF_KNOPF); time.sleep(2.5)
        if c.ist_kampf_fenster(g.foto()):
            # "another player is already fighting" (clan account occupies the mode) -> wait
            g.tippe(*c.KRIEG_FENSTER_ZU)
            grau += 1
            if grau >= 3:  # stayed grey for > 7 min once (up to 30 min possible), no merge tactics games meanwhile
                time.sleep(1.5)
                log("ABBRUCH: Kaempfen bleibt grau - spaeter erneut"); return
            log("Kaempfen grau (anderer Spieler kaempft) - warte 40 s")
            time.sleep(40); continue
        grau = 0
        log(f"Kampf mit Deck {deck} gestartet")
        krieg_spam.log = log  # battle lines (good luck) into the same log
        krieg_spam.main(profil, 7.0)
        log(f"Kampf mit Deck {deck} beendet")
    log("ENDE Schleifenlimit")


if __name__ == "__main__":
    main(sys.argv[1])
