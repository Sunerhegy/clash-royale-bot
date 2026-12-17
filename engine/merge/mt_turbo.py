"""Buying and selling at top-player speed. One frame costs ~60 ms, reading it ~15 ms, a finger tap ~30 ms. The only real wait is the shop animation, so nothing here sleeps
a fixed time: act, look until the shop has changed, act again. What to do comes from mt_planer.geld_aktion (the money machine).
"""
from __future__ import annotations

import time

from engine.merge import mt_planer
from engine.merge.mt_elixier import elixier as elixier_lesen
from engine.merge.mt_karten import karte_name

KAISERIN_MAX = 5        # merges per round with bonus elixir (spirit empress)
WARTE_MAX = 1.3         # longest wait for the new shop
BRETT_SEK = 0.9         # time reserved per swap that is still needed before the drag lock
RAND_SEK = 1.5
NACHKAUF_BIS = (16.0, 20.0, 24.0, 29.0, 34.0, 39.0, 44.0)
SOFORT = 2.0             # nothing worth it by the long view: decide as in the last seconds instead of waiting for them


def _laden(bot, bild, kosten_tab):
    aus = []
    for i in range(3):
        n = karte_name(bild, i)
        if n in kosten_tab:
            aus.append((i, n, kosten_tab[n]))
    return aus


def _zuege_offen(ein, n_feld) -> int:
    """How many swaps the best line-up still needs."""
    if not n_feld:
        return 0
    ziel = list(mt_planer.bestes_feld(tuple(sorted(ein, key=lambda u: (str(u[0]), u[1]))), n_feld)[1])
    for u in ein[:n_feld]:
        if u in ziel:
            ziel.remove(u)
    return len(ziel)


def anzeige_offen(bild) -> bool:
    """The team display is bright white while a slot is open and grey when the board is full: 0 white pixels on 309 pictures of a
    full board, ~970 with an open slot. Merge flashes and flying elixir hide bars, never this display."""
    return int((bild[352:392, 225:325].min(axis=2) > 235).sum()) > 300


def _platz_offen(bot, z, n_feld: int, n_mehr: int, plaetze: int, rn: int) -> bool:
    """Is a board slot really open? The bars alone are not enough: board 7/7, 5-6 bars seen, nine placements in vain."""
    bis, n_alt = z.get("platz_zu", (0.0, 0))
    if time.time() < bis and n_feld >= n_alt:
        return False  # just looked: full (a hidden bar must not cost 0.4 s before every buy)
    for _ in range(8):
        bild = bot.g.foto()
        if anzeige_offen(bild):
            return True
        if rn == 1 and n_feld < z.get("voll_bei", 99) and sum(not u.bank for u in bot._balken(bild)) - n_mehr < plaetze:
            return True  # at the start of round 1 the display is not there yet
        time.sleep(0.05)
    z["platz_irrtum"] = z.get("platz_irrtum", 0) + 1
    z["platz_zu"] = (time.time() + 1.5, n_feld)
    return False


def _verkaufe(bot, u, n_vor: int) -> bool:
    """Drag the unit onto the shop; success = its bar is gone."""
    x, y = u.punkt()
    bot.g.ziehe(x, y, 258, 885, 200, schritte=2, nachfassen=False)
    ende = time.time() + 0.7
    while time.time() < ende:
        nach = bot._balken(bot.g.foto())
        if not any(w.bank == u.bank and abs(w.x - u.x) + abs(w.y - u.y) < 22 for w in nach):
            bot.vergiss(u.x, u.y, u.bank)
            bot.wissen.pop(bot._schluessel(u), None)
            return True
        time.sleep(0.02)
    return False


def lauf(bot, z, rn: int, start: float, team) -> bool:
    """Trade until nothing is worth it or the board needs the remaining time. True = something was done (look again)."""
    from engine.merge import mt_ki as K
    if z.get("turbo_aus", 0) >= 3:
        return False
    t0, kauf, verk, verein, fehl, schluss = time.time(), 0, 0, 0, 0, ""
    leben = bot._leben if getattr(bot, "_leben", None) is not None else getattr(bot, "_leben_alt", 10)
    kaiserin = bot_kaiserin(bot)
    stand, leer = None, 0
    modi = getattr(bot, "_modi", [])
    mt_planer.MODUS.update(erste_wahl="Erste Wahl" in modi, gratis="Gratisstart" in modi, handel="Schlauer Handel" in modi,
                           geschenk="Eigenschaftsgeschenk" in modi)
    soll_el = None  # elixir there must be after the last buy; the bonus of a merge flies in ~0.5 s late
    wege = []
    uhr = {"laden": 0.0, "elixier": 0.0, "info": 0.0, "verkauf": 0.0}  # where the time goes
    verkauft = None  # (name, x, elixir before, time) of the last sale
    gesperrt = None  # (shop, {slots}) without reaction
    neu = None  # (info, bars before the buy): the bar that was not there before IS the bought unit, board or bench
    nach = bot._sperre_rest(start, rn) < RAND_SEK
    mt_planer.MODUS["brett_fest"] = None
    while True:
        rest = bot._sperre_rest(start, rn)
        t_bild = time.time()
        bild = bot.g.foto()
        bot._bild = bild
        if nach:
            rest = NACHKAUF_BIS[min(max(rn, 1), len(NACHKAUF_BIS)) - 1] - (time.time() - start)
            if rest < 0.5 or K.MTBot.phase(bot, bild) != "platzierung":
                schluss = "Nachkauf zu Ende"
                break
        elif rest < RAND_SEK:
            schluss = "Zeit"
            break
        el = elixier_lesen(bild)
        lad = _laden(bot, bild, K.KOSTEN)
        if el is None or not lad:
            leer += 1
            if leer > 25 or K.MTBot.phase(bot, bild) != "platzierung":
                schluss = "Laden nicht lesbar"
                break
            time.sleep(0.03)
            continue
        leer = 0
        el_da = int(el)
        if soll_el is not None:
            if int(el) < soll_el and time.time() - stand < 0.9:
                el_da, el = int(el), soll_el  # plan with the bonus that is still flying in (its size is known)
            else:
                soll_el = None
        if neu:
            da = [u for u in bot._balken(bild) if all(u.bank != v.bank or abs(u.x - v.x) + abs(u.y - v.y) > 22 for v in neu[1])]
            if len(da) == 1:
                bot.vergiss(da[0].x, da[0].y, da[0].bank)
                bot.wissen[bot._schluessel(da[0])] = dict(neu[0], x=da[0].x, y=da[0].y)
                neu = None
            elif time.time() - stand > 1.0:
                neu = None
        alles_roh = bot.einheiten(bild)
        alle = [u for u in alles_roh if u.name != "Attrappe" and not K.gebaeude(u)]
        if verkauft and time.time() - verkauft[3] > 0.6:  # still there and no elixir: this thing cannot be sold
            for u in alle:
                if u.bank and abs(u.x - verkauft[1]) < 22 and u.name == verkauft[0] and el_da <= verkauft[2]:
                    z.setdefault("unverkaeuflich", set()).add((u.name, round(u.x / 56)))
                    bot.log(f"UNVERKAEUFLICH R{rn}: {u}")
            verkauft = None
        feld = [u for u in alle if not u.bank]
        bank = [u for u in alle if u.bank]
        feldn = {u.name for u in feld if u.name}
        if not nach and len(feld) < team[1] and z["setz_fehl"] < 2 and (
                any(u.name and u.name not in feldn for u in bank) or (bank and (rest < 4 or int(el) < 2))) \
                and _platz_offen(bot, z, len(feld), sum(not u.bank for u in alles_roh) - len(feld), team[1], rn):
            schluss = "Platz frei"
            z["platz_frei"] = time.time()  # the bars prove it, even if the team display is read as full
            break
        for u in alle:
            zwilling = [v for v in alle if v is not u and u.name and v.name == u.name and v.sterne == u.sterne and u.sterne < 4]
            if zwilling and (not stand or time.time() - stand > 0.8) and z.get("zwilling", 0) < 6:
                z["zwilling"] = z.get("zwilling", 0) + 1
                for v in [u] + zwilling:
                    bot.vergiss(v.x, v.y, v.bank)
                    v.name = v.eig = v.kosten = None
                bot.log(f"ZWILLING R{rn}: {u} und {zwilling} koennen nicht beide stimmen -> neu lesen")
                break
        unbek = [u for u in alle if u.name is None]
        if unbek and not nach and z["infos"] < 14 and rest > 6:
            # a unit just bought shows its bar before the name is attached -> only ask when it stays unknown
            if stand and time.time() - stand < 0.8:
                time.sleep(0.03)
                continue
            z["infos"] += 1
            bot.info_lesen(unbek[0])
            uhr["info"] += time.time() - t_bild
            continue
        if verein and kauf % 4 == 0 and bot.kugeln(bild, gold=True):
            schluss = "Kugel"
            break
        # A big unit can hide the bar of its neighbour: refused buys prove that the bench is full although fewer bars are visible
        platz_bank = 5
        if z.get("bank_voll") and len(bank) >= z["bank_voll"]:
            platz_bank = z["bank_voll"]
        alle = feld + bank
        ein = [(u.name if u.name in K.KOSTEN else None, max(1, u.sterne)) for u in alle]
        for i, n, _ in lad:  # the green arrow proves that an unread unit is this troop
            if (n, 1) not in ein and (None, 1) in ein and bot.pfeil(bild, i):
                ein[ein.index((None, 1))] = (n, 1)
        offen = _zuege_offen(ein, len(feld))
        if nach:
            offen = 0
            mt_planer.MODUS["brett_fest"] = tuple((u.name if u.name in K.KOSTEN else None, max(1, u.sterne)) for u in feld) or None
        elif rest < RAND_SEK + BRETT_SEK * offen:
            schluss = f"Brett ({offen} Tausch)"
            break
        fest = [k for k, u in enumerate(alle) if u.name is None or (u.name, round(u.x / 56)) in z.get("unverkaeuflich", ()) or (not u.bank and (rest < 6 or u.sterne >= 2))]
        rest_kauf = max(0.0, rest - (0.5 if nach else RAND_SEK) - BRETT_SEK * offen)
        if nach:  # nothing can be put on the board any more, so nothing may leave it
            fest = sorted(set(fest) | set(range(len(feld))))
        namen = [karte_name(bild, j) for j in range(3)]
        if gesperrt and gesperrt[0] == namen:  # cards that did not react stay blocked until the shop changes
            lad = [k for k in lad if k[0] not in gesperrt[1]]
        a = mt_planer.geld_aktion(ein, int(el), lad, max(team[1], len(feld), 1), rn, leben, rest_kauf, platz_bank, fest,
                                  max(0, KAISERIN_MAX - z.get("verein_bonus", 0)) if kaiserin else 0, z["kaeufe"] == 0)
        if not a and SOFORT and rest_kauf > 5 and (int(el) >= 2 or len(bank) >= 2):
            for f2 in (fest, sorted(set(fest) | set(range(len(feld))))):
                a = a or mt_planer.geld_aktion(ein, int(el), lad, max(team[1], len(feld), 1), rn, leben, SOFORT, platz_bank, f2,
                                               max(0, KAISERIN_MAX - z.get("verein_bonus", 0)) if kaiserin else 0, z["kaeufe"] == 0)
        if not a:
            schluss = "nichts lohnt"
            if not nach and len(feld) < team[1] and bank and z["setz_fehl"] < 2 \
                    and _platz_offen(bot, z, len(feld), sum(not u.bank for u in alles_roh) - len(feld), team[1], rn):
                schluss = "Platz frei"  # never leave a unit on the bench beside an open slot
                z["platz_frei"] = time.time()
            break
        g, slot, opfer, merge = a
        if el_da < int(el) and (opfer or el_da < next((k for i, _, k in lad if i == slot), 0)):
            uhr["elixier"] += 0.02 + min(0.3, time.time() - t_bild)  # needs the bonus itself: wait for it
            time.sleep(0.02)
            continue
        erster = z["kaeufe"] == 0
        stern = 2 if erster and mt_planer.MODUS["erste_wahl"] else 1
        name, kk = next(((n, k) for i, n, k in lad if i == slot), (None, 0))
        if erster and mt_planer.MODUS["gratis"]:
            kk = 0
        ok, t_v = True, time.time()
        for k in opfer:
            if _verkaufe(bot, alle[k], len(alle)):
                verk += 1
                verkauft = (alle[k].name, alle[k].x, el_da, time.time()) if slot is None and alle[k].bank else None
                wege.append(f"-{alle[k].name}{'*' * alle[k].sterne}")
            else:
                ok = False
                fehl += 1
                bot.info_schliessen(bot.g.foto())
                break
        if not ok:
            if fehl >= 4:
                schluss = "Verkauf klemmt"
                break
            continue
        uhr["verkauf"] += time.time() - t_v
        if slot is None:
            stand = time.time()
            continue
        if opfer:
            ende = time.time() + 0.6  # the sale elixir flies in
            while time.time() < ende:
                bild = bot.g.foto()
                el = elixier_lesen(bild)
                if el is not None and el >= kk and karte_name(bild, slot) == name:
                    break
                time.sleep(0.02)
            else:
                continue
        vor_kauf = bot._balken(bild)
        soll = len(mt_planer.vereinen([u for i, u in enumerate(ein) if i not in opfer] + [(name, stern)]))
        alt = [karte_name(bild, j) for j in range(3)]
        bot.g.tippe(K.LADEN_X[slot], K.LADEN_Y)
        # A card counts as bought only when the shop has moved AND a new shop stands still: the first version tapped the same card
        # again during the animation and booked four purchases for one.
        t_tipp, gut, bewegt, letzt = time.time(), False, False, None
        while time.time() - t_tipp < WARTE_MAX:
            time.sleep(0.02)
            b2 = bot.g.foto()
            jetzt = [karte_name(b2, j) for j in range(3)]
            if jetzt != alt:
                bewegt = True
            elif not bewegt and time.time() - t_tipp > 0.55:
                break
            if bewegt and jetzt == letzt and sum(n is not None for n in jetzt) >= (3 if time.time() - t_tipp < 0.75 else 2):
                if len([u for u in bot._balken(b2)]) == len(alles_roh) - len(ein) + soll \
                        or time.time() - t_tipp > 0.9:
                    gut = True
                    break
            letzt = jetzt
        uhr["laden"] += time.time() - t_tipp
        el_nach = elixier_lesen(b2)
        # a refused card wobbles: only a changed shop or less elixir proves the buy
        gut = (gut or bewegt) and (any(a and b and a != b for a, b in zip(jetzt, alt)) or (el_da == int(el) and el_nach is not None and el_nach != int(el)))
        if not gut:
            fehl += 1
            gesperrt = (alt, (gesperrt[1] if gesperrt and gesperrt[0] == alt else set()) | {slot})
            bot.info_schliessen(b2)
            if not merge and 3 <= len(bank) < 5 and len(feld) >= team[1] and z.get("bank_voll") != len(bank) and el_nach is not None:
                z["bank_voll"] = len(bank)
                gesperrt = None
                bot.log(f"BANK-VOLL R{rn}: {name} abgelehnt bei {len(bank)} sichtbaren Bank-Einheiten -> Bank gilt als voll")
                continue
            if fehl >= 4:
                schluss = "Kauf klemmt"
                break
            continue
        stand = time.time()
        kauf += 1
        z["kaeufe"] += 1
        m = len(ein) - len(opfer) + 1 - soll if merge else 0
        bonus = min(m, max(0, KAISERIN_MAX - z.get("verein_bonus", 0))) if kaiserin else 0
        soll_el = int(el) - kk + m + bonus
        if merge:
            verein += m
            z["verein_bonus"] = z.get("verein_bonus", 0) + m
        else:
            neu = ({"name": name, "kosten": K.KOSTEN[name], "eig": K.NAME_EIG.get(name), "sterne": stern, "t": stand}, vor_kauf)
        wege.append(f"{'++' if merge else '+'}{name}({el}>{el_nach})")
        bot._runde_akt.append(("turbo_kauf", name, merge, kk))
    dt = time.time() - t0
    mt_planer.MODUS["brett_fest"] = None
    if nach and (kauf or verk):
        bot.log(f"NACHKAUF R{rn}: {kauf} Kaeufe ({verein} vereinigt) nach der Zieh-Sperre")
    if kauf or verk:
        z["setz_fehl"] = 0  # the board has changed: placing may work again
        z["turbo"] = z.get("turbo", 0) + 1
        bot.log(f"TURBO R{rn}: {kauf} Kaeufe ({verein} vereinigt), {verk} Verkaeufe in {dt:.1f}s = {dt / max(1, kauf + verk):.2f}s je Zug, "
                f"fehl={fehl}, Ende: {schluss}, elixier={elixier_lesen(bild)} | {' '.join(wege)} | {' '.join(f'{k} {v:.1f}' for k, v in uhr.items() if v)}")
        return True
    z["turbo"] = z.get("turbo", 0) + 1
    if fehl:
        z["turbo_aus"] = z.get("turbo_aus", 0) + 1
    if not z.get("turbo_log"):
        z["turbo_log"] = 1
        bot.log(f"TURBO R{rn}: nichts gekauft, Ende: {schluss}, fehl={fehl}")
    return False


def bot_kaiserin(bot) -> bool:
    try:
        from core import konten
        for k in konten.konten():
            if str((k.get("emulator") or {}).get("android_user")) == str(bot.profil):
                return (k.get("merge") or {}).get("hero") == "spirit_empress"
    except Exception:  # noqa: BLE001
        pass
    return False
