"""Rule-based card choice: the "brain" while the policy is not good enough.

Why this exists: the trained policy practically always picks 'skip' (trained for 429 matches without a working troop
detector). Every played card then came from the elixir emergency brake, which rolled dice: musketeer against a swarm,
cannon against air, a defensive card into an empty counter.

This module replaces the dice with rules from counter and defence knowledge:

1. Against building targeters (hog, giant, ram) an own building is the cheapest counter; it pulls them completely off
   the lane.
2. Against swarms use splash, not single-target damage.
3. Against air only what hits air; the most common expensive mistake.
4. Do not spend more than needed: the cheapest of the matching answers.
5. Without a threat: lead a push (tank in front) or cycle cheaply.

Spell choice stays out on purpose: is_spell_worth_playing() in the loop handles that, and a spell into nothing is more
expensive than no move at all.
"""

from __future__ import annotations

import time

from . import config
from .card_knowledge import info, ist_zauber

# Cards that can hit air. Everything else is useless against minions, bats or balloon, including cannon
# and log.
TRIFFT_LUFT = {
    "archer", "archers", "musketeer", "minion", "minions", "mega_minion",
    "mega-minion", "spear_goblin", "spear_goblins", "spear-goblin", "wizard",
    "witch", "baby_dragon", "baby-dragon", "princess", "bat", "bats",
    "arrows", "fireball", "zap", "tesla", "inferno_tower", "electro_wizard",
}

# What the zap does NOT kill.
#
# The zap replaced the arrows in this deck, and that is not a like-for-like swap. Arrows did about 250 damage on a
# four tile radius at tournament level, the zap at level 8 only 145 on 2.5 tiles. What the arrows cleared surely
# survives the zap: princess, spear goblins at a higher level, a full goblin gang.
#
# For card choice that means: against these targets the zap must not count as "we have a spell"; a troop or the
# fireball has to handle them. The real check is kartendaten.toetet_sicher with the actual card levels; this list is a
# reminder for the human reading the code.
BLITZ_REICHT_NICHT = {
    "princess", "dart-goblin", "dart_goblin", "goblin-gang", "goblin_gang",
    "minion-horde", "minion_horde", "firecracker", "archer", "archers",
}

# flying enemies: only TRIFFT_LUFT counts against them
FLIEGT = {
    "minion", "minions", "bat", "bats", "balloon", "baby-dragon",
    "baby_dragon", "mega-minion", "mega_minion", "lava-hound", "lava_hound",
    "minion-horde", "minion_horde", "electro-dragon", "flying-machine",
}

def fliegt(label) -> bool:
    """Does this enemy fly?

    ASKS THE CARD DATABASE FIRST, only then the list above.

    Measured over 170 air defences: in 43 % of cases the bot answered with a card that does not shoot up at all:
    cannon (24 %), skeletons (19 %), elite barbarians (1 %). Completely useless, and the elixir is missing at the next
    attack.

    Cause was the hand-maintained list FLIEGT: the most common air enemy, the SKELETON DRAGON (125 of 170 cases, 74 %),
    was not in it. The card database lists it correctly with ist_luft=True; nobody looked.

    A hand-maintained list goes stale. A database field does not.
    """
    if not label:
        return False
    try:
        from . import kartendaten
        k = kartendaten.karte(label)
        if k is not None and k.get("ist_luft") is not None:
            return bool(k["ist_luft"])
    except Exception:  # noqa: BLE001 -- database missing: then the list
        pass
    return label in FLIEGT


def trifft_luft(name) -> bool:
    """Can this own card hit air?

    Like fliegt(): database first, then the list. Some spells have no value there (zap hits air but has no
    `trifft_luft` field); the list covers those.
    """
    if not name:
        return False
    try:
        from . import kartendaten
        k = kartendaten.karte(name)
        if k is not None and k.get("trifft_luft") is not None:
            return bool(k["trifft_luft"])
    except Exception:  # noqa: BLE001
        pass
    return name in TRIFFT_LUFT


# roles with splash damage: the answer to swarms
FLAECHEN_ROLLEN = {"splash"}

# roles that may lead a push at the front
PUSH_ROLLEN = {"win_condition", "tank", "mini_tank"}


def policy_darf(name) -> bool:
    """May the (untrained) policy play this card when the tactics had no opinion?

    137 of 1255 moves (10.9 %) came from the policy. Harmless were the cycle moves (skeletons at the back, 54).
    Harmful: 25x win condition although the tactics deliberately held it back (no backup, enemy full, opening), 15x
    cannon without a threat (cannon is for defence only), 19x zap. "No opinion" from the tactics often means "wait",
    and the policy must not overrule that.

    Allowed stays what only turns the hand: cheap troops that are not win condition, tank, building or spell.
    """
    i = info(name)
    if i.role in ("win_condition", "tank", "building", "spell"):
        return False
    return _kosten(name) <= 4


def kann_push_fuehren(name) -> bool:
    """May this card lead a push?

    The role alone is not enough. The ice golem has role "mini_tank" and led pushes with it, in a test run "ice_golem
    leads the push, backup: musketeer", placed at (3,30). A 2-elixir golem that only attacks buildings deals no tower
    damage worth having; it is a distraction and tank IN FRONT of the hog. Strong players play it 77 % of the time
    without a preceding attack, mostly at the bridge.
    """
    i = info(name)
    if i.role not in PUSH_ROLLEN:
        return False
    return not (i.targets_buildings_only and i.role != "win_condition" and _kosten(name) <= 2)

# roles that follow up behind a running push
SUPPORT_ROLLEN = {"support", "splash", "swarm"}

# What actually does something behind a tank.
#
# Seen in the live log: the hand held ['giant', 'elite_barbarians_evo', 'fireball', 'arrows'] and the bot reported
# "no support in hand", although elite barbarians behind a giant are a normal push. Cause: their role is "mini_tank",
# which was missing from SUPPORT_ROLLEN.
#
# Backup is everything that walks along and deals damage: ranged units, splash, mini tanks. NOT buildings (do not walk
# along), spells (gone instantly) or the leader itself.
#
# Swarms only count from three elixir. A single one-elixir skeleton behind a giant is not a push, it is a skeleton.
BACKUP_ROLLEN = {"support", "splash", "mini_tank"}
BACKUP_SCHWARM_MINDESTKOSTEN = 3


def _kosten(name):
    return config.CARD_COSTS.get(name, 5)


def _guenstigste(namen):
    return min(namen, key=_kosten) if namen else None


def _ist_gebaeude(name):
    return info(name).role == "building"


def _schadenswert(name):
    """How much does this card deal? For choosing push support.

    Takes damage per second at tournament level from the card database, the quantity that matters behind a
    tank. Without an entry the elixir cost decides instead.
    """
    try:
        from . import kartendaten
        k = kartendaten.karte(name) or {}
        werte = kartendaten.werte(name, 11)
        dps = werte.get("dps") or 0
        hp = werte.get("hp") or 0
        anzahl = k.get("anzahl") or 1
        if not dps:
            return _kosten(name) * 10

        # Damage alone would be the wrong measure. By pure DPS the archers (2 x 126 = 251) would rank above the
        # musketeer (218), but behind a tank they die to every splash while the musketeer with 722 hit points
        # stays and shoots from further away.
        #
        # So damage, toughness and range count together.
        zaehigkeit = (hp / 500.0) if hp else 0.5
        reichweite = ((k.get("reichweite_mt") or 3000) / 5000.0)
        return dps * anzahl * zaehigkeit * reichweite
    except Exception:  # noqa: BLE001 -- Datenbank fehlt: Kosten als Ersatzmass
        pass
    return _kosten(name) * 10


# ---------------------------------------------------------------------------
# Game basics: how pushes and spells work. A big, well-supported push often wins the game; a tank without backup is
# pointless.
# ---------------------------------------------------------------------------

# Elixir grows by 1 per 2.8 seconds (normal time, before double elixir). This tells whether anything CAN
# follow behind a tank, and that decides whether the tank makes sense at all.
ELIXIR_PRO_SEKUNDE = 1.0 / 2.8

# How long a leader needs to reach the opponent. During this time elixir for the support grows back.
_LAUFZEIT_LANGSAM = 10.0  # giant placed behind the king tower
# This used to be 4.0 seconds, the pure walking time from bridge to tower. That is the wrong moment: the spell is not
# needed when the win condition ARRIVES but when the enemy puts his defender in front of it, which happens afterwards.
# With 4.0 the bot held the win condition back at 4.5 elixir because the zap would not have been affordable "in time".
# At 6.0 it goes, and the zap is there when needed.
_LAUFZEIT_SCHNELL = 6.0  # hog rider: bridge -> tower -> first defender


def _ist_schnell(name) -> bool:
    return (info(name).speed or 1.0) >= 1.2


# What card recognition failed on. Such entries must not count in any decision.
UNBEKANNT = {"unknown", "unbekannt", "-", ""}


def _support_karten(karten, ausser=None):
    """Cards that actually contribute behind a leader."""
    treffer = []
    for n in karten:
        if n == ausser or n in UNBEKANNT:
            # Unrecognised cards are not backup.
            #
            #   TAKTIK hog_rider at elixir=7.0: hog_rider leads the push, backup: unknown
            #
            # `card_knowledge.info()` returns the fallback "support, threat 2" for every unknown card. An UNRECOGNISED card thus
            # counted as full support, and the win condition went in trusting something the bot cannot play (unrecognised cards are
            # never affordable).
            #
            # About 12 % of all hand slots were unrecognised. In one analysed match this sent two win conditions in alone and the
            # match was lost after 70 seconds.
            continue
        rolle = info(n).role
        if rolle in BACKUP_ROLLEN:
            treffer.append(n)
        elif rolle == "swarm" and _kosten(n) >= BACKUP_SCHWARM_MINDESTKOSTEN:
            treffer.append(n)
    return treffer


def backup_moeglich(hand, elixir, tank, doppelt=False):
    """Can anything follow behind this leader?

    A giant without backup is pointless.

    That is not a matter of taste but follows from the cards. A giant has a lot of health but deals no damage to troops
    at all; it targets buildings only. Sent alone it walks, the enemy puts something in front, and it dies without
    hitting the tower once. Five elixir for nothing, and the enemy now has troops left for the counter attack.

    It only makes sense with support behind it: the giant draws the fire, musketeer and archers clear what gets in its
    way. That is the "big good push" that wins matches.

    So two things are checked:
      1. Is there a support card in HAND at all? (not: affordable; support comes later, by then elixir has regrown)
      2. Is the elixir enough for it when the leader reaches its target?

    Returns (True, backup name) or (False, reason).
    """
    schnell = _ist_schnell(tank)
    rest = elixir - _kosten(tank)
    laufzeit = _LAUFZEIT_SCHNELL if schnell else _LAUFZEIT_LANGSAM
    # with double elixir twice as much grows in the same time, so the backup is affordable earlier
    verfuegbar = rest + laufzeit * ELIXIR_PRO_SEKUNDE * (2.0 if doppelt else 1.0)

    # A FAST ATTACKER DOES NOT NEED SUPPORT WALKING BEHIND IT, BUT A SPELL IN HAND.
    #
    # The rule "leader without backup is pointless" was meant for the GIANT, which walks ten seconds across half the field
    # and gets cleared alone without company.
    #
    # A fast win condition works the other way round. It is placed at the bridge and reaches the tower in about four
    # seconds. Support walking behind it never arrives: it is either through or dead. What saves it is a SPELL on whatever
    # the enemy puts in its way: zap on skeletons, fireball on defenders. That is exactly how cycle decks work.
    #
    # So for a fast leader an affordable spell in hand counts as full backup.
    if schnell and info(tank).role == "win_condition":
        # FOR THE FAST WIN CONDITION IT IS ENOUGH THAT SOMETHING IS IN HAND.
        #
        # Found at a 37 second pause in the log. The hand was [hog_rider, elite_barbarians_evo, fireball, musketeer], elixir
        # rose from 3.5 to 5.5, and the bot played NOTHING.
        #
        # Cause: the rule required the backup to be affordable when the win condition arrives. The cheapest backup cost 4,
        # available would have been 3.6, so it was held back. Only at 7 elixir did the emergency brake play a card BLIND.
        #
        # The strict calculation comes from the giant, where it is right: the giant walks ten seconds and dies alone. A fast
        # win condition reaches the tower in four seconds and deals damage alone too; it forces the enemy to answer, and a cycle
        # deck lives on exactly that. It is meant to be played often.
        begleitung = [n for n in (hand or [])
                      if n != tank and n not in UNBEKANNT
                      and info(n).role in ("spell", "support", "splash", "mini_tank")]
        if begleitung:
            billigste = min(begleitung, key=_kosten)
            return True, billigste + " liegt in der Hand"

    # With config.EB_MEHR_SLOTS the evo elite barbarians follow the same rule as the fast win condition: company in hand
    # is enough.
    if tank == "elite_barbarians_evo" and _eb_mehr():
        begleitung = [n for n in (hand or [])
                      if n != tank and n not in UNBEKANNT
                      and info(n).role in ("spell", "support", "splash", "mini_tank")]
        if begleitung:
            billigste = min(begleitung, key=_kosten)
            return True, billigste + " liegt in der Hand (Elite-Regel)"

    if schnell:
        zauber = [n for n in (hand or [])
                  if n != tank and info(n).role == "spell"
                  and verfuegbar >= _kosten(n)]
        if zauber:
            billigster_zauber = min(zauber, key=_kosten)
            return True, billigster_zauber + " (Zauber fuer den Weg frei)"

    support = _support_karten(hand or [], ausser=tank)
    if not support:
        return False, "kein Support in der Hand"

    billigster = min(support, key=_kosten)
    if verfuegbar < _kosten(billigster):
        return False, ("Backup %s kostet %d, bis zur Ankunft waeren nur %.1f da"
                       % (billigster, _kosten(billigster), verfuegbar))
    return True, billigster


# units with splash damage that are not listed with role "splash"
_FLAECHE_EXTRA = {"valkyrie", "executioner", "bowler", "dark-prince", "mega-knight",
                  "electro-dragon", "firecracker", "goblin-machine"}


def _macht_flaechenschaden(label: str) -> bool:
    grund = label.replace("-evolution", "")
    return info(grund).role in FLAECHEN_ROLLEN or grund in _FLAECHE_EXTRA


def waehle_verteidigung(bezahlbar, gegner):
    """Best answer to what is attacking right now. Returns (card, reason).

    `gegner` is state.enemy_troops - each element has .label and .center.
    """
    if not gegner:
        return None

    labels = [d.label for d in gegner]
    infos = [info(l) for l in labels]

    # the most dangerous unit decides the answer, not the nearest
    idx = max(range(len(labels)), key=lambda i: infos[i].threat)
    ziel_label = labels[idx]
    ziel_info = infos[idx]

    # via the card database instead of the hand-maintained list; the skeleton dragons were missing there and
    # are the most common air enemy
    luft_dabei = any(fliegt(l) for l in labels)
    schwarm = len(gegner) >= 3

    # Rule 0: a unit that only targets buildings cannot defend at all.
    #
    # Seen in the live log:
    #   TAKTIK giant at elixir=5.5: vs musketeer ... cheapest answer
    #   TAKTIK hog_rider at elixir=5.5: vs giant ... cheapest answer
    #
    # A [[giant]] and a [[hog_rider]] target buildings only. They walk PAST the attacking troop without looking at it. As
    # defenders they are not bad but useless, and the win condition is gone when it is needed for the attack. The most
    # expensive possible mistake.
    #
    # Exception: very cheap building targeters (ice golem, 2 elixir) work as a distraction that pulls attackers off their
    # lane. From three elixir it no longer pays off.
    kandidaten = [n for n in bezahlbar
                  if not info(n).targets_buildings_only or _kosten(n) <= 2]
    if not kandidaten:
        return None

    # rule 3: whatever cannot hit air is out against air
    if luft_dabei:
        kandidaten = [n for n in kandidaten if trifft_luft(n)]
        if not kandidaten:
            return None

    # BUILDING TARGETERS DO NOT DISTRACT BUILDING TARGETERS.
    # The exception above ("ice golem as distraction") only works against attackers that target troops themselves. Royal
    # hogs, hog rider and giant walk past the ice golem. Measured: against royal hogs 27 ice golems, win rate in those
    # matches 13 % (23 matches).
    if ziel_info.targets_buildings_only:
        # If ONLY a building targeter remains, wait (None -> the tactics save, see "ernst" in waehle). The ice
        # golem does not stop royal hogs; in 1-2 s the cannon or the musketeer is affordable.
        kandidaten = [n for n in kandidaten if not info(n).targets_buildings_only]
        if not kandidaten:
            return None

    # NO SWARM AGAINST SPLASH.
    # Witch, wizard, valkyrie and bomber clear skeletons with one hit. Measured: against the witch skeletons were the most
    # common answer (33 times), win rate in those matches 15 % (27 matches). The ice spirit stays allowed: it freezes
    # instead of fighting as a swarm.
    if _macht_flaechenschaden(ziel_label):
        # Skeletons were still sent against the witch 3 times, each at 1.5-2.5 elixir as the only affordable card.
        # The witch clears them in one hit; better wait 1-2 s.
        kandidaten = [n for n in kandidaten
                      if not (info(n).role == "swarm" and n != "ice_spirit")]
        if not kandidaten:
            return None

    # rule 1: building targeters are devalued by a building
    if ziel_info.targets_buildings_only and not luft_dabei:
        gebaeude = [n for n in kandidaten if _ist_gebaeude(n)]
        if gebaeude:
            wahl = _guenstigste(gebaeude)
            return wahl, ziel_label + " zielt auf Gebaeude -> " + wahl + " zieht ihn aus der Spur"

    # Regel 2: gegen viele Einheiten Flaechenschaden.
    if schwarm:
        flaeche = [n for n in kandidaten if info(n).role in FLAECHEN_ROLLEN]
        if flaeche:
            wahl = _guenstigste(flaeche)
            return wahl, str(len(gegner)) + " Gegner -> Flaechenschaden " + wahl

    # Rule 4: cheapest answer that can stop the attack. Against a serious threat (threat>=3) a swarm alone is not enough,
    # against a harmless one everything expensive is waste.
    # Buildings are NOT a universal answer.
    #
    # The cannon was placed at random with nothing to defend: at three elixir it ended up in both branches below as
    # "cheapest matching answer", even against a single archer.
    #
    # A defensive building only pays off against something that walks at it: building targeters (rule 1 above) or a serious
    # ground unit it holds long enough. Against anything else it is wasted elixir that is missing at the next attack.
    lohnt_gebaeude = ziel_info.threat >= 3 and not luft_dabei
    if not lohnt_gebaeude:
        kandidaten = [n for n in kandidaten if not _ist_gebaeude(n)] or kandidaten

    if ziel_info.threat >= 3:
        solide = [n for n in kandidaten
                  if info(n).role in ("mini_tank", "support", "splash", "building")]
        # BUILDING TARGETER VS BUILDING TARGETER IS NO DEFENCE.
        #
        # Test run: with ice golem and ice spirit in hand the ice golem always came against the hog rider; as "mini_tank" it
        # won the effect choice below. But it only attacks buildings, and so does the hog: neither looks at the other, and
        # distracting does not work either (see platzierung._zieht).
        #
        # Replay data, 16,057 hog attacks against players of the same deck archetype, first answer: cannon 31 %, skeletons
        # 12 %, musketeer 12 %, ice golem 11 %, ice spirit 9 %. Only 40 % of the ice golems land in the hog's lane though (ice
        # spirit 53 %, skeletons 62 %); the rest is cycle or counter attack. Without a cannon: skeletons or ice spirit into the
        # lane, not the golem.
        if ziel_info.targets_buildings_only:
            solide = [n for n in solide if not info(n).targets_buildings_only]
        if ziel_info.threat >= 4 and solide:
            # AGAINST A TANK EFFECT COUNTS, NOT PRICE.
            #
            # Observed piecemeal defence against a giant:
            #
            #   105 s  archer   vs giant (threat 4)
            #   108 s  skeleton vs giant (threat 4)
            #
            # First an archer, three seconds later a skeleton; both die alone, and together they would not have stopped the giant
            # either. Cause was `_guenstigste(solide)`: among matching answers the cheapest always won.
            #
            # For threat level 3 that is right, it is about elixir efficiency. For level 4 and above (tank, win condition, prince)
            # it is wrong: a too weak answer stops nothing, it only delays and still costs.
            wahl = max(solide, key=lambda n: (_schadenswert(n), -_kosten(n)))
        else:
            wahl = _guenstigste(solide) or _guenstigste(kandidaten)
    else:
        billig = [n for n in kandidaten if _kosten(n) <= 3]
        wahl = _guenstigste(billig) or _guenstigste(kandidaten)

    if wahl is None:
        return None
    return wahl, "gegen " + ziel_label + " (Bedrohung " + str(ziel_info.threat) + ") die guenstigste passende Antwort"


# From which elixir deficit a push is no longer started.
#
# Beginner guides put the same idea two ways: only push when you are ahead in resources, and always keep 3-4 elixir in
# reserve for defence.
#
# The bot already estimates enemy elixir (enemy_tracker.py), but the value was only shown in the dashboard and fed into
# no decision.
#
# Strictly "only when ahead" would be too narrow, then there would hardly ever be an attack. What the bot must avoid is
# the clearly bad case: starting a push against an enemy with three elixir more than us. He defends cleanly and counters,
# and we stand there empty-handed.
GEGNER_VORSPRUNG_GRENZE = 3.0

# Elixir below which the opponent counts as "cannot answer".
#
# Two elixir are enough for skeletons or an ice spirit, not for a real answer to a win condition. At three
# the estimate would be too uncertain; enemy_tracker extrapolates from observed cards and is off when a
# card was missed.
GEGNER_LEER_GRENZE = 2.0


# What reliably stops a hog rider.
#
# Buildings pull it off its lane completely, swarms and fast melee units kill it before it lands two hits.
# These are the cards timing matters for.
HOG_KONTER = {
    "cannon", "tesla", "tombstone", "inferno-tower", "inferno_tower",
    "bomb-tower", "bomb_tower", "goblin-cage", "goblin_cage",
    "skeleton-army", "skeleton_army", "goblin-gang", "goblin_gang",
    "barbarian", "barbarians", "mini-pekka", "mini_pekka", "valkyrie",
    "knight", "guards", "bats",
}

# How many enemy card plays ago the counter may have been played to still count as "just used".
#
# A deck has eight cards, four in hand. After four plays a played card is back at the earliest (same
# calculation as in zyklus.py). 3 keeps a safety margin: the counter is surely still out.
KONTER_VERBRAUCHT_ZUEGE = 3

# Maximum cost in the opening.
#
# Two elixir: skeletons (1) and zap (2), cards spent without regret just to cycle the hand. Anything above
# is a commitment before knowing what to commit to.
EROEFFNUNG_HOECHSTKOSTEN = 2

# When restraint in the opening ends.
#
# Waiting is right while it costs nothing. At 10 elixir the tank is full and every further second wastes
# supply; then the information advantage is worth less than the elixir.
#
# 8.5 still leaves room for hog (4) plus support (3) without reaching the cap.
EROEFFNUNG_ENDET_BEI = 8.5

# How much elixir must remain after the win condition when it goes out while behind DESPITE pressure.
#
# Three elixir: enough for the cannon (3) or musketeer minus a tick. Less would be reckless: the bot stands
# empty-handed while the opponent pushes through, and 1:0 becomes 2:0.
RUECKSTAND_RESERVE = 3.0


def konter_gerade_weg(gegner_deck, auf_feld=None):
    """Has the enemy just spent his counter to the win condition?

    The best attacking moment there is, better even than "the enemy is empty": elixir regrows, a card in the cycle does
    not.

    Cycle deck guides: whoever counts the enemy's counters knows when the win condition gets through. The bot HAS had
    this bookkeeping for a long time (enemy_tracker.EnemyDeckTracker); it just fed into no decision.

    `gegner_deck` maps card name -> how many moves ago, as kept by the EnemyDeckTracker.
    """
    if not gegner_deck:
        return None
    if getattr(config, "KONTER_ZEITPUNKT", False):
        return _konter_verbraucht(gegner_deck, auf_feld)
    for name, zuege_her in gegner_deck.items():
        if name in HOG_KONTER and zuege_her <= KONTER_VERBRAUCHT_ZUEGE:
            return name
    return None


def _kname(name) -> str:
    """Make card names comparable: "Mini P.E.K.K.A" / "mini-pekka" -> "minipekka", "Tesla (Evo)" -> "tesla"."""
    n = str(name).lower().replace("(evo)", "").replace("-evolution", "")
    return "".join(ch for ch in n if "a" <= ch <= "z")


_HOG_KONTER_K = frozenset(_kname(n) for n in HOG_KONTER)


def _gegner_auf_feld(state):
    """Labels of enemy units visible right now (real side assignment, else upper half)."""
    if state is None:
        return ()
    try:
        if getattr(state, "seiten_bekannt", False):
            return tuple(d.label for d in state.gegner_einheiten)
        return tuple(d.label for d in state.enemy_troops)
    except Exception:  # noqa: BLE001 -- without a field image only the cycle counts
        return ()


def _konter_verbraucht(gegner_deck, auf_feld):
    """The rule above NEVER fired (0x "just used" in all logs). The EnemyDeckTracker keeps display names ("Cannon",
    "Mini P.E.K.K.A", "Goblin Cage"), HOG_KONTER labels ("cannon", "mini-pekka"); not a single name matched. Second
    bug: a cannon the enemy just placed is not used up, it stands for 30 s and pulls the win condition. Play the win
    condition when the counter is out of the cycle: at most KONTER_VERBRAUCHT_ZUEGE ago AND no longer on the board.
    """
    feld = {_kname(n) for n in (auf_feld or ())}
    for name, zuege_her in gegner_deck.items():
        k = _kname(name)
        if k in _HOG_KONTER_K and zuege_her <= KONTER_VERBRAUCHT_ZUEGE and k not in feld:
            return name
    return None


def waehle_angriff(bezahlbar, elixir, push_lane, hand=None, konter_spur=None,
                   gegner_elixir=None, doppelt=False, zwang=None,
                   gegner_deck=None, eroeffnung=False, gegner_auf_feld=None):
    """Without a threat: lead a push, follow up or cycle cheaply.

    `zwang` is set if there is a compelling reason to attack (see muss_angreifen): behind or a damaged enemy
    tower. Then restraint drops, not from overconfidence but because waiting surely loses in this situation.
    """
    if not bezahlbar:
        return None

    hand = hand or bezahlbar

    if push_lane is not None:
        # Push running -> send support after it, do not start a new one.
        #
        # This used to be `_guenstigste(support)`, so the archers mostly followed the giant because they cost three instead of
        # four. When following up, cheap is the wrong criterion: the tank in front absorbs the damage, behind it belongs the card
        # that deals the most. The musketeer has more range and almost double the archers' damage.
        #
        # Buildings are out here too: a building does not walk along and adds nothing to a push.
        support = _support_karten(bezahlbar)
        if support:
            # the most valuable support that still leaves a reserve
            leistbar = [n for n in support if elixir >= _kosten(n) + 1] or support
            wahl = max(leistbar, key=lambda n: (_schadenswert(n), _kosten(n)))
            return wahl, "Push laeuft in Spur " + push_lane + " -> " + wahl + " legt nach"

    # COUNTER PUSH: the most important move in the game.
    #
    # After a successful defence the own defenders are still on the board, paid for and alive, while the enemy just spent
    # his elixir on the failed attack. Sending the leader into the same lane now makes the defenders walk along as support.
    # The cheapest push there is: you only pay for the tank.
    #
    # So the backup rule does NOT apply here; the backup is already standing there.
    if konter_spur is not None:
        anfuehrer = [n for n in bezahlbar if kann_push_fuehren(n)]
        # Reserve experiment: a counter with an expensive leader (elite barbarians) must also leave a reserve for
        # the next defence.
        if TEURE_RESERVE_ARM == "reserve":
            reserve = config.TEURE_RESERVE_KONTER * (0.5 if doppelt else 1.0)
            anfuehrer = [n for n in anfuehrer
                         if not _teuer_ohne_winbedingung(n) or elixir >= _kosten(n) + reserve]
        if anfuehrer:
            # "human" experiment: hog before the more expensive elite barbarians
            win = [n for n in anfuehrer if info(n).role == "win_condition"]
            if _eb_mehr() and "elite_barbarians_evo" in anfuehrer:
                wahl = "elite_barbarians_evo"  # evo elite barbarians lead the counter
            elif MENSCH_ARM == "mensch" and win:
                wahl = max(win, key=_kosten)
            else:
                wahl = max(anfuehrer, key=_kosten)
            return wahl, ("Konterpush in Spur " + konter_spur + ": die eigenen "
                          "Verteidiger leben noch und laufen mit -> " + wahl)

    # No push: only start if a reserve is left after the card.
    #
    # The buffer is staggered. It used to be a rigid "cost + 2"; for a 6-elixir card that meant only from 8 elixir. The bot
    # mostly plays between 5 and 7, so the elite barbarians practically never got a turn although they are in the deck.
    #
    # After an expensive card little is left anyway; demanding two elixir reserve there is disproportionate. Cheap cards
    # keep the bigger buffer, since waiting costs almost nothing there.
    def _puffer(name):
        # IN DOUBLE ELIXIR the reserve is halved.
        #
        # A strong player plays the second half differently from the first: elixir comes back twice as fast, and saving it
        # then wastes it. The bot used to play the whole match the same because it did not know the game phase.
        #
        # The win condition gets the smallest buffer.
        #
        # That is how a cycle deck plays: the win condition goes as soon as it is there, again and again, and own elixir is not
        # hoarded for it. A win condition waiting for 6 elixir comes two instead of four times per match.
        #
        # At 4 elixir cost and 0.5 buffer: out from 4.5.
        grund = 0.5 if info(name).role == "win_condition" else (
            1.0 if _kosten(name) >= 5 else 2.0)
        # Reserve experiment (see config.EB_RESERVE_VERSUCH).
        if TEURE_RESERVE_ARM == "reserve" and _teuer_ohne_winbedingung(name):
            grund = config.TEURE_RESERVE_PUSH
        if doppelt:
            grund /= 2.0
        # Under pressure (behind or damaged tower) the reserve is halved again. Whoever is behind has no elixir to
        # save, only time to lose.
        if zwang:
            grund /= 2.0
        return grund

    # Do not walk into an enemy with full hands (see GEGNER_VORSPRUNG_GRENZE). The counter push is exempt: it lives on the
    # enemy having just spent his elixir, and it is handled above already.
    # In double elixir a deficit is quickly made up; waiting is then more expensive than an attack that may not get through.
    # THE ENEMY IS EMPTY, NOW.
    #
    # The estimated enemy elixir was only used to PREVENT attacks (when the enemy is richer). The other half of the same
    # information went unused: if the enemy just spent everything, that is the best attacking moment of the whole game, he
    # simply cannot answer.
    #
    # In that case the elixir buffer is dropped. The win condition goes as soon as it is affordable.
    # THE OPENING: WHOEVER MOVES FIRST LOSES THE INFORMATION ADVANTAGE.
    #
    # Cycle deck guides: the opening favours the player who moves second, so players usually wait to react; with a very
    # cheap troop (ice spirit, skeletons) use the time to cycle and shape your hand.
    #
    # Measured over 896 matches: 57 % started with an immediate attack at the bridge, 35 % with the fast win condition and
    # 22 % with ELITE BARBARIANS. The latter is the most expensive card in the deck; afterwards the bot sits at 1.5 elixir and
    # cannot answer the counter attack. That is exactly the overcommit every guide warns about.
    #
    # So as long as the enemy has shown nothing, the bot only CYCLES. As soon as he plays something, the normal rules apply.
    if eroeffnung and elixir < EROEFFNUNG_ENDET_BEI:
        billig = [n for n in bezahlbar
                  if _kosten(n) <= EROEFFNUNG_HOECHSTKOSTEN
                  and info(n).role not in ("building", "spell")
                  and _zyklus_tauglich(n)]
        wahl = _guenstigste(billig)
        if wahl is not None:
            return wahl, ("Eroeffnung: der Gegner hat noch nichts gezeigt -> "
                          "nur zyklen mit " + wahl)
        # Nothing cheap? Then wait and collect elixir. The emergency brake at 9.0 kicks in if it really threatens
        # to overflow.
        return None

    gegner_leer = gegner_elixir is not None and gegner_elixir <= GEGNER_LEER_GRENZE
    if gegner_leer:
        sofort = [n for n in bezahlbar
                  if info(n).role == "win_condition" and elixir >= _kosten(n)]
        if sofort:
            wahl = max(sofort, key=_kosten)
            return wahl, ("Gegner hat nur %.1f Elixir - jetzt kann er nicht "
                          "antworten -> %s" % (gegner_elixir, wahl))

    # THE COUNTER IS JUST OUT.
    #
    # Even better than "the opponent is empty": elixir grows back, a card in the cycle does not. If they just
    # played their cannon or skeleton army, it takes at least four of their moves until it is back in hand,
    # and the hog belongs exactly in this window.
    verbraucht = konter_gerade_weg(gegner_deck, gegner_auf_feld)
    if verbraucht:
        sofort = [n for n in bezahlbar
                  if info(n).role == "win_condition" and elixir >= _kosten(n)]
        if sofort:
            wahl = max(sofort, key=_kosten)
            return wahl, ("%s ist gerade verbraucht - jetzt kommt %s durch"
                          % (verbraucht, wahl))

    # THIS BRAKE DOES NOT APPLY WHEN ATTACKING IS MANDATORY.
    #
    # Symptom: one crown behind and the bot only defends. That came from here: the rule below forbids a push while the enemy
    # has more elixir, which is reasonable on a tie but deadly when behind. Whoever is behind and never attacks surely
    # loses; time works for the one in front.
    #
    # The same goes for a damaged enemy tower: the advantage does not expire, but the clock still runs.
    vorsprung_grenze = GEGNER_VORSPRUNG_GRENZE * (2.0 if doppelt else 1.0)
    if (not zwang
            and gegner_elixir is not None
            and gegner_elixir - elixir >= vorsprung_grenze):
        zyklus = [n for n in bezahlbar
                  if _kosten(n) <= 3
                  and info(n).role not in ("building", "win_condition", "tank", "spell")
                  and _zyklus_tauglich(n)]
        wahl = _guenstigste(zyklus)
        if wahl is not None:
            return wahl, ("Gegner hat %.1f Elixir gegen unsere %.1f -> kein Push, "
                          "nur zyklen mit %s" % (gegner_elixir, elixir, wahl))
        return None

    fuehrend = [n for n in bezahlbar
                if kann_push_fuehren(n) and elixir >= _kosten(n) + _puffer(n)]
    # "human" experiment: expensive cards without a win condition (elite barbarians) do not lead a push out of
    # nothing, only defence and counter push.
    if MENSCH_ARM == "mensch" and not _eb_mehr():
        fuehrend = [n for n in fuehrend if not _teuer_ohne_winbedingung(n)]

    # "a giant without backup is pointless": whoever cannot send support does not start (see backup_moeglich)
    mit_backup = []
    ohne_backup = []
    for n in fuehrend:
        ok, warum = backup_moeglich(hand, elixir, n, doppelt=doppelt)
        (mit_backup if ok else ohne_backup).append((n, warum))

    if mit_backup:
        # The win condition has priority over the most expensive card.
        #
        # Before, price alone decided, so the elite barbarians (6) always went before the hog rider (4), although
        # the hog is the card that wins this deck. The elite barbarians are strong, but they are the counter
        # attack, not the plan.
        eb = [t for t in mit_backup if t[0] == "elite_barbarians_evo"]
        if eb and _eb_mehr() and elixir >= getattr(config, "EB_MEHR_AB", 9.0) - (1.0 if doppelt else 0.0):
            return eb[0][0], ("Elite-Push: %.1f Elixir, Evo-Elitebarbaren fuehren den Push, Backup: %s"
                              % (elixir, eb[0][1]))
        winbedingungen = [t for t in mit_backup
                          if info(t[0]).role == "win_condition"]
        wahl, backup = max(winbedingungen or mit_backup,
                           key=lambda t: _kosten(t[0]))
        return wahl, ("%.1f Elixir, %s fuehrt den Push, Backup: %s"
                      % (elixir, wahl, backup))

    # UNDER PRESSURE THE WIN CONDITION GOES OUT EVEN WITHOUT BACKUP.
    #
    # "A giant without backup is pointless" stays right for a slow tank that dies alone. It does not apply to
    # a fast win condition while behind: a hog rider running alone does no damage at worst. Not attacking also
    # does no damage at worst, but costs the time that is no longer there.
    if zwang and ohne_backup:
        schnelle = [t for t in ohne_backup
                    if info(t[0]).role == "win_condition" and _ist_schnell(t[0])]
        if schnelle:
            wahl = max(schnelle, key=lambda t: _kosten(t[0]))[0]
            return wahl, ("%s - %s geht auch ohne Backup raus" % (zwang, wahl))

    # only leaders without backup available -> cycle and save the push until support is in hand
    zurueckgehalten = ohne_backup[0][1] if ohne_backup else None

    # Cycle, but ONLY with cheap cards.
    #
    # The cannon was placed at random with nothing coming. This used to be simply "the cheapest troop", which measured as:
    #
    #   450x  giant   thrown away "to cycle"
    #   389x  cannon  placed "to cycle"
    #
    # Both are expensive mistakes. The giant is the win condition; placing it alone wastes five elixir and the attack. The
    # cannon is a defensive building: without an attacker it stands around uselessly and is gone when needed.
    #
    # Cycling means turning the hand cheaply so the win condition comes back sooner. Only cheap troops do that.
    ZYKLUS_HOECHSTPREIS = 3
    zyklus = [n for n in bezahlbar
              if _kosten(n) <= ZYKLUS_HOECHSTPREIS
              and info(n).role not in ("building", "win_condition", "tank", "spell")
              and _zyklus_tauglich(n)]
    wahl = _guenstigste(zyklus)
    if wahl is not None:
        grund = "zyklen mit " + wahl + " (billig, damit die Winbedingung wiederkommt)"
        if zurueckgehalten:
            grund += " - Push zurueckgehalten: " + zurueckgehalten
        return wahl, grund

    # Nothing cheap in hand: save rather than burn an expensive card. At really full elixir the emergency
    # brake in the loop kicks in anyway; then a poor move still beats overflowing.
    if elixir >= 9.0:
        # The cheapest troop used to win here, which was regularly the CANNON (3 elixir) with nothing approaching. Live twice in
        # six matches: "elixir almost full (9.0) and nothing cheap in hand -> cannon". The cannon is for defence only. Order now:
        # support (musketeer, archers ...), then win condition/tank, the building only last.
        truppen = [n for n in bezahlbar if info(n).role != "spell"]
        unterstuetzung = [n for n in truppen
                          if info(n).role not in ("building", "win_condition", "tank")]
        angreifer = [n for n in truppen if info(n).role in ("win_condition", "tank")]
        wahl = (_guenstigste(unterstuetzung) or _guenstigste(angreifer)
                or _guenstigste(truppen))
        if wahl is not None:
            return wahl, ("Elixir fast voll (%.1f) und nichts Billiges in der Hand -> %s"
                          % (elixir, wahl))
    return None


# ---------------------------------------------------------------------------
# Memory of own moves
# ---------------------------------------------------------------------------
# So the bot does not take its own troops for enemies (see bedrohungen() below). Every bot is its own
# process, so module state is enough.

EIGENE_GEDAECHTNIS_SEKUNDEN = 8.0

# Reserve experiment (see config.EB_RESERVE_VERSUCH): set by learn.py at every match start.
TEURE_RESERVE_ARM = "alt"

# "Human" experiment (see config.MENSCH_VERSUCH): set by learn.py at every match start.
MENSCH_ARM = "alt"

# Push plan experiment (see config.PUSH_PLAN_VERSUCH): set by learn.py at every match start. In arm "plan" the ice golem
# is the tank IN FRONT of the hog (never cycle chaff) and is no longer given away for cycling; only the emergency brake
# at 9.0 may play it.
PUSH_PLAN_ARM = "alt"
PLAN_KEIN_ZYKLUS = ("ice_golem",)


def _zyklus_tauglich(name) -> bool:
    return not (PUSH_PLAN_ARM == "plan" and name in PLAN_KEIN_ZYKLUS)


# Log cycle experiment (see config.LOG_ZYKLUS_VERSUCH and log_zyklus): set by learn.py at every match start.
LOG_ZYKLUS_ARM = "alt"


def _eb_mehr() -> bool:
    """Accounts in config.EB_MEHR_SLOTS play more evo elite barbarians."""
    return str(getattr(config, "AKTIVER_SLOT", "")) in getattr(config, "EB_MEHR_SLOTS", ())


def _teuer_ohne_winbedingung(name) -> bool:
    return info(name).role != "win_condition" and _kosten(name) >= 5
_eigene_zuege: list[tuple[str, str, float]] = []   # (Vergleichsname, Spur, Zeit)


def _vergleichbar(name: str) -> str:
    """Brings card names to a common spelling.

    The detector returns hyphenated singular names ("elite-barbarian"), our card vocabulary underscore names
    with evo suffix ("elite_barbarians_evo"). Without alignment the comparison below never matches.
    """
    n = name.lower().replace("_", "-")
    for zusatz in ("-evo", "-evolution"):
        if n.endswith(zusatz):
            n = n[: -len(zusatz)]
    if n.endswith("s") and not n.endswith("ss"):
        n = n[:-1]
    return n


def _spur_von_x(x: float) -> str:
    from . import config
    mitte = (config.ARENA_ROI[0] + config.ARENA_ROI[2]) / 2
    return "left" if x < mitte else "right"


def merke_eigenen_zug(name: str, x: float, y: float | None = None) -> None:
    """Call from the loop after every own move. `y` (pixels) only for ist_eigener_setzpunkt."""
    jetzt = time.time()
    _eigene_zuege.append((_vergleichbar(name), _spur_von_x(x), jetzt))
    del _eigene_zuege[: max(0, len(_eigene_zuege) - 20)]
    if y is not None:
        _eigene_setzpunkte.append((_vergleichbar(name), float(x), float(y), jetzt))
        del _eigene_setzpunkte[: max(0, len(_eigene_setzpunkte) - 20)]


# Cross-check against the health bar. Measured over 1677 matches: 1.3-1.5 times per match the bot reported an OWN unit
# at most 8 s old as a threat (same type, at the placement point) and spent elixir against it, e.g. elite barbarians
# placed at (3,22), 8 s later "elite-barbarian@(3,22)"; archers placed, 2 s later 6 elixir of elite barbarians "vs
# archer". The memory (_ist_eigene) does not catch it there because seiten.zuordnen() asks the bar colour first and read
# "red".
SETZPUNKT_SEKUNDEN = 8.0
SETZPUNKT_X_PX = 60.0     # ~2 Spalten (28,6 px je Spalte)
SETZPUNKT_Y_PX = 30.0  # a good row (23 px) toward the own towers - own troops walk UP
_eigene_setzpunkte: list[tuple[str, float, float, float]] = []   # (Vergleichsname, x, y, Zeit)


def ist_eigener_setzpunkt(label: str, x: float, y: float) -> bool:
    """Is there a unit here that we placed exactly here in the last 8 s?

    Tight: same name, at most ~2 columns off and NOT further toward the own towers than the placement point
    (own troops walk up, enemies in our half walk down). An enemy mirror hog at our bridge is missed for one
    or two frames at most; after that it stands lower.
    """
    ziel = _vergleichbar(label)
    grenze = time.time() - SETZPUNKT_SEKUNDEN
    return any(n == ziel and t >= grenze and abs(px - x) <= SETZPUNKT_X_PX and y <= py + SETZPUNKT_Y_PX
               for n, px, py, t in _eigene_setzpunkte)


def _ist_eigene(label: str, x: float, sekunden: float | None = None) -> bool:
    """Did WE just place this card in this lane?

    Deliberately narrow: same name AND same lane AND within a few seconds. If the enemy happens to play the same card in
    the same lane at the same moment, it is missed once; that is the rarer and cheaper mistake compared to constantly
    defending against our own attackers.

    `sekunden` (EigenOben experiment in seiten.py): longer memory only for units in the ENEMY half.
    """
    ziel = _vergleichbar(label)
    spur = _spur_von_x(x)
    grenze = time.time() - (EIGENE_GEDAECHTNIS_SEKUNDEN if sekunden is None else sekunden)
    return any(n == ziel and s == spur and t >= grenze for n, s, t in _eigene_zuege)


# Between the bridge and the own towers. Whoever stands here marches at our tower; own units rarely stay there long.
#
# This used to be 480 with the comment "bridge (half frame height)". But the board does not span the whole screen, it
# runs from y 15 to 755 (config.ARENA_ROI): y 480 is row 20, three rows BEHIND the own bridge (river y 385-410 = rows
# 16-17).
#
# Enemies thus only counted as a threat three rows after the bridge. When answering a mini P.E.K.K.A. it already stood
# on row 22 in the median (461 answers). In replay data strong players catch it at the bridge 3.4 s after placement
# (skeletons on row 17). The number dates from when own and enemy units were split by frame half; that now goes via the
# health bars, and half the frame height means nothing any more.
ANMARSCH_OBEN = 415  # right behind the own bridge (row 17.3)
ANMARSCH_UNTEN = 680  # just before the own tower row


def bedrohungen(state) -> list:
    """What is marching toward our tower right now?

    CAUTION, a serious reasoning error was here: the tactics treated `state.enemy_troops` as threats. But
    neither KataCR nor this detector marks WHO owns a unit; assignment goes only by image half (see
    state._is_own_side). `enemy_troops` just means "stands in the upper half", the ENEMY half: their towers,
    their freshly placed units, and our own attackers.

    So the tactics defended against everything far away and against own attacking troops. Measured: 202 of
    287 moves were "defence", only 13 attack. A bot that never attacks cannot destroy a tower.

    What counts is the strip between bridge and own towers. Whoever stands there walks toward our tower. Own
    defenders stand there briefly and vanish; a permanent resident is only one attacking us.

    This stays an approximation (clean would be real side detection), but it is provably closer to reality
    than "everything at the top is an enemy".
    """
    if state is None:
        return []

    # If a real side assignment via health bars exists (see seiten.py), it is used. Then "threat" finally means what it
    # should: an ENEMY unit in the approach strip, instead of "anything in the lower half of the frame".
    if getattr(state, "seiten_bekannt", False):
        echte = list(getattr(state, "gegner_einheiten", []) or [])
        return [d for d in echte
                if ANMARSCH_OBEN <= d.center[1] <= ANMARSCH_UNTEN
                and not ist_zauber(d.label)
                and info(d.label).role != "building"]

    kandidaten = []
    for d in list(getattr(state, "own_troops", []) or []):
        x, y = d.center
        if not (ANMARSCH_OBEN <= y <= ANMARSCH_UNTEN):
            continue

        # Spells and buildings do not march.
        #
        # Seen in the live log:
        #   TAKTIK skeleton ...: vs earthquake (threat 2)
        #   TAKTIK skeleton ...: vs clone (threat 2)
        #   TAKTIK archer  ...: vs cannon (threat 1)
        #
        # An earthquake is a ground effect, a clone a spell, and a cannon in the OWN half is most likely our own. Placing a troop
        # against any of them wastes elixir; none of them walks at our tower.
        if ist_zauber(d.label) or info(d.label).role == "building":
            continue

        # Above all: do not defend against OWN troops.
        #
        # This is the most serious point. The allowed placement area (rows 20-30) is y = 477 to 708, the approach
        # strip runs from 480 to 680. Every card the bot places appears right in this strip and used to count as
        # a threat; the bot built a cannon against its own giant.
        #
        # Clean would be real side detection (own troops walk up, enemy troops down, which needs tracking across
        # frames). Until then own bookkeeping helps: what we just placed in this lane does not count as an enemy
        # for a few seconds.
        if _ist_eigene(d.label, x):
            continue

        kandidaten.append(d)
    return kandidaten


def kronenstand(state):
    """What is the score? +1 = we lead by one crown, -1 = we are behind.

    WHY THIS WAS MISSING: the bot had no notion of whether it was leading or losing. It played the same in every
    situation.

    Symptom: one crown behind and only defending. The most expensive mistake there is: whoever is behind and only
    defends SURELY LOSES. Time works for the one in front. A deficit is no reason to be more careful but the only
    compelling reason to attack.

    The information was always there: a destroyed tower has health share 0 in state.tower_hp. Nobody counted it.
    """
    hp = getattr(state, "tower_hp", None) or {}

    def tot(slot):
        wert = hp.get(slot)
        return wert is not None and wert <= 0.02

    unsere_kronen = sum(1 for s in ("enemy_left", "enemy_right") if tot(s))
    seine_kronen = sum(1 for s in ("own_left", "own_right") if tot(s))
    return unsere_kronen - seine_kronen


# From when a tower counts as "about to die" and an attack pays off even if nothing else speaks for it.
TURM_ANGESCHLAGEN = 0.40


def muss_angreifen(state):
    """Is there a compelling reason to apply pressure now?

    Three cases, all from the same thought: time works against us, so waiting costs more than an attack that
    may not get through.

      1. We are behind. Without tower damage the match ends lost.
      2. An enemy tower is damaged. The advantage does not expire, but it does not grow either, and a half
         destroyed tower falls much more easily on the next push.
      3. Tie in the second half: with double elixir whoever applies pressure wins, not whoever saves.
    """
    if kronenstand(state) < 0:
        return "wir liegen zurueck"
    hp = getattr(state, "tower_hp", None) or {}
    for slot in ("enemy_left", "enemy_right"):
        wert = hp.get(slot)
        if wert is not None and 0.02 < wert <= TURM_ANGESCHLAGEN:
            return "gegnerischer Turm bei %d %%" % int(wert * 100)
    return None


# LOG CYCLE. Live: 177 times "elixir almost full (9.0) and nothing cheap in hand" -> 101x musketeer and 72x cannon
# without a target (the cannon is for defence only). At the same time the log was in hand in ~65 % of hand readings and
# stayed there, because cycling only picks non-spell cards. With fireball AND log in hand only two cards are playable and
# the way to the win condition stalls. Strong-player approach for this deck: with full elixir and no win condition, log
# the princess tower: damage, and the win condition comes back sooner. The fireball stays saved.
# Placement (placement.choose_placement) puts the log without a troop target on the column of the weaker enemy tower and
# lets it roll from the bridge (ROLL_ABWURF_REIHE).
LOG_ZYKLUS_AB = 9.0


def log_zyklus(zauber, hand, elixir, angriff, state=None):
    """Log instead of an idle move at full elixir (only arm "log", only with log, without hog)."""
    if LOG_ZYKLUS_ARM != "log" or "the_log" not in (zauber or ()):
        return None
    if elixir < LOG_ZYKLUS_AB:
        return None
    if any(info(n).role == "win_condition" for n in (hand or ())):
        return None
    if angriff is not None and not str(angriff[1]).startswith("Elixir fast voll"):
        return None
    if state is not None and schwerer_push_im_aufbau(state):
        return None
    return "the_log", ("Elixir fast voll (%.1f), kein Hog in der Hand -> Baumstamm auf den Turm zum Zyklen "
                       "(LOG-ZYKLUS) statt %s" % (elixir, angriff[0] if angriff else "nichts"))


def waehle(bezahlbar, state, elixir, push_lane, hand=None, konter_spur=None,
           gegner_elixir=None, doppelt=False, zauber_lohnt=None,
           gegner_deck=None, eroeffnung=False, zauber_ertrag=None):
    """Entry point: defend first, then attack.

    `hand` is the COMPLETE hand (also cards that are too expensive right now), needed for the backup check,
    because the support comes only once the tank has arrived, and by then elixir has grown back.

    `konter_spur` is set if a defence just happened and the own defenders are still alive (see
    placement.PushMemory).
    """
    ohne_zauber = [n for n in bezahlbar
                   if info(n).role != "spell" and n not in UNBEKANNT]
    # ONLY SPELLS WITH TARGET CALCULATION. The goblin curse counted as "worth it right now": placement does not know it, so
    # is_spell_worth_playing returned True unchecked and placement put it on the fallback tile (13,30), the OWN back corner.
    # The rocket would have hit the same. Without target calculation a spell is not played at all.
    from .placement import SPELL_CARDS as _zielbare_zauber  # late: import cycle
    zauber = [n for n in bezahlbar
              if info(n).role == "spell" and n not in UNBEKANNT
              and n in _zielbare_zauber]
    if not ohne_zauber and not zauber:
        return None

    gefahr = bedrohungen(state)

    # Do not react to every small thing.
    #
    # Even after the fix above about 70 % of moves went to defence. Part of that does not pay off: against a single skeleton
    # or bat the tower does the job alone, and the spent elixir is missing in the attack. Whoever only defends destroys no
    # tower, and without a destroyed tower there are no trophies.
    #
    # So: a single harmless unit (threat level 1) is ignored. As soon as several come together or something serious is
    # among them, defend as before.
    # WHEN BEHIND, THE WIN CONDITION MAY GO EVEN UNDER PRESSURE.
    #
    # Measured over the logged crown scores:
    #
    #     score   win condition in hand   of that played
    #      -1            38.9 %                8.6 %
    #       0            21.6 %               14.3 %
    #      +1            18.3 %               11.8 %
    #
    # When behind the win condition is in hand almost TWICE as often and played HALF as often: one crown behind and only
    # defending.
    #
    # The cause is structural, not tactical: whoever is behind is usually under pressure. Then the defence branch below
    # fires, and the attack branch (the only place the deficit is considered) never gets a turn. The win condition cannot
    # defend (it targets buildings only), so it piles up.
    #
    # Conditions so this is not suicide:
    #   - there is a compelling reason (deficit or damaged tower)
    #   - after the win condition enough is left for a cheap defence
    #   - what approaches is not deadly yet (level 4+ would be a tank or an enemy win condition, which must be defended
    #     first, or the tower falls at once)
    zwang_jetzt = muss_angreifen(state)
    if zwang_jetzt and gefahr:
        schlimmste = max((info(d.label).threat for d in gefahr), default=0)
        if schlimmste < 4:
            druck = [n for n in bezahlbar
                     if info(n).role == "win_condition"
                     and elixir >= _kosten(n) + RUECKSTAND_RESERVE]
            if druck:
                wahl = max(druck, key=_kosten)
                return wahl, ("%s - %s geht trotz Gegendruck raus (Reserve "
                              "bleibt fuer die Verteidigung)" % (zwang_jetzt, wahl))

    ernst = [d for d in gefahr if info(d.label).threat >= 2]
    if not ernst:
        frueh = gebaeudesucher_vor_bruecke(state)
        gebaeude = [n for n in ohne_zauber if _ist_gebaeude(n)]
        if frueh and gebaeude:
            wahl = _guenstigste(gebaeude)
            return wahl, "%s vor der Bruecke -> %s steht, bevor er rueber ist" % (frueh[0].label, wahl)
    if ernst or len(gefahr) >= 3:
        # A SWARM CALLS FOR A SPELL.
        #
        # Finding from 2529 matches: the rule "splash against swarm" NEVER fired. It looked for a card with role "splash", and
        # this deck has none. The splash is in the two SPELLS, which the tactics never saw: they were filtered out one line
        # earlier.
        #
        # Measured: 6.8 % of all played cards were spells. With two spells in an eight-card deck about 25 % would be expected.
        # The bot effectively played with six cards and answered a skeleton army with a single skeleton.
        #
        # Spells used to come only from the policy, which almost always picks "skip".
        if len(gefahr) >= 3 and zauber and zauber_lohnt is not None:
            passend = [n for n in zauber if zauber_lohnt(n)]
            if passend:
                # If several pay off, the biggest SURPLUS wins, not the cheapest (otherwise the zap came against five barbarians
                # instead of the fireball, see placement.zauber_ueberschuss).
                wahl = (max(passend, key=zauber_ertrag) if zauber_ertrag is not None
                        else _guenstigste(passend))
                return wahl, ("%d Gegner im Anmarsch -> Flaechenschaden %s"
                              % (len(gefahr), wahl))

        antwort = waehle_verteidigung(ohne_zauber, gefahr)
        if antwort is not None:
            return antwort

        # NO AFFORDABLE DEFENCE -> WAIT, DO NOT ATTACK.
        #
        # The code used to fall through into the attack branch here. Measured live (3285 moves): 80 times win condition or elite
        # barbarians while an enemy already stood in the own half ("counter push" 34x, "win condition leads the push" 14x), and
        # 39 times zap or fireball on the ENEMY tower while a giant or mini P.E.K.K.A. walked at ours ("worth it right now" 32x).
        # Example: win condition at 4.5 elixir, mini P.E.K.K.A. at (7,20); afterwards the elixir for defence was missing and the
        # tower fell.
        #
        # Exactly the pattern of the losses: 70 of 85 ended with three enemy crowns; the defence collapsed because the elixir was
        # in the attack.
        #
        # Now: if something serious is approaching and no card fits, save. In a second or two the next defence is affordable.
        # The deliberate exception (behind, reserve left, nothing deadly coming) is decided further up.
        if ernst:
            return None

    # Without a threat: is a spell worth it right now?
    #
    # is_spell_worth_playing (placement.py) checks it fully: enough bundled targets, a dying tower, a stun
    # target, or the own attacker at the tower and a zap gives it one more hit.
    #
    # The attack still has priority: getting a win condition onto the field matters more than placing a spell
    # well. Is there a compelling reason to attack? (behind or a damaged enemy tower, see muss_angreifen.)
    zwang = muss_angreifen(state)
    angriff = waehle_angriff(ohne_zauber, elixir, push_lane,
                             hand=hand, konter_spur=konter_spur,
                             gegner_elixir=gegner_elixir, doppelt=doppelt,
                             zwang=zwang, gegner_deck=gegner_deck,
                             eroeffnung=eroeffnung,
                             gegner_auf_feld=_gegner_auf_feld(state))
    if angriff is not None and kann_push_fuehren(angriff[0]):
        return angriff

    # No spell "because it pays off right now" while a heavy push is rolling in at the back; the elixir is needed for
    # defence in a moment. Against a swarm in the own half the swarm branch further up applies and stays.
    if zauber and zauber_lohnt is not None and not schwerer_push_im_aufbau(state):
        passend = [n for n in zauber if zauber_lohnt(n)]
        if passend:
            # as in the swarm branch: the biggest surplus wins
            wahl = (max(passend, key=zauber_ertrag) if zauber_ertrag is not None
                    else _guenstigste(passend))
            return wahl, wahl + " lohnt sich gerade (Ziel getroffen oder Turm in Reichweite)"

    log_zug = log_zyklus(zauber, hand, elixir, angriff, state)
    if log_zug is not None:
        return log_zug
    return angriff


# BLIND MOVE. A blind move plays a card slot the recognition does not know yet. It used to go to the "unknown" position,
# the back corner (3,30)/(13,30); if the slot held the cannon, it stood in the corner. Now always the centre (8,21):
# where the cannon belongs; a troop or spell does no harm there.
BLINDZUG_KACHEL = (8, 21)


def blindzug_erlaubt(zuege_im_match: int, elixir: float) -> bool:
    """No blind play before the first own move; the hand is often just not recognised yet (start animation).
    Exception: elixir would overflow otherwise.
    """
    return zuege_im_match > 0 or elixir >= 9.5


def profi_kachel_erlaubt(karte: str) -> bool:
    """May the strong-player net's tile replace the rule position?

    No for spells and buildings (rule position, see learn.py), and also not for the WIN CONDITION: 76 of 771 win
    condition moves landed at the edge (1,17) or (16,17) via that tile, two even in the middle (7/8,17). Fixed rule: the
    win condition goes to the bridge (column 3/13), never into the corner.
    """
    i = info(karte)
    return i.role not in ("spell", "win_condition", "building")


# EARLY CANNON. The building used to come only when the giant stood in the approach strip. Live: read on row 17, already
# row 20 in the frame, the cannon only stood when it hit the tower; nothing pulled, tower gone in 20 s. Capture, tap and
# 1 s build time cost about 3 s: the giant walks ~2 rows in that time, the hog ~4.
FRUEH_OBEN = 280            # Reihe 11
FRUEH_BESTAETIGT_S = 0.8  # a single detection is not enough
FRUEH_GEBAEUDE_PAUSE_S = 20.0
FRUEH_GEFAHR = 3  # an ice golem (threat 2) drew the cannon, it does hardly any damage
_frueh_gesehen: dict = {}


def gebaeudesucher_vor_bruecke(state, jetzt=None) -> list:
    """Enemy building targeters just before the river that have been visible for at least FRUEH_BESTAETIGT_S."""
    if state is None or not getattr(state, "seiten_bekannt", False):
        return []
    jetzt = time.time() if jetzt is None else jetzt
    treffer = [d for d in (getattr(state, "gegner_einheiten", []) or [])
               if FRUEH_OBEN <= d.center[1] < ANMARSCH_OBEN
               and info(d.label).targets_buildings_only and info(d.label).threat >= FRUEH_GEFAHR
               and not fliegt(d.label) and not ist_zauber(d.label)]
    namen = {d.label for d in treffer}
    for name in [n for n in _frueh_gesehen if n not in namen]:
        del _frueh_gesehen[name]
    for name in namen:
        _frueh_gesehen.setdefault(name, jetzt)
    if any(_ist_gebaeude(n) and jetzt - t < FRUEH_GEBAEUDE_PAUSE_S for n, _s, t in _eigene_zuege):
        return []
    return [d for d in treffer if jetzt - _frueh_gesehen[d.label] >= FRUEH_BESTAETIGT_S]


def schwerer_push_im_aufbau(state) -> list:
    """Is the enemy building a heavy push?

    Enemy tanks (giant, golem, P.E.K.K.A., lava hound ...) and slow win conditions (balloon, royal giant, elixir golem)
    that are NOT yet in the approach strip, i.e. in his half or at the bridge.

    Why: in a lost match there was a giant at the back with valkyrie and wizard. bedrohungen() saw nothing because
    everything was still in the enemy half. Into that gap went 6 elixir for archers, skeletons and a zap on the enemy
    tower, plus win condition and elite barbarians. When the giant arrived: 3.5 elixir, tower gone, king gone.
    """
    if state is None or not getattr(state, "seiten_bekannt", False):
        return []
    return [d for d in (getattr(state, "gegner_einheiten", []) or [])
            if d.center[1] < ANMARSCH_OBEN
            and (info(d.label).role == "tank"
                 or (info(d.label).role == "win_condition" and info(d.label).speed <= 1.0))]


def akute_bedrohung(state):
    """Is something running that must not be ignored?

    Then play even below the elixir threshold: saving while a hog rider runs through is the most expensive
    mistake of all.

    Looks at the same approach strip as bedrohungen(): anything else is too far away to spend elixir on now.
    """
    return any(info(d.label).threat >= 3 for d in bedrohungen(state))
