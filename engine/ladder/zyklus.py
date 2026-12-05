"""Track the own card queue.

Cards are not drawn at random. The deck is a queue of eight cards:

    [ hand 0 ][ hand 1 ][ hand 2 ][ hand 3 ]  [ next ]  [ 3 waiting ]

Playing a hand card moves "next" into that slot, the first waiting card becomes "next", and the played card
goes to the back.

No guessing needed: after four own moves everything outside the hand consists of cards played by the bot, in
the order played:

    next    = the card from 4 moves ago
    waiting = the cards from 3, 2 and 1 moves ago

An earlier draft guessed the order of the four unknown cards; 17.2 % of those fills were provably wrong. A wrong
card is worse than an unknown one (the bot taps the slot on purpose), so nothing is guessed here.

What it gives:
1. Unknown hand cards disappear (16.4 % of hand slots were read as "unknown" over 11,611 observations; 46 % of
   hands had at least one).
2. The bot knows when its win condition returns, which a cycle deck needs to defend as cheaply as possible.

Image recognition stays first. The model only fills gaps and never overwrites a reliably read card; on any
mismatch it re-aligns to the image.
"""

from __future__ import annotations

import time

UNBEKANNT = {"unknown", "unbekannt", "-", ""}

# How many moves until a played card can be back in the hand. Follows from the queue length: played ->
# to the back (position 3 of the waiting cards), then 3 steps forward to "next", into the hand on the
# fourth move. From this number on the queue consists entirely of own, logged moves.
SCHLANGE = 4


class Zyklus:
    """Tracks hand and card queue of a deck.

    Needs no deck knowledge: the queue follows entirely from the own moves.
    """

    def __init__(self, deck=None):
        self.deck = list(deck or [])
        self.hand = [None] * 4
        self.gespielte = []  # own moves, oldest first
        self.zeit_gespielt = {}  # card -> monotonic() of its last move
        # diagnosis only; decisions do not depend on it
        self.treffer = 0
        self.abweichungen = 0
        self.gefuellt = 0

    # ------------------------------------------------------------------
    def neues_match(self):
        """Between two matches the order is reshuffled."""
        self.hand = [None] * 4
        self.gespielte = []
        self.zeit_gespielt = {}

    # ------------------------------------------------------------------
    @property
    def naechste(self):
        """The card that moves into the hand on the next move.

        None until four own moves are logged; before that the queue still holds the unknown starting hand.
        """
        if len(self.gespielte) < SCHLANGE:
            return None
        return self.gespielte[-SCHLANGE]

    # ------------------------------------------------------------------
    def gespielt(self, karte, slot):
        """A hand card was played; the queue moves up."""
        nachruecker = self.naechste
        if karte not in UNBEKANNT:
            self.gespielte.append(karte)
            self.zeit_gespielt[karte] = time.monotonic()
        if 0 <= slot < 4:
            # After the move the slot holds the former "next" card. If it is unknown, the slot honestly stays empty.
            self.hand[slot] = nachruecker

    def zurueck(self, karte, slot):
        """A move never arrived in the game (see zugpruefung.py): undo the `gespielt` booking. Otherwise the card
        counts as "not in hand" for four moves and is discarded as unknown.
        """
        if self.gespielte and self.gespielte[-1] == karte:
            self.gespielte.pop()
        if 0 <= slot < 4 and karte not in UNBEKANNT:
            self.hand[slot] = karte

    def aufhebbar(self, mindestens_s=2.0):
        """Locked cards whose move is long enough ago that a reliable image in the slot can no longer be the
        play animation.
        """
        jetzt = time.monotonic()
        return {k for k in self.gespielte[-(SCHLANGE - 1):]
                if jetzt - self.zeit_gespielt.get(k, 0.0) >= mindestens_s}

    def sperre_aufheben(self, karte, slot):
        """Image beats lock. The card is clearly visible in its slot although it is booked as played: the move never
        arrived and the move check missed it (the model filled the slot with another card and the next play put a
        spell on the own side). The latest booking is undone.
        """
        for i in range(len(self.gespielte) - 1, max(-1, len(self.gespielte) - SCHLANGE), -1):
            if self.gespielte[i] == karte:
                del self.gespielte[i]
                break
        self.zeit_gespielt.pop(karte, None)
        if 0 <= slot < 4:
            self.hand[slot] = karte

    # ------------------------------------------------------------------
    def beobachte(self, erkannt):
        """Merge recognition and model; returns the hand.

        A card read for sure always wins.
        """
        erkannt = list(erkannt)[:4]
        erkannt += [None] * (4 - len(erkannt))
        sicher = [n if (n not in UNBEKANNT and n is not None) else None
                  for n in erkannt]

        # Does the model match what was read for sure?
        uebereinstimmung = 0
        widerspruch = 0
        for i in range(4):
            if sicher[i] is None or self.hand[i] is None:
                continue
            if sicher[i] == self.hand[i]:
                uebereinstimmung += 1
            else:
                widerspruch += 1
        self.treffer += uebereinstimmung
        self.abweichungen += widerspruch

        # The model may only step in if it was right at every checkable slot and at least two were confirmed.
        # A single hit is too little; with four slots it can happen by chance.
        vertrauenswuerdig = widerspruch == 0 and uebereinstimmung >= 2

        # A card played fewer than four moves ago CANNOT be in the hand. This rules out the most common error
        # before it reaches the result.
        gesperrt = set(self.gespielte[-(SCHLANGE - 1):]) if self.gespielte else set()

        ergebnis = []
        for i in range(4):
            if sicher[i] is not None:
                ergebnis.append(sicher[i])
            elif (vertrauenswuerdig and self.hand[i] is not None
                    and self.hand[i] not in gesperrt
                    and self.hand[i] not in sicher):
                ergebnis.append(self.hand[i])
                self.gefuellt += 1
            else:
                ergebnis.append("unknown")

        # Align the model with reality.
        for i in range(4):
            self.hand[i] = ergebnis[i] if ergebnis[i] not in UNBEKANNT else None
        return ergebnis

    # ------------------------------------------------------------------
    def zuege_bis(self, karte):
        """In how many moves is `karte` back in the hand?

        0 = in it now. 1 = moves up on the next move. None = not sure yet.
        """
        if karte in self.hand:
            return 0
        if len(self.gespielte) < SCHLANGE:
            return None
        # gespielte[-4] moves up on the next move, [-3] on the one after, and so on.
        for abstand in range(1, SCHLANGE + 1):
            if self.gespielte[-(SCHLANGE + 1 - abstand)] == karte:
                return abstand
        return None

    # ------------------------------------------------------------------
    def guete(self):
        """Share of model predictions that matched recognition."""
        gesamt = self.treffer + self.abweichungen
        return self.treffer / gesamt if gesamt else 0.0
