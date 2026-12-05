"""Is entering a match a NEW match or just flicker?

Extracted from learn.py so it can be tested. An earlier version in the main loop updated the "last seen in
match" timestamp BEFORE checking it, so every entry counted as flicker: no match was scored or trained, and
tower values, enemy deck, card cycle and push memory were never reset.

THE RULE
--------
Split by PATH, not by duration (over 1123 interruptions: flicker median 5 s / max 9 s, real change median
17 s / min 2 s; duration alone overlaps). A real match always ends via the result screen or the lobby. The time
limit stays as a safety net in case the result screen is missed.
"""

from __future__ import annotations


class Matchgrenze:
    def __init__(self, flacker_grenze: float) -> None:
        self.flacker_grenze = flacker_grenze
        self.zuletzt_im_match = 0.0
        # At process start the first match entry counts as a real start.
        self.weg_ueber_ende = True

    def beobachte(self, im_match: bool, am_ende: bool,
                  jetzt: float) -> tuple[float, bool]:
        """Call once per frame.

        `im_match`: the screen is IN_GAME.
        `am_ende`:  the screen is POST_MATCH or LOBBY.

        Returns (interruption in seconds, echter_start), both measured at the state BEFORE this frame.
        `echter_start` is only meaningful on the transition into IN_GAME.
        """
        unterbrechung = jetzt - self.zuletzt_im_match
        echter_start = self.weg_ueber_ende or unterbrechung > self.flacker_grenze

        # Update only AFTER the query - see module docstring.
        if im_match:
            self.zuletzt_im_match = jetzt
            self.weg_ueber_ende = False
        elif am_ende:
            self.weg_ueber_ende = True
        return unterbrechung, echter_start

    def kronenwertung_erlaubt(self, jetzt: float, geduld: float) -> bool:
        """May an unknown screen after the match be scored by crowns?

        The crown score used to fire on the FIRST unknown frame right after the match, during the end animation,
        before the result screen appeared (14 of 14 cases, 1 to 8 s later). The crown pixels were skewed the same way
        every time and almost always gave WIN while the trophies dropped.

        The crown score is meant for a result screen covered by a reward overlay. So only score once the result screen
        has been seen or the match ended `geduld` seconds ago. Normally the result screen scores first.
        """
        return self.weg_ueber_ende or jetzt - self.zuletzt_im_match > geduld
