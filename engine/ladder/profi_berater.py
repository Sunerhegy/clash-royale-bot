"""Expert advisor: queries the expert net live inside the bot.

The bot reports
- every own move (`eigener_zug`, card + tile),
- every newly detected enemy move (`gegner_zug`, detector label + tile, see enemy_tracker "neu"),
and asks `bewerten(hand, elixir)` before a decision.

Answer: probability "play now", distribution over the hand cards and for each hand card the tile
distribution (18 x 32).

Runs on the CPU with one thread (one pass < 10 ms); the GPU belongs to the emulator.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np

from . import profi_merkmale as pm

MODELL_PFAD = "models/checkpoints/profi_netz.pt"


@dataclass
class Rat:
    p_spielen: float
    karten: dict[str, float]  # bot card name -> probability
    kacheln: dict[str, np.ndarray] = field(default_factory=dict)  # Name -> (32, 18)

    def beste_karte(self, erlaubt=None):
        kandidaten = {k: p for k, p in self.karten.items() if erlaubt is None or k in erlaubt}
        return max(kandidaten, key=kandidaten.get) if kandidaten else None

    def beste_kachel(self, karte, zulaessig=None):
        """(column, row, probability). `zulaessig(spalte, reihe)` filters."""
        verteilung = self.kacheln.get(karte)
        if verteilung is None:
            return None
        for flach in np.argsort(verteilung, axis=None)[::-1]:
            reihe, spalte = divmod(int(flach), pm.SPALTEN)
            if zulaessig is None or zulaessig(spalte, reihe):
                return spalte, reihe, float(verteilung[reihe, spalte])
        return None

    def kurz(self) -> str:
        top = sorted(self.karten.items(), key=lambda kv: -kv[1])[:3]
        teile = []
        for k, p in top:
            kach = self.beste_kachel(k)
            teile.append(f"{k}:{p:.2f}@({kach[0]},{kach[1]})" if kach else f"{k}:{p:.2f}")
        return f"spielen={self.p_spielen:.2f} " + " ".join(teile)


class ProfiBerater:
    def __init__(self, deck_bot: list[str], pfad: str = MODELL_PFAD):
        import torch

        from .profi_netz import laden

        torch.set_num_threads(1)
        self._torch = torch
        self.modell, info = laden(pfad, "cpu")
        self.info = info.get("metriken", {})
        # CALIBRATION OF THE PLAY HEAD.
        # In training, move moments and wait moments are about 1:1 (1.5 random times per move, kept where no
        # move follows for 1.5 s). Live, the bot asks at arbitrary times, and only about 30 % of the 1.5 s windows
        # are followed by a move. Without correction the net would say "play" everywhere. The share comes from the counts.
        zuege, warten = info.get("zuege"), info.get("warten")
        self.gate_korrektur = 0.0
        if zuege and warten:
            spiel_anteil = 1.0 - warten / (1.5 * zuege)
            spiel_anteil = min(max(spiel_anteil, 0.05), 0.95)
            self.gate_korrektur = float(np.log((zuege / warten) / (spiel_anteil / (1 - spiel_anteil))))
        self.deck_il = [pm.BOT_ZU_IL[k] for k in deck_bot if k in pm.BOT_ZU_IL]
        self.neues_match()

    @staticmethod
    def verfuegbar(pfad: str = MODELL_PFAD) -> bool:
        return os.path.exists(pfad)

    def neues_match(self, jetzt: float | None = None) -> None:
        self.start = jetzt if jetzt is not None else time.time()
        self.zl = pm.Zeitleiste(deck=self.deck_il)

    def matchzeit(self, jetzt: float | None = None) -> float:
        return max(0.0, (jetzt if jetzt is not None else time.time()) - self.start)

    def eigener_zug(self, karte_bot: str, spalte: int, reihe: int, jetzt=None) -> None:
        karte = pm.BOT_ZU_IL.get(karte_bot)
        if karte:
            self.zl.zug("eigen", karte, self.matchzeit(jetzt), spalte, reihe)

    def gegner_zug(self, label: str, spalte: int, reihe: int, jetzt=None) -> bool:
        karte = pm.label_zu_il(label)
        if karte is None:
            return False
        self.zl.zug("gegner", karte, self.matchzeit(jetzt), spalte, reihe)
        return True

    def bewerten(self, hand_bot: list[str], elixir: float, naechste_bot: str | None = None,
                 jetzt=None, mit_kacheln: bool = True) -> Rat:
        torch = self._torch
        hand_il = [pm.BOT_ZU_IL.get(n, "") for n in hand_bot]
        naechste = pm.BOT_ZU_IL.get(naechste_bot) if naechste_bot else None
        m = self.zl.merkmale(self.matchzeit(jetzt), hand=hand_il, naechste=naechste,
                             eigenes_elixier=elixir)
        stapel = {k: torch.from_numpy(np.asarray(v)[None]) for k, v in m.items()}
        stapel["naechste"] = stapel["naechste"].view(1)
        with torch.no_grad():
            gate, karten, cls, hand_h = self.modell(stapel)
            p_karten = torch.softmax(karten[0], dim=0).numpy()
            kacheln = {}
            if mit_kacheln:
                n = len(hand_bot)
                verteilung = torch.softmax(
                    self.modell.kacheln(cls.expand(n, -1), hand_h[0, :n]), dim=1).numpy()
        karten_p, kach = {}, {}
        for i, name in enumerate(hand_bot[:8]):
            if hand_il[i] and pm.KARTE_ID.get(hand_il[i]):
                karten_p[name] = float(p_karten[i])
                if mit_kacheln:
                    kach[name] = verteilung[i].reshape(pm.REIHEN, pm.SPALTEN)
        return Rat(float(torch.sigmoid(gate[0] - self.gate_korrektur)), karten_p, kach)
