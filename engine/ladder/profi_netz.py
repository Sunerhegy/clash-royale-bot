"""Expert net: trained on 60,000 replay sides of a cycle deck.

Input (see profi_merkmale.Zeitleiste): match time, elixir of both sides, own hand, next card, own deck,
enemy cards seen so far and the last 8 moves of both sides with tile and age.

Every card and move is a token; a small transformer lets them attend to each other.

Three heads:
- `gate`   : play now or wait
- card     : which hand card (pointer over the hand tokens, so never a card that is not in hand)
- tile     : where to put THIS card (18 x 32 = 576 tiles)
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn

from . import profi_merkmale as pm

KACHELN = pm.SPALTEN * pm.REIHEN
FELDER = ["skalar", "hand", "naechste", "deck", "gegner_deck", "geg_karten", "geg_pos",
          "eig_karten", "eig_pos"]


class ProfiNetz(nn.Module):
    def __init__(self, d: int = 128, schichten: int = 3, koepfe: int = 4, dropout: float = 0.1):
        super().__init__()
        self.konfig = {"d": d, "schichten": schichten, "koepfe": koepfe, "dropout": dropout}
        self.karte = nn.Embedding(pm.ANZAHL_IDS, d, padding_idx=0)
        self.typ = nn.Embedding(7, d)
        self.pos = nn.Sequential(nn.Linear(3, d), nn.GELU(), nn.Linear(d, d))
        self.skalar = nn.Sequential(nn.Linear(pm.SKALAR_DIM, d), nn.GELU(), nn.Linear(d, d))
        schicht = nn.TransformerEncoderLayer(d, koepfe, 4 * d, dropout=dropout, batch_first=True,
                                             norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(schicht, schichten, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.gate = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.karten_kopf = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        self.kachel_kopf = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, KACHELN))

    def _typ(self, i: int, b: int, n: int, geraet) -> torch.Tensor:
        return self.typ(torch.full((b, n), i, dtype=torch.long, device=geraet))

    def kodieren(self, b: dict):
        skalar = b["skalar"]
        B, g = skalar.shape[0], skalar.device
        hand = b["hand"].long()
        naechste = b["naechste"].long().view(B, 1)
        deck, gdeck = b["deck"].long(), b["gegner_deck"].long()
        geg, eig = b["geg_karten"].long(), b["eig_karten"].long()
        tokens = torch.cat([
            self.skalar(skalar).unsqueeze(1) + self._typ(0, B, 1, g),
            self.karte(hand) + self._typ(1, B, 8, g),
            self.karte(naechste) + self._typ(2, B, 1, g),
            self.karte(deck) + self._typ(3, B, 8, g),
            self.karte(gdeck) + self._typ(4, B, 8, g),
            self.karte(geg) + self.pos(b["geg_pos"].float()) + self._typ(5, B, pm.K, g),
            self.karte(eig) + self.pos(b["eig_pos"].float()) + self._typ(6, B, pm.K, g),
        ], dim=1)
        maske = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=g), hand == 0, naechste == 0,
                           deck == 0, gdeck == 0, geg == 0, eig == 0], dim=1)
        h = self.norm(self.encoder(tokens, src_key_padding_mask=maske))
        return h[:, 0], h[:, 1:9], hand == 0

    def forward(self, b: dict):
        cls, hand_h, hand_leer = self.kodieren(b)
        gate = self.gate(cls).squeeze(-1)
        paar = torch.cat([cls.unsqueeze(1).expand(-1, 8, -1), hand_h], dim=-1)
        karten = self.karten_kopf(paar).squeeze(-1).float().masked_fill(hand_leer, -1e4)
        return gate.float(), karten, cls, hand_h

    def kacheln(self, cls: torch.Tensor, karte_h: torch.Tensor) -> torch.Tensor:
        return self.kachel_kopf(torch.cat([cls, karte_h], dim=-1)).float()


def speichern(modell: ProfiNetz, pfad: str, extra: dict | None = None) -> None:
    os.makedirs(os.path.dirname(pfad), exist_ok=True)
    tmp = pfad + ".tmp"
    torch.save({"modell": modell.state_dict(), "konfig": modell.konfig,
                "vokabular": list(pm.VOKABULAR), **(extra or {})}, tmp)
    os.replace(tmp, pfad)


def laden(pfad: str, geraet: str = "cpu") -> tuple[ProfiNetz, dict]:
    daten = torch.load(pfad, map_location=geraet, weights_only=False)
    if daten.get("vokabular") != list(pm.VOKABULAR):
        raise ValueError("Profi-Netz passt nicht zum Kartenvokabular in profi_merkmale.py")
    modell = ProfiNetz(**daten["konfig"])
    modell.load_state_dict(daten["modell"])
    modell.eval()
    return modell.to(geraet), daten
