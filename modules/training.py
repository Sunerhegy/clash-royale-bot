"""Learning and recognition of the ladder engine (formerly constants in config.py). No flow step of its own:
learning happens after every rated match in the "result" node (TRAIN lines in the log).
"""
from __future__ import annotations

from core.konten import pokal_slot
from core.laufzeit import rt
from modules import Kontext, Modul


class Training(Modul):
    id = "training"
    label = "Lernen und Erkennung"
    icon = "history"
    description = "Wie die Pokal-KI lernt und was sie zur Erkennung lädt (nur Pokal-Accounts)."
    art = "einstellung"
    position = 90
    settings = [
        {"key": "ergebnis_training", "type": "toggle", "label": "Nach jedem Match lernen", "default": True,
         "help": "Die Policy lernt nur aus Ergebnissen, die direkt vom Ergebnisbildschirm gelesen wurden. "
                 "Aus: gezählt und protokolliert wird weiter, die Policy bleibt unverändert."},
        {"key": "profi_berater", "type": "dropdown", "label": "Profi-Berater", "default": "aus",
         "required": True,
         "options": [{"value": "aus", "label": "aus (nicht laden)"},
                     {"value": "protokoll", "label": "nur protokollieren"},
                     {"value": "rueckfall", "label": "spielt, wo die Taktik keine Meinung hat"}],
         "help": "Netz aus 2,5 Mio. Zügen echter Hog-Spieler. Änderung gilt ab dem nächsten Start."},
        {"key": "detektor", "type": "toggle", "label": "Truppen-Detektor (GPU)", "default": True,
         "help": "Erkennt gegnerische Truppen. Kostet GPU – aus = flüssiger, aber ohne Gegnererkennung. "
                 "Änderung gilt ab dem nächsten Start."},
    ]
    metrics = [
        {"key": "episoden", "label": "Gelernte Matches"},
    ]

    def allowed_on(self, account, meta) -> bool:
        return pokal_slot(account, meta) is not None

    def apply(self, ctx: Kontext) -> None:
        from engine.ladder import config
        config.ERGEBNIS_TRAINING = bool(self.wert("ergebnis_training"))
        config.PROFI_BERATER = str(self.wert("profi_berater") or "rueckfall")
        config.DETECTOR_AKTIV = bool(self.wert("detektor"))
        rt.log(f"TRAINING: lernen={'an' if config.ERGEBNIS_TRAINING else 'aus'}, Profi={config.PROFI_BERATER}, "
               f"Detektor={'an' if config.DETECTOR_AKTIV else 'aus'}", action="settings")


MODUL = Training()
