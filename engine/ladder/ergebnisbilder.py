"""Collect result screens to check the win/loss detection.

Keeping only one image per outcome was not enough to build or verify a new detector, so every result screen
is stored with time, account, verdict and source in the file name, e.g.

    20260913_231710_konto_1_SIEG_nur-Kronen.jpg

This maps each image to its log line and allows labelling by hand (crowns, trophy delta). JPEG instead of PNG:
about a tenth of the size. The oldest images are deleted beyond ERGEBNIS_BILDER_MAX.
"""

from __future__ import annotations

import glob
import os
import time

import cv2

from . import config


def sichern(frame, instanz: str, etikett: str) -> str | None:
    """Store a result image. Returns the path, None on error.

    Must never block the game loop - every error is swallowed.
    """
    ordner = config.ERGEBNIS_BILDER_DIR
    try:
        os.makedirs(ordner, exist_ok=True)
        name = (f"{time.strftime('%Y%m%d_%H%M%S')}_konto{instanz or '_1'}_"
                f"{etikett.replace(' ', '-')}.jpg")
        pfad = os.path.join(ordner, name)
        cv2.imwrite(pfad, frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        alle = sorted(glob.glob(os.path.join(ordner, "*.jpg")))
        for alt in alle[:-config.ERGEBNIS_BILDER_MAX]:
            os.remove(alt)
        return pfad
    except Exception:  # noqa: BLE001 -- collecting is diagnosis, never required
        return None
