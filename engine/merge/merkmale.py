"""Per-account switches of the merge engine.

Each switch is a named rule of the decision code. Where it applies follows from its default:
  all           every merge account
  experimental  only accounts with merge.experimental = true (new strategies are tried there first)
  stable        only accounts without merge.experimental
  off           nowhere
An account overrides single switches with merge.features = {"name": true/false} in config.local.json.

`Merkmal` behaves like the old tuples of Android users, so existing checks such as `profil in GIFT_PROFILE`
keep working.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from core import konten  # noqa: E402

ARTEN = ("all", "experimental", "stable", "off")
# Elixir per merge by hero (the hero that refunds one extra elixir on every merge).
HELD_ELIXIER = {"spirit_empress": 2}


def versuch(profil) -> bool:
    """Account on this Android user tries new strategies first (merge.experimental)."""
    return bool(konten.merge_option(str(profil), "experimental", False))


def an(profil, name: str, standard: str = "off") -> bool:
    eigene = konten.merge_option(str(profil), "features", {}) or {}
    if name in eigene:
        return bool(eigene[name])
    if standard == "all":
        return True
    if standard == "experimental":
        return versuch(profil)
    if standard == "stable":
        return not versuch(profil)
    return False


def _merge_nutzer() -> list[str]:
    return [str(k["emulator"]["android_user"]) for k in konten.konten()
            if (k.get("emulator") or {}).get("android_user") is not None]


class Merkmal:
    """Named switch; `profil in Merkmal(...)` asks the account config."""

    def __init__(self, name: str, standard: str = "off"):
        assert standard in ARTEN, standard
        self.name, self.standard = name, standard

    def __contains__(self, profil) -> bool:
        return an(profil, self.name, self.standard)

    def __iter__(self):
        return iter([u for u in _merge_nutzer() if u in self])

    def __len__(self) -> int:
        return len(list(iter(self)))

    def __bool__(self) -> bool:
        return self.standard != "off" or len(self) > 0

    def __repr__(self) -> str:
        return f"Merkmal({self.name!r}, {self.standard!r})"


class _ProProfil:
    """dict-like lookup per Android user: .get(profil, default)."""

    def __init__(self, fn):
        self._fn = fn

    def get(self, profil, default=None):
        v = self._fn(str(profil))
        return default if v is None else v


# Elixir gained per merge (hero from merge.hero).
VEREIN_ELIX = _ProProfil(lambda p: HELD_ELIXIER.get(str(konten.merge_option(p, "hero", "") or "")))
# Unit levels of the account (merge.unit_levels / merge.unit_level_default); unknown units use the default.
LEVEL = _ProProfil(lambda p: konten.merge_option(p, "unit_levels", None))
LEVEL_STANDARD = _ProProfil(lambda p: konten.merge_option(p, "unit_level_default", None))
