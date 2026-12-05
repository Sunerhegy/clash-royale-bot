"""Download the KataCR troop detector (source + weights) into runtime/.

KataCR (github.com/wty-yy/KataCR, MIT licence, (c) 2024 wty) is not part of this repo:
  * runtime/third_party/KataCR/            source at a pinned commit (needed to unpickle the checkpoints)
  * runtime/models/checkpoints/*.pt        the two YOLO detectors, about 88 MB each, checked by SHA-256

Standard library only. Already present and valid files are skipped.

  python installer/download_models.py
  python installer/download_models.py --check     only report what is missing
"""
from __future__ import annotations

import argparse
import hashlib
import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "runtime"
KATACR_COMMIT = "36ceb9fcfbd117c2ce3d97eacee435c1898eb7b8"
KATACR_ZIP = f"https://github.com/wty-yy/KataCR/archive/{KATACR_COMMIT}.zip"
KATACR_DIR = ROOT / "third_party" / "KataCR"
# Only these parts of the source are needed; the dataset tools and images stay out.
KATACR_PARTS = ("katacr/", "LICENSE", "README_en.md")

WEIGHTS = {
    "katacr_detector1.pt": ("1DMD-EYXa1qn8lN4JjPQ7UIuOMwaqS5w_",
                            "72707f7af25a6b95e9dc8c3dbbf317cc727dbc5d7b457dae64b5c32e9a7024f2"),
    "katacr_detector2.pt": ("1yEq-6liLhs_pUfipJM1E-tMj6l4FSbxD",
                            "613062634618679418ef238acb6077c7357dfafde32b4f6078dde346f73d865a"),
}
DRIVE_URL = "https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t"
CKPT_DIR = ROOT / "models" / "checkpoints"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, ziel: Path | None = None) -> bytes | None:
    req = urllib.request.Request(url, headers={"User-Agent": "card-arena-bot-installer"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        if ziel is None:
            return resp.read()
        tmp = ziel.with_suffix(ziel.suffix + ".part")
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        with tmp.open("wb") as f:
            while block := resp.read(1 << 20):
                f.write(block)
                done += len(block)
                if total:
                    print(f"\r  {ziel.name}: {done / total:5.1%}", end="", flush=True)
        print()
        tmp.replace(ziel)
        return None


def katacr_ok() -> bool:
    return (KATACR_DIR / "katacr").is_dir() and (KATACR_DIR / "LICENSE").is_file()


def weights_missing() -> list[str]:
    return [n for n, (_, h) in WEIGHTS.items() if not (CKPT_DIR / n).is_file() or sha256(CKPT_DIR / n) != h]


def source_laden() -> None:
    print(f"KataCR source ({KATACR_COMMIT[:7]}) ...")
    daten = fetch(KATACR_ZIP)
    with zipfile.ZipFile(io.BytesIO(daten)) as z:
        prefix = z.namelist()[0].split("/", 1)[0] + "/"
        if KATACR_DIR.exists():
            shutil.rmtree(KATACR_DIR)
        for name in z.namelist():
            rel = name[len(prefix):]
            if not rel or not rel.startswith(KATACR_PARTS) or name.endswith("/"):
                continue
            ziel = (KATACR_DIR / rel).resolve()
            if KATACR_DIR.resolve() not in ziel.parents:
                raise SystemExit(f"unexpected path in archive: {name}")
            ziel.parent.mkdir(parents=True, exist_ok=True)
            ziel.write_bytes(z.read(name))
    print("  ok")


def weights_laden(namen: list[str]) -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    for name in namen:
        drive_id, erwartet = WEIGHTS[name]
        ziel = CKPT_DIR / name
        fetch(DRIVE_URL.format(id=drive_id), ziel)
        if sha256(ziel) != erwartet:
            ziel.unlink()
            raise SystemExit(f"{name}: checksum mismatch, file removed. Download it by hand (see README).")
        print(f"  {name} ok")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only report what is missing")
    a = ap.parse_args()
    fehlt = weights_missing()
    if a.check:
        print(f"KataCR source: {'ok' if katacr_ok() else 'missing'}")
        print(f"weights: {'ok' if not fehlt else 'missing ' + ', '.join(fehlt)}")
        return 0 if katacr_ok() and not fehlt else 1
    try:
        if not katacr_ok():
            source_laden()
        if fehlt:
            weights_laden(fehlt)
    except OSError as ex:
        print(f"Download failed: {ex}", file=sys.stderr)
        return 1
    print("KataCR detector ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
