"""A tiny fake database: one JSON file on disk.

data/seed.json is the clean starting data and is never changed.
data/db.json (or the file in BUSBUDDY_DB) is the working copy the tools read and write.
"""
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent      # the project folder
SEED = ROOT / "data" / "seed.json"


def path() -> Path:
    """Where the working copy lives. Tests point BUSBUDDY_DB at a temporary file."""
    return Path(os.environ.get("BUSBUDDY_DB", ROOT / "data" / "db.json"))


def reset() -> None:
    """Throw away all holds and messages: copy the seed over the working copy."""
    shutil.copy(SEED, path())


def load() -> dict:
    if not path().exists():
        reset()
    return json.loads(path().read_text())


def save(data: dict) -> None:
    path().write_text(json.dumps(data, indent=2))