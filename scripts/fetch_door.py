"""Fetch pinned DoOR.data CSVs into data/door_raw/.

Source: https://github.com/ropensci/DoOR.data commit
db323a496577c4b4a72b5c2fcd1859e07521ffb5, license CC BY-SA 4.0.
Refuses a file whose sha256 does not match the pinned digest.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_door_odors():
    """Load scripts/door_odors.py without requiring scripts/ on sys.path."""
    path = REPO_ROOT / "scripts" / "door_odors.py"
    spec = importlib.util.spec_from_file_location("door_odors_for_fetch", path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def main() -> None:
    """Download the three DoOR CSVs and verify their hashes."""
    door = _load_door_odors()
    dest = REPO_ROOT / "data" / "door_raw"
    door.fetch_door(dest)
    print(f"DoOR raw files in {dest}", flush=True)


if __name__ == "__main__":
    main()
