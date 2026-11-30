"""Rebuild a local presentation deck, if one exists on this machine.

The slide text is not part of this repository. If you keep a private script
at scripts/slide_deck_local.py, this runs it and writes the deck. Without
that file, there is nothing to build and the app is unaffected.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

LOCAL = Path(__file__).with_name("slide_deck_local.py")


def main() -> int:
    if not LOCAL.is_file():
        print("No local slide script at scripts/slide_deck_local.py. Nothing to build.")
        return 0
    runpy.run_path(str(LOCAL), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
