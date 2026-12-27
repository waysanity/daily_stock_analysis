#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Produce the weekly Taiwan research watchlist and refresh its paper results.

Run it on a weekend with the same --state-dir every week:
    python scripts/tw_weekly_screen.py --state-dir data/tw_weekly
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.services.tw_weekly_screening import run_weekly  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--state-dir", type=Path, required=True, help="folder that keeps lists and paper results")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    _, report = run_weekly(args.state_dir)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
