"""Download every source listed in data/sources.yaml into data/raw/.

Usage: python scripts/download_sources.py [--force]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from bureaucracy_rag.sources import download_sources

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    args = parser.parse_args()

    failed = download_sources(ROOT / "data/sources.yaml", ROOT / "data/raw", args.force)
    if failed:
        print(
            f"\n{len(failed)} source(s) failed. The rest can still be indexed. If a site keeps "
            "refusing, open the URL in a browser, save the page into data/raw/ under the "
            "file name from data/sources.yaml, and run ingest again.",
            file=sys.stderr,
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
