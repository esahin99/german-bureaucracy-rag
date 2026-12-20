"""Download every source listed in data/sources.yaml into data/raw/.

Usage: python scripts/download_sources.py [--force]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
HEADERS = {"User-Agent": "bureaucracy-rag/0.1 (educational project)"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    args = parser.parse_args()

    manifest = yaml.safe_load((ROOT / "data/sources.yaml").read_text(encoding="utf-8"))
    raw = ROOT / "data/raw"
    raw.mkdir(parents=True, exist_ok=True)
    failed = 0
    for src in manifest["sources"]:
        dest = raw / src["file"]
        if dest.exists() and not args.force:
            print(f"skip  {dest.name}")
            continue
        try:
            resp = requests.get(src["url"], headers=HEADERS, timeout=30)
            resp.raise_for_status()
        except requests.RequestException as exc:
            print(f"FAIL  {dest.name}: {exc}", file=sys.stderr)
            failed += 1
            continue
        dest.write_bytes(resp.content)
        print(f"ok    {dest.name} ({len(resp.content) // 1024} KB)")
    if failed:
        print(
            f"\n{failed} source(s) failed. The rest can still be indexed. If a site keeps "
            "refusing, open the URL in a browser, save the page into data/raw/ under the "
            "file name from data/sources.yaml, and run ingest again.",
            file=sys.stderr,
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
