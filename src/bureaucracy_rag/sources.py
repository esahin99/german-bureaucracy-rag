"""Download the official sources listed in data/sources.yaml."""

from __future__ import annotations

from pathlib import Path

import requests
import yaml

from .loaders import is_blocked_page

HEADERS = {"User-Agent": "bureaucracy-rag/0.1 (educational project)"}


def download_sources(
    manifest: Path, raw_dir: Path, force: bool = False, log=print
) -> list[str]:
    """Fetch every source into raw_dir. Returns the file names that failed."""
    entries = yaml.safe_load(manifest.read_text(encoding="utf-8"))["sources"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    for src in entries:
        dest = raw_dir / src["file"]
        if dest.exists() and not force:
            log(f"skip  {dest.name}")
            continue
        try:
            resp = requests.get(src["url"], headers=HEADERS, timeout=30)
            resp.raise_for_status()
        except requests.RequestException as exc:
            log(f"FAIL  {dest.name}: {exc}")
            failed.append(dest.name)
            continue
        if is_blocked_page(resp.content):
            log(f"FAIL  {dest.name}: the site returned a bot-protection page (CAPTCHA)")
            failed.append(dest.name)
            continue
        dest.write_bytes(resp.content)
        log(f"ok    {dest.name} ({len(resp.content) // 1024} KB)")
    return failed
