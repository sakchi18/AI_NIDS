#!/usr/bin/env python3
"""Ensure dataset/nsl_kdd.csv exists and is non-empty.

Attempts to download known NSL-KDD raw files from GitHub and writes the first successful
response to dataset/nsl_kdd.csv (atomic replace). If all downloads fail, writes a
placeholder file and raises RuntimeError.

Usage: python scripts/ensure_nsl_kdd.py
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import List

try:
    import requests
    from requests.exceptions import RequestException
except Exception:  # pragma: no cover - dependency error
    print("Missing dependency: install requests (pip install -r requirements.txt)")
    raise


DATA_PATH = Path("dataset") / "nsl_kdd.csv"
DOWNLOAD_URLS: List[str] = [
    "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain+.txt",
    "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest+.txt",
]


def is_empty_file(p: Path) -> bool:
    return not p.exists() or p.stat().st_size == 0


def download_to_temp(url: str, dest: Path, timeout: int = 20) -> bool:
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    try:
        with requests.get(url, timeout=timeout, stream=True) as resp:
            resp.raise_for_status()
            # Write to temp file while streaming
            tmp.parent.mkdir(parents=True, exist_ok=True)
            with tmp.open("wb") as fh:
                chunk_size = 8192
                wrote = 0
                for chunk in resp.iter_content(chunk_size=chunk_size):
                    if not chunk:
                        continue
                    fh.write(chunk)
                    wrote += len(chunk)
        # ensure we wrote something
        if tmp.stat().st_size == 0:
            tmp.unlink(missing_ok=True)
            return False
        # atomic replace
        os.replace(str(tmp), str(dest))
        return True
    except RequestException:
        # network-related errors
        tmp.unlink(missing_ok=True)
        return False
    except Exception:
        tmp.unlink(missing_ok=True)
        return False


def ensure_dataset(path: Path):
    if not is_empty_file(path):
        print(f"`{path}` exists and is non-empty ({path.stat().st_size} bytes).")
        return

    print(f"`{path}` is missing or empty. Attempting to download...")

    # Try each URL with a couple of retries and backoff
    for url in DOWNLOAD_URLS:
        attempts = 3
        for attempt in range(1, attempts + 1):
            print(f"Trying {url} (attempt {attempt}/{attempts})...")
            ok = download_to_temp(url, path, timeout=20)
            if ok:
                print("Download successful.")
                return
            wait = 2 ** attempt
            print(f"Failed to download from {url}. Retrying in {wait}s...")
            time.sleep(wait)

    # All downloads failed: write a small placeholder and raise
    path.parent.mkdir(parents=True, exist_ok=True)
    placeholder = (
        "# Placeholder file created by scripts/ensure_nsl_kdd.py\n"
        "# Failed to download NSL-KDD dataset from known locations.\n"
        "# Please download the NSL-KDD CSV and place it at dataset/nsl_kdd.csv\n"
    )
    path.write_text(placeholder)
    raise RuntimeError(
        f"Failed to download NSL-KDD. A placeholder was written to `{path}`. "
        "Replace it with the proper dataset CSV or run a manual download."
    )


def main() -> int:
    try:
        ensure_dataset(DATA_PATH)
    except RuntimeError as exc:
        print(str(exc))
        return 1
    except Exception as exc:  # pragma: no cover - unexpected
        print("Unexpected error:", exc)
        return 2
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

