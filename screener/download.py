"""Download the CelesTrak active catalog (OMM JSON) with a local cache.

CelesTrak asks clients not to download the same group more than once
every 2 hours, so we only hit the network when the local copy is older.

Usage:
    python -m screener.download          # download only if cache is stale
    python -m screener.download --force  # always download
"""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import requests

from screener.catalog import DEFAULT_PATH

URL = "https://celestrak.org/NORAD/elements/gp.php?GROUP=active&FORMAT=json"
MAX_AGE_S = 2 * 3600          # CelesTrak policy: at most once per 2 h per group
TIMEOUT_S = (10, 120)         # (connect, read) seconds; the file is ~7 MB
USER_AGENT = "satellite-screener/0.1 (python-requests; educational project)"


class DownloadError(RuntimeError):
    """The server answered, but not with a usable catalog."""


def cache_age_s(path: Path, now: float | None = None) -> float | None:
    """Seconds since the file was last written, or None if it does not exist."""
    try:
        mtime = path.stat().st_mtime
    except FileNotFoundError:
        return None
    return (time.time() if now is None else now) - mtime


def validate(payload: bytes) -> list[dict]:
    """Parse the body and check it looks like an OMM catalog."""
    try:
        data = json.loads(payload)
    except (UnicodeDecodeError, ValueError) as exc:
        # CelesTrak answers with plain text on errors (e.g. rate limit).
        snippet = payload[:200].decode("utf-8", errors="replace").strip()
        raise DownloadError(f"response is not JSON: {snippet!r}") from exc
    if not isinstance(data, list) or not data:
        raise DownloadError("response is not a non-empty JSON list")
    if not all(isinstance(r, dict) and "NORAD_CAT_ID" in r for r in data):
        raise DownloadError("some records are not OMM objects with NORAD_CAT_ID")
    return data


def write_atomic(path: Path, payload: bytes) -> None:
    """Write to a temp file in the same folder, then rename over the target.

    os.replace is atomic on the same filesystem: readers see either the old
    file or the new one, never a half-written file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def download_catalog(
    path: str | Path = DEFAULT_PATH,
    url: str = URL,
    max_age_s: float = MAX_AGE_S,
    force: bool = False,
) -> bool:
    """Refresh the local catalog if needed. Returns True if it was downloaded."""
    path = Path(path)
    age = cache_age_s(path)
    if not force and age is not None and age < max_age_s:
        return False

    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT_S)
    if resp.status_code != 200:
        # CelesTrak explains refusals (e.g. rate limit, blocked IP) in the body.
        snippet = resp.content[:300].decode("utf-8", errors="replace").strip()
        raise DownloadError(f"HTTP {resp.status_code}: {snippet!r}")
    validate(resp.content)          # never replace a good file with a bad one
    write_atomic(path, resp.content)
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--path", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--force", action="store_true",
                        help="download even if the cache is fresh")
    args = parser.parse_args(argv)

    try:
        downloaded = download_catalog(args.path, force=args.force)
    except (requests.RequestException, DownloadError) as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        return 1

    age_h = cache_age_s(args.path) / 3600
    if downloaded:
        n = len(json.loads(args.path.read_bytes()))
        print(f"Downloaded {n} objects to {args.path}")
    else:
        print(f"Cache is fresh ({age_h:.2f} h old, limit {MAX_AGE_S / 3600:.0f} h): "
              f"using {args.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
