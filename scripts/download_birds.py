#!/usr/bin/env python3
"""
download_birds.py

Downloads one recording per curated UK/European bird species from Wikimedia
Commons into ../birds/, writes birds/CREDITS.md with per-file attribution, then
runs process_birds.py to regenerate birdsong_data.json.

Usage (from repo root):
    python scripts/download_birds.py
    python scripts/download_birds.py --no-process   # skip regeneration

No API key needed; standard library only.

Why this resolves files through the Commons API rather than hardcoding direct
upload.wikimedia.org URLs: the previous version pinned 20 direct URLs, and by
the time anyone re-ran it several had rotted (robin, skylark and chaffinch all
returned 404). Searching by scientific name is self-healing.

Note on User-Agent: Wikimedia's policy requires a descriptive agent with a
contact URL for automated access. The previous version spoofed Chrome, which
got it aggressively throttled with HTTP 429 on nearly every request.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

# ---------------------------------------------------------------------------
# Curated list: (slug, scientific name)
# ---------------------------------------------------------------------------
BIRDS = [
    ("blackbird",    "Turdus merula"),
    ("chiffchaff",   "Phylloscopus collybita"),
    ("robin",        "Erithacus rubecula"),
    ("song_thrush",  "Turdus philomelos"),
    ("skylark",      "Alauda arvensis"),
    ("chaffinch",    "Fringilla coelebs"),
    ("cuckoo",       "Cuculus canorus"),
    ("nightingale",  "Luscinia megarhynchos"),
    ("starling",     "Sturnus vulgaris"),
    ("blackcap",     "Sylvia atricapilla"),
    ("great_tit",    "Parus major"),
    ("blue_tit",     "Cyanistes caeruleus"),
    ("wren",         "Troglodytes troglodytes"),
    ("dunnock",      "Prunella modularis"),
    ("goldfinch",    "Carduelis carduelis"),
    ("greenfinch",   "Chloris chloris"),
    ("wood_pigeon",  "Columba palumbus"),
    ("swift",        "Apus apus"),
    ("yellowhammer", "Emberiza citrinella"),
    ("linnet",       "Linaria cannabina"),
]

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BIRDS_DIR = os.path.join(REPO_ROOT, "birds")

API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = (
    "BirdsongManifold/3.0 (https://github.com/hulashc/birdsong) "
    "Python-urllib - acoustic manifold demo, one file per species"
)

ACCEPTED_EXT = (".ogg", ".oga", ".mp3", ".wav", ".flac")
MAX_FILE_BYTES = 4 * 1024 * 1024   # keep the repo lean; recordings are for playback
SEARCH_LIMIT = 8
REQUEST_DELAY = 1.5               # polite pause between species
MAX_RETRIES = 4
RETRY_WAIT = [4, 10, 25, 60]


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def _request(url: str, *, binary: bool = False):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(MAX_RETRIES):
        try:
            with urllib.request.urlopen(req, timeout=40) as r:
                return r.read() if binary else json.load(r)
        except urllib.error.HTTPError as e:
            # 404 will never succeed; anything else may be transient.
            if e.code == 404:
                raise
            wait = RETRY_WAIT[min(attempt, len(RETRY_WAIT) - 1)]
            print(f"    [HTTP {e.code}] retry {attempt + 1}/{MAX_RETRIES} in {wait}s")
            time.sleep(wait)
        except Exception as e:  # noqa: BLE001 - transport errors are all transient here
            wait = RETRY_WAIT[min(attempt, len(RETRY_WAIT) - 1)]
            print(f"    [{type(e).__name__}] retry {attempt + 1}/{MAX_RETRIES} in {wait}s")
            time.sleep(wait)
    raise RuntimeError("max retries exceeded")


def _api(params: dict) -> dict:
    return _request(API + "?" + urllib.parse.urlencode({**params, "format": "json"}))


def _strip_html(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", text or "")).strip()


def _url_ext(url: str) -> str:
    """Lowercase file extension of a URL's path.

    Must ignore the query string: the Commons API returns file URLs with UTM
    tracking parameters appended ("...-.mp3?...utm_content=original"), so
    testing the raw URL for an audio extension always fails.
    """
    return os.path.splitext(urllib.parse.urlparse(url).path)[1].lower()


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------

def find_recording(scientific: str) -> dict | None:
    """Search Commons for an audio file of `scientific`, return its metadata."""
    search = _api({
        "action": "query",
        "list": "search",
        "srsearch": f'filetype:audio "{scientific}"',
        "srnamespace": "6",
        "srlimit": str(SEARCH_LIMIT),
    })
    titles = [h["title"] for h in search.get("query", {}).get("search", [])]
    if not titles:
        return None

    # One batched imageinfo call for every candidate.
    info = _api({
        "action": "query",
        "titles": "|".join(titles),
        "prop": "imageinfo",
        "iiprop": "url|size|extmetadata",
    })

    candidates = []
    for page in info.get("query", {}).get("pages", {}).values():
        ii = (page.get("imageinfo") or [{}])[0]
        url = ii.get("url", "")
        if _url_ext(url) not in ACCEPTED_EXT:
            continue
        size = int(ii.get("size", 0) or 0)
        if not 0 < size <= MAX_FILE_BYTES:
            continue
        meta = ii.get("extmetadata", {}) or {}
        candidates.append({
            "title": page.get("title", ""),
            "url": url,
            "size": size,
            "artist": _strip_html(meta.get("Artist", {}).get("value", "")) or "unknown",
            "license": _strip_html(meta.get("LicenseShortName", {}).get("value", "")) or "unknown",
            "license_url": _strip_html(meta.get("LicenseUrl", {}).get("value", "")),
            "descriptionurl": ii.get("descriptionurl", ""),
        })

    if not candidates:
        return None
    # Smallest acceptable file keeps the repo lean and downloads fast.
    candidates.sort(key=lambda c: c["size"])
    return candidates[0]


def download(entry: dict, dest: str) -> int:
    data = _request(entry["url"], binary=True)
    with open(dest, "wb") as f:
        f.write(data)
    return len(data)


# ---------------------------------------------------------------------------
# Credits
# ---------------------------------------------------------------------------

def write_credits(resolved: dict[str, dict], missing: list[str]) -> None:
    """Record attribution for exactly the files present on disk.

    The previous version wrote all 20 curated URLs regardless of what actually
    downloaded, so the committed file credited 20 recordings for a directory
    containing 3.
    """
    path = os.path.join(BIRDS_DIR, "CREDITS.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Bird Audio Credits\n\n")
        f.write(
            "Recordings sourced from [Wikimedia Commons](https://commons.wikimedia.org/).\n"
            "Each entry lists the author and licence reported by the Commons API at\n"
            "download time. Licences vary per file — check before reuse.\n\n"
        )
        f.write(f"{len(resolved)} recording(s) in this directory:\n\n")
        for slug in sorted(resolved):
            e = resolved[slug]
            lic = e["license"]
            if e.get("license_url"):
                lic = f"[{lic}]({e['license_url']})"
            page = e.get("descriptionurl") or e["url"]
            f.write(
                f"- **{slug}** — [{e['title']}]({page})  \n"
                f"  by {e['artist']} · {lic}\n"
            )
        if missing:
            f.write(
                "\n> Not present in this directory, and therefore not credited above: "
                f"{', '.join(sorted(missing))}.\n"
            )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _force_utf8_stdout() -> None:
    """Windows consoles default to cp1252, which cannot encode this script's
    progress output (em dashes, species names with accents)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def main() -> int:
    _force_utf8_stdout()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-process", action="store_true",
                        help="skip running process_birds.py afterwards")
    parser.add_argument("--force", action="store_true",
                        help="re-download files that already exist")
    args = parser.parse_args()

    os.makedirs(BIRDS_DIR, exist_ok=True)
    print(f"Saving to: {BIRDS_DIR}\n")

    resolved: dict[str, dict] = {}
    missing: list[str] = []

    for slug, scientific in BIRDS:
        existing = [
            fn for fn in os.listdir(BIRDS_DIR)
            if os.path.splitext(fn)[0] == slug and fn.lower().endswith(ACCEPTED_EXT)
        ]
        if existing and not args.force:
            # Still resolve metadata so CREDITS.md stays complete, but note
            # that the on-disk file may predate this resolution.
            print(f"  [skip] {existing[0]} already exists")

        print(f"Resolving: {slug} ({scientific})")
        try:
            entry = find_recording(scientific)
        except Exception as e:  # noqa: BLE001
            print(f"  [FAILED] search error: {type(e).__name__}: {e}")
            missing.append(slug)
            continue

        if not entry:
            print(f"  [FAILED] no suitable audio file found for {scientific}")
            missing.append(slug)
            continue

        ext = _url_ext(entry["url"])
        dest = os.path.join(BIRDS_DIR, f"{slug}{ext}")

        if os.path.exists(dest) and not args.force:
            resolved[slug] = entry
            time.sleep(REQUEST_DELAY)
            continue

        try:
            n = download(entry, dest)
        except Exception as e:  # noqa: BLE001
            print(f"  [FAILED] download error: {type(e).__name__}: {e}")
            if os.path.exists(dest):
                os.remove(dest)
            missing.append(slug)
            continue

        print(f"  Saved {slug}{ext} ({n // 1024} KB) — {entry['license']}")
        resolved[slug] = entry
        time.sleep(REQUEST_DELAY)

    write_credits(resolved, missing)

    print(f"\nResolved: {len(resolved)} | Missing: {len(missing)}")
    if missing:
        print(f"Missing: {', '.join(missing)}")
        print("Re-run to retry; existing files are skipped.")

    if not resolved:
        print("\nNothing downloaded. Check your internet connection.")
        return 1

    if args.no_process:
        return 0

    print("\nRunning process_birds.py...\n")
    result = subprocess.run(
        [sys.executable, os.path.join(REPO_ROOT, "process_birds.py")],
        cwd=REPO_ROOT,
        check=False,
    )
    if result.returncode != 0:
        print("\nprocess_birds.py exited with errors — check above.")
        return result.returncode

    print("\nDone! birdsong_data.json updated.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
