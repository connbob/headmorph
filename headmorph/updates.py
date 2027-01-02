"""Is there a newer version? Asks GitHub for the latest release, at most twice a day, and sends nothing about anyone."""
from __future__ import annotations

import json
import re
import threading
import time
import urllib.request

from . import BUILD, paths

LATEST = "https://api.github.com/repos/connbob/headmorph/releases/latest"
PAGE = "https://github.com/connbob/headmorph/releases/latest"  # never an address taken from the answer
CHOICES = paths.HOME / "app.json"
_KEEP, _RETRY = 12 * 3600, 3600  # seconds
_lock = threading.Lock()
_seen: tuple[float, str | None, str | None] | None = None  # when, version, what went wrong


def _number(v: str) -> tuple[int, ...]:
    m = re.fullmatch(r"v?(\d{1,4}(?:\.\d{1,4}){1,3})", str(v).strip())
    return tuple(map(int, m[1].split("."))) if m else ()


def enabled() -> bool:
    try:
        return json.loads(CHOICES.read_text("utf-8")).get("updates", True) is not False
    except (OSError, ValueError, AttributeError):
        return True


def enable(on: bool) -> None:
    paths.write(CHOICES, json.dumps({"updates": bool(on)}).encode())


def _ask() -> str:
    """The latest version's number."""
    req = urllib.request.Request(LATEST, headers={"User-Agent": "headmorph", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=5) as r:
        tag = json.loads(r.read(1 << 20))["tag_name"]
    if not _number(tag):
        raise ValueError("unknown version number")
    return tag.removeprefix("v")


def check(now=False) -> dict:
    """now: ask even if it is switched off or was done recently."""
    global _seen
    if not now and not enabled():
        return dict(on=False, version=BUILD, newer=None, problem=None, page=PAGE)
    with _lock:
        if now or _seen is None or time.time() - _seen[0] > (_RETRY if _seen[2] else _KEEP):
            try:
                _seen = time.time(), _ask(), None
            except (OSError, ValueError, KeyError, TypeError):  # offline, or GitHub is busy
                _seen = time.time(), None, "GitHub could not be reached. Try again later."
        _, latest, problem = _seen
    newer = latest if latest and _number(latest) > _number(BUILD) else None
    return dict(on=enabled(), version=BUILD, newer=newer, problem=problem, page=PAGE)
