"""One file to send when something goes wrong: version, settings and log, with anything personal taken out."""
from __future__ import annotations

import getpass
import io
import json
import logging
import os
import platform
import re
import time
import zipfile
from collections import deque
from pathlib import Path

from . import BUILD, paths

LOG = paths.HOME / "headmorph.log"


class Recent(logging.Handler):
    """Keeps the last messages in memory, because there is only a log file when started from the window."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.lines = deque(maxlen=200)
        self.setFormatter(logging.Formatter("%(asctime)s %(name)s %(message)s"))

    def emit(self, record):
        try:
            self.lines.append(self.format(record)[-6000:])
        except Exception:
            self.handleError(record)


recent = Recent()
logging.getLogger().addHandler(recent)


def _user() -> str:
    try:
        return getpass.getuser()
    except (OSError, KeyError, ImportError):
        return ""


def clean(text: str) -> str:
    """Without the person's folder and account name, private links, or the addresses of saved heads."""
    for home in {str(Path.home()), os.environ.get("USERPROFILE", "")} - {""}:
        for form in (home, home.replace("\\", "/"), home.replace("\\", "\\\\")):
            text = re.sub(re.escape(form), "~", text, flags=re.I)
    if len(user := _user()) > 2:
        text = re.sub(rf"(?<![A-Za-z0-9]){re.escape(user)}(?![A-Za-z0-9])", "(user)", text, flags=re.I)
    text = re.sub(r"([?&]k=)[\w\-]+", r"\1(hidden)", text)
    text = re.sub(r"\b[0-9a-f]{32}\b", "(head)", text)
    return re.sub(r"[\w.+\-]+@[\w\-]+\.[\w.\-]+", "(email)", text)


def _log() -> str:
    try:
        with open(LOG, "rb") as f:
            f.seek(0, 2)
            f.seek(max(f.tell() - 200_000, 0))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return "\n".join(recent.lines)


def build(note="", errors=(), settings=None, photos=(), info=None, log=True) -> bytes:
    """photos: [(facts to list, picture to include or None)]. errors: what went wrong in the page. log: only for this computer's owner."""
    lines = [f"headmorph {BUILD}", time.strftime("%Y-%m-%d %H:%M"), f"{platform.platform()}, {platform.machine()}, Python {platform.python_version()}"]
    lines += [f"{k}: {v}" for k, v in (info or {}).items()]
    lines += ["", "What happened", note.strip() or "(nothing written)", "", "Errors in the page", *(list(errors) or ["(none)"])]
    lines += ["", "Photos", *([json.dumps(f) for f, _ in photos] or ["(none)"])]
    files = {"report.txt": clean("\n".join(lines)).encode(), "settings.json": clean(json.dumps(settings or {}, indent=2)).encode()}
    if log:
        files["log.txt"] = clean(_log() or "(empty)").encode()
    files |= {f"photo_{i + 1}.jpg": p for i, (_, p) in enumerate(photos) if p}
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        for k, v in files.items():
            z.writestr(k, v)
    return b.getvalue()
