"""Read models straight out of Garry's Mod addons, installed or brought in from a file, without unpacking them."""
from __future__ import annotations

import io
import lzma
import os
import re
import struct
import zipfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from .. import paths
from . import gma, vpk

IMPORTED = paths.HOME / "addons"  # brought in by hand
MOST = 1 << 31  # bytes an addon may unpack to
_HEADER = 1 << 25


@dataclass
class Addon:
    """One .gma file or loose addon folder."""

    path: Path
    title: str
    id: str  # workshop number, or the file's own name
    files: dict[str, tuple[int, int]] = field(default_factory=dict, repr=False)  # name -> (offset, size); folders use (-1, size)

    def read(self, name: str) -> bytes:
        at, size = self.files[name]
        if at < 0:
            return (self.path / name).read_bytes()
        if self.path.suffix == ".bin":
            return _unpacked(self.path, self.path.stat().st_mtime_ns)[at : at + size]
        with open(self.path, "rb") as f:
            f.seek(at)
            return f.read(size)


def _unpack(f, most) -> bytes:
    """Up to `most` bytes of an LZMA stream, which is how the workshop stored addons before 2018."""
    d, out = lzma.LZMADecompressor(lzma.FORMAT_ALONE), bytearray()
    while len(out) < most and not d.eof:
        data = f.read(1 << 20) if d.needs_input else b""
        if d.needs_input and not data:
            break
        out += d.decompress(data, most - len(out))
    return bytes(out)


@lru_cache(maxsize=1)
def _unpacked(path: Path, changed) -> bytes:
    with open(path, "rb") as f:
        return _unpack(f, MOST)


def _opened(path: Path):
    if path.suffix != ".bin":
        return open(path, "rb")
    with open(path, "rb") as f:  # the list of files comes first
        most = 1 << 18
        while True:
            f.seek(0)
            head = _unpack(f, most)
            if len(head) < most or most >= _HEADER or _listed(head):
                return io.BytesIO(head)
            most *= 8


def _listed(head: bytes) -> bool:
    """Is the whole file list in here?"""
    try:
        return _parse(io.BytesIO(head)) is not None
    except (ValueError, struct.error, IndexError):
        return False


def read_gma(path: Path) -> Addon | None:
    """The file list of a .gma, or an old compressed .bin. None if it isn't one, or is damaged."""
    try:
        with _opened(path) as f:
            got = _parse(f)
        if got is None:
            return None
        title, files = got
        workshop = path.parent.name if path.parent.name.isdigit() else path.stem.rsplit("_", 1)[-1]
        return Addon(path, title, workshop if workshop.isdigit() else path.stem, files)
    except (OSError, ValueError, struct.error, IndexError, lzma.LZMAError):
        return None


def _parse(f):
    """(title, files) from the start of a .gma."""
    if f.read(4) != b"GMAD":
        return None
    version = f.read(1)[0]
    f.read(16)

    def text():
        out = bytearray()
        while (c := f.read(1)) != b"\0":
            if not c or len(out) > 1 << 20:
                raise ValueError("unfinished text")
            out += c
        return out.decode("utf-8", "replace")

    if version > 1:
        while text():
            pass
    title = text()
    text(), text(), f.read(4)
    found = []
    while struct.unpack("<I", f.read(4))[0]:
        name = text().lower().replace("\\", "/")
        size = struct.unpack("<q", f.read(8))[0]
        f.read(4)
        found.append((name, size))
    at, files = f.tell(), {}
    for name, size in found:
        files[name] = (at, size)
        at += size
    return title, files


def read_folder(path: Path) -> Addon | None:
    files = {}
    for sub in ("models", "materials"):
        for d, _, names in os.walk(path / sub):
            for n in names:
                p = Path(d) / n
                files[p.relative_to(path).as_posix().lower()] = (-1, p.stat().st_size)
    return Addon(path, path.name, path.name, files) if files else None


def installed() -> list[Path]:
    """Every addon this computer has installed for Garry's Mod."""
    out = []
    for common in vpk.steam_common_dirs():
        out += sorted(p for p in (common.parent / "workshop/content/4000").glob("*/*") if p.suffix in (".gma", ".bin"))
        for sub in ("addons", "cache/workshop"):
            d = common / "GarrysMod/garrysmod" / sub
            if d.is_dir():
                out += sorted(p for p in d.iterdir() if p.suffix == ".gma" or (sub == "addons" and (p / "models").is_dir()))
    return out


def imported() -> list[Path]:
    """Addons brought in by hand."""
    return sorted(IMPORTED.glob("*.gma")) if IMPORTED.is_dir() else []


def bring_in(path: Path, name: str) -> Addon:
    """Keep a copy of an addon someone chose: a .gma, an old .bin, or a .zip holding either or a loose addon folder."""
    stem = re.sub(r"[^\w\- ]+", "", Path(name).stem).strip()[:60] or "addon"
    to = IMPORTED / f"{stem}.gma"
    with open(path, "rb") as f:
        start = f.read(4)
    if start == b"GMAD":
        data = path.read_bytes()
    elif start == b"PK\3\4":
        data = _from_zip(path, stem)
    elif start[:1] == b"\x5d":
        try:
            with open(path, "rb") as f:
                data = _unpack(f, MOST)
        except lzma.LZMAError as e:
            raise ValueError("That addon file is damaged.") from e
    else:
        raise ValueError("Choose a .gma, .bin or .zip file. Unpack a .rar or .7z first, then zip the folder.")
    paths.write(to, data)
    addon = read_gma(to)
    if addon is None or not any(n.endswith(".mdl") for n in addon.files):
        to.unlink()
        raise ValueError("There are no Garry's Mod models in that file.")
    return addon


def _from_zip(path, stem) -> bytes:
    try:
        with zipfile.ZipFile(path) as z:
            inside = [i for i in z.infolist() if not i.is_dir()]
            if sum(i.file_size for i in inside) > MOST:
                raise ValueError("That addon is too big.")
            for i in inside:
                if i.filename.lower().endswith((".gma", ".bin")):
                    data = z.read(i)
                    data = _unpack(io.BytesIO(data), MOST) if data[:1] == b"\x5d" else data
                    if data[:4] == b"GMAD":
                        return data
            files = {}
            for i in inside:
                m = re.search(r"(?:^|/)((?:models|materials)/.+)", i.filename.replace("\\", "/"), re.I)
                if m and ".." not in m[1]:
                    files[m[1].lower()] = z.read(i)
            return gma.write(stem, files)
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError, lzma.LZMAError) as e:
        raise ValueError("That zip file can't be read. Zip the folder again without a password.") from e


class Overlay:
    """An addon's files, then the game's."""

    def __init__(self, addon: Addon, content):
        self.addon, self.content = addon, content

    def has(self, name):
        return name.lower().replace("\\", "/") in self.addon.files or self.content.has(name)

    def read(self, name):
        name = name.lower().replace("\\", "/")
        return self.addon.read(name) if name in self.addon.files else self.content.read(name)
