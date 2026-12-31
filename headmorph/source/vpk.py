"""Read-only access to Source 1 VPK archives, and discovery of installed games."""
from __future__ import annotations

import os
import struct
import sys
from functools import lru_cache
from pathlib import Path


class Vpk:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.entries: dict[str, tuple[int, int, int, bytes]] = {}
        d = self.path.read_bytes()
        sig, version, tree = struct.unpack_from("<III", d, 0)
        if sig != 0x55AA1234:
            raise ValueError(f"{path} is not a VPK directory")
        self._data_start = (12 if version == 1 else 28) + tree
        o = 12 if version == 1 else 28

        def cstr():
            nonlocal o
            e = d.index(b"\0", o)
            s = d[o:e].decode("latin1")
            o = e + 1
            return s

        while ext := cstr():
            while folder := cstr():
                while name := cstr():
                    _crc, npre, arc, off, length, _t = struct.unpack_from("<IHHIIH", d, o)
                    o += 18
                    pre = d[o : o + npre]
                    o += npre
                    p = f"{name}.{ext}" if folder == " " else f"{folder}/{name}.{ext}"
                    self.entries[p.lower()] = (arc, off, length, pre)

    def read(self, name: str) -> bytes:
        arc, off, length, pre = self.entries[name]
        if not length:
            return pre
        if arc == 0x7FFF:
            p, off = self.path, off + self._data_start
        else:
            p = self.path.with_name(self.path.name.replace("_dir.vpk", f"_{arc:03d}.vpk"))
        with open(p, "rb") as f:
            f.seek(off)
            return pre + f.read(length)


class GameContent:
    """Ordered search path over VPKs: the first archive holding a file wins, as in-engine."""

    def __init__(self, vpks: list[Path]):
        self.vpks = [Vpk(p) for p in vpks]

    def has(self, name: str) -> bool:
        return any(name.lower() in v.entries for v in self.vpks)

    def read(self, name: str) -> bytes:
        name = name.lower().replace("\\", "/")
        for v in self.vpks:
            if name in v.entries:
                return v.read(name)
        raise FileNotFoundError(name)


# Relative to steamapps/common. GMod's own overrides come first, matching its mount order.
_VPKS = [
    "GarrysMod/garrysmod/garrysmod_dir.vpk",
    "GarrysMod/sourceengine/content_hl2_dir.vpk",
    "GarrysMod/sourceengine/hl2_misc_dir.vpk",
    "GarrysMod/sourceengine/hl2_textures_dir.vpk",
    "Half-Life 2/ep2/ep2_pak_dir.vpk",
    "Half-Life 2/hl2/hl2_misc_dir.vpk",
    "Half-Life 2/hl2/hl2_textures_dir.vpk",
]


def steam_common_dirs() -> list[Path]:
    if env := os.environ.get("HEADMORPH_STEAM_COMMON"):
        return [Path(env)]
    home = Path.home()
    if sys.platform == "darwin":
        roots = [home / "Library/Application Support/Steam"]
    elif sys.platform == "win32":
        roots = [Path(r"C:\Program Files (x86)\Steam"), Path(r"C:\Program Files\Steam")]
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as k:
                roots.insert(0, Path(winreg.QueryValueEx(k, "SteamPath")[0]))
        except OSError:
            pass
    else:
        roots = [home / ".steam/steam", home / ".local/share/Steam"]
    out: list[Path] = []
    for r in roots:
        libs = [r]
        vdf = r / "steamapps/libraryfolders.vdf"
        if vdf.exists():
            for line in vdf.read_text(errors="ignore").splitlines():
                parts = line.split('"')
                if len(parts) >= 5 and parts[1] == "path":
                    libs.append(Path(parts[3].replace("\\\\", "\\")))
        for lib in libs:
            c = lib / "steamapps/common"
            if c.is_dir() and c.resolve() not in [x.resolve() for x in out]:
                out.append(c)
    return out


@lru_cache(maxsize=1)
def find_content() -> GameContent:
    found = [c / v for v in _VPKS for c in steam_common_dirs() if (c / v).exists()]
    names = {p.name for p in found}
    if not {"garrysmod_dir.vpk", "hl2_misc_dir.vpk", "hl2_textures_dir.vpk"} <= names:
        raise FileNotFoundError(
            "Could not find Garry's Mod. Install it through Steam and run it once, or set "
            "HEADMORPH_STEAM_COMMON to your steamapps/common folder."
        )
    return GameContent(found)


def set_game_folder(folder: str | Path | None) -> None:
    """Use a hand-picked folder: the GarrysMod folder itself, or anything just above or inside it."""
    find_content.cache_clear()
    os.environ.pop("HEADMORPH_STEAM_COMMON", None)
    if not folder:
        return
    p = Path(folder)
    for c in (p, *p.parents[:3], p / "common", p / "steamapps/common"):
        if (c / "GarrysMod/garrysmod/garrysmod_dir.vpk").exists():
            os.environ["HEADMORPH_STEAM_COMMON"] = str(c)
            return
    raise FileNotFoundError("Garry's Mod isn't in that folder. Pick the folder named GarrysMod.")


def gmod_addons_dir() -> Path | None:
    for c in steam_common_dirs():
        if (p := c / "GarrysMod/garrysmod/addons").is_dir():
            return p
    return None
