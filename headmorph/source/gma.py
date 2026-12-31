"""Write Garry's Mod .gma addon packages."""
from __future__ import annotations

import json
import struct
import time
import zlib


def write(title: str, files: dict[str, bytes], author="headmorph") -> bytes:
    desc = json.dumps({"description": "Made with headmorph", "type": "model", "tags": ["realism", "fun"]})
    s = lambda t: t.encode("utf-8") + b"\0"
    out = bytearray(b"GMAD" + struct.pack("<BQQ", 3, 0, int(time.time())) + b"\0")
    out += s(title) + s(desc) + s(author) + struct.pack("<i", 1)
    items = sorted((k.lower(), v) for k, v in files.items())
    for i, (name, data) in enumerate(items, 1):
        out += struct.pack("<I", i) + s(name) + struct.pack("<qI", len(data), zlib.crc32(data))
    out += struct.pack("<I", 0)
    for _, data in items:
        out += data
    return bytes(out + struct.pack("<I", zlib.crc32(bytes(out))))
