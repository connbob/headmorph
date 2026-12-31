"""VTF textures. Block compression is delegated to Pillow by wrapping data in a DDS header."""
from __future__ import annotations

import io
import struct

import numpy as np
from PIL import Image

_FMT = {0: ("RGBA", 4), 1: ("ABGR", 4), 2: ("RGB", 3), 3: ("BGR", 3), 12: ("BGRA", 4), 16: ("BGRX", 4),
        13: ("DXT1", 0), 14: ("DXT3", 0), 15: ("DXT5", 0), 20: ("DXT1", 0), 5: ("I", 1), 6: ("IA", 2), 8: ("A", 1), 11: ("ARGB", 4),
        4: ("rgb565", 2), 17: ("bgr565", 2), 18: ("bgr5551", 2), 19: ("bgr4444", 2), 21: ("bgr5551", 2)}


def _size(fmt, w, h):
    name, bpp = _FMT[fmt]
    if bpp:
        return w * h * bpp
    return max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * (8 if name == "DXT1" else 16)


def _dds(fourcc: bytes, w, h, data) -> bytes:
    pf = struct.pack("<II4s5I", 32, 4, fourcc, 0, 0, 0, 0, 0)
    return (b"DDS " + struct.pack("<7I44x", 124, 0x81007, h, w, len(data), 0, 0) + pf
            + struct.pack("<5I", 0x1000, 0, 0, 0, 0) + data)


def read(data: bytes) -> Image.Image:
    """Decode the largest mip of frame 0 to RGBA."""
    if data[:4] != b"VTF\0":
        raise ValueError("not a VTF")
    minor, hsize = struct.unpack_from("<II", data, 8)
    w, h = struct.unpack_from("<HH", data, 16)
    fmt = struct.unpack_from("<i", data, 52)[0]
    if fmt not in _FMT:
        raise ValueError(f"unsupported VTF format {fmt}")
    n = _size(fmt, w, h)
    # Largest mip of the last frame ends the file; single-frame textures are all we read.
    raw = data[len(data) - n :]
    name, bpp = _FMT[fmt]
    if not bpp:
        return Image.open(io.BytesIO(_dds(name.encode(), w, h, raw))).convert("RGBA")
    if name.islower():  # colours packed into 16 bits, the first in the lowest
        v = np.frombuffer(raw, "<u2").reshape(h, w)
        c, at = [], 0
        for bits in map(int, name[3:]):
            c.append(((v >> at) & (2**bits - 1)) * 255 // (2**bits - 1))
            at += bits
        c = [*(c[:3] if name.startswith("rgb") else c[2::-1]), c[3] if len(c) > 3 and fmt != 18 else np.full_like(c[0], 255)]
        return Image.fromarray(np.stack(c, -1).astype("u1"))
    a = np.frombuffer(raw, "u1").reshape(h, w, bpp)
    if name == "A":
        return Image.fromarray(np.dstack([np.zeros((h, w, 3), "u1"), a]))
    order = {"RGBA": [0, 1, 2, 3], "ABGR": [3, 2, 1, 0], "BGRA": [2, 1, 0, 3], "RGB": [0, 1, 2], "BGR": [2, 1, 0],
             "BGRX": [2, 1, 0], "ARGB": [1, 2, 3, 0], "I": [0, 0, 0], "IA": [0, 0, 0, 1]}[name]
    return Image.fromarray(a[..., order].copy()).convert("RGBA")


def resize(img: Image.Image, size, method=Image.BOX) -> Image.Image:
    """Resize channels independently. Source alpha is often a shine or tint mask rather than
    opacity, and Pillow's premultiplied RGBA resize would erase the colour beneath it."""
    if img.mode != "RGBA":
        return img.resize(size, method)
    return Image.merge("RGBA", [c.resize(size, method) for c in img.split()])


def _dxt(img: Image.Image, name: str) -> bytes:
    w, h = img.size
    pw, ph = max(4, w), max(4, h)
    if (pw, ph) != (w, h):
        img = img.resize((pw, ph), Image.NEAREST)
    b = io.BytesIO()
    img.save(b, "DDS", pixel_format=name)
    n = max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * (8 if name == "DXT1" else 16)
    out = b.getvalue()[128:]
    assert len(out) == n, (len(out), n)
    return out


def write(img: Image.Image, clamp=False, normal=False) -> bytes:
    """Encode a power-of-two image as VTF 7.2 with mips: DXT5 if it has alpha, else DXT1.

    `clamp` stops the texture repeating; the eye shader needs it or irises tile over the eyeball.
    """
    w, h = img.size
    if w & (w - 1) or h & (h - 1):
        raise ValueError("VTF textures must be power-of-two sized")
    alpha = img.mode == "RGBA"
    img = img if alpha else img.convert("RGB")
    fmt, name = (15, "DXT5") if alpha else (13, "DXT1")
    mips, m = [], img
    while True:
        mips.append(_dxt(m, name))
        if m.size == (1, 1):
            break
        m = resize(m, (max(1, m.width // 2), max(1, m.height // 2)))
    flags = (0x2000 if alpha else 0) | (0x20C if clamp else 0) | (0x80 if normal else 0)  # alpha | no-LOD, clamp S and T | normal map
    refl = (np.asarray(img.convert("RGB"), "f4") / 255).mean((0, 1)) ** 2.2
    lo = img.convert("RGB").resize((16, 16), Image.BOX)
    head = struct.pack("<4sIIIHHIHH4x3f4xfiBiBBH", b"VTF\0", 7, 2, 80, w, h, flags, 1, 0, *refl, 1.0,
                       fmt, len(mips), 13, 16, 16, 1)
    return head.ljust(80, b"\0") + _dxt(lo, "DXT1") + b"".join(reversed(mips))
