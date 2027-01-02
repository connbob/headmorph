"""Paint on the skin and clothes: scars, makeup, tattoos and so on, as see-through pictures laid over the finished textures.

There is one for the face, in its own head's layout, one for the smooth scalp and one for the neck under a collar, whose layouts are the same on
every head, and one for each texture of each body and outfit, see `body_part`. The textures the head is worked out from never include paint, so
it can't change the skin colour of the neck or hands.
"""
from __future__ import annotations

import hashlib
import io
import re

import numpy as np
from PIL import Image

from . import raster, texture

PARTS = ("face", "scalp")
SIZE = 1024
CLOTHES, NECK = 2048, 512  # game sheets cover a whole person, so they need more
MOST = 60  # painted sets of clothes one head can keep
_BODY = re.compile(r"body_[a-z0-9_]{1,72}")


def known(part: str) -> bool:
    return part in PARTS or part == "neck" or bool(_BODY.fullmatch(part))


def size_of(part: str) -> int:
    return CLOTHES if part.startswith("body_") else NECK if part == "neck" else SIZE


def body_part(b, i) -> str:
    """Which paint goes on body mesh i of game model b. The player and NPC versions of an outfit are laid out alike, so they share it."""
    if i not in b.textures:
        return ""
    if m := re.search(r"/(group0\dm?)/((fe)?male)_(\d\d)$", "" if b.path.startswith("addon/") else b.path):
        # Every man's sheet has all the men's clothes of that outfit side by side. Two rebels use the same parts of it for other things.
        odd = f"_{m[4]}" if m[1] == "group03" and (m[2], m[4]) in (("male", "05"), ("female", "02")) else ""
        return f"body_{m[2]}_{m[1]}{odd}"
    name = (b.path if b.path.startswith("addon/") else b.path.rsplit("/", 1)[1]) + "_" + b.material(b.mdl.meshes[i])
    plain = re.sub(r"[^a-z0-9]+", "_", name.lower())
    return f"body_{plain}" if len(plain) < 60 and plain == name.lower().replace("/", "_") else f"body_{plain[:56]}_{hashlib.sha1(name.encode()).hexdigest()[:8]}"


class Layers(dict):
    """{part: paint}. Clothes stay compressed until `get` is asked for them, as there can be many and they are large."""

    def get(self, part, default=None):
        a = super().get(part, default)
        return read(a, size_of(part)) if isinstance(a, bytes) else a

    def put(self, part, layer: np.ndarray):
        self[part] = write(layer) if part.startswith("body_") else layer

    def files(self) -> dict[str, bytes]:
        return {k: v if isinstance(v, bytes) else write(v) for k, v in self.items()}


_twice: dict = {}


def twice(b, i, tris, n=384) -> np.ndarray:
    """For each triangle of body mesh i: 0, or 1 if the game puts the same bit of texture on the other side of the body, or 2 if somewhere else."""
    key = b.path, i, len(tris)
    if key in _twice:
        return _twice[key]
    uv, p = b.mdl.verts["uv"][tris].astype(float), b.pos[tris]
    uv -= np.floor(uv.mean(1, keepdims=True))
    flat, order = uv.reshape(-1, 2) * n, np.arange(3 * len(tris)).reshape(-1, 3)
    span = []  # the lowest and highest place on the body each texel is used for
    for axis in range(3):
        x = p[..., axis].reshape(-1)
        lo, hi = (raster.rasterize(np.c_[flat, s * x], order, n, n)[2] * s for s in (1, -1))
        span.append((np.where(np.isfinite(lo), lo, 0), np.where(np.isfinite(hi), hi, 0)))
    gap = [hi - lo for lo, hi in span]
    kind = np.where(np.max(gap, 0) < 5, 0, np.where((span[0][0] < -1.5) & (span[0][1] > 1.5) & (gap[1] < 5) & (gap[2] < 5), 1, 2))
    k = np.array([(a, c) for a in (0.1, 0.33, 0.6) for c in (0.1, 0.33, 0.6) if a + c < 0.95])
    at = np.clip(np.einsum("ij,tjk->tik", np.c_[1 - k.sum(1), k], uv) * n, 0, n - 1).astype(int)
    got = kind[at[..., 1], at[..., 0]]
    most = np.where((got == 1).sum(1) >= (got == 2).sum(1), 1, 2)
    _twice[key] = np.where((got > 0).mean(1) > 0.3, most, 0).astype(np.uint8)
    return _twice[key]


def read(data: bytes, size=SIZE) -> np.ndarray | None:
    """size x size x 4 bytes, or None if nothing is painted. Raises ValueError."""
    try:
        im = Image.open(io.BytesIO(data))
        if im.width * im.height > 4096 * 4096:
            raise ValueError
        im = im.convert("RGBA")
    except Exception as e:
        raise ValueError("That paint could not be read.") from e
    a = np.asarray(im if im.size == (size, size) else _fit(im, size, size))
    return a if a[..., 3].any() else None


def write(a: np.ndarray) -> bytes:
    b = io.BytesIO()
    Image.fromarray(a, "RGBA").save(b, "PNG", compress_level=3)
    return b.getvalue()


def _fit(im: Image.Image, w, h) -> Image.Image:
    """Resized without the colour of empty places leaking in. Pillow weighs colours by their alpha in this mode."""
    return im.convert("RGBa").resize((w, h), Image.BILINEAR).convert("RGBA")


def over(tex: np.ndarray, layer: np.ndarray | None) -> np.ndarray:
    """A texture, 0 to 1, with paint on top."""
    if layer is None:
        return tex
    h, w = tex.shape[:2]
    a = layer if layer.shape[:2] == (h, w) else np.asarray(_fit(Image.fromarray(layer, "RGBA"), w, h))
    a = a.astype(np.float32) / 255
    out = tex.copy()
    out[..., :3] += (a[..., :3] - out[..., :3]) * a[..., 3:]
    return out


def on_clothes(tex: np.ndarray, layer: np.ndarray, tinted: bool, most: int) -> np.ndarray:
    """A body texture as exported, with paint on top, enlarged to `most` so that fine marks stay sharp.
    tinted: its alpha says where the game dyes it in the player's own colour, which must not reach the paint."""
    import cv2

    h, w = tex.shape[:2]
    if (k := most / max(h, w)) > 1:
        tex = np.clip(cv2.resize(tex.astype(np.float32), (round(w * k), round(h * k)), interpolation=cv2.INTER_CUBIC), 0, 1)
    out = over(tex, layer)
    if tinted and tex.shape[2] > 3:
        h, w = tex.shape[:2]
        bare = 1 - np.asarray(_fit(Image.fromarray(layer, "RGBA"), w, h))[..., 3].astype(np.float32) / 255
        out[..., 3] *= bare * np.minimum(tex[..., :3].mean(-1) / np.maximum(out[..., :3].mean(-1), 1e-3), 1 / np.maximum(bare, 1e-3))
    return np.clip(out, 0, 1)


def carry(layer: np.ndarray, a, b) -> np.ndarray | None:
    """Face paint from base head `a`, moved to the same places on base head `b`."""
    from scipy.interpolate import RBFInterpolator
    from scipy.spatial import cKDTree

    from .geometry import similarity

    (ia, ca), (ib, cb) = (texture.uv_layout(x, x.face, SIZE) for x in (a, b))
    Pa = raster.interpolate(ia, ca, a.face.tris, a.pos)
    La, Lb = a.lms[:468], b.lms[:468]
    s, R, t = similarity(Lb, La)
    near = lambda x: s * x @ R.T + t
    bend = RBFInterpolator(near(Lb), La - near(Lb), neighbors=48, smoothing=0.01)
    ids = np.unique(b.face.tris)
    moved = np.zeros((len(b.pos), 3))
    q = near(b.pos[ids])
    off = np.maximum(cKDTree(near(Lb)).query(q)[0] - 3, 0)  # landmarks say nothing about the back of the head
    moved[ids] = q + bend(q) * np.exp(-((off / 4) ** 2))[:, None]
    Pb = raster.interpolate(ib, cb, b.face.tris, moved)
    there = (layer[..., 3] > 0) & (ia >= 0)
    if not there.any():
        return None
    x, out = Pa[ia >= 0], np.zeros_like(layer)
    lo, hi = Pa[there].min(0) - 0.5, Pa[there].max(0) + 0.5
    want = (ib >= 0) & ((Pb > lo) & (Pb < hi)).all(-1)
    close = ((x > lo - 0.5) & (x < hi + 0.5)).all(1)
    if not want.any():
        return None
    out[want] = _beside(x[close], layer[ia >= 0][close], Pb[want], 0.8)
    return spread(out, ib >= 0) if out[..., 3].any() else None


def _beside(x, colours, at, reach) -> np.ndarray:
    """The colour of the points x nearest to each place, with nothing where there are none within reach, in cm."""
    from scipy.spatial import cKDTree

    c = colours.astype(np.float32)
    c[:, :3] *= c[:, 3:] / 255
    d, i = cKDTree(x).query(at, k=4, distance_upper_bound=reach)
    w = np.where(np.isfinite(d), 1 / np.maximum(d, 0.01) ** 2, 0)
    got = (np.r_[c, np.zeros((1, 4), np.float32)][i] * w[..., None]).sum(1) / np.maximum(w.sum(1), 1e-9)[:, None]
    got[:, :3] = np.where(got[:, 3:] > 0.5, got[:, :3] * 255 / np.maximum(got[:, 3:], 0.5), 0)
    return np.clip(got + 0.5, 0, 255).astype("u1")


def across(layer: np.ndarray, a, b, size: int, reach: float) -> np.ndarray | None:
    """Paint from one surface to another that lies in almost the same place. a, b: (positions in cm, uv, triangles) of each.
    The left and right are done apart, as they often share a bit of texture."""
    layer = np.asarray(_fit(Image.fromarray(layer, "RGBA"), size, size))  # no finer than where it is going

    def half(p, uv, t, right):
        t = t[(p[t][..., 0].mean(1) > 0) == right]
        ids, bary, _ = raster.rasterize(np.c_[(uv % 1) * size, np.zeros(len(uv))], t, size, size)
        on = np.flatnonzero(ids.ravel() >= 0)
        return on, np.einsum("nk,nkc->nc", bary.reshape(-1, 3)[on], p[t[ids.ravel()[on]]])

    from_, out, inside = layer.reshape(-1, 4), np.zeros((size * size, 4), "u1"), np.zeros(size * size, bool)
    for right in (False, True):
        (ia, Pa), (ib, Pb) = half(*a, right), half(*b, right)
        inside[ib] = True
        there = from_[ia, 3] > 0
        if not there.any():
            continue
        lo, hi = Pa[there].min(0) - reach, Pa[there].max(0) + reach
        near, want = (((p > lo) & (p < hi)).all(1) for p in (Pa, Pb))
        if want.any():
            got, had = _beside(Pa[near], from_[ia[near]], Pb[want], reach), out[ib[want]]
            out[ib[want]] = np.where(got[:, 3:] > had[:, 3:], got, had)
    out, inside = out.reshape(size, size, 4), inside.reshape(size, size)
    return spread(out, inside) if out[..., 3].any() else None


def spread(a: np.ndarray, inside: np.ndarray, px=3) -> np.ndarray:
    """Carry paint a little past the edges of the layout, so no line of bare skin shows where two of them meet."""
    from scipy.ndimage import distance_transform_edt

    d, (y, x) = distance_transform_edt(~inside, return_indices=True)
    out = a.copy()
    m = (d > 0) & (d <= px)
    out[m] = a[y[m], x[m]]
    return out
