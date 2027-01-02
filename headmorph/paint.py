"""Paint on the skin: scars, makeup, tattoos and so on, as see-through pictures laid over the finished textures.

There is one for the face, in its own head's layout, and one for the smooth scalp, whose layout is the same on every head. The textures the
head is worked out from never include paint, so it can't change the skin colour of the neck or hands.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

from . import raster, texture

PARTS = ("face", "scalp")
SIZE = 1024


def read(data: bytes) -> np.ndarray | None:
    """SIZE x SIZE x 4 bytes, or None if nothing is painted. Raises ValueError."""
    try:
        im = Image.open(io.BytesIO(data))
        if im.width * im.height > 4096 * 4096:
            raise ValueError
        im = im.convert("RGBA")
    except Exception as e:
        raise ValueError("That paint could not be read.") from e
    a = np.asarray(im if im.size == (SIZE, SIZE) else _fit(im, SIZE, SIZE))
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
    c = layer[ia >= 0][close].astype(np.float32)
    c[:, :3] *= c[:, 3:] / 255
    d, i = cKDTree(x[close]).query(Pb[want], k=4, distance_upper_bound=0.8)
    w = np.where(np.isfinite(d), 1 / np.maximum(d, 0.01) ** 2, 0)
    got = (np.r_[c, np.zeros((1, 4), np.float32)][i] * w[..., None]).sum(1) / np.maximum(w.sum(1), 1e-9)[:, None]
    got[:, :3] = np.where(got[:, 3:] > 0.5, got[:, :3] * 255 / np.maximum(got[:, 3:], 0.5), 0)
    out[want] = np.clip(got + 0.5, 0, 255).astype("u1")
    return spread(out, ib >= 0) if out[..., 3].any() else None


def spread(a: np.ndarray, inside: np.ndarray, px=3) -> np.ndarray:
    """Carry paint a little past the edges of the layout, so no line of bare skin shows where two of them meet."""
    from scipy.ndimage import distance_transform_edt

    d, (y, x) = distance_transform_edt(~inside, return_indices=True)
    out = a.copy()
    m = (d > 0) & (d <= px)
    out[m] = a[y[m], x[m]]
    return out
