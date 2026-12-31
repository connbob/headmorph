"""Beards painted on the game's own characters, lifted off them and laid on another face."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

from . import raster, wear
from .geometry import similarity

# Name: (whose it is, how far it stands off the skin in cm)
STYLES = {"stubble": ("male_07", 0.0), "short": ("male_02", 0.06), "moustache": ("odessa", 0.22), "goatee": ("monk", 0.3), "full": ("eli", 0.4),
          "trimmed": ("breen", 0.3), "chin": ("cohrt", 0.16)}
SIZE = 1024
LUM = np.array([0.299, 0.587, 0.114], np.float32)


@dataclass
class Lift:
    """A beard as points on its owner's face."""

    L: np.ndarray
    tree: cKDTree
    cover: np.ndarray  # 0..1: where the beard is
    hair: np.ndarray  # 0..1: whisker rather than the skin showing between
    shade: np.ndarray  # how light or dark the whisker is beside the rest, as a power of e


@lru_cache(maxsize=8)
def lift(style: str) -> Lift:
    from . import base, scalp, texture

    key, _ = STYLES[style]
    b = base.load(key)
    L = b.lms
    rgb, P, inside = scalp._lifted(b, SIZE)
    on = inside.astype(np.float32)
    even = lambda a, s: raster.blur((a * on).astype(np.float32), s) / np.maximum(raster.blur(on, s), 0.1)
    bad, zone, skin = texture._whiskers(rgb, P, L, inside, SIZE)
    log = np.log(np.maximum(rgb, 0.02))
    d = log - np.log(np.maximum(skin, 0.02))
    lum = d @ LUM
    aside = np.abs(P[..., 0] - L[0, 0])
    lips = [61, 40, 37, 0, 267, 270, 291]
    under = np.interp(P[..., 0], *L[sorted(lips, key=lambda i: L[i, 0]), :2].T)  # the top edge of the lips, and level with their corners beyond
    if style == "goatee":  # only the thick part, not the shadow on his cheeks and neck
        bad = wear.conform_step(-0.75, -1.15, even(lum, SIZE / 110)) * zone * wear.conform_step(5.0, 3.6, aside) * wear.conform_step(-2.2, -1.2, P[..., 1] - L[152, 1])
    elif style == "moustache":
        bad = bad * wear.conform_step(-0.5, -0.1, P[..., 1] - under) * wear.conform_step(0.15, -0.25, P[..., 1] - L[2, 1]) * wear.conform_step(3.6, 3.0, aside)
    elif style == "chin":  # his is white: anything darker than his skin is a crease or a shadow
        bad = bad * wear.conform_step(-0.4, -0.12, even(lum, SIZE / 90))
        bad = bad * np.maximum(wear.conform_step(0.0, -0.8, P[..., 1] - under), wear.conform_step(3.2, 4.4, aside))
    cover = even(bad, SIZE / 190)
    cover = wear.conform_step(0.12, 0.6, cover) if style != "stubble" else np.clip(cover, 0, 1)
    cover = scalp._tidy_edge(cover, inside, 0.004) * np.clip(even(zone, SIZE / 300) * 1.5, 0, 1)
    chroma = np.linalg.norm(d - lum[..., None], axis=-1)
    hair = np.clip(np.hypot(lum, chroma) / (0.75 if style in ("stubble", "short") else 0.45), 0, 1)
    pick = inside & (cover > 0.6)
    mid, spread = (float(lum[pick].mean()), float(lum[pick].std())) if pick.sum() > 50 else (0.0, 0.3)
    if style == "stubble":
        hair = 0.62 * hair
    elif style != "short":  # thick enough that no skin shows through
        hair = np.maximum(hair, 0.7 * cover * wear.conform_step(0.4, 0.75, even(hair, SIZE / 100)))
    shade = np.clip(lum - mid, -2.2 * spread, 2.2 * spread) * min(1.0, 0.34 / max(spread, 0.05))
    if style in ("trimmed", "chin"):
        shade = np.maximum(shade, -0.35)  # creases beside the mouth
    low = L[[2, 164], 1].mean() + 4  # nothing above the ears matters
    use = inside & (P[..., 1] < low) & (P[..., 1] > L[152, 1] - 6)
    p, cover, hair, shade = P[use], cover[use], hair[use], shade[use]
    tree = cKDTree(p)
    if style == "goatee":  # one side of his is lost in a highlight, so take it from the other
        far, j = tree.query(p * [-1, 1, 1] + [L[[234, 454], 0].sum(), 0, 0], workers=4)
        take = (cover[j] > cover + 0.25) & (far < 0.3)
        cover, hair, shade = (np.where(take, a[j], a) for a in (cover, hair, shade))
    return Lift(L, tree, cover, hair, shade)


def carry(x, L, style):
    """Where points on a face with landmarks L are on the beard's owner."""
    to = lift(style).L[:468]
    s, R, t = similarity(L[:468], to)
    y = s * L[:468] @ R.T + t
    out = s * x @ R.T + t
    near = cKDTree(y).query(out)[0]
    use = near < 6
    if use.any():
        out[use] += RBFInterpolator(y, to - y, kernel="linear", smoothing=0.2, neighbors=30)(out[use]) * wear.conform_step(6, 2, near[use])[:, None]
    return out


def look(x, style):
    """(where the beard is, how much is whisker, its light and dark) at points already put through `carry`."""
    a = lift(style)
    far, i = a.tree.query(x, k=3, distance_upper_bound=1.2, workers=4)
    ok = np.isfinite(far)
    i = np.where(ok, i, 0)
    w = np.where(ok, 1 / np.maximum(far, 0.01) ** 2, 0)
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-9)
    fade = wear.conform_step(1.1, 0.5, np.where(ok[:, 0], far[:, 0], 9))
    return (a.cover[i] * w).sum(1) * fade, (a.hair[i] * w).sum(1), (a.shade[i] * w).sum(1)


def allowed(x, L):
    """0..1: how far a beard may show at points on a face with landmarks L. Not on the lips or ears, nor up into the hair."""
    ear = L[[234, 454]].mean(0)
    return ((1 - wear.lips(x, L)) * (1 - wear.conform_step(0.15, 0.5, wear._ear_zone(x, L))) * wear.conform_step(ear[1] + 1.6, ear[1] - 0.6, x[:, 1])
            * wear.conform_step(ear[2] - 1.0, ear[2] + 0.6, x[:, 2]))


def cover(x, L, style):
    """0..1 for points on a face with landmarks L: how much beard is there."""
    x = np.asarray(x, float)
    out = np.zeros(len(x))
    if style in STYLES:
        near = (x[:, 1] < L[1, 1] + 4) & (x[:, 1] > L[152, 1] - 7)
        if near.any():
            out[near] = look(carry(x[near], L, style), style)[0] * allowed(x[near], L)
    return out
