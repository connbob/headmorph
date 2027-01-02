"""Makeup as a setting of the head: worked out from each base head's own features, so it stays on them whatever the shape.

Every kind is a soft-edged area in the base head's texture layout and a colour. It is laid over the finished face like real makeup, so
pores and creases show through. Free paint goes on top, and nothing else is worked out from a made-up face.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree

from . import raster, wear
from .morph import lid_edges
from .wear import conform_step as step

SIZE = 1024
LUM = np.array([0.299, 0.587, 0.114], np.float32)
# In the order they go on. Kind: label, {style: label}, colours to choose from, how much of it at most.
KINDS = {
    "foundation": ("Foundation", {"sheer": "Sheer", "full": "Full cover"}, ["#f3ddd0", "#e0b798", "#c79272", "#a06c4b", "#70452f", "#46291c"], 0.85),
    "contour": ("Contour", {"soft": "Soft", "cheeks": "Cheekbones", "nose": "Nose", "all": "Whole face"},
                ["#7a5240", "#64402f", "#4a2d22", "#33201a", "#6b5a58", "#8a6a50"], 0.6),
    "blush": ("Blush", {"cheeks": "Cheeks", "high": "High", "nose": "Across the nose", "round": "Round"},
              ["#c96a6a", "#d4808a", "#c65a4a", "#b8456a", "#e08a68", "#8a3a4a"], 0.62),
    "highlight": ("Highlight", {"cheeks": "Cheekbones", "nose": "Nose", "all": "Whole face"}, ["#e8cdb4", "#ead8c8", "#e0b98a", "#d9a59a", "#cfd3e0", "#b98a5e"], 0.5),
    "shadow": ("Eye shadow", {"soft": "Soft", "lid": "Lids only", "smoky": "Smoky", "crease": "Crease", "winged": "Winged", "full": "Up to the brow"},
               ["#8a6a58", "#5a3d36", "#2a2526", "#9a6a7a", "#5d4a7a", "#3f6f92", "#3f7a66", "#b08a3a", "#b04a3a", "#c98aa8", "#8f949c", "#e2d6cc"], 0.82),
    "liner": ("Eyeliner", {"thin": "Thin", "thick": "Thick", "winged": "Winged", "cat": "Long wing", "under": "Under the eye", "round": "All round", "smudged": "Smudged"},
              ["#151213", "#3a2620", "#2a3350", "#1f4a44", "#5a2440", "#e6e2dc"], 0.95),
    "brows": ("Eyebrows", {"tint": "Tint", "fill": "Filled in", "bold": "Bold"}, ["#1a1514", "#38261e", "#5c4030", "#8a6a48", "#7a3f28", "#8c8a88"], 0.9),
    "lips": ("Lips", {"natural": "Natural", "full": "Full", "lined": "Lined", "ombre": "Ombre", "glossy": "Glossy", "stain": "Smudged"},
             ["#b5686a", "#c98a7c", "#a3232f", "#c22a3a", "#7c1f33", "#c9536b", "#8a4a42", "#6d3b56", "#d4705a", "#2a1a20", "#5a2f26", "#4a5f8f"], 0.92),
}
LOOKS = {  # one click each: {kind: (style, colour, strength)}
    "Natural": dict(foundation=("sheer", None, 0.5), blush=("cheeks", "#d4808a", 0.35), shadow=("soft", "#8a6a58", 0.35), liner=("thin", "#3a2620", 0.55),
                    brows=("tint", "#38261e", 0.35), lips=("natural", "#b5686a", 0.55)),
    "Fresh": dict(foundation=("sheer", None, 0.6), blush=("nose", "#c65a4a", 0.35), highlight=("cheeks", "#e8cdb4", 0.4), lips=("natural", "#c98a7c", 0.35)),
    "Tidy": dict(foundation=("sheer", None, 0.75), contour=("soft", "#64402f", 0.3), brows=("fill", "#38261e", 0.35)),
    "Sculpted": dict(foundation=("sheer", None, 0.6), contour=("all", "#4a2d22", 0.6), highlight=("all", "#e8cdb4", 0.45), brows=("fill", "#1a1514", 0.5),
                     lips=("natural", "#8a4a42", 0.3)),
    "Evening": dict(foundation=("full", None, 0.5), contour=("cheeks", "#64402f", 0.45), blush=("high", "#c96a6a", 0.3), highlight=("cheeks", "#e8cdb4", 0.5),
                    shadow=("smoky", "#5a3d36", 0.75), liner=("winged", "#151213", 0.9), brows=("fill", "#38261e", 0.5), lips=("full", "#a3232f", 0.85)),
    "Red lips": dict(foundation=("full", None, 0.5), blush=("cheeks", "#c96a6a", 0.25), shadow=("soft", "#c9a58e", 0.4), liner=("cat", "#151213", 0.95),
                     brows=("fill", "#38261e", 0.5), lips=("lined", "#c22a3a", 0.95)),
    "Goth": dict(foundation=("full", "#eee2dc", 0.6), contour=("cheeks", "#6b5a58", 0.5), shadow=("smoky", "#2a2526", 0.9), liner=("round", "#151213", 1.0),
                 brows=("fill", "#1a1514", 0.8), lips=("lined", "#2a1a20", 0.95)),
    "Rocker": dict(shadow=("lid", "#2a2526", 0.45), liner=("smudged", "#151213", 0.85)),
    "Disco": dict(blush=("high", "#b8456a", 0.75), highlight=("cheeks", "#ead8c8", 0.6), shadow=("full", "#3f6f92", 0.8), liner=("thick", "#2a3350", 0.9),
                  lips=("glossy", "#c9536b", 0.8)),
    "Doll": dict(foundation=("full", "#f3ddd0", 0.4), blush=("round", "#d4808a", 0.8), shadow=("lid", "#c98aa8", 0.7), liner=("thick", "#3a2620", 0.8),
                 lips=("ombre", "#c9536b", 0.9)),
    "Pastel": dict(foundation=("sheer", None, 0.5), blush=("nose", "#d4808a", 0.45), highlight=("all", "#ead8c8", 0.5), shadow=("full", "#9a86c4", 0.6),
                   liner=("thin", "#5a2440", 0.7), lips=("glossy", "#c98a7c", 0.7)),
    "Sunset": dict(foundation=("sheer", None, 0.6), contour=("cheeks", "#7a5240", 0.4), blush=("high", "#c65a4a", 0.45), shadow=("winged", "#b5562c", 0.8),
                   liner=("winged", "#3a2620", 0.9), brows=("fill", "#38261e", 0.45), lips=("full", "#d4705a", 0.7)),
}


def rgb(h: str):
    return tuple(int(h[i : i + 2], 16) / 255 for i in (1, 3, 5))


def choices() -> dict:
    """What the page offers."""
    return dict(kinds={k: dict(label=l, styles=s, colours=c) for k, (l, s, c, _) in KINDS.items()},
                looks={n: {k: dict(style=s, colour=c and rgb(c), strength=v) for k, (s, c, v) in look.items()} for n, look in LOOKS.items()})


def tidy(worn: dict) -> dict:
    """Only what can be put on, in the order it goes on. Heads made by another version may ask for something else."""
    out = {}
    for k, (_, styles, colours, _) in KINDS.items():
        if k in worn and worn[k]["strength"] > 0:
            w = worn[k]
            out[k] = dict(style=w["style"] if w["style"] in styles else next(iter(styles)), strength=w["strength"],
                          colour=w["colour"] or (None if k == "foundation" else rgb(colours[0])))
    return out


# -- where each goes ------------------------------------------------------------------------------
@lru_cache(maxsize=2)
def _place(key, tag):
    """(the point on the stock head under every texel, which texels are in use, base head)."""
    from . import base, texture

    b = base.load(key)
    ids, bary = texture.uv_layout(b, b.face, SIZE)
    return raster.interpolate(ids, bary, b.face.tris, b.pos), ids >= 0, b


def _along(x, L, paths, reach):
    """1 on lines through landmarks, given for the right side of the face, falling to nothing at `reach` cm."""
    pts = []
    for ids in paths:
        p = L[list(ids)]
        k = np.linspace(0, len(p) - 1, 24)
        p = np.stack([np.interp(k, np.arange(len(p)), p[:, i]) for i in range(3)], -1)
        pts += [p, _mirrored(p, L)]
    d = cKDTree(np.concatenate(pts)).query(x, distance_upper_bound=reach)[0]
    return np.exp(-((np.minimum(d, reach) / (0.55 * reach)) ** 2)) * step(reach, 0.75 * reach, np.minimum(d, reach))


def _mirrored(p, L):
    middle = L[[10, 152, 168, 4], 0].mean()
    return np.c_[2 * middle - p[:, 0], p[:, 1:]]


def _depth(x, ring, far=3.0):
    """How far inside a closed outline each point is, seen from the front, in cm. Negative outside it."""
    a, b = ring[:, :2], np.roll(ring[:, :2], -1, 0)
    out = np.full(len(x), -far)
    on = np.flatnonzero(((x[:, :2] > a.min(0) - far) & (x[:, :2] < a.max(0) + far)).all(1) & (x[:, 2] > ring[:, 2].min() - 1.5))
    for some in np.array_split(on, len(on) // 20000 + 1):
        p, e = x[some, None, :2], b - a
        t = np.clip(((p - a) * e).sum(-1) / np.maximum((e**2).sum(-1), 1e-9), 0, 1)
        d = np.linalg.norm(p - a - t[..., None] * e, axis=-1).min(1)
        cross = ((a[:, 1] > p[..., 1]) != (b[:, 1] > p[..., 1])) & (p[..., 0] < a[:, 0] + (p[..., 1] - a[:, 1]) * e[:, 0] / np.where(np.abs(e[:, 1]) < 1e-9, 1e-9, e[:, 1]))
        out[some] = np.where(cross.sum(1) % 2 == 1, d, -d)
    return out


_BROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46], [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
_EYE = {  # inner corner, along the top to the outer corner; the same along the bottom; the underside of the brow
    -1: ([133, 173, 157, 158, 159, 160, 161, 246, 33], [133, 155, 154, 153, 145, 144, 163, 7, 33], [55, 65, 52, 53, 46]),
    1: ([362, 398, 384, 385, 386, 387, 388, 466, 263], [362, 382, 381, 380, 374, 373, 390, 249, 263], [285, 295, 282, 283, 276])}


_EYES = [i for side in _EYE.values() for line in side for i in line]


class _Lids:
    """One eye as a flat map: t runs from 0 at the inner corner to 1 at the outer one and on towards the temple."""

    def __init__(self, x, b, side):
        from . import base

        L = b.lms
        top, low, brow = (L[i] for i in _EYE[side])
        edge = None
        eye = min(b.mdl.eyeballs, key=lambda e: np.linalg.norm(base.to_face(e.world, b.origin) - top.mean(0)), default=None)
        if eye is not None:  # where the lids really end, which the landmarks only come near
            e = lid_edges(b, base.to_face(eye.world, b.origin), eye.radius * base.UNIT)
            edge = b.pos[e].reshape(-1, 3) if len(e) > 8 else None
        if edge is not None and np.ptp(edge[:, 0]) > 0.6 * np.ptp(top[:, 0]):
            i, o = edge[(edge[:, 0] * side).argmin()], edge[(edge[:, 0] * side).argmax()]
            line = i[1] + (o[1] - i[1]) * (edge[:, 0] - i[0]) / (o[0] - i[0])
            top, low = (np.concatenate([[i], edge[m], [o]]) for m in (edge[:, 1] > line + 0.02, edge[:, 1] < line - 0.02))
        else:
            i, o = top[0], top[-1]
        self.wide = w = abs(o[0] - i[0])
        past = np.maximum((x[:, 0] - o[0]) * side, 0)
        self.t = t = ((x[:, 0] - i[0]) * side - past + np.hypot(past, np.minimum(x[:, 2] - o[2], 0) * (past > 0))) / w
        q = np.linspace(0, 1, 25)

        def curve(p):
            k = (p[:, 0] - i[0]) * side / w
            a = np.argsort(k)
            y = np.interp(q, k[a], p[a, 1])
            return np.r_[y[0], (y[:-2] + 2 * y[1:-1] + y[2:]) / 4, y[-1]]

        up, down = np.interp(t, q, curve(top)), np.interp(t, q, curve(low))
        self.y = (x[:, 1] - o[1]) / w
        self.over, self.under = (x[:, 1] - up) / w, (down - x[:, 1]) / w  # in eye widths, above the upper lid's edge and below the lower one's
        self.upper = step(-0.03, 0.03, (x[:, 1] - (up + down) / 2) / w)
        k = (brow[:, 0] - i[0]) * side / w
        a = np.argsort(k)
        self.high = np.clip((x[:, 1] - up) / np.maximum(np.interp(t, k[a], brow[a, 1]) - up, 0.3), -1, 2)  # 1 at the brow
        front = (x[:, 2] > o[2] - 2.0) & (x[:, 0] * side > -0.5) & (np.abs(x[:, 1] - i[1]) < 2.2 * w) & (t > -0.5) & (t < 2.2)
        self.front = front.astype(float)

    def line(self, width, grow=0.5, soft=0.022):
        """Along the lashes of the upper lid, thicker towards the outer corner."""
        w = width * (1 - grow + 2 * grow * np.clip(self.t, 0, 1))
        return step(w + soft, w - soft, self.over) * self.upper * step(-0.04, 0.06, self.t) * step(1.06, 0.98, self.t) * self.front

    def lower(self, width, start=0.0, soft=0.022):
        return step(width + soft, width - soft, self.under) * (1 - self.upper) * step(start - 0.02, start + 0.12, self.t) * step(1.06, 0.98, self.t) * self.front

    def wing(self, out, up, width, soft=0.022):
        """A stroke tapering from the outer corner to (out, up), in eye widths."""
        a, e = np.array([0.9, 0.035]), np.array([1 + out, up])
        p = np.stack([self.t, self.y], -1) - a
        k = np.clip(p @ (e - a) / ((e - a) ** 2).sum(), 0, 1)
        d = np.linalg.norm(p - k[:, None] * (e - a), axis=1)
        w = width * (1 - 0.85 * k)
        return step(w + soft, w - soft, d) * step(-0.05, 0.02, self.over + 0.3 * (self.t > 1)) * self.front


def _shadow(e, style):
    t, h = e.t, e.high
    ends = lambda a, b, c, d: step(a, b, t) * step(d, c, t)
    top = lambda a, b: step(b, a, h) * e.upper * e.front
    under = lambda d: step(d, 0.02, e.under) * (1 - e.upper) * ends(0.15, 0.5, 1.0, 1.25) * e.front
    if style == "lid":
        return top(0.28, 0.5) * ends(-0.08, 0.1, 1.0, 1.15), 0
    if style == "smoky":
        a = np.maximum(top(0.25, 0.95) * ends(-0.1, 0.25, 1.05, 1.4), 0.8 * under(0.22))
        return a, -0.5 * step(0.5, 0.0, h)
    if style == "crease":
        return np.exp(-(((h - 0.45) / 0.2) ** 2)) * e.upper * e.front * ends(0.1, 0.5, 1.05, 1.3), -0.15
    if style == "winged":
        rise = 0.12 + 0.45 * np.maximum(t - 0.9, 0)  # towards the end of the brow
        lift = step(0.17, 0.03, np.abs(e.y - rise)) * step(0.7, 1.0, t) * step(1.7, 1.2, t) * e.front
        return np.maximum(top(0.3, 0.7) * ends(0.0, 0.5, 1.0, 1.2), lift), -0.25 * step(0.5, 1.1, t)
    if style == "full":
        return top(0.75, 1.0) * ends(-0.08, 0.12, 1.1, 1.4), 0
    return top(0.15, 0.75) * ends(-0.05, 0.25, 1.0, 1.3), 0


def _liner(e, style):
    if style == "smudged":
        return np.maximum(e.line(0.08, 0.3, 0.08), e.lower(0.07, 0.1, 0.07))
    if style == "under":
        return e.lower(0.045, 0.1, 0.03)
    a = e.line({"thin": 0.03, "thick": 0.1, "round": 0.07}.get(style, 0.06))
    if style == "winged":
        a = np.maximum(a, e.wing(0.26, 0.17, 0.05))
    if style == "cat":
        a = np.maximum(np.maximum(a, e.wing(0.46, 0.28, 0.065)), 0.8 * e.lower(0.03, 0.55))
    return np.maximum(a, e.lower(0.055)) if style == "round" else a


def _lips(x, L, style):
    d = _depth(x, L[wear._MOUTH], 1.0)
    if style == "stain":
        return 0.8 * step(-0.55, 0.45, d), 0
    a = step(-0.05, 0.09, d)
    if style == "natural":
        return step(-0.06, 0.3, d) * 0.6, 0
    if style == "lined":
        return step(-0.08, 0.03, d), -0.45 * step(0.2, 0.08, d)
    if style == "ombre":
        return a, 0.35 - 0.95 * step(0.42, 0.05, d)
    if style == "glossy":
        spot = lambda ids, r: np.exp(-((cKDTree(L[ids]).query(x)[0] / r) ** 2))
        return a, 0.55 * np.maximum(spot([85, 16, 315], 0.16), 0.6 * spot([73, 303], 0.13))
    return a, 0


_LINES = {  # through landmarks on the right of the face, and how far they spread in cm
    "contour": {"cheeks": [(1.5, [(137, 177, 147, 187)])], "nose": [(0.75, [(193, 196, 236, 198)])], "soft": [(2.1, [(137, 147, 187), (172, 136, 150, 149)])]},
    "blush": {"cheeks": [(2.5, [(50, 205), (117, 50)])], "high": [(1.9, [(50, 117, 116, 127)])], "nose": [(2.0, [(117, 50, 101), (101, 47, 195)])],
              "round": [(1.9, [(50, 50)])]},
    "highlight": {"cheeks": [(1.1, [(118, 117, 116)])], "nose": [(0.4, [(6, 197, 195, 5)])]},
}


def _area(x, b, kind, style, bald=False):
    """(0..1 how much at each point x on the stock head, how much lighter or darker as a power of e)."""
    L = b.lms
    if kind in ("shadow", "liner"):
        a, s = np.zeros(len(x)), np.zeros(len(x))
        for side in (-1, 1):
            e = _Lids(x, b, side)
            more, shade = _shadow(e, style) if kind == "shadow" else (_liner(e, style), 0)
            s = np.where(more > a, shade, s)
            a = np.maximum(a, more)
        if kind == "shadow":  # the brow keeps its own colour
            for ring in _BROW:
                a = a * step(0.1, -0.25, _depth(x, L[ring], 1.0))
        return a, s
    if kind == "lips":
        return _lips(x, L, style)
    if kind == "brows":
        grow = {"bold": 0.22, "fill": 0.1}.get(style, 0.2)
        return np.maximum(*(step(-grow - 0.1, -grow + 0.16, _depth(x, L[ring], 1.0)) for ring in _BROW)), 0
    bare = (1 - wear.lips(x, L)) * (1 - _eyes(x, b))  # not on the lips or in the eyes
    if kind == "foundation":
        face = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
                162, 21, 54, 103, 67, 109]
        out, top = cKDTree(L[:468]).query(x)[0], step(L[10, 1] - 2.5, L[10, 1] - 1.0, x[:, 1])
        sides = step(2.2, 0.6, out) * step(-0.8, 1.0, _depth(x, L[face], 2.0))
        a = np.maximum(sides, top * (step(4.0, 2.5, out) * (1 - wear.coverage(x + [0, 1.2, 0], L, 0.3)) if bald else step(6.0, 3.5, out) * (1 - wear.coverage(x - [0, 3.0, 0], L, 0.12)))) * bare
        # Past the hairline, as `over` keeps it off the hair. A bald head's scalp is a piece of its own, so there it fades out before that.
        for ring in _BROW:
            a = a * step(0.15, -0.15, _depth(x, L[ring], 1.0))
        return a, 0
    sets = _LINES[kind]
    a = np.zeros(len(x))
    for name, lines in sets.items():
        if style == name or style == "all":
            for reach, paths in lines:
                a = np.maximum(a, _along(x, L, paths, reach) * (0.55 if (kind, name) == ("contour", "nose") else 1))
    return a * bare * (1 - 0.8 * step(0.0, 0.4, wear._ear_zone(x, L))), 0


def _eyes(x, b):
    """The eyelids and the hollow between them."""
    return np.maximum(*(step(-0.2, 0.05, _depth(x, b.lms[[*_EYE[s][0], *_EYE[s][1][-2:0:-1]]], 1.0)) for s in (-1, 1)))


@lru_cache(maxsize=48)
def _mask(key, tag, kind, style, bald=False):
    """(which part of the texture, how much there, how much lighter or darker), as it would be at SIZE. None: nowhere."""
    from .texture import _fill

    import cv2

    P, inside, b = _place(key, tag)
    L = b.lms
    near = {"shadow": _EYES, "liner": _EYES, "brows": sum(_BROW, []), "lips": wear._MOUTH}.get(kind)
    part = 2 if near is None else 1  # what is broad and soft is worked out at half the size
    P, inside = P[::part, ::part], inside[::part, ::part]
    on = inside & (P[..., 2] > L[[234, 454], 2].min() - 2.5) & (P[..., 1] > L[152, 1] - 2.5)
    if near is not None:
        on &= ((P > L[near].min(0) - 3) & (P < L[near].max(0) + 3)).all(-1)
    a, s = np.zeros(inside.shape, np.float32), np.zeros(inside.shape, np.float32)
    a[on], s[on] = _area(P[on].astype(float), b, kind, style, bald)
    y, x = np.nonzero(a > 0.004)
    if len(y) < 20:
        return None
    lo, hi = np.maximum(np.array([y.min(), x.min()]) // 16 * 16 - 48, 0), np.minimum(np.array([y.max(), x.max()]) // 16 * 16 + 64, SIZE // part)
    at = slice(lo[0], hi[0]), slice(lo[1], hi[1])
    both = _fill(np.dstack([a[at], s[at]]), inside[at])  # past the edges of the layout too, or a bare line shows there
    if part > 1:
        both = cv2.resize(both.astype(np.float32), None, fx=part, fy=part, interpolation=cv2.INTER_LINEAR)
    return (*(part * lo), *(part * hi)), both[..., 0].astype(np.float32), both[..., 1].astype(np.float32)


# -- putting it on --------------------------------------------------------------------------------
_SHEER = ("contour", "blush", "highlight", "shadow")  # these tint the skin; the rest cover it


def over(b, tex: np.ndarray, worn: dict, tone=None, hair=True) -> np.ndarray:
    """A finished face texture, 0 to 1, with makeup on. worn: {kind: {style, colour, strength}}. tone: the skin colour, for foundation that matches it. hair: the head keeps its own."""
    import cv2

    from . import scalp

    worn = {k: worn[k] for k in KINDS if k in worn and worn[k]["strength"] > 0}
    if not worn:
        return tex
    out, size = tex.copy(), len(tex)
    for kind, w in worn.items():
        got = _mask(b.key, b.tag, kind, w["style"], not hair and kind == "foundation")
        if got is None:
            continue
        box, a, shade = got
        y0, x0, y1, x1 = (int(v * size // SIZE) for v in box)
        if size != SIZE:
            a, shade = (cv2.resize(m, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA if size < SIZE else cv2.INTER_LINEAR) for m in (a, shade))
        img = out[y0:y1, x0:x1, :3]
        if kind == "foundation" and hair and (own := scalp._strands(b.key, b.tag)) is not None:
            a = a * (1 - np.clip(1.5 * scalp._fit(own.much, size)[y0:y1, x0:x1], 0, 1))
        if kind == "brows":
            a = _hairs(img, a, size, w["style"])
        colour = w["colour"]
        if colour is None:
            colour = tone if tone is not None else np.median(img[a > 0.5], 0) if (a > 0.5).any() else (0.5, 0.4, 0.35)
        else:
            light = 1.0 if tone is None else min((float(np.asarray(tone) @ LUM) + 0.02) / 0.5, 1.0)  # of the face, or colours would glow on dark skin
            colour = np.asarray(colour) * light**0.45 * (0.85 if kind == "lips" else 1)  # lips shine as well
        img[...] = _lay(img, np.asarray(colour, np.float32), a * w["strength"] * KINDS[kind][3], shade, kind, w["style"], size)
    return out


def _lay(img, colour, a, shade, kind, style, size):
    lum = np.log(np.maximum(img @ LUM, 0.015))
    if kind == "lips":  # the whole mouth keeps its light and shade
        m = a > 0.5 * a.max()
        keep = 0.75 * (lum - (np.median(lum[m]) if m.any() else lum.mean()))
    elif kind == "foundation":  # spots and redness go, the shape of the face stays
        broad, wide = raster.blur(lum, size / 200), raster.blur(lum, size / 40)
        m = a > 0.5 * a.max()
        a = a * step(-1.25, -0.65, lum - (np.median(wide[m]) if m.any() else 0))  # beards and stray hairs stay out of it
        hue = np.log(np.maximum(img, 0.03)) - lum[..., None]
        a = a * step(1.2, 0.8, np.linalg.norm(hue - (np.median(hue[m], 0) if m.any() else 0), axis=-1))  # and so does coloured hair
        keep = (0.45 if style == "full" else 0.8) * (lum - broad) + 0.5 * (broad - wide) + 0.8 * (wide - np.median(wide[m]) if m.any() else 0)
    else:
        keep = lum - raster.blur(lum, size / (60 if kind in ("liner", "brows") else 35))
        if kind in ("liner", "brows"):
            keep = 0.5 * keep
    dye = np.clip(colour * np.exp(np.clip(keep, -1.2, 0.6) + shade)[..., None], 0.008, 0.85)
    a = np.clip(a, 0, 1)[..., None]
    if kind in _SHEER:
        new = np.exp(np.log(np.maximum(img, 0.015)) * (1 - a) + np.log(np.maximum(dye, 0.015)) * a)
    else:
        new = img + (dye - img) * a
    return np.where(a > 0.002, np.clip(new, 0, 1), img).astype(np.float32)


def _hairs(img, a, size, style):
    """Where in the area of the brows colour goes: on the hairs, and between them if they are filled in."""
    lum = np.log(np.maximum(img @ LUM, 0.02))
    beside = (a < 0.05) & (raster.blur(a, size / 40) > 0.05)
    skin = np.median(lum[beside]) if beside.sum() > 20 else np.percentile(lum, 70)
    hair = step(-0.12, -0.5, raster.blur(lum, size / 1000) - skin)
    return a * np.maximum(hair, {"fill": 0.55, "bold": 0.85}.get(style, 0.0))
