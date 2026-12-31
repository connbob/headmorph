"""Where hair and beards grow on the finished head, and what a piece worn on it is made of."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from . import conform, raster
from .conform import CENTRE

HAIR = {"keep": "Keep from base head", "borrow": "Choose from the pictures", "photo": "Closest match to my photos", "bald": "Bald",
        "none": "Shaved", "buzz": "Buzz cut"}
# Hairstyles headmorph used to model itself, and the game's nearest for heads saved with them.
RETIRED = {"crop": "male_07", "quiff": "male_06", "afro": "male_01", "mohawk": "male_02", "bob": "mossman", "long": "chell", "wavy": "chell",
           "ponytail": "female_04", "bun": "female_02"}
BEARD = {"photo": "Match my photos", "none": "Clean shaven", "stubble": "Stubble", "short": "Short beard",
         "goatee": "Goatee, from Father Grigori", "full": "Full beard, from Eli", "trimmed": "Trimmed beard, from Dr. Breen",
         "chin": "Beard without a moustache, from Cohrt", "moustache": "Moustache, from Odessa"}


@dataclass
class Extra:
    """A piece of geometry added to the head, in face space, turning with the head."""

    name: str
    pos: np.ndarray
    normal: np.ndarray
    uv: np.ndarray
    tris: np.ndarray
    texture: np.ndarray  # float RGBA
    look: str = "hair"  # hair, frame or lens
    loose: np.ndarray = field(default=None)  # 0..1, how far each vertex hangs free of the skull


# -- the bare skull -----------------------------------------------------------------------------
def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _by_direction(find):
    """For a method that takes unit directions: when given a whole picture's worth, read them off a half-degree table."""
    def quick(self, n):
        if n.size < 60000:
            return find(self, n)
        key = find.__qualname__, getattr(self, "nape", None)
        tables = self.__dict__.setdefault("_tables", {})
        if key not in tables:
            el, az = np.meshgrid(np.linspace(-np.pi / 2, np.pi / 2, 361), np.linspace(-np.pi, np.pi, 721), indexing="ij")
            tables[key] = find(self, _direction(az, el))[..., None]
        x = (np.arctan2(n[..., 0], n[..., 2]) / np.pi + 1) * 360 + 0.5
        y = (np.arcsin(np.clip(n[..., 1], -1, 1)) / np.pi + 0.5) * 360 + 0.5
        return raster.sample(tables[key], np.stack([x, y], -1))[..., 0]
    return quick


class Skull:
    """Radius of a roughly star-shaped head in any direction from its middle."""

    def __init__(self, pos, soft=0.0):
        """soft: degrees over which to smooth away bumps."""
        d = pos - CENTRE
        self.r = np.linalg.norm(d, axis=1)
        self.tree = cKDTree(_unit(d))
        if soft:
            el, az = np.meshgrid(np.radians(np.arange(-88, 90, 2.0)), np.radians(np.arange(-180, 180, 2.0)), indexing="ij")
            n = _direction(az, el)
            r = gaussian_filter(self.radius(n), soft / 2, mode=("nearest", "wrap"))
            self.r, self.tree = r.ravel(), cKDTree(n.reshape(-1, 3))

    @_by_direction
    def radius(self, n):
        q = n.reshape(-1, 3)
        d, i = self.tree.query(q, k=8)
        w = np.exp(-((d / np.maximum(d[:, 3:4], 0.04)) ** 2))
        return ((w * self.r[i]).sum(1) / w.sum(1)).reshape(n.shape[:-1])

    def at(self, n, lift=0.0):
        n = _unit(n)
        return CENTRE + n * (self.radius(n) + lift)[..., None]


def _ear_zone(x, L):
    """1 near either ear, so nothing flattens it."""
    out = np.zeros(len(x))
    for i in (234, 454):
        c = L[i] + [0.3 * np.sign(L[i, 0]), -0.5, -2.2]
        out = np.maximum(out, 1 - conform_step(0.7, 1.15, np.linalg.norm((x - c) / [2.6, 4.2, 3.0], axis=1)))
    return out


def conform_step(a, b, x):
    t = np.asarray((x - a) / (b - a))
    if not t.ndim or t.dtype.kind != "f":
        t = np.clip(t, 0, 1)
        return t * t * (3 - 2 * t)
    # The same sum without fresh memory for each step, which is most of the cost on a whole texture.
    np.clip(t, 0, 1, out=t)
    s = t * t
    t *= -2
    t += 3
    t *= s
    return t


def bare(b, L):
    """The base head's vertices with modelled hair pressed flat, using Male 04's shaved head as the guide."""
    from . import base as base_mod
    from .geometry import similarity

    ref = base_mod.load("male_04")
    s, R, t = similarity(ref.lms[:468], L[:468])
    guide = s * ref.pos[np.unique(ref.face.tris)] @ R.T + t
    skull = Skull(guide)
    pos = b.pos.copy()
    ids = np.unique(np.concatenate([np.arange(me.start, me.start + me.count) for me, k in zip(b.mdl.meshes, b.kinds)
                                    if k in ("face", "hair")]))
    x = pos[ids]
    n = _unit(x - CENTRE)
    r = np.linalg.norm(x - CENTRE, axis=1)
    want = skull.radius(n)
    far = conform_step(1.2, 3.0, cKDTree(L[:468]).query(x)[0]) * (1 - _ear_zone(x, L))
    far = far * conform_step(L[152, 1] - 6, L[152, 1] - 3.5, x[:, 1])
    lower = 4.5 * conform_step(-5, -9, x[:, 1])
    behind = conform_step(-3, -7, x[:, 2] + lower)  # in front, below the ears, the neck is already bare
    far = np.where(x[:, 1] < -3, far * behind, far)
    new = np.where(r > want, r + (want - r) * far, r)
    pos[ids] = CENTRE + n * new[:, None]
    # A bun pressed flat folds over itself. Tuck the inside-out part under the scalp, or it shows as a hole.
    was, now = (np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]) for p, t in ((b.pos, b.face.tris), (pos, b.face.tris)))
    out = pos[b.face.tris].mean(1) - CENTRE
    sign = np.sign((was * (b.pos[b.face.tris].mean(1) - CENTRE)).sum(1).sum())  # which way round the game winds triangles
    folded = (now * out).sum(1) * sign < 0
    pressed = np.zeros(len(pos))
    pressed[ids] = r - new
    under = np.unique(b.face.tris[folded & (pressed[b.face.tris].max(1) > 0.5)])
    pos[under] -= _unit(pos[under] - CENTRE) * 0.5
    return pos


# -- where hair grows ---------------------------------------------------------------------------
def hairline(L):
    """Elevation (radians) of the hair's lower edge for each azimuth, 0 being straight ahead."""
    ear = (L[234] * [-1, 1, 1] + L[454]) / 2
    pts = np.array([L[10] + [0, 0.5, -0.6], (L[103] * [-1, 1, 1] + L[332]) / 2 + [0, 1.0, -0.8],
                    (L[21] * [-1, 1, 1] + L[251]) / 2 + [0, 0.8, -1.2], ear + [0, 2.0, -0.6], ear + [0.3, 3.6, -2.4],
                    ear + [-0.6, 1.0, -5.0], ear + [-2.8, -4.5, -6.5], [0, ear[1] - 6.0, -14.5]])
    d = pts - CENTRE
    az = np.arctan2(np.abs(d[:, 0]), d[:, 2])
    el = np.arctan2(d[:, 1], np.hypot(d[:, 0], d[:, 2]))
    az = np.maximum.accumulate(az + np.arange(len(az)) * 1e-4)
    az[-1] = np.pi
    return lambda a: np.interp(np.abs((np.asarray(a) + np.pi) % (2 * np.pi) - np.pi), az, el)


def coverage(P, L, soft=0.07):
    """0..1 for points on the head: does hair grow here?"""
    d = P - CENTRE
    az = np.arctan2(d[..., 0], d[..., 2])
    el = np.arctan2(d[..., 1], np.hypot(d[..., 0], d[..., 2]))
    edge = hairline(L)(az)
    return conform_step(-soft, soft, el - edge)


def _direction(az, el):
    return np.stack([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)], -1)


def _grid(rows, cols, offset=0, flip=False):
    i, j = np.meshgrid(np.arange(rows - 1), np.arange(cols - 1), indexing="ij")
    a = (i * cols + j).ravel()
    q = np.stack([a, a + cols, a + cols + 1, a, a + cols + 1, a + 1], 1).reshape(-1, 3) + offset
    return q[:, ::-1] if flip else q


def _sheet(P, uv, outward):
    """Triangulate a grid of points so it faces `outward`."""
    r, c = P.shape[:2]
    p = P.reshape(-1, 3)
    t = _grid(r, c)
    fn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    if (fn * outward.reshape(-1, 3)[t[:, 0]]).sum() < 0:
        t = t[:, ::-1]
    return p, uv.reshape(-1, 2), t


def solid(pos, tris):
    """Points spread over a surface closely enough to rest hair on."""
    a, b, c = (pos[tris[:, k]] for k in range(3))
    k = np.array([(i, j) for i in range(5) for j in range(5 - i)]) / 4
    return np.concatenate([a + (b - a) * u + (c - a) * v for u, v in k])


def drape(pos, body, clear=0.6):
    """Let hanging hair fall in front of or behind the shoulders instead of through them. body: from `solid`."""
    from scipy.ndimage import maximum_filter

    p = body[(np.abs(body[:, 0]) < 24) & (body[:, 1] > -48) & (body[:, 1] < np.where(body[:, 2] < -11, -3.2, -6))]
    if len(p) < 50:
        return pos
    lo, shape = np.array([-26.0, -50.0]), (53, 48)
    out = pos.copy()
    q = np.clip(pos[:, :2] - lo, 0, np.array(shape) - 1.001)
    i = q.astype(int)
    f = q - i
    neck = -8.0
    for sign in (1, -1):
        g = np.full(shape, -1e3)
        c = (p[:, :2] - lo + 0.5).astype(int)
        np.maximum.at(g, (c[:, 0], c[:, 1]), sign * p[:, 2])
        g = maximum_filter(g, 3)
        z = np.where(g < -900, sign * neck, g)
        z = gaussian_filter(z, 1.0)
        at = sum(z[i[:, 0] + a, i[:, 1] + b] * np.abs(1 - a - f[:, 0]) * np.abs(1 - b - f[:, 1]) for a in (0, 1) for b in (0, 1))
        side = sign * (pos[:, 2] - neck) >= 0
        side &= pos[:, 1] < p[:, 1].max() + 1
        out[side, 2] = sign * np.maximum(sign * pos[side, 2], at[side] + clear)
    return out


def hair_seen(ph, xy, colour):
    """1 where a photo pixel is hair: inside the head's outline, and nearer the hair's colour than the skin's."""
    m, img, there, o, k = _cut(ph)
    m = _with_hair(ph, m, img / np.float32(255), there, o, k, colour)
    q = np.clip(((xy - o) * k).astype(int), 0, m.shape[0] - 1)
    core = raster.blur(m.astype(np.float32), 1.5)
    inside = core[q[:, 1], q[:, 0]] > 0.8
    c = raster.sample(ph.rgb, xy)
    l = ph.view.lms[:, :2]
    tone = np.median(raster.sample(ph.rgb, l[[50, 280, 205, 425, 151]]), 0)
    f = lambda a: np.log(np.maximum(a, 0.03))
    to_skin, to_hair = np.linalg.norm(f(c) - f(tone), axis=1), np.linalg.norm(f(c) - f(np.asarray(colour)), axis=1)
    apart = np.linalg.norm(f(tone) - f(np.asarray(colour)))
    is_skin = 1 - conform_step(0.42, 0.6, to_skin / np.maximum(to_skin + to_hair, 1e-6))
    is_skin = is_skin * min(apart / 0.5, 1)  # blond on fair skin can't be told apart by colour
    ok = (xy[:, 0] > 1) & (xy[:, 1] > 1) & (xy[:, 0] < ph.rgb.shape[1] - 2) & (xy[:, 1] < ph.rgb.shape[0] - 2)
    if ph.mask is not None:
        ok = ok * (1 - raster.sample(ph.mask[..., None], xy)[:, 0])
    return inside * (1 - is_skin) * ok


def _with_hair(ph, m, img, there, o, k, colour):
    """The cut-out of the head, plus anything the colour of the hair that joins on to it. Tightly cropped photos lose dark hair otherwise."""
    import cv2

    f = lambda a: np.log(np.maximum(a, 0.03) + 0.02)
    l = (ph.view.lms[:, :2] - o) * k
    tone = np.median(raster.sample(img, l[[50, 280, 205, 425, 151]]), 0)
    to_hair, to_skin = np.linalg.norm(f(img) - f(np.asarray(colour)), axis=-1), np.linalg.norm(f(img) - f(tone), axis=-1)
    like = (to_hair < 0.7) & (to_hair < 0.6 * to_skin) & there
    up = l[10] - l[152]
    size = np.linalg.norm(up)
    y, x = np.mgrid[: len(m), : len(m)]
    d = np.stack([x, y], -1) - l[:468].mean(0)
    along, across = d @ up / size**2, np.abs(d @ [-up[1], up[0]]) / size**2
    near = (along < 1.15) & (along > -0.55) & (across < 1.1)  # as far as hair reaches, down to the chin
    if like[~near & there & (along > -0.5)].mean() > 0.2 if (~near & there & (along > -0.5)).sum() > 200 else like[near & there].mean() > 0.75:
        return m  # the background is that colour too
    both = cv2.morphologyEx((m | (like & near)).astype("u1"), cv2.MORPH_CLOSE, np.ones((5, 5), "u1"))
    both = cv2.morphologyEx(both, cv2.MORPH_OPEN, np.ones((3, 3), "u1")) & there
    _, lab = cv2.connectedComponents(both)
    c = np.clip(l[:468].mean(0).astype(int), 0, len(m) - 1)
    return (lab == lab[c[1], c[0]]) | m


def _cut(ph):
    if not hasattr(ph, "_cut"):
        ph._cut = conform.cut_out(ph.rgb, ph.view.lms)
    return ph._cut


def finish(e: Extra) -> Extra:
    """Drop degenerate triangles and compute smooth normals."""
    p = e.pos[e.tris]
    area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    e.tris = e.tris[area > 1e-6]
    _, weld = np.unique(np.round(e.pos, 3), axis=0, return_inverse=True)
    weld = weld.ravel()
    if e.look != "hair":
        e.normal = raster.vertex_normals(e.pos, e.tris, weld)
        return e
    # Strands are thin sheets seen from both sides. Many are modelled twice, back to back, and would flicker against themselves.
    # Keep one of each, and light them all as part of one rounded shape.
    out = e.pos - np.stack([np.zeros(len(e.pos)), np.minimum(e.pos[:, 1], 3), np.full(len(e.pos), -8.5)], -1)
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-6)
    p = e.pos[e.tris]
    away = (np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) * out[e.tris].sum(1)).sum(1) >= 0
    _, first = np.unique(np.sort(weld[e.tris], 1), axis=0, return_index=True)
    first.sort()
    e.tris = np.where(away[:, None], e.tris, e.tris[:, ::-1])[first]
    n = raster.vertex_normals(e.pos, e.tris, weld) + 0.4 * out
    e.normal = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
    return e


# -- beards: painted, and the skin beneath is raised a little -------------------------------------
_LIPS = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 146, 91, 181, 84, 17, 314, 405, 321, 375,
         78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 95, 88, 178, 87, 14, 317, 402, 318, 324]


def _within(q, ring, soft):
    """How far points are inside a closed outline seen from the front: 1 well inside, 0.5 on the line, 0 outside."""
    a, b = ring[:, :2], np.roll(ring[:, :2], -1, 0)
    out = np.zeros(len(q))
    on = np.flatnonzero(((q[:, :2] > a.min(0) - soft) & (q[:, :2] < a.max(0) + soft)).all(1) & (q[:, 2] > ring[:, 2].min() - 1.5))
    if not len(on):
        return out
    p, e = q[on, None, :2], b - a
    t = np.clip(((p - a) * e).sum(-1) / np.maximum((e**2).sum(-1), 1e-9), 0, 1)
    far = np.linalg.norm(p - a - t[..., None] * e, axis=-1).min(1)
    cross = ((a[:, 1] > p[..., 1]) != (b[:, 1] > p[..., 1])) & (p[..., 0] < a[:, 0] + (p[..., 1] - a[:, 1]) * e[:, 0] / np.where(np.abs(e[:, 1]) < 1e-9, 1e-9, e[:, 1]))
    inside = cross.sum(1) % 2 == 1
    out[on] = conform_step(-soft, soft, np.where(inside, far, -far))
    return out


_SOCKETS = ([70, 63, 105, 66, 107, 133, 155, 154, 153, 145, 144, 163, 7, 33], [300, 293, 334, 296, 336, 362, 382, 381, 380, 374, 373, 390, 249, 263])


_MOUTH = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]  # once round the outside


def lips(P, L):
    """0..1: the lips. Lipstick must not be taken for a beard."""
    return _within(P.reshape(-1, 3), L[_MOUTH], 0.12).reshape(P.shape[:-1])


def sockets(P, L, size=1.22):
    """0..1: from the lower lid up to the brow. Eye make-up must not be taken for hair."""
    q = P.reshape(-1, 3)
    out = np.zeros(len(q))
    for ids in _SOCKETS:
        ring = L[ids]
        mid = ring.mean(0)
        out = np.maximum(out, _within(q, mid + (ring - mid) * [size, 1 + (size - 1) / 2, 1.0], 0.2))  # wings and lashes reach past the corner
    return out.reshape(P.shape[:-1])


def beard_zone(P, L):
    """(where a beard could grow, where sideburns could), 0..1, leaving out lips and nostrils."""
    x = P.reshape(-1, 3)
    ear = (L[234] * [-1, 1, 1] + L[454]) / 2
    ax = np.abs(x[:, 0])
    line = np.interp(ax, [2.6, 4.5, ear[0] - 1.0, ear[0]], [L[2, 1] + 0.3, L[61, 1] + 2.6, ear[1] + 0.3, ear[1] + 1.5])
    full = conform_step(0.7, -0.5, x[:, 1] - line) * conform_step(ear[2] - 2.0, ear[2] - 0.6, x[:, 2]) * conform_step(L[152, 1] - 6.0, L[152, 1] - 3.0, x[:, 1])
    keep = np.ones(len(x))
    near = full > 0
    if near.any():
        q = x[near]
        ring = lambda ids: cKDTree(np.concatenate([L[ids] * (1 - k) + np.roll(L[ids], -1, 0) * k for k in (0, 0.33, 0.66)])).query(q)[0]
        keep[near] = conform_step(0.06, 0.3, ring(_LIPS)) * (1 - lips(q, L)) * conform_step(0.3, 0.6, cKDTree(L[[2, 98, 327, 1]]).query(q)[0])
    burn = conform_step(3.0, 1.9, np.linalg.norm((x * [np.sign(1), 1, 1] * [1, 1, 1] - np.c_[np.sign(x[:, 0]) * ear[0], np.full(len(x), ear[1] + 1.0), np.full(len(x), ear[2] + 2.4)]) / [1.6, 1.7, 0.85], axis=1))
    burn = burn * conform_step(ear[1] - 3.2, ear[1] - 1.8, x[:, 1])
    return (full * keep).reshape(P.shape[:-1]), burn.reshape(P.shape[:-1])
