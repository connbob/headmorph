"""The neck as one smooth surface. Everything that shows there (the face's own skin, the cover at the back, a filler, a throat that
belongs to the body) is laid on it, so the pieces meet by construction, and it is reshaped as a whole to go inside a new collar.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates, maximum_filter1d, minimum_filter1d, uniform_filter1d
from scipy.spatial import cKDTree

from . import morph, wear
from .geometry import similarity
from .wear import conform_step

COLS = 72
STEP = 0.5  # cm between rows
TOP, LOW = 7.0, -12.0  # rows run between these heights from the chin
AZ = np.linspace(-np.pi, np.pi, COLS, endpoint=False)
WAY = np.stack([np.sin(AZ), 0 * AZ, np.cos(AZ)], -1)
RISE = np.arange(TOP, LOW - 0.01, -STEP)


def middle(up):
    """Where the middle of a neck is, front to back, by height above the chin. Necks lean forwards."""
    return -8.5 + 0.25 * np.clip(up, -14, 0)


def cast(tris, chin, least=2.0, most=14.0, scale=1.0):
    """How far out a surface (n, 3, 3) is, by height and direction. NaN where there is none."""
    out = np.full((len(RISE), COLS), np.nan)
    lo, hi = tris[..., 1].min(1), tris[..., 1].max(1)
    for i, up in enumerate(RISE * scale):
        y = chin + up
        t = tris[(lo <= y + 0.05) & (hi >= y - 0.05)]
        if len(t):
            r = morph.reach(np.array([0, y, middle(up)]), WAY, t) if least <= 0.3 else _beyond(np.array([0, y, middle(up)]), t, least)
            out[i] = np.where(r < most, r, np.nan)
    return out


def _beyond(c, t, least):
    """`morph.reach`, passing over anything nearer than `least`."""
    return morph.reach(c + 0 * c, WAY, t[np.hypot(*(t.mean(1) - c)[:, [0, 2]].T) > least * 0.8])


def spread(a, good, sigma=(2.0, 3.0)):
    """Carry a table smoothly into the places where it isn't known."""
    a, w = np.where(good, a, 0.0), good.astype(float)
    out, done = np.zeros_like(a), np.zeros_like(a)
    for k in (1, 2, 4, 8, 16):
        s = np.multiply(sigma, k)
        b, n = (gaussian_filter(x, s, mode=("nearest", "wrap")) for x in (a, w))
        use = np.clip(n * 20, 0, 1) * (1 - done)
        out += use * b / np.maximum(n, 1e-9)
        done += use
    return out + (1 - done) * (a.sum() / max(w.sum(), 1))


@lru_cache(maxsize=1)
def _guide():
    """The neck of the game's one shaved head."""
    from . import base

    b = base.load("male_04")
    r = cast(b.pos[b.face.tris], b.lms[152, 1])
    good = np.isfinite(r)
    i = np.arange(len(RISE))
    for j in range(COLS):  # below where it ends it goes straight down
        k = good[:, j]
        r[:, j] = np.interp(i, i[k], r[k, j])
    return gaussian_filter((r + np.roll(r[:, ::-1], 1, 1)) / 2, (1.5, 1.5), mode=("nearest", "wrap")), b.lms


class Neck:
    """Radius of a neck around its middle, by height and direction."""

    def __init__(self, r, chin):
        self.r, self.chin = r, chin

    def find(self, x):
        """(height above the chin, direction, distance out) of points."""
        up = x[..., 1] - self.chin
        d = x[..., 2] - middle(up)
        return up, np.arctan2(x[..., 0], d), np.hypot(x[..., 0], d)

    def read(self, table, up, az, order=3):
        """A table at any height and direction. Cubic, or the light shows its steps."""
        row, col = np.clip((TOP - up) / STEP, 0, len(RISE) - 1), (az + np.pi) / (2 * np.pi) * COLS % COLS
        return map_coordinates(np.pad(table, ((0, 0), (6, 6)), mode="wrap"), [row, col + 6], order=order, mode="nearest")

    def radius(self, up, az):
        return self.read(self.r, up, az)

    def at(self, up, az, lift=0.0):
        r = self.radius(up, az) + lift
        return np.stack([r * np.sin(az), self.chin + up, middle(up) + r * np.cos(az)], -1)

    def reach(self, c, n):
        """How far from the point c, somewhere inside, each direction n goes before it comes out of the neck."""
        lo, hi = np.full(n.shape[:-1], 2.0), np.full(n.shape[:-1], 32.0)
        for _ in range(18):
            t = (lo + hi) / 2
            up, az, r = self.find(c + n * t[..., None])
            out = r > self.radius(up, az)
            lo, hi = np.where(out, lo, t), np.where(out, t, hi)
        return (lo + hi) / 2

    def points(self, lift=0.0):
        """Every point of the table, (rows, cols, 3)."""
        up, az = np.meshgrid(RISE, AZ, indexing="ij")
        return self.at(up, az, lift)

    def normal(self, up, az, h=0.3):
        a = self.at(up, az + 0.06) - self.at(up, az - 0.06)
        b = self.at(up + h, az) - self.at(up - h, az)
        n = np.cross(b, a)
        n *= np.sign((n * np.stack([np.sin(az), 0 * az, np.cos(az)], -1)).sum(-1, keepdims=True))
        return wear._unit(n)


def measure(b, pos, L, hidden=None, earless=False) -> Neck:
    """A head's own neck, with what its hair hides filled in from the shaved head's.

    pos: its vertices with the hair pressed flat. hidden: how far each was pressed, cm.
    """
    from . import bodies

    guide, lms = _guide()
    chin = L[152, 1]
    s = similarity(lms[:468], L[:468])[0]
    g = Neck(guide * s, 0.0)
    up, az = np.meshgrid(RISE, AZ, indexing="ij")
    plain = g.radius(up / s, az)
    own = [b.face.tris[~bodies.clothed(b)[b.face.tris].any(1)]] + [t for _, t in bodies.neck_skin(b)]
    t = np.concatenate(own)
    t = t[np.abs(pos[t][..., 0]).max(1) < 12]
    r = cast(pos[t], chin)
    good = np.isfinite(r)
    if hidden is not None:
        ids = np.unique(b.face.tris)
        x = np.stack([r * np.sin(az), chin + up, middle(up) + r * np.cos(az)], -1)
        near = cKDTree(pos[ids]).query(np.where(good[..., None], x, 0), k=3)[1]
        good &= hidden[ids][near].max(-1) < 0.4
    back = np.abs(az)
    if earless or b.key == "alyx":
        good &= back < np.radians(80 if earless else 100)
    good &= (r < 1.35 * plain) | (up > -0.5)
    q = np.clip(r / plain, 0.6, 1.3)
    # The jaw above the throat isn't part of the neck. Only the back and sides are wanted that high.
    good &= up < -0.8 + 9 * conform_step(np.radians(60), np.radians(85), back)
    even = lambda a: (a + np.roll(a[:, ::-1], 1, 1)) / 2
    k = np.clip(2 * gaussian_filter(good.astype(float), (1.5, 1.5), mode=("nearest", "wrap")) - 1, 0, 1) * good
    wide = even(spread(q, good))
    side = wide[:, [COLS // 4, COLS // 4 * 3]].mean(1)[:, None]
    wide = np.maximum(wide, side * (0.95 - 0.35 * conform_step(np.radians(150), np.radians(115), back)))  # a nape is about as deep as it is wide
    q = np.where(back > np.radians(140), np.maximum(q, 0.9 * side), q)
    q = wide + (np.where(good, q, wide) - wide) * k  # true to the skin that is there, and smooth where there is none
    r = gaussian_filter(plain * q, (0.7, 0.7), mode=("nearest", "wrap"))
    calm = gaussian_filter(r, (2.5, 4.0), mode=("nearest", "wrap"))
    return Neck(r + (calm - r) * conform_step(np.radians(100), np.radians(130), back), chin)


def _zone(az):
    """Heights from the chin between which a neck may be reshaped: none of the upper, all of the lower. It starts under the jaw, and behind the ears."""
    k = conform_step(np.radians(50), np.radians(115), np.abs(az))
    return -0.3 + 4.3 * k, -2.6 + 4.2 * k


_CLEAR, _SLOPE = 0.35, 0.42  # cm between skin and cloth, and how steeply a neck widens above a tight collar


class Fit:
    """A neck reshaped for the clothes it goes into. Works in the head's face space, on any points: skin, hair or a throat alike."""

    def __init__(self, neck: Neck, cloths, throat=None, still=False, keep=False, skin=None):
        """cloths: triangles (n, 3, 3) of each outfit round this one neck. throat: the same for a neck that belongs to the body below.
        still: this is the body it came from, so it already stands in the right place. skin: what it has there already, which the
        clothes were made round.
        keep: leave its shape alone as well."""
        self.neck, self.still = neck, still
        self.deep = np.full(COLS, 9.0)  # how low the skin has to go to be seen to end nowhere, by `line`
        up, az = np.meshgrid(RISE, AZ, indexing="ij")
        self.up, self.az = up, az
        cloths = [c[(np.hypot(c[..., 0], c[..., 2] - middle(c[..., 1] - neck.chin)) < 13).any(1)] for c in cloths]
        self.shift = 0.0
        self.top, limit = self._limit(cloths)
        if throat is not None and not still:  # over the neck that is there
            b = cast(throat, neck.chin, most=12)
            k = (up > -9) & (up < -2)
            side = lambda w: np.nanmedian((b - neck.r)[k & w]) if (np.isfinite(b) & k & w).sum() > 20 else np.nan
            self.shift = float(np.clip(np.nan_to_num(side(np.cos(az) > 0.8) - side(np.cos(az) < -0.8)) / 2, -1.5, 1.5))
            self.top, limit = self._limit([c - [0, 0, self.shift] for c in cloths])
        # Stand in the middle of the collar, as far as that helps.
        fore = np.cos(az) > 0.5
        over = np.where((up > np.where(fore, np.minimum(self.top - 1.5, -4), self.top - 1.5)) & (up < np.maximum(self.top, _zone(az)[0])) & (up < 1 - 3 * fore), neck.r - limit, -np.inf)
        over = np.where(np.isfinite(over), over, -9).max(0)
        fore, aft = over[np.abs(AZ) < 0.7].max(), over[np.abs(AZ) > np.pi - 0.7].max()
        go = np.clip(max(aft, 0) - max(fore, 0), -max(-aft, 0) - max(fore - aft, 0) / 2, max(-fore, 0) + max(aft - fore, 0) / 2)
        go = float(np.sign(go) * np.clip(abs(go) - 0.3, 0, 1.0))  # a little less room shows less than a neck out of line
        if go and not still and not self.shift:
            self.shift = go
            self.top, limit = self._limit([c - [0, 0, self.shift] for c in cloths])
        if still and skin is not None:
            there = cast(skin, neck.chin, most=12)
            limit = np.where(np.abs(there - neck.r) < 0.4, np.maximum(limit, neck.r + 1), limit)
        self.ramp = conform_step(*_zone(az), up)
        high, low = _zone(az)
        self.slide = conform_step(high + 4 * conform_step(np.radians(105), np.radians(150), np.abs(az)), low - 0.5, up)  # standing elsewhere takes longer, or the nape has a step
        self.slide = gaussian_filter(self.slide, (2, 4), mode=("nearest", "wrap"))  # and comes on gently round the sides
        r = neck.r
        k, room = 0.25, gaussian_filter(np.minimum(limit, r + 2), (1.0, 2.0), mode=("nearest", "wrap"))
        m = np.minimum(r, room)
        want = r if keep else m - k * np.log(np.exp(-(r - m) / k) + np.exp(-(room - m) / k))
        self.limit = limit
        self.join, self.round = None, False  # round: the body's own skin goes all the way round
        if throat is not None:
            self._meet(throat, np.maximum(want, 2.6))
        else:
            self.want = r if keep else gaussian_filter(np.maximum(want, 2.6), (0.8, 0.8), mode=("nearest", "wrap"))
            if keep:
                self.limit = np.full(r.shape, 30.0)
        self.scale = self.want / r

    def _limit(self, cloths):
        """(height of the collar all round, how far out the skin may come), for the tightest of the clothes at every point."""
        chin, tops, rooms = self.neck.chin, [], []
        for t in cloths:
            r = cast(t, chin, least=2.6, most=10.5)
            there = np.isfinite(r)
            top = np.where(there.any(0), RISE[there.argmax(0)], np.nan)
            r[self.up < top - 1.2] = np.nan  # further down nobody sees what is in front
            tops.append(top)
            rooms.append(r)
        if not cloths:
            return np.full(COLS, -6.0), np.full(self.up.shape, np.inf)
        rooms = np.array([np.where(np.isfinite(r), r, np.inf) for r in rooms]).min(0) - _CLEAR
        out = np.full(rooms.shape, np.inf)
        for d in range(-2, 3):
            out = np.minimum(out, np.roll(rooms, d, 1))
        # It may widen again above, and stays as it is below.
        for i in range(len(RISE) - 2, -1, -1):
            out[i] = np.minimum(out[i], out[i + 1] + _SLOPE * STEP)
        for i in range(1, len(RISE)):
            out[i] = np.minimum(out[i], out[i - 1])
        tops = np.array(tops)
        low = np.where(np.isfinite(tops), tops, 99).min(0)
        known = low < 99
        low = np.interp(np.arange(COLS), np.flatnonzero(known), low[known], period=COLS) if known.any() else np.full(COLS, -6.0)
        return low, out

    def _meet(self, throat, want):
        """Run into a neck that belongs to the body."""
        b = cast(throat - [0, 0, self.shift], self.neck.chin, most=12)
        good = np.isfinite(b) & (self.up < _zone(self.az)[0] - 0.7)
        round_ = self.round = bool(good[:, np.abs(AZ) > 2.6].any(0).all())  # or only in front, like Alyx's
        front = 1.0 if round_ else conform_step(np.radians(120), np.radians(70), np.abs(self.az))
        self.join = np.interp(np.abs(AZ), [0, np.pi / 2, np.pi], [-3.4, -2.0, -0.5])
        high = np.where(good.any(0), RISE[good.argmax(0)], -99.0) - 1.2
        self.join = np.minimum(self.join, high)
        if round_:
            # A neck can only turn in where it has points, and some have just a few rings of them. So join at one.
            at, way, _ = self.neck.find(throat.reshape(-1, 3) - [0, 0, self.shift])
            for j, a in enumerate(AZ):
                near = at[(np.abs(np.angle(np.exp(1j * (way - a)))) < np.radians(20)) & (at < self.join[j] + 0.5) & (at > -9)]
                if len(near):
                    self.join[j] = min(self.join[j], near.max() + 0.3)
            self.join = gaussian_filter(minimum_filter1d(self.join, 5, mode="wrap"), 2, mode="wrap")
        b = spread(np.where(good, b, 0), good, (1, 1)) if good.any() else want
        b = np.where(good, np.where(good, b, 0), b)
        k = conform_step(np.maximum(self.join + 1.6, np.minimum(self.join + 6, _zone(self.az)[0] - 0.3)) if round_ else self.join + 1.6, self.join + 0.1 if round_ else self.join - 0.9, self.up) * (self.join > -20) * np.clip(front * 4, 0, 1)
        self.want = gaussian_filter(want, (0.8, 0.8), mode=("nearest", "wrap"))
        self.want = self.want + (gaussian_filter(b, 0.5, mode=("nearest", "wrap")) - self.want) * k
        self.throat = b

    def _slid(self, x):
        """How far each point of the finished neck stands from where the head had it."""
        up, az, _ = self.neck.find(x)
        return np.stack([0 * up, 0 * up, self.shift * self.neck.read(self.slide, up, az, 1)], -1)

    def move(self, x, hug=True):
        """Carry points from the head as it was to the head on this body."""
        up, az, r = self.neck.find(x)
        s, k = self.neck.read(self.scale, up, az), self.neck.read(self.ramp, up, az)
        over = r - self.neck.radius(up, az)
        k = k * (up > LOW - 6)
        near = conform_step(3.5, 2.0, over)
        r2 = r * (1 + (s - 1) * k * near)
        # Hair and folds of skin standing out from the neck still go inside a close collar.
        if hug:
            lim = np.maximum(self.neck.read(np.minimum(self.limit, 30.0), up, az, 1), (r - over) * (1 + (s - 1) * k) + 0.1)
            r2 = r2 + np.minimum(lim - r2, 0) * k * conform_step(3.0, 1.8, over)
        g = r2 / np.maximum(r, 1e-6)
        out = np.array(x, float)
        out[..., 0] = x[..., 0] * g
        out[..., 2] = middle(up) + (x[..., 2] - middle(up)) * g + self.shift * self.neck.read(self.slide, up, az, 1) * (up > LOW - 6)
        return out

    def light(self, x, n, h=0.05):
        """Normals of points moved by `move`. n: theirs before."""
        side = np.where(np.abs(n[..., :1]) < 0.7, [1.0, 0, 0], [0, 1.0, 0])
        a = wear._unit(np.cross(n, side))
        b = np.cross(n, a)
        go = lambda d: self.move(x + h * d, False) - self.move(x - h * d, False)
        m = wear._unit(np.cross(go(a), go(b)))
        return np.where(np.isfinite(m).all(-1, keepdims=True) & (np.linalg.norm(m, axis=-1, keepdims=True) > 0.5), m * np.sign((m * n).sum(-1, keepdims=True) + 1e-9), n)

    def line(self, cloth):
        """Something to close the space between the neck and a collar made for a thicker one, or for a scarf. Without it you see
        straight through the clothes there. It runs in from the inside of the collar to just beneath the skin.

        cloth: triangles of one outfit. Returns points, normals, uv and triangles, or None."""
        cloth = cloth - [0, 0, self.shift]
        n = np.cross(cloth[:, 1] - cloth[:, 0], cloth[:, 2] - cloth[:, 0])
        mid = cloth.mean(1)
        way = np.stack([mid[:, 0], mid[:, 2] - middle(mid[:, 1] - self.neck.chin)], -1)
        inner = (n[:, [0, 2]] * way).sum(1) < -0.2 * np.linalg.norm(n, axis=1) * np.hypot(*way.T)
        r, lined = (cast(c, self.neck.chin, least=2.6, most=15) for c in (cloth, cloth[inner]))
        r[RISE > 4] = np.nan
        there = np.isfinite(r)
        if there.any(0).sum() < COLS // 3:
            return None
        known = there.any(0)
        top = np.interp(np.arange(COLS), np.flatnonzero(known), RISE[there.argmax(0)][known], period=COLS)
        # How far down the modelled inside of the collar goes.
        down = np.where(there & (lined < r + 0.15) & (RISE[:, None] > top - 7.5), RISE[:, None], np.inf).min(0)
        z = np.where(np.isfinite(down), np.clip(down + 0.6, top - 5, top - 1.2), top - 2.5)
        z = uniform_filter1d(minimum_filter1d(z, 7, mode="wrap"), 7, mode="wrap")
        out = np.array([np.interp(h, RISE[::-1][k[::-1]], a[::-1][k[::-1]]) if k.any() else np.nan for h, a, k in zip(z, r.T, there.T)])
        known = np.isfinite(out)
        out = np.interp(np.arange(COLS), np.flatnonzero(known), out[known], period=COLS)
        out = np.minimum(out, (np.roll(out, 1) + np.roll(out, -1)) / 2 + 0.1)
        skin = self.neck.read(self.want, z, AZ)
        in_ = np.minimum(np.maximum(skin - 1.3, 1.5), out)
        if (out - skin).max() < 0.4:
            return None
        self.deep = np.minimum(self.deep, z)
        rings = [(out, z), ((out + in_) / 2, z - 0.3), (in_, z), (np.maximum(in_ - 0.3, 1), z + 0.8)]
        wrap = lambda a: np.append(a, a[:1])
        az = np.append(AZ, np.pi)
        x = np.array([np.stack([wrap(d) * np.sin(az), self.neck.chin + wrap(h), middle(wrap(h)) + wrap(d) * np.cos(az) + self.shift], -1) for d, h in rings])
        m = np.array([[0, 1.0], [0, 1], [0.3, 1], [1, 0.3]])[:, None]
        m = m[..., :1] * np.stack([np.sin(az), 0 * az, np.cos(az)], -1) + m[..., 1:] * [0, 1.0, 0]
        uv = np.stack(np.broadcast_arrays(np.linspace(0, 1, COLS + 1), np.linspace(0, 1, len(rings))[:, None]), -1)
        x, uv, tris = wear._sheet(x, uv, m)
        return x, wear._unit(m.reshape(-1, 3)), uv, tris

    def settle(self, skin, sunk=9.0, rows=26):
        """Work out where the head's own skin stops short, once it has been moved. skin: triangles of all of it, covers included.
        sunk: skin further in than this doesn't count, like the sides of the cover at the back beside a throat of another shape.

        Returns a plain neck to go there, or None: points, normals, uv, triangles. It is hidden just beneath the skin, and level with
        it from the skin's edge down."""
        seen = cast(skin - self._slid(skin), self.neck.chin, least=2.0, most=12)
        top, full = _zone(AZ)
        have = np.isfinite(seen) & (seen - self.want < np.where(self.up < full, 1.0, 9)) & (self.want - seen < np.where(self.up < full, min(sunk, 1.0), 9))
        self.end = np.array([RISE[np.flatnonzero(c)[-1]] if c.any() else 4.0 for c in have.T])
        bottom = np.minimum(self.top - 2.2, self.deep - 1.5)
        if self.join is not None:
            bottom = np.where(self.join > -20, np.minimum(bottom, self.join - 1.2), bottom)
        bottom = gaussian_filter(np.minimum(bottom, np.minimum(np.roll(bottom, 1), np.roll(bottom, -1))), 1.5, mode="wrap")
        need = self.top - (0.0 if self.still else 0.7)  # in its own clothes it is as its makers left it
        need = np.minimum(need, self.deep + 0.6)  # its lip comes up that far behind the skin
        if self.join is not None:
            need = np.where(self.join > -20, self.join - 0.7, need)
        short = self.end > need
        if not short.any():
            self.end = np.full(COLS, -99.0)
            return None
        self.end = maximum_filter1d(np.maximum(self.end, LOW), 3, mode="wrap")  # the skin's edge is ragged
        if self.still:
            self.end = np.where(maximum_filter1d(short, 5, mode="wrap"), self.end, LOW)  # out of sight where it isn't needed
        start = gaussian_filter(np.minimum(np.maximum(self.end, bottom + 1) + 3.5, TOP), 1.5, mode="wrap")
        wrap = lambda a: np.append(a, a[..., :1], -1)
        down = np.linspace(0, 1, rows)[:, None]
        up = wrap(start) + (wrap(bottom) - wrap(start)) * down
        az = np.broadcast_to(np.append(AZ, np.pi), up.shape)
        # Past the skin's edge, or the throat, it carries straight on up, out of sight.
        r = self.neck.read(self.want, up, az)
        level = wrap(gaussian_filter1d(np.maximum(full, np.minimum(self.end, 3) + 0.3), 1.0, mode="wrap"))
        r = np.minimum(r, self.neck.read(self.want, np.broadcast_to(level, up.shape), az) + 0.3 * np.maximum(up - level, 0))
        skin = np.where(np.isfinite(seen), np.minimum(seen, self.want), self.want)
        skin = np.minimum(skin, np.minimum(np.roll(skin, 1, 1), np.roll(skin, -1, 1)))
        # Where the jaw is open underneath, it comes out as far as the jaw's edge and no further.
        rim = np.array([c[np.isfinite(c)][-1] if h.any() else 99.0 for c, h in zip(np.where(have, seen, np.nan).T, have.T)])
        rim = np.minimum(rim, np.minimum(np.roll(rim, 1), np.roll(rim, -1))) - 0.1
        past = conform_step(full, full + 0.8, self.end)
        rim = np.where(past > 0, rim + 30 * (1 - past), 99.0)
        r = np.minimum(r, np.interp(az, AZ, rim, period=2 * np.pi))
        hid = conform_step(wrap(self.end) + 0.4, wrap(self.end) + 1.2, up)
        r = np.minimum(r, r + (self.neck.read(skin, up, az, 1) - r) * hid) - (0.3 + 0.15 * np.clip(up - wrap(self.end) - 1, 0, 2)) * hid - self._below(up, az)
        x = np.stack([r * np.sin(az), self.neck.chin + up, middle(up) + r * np.cos(az)], -1)
        x = x + self._slid(x)
        out = np.stack([np.sin(az), 0 * az, np.cos(az)], -1)
        uv = np.stack([(az / np.pi + 1) / 2, np.broadcast_to(down, up.shape)], -1)
        p, uv, tris = wear._sheet(x, uv, out)
        return p, self.normal(p), uv, tris

    def _below(self, up, az):
        """How far the head's skin goes in to pass beneath a neck that belongs to the body."""
        if self.join is None:
            return 0 * up
        j = np.interp(az, AZ, self.join, period=2 * np.pi)
        return (1.6 * conform_step(j + 0.5, j - 1.5, up) + np.clip(j - 0.5 - up, 0, 2)) * (j > -20)

    def sink(self, x):
        """Take the head's moved skin in a little at its lower edge, so the neck from `settle` comes out over it smoothly."""
        up, az, r = self.neck.find(x - self._slid(x))
        end = np.interp(az, AZ, self.end, period=2 * np.pi)
        over = r - self.neck.read(self.want, up, az)
        low = self._below(up, az)
        d = (0.16 + np.maximum(over, 0)) * conform_step(end + 1.1, end + 0.3, up) * (np.abs(over) < 1) + (low + np.maximum(over, 0) * np.minimum(low, 1)) * (over < 4)
        if not self.still:
            # Beneath a collar the cloth's folds and the skin's are not the same.
            deep = np.interp(az, AZ, self.top, period=2 * np.pi) - up
            d = d + (0.25 * conform_step(0.4, 1.4, deep) + 0.3 * np.clip(deep - 1.4, 0, 4)) * (np.abs(over) < 1)
        return self._out(x, r, -d)

    def _out(self, x, r, by):
        out = np.array(x, float)
        c = middle(x[..., 1] - self.neck.chin) + self._slid(x)[..., 2]
        g = np.maximum(r + by, 0.5) / np.maximum(r, 1e-6)
        out[..., 0] *= g
        out[..., 2] = c + (x[..., 2] - c) * g
        return out

    def meet(self, x):
        """A neck that belongs to the body, run into this one and hidden above where they join. Returns it with how far its light should follow."""
        up, az, r = self.neck.find(x - self._slid(x))
        j = np.interp(az, AZ, self.join, period=2 * np.pi)
        b = self.neck.read(self.throat, up, az)
        want = self.neck.read(self.want, up, az)
        k = conform_step(j - 2.2, j - 1.0, up) * (j > -20) * (r < 10)
        dip = 0.45 * conform_step(j - 0.6, j + 0.6, up) + np.maximum(up - j - 0.6, 0)
        to = np.where(up < j + 0.6, want + np.clip(r - b, -0.4, 0.3) * conform_step(j - 0.3, j - 2.2, up), np.minimum(r, want)) - dip
        return self._out(x, r, (np.maximum(to, 1.5) - r) * k), conform_step(j - 2.5, j - 1, up) * (j > -20) * (r < 10)

    def hide(self, x):
        """Put away part of the head that shouldn't be seen, inside the neck."""
        up, az, r = self.neck.find(x)
        out = self._out(x, r, np.clip(self.neck.read(self.want, up, az) - 2.2, 1, r) - r)
        out += self._slid(out)
        return out

    def narrow(self, x):
        """Take the top of a chest in to the neck, where clothes are to go over it."""
        up, az, r = self.neck.find(x - self._slid(x))
        top = np.interp(az, AZ, self.top, period=2 * np.pi)
        return self._out(x, r, np.minimum(self.neck.read(self.want, up, az) - r, 0) * conform_step(top - 0.2, top - 1.0, up))

    def normal(self, x):
        """Which way the finished neck faces at points on it."""
        up, az, _ = self.neck.find(x - self._slid(x))
        return Neck(self.want, self.neck.chin).normal(up, az)
