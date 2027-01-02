"""A smooth, bald skull for any head, and hair and hats moved onto it from other models.

Valve's heads have their hair modelled into the scalp, so taking it off leaves a lumpy, stretched
surface. Instead a clean dome is laid over the old scalp, which is pressed out of sight beneath it.
Hair and hats then travel between heads by keeping their height above the skull.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d, maximum_filter, minimum_filter1d
from scipy.spatial import cKDTree

from . import necks, paths, raster, wear
from .conform import CENTRE
from .geometry import similarity
from .wear import Extra, _unit, conform_step

LUM = np.array([0.3, 0.55, 0.15], np.float32)
# Heads whose hair is worth offering for other heads.
DONORS = {"female_01": "Tied back", "female_02": "Bun", "female_03": "Braids", "female_04": "Ponytail", "female_06": "Swept back",
          "female_07": "Cropped", "alyx": "Headband", "mossman": "Pinned up", "male_01": "Short curls", "male_02": "Short", "male_03": "Close crop",
          "male_05": "Side parting", "male_06": "Combed", "male_07": "Short and thick", "male_08": "Receding", "male_09": "Neat",
          "chell": "Long ponytail", "hostage_01": "Smooth", "hostage_02": "Side swept", "hostage_03": "Combed back",
          "gman": "Widow's peak", "breen": "Silver", "eli": "Grey crop"}
_CROWN = np.radians(100)
_TOP = np.array([0, np.sin(_CROWN), np.cos(_CROWN)])


def _terms(n):
    """Smooth functions of direction, symmetrical left to right."""
    x, y, z = np.abs(n[..., 0]) ** 2, n[..., 1], n[..., 2]
    return np.stack([y * 0 + 1, y, z, x, y * z, y * y, x * y, x * z, y**3, y * y * z, x * x, x * y * z, x * y * y], -1)


@lru_cache(maxsize=1)
def _guide():
    """The game's one shaved head, away from the ears and face: points and its landmarks."""
    from . import base

    ref = base.load("male_04")
    whole = p = ref.pos[np.unique(ref.face.tris)]
    p = p[wear._ear_zone(p, ref.lms) < 0.05]
    return p[(wear.coverage(p, ref.lms, 0.05) > 0.4)], ref.lms, whole


class Dome:
    """The bald skull of one head. Usable wherever `wear.Skull` is."""

    def __init__(self, L, face, warp=None, source=None, earless=False, neck=None):
        """L: finished landmarks. face: finished vertices of the face mesh, for meeting the skin at the hairline.
        warp, source: carry the guide skull through the same shape changes as the face. earless: hair that is part of
        the head hides its ears and hairline, so the skin there says nothing about the skull. neck: a `necks.Neck` to carry
        on down at the back, if the back of the neck is to be covered as well."""
        pts, lms, whole = _guide()
        s, R, t = similarity(lms[:468], (L if source is None else source)[:468])
        pts = s * pts @ R.T + t
        if warp is not None:
            pts = warp(pts)
        d = pts - CENTRE
        r = np.linalg.norm(d, axis=1)
        A = _terms(d / r[:, None])
        self.coef = np.linalg.solve(A.T @ A + 1e-3 * len(A) * np.diag(np.r_[0, np.full(A.shape[1] - 1, 1.0)]) * 0.02, A.T @ r)
        self.L = L
        self.edge = wear.hairline(L)
        d = face - CENTRE
        flap = (wear._ear_zone(face, L) > 0.3) & (np.linalg.norm(d, axis=1) - self._smooth(_unit(d)) > 0.7)
        self.skin = wear.Skull(face[~flap])  # without the ears themselves
        self.neck, self.nape = neck, neck is not None
        self.low = L[152, 1] - 8.5  # how far down the nape the cap reaches, when it does
        self.earless, self.cloth = earless, None  # cloth: points on clothing that is part of the head, which stays as it is
        self.side = (82, 100) if earless else (108, 130)  # degrees round from the face where covering the neck starts
        self.az = np.linspace(-np.pi, np.pi, 145)
        rim = wear._direction(self.az, self.edge(self.az))
        gap = self.skin.radius(rim) - self._smooth(rim)
        gap = np.clip(gap, -1.5, 1.2)
        if earless:
            gap = np.minimum(gap, 0.1)  # that is hair
        if self.nape:
            gap += (np.clip(neck.reach(CENTRE, rim) - self._smooth(rim), -4, 1.2) - gap) * conform_step(*np.radians([115, 140]), np.abs(self.az))
        self.gap = gaussian_filter1d(gap[:-1], 2.0, mode="wrap")
        self.gap = np.r_[self.gap, self.gap[0]]

    def _smooth(self, n):
        return _terms(n) @ self.coef

    def place(self, n):
        """(azimuth, how far from the crown, 0 at the top to 1 at the hairline and beyond it below)."""
        az = np.arctan2(n[..., 0], n[..., 2])
        low = wear._direction(az, self.edge(az))
        full = np.arccos(np.clip(low @ _TOP, -1, 1))
        return az, np.arccos(np.clip(n @ _TOP, -1, 1)) / np.maximum(full, 1e-3)

    def _at_rim(self, n, u):
        """The same direction, brought up to the hairline if it lies below."""
        az = np.arctan2(n[..., 0], n[..., 2])
        return np.where((u > 1)[..., None], wear._direction(az, self.edge(az)), n)

    def bald(self, n):
        """Radius of the dome, carried on past the hairline at the height it had there."""
        n = _unit(n)
        az, u = self.place(n)
        return self._smooth(self._at_rim(n, u)) + np.interp(az, self.az, self.gap) * conform_step(0.25, 1.0, u)

    def behind(self, az):
        """1 at the back of the neck, 0 at the sides and front."""
        return conform_step(*np.radians(self.side), np.abs(az)) if self.nape else 0 * az

    def radius(self, n):
        return self._radius(_unit(n))

    @wear._by_direction
    def _radius(self, n):
        az, u = self.place(n)
        w = self.behind(az)
        k = conform_step(0.94 - 0.08 * w, 1.06 + 0.1 * w, u)
        out = self.skin.radius(n)
        bald = self.bald(n)
        if self.earless:
            out = np.where(u < 1.3, np.minimum(out, bald), out)
        if self.nape:
            far = self.neck.reach(CENTRE, n)
            m = conform_step(9.5, 5.5, CENTRE[1] + n[..., 1] * far - self.neck.chin)  # behind the ears it is still skull
            out = out * (1 - w) + (bald + (far - bald) * m) * w
        return bald * (1 - k) + out * k

    def at(self, n, lift=0.0):
        n = _unit(n)
        return CENTRE + n * (self.radius(n) + lift)[..., None]

    def tuck(self, pos):
        """Keep what is below and behind hidden ears no wider than the jaw, narrowing down the neck."""
        if not self.earless:
            return pos
        jaw, lobe, chin = self.L[[58, 288]], self.L[[234, 454], 1].mean() - 1.0, self.L[152, 1]
        most = np.abs(jaw[:, 0]).mean() * np.interp(pos[..., 1], [chin, lobe], [0.84, 1.0])
        k = conform_step(jaw[:, 2].mean() + 0.3, jaw[:, 2].mean() - 1.5, pos[..., 2]) * conform_step(lobe + 1.5, lobe - 0.5, pos[..., 1])
        x = np.abs(pos[..., 0])
        over = np.maximum(x - most + 0.4, 0)
        x = x - k * np.maximum(over - 0.8 * (1 - np.exp(-over / 0.8)), 0)
        return np.concatenate([(np.sign(pos[..., 0]) * x)[..., None], pos[..., 1:]], -1)

    def press(self, pos):
        """Sink the old scalp just below the dome."""
        d = pos - CENTRE
        r = np.linalg.norm(d, axis=1)
        n = d / np.maximum(r, 1e-6)[:, None]
        az, u = self.place(n)
        # Hair hanging below the hairline at the back goes too, down into the neck.
        k = conform_step(1.02, 0.9, u)
        want = self.bald(n) - 0.35 * conform_step(0.99, 0.88, u)
        out = np.where(u < 1.02, r + np.minimum(want - r, 0) * k + np.maximum(want - r, 0) * k * (u < 0.96), r)
        if self.nape:
            near = conform_step(*np.radians([self.side[0] - 30, self.side[0] - 12]), np.abs(az)) * conform_step(1.05, 1.2, u) * (1 - wear._ear_zone(pos, self.L))
            w = self.behind(az) * (u > 0.8) * conform_step(self.low - 1.4, self.low - 0.3, pos[:, 1])
            out = out * (1 - w) + np.minimum(out, self.radius(n) - 0.45) * w
        if self.earless:  # a mass of hair over the ears
            zone = np.maximum(conform_step(0.0, 0.5, wear._ear_zone(pos, self.L)), conform_step(1.25, 1.12, u) * (1 - self.behind(az)))
            out = out * (1 - zone) + np.minimum(out, self.bald(n) - 0.05) * zone
            zone = conform_step(*np.radians([78, 90]), np.abs(az)) * conform_step(0.95, 1.05, u)  # and hanging below them
            out = out * (1 - zone) + np.minimum(out, self.neck.reach(CENTRE, n) - 0.05) * zone
        y = self.tuck(CENTRE + n * out[:, None])
        if self.nape:  # one shape with the cover where the two meet. Level, or folds of skin would pass each other
            up, way, far = self.neck.find(y)
            low = conform_step(6.5, 4.5, up)
            level = self.neck.radius(up, way)
            g = 1 + (np.clip(level - far, -0.8, 2.5 * low) * near * (1 - w) + np.minimum(level - 0.45 - far, 0) * w * low) / np.maximum(far, 1)
            mid = necks.middle(up)
            y[:, 0], y[:, 2] = y[:, 0] * g, mid + (y[:, 2] - mid) * g
        if self.nape:  # and forward, away from whatever covers it
            y[:, 2] += 1.4 * conform_step(*np.radians([116, 136]), np.abs(az)) * conform_step(0.9, 1.05, u) * conform_step(self.low - 2.2, self.low - 1.0, pos[:, 1])
        return y


def iron(b, pos, normal, dome):
    """Smooth the temples, where hair that is part of the head was pressed flat and lies on the face in separate layers.

    Returns (positions, normals). Points only move towards or away from the middle of the head, so layers that met still meet.
    """
    ids = np.unique(b.face.tris)
    x = pos[ids]
    d = x - CENTRE
    r = np.linalg.norm(d, axis=1)
    n = d / r[:, None]
    az, u = dome.place(n)
    if dome.earless:
        k = conform_step(*np.radians([28, 45]), np.abs(az)) * conform_step(*np.radians([112, 100]), np.abs(az)) * conform_step(1.8, 1.5, u)
        k *= conform_step(-3.0, -1.0, x[:, 1] - dome.L[[234, 454], 1].mean())  # not the neck below the ears
    else:  # a fringe that is part of the face leaves a step across the forehead
        k = conform_step(*np.radians([82, 68]), np.abs(az)) * conform_step(1.7, 1.45, u) * (1 - wear._ear_zone(x, dome.L))
        k *= conform_step(-0.5, 0.8, x[:, 1] - dome.L[[33, 263], 1].mean())
    for reach, m in _MARKS.items():
        k *= conform_step(reach, reach * 1.8, cKDTree(dome.L[m]).query(x)[0])
    on = np.flatnonzero(k > 0)
    shell = wear.solid(pos, b.face.tris) - CENTRE
    far = np.linalg.norm(shell, axis=1)
    near, i = cKDTree(shell / far[:, None]).query(n[on], k=160)
    top = far[i].max(1)
    w = np.exp(-((near / 0.09) ** 2)) * (far[i] > top[:, None] - 1.0) + 1e-9
    want = (far[i] * w).sum(1) / w.sum(1)
    want = np.where(r[on] < want - 0.5, want - 0.03, want)  # turned-in edges lie flat just beneath, or they leave a groove
    out, lit = pos.copy(), normal.copy()
    y = CENTRE + n[on] * (r[on] + (want - r[on]) * k[on])[:, None]
    out[ids[on]] = x[on] + dome.tuck(y) - dome.tuck(x[on])
    lit[ids] = raster.vertex_normals(out, b.face.tris, b.weld)[ids]
    q = out[ids]
    good = (lit[ids] * n).sum(1) > 0.3
    near, i = cKDTree(q[good]).query(q[on], k=16)
    w = np.exp(-((near / 1.0) ** 2)) + 1e-9
    even = _unit((lit[ids][good][i] * w[..., None]).sum(1))
    lit[ids[on]] = _unit(lit[ids[on]] + (even - lit[ids[on]]) * k[on][:, None])
    return out, lit


class Skin:
    """One smooth skin colour for every point on a head, read off the clean parts of the face.

    The scalp, the nape and wherever old hair was painted all take their colour from here, so they match by construction.
    """

    def __init__(self, tex, P, inside, L, stray=None):
        flat = P.reshape(-1, 3)
        near = np.flatnonzero(inside.ravel())[::3]
        x, c = flat[near], tex[..., :3].reshape(-1, 3)[near]
        core = cKDTree(L[:468]).query(x)[0] < 0.9
        core &= wear._ear_zone(x, L) < 0.05
        for reach, ids in _MARKS.items():
            core &= cKDTree(L[ids]).query(x)[0] > reach
        cheeks = skin_tone(tex[..., :3], P, inside, L)
        d = np.log(np.maximum(c, 0.02)) - np.log(np.maximum(cheeks, 0.02))
        lum = d @ LUM
        core &= (lum > -0.28) & (lum < 0.35) & (np.linalg.norm(d - lum[:, None], axis=1) < 0.2)  # no beard, shadow or shine
        if stray is not None:
            core &= stray.ravel()[near] < 0.15
        x, c = x[core], c[core]
        self.ok = len(x) > 300
        if not self.ok:
            self.tone = np.asarray(cheeks, np.float32)
            return
        # Averages over small cells, so pores and noise don't show up as patches.
        cell, inv, n = np.unique(np.round(x / 0.5).astype(int), axis=0, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        mean = lambda a: np.stack([np.bincount(inv, a[:, k]) / n for k in range(3)], 1)
        self.x, self.c = mean(x), mean(c)
        up = self.x[:, 1] > L[[33, 263], 1].mean() + 1.5
        med = lambda m: np.median(self.c[m], 0) if m.sum() > 10 else cheeks
        self.tone = np.asarray(0.45 * med(up) + 0.55 * med(~up), np.float32)  # the brow alone is brighter than the face looks
        self.tree = cKDTree(self.x)

    def __call__(self, q):
        q = np.asarray(q, float)
        flat = q.reshape(-1, 3)
        if not self.ok:
            return np.broadcast_to(self.tone, q.shape).astype(np.float32)
        d, i = self.tree.query(flat, k=min(48, len(self.x)))
        w = np.exp(-((d / (1.1 + 0.7 * d[:, :1])) ** 2))
        c = (self.c[i] * w[..., None]).sum(1) / w.sum(1)[:, None]
        k = conform_step(0.5, 5.0, d[:, :1])  # far from the face it is all one tone
        return (c + (self.tone - c) * k).reshape(q.shape).astype(np.float32)


# Brows, eyes, nostrils and lips are not plain skin. Distance in cm: landmarks.
_MARKS = {0.9: [70, 63, 105, 66, 107, 46, 53, 52, 65, 55, 300, 293, 334, 296, 336, 276, 283, 282, 295, 285, 33, 133, 159, 145, 263, 362, 386, 374],
          0.7: [98, 327, 2, 64, 294, 61, 291, 0, 17, 13, 14, 37, 267, 84, 314]}


def grain(size, seed, *amounts):
    """Skin's own unevenness: fine pores and broad mottling."""
    rng = np.random.default_rng(seed)
    out = np.zeros((size, size), np.float32)
    for s, a in zip((size / 1000, size / 60), amounts):
        g = gaussian_filter(rng.standard_normal((size, size)).astype(np.float32), s, mode="wrap")
        out += a * g / g.std()
    return out


def clean(img, P, inside, dome, spread):
    """Paint skin over the old scalp, its hairline and any hair that strayed onto the face. spread: a function of points, drawn over the texture."""
    L, size = dome.L, len(img)
    flat = P.reshape(-1, 3)
    n = _unit(P - CENTRE)
    az, u = dome.place(n)
    az = np.abs(az)
    tone = skin_tone(img, P, inside, L)
    stray = hairness(img, P, inside, L, tone)
    skin = Skin(img, P, inside, L, stray)
    want = spread(skin)
    d = np.log(np.maximum(raster.blur(img, size / 400), 0.02)) - np.log(np.maximum(want, 0.02))
    lum = d @ LUM
    odd = np.maximum(conform_step(-0.13, -0.3, lum), conform_step(0.09, 0.2, np.linalg.norm(d - lum[..., None], axis=-1)))
    side = conform_step(*np.radians([35, 60]), az)
    # All of the scalp, and a band below the hairline that is wider at the temples.
    band = conform_step(1.10 + 0.10 * side, 1.0 + 0.06 * side, u)
    marks = np.ones(len(flat), np.float32)
    for reach, ids in _MARKS.items():
        marks *= conform_step(reach * 0.8, reach * 1.2, cKDTree(L[ids]).query(flat)[0])
    # A lock lying right behind the brow's tail, where the eye socket is taken to end.
    past = conform_step(0.7, 1.1, np.minimum(L[300, 2], L[70, 2]) - P[..., 2]) * conform_step(0.3, 0.8, P[..., 1] - L[[33, 263], 1].mean())
    high = conform_step(2.1, 1.8, u) * conform_step(L[4, 1], L[4, 1] + 2.5, P[..., 1])  # stray hair: temples, forehead and beside the eyes
    if dome.earless:  # the shadow painted under hanging hair
        high = np.maximum(high, conform_step(*np.radians([48, 60]), az) * conform_step(0.5, -1.5, P[..., 1] - L[[234, 454], 1].mean()))
    dirt = raster.blur(maximum_filter((odd * high * marks.reshape(u.shape)).astype(np.float32), max(int(size / 90), 1)), size / 180)
    nape = conform_step(*np.radians([100, 118]), az)
    ears = wear._ear_zone(flat, L).reshape(u.shape)
    cloth = 1.0 if dome.cloth is None else conform_step(0.7, 1.1, cKDTree(dome.cloth).query(flat)[0]).reshape(u.shape)
    if not dome.earless:  # the ear itself stays, not the scalp just above and behind it
        out = np.linalg.norm(P - CENTRE, axis=-1) - dome.bald(n)
        ears = ears * np.maximum(conform_step(0.3, 0.7, out), conform_step(2.0, 1.0, P[..., 1] - L[[234, 454], 1].mean()) * conform_step(-0.8, -1.6, P[..., 2] - L[[234, 454], 2].mean()))
    else:
        hung = conform_step(*np.radians([74, 86]), az) * conform_step(-0.5, -2.5, P[..., 1] - L[[234, 454], 1].mean())  # painted hair below the ears
        nape, ears = np.maximum(np.maximum(nape, hung), conform_step(0.0, 0.3, ears)), 0 * ears
    k = np.maximum(np.maximum(band, nape), np.clip(1.4 * dirt, 0, 1) * (1 - wear.sockets(P, L) * (1 - past))) * (1 - ears) * inside
    soft = raster.blur(inside.astype(np.float32), size / 250)  # islands of the texture must not fade out at their own edges
    k = np.clip(raster.blur(k.astype(np.float32), size / 250) / np.maximum(soft, 0.1), 0, 1)[..., None]
    k = k * np.expand_dims(cloth, -1)
    fine = img / np.maximum(raster.blur(img, size / 300), 0.02) - 1
    rough = float(np.std((fine @ LUM)[(k[..., 0] < 0.02) & inside & (stray < 0.1)][::7])) if (k[..., 0] < 0.02).any() else 0.02
    want = want * (1 + grain(size, 12, min(rough, 0.035), 0.012)[..., None])
    return np.clip(img + (want - img) * k, 0, 1).astype(np.float32)


ROWS, COLS, SKIRT = 29, 72, 10
_END = 1.5  # the lowest row's place in the texture


# How much hair colour shows on the bare scalp of each style.
SHADE = {"bald": 0.0, "none": 0.13, "buzz": 0.72, "borrow": 0.95}


def grown(az, u, edge=1.0):
    """0..1: does short hair grow here, on the smooth head? Down to `edge` above the face."""
    return conform_step(0.01, -0.08, u - (1 - (1 - edge) * conform_step(np.radians(75), np.radians(45), np.abs(az))))


def cap(dome: Dome, skin: Skin, colour, shade, size=512, gloss=0.35, face=None, edge=1.0, painted=None) -> Extra:
    """The dome as geometry, painted to carry on from the skin around it.

    shade: how much hair colour shows through, 0 to 1, down to `edge`. face: (points, normals for lighting, true normals)
    of the skin, so light falls evenly across the join. painted: hair to draw on it, as a function of points.
    """
    from .texture import _fill

    u = np.r_[np.linspace(0, 0.9, ROWS - 7), 0.93, 0.96, 0.985, 1.005, 1.025, 1.05, 1.08][:, None] * np.ones(COLS + 1)
    az = np.linspace(-np.pi, np.pi, COLS + 1)
    low = wear._direction(az, dome.edge(az))
    full = np.arccos(np.clip(low @ _TOP, -1, 1))

    def direction(u):
        a = u * full
        return _unit((np.sin(full - a)[..., None] * _TOP + np.sin(a)[..., None] * low) / np.sin(full)[..., None])

    aft = dome.behind(az)
    if dome.nape:  # straight down the neck there is nothing to hit, so leave off before that
        many = np.linspace(0.6, 1.08, 49)[:, None] * np.ones(COLS + 1)
        n = direction(many)
        high = (CENTRE + n * dome.radius(n)[..., None])[..., 1] > dome.neck.chin + 4
        last = np.where(high.all(0), 1.08, many[high.argmin(0), 0])
        last = minimum_filter1d(last[:-1], 5, mode="wrap")
        last = gaussian_filter1d(last, 1.5, mode="wrap")
        u = u * np.append(last, last[0]) / 1.08
    n = direction(u)
    lift = np.interp(u, [0, 0.9, 1.0, 1.08], [0, 0.02, 0.05, -0.22]) * (1 - aft) + np.interp(u, [0, 0.9, 1.0], [0, 0.02, 0.06]) * aft
    smooth = dome.tuck(CENTRE + n * dome.radius(n)[..., None])
    P_, v, bare = smooth + n * lift[..., None], u, 0 * u  # bare: 1 where no hair is drawn
    if dome.nape:  # carry on down the back of the neck, into the collar
        reach = 1.0 * (np.abs(az) > np.radians(dome.side[0] - 13))  # its straight edge carries on inside the skin, so no gap opens
        up, way, far = dome.neck.find(smooth[-1])
        k = np.linspace(0, 1, SKIRT + 1)[1:, None]
        down = up + np.minimum(dome.low - dome.neck.chin - up, -0.5) * reach * k
        way = np.broadcast_to(way, down.shape)
        off = (far - dome.neck.radius(up, way[0])) * np.exp(-(((up - down) / 1.5) ** 2))
        more = dome.neck.at(down, way, off)
        out = np.stack([np.sin(way), 0 * way, np.cos(way)], -1)
        under = 0.06 - 0.31 * conform_step(0.6, 0.0, aft) - 0.4 * conform_step(*np.radians([dome.side[0] + 3, dome.side[0] - 6]), np.abs(az))
        hide = lift[-1] + (under - lift[-1]) * np.minimum(3 * k, 1)
        P_, smooth, n = np.concatenate([P_, more + out * hide[..., None]]), np.concatenate([smooth, more]), np.concatenate([n, out])
        v = np.concatenate([u, u[-1] + (_END - u[-1]) * k])  # all that is left of the texture goes on the neck
        u = np.concatenate([u, 1.08 + 0.3 * reach * k])
        bare = np.concatenate([bare, conform_step(0.0, 0.25, k) * np.ones(COLS + 1)])  # down a neck one strand would be drawn out into a stripe
    uv = np.stack(np.broadcast_arrays(az[None] / (2 * np.pi) + 0.5, v / _END * 0.98 + 0.01), -1)
    pos, uv, tris = wear._sheet(P_, uv, n)
    if dome.nape:  # further forward their own neck is still there, so it needs no cover
        idle = ((v > 1.081) & (reach < 0.5)).ravel()
        tris = tris[~idle[tris].any(1)]

    # Its colour at every texel comes from the same place as the skin around it.
    y, x = np.mgrid[:size, :size]
    A = (x + 0.5) / size
    U = np.clip(((y + 0.5) / size - 0.01) / 0.98, 0, 1) * _END
    ids, bary, _ = raster.rasterize(np.c_[uv * size, np.zeros(len(uv))], tris, size, size)
    img = _fill(raster.interpolate(ids, bary, tris, skin(smooth.reshape(-1, 3))), ids >= 0)
    fine, blotch = grain(size, 9, 1.0), grain(size, 8, 0, 1.0)
    calm = conform_step(0.05, 0.4, U)[..., None]  # the map is stretched at the crown
    img = img * (1 + (0.02 * fine + 0.012 * blotch)[..., None] * calm)
    if shade > 0:
        cover = grown((A - 0.5) * 2 * np.pi, U + 0.012 * blotch, edge)
        speck = np.clip(shade + 0.35 * fine * shade * (1 - shade) * calm[..., 0], 0, 1)
        img = img + (np.asarray(colour, np.float32) * (0.95 + 0.1 * fine * calm[..., 0])[..., None] - img) * (cover * speck)[..., None]
    if painted is not None:
        c, a = painted(_fill(raster.interpolate(ids, bary, tris, smooth.reshape(-1, 3)), ids >= 0))
        a = a * (1 - raster.interpolate(ids, bary, tris, bare.reshape(-1, 1))[..., 0] * (ids >= 0))
        img = img + (c - img) * a[..., None]
    alpha = np.full((size, size), gloss, np.float32)
    e = wear.finish(Extra("scalp", pos, None, uv, tris, np.dstack([np.clip(img, 0, 1), alpha]).astype(np.float32), "skin", np.zeros(len(pos))))
    _, weld = np.unique(np.round(smooth.reshape(-1, 3), 3), axis=0, return_inverse=True)
    e.normal = raster.vertex_normals(smooth.reshape(-1, 3), e.tris, weld.ravel())
    if face is not None:
        near, i = cKDTree(face[0]).query(smooth.reshape(-1, 3), k=5)
        g = 1 / np.maximum(near, 0.05) ** 2
        there = _unit((face[1][i] * g[..., None]).sum(1))
        k = (conform_step(0.93, 1.04, u) * conform_step(0.85, 0.35, aft)).ravel() * conform_step(1.6, 0.8, near[:, 0]) * ((there * e.normal).sum(1) > 0.5)
        e.normal = _unit(e.normal + (there - e.normal) * k[:, None])
    return e


NO_EARS = ("female_06", "female_07", "mossman")  # hidden under hair that is part of the head itself


@lru_cache(maxsize=1)
def _ears():
    """A pair of ears from another head: (its landmarks, dome, vertices, uv, triangles, texture, skin colour)."""
    from . import base

    b = base.load("female_01")
    rgb, P, inside = _lifted(b)
    dome = Dome(b.lms, b.pos[np.unique(b.face.tris)])
    d = b.pos - CENTRE
    zone = wear._ear_zone(b.pos, b.lms)
    pos = b.pos - _unit(d) * (0.5 * conform_step(0.6, 0.35, zone) * conform_step(0.7, 0.3, np.linalg.norm(d, axis=1) - dome.radius(d)))[:, None]  # its edge goes under the skin
    t = b.face.tris
    out = np.linalg.norm(d, axis=1) - dome.radius(d)
    t = t[(out[t].max(1) > 0.25) | (b.pos[t][..., 1].mean(1) < b.lms[[234, 454], 1].mean() + 1.1)]  # not the scalp above them
    t = t[(zone[t] > 0.35).all(1) & (b.pos[t][..., 2].mean(1) < b.lms[[234, 454], 2].mean() - 0.7)]
    # Hair painted above and behind the ear becomes skin.
    tone = skin_tone(rgb, P, inside, b.lms)
    lum = np.log(np.maximum(rgb, 0.02)) @ LUM - np.log(np.maximum(tone, 0.02)) @ LUM
    hair = conform_step(-0.5, -0.9, lum) * conform_step(0.6, 1.2, P[..., 1] - b.lms[[234, 454], 1].mean()) * inside
    hair = np.clip(2 * raster.blur(maximum_filter(hair, 5).astype(np.float32), 2), 0, 1)[..., None]
    rgb = rgb * (1 - hair) + tone * 0.9 * hair
    return b.lms, dome, pos, b.mdl.verts["uv"].astype(float), t, rgb, skin_tone(rgb, P, inside, b.lms)


def ears(dome: Dome, tone, face) -> Extra:
    """Ears for a head that has none. tone: the skin colour beside them. face: points on the head's skin, which stays beneath them."""
    L, src, p, uv, tris, rgb, skin = _ears()
    ids = np.unique(tris)
    q = p.copy()
    s, R, t = similarity(L[:468], dome.L[:468])
    q[ids] = s * p[ids] @ R.T + t
    for side in (-1, 1):  # moved whole, to stand as far off this skull as off its own
        i = ids[np.sign(p[ids, 0]) == side]
        n = _unit(q[i] - CENTRE)
        was = s * (CENTRE + _unit(p[i] - CENTRE) * src.radius(p[i] - CENTRE)[:, None]) @ R.T + t
        q[i] += np.median(CENTRE + n * dome.bald(n)[:, None] - was, 0) + [0.75 * side, 0, 0]
        skin_ = face[(face[:, 0] * side > 3) & (np.abs(face[:, 2] - q[i, 2].mean()) < 4)]
        out = i[(p[i, 0] * side) > np.median(p[i, 0] * side)]
        if len(skin_):
            far, k = cKDTree(skin_[:, 1:]).query(q[out, 1:])
            if (far < 1).sum() > 3:
                q[i, 0] += side * np.clip(np.percentile((skin_[k, 0] * side - q[out, 0] * side)[far < 1], 90) + 0.25, 0, 1.2)
    tex = np.clip(rgb * (np.asarray(tone, np.float32) / np.maximum(skin, 0.05)), 0, 1)
    return _piece("ears", q, uv, tris, np.dstack([tex, np.full(tex.shape[:2], 0.35)]).astype(np.float32), look="skin")


def jaw_wall(b, pos, normal, texture):
    """Closes the open back of a jaw that is only a shell, or None. texture: a plain skin sheet."""
    w = b.weld[b.face.tris]
    t = b.face.tris
    edges, ends = np.concatenate([w[:, [0, 1]], w[:, [1, 2]], w[:, [2, 0]]]), np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    _, i, n = np.unique(np.sort(edges, 1), axis=0, return_index=True, return_counts=True)
    ends = ends[i[n == 1]]
    q = b.pos[ends].mean(1)
    chin = b.lms[152, 1]
    ends = ends[(np.abs(q[:, 0]) > 2) & (q[:, 1] > chin - 3) & (q[:, 1] < b.lms[[234, 454], 1].mean() - 1) & (q[:, 2] > -13) & (q[:, 2] < 0)]
    if not len(ends):
        return None
    a = pos[ends].reshape(-1, 3)
    steps = [a * [k, 1, 1] + [0, 0.25 * (1 - k), 0.8 * (1 - k)] for k in (0.995, 0.65, 0.3)]
    m = len(a)
    quad = np.arange(0, m, 2)[:, None] + np.array([[0, 1, m + 1], [0, m + 1, m]])[:, None].reshape(2, 1, 3)
    tris = np.concatenate([quad.reshape(-1, 3), quad.reshape(-1, 3) + m])
    p = np.concatenate(steps)
    tris = np.concatenate([tris, tris[:, ::-1] + len(p)])  # both sides
    p = np.concatenate([p, p])
    sheet = np.dstack([texture[..., :3], np.full(texture.shape[:2], 0.35, np.float32)]).astype(np.float32)
    e = Extra("jaw", p, None, np.random.default_rng(2).random((len(p), 2)) * 0.2 + 0.4, tris, sheet, "skin", np.zeros(len(p)))
    # Lit like the jaw it hangs from, so its edge doesn't catch the light.
    near = np.unique(b.face.tris)
    e.normal = _unit(normal[near][cKDTree(pos[near]).query(np.tile(a, (len(p) // len(a), 1)), k=4)[1]].mean(1))
    return e


# -- what is hair on a stock head -----------------------------------------------------------------
@dataclass
class Donor:
    """Hair lifted off a head: pieces in the donor's own face space."""

    L: np.ndarray
    dome: Dome
    pieces: list  # [(pos, uv, tris, RGBA texture)]
    title: str = ""  # the addon it came from, if any
    paint: tuple | None = None  # hair painted on the scalp: (directions, colours, 0..1 how much)

    def colour(self):
        """Its own average colour."""
        seen = []
        for _, uv, t, tex in self.pieces:
            at = uv[np.unique(t)] % 1 * [tex.shape[1] - 1, tex.shape[0] - 1]
            c = tex[at[:, 1].astype(int), at[:, 0].astype(int)]
            seen.append(c[c[:, 3] > 0.4][:, :3])
        seen = np.concatenate(seen or [np.zeros((0, 3))])
        return tuple(float(x) for x in np.median(seen, 0)) if len(seen) > 10 else None


def _lifted(b, size=1024):
    """Base textures and points at a comfortable size: (rgb, surface point, inside)."""
    from .texture import uv_layout

    src = b.textures[b.face_mesh]
    im = Image.fromarray((np.clip(src[..., :3], 0, 1) * 255).astype("u1")).resize((size, size), Image.LANCZOS)
    ids, bary = uv_layout(b, b.face, size)
    return np.asarray(im, np.float32) / 255, raster.interpolate(ids, bary, b.face.tris, b.pos), ids >= 0


def _grows(P, L):
    """(where scalp hair and sideburns can be, the ears), 0..1."""
    # Hair reaches right down to the top of the ear, which is skin-coloured and so tells itself apart.
    ears = wear._ear_zone(P.reshape(-1, 3), L).reshape(P.shape[:2]) * conform_step(1.9, 0.9, P[..., 1] - L[[234, 454], 1].mean())
    where = wear.coverage(P + [0, 1.6, 0], L, 0.12)  # locks reach a little below the usual hairline
    burn = wear.beard_zone(P, L)[1]
    behind = conform_step(-4.0, -6.5, P[..., 2] - L[[234, 454], 2].mean() + 0.0) * conform_step(L[152, 1] - 8, L[152, 1] - 6, P[..., 1])
    return np.clip(np.maximum(np.maximum(where, burn), behind), 0, 1), ears


def hair_colour(d):
    """0..1: could this be hair, going by colour alone? d: how it differs from skin, as powers of e."""
    lum = d @ LUM
    chroma = np.linalg.norm(d - lum[..., None], axis=-1)
    other = np.maximum(conform_step(-0.42, -0.85, lum), conform_step(0.16, 0.34, chroma) * conform_step(-1.2, -0.1, lum + 0.9))
    return np.maximum(other, conform_step(0.25, 0.45, lum) * conform_step(0.10, 0.2, chroma))  # white hair


def hairness(rgb, P, inside, L, skin):
    """0..1 for each texel: scalp hair and sideburns, told from skin by colour. Never brows, ears or beard."""
    size = len(rgb)
    log = lambda a: np.log(np.maximum(a, 0.03))
    region, ears = _grows(P, L)
    m = hair_colour(log(rgb) - log(np.asarray(skin, np.float32))) * region * (1 - ears) * (1 - wear.sockets(P, L)) * inside
    return np.clip(raster.blur(m, size / 700), 0, 1)


SHAVED = ("male_04", "monk")  # what shows on their scalps is a shadow, not hair


@dataclass
class Strands:
    """What is hair in a head's own texture, for giving it another colour."""

    much: np.ndarray  # 0..1: how much of each texel is hair rather than the skin between or beside it
    near: np.ndarray  # the colour of the hair around there, with no skin mixed in
    level: tuple  # how light it is on average, and how much its strands differ from those around them
    within: np.ndarray  # 0 at the hairline to 1 a little way in
    gone: np.ndarray  # 0..1: hair painted on the backs of the ears, which skin should cover


def unmix(rgb, P, inside, L, key="", female=False, flap=None):
    """Tell hair from the skin showing through it and beside it. Returns Strands, or None without hair.

    flap: 0..1, the ears themselves. The game stretches the hair beside them over their backs.
    """
    import cv2
    from scipy.ndimage import distance_transform_edt, label

    from .texture import _fill

    size, on = len(rgb), inside.astype(np.float32)
    even = lambda x, s: raster.blur((x * on).astype(np.float32), s) / np.maximum(raster.blur(on, s), 0.1)
    region, ears = _grows(P, L)
    may = (1 - wear.sockets(P, L)) * inside * (1 - _not_hair(rgb, P, L, even, key))
    skin = skin_tone(rgb, P, inside, L)
    d = np.log(np.maximum(rgb, 0.03)) - np.log(skin)
    lum = d @ LUM
    odd = np.linalg.norm(d - lum[..., None], axis=-1)
    colourful = lambda c: 1 - c.min(-1) / np.maximum(c.max(-1), 0.02)
    grey = conform_step(0.86, 0.66, even(colourful(rgb), size / 500) / max(colourful(skin), 0.02)) * conform_step(-0.7, -0.4, lum)  # as light as skin, but paler
    fine = lum - even(lum, size / 250)
    grey = grey * conform_step(0.045, 0.075, np.sqrt(np.maximum(even(fine**2, size / 150), 0)))  # a bald patch shines just as pale, but smoothly
    grey = grey * float(conform_step(0.28, 0.34, colourful(skin)))  # on skin as pale as G-Man's that says nothing
    m = np.maximum(hair_colour(d), grey) * region * (1 - ears) * may
    # Creases in the forehead and shadows on the ears are dark too, but lie apart from the hair.
    part, n = label(raster.blur((m > 0.5).astype(np.float32), size / 700) > 0.3)
    area = np.bincount(part.ravel(), minlength=n + 1)
    big = (area >= 0.004 * inside.sum())[part] & (part > 0)
    core = (raster.blur((big & (m > 0.5)).astype(np.float32), size / 600) > 0.85) & inside
    far = distance_transform_edt(~core) * 40 / size  # cm, roughly
    clean = inside & (far > 0.5) & (m < 0.05) & (ears < 0.1) & (np.abs(lum) < 0.35) & (odd < 0.25)
    if core.sum() < 0.01 * inside.sum() or clean.sum() < 200:
        return None
    deep = distance_transform_edt(core) * 40 / size > 0.4  # the colour well inside, as hair thins out towards its edge
    deep = deep | (core & (distance_transform_edt(~deep) * 40 / size > 1.2)) if deep.any() else core
    hair, bare = (raster.blur(_fill(rgb, at), size / 120) for at in (deep, clean))
    way = hair - bare
    apart = np.linalg.norm(way, axis=-1)
    a = ((rgb - bare) * way).sum(-1) / np.maximum(apart, 0.02) ** 2
    a = np.clip((a - 0.15) / 0.65, 0, 1)
    sure = conform_step(0.08, 0.2, apart)  # fair hair on fair skin is told apart by more than brightness
    a = np.maximum(a * sure + m * (1 - sure), grey)
    a = np.maximum(a, big * m * conform_step(-0.55, -0.95, lum))  # darker strands than those around them
    a = np.maximum(a, conform_step(0.6, 0.85, even(a, size / 90)))  # a pale strand among hair is hair
    gaps, n = label((a < 0.5) & inside)
    small = np.bincount(gaps.ravel(), minlength=n + 1) < 0.002 * inside.sum()
    small[0] = False
    a = np.where(small[gaps], np.maximum(a, 0.9), a)
    # Round the ears only a whole mass of hair that joins on to the rest. Long hair hangs further down as well.
    disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
    mass = cv2.morphologyEx(((a > 0.6) & (may > 0.5)).astype("u1"), cv2.MORPH_OPEN, disc(size // 110))
    joined, _ = label(mass)
    mass = np.isin(joined, np.unique(joined[core & (joined > 0)])) & (joined > 0)
    mass = raster.blur(cv2.dilate(mass.astype("u1"), disc(size // 300)).astype(np.float32), size / 400)
    nape = conform_step(-0.5, -1.5, P[..., 2] - L[[234, 454], 2].mean()) * conform_step(L[152, 1] - 2, L[152, 1], P[..., 1])
    a = a * np.maximum(region * (1 - ears) * conform_step(0.9, 0.4, far), mass * (1 if female else np.maximum(np.maximum(region, ears), nape))) * may
    a = a * _both_sides(a, P, inside, even)
    gone = np.zeros_like(a) if flap is None else a * flap
    a = a - gone
    within = conform_step(0.1, 0.8, distance_transform_edt(a > 0.5) * 40 / size)
    return Strands(a.astype(np.float32), hair.astype(np.float32), _level(_light(rgb), _light(hair), a > 0.9), within.astype(np.float32), gone.astype(np.float32))


def _both_sides(a, P, inside, even):
    """0 where only one side of a balding crown counts as having hair, for the few strands left there."""
    few = np.s_[::6, ::6]
    on, broad = inside[few], even(a, len(a) / 60)[few]
    q = P[few][on]
    crown = (q[:, 1] > 8) & (np.abs(q[:, 0]) < 4)
    if not crown.any() or (broad[on][crown] < 0.3).mean() < 0.25:
        return 1
    other = broad[on][cKDTree(q).query(q * [-1, 1, 1])[1]]
    k = np.ones_like(broad)
    k[on] = np.maximum(conform_step(0.1, 0.4, other), conform_step(7.0, 6.0, q[:, 1]))  # partings and fringes aside
    return _fit(k.astype(np.float32), len(a))


def _not_hair(rgb, P, L, even, key):
    """0..1: what the game's artists painted on among the hair: Alyx's headband, Barney's collar and the shade under Odessa's hat."""
    size = len(rgb)
    if key == "alyx":
        return conform_step(0.085, 0.13, even(rgb @ LUM, size / 200)) * wear.coverage(P + [0, 2.0, 0], L, 0.1)
    if key == "barney":
        return np.broadcast_to(conform_step(0.582, 0.594, (np.arange(size) + 0.5) / size)[:, None], rgb.shape[:2])
    if key == "odessa":
        black = raster.blur(maximum_filter((rgb @ LUM < 0.1).astype(np.float32), size // 50), size / 200)
        return np.maximum(np.clip(2 * black, 0, 1), conform_step(-2.0, -1.0, P[..., 2] - L[[234, 454], 2].mean()))
    return np.zeros(rgb.shape[:2], np.float32)


@lru_cache(maxsize=32)
def _strands(key, tag):
    from . import base

    b = base.load(key)
    if key in SHAVED:
        return None
    rgb, P, inside = _lifted(b, 768)
    flap = None
    if key not in NO_EARS:
        n = _unit(P - CENTRE)
        out = np.linalg.norm(P - CENTRE, axis=-1) - Dome(b.lms, b.pos[np.unique(b.face.tris)]).bald(n)
        flap = conform_step(0.5, 0.9, out) * (wear._ear_zone(P.reshape(-1, 3), b.lms).reshape(inside.shape) > 0.05)
    return unmix(rgb, P, inside, b.lms, key, base.is_female(key), flap)


def _fit(a, size):
    import cv2

    return a if len(a) == size else cv2.resize(a, (size, size), interpolation=cv2.INTER_AREA if size < len(a) else cv2.INTER_LINEAR)


def recolour(b, img, inside, own, colour):
    """A finished face with the base head's own hair in another colour. own: the head's texture as it came, at the same size."""
    from .texture import _fill

    s, size = _strands(b.key, b.tag), len(img)
    if s is None:
        return img
    a, near = _fit(s.much, size), _fit(s.near, size)
    gone = _fit(s.gone, size)
    bare = inside & (a < 0.01) & (gone < 0.01)
    if bare.sum() < 200:
        bare = inside
    cut = size // 8  # no hair is mixed with skin from further off than this
    skin = raster.blur(_fill(img, bare), cut / 16)
    k = np.maximum(conform_step(0.0, 0.35, a), conform_step(0.0, 0.5, gone))[..., None]
    under = img + (skin - img) * k  # without the shade of the old hair
    return np.clip(under + (_shaded(own, near, a, _fit(s.within, size), s.level, colour) - under) * a[..., None], 0, 1).astype(np.float32)


def _shaded(rgb, near, a, within, level, colour):
    """Hair in a new colour, as light and dark as its strands are. What is half skin takes the shade of the hair beside it."""
    lum, around = _light(raster.blur(rgb, len(rgb) / 1300)), _light(near)
    broad = around - level[0]
    off = (lum - around) * conform_step(0.5, 0.95, a)
    edge = np.where(broad > 0, around - broad * (1 - within), around)  # what is light at the hairline is skin, not a strand
    return _tone(edge + np.where(off > 0, off * within, off), edge, level, colour)


def _light(rgb):
    return np.log(rgb @ LUM + 0.045)  # the specks in hair that is all but black aren't strands


def _level(lum, around, on):
    return (float(np.median(around[on])), float((lum - around)[on].std())) if on.sum() > 50 else (-1.6, 0.3)


def skin_tone(rgb, P, inside, L):
    d = cKDTree(L[[50, 280, 205, 425]]).query(P.reshape(-1, 3), distance_upper_bound=1.2)[0].reshape(P.shape[:2])
    sel = inside & (d < 1.2)
    return np.median(rgb[sel], 0) if sel.sum() > 50 else np.array([0.45, 0.33, 0.27])


@lru_cache(maxsize=32)
def donor(key: str, size=1024) -> Donor:
    """The hair of one of the game's own heads. size: detail to work at, less being quicker."""
    from . import base

    return donor_of(base.load(key), size=size)


def donor_of(b, title="", size=1024) -> Donor:
    """The hair of any measured head, whether painted on, part of the head or a piece of its own."""
    from .texture import _fill

    L = b.lms
    rgb, P, inside = _lifted(b, size)
    skin = skin_tone(rgb, P, inside, L)
    m = hairness(rgb, P, inside, L, skin)
    if (s := _strands(b.key, b.tag)) is not None:  # its edge is half skin, which would show as a bright rim in another colour
        near = _fit(s.near, size)
        rgb = near + (rgb - near) * conform_step(0.5, 0.95, _fit(s.much, size))[..., None] * (m > 0.02)[..., None] + (rgb - near) * (m <= 0.02)[..., None]
    dome = Dome(L, b.pos[np.unique(b.face.tris)])
    # Bright strands can pass for skin. On a full head of hair, everything well inside the hairline is hair.
    top = conform_step(0.88, 0.76, dome.place(_unit(P - CENTRE))[1]) * inside
    if (m * top).sum() > 0.6 * top.sum():
        m = np.maximum(m, top)
    m = _tidy_edge(m, inside)
    # Its edge is speckled at the temples, where hair thins out. Even that out, and leave sideburns to be drawn on the skin.
    on = inside.astype(np.float32)
    even = lambda s: raster.blur((m * on).astype(np.float32), s) / np.maximum(raster.blur(on, s), 0.1)
    az = np.abs(np.arctan2(P[..., 0] - CENTRE[0], P[..., 2] - CENTRE[2]))
    ear = L[[234, 454]].mean(0)
    side = conform_step(*np.radians([35, 55]), az) * conform_step(-3.0, -1.5, P[..., 2] - ear[2])
    m = np.where(inside, even(size / 300) * (1 - side) + even(size / 110) * side, m).astype(np.float32)
    m = _tidy_edge(m, inside, 0.006)
    burn = side * conform_step(3.2, 2.2, P[..., 1] - ear[1])
    drawn = m * (1 - burn) + 0.42 * even(size / 45) * burn * conform_step(-0.5, 2.0, P[..., 1] - ear[1])
    m = _tidy_edge(m * (1 - burn), inside)
    low = L[152, 1] - (0.8 if b.key.startswith(("male", "hostage")) else 2.6)
    m = m * conform_step(low, low + 1, P[..., 1])  # shadows under a collar are not hair
    m = _tidy_edge(m, inside, 0.006)
    uv = b.mdl.verts["uv"].astype(float)
    t = b.face.tris
    # A triangle belongs if any part of it shows hair.
    wide = maximum_filter(m, 7)
    k = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.5, 0.5, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [1 / 3, 1 / 3, 1 / 3]])
    at = np.clip(((np.einsum("kj,njc->nkc", k, uv[t]) % 1) * size).astype(int), 0, size - 1)
    use = (wide[at[..., 1], at[..., 0]] > 0.45).any(1)
    # Past the last strands goes the general colour of the hair there. Single strands drawn out that far would be stripes.
    sure = inside & (m > 0.75)
    w = sure.astype(np.float32)
    colour = _fill(raster.blur(rgb * w[..., None], size / 110) / np.maximum(raster.blur(w, size / 110), 1e-3)[..., None], sure)
    soft = conform_step(0.45, 0.85, m)[..., None]
    tex = np.dstack([rgb * soft + colour * (1 - soft), conform_step(0.25, 0.75, m)]).astype(np.float32)
    pieces = [(b.pos, uv, t[use], tex)] if use.sum() > 20 else []
    for i, (me, kind) in enumerate(zip(b.mdl.meshes, b.kinds)):
        if kind == "hair" and len(me.tris) and i in b.textures:
            x = b.textures[i]
            pieces.append((b.pos, uv, me.tris, x if x.shape[2] > 3 and b.see_through(i) else np.dstack([x[..., :3], np.ones(x.shape[:2], np.float32)])))
    at = np.flatnonzero(inside)[::2]
    d = _unit(P.reshape(-1, 3)[at] - CENTRE)
    paint = (d, tex.reshape(-1, 4)[at, :3], drawn.ravel()[at]) if pieces and use.sum() > 20 else None
    return Donor(L, dome, pieces, title, paint)


def _tidy_edge(m, inside, fleck=0.0006):
    """Drop flecks of hair lying off on their own, and pinholes in it."""
    from scipy.ndimage import label

    for what, value, least in ((m > 0.25, 0.0, fleck), ((m <= 0.75) & inside, 1.0, 0.0006)):
        part, n = label(what)
        if n > 1:
            small = np.bincount(part.ravel(), minlength=n + 1) < least * inside.sum()
            small[0] = False
            m = np.where(small[part], value, m)
    return m


def _onto(x, src: Dome, dst: Dome, fit, sink=0.14):
    """Move points between skulls, keeping their height above the scalp. fit: similarity from src's space to dst's."""
    s, R, t = fit
    d0 = x - CENTRE
    n0 = _unit(d0)
    high = (np.linalg.norm(d0, axis=1) - src.radius(n0)) * s
    d = s * x @ R.T + t - CENTRE
    r = np.linalg.norm(d, axis=1)
    n = d / np.maximum(r, 1e-6)[:, None]
    _, u = dst.place(n)
    lay = dst.radius(n) + np.maximum(high, sink)
    # Tails and long locks have left the scalp: they shift by the difference where they left it.
    a = np.arctan2(n[:, 0], n[:, 2])
    edge = np.where((u > 1)[:, None], wear._direction(a, dst.edge(a)), n)
    shift = r + dst.bald(edge) - (np.linalg.norm(s * (CENTRE + edge * src.bald(edge)[:, None]) @ R.T + t - CENTRE, axis=1))
    free = conform_step(0.9, 2.6, high) * conform_step(0.9, 1.15, u)
    out = CENTRE + n * (lay * (1 - free) + np.maximum(shift, lay) * free)[:, None]
    if dst.nape:  # down the neck it keeps its height from the ground, and goes straight out
        up, way, _ = dst.neck.find(CENTRE + d)
        level = dst.neck.at(up, way, np.maximum(high * np.hypot(n[:, 0], n[:, 2]), sink))
        out += (level - out) * (conform_step(5, 3, up) * dst.behind(way) * conform_step(3, 1, high))[:, None]
    return out, free


def tinted(tex, colour, strength=1.0):
    """Recolour hair, keeping its light and dark strands."""
    if colour is None:
        return tex
    out = tex.copy()
    out[..., :3] = dye(tex[..., :3], tex[..., 3] > 0.5, colour) * strength + tex[..., :3] * (1 - strength)
    return out


def dye(rgb, on, colour):
    """Hair in a new colour. `on`: which texels are hair, to judge how light and dark its strands are."""
    lum, w = _light(rgb), on.astype(np.float32) + 1e-3
    if lum.ndim == 1:  # loose points rather than a texture
        around = np.full_like(lum, lum[on].mean() if on.any() else -1.6)
    else:
        around = raster.blur((lum * w).astype(np.float32), len(rgb) / 120) / np.maximum(raster.blur(w, len(rgb) / 120), 1e-3)
    return _tone(lum, around, _level(lum, around, on), colour)


def _tone(lum, around, level, colour):
    """Every strand keeps its shade; broad light and dark patches mostly go, or they would show as blotches in a bright colour."""
    mean, fine = level
    colour = np.maximum(np.asarray(colour, np.float32), 0.02)
    fair = conform_step(0.05, 0.4, float(colour @ LUM))  # the strands of fair hair differ less than those of black hair do
    v = 0.3 * (1 - 0.4 * fair) * (around - mean) + (lum - around) * min((0.24 - 0.15 * fair) / max(fine, 0.06), 1.5)
    most = 0.48 - 0.24 * fair
    v = most * np.tanh(v / most)
    light = colour.max() * 0.88 * np.exp(v)
    shown = np.where(light > 0.7, 0.95 - 0.25 * np.exp(np.minimum(0.7 - light, 0) / 0.25), light)  # never flat, however bright the colour
    sheen = (0.35 * (light - shown) + 0.05 * np.maximum(v, 0))[..., None]
    warm = np.minimum(v, 0)[..., None] * np.array([0, 0.45, 0.6]) * max(float(colour[0] - colour[2]), 0)  # fair hair is golden in the shade, not green
    dyed = colour / colour.max() * shown[..., None] * np.exp(warm)
    return np.clip(dyed + sheen * (1 - dyed), 0, 1).astype(np.float32)


def _piece(name, pos, uv, tris, tex, loose=None, look="hair"):
    """One Extra from part of a bigger mesh, wound and lit outwards."""
    used, inv = np.unique(tris, return_inverse=True)
    p, tris = pos[used], inv.reshape(-1, 3)
    fn = np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]])
    if (fn * (p[tris].mean(1) - CENTRE)).sum() < 0:
        tris = tris[:, ::-1]
    return wear.finish(Extra(name, p, None, uv[used], tris, tex, look, np.zeros(len(p)) if loose is None else loose[used]))


def hair_from(key, dome: Dome, colour=None, volume=1.0, up=0.0, forward=0.0, size=1.0) -> list[Extra]:
    """Another head's hair, fitted to this skull. up, forward: cm. key: one of DONORS, or a Donor."""
    d = key if isinstance(key, Donor) else donor(key)
    fit = similarity(d.L[:468], dome.L[:468])
    out = []
    for j, (pos, uv, tris, tex) in enumerate(d.pieces):
        ids = np.unique(tris)
        p = pos.copy()
        p[ids], free = _onto(pos[ids], d.dome, dome, fit)
        if volume != 1:
            n = p[ids] - CENTRE
            r = np.linalg.norm(n, axis=1)
            flat = dome.radius(n)
            p[ids] = CENTRE + n / r[:, None] * np.where(r > flat, flat + np.maximum((r - flat) * (0.4 + 0.6 * volume), 0.1), r)[:, None]
        if size != 1 or up or forward:
            p[ids] = CENTRE + (p[ids] - CENTRE) * size + [0, up, forward]
        loose = np.zeros(len(p))
        loose[ids] = 0.1 * free  # enough to be laid over a collar, too little to leave the head
        out.append(_piece("hair" if j == 0 else f"hair_{j}", p, uv, tris, tinted(tex, colour), loose))
    return out


# -- which hairstyle a photo shows ----------------------------------------------------------------
SHAPES = paths.DATA / "hair.npz"  # outlines of each hairstyle from a few sides, made by tools/make_bases.py
_VIEWS = (0, 35, 70)
_CELLS = 64
_SPAN = 34.0  # cm across


def _grid():
    """Points in front of a face (cm from between the eyes) at which outlines are compared."""
    k = (np.arange(_CELLS) + 0.5) / _CELLS - 0.5
    return np.stack(np.meshgrid(k * _SPAN, -k * _SPAN - 3.0), -1)


def _frame(l, yaw):
    """The affine map from the grid's cm to a picture, from where its landmarks fall. l: (478, 2)."""
    from . import base

    ids = [33, 263, 133, 362, 10, 152, 4, 61, 291, 234, 454]
    a = np.radians(yaw)
    x = base.load("male_07").lms[ids]
    flat = np.c_[x[:, 0] * np.cos(a) + x[:, 2] * np.sin(a), x[:, 1]]
    # Turn, scale and shift only: a wide face must not make its hair look narrow.
    A = np.concatenate([np.c_[flat[:, 0], flat[:, 1], np.ones(len(ids)), np.zeros(len(ids))],
                        np.c_[flat[:, 1], -flat[:, 0], np.zeros(len(ids)), np.ones(len(ids))]])
    c, s, tx, ty = np.linalg.lstsq(A, np.r_[l[ids, 0], -l[ids, 1]], rcond=None)[0]
    return lambda q: np.stack([c * q[..., 0] + s * q[..., 1] + tx, -(c * q[..., 1] - s * q[..., 0] + ty)], -1)


def outline(key) -> np.ndarray:
    """(views, cells, cells): where this head's hair shows from each side."""
    from . import base, geometry

    b, d = base.load(key), donor(key)
    out = []
    for yaw in _VIEWS:
        cam = geometry.orbit(yaw, np.array([0, -3.0, -4]), size=256, fill=44)
        z, who, lit = np.full((256, 256), np.inf), np.zeros((256, 256), bool), None
        for pos, uv, tris, tex in [(b.pos, b.mdl.verts["uv"].astype(float), b.face.tris, None), *d.pieces]:
            ids, bary, depth = raster.rasterize(geometry.project(pos, *cam, (256, 256)), tris, 256, 256)
            on = (ids >= 0) & (depth < z + (0.02 if tex is not None else 0))
            if tex is not None:
                at = raster.interpolate(ids, bary, tris, uv) % 1 * [tex.shape[1] - 1, tex.shape[0] - 1]
                on &= tex[at[..., 1].astype(int), at[..., 0].astype(int), 3] > 0.5
            z, who = np.where(on, depth, z), np.where(on, tex is not None, who)
        q = _frame(geometry.project(b.lms, *cam, (256, 256))[:, :2], yaw)(_grid())
        i = np.clip(q.astype(int), 0, 255)
        out.append(who[i[..., 1], i[..., 0]] & (q > 0).all(-1) & (q < 256).all(-1))
    return np.array(out)


@lru_cache(maxsize=1)
def _shapes():
    f = np.load(SHAPES)
    return {k: np.unpackbits(f[k]).reshape(len(_VIEWS), _CELLS, _CELLS).astype(bool) for k in f.files if k in DONORS}


def closest(photos, colour) -> list[tuple[str, float]]:
    """The game's hairstyles, most like the hair in the photos first, with how much they overlap (0..1)."""
    total, weight = {}, 0.0
    for ph in sorted(photos, key=lambda p: abs(p.view.yaw))[:3]:
        yaw = float(ph.view.yaw)
        j = int(np.argmin([abs(abs(yaw) - v) for v in _VIEWS]))
        flip = yaw < -5
        l = ph.view.lms[:, :2]
        h, w = ph.rgb.shape[:2]
        g = _grid()
        q = _frame(l, yaw)(g).reshape(-1, 2)
        known = ((q > 1) & (q < [w - 2, h - 2])).all(1)
        seen = np.zeros(len(q))
        if known.sum() < 200:
            continue
        seen[known] = wear.hair_seen(ph, q[known], colour) > 0.5
        # Below the chin a dark collar can pass for hair.
        count = (known * np.where(g[..., 1].ravel() < -12, 0.4, 1.0)).reshape(_CELLS, _CELLS)
        seen = seen.reshape(_CELLS, _CELLS) > 0
        if flip:
            seen, count = seen[:, ::-1], count[:, ::-1]
        if (seen * count).sum() < 25:
            continue
        for k, views in _shapes().items():
            both, either = ((f(views[j], seen)) * count for f in (np.logical_and, np.logical_or))
            total[k] = total.get(k, 0) + both.sum() / max(either.sum(), 1)
        weight += 1
    return sorted(((k, v / weight) for k, v in total.items()), key=lambda x: -x[1])


def underpaint(d: Donor, dome: Dome, colour=None):
    """The donor's painted hair as a function of points on this head -> (colour, 0..1), or None.

    Drawn on the skin beneath the hair itself, it softens the hair's edge, which the game can only cut hard.
    """
    if d.paint is None:
        return None
    way, rgb, m = d.paint
    if colour is not None:
        rgb = dye(rgb, m > 0.6, colour)
    tree = cKDTree(way)
    s, R, t = similarity(d.L[:468], dome.L[:468])

    def find(P):
        q = P.reshape(-1, 3)
        # Beyond 0.12 it counts for nothing, so don't search further than that.
        near, i = tree.query(_unit((q - t) @ R / s - CENTRE), k=4, distance_upper_bound=0.12, workers=2)
        i, w = np.minimum(i, len(way) - 1), 1 / np.clip(near, 0.002, 1e3)
        w /= w.sum(1, keepdims=True)
        a = (m[i] * w).sum(1) * conform_step(0.12, 0.05, near[:, 0])
        n = _unit(q - CENTRE)
        a = a * (1 - wear._ear_zone(q, dome.L)) * conform_step(1.75, 1.5, dome.place(n)[1])
        return (rgb[i] * w[..., None]).sum(1).reshape(P.shape).astype(np.float32), conform_step(0.2, 0.8, a).reshape(P.shape[:-1]).astype(np.float32)
    return find


# -- hats ---------------------------------------------------------------------------------------
def headwear(collar, i_meshes):
    """[(mesh number, triangles)] of clothing fixed to the head, such as a rebel's hat."""
    on = collar.mdl.bone_mask("Head1") > 0.9
    out = []
    for i in i_meshes:
        t = collar.mdl.meshes[i].tris
        t = t[on[t].all(1)]
        if len(t) > 40 and collar.pos[t].reshape(-1, 3)[:, 1].max() > 8:  # reaches the crown
            out.append((i, t))
    return out


def _through(n, pos, tris):
    """How far a ray from the middle of the skull travels in each direction n to leave the surface; 99 where it never does."""
    T = pos[tris] - CENTRE
    e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    q = np.cross(-T[:, 0], e1)
    along = (e2 * q).sum(1)
    far = np.full(len(n), 0.0)
    for k in range(0, len(n), 4096):
        d = n[k : k + 4096]
        p = np.cross(d[:, None], e2[None])
        det = (e1 * p).sum(-1)
        inv = 1 / np.where(np.abs(det) > 1e-9, det, np.inf)
        u, v = (-T[:, 0] * p).sum(-1) * inv, (d @ q.T) * inv
        hit = (u >= 0) & (v >= 0) & (u + v <= 1)
        far[k : k + 4096] = np.where(hit, along * inv, 0).max(1)
    return np.where(far > 1, far, 99.0)


def under_hat(x, hats, margin=0.4, masks=()):
    """Push points down until every hat covers them, and whatever is right behind a mask until it does."""
    out = x.copy()
    for e in hats:
        s = wear.solid(e.pos, e.tris) - CENTRE
        r = np.linalg.norm(s, axis=1)
        d = out - CENTRE
        q = np.linalg.norm(d, axis=1)
        n = d / np.maximum(q, 1e-6)[:, None]
        near, i = cKDTree(s / r[:, None]).query(n, k=4)
        limit = np.minimum(np.where(near < 0.09, r[i], 99).min(1), _through(n, e.pos, e.tris)) - margin
        q2 = np.minimum(q, limit)
        out = CENTRE + n * q2[:, None]
    for e in masks:
        d = out - CENTRE
        q = np.linalg.norm(d, axis=1)
        n = d / np.maximum(q, 1e-6)[:, None]
        out = CENTRE + n * np.minimum(q, _through(n, e.pos, e.tris) - 0.2)[:, None]
    return out
