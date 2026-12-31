"""Hats, glasses, masks and the like, taken off the game's own characters or out of addons and refitted to the head.

They are worn on top of whatever outfit is chosen, which never brings any of its own.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree

from . import scalp, wear
from .conform import CENTRE
from .geometry import similarity
from .source import vpk
from .wear import Extra, conform_step

# The game's own: what to call it, what sort it is, whose it is, and how far to turn it to face the front.
GAME = {
    "beanie_black": ("Black beanie", "hat", "models/humans/group03/male_07"),
    "beanie_green": ("Green beanie", "hat", "models/humans/group03/male_09"),
    "beanie_teal": ("Teal beanie", "hat", "models/humans/group03/female_01"),
    "beanie_brown": ("Brown beanie", "hat", "models/humans/group03/female_02"),
    "odessa": ("Odessa's hat", "hat", "models/player/odessa"),
    "top_hat": ("Top hat", "hat", "models/player/items/humans/top_hat"),
    "graduation": ("Graduation cap", "hat", "models/player/items/humans/graduation_cap"),
    "chef": ("Chef's hat", "hat", "models/chefhat", -90),
    "kleiner": ("Kleiner's glasses", "glasses", "models/player/kleiner"),
    "kleiner_sun": ("Kleiner's, as sunglasses", "glasses", "models/player/kleiner"),
    "cohrt": ("Cohrt's glasses", "glasses", "models/player/hostage/hostage_04"),
    "cohrt_sun": ("Cohrt's, as sunglasses", "glasses", "models/player/hostage/hostage_04"),
}
_SOFT = ("beanie", "odessa")  # knitted, so they take the shape of the head
MOST = 6  # worn at once
PLAIN = (1.0, 0.0, 0.0, 0.0)  # as fitted
LEAST, FURTHEST = (0.5, -10.0, -10.0, -180.0), (2.0, 10.0, 10.0, 180.0)  # by hand


@dataclass
class Item:
    """Something to wear, lying on the head it was made for."""

    kind: str  # hat, glasses, mask or other
    pieces: list  # [(points, uv, triangles, RGBA texture, look)]
    L: np.ndarray  # landmarks of that head
    face: np.ndarray  # points on it
    title: str = ""  # the addon it came from
    soft: bool = False

    def points(self):
        return np.concatenate([p[np.unique(t)] for p, _, t, _, _ in self.pieces])


def available() -> dict[str, dict]:
    c = vpk.find_content()
    return {k: dict(label=v[0], sort=v[1]) for k, v in GAME.items() if c.has(v[2] + ".mdl")}


@lru_cache(maxsize=24)
def item(tag: str, turn=0.0) -> Item:
    """turn: degrees to the left, to correct something made facing another way."""
    from . import addon_parts, base, bodies

    if tag.startswith("addon:"):
        return addon_parts.accessory(tag[6:], turn)
    label, kind, path, *front = GAME[tag]
    c = vpk.find_content()
    if not c.has(path + ".mdl"):
        raise LookupError(f"{label} isn't in this copy of the game.")
    name = path.rsplit("/", 1)[1]
    if kind != "glasses" and name != "odessa" and "/humans/group" not in path:
        return addon_parts.loose(c, path, kind, turn + sum(front))
    key = {"hostage_04": "cohrt"}.get(name, name)
    b = base.load(key) if kind == "glasses" else bodies.stock(path)
    if "/humans/group" in path:
        found = [(i, t, "cloth") for i, t in scalp.headwear(b, bodies.body_meshes(b))]
    else:
        found = [(i, me.tris, "lens" if b.see_through(i) else "frame" if kind == "glasses" else "cloth")
                 for i, (me, k) in enumerate(zip(b.mdl.meshes, b.kinds)) if k == kind and len(me.tris)]
    uv, pieces = b.mdl.verts["uv"].astype(float), []
    for i, t, look in found:
        tex = b.textures.get(i, np.full((16, 16, 3), 0.3, np.float32))
        tex = np.dstack([tex[..., :3], np.ones(tex.shape[:2], np.float32)])
        if look == "lens":
            tex = np.broadcast_to(np.array([0.012, 0.012, 0.016, 0.94] if tag.endswith("_sun") else [0.75, 0.82, 0.86, 0.07], np.float32), (16, 16, 4)).copy()
        pieces.append((addon_parts._spun(b.pos, turn), uv, addon_parts._wound(b.pos, b.mdl, t), tex, look))
    if not pieces:
        raise LookupError(f"{label} could not be read from the game.")
    return Item(kind, pieces, base.load(key).lms, b.pos[np.unique(b.face.tris)], soft=tag.startswith(_SOFT))


def fit_all(tags, adjust, L, dome, eyes, head, own=None) -> list[tuple[str, list[Extra]]]:
    """[(sort, pieces)] of everything chosen, refitted. adjust: {tag: (size, cm up, cm forward, degrees to the left)}, as set by hand.
    eyes: [(centre, radius)]. head: points on the finished face. own: the outer surface of a head that keeps its hair."""
    out, names = [], {}
    for tag in tags:
        size, up, forward, turn = adjust.get(tag) or PLAIN
        it = item(tag, turn)
        if it.kind == "glasses":
            got = _glasses(it, L, eyes, head, size)
            for e in got:
                e.pos = e.pos + [0, up, forward]
        else:
            got = _wrapped(it, L, dome, head, own)
            for e in got:
                e.pos = CENTRE + (e.pos - CENTRE) * size + [0, up, forward]
        for e in got:
            stem = "hat" if it.kind == "hat" else {"lens": "lenses", "frame": "frames"}.get(e.look, "worn")
            n = names[stem] = names.get(stem, -1) + 1
            e.name = f"{stem}_{n}" if n else stem
        out.append((it.kind, got))
    return out


def _cut(pos, uv, tris, tex, look) -> Extra:
    used, inv = np.unique(tris, return_inverse=True)
    return wear.finish(Extra("", pos[used], None, uv[used], inv.reshape(-1, 3), tex, look, np.zeros(len(used))))


def _wrapped(it: Item, L, dome, head, own) -> list[Extra]:
    """A hat or mask keeps its height above the head it was made for."""
    s, R, t = similarity(it.L[:468], L[:468])
    under = wear.Skull(it.face)
    skin = wear.Skull(head)
    x = it.points()
    d0 = x - CENTRE
    r0, n0 = np.linalg.norm(d0, axis=1), wear._unit(d0)
    high = r0 - under.radius(n0)
    d = s * x @ R.T + t - CENTRE
    n = wear._unit(d)
    skull = dome.radius(n)
    if it.kind == "hat":
        top = np.minimum(own.radius(n), skull + 1.1) if own is not None else skull + 0.55
        down = conform_step(0.98, 1.12, dome.place(n)[1])  # below the hairline there is only the face to clear
        want = top + (skin.radius(n) - top) * down
    else:
        want = skin.radius(n) if own is None else np.maximum(skin.radius(n), own.radius(n) * (dome.place(n)[1] < 1))
    grow = want + np.maximum(s * high, 0.12) - np.linalg.norm(d, axis=1)
    if it.soft:
        near, q = cKDTree(n).query(n, k=min(24, len(n)))
        w = np.exp(-((near / 0.35) ** 2))
        grow = (np.maximum(grow[q], 0) * w).sum(1) / w.sum(1) * 0.6 + np.maximum(grow, -0.5) * 0.4
        y = CENTRE + d + n * grow[:, None]
    else:  # stiff things are only stretched as a whole and moved
        w = np.exp(-np.maximum(high, 0) / 1.5) + 1e-3
        w = np.where(high < -1.0, 1e-4, w)
        goal, y = d + n * grow[:, None], d.copy()
        for k in range(3):
            A = np.c_[d[:, k], np.ones(len(d))]
            soft = np.diag([25.0, 0.02]) * w.sum() * 0.05
            m = np.linalg.solve((A * w[:, None]).T @ A + soft, (A * w[:, None]).T @ goal[:, k] + soft @ [1, 0])
            y[:, k] = d[:, k] * np.clip(m[0], 0.8, 1.3) + (m[1] if k else 0)
        r = np.linalg.norm(y, axis=1)
        short = np.where(high > -0.4, (want + 0.1) / np.maximum(r, 1e-6), 0)
        y = CENTRE + y * np.clip(np.percentile(short, 96), 1.0, 1.15)
    deep = np.zeros(len(x), bool)
    if it.soft:  # turned-in edges inside the head are left out. A bun or thick hair above the hairline isn't the head.
        bare = scalp.Dome(it.L, it.face, earless=True)
        inside = np.where(bare.place(n0)[1] < 1.05, np.minimum(under.radius(n0), bare.bald(n0)), under.radius(n0))
        deep = r0 - inside < -1.6
    out, at = [], 0
    for p, uv, tris, tex, look in it.pieces:
        ids = np.unique(tris)
        k = slice(at, at + len(ids))
        at += len(ids)
        bad = np.zeros(len(p), bool)
        bad[ids[deep[k]]] = True
        tris = tris[~bad[tris].any(1)]
        if len(tris):
            q = p.copy()
            q[ids] = y[k]
            out.append(_cut(q, uv, tris, tex, look))
    return out


def _front(head):
    """How far forward a face comes at any (x, y)."""
    p = head[head[:, 2] > -3]
    tree = cKDTree(p[:, :2])

    def find(xy):
        d, i = tree.query(xy, k=24)
        return np.where(d < np.maximum(d[:, :1] + 0.05, 0.3), p[i, 2], -99).max(1)
    return find


def _glasses(it: Item, L, eyes, head, scale) -> list[Extra]:
    """Glasses rest on the nose, and their arms on the ears."""
    mid0 = np.zeros(3)  # every head is measured from between its eyes
    mid = np.mean([c for c, _ in eyes], 0)
    wide = lambda l, ids: np.mean([abs(l[i, 0]) for i in ids])
    s = np.clip(wide(L, (127, 356)) / wide(it.L, (127, 356)), 0.7, 3.0) * scale
    v = it.points()
    p = (v - mid0) * s + mid
    far = v[:, 2].max()
    rim = np.concatenate([np.full(len(np.unique(t)), q[t][..., 2].min() > far - 4) for q, _, t, _, _ in it.pieces])  # not the arms
    if rim.sum() < 12:  # all in one
        rim = v[:, 2] > far - 2.2
    hinge = float(np.percentile(v[rim, 2], 15))
    # Rest on this face as closely as on the one they came from, without touching brows, cheeks or the nose anywhere they didn't.
    gap = np.minimum(np.maximum(v[rim, 2] - _front(it.face)(v[rim, :2]), 0.04), 0.3)
    p[:, 2] += np.clip(np.percentile(gap - (p[rim, 2] - _front(head)(p[rim, :2])), 97), -2, 6)
    hinge1 = float(np.percentile(p[rim, 2], 15))
    # The arms run back to this head's own ears, just outside its temples.
    ear0, ear1 = ((l[234] * [-1, 1, 1] + l[454]) / 2 for l in (it.L, L))
    f = np.maximum((hinge - v[:, 2]) / (hinge - ear0[2]), 0)
    p[:, 2] = np.where(f > 0, np.where(f < 1, hinge1 + (ear1[2] - hinge1) * f, ear1[2] + (v[:, 2] - ear0[2]) * s), p[:, 2])
    k = conform_step(0, 1, f)
    p[:, 1] += (ear1[1] - ((ear0[1] - mid0[1]) * s + mid[1])) * k
    side = np.sign(v[:, 0])
    p[:, 0] += side * (ear1[0] - ear0[0] * s) * k
    arm = (f > 0.12) & (f < 1.15)
    for sg in (-1, 1):
        q = head[(head[:, 0] * sg > 2) & (head[:, 2] > ear1[2] - 0.6)]
        on = np.nonzero(arm & (side == sg))[0]
        if len(q) < 20 or not len(on):
            continue
        d, i = cKDTree(q[:, 1:]).query(p[on, 1:], k=12)
        out = np.where(d < 0.6, q[i, 0] * sg, 0).max(1)
        # Move each slice of the arm as a whole, so it keeps its thickness.
        z = np.round(f[on] * 12)
        inner = p[on, 0] * sg
        for c in np.unique(z):
            m = z == c
            inner[m] += max((out[m] + 0.03).max() - inner[m].min(), 0)
        p[on, 0] = inner * sg
    out, at = [], 0
    for q, uv, tris, tex, look in it.pieces:
        ids = np.unique(tris)
        x = q.copy()
        x[ids] = p[at : at + len(ids)]
        at += len(ids)
        out.append(_cut(x, uv, tris, tex, look))
    return out
