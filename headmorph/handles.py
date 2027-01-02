"""Places on the head that can be dragged by hand, and how the whole head moves while that happens."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from . import conform, morph, wear

# (name, landmark on the subject's left or in the middle, sliders it works from the front, and from the side, reach in cm).
# The right-hand one is found by mirroring. From the side a drag moves things in and out instead of across.
_FACE = [
    ("Forehead", 151, ("forehead_height",), ("forehead_height", "forehead_depth"), 2.6),
    ("Side of forehead", 332, ("forehead_width",), ("forehead_height",), 2.2),
    ("Brow", 9, (), ("brow_depth", "brow_height"), 1.5),
    ("Inner end of eyebrow", 336, ("brow_spacing",), (), 1.1),
    ("Eyebrow", 334, ("brow_height",), ("brow_height", "brow_depth"), 1.3),
    ("Outer end of eyebrow", 300, ("brow_angle",), ("brow_angle",), 1.3),
    ("Eye", 473, ("eye_spacing", "eye_height"), ("eye_depth", "eye_height"), 0.8),
    ("Upper eyelid", 386, ("eyelids",), ("eyelids",), 0.7),
    ("Lower eyelid", 374, ("lower_lids",), ("lower_lids",), 0.7),
    ("Inner corner of eye", 362, ("eye_width",), (), 0.7),
    ("Outer corner of eye", 263, ("eye_size", "eye_tilt"), ("eye_tilt",), 0.9),
    ("Top of nose", 168, (), ("nose_root",), 0.9),
    ("Bridge of nose", 351, ("nose_bridge_width",), (), 0.9),
    ("Bridge of nose", 197, (), ("nose_curve",), 1.0),
    ("Tip of nose", 4, ("nose_tip", "nose_length"), ("nose_bridge", "nose_tip"), 0.9),
    ("Under the nose", 2, ("nose_length",), ("nose_length",), 0.8),
    ("Nostril", 278, ("nose_width", "nostril_height"), ("nostril_height",), 0.9),
    ("Cheekbone", 280, ("cheek_width", "cheekbone_height"), ("cheekbones", "cheekbone_height"), 1.8),
    ("Cheek", 427, ("cheek_hollow",), ("cheek_hollow",), 1.8),
    ("Upper lip", 0, ("upper_lip",), ("mouth_depth", "upper_lip"), 0.8),
    ("Middle of mouth", 14, ("mouth_height",), (), 0.6),
    ("Corner of mouth", 291, ("mouth_width", "mouth_corners"), ("mouth_depth", "mouth_corners"), 0.9),
    ("Lower lip", 17, ("lower_lip",), ("lower_lip",), 0.8),
    ("Jaw", 365, ("jaw_width", "jaw_height"), ("jaw_height",), 2.2),
    ("Side of chin", 378, ("chin_width",), (), 1.4),
    ("Chin", 152, ("chin_length",), ("chin_forward", "chin_length"), 1.6),
]
_RIGHT = {332: 103, 336: 107, 334: 105, 300: 70, 473: 468, 386: 159, 374: 145, 362: 133, 263: 33, 351: 122, 278: 48, 280: 50, 427: 207, 291: 61, 365: 136, 378: 149}
_MIDDLE = {f[0] for f in _FACE if f[1] not in _RIGHT} | {"Top of head", "Back of head", "Neck"}
_LIDS = ("eyelids", "lower_lids")


def _lid_moves(h, k, at=0.1):
    """(vertices, 3) for one step of an eyelid slider."""
    a = h.warp.sliders.get(k, 0.0)
    ends = [morph._lid_offsets(h.base, h.jac, {**h.warp.sliders, k: v}) for v in (a - at, a + at)]
    return (ends[1] - ends[0]) / (2 * at)


def moves(h, names) -> dict[str, list[np.ndarray]]:
    """{slider: [what one step of it does to each vertex of the head, then to those of each of `extras`]}, in the head's own space.

    The page bends the drawn head with these while something is being dragged, so what shows then is what comes out."""
    w, b = h.warp, h.base
    names = [k for k in names if k in morph.SLIDERS]
    start = wear.bare(b, w.source) if w.bare else b.pos
    sets = [start]
    for e in h.extras:  # where each point was before the head was shaped
        x = e.pos.astype(float)
        for _ in range(2):
            x = e.pos - (w.raw(x) - x)
        sets.append(x)
    cut = np.cumsum([len(x) for x in sets])[:-1]
    face, balls = morph.fields(w, [k for k in names if k not in _LIDS], np.concatenate(sets)) if set(names) - set(_LIDS) else ({}, {})
    f = np.unique(b.face.tris)
    out = {}
    for k in names:
        if k in _LIDS:
            d = [_lid_moves(h, k)]
            far, i = cKDTree(h.pos[f]).query(np.concatenate([e.pos for e in h.extras] or [np.zeros((0, 3))]), distance_upper_bound=0.5)
            rest = np.r_[d[0][f], np.zeros((1, 3))][np.where(np.isfinite(far), i, len(f))]
            out[k] = d + np.split(rest, np.cumsum([len(e.pos) for e in h.extras])[:-1]) if h.extras else d
            continue
        d = np.split(face[k], cut)
        for me in b.mdl.meshes:
            if me.materialtype == 1:
                r = slice(me.start, me.start + me.count)
                e = int(np.argmin([np.linalg.norm(b.pos[r].mean(0) - x[0]) for x in w.eyes]))
                d[0][r] = balls[k][e][0] + (h.pos[r] - w.eyes[e][0] - w.eyes[e][1]) * balls[k][e][1] / w.eye_scale
        out[k] = d
    return out


def find(h) -> list[dict]:
    """[{name, at, front, side: {slider: how far one step carries this place, cm}, reach, middle: is it on the middle line}] in the head's own space."""
    L, sliders = h.warp.target, h.warp.sliders
    skin = np.unique(h.base.face.tris)
    spots = []  # name, place, sliders from the front, from the side, reach
    for name, i, front, side, reach in _FACE:
        for j in (i, _RIGHT.get(i)):
            if j is None:
                continue
            at = L[j] if j < 468 else L[morph.EYE_L if j == 473 else morph.EYE_R].mean(0)
            spots.append((name, at, front, side, reach))
    # The skull and ears.
    shell = np.concatenate([h.pos[skin]] + [e.pos for e in h.extras if e.look in ("skin", "hair")])
    n = wear._unit(shell - conform.CENTRE)
    r = np.linalg.norm(shell - conform.CENTRE, axis=1)
    for name, way, keys in (("Top of head", [0, 1, 0], ("skull_height",)), ("Back of head", [0, 0.1, -1], ("skull_depth",)),
                            ("Side of head", [1, 0.45, 0], ("skull_width",)), ("Side of head", [-1, 0.45, 0], ("skull_width",))):
        near = np.argsort(-(n @ wear._unit(np.array(way, float))))[:12]
        spots.append((name, shell[near[np.argmax(r[near])]], keys, keys, 5.0))
    ears = [e for e in h.extras if e.name == "ears"]
    p = np.concatenate([e.pos for e in ears]) if ears else h.pos[skin]
    for c, scale, shift, _, up, top in h.warp.ears_at:
        s = np.sign(c[0])
        high = top - c[1] + 2.5 * max(h.warp.sliders.get("ear_point", 0), 0)
        c = c + shift + [0, up, 0]
        q = p[(np.abs(p - c) < [4.0 * scale, 5.0 * scale, 3.5 * scale]).all(1) & ((p[:, 0] - c[0]) * s > 0.1) & (p[:, 1] < c[1] + high * scale + 0.3)]
        if len(q) < 4:
            continue
        spots += [("Ear", q[np.argmax(q[:, 0] * s)], ("ear_out",), ("ear_height",), 1.2), ("Tip of ear", q[np.argmax(q[:, 1])], ("ear_point",), ("ear_point",), 1.2),
                  ("Ear lobe", q[np.argmin(q[:, 1])], ("ear_size",), ("ear_size",), 1.2)]
    low = h.pos[skin][np.abs(h.pos[skin, 0]) < 0.8]
    low = low[(low[:, 1] < h.warp.chin_y - 2.0) & (low[:, 2] > -7)] + 0.0
    if len(low):
        spots.append(("Neck", low[np.argmax(low[:, 1])], ("neck_length",), ("neck_length",), 2.0))
    keys = list(dict.fromkeys(k for s in spots for k in s[2] + s[3]))
    at = np.array([s[1] for s in spots])
    ends = moves(SimpleNamespace(warp=h.warp, base=h.base, extras=[SimpleNamespace(pos=at)], pos=h.pos, jac=h.jac), keys)
    return [dict(name=name, at=p, reach=reach, middle=name in _MIDDLE, front={k: ends[k][1][i] for k in front}, side={k: ends[k][1][i] for k in side})
            for i, (name, p, front, side, reach) in enumerate(spots)]
