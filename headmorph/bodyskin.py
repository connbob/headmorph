"""Finds the bare skin on the clothes of a model made by someone else, and gives it the head's colour.

Valve keeps skin on sheets with "skin" in their names. Addons seldom do: hands, arms and necklines share a sheet with cloth and leather
of much the same colour. So the skin is looked for in three steps: the colour of the model's own face, then the hands and the neck, which
are bare more often than not, then whatever else on the body has that very colour.
"""
from __future__ import annotations

import re

import numpy as np

from . import bodies, raster
from .morph import smoothstep

SURE = ("_Hand", "_Finger", "Neck1", "Head1")
SIZE = 512  # skin is found at this size, whatever the texture's


def _small(tex, size=SIZE):
    """A texture's colours averaged down to at most `size` across."""
    k = max(1, max(tex.shape[:2]) // size)
    h, w = tex.shape[0] // k * k, tex.shape[1] // k * k
    return tex[:h, :w, :3].reshape(h // k, k, w // k, k, 3).mean((1, 3))


def _cover(b, tris, shape):
    """Which triangle is drawn at each place on the texture, -1 for none."""
    h, w = shape[:2]
    uv = b.mdl.verts["uv"][tris].astype(float)
    uv = (uv - np.floor(uv.mean(1, keepdims=True))) * [w, h]
    return raster.rasterize(np.c_[uv.reshape(-1, 2), np.zeros(len(tris) * 3)], np.arange(len(tris) * 3).reshape(-1, 3), w, h)[0]


def _hue(c):
    """What tells skin from tan cloth whatever the light: how red it is for its green, and how yellow."""
    l = np.log(np.maximum(c, 0.02))
    return np.stack([l[..., 0] - l[..., 1], l[..., 1] - l[..., 2], l.mean(-1)], -1)


def _like(c, tone, loose=1.0):
    """0..1, how well colours pass for skin of this tone. Khaki and leather are less red or much yellower than the person wearing them."""
    d = _hue(c) - _hue(tone)
    red, yellow = d[..., 0] / np.where(d[..., 0] < 0, 0.11, 0.24), d[..., 1] / np.where(d[..., 1] < 0, 0.2, 0.17)
    light = d[..., 2] / np.where(d[..., 2] < 0, 1.0, 0.7)
    return (1 - smoothstep(0.75, 1.25, np.hypot(red, yellow) / loose)) * (1 - smoothstep(0.8, 1.2, np.abs(light)))


def _typical(c):
    """The usual skin colour among samples (n, 3), or None if they don't look like anyone's skin."""
    h = _hue(c)
    ok = (h[:, 0] > 0.1) & (h[:, 0] < 0.9) & (h[:, 1] > 0.02) & (h[:, 1] < 0.7) & (c.mean(1) > 0.06)
    if ok.sum() < max(30, 0.3 * len(c)):
        return None
    c = c[ok]
    t = np.median(c, 0)
    for _ in range(3):
        ok = _like(c, t) > 0.5
        if ok.sum() < 20:
            break
        t = np.median(c[ok], 0)
    return t


def face_tone(b):
    """The colour of the model's own cheeks, or None if it has none."""
    i = b.face_mesh
    if b.kinds[i] != "face" or i not in b.textures:
        return None
    slack = 0 if len(b.mdl.eyeballs) == 2 else 1.5  # without proper eyes its place is only roughly known
    p, n = b.pos[b.face.tris].mean(1), b.normal[b.face.tris].mean(1)
    t = b.face.tris[(np.abs(p[:, 0]) > 1.5) & (np.abs(p[:, 0]) < 5.5) & (p[:, 1] > -5 - slack) & (p[:, 1] < -0.8 + slack) & (n[:, 2] > 0.35)]
    if not len(t):
        return None
    s = _small(b.textures[i])
    on = _cover(b, t, s.shape) >= 0
    return _typical(s[on]) if on.any() else None


def _seen(b):
    if "_skin" not in b.__dict__:
        b._skin = _look(b)
    return b._skin


def _look(b):
    """Everything about a model's body that the search needs: {mesh: (colours, covered, certain places)} and the tone to look for."""
    face, seen = face_tone(b), {}
    hands = b.mdl.bone_mask(*SURE)
    for i, me in enumerate(b.mdl.meshes):
        if b.kinds[i] == "body" and len(me.tris) and i in b.textures:
            s = _small(b.textures[i])
            ids = _cover(b, me.tris, s.shape)
            sure = (ids >= 0) & (hands[me.tris].mean(1) > 0.5)[np.maximum(ids, 0)]
            for t in (t for j, t in bodies.neck_skin(b) if j == i):  # a neckline
                sure |= _cover(b, t, s.shape) >= 0
            seen[i] = s, ids >= 0, sure
    at = [s[sure] for s, _, sure in seen.values() if sure.sum() > 40]
    if face is None and at:  # the face is covered, so go by bare hands. Gloves are seldom as pink as that, or as light.
        face = _typical(np.concatenate(at))
        if face is not None and (face.mean() < 0.25 or _hue(face)[0] < 0.2):
            face = None
    if face is None:
        return None
    at = [c[_like(c, face, 1.5) > 0.5] for c in at if (_like(c, face, 1.5) > 0.5).mean() > 0.2]
    at = [c for c in at if len(c) > 40]
    tone = _typical(np.concatenate(at)) if at else None
    return seen, face if tone is None else tone, tone is not None


def find(b, i):
    """(where mesh i shows bare skin, 0..1 over its texture at a smaller size, and that skin's colour), or None."""
    from scipy import ndimage

    known = _seen(b)
    if known is None or i not in known[0]:
        return None
    (s, on, sure), tone, certain = known[0][i], known[1], known[2]
    named = re.search(r"skin|arms?\b|hand|legs?\b|body_?bare|nude", b.material(b.mdl.meshes[i]), re.I)
    blur = lambda a, r: raster.blur(a * on[..., None], r).reshape(a.shape) / np.maximum(raster.blur(on.astype(float), r), 1e-3)[..., None]  # nothing from beyond the edges
    smooth, loose = blur(s, 0.8), 1.25 if named else 1.0 if certain else 0.7
    like = _like(smooth, tone, loose) * on
    # Skin comes in sizeable smooth patches. Cloth of the same colour has a weave, seams or a pattern.
    patch, n = ndimage.label(like > 0.4)
    if not n:
        return None
    k = np.arange(1, n + 1)
    mean = lambda a: ndimage.mean(a, patch, k)
    l = np.log(np.maximum(s.mean(-1, keepdims=True), 0.03))
    rough = np.sqrt(mean(np.minimum((l - blur(l, 1.5))[..., 0] ** 2, 0.04)))
    area = ndimage.sum_labels(np.ones_like(like), patch, k)
    inner = mean(ndimage.binary_erosion(like > 0.4, iterations=2).astype(float))
    held = mean(sure.astype(float))
    keep = (held > 0.5) & (area > 30) | (area > 200) & (inner > 0.35) & (rough < (0.06 if named else np.select([held > 0.3, held > 0.15], [0.065, 0.05], 0.036)))
    m = like * np.r_[False, keep][patch]
    if (m > 0.5).sum() < 60:
        return None
    tone_ = np.median(s[m > 0.5], 0)
    # A blush or a shadow leaves small holes, which are skin as well if their colour isn't far off.
    hole, n = ndimage.label(on & (m < 0.5))
    if n:
        k = np.arange(1, n + 1)
        rim = ndimage.binary_dilation(m > 0.5, iterations=2)
        mean = lambda a: ndimage.mean(a, hole, k)
        small = ndimage.sum_labels(np.ones_like(m), hole, k) < 0.01 * m.size
        touch = ndimage.sum_labels(rim, hole, k) / np.sqrt(ndimage.sum_labels(np.ones_like(m), hole, k))
        m = np.maximum(m, np.r_[False, small & (touch > 1.5) & (mean(_like(smooth, tone, 2 * loose)) > 0.5)][hole])
    # The game smooths the texture, so the colour must carry on a little way past every edge.
    far, at = ndimage.distance_transform_edt(~on, return_indices=True)
    return np.where(far < 10, m[tuple(at)], 0), tone_


def match(b, i, want):
    """Mesh i's texture with its bare skin in the colour `want`, or None if it shows none."""
    found = find(bodies.stock(b.path), i)  # as it came, since an export adds pieces to its copy
    if found is None or i not in b.textures:
        return None
    m, tone = found
    tex = b.textures[i]
    h, w = tex.shape[:2]
    y = np.clip((np.arange(h) + 0.5) * m.shape[0] / h - 0.5, 0, m.shape[0] - 1)
    x = np.clip((np.arange(w) + 0.5) * m.shape[1] / w - 0.5, 0, m.shape[1] - 1)
    from scipy.ndimage import map_coordinates

    m = map_coordinates(m, np.meshgrid(y, x, indexing="ij"), order=1).astype(np.float32)[..., None]
    gain = ((want + 0.02) / (tone + 0.02)).astype(np.float32)
    out = tex.copy()
    out[..., :3] = np.clip(tex[..., :3] * (1 + (gain - 1) * m), 0, 1)
    return out
