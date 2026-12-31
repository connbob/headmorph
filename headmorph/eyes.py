"""Iris recolouring, and flat eye textures for renderers without Source's eye shader."""
from __future__ import annotations

import re

import numpy as np
from PIL import Image

from . import raster
from .base import UNIT, Base, to_face
from .source import vtf


def _iris_name(b: Base, mesh) -> str:
    m = re.search(r'"?\$iris"?\s+"?([^"\s]+)', b.vmt(next(i for i, m in enumerate(b.mdl.meshes) if m is mesh)), re.I)
    name = "materials/" + m[1].replace("\\", "/").lower().removesuffix(".vtf") + ".vtf" if m else ""
    return name if b.files.has(name) else "materials/models/humans/male/pupil_l.vtf"


def eye_meshes(b: Base):
    """[(mesh index, eyeball)] pairing each eye mesh with its nearest eyeball."""
    out = []
    for i, me in enumerate(b.mdl.meshes):
        if me.materialtype == 1:
            c = b.mdl.verts["pos"][me.start : me.start + me.count].mean(0)
            out.append((i, min(b.mdl.eyeballs, key=lambda e: np.linalg.norm(e.world - c))))
    return out


def iris_texture(b: Base, mesh, colour=None, size=128) -> np.ndarray:
    """RGBA iris; Valve's pattern recoloured to `colour` when one is given."""
    img = vtf.read(b.files.read(_iris_name(b, mesh)))
    a = np.asarray(vtf.resize(img, (size, size), Image.BICUBIC), np.float32) / 255
    if colour is not None:
        y, x = np.mgrid[:size, :size]
        r = np.hypot(x - size / 2 + 0.5, y - size / 2 + 0.5) / (size / 2)
        lum = a[..., :3].mean(-1)
        ring = (r > 0.35) & (r < 0.75)
        rel = lum / max(lum[ring].mean(), 1e-3)
        c = np.clip(np.asarray(colour, np.float32), 0.05, 0.75)
        iris = np.clip(c * (0.35 + 0.65 * rel[..., None]), 0, 1)
        # Darken the rim and keep the pupil.
        iris *= (1 - 0.55 * np.clip((r - 0.62) / 0.2, 0, 1))[..., None]
        pupil = np.clip((r - 0.26) / 0.07, 0, 1)[..., None]
        a = np.dstack([iris * pupil, a[..., 3]])
    return a


def rims(b: Base, warp, pos, tex):
    """The inside edge of the eyelids, running back into the eye. tex: the finished face texture.

    Valve's lids are cut off where they meet the eyeball, so once either has moved there is a sliver of nothing between them.
    """
    from . import wear
    from .morph import lid_edges

    P, N, T, C = [], [], [], []
    for c0, shift, r in warp.eyes:
        e = lid_edges(b, c0, r)
        if not len(e):
            continue
        c = c0 + shift
        a = pos[e].reshape(-1, 3)  # two ends for every edge
        steps = np.stack([c + (a - c) * k for k in (1.0, 0.92, 0.78, 0.5)])
        rows, m = len(steps), len(a)
        q = np.arange(0, m, 2)[:, None] + m * np.arange(rows - 1)[None]
        q = q.ravel()[:, None]
        tris = np.concatenate([q + [0, 1, m + 1], q + [0, m + 1, m]])
        p = steps.reshape(-1, 3)
        fn = np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]])
        flip = (fn * (c + [0, 0, 1.5 * r] - p[tris].mean(1))).sum(1) < 0  # faces the opening
        tris[flip] = tris[flip][:, ::-1]
        T.append(tris + sum(map(len, P)))
        P.append(p)
        N.append(np.tile([0.0, 0.0, 1.0], (len(p), 1)))
        size = tex.shape[0]
        lid = raster.sample(tex[..., :3], (b.mdl.verts["uv"][e.ravel()] % 1) * size)
        C.append(np.median(lid, 0))
    if not P:
        return None
    # As dark as the crease of a lid, a little darker further in.
    flesh = np.mean(C, 0) * np.array([1.0, 0.9, 0.88])
    sheet = np.ones((16, 16, 4), np.float32)
    sheet[..., :3] = flesh * np.linspace(0.8, 0.45, 16)[:, None, None]
    down = np.concatenate([np.repeat([0.06, 0.4, 0.7, 0.94], len(p) // 4) for p in P])
    P = np.concatenate(P)
    return wear.Extra("eyerims", P, np.concatenate(N), np.c_[np.full(len(P), 0.5), down], np.concatenate(T), sheet, "cloth", np.zeros(len(P)))


def flat_eye(b: Base, index, eye, colour=None, size=256, head=None):
    """Bake sclera + iris into one planar texture. head: the finished head, if not the stock one. Returns (rgb, uv for the eye mesh's vertices)."""
    me = b.mdl.meshes[index]
    sl = slice(me.start, me.start + me.count)
    c = to_face(eye.world, b.origin)
    half = eye.radius * UNIT * 1.12
    old = (b.pos[sl] - c)[:, :2]
    rel = old
    if head is not None:  # the finished head's eyes reach further behind the lids
        at = min(head.warp.eyes, key=lambda x: np.linalg.norm(x[0] - c))
        rel = ((head.pos[sl] - at[0] - at[1]) / head.warp.eye_scale)[:, :2]
    uv = np.c_[0.5 + rel[:, 0] / (2 * half), 0.5 - rel[:, 1] / (2 * half)]
    y, x = np.mgrid[:size, :size]
    px = ((x + 0.5) / size * 2 - 1) * half
    py = (1 - (y + 0.5) / size * 2) * half
    # The sclera texture is mapped almost planar, so recover that mapping from the mesh.
    A = np.linalg.lstsq(np.c_[old, np.ones(len(old))], b.mdl.verts["uv"][sl], rcond=None)[0]
    st = np.stack([px, py, np.ones_like(px)], -1) @ A
    base = b.textures[index][..., :3]
    col = raster.sample(base, np.clip(st, 0, 1) * [base.shape[1], base.shape[0]])
    iris = iris_texture(b, me, colour)
    k = eye.iris_scale / UNIT
    q = np.stack([0.5 + px * k, 0.5 - py * k], -1)
    ok = ((q > 0.02) & (q < 0.98)).all(-1)
    i = raster.sample(iris, q * iris.shape[0])
    alpha = i[..., 3:] * ok[..., None]
    out = col * (1 - alpha) + i[..., :3] * alpha
    # A fixed catch-light keeps the preview from looking dead.
    d = np.hypot(px + 0.18, py - 0.22)
    out = out + 0.75 * np.clip(1 - d / 0.13, 0, 1)[..., None]
    return np.clip(out, 0, 1).astype(np.float32), uv
