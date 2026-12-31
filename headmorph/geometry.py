"""Cameras, rendering and landmark lifting shared by the photo fit and the HL2 base heads.

Canonical "face space": centimetres, +X = subject's left, +Y = up, +Z = out of the face.
Cameras look down -Z, so a frontal photo has an identity rotation.
"""
from __future__ import annotations

import numpy as np

from . import raster


def rodrigues(r):
    a = np.linalg.norm(r)
    if a < 1e-12:
        return np.eye(3)
    k = np.asarray(r) / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def project(X, R, t, f, size):
    """Face space -> pixels (x right, y down) plus camera distance."""
    c = X @ R.T + t
    d = -c[:, 2]
    return np.stack([size[0] / 2 + f * c[:, 0] / d, size[1] / 2 - f * c[:, 1] / d, d], 1)


def similarity(src, dst, w=None):
    """Weighted least-squares s, R, t with dst ~ s * src @ R.T + t."""
    w = np.ones(len(src)) if w is None else np.asarray(w, float)
    w = w / w.sum()
    ms, md = w @ src, w @ dst
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd((b * w[:, None]).T @ a)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (w @ (a**2).sum(1))
    return s, R, md - s * R @ ms


def render(parts, normals, cam, size=512, background=0.45):
    """Shade textured parts [(pos, tris, uv, texture)] sharing one vertex array each.

    Returns uint8 image, per-pixel part id (-1 background), triangle ids and barycentrics.
    """
    R, t, f = cam
    img = np.full((size, size, 3), background, np.float32)
    z = np.full((size, size), np.inf, np.float32)
    part = np.full((size, size), -1, int)
    tri = np.zeros((size, size), int)
    bar = np.zeros((size, size, 3), np.float32)
    light = np.array([0.35, 0.45, 0.82])
    for i, (pos, tris, uv, tex) in enumerate(parts):
        ids, b, zz = raster.rasterize(project(pos, R, t, f, (size, size)), tris, size, size)
        ok = (ids >= 0) & (zz < z)
        at = lambda a: np.einsum("nk,nkc->nc", b[ok], np.asarray(a, np.float32)[tris[ids[ok]]])  # only the pixels it covers
        col = raster.sample(tex, (at(uv) % 1) * [tex.shape[1], tex.shape[0]])
        if col.shape[-1] == 4:  # cut holes where the texture is clear
            solid = col[:, 3] > 0.5
            ok[ok] = solid
            col = col[solid, :3]
        shade = np.clip(at(normals[i] @ R.T) @ light, 0, 1) * 0.6 + 0.5
        img[ok] = col * shade[:, None]
        z[ok], part[ok], tri[ok], bar[ok] = zz[ok], i, ids[ok], b[ok]
    return (np.clip(img, 0, 1) * 255).astype(np.uint8), part, tri, bar


def orbit(yaw, centre, distance=75.0, size=512, fill=26.0):
    """Camera orbiting `centre` (face space) with `fill` cm spanning the frame."""
    R = rodrigues([0, np.radians(yaw), 0])
    return R, -R @ centre + [0, 0, -distance], size * distance / fill


def lift(lms, cam, pos_map, normal_map, hit):
    """Read the surface point under each landmark. Off-surface points snap to the nearest hit."""
    from scipy.ndimage import distance_transform_edt

    R, t, _ = cam
    size = hit.shape[0]
    dist, (iy, ix) = distance_transform_edt(~hit, return_indices=True)
    x = np.clip(lms[:, 0].astype(int), 0, size - 1)
    y = np.clip(lms[:, 1].astype(int), 0, size - 1)
    p = pos_map[iy[y, x], ix[y, x]]
    n = normal_map[iy[y, x], ix[y, x]]
    eye = -R.T @ t
    view = eye - p
    cos = (n * view).sum(1) / np.linalg.norm(view, axis=1)
    return p, np.clip(cos, 0.02, 1) ** 2 * np.exp(-dist[y, x] / 4)


def surface_landmarks(parts, normals, centre, detect, yaws=(0, -28, 28, -50, 50), size=512):
    """3D position of all 478 landmarks on a mesh, by landmarking renders of it from several sides.

    The first yaw must be frontal: it tells us which landmarks each turned view can really see.
    """
    pts, weights, views = [], [], []
    outward = None
    for yaw in yaws:
        cam = orbit(yaw, centre, size=size)
        img, part, tri, bar = render(parts, normals, cam, size)
        lms = detect(img)
        if lms is None:
            if outward is None:
                break
            continue
        if outward is None:
            q = lms * [1, -1, -1]
            q = q - q.mean(0) + [0, 0, 0.55 * np.ptp(q[:, 0])]
            outward = q / np.linalg.norm(q, axis=1, keepdims=True)
        pm, nm = np.zeros((size, size, 3)), np.zeros((size, size, 3))
        for i, (pos, tris, _, _) in enumerate(parts):
            m = part == i
            pm[m] = np.einsum("nk,nkc->nc", bar[m], pos[tris[tri[m]]])
            nm[m] = np.einsum("nk,nkc->nc", bar[m], normals[i][tris[tri[m]]])
        p, w = lift(lms, cam, pm, nm, part >= 0)
        seen = np.clip(((outward @ cam[0].T)[:, 2] - 0.3) / 0.7, 0, 1) ** 2
        pts.append(p)
        weights.append(w * seen + (1e-4 if yaw == 0 else 0))
        views.append((lms, (size, size), cam))
    if len(views) < 3:
        raise RuntimeError("could not landmark the base head")
    P, W = np.array(pts), np.array(weights)
    mean = np.einsum("vn,vnc->nc", W, P) / W.sum(0)[:, None]
    for _ in range(8):  # drop lifts that landed on the wrong surface
        w = W / (1 + (np.linalg.norm(P - mean, axis=2) / 0.4) ** 2)
        mean = np.einsum("vn,vnc->nc", w, P) / w.sum(0)[:, None]
    return mean, views
