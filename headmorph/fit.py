"""Recover a neutral 3D face from one or more photos.

Damped Gauss-Newton over a shared identity plus per-photo expression, pose and focal length,
using the ICT-FaceKit linear face model as the prior. Solves in well under a second on a CPU.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import paths
from .geometry import project, rodrigues, similarity

DATA = paths.DATA / "ict_face.npz"
SKIN = np.arange(468)  # 468-477 are irises, which depend on gaze


@lru_cache(maxsize=1)
def model():
    d = np.load(DATA)
    m = {k: d[k].astype(float) for k in ("mean", "identity", "expression")}
    names = [str(n) for n in d["expression_names"]]
    # Gaze and pupil shapes barely touch the skin and only add slack.
    use = [i for i, n in enumerate(names) if not n.startswith(("eyeLook", "Pupil"))]
    m["expression"], m["names"] = m["expression"][use], [names[i] for i in use]
    # Rough outward direction, for down-weighting landmarks turned away from the camera.
    c = m["mean"][SKIN].mean(0) - [0, 0, 9]
    n = m["mean"] - c
    m["normal"] = n / np.linalg.norm(n, axis=1, keepdims=True)
    return m


@dataclass
class View:
    lms: np.ndarray  # (478,3)
    size: tuple[int, int]
    R: np.ndarray = None
    t: np.ndarray = None
    f: float = 0.0
    expr: np.ndarray = None
    weight: np.ndarray = None
    error: float = 0.0  # mean reprojection error, % of face width

    @property
    def yaw(self):
        return float(np.degrees(np.arctan2(self.R[0, 2], self.R[2, 2])))


@dataclass
class Face:
    neutral: np.ndarray  # (478,3) cm, face space
    identity: np.ndarray
    views: list[View]


def fit(views: list[View], iters=25, identity_sigma=1.5, expr_sigma=0.12, distance=80.0) -> Face:
    M = model()
    mean, Id, Ex = M["mean"], M["identity"], M["expression"]
    ni, ne = len(Id), len(Ex)
    nv = len(views)
    per = ne + 7  # expression, rotation, translation, log focal
    a = np.zeros(ni)
    scale = []
    for v in views:
        xy = v.lms[SKIN]
        w = np.ptp(xy[:, 0]) ** 2 + np.ptp(xy[:, 1]) ** 2
        scale.append(np.sqrt(w))
        s, v.R, _ = similarity(mean[SKIN], xy * [1, -1, -1])
        v.f = s * distance
        c = xy[:, :2].mean(0) - np.array(v.size) / 2
        m = v.R @ mean[SKIN].mean(0)
        v.t = np.array([c[0] / s - m[0], -c[1] / s - m[1], -distance - m[2]])
        v.expr = np.zeros(ne)
    sigma = 0.007  # landmark noise relative to face diagonal
    corr = np.sqrt(80 / len(SKIN))  # landmarks are far from independent observations
    lam = 1e-2

    def shape(a, e):
        return mean + np.tensordot(a, Id, 1) + np.tensordot(e, Ex, 1)

    n = ni + nv * per
    for it in range(iters):
        A = np.zeros((n, n))
        b = np.zeros(n)
        A[np.arange(ni), np.arange(ni)] += 1 / identity_sigma**2
        b[:ni] -= a / identity_sigma**2
        for k, v in enumerate(views):
            X = shape(a, v.expr)[SKIN]
            c = X @ v.R.T + v.t
            d = -c[:, 2]
            uv = np.stack([v.f * c[:, 0] / d, -v.f * c[:, 1] / d], 1) + np.array(v.size) / 2
            r = (v.lms[SKIN, :2] - uv) / (scale[k] * sigma)
            view_dir = (-v.R.T @ v.t) - X
            view_dir /= np.linalg.norm(view_dir, axis=1, keepdims=True)
            facing = np.clip((M["normal"][SKIN] * view_dir).sum(1), 0, 1)
            w = 0.05 + facing
            w = w / (1 + (np.linalg.norm(r, axis=1) / 3) ** 2)  # robust to stray landmarks
            v.weight = w
            w = np.sqrt(w) * corr
            # d(uv)/d(camera point)
            J = np.zeros((len(SKIN), 2, 3))
            J[:, 0, 0] = v.f / d
            J[:, 0, 2] = v.f * c[:, 0] / d**2
            J[:, 1, 1] = -v.f / d
            J[:, 1, 2] = -v.f * c[:, 1] / d**2
            JR = J @ v.R
            Ji = np.einsum("pxj,ipj->pxi", JR, Id[:, SKIN])
            Je = np.einsum("pxj,ipj->pxi", JR, Ex[:, SKIN])
            q = c - v.t
            Q = np.zeros((len(q), 3, 3))  # d(R q)/d(left rotation) = -[Rq]x
            Q[:, 0, 1], Q[:, 0, 2], Q[:, 1, 2] = q[:, 2], -q[:, 1], q[:, 0]
            Q -= Q.transpose(0, 2, 1)
            Jf = (uv - np.array(v.size) / 2)[..., None]
            Jk = np.concatenate([Ji, Je, J @ Q, J, Jf], 2) / (scale[k] * sigma) * w[:, None, None]
            Jk = Jk.reshape(-1, Jk.shape[-1])
            rk = (r * w[:, None]).ravel()
            idx = np.concatenate([np.arange(ni), ni + k * per + np.arange(per)])
            A[np.ix_(idx, idx)] += Jk.T @ Jk
            b[idx] += Jk.T @ rk
            o = ni + k * per
            A[o + np.arange(ne), o + np.arange(ne)] += 1 / expr_sigma**2
            b[o : o + ne] -= v.expr / expr_sigma**2
            # Distance prior: portraits are shot from roughly 0.4-1.6 m, whatever the crop.
            A[o + ne + 5, o + ne + 5] += 1 / (0.35 * distance) ** 2
            b[o + ne + 5] += (-distance - v.t[2]) / (0.35 * distance) ** 2
        # Shape is only defined up to a rigid motion that pose can absorb; damping fixes the gauge.
        A[np.arange(n), np.arange(n)] *= 1 + lam
        step = np.linalg.solve(A, b)
        a = a + step[:ni]
        for k, v in enumerate(views):
            o = ni + k * per
            v.expr = np.clip(v.expr + step[o : o + ne], 0, 1)
            v.R = rodrigues(step[o + ne : o + ne + 3]) @ v.R
            v.t = v.t + step[o + ne + 3 : o + ne + 6]
            v.f *= np.exp(np.clip(step[o + ne + 6], -0.3, 0.3))
        lam = max(lam * 0.6, 1e-5)
        if np.abs(step[:ni]).max() < 1e-3 and it > 6:
            break

    neutral = shape(a, np.zeros(ne))
    # What the linear model cannot express, measured in each photo and moved back to 3D.
    num, den = np.zeros_like(neutral), np.full(len(neutral), 0.35)
    for v in views:
        X = shape(a, v.expr)
        p = project(X, v.R, v.t, v.f, v.size)
        e = v.lms[:, :2] - p[:, :2]
        v.error = float(100 * np.linalg.norm(e[SKIN], axis=1).mean() / np.ptp(v.lms[SKIN, 0]))
        cam = np.stack([e[:, 0], -e[:, 1], np.zeros(len(e))], 1) * (p[:, 2] / v.f)[:, None]
        w = np.zeros(len(neutral))
        w[SKIN] = v.weight
        num += (cam @ v.R) * w[:, None]
        den += w
    corr3 = num / den[:, None]
    length = np.linalg.norm(corr3, axis=1, keepdims=True)
    neutral = neutral + corr3 * np.minimum(1, 0.6 / np.maximum(length, 1e-9))
    return Face(neutral, a, views)
