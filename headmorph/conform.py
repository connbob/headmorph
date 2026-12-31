"""Make the skull and ears follow the person, not just the face.

Landmarks stop at the hairline. Beyond it we use two cues: how the face's proportions differ from
the base head's, and the outline of the head against the background in each photo. The outline is
fitted with a few smooth, symmetrical bumps over the skull, so a bad cut-out can only do so much.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import project, similarity

SKIN = slice(0, 468)
CENTRE = np.array([0.0, 3.0, -8.5])  # middle of the skull in face space, cm
_DIRS = np.array([[0, 1, 0], [0, 0.75, 0.65], [0, 0.7, -0.7], [0, 0, -1], [0, -0.6, -0.8],
                  [0.7, 0.7, 0], [1, 0.1, 0.05], [0.7, 0.15, -0.7]], float)
_DIRS /= np.linalg.norm(_DIRS, axis=1, keepdims=True)
KAPPA, LIMIT = 6.0, 3.0


@dataclass
class Outline:
    """Distance from the skull's centre to the edge of the head, along rays in one photo."""

    angle: np.ndarray  # radians clockwise from up, in the image
    radius: np.ndarray  # pixels
    weight: np.ndarray  # 0 where the edge is unclear
    long_hair: bool
    centre: np.ndarray  # pixels; where the rays start
    tilt: float  # which way is up, radians clockwise


def basis(x):
    """(n, 8) smooth bumps over the skull, mirrored left to right."""
    n = np.asarray(x, float) - CENTRE
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    n = np.c_[np.abs(n[:, 0]), n[:, 1:]]
    return np.exp(KAPPA * (n @ _DIRS.T - 1))


def displace(x, coef):
    """Radial displacement in cm."""
    n = np.asarray(x, float) - CENTRE
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    return n * np.clip(basis(x) @ coef, -LIMIT, LIMIT)[:, None]


def cut_out(rgb, lms):
    """Mask of the head and hair, with the crop's (origin, scale). Works best on plain backgrounds."""
    import cv2

    lo, hi = lms[SKIN, :2].min(0), lms[SKIN, :2].max(0)
    size = float(max(hi - lo))
    c = (lo + hi) / 2
    k = 110 / size
    o = c - np.array([1.35, 1.35]) * size
    n = int(2.7 * size * k)
    M = np.array([[k, 0, -o[0] * k], [0, k, -o[1] * k]])
    img = cv2.warpAffine((np.clip(rgb, 0, 1) * 255).astype("u1"), M, (n, n), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    inside = cv2.warpAffine(np.ones(rgb.shape[:2], "u1"), M, (n, n)) > 0
    p = ((lms[SKIN, :2] - o) * k).astype(np.float32)
    # Up in the photo is wherever the forehead is.
    up = p[10] - p[152]
    up /= max(np.linalg.norm(up), 1e-6)
    mask = np.full((n, n), cv2.GC_PR_BGD, "u1")
    mid = p.mean(0)
    ang = float(np.degrees(np.arctan2(up[0], -up[1])))
    cv2.ellipse(mask, (tuple(map(float, mid + up * 14)), (150.0, 185.0), ang), int(cv2.GC_PR_FGD), -1)
    y, x = np.mgrid[:n, :n]
    d = np.stack([x - mid[0], y - mid[1]], -1).astype(np.float32)
    along, across = d @ up, np.abs(d @ np.array([-up[1], up[0]], np.float32))
    mask[(along > 128) | ((across > 128) & (along > -20))] = cv2.GC_BGD  # farther than any head reaches
    cv2.fillConvexPoly(mask, cv2.convexHull(p).astype(int), int(cv2.GC_FGD))
    cv2.setRNGSeed(1)
    cv2.grabCut(img, mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
    m = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype("u1")
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), "u1"))
    _, lab = cv2.connectedComponents(m)
    m = lab == lab[int(np.clip(mid[1], 0, n - 1)), int(np.clip(mid[0], 0, n - 1))]
    return m, img, inside, o, k


def outline(photo) -> Outline | None:
    """Trace the head's edge in a photo whose camera is already solved."""
    v = photo.view
    photo._cut = cut_out(photo.rgb, v.lms)
    m, img, inside, o, k = photo._cut
    n = m.shape[0]
    c3 = project(CENTRE[None], v.R, v.t, v.f, v.size)[0, :2]
    c = (c3 - o) * k
    up3 = (project((CENTRE + [0, 5, 0])[None], v.R, v.t, v.f, v.size)[0, :2] - o) * k - c
    tilt = np.arctan2(up3[0], -up3[1])
    a = np.radians(np.arange(-105, 106, 5.0))
    r = np.arange(20, n)
    grey = img.astype(np.float32).mean(-1)
    rad, wt = np.zeros(len(a)), np.zeros(len(a))
    for i, t in enumerate(a + tilt):
        x, y = c[0] + r * np.sin(t), c[1] - r * np.cos(t)
        ok = (x >= 0) & (y >= 0) & (x < n - 1) & (y < n - 1)
        xi, yi = x[ok].astype(int), y[ok].astype(int)
        hit = np.nonzero(m[yi, xi])[0]
        if not len(hit) or hit[-1] + 4 >= len(xi):
            continue
        j = hit[-1]
        rad[i] = r[j] / k
        lo, hi = max(j - 4, 0), min(j + 5, len(xi) - 1)
        step = np.abs(img[yi[lo], xi[lo]].astype(float) - img[yi[hi], xi[hi]]).mean()
        wt[i] = np.clip((step - 6) / 24, 0, 1) * inside[yi[hi], xi[hi]] * (grey.std() > 4)
    # Hair past the jaw hides the skull's sides, so only the top can be trusted.
    jaw = ((v.lms[[172, 397], :2] - o) * k)
    side = np.array([np.cos(tilt), np.sin(tilt)])
    w = abs((jaw[1] - jaw[0]) @ side)
    mid = jaw.mean(0)
    probe = [mid + side * s * w * 0.85 for s in (-1, 1)]
    long_hair = sum(bool(m[int(np.clip(q[1], 0, n - 1)), int(np.clip(q[0], 0, n - 1))]) for q in probe) > 0
    return Outline(a, rad, wt, long_hair, c3, tilt) if (wt > 0.3).sum() >= 8 else None


def cached_outline(photo) -> Outline | None:
    if not hasattr(photo, "_outline"):
        try:
            photo._outline = outline(photo)
        except Exception:  # a failed cut-out only costs the extra shape
            photo._outline = None
    return photo._outline


def prior(L, D):
    """Skull growth implied by the face alone: heads scale with faces, but only part way."""
    A = np.c_[L[SKIN] - L[SKIN].mean(0), np.ones(468)]
    lin = np.linalg.lstsq(A, D[SKIN], rcond=None)[0]
    w, h = np.clip([lin[0, 0], lin[1, 1]], -0.15, 0.15)
    return np.array([0.6 * w, 0.45 * h, 0.5 * (w + h) / 2])


def fit_outline(points, target, neutral, photos, start=None, sides=True, ridge=1.2):
    """Bump heights (cm) that bring `points` out, or in, to the outlines. None without usable photos.

    points: outer surface in the base head's space, already warped to the person. target: its landmarks.
    neutral: the fitted face, in the space the photos' cameras were solved in.
    """
    coef = np.zeros(len(_DIRS)) if start is None else start.copy()
    B = basis(points)
    s, R, t = similarity(target[SKIN], neutral[SKIN])
    seen = []
    for ph in photos:
        o = cached_outline(ph)
        if o is not None and abs(ph.view.yaw) <= 75:
            seen.append((o, ph.view))
    if not seen:
        return None
    front = min(seen, key=lambda x: abs(x[1].yaw))  # turned views mistake the collar for hair
    long_hair = front[0].long_hair and abs(front[1].yaw) < 25
    for _ in range(3):
        rows, rhs = [], []
        P = points + displace(points, coef)
        for o, v in seen:
            p3 = project(s * P @ R.T + t, v.R, v.t, v.f, v.size)
            d = p3[:, :2] - o.centre
            ang = np.arctan2(d[:, 0], -d[:, 1]) - o.tilt
            ang = (ang + np.pi) % (2 * np.pi) - np.pi
            rad = np.hypot(d[:, 0], d[:, 1])
            cm = p3[:, 2].mean() / (v.f * s)
            for a, r, w in zip(o.angle, o.radius, o.weight):
                limit = np.radians(100 if sides and not long_hair else 48)
                if w < 0.05 or abs(a) > limit:
                    continue
                near = np.nonzero(np.abs(ang - a) < np.radians(4))[0]
                if not len(near):
                    continue
                j = near[np.argmax(rad[near])]
                miss = (r - rad[j]) * cm
                w = w / (1 + (miss / 2.0) ** 2)  # stray background shows up as a big miss
                rows.append(B[j] * w)
                rhs.append(miss * w)
        if len(rows) < 6:
            return None
        A, b = np.array(rows), np.array(rhs)
        A = A * np.sqrt(20 / len(A))
        b = b * np.sqrt(20 / len(b))
        H = A.T @ A + ridge**2 * 0.05 * np.eye(len(coef))
        coef = coef + np.linalg.solve(H, A.T @ b - ridge**2 * 0.05 * coef)
        coef = np.clip(coef, -LIMIT, LIMIT)
    # Bumps no photo could see follow their neighbours, or a front view would give a flat back.
    known = np.clip((np.array(rows) ** 2).sum(0) / 0.6, 0, 1)
    if known.sum() > 0:
        near = np.exp(4 * (_DIRS @ _DIRS.T - 1)) * known
        guess = 0.6 * (near @ coef) / np.maximum(near.sum(1), 1e-6)
        coef = known * coef + (1 - known) * guess
    return coef
