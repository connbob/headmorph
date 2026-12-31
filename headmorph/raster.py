"""Small z-buffered software rasteriser, used for both screen- and texture-space passes.

The meshes here are a few thousand triangles, so numpy is fast enough and keeps the app free
of a GPU/GL dependency (it has to run headless on macOS and Windows alike).
"""
from __future__ import annotations

import numpy as np


def rasterize(xyz, tris, w, h):
    """xyz: (N,3) pixel-space points, smaller z nearer. Returns (triangle id or -1, barycentrics, z)."""
    ids = np.full((h, w), -1, np.int32)
    zbuf = np.full((h, w), np.inf, np.float32)
    bary = np.zeros((h, w, 3), np.float32)
    p = np.asarray(xyz, np.float64)[tris]
    area = ((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
            - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
    lo = np.maximum(np.ceil(p[:, :, :2].min(1) - 0.5), 0).astype(int)
    hi = np.minimum(np.floor(p[:, :, :2].max(1) - 0.5), [w - 1, h - 1]).astype(int)
    todo = np.nonzero((np.abs(area) > 1e-12) & (lo <= hi).all(1))[0]
    if len(todo) > 50 and np.abs(area[todo]).sum() / len(todo) < 400:
        _batched(p, area, lo, hi, todo, w, ids.reshape(-1), bary.reshape(-1, 3), zbuf.reshape(-1))
        return ids, bary, zbuf
    for t in todo:
        (ax, ay, az), (bx, by, bz), (cx, cy, cz) = p[t]
        x0, y0 = lo[t]
        x1, y1 = hi[t] + 1
        X = np.arange(x0, x1) + 0.5
        Y = (np.arange(y0, y1) + 0.5)[:, None]
        u = ((bx - X) * (cy - Y) - (cx - X) * (by - Y)) / area[t]
        v = ((cx - X) * (ay - Y) - (ax - X) * (cy - Y)) / area[t]
        q = 1 - u - v
        z = u * az + v * bz + q * cz
        win = (slice(y0, y1), slice(x0, x1))
        m = (u >= -1e-6) & (v >= -1e-6) & (q >= -1e-6) & (z < zbuf[win])
        if m.any():
            zbuf[win][m] = z[m]
            ids[win][m] = t
            bary[win][m] = np.stack([u[m], v[m], q[m]], 1)
    return ids, bary, zbuf


def _batched(p, area, lo, hi, todo, w, ids, bary, zbuf, most=400_000):
    """The same as the loop in `rasterize`, for many small triangles at once. Fills ids, bary and zbuf, which are flat."""
    # One entry per row of pixels in each triangle, cut to the triangle's own width there so few pixels are tried in vain.
    tall = hi[todo, 1] - lo[todo, 1] + 1
    t = np.repeat(todo, tall)
    y = np.arange(len(t)) - np.repeat(np.cumsum(tall) - tall, tall) + lo[t, 1]
    left, right = np.full(len(t), np.inf), np.full(len(t), -np.inf)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        a, b = p[t, i], p[t, j]
        with np.errstate(divide="ignore", invalid="ignore"):
            k = (y + 0.5 - a[:, 1]) / (b[:, 1] - a[:, 1])
        on = (k >= -1e-3) & (k <= 1.001)
        x = a[on, 0] + k[on] * (b[on, 0] - a[on, 0])
        left[on], right[on] = np.minimum(left[on], x), np.maximum(right[on], x)
    first = np.maximum(np.ceil(np.maximum(left, -1) - 0.51), lo[t, 0]).astype(int)
    n = np.minimum(np.floor(np.minimum(right, w + 1) - 0.49), hi[t, 0]).astype(int) - first + 1
    t, y, first, n = (v[n > 0] for v in (t, y, first, n))
    ends, s = np.cumsum(n), 0
    while s < len(t):
        e = max(int(np.searchsorted(ends, (ends[s - 1] if s else 0) + most, "right")), s + 1)
        m = n[s:e]
        T, Y = np.repeat(t[s:e], m), np.repeat(y[s:e], m)
        X = np.arange(len(T)) - np.repeat(np.cumsum(m) - m, m) + np.repeat(first[s:e], m)
        c, at = p[T], Y * w + X
        c[..., 0] -= (X + 0.5)[:, None]
        c[..., 1] -= (Y + 0.5)[:, None]
        (ax, ay, az), (bx, by, bz), (cx, cy, cz) = c.transpose(1, 2, 0)
        u, v = (bx * cy - cx * by) / area[T], (cx * ay - ax * cy) / area[T]
        q = 1 - u - v
        z = (u * az + v * bz + q * cz).astype(np.float32)
        k = np.nonzero((u >= -1e-6) & (v >= -1e-6) & (q >= -1e-6) & (z < zbuf[at]))[0]
        at, z = at[k], z[k]
        np.minimum.at(zbuf, at, z)
        win = np.nonzero(z == zbuf[at])[0][::-1]  # among equals the first triangle is written last, and stays
        at, k = at[win], k[win]
        ids[at], bary[at] = T[k], np.stack([u[k], v[k], q[k]], 1)
        s = e


def interpolate(ids, bary, tris, attr):
    """Interpolate a per-vertex attribute over covered pixels; zero elsewhere."""
    a = np.asarray(attr, np.float32)
    out = np.einsum("hwk,hwkc->hwc", bary, a[tris[np.maximum(ids, 0)]])
    out[ids < 0] = 0
    return out


def sample(img, xy):
    """Bilinear sample an HxWxC float image at pixel coordinates (N,2), clamped at the edge."""
    h, w = img.shape[:2]
    x = np.clip(xy[..., 0] - 0.5, 0, w - 1.001)
    y = np.clip(xy[..., 1] - 0.5, 0, h - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    return ((img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx) * (1 - fy)
            + (img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx) * fy)


def vertex_normals(pos, tris, weld=None):
    """Area-weighted normals; `weld` maps vertices to shared ids so UV seams stay smooth."""
    p = pos[tris]
    fn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    n = np.zeros_like(pos)
    for k in range(3):
        np.add.at(n, tris[:, k] if weld is None else weld[tris[:, k]], fn)
    if weld is not None:
        n = n[weld]
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def gaussian(mask, sigma):
    from scipy.ndimage import gaussian_filter

    return gaussian_filter(mask.astype(np.float32), sigma)


def blur(a, sigma):
    """Gaussian blur of an HxW or HxWxC image, the same as scipy's gaussian_filter but far quicker for wide blurs."""
    import cv2

    a = np.ascontiguousarray(a, np.float32)
    sy, sx = (sigma[0], sigma[1]) if np.ndim(sigma) else (sigma, sigma)
    f = int(min(sy, sx) / 4)
    if f < 2:
        k = lambda s: 2 * int(4 * s + 0.5) + 1
        return a.copy() if max(sy, sx) < 0.05 else cv2.GaussianBlur(a, (k(sx), k(sy)), sx, sigmaY=sy, borderType=cv2.BORDER_REFLECT)
    # Wide blurs lose nothing by working on a smaller copy.
    h, w = a.shape[:2]
    small = cv2.resize(a, (max(w // f, 1), max(h // f, 1)), interpolation=cv2.INTER_AREA)
    fy, fx = h / small.shape[0], w / small.shape[1]
    less = lambda s, q: np.sqrt(max(s * s - q * q / 6, 0.01)) / q  # shrinking and growing blur a little too
    return cv2.resize(blur(small, (less(sy, fy), less(sx, fx))), (w, h), interpolation=cv2.INTER_LINEAR)
