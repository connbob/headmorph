"""Project photos into the HL2 head's UV layout and blend them into Valve's painted texture."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import distance_transform_edt, maximum_filter, median_filter, zoom
from scipy.spatial import cKDTree

from . import raster
from .base import Base
from .fit import View
from .geometry import project
from .morph import EYE_L, EYE_R, LIP_IN_BOT, LIP_IN_TOP, SKIN, HeadWarp, smoothstep
from .raster import blur
from .source.vtf import resize

LUM = np.array([0.299, 0.587, 0.114], np.float32)


@dataclass
class Photo:
    rgb: np.ndarray  # float HxWx3
    view: View
    mask: np.ndarray | None = None  # HxW, 1 where the user painted out a part


def _blur(a, s, w=None):
    """Gaussian blur per channel, optionally normalised by a weight mask."""
    if w is None:
        return blur(a, s)
    k = np.maximum(blur(w, s), 1e-4)
    if a.ndim == 3:
        return blur(a * w[..., None], s) / k[..., None]
    return blur(a * w, s) / k


def _fill(img, mask):
    """Extend colour past UV island borders so filtering and mips do not pull in background."""
    _, (iy, ix) = distance_transform_edt(~mask, return_indices=True)
    return img[iy, ix]


def _down(a):
    a = a[: a.shape[0] // 2 * 2, : a.shape[1] // 2 * 2]
    return (a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]) / 4


def _up(a, shape):
    f = (shape[0] / a.shape[0], shape[1] / a.shape[1]) + ((1,) if a.ndim == 3 else ())
    return zoom(a, f, order=1, grid_mode=True, mode="nearest")


def pyramid_blend(a, b, m, levels=5):
    """Multi-band blend: m=1 takes `a`. Low frequencies mix widely, detail switches sharply."""
    ga, gb, gm = [a], [b], [m]
    for _ in range(levels):
        ga.append(_down(ga[-1]))
        gb.append(_down(gb[-1]))
        gm.append(_down(gm[-1]))
    out = ga[-1] * gm[-1][..., None] + gb[-1] * (1 - gm[-1][..., None])
    for i in range(levels - 1, -1, -1):
        la = ga[i] - _up(ga[i + 1], ga[i].shape)
        lb = gb[i] - _up(gb[i + 1], gb[i].shape)
        out = _up(out, ga[i].shape) + la * gm[i][..., None] + lb * (1 - gm[i][..., None])
    return out


@dataclass
class ColourMap:
    """Channelwise gamma-space gain mapping base skin tones onto the subject's."""

    src: np.ndarray
    dst: np.ndarray

    def __call__(self, rgb, amount=1.0):
        gain = (self.dst + 0.02) / (self.src + 0.02)
        out = rgb * gain ** amount
        return np.clip(out, 0, 1)

    def skinness(self, rgb):
        """How much a base texel looks like skin rather than hair, collar or lips."""
        l = np.log(np.maximum(rgb, 0.02))
        s = np.log(np.maximum(self.src, 0.02))
        d = l - s
        lum = d.mean(-1)
        chroma = np.linalg.norm(d - lum[..., None], axis=-1)
        return smoothstep(-1.15, -0.55, lum) * (1 - smoothstep(0.22, 0.5, chroma))


def uv_layout(b: Base, mesh, size):
    uv = b.mdl.verts["uv"].astype(float)
    p = np.c_[uv * size, np.zeros(len(uv))]
    # Shift triangles that sit in a neighbouring UV tile back onto the texture.
    t = mesh.tris
    off = np.floor(uv[t].mean(1))
    if np.any(off):
        q = (uv[t] - off[:, None]) * size
        ids, bary, _ = raster.rasterize(np.c_[q.reshape(-1, 2), np.zeros(len(t) * 3)],
                                        np.arange(len(t) * 3).reshape(-1, 3), size, size)
        return ids, bary
    ids, bary, _ = raster.rasterize(p, t, size, size)
    return ids, bary


# Landmarks belonging to each lip, outer edge to inner edge.
LIP_LOW = [146, 91, 181, 84, 17, 314, 405, 321, 375, 77, 90, 180, 85, 16, 315, 404, 320, 307, 96, 89, 179, 86, 15,
           316, 403, 319, 325, 95, 88, 178, 87, 14, 317, 402, 318, 324]
LIP_UP = [185, 40, 39, 37, 0, 267, 269, 270, 409, 184, 74, 73, 72, 11, 302, 303, 304, 408, 183, 42, 41, 38, 12, 268,
          271, 272, 407, 191, 80, 81, 82, 13, 312, 311, 310, 415]


def _photo_coords(warp: HeadWarp, view: View, pts):
    """Photo pixel under each surface point, including whatever expression the photo shows.

    Returned twice, for points above and below the mouth line. The lips meet on the model but may
    be parted in the photo, and a single smooth map would paint teeth across the join.
    """
    base = project(warp.target, view.R, view.t, view.f, view.size)
    r = view.lms[:, :2] - base[:, :2]
    p = project(pts, view.R, view.t, view.f, view.size)
    out = []
    for other in (LIP_LOW, LIP_UP):
        use = np.setdiff1d(np.arange(468), other)
        rbf = RBFInterpolator(base[use, :2], r[use], kernel="linear", smoothing=2.0, degree=0, neighbors=60)
        out.append(np.c_[p[:, :2] + rbf(p[:, :2]), p[:, 2]])
    return out


def _off_eyes(coords, by_eye, lms):
    """Skin never takes its colour from inside the eyes in the photo, however the lids line up: it uses the lash line instead."""
    shape = coords.shape
    out = coords.reshape(-1, 2).copy()
    for on in by_eye:
        if not len(on):
            continue
        p = out[on]
        ring = min((lms[EYE_R, :2], lms[EYE_L, :2]), key=lambda x: np.linalg.norm(x.mean(0) - p.mean(0)))
        wide = np.ptp(ring[:, 0])
        mid = ring.mean(0)
        away = ring - mid
        ring = ring + away / np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-6) * 0.035 * wide  # clear of the lid's wet edge
        a, e = ring, np.roll(ring, -1, 0) - ring
        k = ((p > ring.min(0)) & (p < ring.max(0))).all(1)
        on, p = on[k], p[k]
        if not len(on):
            continue
        q = p[:, None]
        cross = ((a[:, 1] > q[..., 1]) != ((a + e)[:, 1] > q[..., 1])) & (q[..., 0] < a[:, 0] + (q[..., 1] - a[:, 1]) * e[:, 0] / np.where(np.abs(e[:, 1]) < 1e-9, 1e-9, e[:, 1]))
        k = cross.sum(1) % 2 == 1
        on, q = on[k], q[k]
        if not len(on):
            continue
        t = np.clip(((q - a) * e).sum(-1) / np.maximum((e**2).sum(-1), 1e-9), 0, 1)
        foot = a + t[..., None] * e
        out[on] = foot[np.arange(len(on)), np.linalg.norm(foot - q, axis=-1).argmin(1)]
    return out.reshape(shape)


def mouth_line(L, x):
    """Height of the closed-mouth line at horizontal position x."""
    k = [61, 191, 80, 81, 82, 13, 312, 311, 310, 415, 291]
    o = [61, 95, 88, 178, 87, 14, 317, 402, 318, 324, 291]
    q = (L[k] + L[o]) / 2
    a = np.argsort(q[:, 0])
    return np.interp(x, q[a, 0], q[a, 1])


def _below(b: Base, pos, L):
    """Which vertices belong to the lower lip side of the mouth. The two lips touch and even overlap, so height alone can't tell:
    what matters is whether a vertex drops when the jaw opens."""
    low = pos[:, 1] < mouth_line(L, pos[:, 0])
    f = b.mdl.meshes[b.face_mesh]
    drop = np.zeros(len(pos))
    for fx in f.flexes:
        if fx.name.rstrip("LR") == "AU27":
            drop[fx.verts] = np.maximum(drop[fx.verts], -b.mdl.flex_deltas(fx)[0][:, 2])
    k = [61, *LIP_IN_TOP, 291], [61, *LIP_IN_BOT, 291]
    line = (L[k[0]] + L[k[1]]) / 2
    ids = np.unique(f.tris)
    ids = ids[(np.abs(pos[ids, 0] - line[:, 0].mean()) < np.ptp(line[:, 0]) / 2) & (np.linalg.norm(pos[ids][:, None] - line[None], axis=2).min(1) < 1.0)]
    if len(ids) < 12 or drop[ids].max() < 0.15:
        return low
    x = pos[ids, 0]
    most = np.array([drop[ids][np.abs(x - v) < 0.6].max(initial=0) for v in x])  # less towards the corners
    ok = most > 0.08
    # Only where height really is in doubt: near the line, and clear of the corners.
    ok &= (np.abs(pos[ids, 1] - mouth_line(L, x)) < 0.4) & (np.minimum(x - line[:, 0].min(), line[:, 0].max() - x) > 0.45)
    low[ids[ok]] = (drop[ids] > 0.5 * most)[ok]
    return low


def _own_lip(coords, low, near, lms, cm):
    """Keep each lip's colours on its own side of the photo's mouth, off the teeth and the dark gap. Returns the coordinates and
    how far (cm) each had to be moved, which is how far it is inside the mouth. cm: photo pixels in one."""
    a, b = lms[61, :2], lms[291, :2]
    u = (b - a) / max(np.linalg.norm(b - a), 1e-6)
    v = np.array([-u[1], u[0]])
    v = v * (1 if (lms[152, :2] - a) @ v > 0 else -1)
    wide = (b - a) @ u
    out, moved = coords.copy(), np.zeros(coords.shape[:-1])
    for ids, below in ((LIP_IN_BOT, True), (LIP_IN_TOP, False)):
        c = lms[[61, *ids, 291], :2] - a
        cu, cv = c @ u, c @ v
        o = np.argsort(cu)
        on = near & (low == below)
        q = coords[on] - a
        qu, qv = q @ u, q @ v
        edge = np.interp(qu, cu[o], cv[o])
        room = 0.07 * cm  # clear of the edge itself
        by = np.maximum(edge + room - qv, 0) if below else np.minimum(edge - room - qv, 0)
        by = by * smoothstep(0.1 * cm, 0.8 * cm, np.minimum(qu, wide - qu))  # the lips run together at the corners
        out[on] = coords[on] + by[:, None] * v
        moved[on] = np.abs(by) / cm
    return out, moved


def _calm_lips(img, zone, low, size):
    """Even out spots, glare and cracks on the lips, keeping their colour and soft shading. zone: 0..1, where the lips are."""
    ys, xs = np.nonzero(zone > 0.02)
    if len(ys) < 60:
        return img
    cut = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
    z, l = zone[cut], np.log(np.maximum(img[cut], 0.02))
    cm = size / 40
    calm = l.copy()
    for side in (low[cut], ~low[cut]):
        on = (z > 0.6) & side
        if on.sum() < 30:
            continue
        w = on.astype(np.float32)
        t = np.median(l[on], 0)
        filled = _fill(l.astype(np.float32), on)
        mid = np.stack([median_filter(filled[..., j], int(0.2 * cm) * 2 + 1) for j in range(3)], -1)
        d = _blur(mid - t, 0.12 * cm, w)
        lum = d.mean(-1, keepdims=True)
        hue = _blur(d - lum, 0.35 * cm, w) * 0.6
        lum = np.where(lum > 0.16, 0.16 + 0.25 * (lum - 0.16), np.where(lum < -0.4, -0.4 + 0.4 * (lum + 0.4), lum))
        fine = (l - mid).mean(-1, keepdims=True)
        new = t + lum + hue + 0.07 * np.tanh(fine / 0.07)
        calm = np.where(side[..., None], new, calm)
    out = img.copy()
    out[cut] = np.clip(np.exp(l + (calm - l) * z[..., None]), 0, 1)
    return out


def build(b: Base, warp: HeadWarp, pos, normal, photos: list[Photo], size=1024, even_light=0.6, detail=1.0,
          grit=0.35, hair=None, stubble=None, hair_style="keep", beard="photo", hair_rgb=(0.16, 0.11, 0.08), tidy=True, skin_rgb=None,
          smooth=0.0, rosy=0.0, beard_rgb=None):
    """Returns (RGBA face texture, ColourMap or None)."""
    mesh = b.face
    src = b.textures[b.face_mesh]
    big = np.asarray(resize(Image.fromarray((src * 255).astype("u1")), (size, size), Image.LANCZOS), np.float32) / 255
    base_rgb, alpha = big[..., :3], big[..., 3] if big.shape[2] > 3 else np.ones((size, size), np.float32)
    ids, bary = uv_layout(b, mesh, size)
    inside = ids >= 0
    P = raster.interpolate(ids, bary, mesh.tris, pos)
    N = raster.interpolate(ids, bary, mesh.tris, normal)
    N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-6)
    result = base_rgb
    cmap = None

    if photos:
        L = warp.target
        # Face mask: near a landmark, off the eyeball, feathering out under the jaw and hairline.
        used = np.unique(mesh.tris)
        d = np.full(len(pos), 9.0)
        d[used] = cKDTree(L[SKIN]).query(pos[used])[0]
        dist = raster.interpolate(ids, bary, mesh.tris, d[:, None])[..., 0]
        mask = 1 - smoothstep(1.5, 3.0, dist)
        for c, shift, r in warp.eyes:
            e = np.linalg.norm(P - (c + shift), axis=2)
            mask *= smoothstep(0.8 * r, 0.9 * r, e)  # nothing from inside the head
        mask *= inside
        flat = P.reshape(-1, 3)
        by_eye = [np.flatnonzero(inside.ravel() & (np.linalg.norm(flat - c - shift, axis=1) < 2.4 * r)) for c, shift, r in warp.eyes]

        from . import wear

        # The lips meet edge to edge, so their inner sides hide from every camera, yet show as soon as the mouth moves.
        below = raster.interpolate(ids, bary, mesh.tris, _below(b, pos, L)[:, None].astype(float))[..., 0] > 0.5
        over = P[..., 1] - mouth_line(L, P[..., 0])
        sure = 0.15 * smoothstep(0.2, 1.0, np.minimum(P[..., 0] - L[61, 0], L[291, 0] - P[..., 0]))  # clear of the line, height decides
        below = np.where(np.abs(over) > sure, over < 0, below)
        lip = (wear.lips(P, L) * inside * (P[..., 2] > L[[61, 291], 2].min() - 1.0)).astype(np.float32)
        q = np.linspace(0, len(LIP_IN_TOP) + 1, 40)
        seam = ((L[[61, *LIP_IN_TOP, 291]] + L[[61, *LIP_IN_BOT, 291]]) / 2).T
        far = np.full(mask.shape, 9.0)
        far[lip > 0] = cKDTree(np.stack([np.interp(q, np.arange(len(s)), s) for s in seam], -1)).query(P[lip > 0])[0]
        inner = lip * smoothstep(0.75, 0.4, far)

        layers, weights, dim = [], [], []
        ref_scale = np.ptp(L[SKIN, 0])
        for ph in photos:
            v = ph.view
            xy, xy_low = _photo_coords(warp, v, pos)
            tris = np.concatenate([me.tris for me, kind in zip(b.mdl.meshes, b.kinds) if len(me.tris) and kind != "glasses"])
            # Occlusion test at a fixed working resolution, in centimetres of depth.
            k = 420 / max(np.ptp(v.lms[:, 0]), np.ptp(v.lms[:, 1]))
            o = v.lms[:, :2].min(0) - 60 / k
            q = np.c_[(xy[:, :2] - o) * k, xy[:, 2]]
            _, _, zb = raster.rasterize(q, tris, 540, 540)
            pq = raster.interpolate(ids, bary, mesh.tris, np.c_[xy, q[:, :2]])
            zi = np.clip(pq[..., 3:].astype(int), 0, 539)
            vis = (pq[..., 2] < zb[zi[..., 1], zi[..., 0]] + 0.45).astype(np.float32)
            vis = np.minimum(vis, _blur(vis, size / 340))
            cam = -v.R.T @ v.t
            dirn = cam - P
            cos = (N * dirn).sum(2) / np.maximum(np.linalg.norm(dirn, axis=2), 1e-6)
            h, w = ph.rgb.shape[:2]
            frame = ((pq[..., 0] > 1) & (pq[..., 0] < w - 1) & (pq[..., 1] > 1) & (pq[..., 1] < h - 1))
            wt = smoothstep(0.12, 0.65, cos) * vis * frame * inside
            # Do not smear: oversample blur when the photo is finer than the texture.
            fine = np.ptp(v.lms[SKIN, 0]) / ref_scale / (size / 30)
            coords = pq[..., :2]
            low = raster.interpolate(ids, bary, mesh.tris, xy_low[:, :2])
            coords = np.where(below[..., None], low, coords)
            coords, within = _own_lip(coords, below, far < 1.2, v.lms, np.ptp(v.lms[SKIN, 1]) / np.ptp(L[SKIN, 1]))
            facing = dirn[..., 2] / np.maximum(np.linalg.norm(dirn, axis=2), 1e-6)
            wt = np.maximum(wt, inner * smoothstep(0.4, 0.75, facing) * frame)
            dim.append((1 - 0.4 * smoothstep(0.04, 0.3, within) * lip)[..., None].astype(np.float32))
            coords = _off_eyes(coords, by_eye, v.lms)
            im = blur(ph.rgb, 0.35 * fine) if fine > 1.3 else ph.rgb
            if ph.mask is not None:
                wt = wt * (1 - np.clip(raster.sample(ph.mask[..., None], coords)[..., 0] * 1.5, 0, 1))
            layers.append(raster.sample(im, coords).astype(np.float32))
            weights.append(wt.astype(np.float32))

        # Balance exposure/white point between photos against the most frontal one.
        ref = int(np.argmin([abs(p.view.yaw) for p in photos]))
        for i in range(len(photos)):
            both = np.minimum(weights[i], weights[ref]) * mask
            if i != ref and both.sum() > 500:
                m = lambda a: (a * both[..., None]).sum((0, 1)) / both.sum()
                layers[i] = layers[i] * np.clip((m(layers[ref]) + 0.02) / (m(layers[i]) + 0.02), 0.5, 2)
        if tidy:
            _tidy(layers, weights, P, L, mask, size)
            _borrow(layers, weights, P, L, mask)
        for i, k in enumerate(dim):
            layers[i] = (_calm_lips(layers[i], lip, below, size) if tidy else layers[i]) * k
        W = np.array(weights)
        S_ = W**4 / np.maximum((W**4).sum(0), 1e-8)
        S_ = np.array([_blur(s, size / 200) for s in S_])
        S_ /= np.maximum(S_.sum(0), 1e-6)
        photo = np.einsum("vhw,vhwc->hwc", S_, np.array(layers))
        cover = np.clip(W.max(0) * 1.6, 0, 1)

        # Skin statistics come from the well-lit middle of the face, away from beard and brows.
        core = mask * cover * (dist < 1.2)
        def tone(img):
            lum = img @ LUM
            v = lum[core > 0.6]
            lo, hi = np.percentile(v, [35, 90])
            sel = (core > 0.6) & (lum >= lo) & (lum <= hi)
            return np.median(img[sel], 0)

        if (core > 0.6).sum() > 1000:
            dst = tone(photo)
            # Valve's skin tops out near 0.55; brighter textures glow under in-game lighting.
            over = float(dst @ LUM) / 0.55
            if over > 1:
                photo = photo * over**-0.45
                dst = dst * over**-0.45
            if skin_rgb is not None:
                photo = np.clip(photo * (np.asarray(skin_rgb) + 0.02) / (dst + 0.02), 0, 1).astype(np.float32)
                dst = np.asarray(skin_rgb, float)
            cmap = ColourMap(tone(base_rgb), dst)
            skin = cmap.skinness(base_rgb)
            matched = base_rgb + (cmap(base_rgb) - base_rgb) * skin[..., None]
            m = mask * cover
            if hair_style == "keep":  # the base's own hair stays, so theirs must not smudge its edges
                from . import scalp, wear

                stray = scalp.hairness(photo, P, inside, L, dst)
                wide = blur(maximum_filter(stray, int(0.35 * size / 30) * 2 + 1), 0.15 * size / 30)  # and the soft edge and shadow beside it
                m = m * (1 - np.maximum(stray, wide * (1 - wear.sockets(P, L))))
            if stubble is None:  # keep the base's stubble only if the subject has some too
                jaw = mask * cover * (P[..., 1] < L[17, 1] - 0.6) * (dist < 1.4)
                dark = np.median((photo @ LUM)[jaw > 0.6]) / float(dst @ LUM) if (jaw > 0.6).sum() > 300 else 1.0
                stubble = float(1 - smoothstep(0.35, 0.62, dark))
            ear_z = min(L[234, 2], L[454, 2])
            zone = (smoothstep(ear_z - 2.0, ear_z + 0.5, P[..., 2]) * smoothstep(-1.5, -3.5, P[..., 1])
                    * smoothstep(L[152, 1] - 9, L[152, 1] - 5, P[..., 1]) * inside)
            lo_ = np.maximum(_blur(matched, size / 70, inside.astype(np.float32)), 0.01)
            want = dst * 0.9
            gain = np.clip(want / lo_, 1, 8)
            # Rebuild from local tone plus gently compressed detail, so whisker texture goes too.
            hf = np.clip(matched / lo_, 0.6, 1.5) ** 0.45
            clean = np.clip(lo_ * gain * hf, 0, 1)
            z = zone * (1 - stubble) * smoothstep(1.03, 1.35, gain.mean(-1))
            matched = matched + (clean - matched) * z[..., None]
            # Swap the photo's own lighting for the soft studio shading Valve painted in.
            wb = np.clip(m, 0, 1)
            lp = _blur(np.log(np.maximum(photo @ LUM, 0.02)), size / 14, wb)
            lb = _blur(np.log(np.maximum(matched @ LUM, 0.02)), size / 14, wb)
            photo = np.clip(photo * np.exp(np.clip(lb - lp, -0.7, 0.7) * even_light)[..., None], 0, 1)
            if detail != 1.0:
                low = _blur(photo, size / 170, wb)
                photo = np.clip(low + (photo - low) * detail, 0, 1)
            matched = _meet(matched, photo, m, skin * inside, size)
            # Fill outside each layer's coverage before building pyramids.
            pf = np.where((m > 0.02)[..., None], photo, matched)
            pf, mf = _fill(pf, inside), _fill(matched, inside)
            result = np.clip(pyramid_blend(pf, mf, _blur(m, size / 256)), 0, 1)

    if skin_rgb is not None and cmap is None:  # no usable photos: recolour Valve's own skin
        near = cKDTree(warp.target[[50, 280, 205, 425]]).query(P.reshape(-1, 3))[0].reshape(P.shape[:2]) < 1.2
        if (inside & near).any():
            cmap = ColourMap(np.median(base_rgb[inside & near], 0), np.asarray(skin_rgb, float))
            result = base_rgb + (cmap(base_rgb) - base_rgb) * cmap.skinness(base_rgb)[..., None]

    if beard != "photo" or (photos and stubble is not None and stubble < 0.35):
        result = _shave(result, P, warp.target, inside, size, cmap)
    if smooth > 0 and photos:
        result = _even_sides(result, P, warp.target, inside, size, smooth, cmap)
    if photos and b.key == "barney" and cmap is not None:  # his collar is painted on
        d = np.log(np.maximum(base_rgb, 0.02)) - np.log(np.maximum(cmap.src, 0.02))
        blue = _blur((d[..., 2] - d[..., 0]).astype(np.float32), size / 200, inside.astype(np.float32))
        k = smoothstep(0.35, 0.6, blue) * smoothstep(0.5, -0.5, P[..., 1] - warp.target[152, 1] - 0.55 * np.maximum(-2 - P[..., 2], 0))
        result = result + (base_rgb - result) * _blur(k.astype(np.float32), size / 500)[..., None]
    if rosy > 0:
        result = _flush(result, P, warp.target, inside, size, rosy)
    if hair_style == "keep" and cmap is not None:  # hair, and a band worn in it, come through untouched
        k = _worn(base_rgb, P, warp.target, inside, size, b.key)[..., None]
        result = result + (base_rgb - result) * k
    if hair is not None and hair_style == "keep":
        from . import scalp

        L = warp.target
        m = scalp.hairness(result, P, inside, L, scalp.skin_tone(result, P, inside, L))
        result = result + (scalp.dye(result, m > 0.6, hair) - result) * m[..., None]
    result = _paint_hair(result, P, warp.target, inside, size, hair_style, beard, hair_rgb, warp.dome,
                         lambda f: raster.interpolate(ids, bary, mesh.tris, f(pos)), hair_rgb if beard_rgb is None else beard_rgb)
    result = _fill(result, inside).astype(np.float32)
    if grit > 0 and photos:  # HL2's facemaps are contrasty, slightly desaturated and gritty
        lum = (result @ LUM)[..., None]
        result = lum + (result - lum) * (1 - 0.22 * grit)
        low = _blur(result, size / 90)
        result = result + (result - low) * 0.45 * grit
        rng = np.random.default_rng(7)
        noise = blur(rng.standard_normal((size, size)), size / 1100)
        result = result * (1 + 0.05 * grit * noise / noise.std())[..., None]
    if smooth > 0 and photos:
        result = _settle(result, P, warp.target, inside, size, min(1.0, 2 * smooth), beard)
    out = np.dstack([np.clip(result, 0, 1), alpha]).astype(np.float32)
    return out, cmap


# Places where dark colours belong: brows, eyes, nostrils and lips.
_DARK = {1.0: [70, 63, 105, 66, 107, 46, 53, 52, 65, 55, 300, 293, 334, 296, 336, 276, 283, 282, 295, 285],
         0.9: [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246, 263, 249, 390, 373, 374, 380,
               381, 382, 362, 398, 384, 385, 386, 387, 388, 466],
         0.8: [98, 327, 97, 326, 2, 64, 294], 0.7: LIP_LOW + LIP_UP + [61, 291],
         2.2: [234, 454, 127, 356, 162, 389, 21, 251, 93, 323, 132, 361]}  # the last row is sideburns and temples


def _tidy(layers, weights, P, L, mask, size):
    """Distrust loose hair, glasses frames and hard shadows lying across plain skin, and calm shiny spots."""
    from . import wear

    on = mask > 0.05
    p = P[on]
    if len(p) < 500:
        return
    plain = np.ones(len(p), np.float32)
    for reach, ids in _DARK.items():
        plain *= smoothstep(reach * 0.75, reach * 1.25, cKDTree(L[ids]).query(p)[0])
    skin = plain * smoothstep(L[2, 1] - 0.5, L[2, 1] + 0.5, p[:, 1])  # below the nose it may be a beard
    cm = size / 30  # texels per cm, roughly
    aside = np.maximum(smoothstep(2.4, 3.2, np.abs(p[:, 0])), smoothstep(L[10, 1] - 2.0, L[10, 1] - 0.8, p[:, 1])) * (1 - wear.sockets(p, L, 0.95))
    for i, (c, w) in enumerate(zip(layers, weights)):
        x, wt = c[on], w[on]
        use = (skin > 0.7) & (wt > 0.4)
        if use.sum() < 500:
            continue
        lum = x @ LUM
        lo, hi = np.percentile(lum[use], [35, 85])
        tone = np.median(x[use & (lum >= lo) & (lum <= hi)], 0)
        d = np.log(np.maximum(x, 0.02)) - np.log(np.maximum(tone, 0.02))
        dl = d.mean(1)
        odd = np.linalg.norm(d - dl[:, None], axis=1)
        dark = 1 - smoothstep(-0.95, -0.5, dl)
        thing = dark * smoothstep(0.14, 0.30, odd) + (1 - smoothstep(-1.5, -1.1, dl))  # not skin-coloured, or nearly black
        m = np.zeros(mask.shape, np.float32)
        under = 1 - smoothstep(L[152, 1] - 0.3, L[152, 1] + 0.5, p[:, 1])  # a collar can creep in below the chin
        m[on] = np.clip(np.maximum(thing * skin, under * smoothstep(0.14, 0.30, odd)), 0, 1)
        m = smoothstep(0.2, 0.5, blur(m, 0.16 * cm))  # ignores moles and freckles
        m = np.clip(blur(maximum_filter(m, int(0.3 * cm) * 2 + 1), 0.12 * cm), 0, 1)
        m[on] *= smoothstep(0.0, 0.3, plain)
        # A pale lock down the side of the face: about as bright as the skin or brighter, but less red. Shine sits further in.
        pale = smoothstep(0.10, 0.2, d[:, 1] - d[:, 0]) * smoothstep(-0.45, -0.1, dl) * aside
        lock = np.zeros_like(m)
        lock[on] = pale
        lock = smoothstep(0.25, 0.5, blur(lock, 0.1 * cm))
        m = np.maximum(m, np.clip(blur(maximum_filter(lock, int(0.25 * cm) * 2 + 1), 0.1 * cm), 0, 1) * mask)
        shade = np.zeros_like(m)
        shade[on] = dark * skin
        weights[i] = w * (1 - m) * (1 - 0.6 * blur(shade, 0.2 * cm))
        # Shine: bright and paler than the skin around it.
        glow = smoothstep(0.22, 0.6, dl) * plain
        fixed = tone * np.exp(np.minimum(dl, 0.22) + 0.12 * np.maximum(dl - 0.22, 0))[:, None]
        c[on] = x + (np.clip(fixed, 0, 1) - x) * (0.95 * glow)[:, None]


def _meet(under, over, m, skin, size):
    """Shift the head's own skin to the photo's shade where the two meet, so no step shows, fading out further away.

    m: how much the photo covers. skin: where `under` is skin."""
    w = (np.clip(m, 0, 1) * skin).astype(np.float32)
    step = np.clip(np.log(np.maximum(over, 0.02)) - np.log(np.maximum(under, 0.02)), -0.5, 0.5).astype(np.float32)
    shift = np.zeros_like(step)
    for s in (size / 14, size / 32, size / 75):  # the closer the edge, the closer the match
        near = blur(w, s)
        shift += (_blur(step, s, w) - shift) * smoothstep(0.02, 0.3, near)[..., None]
    return np.clip(under * np.exp(shift * skin[..., None]), 0, 1).astype(np.float32)


def _borrow(layers, weights, P, L, mask):
    """Add a faint layer copied from the other side of the face, used only where no photo is trusted."""
    W = np.array(weights)
    best = W.max(0)
    want = (mask > 0.05) & (best < 0.35)
    want[want] = cKDTree(L[_DARK[2.2]]).query(P[want])[0] > 1.8  # ears rarely line up
    have = (mask > 0.05) & (best > 0.45)
    if want.sum() < 50 or have.sum() < 500:
        return
    src = np.argwhere(have)[::3]
    size = len(best)
    wide = maximum_filter(want, size // 20 * 2 + 1) & (want | have)  # some way past the edge too, to see how the two sides differ
    dist, j = cKDTree(P[src[:, 0], src[:, 1]]).query(P[wide] * [-1, 1, 1], distance_upper_bound=0.8)
    ok = np.isfinite(dist)
    to, at = np.argwhere(wide)[ok], src[j[ok]]
    stack, top = np.array(layers), W.argmax(0)
    k = top[at[:, 0], at[:, 1]]
    direct = np.take_along_axis(stack, top[None, ..., None], 0)[0]
    c, w, copied = direct.copy(), np.zeros_like(best), np.zeros_like(best)
    c[to[:, 0], to[:, 1]] = stack[k, at[:, 0], at[:, 1]]
    copied[to[:, 0], to[:, 1]] = 1
    w[to[:, 0], to[:, 1]] = 0.4 * (1 - smoothstep(0.3, 0.8, dist[ok]))
    w *= want
    c = _meet(c, direct, best * have, copied, size)  # the light rarely falls the same on both sides
    layers.append(c)
    weights.append(w.astype(np.float32))


def _heal(img, bad, inside, size, seed=3, skin=None):
    """Replace texels where `bad` (0..1) with colours spread in from the good ones around them, plus some skin grain."""
    good = (inside & (bad < 0.1)).astype(np.float32)
    if good.sum() < 200:
        return img
    tone = np.broadcast_to(np.median(img[good > 0], 0), img.shape).astype(np.float32)
    for s, least in ((size / 10, 0.01), (size / 24, 0.03), (size / 60, 0.12)):
        k = smoothstep(least, 0.4, blur(good, s))[..., None]
        tone = tone + (_blur(img, s, good) - tone) * k
    if skin is not None:  # stray whiskers just outside the area must not grey it
        light = np.clip((tone @ LUM) / float(skin @ LUM), 0.8, 1.06)[..., None]
        tone = 0.25 * tone + 0.75 * np.asarray(skin, np.float32) * light
    rng = np.random.default_rng(seed)
    noise = lambda s: (lambda a: a / a.std())(blur(rng.standard_normal((size, size)).astype(np.float32), s))
    tone = tone * (1 + 0.022 * noise(size / 1300) + 0.022 * noise(size / 200))[..., None]
    k = _blur(np.clip(bad, 0, 1).astype(np.float32), size / 300, inside.astype(np.float32))[..., None]
    return np.clip(img + (tone - img) * k, 0, 1).astype(np.float32)


def _plain(img, P, inside, L, cmap):
    """Skin as bright as the cheeks, but with the hue of the whole face, or blusher would spread to wherever this goes."""
    from . import scalp

    skin = scalp.skin_tone(img, P, inside, L)
    return skin if cmap is None else np.asarray(cmap.dst) * float(skin @ LUM) / max(float(np.asarray(cmap.dst) @ LUM), 0.02)


def _whiskers(img, P, L, inside, size, cmap=None):
    """(0..1 where a beard, moustache or stubble is painted, where one could be, the skin colour)."""
    from . import scalp, wear

    zone, burn = wear.beard_zone(P, L)
    skin = _plain(img, P, inside, L, cmap)
    d = np.log(np.maximum(_blur(img, size / 400, inside.astype(np.float32)), 0.02)) - np.log(np.maximum(skin, 0.02))
    lum = d @ LUM
    odd = np.linalg.norm(d - lum[..., None], axis=-1)
    odd = odd * (1 - smoothstep(0.05, 0.12, d[..., 0] - d[..., 1]) * smoothstep(-0.4, -0.2, lum))  # blusher, not whiskers
    fine = np.log(np.maximum(img @ LUM, 0.02))  # whiskers are far more contrasty than pores
    fine = fine - _blur(fine, size / 250, inside.astype(np.float32))
    rough = np.sqrt(np.maximum(_blur(fine**2, size / 170, inside.astype(np.float32)), 0))
    whisker = np.maximum(np.maximum(smoothstep(-0.22, -0.42, lum), smoothstep(0.10, 0.2, odd)), smoothstep(0.055, 0.09, rough)) * (zone > 0.05) * inside
    if (whisker * zone).sum() < 0.02 * (zone * inside).sum():
        return np.zeros(inside.shape, np.float32), zone, skin
    # Whiskers are speckled, so treat the gaps between them as beard too.
    thick = blur(whisker.astype(np.float32), size / 90) / np.maximum(blur((inside & (zone > 0.05)).astype(np.float32), size / 90), 0.05)
    bad = np.clip(np.maximum(whisker, smoothstep(0.08, 0.3, thick)), 0, 1) * zone * inside
    ear = L[[234, 454], 1].mean()
    dark = smoothstep(-0.45, -0.75, lum)  # real hair, not shading
    bad = bad * (1 - dark * smoothstep(0.1, 0.4, burn * smoothstep(ear - 1.7, ear - 0.5, P[..., 1])))  # short sideburns may stay
    return np.maximum(bad, 0.2 * (whisker > 0.2)), zone, skin


def _shave(img, P, L, inside, size, cmap=None):
    """Take a painted beard, moustache or stubble off, using the skin beside it."""
    bad, _, skin = _whiskers(img, P, L, inside, size, cmap)
    if not bad.any():
        return img
    clean = _heal(img, bad, inside, size, skin=skin)
    return img + (clean - img) * smoothstep(0.0, 0.35, bad)[..., None]


# The middle of the face, which keeps every detail.
_FRONT = [10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1, 2, 0, 17, 18, 200, 199, 152, 70, 105, 107, 300, 334, 336, 33, 133, 159, 145, 263, 362,
          386, 374, 50, 280, 205, 425, 61, 291, 101, 330, 118, 347, 109, 338, 67, 297, 148, 377, 182, 406]


def _worn(rgb, P, L, inside, size, key):
    """0..1: painted hair, headbands and the like on the base head's own texture. rgb: that texture."""
    from . import scalp, wear

    flat = P.reshape(-1, 3)
    skin = scalp.skin_tone(rgb, P, inside, L)
    calm = blur(rgb, size / 500)
    lum = np.log(np.maximum(calm @ LUM, 0.02)) - np.log(max(float(skin @ LUM), 0.02))
    other = np.maximum((1 - ColourMap(skin, skin).skinness(calm)) * smoothstep(-0.25, -0.5, lum), scalp.hairness(rgb, P, inside, L, skin))
    ears = wear._ear_zone(flat, L).reshape(P.shape[:2]) * smoothstep(-0.8, -1.4, P[..., 2] - L[[234, 454], 2].mean()) * (key not in scalp.NO_EARS)
    face = 1 - smoothstep(0.2, 0.9, cKDTree(L[:468]).query(flat)[0].reshape(P.shape[:2]))
    high = wear.coverage(P + [0, 1.0, 0], L, 0.15)
    behind = smoothstep(-2.5, -4.0, P[..., 2] - L[[234, 454], 2].mean())
    k = other * np.maximum(high, behind) * (1 - ears) * (1 - face * (1 - high)) * inside
    return np.clip(blur(k.astype(np.float32), size / 700) / np.maximum(blur(inside.astype(np.float32), size / 700), 0.1), 0, 1)


def _even_sides(img, P, L, inside, size, amount, cmap=None):
    """Calm the blotches photos leave at the sides of the face, under the jaw and on the neck."""
    from . import scalp, wear

    flat = P.reshape(-1, 3)
    far = cKDTree(L[_FRONT]).query(flat)[0].reshape(P.shape[:2])
    ears = wear._ear_zone(flat, L).reshape(P.shape[:2])
    zone = smoothstep(1.3, 2.8, far) * (1 - 0.8 * ears) * inside
    skin = _plain(img, P, inside, L, cmap)
    on = (ears > 0.6) & inside
    if on.sum() > 200:  # ears in the base's own colouring
        own = np.median(img[on], 0)
        gain = np.clip((skin / np.maximum(own, 0.02)) / (float(skin @ LUM) / max(float(own @ LUM), 0.02)), 0.6, 1.6)
        img = np.clip(img * (1 + (gain - 1) * (ears * inside)[..., None]), 0, 1)
    hair = scalp.hairness(img, P, inside, L, skin)
    zone = zone * (1 - hair)
    d = np.log(np.maximum(img, 0.02)) - np.log(np.maximum(skin, 0.02))
    lum = d @ LUM
    odd = np.linalg.norm(d - lum[..., None], axis=-1)
    good = inside * (1 - hair) * (1 - 0.95 * smoothstep(0.12, 0.3, odd)) * (1 - 0.95 * smoothstep(-0.5, -0.9, lum))
    good = good.astype(np.float32)
    wide = _blur(img, size / 28, good)
    trust = smoothstep(0.03, 0.25, blur(good, size / 28))[..., None]
    wide = skin * 0.95 + (wide - skin * 0.95) * trust
    near = _blur(img, size / 300, inside.astype(np.float32))
    even = wide * np.clip(img / np.maximum(near, 0.02), 0.85, 1.15)  # pores stay, patches go
    # Far from the front the colour also drifts to one overall tone.
    k = (0.45 * smoothstep(3.0, 6.0, far))[..., None]
    even = even + (skin * 0.93 * np.clip(img / np.maximum(near, 0.02), 0.85, 1.15) - even) * k
    amount = min(amount * 1.6, 1.0) if amount > 0 else 0
    return np.clip(img + (even - img) * (zone * amount)[..., None], 0, 1).astype(np.float32)


def _settle(img, P, L, inside, size, amount, beard="photo"):
    """No more speckle at the sides of the face and on the neck than there is in the middle, and no lone spots."""
    from . import scalp, wear

    flat = P.reshape(-1, 3)
    w = inside.astype(np.float32)
    even = lambda a, s: _blur(a, s, w)
    lum = np.log(np.maximum(img @ LUM, 0.02)).astype(np.float32)
    broad, wide = even(lum, size / 340), even(lum, size / 60)
    fine, spot = lum - broad, broad - wide
    zone = smoothstep(1.2, 2.4, cKDTree(L[_FRONT]).query(flat)[0].reshape(P.shape[:2])) * (1 - wear._ear_zone(flat, L).reshape(P.shape[:2]))
    hair = scalp.hairness(img, P, inside, L, scalp.skin_tone(img, P, inside, L))
    if beard not in ("photo", "none"):
        from . import beards

        low = inside & (P[..., 1] < L[1, 1] + 2)
        hair[low] = np.maximum(hair[low], beards.cover(P[low], L, beard))
    zone = zone * np.clip(1 - 1.5 * even(hair.astype(np.float32), size / 200), 0, 1) * inside
    middle = inside & (cKDTree(L[[50, 280, 205, 425, 101, 330, 151, 109, 338]]).query(flat)[0].reshape(P.shape[:2]) < 1.0)
    if middle.sum() < 200:
        return img
    level = 1.4826 * float(np.median(np.abs(fine[middle])))
    rough = np.sqrt(np.maximum(even(np.minimum(fine**2, (6 * level) ** 2), size / 90), 1e-8))
    calm = fine * np.clip(0.95 * level / rough, 0.3, 1)
    calm = np.clip(calm, -3 * level, 3 * level)
    k = zone * amount
    change = (calm - fine) * k + (np.tanh(spot / 0.05) * 0.05 - spot) * k
    return np.clip(img * np.exp(change)[..., None], 0, 1).astype(np.float32)


def _flush(img, P, L, inside, size, amount):
    """Redness across the cheeks, nose and chin, a little uneven like real skin."""
    x = P.reshape(-1, 3)
    m = np.zeros(len(x))
    for ids, reach, k in (([50, 280, 205, 425, 117, 346], 2.0, 1.0), ([4, 5, 1, 45, 275], 1.2, 1.0), ([199, 200], 1.1, 0.55), ([151, 9], 1.6, 0.35),
                          ([234, 454], 2.2, 0.45)):
        m = np.maximum(m, k * np.exp(-((cKDTree(L[ids]).query(x)[0] / reach) ** 2)))
    lips = cKDTree(L[LIP_LOW + LIP_UP]).query(x)[0]
    m = (m * smoothstep(0.1, 0.4, lips)).reshape(P.shape[:2]).astype(np.float32) * inside
    rng = np.random.default_rng(12)
    patch = blur(rng.standard_normal((size, size)).astype(np.float32), size / 70)
    m = np.clip(m * (1 + 0.22 * patch / patch.std()), 0, 1.2) * amount
    return np.clip(img * np.exp(m[..., None] * np.array([0.07, -0.27, -0.22], np.float32)), 0, 1).astype(np.float32)


def _paint_hair(img, P, L, inside, size, style, beard, rgb, dome, spread, beard_rgb):
    """Shaved or hair-coloured scalp under a new hairstyle, and beards."""
    from . import beards, scalp, wear

    rgb = np.asarray(rgb, np.float32)
    rng = np.random.default_rng(4)
    fine = blur(rng.standard_normal((size, size)).astype(np.float32), size / 1500)
    fine /= fine.std()
    if style != "keep":
        img = scalp.clean(img, P, inside, dome, spread)
        cover = wear.coverage(P, L, 0.09 if style == "none" else 0.05) * (1 - wear._ear_zone(P.reshape(-1, 3), L).reshape(P.shape[:2])) * inside
        if style == "buzz":
            speck = np.clip(0.72 + 0.16 * fine, 0, 1)
            edge = np.clip(cover + 0.35 * cover * (1 - cover) * fine, 0, 1)
            img = img + (rgb * (0.85 + 0.12 * fine)[..., None] - img) * (edge * speck)[..., None]
        elif style == "none":  # a shaved head still shows a shadow
            img = img * (1 - (cover * np.clip(0.10 + 0.05 * fine, 0, 1)))[..., None]
    if beard not in ("photo", "none"):
        on = inside & (P[..., 1] < L[1, 1] + 4) & (P[..., 1] > L[152, 1] - 7)
        there = spread(lambda x: beards.carry(np.asarray(x, float), L, beard))
        m, hair, shade = beards.look(there[on], beard)
        m = m * hair * beards.allowed(P[on], L)
        colour = np.clip(np.asarray(beard_rgb, np.float32) * np.exp(shade)[:, None] * 0.95, 0, 1)
        img = img.copy()
        img[on] += (colour - img[on]) * m[:, None]
    return np.clip(img, 0, 1)


def normal_map(height, strength=1.0):
    """RGBA normal map from a height field, green pointing down the image as Source expects."""
    gy, gx = np.gradient(np.asarray(height, np.float32))
    n = np.stack([-gx * strength, -gy * strength, np.ones_like(gx)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return np.dstack([n * 0.5 + 0.5, np.ones_like(gx)]).astype(np.float32)


def relief(tex, depth, inside=None):
    """Pores, creases and stubble as a normal map, read from the finished skin's fine shading."""
    size = tex.shape[0]
    lum = np.log(np.maximum(tex[..., :3] @ LUM, 0.03))
    h = blur(lum, size / 1400) - blur(lum, size / 110)
    h = np.tanh(h / 0.16) * 0.16  # lashes, brows and lip edges are paint, not deep grooves
    return normal_map(h, depth * 4.0 * size / 1024)


def look_for_hair(photos: list[Photo]):
    """(colour or None, whether any photo shows the top of the head). Seen but no colour means shaved or bald."""
    import cv2

    from . import wear

    best, looked, scalp = None, False, False
    turn = lambda p: abs(p.view.yaw) if p.view.R is not None else 0  # not worked out yet: assume it faces the camera
    for ph in sorted(photos, key=turn)[:4]:
        try:
            m, _, inside, o, k = wear._cut(ph)
        except Exception:  # a failed cut-out only costs the colour
            continue
        l = (ph.view.lms[:, :2] - o) * k
        up = l[10] - l[152]
        face = np.zeros(m.shape, "u1")
        cv2.fillConvexPoly(face, cv2.convexHull(l[SKIN].astype(np.float32)).astype(int), 1)
        y, x = np.mgrid[: m.shape[0], : m.shape[1]]
        high = (np.stack([x, y], -1) - l[[33, 263]].mean(0)) @ up > 0.15 * up @ up  # above the eyes
        ring = m & inside & high & (cv2.erode(m.astype("u1"), np.ones((5, 5), "u1")) > 0) & (face == 0)
        q = np.argwhere(ring)[::7, ::-1]
        if len(q) < 60:
            continue
        looked = True
        c = raster.sample(ph.rgb, q / k + o)
        if ph.mask is not None:
            c = c[raster.sample(ph.mask[..., None], q / k + o)[:, 0] < 0.5]
        skin = np.median(raster.sample(ph.rgb, ph.view.lms[[50, 280, 205, 425], :2]), 0)
        f = lambda a: np.log(np.maximum(a, 0.03))
        other = np.linalg.norm(f(c) - f(skin), axis=1) > 0.55
        if other.mean() > 0.2:  # clearly different from the skin
            c, score = c[other], other.mean()
        elif len(c) and np.abs(np.median(c, 0) - skin).sum() > 0.12:  # fair hair on fair skin
            score = 0.1
        else:
            scalp = scalp or turn(ph) < 20
            continue
        gap = f(np.median(c, 0)) - f(skin)
        # Lit scalp from the side can pass for fair hair, so a bare head seen from the front needs dark hair to overrule it.
        if np.linalg.norm(gap) < 0.22 or (scalp and gap.mean() > -0.3):
            scalp = scalp or turn(ph) < 20
            continue
        if best is None or score > best[0] + 0.15:
            best = score, np.median(c, 0)
    return None if best is None else tuple(float(v) for v in np.clip(best[1], 0.02, 0.85)), looked


def iris_colour(photos: list[Photo]):
    """Median colour of the visible iris ring, or None if the eyes are too small or shut."""
    best = None
    for ph in photos:
        l = ph.view.lms
        for c, ring, top, bot in ((468, range(469, 473), 159, 145), (473, range(474, 478), 386, 374)):
            r = np.linalg.norm(l[list(ring), :2] - l[c, :2], axis=1).mean()
            if r < 3 or abs(ph.view.yaw) > 25 or l[bot, 1] - l[top, 1] < 0.8 * r:
                continue
            a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
            # Lower/side arcs only: the upper iris sits in the lid's shadow.
            a = a[(np.sin(a) > -0.3) & (np.sin(a) < 0.75)]
            pts = np.concatenate([l[c, :2] + r * q * np.c_[np.cos(a), np.sin(a)] for q in (0.55, 0.65, 0.75)])
            col = np.median(raster.sample(ph.rgb, pts), 0)
            if best is None or r > best[0]:
                best = (r, col)
    if best is None:
        return None
    c = best[1] * 1.15
    return np.clip(c * min(1, 0.5 / max(c.max(), 1e-3)), 0.03, 1)  # stay inside HL2's muted range
