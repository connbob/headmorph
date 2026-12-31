"""Places on the head that can be dragged by hand, and which sliders each one works."""
from __future__ import annotations

import numpy as np

from . import conform, morph, wear

# Name: landmarks to sit on for the subject's left (the right is found by mirroring), and the sliders it moves.
_FACE = {
    "Eyebrow": ([334], ("brow_height",)),
    "End of eyebrow": ([300], ("brow_angle",)),
    "Eye": (morph.EYE_L, ("eye_spacing", "eye_height")),
    "Corner of eye": ([263], ("eye_size", "eye_tilt")),
    "Brow": ([336], ("brow_depth",)),
    "Forehead": ([10], ("forehead_height", "forehead_depth")),
    "Cheekbone": ([352], ("cheek_width",)),
    "Cheek": ([427], ("cheek_hollow",)),
    "Side of chin": ([378], ("chin_width",)),
    "Side of nose": ([278], ("nose_width",)),
    "Corner of mouth": ([291], ("mouth_width", "mouth_corners")),
    "Jaw": ([397], ("jaw_width", "jaw_shape")),
    "Nose": ([4], ("nose_length", "nose_bridge")),
    "Top lip": ([0], ("mouth_height",)),
    "Bottom lip": ([17], ("lip_fullness",)),
    "Chin": ([152], ("chin_length", "chin_forward")),
}
_RIGHT = {336: 107, 427: 207, 378: 149, 334: 105, 300: 70, 263: 33, 352: 123, 278: 48, 291: 61, 397: 172}
_STEP = 0.25


def find(h) -> list[dict]:
    """[{name, at, moves: {slider: cm moved per whole step of it}}] in the head's own space."""
    L, sliders = h.warp.target, h.settings.sliders
    base = L - morph.slider_offsets(h.warp.source, sliders)  # the face before any slider
    out = []

    def grad(k):
        most = morph.MOST
        a = sliders.get(k, 0.0)
        lo, hi = max(a - _STEP, -most), min(a + _STEP, most)
        return (morph.slider_offsets(base, {**sliders, k: hi}) - morph.slider_offsets(base, {**sliders, k: lo})) / (hi - lo)

    grads = {k: grad(k) for _, ks in _FACE.values() for k in ks}
    for name, (ids, keys) in _FACE.items():
        sides = [ids]
        if name == "Eye":
            sides.append(morph.EYE_R)
        elif ids[0] in _RIGHT:
            sides.append([_RIGHT[ids[0]]])
        for s in sides:
            out.append(dict(name=name, at=L[s].mean(0), moves={k: grads[k][s].mean(0) for k in keys}))
    close, open_, _ = morph.lids(sliders)
    for i in (386, 159):
        out.append(dict(name="Eyelid", at=L[i] + [0, 0.6 * open_ - 0.9 * close, 0], moves={"eyelids": np.array([0, -0.45, 0])}))
    # The skull and ears.
    shell = np.concatenate([h.pos[np.unique(h.base.face.tris)]] + [e.pos for e in h.extras if e.look in ("skin", "hair")])
    n = wear._unit(shell - conform.CENTRE)
    r = np.linalg.norm(shell - conform.CENTRE, axis=1)
    for name, way, move in (("Top of head", [0, 1, 0], {"skull_height": [0, 1.8, 0]}), ("Back of head", [0, 0.1, -1], {"skull_depth": [0, 0, -2.0]}),
                            ("Side of head", [1, 0.45, 0], {"skull_width": [1.1, 0, 0]}), ("Side of head", [-1, 0.45, 0], {"skull_width": [-1.1, 0, 0]})):
        near = np.argsort(-(n @ wear._unit(np.array(way, float))))[:12]
        i = near[np.argmax(r[near])]
        out.append(dict(name=name, at=shell[i], moves={k: np.array(v) for k, v in move.items()}))
    for i, s in ((454, 1), (234, -1)):
        out.append(dict(name="Ear", at=L[i] + [1.2 * s, -0.5, -2.2], moves={"ear_out": np.array([0.7 * s, 0, 0]), "ear_size": np.array([0, 0.6, 0])}))
    return out
