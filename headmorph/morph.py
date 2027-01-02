"""Warp an HL2 head so its landmarks match a fitted face, leaving topology and rig intact."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

from . import conform, paths, raster
from .base import UNIT, Base, to_face
from .geometry import similarity

BIAS = paths.DATA / "bias.npy"
SKIN = slice(0, 468)

EYE_R = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]  # subject's right
EYE_L = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
LIP_IN_TOP = [191, 80, 81, 82, 13, 312, 311, 310, 415]
LIP_IN_BOT = [95, 88, 178, 87, 14, 317, 402, 318, 324]
MOUTH = [61, 291, 0, 17, 37, 267, 84, 314, 39, 269, 40, 270, 185, 409, 146, 375, 91, 321, 181, 405]
NOSE = [1, 2, 4, 5, 19, 94, 98, 327, 97, 326, 64, 294, 48, 278, 115, 344, 220, 440, 45, 275, 195, 197]
BROW_R = [70, 63, 105, 66, 107, 46, 53, 52, 65, 55]
BROW_L = [300, 293, 334, 296, 336, 276, 283, 282, 295, 285]
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176,
        149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

# Section -> {slider: (label, what it does to the left of the middle, and to the right)}. Each runs -1..1.
SECTIONS = {
    "Forehead": {
        "forehead_height": ("Forehead height", "lower", "higher"), "forehead_width": ("Forehead width", "narrower", "wider"),
        "forehead_depth": ("Forehead in or out", "slopes back", "sticks out")},
    "Eyebrows": {
        "brow_height": ("Eyebrow height", "lower", "higher"), "brow_angle": ("Eyebrow angle", "outer ends down", "outer ends up"),
        "brow_arch": ("Eyebrow arch", "flat", "arched"), "brow_spacing": ("Eyebrow spacing", "closer together", "further apart"),
        "brow_depth": ("Brow in or out", "flat brow", "heavy brow")},
    "Eyes": {
        "eye_size": ("Eye size", "smaller", "bigger"), "eye_width": ("Eye width", "rounder", "longer"),
        "eye_spacing": ("Eye spacing", "closer together", "further apart"), "eye_height": ("Eye height", "lower", "higher"),
        "eye_depth": ("Eye depth", "deep set", "bulging"), "eye_tilt": ("Eye tilt", "outer corners down", "outer corners up"),
        "eyelids": ("Eyelids", "wide open", "half closed"), "lower_lids": ("Lower eyelids", "pulled down", "raised")},
    "Nose": {
        "nose_length": ("Nose length", "shorter", "longer"), "nose_width": ("Nose width", "narrower", "wider"),
        "nose_bridge": ("Nose in or out", "flatter", "sticks out"), "nose_curve": ("Bridge shape", "scooped in", "hooked"),
        "nose_bridge_width": ("Bridge width", "narrower", "wider"), "nose_root": ("Top of bridge", "set back", "straight from the brow"),
        "nose_tip": ("Tip angle", "points down", "turned up"), "nose_tip_size": ("Tip size", "pointed", "round"),
        "nostril_height": ("Nostril height", "lower", "higher")},
    "Cheeks": {
        "cheekbone_height": ("Cheekbone height", "lower", "higher"), "cheekbones": ("Cheekbones", "softer", "stronger"),
        "cheek_width": ("Cheek width", "narrower", "wider"), "cheek_hollow": ("Cheeks", "full", "hollow")},
    "Mouth": {
        "mouth_width": ("Mouth width", "narrower", "wider"), "mouth_height": ("Mouth height", "lower", "higher"),
        "mouth_depth": ("Mouth in or out", "set back", "pushed out"), "mouth_corners": ("Mouth corners", "frown", "smile"),
        "lip_fullness": ("Both lips", "thinner", "fuller"), "upper_lip": ("Upper lip", "thinner", "fuller"), "lower_lip": ("Lower lip", "thinner", "fuller")},
    "Jaw and chin": {
        "jaw_width": ("Jaw width", "narrower", "wider"), "jaw_shape": ("Jaw shape", "heart", "square"),
        "jaw_height": ("Jaw corners", "lower", "higher"), "chin_length": ("Chin length", "shorter", "longer"),
        "chin_width": ("Chin width", "pointed", "broad"), "chin_forward": ("Chin in or out", "set back", "sticks out")},
    "Head and neck": {
        "head_width": ("Head width", "narrower", "wider"), "skull_height": ("Skull height", "lower", "higher"),
        "skull_width": ("Skull width", "narrower", "wider"), "skull_depth": ("Back of head", "flatter", "fuller"),
        "neck_length": ("Neck length", "shorter", "longer")},
    "Ears": {
        "ear_size": ("Ear size", "smaller", "bigger"), "ear_out": ("Ears in or out", "flat to the head", "stick out"),
        "ear_height": ("Ear height", "lower", "higher"), "ear_point": ("Ear tips", "rounder", "pointed")},
}
SLIDERS = {k: v[0] for part in SECTIONS.values() for k, v in part.items()}
MOST = 8.0  # how far sliders go with extreme shapes turned on
# Ready-made shapes: a section, and what its sliders are set to. The rest of that section goes back to the middle.
SHAPES = {
    "Nose": {"Button": dict(nose_length=-0.7, nose_width=-0.2, nose_bridge=-0.3, nose_curve=-0.6, nose_tip=0.8, nose_tip_size=0.2),
             "Hooked": dict(nose_curve=1, nose_bridge=0.3, nose_tip=-0.5, nose_length=0.3),
             "Witch": dict(nose_curve=1, nose_bridge=1, nose_length=1, nose_tip=-1, nose_tip_size=-1, nose_width=-0.3, nose_bridge_width=-0.5),
             "Roman": dict(nose_curve=0.6, nose_root=1, nose_bridge=0.3), "Scooped": dict(nose_curve=-1, nose_tip=0.5),
             "Broad": dict(nose_width=1, nose_bridge_width=0.8, nose_bridge=-0.5, nose_tip_size=0.6), "Slim": dict(nose_width=-0.8, nose_bridge_width=-0.8, nose_tip_size=-0.5),
             "Boxer": dict(nose_bridge=-0.7, nose_bridge_width=1, nose_curve=0.5, nose_width=0.6, nose_tip_size=0.5)},
    "Eyes": {"Wide": dict(eye_size=0.5, eyelids=-0.8, lower_lids=-0.4), "Sleepy": dict(eyelids=0.7, eye_tilt=-0.4), "Narrow": dict(eyelids=0.5, lower_lids=0.6, eye_width=0.4),
             "Almond": dict(eye_width=0.6, eye_tilt=0.7, eyelids=0.2), "Round": dict(eye_width=-0.7, eyelids=-0.5), "Deep set": dict(eye_depth=-0.9, eyelids=0.2)},
    "Mouth": {"Full": dict(lip_fullness=1, mouth_depth=0.3), "Thin": dict(lip_fullness=-0.9), "Pout": dict(lower_lip=0.9, upper_lip=0.4, mouth_depth=0.6, mouth_width=-0.4),
              "Wide": dict(mouth_width=0.9), "Small": dict(mouth_width=-0.9), "Smirk": dict(mouth_corners=0.6, mouth_width=0.3)},
    "Jaw and chin": {"Square": dict(jaw_shape=0.9, jaw_width=0.5, chin_width=0.6), "Heart": dict(jaw_shape=-1, chin_width=-0.5), "Strong": dict(jaw_width=0.7, chin_forward=0.7, chin_length=0.5, chin_width=0.5),
                     "Soft": dict(jaw_width=-0.4, chin_forward=-0.6, chin_length=-0.5), "Long": dict(chin_length=1, jaw_width=-0.3), "Pointed": dict(chin_width=-1, chin_length=0.4, jaw_width=-0.5)},
}


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


_FOREHEAD = 0.9, 1.0, 0.8  # cm up, forward and sideways for one step of its sliders
WIDER = 0.11  # how much one step of the head width slider widens everything


def skull_offsets(x, sliders):
    """Displacement (cm) of points on the skull for hand adjustments."""
    n = x - conform.CENTRE
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    s = lambda k: float(np.clip(sliders.get(k, 0), -MOST, MOST))
    r = x - conform.CENTRE

    def push(i, amount):
        """Grow freely, but shrink only towards the middle, never through it."""
        a = np.abs(r[:, i])
        return np.sign(r[:, i]) * np.where(amount > 0, amount, a * np.expm1(np.minimum(amount, 0) / np.maximum(a, 0.5)))

    d = np.zeros_like(x)
    d[:, 0] = x[:, 0] * ((1 + WIDER) ** s("head_width") - 1)
    d[:, 1] = push(1, s("skull_height") * 1.8 * np.clip(n[:, 1], 0, 1) ** 1.5)
    d[:, 0] += push(0, s("skull_width") * 1.2 * np.abs(n[:, 0]) * smoothstep(-0.5, 0.2, n[:, 1]))
    d[:, 2] = push(2, s("skull_depth") * 2.0 * np.clip(-n[:, 2], 0, 1) ** 1.5)
    front = smoothstep(-0.1, 0.6, n[:, 2]) * smoothstep(0.1, 0.6, n[:, 1])  # the top of the forehead goes with the face below it
    d[:, 1] += push(1, s("forehead_height") * _FOREHEAD[0] * smoothstep(0.1, 0.7, n[:, 1]))
    d[:, 2] += push(2, s("forehead_depth") * _FOREHEAD[1] * front)
    d[:, 0] += push(0, s("forehead_width") * _FOREHEAD[2] * smoothstep(0.15, 0.7, np.abs(n[:, 0])) * smoothstep(-0.6, 0.1, n[:, 2]) * smoothstep(-0.05, 0.3, n[:, 1]))
    return d


def slider_offsets(L, sliders):
    """Displacement of each landmark (cm) for hand adjustments, relative to landmarks L."""
    use = {k: float(np.clip(v, -MOST, MOST)) for k, v in sliders.items() if k in SLIDERS and v}
    # Many small moves, each measured on the face as it then is. One big move would fold the face over itself.
    n = int(np.ceil(3 * max(map(abs, use.values()), default=0)))
    x = np.array(L, float)
    for _ in range(n):
        x += _nudge(x, {k: v / n for k, v in use.items()})
    return x - L


def _nudge(L, sliders):
    """A small move of every slider at once."""
    D = np.zeros_like(L)
    g = lambda c, r: np.exp(-(((L - c) / r) ** 2).sum(1))[:, None]
    s = lambda k: sliders.get(k, 0.0)
    x, y = L[:, 0], L[:, 1]
    chin, nose, base_ = L[152], L[4], L[2]
    mouth, bridge = L[[13, 14]].mean(0), L[168]
    side = np.tanh(x / 1.5)[:, None]
    ex, ey, ez = np.eye(3)
    low = smoothstep(mouth[1] + 2.5, chin[1] + 2, y)[:, None]
    D += s("jaw_width") * 0.9 * side * low * ex
    room = max(L[17, 1] - 0.6 - chin[1], 0.0)  # a shrinking chin stops below the lip
    D += -max(s("chin_length") * 0.9, -0.3 * room) * smoothstep(mouth[1] - 0.5, chin[1], y)[:, None] * ey
    # Heart to square: the corners of the jaw against the point of the chin, with the cheekbones going the other way.
    corner = np.exp(-(((y - (mouth[1] + chin[1]) / 2) / 2.2) ** 2)) * smoothstep(1.2, 4.0, np.abs(x))
    bone = np.exp(-(((y - (bridge[1] + base_[1]) / 2) / 1.8) ** 2)) * smoothstep(3.0, 6.0, np.abs(x))
    D += s("jaw_shape") * (0.85 * corner - 0.22 * bone)[:, None] * side * ex
    D += s("jaw_shape") * 0.3 * (smoothstep(mouth[1] - 0.8, chin[1], y) * np.exp(-((x / 1.6) ** 2)))[:, None] * ey  # a pointed chin or a flat one
    D += s("chin_width") * 1.0 * side * g(chin + [0, 0.5, 0], np.array([3.4, 1.5, 4.0])) * ex
    band = np.exp(-(((y - base_[1]) / 3.0) ** 2))[:, None] * smoothstep(2.5, 6, np.abs(x))[:, None]
    D += s("cheek_width") * 0.8 * side * band * ex
    ng = g(nose - [0, 0.2, 0.8], np.array([2.2, 1.6, 2.6]))
    D += s("nose_width") * 0.45 * side * ng * ex
    D += -s("nose_length") * 0.5 * ng * ey
    D += s("nose_bridge") * 0.6 * g((nose + bridge) / 2 + [0, -0.5, 0], np.array([1.3, 3.0, 3.0])) * ez
    mg = g(mouth, np.array([4.0, 1.6, 4.0]))
    D += s("mouth_width") * 0.5 * side * mg * ex
    lip = np.sign(y - mouth[1]) * np.minimum(np.abs(y - mouth[1]), 0.8)
    D += (s("lip_fullness") * 0.35 * lip * g(mouth, np.array([2.8, 1.1, 3.0]))[:, 0])[:, None] * (ey + 0.0 * ez)
    D += s("lip_fullness") * 0.15 * g(mouth, np.array([2.8, 1.1, 3.0])) * ez
    D += s("head_width") * WIDER * x[:, None] * ex
    for i, sg in ((61, -1), (291, 1)):  # up into a smile or down into a frown, taking the cheek beside it along
        cg = g(L[i] + [0.25 * sg, 0.15, 0], np.array([1.9, 1.7, 3.5]))
        D += s("mouth_corners") * cg * [0.14 * sg, 0.65, -0.08]
    D += -s("mouth_corners") * 0.1 * g(mouth, np.array([1.5, 1.2, 3.0])) * ey  # the middle dips the other way
    D += s("mouth_height") * 0.45 * g(mouth, np.array([4.0, 1.9, 5.0])) * ey
    D += s("chin_forward") * 0.55 * g(chin + [0, 0.6, 0], np.array([3.2, 2.2, 5.0])) * ez
    for ring, sg in ((EYE_R, -1), (EYE_L, 1)):
        c = L[ring].mean(0)
        eg = g(c, np.array([2.2, 1.6, 3.0]))
        D += s("eye_size") * 0.22 * (L - c) * eg
        move = g(c, np.array([2.6, 2.4, 4.0]))
        D += s("eye_width") * 0.28 * (x - c[0])[:, None] * g(c, np.array([2.0, 1.2, 3.0])) * ex
        D += s("eye_depth") * 0.35 * move * ez
        D += s("eye_spacing") * 0.35 * sg * move * ex
        D += s("eye_height") * 0.4 * move * ey
        D += (s("eye_tilt") * 0.16 * (x - c[0]) * sg * g(c, np.array([2.0, 1.7, 3.0]))[:, 0])[:, None] * ey  # up at the outer corner
    for ring in (BROW_R, BROW_L):
        c = L[ring].mean(0)
        bg = g(c, np.array([3.4, 1.2, 4.0]))
        D += s("brow_height") * 0.65 * bg * ey
        D += s("brow_angle") * 0.22 * ((np.abs(x) - abs(c[0])) * bg[:, 0])[:, None] * ey  # up at the outer ends
    # The bridge runs from between the eyes to just above the tip.
    down = np.clip((bridge[1] - y) / max(bridge[1] - nose[1], 0.5), -1, 2)
    mid = np.exp(-(((down - 0.45) / 0.33) ** 2)) * np.exp(-((x / 1.15) ** 2)) * (L[:, 2] > nose[2] - 4)
    D += s("nose_curve") * (0.75 * mid[:, None] * ez - 0.12 * g(nose, np.array([1.2, 0.9, 1.6])) * ey)
    D += s("nose_bridge_width") * 0.75 * np.tanh(x / 0.7)[:, None] * (np.exp(-(((down - 0.4) / 0.45) ** 2)) * np.exp(-((x / 1.7) ** 2)) * smoothstep(nose[2] - 4.5, nose[2] - 2.5, L[:, 2]))[:, None] * ex
    D += s("nose_root") * 0.5 * g(bridge + [0, 0.1, 0], np.array([1.1, 1.3, 2.5])) * ez
    tip = g(nose - [0, 0.1, 0.3], np.array([1.5, 1.1, 1.8]))
    D += s("nose_tip") * tip * [0, 0.65, 0.1]
    D += s("nose_tip_size") * 0.4 * (L - nose + [0, 0, 1.0]) * g(nose - [0, 0.1, 0.4], np.array([1.2, 1.0, 1.4]))
    for i in (48, 278):
        D += s("nostril_height") * 0.55 * g(L[i] - [0, 0.3, 0.2], np.array([0.9, 0.9, 1.5])) * ey
    D += s("mouth_depth") * 0.55 * g(mouth, np.array([3.0, 1.9, 4.0])) * ez
    for k, above in (("upper_lip", 1), ("lower_lip", -1)):
        part = smoothstep(0, 0.35, above * (y - mouth[1]))[:, None] * g(mouth, np.array([2.8, 1.15, 3.0]))
        D += s(k) * 0.5 * part * [0, above, 0.55]
    for i, bone_, in_, peak, sg in ((172, 50, 107, 105, -1), (397, 280, 336, 334, 1)):
        D += s("jaw_height") * 1.3 * g(L[i], np.array([2.6, 2.6, 4.5])) * ey
        cb = L[bone_] + [0.5 * sg, 0.5, -0.5]
        D += s("cheekbones") * g(cb, np.array([2.2, 1.4, 3.0])) * [0.7 * sg, 0, 0.6]
        D += s("cheekbone_height") * 1.1 * g(cb, np.array([2.6, 1.9, 4.0])) * ey
        D += s("brow_spacing") * 0.6 * sg * g(L[in_], np.array([1.9, 1.1, 3.0])) * ex
        D += s("brow_arch") * 0.6 * (g(L[peak], np.array([1.2, 1.0, 3.0])) - 0.5 * g(L[in_], np.array([1.0, 0.9, 3.0]))) * ey
    brow = L[BROW_R + BROW_L].mean(0)
    ridge = np.exp(-(((y - brow[1] + 0.1) / 1.1) ** 2)) * np.exp(-((x / 5.2) ** 4))
    D += s("brow_depth") * 0.95 * ridge[:, None] * ez
    top = smoothstep(brow[1] + 0.6, max(L[10, 1], brow[1] + 2.0), y)[:, None]
    D += s("forehead_height") * _FOREHEAD[0] * top * ey
    D += s("forehead_depth") * _FOREHEAD[1] * top * ez
    D += s("forehead_width") * _FOREHEAD[2] * side * top * smoothstep(1.5, 4.5, np.abs(x))[:, None] * ex
    for ids, sg in (([187, 207, 213], -1), ([411, 427, 433], 1)):  # between the cheekbone, the mouth and the corner of the jaw
        D += s("cheek_hollow") * g(L[ids].mean(0), np.array([1.9, 2.1, 3.0])) * [-0.75 * sg, 0, -0.7]
    # However far a slider goes, neither half of the face may squeeze past the middle.
    squeeze = -D[:, 0] * np.sign(x) / np.maximum(np.abs(x), 0.05) - 0.4
    D[:, 0] = np.where(squeeze > 0, -x * (0.4 + 0.25 * (1 - np.exp(-np.maximum(squeeze, 0) / 0.25))), D[:, 0])
    return D


@dataclass
class HeadWarp:
    """A smooth displacement field in face space plus rigid handling of the eyes.

    It is a function of position, not of vertex index, so one warp applies equally to every
    outfit, player/NPC variant and LOD that shares the same head.
    """

    target: np.ndarray  # landmarks after warping
    source: np.ndarray
    eyes: list  # [(centre, shift, radius)]
    chin_y: float
    ears: list = field(default_factory=list)  # [(centre, scale, shift, how pointed, how much higher, where its top is)]
    rbf: RBFInterpolator = field(repr=False, default=None)
    bare: bool = False  # press modelled hair flat, ready for a new style
    beard: str = "photo"
    sliders: dict = field(default_factory=dict)
    eye_scale: float = 1.0
    dome: object = None  # scalp.Dome laid over the old scalp
    hats: list = field(default_factory=list)  # wear.Extra pieces the hair must stay under
    worn: list = field(default_factory=list)  # and other things worn
    masks: list = field(default_factory=list)  # those of them that hide the face behind them
    lids: np.ndarray | None = field(default=None, repr=False)  # how far `apply` last moved each vertex to raise or lower the eyelids
    ears_at: list = field(default_factory=list)  # the same, even when nothing has been done to them
    pins: np.ndarray | None = field(default=None, repr=False)  # points that hold the skull in place
    seam: object = None  # cKDTree of points where the head joins the body up near the jaw

    def raw(self, x):
        return self.place(x, self.rbf(x), self.eyes, self.eye_scale, self.ears)

    def place(self, x, d, eyes, eye_scale, ears):
        """Where points x go, given how far the face would carry them."""
        # Fade out down the neck so the collar and body never move. The jaw underside keeps its shape.
        d = d * smoothstep(self.chin_y - 5.5, self.chin_y - 0.5, x[:, 1])[:, None]
        if self.seam is not None:
            d *= smoothstep(0.1, 3.0, self.seam.query(x)[0])[:, None]
        y = x + d
        for c, scale, shift, point, up, top in ears:
            q = (x - c) / [1.9, 4.0, 2.6]
            w = (1 - smoothstep(0.55, 1.25, np.linalg.norm(q, axis=1))) * smoothstep(0.0, 0.8, (x[:, 0] - c[0]) * np.sign(c[0]) + 1.0)
            y += w[:, None] * ((x - c) * (scale - 1) + shift)
            if point or up:  # the whole ear, top and all
                w = smoothstep(-0.5, 0.25, (x[:, 0] - c[0]) * np.sign(c[0])) * (1 - smoothstep(2.6, 4.2, np.abs(x[:, 2] - c[2]))) * smoothstep(-6.0, -4.8, x[:, 1] - c[1])
                w *= 1 - smoothstep(top + 0.2, top + 1.0, x[:, 1])
                y += (w * up)[:, None] * [0, 1, 0] + (point * w * smoothstep(-0.2, 1, (x[:, 1] - c[1]) / (top - c[1])) ** 2)[:, None] * [0.5 * np.sign(c[0]), 2.2, -0.9]
        for c, shift, r in eyes:
            rel = x - c
            r0 = np.linalg.norm(rel, axis=1)
            near = r0 < 2.2 * r
            if not near.any():
                continue
            q = y[near] - (c + shift)
            # Lids must stay the same distance off the eyeball or they clip through it on blinking.
            hug = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9) * r0[near, None] * eye_scale
            w = 1 - smoothstep(1.15 * r, 2.2 * r, r0[near])
            y[near] = c + shift + q * (1 - w[:, None]) + hug * w[:, None]
        return y

    def __call__(self, x, rigid_eye=None):
        x = np.asarray(x, float)
        if rigid_eye is not None:
            c, shift, _ = self.eyes[rigid_eye]
            return c + shift + (x - c) * self.eye_scale
        return self.raw(x)

    def jacobian(self, x, h=0.02):
        x = np.asarray(x, float)
        J = np.zeros((len(x), 3, 3))
        for k in range(3):
            e = np.zeros(3)
            e[k] = h
            J[:, :, k] = (self.raw(x + e) - self.raw(x - e)) / (2 * h)
        return J


def eye_data(b: Base):
    out = []
    for e in b.mdl.eyeballs:
        out.append((to_face(e.world, b.origin), e.radius * UNIT))
    return out


def _seam(b: Base):
    """Where the head and body are separate surfaces that touch, too high up for the neck's own fade to hold them together."""
    if b.key == "alyx":  # gets a neck of its own instead
        return None
    ids = [b.mdl.meshes[i].tris.ravel() for i, k in enumerate(b.kinds) if k == "body" and len(b.mdl.meshes[i].tris)]
    if not ids:
        return None
    w = b.weld[b.face.tris]
    edges = np.sort(np.concatenate([w[:, [0, 1]], w[:, [1, 2]], w[:, [2, 0]]]), 1)
    edges, n = np.unique(edges, axis=0, return_counts=True)
    f = np.unique(b.face.tris)
    p = b.pos[f[np.isin(b.weld[f], edges[n == 1])]]
    chin = b.lms[152, 1]
    p = p[(p[:, 1] > chin - 5.5) & (p[:, 1] < chin + 6) & (p[:, 2] < -2.5)]
    if len(p):
        p = p[cKDTree(b.pos[np.unique(np.concatenate(ids))]).query(p)[0] < 0.15]
    return cKDTree(p) if len(p) else None


def _ear(sliders, side):
    """Scale, shift, pointedness and height of the ear on one side."""
    size, out, up, point = (float(np.clip(sliders.get(k, 0), -MOST, MOST)) for k in ("ear_size", "ear_out", "ear_height", "ear_point"))
    return max(1 + 0.3 * size, 0.3), np.array([max(0.7 * out, -1.5) * np.sign(side), 0, 0]), max(point, -0.5), 0.9 * up


def _ears(b: Base, sliders):
    """[(centre, scale, shift, pointedness, height, where the top of it is)]"""
    found = []
    f = b.pos[np.unique(b.face.tris)]
    for s in (-1, 1):  # the widest part of the head just behind the cheeks
        z = b.lms[454 if s > 0 else 234, 2]
        p = f[(f[:, 1] > -7) & (f[:, 1] < 3) & (f[:, 2] < z + 1) & (f[:, 2] > z - 6)]
        c = p[np.argsort(-p[:, 0] * s)[: max(len(p) // 12, 6)]].mean(0) if len(p) else b.lms[454 if s > 0 else 234]
        c = c - [0.6 * s, 0, 0]
        edge = f[((f[:, 0] - c[0]) * s > 0.25) & (np.abs(f[:, 2] - c[2]) < 3.5) & (np.abs(f[:, 1] - c[1]) < 5)]  # what stands out from the head
        high = np.r_[c[1], np.sort(edge[edge[:, 1] > c[1], 1])]
        gap = np.flatnonzero(np.diff(high) > 1.0)  # above it there may be hair just as far out
        found.append((c, *_ear(sliders, s), max(high[gap[0]] if len(gap) else high[-1], c[1] + 1.0)))
    return found


def build(b: Base, neutral: np.ndarray | None, strength=1.0, sliders=None, photos=(), outline=1.0) -> HeadWarp:
    """`outline` is how far the skull follows the head's edge in `photos`, 0 to 1."""
    L = b.lms
    D = np.zeros_like(L)
    if neutral is not None:
        T = neutral + np.load(BIAS)
        s, R, t = similarity(T[SKIN], L[SKIN])
        D = (s * T @ R.T + t - L) * strength
    D = D + slider_offsets(L, sliders or {})
    # Opposing inner-lip landmarks coincide on a closed mouth; moving them apart would tear it open.
    top, bot = np.array(LIP_IN_TOP), np.array(LIP_IN_BOT)
    D[top] = D[bot] = (D[top] + D[bot]) / 2
    # Clamp runaway landmarks to a plausible range.
    n = np.linalg.norm(D, axis=1, keepdims=True)
    push = max([abs(v) for v in (sliders or {}).values()] + [strength, 1.0])
    D *= np.minimum(1, 2.5 * push / np.maximum(n, 1e-9))

    up = _up(sliders or {})
    D = D + up  # the whole head rises, and the neck stretches to follow

    eyes = []
    for c, r in eye_data(b):
        ring = EYE_L if c[0] > 0 else EYE_R
        eyes.append((c, D[ring].mean(0), r))

    # Pin the skull, ears and hair well away from the face, or the field extrapolates freely.
    tree = cKDTree(L[SKIN])
    dist = tree.query(b.pos)[0]
    chin_y = L[152, 1]
    cand = np.nonzero((dist > 5.0) & (b.pos[:, 1] > chin_y - 8))[0]
    picks = [cand[np.argmax(dist[cand])]]
    dd = np.linalg.norm(b.pos[cand] - b.pos[picks[0]], axis=1)
    for _ in range(70):
        j = int(np.argmax(dd))
        if dd[j] < 1.5:
            break
        picks.append(cand[j])
        dd = np.minimum(dd, np.linalg.norm(b.pos[cand] - b.pos[cand[j]], axis=1))
    pins = b.pos[picks]
    # The skull grows with the face, then meets the outline seen in the photos.
    grow = conform.prior(L, D - up)
    drift = (pins - conform.CENTRE) * grow
    if photos and outline > 0 and neutral is not None:
        top = np.unique(np.concatenate([me.tris.ravel() for me, k in zip(b.mdl.meshes, b.kinds) if k in ("face", "hair", "hat")]))
        shell = b.pos[top]
        moved = shell + (shell - conform.CENTRE) * grow
        coef = conform.fit_outline(moved, L + D, neutral, photos)
        if coef is not None:
            drift = drift + conform.displace(pins, coef) * outline
    drift += skull_offsets(pins, sliders or {}) + up
    P = np.concatenate([L[SKIN], pins])
    V = np.concatenate([D[SKIN], drift])
    smooth = np.concatenate([np.full(468, 0.25), np.full(len(pins), 0.25)])
    rbf = RBFInterpolator(P, V, kernel="linear", smoothing=smooth, degree=0)
    ears = _ears(b, sliders or {})
    return HeadWarp(L + D, L, eyes, chin_y, ears if any((sliders or {}).get(k) for k in SECTIONS["Ears"]) else [], rbf, sliders=dict(sliders or {}), eye_scale=_eye_scale(L, sliders or {}), seam=_seam(b), pins=pins, ears_at=ears)


def _eye_scale(L, sliders):
    """The eyeball grows with its lids."""
    hand = L + slider_offsets(L, {"eye_size": sliders.get("eye_size", 0)})
    around = lambda q: np.linalg.norm(q[EYE_L] - q[EYE_L].mean(0), axis=1).mean()
    return max(around(hand) / around(L), 0.6)


def _up(sliders):
    return np.array([0, 1.2 * float(np.clip(sliders.get("neck_length", 0), -2.5, MOST)), 0])


def fields(warp: HeadWarp, names, x, step=0.1):
    """How far one whole step of each slider moves points x of the model as shipped, near where the sliders are now.

    Returns {slider: (n, 3)} and {slider: [(shift, growth) of each eyeball]}."""
    L, sl = warp.source, warp.sliders
    top, bot = np.array(LIP_IN_TOP), np.array(LIP_IN_BOT)
    ends = {}
    for k in names:
        a = float(np.clip(sl.get(k, 0), -MOST, MOST))
        ends[k] = [{**sl, k: v} for v in (max(a - step, -MOST), min(a + step, MOST))]

    def drive(s):  # what `build` feeds the warp, leaving out whatever the sliders don't change
        D = slider_offsets(L, s)
        D[top] = D[bot] = (D[top] + D[bot]) / 2
        up = _up(s)
        V = np.concatenate([D[SKIN] + up, (warp.pins - conform.CENTRE) * conform.prior(L, D) + skull_offsets(warp.pins, s) + up])
        return V, [D[EYE_L if c[0] > 0 else EYE_R].mean(0) + up for c, _, _ in warp.eyes]

    driven = {k: [drive(s) for s in pair] for k, pair in ends.items()}
    P = np.concatenate([L[SKIN], warp.pins])
    change = np.concatenate([hi[0] - lo[0] for lo, hi in driven.values()], 1)
    moved = RBFInterpolator(P, change, kernel="linear", smoothing=0.25, degree=0)(x).reshape(len(x), -1, 3)
    d0, out, balls = warp.rbf(x), {}, {}
    for i, (k, (lo, hi)) in enumerate(driven.items()):
        span = ends[k][1].get(k, 0) - ends[k][0].get(k, 0)
        y, sizes = [], [_eye_scale(L, s) if k == "eye_size" else warp.eye_scale for s in ends[k]]
        for sign, size, s in zip((-0.5, 0.5), sizes, ends[k]):
            eyes = [(c, shift + sign * (h - l), r) for (c, shift, r), l, h in zip(warp.eyes, lo[1], hi[1])]
            ears = [(c, *_ear(s, c[0]), top) for c, *_, top in warp.ears_at]
            y.append(warp.place(x, d0 + sign * moved[:, i], eyes, size, ears if k.startswith("ear") else warp.ears))
        out[k] = (y[1] - y[0]) / span
        balls[k] = [((h - l) / span, (sizes[1] - sizes[0]) / span) for l, h in zip(lo[1], hi[1])]
    return out, balls


def lid_edges(b: Base, c, r):
    """(n, 2) vertices: where the skin round the eye at c, of radius r, stops."""
    w, t = b.weld[b.face.tris], b.face.tris
    edges, ends = np.concatenate([w[:, [0, 1]], w[:, [1, 2]], w[:, [2, 0]]]), np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    _, i, n = np.unique(np.sort(edges, 1), axis=0, return_index=True, return_counts=True)
    ends = ends[i[n == 1]]
    p = b.pos[ends]
    return ends[(np.linalg.norm(p - c, axis=-1).max(1) < 1.75 * r) & (p[..., 2].min(1) > c[2] - 0.2 * r)]


def _close_lips(x, normal, L):
    """Overlap the lips by a hair where they meet, or teeth glint through the join."""
    out = np.zeros_like(x)
    line = (L[LIP_IN_TOP] + L[LIP_IN_BOT]) / 2
    k = np.linspace(0, len(line) - 1, 60)
    line = np.stack([np.interp(k, np.arange(len(line)), line[:, i]) for i in range(3)], -1)
    d = cKDTree(line).query(x)[0]
    out[:, 1] = 0.05 * np.exp(-((d / 0.2) ** 2)) * np.tanh(3 * normal[:, 1])  # the upper lip's edge faces down, the lower one's up
    return out


def lids(sliders) -> dict:
    """{(upper or lower, close or open): part of that movement of the model's own eyelids that they rest at}."""
    up, low = (float(sliders.get(k, 0)) for k in ("eyelids", "lower_lids"))
    return {("upper", "close"): min(0.5 * max(up, 0), 0.9), ("upper", "open"): min(0.8 * max(-up, 0), 1.0),
            ("lower", "close"): min(0.15 * max(up, 0) + 0.45 * max(low, 0), 0.9), ("lower", "open"): min(0.8 * max(-up, 0) + 0.8 * max(-low, 0), 1.0)}


def _lid_offsets(b: Base, J, sliders):
    """Displacement (cm) of every vertex for the eyelid sliders. The eyes stay as they are, so only more or less of them shows."""
    out = np.zeros_like(b.pos)
    much = lids(sliders)
    if not any(much.values()):
        return out
    F = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
    for me in b.mdl.meshes:
        for fx in me.flexes if me.materialtype != 1 else ():
            k = much.get(fx.lid, 0)
            if k:
                out[fx.verts] += k * UNIT * np.einsum("nij,nj->ni", J[fx.verts], b.mdl.flex_deltas(fx)[0] @ F.T)
    far = np.min([np.linalg.norm(b.pos - c, axis=1) / r for c, r in eye_data(b)], 0)  # some of Valve's also stir the rest of the face
    return out * (1 - smoothstep(1.7, 2.6, far))[:, None]


def _rim(x, tris):
    """Which vertices are on the outer edge of a surface."""
    edges = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), 1)
    edges, n = np.unique(edges, axis=0, return_counts=True)
    return np.isin(np.arange(len(x)), edges[n == 1])


def _widen_eye(x, tris, c, lids, past=6.0):
    """Spread an eye's surface round the eyeball until its edge is behind the lids. Valve's ends exactly where they do.

    lids: points along the edge of the lids. past: how many degrees to go beyond them."""
    d = x - c
    r = np.linalg.norm(d, axis=1)
    turn = lambda v: (np.arctan2(v[:, 1], v[:, 0]), np.arctan2(np.hypot(v[:, 0], v[:, 1]), v[:, 2]))
    (az, a), (at, open_) = turn(d), turn(lids - c)
    more = 1.15
    if len(lids):
        apart = np.abs((az[:, None] - at[None] + np.pi) % (2 * np.pi) - np.pi)
        reach_ = np.where(apart < np.radians(24), open_[None], 0).max(1) + np.radians(past)
        more = np.where(_rim(x, tris) & (a > 0.2), np.maximum(1.15, reach_ / np.maximum(a, 0.2)), 1.15)
    new = np.minimum(a * more, np.maximum(a, np.radians(100)))
    side = np.hypot(d[:, 0], d[:, 1])
    k = np.where(side > 1e-6, np.sin(new) * r / np.maximum(side, 1e-6), 1)
    return c + np.stack([d[:, 0] * k, d[:, 1] * k, np.cos(new) * r], -1)


def reach(c, d, tris):
    """How far from c each unit direction d goes before it meets one of the triangles (n, 3, 3). Infinite if it never does."""
    if not len(tris):
        return np.full(len(d), np.inf)
    a, e1, e2 = tris[:, 0] - c, tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    q = np.cross(a, e1)
    h = np.cross(d[:, None], e2[None])
    det = (h * e1).sum(-1)
    det = np.where(np.abs(det) < 1e-9, 1e-9, det)
    v, w, t = -(h * a).sum(-1) / det, -(d @ q.T) / det, -(e2 * q).sum(1) / det
    return np.where((v > -0.02) & (w > -0.02) & (v + w < 1.02) & (t > 0.3), t, np.inf).min(1)


def _seat_eye(x, tris, c, lids, clear=0.012):
    """Sink the hidden rim of a widened eye until none of it comes through the lids. lids: (n, 3, 3) corners of the skin near it."""
    rim = _rim(x, tris)
    u = np.array([(i, j, 8 - i - j) for i in range(9) for j in range(9 - i)]) / 8  # points spread over each triangle
    x = x.copy()
    for _ in range(20):
        s = np.einsum("ij,tjk->tik", u, x[tris] - c).reshape(-1, 3)
        far = np.linalg.norm(s, axis=1)
        bad = (far > reach(c, s / np.maximum(far, 1e-9)[:, None], lids) - clear).reshape(len(tris), -1)
        i, j = np.nonzero(bad)
        near = np.unique(tris[i][u[j] > 0.12])
        near = near[rim[near]]
        if not len(near):
            break
        x[near] = c + (x[near] - c) * 0.985
    return x


def apply(b: Base, warp: HeadWarp):
    """Warp every vertex. Returns face-space positions, normals, tangents and Jacobians."""
    from . import beards, bodies, wear

    m = b.mdl
    start = wear.bare(b, warp.source) if warp.bare else b.pos
    _, first, inv = np.unique(b.weld, return_index=True, return_inverse=True)
    near = b.pos[first][:, 1] > warp.chin_y - 6
    pos_u = start[first].copy()
    pos_u[near] = warp(pos_u[near])
    pos_u += _close_lips(pos_u, b.normal[first], warp.target)
    J_u = np.tile(np.eye(3), (len(first), 1, 1))
    J_u[near] = warp.jacobian(start[first][near])
    pos, J = b.pos + (pos_u - b.pos[first])[inv], J_u[inv]  # displacement, so untouched vertices stay exact
    warp.lids = _lid_offsets(b, J, warp.sliders)
    pos = pos + warp.lids
    for me in m.meshes:
        if me.materialtype != 1:
            continue
        r = slice(me.start, me.start + me.count)
        c = b.pos[r].mean(0)
        k = int(np.argmin([np.linalg.norm(c - e[0]) for e in warp.eyes]))
        c, shift, size = warp.eyes[k][0], warp.eyes[k][1], warp.eyes[k][2] * warp.eye_scale
        skin = pos[b.face.tris]
        skin = skin[np.linalg.norm(skin.mean(1) - c - shift, axis=1) < 2.2 * size]
        x = _widen_eye(warp(b.pos[r], rigid_eye=k), me.tris - me.start, c + shift, pos[lid_edges(b, c, warp.eyes[k][2])].reshape(-1, 3))
        pos[r] = _seat_eye(x, me.tris - me.start, c + shift, skin)
        J[r] = np.eye(3) * warp.eye_scale
    f = np.unique(b.face.tris)
    if warp.bare or "/group0" in b.path:  # hats and hair clips that belong to the outfit's mesh: tuck them inside the skull
        clip = m.bone_mask("Head1") > 0.9
        clip[np.concatenate([[], *(t.ravel() for _, t in bodies.neck_skin(b))]).astype(int)] = False  # the top of a neck stays
        for me, k in zip(m.meshes, b.kinds):
            if k == "body":
                i = me.start + np.nonzero(clip[me.start : me.start + me.count] & (b.pos[me.start : me.start + me.count, 1] > warp.chin_y + 2))[0]
                pos[i] = conform.CENTRE
    thick = beards.STYLES.get(warp.beard, ("", 0.0))[1]
    if thick:
        raise_ = beards.cover(pos[f], warp.target, warp.beard) * thick
        n0 = b.normal[f] / np.maximum(np.linalg.norm(b.normal[f], axis=1, keepdims=True), 1e-9)
        _, w = np.unique(b.weld[f], return_inverse=True)
        n0 = np.stack([np.bincount(w, n0[:, k]) for k in range(3)], 1)[w]
        pos[f] += raise_[:, None] * n0 / np.maximum(np.linalg.norm(n0, axis=1, keepdims=True), 1e-9)
    det = np.linalg.det(J)
    bad = det < 0.15  # folded: fall back to the original orientation
    J[bad] = np.eye(3)
    n = np.einsum("nji,nj->ni", np.linalg.inv(J), b.normal)  # inverse transpose
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    # Where the surface itself changed, measure it again.
    fresh = raster.vertex_normals(pos, b.face.tris, b.weld)
    moved = np.linalg.norm(warp.lids, axis=1) > 0.02
    if warp.bare:
        moved |= np.linalg.norm(start - b.pos, axis=1) > 0.05
    if thick:
        moved[f] |= raise_ > 0.02
    moved &= np.isin(np.arange(len(pos)), f) & (np.linalg.norm(pos - b.pos, axis=1) > 1e-6)
    n[moved] = fresh[moved]
    return cover(b, warp, pos), n, J


def cover(b: Base, warp: HeadWarp, pos):
    """Sink the old scalp under a new one, and any modelled hair under a hat."""
    from . import bodies, scalp, wear

    if warp.dome is None:
        return pos
    pos = pos.copy()
    ids = np.unique(np.concatenate([me.tris.ravel() for me, k in zip(b.mdl.meshes, b.kinds) if k in ("face", "hair") and len(me.tris)]
                                   + [t.ravel() for _, t in bodies.neck_skin(b) if warp.bare]))
    ids = ids[~bodies.clothed(b)[ids]]
    x = pos[ids]
    n = x - conform.CENTRE
    # Only the ear itself is safe; the scalp above it is covered like the rest.
    safe = (wear._ear_zone(x, warp.target) * smoothstep(0.9, 0.99, warp.dome.place(n / np.linalg.norm(n, axis=1, keepdims=True))[1]))[:, None]
    if warp.bare and warp.dome.earless:
        safe = 0 * safe
    y = warp.dome.press(x) if warp.bare else x
    if warp.dome.nape:  # a throat stays as it is, right up to what covers the back of it
        up, way, _ = warp.dome.neck.find(x)
        throat = np.isin(ids, np.concatenate([[], *(t.ravel() for _, t in bodies.neck_skin(b))]))
        safe = np.maximum(safe, (throat * smoothstep(warp.dome.side[0] - 2, warp.dome.side[0] - 12, np.degrees(np.abs(way))) * smoothstep(0.5, -1.5, up))[:, None])
    y = y + (x - y) * safe
    pos[ids] = scalp.under_hat(y, warp.hats, masks=warp.masks) if warp.hats or warp.masks else y  # the top of an ear goes under it too
    return pos
