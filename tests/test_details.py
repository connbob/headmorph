"""Makeup, stray hair, eyelids and the joins between a head and its body."""
import cv2
import numpy as np
import pytest
from conftest import png, shot
from scipy.ndimage import binary_fill_holes
from scipy.spatial import cKDTree

from headmorph import base, bodies, export_gmod, geometry, pipeline, raster, texture

ST = pipeline.Settings
LIPS = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
LIDS = [[33, 246, 161, 160, 159, 158, 157, 173, 133], [263, 466, 388, 387, 386, 385, 384, 398, 362]]
BROWS = [[70, 63, 105, 66, 107], [300, 293, 334, 296, 336]]


def paint(img, L, polygons, colour, strength, blur):
    m = np.zeros(img.shape[:2], np.uint8)
    for p in polygons:
        cv2.fillPoly(m, [np.round(np.asarray(p)).astype(np.int32)], 255)
    m = cv2.GaussianBlur(m, (0, 0), blur)[..., None] / 255 * strength
    return (img * (1 - m) + np.array(colour) * 255 * m).astype("u1")


@pytest.fixture(scope="module")
def plain(content):
    img = shot("male_02")
    ph = pipeline.load_photo(png(img))
    return img, ph, pipeline.solve([ph]), ph.view.lms[:, :2] * (img.shape[0] / ph.rgb.shape[0])


def skin(plain, img, **k):
    """The finished face for a painted photo, on the same shape: (texture, surface points, on the face, landmarks)."""
    ph = pipeline.load_photo(png(img))
    pipeline.solve([ph])
    h = pipeline.make(plain[2], [ph], ST(**k), size=512, shape_photos=[plain[1]])
    ids, bary = texture.uv_layout(h.base, h.base.face, 512)
    return h.face_tex[..., :3], raster.interpolate(ids, bary, h.base.face.tris, h.pos), ids >= 0, h.warp.target


@pytest.mark.parametrize("key,look", [("female_04", {}), ("kleiner", {}), ("alyx", {"hair_style": "bald"})])
def test_makeup_survives(plain, key, look):
    img, _, _, L = plain
    shadow = [np.r_[L[up], L[br][::-1] * 0.75 + L[up[:5]][::-1] * 0.25] for up, br in zip(LIDS, BROWS)]
    made = paint(paint(img, L, [L[LIPS]], (0.5, 0.05, 0.1), 0.85, 1.5), L, shadow, (0.3, 0.14, 0.36), 0.75, 3)
    (a, P, on, T), (b, *_) = (skin(plain, x, base=key, **look) for x in (img, made))
    near = lambda ids, r: on & (cKDTree(T[ids]).query(P.reshape(-1, 3))[0].reshape(on.shape) < r)
    lips = near(texture.LIP_LOW[:20] + texture.LIP_UP[:20], 0.18)
    red = lambda t: np.log(t[lips].mean(0)[0] / t[lips].mean(0)[1])
    assert red(b) > red(a) + 0.5  # still lipstick, not evened out as if it were stubble
    lids = near([29, 27, 257, 259], 0.35)
    violet = lambda t: np.log(t[lids].mean(0)[2] / t[lids].mean(0)[1])
    assert violet(b) > violet(a) + 0.7  # still eyeshadow, not painted over as if it were hair


@pytest.mark.parametrize("key", ["female_04", "alyx"])
def test_a_fair_lock_of_hair_is_not_painted_on_the_cheek(plain, key):
    img, _, _, L = plain
    lock = np.array([L[67] + (-20, -30), L[67] + (8, -30), L[70] + (8, 8), L[123] + (6, 15), L[123] + (-10, 15), L[70] + (-16, 0)])
    (a, P, on, T), (b, *_) = (skin(plain, x, base=key) for x in (img, paint(img, L, [lock], (0.86, 0.76, 0.55), 1.0, 2)))
    there = on & (np.linalg.norm(P - (T[123] * 0.4 + T[70] * 0.6), axis=-1) < 1.0)
    assert there.sum() > 100
    assert np.abs(np.log(b[there].mean(0) / a[there].mean(0))).max() < 0.2


@pytest.mark.parametrize("key", ["male_07", "female_04", "alyx", "gman"])
@pytest.mark.parametrize("sliders", [{}, {"eye_size": 1}, {"eye_tilt": 1, "eye_spacing": 1}, {"eyelids": 1}, {"eyelids": -1, "lower_lids": -1}])
def test_eyes_fill_their_lids(content, key, sliders):
    """From the front and the sides, nothing shows between the eyelids and the eye."""
    h = pipeline.make(None, [], ST(base=key, sliders=sliders), size=128)
    n, m = 300, h.base.mdl
    rim = next(e for e in h.extras if e.name == "eyerims")
    tris = lambda kind: np.concatenate([me.tris for me, k in zip(m.meshes, h.base.kinds) if k == kind and len(me.tris)])
    y, x = np.mgrid[:n, :n]
    for c, s, _ in h.warp.eyes:
        c = c + s
        for yaw in (0, 40, -40):
            R = geometry.rodrigues([0, np.radians(yaw), 0])
            cam = R, -R @ c + [0, 0, -75], n * 75 / 5.0
            eye = -R.T @ cam[1]
            seen = np.zeros((n, n), bool)
            for p, t, reach in ((h.pos, tris("face"), 4), (h.pos, tris("eye"), 1.7), (rim.pos, rim.tris, 1.8)):
                a = p[t]
                out = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
                t = t[((out * (eye - a[:, 0])).sum(1) > 0) & (np.linalg.norm(a.mean(1) - c, axis=1) < reach)]
                seen |= raster.rasterize(geometry.project(p, *cam, (n, n)), t, n, n)[0] >= 0
            hole = binary_fill_holes(seen) & ~seen & (np.hypot(x - n / 2, y - n / 2) < 90)
            assert hole.sum() < 8, (yaw, int(hole.sum()))


def test_a_filler_neck_matches_the_skin_beside_it(content):
    h = pipeline.make(None, [], ST(base="male_07", body="female"), size=512)
    s = bodies.scene(h, "female", "group01")
    p, n, uv, t, _, tex = s.body[0]
    assert isinstance(tex, np.ndarray)
    f = np.unique(h.base.face.tris)
    near, i = cKDTree(s.pos[f]).query(p)
    close = (near < 0.6) & ((n * s.normal[f][i]).sum(1) > 0)
    assert close.sum() > 10
    assert np.median((n * s.normal[f][i]).sum(1)[close]) > 0.9  # lit alike
    size = len(tex)
    mine = tex[(uv[close, 1] * (size - 1)).astype(int), (uv[close, 0] * (size - 1)).astype(int)]
    st = h.base.mdl.verts["uv"][f][i[close]] % 1
    theirs = cv2.blur(h.face_tex[..., :3], (9, 9))[(st[:, 1] * 511).astype(int), (st[:, 0] * 511).astype(int)]
    assert np.abs(np.log(np.median(mine, 0) / np.median(theirs, 0))).max() < 0.15


def test_alyxs_neck_stays_joined_to_her_jaw(content):
    for style in ("keep", "bald"):
        h = pipeline.make(None, [], ST(base="alyx", hair_style=style, sliders={"jaw_width": 1, "chin_length": 1}), size=256)
        b, s = h.base, bodies.scene(h)
        i = next(i for i in bodies.body_meshes(b) if "skin" in b.material(b.mdl.meshes[i]).lower())
        p, _, _, t, _, _ = next(x for x in s.body if isinstance(x[5], int) and x[5] == i)
        ids = np.unique(t)
        edge = ids[(cKDTree(b.pos[np.unique(b.face.tris)]).query(b.pos[ids])[0] < 0.01) & (b.pos[ids, 2] > -8) & (b.pos[ids, 1] > -12)]
        assert len(edge) > 15  # the top of it is still there
        assert cKDTree(s.pos[np.unique(b.face.tris)]).query(p[edge])[0].max() < 0.05


def test_drawing_many_small_triangles_at_once_changes_nothing():
    r = np.random.default_rng(0)
    c = r.random((400, 1, 3)) * [120, 90, 5]
    p = (c + r.normal(0, 4, (400, 3, 3))).reshape(-1, 3)
    t = np.arange(1200).reshape(-1, 3)
    fast = raster.rasterize(p, t, 120, 90)
    ids, z = np.full((90, 120), -1), np.full((90, 120), np.inf, np.float32)
    for k in range(len(t)):  # on its own each one takes the plain route
        i, _, zz = raster.rasterize(p, t[k : k + 1], 120, 90)
        on = (i >= 0) & (zz < z)
        ids[on], z[on] = k, zz[on]
    assert (fast[0] == ids).all() and np.allclose(fast[2][ids >= 0], z[ids >= 0])


def test_a_measured_face_is_remembered(content, monkeypatch, tmp_path):
    monkeypatch.setattr(base.paths, "CACHE", tmp_path)
    a, b = (base.load_model(base.model_path("male_02"), "male_02") for _ in range(2))
    base.remember(a, "someone")
    monkeypatch.setattr(base, "measure", lambda b: pytest.fail("measured twice"))
    base.remember(b, "someone")
    assert np.allclose(a.lms, b.lms) and np.linalg.norm(a.lms - base.load("male_02").lms, axis=1).max() < 0.5


def daylight(h, body, outfit, size=360):
    """The most see-through area (cm2) at the neck from a few sides, counting surfaces seen from behind as open, as the games do."""
    from scipy.ndimage import binary_fill_holes, binary_opening

    s = bodies.scene(h, body, outfit)
    meshes = [(s.pos, h.base.mdl.meshes[i].tris) for i, k in enumerate(h.base.kinds) if k in ("face", "mouth", "eye")]
    meshes += [(p[0], p[3]) for p in s.body] + [(q, e.tris) for (q, _), e in zip(s.extras, h.extras) if e.look == "skin"]
    start = np.cumsum([0] + [len(p) for p, _ in meshes])
    x = np.concatenate([p for p, _ in meshes]).astype(float)
    t = np.concatenate([t + n for (_, t), n in zip(meshes, start)]).astype(int)
    c = np.array([0, h.warp.chin_y - 3, -7.0])
    y, z = np.mgrid[:size, :size] - size / 2
    worst = 0
    for yaw, pitch in ((0, 15), (-40, 35), (40, 35), (0, 35)):
        R, _, f = geometry.orbit(yaw, c, size=size, fill=30, distance=100)
        R = geometry.rodrigues([np.radians(pitch), 0, 0]) @ R
        shift = -R @ c + [0, 0, -100]
        a = x[t]
        front = ((-R.T @ shift - a[:, 0]) * np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])).sum(1) > 0
        on = raster.rasterize(geometry.project(x, R, shift, f, (size, size)), t[front], size, size)[0] >= 0
        on[-1] = True  # the body carries on below the picture
        gap = binary_fill_holes(on) & ~on & (np.hypot(y, z) < size * 0.36)
        worst = max(worst, binary_opening(gap, np.ones((3, 3))).sum() * (30 / size) ** 2)
    return worst


@pytest.mark.parametrize("key,body,outfit", [("alyx", "barney", "group01"), ("male_07", "barney", "group01"), ("female_03", "male", "group03"), ("alyx", "male", "group03")])
def test_you_cannot_see_through_a_wide_collar(content, key, body, outfit):
    h = pipeline.make(None, [], ST(base=key), size=256)
    assert daylight(h, body, outfit) < 1.5
    b, mats = export_gmod.assemble(h, bodies.choose(key, body, outfit))
    assert any(m[2] == "hm_lining" for m in mats)
