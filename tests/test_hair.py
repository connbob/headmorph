"""Bald heads, borrowed and addon hair, hats, beards, painting and the stronger sliders."""
import lzma
import time
import zipfile

import cv2
import numpy as np
import pytest
from conftest import png, shot
from scipy.ndimage import gaussian_filter

from headmorph import accessories, addon_parts, base, bodies, conform, export_gmod, export_sbox, morph, pipeline, raster, scalp, texture, wear
from headmorph.source import addons, gma, mdl

ST = pipeline.Settings


def make(**k):
    return pipeline.make(None, [], ST(**k), size=512)


def piece(h, name):
    return next(e for e in h.extras if e.name.startswith(name))


@pytest.mark.parametrize("key", ["alyx", "male_07", "female_03", "breen"])
def test_bald_heads_are_round_and_skin_coloured(content, key):
    h = make(base=key, hair_style="bald")
    e = piece(h, "scalp")
    d = e.pos - conform.CENTRE
    top = d[:, 1] > 5
    r = np.linalg.norm(d[top], axis=1)
    assert 7.5 < r.min() and r.max() < 14
    # Smooth: every point is close to the average of its neighbours.
    n = wear._unit(e.pos[e.tris[:, 1]] - e.pos[e.tris[:, 0]])
    assert np.isfinite(n).all()
    a, b, c = (e.pos[e.tris[:, k]] for k in range(3))
    face = np.cross(b - a, c - a)
    big = np.linalg.norm(face, axis=1) > 1e-4
    out = (wear._unit(face[big]) * wear._unit((a + b + c)[big] / 3 - conform.CENTRE)).sum(1)
    assert np.abs(out[((a + b + c)[big] / 3 - conform.CENTRE)[:, 1] > 5]).min() > 0.8
    # Nothing of the old head shows through it.
    f = np.unique(h.base.face.tris)
    q = h.pos[f] - conform.CENTRE
    high = q[:, 1] > 6
    assert (np.linalg.norm(q[high], axis=1) < h.warp.dome.radius(q[high]) + 0.02).all()
    skin = bodies.tone(h)
    v = np.linspace(0.05, 0.6, 40)
    mid = np.median(e.texture[(v * 511).astype(int)][:, ::16, :3].reshape(-1, 3), 0)
    assert np.abs(np.log(mid / skin)).max() < 0.5


@pytest.mark.parametrize("hat", ["beanie_black", "beanie_teal", "beanie_brown"])
def test_hats_have_no_holes(content, hat):
    for key in ("female_06", "male_07"):
        h = make(base=key, accessories=(hat,))
        e = piece(h, "hat")
        up = np.array([[0.0, 0.7, -0.7], [0.5, 0.7, -0.5], [-0.5, 0.7, -0.5], [0.0, 0.95, -0.3], [0.0, 0.5, -0.87], [0.3, 0.8, 0.0], [0.7, 0.3, -0.6], [-0.7, 0.3, -0.6]])
        a, b, c = (e.pos[e.tris[:, k]] - conform.CENTRE for k in range(3))
        for n in up:
            w = np.stack([np.cross(b, c) @ n, np.cross(c, a) @ n, np.cross(a, b) @ n], 1)
            assert (((w >= -1e-9).all(1) | (w <= 1e-9).all(1)) & ((a + b + c) @ n > 0)).any(), (key, n)
        for n in h.warp.target[[1, 13, 50, 280, 105, 334, 152]] - conform.CENTRE:  # nose, mouth, cheeks, brows, chin
            w = np.stack([np.cross(b, c) @ n, np.cross(c, a) @ n, np.cross(a, b) @ n], 1)
            assert not (((w >= -1e-9).all(1) | (w <= 1e-9).all(1)) & ((a + b + c) @ n > 0)).any(), (key, n)


def test_every_head_can_lend_its_hair(content):
    for key in list(scalp.DONORS)[::5]:
        h = make(base="male_02", hair_style="borrow", hair_from=key)
        e = piece(h, "hair")
        d = e.pos[np.unique(e.tris)] - conform.CENTRE
        above = np.linalg.norm(d, axis=1) - h.warp.dome.radius(d)
        assert np.isfinite(d).all() and 0.0 < np.median(above) < 5


@pytest.mark.parametrize("style,colour", [("keep", (0.1, 0.3, 0.8)), ("borrow", (0.1, 0.3, 0.8))])
def test_custom_hair_colour_reaches_the_sideburns(content, style, colour):
    h = make(base="male_07", hair_style=style, hair_from="male_07", hair=colour)
    sheets = [h.face_tex[..., :3]] if style == "keep" else [piece(h, "hair").texture[..., :3]]
    blue = sum(((t[..., 2] > t[..., 0] * 1.3) & (t.sum(-1) > 0.05)).mean() for t in sheets)
    assert blue > 0.04


def outside(e, hat):
    """How many of e's vertices lie outside the hat."""
    d = e.pos[np.unique(e.tris)] - conform.CENTRE
    r = np.linalg.norm(d, axis=1)
    return (r > scalp._through(d / r[:, None], hat.pos, hat.tris) + 1e-6).sum()


@pytest.mark.parametrize("kw", [dict(base="female_03", hair_style="borrow", hair_from="chell", body="male", accessories=("beanie_green",)),
                                dict(base="male_07", hair_style="borrow", hair_from="female_04", accessories=("odessa",)),
                                dict(base="female_01", hair_style="borrow", hair_from="male_07", accessories=("beanie_black",))])
def test_hair_is_tucked_under_a_hat(content, kw):
    h = make(**kw)
    hat = piece(h, "hat")
    for e in h.extras:
        if e.look in ("hair", "skin"):
            assert outside(e, hat) == 0
    assert not [e for e in make(**kw | {"accessories": ()}).extras if e.name.startswith("hat")]


def test_outfits_and_accessories_are_separate(content):
    hats = lambda **k: [e for e in make(base="male_07", **k).extras if e.name.startswith("hat")]
    assert not hats(outfit="group03") and hats(outfit="group01", accessories=("odessa",)) and hats(outfit="group03", accessories=("odessa",))


def test_accessories_can_be_worn_together_and_moved(content):
    both = make(base="male_04", accessories=("top_hat", "cohrt_sun"))
    assert {"hat", "frames", "lenses"} <= {e.name.split("_")[0] for e in both.extras}
    assert len({e.name for e in both.extras}) == len(both.extras)
    moved = make(base="male_04", accessories=("top_hat", "cohrt_sun"), adjust={"top_hat": (1.2, 3, 0, 0)})
    a, b = piece(both, "hat").pos, piece(moved, "hat").pos
    assert np.ptp(b[:, 0]) > 1.15 * np.ptp(a[:, 0]) and b[:, 1].mean() > a[:, 1].mean() + 2
    assert np.allclose(piece(both, "lenses").pos, piece(moved, "lenses").pos)


@pytest.mark.parametrize("tag", list(accessories.GAME))
def test_every_accessory_sits_on_the_head(content, tag):
    h = make(base="female_04", hair_style="none", accessories=(tag,))
    worn = [e for e in h.extras if e.name.split("_")[0] in ("hat", "frames", "lenses", "worn")]
    p = np.concatenate([e.pos for e in worn])
    assert worn and np.isfinite(p).all() and abs(p[:, 0].mean()) < 4 and p[:, 1].max() > 0
    if accessories.GAME[tag][1] == "hat":
        assert p[:, 1].max() > h.pos[np.unique(h.base.face.tris)][:, 1].max() - 0.5


@pytest.mark.parametrize("key", ["breen", "eli", "monk", "odessa", "cohrt"])
def test_painted_beards_come_off(content, key):
    kept, gone = make(base=key, beard="photo", accessories=()), make(base=key, beard="none", accessories=())
    ids, bary = texture.uv_layout(kept.base, kept.base.face, 512)
    P = raster.interpolate(ids, bary, kept.base.face.tris, kept.pos)
    zone = (wear.beard_zone(P, kept.warp.target)[0] > 0.6) & (ids >= 0)
    skin = bodies.tone(gone)
    off = lambda h: np.linalg.norm(np.log(np.maximum(h.face_tex[zone][:, :3], 0.02) / skin), axis=1).mean()
    rough = lambda h: np.abs(h.face_tex[..., :3].mean(-1) - gaussian_filter(h.face_tex[..., :3].mean(-1), 3))[zone].mean()
    assert off(gone) < 0.75 * off(kept) and rough(gone) < rough(kept)


@pytest.mark.parametrize("kind", [k for k, v in accessories.GAME.items() if v[1] == "glasses"])
def test_glasses_touch_and_reach_the_ears(content, kind):
    h = make(base="male_04", accessories=(kind,))
    frames, lenses = piece(h, "frames"), piece(h, "lenses")
    from scipy.spatial import cKDTree

    p = np.concatenate([wear.solid(e.pos, e.tris) for e in h.extras if e.look == "frame"])
    rim = np.unique(lenses.tris)
    d = cKDTree(p).query(lenses.pos[rim])[0]
    far = np.abs(lenses.pos[rim][:, 0]) > np.percentile(np.abs(lenses.pos[rim][:, 0]), 95)
    assert d[far].max() < 0.35  # no gap between lens and frame
    ear = (h.warp.target[234] * [-1, 1, 1] + h.warp.target[454]) / 2
    assert p[:, 2].min() < ear[2] - 1.0
    small, large = (piece(make(base="male_04", accessories=(kind,), adjust={kind: (s, 0, 0, 0)}), "lenses").pos for s in (0.8, 1.3))
    assert np.ptp(large[:, 1]) > 1.3 * np.ptp(small[:, 1])


def test_the_mouth_can_smile_and_frown(content):
    flat, up, down = (make(sliders={"mouth_corners": v}).warp.target for v in (0, 1, -1))
    for i in (61, 291):
        assert up[i, 1] > flat[i, 1] + 0.25 and down[i, 1] < flat[i, 1] - 0.25
    assert abs(up[4, 1] - flat[4, 1]) < 0.05  # the nose stays


def test_drag_points_move_as_they_say(content):
    from headmorph import handles

    h = make(base="male_07", sliders={"jaw_width": 0.5})
    found = handles.find(h)
    assert {"Tip of nose", "Chin", "Corner of mouth", "Ear", "Top of head"} <= {g["name"] for g in found}
    for g in found:
        for k, move in (g["front"] | g["side"]).items():
            assert k in morph.SLIDERS and np.isfinite(move).all()
    chin = next(g for g in found if g["name"] == "Chin")
    low = make(base="male_07", sliders={"jaw_width": 0.5, "chin_length": 0.5}).warp.target[152]
    assert np.linalg.norm(low - (chin["at"] + 0.5 * chin["front"]["chin_length"])) < 0.15


def test_extreme_sliders_stay_in_one_piece(content):
    for name in morph.SLIDERS:
        for v in (-morph.MOST, morph.MOST):
            h = make(base="female_01", sliders={name: v})
            L = h.warp.target
            assert np.isfinite(h.pos).all() and np.isfinite(h.normal).all()
            assert L[454, 0] > 2 and L[234, 0] < -2 and L[377, 0] > 0 > L[148, 0]  # left is left, right is right


def test_bigger_eyes_are_bigger_in_the_game(content):
    def ball(**k):
        f = export_gmod.build(make(base="male_07", **k), "x")
        k = next(k for k in f if k.endswith("/player.mdl"))[:-4]
        return mdl.Mdl(f[k + ".mdl"], f[k + ".vvd"], f[k + ".dx90.vtx"]).eyeballs[-1].radius
    assert ball(sliders={"eye_size": 3}) > 1.2 * ball()


def test_smoothing_calms_the_sides_but_not_the_middle(content):
    ph = [pipeline.load_photo(png(shot("male_02", y))) for y in (0, -35, 35)]
    face = pipeline.solve(ph)
    a, b = (pipeline.make(face, ph, ST(base="male_07", smooth=s), size=512) for s in (0.0, 1.0))
    ids, bary = texture.uv_layout(a.base, a.base.face, 512)
    P = raster.interpolate(ids, bary, a.base.face.tris, a.pos)
    change = np.abs(a.face_tex - b.face_tex)[..., :3].mean(-1)
    near = lambda i, r: (np.linalg.norm(P - a.warp.target[i], axis=-1) < r) & (ids >= 0)
    neck = (ids >= 0) & (P[..., 1] < a.warp.chin_y - 2) & (P[..., 1] > a.warp.chin_y - 6)
    assert change[neck].mean() > 2 * change[near(4, 1.5)].mean()


def test_the_sides_are_no_noisier_than_the_middle(content):
    ph = [pipeline.load_photo(png(shot("male_02")))]  # one photo, so the sides come from the base head
    h = pipeline.make(pipeline.solve(ph), ph, ST(base="male_07"), size=1024)
    ids, bary = texture.uv_layout(h.base, h.base.face, 1024)
    P = raster.interpolate(ids, bary, h.base.face.tris, h.pos)
    L, on = h.warp.target, (ids >= 0).astype("f4")
    lum = np.log(np.maximum(h.face_tex[..., :3] @ texture.LUM, 0.02))
    fine = np.abs(lum - raster.blur(lum * on, 3) / np.maximum(raster.blur(on, 3), 0.05))
    from scipy.spatial import cKDTree

    inner = raster.blur(on, 6) > 0.97
    dist = lambda i: cKDTree(L[i]).query(P.reshape(-1, 3))[0].reshape(ids.shape)
    inner &= raster.blur(scalp.hairness(h.face_tex[..., :3], P, ids >= 0, L, scalp.skin_tone(h.face_tex[..., :3], P, ids >= 0, L)), 8) < 0.05
    side = inner & (dist(texture._FRONT) > 2.5) & (P[..., 1] > L[152, 1] + 1) & (P[..., 1] < L[10, 1]) & (P[..., 2] > -9) & (wear._ear_zone(P.reshape(-1, 3), L).reshape(ids.shape) < 0.05)
    assert side.sum() > 1000 and np.median(fine[side]) < 1.15 * np.median(fine[inner & (dist([50, 280, 205, 425, 151]) < 1)])


@pytest.mark.parametrize("key", ["alyx", "female_07", "mossman", "male_07"])
def test_a_bald_scalp_matches_the_face_in_the_photo(content, key):
    ph = [pipeline.load_photo(png(shot("male_02")))]
    h = pipeline.make(pipeline.solve(ph), ph, ST(base=key, hair_style="bald"), size=512)
    cap = np.median(piece(h, "scalp").texture[20:300:8, ::8, :3].reshape(-1, 3), 0)
    ids, bary = texture.uv_layout(h.base, h.base.face, 512)
    P = raster.interpolate(ids, bary, h.base.face.tris, h.pos)
    skin = scalp.skin_tone(h.face_tex[..., :3], P, ids >= 0, h.warp.target)
    d = np.log(cap / skin)
    assert np.abs(d).max() < 0.2 and np.ptp(d) < 0.12  # as bright, and the same hue


@pytest.mark.parametrize("key", ["alyx", "female_07"])
def test_photos_leave_kept_hair_alone(content, key):
    ph = [pipeline.load_photo(png(shot("male_02", y))) for y in (0, -35, 35)]
    h = pipeline.make(pipeline.solve(ph), ph, ST(base=key, grit=0), size=512)
    ids, bary = texture.uv_layout(h.base, h.base.face, 512)
    P = raster.interpolate(ids, bary, h.base.face.tris, h.base.pos)
    own = cv2.resize(h.base.textures[h.base.face_mesh][..., :3].astype("f4"), (512, 512), interpolation=cv2.INTER_AREA)
    dark = (own @ texture.LUM < 0.12) & (ids >= 0) & (P[..., 1] > h.base.lms[10, 1] + 1.5)
    assert dark.sum() > 500 and np.median(np.abs(h.face_tex[..., :3] - own).max(-1)[dark]) < 0.03


def test_the_hairstyle_nearest_the_photo_is_found(content):
    for key in ("female_04", "alyx", "female_02"):
        ph = [pipeline.load_photo(png(shot(key, y))) for y in (0, 35)]
        pipeline.solve(ph)
        assert key in [k for k, _ in scalp.closest(ph, texture.look_for_hair(ph)[0])[:3]], key


def test_rosy_skin_is_redder(content):
    a, b = make(rosy=0.0), make(rosy=1.0)
    near = np.unique(a.base.face.tris)
    near = near[np.linalg.norm(a.pos[near] - a.warp.target[50], axis=1) < 2]
    uv = (a.base.mdl.verts["uv"][near] % 1 * 511).astype(int)
    red = lambda h: (lambda t: np.median(t[:, 0] / t[:, 1]))(h.face_tex[uv[:, 1], uv[:, 0]])
    assert red(b) > 1.1 * red(a)


def test_quick_blur_matches_the_slow_one():
    a = np.random.default_rng(0).random((256, 256, 3)).astype("f4")
    a[60:150, 90:200] += 1
    for s in (0.7, 3, 11, 40):
        assert np.abs(raster.blur(a, s) - gaussian_filter(a, (s, s, 0))).max() < 0.03


# -- hair from installed addons ------------------------------------------------------------------
@pytest.fixture
def addon(content, tmp_path, monkeypatch):
    """An installed addon holding one player model with hair, made from the game's own."""
    src = base.model_path("alyx")
    files = {f"models/player/pretend/girl{e}": content.read(src + e) for e in (".mdl", ".vvd", ".dx90.vtx")}
    files["materials/pretend/girl_hair.vmt"] = b'"VertexLitGeneric" {}'
    path = tmp_path / "pretend_123.gma"
    path.write_bytes(gma.write("Pretend pack", files))
    (tmp_path / "broken.gma").write_bytes(b"GMAD\3" + b"\0" * 9)
    monkeypatch.setattr(addons, "installed", lambda: [tmp_path / "broken.gma", path])
    monkeypatch.setattr(addon_parts.paths, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(addon_parts, "state", {"running": False, "done": 0, "total": 0, "found": None, "error": None})
    addon_parts.donor.cache_clear()
    yield path
    addon_parts.donor.cache_clear()


def hair(r):
    return [h for h in r["found"] if h["kind"] == "hair"]


def test_strands_modelled_back_to_back_are_kept_once(content):
    e = piece(make(base="female_01", hair_style="borrow", hair_from="female_04"), "hair")
    n, m = len(e.tris), len(e.pos)
    twice = wear.finish(wear.Extra("hair", np.r_[e.pos, e.pos], None, np.r_[e.uv, e.uv], np.r_[e.tris, e.tris[:, ::-1] + m], e.texture, "hair", np.zeros(2 * m)))
    assert len(twice.tris) <= n
    out = wear._unit(twice.pos[twice.tris].mean(1) - conform.CENTRE)
    assert ((twice.normal[twice.tris].mean(1) * out).sum(1) > 0).mean() > 0.8


def searched():
    for _ in range(200):
        r = addon_parts.look()
        if not r["running"]:
            return r
        time.sleep(0.05)
    raise AssertionError("still looking")


def test_hair_from_an_installed_addon(addon):
    r = searched()
    assert r["error"] is None and len(hair(r)) == 1 and hair(r)[0]["title"] == "Pretend pack"
    before = addon.read_bytes()
    h = make(base="male_02", hair_style="borrow", hair_from="addon:" + hair(r)[0]["id"])
    assert h.credits == [("hair", "Pretend pack")] and piece(h, "hair").pos[:, 1].max() > 7
    lua = next(v for k, v in export_gmod.build(h, "x").items() if k.endswith(".lua")).decode()
    assert "Pretend pack" in lua and any(b"Pretend pack" in v for k, v in export_sbox.build(h, "x").items() if k.lower().endswith((".md", ".txt")))
    assert addon.read_bytes() == before


@pytest.mark.parametrize("kind", ["gma", "bin", "zip", "zipped gma"])
def test_an_addon_can_be_imported(addon, tmp_path, monkeypatch, kind):
    monkeypatch.setattr(addons, "IMPORTED", tmp_path / "mine")
    data = addon.read_bytes()
    f = tmp_path / "chosen"
    if kind == "gma":
        f.write_bytes(data)
    elif kind == "bin":
        f.write_bytes(lzma.compress(data, format=lzma.FORMAT_ALONE))
    else:
        with zipfile.ZipFile(f, "w") as z:
            if kind == "zipped gma":
                z.writestr("inside/pack.gma", data)
            else:
                a = addons.read_gma(addon)
                for n in a.files:
                    z.writestr(f"My pack/{n}", a.read(n))
    r = addon_parts.bring_in(f, "My pack." + kind[:3])
    assert len(hair(r)) == 1 and addon_parts.brought_in() == r["found"]
    f.unlink(), addon.unlink()  # a copy was kept
    h = make(base="male_02", hair_style="borrow", hair_from="addon:" + hair(r)[0]["id"])
    assert piece(h, "hair").pos[:, 1].max() > 7


@pytest.fixture
def character(content, tmp_path, monkeypatch):
    """An addon with a whole character of its own, made from the game's, whose files the game doesn't have."""
    src = base.model_path("kleiner")
    m = mdl.load(content, src)
    files = {f"models/player/pretend/doc{e}": content.read(src + e) for e in (".mdl", ".vvd", ".dx90.vtx")}
    text = b'"VertexLitGeneric" { "$basetexture" "models/pretend/cloth" }'
    where = "materials/" + m.cdmaterials[0].replace("\\", "/").strip("/")
    files |= {f"{where}/{m.materials[m.skins[0][me.material]]}.vmt": text for me in m.meshes if me.materialtype != 1}
    files["materials/models/pretend/cloth.vtf"] = content.read(next(f for f in (f"materials/models/kleiner/{x}.vtf" for x in ("walter_face", "kleiner_sheet", "glasses")) if content.has(f)))
    files["models/m_anm.mdl"] = b"IDST" + b"\0" * 400  # a copy of the game's own animations must never be passed on
    path = tmp_path / "doc.gma"
    path.write_bytes(gma.write("Pretend doctor", files))
    have, _ = addon_parts._game()
    monkeypatch.setattr(addon_parts, "_game", lambda: (have, set()))  # or it would be left out as one the game already has
    monkeypatch.setattr(addons, "installed", lambda: [path])
    monkeypatch.setattr(addon_parts.paths, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(addon_parts, "state", {"running": False, "done": 0, "total": 0, "found": None, "error": None})
    addon_parts.forget()
    yield {h["kind"]: "addon:" + h["id"] for h in searched()["found"]}
    addon_parts.forget()


@pytest.mark.parametrize("use", [dict(base="male_07", body=1), dict(base=1, body="auto"), dict(base=1, body="male")])
def test_heads_and_bodies_from_an_addon(character, use):
    kw = {k: character["head" if k == "base" else "body"] if v == 1 else v for k, v in use.items()}
    h = pipeline.make(None, [], ST(**kw), size=256)
    s = bodies.scene(h, kw["body"], "group01")
    assert s.body and np.isfinite(s.pos).all()
    files = export_gmod.build(h, "Test", "group01", kw["body"])
    assert any(k.endswith("/player.mdl") for k in files) and "models/m_anm.mdl" not in files
    assert "Pretend doctor" in pipeline.credit(h)
    # Whoever gets the export may not have the addon, so none of its textures may be left behind.
    left = [k for k, v in files.items() if k.endswith(".vmt") and b"models/pretend/cloth" in v]
    assert not left and export_sbox.build(h, "Test")


@pytest.mark.parametrize("data", [b"", b"nonsense", b"GMAD\3" + b"\0" * 9, b"PK\3\4junk", b"\x5d\0\0junk"])
def test_bad_addon_files_are_explained(tmp_path, monkeypatch, data):
    monkeypatch.setattr(addons, "IMPORTED", tmp_path / "mine")
    f = tmp_path / "x"
    f.write_bytes(data)
    with pytest.raises(ValueError, match="[a-z]{3}"):
        addon_parts.bring_in(f, "x.gma")
    assert not list((tmp_path / "mine").glob("*"))


def test_addon_hair_that_has_gone_is_explained(addon):
    tag = hair(searched())[0]["id"]
    addon.unlink()
    with pytest.raises(LookupError, match="no longer installed"):
        make(base="male_02", hair_style="borrow", hair_from="addon:" + tag)
    with pytest.raises(LookupError, match="Search your addons again"):
        make(base="male_02", hair_style="borrow", hair_from="addon:000000000000")


@pytest.mark.parametrize("key", ["eli", "breen", "female_01"])
def test_the_jaw_never_tears_from_the_neck(content, key):
    from scipy.spatial import cKDTree

    h = make(base=key, sliders={"jaw_width": 1, "chin_length": -1})
    b = h.base
    p = h.warp.seam.data
    i = np.concatenate([np.nonzero((np.abs(b.pos - q) < 1e-6).all(1))[0] for q in p])
    assert len(i) and np.linalg.norm(h.pos[i] - b.pos[i], axis=1).max() < 0.05
    e = piece(make(base=key, hair_style="bald"), "scalp")
    assert not ((e.pos[:, 2] > -9) & (e.pos[:, 1] < h.warp.chin_y)).any()  # the nape's cover stays at the back


@pytest.mark.parametrize("key", scalp.NO_EARS)
def test_heads_whose_hair_hides_their_ears_get_a_pair(content, key):
    assert not [e for e in make(base=key).extras if e.name == "ears"]
    h = make(base=key, hair_style="bald")
    e = piece(h, "ears")
    L = h.warp.target
    for side in (234, 454):
        i = np.sign(e.pos[:, 0]) == np.sign(L[side, 0])
        assert i.sum() > 20 and np.linalg.norm(e.pos[i].mean(0) - L[side]) < 5
    # What is left of the old hair lies flat beneath them.
    f = np.unique(h.base.face.tris)
    x = h.pos[f][wear._ear_zone(h.pos[f], L) > 0.6]
    x = x[(x[:, 1] > L[[234, 454], 1].mean() + 1) & (x[:, 2] < L[[234, 454], 2].mean() - 1)]
    assert (np.linalg.norm(x - conform.CENTRE, axis=1) < h.warp.dome.bald(x - conform.CENTRE) + 0.5).all()
    # And nothing bulges below them.
    x = h.pos[f][(h.pos[f][:, 2] < L[[58, 288], 2].mean() - 1.5) & (h.pos[f][:, 1] < L[[234, 454], 1].mean() - 2)]
    assert np.abs(x[:, 0]).max() < np.abs(L[[58, 288], 0]).mean() + 1.2


@pytest.mark.parametrize("key,body", [("alyx", "gman"), ("alyx", "male"), ("gman", "alyx"), ("breen", "alyx"), ("male_07", "alyx")])
def test_a_swapped_head_has_a_neck_all_round(content, key, body):
    """Looking level at the middle of the neck from any side, there is skin or clothing, never daylight."""
    h = make(base=key, body=body, hair_style="bald")
    s = bodies.scene(h, body, "group01")
    meshes = [(s.pos, h.base.face.tris)] + [(p[0], p[3]) for p in s.body] + [(q, e.tris) for q, e in zip(s.extras, h.extras)]
    for up in (-1.5, 0, 1.5, 3):
        for turn in range(0, 360, 30):
            o = np.array([0, h.warp.chin_y + up, -9.0])
            out = np.array([np.sin(np.radians(turn)), 0, np.cos(np.radians(turn))])
            hit = False
            for p, t in meshes:
                a, b, c = p[t[:, 0]] - o, p[t[:, 1]] - o, p[t[:, 2]] - o
                w = np.stack([np.cross(b, c) @ out, np.cross(c, a) @ out, np.cross(a, b) @ out], 1)
                total = w.sum(1)
                ok = ((w > -1e-9).all(1) | (w < 1e-9).all(1)) & (np.abs(total) > 1e-9)
                far = ((w[ok] / total[ok][:, None])[..., None] * np.stack([a, b, c], 1)[ok]).sum(1) @ out
                hit |= bool(((far > 0.5) & (far < 14)).any())
            assert hit, f"open at {turn} degrees, {up} cm from the chin"


@pytest.mark.parametrize("key,body", [("gman", "alyx"), ("breen", "alyx"), ("female_02", "eli"), ("alyx", "gman")])
def test_a_head_exports_on_a_story_character_body(content, key, body):
    h = pipeline.make(None, [], pipeline.Settings(base=key, hair_style="bald"), size=256)
    files = export_gmod.build(h, "Test", "group01", body)
    assert any(k.endswith("/player.mdl") for k in files) and any(k.endswith("/npc.mdl") for k in files)
