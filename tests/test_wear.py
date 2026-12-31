import numpy as np
import pytest
from conftest import png, shot

from headmorph import base, bodies, conform, export_gmod, export_sbox, pipeline, texture, wear
from headmorph.geometry import similarity
from headmorph.source import mdl, vtf

ST = pipeline.Settings


def read_back(files, kind="player"):
    k = next(k for k in files if k.endswith(f"/{kind}.mdl"))[:-4]
    return mdl.Mdl(files[k + ".mdl"], files[k + ".vvd"], files[k + ".dx90.vtx"])


def drawn(m):
    return {m.materials[m.skins[0][me.material]].lower() for me in m.meshes if len(me.tris)}


@pytest.fixture(scope="module")
def photos(content):
    ph = [pipeline.load_photo(png(shot("female_03", y))) for y in (0, -35, 35)]
    return ph, pipeline.solve(ph)


@pytest.mark.parametrize("key,body,outfit,kind", [
    ("female_03", "male", "group01", "player"), ("male_04", "female", "group03", "npc"), ("alyx", "male", "group01", "npc"),
    ("female_01", "female", "group02", "player"), ("breen", "auto", "group01", "npc"), ("female_07", "auto", "group03m", "player")])
def test_head_moves_to_another_body(content, key, body, outfit, kind):
    h = pipeline.make(None, [], ST(base=key), size=512)
    m = read_back(export_gmod.build(h, "x", outfit, body), kind)
    frame = base.load_model(bodies.choose(key, body, outfit, kind).frame, key)
    assert m.bone_names == frame.mdl.bone_names and m.flexdescs == frame.mdl.flexdescs
    face = next(me for me in m.meshes if len(me.tris) and m.materials[m.skins[0][me.material]].lower().removeprefix("hm_") == h.base.material(h.base.face).lower())
    # Every facial movement survives, by name, and still moves the same distance.
    want = {f.name: np.abs(h.base.mdl.flex_deltas(f)[0]).max() for f in h.base.face.flexes}
    got = {f.name: np.abs(m.flex_deltas(f)[0]).max() for f in face.flexes}
    assert set(got) == set(want) & set(m.flexdescs) and len(got) > 25
    assert all(abs(got[k] - want[k]) < 0.35 * want[k] + 0.05 for k in got)
    # The eyes sit inside the new head's own eye sockets, and only one head is drawn.
    eyes = np.array([e.world for e in m.eyeballs[-2:]])
    p = m.verts["pos"][np.unique(face.tris)]
    assert (np.linalg.norm(p[:, None] - eyes[None], axis=2).min(0) < 0.9).all()
    assert sum(me.materialtype == 1 and len(me.tris) > 0 for me in m.meshes) == 2


@pytest.mark.parametrize("key", ["alyx", "mossman", "breen", "eli", "female_04"])
def test_neck_reaches_a_lower_collar(content, key):
    src, dst = base.load(key), bodies.stock("models/player/group01/male_07")
    h = pipeline.make(None, [], ST(base=key), size=512)
    at = bodies.place(h, src, base.from_face(h.pos, src.origin), dst, dst)
    q = dst.mdl.verts["pos"]
    reach = min(at.pos[np.unique(src.face.tris), 2].min(), at.neck[0][:, 2].min() if at.neck else 99)
    assert reach < q[np.unique(dst.face.tris), 2].min() + 0.6
    assert (at.neck is None) or key != "female_04"
    assert np.isfinite(bodies.neck_colour(h)).all()
    assert at.neck is None or (at.neck[0][:, 2].max() < 68.5 and (np.linalg.norm(at.neck[0][:, :2], axis=1) < 5).all())


def test_the_shared_stock_model_is_never_changed(content):
    b = bodies.stock("models/player/group01/male_07")
    before = b.mdl.verts["pos"].copy(), bytes(b.mdl.vtx)
    h = pipeline.make(None, [], ST(base="female_01", hair_style="borrow", hair_from="chell"), size=512)
    bodies.scene(h, "male")
    export_gmod.build(h, "x", body="male")
    assert np.array_equal(before[0], b.mdl.verts["pos"]) and before[1] == bytes(b.mdl.vtx)


@pytest.mark.parametrize("style", [s for s in wear.HAIR if s not in ("keep", "photo")])
def test_hairstyles_are_well_formed(content, style):
    h = pipeline.make(None, [], ST(base="female_01", hair_style=style, hair_from="chell"), size=512)
    # Every one starts from a smooth bald head.
    scalp_ = h.extras[0]
    assert scalp_.look == "skin" and (np.linalg.norm(scalp_.pos - conform.CENTRE, axis=1) > 5).all()
    hair = [e for e in h.extras if e.look == "hair"]
    if style in ("none", "buzz", "bald"):
        assert not hair
        return
    e = hair[0]
    assert np.isfinite(e.pos).all() and np.isfinite(e.normal).all() and 100 < len(e.tris) < 9000
    skull = wear.Skull(h.pos[np.unique(h.base.face.tris)])
    # Hair sits outside the scalp and leaves the eyes clear.
    d = e.pos - conform.CENTRE
    r = np.linalg.norm(d, axis=1)
    top = (d[:, 1] > 4) & (e.loose < 0.05)
    assert (r - skull.radius(d / r[:, None]))[top].min() > -0.6
    for c, s, _ in h.warp.eyes:
        q = e.pos[e.pos[:, 2] > c[2]]
        assert not len(q) or np.linalg.norm((q - c - s)[:, :2], axis=1).min() > 0.8


def test_long_hair_rests_on_the_shoulders(content):
    h = pipeline.make(None, [], ST(base="male_07", hair_style="borrow", hair_from="chell"), size=512)
    e, dst = next(e for e in h.extras if e.look == "hair"), bodies.stock("models/player/group01/male_07")
    q = bodies.in_face_space(dst, np.eye(4), dst.origin)
    pts = wear.solid(q, np.concatenate([dst.mdl.meshes[i].tris for i in bodies.body_meshes(dst)]))
    p = bodies.drape(e, dst, q)
    back = p[(p[:, 2] < -9) & (p[:, 1] < -22) & (np.abs(p[:, 0]) < 5)]
    for x in back:
        near = pts[(np.abs(pts[:, 0] - x[0]) < 0.8) & (np.abs(pts[:, 1] - x[1]) < 0.8)]
        assert x[2] < near[:, 2].min() + 0.6


def test_hair_and_glasses_reach_both_games(photos):
    ph, face = photos
    h = pipeline.make(face, ph, ST(base="female_01", hair_style="borrow", hair_from="male_07", accessories=("kleiner",)), size=512)
    names = [e.name for e in h.extras]
    assert names[0] == "scalp" and {"hair", "frames", "lenses"} <= set(names)
    files = export_gmod.build(h, "x")
    m = read_back(files)
    assert all(np.isfinite(e.texture).all() for e in h.extras)
    assert {"hm_scalp", "hm_hair", "hm_frames", "hm_lenses"} <= drawn(m) and m._i(152) & mdl.TRANSLUCENT_TWOPASS
    for me in m.meshes[-3:]:  # skinned to the head and upper spine only
        v = m.verts[me.start : me.start + me.count]
        names = {m.bone_names[b] for b in np.unique(v["bone"][:, 0])}
        assert names <= {bodies.HEAD_BONE, "ValveBiped.Bip01_Spine4"} and np.allclose(v["weight"].sum(1), 1)
    for k, v in files.items():
        if k.endswith(".vmt"):
            ours = [t for t in v.decode("latin1").split('"') if t.startswith("models/headmorph/")]
            assert all(f"materials/{t}.vtf" in files for t in ours)
    s = export_sbox.build(h, "x")
    vmdl = next(v for k, v in s.items() if k.endswith(".vmdl")).decode()
    for k, v in s.items():
        if k.endswith(".vmat"):
            assert k in vmdl
            assert all(t in s for t in v.decode().split('"') if t.startswith("models/headmorph/"))


def test_hands_match_the_skin(photos):
    ph, face = photos
    h = pipeline.make(face, ph, ST(base="female_01"), size=512)
    files = export_gmod.build(h, "x")
    lua = next(v for k, v in files.items() if k.endswith(".lua")).decode()
    assert "models/headmorph/x/hands.mdl" in lua and "models/headmorph/x/hands.mdl" in files
    a = np.asarray(vtf.read(next(v for k, v in files.items() if k.endswith("c_arms_citizen_hands.vtf"))), "f4")[..., :3] / 255
    tone = np.median(a[a.mean(-1) > 0.05], 0)
    assert np.abs(tone - h.cmap.dst).max() < 0.08


@pytest.mark.parametrize("subject,start", [("male_04", "male_07"), ("kleiner", "male_02")])
def test_skull_follows_the_outline(content, subject, start):
    ph = [pipeline.load_photo(png(shot(subject, y))) for y in (0, -35, 35)]
    face = pipeline.solve(ph)
    truth = base.load(subject)

    def miss(outline):
        h = pipeline.make(face, ph, ST(base=start, outline=outline), size=512)
        s, R, t = similarity(truth.lms[:468], h.warp.target[:468])
        want = wear.Skull(s * truth.pos[np.unique(truth.face.tris)] @ R.T + t)
        ids = np.unique(h.base.face.tris)
        d = h.pos[ids] - conform.CENTRE
        r = np.linalg.norm(d, axis=1)
        top = d[:, 1] > 1
        return np.abs(r - want.radius(d / r[:, None]))[top].mean(), np.linalg.det(h.jac).min()

    (off, _), (on, det) = miss(0.0), miss(1.0)
    assert on < off + 0.05 and det > 0


def test_clean_up_removes_a_fringe_but_spares_clean_photos(content):
    ph = [pipeline.load_photo(png(shot("male_02", y))) for y in (0, -35, 35)]
    face = pipeline.solve(ph)
    tex = lambda tidy: pipeline.make(face, ph, ST(base="male_07", tidy=tidy, grit=0), size=512).face_tex[..., :3]
    clean = tex(False)
    assert np.abs(tex(True) - clean).mean() < 0.01
    for p in ph:
        l = p.view.lms[:, :2]
        u = np.linalg.norm(l[454] - l[234]) / 14
        y, x = np.mgrid[: p.rgb.shape[0], : p.rgb.shape[1]]
        p.rgb = p.rgb.copy()
        p.rgb[(y < l[105, 1] - 0.6 * u) & (x > l[105, 0] - 2.5 * u) & (x < l[107, 0] + 0.6 * u) & (y > l[10, 1] - 3 * u)] = [0.12, 0.08, 0.05]
    bad, good = tex(False), tex(True)
    hit = np.abs(bad - clean).sum(-1) > 0.08
    assert np.abs(good - clean)[hit].mean() < 0.4 * np.abs(bad - clean)[hit].mean()


def test_painted_out_areas_are_ignored(content):
    ph = [pipeline.load_photo(png(shot("male_02")))]
    face = pipeline.solve(ph)
    l = ph[0].view.lms[205, :2].astype(int)
    ph[0].rgb = ph[0].rgb.copy()
    box = (slice(l[1] - 14, l[1] + 14), slice(l[0] - 14, l[0] + 14))
    ph[0].rgb[box] = [0, 0, 1]
    blue = lambda: (lambda t: ((t[..., 2] - t[..., 0]) > 0.2).sum())(pipeline.make(face, ph, ST(tidy=False), size=512).face_tex)
    assert blue() > 50
    ph[0].mask = np.zeros(ph[0].rgb.shape[:2], "f4")
    ph[0].mask[l[1] - 20 : l[1] + 20, l[0] - 20 : l[0] + 20] = 1
    assert blue() == 0


def test_chosen_skin_colour_is_used(content):
    h = pipeline.make(None, [], ST(skin=(0.3, 0.2, 0.15)), size=512)
    near = np.abs(h.face_tex[..., :3] - [0.3, 0.2, 0.15]).max(-1) < 0.08
    assert near.mean() > 0.15


def test_normal_map_points_the_right_way():
    y, x = np.mgrid[:64, :64]
    n = texture.normal_map(np.exp(-((x - 32) ** 2 + (y - 32) ** 2) / 100.0), 5)
    assert n[32, 40, 0] > 0.55 and n[32, 24, 0] < 0.45 and n[40, 32, 1] > 0.55  # slopes away from the bump


def test_a_shaved_head_gets_no_modelled_hair(content, photos):
    bald = [pipeline.load_photo(png(shot("male_04", y))) for y in (0, -35, 35)]
    assert texture.look_for_hair(bald) == (None, True)
    h = pipeline.make(pipeline.solve(bald), bald, ST(base="male_07", hair_style="photo"), size=512)
    assert [e.look for e in h.extras if e.name != "eyerims"] == ["skin"]
    ph, face = photos
    assert any(e.look == "hair" for e in pipeline.make(face, ph, ST(base="female_02", hair_style="photo"), size=512).extras)


def test_skin_stays_under_a_collar():
    a = np.linspace(-np.pi, np.pi, 40, endpoint=False)
    ring = lambda r, z: np.stack([r * np.sin(a), -r * np.cos(a), np.full(40, z)], -1)
    cloth = np.concatenate([ring(2.0, z) for z in np.arange(-2, 2.1, 0.4)])
    r = lambda p: np.hypot(p[:, 0], p[:, 1])
    assert r(bodies._inside(ring(2.5, 0), cloth, np.zeros(2))).max() < 2
    assert r(bodies._inside(ring(4.5, 0), cloth, np.zeros(2))).min() > 4.4  # a jaw, not a neck
    assert r(bodies._inside(ring(4.5, 0), cloth, np.zeros(2), 1.0, 9)).max() < 2  # generated necks always go under
