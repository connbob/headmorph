"""Necks: as wide as the game's own, smooth from the head to the collar or chest, closed all round, and the same in the export."""
from functools import lru_cache

import numpy as np
import pytest

from headmorph import base, bodies, export_gmod, export_sbox, necks, pipeline, raster, server
from headmorph.source import mdl

ST = pipeline.Settings
UPS = np.arange(5.0, -7.1, -0.5)


@lru_cache(maxsize=32)
def standing(key, body="auto", hair="bald", outfit="group01", **kw):
    """A head on a body: (head, scene, everything that is drawn)."""
    h = pipeline.make(None, [], ST(base=key, body=body, hair_style=hair, outfit=outfit, **kw), size=256)
    s = bodies.scene(h, body, outfit)
    return h, s, [x for x in server.drawn(h, s) if x[6] is None]


def outside(h, parts, ups=UPS):
    """What is seen of the neck from straight outside, by height and direction: distance from its middle, which way it faces there,
    its colour and which part it is. Parts are numbered as in `parts`; -1 is nothing."""
    up, az = np.meshgrid(ups, necks.AZ, indexing="ij")
    way = np.stack([np.sin(az), 0 * az, np.cos(az)], -1).reshape(-1, 3)
    mid = np.stack([0 * up, h.warp.chin_y + up, necks.middle(up)], -1).reshape(-1, 3)
    best, part = np.full(len(way), -1.0), np.full(len(way), -1)
    normal, colour = np.zeros((len(way), 3)), np.zeros((len(way), 3))
    for k, (kind, pos, n, uv, tris, tex, *_) in enumerate(parts):
        a = pos[tris]
        keep = (a[..., 1].max(1) > mid[:, 1].min()) & (a[..., 1].min(1) < mid[:, 1].max()) & (np.hypot(a[..., 0], a[..., 2] + 9).min(1) < 25)
        t, a = tris[keep], a[keep]
        e1, e2 = a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]
        front = np.cross(e1, e2)
        for y in np.unique(mid[:, 1]):  # a level at a time
            rays = np.flatnonzero(mid[:, 1] == y)
            j = np.flatnonzero((a[..., 1].min(1) <= y) & (a[..., 1].max(1) >= y))
            if not len(j):
                continue
            w, o = way[rays][:, None], mid[rays][:, None] - a[j, 0]
            p = np.cross(w, e2[j])
            det = (e1[j] * p).sum(-1)
            ok = np.abs(det) > 1e-9
            det = np.where(ok, det, 1)
            u = (o * p).sum(-1) / det
            q = np.cross(o, e1[j])
            v, r = (w * q).sum(-1) / det, (e2[j] * q).sum(-1) / det
            hit = ok & (u >= -1e-3) & (v >= -1e-3) & (u + v <= 1 + 1e-3) & (r > 1) & (r < 30) & ((front[j] * w).sum(-1) > 0)  # as the games do, not from behind
            r = np.where(hit, r, -1)
            i = r.argmax(1)
            row = np.arange(len(rays))
            far = r[row, i]
            new = far > best[rays]
            g, c, i = rays[new], row[new], i[new]
            best[g], part[g] = far[new], k
            b = np.stack([1 - u[c, i] - v[c, i], u[c, i], v[c, i]], -1)
            at = lambda x: (x[t[j[i]]] * b[..., None]).sum(1)
            normal[g] = at(np.asarray(n, float))
            st = at(np.asarray(uv, float)) % 1
            colour[g] = tex[(st[:, 1] * (len(tex) - 1)).astype(int), (st[:, 0] * (tex.shape[1] - 1)).astype(int), :3]
    shape = up.shape
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    return best.reshape(shape), normal.reshape(*shape, 3), colour.reshape(*shape, 3), part.reshape(shape)


def skin_of(h, parts, part, own=()):
    """Where the outermost thing is skin that the neck is made of."""
    kinds = np.array([p[0] in ("face", "scalp", "neck") or k in own for k, p in enumerate(parts)] + [False])
    return kinds[part]


def jumps(a, on):
    """How much a table changes from one place to the next, up and down and round, where both are on. a: (rows, directions, n)."""
    d = np.concatenate([np.linalg.norm(a[1:] - a[:-1], axis=-1)[on[1:] & on[:-1]], np.linalg.norm(a - np.roll(a, 1, 1), axis=-1)[on & np.roll(on, 1, 1)]])
    return d if len(d) else np.zeros(1)


def back_half(on):
    """Without the jaw, which is meant to stand out."""
    up = UPS[:, None]
    return on & (np.abs(necks.AZ) > np.radians(np.clip(70 + 10 * up, 40, 100)))


CASES = [("male_07", "auto"), ("male_03", "auto"), ("female_04", "auto"), ("female_01", "auto"), ("mossman", "auto"), ("alyx", "auto"), ("eli", "auto"),
         ("gman", "auto"), ("breen", "auto"), ("male_07", "alyx"), ("gman", "alyx"), ("female_04", "alyx"), ("alyx", "female"), ("male_07", "female"),
         ("female_03", "male"), ("barney", "female"), ("breen", "male")]


@pytest.fixture(scope="module")
def widths(content):
    """Half the width of the game's own necks, seen from the front, as a share of the height of the face."""
    out = []
    for k in ("male_01", "male_04", "male_07", "male_09", "female_01", "female_03", "female_04"):
        b = base.load(k)
        r = necks.cast(b.pos[b.face.tris], b.lms[152, 1])
        row = [int((necks.TOP - u) / necks.STEP) for u in (-1, -2, -3)]
        side = np.abs(np.abs(necks.AZ) - np.pi / 2) < 0.3
        out.append(np.nanmedian(r[row][:, side]) / (b.lms[10, 1] - b.lms[152, 1]))
    return min(out), max(out)


@pytest.mark.parametrize("key,body", CASES)
def test_a_neck_is_natural_and_smooth(content, widths, key, body):
    h, s, parts = standing(key, body)
    throat = bodies.stock(bodies.choose(key, body).frame)
    own = [k for k, p in enumerate(parts) if p[0] == "body" and any(len(p[4]) and np.array_equal(p[4][:1], throat.mdl.meshes[i].tris[:1]) for i, _ in bodies.neck_skin(throat))]
    r, n, c, part = outside(h, parts)
    on = skin_of(h, parts, part, own if "skin" in str([throat.material(throat.mdl.meshes[i]) for i, _ in bodies.neck_skin(throat)]).lower() else ())
    face = h.warp.target[10, 1] - h.warp.target[152, 1]
    side = on & (np.abs(np.abs(necks.AZ) - np.pi / 2) < 0.3) & (UPS[:, None] < 0)
    if side.sum() > 6:
        assert widths[0] * 0.78 < np.median(r[side]) / face < widths[1] * 1.15
    on = back_half(on)
    assert on.sum() > 20
    # No steps or flaps: from one place to the next, half a centimetre or so on, it hardly goes in or out.
    d = jumps(r[..., None], on)
    assert np.percentile(d, 99) < 0.75 and d.max() < 1.6
    # Light runs on across it, and so does the colour where two pieces meet.
    turn = jumps(n, on)
    assert np.percentile(turn, 97) < 0.55
    lit = raster.blur(np.log(np.maximum(c, 0.02)).astype(np.float32), 1.0)
    for a, b in ((0, 1), (1, 0)):
        x, y = (np.roll(lit, (a * k, b * k), (0, 1)) for k in (1, -1))
        p, q = (np.roll(part, (a * k, b * k), (0, 1)) for k in (1, -1))
        both = (p != q) & np.roll(on, (a, b), (0, 1)) & np.roll(on, (-a, -b), (0, 1))
        both[[0, -1]] = False
        if both.sum() > 8:
            assert np.linalg.norm(np.median((x - y)[both], 0)) < 0.35


@pytest.mark.parametrize("key,body", CASES)
def test_a_neck_is_closed(content, key, body):
    """Seen from outside there is skin or clothing everywhere round the neck, and never the inside of something."""
    h, s, parts = standing(key, body)
    r, *_, part = outside(h, parts, np.arange(1.5, -4.1, -0.5))
    assert (part < 0).mean() < 0.004


def test_clothing_that_is_part_of_a_head_stays_with_its_own_body(content):
    assert [k for k in ("barney", "gman", "monk", "male_01", "male_07", "female_04", "alyx") if bodies.clothed(base.load(k)).any()] == ["barney"]
    h, s, parts = standing("barney", "female")
    r, _, c, part = outside(h, parts)
    on = skin_of(h, parts, part)
    blue = c[..., 2] > c[..., 0]  # his collar is dark blue
    assert on.sum() > 200 and (blue & on).mean() < 0.01
    # It is hidden, not left in tatters round him.
    worn = bodies.clothed(h.base)
    neck = h.warp.dome.neck
    up, az, far = neck.find(s.pos[worn])
    assert (far < neck.radius(up, az)).all()
    h, s, parts = standing("barney")
    assert np.allclose(s.pos[worn], h.pos[worn], atol=0.02)


def low_necked(monkeypatch, cut=-3.0):
    """A body with bare shoulders, as some addons have: a citizen with skin for cloth, and the collar drawn in to the lower part of a neck."""
    b = base.load_model("models/player/group01/female_01", "")
    chin = base.load("female_01").lms[152, 1]
    cheeks = b.face.tris[b.pos[b.face.tris][..., 2].min(1) > -3]
    skin = np.median(bodies._colours(b.textures[b.face_mesh], b.mdl.verts["uv"][cheeks].mean(1)), 0)
    for i in bodies.body_meshes(b):
        me = b.mdl.meshes[i]
        me.tris = me.tris[b.pos[me.tris][..., 1].min(1) < chin + cut - 0.1]
        x = b.pos[np.unique(me.tris)]
        x[:, 1] = np.minimum(x[:, 1], chin + cut)
        up = x[:, 1] - chin
        mid, down = necks.middle(up), np.maximum(-4 - up, 0)
        k = np.minimum((5 + 0.3 * down + 0.25 * down**2) / np.maximum(np.hypot(x[:, 0], x[:, 2] - mid), 0.1), 1)
        b.pos[np.unique(me.tris)] = np.c_[x[:, 0] * k, x[:, 1], mid + (x[:, 2] - mid) * k]
        b.textures[i] = np.full((64, 64, 3), skin, np.float32)
    b.mdl.set_vertices(base.from_face(b.pos, b.origin), b.mdl.verts["normal"])
    b.content = b.files  # whoever made it, its materials could be called anything
    real = bodies.stock
    monkeypatch.setattr(bodies, "stock", lambda path: b if path.startswith("models/player") else real(path))
    return b


@pytest.mark.parametrize("key,hair", [("gman", "bald"), ("barney", "keep"), ("mossman", "bald"), ("alyx", "keep"), ("male_07", "keep")])
def test_a_bare_chest_gets_a_whole_neck(content, monkeypatch, key, hair):
    b = low_necked(monkeypatch)
    assert bodies.neck_skin(b)
    h = pipeline.make(None, [], ST(base=key, body="female", hair_style=hair), size=256)
    s = bodies.scene(h, "female")
    parts = [x for x in server.drawn(h, s) if x[6] is None]
    ups = np.arange(0.5, -9.1, -0.5)
    r, n, c, part = outside(h, parts, ups)
    assert (part < 0).mean() < 0.01
    front = np.abs(necks.AZ) < 1.2
    use = (ups[:, None] < -3.5) & front | (ups[:, None] < -1) & ~front
    d = np.abs(r[1:] - r[:-1])[use[1:] & use[:-1] & (r[1:] < 8)]
    assert np.percentile(d, 98) < 0.9  # it widens towards the shoulders without a ledge
    assert not [p for p in s.body if p[4] == "lining"]
    assert ((c[..., 2] > c[..., 0]) & (part >= 0) & front).mean() < 0.005  # no scraps of an old collar, like Barney's


def test_pieces_made_for_a_neck_can_be_told_apart(content):
    _, s, _ = standing("alyx", "female")
    made = {p[4]: p for p in s.body if isinstance(p[4], str)}
    assert {"throat", "neck"} <= set(made) <= {"throat", "neck", "lining"}
    _, n, uv, tris, _, tex = made["neck"]
    assert uv.min() >= 0 and uv.max() <= 1 and isinstance(tex, np.ndarray) and np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-3)


def test_a_neck_fits_inside_its_collar():
    """A tight ring of cloth round a plain neck: the skin goes inside it and stays as it was further up."""
    neck = necks.Neck(np.full((len(necks.RISE), necks.COLS), 6.0), 0.0)
    up, az = np.meshgrid([-5.0, 0.0], necks.AZ, indexing="ij")
    p = np.stack([5 * np.sin(az), up, necks.middle(up) + 5 * np.cos(az)], -1)
    a, b = p, np.roll(p, -1, 1)
    ring = np.concatenate([np.stack([a[0], b[0], b[1]], 1), np.stack([a[0], b[1], a[1]], 1)])
    fit = necks.Fit(neck, [ring])
    up, az = np.meshgrid(necks.RISE, necks.AZ, indexing="ij")
    _, _, r = neck.find(fit.move(neck.at(up, az)))
    assert r[(up < -0.3) & (np.abs(az) > 2)].max() < 5 and abs(r[up > 4.5] - 6).max() < 0.05


def test_a_neck_joins_a_body_where_that_has_points():
    """Some bodies have only a ring at the top of the neck and one at its foot. Turning the top one in would leave a ledge."""
    ring = lambda up, r: np.stack([r * np.sin(necks.AZ), np.full(necks.COLS, float(up)), necks.middle(up) + r * np.cos(necks.AZ)], -1)
    a, b = ring(0, 4.5), ring(-6, 4.5)
    throat = np.concatenate([np.stack([a, b, np.roll(b, -1, 0)], 1), np.stack([a, np.roll(b, -1, 0), np.roll(a, -1, 0)], 1)])
    fit = necks.Fit(necks.Neck(np.full((len(necks.RISE), necks.COLS), 6.0), 0.0), [], throat)
    assert fit.round and (fit.join < -5).all()


def test_borrowed_hair_leaves_no_stripe_down_the_neck(content):
    h = pipeline.make(None, [], ST(base="male_04", hair_style="borrow", hair_from="male_09"), size=256)
    e = next(e for e in h.extras if e.name == "scalp")
    _, _, c = bodies._shades([(e.tris, e.pos, e.normal, e.uv, e.texture)], lambda m: m[:, 1] < h.warp.chin_y + 1)
    light = c.mean(1)
    assert len(c) > 100 and light.min() > 0.6 * np.median(light)


@pytest.mark.parametrize("amount", [-1, 1])
def test_the_neck_length_slider_keeps_it_whole(content, amount):
    h = pipeline.make(None, [], ST(base="male_07", body="female", hair_style="bald", sliders={"neck_length": amount}), size=256)
    parts = [x for x in server.drawn(h, bodies.scene(h, "female")) if x[6] is None]
    *_, part = outside(h, parts, np.arange(1.5, -4.1, -0.5))
    assert (part < 0).mean() < 0.01


def built(h, kind="player", outfit="group01", body="auto", more=()):
    f = export_gmod.build(h, "x", outfit, body, more)
    k = next(k for k in f if k.endswith(f"{kind}.mdl"))[:-4]
    return mdl.Mdl(f[k + ".mdl"], f[k + ".vvd"], f[k + ".dx90.vtx"])


@pytest.mark.parametrize("key,body,more", [("male_07", "alyx", ()), ("alyx", "male", ("group02",)), ("female_04", "auto", ("group03m",))])
def test_the_export_has_the_same_neck(content, key, body, more):
    h, s, parts = standing(key, body)
    m = built(h, body=body, more=more)
    look = bodies.choose(key, body)
    at = bodies.place(h, h.base, base.from_face(h.pos, h.base.origin), bodies.stock(look.frame) if not look.own else h.base, bodies.stock(look.frame), own=look.own)
    from scipy.spatial import cKDTree

    chin = h.warp.chin_y
    for p in parts:
        if p[0] not in ("scalp", "neck") or p[8] not in ("scalp", ""):
            continue
        x = p[1][np.unique(p[4])]
        x = x[(x[:, 1] < chin + 3) & (x[:, 1] > chin - 5)]
        near = cKDTree(at.face(m.verts["pos"].astype(float))).query(x)[0]
        assert np.percentile(near, 95) < (0.1 if not more else 0.45)
    # It bends like a neck: by the head above, by the shoulders below, and never by nothing.
    for me in m.meshes:
        name = m.materials[m.skins[0][me.material]].lower()
        if not name.startswith(("hm_neck", "hm_scalp")) or not me.count:
            continue
        v = m.verts[me.start : me.start + me.count]
        assert np.allclose(np.where(np.arange(3) < v["nbones"][:, None], v["weight"], 0).sum(1), 1, atol=1e-3)
        if name.startswith("hm_scalp"):
            up = at.face(v["pos"].astype(float))[:, 1] - chin
            head = np.where(v["bone"] == m.bone_names.index(bodies.HEAD_BONE), v["weight"], 0).sum(1)
            assert head[up > 8].min() > 0.9 and head[up < -3].max() < 0.5


def test_a_rebel_who_keeps_their_hair_has_a_whole_head(content):
    for key in ("male_07", "female_01"):
        for kind in ("player", "npc"):
            assert not bodies.choose(key, "auto", "group03", kind).own
        h = pipeline.make(None, [], ST(base=key, outfit="group03"), size=256)
        for kind in ("player", "npc"):
            m = built(h, kind, "group03")
            name = h.base.material(h.base.face).lower()
            p = [m.verts["pos"][np.unique(me.tris)] for me in m.meshes if len(me.tris) and m.materials[m.skins[0][me.material]].lower().removeprefix("hm_") == name]
            whole = h.base.mdl.verts["pos"][np.unique(h.base.face.tris)]
            assert len(p) == 1 and len(p[0]) == len(whole)
            assert abs(np.ptp(p[0][:, 2]) - np.ptp(whole[:, 2])) < 0.3


def test_a_bald_head_is_exported_as_smooth_as_it_looks(content):
    h = pipeline.make(None, [], ST(base="mossman", hair_style="bald"), size=256)
    b = base.load_model(h.base.path, "mossman")
    export_gmod._warp(h, b)
    f = np.unique(h.base.face.tris)
    assert np.linalg.norm(base.to_face(b.mdl.verts["pos"][f], b.origin) - h.pos[f], axis=1).max() < 0.02


@pytest.mark.parametrize("key", ["alyx", "eli", "breen", "mossman", "barney"])
def test_heads_that_stop_at_the_jaw_get_a_neck_in_sbox(content, key):
    h = standing(key)[0]
    files = export_sbox.build(h, "x")
    assert any(k.endswith(("/neck.vmat", "/throat.vmat")) for k in files)
    pos, normal, fills = bodies.alone(h)
    low = min(f.pos[:, 1].min() for f in fills)
    assert low < h.warp.chin_y - 6 and np.isfinite(pos).all()
