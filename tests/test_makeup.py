"""Makeup is a setting of the head: it lands on the right features, shows in everything made from it and changes nothing else."""
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from headmorph import base, bodies, export_gmod, export_sbox, makeup, pipeline, scalp, server
from test_hair import character  # noqa: F401

pytestmark = pytest.mark.usefixtures("content")
RED = {"lips": dict(style="full", colour=(0.6, 0.05, 0.1), strength=1.0)}
EVERY = [(k, s) for k, (_, styles, *_) in makeup.KINDS.items() for s in styles]
worn = lambda name: {k: dict(style=s, colour=c and makeup.rgb(c), strength=v) for k, (s, c, v) in makeup.LOOKS[name].items()}
make = lambda size=512, **kw: pipeline.make(None, [], pipeline.Settings(**kw), size=size)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "STORE", tmp_path)
    monkeypatch.setattr(server.access, "token", None)
    server.sessions.clear()
    return TestClient(server.app)


@pytest.mark.parametrize("key", base.LABELS)
def test_each_kind_lands_on_its_feature(key):
    b = base.load(key)
    P, inside, _ = makeup._place(key, b.tag)
    L = b.lms
    where = {"lips": [0, 17, 61, 291, 37, 267], "shadow": [159, 386, 158, 385, 160, 387], "liner": [159, 386, 33, 263, 145, 374], "brows": sum(makeup._BROW, []), "blush": [50, 280, 205, 425]}
    for kind, ids in where.items():
        (y0, x0, y1, x1), a, _ = makeup._mask(key, b.tag, kind, next(iter(makeup.KINDS[kind][1])))
        full = np.zeros(inside.shape, np.float32)
        full[y0:y1, x0:x1] = a
        on = P[(full > 0.4) & inside]
        assert len(on) > 60, kind
        gap = np.linalg.norm(on[:, None] - L[ids], axis=-1).min(1)
        assert np.percentile(gap, 95) < {"blush": 3.5}.get(kind, 2.2), kind
        assert 0.3 < (on[:, 0] > L[[10, 152], 0].mean()).mean() < 0.7, kind  # as much on the left as on the right


@pytest.mark.parametrize("key", ["female_04", "male_03", "eli"])
def test_skin_shows_through(key):
    """Pores and creases stay, nothing is out of range, and the rest of the texture isn't touched."""
    b = base.load(key)
    rgb = scalp._lifted(b, 1024)[0]
    fine = lambda t: np.log(t @ makeup.LUM + 0.03) - np.log(makeup.raster.blur(t @ makeup.LUM, 4) + 0.03)
    for kind in ("foundation", "blush", "shadow"):
        style = "sheer" if kind == "foundation" else next(iter(makeup.KINDS[kind][1]))
        out = makeup.over(b, rgb, {kind: dict(style=style, colour=(0.6, 0.3, 0.3), strength=0.8)}, (0.6, 0.45, 0.4))
        (y0, x0, y1, x1), a, _ = makeup._mask(key, b.tag, kind, style)
        on = a > 0.5
        assert np.isfinite(out).all() and out.min() >= 0 and out.max() <= 1
        assert np.corrcoef(fine(rgb)[y0:y1, x0:x1][on], fine(out)[y0:y1, x0:x1][on])[0, 1] > 0.6, kind
        assert np.abs(out - rgb)[y0:y1, x0:x1][on].mean() > 0.01, kind
        rest = np.ones(a.shape, bool)
        rest = np.pad(rest, ((y0, 1024 - y1), (x0, 1024 - x1)), constant_values=False)
        assert (out[~rest] == rgb[~rest]).all()


def test_every_style_and_look_works_and_differs():
    b = base.load("female_02")
    rgb = scalp._lifted(b, 512)[0]
    seen = {}
    for k, s in EVERY:
        seen[k, s] = makeup.over(b, rgb, {k: dict(style=s, colour=(0.5, 0.1, 0.2), strength=1.0)})
        for (k2, s2), other in seen.items():
            assert (k2, s2) == (k, s) or np.abs(other - seen[k, s]).max() > 0.05
    assert all(np.abs(makeup.over(b, rgb, worn(n), (0.7, 0.5, 0.4)) - rgb).max() > 0.05 for n in makeup.LOOKS)
    assert makeup.over(b, rgb, {}) is rgb


def test_nothing_else_takes_its_colour_from_makeup():
    plain, done = make(base="female_04"), make(base="female_04", makeup=worn("Goth"))
    assert np.array_equal(plain.face_tex, done.face_tex) and np.array_equal(plain.pos, done.pos)
    assert np.array_equal(bodies.tone(plain), bodies.tone(done)) and np.array_equal(bodies.neck_colour(plain), bodies.neck_colour(done))
    assert np.abs(plain.made_up() - done.made_up()).max() > 0.2 and plain.made_up() is plain.face_tex


def test_it_reaches_the_page_the_pictures_and_both_games():
    from headmorph import paint

    plain, done = make(base="female_04"), make(base="female_04", makeup=RED)
    both = lambda f: (f(plain), f(done))
    a, b = both(lambda h: next(p[5] for p in server.drawn(h, bodies.scene(h, "auto", "group01")) if p[0] == "face"))
    assert np.abs(a - b).max() > 0.2
    a, b = both(lambda h: server.portrait(h, 160).astype(int))
    assert np.abs(a - b).max() > 30
    a, b = both(lambda h: export_gmod.build(h, "A"))
    changed = {k for k in a if a[k] != b[k]}
    assert changed and all(k.endswith(".vtf") for k in changed)
    assert not any("hands" in k for k in changed)
    a, b = both(lambda h: export_sbox.build(h, "A"))
    assert any(a[k] != b[k] for k in a)
    layer = np.zeros((paint.SIZE, paint.SIZE, 4), "u1")
    layer[...] = [0, 255, 0, 255]
    done.paint = {"face": layer}
    assert np.abs(done.painted_face()[..., :3] - [0, 1, 0]).max() < 0.02  # paint goes on top


def test_settings_are_checked_and_old_heads_load():
    look = server.SettingsIn(**{"makeup": {"lips": {"style": "full", "colour": [2, -1, 0.5], "strength": 0.5}, "warpaint": {}, "liner": {"style": "from the future"}, "blush": {"strength": 0}}}).settings(512).makeup
    assert list(look) == ["liner", "lips"] and look["lips"]["colour"] == (1, 0, 0.5) and look["liner"]["style"] in makeup.KINDS["liner"][1] and look["liner"]["colour"]
    for bad in ({"strength": 2}, {"strength": float("nan")}, {"colour": [1, 2]}, {"colour": [float("nan")] * 3}, {"colour": "red"}):
        with pytest.raises(ValueError):
            server.SettingsIn(makeup={"lips": bad})
    assert server.SettingsIn(**server.modern({"base": "male_02", "hat": "male_07"})).settings(512).makeup == {}


def test_a_new_colour_is_quick_and_kept(client, monkeypatch):
    sid = client.post("/api/sessions").json()["id"]
    body = {"base": "female_02"}
    assert client.post(f"/api/sessions/{sid}/preview", json=body).status_code == 200
    monkeypatch.setattr(pipeline, "make", lambda *a, **k: pytest.fail("the head was made again"))
    say = lambda m: client.post(f"/api/sessions/{sid}/makeup", json=body | {"makeup": m})
    a, b, c = say({}), say({"lips": {"style": "full", "colour": [0.6, 0, 0.1], "strength": 1}}), say({})
    assert a.status_code == b.status_code == 200 and a.json()["tex"] != b.json()["tex"] and a.json() == c.json()
    say({"lips": {"style": "full", "colour": [0.6, 0, 0.1], "strength": 1}})
    assert client.get(f"/api/sessions/{sid}").json()["settings"]["makeup"]["lips"]["style"] == "full"
    assert json.dumps(client.get("/api/info").json()["makeup"])


def test_heads_from_addons_can_wear_it(character):
    tag = character["head"]
    plain, done = make(base=tag), make(base=tag, hair=(0.1, 0.75, 0.15), makeup=RED)
    P, inside, b = makeup._place(tag, plain.base.tag)
    near = np.linalg.norm(P[::2, ::2, None] - b.lms[[0, 17, 37, 267]], axis=-1).min(-1) < 0.4
    change = np.abs(done.made_up() - done.face_tex)[..., :3].max(-1)
    assert change[near & inside[::2, ::2]].mean() > 0.1 and (change > 0).mean() < 0.1
    cheeks = np.linalg.norm(P[::2, ::2, None] - b.lms[[50, 280]], axis=-1).min(-1) < 1
    assert np.abs(done.face_tex - plain.face_tex)[cheeks & inside[::2, ::2]].max() < 0.02
