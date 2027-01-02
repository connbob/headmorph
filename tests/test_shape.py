"""The shape sliders, and dragging on the face."""
import base64

import numpy as np
import pytest
from fastapi.testclient import TestClient

from headmorph import export_gmod, eyes, handles, morph, pipeline, server
from headmorph.source import mdl

ST = pipeline.Settings


def make(base="male_07", size=128, **k):
    return pipeline.make(None, [], ST(base=base, **k), size=size)


def seen(h, kinds=("face", "eye", "mouth")):
    return np.unique(np.concatenate([me.tris.ravel() for me, k in zip(h.base.mdl.meshes, h.base.kinds) if k in kinds and len(me.tris)]))


def test_every_slider_says_what_it_does():
    assert all(label and minus and plus and minus != plus for part in morph.SECTIONS.values() for label, minus, plus in part.values())
    for part, looks in morph.SHAPES.items():
        for values in looks.values():
            assert set(values) <= set(morph.SECTIONS[part]) and all(-1 <= v <= 1 for v in values.values())


@pytest.mark.parametrize("key,style", [("male_07", "keep"), ("female_04", "none")])
def test_dragging_shows_what_comes_out(content, key, style):
    """The movement sent to the page is the one the finished head makes."""
    names = ["cheekbone_height", "nose_curve", "jaw_width", "brow_height", "mouth_corners", "ear_height", "chin_length", "eye_height"]
    a = make(key, hair_style=style, sliders={"jaw_width": 0.3})
    found = handles.moves(a, names)
    for k in names:
        b = make(key, hair_style=style, sliders={"jaw_width": 0.3, k: 0.3 + a.warp.sliders.get(k, 0)})
        real, said = b.pos - a.pos, found[k][0] * 0.3
        off = np.linalg.norm(real - said, axis=1)[seen(a)]
        assert off.mean() < 0.01 and np.percentile(off, 99) < 0.12, k


@pytest.mark.parametrize("key", ["male_07", "female_04", "alyx"])
def test_eyelids_leave_the_eye_where_it_is(content, key):
    """Only more or less of it shows."""
    a = make(key)
    for s in ({"eyelids": 1}, {"eyelids": -1}, {"lower_lids": 1}, {"lower_lids": -1}):
        b = make(key, sliders=s)
        for (c, shift, _), (d, moved, _) in zip(a.warp.eyes, b.warp.eyes):
            assert np.array_equal(c + shift, d + moved)
        for i, e in eyes.eye_meshes(a.base):
            me = a.base.mdl.meshes[i]
            r = slice(me.start, me.start + me.count)
            (_, u), (_, v) = (eyes.flat_eye(h.base, i, e, head=h, size=64) for h in (a, b))
            # Wherever the same part of the picture is, it is in the same place.
            A = np.linalg.lstsq(np.c_[u, np.ones(len(u))], a.pos[r, :2], rcond=None)[0]
            assert np.abs(np.c_[v, np.ones(len(v))] @ A - b.pos[r, :2]).max() < 0.02
        lid = np.linalg.norm(b.pos - a.pos, axis=1)[seen(a, ("face",))]
        far = np.min([np.linalg.norm(a.pos[seen(a, ("face",))] - c - m, axis=1) / r for c, m, r in a.warp.eyes], 0)
        assert lid.max() > 0.08 and not (lid[far > 2.6] > 0.02).any()  # and nothing but the lids moves
        m = handles.moves(a, list(s))
        for i, _ in eyes.eye_meshes(a.base):
            me = a.base.mdl.meshes[i]
            assert not np.abs(m[next(iter(s))][0][me.start : me.start + me.count]).any()


def test_a_closed_eye_still_closes_in_the_game(content):
    """What the slider has already done is taken off the blink, so the lids meet and go no further."""
    def reach(**s):
        f = export_gmod.build(make(sliders=s), "x")
        k = next(k for k in f if k.endswith("/player.mdl"))[:-4]
        m = mdl.Mdl(f[k + ".mdl"], f[k + ".vvd"], f[k + ".dx90.vtx"])
        return max(np.abs(m.flex_deltas(fx)[0][:, 2]).max() for me in m.meshes for fx in me.flexes if fx.lid == ("upper", "close") and me.materialtype != 1)
    assert reach(eyelids=1) == pytest.approx(0.5 * reach(), rel=0.1)


def test_nose_shapes_show_from_the_side(content):
    ridge = lambda h: h.warp.target[[197, 195]].mean(0)[2] - h.warp.target[[168, 4]].mean(0)[2]
    flat, hooked, scooped = (ridge(make(sliders=s)) for s in ({}, {"nose_curve": 1}, {"nose_curve": -1}))
    assert hooked > flat + 0.35 and scooped < flat - 0.35
    up, down = (make(sliders={"nose_tip": v}).warp.target[4, 1] for v in (1, -1))
    assert up > down + 0.6


def test_cheekbones_and_eyebrows_go_up_and_down(content):
    for k, i, least in (("cheekbone_height", 280, 0.5), ("brow_height", 334, 0.4)):
        low, high = (make(sliders={k: v}).warp.target for v in (-1, 1))
        assert high[i, 1] - low[i, 1] > 2 * least
        assert np.abs(high[4] - low[4]).max() < 0.1


def test_the_page_gets_the_movement_of_what_it_shows(content, tmp_path, monkeypatch):
    monkeypatch.setattr(server, "STORE", tmp_path)
    c = TestClient(server.app, base_url="http://localhost")
    sid = c.post("/api/sessions").json()["id"]
    d = c.post(f"/api/sessions/{sid}/preview", json={"base": "male_07", "body": "female"}).json()
    got = c.get(f"/api/sessions/{sid}/moves", params={"mark": d["mark"], "names": "chin_length,eyelids,made_up"}).json()
    assert set(got["moves"]) == {"chin_length", "eyelids"}
    for part, m in zip(d["parts"], got["moves"]["chin_length"]):
        size = lambda s, t: np.frombuffer(base64.b64decode(s), t)
        if m is not None:
            assert len(size(m, "<i2")) == len(size(part["pos"], "<f4"))
        if part["kind"] == "face":
            assert size(m, "<i2").reshape(-1, 3)[:, 1].min() * got["scale"] < -0.5
    assert c.get(f"/api/sessions/{sid}/moves", params={"mark": "old", "names": "chin_length"}).status_code == 409
    for g in d["handles"]:
        assert set(g["front"]) | set(g["side"]) <= set(morph.SLIDERS) and (g["front"] or g["side"])
    info = c.get("/api/info").json()
    assert {k for part in info["sections"].values() for k in part} == set(info["sliders"])
