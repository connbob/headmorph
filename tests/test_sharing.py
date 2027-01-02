import io
import json
import time
import zipfile

import numpy as np
import pytest
from conftest import png, shot
from fastapi.testclient import TestClient
from PIL import Image

from headmorph import BUILD, export_gmod, paint, report, server, sharing, updates


@pytest.fixture
def client(content, tmp_path, monkeypatch):
    monkeypatch.setattr(server, "STORE", tmp_path / "heads")
    monkeypatch.setattr(updates, "CHOICES", tmp_path / "app.json")
    monkeypatch.setattr(updates, "_seen", None)
    monkeypatch.setattr(server.access, "token", None)
    server.sessions.clear()
    server.packs.clear()
    return TestClient(server.app)


def head(client, name="", settings=None, photo=False):
    sid = client.post("/api/sessions").json()["id"]
    if name:
        client.patch(f"/api/sessions/{sid}", json={"name": name})
    if photo:
        client.post(f"/api/sessions/{sid}/photos", files=[("files", ("holiday in Wales.png", png(shot("male_02"))))])
    if settings is not None:
        assert client.post(f"/api/sessions/{sid}/preview", json=settings).status_code == 200
    return sid


def elsewhere():
    lan = TestClient(server.app, base_url="http://192.168.1.5:7860", client=("192.168.1.9", 5))
    lan.get("/?k=sekrit")
    return lan


def spot(at=(0.5, 0.5), colour=(200, 20, 30), r=40):
    a = np.zeros((1024, 1024, 4), "u1")
    y, x = np.mgrid[:1024, :1024]
    a[np.hypot(x - at[0] * 1024, y - at[1] * 1024) < r] = (*colour, 255)
    return a


def test_a_shared_head_opens_the_same(client):
    sid = head(client, "Bob", {"base": "male_05", "sliders": {"jaw_width": 0.5}, "hair_style": "buzz", "npcs": ["hostile"], "more_outfits": ["group03"]}, photo=True)
    pid = client.get(f"/api/sessions/{sid}").json()["photos"][0]["id"]
    m = np.zeros((64, 64, 4), "u1")
    m[10:30, 10:30] = 255
    client.put(f"/api/sessions/{sid}/photos/{pid}/mask", content=png(m))
    for part in paint.PARTS:
        client.put(f"/api/sessions/{sid}/paint/{part}?head=male_05", content=paint.write(spot()))
    data = client.get(f"/api/sessions/{sid}/share").content
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert "Wales" not in z.read("head.json").decode() and sid not in z.read("head.json").decode()
    r = client.post("/api/heads", files={"file": ("bob.headmorph", data)}).json()
    assert r["id"] != sid and r["missing"] == [] and r["failed"] == 0
    server.sessions.clear()
    a, b = (client.get(f"/api/sessions/{i}").json() for i in (sid, r["id"]))
    assert b["name"] == "Bob" and a["settings"] == b["settings"] and len(b["photos"]) == 1 and b["photos"][0]["touched"]
    assert abs(server.get(r["id"]).solve().neutral - server.get(sid).solve().neutral).max() < 0.15
    assert set(server.get(r["id"]).paint) == set(paint.PARTS) and (server.get(r["id"]).paint["face"] == spot()).all()


def test_a_shared_head_without_its_addon(client):
    tag = "addon:0123456789ab"
    st = {"base": tag, "body": tag, "hair_style": "borrow", "hair_from": tag, "accessories": [tag, "kleiner"], "adjust": {tag: [1, 0, 0, 0]}}
    data = sharing.wrap("Ann", st, [], {"base": None, "parts": {}}, {tag: {"kind": "hair", "label": "Long plait", "title": "Hair pack"}})
    r = client.post("/api/heads", files={"file": ("a.headmorph", data)}).json()
    assert r["missing"] == ["“Long plait” from the addon “Hair pack”"]
    s = client.get(f"/api/sessions/{r['id']}").json()["settings"]
    assert (s["base"], s["body"], s["hair_style"], s["accessories"], s["adjust"]) == ("male_07", "auto", "keep", ["kleiner"], {})


@pytest.mark.parametrize("data,why", [(b"junk", "isn't a head"), (sharing.zipped({"a.txt": b""}), "isn't a head"), (sharing.zipped({"head.json": b"[1]"}), "isn't a head"),
                                      (sharing.zipped({"head.json": b'{"format": 99}'}), "newer version"), (sharing.zipped({"head.json": b'{"format": 1, "settings": {"base": "../x"}}'}), "Update"),
                                      (sharing.zipped({"head.json": b'{"format": 1, "photos": 5}'}), "isn't a head"), (sharing.zipped({"head.json": b'{"format": 1, "settings": [1]}'}), "Update")])
def test_other_files_are_refused(client, data, why):
    r = client.post("/api/heads", files={"file": ("a.headmorph", data)})
    assert r.status_code == 422 and why in r.json()["detail"]
    assert not server.STORE.exists() or not [d for d in server.STORE.iterdir() if d.is_dir()]


def wait(client, pid):
    for _ in range(400):
        if (r := client.get(f"/api/packs/{pid}").json())["state"] != "working":
            return r
        time.sleep(0.1)
    raise AssertionError("still working")


def test_several_heads_in_one_addon(client, tmp_path, monkeypatch):
    ids = [head(client, "Bob", {"base": "male_05"}), head(client, "Bob", {"base": "female_01", "npcs": [], "more_outfits": ["group03"]}), head(client, "Old", {"base": "male_01"})]
    client.post(f"/api/sessions/{ids[2]}/preview", json={"hair_style": "keep"})
    server.get(ids[2]).settings["hair_from"], server.get(ids[2]).settings["hair_style"] = "addon:0123456789ab", "borrow"
    r = wait(client, client.post("/api/packs", json={"ids": ids, "title": "Friends", "target": "gmod", "size": 512}).json()["id"])
    assert r["state"] == "ready" and r["made"] == 2 and r["skipped"][0].startswith("Old: ")
    pid = next(iter(server.packs))
    with zipfile.ZipFile(io.BytesIO(client.get(f"/api/packs/{pid}/file").content)) as z:
        names = z.namelist()
        lua = {n: z.read(n).decode() for n in names if n.endswith(".lua")}
        assert len(lua) == 2 and sum(n.endswith("player.mdl") for n in names) == 2 and sum(n.endswith("npc.mdl") for n in names) == 1
        assert any('"Bob"' in t for t in lua.values()) and any('"2 Bob"' in t for t in lua.values())
        for n in names:  # every texture of ours that a material asks for is there
            if n.endswith(".vmt"):
                for t in __import__("re").findall(r'"(models/headmorph/[^"]+)"', z.read(n).decode("latin1")):
                    assert f"headmorph_friends/materials/{t}.vtf" in names
    # Installing again without one of them takes it off the game's list.
    addons = tmp_path / "addons"
    addons.mkdir()
    monkeypatch.setattr(server.vpk, "gmod_addons_dir", lambda: addons)
    for k in (2, 1):
        wait(client, client.post("/api/packs", json={"ids": ids[:k], "title": "Friends", "target": "install", "size": 512}).json()["id"])
        assert len(list((addons / "headmorph_friends/lua/autorun").iterdir())) == k
    monkeypatch.setattr(server.access, "token", "sekrit")
    assert elsewhere().post("/api/packs", json={"ids": ids, "target": "install"}).status_code == 403


def test_names_in_a_pack_never_clash():
    got = server._names([("Bob", ""), ("bob", ""), ("", ""), ("A very long name indeed 1", ""), ("A very long name indeed 2", ""), ("Łukasz", ""), ("李", ""), ("王", "")])
    assert len({t.lower() for t, _ in got}) == len({s for _, s in got}) == 8 and all(s and len(s) <= 16 for _, s in got)


def test_workshop_kit(client, monkeypatch):
    sid = head(client, "Bob", {"base": "male_05"})
    picture = "data:image/png;base64," + __import__("base64").b64encode(png(np.full((300, 400, 3), 90, "u1"))).decode()
    h = server.get(sid).head(server.SettingsIn(base="male_05").settings(512))
    h.credits = [("hair", "Hair pack")]
    for extra in ({"picture": picture}, {}):
        r = client.post(f"/api/sessions/{sid}/export", json={"settings": {"base": "male_05"}, "title": "Bob", "size": 512, "target": "kit"} | extra)
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            assert set(z.namelist()) == {"bob.gma", "icon.jpg", "description.txt", "How to publish.txt"}
            im = Image.open(io.BytesIO(z.read("icon.jpg")))
            assert im.size == (512, 512) and im.format == "JPEG"
            steps = z.read("How to publish.txt").decode("utf-8-sig")
            assert "gmpublish" in steps and "Hair pack (hair)" in steps and "Hair pack" in z.read("description.txt").decode("utf-8-sig")
    assert client.post(f"/api/sessions/{sid}/export", json={"settings": {}, "title": "x", "target": "kit", "picture": "data:image/png;base64,AAAA"}).status_code == 422


def test_paint_reaches_both_games_but_not_the_neck(client):
    sid = head(client, settings={"base": "male_05", "hair_style": "bald"})
    plain = server.get(sid).head(server.SettingsIn(base="male_05", hair_style="bald").settings(512))
    before = server.bodies.tone(plain).copy()
    version = client.get(f"/api/sessions/{sid}").json()
    for part in paint.PARTS:
        assert client.put(f"/api/sessions/{sid}/paint/{part}?head=male_05", content=paint.write(spot(colour=(0, 255, 0), r=200))).status_code == 200
    assert client.get(f"/api/sessions/{sid}").json()["version"] == version["version"]  # so the page doesn't start over
    p = client.post(f"/api/sessions/{sid}/preview", json={"base": "male_05", "hair_style": "bald"}).json()
    assert p["paint"]["parts"] == ["face", "scalp"] and p["paint"]["base"] == "male_05"
    server.sessions.clear()  # as after a restart
    h = server.get(sid).head(server.SettingsIn(base="male_05", hair_style="bald").settings(512))
    top = next(e for e in h.extras if e.name == "scalp")
    for clean, done in ((h.face_tex, h.painted_face()), (top.texture, h.painted(top))):
        green = lambda a: float((a[..., 1] - a[..., 0] > 0.5).mean())
        assert green(clean) == 0 and 0.1 < green(done) < 0.14 and (clean[..., 3:] == done[..., 3:]).all()
    assert np.allclose(server.bodies.tone(h), before)
    green = [np.asarray(Image.open(io.BytesIO(v)))[..., :3].astype(int) for k, v in server.export_sbox.build(h, "x").items() if k.endswith(("face_color.png", "scalp_color.png"))]
    assert len(green) == 2 and all((a[..., 1] - a[..., 0] > 128).mean() > 0.1 for a in green)
    clean_, painted = (export_gmod.build(x, "x", npcs=()) for x in (plain.__class__(**{**h.__dict__, "paint": {}}), h))
    assert sum(painted[k] != clean_[k] for k in painted) == 2
    assert client.put(f"/api/sessions/{sid}/paint/face?head=male_05", content=b"").status_code == 200
    assert client.get(f"/api/sessions/{sid}/paint/face.png?head=male_05").status_code == 404
    assert client.put(f"/api/sessions/{sid}/paint/face?head=male_05", content=b"junk").status_code == 422
    assert client.put(f"/api/sessions/{sid}/paint/nose?head=male_05", content=b"").status_code == client.put(f"/api/sessions/{sid}/paint/face?head=../x", content=b"").status_code == 404


@pytest.mark.parametrize("src,dst", [("male_05", "female_02"), ("female_04", "gman"), ("eli", "male_01")])
def test_paint_follows_the_features_to_another_head(content, src, dst):
    """A spot on the left cheekbone and one on the chin land on the same places."""
    from headmorph import base, raster, texture

    a, b = base.load(src), base.load(dst)
    where = {}
    for k in (a, b):
        ids, bary = texture.uv_layout(k, k.face, 1024)
        where[k.key] = raster.interpolate(ids, bary, k.face.tris, k.pos), ids >= 0
    for lm in (50, 199, 151):
        P, inside = where[src]
        layer = np.zeros((1024, 1024, 4), "u1")
        layer[inside & (np.linalg.norm(P - a.lms[lm], axis=-1) < 0.7)] = (200, 30, 40, 255)
        got = paint.carry(layer, a, b)
        P, inside = where[dst]
        on = (got[..., 3] > 128) & inside
        assert np.linalg.norm(P[on].mean(0) - b.lms[lm]) < 0.45 and 0.3 < np.linalg.norm(P[on] - P[on].mean(0), axis=1).max() < 1.6
        assert np.abs(got[on][:, :3].astype(int) - (200, 30, 40)).max() <= 3
    assert paint.carry(np.zeros_like(layer), a, b) is None


def test_resizing_paint_keeps_its_colour():
    a = spot()
    out = paint.over(np.ones((256, 256, 4), np.float32), a)
    edge = out[(out[..., 1] < 0.99)]
    assert len(edge) and (edge[:, 0] > 200 / 255 - 0.01).all()  # never darker than the paint, which dark empty places would cause


def test_looking_for_updates(client, monkeypatch):
    asked = []
    monkeypatch.setattr(updates, "_ask", lambda: asked.append(1) or "99.0")
    r = client.post("/api/updates", json={}).json()
    assert r["newer"] == "99.0" and r["version"] == BUILD and r["page"].startswith("https://github.com/")
    client.post("/api/updates", json={})
    assert len(asked) == 1  # remembered
    assert client.post("/api/updates", json={"on": False}).json() | {"page": 0} == {"on": False, "version": BUILD, "newer": None, "problem": None, "page": 0}
    assert len(asked) == 1 and not updates.enabled()
    assert client.post("/api/updates", json={"now": True}).json()["newer"] == "99.0" and len(asked) == 2
    monkeypatch.setattr(updates, "_ask", lambda: (_ for _ in ()).throw(OSError()))
    r = client.post("/api/updates", json={"on": True, "now": True}).json()
    assert r["newer"] is None and "could not be reached" in r["problem"]
    monkeypatch.setattr(server.access, "token", "sekrit")
    assert elsewhere().post("/api/updates", json={}).status_code == 403


@pytest.mark.parametrize("latest,newer", [("0.10.0", True), (BUILD, False), ("0.1", False), (f"{BUILD}.1", True)])
def test_version_order(monkeypatch, tmp_path, latest, newer):
    monkeypatch.setattr(updates, "CHOICES", tmp_path / "app.json")
    monkeypatch.setattr(updates, "_ask", lambda: latest)
    assert bool(updates.check(True)["newer"]) == newer


def test_problem_report_leaves_out_anything_personal(client, monkeypatch, tmp_path):
    sid = head(client, "Secret Name", {"base": "male_05"}, photo=True)
    monkeypatch.setattr(report, "_user", lambda: "jbloggs")
    log = tmp_path / "x.log"
    log.write_text(f"C:\\Users\\jbloggs\\thing {report.Path.home()}\\x GET /?k=abc-DEF_1 head {sid} me@example.com ValueError: real trouble", "utf-8")
    monkeypatch.setattr(report, "LOG", log)
    for photos in (False, True):
        r = client.post("/api/report", json={"note": "It broke", "errors": ["TypeError: x"], "session": sid, "photos": photos})
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            assert set(z.namelist()) == {"report.txt", "settings.json", "log.txt"} | ({"photo_1.jpg"} if photos else set())
            text = "".join(z.read(n).decode() for n in z.namelist() if not n.endswith("jpg"))
        assert BUILD in text and "It broke" in text and "TypeError: x" in text and "real trouble" in text and "male_05" in text
        for private in ("jbloggs", str(report.Path.home()), "abc-DEF_1", sid, "me@example.com", "Secret Name", "Wales"):
            assert private not in text
    monkeypatch.setattr(server.access, "token", "sekrit")
    with zipfile.ZipFile(io.BytesIO(elsewhere().post("/api/report", json={}).content)) as z:
        assert "log.txt" not in z.namelist()  # the owner's business


@pytest.mark.parametrize("key,body,more", [("male_07", "auto", ["group02", "group03", "group03m"]), ("gman", "male", ["group03"]), ("barney", "auto", ["group03"])])
def test_outfits_to_change_into(content, key, body, more):
    from headmorph import pipeline
    from headmorph.source import mdl

    h = pipeline.make(None, [], pipeline.Settings(base=key, body=body), size=256)
    files = export_gmod.build(h, "x", "group01", body, more, ("friendly", "hostile"))
    m = mdl.Mdl(*(files[f"models/headmorph/x/player.{e}"] for e in ("mdl", "vvd", "dx90.vtx")))
    assert len(m.verts) < 65536
    data = bytes(m.mdl)
    n, at = np.frombuffer(data, "<i4", 2, 232)
    parts = {data[(o := at + 16 * i + np.frombuffer(data, "<i4", 1, at + 16 * i)[0]):data.index(b"\0", o)].decode(): int(np.frombuffer(data, "<i4", 1, at + 16 * i + 4)[0]) for i in range(n)}
    assert parts.get("outfit") == (None if key == "barney" else len(more) + 1)
    lua = files["lua/autorun/headmorph_x.lua"].decode()
    assert lua.count('list.Set("NPC"') == 2 and 'Hostile = "1"' in lua and '"headmorph_x_hostile"' in lua
    for k in m.materials:
        k = k.lower()
        assert not k.startswith("hm_") or f"materials/models/headmorph/x/player/{k}.vmt" in files
