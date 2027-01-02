import io
import re
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from headmorph import bodies, export_gmod, paint, pipeline, raster, server
from headmorph.source import mdl, vpk, vtf

GREEN = (0, 255, 0)


@pytest.fixture
def client(content, tmp_path, monkeypatch):
    monkeypatch.setattr(server, "STORE", tmp_path / "heads")
    monkeypatch.setattr(server.access, "token", None)
    server.sessions.clear()
    server.packs.clear()
    return TestClient(server.app)


def worn(key="male_07", body="auto", outfit="group01", kind="player"):
    look = bodies.choose(key, body, outfit, kind)
    b = bodies.stock(look.clothes or look.frame)
    return b, bodies.body_meshes(b)[0]


def spot(b, i, at, r=5, colour=GREEN):
    """Paint on a place on the body, in cm, as the page would make it."""
    n = paint.CLOTHES
    uv, t = b.mdl.verts["uv"] % 1, b.mdl.meshes[i].tris
    ids, bary, _ = raster.rasterize(np.c_[uv * n, np.zeros(len(uv))], t, n, n)
    a = np.zeros((n, n, 4), "u1")
    a[(ids >= 0) & (np.linalg.norm(raster.interpolate(ids, bary, t, b.pos) - at, axis=-1) < r)] = (*colour, 255)
    assert a.any()
    return a


def middle(b, i, *bones):
    t = b.mdl.meshes[i].tris
    return b.pos[np.unique(t[(b.mdl.bone_mask(*bones)[t] > 0.5).all(1)])].mean(0)


def chest(b, i):
    p = b.pos[np.unique(b.mdl.meshes[i].tris)]
    p = p[(np.abs(p[:, 0]) < 6) & (p[:, 1] < -35) & (p[:, 1] > -60)]
    return p[p[:, 2].argmax()]


def greens(a):
    a = np.asarray(a, np.float32)
    a = a / 255 if a.max() > 1 else a
    return (a[..., 1] - np.maximum(a[..., 0], a[..., 2]) > 0.6).mean()


def used(files, model):
    """{material: (its .vmt, its picture)} for everything a finished model shows, looked up the way the game does."""
    c = vpk.find_content()
    m, out = mdl.Mdl(*(files[f"{model}.{e}"] for e in ("mdl", "vvd", "dx90.vtx"))), {}
    for name in m.materials:
        for cd in [*m.cdmaterials, ""]:
            p = f"materials/{cd}{name}".replace("\\", "/").replace("//", "/").lower()
            text = files.get(p + ".vmt") or (c.read(p + ".vmt") if c.has(p + ".vmt") else None)
            if text is None:
                continue
            t = re.search(r'^\s*"?\$basetexture"?\s+"?([^"\s]+)', text.decode("latin1"), re.I | re.M)
            tex = t and "materials/" + t[1].replace("\\", "/").lower() + ".vtf"
            out[name.lower()] = p + ".vmt", tex
            break
    return out


def test_each_outfit_has_paint_of_its_own(content):
    part = lambda *a, **k: paint.body_part(*worn(*a, **k))
    outfits = [part(outfit=o) for o in bodies.OUTFITS]
    assert len(set(outfits)) == len(outfits)
    for o in bodies.OUTFITS:  # the NPC's clothes are another file, laid out the same
        assert part(outfit=o) == part(outfit=o, kind="npc")
        assert part("female_04", outfit=o) == part("female_04", outfit=o, kind="npc") != part(outfit=o)
    assert part("male_05", outfit="group03") != part("male_01", outfit="group03")  # the same picture, used for other things
    b = bodies.stock("models/player/alyx")
    both = {paint.body_part(b, i) for i in bodies.body_meshes(b)}
    assert len(both) == 2
    assert all(map(paint.known, [*outfits, *both, "face", "scalp", "neck"]))
    assert not any(map(paint.known, ["nose", "body_", "body_../x", "body_" + "x" * 99, "face.png"]))


def test_places_that_share_a_picture(content):
    b, i = worn()
    t, k = b.mdl.meshes[i].tris, None
    k = paint.twice(b, i, t)
    on = lambda *bones: k[(b.mdl.bone_mask(*bones)[t] > 0.5).all(1)]
    assert (on("_Hand", "_Finger") == 1).mean() > 0.9 and (on("Thigh", "Calf") > 0).mean() < 0.05 and (on("Spine1", "Spine2") > 0).mean() < 0.05


def test_paint_is_kept_for_every_outfit(client):
    sid = client.post("/api/sessions").json()["id"]
    look = lambda **k: client.post(f"/api/sessions/{sid}/preview", json={"base": "male_07"} | k).json()
    names = lambda d: {p["name"] for p in d["parts"] if p["kind"] == "body"}
    put = lambda part, a: client.put(f"/api/sessions/{sid}/paint/{part}?head=male_07", content=paint.write(a) if a is not None else b"")
    one, other = worn(), worn(outfit="group03")
    layers = {paint.body_part(*w): spot(*w, chest(*w)) for w in (one, other)} | {"neck": np.full((512, 512, 4), 200, "u1")}
    assert names(look()) == {paint.body_part(*one)}
    for k, a in layers.items():
        assert put(k, a).status_code == 200
    server.sessions.clear()  # as after a restart
    for outfit, w in (("group01", one), ("group03", other), ("group01", one)):
        d = look(outfit=outfit)
        assert names(d) == {paint.body_part(*w)} <= set(d["paint"]["parts"]) == set(layers)
    for k, a in layers.items():
        got = client.get(f"/api/sessions/{sid}/paint/{k}.png?head=gman")  # clothes don't care whose head it is
        assert (np.asarray(Image.open(io.BytesIO(got.content))) == a).all()

    # Shared and copied heads have all of it too.
    client.patch(f"/api/sessions/{sid}", json={"name": "Bob"})
    sent = client.get(f"/api/sessions/{sid}/share").content
    with zipfile.ZipFile(io.BytesIO(sent)) as z:
        assert {f"paint/{k}.png" for k in layers} <= set(z.namelist())
    for new in (client.post("/api/heads", files={"file": ("a.headmorph", sent)}).json()["id"], client.post(f"/api/sessions/{sid}/duplicate").json()["id"]):
        s = server.get(new)
        assert set(s.paint) == set(layers) and all((s.paint.get(k) == a).all() for k, a in layers.items())

    assert put(paint.body_part(*one), None).status_code == 200  # everything rubbed out
    assert set(look()["paint"]["parts"]) == set(layers) - {paint.body_part(*one)}
    assert put("body_x", np.zeros((8, 8, 4), "u1")).status_code == 200 and "body_x" not in server.get(sid).paint
    assert client.put(f"/api/sessions/{sid}/paint/body_x?head=male_07", content=b"junk").status_code == 422


def test_there_is_a_limit_to_painted_outfits(client, monkeypatch):
    monkeypatch.setattr(paint, "MOST", 1)
    sid = client.post("/api/sessions").json()["id"]
    a = paint.write(np.full((8, 8, 4), 255, "u1"))
    send = lambda k: client.put(f"/api/sessions/{sid}/paint/{k}?head=male_07", content=a).status_code
    assert send("body_a") == 200 and send("body_b") == 422 and send("body_a") == 200


def test_clothes_are_sharper_when_looked_at_closely(client):
    sid = client.post("/api/sessions").json()["id"]
    size = []
    for q in ("", "?whole=1"):
        d = client.post(f"/api/sessions/{sid}/preview{q}", json={"base": "male_07"}).json()
        p = next(p for p in d["parts"] if p["kind"] == "body")
        size.append(Image.open(io.BytesIO(__import__("base64").b64decode(p["tex"].split(",")[1]))).width)
        assert p["twice"]
    assert size == [512, 1024]


def made(key, body="auto", outfit="group01", size=512):
    return pipeline.make(None, [], pipeline.Settings(base=key, body=body, outfit=outfit, size=size))


@pytest.mark.parametrize("key,body,outfit,more", [("male_07", "auto", "group01", ("group03",)), ("male_07", "auto", "group02", ()), ("female_07", "auto", "group01", ()), ("gman", "alyx", "group01", ())])
def test_painted_clothes_come_out_everywhere(content, key, body, outfit, more):
    h = made(key, body, outfit)
    npcs = tuple(export_gmod.NPCS)
    clean = export_gmod.build(h, "x", outfit, body, more, npcs)
    for o in (outfit, *more):
        w = worn(key, body, o)
        h.paint = paint.Layers(h.paint)
        h.paint.put(paint.body_part(*w), spot(*w, chest(*w)))
    files = export_gmod.build(h, "x", outfit, body, more, npcs)
    for kind, n in (("player", 1 + len(more)), ("npc", 1)):
        got = {k: v for k, v in used(files, f"models/headmorph/x/{kind}").items() if v[1] in files and greens(vtf.read(files[v[1]])) > 0.0002}
        assert len(got) == n, kind
        for vmt, tex in got.values():  # in files of our own, which replace nothing in the game
            assert vmt in files and vmt.startswith("materials/models/headmorph/x/") and tex.startswith("materials/models/headmorph/x/")
    assert not any(content.has(k) for k in files)
    assert files["lua/autorun/headmorph_x.lua"].decode().count('list.Set("NPC"') == len(npcs)
    # Whatever isn't painted goes on as before.
    same = [k for k in files if k.endswith(".vtf") and files[k] == clean.get(k)]
    assert len([k for k in files if k.endswith(".vtf")]) - len(same) <= 2 + len(more)


def test_only_painted_things_add_files(content):
    h = made("male_07")
    clean = export_gmod.build(h, "x", npcs=())
    h.paint = paint.Layers({"body_male_group03": paint.write(np.full((8, 8, 4), 255, "u1"))})  # an outfit that isn't worn
    assert export_gmod.build(h, "x", npcs=()) == clean
    h.paint = paint.Layers({"neck": np.full((512, 512, 4), 255, "u1")})  # and a neck that isn't there
    assert export_gmod.build(h, "x", npcs=()) == clean
    assert not any("players_sheet" in k for k in clean)


def test_sleeves_and_hands_in_first_person(content):
    h, w = made("male_07"), worn()
    b, i = w
    a = spot(*w, middle(b, i, "R_Forearm"), 7)
    hand = spot(*w, middle(b, i, "R_Hand"), 4, (0, 0, 255))
    a[hand[..., 3] > 0] = hand[hand[..., 3] > 0]
    h.paint.clear()
    h.paint = paint.Layers()
    h.paint.put(paint.body_part(*w), a)
    files = export_gmod.build(h, "x", npcs=())
    got = used(files, "models/headmorph/x/hands")
    tex = {k: np.asarray(vtf.read(files[got[k][1]]), np.float32) / 255 for k in ("c_arms_citizen_sleeves", "c_arms_citizen_hands")}
    assert greens(tex["c_arms_citizen_sleeves"]) > 0.002 and (tex["c_arms_citizen_hands"][..., 2] - tex["c_arms_citizen_hands"][..., 0] > 0.6).mean() > 0.001
    assert '"models/headmorph/x/hands.mdl"' in files["lua/autorun/headmorph_x.lua"].decode()
    # Paint on the chest alone doesn't touch them.
    h.paint.put(paint.body_part(*w), spot(*w, chest(*w)))
    assert "models/headmorph/x/hands.mdl" not in export_gmod.build(h, "x", npcs=())


def test_the_players_own_colour_does_not_reach_the_paint():
    tex = np.dstack([np.full((64, 64, 3), 0.5), np.full((64, 64), 0.8)]).astype(np.float32)
    layer = np.zeros((128, 128, 4), "u1")
    layer[:64], layer[64:96] = (*GREEN, 255), (*GREEN, 128)
    out = paint.on_clothes(tex, layer, True, 128)
    assert out.shape == (128, 128, 4) and out[10, 10, 3] == 0 and np.allclose(out[120, 10], [0.5, 0.5, 0.5, 0.8], atol=0.01)
    # In the game each colour is c * (1 - m + m * tint). Half see-through paint over dyed cloth is half of each.
    tint, c, m = np.array([0.2, 0.9, 0.4]), *np.split(out[80, 10], [3])
    assert np.abs(c * (1 - m + m * tint) - (0.5 * 0.5 * (0.2 + 0.8 * tint) + 0.5 * np.array([0, 1, 0]))).max() < 0.15
    assert np.allclose(paint.on_clothes(tex, layer, False, 64)[..., 3], 0.8)


def test_neck_paint_reaches_the_game(content):
    h = made("gman", "male")
    at = bodies.scene(h, "male", "group01")
    assert [name for *_, name, tex in at.body if isinstance(tex, np.ndarray)][0] == "neck"
    h.paint = paint.Layers({"neck": np.full((512, 512, 4), (*GREEN, 255), "u1")})
    got = used(files := export_gmod.build(h, "x", "group01", "male", npcs=()), "models/headmorph/x/player")
    assert greens(vtf.read(files[got["hm_neck"][1]])) == 1 and ("hm_lining" not in got or greens(vtf.read(files[got["hm_lining"][1]])) == 0)


def test_a_throat_carried_to_another_body_is_painted_everywhere(content):
    from headmorph import export_blender, server

    h = made("alyx", "male")
    at = bodies.scene(h, "male", "group01")
    part = next(x[8] for x in server.drawn(h, at) if x[0] == "neck" and x[8].startswith("body_"))
    assert part == paint.body_part(h.base, bodies.neck_skin(h.base)[0][0])
    h.paint = paint.Layers({part: np.full((2048, 2048, 4), (*GREEN, 255), "u1")})
    got = used(files := export_gmod.build(h, "x", "group01", "male", npcs=()), "models/headmorph/x/player")
    assert greens(vtf.read(files[got["hm_throat"][1]])) == 1 and greens(vtf.read(files[got["hm_neck"][1]])) == 0
    throat = next(p for p in export_blender.body_pieces(h)[0] if p.material.name == "Throat")
    assert throat.object == "Neck" and greens(throat.material.texture) == 1


def test_packs_and_kits_have_painted_clothes(client):
    import time

    sid = client.post("/api/sessions").json()["id"]
    client.post(f"/api/sessions/{sid}/preview", json={"base": "male_07"})
    w = worn()
    client.put(f"/api/sessions/{sid}/paint/{paint.body_part(*w)}?head=male_07", content=paint.write(spot(*w, chest(*w))))
    pid = client.post("/api/packs", json={"ids": [sid], "title": "Friends", "target": "kit", "size": 512}).json()["id"]
    while (r := client.get(f"/api/packs/{pid}").json())["state"] == "working":
        time.sleep(0.2)
    assert r["state"] == "ready"
    with zipfile.ZipFile(io.BytesIO(client.get(f"/api/packs/{pid}/file").content)) as z:
        addon = z.read("friends.gma")
        picture = Image.open(io.BytesIO(z.read("icon.jpg")))
    assert picture.size == (512, 512)
    for kind in (b"player/players_sheet.vtf", b"npc/citizen_sheet.vtf"):
        assert kind in addon
