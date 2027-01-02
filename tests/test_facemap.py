import io
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from test_blender import Glb

from headmorph import facemap, paint, pipeline, server
from headmorph.source import vtf


@pytest.fixture(scope="module")
def head(content):
    """Bald and bearded, so with a scalp and bumps, and a green spot painted on both sheets."""
    h = pipeline.make(None, [], pipeline.Settings(hair_style="bald", beard="full", size=512))
    spot = np.zeros((paint.SIZE, paint.SIZE, 4), np.uint8)
    spot[400:600, 400:600] = [0, 255, 0, 255]
    h.paint = {"face": spot, "scalp": spot}
    return h


def opened(data):
    return zipfile.ZipFile(io.BytesIO(data))


def test_picture(head, content):
    data, name = facemap.make(head, "My Head", "face_png")
    z = opened(data)
    assert name == "my_head_face_textures.zip" and set(z.namelist()) == {"my_head_face.png", "my_head_scalp.png"}
    for n in z.namelist():
        im = Image.open(io.BytesIO(z.read(n)))
        assert im.mode == "RGB" and im.size == (512, 512) and im.getpixel((250, 250)) == (0, 255, 0)
    data, name = facemap.make(pipeline.make(None, [], pipeline.Settings(size=256)), "Bob", "face_png")
    assert name == "bob_face.png" and Image.open(io.BytesIO(data)).size == (256, 256)


def test_source_material(head):
    z = opened(facemap.make(head, "My Head", "face_vtf")[0])
    at = "materials/models/headmorph/my_head/"
    assert {at + x for x in ("face.vtf", "face.vmt", "face_n.vtf", "hm_scalp.vtf", "hm_scalp.vmt")} | {"README.txt"} == set(z.namelist())
    text = z.read(at + "face.vmt").decode()
    assert '"models/headmorph/my_head/face"' in text and '"models/headmorph/my_head/face_n"' in text
    im = vtf.read(z.read(at + "face.vtf"))
    assert im.size == (512, 512) and im.getpixel((250, 250))[1] > 240 and im.getpixel((250, 250))[0] < 20
    assert "models/headmorph/my_head/hm_scalp" in z.read("README.txt").decode()


def test_face_as_glb(head):
    data, name = facemap.make(head, "My Head", "face_glb")
    g = Glb(data).check()
    assert name == "my_head_face.glb" and {n for n, x in g.nodes.items() if "mesh" in x} == {"Head", "Eyes"} and "skins" not in g.j
    assert {"Face", "Mouth", "Scalp"} <= {m["name"] for m in g.j["materials"]} and "jawOpen" in g.mesh("Head")["extras"]["targetNames"]
    assert np.abs(g.points("Eyes").mean(0)).max() < 0.02 and np.ptp(g.points("Head")[:, 1]) < 0.45


def test_face_as_obj(head):
    z = opened(facemap.make(head, "My Head", "face_obj")[0])
    text, mtl = z.read("my_head_face.obj").decode().splitlines(), z.read("my_head_face.mtl").decode()
    n = sum(x.startswith("v ") for x in text)
    faces = np.array([[int(c.split("/")[0]) for c in x.split()[1:]] for x in text if x.startswith("f ")])
    assert n == sum(x.startswith("vt ") for x in text) == sum(x.startswith("vn ") for x in text) and faces.min() == 1 and faces.max() == n
    assert [x for x in text if x.startswith("o ")] == ["o Eyes", "o Head"]
    used = {x.split()[1] for x in text if x.startswith("usemtl")}
    assert used == {x.split()[1] for x in mtl.splitlines() if x.startswith("newmtl")}
    assert all(x.split()[1] in z.namelist() for x in mtl.splitlines() if x.startswith("map_Kd"))


def test_from_the_page(content, tmp_path, monkeypatch):
    monkeypatch.setattr(server, "STORE", tmp_path)
    monkeypatch.setattr(server.access, "token", None)
    server.sessions.clear()
    c = TestClient(server.app)
    sid = c.post("/api/sessions").json()["id"]
    ask = lambda target: c.post(f"/api/sessions/{sid}/export", json={"settings": {"hair_style": "bald"}, "title": "Bob", "size": 512, "target": target})
    got = ask("face_look").json()["sheets"]
    assert [(s["name"], s["size"]) for s in got] == [("face", 512), ("scalp", 512)] and got[0]["picture"].startswith("data:image/jpeg")
    assert 'filename="bob_face_source.zip"' in ask("face_vtf").headers["content-disposition"]
    r = ask("blender")
    assert r.content[:4] == b"glTF" and 'filename="bob.glb"' in r.headers["content-disposition"]
    assert 'filename="bob_head.glb"' in ask("blender_head").headers["content-disposition"]
    assert ask("face_nonsense").status_code == 422
