import json
import os
import re
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
from test_hair import character  # noqa: F401

from headmorph import bodies, export_blender, export_sbox, geometry, pipeline

SIZE = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
TYPE = {5126: "<f4", 5125: "<u4", 5123: "<u2"}


class Glb:
    """A .glb taken apart again, checking the file as it goes."""

    def __init__(self, data):
        magic, version, total = struct.unpack_from("<4sII", data)
        assert magic == b"glTF" and version == 2 and total == len(data)
        n, kind = struct.unpack_from("<I4s", data, 12)
        assert kind == b"JSON" and n % 4 == 0
        self.j = json.loads(data[20 : 20 + n])
        size, kind = struct.unpack_from("<I4s", data, 20 + n)
        assert kind == b"BIN\0" and size == self.j["buffers"][0]["byteLength"] and 28 + n + size == total
        self.bin = data[28 + n :]
        self.nodes = {x["name"]: x for x in self.j["nodes"]}
        assert len(self.nodes) == len(self.j["nodes"])

    def view(self, i):
        v = self.j["bufferViews"][i]
        assert v["byteOffset"] % 4 == 0 and v["byteOffset"] + v["byteLength"] <= len(self.bin)
        return self.bin[v["byteOffset"] : v["byteOffset"] + v["byteLength"]]

    def get(self, i):
        a = self.j["accessors"][i]
        k = SIZE[a["type"]]
        out = np.zeros((a["count"], k), TYPE[a["componentType"]])
        if "bufferView" in a:
            out = np.frombuffer(self.view(a["bufferView"]), TYPE[a["componentType"]]).reshape(a["count"], k)
        if s := a.get("sparse"):
            at = np.frombuffer(self.view(s["indices"]["bufferView"]), "<u4")
            assert len(at) == s["count"] and (np.diff(at) > 0).all() and at[-1] < a["count"]
            out[at] = np.frombuffer(self.view(s["values"]["bufferView"]), "<f4").reshape(-1, k)
        if "min" in a:
            assert np.allclose(out.min(0), a["min"], atol=1e-5) and np.allclose(out.max(0), a["max"], atol=1e-5)
        return out

    def mesh(self, name):
        return self.j["meshes"][self.nodes[name]["mesh"]]

    def points(self, name):
        return np.concatenate([self.get(p["attributes"]["POSITION"]) for p in self.mesh(name)["primitives"]])

    def move(self, name, shape):
        m = self.mesh(name)
        k = m["extras"]["targetNames"].index(shape)
        return np.concatenate([self.get(p["targets"][k]["POSITION"]) for p in m["primitives"]])

    def check(self):
        for m in self.j["meshes"]:
            for p in m["primitives"]:
                at = {k: self.get(v) for k, v in p["attributes"].items()}
                n = len(at["POSITION"])
                assert all(len(v) == n and np.isfinite(v).all() for v in at.values())
                assert self.get(p["indices"]).max() < n and len(self.get(p["indices"])) % 3 == 0
                assert np.allclose(np.linalg.norm(at["NORMAL"], axis=1), 1, atol=1e-3)
                if "JOINTS_0" in at:
                    assert np.allclose(at["WEIGHTS_0"].sum(1), 1, atol=1e-4) and at["JOINTS_0"].max() < len(self.j["skins"][0]["joints"])
                for t in p.get("targets", []):
                    assert len(self.get(t["POSITION"])) == n
            assert all(len(p.get("targets", [])) == len(m.get("extras", {}).get("targetNames", [])) for p in m["primitives"])
        for im in self.j["images"]:
            assert self.view(im["bufferView"])[:8] == b"\x89PNG\r\n\x1a\n"
        return self

    def rest(self):
        """World matrices of the bones as the file poses them."""
        out = {}

        def walk(i, M):
            n = self.j["nodes"][i]
            x, y, z, w = n.get("rotation", [0, 0, 0, 1])
            L = np.eye(4)
            L[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
            L[:3, 3] = n.get("translation", [0, 0, 0])
            out[i] = M @ L
            for c in n.get("children", []):
                walk(c, out[i])

        for r in self.j["scenes"][0]["nodes"]:
            walk(r, np.eye(4))
        return out


@pytest.fixture(scope="module")
def dressed(content):
    """A head on someone else's body, wearing one of everything."""
    st = pipeline.Settings(base="male_07", body="barney", hair_style="borrow", hair_from="female_04", accessories=("beanie_black", "kleiner"), size=256)
    return pipeline.make(None, [], st)


@pytest.fixture(scope="module")
def made(dressed):
    data = export_blender.build(dressed, "Bob")
    return data, Glb(data).check()


def test_everything_is_in_it(made, dressed):
    _, g = made
    assert {"Bob", "Head", "Eyes", "Hair", "Hat", "Glasses", "Neck", "Body"} <= set(g.nodes)
    assert all("skin" in g.nodes[n] for n in ("Head", "Body", "Hat"))
    names = {m["name"]: m for m in g.j["materials"]}
    assert {"Face", "Scalp", "Mouth", "Eye_L", "Eye_R"} <= set(names) and len(names) == len(g.j["materials"])
    assert names["Hair"]["alphaMode"] == "MASK" and names["Glasses_lenses"]["alphaMode"] == "BLEND" and "alphaMode" not in names["Face"]
    everything = np.concatenate([g.points(n) for n, x in g.nodes.items() if "mesh" in x])
    lo, hi = everything.min(0), everything.max(0)
    assert abs(lo[1]) < 0.03 and 1.7 < hi[1] < 2.0  # metres, standing on the ground
    assert g.points("Eyes")[:, 2].mean() > g.points("Head")[:, 2].mean()  # facing +Z, which Blender turns to its front
    left = [p for p in g.mesh("Eyes")["primitives"] if g.j["materials"][p["material"]]["name"] == "Eye_L"][0]
    assert g.get(left["attributes"]["POSITION"])[:, 0].mean() > 0


def test_bones(made):
    _, g = made
    skin, world = g.j["skins"][0], g.rest()
    names = [g.j["nodes"][i]["name"] for i in skin["joints"]]
    assert {"ValveBiped.Bip01_Pelvis", "ValveBiped.Bip01_Head1", "ValveBiped.Bip01_L_Hand"} <= set(names)
    for i, M in zip(skin["joints"], g.get(skin["inverseBindMatrices"])):  # at rest nothing moves
        assert np.allclose(world[i] @ M.reshape(4, 4).T, np.eye(4), atol=1e-4)
    at = {n: world[i][:3, 3] for n, i in zip(names, skin["joints"])}
    assert at["ValveBiped.Bip01_L_Hand"][0] > 0.3 and at["ValveBiped.Bip01_Head1"][1] > at["ValveBiped.Bip01_Pelvis"][1] + 0.4
    arm = world[skin["joints"][names.index("ValveBiped.Bip01_L_UpperArm")]]  # bones lie along Y, as Blender draws them
    way = at["ValveBiped.Bip01_L_Forearm"] - at["ValveBiped.Bip01_L_UpperArm"]
    assert arm[:3, 1] @ way / np.linalg.norm(way) > 0.98


def test_expressions(made, dressed):
    _, g = made
    keys = g.mesh("Head")["extras"]["targetNames"]
    assert {k for k in export_sbox.morphs(dressed) if not k.startswith("eyeLook")} <= set(keys)
    assert {"AU12L", "AU12R", "AU1L", "AU16", "upper_down_L"} <= set(keys) and keys.index("jawOpen") < keys.index("AU1L")
    jaw, p = g.move("Head", "jawOpen"), g.points("Head")
    assert -0.03 < jaw[:, 1].min() < -0.008
    smile = g.move("Head", "mouthSmile_L")
    assert smile[p[:, 0] > 0.01][:, 1].max() > 0.002 and np.abs(smile[p[:, 0] < -0.03]).max() < 1e-3
    assert np.abs(g.move("Eyes", "eyeLookUp_L")).max() > 1e-3
    assert "extras" not in g.mesh("Body") and "targets" not in g.mesh("Hair")["primitives"][0]


def test_the_whole_head_in_every_outfit(content):
    """Valve's rebels have no top to their heads, as they wear hats."""
    h = pipeline.make(None, [], pipeline.Settings(outfit="group03", size=256))
    g = Glb(export_blender.build(h, "Rebel")).check()
    face = [p for p in g.mesh("Head")["primitives"] if g.j["materials"][p["material"]]["name"] == "Face"][0]
    assert g.get(face["attributes"]["POSITION"])[:, 1].max() > g.points("Eyes")[:, 1].mean() + 0.1


@pytest.mark.parametrize("st", [dict(base="male_07", outfit="group03"), dict(base="mossman", hair_style="bald"), dict(base="female_03", body="gman")])
def test_it_matches_the_page(content, st):
    h = pipeline.make(None, [], pipeline.Settings(size=256, **st))
    g = Glb(export_blender.build(h, "Same")).check()
    face = [p for p in g.mesh("Head")["primitives"] if g.j["materials"][p["material"]]["name"] == "Face"][0]
    got = g.get(face["attributes"]["POSITION"]).astype(float) * 100
    want = bodies.scene(h, h.settings.body, h.settings.outfit).pos[np.unique(h.base.face.tris)]
    k, R, t = geometry.similarity(got, want)
    assert abs(k - 1) < 1e-3 and np.linalg.norm(k * got @ R.T + t - want, axis=1).max() < 0.01


def test_characters_from_addons(character):  # noqa: F811
    h = pipeline.make(None, [], pipeline.Settings(base=character["head"], size=256))
    g = Glb(export_blender.build(h, "Doctor")).check()
    assert {"Head", "Eyes", "Body"} <= set(g.nodes) and "Pretend doctor" in g.j["asset"]["copyright"]
    h = pipeline.make(None, [], pipeline.Settings(body=character["body"], size=256))
    assert {"Head", "Eyes", "Body"} <= set(Glb(export_blender.build(h, "Doctor")).check().nodes)


def test_head_only(dressed, made):
    g = Glb(export_blender.build(dressed, "Bob", only_head=True)).check()
    assert "Body" not in g.nodes and {"Head", "Eyes", "Hair", "Hat", "Neck"} <= set(g.nodes)
    assert np.allclose(g.points("Head"), made[1].points("Head"))  # in the same place, so it fits the body from the other file
    assert "ValveBiped.Bip01_Head1" in g.nodes and "ValveBiped.Bip01_L_Foot" not in g.nodes


def test_bumps_point_the_way_blender_expects(content):
    h = pipeline.make(None, [], pipeline.Settings(beard="full", size=256))
    assert h.relief is not None
    g = Glb(export_blender.glb(export_blender.face_pieces(h), "x")).check()
    face = next(m for m in g.j["materials"] if m["name"] == "Face")
    im = g.j["images"][g.j["textures"][face["normalTexture"]["index"]]["source"]]
    import io

    from PIL import Image

    got = np.asarray(Image.open(io.BytesIO(g.view(im["bufferView"]))), np.float32) / 255
    assert np.abs(got[..., 1] - (1 - h.relief[..., 1])).max() < 0.01 and np.abs(got[..., 0] - h.relief[..., 0]).max() < 0.01


CHECK = """
import bpy, json, math, sys
f = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=f)
D = bpy.data
head, arm = D.objects["Head"], next(o for o in D.objects if o.type == "ARMATURE")
def points(o):
    e = o.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return [e.matrix_world @ v.co for v in e.data.vertices]
rest = points(head)
head.data.shape_keys.key_blocks["jawOpen"].value = 1
opened = points(head)
b = arm.pose.bones["ValveBiped.Bip01_Head1"]; b.rotation_mode = "XYZ"; b.rotation_euler = (0, 0, math.radians(30)); bpy.context.view_layer.update()
posed = points(head)
far = lambda a, b: max((p - q).length for p, q in zip(a, b))
print("RESULT " + json.dumps(dict(objects=sorted(o.name for o in D.objects if o.type == "MESH" and o.vertex_groups), materials=len(D.materials), images=[bool(i.packed_file) for i in D.images],
    bones=len(arm.data.bones), keys=len(head.data.shape_keys.key_blocks), low=min(p.z for o in D.objects if o.type == "MESH" and o.vertex_groups for p in points(o)),
    top=max(p.z for p in rest), front=min(p.y for p in rest), back=max(p.y for p in rest), jaw=far(rest, opened), turned=far(opened, posed))))
"""


def blenders():
    root = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Blender Foundation"
    return sorted(root.glob("Blender */blender.exe"))


@pytest.mark.skipif(not blenders(), reason="needs Blender")
def test_blender_opens_it(made, tmp_path):
    data, g = made
    (tmp_path / "bob.glb").write_bytes(data)
    (tmp_path / "check.py").write_text(CHECK)
    r = subprocess.run([blenders()[-1], "-b", "--factory-startup", "--python", tmp_path / "check.py", "--", tmp_path / "bob.glb"], capture_output=True, text=True, timeout=120)
    assert "Traceback" not in r.stdout + r.stderr and (m := re.search(r"RESULT (.*)", r.stdout)), r.stdout + r.stderr
    d = json.loads(m[1])
    assert {"Head", "Eyes", "Hair", "Hat", "Glasses", "Neck", "Body"} <= set(d["objects"])
    assert d["materials"] == len(g.j["materials"]) and len(d["images"]) == len(g.j["images"]) and all(d["images"])
    assert d["bones"] == len(g.j["skins"][0]["joints"]) and d["keys"] == len(g.mesh("Head")["extras"]["targetNames"]) + 1
    assert abs(d["low"]) < 0.03 and 1.7 < d["top"] < 2 and d["front"] < -0.1 and 0.008 < d["jaw"] < 0.03 and d["turned"] > 0.03


def test_paint_on_clothes_reaches_blender():
    from PIL import Image

    from headmorph import paint

    h = pipeline.make(None, [], pipeline.Settings(base="male_07"), size=256)
    at = bodies.scene(h, "auto", "group01")
    b, i = next((b, i) for *_, b, i in at.body if not isinstance(i, np.ndarray))
    red = np.zeros((paint.SIZE, paint.SIZE, 4), np.uint8)
    red[...] = 255, 0, 0, 255

    def reds(head):
        g, n = Glb(export_blender.build(head, "x")), 0
        for im in g.j["images"]:
            a = np.asarray(Image.open(__import__("io").BytesIO(g.view(im["bufferView"]))).convert("RGB")).astype(int)
            n += ((a[..., 0] > 200) & (a[..., 1] < 40)).mean() > 0.9
        return n

    assert reds(h) == 0
    h.paint = {paint.body_part(b, i): red}
    assert reds(h) >= 1
