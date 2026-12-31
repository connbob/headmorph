"""Minimal binary FBX 7.4 writer: skinned meshes with blend shapes, as ModelDoc expects."""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Bone:
    name: str
    matrix: np.ndarray  # 4x4 world bind transform, column vectors
    parent: str | None = None


@dataclass
class Mesh:
    name: str
    pos: np.ndarray
    normal: np.ndarray
    uv: np.ndarray
    tris: np.ndarray
    material: str
    weights: dict[str, np.ndarray]  # bone -> per-vertex weight
    morphs: dict[str, np.ndarray] = field(default_factory=dict)  # name -> per-vertex delta


def _prop(v):
    if isinstance(v, bool):
        return b"C" + struct.pack("<?", v)
    if isinstance(v, (int, np.integer)):
        return (b"I" + struct.pack("<i", v)) if -(2**31) <= v < 2**31 and not isinstance(v, _Long) else b"L" + struct.pack("<q", v)
    if isinstance(v, float):
        return b"D" + struct.pack("<d", v)
    if isinstance(v, str):
        b = v.encode()
        return b"S" + struct.pack("<I", len(b)) + b
    if isinstance(v, bytes):
        return b"R" + struct.pack("<I", len(v)) + v
    a = np.asarray(v)
    code, dt = ("d", "<f8") if a.dtype.kind == "f" else ("l", "<i8") if a.dtype == np.int64 else ("i", "<i4")
    raw = a.astype(dt).ravel().tobytes()
    z = zlib.compress(raw)
    return code.encode() + struct.pack("<III", a.size, 1, len(z)) + z


class _Long(int):
    pass


class _Node:
    def __init__(self, name, *props):
        self.name, self.props, self.kids = name, props, []

    def add(self, name, *props):
        n = _Node(name, *props)
        self.kids.append(n)
        return n

    def dump(self, at):
        name = self.name.encode()
        body = b"".join(_prop(p) for p in self.props)
        head = 13 + len(name)
        out = body
        pos = at + head + len(body)
        for k in self.kids:
            d = k.dump(pos)
            out += d
            pos += len(d)
        if self.kids or not self.props:
            out += b"\0" * 13
            pos += 13
        return struct.pack("<IIIB", pos, len(self.props), len(body), len(name)) + name + out


def _p70(node, *rows):
    p = node.add("Properties70")
    for r in rows:
        p.add("P", *r)


def write(meshes: list[Mesh], bones: list[Bone]) -> bytes:
    """Coordinates are centimetres, Z up, facing +X."""
    ids = iter(range(1_000_000, 9_000_000))
    nid = lambda: _Long(next(ids))
    top: list[_Node] = []
    ext = _Node("FBXHeaderExtension")
    ext.add("FBXHeaderVersion", 1003)
    ext.add("FBXVersion", 7400)
    ext.add("Creator", "headmorph")
    top.append(ext)
    gs = _Node("GlobalSettings")
    gs.add("Version", 1000)
    i = lambda n, v: (n, "int", "Integer", "", v)
    d = lambda n, v: (n, "double", "Number", "", float(v))
    _p70(gs, i("UpAxis", 2), i("UpAxisSign", 1), i("FrontAxis", 1), i("FrontAxisSign", -1), i("CoordAxis", 0),
         i("CoordAxisSign", 1), i("OriginalUpAxis", 2), i("OriginalUpAxisSign", 1), d("UnitScaleFactor", 1),
         d("OriginalUnitScaleFactor", 1))
    top.append(gs)
    docs = _Node("Documents")
    docs.add("Count", 1)
    doc = docs.add("Document", nid(), "Scene", "Scene")
    doc.add("RootNode", _Long(0))
    top += [docs, _Node("References")]

    objs, conns = _Node("Objects"), _Node("Connections")
    link = lambda a, b: conns.add("C", "OO", a, b)
    counts: dict[str, int] = {"GlobalSettings": 1}

    def obj(kind, name, cls, sub):
        counts[kind] = counts.get(kind, 0) + 1
        k = nid()
        return k, objs.add(kind, k, f"{name}\0\1{cls}", sub)

    def lcl(node, m):
        r = m[:3, :3]
        ry = np.arcsin(np.clip(-r[2, 0], -1, 1))
        if abs(r[2, 0]) < 0.999999:
            rx, rz = np.arctan2(r[2, 1], r[2, 2]), np.arctan2(r[1, 0], r[0, 0])
        else:
            rx, rz = np.arctan2(-r[1, 2], r[1, 1]), 0.0
        e = np.degrees([rx, ry, rz])
        _p70(node, ("Lcl Translation", "Lcl Translation", "", "A", *map(float, m[:3, 3])),
             ("Lcl Rotation", "Lcl Rotation", "", "A", *map(float, e)),
             ("Lcl Scaling", "Lcl Scaling", "", "A", 1.0, 1.0, 1.0))

    by = {b.name: b for b in bones}
    bone_id = {}
    for b in bones:
        k, n = obj("Model", b.name, "Model", "LimbNode")
        n.add("Version", 232)
        lcl(n, np.linalg.inv(by[b.parent].matrix) @ b.matrix if b.parent else b.matrix)
        ka, na = obj("NodeAttribute", b.name, "NodeAttribute", "LimbNode")
        na.add("TypeFlags", "Skeleton")
        link(ka, k)
        bone_id[b.name] = k
    for b in bones:
        link(bone_id[b.name], bone_id[b.parent] if b.parent else _Long(0))

    mats = {}
    pose = [(bone_id[b.name], b.matrix) for b in bones]
    for m in meshes:
        kg, g = obj("Geometry", m.name, "Geometry", "Mesh")
        g.add("Vertices", np.asarray(m.pos, float))
        t = np.asarray(m.tris, np.int32).copy()
        t[:, 2] = ~t[:, 2]
        g.add("PolygonVertexIndex", t)
        g.add("GeometryVersion", 124)
        corner = np.asarray(m.tris).ravel()
        ln = g.add("LayerElementNormal", 0)
        for a, v in (("Version", 101), ("Name", ""), ("MappingInformationType", "ByPolygonVertex"),
                     ("ReferenceInformationType", "Direct"), ("Normals", np.asarray(m.normal, float)[corner])):
            ln.add(a, v)
        lu = g.add("LayerElementUV", 0)
        uv = np.asarray(m.uv, float) * [1, -1] + [0, 1]
        for a, v in (("Version", 101), ("Name", "UVMap"), ("MappingInformationType", "ByPolygonVertex"),
                     ("ReferenceInformationType", "IndexToDirect"), ("UV", uv), ("UVIndex", corner.astype(np.int32))):
            lu.add(a, v)
        lm = g.add("LayerElementMaterial", 0)
        for a, v in (("Version", 101), ("Name", ""), ("MappingInformationType", "AllSame"),
                     ("ReferenceInformationType", "IndexToDirect"), ("Materials", np.zeros(1, np.int32))):
            lm.add(a, v)
        layer = g.add("Layer", 0)
        layer.add("Version", 100)
        for typ in ("LayerElementNormal", "LayerElementUV", "LayerElementMaterial"):
            le = layer.add("LayerElement")
            le.add("Type", typ)
            le.add("TypedIndex", 0)
        km, n = obj("Model", m.name, "Model", "Mesh")
        n.add("Version", 232)
        lcl(n, np.eye(4))
        link(km, _Long(0))
        link(kg, km)
        pose.append((km, np.eye(4)))
        if m.material not in mats:
            kt, n = obj("Material", m.material, "Material", "")
            n.add("Version", 102)
            n.add("ShadingModel", "phong")
            _p70(n, ("DiffuseColor", "Color", "", "A", 0.8, 0.8, 0.8))
            mats[m.material] = kt
        link(mats[m.material], km)

        ks, n = obj("Deformer", m.name, "Deformer", "Skin")
        n.add("Version", 101)
        link(ks, kg)
        for bone, w in m.weights.items():
            idx = np.nonzero(w > 0)[0].astype(np.int32)
            if not len(idx):
                continue
            kc, n = obj("Deformer", bone, "SubDeformer", "Cluster")
            n.add("Version", 100)
            n.add("Indexes", idx)
            n.add("Weights", np.asarray(w, float)[idx])
            n.add("Transform", np.linalg.inv(by[bone].matrix).T.ravel())
            n.add("TransformLink", by[bone].matrix.T.ravel())
            link(kc, ks)
            link(bone_id[bone], kc)

        shapes = [(k, v) for k, v in m.morphs.items() if np.abs(v).max() > 1e-4]
        if shapes:
            kb, n = obj("Deformer", m.name, "Deformer", "BlendShape")
            n.add("Version", 100)
            link(kb, kg)
            for name, delta in shapes:
                kc, n = obj("Deformer", name, "SubDeformer", "BlendShapeChannel")
                n.add("Version", 100)
                n.add("DeformPercent", 0.0)
                n.add("FullWeights", np.array([100.0]))
                link(kc, kb)
                idx = np.nonzero(np.abs(delta).max(1) > 1e-4)[0].astype(np.int32)
                kh, n = obj("Geometry", name, "Geometry", "Shape")
                n.add("Version", 100)
                n.add("Indexes", idx)
                n.add("Vertices", np.asarray(delta, float)[idx])
                n.add("Normals", np.zeros((len(idx), 3)))
                link(kh, kc)

    kp, n = obj("Pose", "BindPose", "Pose", "BindPose")
    n.add("Type", "BindPose")
    n.add("Version", 100)
    n.add("NbPoseNodes", len(pose))
    for k, m in pose:
        pn = n.add("PoseNode")
        pn.add("Node", k)
        pn.add("Matrix", np.asarray(m, float).T.ravel())

    defs = _Node("Definitions")
    defs.add("Version", 100)
    defs.add("Count", sum(counts.values()))
    for kind, c in counts.items():
        defs.add("ObjectType", kind).add("Count", c)
    top += [defs, objs, conns]

    out = bytearray(b"Kaydara FBX Binary  \0\x1a\0" + struct.pack("<I", 7400))
    for n in top:
        out += n.dump(len(out))
    out += b"\0" * 13
    out += bytes.fromhex("fabcab09d0c8d466b176fb83 1cf7267e".replace(" ", "")) + b"\0" * 4
    out += b"\0" * ((16 - len(out) % 16) % 16) + struct.pack("<I", 7400) + b"\0" * 120
    out += bytes.fromhex("f85a8c6adef5d97eece90ce3758f290b")
    return bytes(out)
