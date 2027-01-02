"""Blender export: the finished head on its body as one glTF 2.0 file, with everything inside it.

The model is the one the game gets, read back from `export_gmod.assemble`, so body, collar and bone weights are the same. The head on it
is placed just as `bodies.scene` draws it on the page. Expressions become shape keys: the names s&box and face trackers use first, then Valve's own.
"""
from __future__ import annotations

import io
import json
import re
import struct
from dataclasses import dataclass, field, replace

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from . import BUILD, bodies, export_gmod, export_sbox, eyes, morph, paint, pipeline
from . import base as base_mod
from .source import mdl

INCH, CM = 0.0254, 0.01  # Source's units and face space, in metres
UP = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)  # the game's axes (facing -Y, Z up) -> glTF's (facing +Z, Y up)
TARGETS = {"blender": False, "blender_head": True}  # is it the head only?
ORDER = ("Head", "Eyes", "Hair", "Hat", "Glasses", "Accessory", "Neck", "Body")


@dataclass
class Material:
    name: str
    texture: np.ndarray | None  # float RGB(A)
    alpha: str | None = None  # None, "MASK" for holes or "BLEND" for glass
    normal: np.ndarray | None = None  # as Source has it, green pointing down the image
    rough: float = 0.6
    shine: float = 0.3


@dataclass
class Piece:
    """Triangles sharing one material. Pieces with the same `object` become one object in Blender."""

    object: str
    material: Material
    pos: np.ndarray  # metres, Y up, facing +Z
    normal: np.ndarray
    uv: np.ndarray
    tris: np.ndarray
    joints: np.ndarray | None = None  # (n,3) bone numbers
    weights: np.ndarray | None = None
    shapes: dict[str, np.ndarray] = field(default_factory=dict)  # how far each expression moves each point


# -- what is in it ------------------------------------------------------------------------------
def expressions(head) -> dict[str, np.ndarray]:
    """{name: how far it moves each vertex of the base head, in face space}."""
    out = dict(pipeline.stage("expressions", [head.pos], lambda: export_sbox.morphs(head)))
    pairs = {fx.name[:-1] for me in head.base.mdl.meshes for fx in me.flexes if fx.partner}
    flexes = export_sbox.flex_fields(head)
    for name, side in flexes:
        if name in pairs:
            out[f"{name}{side}"] = flexes[name, side]
        elif name.startswith(("upper_", "lower_")):
            out[f"{name}_{side}"] = flexes[name, side]
        else:  # Valve has only the one for the whole face
            out[name] = flexes.get((name, "L"), 0) + flexes.get((name, "R"), 0)
    return out


def _follow(pos, head, shapes, fade=1.0):
    """Expressions for skin laid over the face, such as the smooth scalp, which goes with whatever is right beneath it."""
    ids = np.unique(head.base.face.tris)
    far, i = cKDTree(head.pos[ids]).query(pos, k=4)
    w = 1 / np.maximum(far, 0.02) ** 2
    w = w / w.sum(1, keepdims=True) * (morph.smoothstep(1.0, 0.35, far[:, :1]) * np.reshape(fade, (-1, 1)))
    return {k: (d[ids][i] * w[..., None]).sum(1) for k, d in shapes.items()}


def _extra_shapes(e, head, shapes):
    if e.look == "skin":
        return _follow(e.pos, head, shapes)
    if e.name == "eyerims":  # the inside of the eyelids: less and less, further into the eye
        return _follow(e.pos, head, shapes, np.interp(e.uv[:, 1], [0.06, 0.94], [1, 0.2]))
    return {}


def _material(head, i) -> tuple[str, Material, np.ndarray | None]:
    """(object, material, uv for its own vertices if not the model's) of mesh i of the head's model."""
    b, kind = head.base, head.base.kinds[i]
    if kind == "face":
        return "Head", Material("Face", head.painted_face()[..., :3], normal=head.relief, shine=head.settings.shine), None
    if kind == "eye":
        me = b.mdl.meshes[i]
        tex, uv = eyes.flat_eye(b, i, dict(eyes.eye_meshes(b))[i], head.iris, head=head)
        return "Eyes", Material(f"Eye_{'L' if head.pos[me.start : me.start + me.count, 0].mean() > 0 else 'R'}", tex, rough=0.25, shine=0.5), uv
    tex = head.tinted(i)
    tex = b.textures.get(i) if tex is None else tex
    where = {"hair": "Hair", "hat": "Hat", "glasses": "Glasses"}.get(kind, "Head")
    return where, Material({"Head": "Mouth" if kind == "mouth" else "Detail"}.get(where, where), tex, _holes(b, i)), None


def _holes(b, i) -> str | None:
    if i not in b.textures or b.textures[i].shape[2] < 4 or not b.see_through(i):
        return None
    return "MASK" if re.search(r'^\s*"?\$alphatest"?\s+"?1', b.vmt(i), re.I | re.M) else "BLEND"


def _worn(head, e) -> tuple[str, Material]:
    """(object, material) of one of the head's `extras`."""
    if e.look == "skin" or e.name == "eyerims":
        name = {"scalp": "Scalp", "ears": "Ears", "jaw": "Jaw", "eyerims": "Eyelids"}.get(e.name, e.name)
        return "Head", Material(name, head.painted(e)[..., :3], shine=head.settings.shine)
    where = ("Hair" if e.look == "hair" and e.name.startswith("hair") else "Hat" if any(e is x for x in head.warp.hats)
             else "Glasses" if e.look in ("frame", "lens") else "Accessory")
    return where, Material(e.name.capitalize() if e.name.lower().startswith(where.lower()) else f"{where}_{e.name}", head.painted(e), {"hair": "MASK", "lens": "BLEND"}.get(e.look),
                           rough=0.1 if e.look == "lens" else 0.6)


def _clothes(b, i, head) -> Material:
    tex, alpha = bodies.sheet(b, i, head), _holes(b, i)
    if tex is not None and alpha is None and tex.shape[2] > 3:
        # Player clothes are grey and tinted in the game. This is the blue it starts with, as on the page.
        if re.search(r"blendtintbybasealpha.{0,4}1", b.vmt(i)) if b.content else "/player/" in b.path:
            tint = tex[..., 3:]
            tex = tex[..., :3] * (1 - tint + tint * np.array([0.35, 0.5, 0.58]))
        tex = tex[..., :3]
    if tex is not None and (layer := head.paint.get(paint.body_part(b, i))) is not None:
        tex = paint.on_clothes(tex, layer, False, paint.CLOTHES)
    return Material("Body_" + re.split(r"[\\/]", b.material(b.mdl.meshes[i]))[-1].lower(), tex, alpha, rough=0.8, shine=0.2)


def face_pieces(head) -> list[Piece]:
    """The face with its eyes and mouth and nothing else, standing with the point between its eyes in the middle."""
    shapes, m, out = expressions(head), head.base.mdl, []
    for i, me in enumerate(m.meshes):
        if head.base.kinds[i] in ("face", "eye", "mouth", "detail") and len(me.tris):
            where, mat, own = _material(head, i)
            uv = m.verts["uv"][me.start : me.start + me.count].astype(float) if own is None else own
            ids, inv = np.unique(me.tris, return_inverse=True)
            out.append(Piece(where, mat, head.pos[ids] * CM, head.normal[ids], uv[ids - me.start], inv.reshape(-1, 3),
                             shapes={k: d[ids] * CM for k, d in shapes.items()}))
    for e in head.extras:
        if e.look == "skin" or e.name == "eyerims":
            out.append(Piece(*_worn(head, e), e.pos * CM, e.normal, e.uv, e.tris, shapes={k: d * CM for k, d in _extra_shapes(e, head, shapes).items()}))
    return out


def body_pieces(head, only_head=False) -> tuple[list[Piece], mdl.Mdl]:
    """Everything the game's player model has. Returns (pieces, the model with its bones)."""
    st = head.settings
    look = bodies.choose(head.base.key, st.body, st.outfit, "player")
    if look is None:
        raise LookupError("That body can't be exported. Choose another one.")
    other = look.own and look.frame != head.base.path  # the game's copies of a head made for other outfits can be cut off under a hat
    if other:
        look = replace(look, own=False)
    made, mats = export_gmod.assemble(head, look)
    data, vvd = made.mdl.finish()
    m = mdl.Mdl(data, vvd, bytes(made.mdl.vtx))
    src = next(b for b, _, _, role in mats if role == "face")
    shapes = expressions(head)
    extras = {f"hm_{e.name}": e for e in head.extras}
    turned = lambda d, turn: np.einsum("...ij,...j->...i", turn, d @ UP) @ UP.T * CM  # out of face space and into glTF's
    each = np.eye(3) if src is made else bodies.pose(src.mdl, m, src.mdl.verts["pos"].astype(float))[1]
    G = np.eye(4) if src is made else bodies.head_shift(src.mdl, m)
    whole, seen = G[:3, :3], bodies.scene(head, st.body, st.outfit)
    there = lambda p: (base_mod.from_face(p, head.base.origin) @ whole.T + G[:3, 3]) @ UP.T * INCH
    grafts = {}
    for b, i, name, role in mats:
        if b is not made or not isinstance(i, int):
            grafts.setdefault(name, []).append((b, i, role))
    plain = {i: role for b, i, _, role in mats if b is made and isinstance(i, int)}
    out = []
    for j, me in enumerate(m.meshes):
        if not len(me.tris):
            continue
        name = m.materials[m.skins[0][me.material]]
        b, i, role = (made, j, plain[j]) if j in plain else (grafts.get(name) or [(None, None, "wear")])[0]
        if len(grafts.get(name, ())) > 1:  # the same material twice, in the order they were added
            grafts[name].pop(0)
        ids, inv = np.unique(me.tris, return_inverse=True)
        v, own, moves = m.verts[ids], None, {}
        pos, normal = v["pos"] @ UP.T * INCH, v["normal"] @ UP.T
        if role == "wear":
            if name not in extras:
                continue
            e = extras[name]
            where, mat = _worn(head, e)
            pos = there(seen.extras[next(k for k, x in enumerate(head.extras) if x is e)])[ids - me.start]
            moves = {k: turned(d, whole)[ids - me.start] for k, d in _extra_shapes(e, head, shapes).items()}
        elif role == "neck":
            if other:  # on its own body it needs no filling
                continue
            if "neck" in name and (layer := head.paint.get("neck")) is not None:
                i = paint.on_clothes(i, layer, False, paint.NECK)
            where, mat = ("Neck", Material("Neck", i, shine=st.shine)) if "neck" in name else ("Body", Material("Collar", i, rough=0.9, shine=0.1))
        elif role == "body":
            where, mat = "Body", _clothes(bodies.stock(b.path), i, head)
        else:
            where, mat, own = _material(head, i)
            at = head.base.mdl.meshes[i].start + ids - me.start
            pos, normal = there(seen.pos[at]), turned(seen.normal[at], whole) / CM
            moves = {k: turned(d[at], each if each.ndim == 2 else each[at]) for k, d in shapes.items()}
        if only_head and where == "Body":
            continue
        use = np.arange(3) < v["nbones"][:, None]
        w = np.where(use, v["weight"], 0).astype(float)
        out.append(Piece(where, mat, pos, normal, v["uv"].astype(float) if own is None else own[ids - me.start],
                         inv.reshape(-1, 3), np.where(use, v["bone"], 0), w / np.maximum(w.sum(1, keepdims=True), 1e-6), moves))
    return out, m


# -- the file -----------------------------------------------------------------------------------
def _png(a) -> bytes:
    b = io.BytesIO()
    export_gmod._img(a).save(b, "PNG", compress_level=4)
    return b.getvalue()


class _Glb:
    def __init__(self):
        self.data, self.j, self.seen = bytearray(), {k: [] for k in ("bufferViews", "accessors", "images", "textures", "materials", "meshes", "nodes", "skins")}, {}

    def add(self, what, item) -> int:
        self.j[what].append(item)
        return len(self.j[what]) - 1

    def view(self, raw: bytes, target=None) -> int:
        self.data += b"\0" * (-len(self.data) % 4)
        at = len(self.data)
        self.data += raw
        return self.add("bufferViews", {"buffer": 0, "byteOffset": at, "byteLength": len(raw)} | ({"target": target} if target else {}))

    def numbers(self, a, kind, dtype="<f4", target=34962, limits=False) -> int:
        a = np.ascontiguousarray(a, dtype)
        code = {"<f4": 5126, "<u4": 5125, "<u2": 5123}[dtype]
        d = {"bufferView": self.view(a.tobytes(), target), "componentType": code, "count": len(a), "type": kind}
        if limits:
            d |= {"min": a.min(0).tolist(), "max": a.max(0).tolist()}
        return self.add("accessors", d)

    def moves(self, d, n) -> int:
        """An expression: only the points it moves are stored."""
        ids = np.zeros(0, int) if d is None else np.flatnonzero(np.abs(d).max(1) > 1e-6)
        if not len(ids):
            if ("still", n) not in self.seen:
                self.seen["still", n] = self.add("accessors", {"componentType": 5126, "count": n, "type": "VEC3", "min": [0, 0, 0], "max": [0, 0, 0]})
            return self.seen["still", n]
        v = d[ids].astype("<f4")
        lo, hi = (v.min(0), v.max(0)) if len(ids) == n else (np.minimum(v.min(0), 0), np.maximum(v.max(0), 0))
        return self.add("accessors", {"componentType": 5126, "count": n, "type": "VEC3", "min": lo.tolist(), "max": hi.tolist(), "sparse": {
            "count": len(ids), "indices": {"bufferView": self.view(ids.astype("<u4").tobytes()), "componentType": 5125}, "values": {"bufferView": self.view(v.tobytes())}}})

    def texture(self, name, a) -> dict:
        image = self.add("images", {"name": name, "mimeType": "image/png", "bufferView": self.view(_png(a))})
        return {"index": self.add("textures", {"sampler": 0, "source": image, "name": name})}

    def material(self, m: Material) -> int:
        key = m.name, id(m.texture)
        if key in self.seen:
            return self.seen[key]
        names = {x["name"] for x in self.j["materials"]}
        name = next(n for n in [m.name, *(f"{m.name}_{k}" for k in range(2, 99))] if n not in names)
        pbr = {"metallicFactor": 0, "roughnessFactor": round(m.rough, 3)}
        if m.texture is None:
            pbr["baseColorFactor"] = [0.2, 0.2, 0.2, 1]
        else:
            pbr["baseColorTexture"] = self.texture(name, m.texture if m.alpha else m.texture[..., :3])
        out = {"name": name, "pbrMetallicRoughness": pbr, "extensions": {"KHR_materials_specular": {"specularFactor": round(float(np.clip(m.shine, 0, 1)), 3)}}}
        if m.normal is not None:
            out["normalTexture"] = self.texture(f"{name}_normal", m.normal[..., :3] * [1, -1, 1] + [0, 1, 0])  # green points up the image here
        if m.alpha:
            out |= {"alphaMode": m.alpha, "doubleSided": True} | ({"alphaCutoff": 0.5} if m.alpha == "MASK" else {})
        self.seen[key] = self.add("materials", out)
        return self.seen[key]

    def mesh(self, name, pieces: list[Piece]) -> int:
        seen = [k for k in dict.fromkeys(k for p in pieces for k in p.shapes) if any(k in p.shapes and np.abs(p.shapes[k]).max() > 3e-5 for p in pieces)]
        prims = []
        for p in pieces:
            n = p.normal / np.maximum(np.linalg.norm(p.normal, axis=1, keepdims=True), 1e-9)
            n[np.linalg.norm(n, axis=1) < 0.5] = [0, 1, 0]
            at = {"POSITION": self.numbers(p.pos, "VEC3", limits=True), "NORMAL": self.numbers(n, "VEC3"), "TEXCOORD_0": self.numbers(p.uv, "VEC2")}
            if p.joints is not None:
                used = p.weights > 0
                at["JOINTS_0"] = self.numbers(np.pad(np.where(used, p.joints, 0), ((0, 0), (0, 1))), "VEC4", "<u2")
                at["WEIGHTS_0"] = self.numbers(np.pad(p.weights, ((0, 0), (0, 1))), "VEC4")
            prim = {"attributes": at, "indices": self.numbers(p.tris.reshape(-1), "SCALAR", "<u4", 34963), "material": self.material(p.material)}
            if seen:
                prim["targets"] = [{"POSITION": self.moves(p.shapes.get(k), len(p.pos))} for k in seen]
            prims.append(prim)
        return self.add("meshes", {"name": name, "primitives": prims} | ({"weights": [0] * len(seen), "extras": {"targetNames": list(seen)}} if seen else {}))

    def finish(self, title, roots, note="") -> bytes:
        self.data += b"\0" * (-len(self.data) % 4)
        j = {"asset": {"version": "2.0", "generator": f"headmorph {BUILD}"} | ({"copyright": note} if note else {}), "scene": 0, "scenes": [{"name": title, "nodes": roots}], "extensionsUsed": ["KHR_materials_specular"],
             "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}], "buffers": [{"byteLength": len(self.data)}]} | {k: v for k, v in self.j.items() if v}
        text = json.dumps(j, separators=(",", ":")).encode()
        text += b" " * (-len(text) % 4)
        body = struct.pack("<I4s", len(text), b"JSON") + text + struct.pack("<I4s", len(self.data), b"BIN\0") + bytes(self.data)
        return struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body


# Valve's bones lie along their own X and Blender draws them along Y, so each is given a quarter turn.
_ALONG = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)


def _skeleton(g: _Glb, m: mdl.Mdl, used: set[int]) -> tuple[list[int], dict[int, int], int]:
    """Adds the bones. Returns (root nodes, {bone: joint number}, skin)."""
    from scipy.spatial.transform import Rotation

    for b in list(used):
        while (b := m.bone_parent[b]) >= 0:
            used.add(b)
    order, world, node = sorted(used), {}, {}
    for b in order:  # a parent always comes before its children
        W = np.eye(4)
        u, _, v = np.linalg.svd(m.bone_to_pose[b][:3, :3])
        W[:3, :3], W[:3, 3] = UP @ u @ v @ _ALONG, UP @ m.bone_to_pose[b][:3, 3] * INCH
        world[b] = W
        p = m.bone_parent[b]
        L = np.linalg.inv(world[p]) @ W if p >= 0 else W
        node[b] = g.add("nodes", {"name": m.bone_names[b], "translation": L[:3, 3].tolist(), "rotation": Rotation.from_matrix(L[:3, :3]).as_quat().tolist()})
        if p >= 0:
            g.j["nodes"][node[p]].setdefault("children", []).append(node[b])
    bind = np.array([np.linalg.inv(world[b]).T for b in order]).reshape(-1, 16)
    bind[:, [3, 7, 11, 15]] = [0, 0, 0, 1]
    skin = g.add("skins", {"name": "Skeleton", "joints": [node[b] for b in order], "inverseBindMatrices": g.numbers(bind, "MAT4", target=None)})
    return [node[b] for b in order if m.bone_parent[b] < 0], {b: k for k, b in enumerate(order)}, skin


def glb(pieces: list[Piece], title: str, m: mdl.Mdl | None = None, note="") -> bytes:
    """One .glb file. m: the model whose bones move the pieces, if any. note: who to ask before publishing it."""
    g, skin, roots = _Glb(), None, []
    if m is not None:
        used = {int(b) for p in pieces for b in np.unique(p.joints[p.weights > 0])} | (set(range(len(m.bone_names))) if any(p.object == "Body" for p in pieces) else set())
        roots, joint, skin = _skeleton(g, m, used)
        table = np.array([joint.get(b, 0) for b in range(len(m.bone_names))])
        pieces = [replace(p, joints=table[p.joints]) for p in pieces]
    for name in ORDER:
        if mine := [p for p in pieces if p.object == name]:
            roots.append(g.add("nodes", {"name": name, "mesh": g.mesh(name, mine)} | ({"skin": skin} if skin is not None else {})))
    return g.finish(title, [g.add("nodes", {"name": title, "children": roots})], note)


def build(head, title: str, only_head=False) -> bytes:
    pieces, m = body_pieces(head, only_head)
    return glb(pieces, title, m, pipeline.credit(head))
