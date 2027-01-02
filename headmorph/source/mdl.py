"""Parse and patch compiled Source models (MDL v44-49 + VVD + VTX).

Nothing here recompiles a model. We keep the topology, skinning, flexes, hitboxes and
animation includes of a compiled Valve model and rewrite vertex positions, normals, flex
deltas, eyeballs and material names. Extra parts (hair, glasses, another outfit) are appended as
a new body part. No studiomdl.exe is needed, so it runs on any OS.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

VERTEX = np.dtype([("weight", "<f4", 3), ("bone", "u1", 3), ("nbones", "u1"),
                   ("pos", "<f4", 3), ("normal", "<f4", 3), ("uv", "<f4", 2)])
FIXUP = np.dtype([("lod", "<i4"), ("src", "<i4"), ("n", "<i4")])
# Flex deltas are IEEE half floats on disk (the engine converts them to fixed point on load).
VERTANIM = np.dtype([("index", "<u2"), ("speed", "u1"), ("side", "u1"),
                     ("delta", "<f2", 3), ("ndelta", "<f2", 3)])
assert VERTEX.itemsize == 48 and VERTANIM.itemsize == 16

TRANSLUCENT_TWOPASS = 0x8  # draw the solid parts first, then the see-through ones
EYEBALL_SIZE, FLEX_SIZE, MESH_SIZE, MODEL_SIZE, BONE_SIZE = 172, 60, 116, 148, 216


@dataclass
class Flex:
    name: str
    partner: str | None  # set when one record drives a left/right pair, split by `side`
    targets: tuple
    verts: np.ndarray  # global vertex ids
    offset: int  # byte offset of the vertanim block
    count: int
    record: int = 0  # byte offset of the flex itself

    @property
    def lid(self) -> str | None:
        """For the movement of an eyelid, whether it is the half that closes the eye or the half that opens it."""
        part = self.name.split("_")[0]
        if part not in ("upper", "lower") or not (self.targets[0] < -5 or self.targets[3] > 5):
            return None
        return "close" if (part == "upper") == (self.targets[0] < -5) else "open"


@dataclass
class Eyeball:
    offset: int
    bone: int
    org: np.ndarray  # bone space
    zoffset: float
    radius: float
    up: np.ndarray
    forward: np.ndarray
    texture: int
    iris_scale: float
    world: np.ndarray = None  # model-space centre


@dataclass
class Part:
    """Geometry to append to a model, in its bind pose. Triangles wind counter-clockwise."""

    material: str
    pos: np.ndarray
    normal: np.ndarray
    uv: np.ndarray
    tris: np.ndarray
    bones: np.ndarray  # (n,3) indices into the receiving model's bones
    weights: np.ndarray  # (n,3), rows sum to 1


@dataclass
class Mesh:
    model: str
    material: int
    materialtype: int  # 1 = eyeball
    start: int  # global vertex range
    count: int
    flexes: list[Flex] = field(default_factory=list)
    tris: np.ndarray = None  # LOD0, global vertex ids


class Mdl:
    def __init__(self, mdl: bytes, vvd: bytes, vtx: bytes, plain=False):
        """plain: drop the alternatives a model offers for parts of its body, leaving it as it first appears."""
        self.mdl, self.vvd, self.vtx = bytearray(mdl), bytearray(vvd), bytearray(vtx)
        if plain:
            for d, at, size, shift in ((self.mdl, 232, 16, 4), (self.vtx, 28, 8, 0)):
                n, first = struct.unpack_from("<2i", d, at)
                for i in range(n):
                    o = first + size * i + shift
                    struct.pack_into("<i", d, o, min(struct.unpack_from("<i", d, o)[0], 1))
        d = self.mdl
        if d[:4] != b"IDST":
            raise ValueError("not an MDL")
        self.version, self.checksum = struct.unpack_from("<ii", d, 4)
        self.name = d[12:76].split(b"\0")[0].decode("latin1")
        self._bones()
        self._materials()
        self._vertices()
        self._meshes()
        self._triangles(self.vtx)

    def _i(self, o, n=1):
        v = struct.unpack_from(f"<{n}i", self.mdl, o)
        return v[0] if n == 1 else v

    def _str(self, o):
        return self.mdl[o : self.mdl.index(b"\0", o)].decode("latin1")

    # -- parsing -----------------------------------------------------------
    def _bones(self):
        n, base = self._i(156, 2)
        self.bone_names, self.bone_parent, self.pose_to_bone = [], [], []
        for i in range(n):
            o = base + i * BONE_SIZE
            self.bone_names.append(self._str(o + self._i(o)))
            self.bone_parent.append(self._i(o + 4))
            m = np.array(struct.unpack_from("<12f", self.mdl, o + 96)).reshape(3, 4)
            self.pose_to_bone.append(np.vstack([m, [0, 0, 0, 1]]))
        self.bone_to_pose = [np.linalg.inv(m) for m in self.pose_to_bone]

    def _materials(self):
        n, base = self._i(204, 2)
        self.materials = []
        self._tex_offsets = [base + i * 64 for i in range(n)]
        for o in self._tex_offsets:
            self.materials.append(self._str(o + self._i(o)))
        n, base = self._i(212, 2)
        self._cd_offsets = [base + 4 * i for i in range(n)]
        self.cdmaterials = [self._str(self._i(o)) for o in self._cd_offsets]
        nref, nfam, base = self._i(220, 3)
        self.skins = np.frombuffer(bytes(self.mdl[base : base + 2 * nref * nfam]), "<i2").reshape(nfam, nref)

    def _vertices(self):
        v = self.vvd
        if v[:4] != b"IDSV":
            raise ValueError("not a VVD")
        head = struct.unpack_from("<16i", v, 0)
        if head[2] != self.checksum:
            raise ValueError("VVD checksum mismatch")
        nverts, nfix, fix_o, self._v_o, self._t_o = head[4], head[12], head[13], head[14], head[15]
        if nfix:
            fx = np.frombuffer(bytes(v[fix_o : fix_o + nfix * 12]), FIXUP)
            self._file_index = np.concatenate([np.arange(f["src"], f["src"] + f["n"]) for f in fx])
        else:
            self._file_index = np.arange(nverts)
        self._nfile = (self._t_o - self._v_o) // 48 if self._t_o else (len(v) - self._v_o) // 48
        raw = np.frombuffer(bytes(v[self._v_o : self._v_o + self._nfile * 48]), VERTEX)
        self.verts = raw[self._file_index].copy()
        if self._t_o:
            t = np.frombuffer(bytes(v[self._t_o : self._t_o + self._nfile * 16]), "<f4").reshape(-1, 4)
            self.tangents = t[self._file_index].copy()
        else:
            self.tangents = None

    def _meshes(self):
        nfd, fdo = self._i(260, 2)
        self.flexdescs = [self._str(fdo + 4 * i + self._i(fdo + 4 * i)) for i in range(nfd)]
        self.meshes: list[Mesh] = []
        self.eyeballs: list[Eyeball] = []
        self._mesh_key = {}
        nbp, bpo = self._i(232, 2)
        for b in range(nbp):
            bo = bpo + 16 * b
            _, nmodels, _, mo = self._i(bo, 4)
            for m in range(nmodels):
                o = bo + mo + m * MODEL_SIZE
                mname = self.mdl[o : o + 64].split(b"\0")[0].decode("latin1")
                nmesh, mesho = self._i(o + 72, 2)
                vbase = self._i(o + 84) // 48
                neye, eyeo = self._i(o + 100, 2)
                for e in range(neye):
                    self.eyeballs.append(self._eyeball(o + eyeo + e * EYEBALL_SIZE))
                for k in range(nmesh):
                    p = o + mesho + k * MESH_SIZE
                    mat, _, nv, voff, nflex, flexo, mtype = self._i(p, 7)
                    mesh = Mesh(mname, mat, mtype, vbase + voff, nv)
                    for f in range(nflex):
                        q = p + flexo + f * FLEX_SIZE
                        desc = self._i(q)
                        tg = struct.unpack_from("<4f", self.mdl, q + 4)
                        n, vo, pair = self._i(q + 20, 3)
                        va = np.frombuffer(bytes(self.mdl[q + vo : q + vo + 16 * n]), VERTANIM)
                        mesh.flexes.append(Flex(self.flexdescs[desc], self.flexdescs[pair] if pair else None,
                                                tg, va["index"].astype(int) + mesh.start, q + vo, n, q))
                    self._mesh_key[b, m, k] = len(self.meshes)
                    self.meshes.append(mesh)

    def _eyeball(self, o):
        f = lambda off, n: np.array(struct.unpack_from(f"<{n}f", self.mdl, o + off))
        e = Eyeball(o, self._i(o + 4), f(8, 3), f(20, 1)[0], f(24, 1)[0], f(28, 3), f(40, 3),
                    self._i(o + 52), f(60, 1)[0])
        e.world = (self.bone_to_pose[e.bone] @ [*e.org, 1])[:3]
        return e

    def _triangles(self, d):
        """Expand LOD0 of the VTX strips into global triangle lists."""
        i = lambda o, n: struct.unpack_from(f"<{n}i", d, o)
        nbp, bpo = i(28, 2)
        for b in range(nbp):
            bo = bpo + 8 * b
            nm, mo = i(bo, 2)
            for m in range(nm):
                o = bo + mo + 8 * m
                _, lo = i(o, 2)
                lod = o + lo
                nmesh, mesho = i(lod, 2)
                for k in range(nmesh):
                    p = lod + mesho + 9 * k
                    nsg, sgo = i(p, 2)
                    tris = []
                    for s in range(nsg):
                        q = p + sgo + 25 * s
                        nv, vo, ni, io, ns, so = i(q, 6)
                        vid = np.array([struct.unpack_from("<H", d, q + vo + 9 * j + 4)[0] for j in range(nv)], int)
                        idx = np.frombuffer(d, "<u2", ni, q + io).astype(int)
                        for t in range(ns):
                            r = q + so + 27 * t
                            cnt, start = i(r, 2)
                            flags = d[r + 18]
                            x = idx[start : start + cnt]
                            if flags & 2:  # triangle strip
                                x = np.array([(x[j], x[j + 1 + j % 2], x[j + 2 - j % 2]) for j in range(cnt - 2)])
                            tris.append(vid[x.reshape(-1, 3)])
                    mesh = self.meshes[self._mesh_key[b, m, k]]
                    t = np.concatenate(tris) if tris else np.zeros((0, 3), int)
                    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
                    # Source winds clockwise; everything here uses counter-clockwise.
                    mesh.tris = t[:, ::-1] + mesh.start

    # -- queries -----------------------------------------------------------
    def includes(self) -> list[str]:
        """Models this one takes animations from."""
        n, at = self._i(336, 2)
        return [self._str(at + 8 * k + self._i(at + 8 * k + 4)).lower().replace("\\", "/") for k in range(n)]

    def bone_mask(self, *names):
        """Per-vertex total weight on any bone whose name contains one of `names`."""
        ids = [i for i, n in enumerate(self.bone_names) if any(x.lower() in n.lower() for x in names)]
        w = np.zeros(len(self.verts), "f4")
        for k in range(3):
            use = (self.verts["nbones"] > k) & np.isin(self.verts["bone"][:, k], ids)
            w[use] += self.verts["weight"][use, k]
        return w

    def flex_deltas(self, flex: Flex):
        va = np.frombuffer(bytes(self.mdl[flex.offset : flex.offset + 16 * flex.count]), VERTANIM)
        return va["delta"].astype("f4"), va["side"].astype("f4") / 255.0

    # -- patching ----------------------------------------------------------
    def set_vertices(self, pos, normal, tangent=None):
        self.verts["pos"], self.verts["normal"] = pos, normal
        raw = np.frombuffer(bytes(self.vvd[self._v_o : self._v_o + self._nfile * 48]), VERTEX).copy()
        raw[self._file_index] = self.verts
        self.vvd[self._v_o : self._v_o + self._nfile * 48] = raw.tobytes()
        if tangent is not None and self.tangents is not None:
            self.tangents[:, :3] = tangent
            t = np.frombuffer(bytes(self.vvd[self._t_o : self._t_o + self._nfile * 16]), "<f4").reshape(-1, 4).copy()
            t[self._file_index] = self.tangents
            self.vvd[self._t_o : self._t_o + self._nfile * 16] = t.tobytes()

    def transform_flexes(self, jac, scale=None):
        """Carry each flex delta through the local Jacobian of the head warp."""
        for mesh in self.meshes:
            for fx in mesh.flexes:
                s = slice(fx.offset, fx.offset + 16 * fx.count)
                va = np.frombuffer(bytes(self.mdl[s]), VERTANIM).copy()
                va["delta"] = np.einsum("nij,nj->ni", jac[fx.verts], va["delta"].astype("f4"))
                self.mdl[s] = va.tobytes()

    def shorten_lids(self, close: float, open_: float, lower: float = 0.0):
        """Take off the part of each eyelid's movement that its resting place already includes. See `morph.lids`."""
        for mesh in self.meshes:
            for fx in mesh.flexes:
                k = {"close": lower if fx.name.startswith("lower") else close, "open": open_}.get(fx.lid, 0)
                if k:
                    s = slice(fx.offset, fx.offset + 16 * fx.count)
                    va = np.frombuffer(bytes(self.mdl[s]), VERTANIM).copy()
                    va["delta"] = va["delta"].astype("f4") * (1 - k)
                    self.mdl[s] = va.tobytes()

    def set_eyeball(self, eye: Eyeball, world, iris_scale=None, radius=None):
        org = (self.pose_to_bone[eye.bone] @ [*world, 1])[:3]
        struct.pack_into("<3f", self.mdl, eye.offset + 8, *org)
        if iris_scale:
            struct.pack_into("<f", self.mdl, eye.offset + 60, iris_scale)
        if radius:
            struct.pack_into("<f", self.mdl, eye.offset + 24, radius)
        eye.world, eye.org = np.asarray(world), org

    def _append_str(self, s: str) -> int:
        o = len(self.mdl)
        self.mdl += s.encode("latin1") + b"\0"
        return o

    def rename(self, name: str):
        b = name.encode("latin1")
        if len(b) > 63:
            raise ValueError("model name too long")
        self.mdl[12:76] = b.ljust(64, b"\0")

    def set_flag(self, flag: int):
        struct.pack_into("<i", self.mdl, 152, self._i(152) | flag)

    def set_material(self, index: int, name: str):
        o = self._tex_offsets[index]
        struct.pack_into("<i", self.mdl, o, self._append_str(name) - o)
        self.materials[index] = name

    def add_material_dir(self, path: str):
        """Put `path` first in the material search list."""
        dirs = [path] + self.cdmaterials
        offs = [self._append_str(s) for s in dirs]
        while len(self.mdl) % 4:
            self.mdl += b"\0"
        base = len(self.mdl)
        self.mdl += struct.pack(f"<{len(offs)}i", *offs)
        struct.pack_into("<ii", self.mdl, 212, len(offs), base)
        self.cdmaterials = dirs

    def _grow(self, data: bytes) -> int:
        while len(self.mdl) % 4:
            self.mdl += b"\0"
        o = len(self.mdl)
        self.mdl += data
        return o

    def _add_materials(self, names: list[str]) -> list[int]:
        """Append textures, returning their skin reference numbers (the same in every skin)."""
        old = [(self._str(o + self._i(o)), bytes(self.mdl[o + 4 : o + 64])) for o in self._tex_offsets]
        rows = old + [(n, bytes(60)) for n in names]
        strs = [self._append_str(n) for n, _ in rows]
        base = self._grow(b"".join(struct.pack("<i", 0) + rest for _, rest in rows))
        self._tex_offsets = [base + 64 * i for i in range(len(rows))]
        for o, s in zip(self._tex_offsets, strs):
            struct.pack_into("<i", self.mdl, o, s - o)
        struct.pack_into("<ii", self.mdl, 204, len(rows), base)
        nfam, nref = self.skins.shape
        new = np.tile(np.arange(len(old), len(rows), dtype="<i2"), (nfam, 1))
        self.skins = np.concatenate([self.skins, new], 1).astype("<i2")
        at = self._grow(self.skins.tobytes())
        struct.pack_into("<iii", self.mdl, 220, nref + len(names), nfam, at)
        self.materials += names
        return list(range(nref, nref + len(names)))

    def hide_mesh(self, index: int):
        """Stop drawing a mesh at every level of detail, leaving its vertices in place."""
        b, m, k = next(key for key, i in self._mesh_key.items() if i == index)
        i = lambda o: struct.unpack_from("<i", self.vtx, o)[0]
        bo = i(32) + 8 * b
        o = bo + i(bo + 4) + 8 * m
        for lod in range(i(o)):
            h = o + i(o + 4) + 12 * lod
            struct.pack_into("<i", self.vtx, h + i(h + 4) + 9 * k, 0)
        self.meshes[index].tris = np.zeros((0, 3), int)

    def add_bodypart(self, name: str, parts: list[Part]):
        """Append `parts` as one always-visible body part, drawn at every level of detail."""
        self.add_choices(name, [parts])

    def add_choices(self, name: str, choices: list[list[Part]]):
        """Append a body part with one or more alternatives. The game shows one of them at a time, the first unless told otherwise."""
        choices = [c for c in ([p for p in parts if len(p.tris)] for parts in choices) if c]
        if not choices:
            return
        flat = [p for parts in choices for p in parts]
        refs = iter(self._add_materials([p.material for p in flat]))
        nlods = struct.unpack_from("<i", self.vvd, 12)[0]
        first = at = len(self.verts)

        # MDL: body part -> models -> meshes. The models lie side by side, and offsets inside each record are relative to that record.
        nbp = self._i(232)
        d = bytearray(MODEL_SIZE * len(choices))
        for c, parts in enumerate(choices):
            o = MODEL_SIZE * c
            radius = float(max(np.linalg.norm(p.pos, axis=1).max() for p in parts))
            total = sum(len(p.pos) for p in parts)
            label = name if len(choices) == 1 else f"{name}_{c + 1}"
            struct.pack_into("<64sif9i", d, o, label.encode("latin1")[:63], 0, radius, len(parts), len(d) - o, total, at * 48, at * 16, 0, 0, 0, 0)
            off = 0
            for k, p in enumerate(parts):
                m, ref = len(d), next(refs)
                d += bytes(MESH_SIZE)
                struct.pack_into("<9i3f", d, m, ref, o - m, len(p.pos), off, 0, 0, 0, 0, len(self.meshes), *p.pos.mean(0))
                struct.pack_into("<8i", d, m + 52, *[len(p.pos)] * 8)
                self._mesh_key[nbp, c, k] = len(self.meshes)
                self.meshes.append(Mesh(label, ref, 0, at + off, len(p.pos), [], np.asarray(p.tris, int) + at + off))
                off += len(p.pos)
            at += total
        self._add_bodypart_record(name, bytes(d), len(choices))

        # Bones the original never skinned to at some detail level would otherwise not be posed.
        self._mark_bones({int(b) for p in flat for b in np.unique(p.bones[p.weights > 0])}, nlods)
        assert first == len(self.verts)
        self._add_vertices(flat, nlods)
        self._add_strips([[[self._strip_group(p, t) for t in _palettes(p, self._bones_per_strip)] for p in parts] for parts in choices], nlods)

    @property
    def _bones_per_strip(self):
        return struct.unpack_from("<H", self.vtx, 8)[0]

    def graft(self, name: str, src: "Mdl", keep: list[int], materials: list[str], place: np.ndarray, pos, normal, tangent):
        """Append another model's meshes with their flexes and eyes, driven by this model's own face controls.

        keep: mesh numbers in `src`; materials: a name for each. pos, normal, tangent: every vertex of `src` in
        this model's space. place: (n,3,3) rotation from `src`'s space to this one, for the flexes.
        """
        nlods = struct.unpack_from("<i", self.vvd, 12)[0]
        bones = src.match_bones(self)
        refs = self._add_materials(materials)
        face = src._match_flexes(self)
        first = len(self.verts)
        ids = [np.arange(src.meshes[i].start, src.meshes[i].start + src.meshes[i].count) for i in keep]
        total = sum(map(len, ids))
        nbp = self._i(232)

        # Pack everything into one block, then hang it off a new body part.
        eyes = src.eyeballs if any(src.meshes[i].materialtype == 1 for i in keep) else []
        size = MODEL_SIZE + EYEBALL_SIZE * len(eyes) + MESH_SIZE * len(keep)
        flexes = [[f for f in src.meshes[i].flexes if face(src._i(f.record)) is not None] for i in keep]
        at_flex = size
        size += FLEX_SIZE * sum(map(len, flexes))
        at_anim = size
        size += 16 * sum(f.count for fs in flexes for f in fs)
        d = bytearray(size)
        struct.pack_into("<64sif9i", d, 0, name.encode("latin1")[:63], 0, float(np.linalg.norm(pos, axis=1).max()), len(keep),
                         MODEL_SIZE + EYEBALL_SIZE * len(eyes), total, first * 48, first * 16, 0, 0, len(eyes), MODEL_SIZE)
        eye_names = []
        for i, e in enumerate(eyes):
            o = MODEL_SIZE + EYEBALL_SIZE * i
            d[o : o + EYEBALL_SIZE] = src.mdl[e.offset : e.offset + EYEBALL_SIZE]
            eye_names.append((o, src._str(e.offset + src._i(e.offset)) if src._i(e.offset) else "eyeball"))
            struct.pack_into("<i", d, o + 4, bones[e.bone])  # position is relative to the bone, so it carries over
            for k, n in ((68, 3), (80, 3), (116, 2)):
                old = struct.unpack_from(f"<{n}i", d, o + k)
                struct.pack_into(f"<{n}i", d, o + k, *[face(x) or 0 for x in old])
        off = 0
        for k, i in enumerate(keep):
            me = src.meshes[i]
            o = MODEL_SIZE + EYEBALL_SIZE * len(eyes) + MESH_SIZE * k
            struct.pack_into("<9i3f", d, o, refs[k], -o, me.count, off, len(flexes[k]), at_flex - o if flexes[k] else 0,
                             me.materialtype, src._mesh_param(i), len(self.meshes) + k, *pos[ids[k]].mean(0))
            struct.pack_into("<8i", d, o + 52, *[me.count] * 8)
            if me.materialtype == 1:
                struct.pack_into("<i", d, MODEL_SIZE + EYEBALL_SIZE * src._mesh_param(i) + 52, refs[k])
            for f in flexes[k]:
                d[at_flex : at_flex + FLEX_SIZE] = src.mdl[f.record : f.record + FLEX_SIZE]
                struct.pack_into("<i", d, at_flex, face(src._i(f.record)))
                struct.pack_into("<3i", d, at_flex + 20, f.count, at_anim - at_flex, (face(src._i(f.record + 28)) or 0) if f.partner else 0)
                va = np.frombuffer(bytes(src.mdl[f.offset : f.offset + 16 * f.count]), VERTANIM).copy()
                for key in ("delta", "ndelta"):
                    va[key] = np.einsum("nij,nj->ni", place[f.verts], va[key].astype("f4"))
                d[at_anim : at_anim + 16 * f.count] = va.tobytes()
                at_flex += FLEX_SIZE
                at_anim += 16 * f.count
            off += me.count
        model = self._add_bodypart_record(name, bytes(d))
        for o, n in eye_names:
            s = self._append_str(n)
            struct.pack_into("<i", self.mdl, model + o, s - (model + o))

        off = first
        for k, i in enumerate(keep):
            me = src.meshes[i]
            self._mesh_key[nbp, 0, k] = len(self.meshes)
            self.meshes.append(Mesh(name, refs[k], me.materialtype, off, me.count, [], me.tris - me.start + off))
            off += me.count
        every = np.concatenate(ids)
        new = src.verts[every].copy()
        new["pos"], new["normal"] = pos[every], normal[every]
        table = np.array(bones)
        use = np.arange(3) < new["nbones"][:, None]
        new["bone"] = np.where(use, table[np.where(use, new["bone"], 0)], 0)
        tan = np.c_[tangent[every], src.tangents[every, 3]].astype("<f4")
        self._mark_bones({int(b) for b in np.unique(new["bone"][use])}, nlods)
        self._append_vertices(new, tan, nlods)
        self._add_strips([[src._strips(i, bones) for i in keep]], nlods, [src._strip_flags(i) for i in keep])

    def match_bones(self, other: "Mdl") -> list[int]:
        """For each of our bones, the same bone in `other`, or its nearest ancestor there."""
        ids = {n: i for i, n in enumerate(other.bone_names)}
        out = []
        for b in range(len(self.bone_names)):
            while self.bone_names[b] not in ids and self.bone_parent[b] >= 0:
                b = self.bone_parent[b]
            out.append(ids.get(self.bone_names[b], 0))
        return out

    def _match_flexes(self, other: "Mdl"):
        """Number of the same facial movement in `other`, given ours. Names can repeat, so count them."""
        def keys(names):
            return [(n, names[:i].count(n)) for i, n in enumerate(names)]

        there = {k: i for i, k in enumerate(keys(other.flexdescs))}
        table = [there.get(k) for k in keys(self.flexdescs)]
        return lambda i: table[i] if 0 <= i < len(table) else None

    def _mesh_param(self, index):
        b, m, k = next(key for key, i in self._mesh_key.items() if i == index)
        bo = self._i(236) + 16 * b
        o = bo + self._i(bo + 12) + m * MODEL_SIZE
        return self._i(o + self._i(o + 76) + k * MESH_SIZE + 28)

    def _vtx_mesh(self, index):
        """Offset of a mesh's header at the finest detail level."""
        b, m, k = next(key for key, i in self._mesh_key.items() if i == index)
        i = lambda o: struct.unpack_from("<i", self.vtx, o)[0]
        o = i(32) + 8 * b
        o += i(o + 4) + 8 * m
        o += i(o + 4)
        return o + i(o + 4) + 9 * k

    def _strip_flags(self, index):
        return self.vtx[self._vtx_mesh(index) + 8]

    def _strips(self, index, bones):
        """A mesh's strip groups, copied for use in a model whose bones are numbered differently."""
        d = self.vtx
        h = self._vtx_mesh(index)
        n, o = struct.unpack_from("<2i", d, h)
        out = []
        for g in range(n):
            q = h + o + 25 * g
            nv, vo, ni, io, ns, so = struct.unpack_from("<6i", d, q)
            flags = d[q + 24]
            vb = bytearray(d[q + vo : q + vo + 9 * nv])
            if not flags & 2:  # skinned on the CPU: vertices name bones directly
                for j in range(nv):
                    for k in range(min(vb[9 * j + 3], 3)):
                        vb[9 * j + 6 + k] = bones[vb[9 * j + 6 + k]]
            strips = []
            for s in range(ns):
                r = q + so + 27 * s
                f = struct.unpack_from("<4ihB2i", d, r)
                ch = [struct.unpack_from("<2i", d, r + f[7] + 8 * j) for j in range(f[6])]
                strips.append((f[:6], [(hw, bones[b] if 0 <= b < len(bones) else b) for hw, b in ch]))
            out.append((bytes(vb), bytes(d[q + io : q + io + 2 * ni]), ni, nv, strips, flags))
        return out

    def _mark_bones(self, used, nlods):
        for b in list(used):
            while (b := self.bone_parent[b]) >= 0:
                used.add(b)
        for b in used:
            o = self._i(160) + b * BONE_SIZE + 160
            struct.pack_into("<i", self.mdl, o, self._i(o) | sum(0x400 << n for n in range(nlods)))

    def _add_bodypart_record(self, name, models: bytes, count=1) -> int:
        """Store packed models and list them as a new body part. Returns the offset of the first."""
        nbp, bpo = self._i(232, 2)
        recs = [(self._str(bpo + 16 * i + self._i(bpo + 16 * i)), *self._i(bpo + 16 * i + 4, 2),
                 bpo + 16 * i + self._i(bpo + 16 * i + 12)) for i in range(nbp)]
        strs = [self._append_str(r[0]) for r in recs] + [self._append_str(name)]
        at = self._grow(models)
        recs.append((name, count, recs[-1][1] * recs[-1][2], at))
        table = self._grow(bytes(16 * len(recs)))
        for i, (_, n, b, m) in enumerate(recs):
            o = table + 16 * i
            struct.pack_into("<4i", self.mdl, o, strs[i] - o, n, b, m - o)
        struct.pack_into("<ii", self.mdl, 232, len(recs), table)
        return at

    def _add_vertices(self, parts, nlods):
        new = np.zeros(sum(len(p.pos) for p in parts), VERTEX)
        tan, o = np.zeros((len(new), 4), "<f4"), 0
        for p in parts:
            s = slice(o, o + len(p.pos))
            order = np.argsort(-p.weights, 1, kind="stable")
            w = np.take_along_axis(p.weights, order, 1).astype("f4")
            new["weight"][s], new["bone"][s] = w / w.sum(1, keepdims=True), np.take_along_axis(p.bones, order, 1)
            new["nbones"][s] = np.maximum((w > 0).sum(1), 1)
            new["pos"][s], new["normal"][s], new["uv"][s] = p.pos, p.normal, p.uv
            tan[s] = tangents(p.pos, p.normal, p.uv, p.tris)
            o += len(p.pos)
        self._append_vertices(new, tan, nlods)

    def _append_vertices(self, new, tan, nlods):
        v = self.vvd
        head = list(struct.unpack_from("<16i", v, 0))
        raw = bytes(v[self._v_o : self._v_o + 48 * self._nfile])
        rawt = bytes(v[self._t_o : self._t_o + 16 * self._nfile]) if self._t_o else None
        fix = bytes(v[head[13] : head[13] + 12 * head[12]]) if head[12] else b""
        if not fix and nlods > 1:  # vertices are stored coarsest level first; say so before adding more
            ends = [*head[4 : 4 + nlods], 0]
            fix = np.array([(i, ends[i + 1], ends[i] - ends[i + 1]) for i in range(nlods - 1, -1, -1)
                            if ends[i] > ends[i + 1]], FIXUP).tobytes()
            head[12] = len(fix) // 12
        if fix:  # listed under the coarsest level, so every level loads it
            fix += np.array([(nlods - 1, self._nfile, len(new))], FIXUP).tobytes()
            head[12] += 1
        head[4:12] = [n + len(new) if n or i < nlods else 0 for i, n in enumerate(head[4:12])]
        head[13] = 64 if fix else head[13]
        pad = lambda b: b + b"\0" * (-len(b) % 16)
        body = pad(bytes(64) + fix)
        head[14] = self._v_o = len(body)
        body = pad(body + raw + new.tobytes())
        if rawt is not None:
            head[15] = self._t_o = len(body)
            body += rawt + tan.tobytes()
            self.tangents = np.concatenate([self.tangents, tan])
        self.vvd = bytearray(body)
        struct.pack_into("<16i", self.vvd, 0, *head)
        self._file_index = np.concatenate([self._file_index, self._nfile + np.arange(len(new))])
        self._nfile += len(new)
        self.verts = np.concatenate([self.verts, new])

    def _add_strips(self, choices, nlods, flags=None):
        """choices: for each alternative of a new body part, and for each of its meshes, a list of
        (vertices, indices, index count, vertex count, strips, flags)."""
        d = self.vtx
        nbp, bpo = struct.unpack_from("<2i", d, 28)
        old = [(n, bpo + 8 * i + o) for i in range(nbp) for n, o in [struct.unpack_from("<2i", d, bpo + 8 * i)]]
        o = old[0][1]
        lods = o + struct.unpack_from("<i", d, o + 4)[0]
        switch = [struct.unpack_from("<f", d, lods + 12 * i + 8)[0] for i in range(nlods)]

        table = len(d)
        models = table + 8 * (nbp + 1)
        d += bytes(8 * (nbp + 1) + 8 * len(choices))
        for i, (n, at) in enumerate([*old, (len(choices), models)]):
            struct.pack_into("<2i", d, table + 8 * i, n, at - (table + 8 * i))
        struct.pack_into("<2i", d, 28, nbp + 1, table)
        for c, groups in enumerate(choices):
            lod = len(d)
            struct.pack_into("<2i", d, models + 8 * c, nlods, lod - (models + 8 * c))
            meshes = lod + 12 * nlods
            for i in range(nlods):  # every level shares the same strips
                d += struct.pack("<2if", len(groups), meshes - (lod + 12 * i), switch[i])
            d += bytes(9 * len(groups))
            for k, gs in enumerate(groups):
                self._add_strip_groups(meshes + 9 * k, gs, flags[k] if flags else 0)

    def _add_strip_groups(self, header, groups, flags):
        d, at = self.vtx, len(self.vtx)
        struct.pack_into("<2iB", d, header, len(groups), at - header, flags)
        d += bytes(25 * len(groups))
        for j, (vb, ib, nidx, nv, strips, gf) in enumerate(groups):
            g = at + 25 * j
            v_o = len(d)
            d += vb
            i_o = len(d)
            d += ib
            s_o = len(d)
            d += bytes(27 * len(strips))
            for n, (f, changes) in enumerate(strips):
                r = s_o + 27 * n
                struct.pack_into("<4ihB2i", d, r, *f, len(changes), len(d) - r)
                for hw, b in changes:
                    d += struct.pack("<2i", hw, b)
            struct.pack_into("<6iB", d, g, nv, v_o - g, nidx, i_o - g, len(strips), s_o - g, gf)

    def piece(self, index: int, other: "Mdl", material: str, pos, normal) -> Part:
        """One of our meshes as a part to append to `other`. pos, normal: every vertex of ours, already in its space."""
        me = self.meshes[index]
        v = self.verts[me.start : me.start + me.count]
        use = np.arange(3) < v["nbones"][:, None]
        bones = np.where(use, np.array(self.match_bones(other))[np.where(use, v["bone"], 0)], 0)
        r = slice(me.start, me.start + me.count)
        return Part(material, pos[r], normal[r], v["uv"].astype(float), me.tris - me.start, bones, np.where(use, v["weight"], 0).astype(float))

    @staticmethod
    def _strip_group(p: Part, tris):
        used, inv = np.unique(tris, return_inverse=True)
        b, w = p.bones[used], p.weights[used]
        order = np.argsort(-w, 1, kind="stable")
        b, w = np.take_along_axis(b, order, 1), np.take_along_axis(w, order, 1)
        bones = sorted({int(x) for x in b[w > 0]})
        slot = np.zeros(256, int)
        slot[bones] = np.arange(len(bones))
        out = np.zeros(len(used), [("wi", "u1", 3), ("n", "u1"), ("id", "<u2"), ("bone", "u1", 3)])
        out["wi"], out["n"], out["id"] = [0, 1, 2], np.maximum((w > 0).sum(1), 1), used
        out["bone"] = np.where(w > 0, slot[b], 0)
        idx = inv.reshape(-1, 3)[:, ::-1].astype("<u2")  # Source winds clockwise
        strip = (idx.size, 0, len(used), 0, int(out["n"].max()), 1)  # one triangle list
        return out.tobytes(), idx.tobytes(), idx.size, len(used), [(strip, list(enumerate(bones)))], 2  # hardware skinned

    def finish(self) -> tuple[bytes, bytes]:
        while len(self.mdl) % 4:
            self.mdl += b"\0"
        struct.pack_into("<i", self.mdl, 76, len(self.mdl))
        return bytes(self.mdl), bytes(self.vvd)


def tangents(pos, normal, uv, tris):
    """Per-vertex tangent (xyz) and handedness (w), as studiomdl stores them."""
    p, u = np.asarray(pos, float)[tris], np.asarray(uv, float)[tris]
    e1, e2, d1, d2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], u[:, 1] - u[:, 0], u[:, 2] - u[:, 0]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    det = np.where(np.abs(det) < 1e-12, 1e-12, det)[:, None]
    s = (e1 * d2[:, 1:] - e2 * d1[:, 1:]) / det
    t = (e2 * d1[:, :1] - e1 * d2[:, :1]) / det
    S, T = np.zeros((len(pos), 3)), np.zeros((len(pos), 3))
    for k in range(3):
        np.add.at(S, tris[:, k], s)
        np.add.at(T, tris[:, k], t)
    n = np.asarray(normal, float)
    S -= (S * n).sum(1, keepdims=True) * n
    ln = np.linalg.norm(S, axis=1, keepdims=True)
    S = np.where(ln > 1e-9, S / np.maximum(ln, 1e-9), [1.0, 0, 0])
    return np.c_[S, np.where((np.cross(n, S) * T).sum(1) < 0, -1.0, 1.0)].astype("<f4")


def _palettes(p: Part, limit):
    """Split triangles into batches that each touch at most `limit` bones and 65,000 vertices."""
    bones = [frozenset(int(b) for v in t for b, w in zip(p.bones[v], p.weights[v]) if w > 0) for t in p.tris]
    out = []  # (bones, triangle ids)
    for i, b in enumerate(bones):
        for g in out:
            if len(g[0] | b) <= limit and len(g[1]) < 20000:
                g[0].update(b)
                g[1].append(i)
                break
        else:
            out.append((set(b), [i]))
    return [np.asarray(p.tris)[g[1]] for g in out]


def load(content, path: str, plain=False) -> Mdl:
    base = path[:-4] if path.endswith(".mdl") else path
    return Mdl(content.read(base + ".mdl"), content.read(base + ".vvd"), content.read(base + ".dx90.vtx"), plain)
