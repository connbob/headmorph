"""Half-Life 2 heads used as the base mesh, read from the user's own Steam install."""
from __future__ import annotations

import hashlib
import io
import re
import threading
from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np

from . import fit, geometry, landmarks, paths
from .source import mdl, vpk, vtf

UNIT = 2.54  # cm per Source unit
_lock = threading.RLock()
SHIPPED = paths.DATA / "bases.npz"  # measured by tools/make_bases.py, so most people never wait for it

LABELS = {
    "male_01": "Male 01", "male_02": "Male 02", "male_03": "Male 03", "male_04": "Male 04", "male_05": "Male 05",
    "male_06": "Male 06", "male_07": "Male 07", "male_08": "Male 08", "male_09": "Male 09",
    "female_01": "Female 01", "female_02": "Female 02", "female_03": "Female 03", "female_04": "Female 04",
    "female_06": "Female 06", "female_07": "Female 07",
    "alyx": "Alyx", "mossman": "Mossman", "barney": "Barney", "breen": "Breen", "eli": "Eli", "gman": "G-Man",
    "kleiner": "Kleiner", "magnusson": "Magnusson", "monk": "Father Grigori", "odessa": "Odessa Cubbage",
    "cohrt": "Cohrt",
}
_PATHS = {"female_07": "models/humans/group01/female_07", "gman": "models/player/gman_high", "cohrt": "models/player/hostage/hostage_04"}
# Other characters in the game who can only lend their hair.
LENDERS = {"chell": "models/player/p2_chell", "hostage_01": "models/player/hostage/hostage_01", "hostage_02": "models/player/hostage/hostage_02",
           "hostage_03": "models/player/hostage/hostage_03"}
_PATHS |= LENDERS
FEMALE = {"alyx", "mossman"}
# Hair, hats and glasses modelled as separate pieces, which can be left out.
_WORN = {"hair": ("hairbits", "_hair"), "hat": ("hat",), "glasses": ("glass",)}


def model_path(key: str) -> str:
    if key.startswith("addon:"):
        return key.replace(":", "/")
    if is_citizen(key) and key not in _PATHS:
        return f"models/player/group01/{key}"
    return _PATHS.get(key, f"models/player/{key}")


def is_citizen(key: str) -> bool:
    return key.startswith(("male_", "female_"))


def is_female(key: str) -> bool:
    if key.startswith("addon:"):
        from . import addon_parts

        return bool(addon_parts.find(key[6:]).get("female"))
    return key.startswith("female_") or key in FEMALE


def where(path: str):
    """(files, path there) of a model. "addon/<id>" is one found by `addon_parts`."""
    if path.startswith("addon/"):
        from . import addon_parts

        return addon_parts.source(path[6:])
    return vpk.find_content(), path


def exists(path: str) -> bool:
    try:
        content, real = where(path)
    except LookupError:
        return False
    return content.has(real + ".mdl")


def to_face(p, origin):
    """Source model space (faces -Y, Z up) -> face space (cm, +Z forward, Y up)."""
    q = (np.asarray(p, float) - origin) * UNIT
    return np.stack([q[..., 0], q[..., 2], -q[..., 1]], -1)


def from_face(p, origin):
    p = np.asarray(p, float)
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1) / UNIT + origin


@dataclass
class Base:
    key: str
    path: str
    mdl: mdl.Mdl
    origin: np.ndarray  # eye midpoint, model space
    pos: np.ndarray  # face space
    normal: np.ndarray
    weld: np.ndarray  # coincident-vertex ids
    face_mesh: int  # index into mdl.meshes
    textures: dict[int, np.ndarray]  # mesh index -> float RGB(A)
    lms: np.ndarray = None  # landmarks on this mesh
    fitted: np.ndarray = None  # what the photo pipeline makes of this head
    tag: str = ""  # identifies the exact game file and method behind the two above
    content: object = None  # where its materials are, if not the game

    @property
    def face(self):
        return self.mdl.meshes[self.face_mesh]

    def material(self, mesh):
        return self.mdl.materials[self.mdl.skins[0][mesh.material]]

    def see_through(self, i) -> bool:
        """Does the game cut holes in this mesh using its texture's alpha?"""
        return bool(re.search(r'^\s*"?\$(alphatest|translucent)"?\s+"?1', self.vmt(i), re.I | re.M))

    @property
    def files(self):
        return self.content or vpk.find_content()

    def vmt(self, i) -> str:
        """The material description of a mesh, or nothing if there is none."""
        p = find_texture(self.files, self.mdl, self.material(self.mdl.meshes[i]), ".vmt")
        return material_text(self.files, p) if p else ""

    @cached_property
    def kinds(self) -> list[str]:
        """What each mesh is: face, eye, mouth, hair, hat, glasses or body. In addons also detail, for lashes and other small things on a face."""
        on_head = self.mdl.bone_mask("Head1")
        if self.path.startswith("addon/"):
            from . import addon_parts

            share = [float(on_head[me.start : me.start + me.count].mean()) if me.count else 0 for me in self.mdl.meshes]
            # Some soldiers are all one piece, which is then their clothes rather than a face.
            return [addon_parts.kind_of(self.material(me), "face" if i == self.face_mesh and share[i] > 0.4 else "eye" if me.materialtype == 1 else None, share[i])
                    for i, me in enumerate(self.mdl.meshes)]
        out = []
        for i, me in enumerate(self.mdl.meshes):
            name = self.material(me).lower()
            worn = next((k for k, words in _WORN.items() if any(name.endswith(w) or name.startswith(w) for w in words)), None)
            if i == self.face_mesh:
                out.append("face")
            elif me.materialtype == 1:
                out.append("eye")
            elif any(w in name for w in ("mouth", "teeth", "tongue")):
                out.append("mouth")
            elif worn and on_head[me.start : me.start + me.count].mean() > 0.3:
                out.append(worn)
            else:
                out.append("body")
        return out


def material_text(content, path) -> str:
    """A .vmt as text. One that only changes a few things about another is filled in from that."""
    text = content.read(path).decode("latin1")
    if re.match(r'\s*"?patch"?\s*\{', text, re.I) and (inc := re.search(r'"?include"?\s+"([^"]+)"', text, re.I)):
        try:
            whole = content.read(inc[1].lower().replace("\\", "/")).decode("latin1")
        except (FileNotFoundError, KeyError):
            return text
        for k, v in re.findall(r'"?(\$\w+)"?\s+"([^"]*)"', text):
            whole, n = re.subn(rf'("?{re.escape(k)}"?\s+)("[^"]*"|\S+)', lambda m: f'{m[1]}"{v}"', whole, count=1, flags=re.I)
            if not n:
                whole = whole.replace("{", f'{{\n\t"{k}" "{v}"', 1)
        return whole
    return text


def find_texture(content, m, name, ext=".vtf"):
    for cd in m.cdmaterials + [""]:
        p = f"materials/{cd}{name}".replace("\\", "/").replace("//", "/").lower()
        if ext == ".vmt" and content.has(p + ".vmt"):
            return p + ".vmt"
        if ext == ".vtf":
            if content.has(p + ".vmt"):
                t = re.search(r'"?\$basetexture"?\s+"?([^"\s]+)', material_text(content, p + ".vmt"), re.I)
                if t:
                    q = "materials/" + t[1].replace("\\", "/").lower().removesuffix(".vtf") + ".vtf"
                    if content.has(q):
                        return q
            if content.has(p + ".vtf"):
                return p + ".vtf"
    return None


def load_model(path: str, key: str) -> Base:
    content, real = where(path)
    ours = path.startswith("addon/")  # made by someone else, so less can be taken for granted
    m = mdl.load(content, real, plain=ours)
    if len(m.eyeballs) == 2:
        origin = np.mean([e.world for e in m.eyeballs], 0)
    elif ours:  # a body whose head won't be used
        ref = load_model(model_path("female_04" if is_female(f"addon:{path[6:]}") else "male_07"), "")
        at = lambda x: x.bone_to_pose[x.bone_names.index("ValveBiped.Bip01_Head1")][:3, 3]
        origin = ref.origin + at(m) - at(ref.mdl)
    else:
        raise ValueError(f"{path} has no eyes to align to")
    pos = to_face(m.verts["pos"], origin)
    _, weld = np.unique(np.round(m.verts["pos"], 3), axis=0, return_inverse=True)
    n = m.verts["normal"].astype(float)
    normal = np.stack([n[:, 0], n[:, 2], -n[:, 1]], 1)
    tex = {}
    face = None
    for i, me in enumerate(m.meshes):
        name = m.materials[m.skins[0][me.material]]
        if "facemap" in name.lower() or (face is None and "face" in name.lower()):
            face = i
        p = find_texture(content, m, name)
        if p:
            try:
                im = vtf.read(content.read(p))
            except ValueError:
                if not ours:
                    raise
                continue
            if ours and max(im.size) > 2048:
                im = vtf.resize(im, tuple(max(x * 2048 // max(im.size), 1) for x in im.size))
            tex[i] = np.asarray(im, np.float32) / 255
    if face is None:  # fall back to whichever mesh carries the most flexes
        head = m.bone_mask("Head1")
        face = max(range(len(m.meshes)), key=lambda i: (len(m.meshes[i].flexes), head[m.meshes[i].start : m.meshes[i].start + m.meshes[i].count].sum()))
    if ours:
        for i in {face, *(i for i, me in enumerate(m.meshes) if me.materialtype == 1)} - set(tex):
            tex[i] = np.full((64, 64, 4), 0.85 if m.meshes[i].materialtype == 1 else 0.5, np.float32)
    return Base(key, path, m, origin, pos, normal, weld.ravel(), face, tex, content=content if ours else None)


def available() -> list[str]:
    c = vpk.find_content()
    return [k for k in LABELS if c.has(model_path(k) + ".mdl")]


def lenders() -> list[str]:
    """Every head hair can be borrowed from."""
    c = vpk.find_content()
    return available() + [k for k in LENDERS if c.has(model_path(k) + ".mdl")]


def render_parts(b: Base, pos=None, normal=None, skip=()):
    pos = b.pos if pos is None else pos
    normal = b.normal if normal is None else normal
    uv = b.mdl.verts["uv"]
    grey = np.full((2, 2, 3), 0.5, np.float32)
    parts = [(pos, me.tris, uv, b.textures[i][..., :3] if i in b.textures else grey)
             for i, me in enumerate(b.mdl.meshes) if len(me.tris) and b.kinds[i] not in skip]
    return parts, [normal] * len(parts)


@lru_cache(maxsize=1)
def _shipped() -> dict[str, np.ndarray]:
    return dict(np.load(SHIPPED)) if SHIPPED.exists() else {}


def measure(b: Base) -> None:
    """Find the face's landmarks by looking at it from several sides."""
    parts, normals = render_parts(b, skip=("glasses",))  # frames hide the eyes from the detector
    b.lms, views = geometry.surface_landmarks(parts, normals, np.array([0, -3.0, 0]), landmarks.detect)
    b.fitted = fit.fit([fit.View(l, s) for l, s, _ in views]).neutral


@lru_cache(maxsize=36)
def load(key: str) -> Base:
    ours = key.startswith("addon:")
    if key not in LABELS and key not in LENDERS and not ours:
        raise KeyError(key)
    with _lock:
        try:
            b = load_model(model_path(key), key)
            if ours and len(b.mdl.eyeballs) != 2:
                raise ValueError
            remember(b, key.replace(":", "_"))
        except (ValueError, RuntimeError, IndexError, FileNotFoundError) as e:
            if not ours:
                raise
            raise LookupError("That head could not be read. Some addons are made in a way headmorph can't reshape.") from e
        return b


# Across the lips from corner to corner, one row above another.
_LIP_ROWS = [[185, 40, 39, 37, 0, 267, 269, 270, 409], [184, 74, 73, 72, 11, 302, 303, 304, 408], [183, 42, 41, 38, 12, 268, 271, 272, 407],
             [191, 80, 81, 82, 13, 312, 311, 310, 415], [95, 88, 178, 87, 14, 317, 402, 318, 324], [96, 89, 179, 86, 15, 316, 403, 319, 325],
             [77, 90, 180, 85, 16, 315, 404, 320, 307], [146, 91, 181, 84, 17, 314, 405, 321, 375]]


def _mend(L):
    """Landmarks between the lips can be measured through the gap, on the back of the mouth. Bring those forward again."""
    L = L.copy()
    for row in _LIP_ROWS:
        ids = [61, *row, 291]
        z, k = L[ids, 2], np.arange(len(ids))
        # What the others say, and the same place on the other side of the mouth.
        around = np.array([np.median(np.r_[z[max(i - 2, 0) : i], z[i + 1 : i + 3], z[::-1][i]]) for i in k])
        bad = (np.abs(z - around) > 0.6) & (k > 0) & (k < len(k) - 1)
        if bad.any() and (~bad).sum() > 5:
            L[ids, 2] = np.where(bad, np.interp(k, k[~bad], z[~bad]), z)
    return L


def remember(b: Base, key: str) -> None:
    """`measure`, or what it found the last time this very model was measured. key: a name for the file to keep that in."""
    tag = hashlib.sha1(b"6" + bytes(b.mdl.vvd) + fit.DATA.read_bytes()[:4096]).hexdigest()[:12]
    f = paths.CACHE / f"{key}_{tag}.npz"
    shipped = _shipped()
    if f"{key}_{tag}" in shipped:
        b.lms, b.fitted = shipped[f"{key}_{tag}"].astype(float)
    elif f.exists():
        d = np.load(f)
        b.lms, b.fitted = d["lms"], d["fitted"]
    else:  # a version of the game we haven't measured
        measure(b)
        out = io.BytesIO()
        np.savez(out, lms=b.lms, fitted=b.fitted)
        paths.write(f, out.getvalue())
    b.lms = _mend(b.lms)
    b.tag = tag
