"""Put a finished head on any body, and any outfit on any player.

Every HL2 person shares bone names, so a head can move between them: each vertex keeps its place
relative to its own bones, and the neck is eased to the width and length the new collar expects.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np

from . import base as base_mod
from . import morph, wear
from .base import Base, from_face, to_face
from .source import vpk

OUTFITS = {"group01": "Citizen", "group02": "Refugee", "group03": "Rebel", "group03m": "Medic"}
BODIES = {"auto": "Same as the head", "male": "Male citizen", "female": "Female citizen", "alyx": "Alyx",
          "mossman": "Mossman", "barney": "Barney", "breen": "Breen", "eli": "Eli", "gman": "G-Man", "kleiner": "Kleiner",
          "magnusson": "Magnusson", "monk": "Father Grigori", "odessa": "Odessa Cubbage", "cohrt": "Cohrt"}
HEAD_BONE = "ValveBiped.Bip01_Head1"
_USUAL = {False: ("male_07", "male_08"), True: ("female_04", "female_01")}
_ROOT = {"player": "models/player", "npc": "models/humans"}


@dataclass
class Look:
    """Which game files make up one exported model."""

    frame: str  # the model that receives everything: skeleton, animation, physics
    clothes: str | None = None  # another model to take the outfit from
    own: bool = False  # the frame already wears this head


def available() -> dict[str, str]:
    c = vpk.find_content()
    return {k: v for k, v in BODIES.items() if k in ("auto", "male", "female") or c.has(base_mod.model_path(k) + ".mdl")}


def choose(key: str, body="auto", outfit="group01", kind="player") -> Look | None:
    """Pick game models for head `key`. `kind` is player or npc."""
    has = base_mod.exists
    if body == "auto":
        body = ("female" if base_mod.is_female(key) else "male") if base_mod.is_citizen(key) else key
    if body not in ("male", "female"):  # someone in particular, from the game or an addon
        path = base_mod.model_path(body)
        if kind == "player":
            return Look(path, None, body == key) if has(path) else None
        # Story characters have no citizen animations, so their NPC borrows a citizen's skeleton.
        frame = next((p for k in _USUAL[base_mod.is_female(body)] if has(p := f"{_ROOT['npc']}/group01/{k}")), None)
        return Look(frame, path) if frame else None
    female = body == "female"
    same = base_mod.is_citizen(key) and base_mod.is_female(key) == female
    names = ([key] if same else []) + list(_USUAL[female])
    for k in names:
        if has(p := f"{_ROOT[kind]}/{outfit}/{k}"):
            return Look(p, None, k == key)
    # Some outfits were only made for the other kind of model, so put those clothes on this skeleton.
    other = "npc" if kind == "player" else "player"
    clothes = next((p for k in names if has(p := f"{_ROOT[other]}/{outfit}/{k}")), None)
    frame = next((k for k in names if has(f"{_ROOT[kind]}/group01/{k}")), None)
    return Look(f"{_ROOT[kind]}/group01/{frame}", clothes, frame == key) if frame else None


@lru_cache(maxsize=16)
def stock(path: str) -> Base:
    """A game model as shipped. Shared, so never modify it."""
    return base_mod.load_model(path, path.rsplit("/", 1)[1])


@lru_cache(maxsize=4)
def _bare_throated(path: str) -> Base:
    b = base_mod.load_model(path, path.rsplit("/", 1)[1])
    slim(b)
    return b


_OWN_NECK = ("alyx", "eli")  # bodies that keep a neck of their own, made for one head only


def _hollow(src: Base, collar: Base) -> bool:
    return collar.path.endswith(_OWN_NECK) and src.path != collar.path  # see `slim`


def _neck_piece(b: Base) -> np.ndarray:
    """Vertices of the neck that belongs to the body rather than the head."""
    skin = [b.mdl.meshes[i].tris for i in body_meshes(b) if "skin" in b.material(b.mdl.meshes[i]).lower()]
    if skin:
        return np.unique(np.concatenate(skin))
    # On the same surface as the clothes: the part that turns with the head.
    ids = np.unique(np.concatenate([b.mdl.meshes[i].tris.ravel() for i in body_meshes(b)]))
    return ids[b.mdl.bone_mask("Neck1", "Head1")[ids] > 0.5]


def slim(b: Base) -> None:
    """Alyx's body has a throat cut to fit her own jaw and nothing behind it, and Eli's the back of his neck. For any other head,
    sink the top of it into the neck that `_sleeve` puts there."""
    if not b.path.endswith(_OWN_NECK):
        return
    ids = _neck_piece(b)
    p = b.mdl.verts["pos"].copy()
    x, y, z = b.mdl.bone_to_pose[b.mdl.bone_names.index("ValveBiped.Bip01_Neck1")][:3, 3]
    ids = ids[(p[ids, 2] > z - 1.5) & (np.abs(p[ids, 0]) < 4)]
    axis = np.array([x, y - 0.9])
    k = morph.smoothstep(z - 1.4, z - 0.2, p[ids, 2])
    d = p[ids, :2] - axis
    r = np.hypot(d[:, 0], d[:, 1])
    p[ids, :2] = axis + d * (1 + (np.minimum(1, 1.2 / np.maximum(r, 1e-6)) - 1) * k)[:, None]
    p[ids, 2] = np.minimum(p[ids, 2], z + 0.8)
    b.mdl.set_vertices(p, b.mdl.verts["normal"])


def pose(src, dst, pos):
    """Move vertices of model `src` into `dst`'s bind pose. Returns positions, (n,3,3) rotations."""
    table = src.match_bones(dst)
    M = np.array([dst.bone_to_pose[t] @ src.pose_to_bone[b] for b, t in enumerate(table)])
    # A bone the other skeleton lacks follows its parent, keeping its own place relative to it.
    for b, t in enumerate(table):
        p = b
        while src.bone_names[p] != dst.bone_names[t] and src.bone_parent[p] >= 0:
            p = src.bone_parent[p]
        M[b] = dst.bone_to_pose[t] @ src.pose_to_bone[p]
    v = src.verts
    use = np.arange(3) < v["nbones"][:, None]
    w = np.where(use, v["weight"], 0)
    A = np.einsum("nk,nkij->nij", w / np.maximum(w.sum(1, keepdims=True), 1e-6), M[np.where(use, v["bone"], 0)])
    return np.einsum("nij,nj->ni", A[:, :3, :3], pos) + A[:, :3, 3], A[:, :3, :3]


def head_shift(src, dst) -> np.ndarray:
    """4x4 carrying things fixed to the head from `src`'s bind pose to `dst`'s."""
    return dst.bone_to_pose[dst.bone_names.index(HEAD_BONE)] @ src.pose_to_bone[src.bone_names.index(HEAD_BONE)]


def _profile(pos, ids, chin, axis):
    """Neck outline: radius and lowest point by angle around `axis` (model space)."""
    p = pos[ids]
    p = p[p[:, 2] < chin]
    d = p[:, :2] - axis
    return np.arctan2(d[:, 0], -d[:, 1]), np.hypot(d[:, 0], d[:, 1]), p[:, 2]


def _lowest(a, z, at, width=0.35):
    """Lowest neck height near each angle, smoothed."""
    q = np.linspace(-np.pi, np.pi, 33)
    gap = np.abs((a[None] - q[:, None] + np.pi) % (2 * np.pi) - np.pi)
    low = np.array([z[g < width].min() if (g < width).any() else z.min() for g in gap])
    return np.interp(at, q, low)


def ease_neck(pos, src: Base, dst: Base, collar: Base, chin):
    """Reshape the lower neck to meet the new collar. pos: src's vertices, posed for dst."""
    from scipy.spatial import cKDTree

    bone = dst.mdl.bone_to_pose[dst.mdl.bone_names.index("ValveBiped.Bip01_Neck1")][:3, 3]
    axis = np.array([bone[0], bone[1] - 0.6])
    mine, theirs = np.unique(src.face.tris), _neck_skin(collar)
    a1, r1, z1 = _profile(pos, mine, chin, axis)
    a2, r2, z2 = _profile(pose(collar.mdl, dst.mdl, collar.mdl.verts["pos"].astype(float))[0], theirs, chin, axis)
    out = pos.copy()
    if len(a1) >= 12 and len(a2) >= 12:
        ids = mine[pos[mine, 2] < chin]
        p = pos[ids]
        d = p[:, :2] - axis
        ang, r = np.arctan2(d[:, 0], -d[:, 1]), np.hypot(d[:, 0], d[:, 1])
        low, want = _lowest(a1, z1, ang), _lowest(a2, z2, ang)
        k = np.clip((chin - p[:, 2]) / np.maximum(chin - np.maximum(low, want), 0.3), 0, 1)  # 0 under the chin, 1 at the collar
        z = p[:, 2] + np.minimum(want - low, 0) * k**1.5
        tree = cKDTree(np.c_[np.r_[a2, a2 - 2 * np.pi, a2 + 2 * np.pi] * 2, np.tile(z2, 3)])
        dist, i = tree.query(np.c_[ang * 2, np.maximum(z, want)], k=4)
        w = 1 / np.maximum(dist, 0.05)
        target = (w * r2[i % len(r2)]).sum(1) / w.sum(1)
        t = morph.smoothstep(0.35, 0.95, k)
        r_new = r + np.clip(target - r, -1.2, 1.2) * t
        out[ids] = np.c_[axis + d * (r_new / np.maximum(r, 1e-6))[:, None], z]
    cloth = _cloth(dst, collar, axis)
    ids = mine[out[mine, 2] < chin + 1.5]
    ids = ids[np.hypot(*(out[ids, :2] - axis).T) < 4.2]
    bare_neck = any("skin" in collar.material(collar.mdl.meshes[i]).lower() for i in body_meshes(collar))
    most = np.where(out[ids, 2] < chin - 0.2, 4.0, 1.6) if bare_neck else 1.6
    out[ids] = _inside(out[ids], cloth, axis, 0.9 if bare_neck else 0.6, most)  # high collars and turtlenecks go over the skin
    if not bare_neck:
        out[mine] = _tucked(out[mine], cloth, axis, chin)
    if bare_neck and not _hollow(src, collar):  # tuck in a little more, as this body brings a neck of its own
        k = 1 - 0.14 * morph.smoothstep(chin + 0.3, chin - 0.6, out[ids, 2])
        out[ids, :2] = axis + (out[ids, :2] - axis) * k[:, None]
    if _hollow(src, collar):  # the ragged end of a neck made for a collar goes inside the smooth one from `_sleeve`
        ids = mine[(out[mine, 2] < chin + 0.1) & (np.hypot(*(out[mine, :2] - axis).T) < 4.2)]
        d = out[ids, :2] - axis
        r = np.maximum(np.hypot(*d.T), 1e-6)
        k = morph.smoothstep(chin + 0.1, chin - 0.9, out[ids, 2])
        out[ids, :2] = axis + d * (1 + (np.minimum(1, 1.1 / r) - 1) * k)[:, None]
    return out


def _tucked(p, cloth, axis, chin, close=4.2):
    """Bring the lower neck inside a close collar, however far out it was: a thick neck over a slim one hangs out at the front."""
    from scipy.spatial import cKDTree

    d, e = p[:, :2] - axis, cloth[:, :2] - axis
    r, rc = np.hypot(*d.T), np.hypot(*e.T)
    near = (rc < close) & (rc > 1.0)
    if near.sum() < 30:
        return p
    e, rc, zc = np.arctan2(e[near, 0], -e[near, 1]), rc[near], cloth[near, 2]
    a = np.arctan2(d[:, 0], -d[:, 1])
    q = np.linspace(-np.pi, np.pi, 49)
    on = np.abs((e[None] - q[:, None] + np.pi) % (2 * np.pi) - np.pi) < 0.16
    top = np.array([zc[k].max() if k.any() else -99 for k in on])
    top = np.interp(a, q, top)
    low = morph.smoothstep(chin - 0.05, chin - 0.45, p[:, 2]) * morph.smoothstep(top + 0.55, top + 0.05, p[:, 2]) * (r < 6)
    tree = cKDTree(np.c_[np.r_[e, e - 2 * np.pi, e + 2 * np.pi] * 2.5, np.tile(zc, 3)])
    _, i = tree.query(np.c_[a * 2.5, np.minimum(p[:, 2], top - 0.05)], k=24)
    want = np.minimum(r, np.maximum(rc[i % len(rc)].min(1) - 0.2, 1.0))
    r2 = r + (want - r) * low
    return np.c_[axis + d * (r2 / np.maximum(r, 1e-6))[:, None], p[:, 2]]


def _neck_skin(b: Base):
    """Vertices of the skin around the neck, which on some models belongs to the body."""
    ids = [b.face.tris.ravel()] + [b.mdl.meshes[i].tris.ravel() for i in body_meshes(b) if "skin" in b.material(b.mdl.meshes[i]).lower()]
    ids = np.unique(np.concatenate(ids))
    p = b.pos[ids]
    return ids[(np.abs(p[:, 0]) < 9) & (p[:, 1] > -22)]


def _cloth(dst: Base, collar: Base, axis):
    """Points on the clothes around the neck, in dst's space."""
    tris = np.concatenate([collar.mdl.meshes[i].tris for i in body_meshes(collar)] or [np.zeros((0, 3), int)])
    c = wear.solid(pose(collar.mdl, dst.mdl, collar.mdl.verts["pos"].astype(float))[0], tris)
    neck = dst.mdl.bone_to_pose[dst.mdl.bone_names.index("ValveBiped.Bip01_Neck1")][2, 3]
    return c[(np.hypot(*(c[:, :2] - axis).T) < 5) & (c[:, 2] > neck - 4)]


def _inside(p, cloth, axis, reach=0.6, most=1.6, least=1.0):
    """Pull points in until they sit just under the clothes. reach: how far around each point to look, in.
    most: points further out than this are something else, such as a jaw, and stay put."""
    from scipy.spatial import cKDTree

    if len(cloth) < 8 or not len(p):
        return p
    d, e = p[:, :2] - axis, cloth[:, :2] - axis
    r, rc = np.hypot(d[:, 0], d[:, 1]), np.hypot(e[:, 0], e[:, 1])
    a, b = np.arctan2(d[:, 0], -d[:, 1]), np.arctan2(e[:, 0], -e[:, 1])
    tree = cKDTree(np.c_[np.r_[b, b - 2 * np.pi, b + 2 * np.pi] * 2.5, np.tile(cloth[:, 2], 3)])
    near, j = tree.query(np.c_[a * 2.5, p[:, 2]], k=8 if reach <= 0.6 else 60)
    inner = np.where(near < reach, rc[j % len(rc)], 9)
    inner = np.where(inner < least, 9, inner).min(1) - 0.2  # folds and knots nearer the middle than any neck don't count
    r2 = np.where(r - inner < most, np.minimum(r, np.maximum(inner, least)), r)
    return np.c_[axis + d * (r2 / np.maximum(r, 1e-6))[:, None], p[:, 2]]


@dataclass
class Placed:
    """A head standing on a different body."""

    dst: Base
    pos: np.ndarray  # every head-model vertex, in dst's model space
    turn: np.ndarray  # (n,3,3)
    shift: np.ndarray  # 4x4 head_shift
    keep: list[int]  # meshes of the head model to carry over
    neck: tuple | None  # filler for heads that stop short: positions, normals, uv, triangles, texture
    lining: tuple | None = None  # the same, for the space between the neck and a wide collar
    fills: list = field(default_factory=list)  # both of those for every collar it was fitted to


def choices(key: str, body, outfits) -> list[tuple[str, Look]]:
    """The outfits one player model can carry, each with its files. Empty if this body only has its own clothes."""
    if (body if body != "auto" else "male" if base_mod.is_citizen(key) else key) not in ("male", "female"):
        return []
    return [(o, look) for o in dict.fromkeys(outfits) if (look := choose(key, body, o, "player"))]


def place(head, src: Base, warped, dst: Base, collar: Base, others=()) -> Placed:
    """src: the head's game model; warped: its finished vertices there; collar: the model whose clothes it wears.
    others: more collars the same neck has to fit inside."""
    pos, turn = pose(src.mdl, dst.mdl, warped)
    G = head_shift(src.mdl, dst.mdl)
    chin = from_face([[0, head.warp.chin_y - 0.8, 0]], src.origin)[0]
    z = float((G @ [*chin, 1])[2])
    fits = [ease_neck(pos, src, dst, c, z) for c in (collar, *others)]
    pos = fits[0]
    if others:  # each point goes as far in as the tightest collar needs; wider ones get a lining
        x, y = dst.mdl.bone_to_pose[dst.mdl.bone_names.index("ValveBiped.Bip01_Neck1")][:2, 3]
        r = np.stack([np.hypot(f[:, 0] - x, f[:, 1] - y + 0.6) for f in fits])
        pos = np.stack(fits)[r.argmin(0), np.arange(len(pos))]
    keep = [i for i, k in enumerate(src.kinds) if k not in ("body", "glasses") and k not in head.hidden and len(src.mdl.meshes[i].tris)]
    top = float((G @ [*from_face([[0, head.warp.chin_y, 0]], src.origin)[0], 1])[2])
    necks = [_sleeve(pos, src, dst, c, top, head.warp.dome, _outside(head, src, pos, G, c, dst)) for c in (collar, *others)]
    dome = head.warp.dome
    if dome is not None and dome.nape:  # the old nape stays well below its cover, whatever the collar does to both
        f = np.unique(src.face.tris)
        n = wear._unit(head.pos[f] - wear.CENTRE)
        az, u = dome.place(n)
        pos[f, 1] -= 0.6 * wear.conform_step(*np.radians([116, 136]), np.abs(az)) * wear.conform_step(0.85, 1.0, u)  # but not the ears
    normal = np.einsum("nij,nj->ni", turn, _up(head.normal))
    fills = []
    for c, neck in zip((collar, *others), necks):
        neck = _blend(_within(neck, head, src, G), head, pos, normal, dst, c)
        fills.append((neck, _lining(pos, src, dst, c, neck, z)))
    return Placed(dst, pos, turn, G, keep, *fills[0], fills)


def _outside(head, src: Base, pos, G, collar: Base, dst: Base):
    """The skin a filler neck must stay under, as triangles (n, 3, 3): the face and whatever covers the scalp. pos: the head's vertices, in dst."""
    out = [pos[src.face.tris]]
    inv = np.linalg.inv(G)
    q = in_face_space(collar, head_shift(dst.mdl, collar.mdl) @ G, src.origin)
    moved = eased(head, to_face(pos @ inv[:3, :3].T + inv[:3, 3], src.origin))
    for e in head.extras:
        if e.name == "scalp":
            x = (from_face(drape(e, collar, q, moved), src.origin) @ G[:3, :3].T + G[:3, 3])[e.tris]
            # Where a head has no neck at the sides, as Alyx's, its cover ends deep inside. That is no skin to stay under.
            axis = dst.mdl.bone_to_pose[dst.mdl.bone_names.index("ValveBiped.Bip01_Neck1")][:2, 3] - [0, 0.6]
            d = x[..., :2] - axis
            out.append(x[~((np.hypot(d[..., 0], d[..., 1]) < 1.7) & (d[..., 1] < 0.8)).any(1)])
    return np.concatenate(out)


def _up(n):
    """Face-space directions in the game's axes."""
    return np.stack([n[:, 0], -n[:, 2], n[:, 1]], 1)


def sheet(b: Base, i, head):
    """Texture of body mesh i with its skin matched to the head."""
    from . import export_gmod, pipeline

    key = "clothes", i, head.settings.body_skin, tuple(np.round(tone(head), 3)), tuple(np.round(neck_colour(head).mean((0, 1)), 3))
    tex = pipeline.stage(key, [b], lambda: export_gmod.skin_sheet(b, i, head))
    return b.textures.get(i) if tex is None else tex


@lru_cache(maxsize=128)
def _dyed(path: str, i: int) -> bool:
    return bool(re.search(r'^\s*"?\$blendtintbybasealpha"?\s+"?1', stock(path).vmt(i), re.I | re.M))


def dyed(b: Base, i) -> bool:
    """Does the game dye this mesh in the player's own colour, where its texture's alpha says so?"""
    return _dyed(b.path, i)


def _chest(head, dst: Base, collar: Base):
    """Bare skin that belongs to the body: positions in dst's space, normals, colours."""
    q, turn = pose(collar.mdl, dst.mdl, collar.mdl.verts["pos"].astype(float))
    n = np.einsum("nij,nj->ni", turn, collar.mdl.verts["normal"].astype(float))
    out = []
    for i in body_meshes(collar):
        if "skin" in collar.material(collar.mdl.meshes[i]).lower() and i in collar.textures:
            t = collar.mdl.meshes[i].tris
            out.append((t[(np.abs(q[t][..., 0]) < 4).all(1)], q, n, collar.mdl.verts["uv"], sheet(collar, i, head)))
    return out


def _blend(neck, head, pos, normal, dst=None, collar=None, size=128):
    """Colour and light a filler neck like the skin it comes out from under, so the join doesn't show. pos, normal: the head's vertices."""
    from scipy.spatial import cKDTree
    from scipy.ndimage import map_coordinates

    if neck is None:
        return None
    p, n, uv, tris = neck
    b, tree = head.base, cKDTree(p)
    sheets = [(b.face.tris, pos, normal, b.mdl.verts["uv"], head.face_tex)] + (_chest(head, dst, collar) if collar else [])
    plain = neck_colour(head)
    tone_ = plain.mean((0, 1))
    k = np.array([(i, j) for i in range(5) for j in range(5 - i)]) / 4
    k = np.c_[1 - k.sum(1), k]
    found = []
    for t, x, m, uv_, tex in sheets:
        t = t[tree.query(x[t].mean(1))[0] < 1.6]
        x, m, st = (np.einsum("ij,tjk->tik", k, a[t].astype(float)).reshape(-1, a.shape[1]) for a in (x, m, uv_))
        s = max(len(tex) // 256, 1)  # an average over a little skin, not a single pore
        small = tex[: len(tex) // s * s, : tex.shape[1] // s * s, :3]
        small = small.reshape(len(small) // s, s, -1, s, 3).mean((1, 3))
        c = [map_coordinates(small[..., j], ((st % 1) * small.shape[1::-1] - 0.5).T[::-1], order=1, mode="wrap") for j in range(3)]
        found.append((x, m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9), np.stack(c, -1)))
    at, up, c = (np.concatenate(a) for a in zip(*found))
    if len(at) < 100:
        return p, n, uv, tris, plain
    d = np.log(np.maximum(c, 0.02)) - np.log(np.maximum(tone_, 0.02))
    lum = d.mean(1)
    ok = (lum > -0.4) & (lum < 0.45) & (np.linalg.norm(d - lum[:, None], axis=1) < 0.35)  # not hair

    def near(q, x, v, rest, reach):
        far, i = cKDTree(x).query(q, k=min(32, len(x)))
        w = np.exp(-((far / (0.12 + 0.5 * far[:, :1])) ** 2))
        m = (v[i] * w[..., None]).sum(1) / w.sum(1)[:, None]
        return m + (rest - m) * morph.smoothstep(*reach, far[:, 0])[:, None], i, w

    cols = len(np.unique(np.round(uv[:, 0], 5)))
    grid = p.reshape(-1, cols, 3)
    few = size // 4  # the colour changes slowly
    r, a = np.mgrid[:few, :few] / (few - 1)
    q = np.stack([map_coordinates(grid[..., j], [r * (len(grid) - 1), a * (cols - 1)], order=1) for j in range(3)], -1).reshape(-1, 3)
    img = np.broadcast_to(tone_, (few * few, 3))
    if ok.sum() > 30:
        img = near(q, at[ok], c[ok], tone_, (0.5, 1.8))[0]
    full = np.mgrid[:size, :size] * (few - 1) / (size - 1)
    img = np.stack([map_coordinates(img[:, j].reshape(few, few), full, order=1) for j in range(3)], -1) * np.resize(plain / tone_, (size, size, 3))
    # Skin facing the same way lights the same way.
    m, i, w = near(p, at, up, n, (0.3, 1.2))
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
    g = morph.smoothstep(0.2, 0.6, (m * n).sum(1))[:, None]
    m = n + (m - n) * g
    return p, m / np.linalg.norm(m, axis=1, keepdims=True), uv, tris, np.clip(img, 0, 1).astype(np.float32)


def _within(neck, head, src: Base, G=np.eye(4)):
    """Keep the top of a filler neck inside the hat. G carries src's space to the neck's."""
    if neck is None or not head.warp.hats:
        return neck
    inv = np.linalg.inv(G)
    p = to_face(neck[0] @ inv[:3, :3].T + inv[:3, 3], src.origin)
    high = morph.smoothstep(head.warp.chin_y - 1.5, head.warp.chin_y + 1.0, p[:, 1])[:, None]
    from . import scalp

    q = scalp.under_hat(p, head.warp.hats)
    q = from_face(p + (q - p) * high, src.origin)
    return (q @ G[:3, :3].T + G[:3, 3], *neck[1:])


def _under(p, skin, axis, least=1.5):
    """Keep points beneath the skin at their height. Unlike a collar, a jaw's underside may be passed through."""
    from scipy.spatial import cKDTree

    if len(skin) < 8:
        return p
    d, e = p[:, :2] - axis, skin[:, :2] - axis
    r, rc = np.hypot(d[:, 0], d[:, 1]), np.hypot(e[:, 0], e[:, 1])
    a, b = np.arctan2(d[:, 0], -d[:, 1]), np.arctan2(e[:, 0], -e[:, 1])
    tree = cKDTree(np.c_[np.r_[b, b - 2 * np.pi, b + 2 * np.pi] * 2.5, np.tile(skin[:, 2], 3)])
    near, j = tree.query(np.c_[a * 2.5, p[:, 2]], k=16)
    outer = np.where((near < 0.35) & (rc[j % len(rc)] > least + 0.1), rc[j % len(rc)], 9).min(1)
    r2 = np.minimum(r, outer - 0.15)
    return np.c_[axis + d * (r2 / np.maximum(r, 1e-6))[:, None], p[:, 2]]


def _beneath(p, skin, axis, clear=0.12):
    """Lean a filler neck, rings of points from the top down, to follow the head, and keep all of it under the skin."""
    x = skin[(skin[..., 2].max(1) > p[..., 2].min()) & (skin[..., 2].min(1) < p[..., 2].max())]
    dots = wear.solid(x.reshape(-1, 3), np.arange(3 * len(x)).reshape(-1, 3))
    dots = dots[np.abs(dots[:, 0] - axis[0]) < 0.7]
    rows, back = p[:, p.shape[1] // 2, 2] * 0 + p[:, 0, 2], p[:, 0, 1]  # each ring starts at the back
    shift = np.full(len(p), np.nan)
    for i, z in enumerate(rows):
        near = dots[(np.abs(dots[:, 2] - z) < 0.25) & (dots[:, 1] > axis[1] + 0.3)]  # the back of the neck, not the chin
        if len(near):
            shift[i] = min(near[:, 1].max() - clear - back[i], 0)
    if np.isfinite(shift).any():
        k = np.flatnonzero(np.isfinite(shift))
        last = min(k[-1], len(p) - 2)
        shift[last + 1 :] = np.where(np.isfinite(shift[last + 1 :]), shift[last + 1 :], shift[k[-1]] * np.linspace(1, 0, len(p) - last)[1:])
        shift = np.interp(np.arange(len(p)), np.flatnonzero(np.isfinite(shift)), shift[np.isfinite(shift)])
    else:
        shift = np.zeros(len(p))
    out, most = p.copy(), np.full(p.shape[1], np.inf)
    for i in range(len(p)):
        c = np.array([axis[0], axis[1] + shift[i]])
        d = p[i, :, :2] - axis
        r = np.maximum(np.hypot(*d.T), 1e-6)
        way = np.c_[d / r[:, None], np.zeros(len(d))]
        far = np.full(len(d), np.inf)
        for z in np.unique(np.round(p[i, :, 2], 2)):  # the rings are not level
            on = np.round(p[i, :, 2], 2) == z
            t = x[(x[..., 2].max(1) > z - 0.1) & (x[..., 2].min(1) < z + 0.1)]
            far[on] = morph.reach(np.array([*c, z]), way[on], t)
        far = np.minimum(far, np.minimum(np.roll(far[:-1], 1)[np.r_[0 : len(d) - 1, 0]], np.roll(far[:-1], -1)[np.r_[0 : len(d) - 1, 0]]) + 0.25)
        drop = np.abs(p[i, :, 2] - p[i - 1, :, 2]) if i else 0
        most = np.where(np.isfinite(far), np.maximum(far - clear, 0.15), most + 0.55 * drop)  # past the end of the skin it comes out gently
        out[i, :, :2] = c + way[:, :2] * np.minimum(r, most)[:, None]
    return out


def _sleeve(pos, src: Base, dst: Base, collar: Base, chin, dome=None, shell=None):
    """Some heads stop at a scarf or high collar. Returns a plain neck to fill the opening, or None if there is none."""
    from scipy.spatial import cKDTree

    axis = dst.mdl.bone_to_pose[dst.mdl.bone_names.index("ValveBiped.Bip01_Neck1")][:2, 3] - [0, 0.6]
    # Stand in the middle of the collar, judged by its inner surface at the back.
    c = _cloth(dst, collar, axis)
    c = c[(np.abs(c[:, 0] - axis[0]) < 1) & (c[:, 1] > axis[1] + 0.7) & (np.abs(c[:, 2] - chin) < 1.8)]
    if len(c) > 8:
        axis = np.array([axis[0], np.clip(np.percentile(c[:, 1], 20) - 2.1, axis[1] - 1.2, axis[1])])
    q = pose(collar.mdl, dst.mdl, collar.mdl.verts["pos"].astype(float))[0]

    def ring(p):
        p = p[np.hypot(*(p[:, :2] - axis).T) < 3.4]  # not the jaw or hair
        d = p[:, :2] - axis
        return np.arctan2(d[:, 0], -d[:, 1]), np.hypot(d[:, 0], d[:, 1]), p[:, 2]

    a1, r1, z1 = ring(pos[np.unique(src.face.tris)])
    a2, r2, z2 = ring(q[np.unique(collar.face.tris)])
    k = z2 < chin + 0.5
    a2, r2, z2 = a2[k], r2[k], z2[k]
    hollow = _hollow(src, collar)
    if hollow:
        a2 = np.linspace(-np.pi, np.pi, 49)
        r2, z2 = np.full(49, 2.1), np.full(49, chin - 2.6)
    at = np.linspace(-np.pi, np.pi, 49)
    if len(a1) < 8 or len(a2) < 8:
        return None
    high, low = _lowest(a1, z1, at), _lowest(a2, z2, at)
    if (high - low).max() < 0.5 and not hollow:
        return None
    rows = np.linspace(0, 1, 13)[:, None]
    top = np.clip(high + 0.6, chin + 1.6, chin + 4.7)  # the hollow behind the jaw reaches higher
    top = np.where(np.abs(at) < 1.0, chin + 3.8, np.maximum(top, chin + 4.7))
    z = top + (low - 0.5 - top) * rows
    A = np.broadcast_to(at, z.shape)

    def radius(a, r, h):
        d, i = cKDTree(np.c_[np.r_[a, a - 2 * np.pi, a + 2 * np.pi] * 2, np.tile(h, 3)]).query(np.stack([A * 2, z], -1), k=5)
        w = 1 / np.maximum(d, 0.1)
        return (w * r[i % len(r)]).sum(-1) / w.sum(-1)

    r = radius(a2, r2, z2)
    solid = r1 > 1.6  # leaves out the underside of the jaw
    r = np.clip(r, 1.9, 2.2) - 0.3 * hollow * (1 - rows**2)  # the head's own neck goes over it
    if solid.sum() > 8:
        r = np.minimum(r, np.maximum(radius(a1[solid], r1[solid], z1[solid]) - 0.15 + 1.2 * rows**2, 1.5))
    r[:, -1] = r[:, 0]
    r = np.where((z > chin + 0.9) & (np.abs(A) < 1.3), np.minimum(r, 1.45), r)  # behind the mouth, not through it
    # The throat runs forward to meet the underside of the chin, stopping short of the mouth.
    mouth = [pos[np.unique(src.mdl.meshes[i].tris)] for i, k in enumerate(src.kinds) if k == "mouth" and len(src.mdl.meshes[i].tris)]
    ahead = axis[1] - max(m[:, 1].max() for m in mouth) - 0.7 if mouth else 0
    r = r + np.clip(ahead - 1.45, 0, 1.3) * np.clip(np.cos(A / 1.4 * np.pi / 2), 0, 1) * (np.abs(A) < 1.4) * morph.smoothstep(chin - 1.4, chin + 0.3, z)
    if dome is not None and dome.nape:  # the back is covered already
        r = r + (np.minimum(r, 0.2) - r) * morph.smoothstep(np.radians(110), np.radians(135), np.abs(A))
    p = np.stack([axis[0] + r * np.sin(A), axis[1] - r * np.cos(A), z], -1)
    out = np.stack([np.sin(A), -np.cos(A), 0 * A], -1)
    skin = np.concatenate([wear.solid(pos, src.face.tris)] + [wear.solid(q, collar.mdl.meshes[i].tris) for i in body_meshes(collar)
                                                              if "skin" in collar.material(collar.mdl.meshes[i]).lower()])
    skin = skin[(np.hypot(*(skin[:, :2] - axis).T) < 5) & (skin[:, 2] < chin + 4.5)]
    p = _under(p.reshape(-1, 3), skin, axis)
    if shell is not None:
        p = _beneath(p.reshape(*A.shape, 3), shell, axis).reshape(-1, 3)
    p = _inside(p, _cloth(dst, collar, axis), axis, 0.8, 9, 1.4).reshape(*A.shape, 3)
    p, uv, tris = wear._sheet(p, np.stack([(A / np.pi + 1) / 2, np.broadcast_to(rows, A.shape)], -1), out)
    return p, out.reshape(-1, 3), uv, tris


def _lining(pos, src: Base, dst: Base, collar: Base, neck, chin):
    """Dark cloth that closes the space between the neck and a collar made for a thicker one, or for a scarf. Without it you
    see straight through the clothes there. It runs in from the collar, then up the neck, just under the skin."""
    axis = dst.mdl.bone_to_pose[dst.mdl.bone_names.index("ValveBiped.Bip01_Neck1")][:2, 3] - [0, 0.6]
    q, turn = pose(collar.mdl, dst.mdl, collar.mdl.verts["pos"].astype(float))
    near = lambda t, x, most: t[(np.hypot(*(x[t].mean(1)[:, :2] - axis).T) < most) & (np.abs(x[t].mean(1)[:, 2] - chin) < 8)]
    cloth, skin, colours = [], [near(src.face.tris, pos, 6)], []
    for i in body_meshes(collar):
        t = near(collar.mdl.meshes[i].tris, q, 8)
        if "skin" in collar.material(collar.mdl.meshes[i]).lower():
            skin.append(t + len(pos))
        elif len(t):
            cloth.append(t)
            if i in collar.textures:
                tex, uv = collar.textures[i], collar.mdl.verts["uv"][np.unique(t)] % 1
                colours.append(tex[(uv[:, 1] * (len(tex) - 1)).astype(int), (uv[:, 0] * (tex.shape[1] - 1)).astype(int), :3])
    if not cloth or not colours:
        return None
    cloth, skin, both = np.concatenate(cloth), np.concatenate(skin), np.concatenate([pos, q])
    if neck:
        skin, both = np.concatenate([skin, neck[3] + len(both)]), np.concatenate([both, neck[0]])
    n = np.cross(q[cloth[:, 1]] - q[cloth[:, 0]], q[cloth[:, 2]] - q[cloth[:, 0]])
    mid = q[cloth].mean(1)
    n *= np.sign((n * np.einsum("nij,nj->ni", turn, collar.mdl.verts["normal"].astype(float))[cloth].mean(1)).sum(1))[:, None]
    inner = (n[:, :2] * (axis - mid[:, :2])).sum(1) > 0.2 * np.linalg.norm(n, axis=1) * np.hypot(*(axis - mid[:, :2]).T)
    at = np.linspace(-np.pi, np.pi, 65)
    way = np.c_[np.sin(at), -np.cos(at), 0 * at]
    # How high the collar stands all round, and how far down its modelled inside goes.
    step = np.arange(chin - 5, chin + 1.5, 0.25)
    from_ = lambda z: np.array([*axis, z])
    all_ = np.array([morph.reach(from_(z), way, q[cloth]) for z in step])
    lined = np.array([morph.reach(from_(z), way, q[cloth[inner]]) for z in step])
    all_[all_ > 6] = np.inf
    top = np.array([step[np.isfinite(c)].max() if np.isfinite(c).any() else np.nan for c in all_.T])
    if np.isfinite(top).sum() < 20:
        return None
    top = np.interp(at, at[np.isfinite(top)], top[np.isfinite(top)])
    down = np.where(np.isfinite(all_) & (lined < np.where(np.isfinite(all_), all_, 0) + 0.05) & (step[:, None] > top - 3), step[:, None], np.inf).min(0)
    z = np.where(np.isfinite(down), np.clip(down + 0.25, top - 2, top - 0.5), top - 1.0)
    z = np.array([z[np.abs((at - a + np.pi) % (2 * np.pi) - np.pi) < 0.3].min() for a in at])
    z = np.array([z[np.abs((at - a + np.pi) % (2 * np.pi) - np.pi) < 0.3].mean() for a in at])
    out = np.array([morph.reach(from_(h), way[k : k + 1], q[cloth])[0] for k, h in enumerate(z)])
    ok = out < 6
    if ok.sum() < 20:
        return None
    out = np.interp(at, at[ok], out[ok]) - 0.05
    # Just inside the skin, wherever there is some.
    up = np.linspace(0, 1, 6)[:, None]
    zs = z + (np.maximum(chin - 0.8, z + 0.3) - z) * up
    r = np.array([[morph.reach(from_(h), way[k : k + 1], both[skin])[0] for k, h in enumerate(row)] for row in zs])
    r = np.where(r < 3.2, r, np.inf).min(0)
    r = np.where(np.isfinite(r), r, 1.9)
    r = np.array([r[np.abs((at - a + np.pi) % (2 * np.pi) - np.pi) < 0.25].min() for a in at])
    r = np.minimum(np.clip(r - 0.2, 0.8, 1.9), out)
    if (out - r).max() < 0.35:
        return None
    rings = [(out, z), ((out + r) / 2, z - 0.15)] + [(r, h) for h in zs]
    p = np.array([np.c_[axis + way[:, :2] * d[:, None], h] for d, h in rings])
    p[:, -1] = p[:, 0]
    m = np.array([[0, 0, 1.0]] * 2 + [[1, 0, 0.3]] * 6)
    m = m[:, None, :1] * way + m[:, None, 2:] * [0, 0, 1]
    uv = np.stack(np.broadcast_arrays(np.linspace(0, 1, 65), np.linspace(0, 1, 8)[:, None]), -1)
    p, uv, tris = wear._sheet(p, uv, m)
    m = m.reshape(-1, 3)
    colour = np.median(np.concatenate(colours), 0) * 0.45
    noise = 1 + np.random.default_rng(2).standard_normal((32, 32, 1)) * 0.06
    return p, m / np.linalg.norm(m, axis=1, keepdims=True), uv, tris, np.clip(colour * noise, 0, 1).astype(np.float32)


def own_neck(head, src: Base, b: Base):
    """Alyx's head is open behind the jaw, where her hair normally hides it. Returns a neck to put there, or None."""
    if head.base.key != "alyx" or "hair" not in head.hidden:
        return None
    pos = from_face(head.pos, src.origin)
    neck = _sleeve(pos, src, b, b, float(from_face([[0, head.warp.chin_y, 0]], src.origin)[0][2]), head.warp.dome)
    return _blend(_within(neck, head, src), head, pos, _up(head.normal))


def own_nape(b: Base):
    """Points on the back of the neck where it belongs to the body and hair hides it, as Alyx's does."""
    if b.key != "alyx":
        return None
    x = wear.solid(b.pos, np.concatenate([me.tris for me, k in zip(b.mdl.meshes, b.kinds) if k == "body" and "skin" in b.material(me).lower()]))
    chin = b.lms[152, 1]
    return x[(x[:, 1] > chin - 6) & (x[:, 1] < chin + 3)]


def tone(head) -> np.ndarray:
    """The head's skin colour, from the photos or else its own cheeks."""
    if head.cmap:
        return head.cmap.dst
    f = np.unique(head.base.face.tris)
    near = f[np.argsort(np.linalg.norm(head.pos[f][:, None] - head.warp.target[[205, 425]], axis=2).min(1))[:24]]
    uv, t = head.base.mdl.verts["uv"][near] % 1, head.face_tex
    return np.median(t[(uv[:, 1] * (len(t) - 1)).astype(int), (uv[:, 0] * (len(t) - 1)).astype(int), :3], 0)


def neck_colour(head) -> np.ndarray:
    """A small plain texture in the head's own neck colour."""
    noise = np.random.default_rng(1).standard_normal((64, 64, 1)) * 0.03
    b, chin = head.base, head.warp.chin_y
    f = np.unique(b.face.tris)
    p = b.pos[f]
    low = f[(p[:, 1] < chin - 1.2) & (p[:, 1] > chin - 6) & (p[:, 2] > -9)]
    colour = tone(head) * 0.92
    if len(low) > 12:  # match what it will sit next to
        uv, t = b.mdl.verts["uv"][low] % 1, head.face_tex
        near = np.median(t[(uv[:, 1] * (len(t) - 1)).astype(int), (uv[:, 0] * (len(t) - 1)).astype(int), :3], 0)
        near = 0.5 * near + 0.5 * colour * near.mean() / colour.mean()  # a beard there is greyer than the skin
        colour = np.clip(near, colour * 0.6, colour * 1.25)
    return np.clip(colour * (1 + noise), 0, 1).astype(np.float32)


def body_meshes(b: Base) -> list[int]:
    return [i for i, k in enumerate(b.kinds) if k == "body" and len(b.mdl.meshes[i].tris)]


def _clips(b: Base) -> list[int]:
    """Meshes that may hold bits of clothing fixed to the old head, such as hair clips. Skin there is the top of the neck, and stays."""
    return [i for i in body_meshes(b) if "skin" not in b.material(b.mdl.meshes[i]).lower()]


def tuck(b: Base) -> None:
    """Hide bits of clothing fixed to the old head by sinking them into the skull."""
    on = b.mdl.bone_mask("Head1") > 0.9
    ids = np.concatenate([np.arange(b.mdl.meshes[i].start, b.mdl.meshes[i].start + b.mdl.meshes[i].count) for i in _clips(b)] or [np.zeros(0, int)])
    ids = ids[on[ids]]
    if len(ids):
        p = b.mdl.verts["pos"].copy()
        p[ids] = from_face(wear.CENTRE, b.origin)
        b.mdl.set_vertices(p, b.mdl.verts["normal"])


def eased(head, pos):
    """How a new body reshaped the head's own neck, for `drape`: where its skin was and how far it moved. pos: its vertices now."""
    f = np.unique(head.base.face.tris)
    return head.pos[f], pos[f] - head.pos[f], head.warp.dome


def drape(extra: wear.Extra, b: Base, pos, moved=None):
    """Positions of a hairstyle after resting it on b's clothes. pos: b's vertices in face space. moved: from `eased`."""
    if moved is not None and extra.look == "skin":  # a cover lies on the neck, so it goes where the neck went
        from scipy.spatial import cKDTree

        far, i = cKDTree(moved[0]).query(extra.pos, k=6)
        w = 1 / np.maximum(far, 0.05) ** 2
        go = (moved[1][i] * w[..., None]).sum(1) / w.sum(1)[:, None]
        if moved[2] is not None and moved[2].nape:  # the back of this one follows the collar, and its sides the neck they meet
            az, _ = moved[2].place(wear._unit(extra.pos - wear.CENTRE))
            go *= wear.conform_step(*np.radians([138, 112]), np.abs(az))[:, None]
        extra = replace(extra, pos=extra.pos + go)
    hang = extra.loose > 0.05
    ids = body_meshes(b)
    if extra.look == "skin" and ids:  # the back of the neck goes down inside the collar
        out = extra.pos.copy()
        low = np.nonzero(out[:, 1] < -5)[0]
        cloth = [i for i in ids if "skin" not in b.material(b.mdl.meshes[i]).lower()]
        if len(low) and cloth:
            up = lambda v: np.c_[v[:, 0], -v[:, 2], v[:, 1]] / base_mod.UNIT
            q = up(wear.solid(pos, np.concatenate([b.mdl.meshes[i].tris for i in cloth])))
            axis = np.array([0, 9.0 / base_mod.UNIT])
            q = q[(np.hypot(*(q[:, :2] - axis).T) < 5) & (q[:, 2] > -9)]
            r = _inside(up(out[low]), q, axis, 0.6, 1.6, 1.4) * base_mod.UNIT
            out[low] = np.c_[r[:, 0], r[:, 2], -r[:, 1]]
        return out
    if not hang.any() or not ids:
        return extra.pos
    out = extra.pos.copy()
    out[hang] = wear.drape(out[hang], wear.solid(pos, np.concatenate([b.mdl.meshes[i].tris for i in ids])))
    return out


def in_face_space(b: Base, G, origin):
    """b's vertices in the head's face space. G carries the head model's space into b's."""
    inv = np.linalg.inv(G)
    return to_face(b.mdl.verts["pos"].astype(float) @ inv[:3, :3].T + inv[:3, 3], origin)


@dataclass
class Scene:
    """What to draw for a preview, in the head's face space."""

    pos: np.ndarray  # the head model's vertices
    normal: np.ndarray
    body: list  # [(pos, normal, uv, tris, stock model, mesh number)], or for a neck or lining (..., its name, a texture of its own)
    extras: list  # positions matching head.extras


def scene(head, body="auto", outfit="group01") -> Scene:
    key, b = head.base.key, head.base
    look = choose(key, body, outfit)
    pos, normal = head.pos, head.normal
    if look is None:
        return Scene(pos, normal, [], [e.pos for e in head.extras])
    frame = stock(look.frame) if look.own else _bare_throated(look.frame)
    collar = stock(look.clothes) if look.clothes else frame
    if not look.own:
        at = place(head, b, from_face(pos, b.origin), frame, collar)
        inv = np.linalg.inv(at.shift)
        pos = to_face(at.pos @ inv[:3, :3].T + inv[:3, 3], b.origin)
        F = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
        normal = np.einsum("nij,nj->ni", F @ inv[:3, :3] @ at.turn @ F.T, normal)
    fill = [at.neck, at.lining] if not look.own else [own_neck(head, b, collar)]
    G = head_shift(b.mdl, collar.mdl)
    q = in_face_space(collar, G, b.origin)
    n = collar.mdl.verts["normal"].astype(float) @ np.linalg.inv(G)[:3, :3].T
    n = np.stack([n[:, 0], n[:, 2], -n[:, 1]], 1)
    if look.own and collar.path == b.path:  # a neck that belongs to the body moves with the jaw above it
        q, n = head.pos, head.normal
    fixed = collar.mdl.bone_mask("Head1") > 0.9  # hair clips belonging to the old head
    parts = []
    for name, (p, m, uv, t, tex) in ((k, f) for k, f in zip(("neck", "lining"), fill) if f):
        inv = np.linalg.inv(at.shift) if not look.own else np.eye(4)
        m = m @ inv[:3, :3].T
        parts.append((to_face(p @ inv[:3, :3].T + inv[:3, 3], b.origin), np.stack([m[:, 0], m[:, 2], -m[:, 1]], 1), uv, t, name, tex))
    for i in body_meshes(collar):
        t = collar.mdl.meshes[i].tris
        if i in _clips(collar) and (not look.own or "hair" in head.hidden or "/group0" in collar.path):  # hats are worn as separate pieces
            t = t[~fixed[t].all(1)]
        parts.append((q, n, collar.mdl.verts["uv"], t, collar, i))
    return Scene(pos, normal, parts, [drape(e, collar, q, None if look.own else eased(head, pos)) for e in head.extras])
