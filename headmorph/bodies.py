"""Put a finished head on any body, and any outfit on any player.

Every HL2 person shares bone names, so a head can move between them: each vertex keeps its place
relative to its own bones, and the neck is eased to the width and length the new collar expects.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from . import base as base_mod
from . import morph, necks, scalp, wear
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
            return Look(p, None, k == key and outfit != "group03")  # rebels have the top of the skull cut off under their hats
    # Some outfits were only made for the other kind of model, so put those clothes on this skeleton.
    other = "npc" if kind == "player" else "player"
    clothes = next((p for k in names if has(p := f"{_ROOT[other]}/{outfit}/{k}")), None)
    frame = next((k for k in names if has(f"{_ROOT[kind]}/group01/{k}")), None)
    return Look(f"{_ROOT[kind]}/group01/{frame}", clothes, frame == key) if frame else None


@lru_cache(maxsize=16)
def stock(path: str) -> Base:
    """A game model as shipped. Shared, so never modify it."""
    return base_mod.load_model(path, path.rsplit("/", 1)[1])


def _own_neck(b: Base) -> bool:
    """Alyx's throat belongs to her body, and Eli's whole neck does."""
    return b.path.endswith(("alyx", "eli"))


def chin_of(b: Base) -> float:
    """Height of the chin, also of a model nobody has measured."""
    if b.lms is None and _own_neck(b):
        b = base_mod.load(b.path.rsplit("/", 1)[1])
    return float(-12.0 if b.lms is None else b.lms[152, 1])


def neck_skin(b: Base) -> list[tuple[int, np.ndarray]]:
    """[(mesh, triangles)] of bare skin round the neck that belongs to the body, be it a throat or a bare chest."""
    got = b.__dict__.get("_neck_skin")
    if got is None:
        chin = chin_of(b)
        near = lambda t: t[(np.abs(b.pos[t][..., 0]) < 11).all(1) & (b.pos[t][..., 1] > chin - 11).all(1)]
        got = b._neck_skin = [(i, x) for i, t in bare_skin(b) if len(x := near(t)) > 12]
    return got


def bare_skin(b: Base) -> list[tuple[int, np.ndarray]]:
    """[(mesh, triangles)] of the same skin, as far as it goes."""
    got = b.__dict__.get("_all_skin")
    if got is None:
        got = [(i, b.mdl.meshes[i].tris) for i in skin_meshes(b)]
        if b.content is not None or not got and _own_neck(b):  # anyone's guess what the material is called, so go by what it looks like
            got = _bare_skin(b, chin_of(b))
        b._all_skin = got
    return got


def _bare_skin(b: Base, chin):
    """Skin-coloured parts of the body that reach the neck. [(mesh, triangles)]"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    found = []
    uv = b.mdl.verts["uv"]
    face = _colours(b.textures[b.face_mesh], uv[b.face.tris].mean(1)) if b.face_mesh in b.textures and len(b.face.tris) else np.zeros((0, 3))
    at = b.pos[b.face.tris].mean(1)
    face = face[_warm(face) & (at[:, 2] > -5) & (at[:, 1] < 0)] if len(face) else face  # cheeks and jaw, whatever is drawn on them
    tone_ = np.median(face, 0) if len(face) > 20 else None
    fixed, turns = b.mdl.bone_mask("Head1") > 0.9, b.mdl.bone_mask("Neck1", "Head1") > 0.5
    for i in body_meshes(b):
        t = b.mdl.meshes[i].tris
        t = t[(np.abs(b.pos[t][..., 0]) < 20).all(1) & (b.pos[t][..., 1] > chin - 20).all(1)]
        t = t if _own_neck(b) else t[~fixed[t].all(1)]  # some have a second head in with their clothes
        if i not in b.textures or len(t) < 8:
            continue
        k = np.array([[4, 1, 1], [1, 4, 1], [1, 1, 4], [2, 2, 2]]) / 6
        c = np.stack([_colours(b.textures[i], np.einsum("j,njk->nk", w, uv[t])) for w in k], 1)
        c = c.reshape(-1, 3)
        ok = (_warm(c) | _own_neck(b)) & (True if tone_ is None else _plain_skin(c, tone_, 1.2 if _own_neck(b) else 0.7, 0.24))  # Eli's is in shadow
        ok = ok.reshape(len(t), -1).mean(1) > 0.6
        if _own_neck(b):
            ok |= turns[t].all(1)
        w = b.weld[t]
        n = b.weld.max() + 1
        link = lambda m: connected_components(coo_matrix((np.ones(len(m) * 2), (np.r_[m[:, 0], m[:, 1]], np.r_[m[:, 1], m[:, 2]])), (n, n)), directed=False)[1]
        if not ok.any():
            continue
        part = link(w[ok])[w[:, 0]]
        # The bit that comes up to where a neck would be. Hands and the like are elsewhere.
        p = b.pos[t].mean(1)
        d = np.hypot(p[:, 0], p[:, 2] + 9)
        core = ok & (d < 9) & (p[:, 1] > chin - 9)
        keep = [x for x in np.unique(part[core]) if (core & (part == x)).sum() >= 8]
        ok &= np.isin(part, keep)
        if ok.any():
            found.append((i, t[ok]))
    return found


def clothed(b: Base) -> np.ndarray:
    """Vertices of a head that are really clothing, like the collar that is part of Barney's. All False for most."""
    got = b.__dict__.get("_clothed")
    if got is not None:
        return got
    out = b._clothed = np.zeros(len(b.pos), bool)
    t, L = b.face.tris, b.lms
    if b.face_mesh not in b.textures or L is None:
        return out
    chin, tex = L[152, 1], b.textures[b.face_mesh]
    k = np.array([[4, 1, 1], [1, 4, 1], [1, 1, 4], [2, 2, 2]]) / 6
    c = np.stack([_colours(tex, np.einsum("j,njk->nk", w, b.mdl.verts["uv"][t])) for w in k], 1).mean(1)
    mid = b.pos[t].mean(1)
    cheeks = np.linalg.norm(mid[:, None] - L[[205, 425]], axis=2).min(1) < 2
    skin = _plain_skin(c, np.median(c[cheeks], 0), 1.0, 0.3)
    # Look at the lowest edge, in front and at the sides. Hair may hang over the back of it.
    w = b.weld[t]
    edges = np.sort(np.concatenate([w[:, [0, 1]], w[:, [1, 2]], w[:, [2, 0]]]), 1)
    _, i, n = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    rim = (n[i.ravel()] == 1).reshape(3, -1).any(0) & (mid[:, 1] < chin + 1) & (mid[:, 2] > -9)
    if rim.sum() < 3 or skin[rim].mean() > 0.3:
        return out
    ref = np.median(c[rim & ~skin], 0)
    like = ~skin & _plain_skin(c, ref, 1.2, 0.3) & (mid[:, 1] < chin + 6)
    on = np.zeros(b.weld.max() + 1, bool)
    on[w[rim & ~skin]] = True
    for _ in range(60):
        grown = like & on[w].any(1)
        before = on.sum()
        on[w[grown]] = True
        if on.sum() == before:
            break
    out[np.unique(t[grown])] = True
    return out


def _colours(tex, uv):
    at = uv % 1
    return tex[(at[:, 1] * (len(tex) - 1)).astype(int), (at[:, 0] * (tex.shape[1] - 1)).astype(int), :3]


def _warm(c):
    """Could these colours be anyone's skin?"""
    r, g, b = np.maximum(c, 0.01).T
    return (r > 0.16) & (r / g > 1.1) & (r / g < 2.1) & (g / b > 1.02) & (g / b < 2.2)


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


@dataclass
class Placed:
    """A head standing on a body."""

    dst: Base
    pos: np.ndarray  # every head-model vertex, in dst's model space
    normal: np.ndarray
    shift: np.ndarray  # 4x4 head_shift, which is also how far everything on the head turns
    keep: list[int]  # meshes of the head model to carry over
    fit: necks.Fit
    fills: list  # for every collar: pieces to add, see `Fill`
    clothes: list  # for every collar: its vertices and normals in dst's space
    worn: list  # those collars
    face: object  # a function carrying dst's space back to the face space of the head

    @property
    def turn(self):
        return np.broadcast_to(self.shift[:3, :3], (len(self.pos), 3, 3))


@dataclass
class Fill:
    """A piece of neck or lining that neither the head nor the clothes have. In dst's model space."""

    name: str
    pos: np.ndarray
    normal: np.ndarray
    uv: np.ndarray
    tris: np.ndarray
    texture: np.ndarray


def choices(key: str, body, outfits) -> list[tuple[str, Look]]:
    """The outfits one player model can carry, each with its files. Empty if this body only has its own clothes."""
    if (body if body != "auto" else "male" if base_mod.is_citizen(key) else key) not in ("male", "female"):
        return []
    return [(o, look) for o in dict.fromkeys(outfits) if (look := choose(key, body, o, "player"))]


def place(head, src: Base, warped, dst: Base, collar: Base, others=(), own=False, normal=None) -> Placed:
    """src: the head's game model; warped: its finished vertices there; collar: the model whose clothes it wears.
    others: more collars the same neck has to fit inside. own: src is the very model it stands on.
    normal: the vertices' normals in face space, if src isn't laid out like the head's own model."""
    G = np.eye(4) if own else head_shift(src.mdl, dst.mdl)
    inv = np.linalg.inv(G)
    face = lambda p: to_face(p @ inv[:3, :3].T + inv[:3, 3], src.origin)
    back = lambda p: from_face(p, src.origin) @ G[:3, :3].T + G[:3, 3]
    spin = lambda n: _up(n) @ G[:3, :3].T
    worn = []
    for c in (collar, *others):
        q, turn = pose(c.mdl, dst.mdl, c.mdl.verts["pos"].astype(float))
        worn.append([q, np.einsum("nij,nj->ni", turn, c.mdl.verts["normal"].astype(float))])
    bare = [[] if own else neck_skin(c) for c in (collar, *others)]
    dressed = clothed(src)  # goes with the clothes it came with, and not with others
    skin_ = src.face.tris[~dressed[src.face.tris].any(1)]
    cloths, throats = [], []
    for c, (q, _), skin in zip((collar, *others), worn, bare):
        t = _cloth(c)
        fixed = c.mdl.bone_mask("Head1") > 0.9  # hats
        cloths.append(face(q)[t[~fixed[t].all(1)]])
        throats += [face(q)[t] for _, t in skin]
    if own and dressed.any():
        cloths[0] = np.concatenate([cloths[0], to_face(warped, src.origin)[src.face.tris[dressed[src.face.tris].all(1)]]])
    shape = head.warp.dome.neck if head.warp.dome is not None and head.warp.dome.nape else neck(src, head.warp, to_face(warped, src.origin))
    # Someone in another of their own outfits: there is nothing to adjust as long as the neck is as it was.
    same = own or dst.path.rsplit("/", 1)[1] == src.path.rsplit("/", 1)[1]
    fit = necks.Fit(shape, cloths, np.concatenate(throats) if throats else None, same, same and not head.warp.bare, to_face(warped, src.origin)[np.concatenate([skin_, *(t for _, t in neck_skin(src))])])
    x, n = to_face(warped, src.origin), head.normal if normal is None else normal
    ids = np.unique(np.concatenate([src.mdl.meshes[i].tris.ravel() for i, k in enumerate(src.kinds) if k in ("face", "hair", "hat", "detail")]
                                   + [t.ravel() for _, t in neck_skin(src)]))
    ids = ids[~dressed[ids]]
    y = x.copy()
    y[ids] = fit.move(x[ids])
    if own:  # in front of the cover at the back nothing was wrong
        up, az, _ = fit.neck.find(x)
        front = np.abs(az) < np.radians(head.warp.dome.side[0] - 5 if head.warp.dome is not None else 180)
        y[front] = x[front]
    else:
        y[dressed] = fit.hide(x[dressed])
    # There is nothing to close off where the skin goes all the way down, as on most bodies with a bare neck. Alyx's and Eli's doesn't.
    lined = [None if own or fit.round and not _own_neck(c) else fit.line(t) for c, t in zip((collar, *others), cloths)]
    comes = neck_skin(src)
    if not own:  # a throat that belongs to the head's old body comes along, and the chest below it stays behind
        up, az, _ = fit.neck.find(x)
        high = up > np.interp(az, necks.AZ, np.minimum(fit.top - 1.2, fit.deep - 0.8), period=2 * np.pi)
        comes = [(i, t[high[t].all(1)]) for i, t in comes]
        chest = np.unique(np.concatenate([[], *(t.ravel() for _, t in comes)])).astype(int)
        y[chest] = fit.narrow(y[chest])
    shown = [skin_] + [t for _, t in comes]
    covers = [e for e in head.extras if e.look == "skin"]
    plain = fit.settle(np.concatenate([y[t] for t in shown] + [fit.move(e.pos)[e.tris] for e in covers]), 0.25 if comes and not own else 9.0)
    f = np.unique(np.concatenate([t.ravel() for t in shown]))
    y[f] = fit.sink(y[f])
    lit = n.copy()
    lit[ids] = fit.light(x[ids], n[ids])
    if not own and len(chest):
        up, az, _ = fit.neck.find(y[chest])
        top = np.interp(az, necks.AZ, fit.top, period=2 * np.pi)
        lit[chest] += (fit.normal(y[chest]) - lit[chest]) * morph.smoothstep(top + 3, top, up)[:, None]
        lit[chest] /= np.maximum(np.linalg.norm(lit[chest], axis=1, keepdims=True), 1e-9)
    pos = warped.astype(float).copy() if own else back(y)
    if own:
        moved = np.linalg.norm(y - x, axis=1) > 1e-6  # the rest stays exactly where it was
        pos[moved] = from_face(y[moved], src.origin)
    at = Placed(dst, pos, spin(lit), G, [i for i, k in enumerate(src.kinds) if k not in ("body", "glasses") and k not in head.hidden and len(src.mdl.meshes[i].tris)],
                fit, [], worn, [collar, *others], face)
    pieces = []
    beside_ = [(e.tris, back(fit.sink(fit.move(e.pos))), spin(fit.light(e.pos, e.normal)), e.uv, e.texture) for e in covers]
    if not own:
        for i, t in comes:
            tex = sheet(src, i, head)
            used, inv_ = np.unique(t, return_inverse=True)
            pieces.append(Fill("throat", pos[used], at.normal[used], src.mdl.verts["uv"][used].astype(float), inv_.reshape(-1, 3), tex[..., :3]))
        beside_ += [(p.tris, p.pos, p.normal, p.uv, p.texture) for p in pieces]
    if plain is not None:
        p, m, uv, t = plain
        pieces.append(Fill("neck", back(p), spin(m), uv, t, None))
    for j, (c, skin) in enumerate(zip((collar, *others), bare)):
        q, m = worn[j]
        for _, t in skin:
            i = np.unique(t)
            w, k = fit.meet(face(q[i]))
            q[i] = back(w)
            m[i] += (spin(fit.normal(w)) - m[i]) * k[:, None]
            m[i] /= np.maximum(np.linalg.norm(m[i], axis=1, keepdims=True), 1e-9)
        mine = [_blend(p, head, src, pos, at.normal, c, q, m, beside_) if p.texture is None else p for p in pieces]
        mine = [_within(p, head, src, G) for p in mine]
        if lined[j] and (cloth := _lining(lined[j], c)):
            mine.append(replace(cloth, pos=back(cloth.pos), normal=spin(cloth.normal)))
        at.fills.append(mine)
    return at


def alone(head):
    """A head without any body, as s&box wants it: (its vertices and normals, pieces to add), in face space. Some stop at the jaw,
    because the game has the rest under clothes or as part of the body. They get a neck."""
    b, x, n = head.base, head.pos, head.normal
    dressed, skin = clothed(b), neck_skin(b)
    fit = necks.Fit(head.warp.dome.neck if head.warp.dome is not None and head.warp.dome.nape else neck(b, head.warp, x), [], None, True, True)
    up = fit.neck.find(x)[0]
    skin = [(i, t) for i, t in ((i, t[(up[t] > -7).all(1)]) for i, t in skin) if len(t)]
    y = x.copy()
    y[dressed] = fit.hide(x[dressed])
    covers = [e for e in head.extras if e.look == "skin"]
    plain = fit.settle(np.concatenate([x[_bare_face(b)], *(x[t] for _, t in skin), *(e.pos[e.tris] for e in covers)]))
    if not dressed.any() and not skin and (plain is None or (fit.end > -4).mean() < 0.15):
        return x, n, []
    f = np.unique(np.concatenate([_bare_face(b), *(t for _, t in skin)]))
    y[f] = fit.sink(y[f])
    fills = []
    for i, t in skin:
        used, inv = np.unique(t, return_inverse=True)
        fills.append(Fill("throat", y[used], n[used], b.mdl.verts["uv"][used].astype(float), inv.reshape(-1, 3), sheet(b, i, head)[..., :3]))
    if plain is None:
        return y, n, fills
    p, m, uv, t = plain
    out = lambda a: from_face(a, b.origin)
    piece = _blend(Fill("neck", out(p), _up(m), uv, t, None), head, b, out(y), _up(n), b, out(y), _up(n),
                   [(e.tris, out(e.pos), _up(e.normal), e.uv, e.texture) for e in covers])
    m = piece.normal
    return y, n, [*fills, replace(piece, pos=p, normal=np.stack([m[:, 0], m[:, 2], -m[:, 1]], 1))]


def _cloth(b: Base):
    """Triangles of everything a body wears."""
    out = []
    skin = dict(bare_skin(b))
    for i in body_meshes(b):
        t = b.mdl.meshes[i].tris
        if i in skin:
            n = len(b.pos)
            key = lambda a: (np.sort(a, 1).astype(np.int64) @ [n * n, n, 1])
            t = t[~np.isin(key(t), key(skin[i]))]
        out.append(t)
    return np.concatenate(out or [np.zeros((0, 3), int)])


def _bare_face(b: Base):
    """Triangles of the face mesh without any clothing."""
    c = clothed(b)
    return b.face.tris[~c[b.face.tris].any(1)]


@lru_cache(maxsize=1)
def _hinge():
    """How the game's one shaved neck turns with the head: places on it, by height and direction, and what each moves with."""
    from scipy.spatial import cKDTree

    b = base_mod.load("male_04")
    ids = np.unique(b.face.tris)
    n = necks.Neck(necks._guide()[0], b.lms[152, 1])
    up, az, r = n.find(b.pos[ids])
    k = (up < 8) & (np.abs(r - n.radius(up, az)) < 0.8) & ((up < 0) | (np.abs(az) > 1.2))
    return cKDTree(np.c_[up, np.abs(az) * 5][k]), _sway(b.mdl, b.mdl.bone_names, ids[k])


def _sway(m, names, ids):
    """How much vertices of model m move with each of the bones named, (n, bones)."""
    v = m.verts[ids]
    out = np.zeros((len(ids), len(names)))
    for j in range(3):
        for b in np.unique(v["bone"][:, j]):
            k = (v["bone"][:, j] == b) & (v["nbones"] > j)
            p = b  # a bone the other lacks moves with its parent
            while p >= 0 and m.bone_names[p] not in names:
                p = m.bone_parent[p]
            if p >= 0:
                out[np.flatnonzero(k), names.index(m.bone_names[p])] += v["weight"][k, j]
    return out / np.maximum(out.sum(1, keepdims=True), 1e-6)


def sway(at: Placed, p, skins):
    """(bones, weights) for points p on the finished neck, in dst's model space: like the skin right beside them, and otherwise like any neck.
    skins: [(model, vertex numbers, positions)] of the skin there is."""

    names = at.dst.mdl.bone_names
    tree, guide = _hinge()
    up, az, _ = at.fit.neck.find(at.face(p) - [0, 0, at.fit.shift])
    far, i = tree.query(np.c_[up, np.abs(az) * 5], k=12)
    w = np.exp(-((far / (0.5 + far[:, :1])) ** 2))
    gives = base_mod.load("male_04").mdl.bone_names
    usual = np.zeros((len(p), len(names)))
    for x, much in zip(gives, ((guide[i] * w[..., None]).sum(1) / w.sum(1)[:, None]).T):
        usual[:, names.index(x if x in names else HEAD_BONE)] += much
    x = np.concatenate([q for *_, q in skins])
    own = np.concatenate([_sway(m, names, ids) for m, ids, _ in skins])
    got, far = _average(p * base_mod.UNIT, x * base_mod.UNIT, own)
    k = (1 - morph.smoothstep(0.3, 1.8, far))[:, None]
    out = got * k + usual * (1 - k * got.sum(1, keepdims=True))
    bones = np.argsort(-out, 1)[:, :3]
    w = np.take_along_axis(out, bones, 1)
    return bones, w / w.sum(1, keepdims=True)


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


def _chest(head, collar: Base, q, n):
    """Bare skin that belongs to the body. q, n: its vertices and normals."""
    return [(t, q, n, collar.mdl.verts["uv"], sheet(collar, i, head)) for i, t in neck_skin(collar) if i in collar.textures]


def _shades(sheets, near=None):
    """Points spread over skin with the normal and colour there, averaged over a little skin rather than a single pore.
    sheets: [(triangles, positions, normals, uv, texture)]. near: a function saying which triangle middles matter."""
    from scipy.ndimage import map_coordinates

    k = np.array([(i, j) for i in range(5) for j in range(5 - i)]) / 4
    k = np.c_[1 - k.sum(1), k]
    found = []
    for t, x, m, uv, tex in sheets:
        if near is not None:
            t = t[near(x[t].mean(1))]
        x, m, st = (np.einsum("ij,tjk->tik", k, a[t].astype(float)).reshape(-1, a.shape[1]) for a in (x, m, uv))
        s = max(len(tex) // 256, 1)
        small = tex[: len(tex) // s * s, : tex.shape[1] // s * s, :3]
        small = small.reshape(len(small) // s, s, -1, s, 3).mean((1, 3))
        c = [map_coordinates(small[..., j], ((st % 1) * small.shape[1::-1] - 0.5).T[::-1], order=1, mode="wrap") for j in range(3)]
        found.append((x, m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9), np.stack(c, -1)))
    return tuple(np.concatenate(a) for a in zip(*found))


def _plain_skin(c, tone_, most=0.4, off=0.35):
    """Which colours are skin, not hair. most: how much darker or lighter it may be. off: how far from it in hue."""
    d = np.log(np.maximum(c, 0.02)) - np.log(np.maximum(tone_, 0.02))
    lum = d.mean(1)
    return (lum > -most) & (lum < most + 0.05) & (np.linalg.norm(d - lum[:, None], axis=1) < off)


def _average(q, x, v):
    """Values v known at points x, softly averaged at points q. Returns them with how far the nearest was."""
    from scipy.spatial import cKDTree

    far, i = cKDTree(x).query(q, k=min(32, len(x)))
    w = np.exp(-((far / (0.12 + 0.5 * far[:, :1])) ** 2))
    return (v[i] * w[..., None]).sum(1) / w.sum(1)[:, None], far[:, 0]


def beside(head):
    """A function of points round the head's neck -> (the colour of the head's own skin nearest to them, how far off that is, cm)."""
    b, chin = head.base, head.warp.chin_y
    sheets = [(_bare_face(b), head.pos, head.normal, b.mdl.verts["uv"], head.face_tex)]
    sheets += [(e.tris, e.pos, e.normal, e.uv, e.texture) for e in head.extras if e.name == "scalp"]
    x, _, c = _shades(sheets, lambda m: (m[:, 1] < chin + 6) & (m[:, 2] < -4))
    plain = neck_colour(head).mean((0, 1))
    ok = _plain_skin(c, plain, 0.4, 0.6)
    if ok.sum() < 100:
        return lambda q: (np.broadcast_to(plain, q.shape), np.full(len(q), 9.0))
    return lambda q: _average(q, x[ok], c[ok])


def _blend(piece, head, src, pos, normal, collar, q, m, covers=(), size=128):
    """Colour and light a filler neck like the skin it comes out from under, so the join doesn't show. pos, normal: the vertices of src, its game model. q, m: the collar's.
    covers: more skin on the head, as `_shades` wants it."""
    from scipy.spatial import cKDTree
    from scipy.ndimage import map_coordinates

    p, n, uv, tris = piece.pos, piece.normal, piece.uv, piece.tris
    tree = cKDTree(p)
    at, up, c = _shades([(_bare_face(src), pos, normal, src.mdl.verts["uv"], head.face_tex), *covers] + _chest(head, collar, q, m), lambda x: tree.query(x)[0] < 1.6)
    plain = neck_colour(head)
    tone_ = plain.mean((0, 1))
    if len(at) < 100:
        return replace(piece, texture=plain)
    throat = np.abs(uv[tree.query(at)[1], 0] - 0.5) < 0.18  # shaded there, where elsewhere anything dark is hair
    ok = _plain_skin(c, tone_, 0.3, 0.6) | throat & _plain_skin(c, tone_, 0.7, 0.6)

    def near(q, x, v, rest, reach):
        m, far = _average(q, x, v)
        return m + (rest - m) * morph.smoothstep(*reach, far)[:, None]

    cols = len(np.unique(np.round(uv[:, 0], 5)))
    grid = p.reshape(-1, cols, 3)
    few = size // 4  # the colour changes slowly
    r, a = np.mgrid[:few, :few] / (few - 1)
    q = np.stack([map_coordinates(grid[..., j], [r * (len(grid) - 1), a * (cols - 1)], order=1) for j in range(3)], -1).reshape(-1, 3)
    img = np.broadcast_to(tone_, (few * few, 3))
    if ok.sum() > 30:
        img = near(q, at[ok], c[ok], tone_, (0.5, 1.8))
    full = np.mgrid[:size, :size] * (few - 1) / (size - 1)
    img = np.stack([map_coordinates(img[:, j].reshape(few, few), full, order=1) for j in range(3)], -1) * np.resize(plain / tone_, (size, size, 3))
    # Skin facing the same way lights the same way.
    m = near(p, at, up, n, (0.3, 1.2))
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
    g = morph.smoothstep(0.4, 0.85, (m * n).sum(1))[:, None]
    m = n + (m - n) * g
    return replace(piece, normal=m / np.linalg.norm(m, axis=1, keepdims=True), texture=np.clip(img, 0, 1).astype(np.float32))


def _within(piece, head, src: Base, G=np.eye(4)):
    """Keep the top of a filler neck inside the hat. G carries src's space to the neck's."""
    if not head.warp.hats:
        return piece
    inv = np.linalg.inv(G)
    p = to_face(piece.pos @ inv[:3, :3].T + inv[:3, 3], src.origin)
    high = morph.smoothstep(head.warp.chin_y - 1.5, head.warp.chin_y + 1.0, p[:, 1])[:, None]
    q = from_face(p + (scalp.under_hat(p, head.warp.hats) - p) * high, src.origin)
    return replace(piece, pos=q @ G[:3, :3].T + G[:3, 3])


def _lining(piece, collar: Base) -> Fill | None:
    """The piece from `necks.Fit.line`, in the colour of the cloth around it, in deep shade."""
    p, n, uv, tris = piece
    chin, found = chin_of(collar), []
    for i in body_meshes(collar):
        t = collar.mdl.meshes[i].tris
        x = collar.pos[t].mean(1)
        t = t[(np.hypot(x[:, 0], x[:, 2] + 9) < 16) & (np.abs(x[:, 1] - chin + 4) < 6)]
        if len(t) and i in collar.textures and "skin" not in collar.material(collar.mdl.meshes[i]).lower():
            found.append(_colours(collar.textures[i], collar.mdl.verts["uv"][np.unique(t)]))
    if not found:
        return None
    noise = 1 + np.random.default_rng(2).standard_normal((32, 32, 1)) * 0.06
    return Fill("lining", p, n, uv, tris, np.clip(np.median(np.concatenate(found), 0) * 0.25 * noise, 0, 1).astype(np.float32))


def neck(b: Base, warp, pos) -> necks.Neck:
    """The head's own neck without its hair. pos: its warped vertices."""
    flat = wear.bare(b, b.lms) - b.pos
    return necks.measure(b, pos if warp.bare else pos + flat, warp.target, np.linalg.norm(flat, axis=1), b.key in scalp.NO_EARS)


def tone(head) -> np.ndarray:
    """The head's skin colour, from the photos or else its own cheeks."""
    if head.cmap:
        return head.cmap.dst
    f = np.unique(head.base.face.tris)
    near = f[np.argsort(np.linalg.norm(head.pos[f][:, None] - head.warp.target[[205, 425]], axis=2).min(1))[:24]]
    uv, t = head.base.mdl.verts["uv"][near] % 1, head.face_tex
    return np.median(t[(uv[:, 1] * (len(t) - 1)).astype(int), (uv[:, 0] * (len(t) - 1)).astype(int), :3], 0)


def piece_part(head, name: str) -> str:
    """Which layer of paint goes on a `Fill`: a throat still has the texture of the body it came with."""
    from . import paint

    return "neck" if name == "neck" else paint.body_part(head.base, neck_skin(head.base)[0][0]) if name == "throat" else ""


def painted_piece(head, name: str, tex):
    from . import paint

    part = piece_part(head, name)
    layer = head.paint.get(part) if part else None
    return tex if layer is None else paint.on_clothes(tex, layer, False, paint.size_of(part))


def neck_colour(head) -> np.ndarray:
    """A small plain texture in the head's own neck colour."""
    noise = np.random.default_rng(1).standard_normal((64, 64, 1)) * 0.03
    b, chin = head.base, head.warp.chin_y
    f = np.unique(b.face.tris)
    p = b.pos[f]
    low = f[~clothed(b)[f] & (p[:, 1] < chin - 1.2) & (p[:, 1] > chin - 6) & (p[:, 2] > -9)]
    colour = tone(head) * 0.92
    if len(low) > 12:  # match what it will sit next to
        uv, t = b.mdl.verts["uv"][low] % 1, head.face_tex
        near = np.median(t[(uv[:, 1] * (len(t) - 1)).astype(int), (uv[:, 0] * (len(t) - 1)).astype(int), :3], 0)
        near = 0.5 * near + 0.5 * colour * near.mean() / colour.mean()  # a beard there is greyer than the skin
        colour = np.clip(near, colour * 0.6, colour * 1.25)
    return np.clip(colour * (1 + noise), 0, 1).astype(np.float32)


def body_meshes(b: Base) -> list[int]:
    return [i for i, k in enumerate(b.kinds) if k == "body" and len(b.mdl.meshes[i].tris)]


def skin_meshes(b: Base) -> list[int]:
    """Bare skin that belongs to the body."""
    return [i for i in body_meshes(b) if "skin" in b.material(b.mdl.meshes[i]).lower()]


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


def drape(extra: wear.Extra, b: Base, pos, fit=None):
    """Positions and normals of a piece worn on the head, after resting it on b's clothes. pos: b's vertices in face space."""
    p, n = extra.pos, extra.normal
    if fit is not None and extra.look in ("skin", "hair"):
        p, n = fit.move(p), fit.light(p, n)
        if extra.look == "skin":
            p = fit.sink(p)
    hang = extra.loose > 0.05
    ids = body_meshes(b)
    if hang.any() and ids:
        p = p.copy()
        p[hang] = wear.drape(p[hang], wear.solid(pos, np.concatenate([b.mdl.meshes[i].tris for i in ids])))
    return p, n


def in_face_space(b: Base, G, origin):
    """b's vertices in the head's face space. G carries the head model's space into b's."""
    inv = np.linalg.inv(G)
    return to_face(b.mdl.verts["pos"].astype(float) @ inv[:3, :3].T + inv[:3, 3], origin)


@dataclass
class Scene:
    """What to draw for a preview, in the head's face space."""

    pos: np.ndarray  # the head model's vertices
    normal: np.ndarray
    body: list  # [(pos, normal, uv, tris, stock model, mesh number)], or for a piece made here [(..., "neck", "throat" or "lining", its texture)]
    extras: list  # [(positions, normals)] matching head.extras


def scene(head, body="auto", outfit="group01") -> Scene:
    key, b = head.base.key, head.base
    look = choose(key, body, outfit)
    pos, normal = head.pos, head.normal
    if look is None:
        return Scene(pos, normal, [], [(e.pos, e.normal) for e in head.extras])
    frame = stock(look.frame)
    collar = stock(look.clothes) if look.clothes else frame
    same = look.own and collar.path == b.path
    at = None
    if not look.own or head.warp.bare:
        at = place(head, b, from_face(pos, b.origin), frame if not look.own else b, collar, own=look.own)
    F = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
    parts = []
    if at is None:
        inv = np.linalg.inv(head_shift(b.mdl, collar.mdl))
        q, n = in_face_space(collar, np.linalg.inv(inv), b.origin), collar.mdl.verts["normal"].astype(float) @ inv[:3, :3].T @ F.T
    else:
        inv = np.linalg.inv(at.shift)
        face, turn = (lambda p: to_face(p @ inv[:3, :3].T + inv[:3, 3], b.origin)), (lambda n: n @ inv[:3, :3].T @ F.T)
        pos, normal = face(at.pos), turn(at.normal)
        parts = [(face(f.pos), turn(f.normal), f.uv, f.tris, f.name, f.texture) for f in at.fills[0]]
        q, n = (f(x) for f, x in zip((face, turn), at.clothes[0]))
    if same:  # a neck that belongs to the body moves with the jaw above it
        q, n = pos, normal
    fixed = collar.mdl.bone_mask("Head1") > 0.9  # hair clips belonging to the old head
    for i in body_meshes(collar):
        t = collar.mdl.meshes[i].tris
        if i in _clips(collar) and (not look.own or "hair" in head.hidden or "/group0" in collar.path):  # hats are worn as separate pieces
            t = t[~fixed[t].all(1)]
        parts.append((q, n, collar.mdl.verts["uv"], t, collar, i))
    return Scene(pos, normal, parts, [drape(e, collar, q, at and at.fit) for e in head.extras])
