"""Garry's Mod addon: player model and NPC with the finished head, ready to drop in or publish."""
from __future__ import annotations

import hashlib
import re
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image

from . import base as base_mod
from . import bodies, bodyskin, eyes, morph, paint, raster, scalp
from .pipeline import Head, credit
from .source import gma, mdl, vpk, vtf
from .texture import ColourMap

OUTFITS = bodies.OUTFITS


def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:24]
    return s or "head"


def _img(a) -> Image.Image:
    return Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))


def _patched_vmt(text: str, swaps: dict[str, str]) -> str:
    for key, value in swaps.items():
        text = re.sub(rf'("?\${key}"?\s+)"?[^"\s]+"?', lambda m: f'{m[1]}"{value}"', text, flags=re.I)
    return text


def _less_shine(text: str, k: float) -> str:
    """Scale the gloss and edge light of Valve's face material, which look sweaty on photographed skin."""
    for key in ("phongboost", "rimlightboost"):
        text = re.sub(rf'("?\${key}"?\s+)"?([\d.]+)"?', lambda m: f'{m[1]}"{float(m[2]) * k:.3g}"', text, flags=re.I)
    return text


def hand_texture(b, mesh_i, cmap):
    """Recolour the bare hands on the outfit sheet to the subject's skin tone."""
    if cmap is None or mesh_i not in b.textures:
        return None
    mesh, src = b.mdl.meshes[mesh_i], b.textures[mesh_i]
    size = src.shape[0]
    if src.shape[1] != size:
        return None
    w = b.mdl.bone_mask("_Hand", "_Finger")
    parts = [w > 0.5]
    if b.path.rsplit("/", 1)[1] == "eli":  # his neck is on this sheet as well, in a different brown
        parts.append(b.mdl.bone_mask("Neck1", "Head1") > 0.5)
    out = None
    for part in parts:
        tris = mesh.tris[part[mesh.tris].all(1)]
        if not len(tris):
            continue
        uv = b.mdl.verts["uv"]
        ids, _, _ = raster.rasterize(np.c_[(uv % 1) * size, np.zeros(len(uv))], tris, size, size)
        m = raster.gaussian(ids >= 0, 1.5)
        rgb = src[..., :3]
        sel = (ids >= 0) & (rgb.mean(-1) > 0.15)
        if sel.sum() < 200:
            continue
        local = ColourMap(np.median(rgb[sel], 0), cmap.dst)
        skin = local.skinness(rgb) * m
        out = src.copy() if out is None else out
        out[..., :3] += (local(rgb) - rgb) * skin[..., None]
    return out


def skin_sheet(b, mesh_i, head):
    """An outfit texture with its bare skin matched to the subject, or None if it shows none."""
    if b.path.startswith("addon/") and not head.settings.body_skin:
        return None
    tex = _toned(b, mesh_i, head)
    own = b.path == head.base.path
    neck = [t for i, t in bodies.neck_skin(b) if i == mesh_i]
    if not neck or mesh_i not in b.textures or own and not head.warp.bare:
        return tex
    return _beside_head(b, head, neck[0], b.textures[mesh_i] if tex is None else tex)


def _toned(b, mesh_i, head):
    """`skin_sheet`, before the skin right beside the head is matched more closely."""
    if b.path.startswith("addon/"):  # its own head is left as it came unless the photos recoloured it
        if b.path == head.base.path and head.cmap is None:
            return None
        return bodyskin.match(b, mesh_i, (bodies.tone(head) + bodies.neck_colour(head).mean((0, 1))) / 2)
    cmap = head.cmap
    if cmap is None and b.key != head.base.key and not base_mod.is_citizen(b.path.rsplit("/", 1)[1]):
        cmap = ColourMap(None, bodies.tone(head))  # a borrowed body with bare skin of its own
    if cmap is not None and "skin" in b.material(b.mdl.meshes[mesh_i]).lower() and mesh_i in b.textures:
        src = b.textures[mesh_i]
        rgb = src[..., :3]
        warm = (rgb[..., 0] > rgb[..., 2] * 1.25) & (rgb.mean(-1) > 0.15)
        if warm.sum() < 200:
            return None
        local = ColourMap(np.median(rgb[warm], 0), cmap.dst)
        out = src.copy()
        out[..., :3] = rgb + (local(rgb) - rgb) * local.skinness(rgb)[..., None]
        return _match_neck(b, mesh_i, head, _clean_nape(b, mesh_i, head, out), warm)
    if cmap is None and "hair" in head.hidden and "skin" in b.material(b.mdl.meshes[mesh_i]).lower() and mesh_i in b.textures:
        return _clean_nape(b, mesh_i, head, b.textures[mesh_i])
    return hand_texture(b, mesh_i, cmap)


def _beside_head(b, head, t, tex, size=512):
    """Bring a neck that belongs to the body to the colour of the head's skin next to it, and paint out hair drawn on it. t: its triangles."""
    h, w = tex.shape[:2]
    small = np.asarray(Image.fromarray((np.clip(tex[..., :3], 0, 1) * 255).astype("u1")).resize((size, size), Image.BOX), np.float32) / 255
    uv = b.mdl.verts["uv"] % 1
    ids, bary, _ = raster.rasterize(np.c_[uv * size, np.zeros(len(uv))], t, size, size)
    on = ids >= 0
    if on.sum() < 100:
        return tex
    used = np.unique(t)
    up = b.pos[used, 1] - bodies.chin_of(b)
    colour, far = bodies.beside(head)(b.pos[used] + [0, head.warp.chin_y - bodies.chin_of(b), 0])
    of = np.zeros((len(uv), 4), np.float32)
    k = (morph.smoothstep(-16, -6, up) if b.content else morph.smoothstep(-8, -4.5, up)) * (morph.smoothstep(3.5, 0.8, far) if b.path.startswith("addon/") else morph.smoothstep(7, 4, far))  # an addon's skin has the head's colour already
    of[used] = np.c_[colour * k[:, None], k]
    of = raster.blur(raster.interpolate(ids, bary, t, of) * on[..., None], 2.0)
    soft = np.maximum(raster.blur(on.astype(np.float32), 2.0), 1e-3)
    k = np.clip(of[..., 3] / soft, 0, 1)[..., None]
    want = of[..., :3] / np.maximum(of[..., 3:], 1e-3)
    lum = lambda a: np.log(np.maximum(a, 0.02)).mean(-1, keepdims=True)
    hair = np.clip(2 * raster.blur((lum(small) < lum(want) - 0.55).astype(np.float32)[..., 0] * on, 1.5), 0, 1)[..., None] * (k > 0.05)
    small = small + (want - small) * hair
    low = raster.blur(small * on[..., None], size / 50) / np.maximum(raster.blur(on.astype(np.float32), size / 50), 1e-3)[..., None]
    gain = np.exp((np.log(np.maximum(want, 0.02)) - np.log(np.maximum(low, 0.02))) * k)
    edge = np.clip(soft * 1.5, 0, 1)[..., None]
    grow = lambda a: np.stack([np.asarray(Image.fromarray(a[..., c]).resize((w, h), Image.BILINEAR)) for c in range(a.shape[2])], -1)
    gain, edge, hair, want = (grow(np.ascontiguousarray(a, np.float32)) for a in (np.clip(gain, 0.3, 3), edge, hair * k, want))
    out = tex.copy()
    rgb = out[..., :3]
    plain = want / np.maximum(gain, 0.05)
    rgb = rgb + (plain - rgb) * hair * edge
    out[..., :3] = np.clip(rgb * (1 + (gain - 1) * edge), 0, 1)
    return out


def _match_neck(b, mesh_i, head, tex, warm):
    """Bare skin next to the head takes the jaw's colour, however differently Valve shaded it."""
    t = b.mdl.meshes[mesh_i].tris
    p = b.pos[t].mean(1)
    t = t[p[:, 1] > -30]
    h, w = tex.shape[:2]
    ids, _, _ = raster.rasterize(np.c_[(b.mdl.verts["uv"] % 1) * [w, h], np.zeros(len(b.mdl.verts))], t, w, h)
    on = ((ids >= 0) & (raster.gaussian(warm, 2) > 0.3)).astype(np.float32)
    if on.sum() < 200:
        return tex
    want = bodies.neck_colour(head).mean((0, 1))
    weight = raster.blur(on, w / 60)
    low = raster.blur(tex[..., :3] * on[..., None], w / 60) / np.maximum(weight, 1e-3)[..., None]
    lum = np.maximum(low.mean(-1, keepdims=True), 0.02)
    tint = (want / want.mean()) / np.maximum(low / lum, 0.05)  # all of the hue, and part of the way in brightness
    gain = np.clip(tint * (want.mean() / lum) ** 0.6, 0.4, 2.5)
    k = np.clip(raster.blur(on, w / 500) * 1.2, 0, 1)[..., None]
    out = tex.copy()
    out[..., :3] = np.clip(tex[..., :3] * (1 + (gain - 1) * k), 0, 1)
    return out


def _clean_nape(b, mesh_i, head, tex):
    """Alyx has the roots of her hair painted on the back of her body's neck. Paint skin there for anyone else."""
    if not b.path.endswith("alyx") or (head.base.key == "alyx" and "hair" not in head.hidden):
        return tex
    t = b.mdl.meshes[mesh_i].tris
    p = b.pos[t].mean(1)
    t = t[(p[:, 1] > -19) & (p[:, 2] < -5)]
    size = tex.shape[:2]
    uv = b.mdl.verts["uv"] % 1
    ids, _, _ = raster.rasterize(np.c_[uv * size[::-1], np.zeros(len(uv))], t, size[1], size[0])
    skin = bodies.tone(head) * 0.95
    dark = (tex[..., :3].mean(-1) < 0.62 * skin.mean()) & (ids >= 0)
    m = raster.gaussian(dark, 1.5)[..., None]
    m = np.clip(m * 2.2, 0, 1)
    out = tex.copy()
    out[..., :3] = tex[..., :3] * (1 - m) + skin * m
    return out


def _face_to_source(n):
    return np.stack([n[:, 0], -n[:, 2], n[:, 1]], 1)


def _warp(head: Head, b) -> None:
    """Apply the head's warp to a freshly loaded model that has the same head."""
    pos, normal, jac = morph.apply(b, head.warp)
    if head.warp.bare and head.warp.dome is not None:
        pos, normal = scalp.iron(b, pos, normal, head.warp.dome)
    src, n = base_mod.from_face(pos, b.origin), _face_to_source(normal)
    # Untouched vertices keep their exact original values, so body seams stay watertight.
    still = np.linalg.norm(pos - b.pos, axis=1) < 1e-6
    src[still], n[still] = b.mdl.verts["pos"][still], b.mdl.verts["normal"][still]
    F = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)  # source axes -> face axes
    Js = F.T @ jac @ F
    tan = None
    if b.mdl.tangents is not None:
        t = np.einsum("nij,nj->ni", Js, b.mdl.tangents[:, :3].astype(float))
        t -= (t * n).sum(1, keepdims=True) * n
        ln = np.linalg.norm(t, axis=1, keepdims=True)
        tan = np.where((ln > 1e-6) & ~still[:, None], t / np.maximum(ln, 1e-9), b.mdl.tangents[:, :3])
    b.mdl.transform_flexes(Js)
    b.mdl.shorten_lids(morph.lids(head.warp.sliders))
    b.mdl.set_vertices(src, n, tan)
    for e in b.mdl.eyeballs:
        f = base_mod.to_face(e.world, b.origin)
        k = int(np.argmin([np.linalg.norm(f - x[0]) for x in head.warp.eyes]))
        size = head.warp.eye_scale
        b.mdl.set_eyeball(e, base_mod.from_face(head.warp.eyes[k][0] + head.warp.eyes[k][1] + (f - head.warp.eyes[k][0]) * size, b.origin),
                          e.iris_scale / size, e.radius * size)


def _wear(b, extras, draped, G, origin, sway):
    """Hair and glasses as model parts. Hair resting on the shoulders follows them rather than the head. sway: bones and weights for skin."""
    names = b.mdl.bone_names
    head, spine = names.index(bodies.HEAD_BONE), names.index("ValveBiped.Bip01_Spine4")
    parts = []
    for e, (p, n) in zip(extras, draped):
        q = base_mod.from_face(p, origin) @ G[:3, :3].T + G[:3, 3]
        n = _face_to_source(n) @ G[:3, :3].T
        hang = np.clip(e.loose - 0.15, 0, 1) * 0.85
        bones, weights = np.tile([head, spine, 0], (len(q), 1)), np.c_[1 - hang, hang, 0 * hang]
        if e.name == "scalp" and sway:  # its lower part is the back of the neck
            bones, weights = sway(q)
        parts.append(mdl.Part(f"hm_{e.name}", q, n, e.uv, e.tris, bones, weights))
    return parts


def _filler(b, fills, sway):
    """Pieces of neck, and the cloth that closes a wide collar, as model parts."""
    spine, parts = b.mdl.bone_names.index("ValveBiped.Bip01_Spine4"), []
    for f in fills:
        # The cloth is part of the clothes, so it stays with the shoulders.
        bones, weights = sway(f.pos) if f.name != "lining" else (np.tile([spine, 0, 0], (len(f.pos), 1)), np.tile([1.0, 0, 0], (len(f.pos), 1)))
        parts.append(mdl.Part(f"hm_{f.name}", f.pos, f.normal, f.uv, f.tris, bones, weights))
    return parts


def _skins(at, src, c):
    """Skin to take the movement of a neck from. src: the head's model. c: what is worn below it."""
    low = np.unique(bodies._bare_face(src))
    low = low[src.pos[low, 1] < bodies.chin_of(src) + 9]
    found = [(src.mdl, low, at.pos[low])]
    for t in (t for _, t in bodies.neck_skin(c)):
        ids = np.unique(t)
        found.append((c.mdl, ids, at.clothes[[x is c for x in at.worn].index(True)][0][ids]))
    return found


def assemble(head: Head, look: bodies.Look, more=()):
    """Build one game model. Returns it with [(source base, mesh number, material name, role)].
    more: other looks whose clothes it also carries, to change into in the game."""
    key = head.base.key
    own = look.own and all(x.own for x in more)
    b = base_mod.load_model(look.frame, key if own else "body")
    keep_out = [i for i, k in enumerate(b.kinds) if k in head.hidden]
    mats = []
    clothes = base_mod.load_model(look.clothes, "clothes") if look.clothes else None
    wardrobe = [base_mod.load_model(x.clothes or x.frame, "clothes") for x in more]
    collar, sway = clothes or b, None
    turned = lambda v: base_mod.to_face(v.astype(float), 0) / base_mod.UNIT
    if own:
        b.lms = head.base.lms
        _warp(head, b)
        G, origin, at, fills = np.eye(4), b.origin, None, [[]] * (1 + len(more))
        if head.warp.bare:
            at = bodies.place(head, b, b.mdl.verts["pos"].astype(float), b, collar, wardrobe, True, turned(b.mdl.verts["normal"]))
            b.mdl.set_vertices(at.pos, at.normal)
            fills = at.fills
        mats += [(b, i, b.material(me), k) for i, (me, k) in enumerate(zip(b.mdl.meshes, b.kinds)) if i not in keep_out and k != "body"]
        src = b
    else:
        src = base_mod.load_model(base_mod.model_path(key), key)
        src.lms = head.base.lms
        _warp(head, src)
        origin = src.origin
        at = bodies.place(head, src, src.mdl.verts["pos"].astype(float), b, collar, wardrobe, normal=turned(src.mdl.verts["normal"]))
        G = at.shift
        turn = lambda v: np.einsum("nij,nj->ni", at.turn, v.astype(float))
        unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
        keep_out = [i for i, k in enumerate(b.kinds) if k != "body"]
        bodies.tuck(b)
        names = [f"hm_{src.material(src.mdl.meshes[i])}" for i in at.keep]
        b.mdl.graft("head", src.mdl, at.keep, names, at.turn, at.pos, unit(at.normal), unit(turn(src.mdl.tangents[:, :3])))
        mats += [(src, i, n, src.kinds[i]) for i, n in zip(at.keep, names)]
        fills = at.fills
    if at:
        sway = [partial(bodies.sway, at, skins=_skins(at, src, c)) for c in (collar, *wardrobe)]
        if clothes is None and not own:  # a neck that belongs to the body runs into the new one
            ids = np.unique(np.concatenate([[], *(t.ravel() for _, t in bodies.neck_skin(b))]).astype(int))
            p, n = b.mdl.verts["pos"].astype(float), b.mdl.verts["normal"].astype(float)
            p[ids], n[ids] = (x[ids] for x in at.clothes[0])
            b.mdl.set_vertices(p, n)
    own_body = bodies.body_meshes(b)
    if more:
        # The clothes on the frame can't be taken off, so hide them and put every outfit, that one included, on a switch.
        keep_out += own_body
        choices = []
        for j, (c, fill) in enumerate(zip([clothes or b, *wardrobe], fills)):
            if c is not b:
                bodies.tuck(c)
            pos, normal = _dressed(at, j, c, b)
            parts = _filler(b, fill, sway and sway[j])
            mats += [(src, f.texture, f"{p.material}_{j}", "neck") for p, f in zip(parts, fill)]
            for p in parts:
                p.material += f"_{j}"
            for i in bodies.body_meshes(c):
                name = f"hm_{j}_{c.material(c.mdl.meshes[i])}"
                parts.append(c.mdl.piece(i, b.mdl, name, pos, normal))
                mats.append((c, i, name, "body"))
            choices.append(parts)
        b.mdl.add_choices("outfit", choices)
    else:
        for p, f in zip(_filler(b, fills[0], sway and sway[0]), fills[0]):
            b.mdl.add_bodypart(f.name, [p])
            mats.append((src, f.texture, p.material, "neck"))
        if clothes:
            bodies.tuck(clothes)
            keep_out += own_body
            ids = bodies.body_meshes(clothes)
            turn_ = bodies.pose(clothes.mdl, b.mdl, clothes.mdl.verts["pos"].astype(float))[1]
            pos, normal = _dressed(at, 0, clothes, b)
            rot = lambda v: np.einsum("nij,nj->ni", turn_, v.astype(float))
            names = [f"hm_{clothes.material(clothes.mdl.meshes[i])}" for i in ids]
            b.mdl.graft("clothes", clothes.mdl, ids, names, turn_, pos, normal, rot(clothes.mdl.tangents[:, :3]))
            mats += [(clothes, i, n, "body") for i, n in zip(ids, names)]
        else:
            mats += [(b, i, b.material(b.mdl.meshes[i]), "body") for i in own_body]
    for i in keep_out:
        b.mdl.hide_mesh(i)
    if head.extras:
        body = clothes or b
        p = bodies.in_face_space(body, bodies.head_shift(b.mdl, body.mdl) @ G, origin)
        b.mdl.add_bodypart("wear", _wear(b, head.extras, [bodies.drape(e, body, p, at and at.fit) for e in head.extras], G, origin, sway and sway[0]))
    return b, mats


def _dressed(at, j, c, b):
    """Vertices and normals of outfit number j, which is model c, on model b. Bits of its old head are out of sight already."""
    pos, turn = bodies.pose(c.mdl, b.mdl, c.mdl.verts["pos"].astype(float))
    normal = np.einsum("nij,nj->ni", turn, c.mdl.verts["normal"].astype(float))
    ids = np.unique(np.concatenate([[], *(t.ravel() for _, t in bodies.neck_skin(c))]).astype(int)) if at else []
    if len(ids) and c is not b:
        pos[ids], normal[ids] = (x[ids] for x in at.clothes[j])
    return pos, normal


FACE_VMT = """"VertexLitGeneric"
{
	"$basetexture" "x"
	"$bumpmap" "null-bumpmap"
	"$halflambert" "1"
	"$phong" "1"
	"$phongexponent" "12.0"
	"$phongboost" "0.8"
	"$phongfresnelranges" "[0.1 0.5 1]"
	"$basemapalphaphongmask" "1"
	"$phongexponenttexture" "models/humans/facemap_phong"
	"$phongtint" "[0.7 0.8 0.9]"
	"$rimlight" "1"
	"$rimlightboost" "3"
	"$rimlightexponent" "4"
	"$rimmask" "1"
}
"""


def _vmt(shader, **keys) -> bytes:
    return (f'"{shader}"\n{{\n' + "".join(f'\t"${k}" "{v}"\n' for k, v in keys.items()) + "}\n").encode("latin1")


def _carry(text, c, matdir, files) -> str:
    """Bring along the textures a material uses from an addon, which whoever gets this export may not have."""
    mine = getattr(c, "addon", None)
    if mine is None:
        return text

    def swap(m):
        path = f"materials/{m[2]}".replace("\\", "/").replace("//", "/").lower().removesuffix(".vtf") + ".vtf"
        if path not in mine.files:
            return m[0]
        name = f"{matdir}/a_{hashlib.sha1(path.encode()).hexdigest()[:10]}"
        files.setdefault(f"materials/{name}.vtf", mine.read(path))
        return f'{m[1]}"{name}"'

    return re.sub(r'("?\$\w+"?[ \t]+)"?([\w\\/. \-]*[\w\-])"?', swap, text)


def _materials(head: Head, mats, matdir, files):
    for b, i, name, role in mats:
        c = b.files
        name = name.replace("\\", "/").lower()
        out, ours, grafted = f"materials/{matdir}/{name}", f"{matdir}/{name}", name.startswith("hm_")
        if role == "neck":
            i = bodies.painted_piece(head, name[3:].split("_")[0], i)
            files[f"{out}.vtf"] = vtf.write(_img(i), clamp=True)
            files[f"{out}.vmt"] = _vmt("VertexLitGeneric", basetexture=ours, halflambert=1)
            continue
        me = b.mdl.meshes[i]
        vmt = base_mod.find_texture(c, b.mdl, b.material(me), ".vmt")
        if vmt is None or f"{out}.vmt" in files:
            continue
        text = _carry(base_mod.material_text(c, vmt), c, matdir, files)
        if role == "face":
            text = text if base_mod.is_citizen(head.base.key) else FACE_VMT
            swaps = {"basetexture": ours}
            files[f"{out}.vtf"] = vtf.write(_img(head.painted_face()))
            if head.relief is not None:
                files[f"{out}_n.vtf"] = vtf.write(_img(head.relief), normal=True)
                swaps["bumpmap"] = f"{ours}_n"
            text = _less_shine(_patched_vmt(text, swaps), head.settings.shine)
        elif role == "eye" and head.iris is not None:
            files[f"{out}_iris.vtf"] = vtf.write(_img(eyes.iris_texture(b, me, head.iris)), clamp=True)
            text = _patched_vmt(text, {"iris": f"{ours}_iris"})
        else:
            tex = skin_sheet(b, i, head) if role == "body" else head.tinted(i) if role == "hair" else None
            if role == "body" and (layer := head.paint.get(paint.body_part(b, i))) is not None:
                tex = b.textures[i] if tex is None else tex
                tex = paint.on_clothes(tex, layer, bodies.dyed(b, i), paint.CLOTHES if head.settings.size >= 1024 else max(tex.shape[:2]))
            if tex is not None:
                files[f"{out}.vtf"] = vtf.write(_img(tex))
                text = _patched_vmt(text, {"basetexture": ours})
            elif not grafted and b.content is None:
                continue  # Valve's own material still applies
        files[f"{out}.vmt"] = text.encode("latin1")
    for e in head.extras:  # hair and glasses
        out, ours = f"materials/{matdir}/hm_{e.name}", f"{matdir}/hm_{e.name}"
        if f"{out}.vmt" in files:
            continue
        files[f"{out}.vtf"] = vtf.write(_img(head.painted(e)))
        if e.look == "skin":  # the same finish as the face beside it
            text = _less_shine(_patched_vmt(FACE_VMT, {"basetexture": ours}), head.settings.shine)
            files[f"{out}.vmt"] = text.encode("latin1")
        elif e.look == "lens":
            files[f"{out}.vmt"] = _vmt("VertexLitGeneric", basetexture=ours, translucent=1, nocull=1, envmap="env_cubemap",
                                       envmaptint="[0.12 0.12 0.12]")
        else:
            solid = {} if e.look in ("frame", "cloth") else dict(alphatest=1, alphatestreference=0.5, nocull=1)
            files[f"{out}.vmt"] = _vmt("VertexLitGeneric", basetexture=ours, halflambert=1, **solid)


ARMS = "models/weapons/c_arms_citizen"


def _arm_paint(head: Head, m, look) -> dict[str, np.ndarray]:
    """Paint on the sleeves and hands, moved to the game's first-person arms `m`, which have textures of their own: {material: paint}."""
    b, out = bodies.stock(look.clothes or look.frame), {}
    at = bodies.pose(b.mdl, m, b.mdl.verts["pos"].astype(float))[0] * base_mod.UNIT
    arm = b.mdl.bone_mask("UpperArm", "Forearm", "_Ulna", "_Wrist", "_Hand", "_Finger") > 0.5
    for i in bodies.body_meshes(b):
        if not (part := paint.body_part(b, i)) in head.paint:
            continue
        layer, t = head.paint.get(part), b.mdl.meshes[i].tris
        for name, reach in (("c_arms_citizen_sleeves", 3.5), ("c_arms_citizen_hands", 1.6)):
            me = next((x for x in m.meshes if m.materials[m.skins[0][x.material]] == name), None)
            if me and (got := paint.across(layer, (at, b.mdl.verts["uv"], t[arm[t].all(1)]), (m.verts["pos"] * base_mod.UNIT, m.verts["uv"], me.tris), paint.SIZE, reach)) is not None:
                out[name] = got
    return out


def hands(head: Head, slug, files, look=None) -> str | None:
    """First-person arms in the subject's skin colour, with what is painted on theirs. Returns their model path. look: what the player wears."""
    c = vpk.find_content()
    if not c.has(ARMS + ".mdl"):
        return None
    m = mdl.load(c, ARMS)
    painted = _arm_paint(head, m, look) if look else {}
    if head.cmap is None and not painted:
        return None
    name, matdir = f"headmorph/{slug}/hands", f"models/headmorph/{slug}"
    for what in ("c_arms_citizen_hands", "c_arms_citizen_sleeves"):
        recolour = head.cmap is not None and what == "c_arms_citizen_hands"
        if not recolour and what not in painted:
            continue
        p = f"materials/{ARMS}/{what}"
        tex, vmt = np.asarray(vtf.read(c.read(p + ".vtf")), np.float32) / 255, c.read(p + ".vmt").decode("latin1")
        if recolour:
            rgb = tex[..., :3]
            local = ColourMap(np.median(rgb[rgb.mean(-1) > 0.15], 0), head.cmap.dst)
            tex = np.dstack([local(rgb), tex[..., 3:]])
        if what in painted:
            tex = paint.on_clothes(tex, painted[what], "sleeves" in what, paint.SIZE)
        files[f"materials/{matdir}/{what}.vtf"] = vtf.write(_img(tex))
        files[f"materials/{matdir}/{what}.vmt"] = _patched_vmt(vmt, {"basetexture": f"{matdir}/{what}"}).encode("latin1")
    m.add_material_dir(matdir.replace("/", "\\") + "\\")
    m.rename(name + ".mdl")
    files[f"models/{name}.mdl"], files[f"models/{name}.vvd"] = m.finish()
    for ext in (".dx90.vtx", ".phy"):
        if c.has(ARMS + ext):
            files[f"models/{name}{ext}"] = c.read(ARMS + ext)
    return f"models/{name}.mdl"


# What else can be listed in the game's NPC menu: label, addition to the name, and how it is set up. The game's own resistance and
# enemy rebel are made the same way. 131080 is a medic who drops a health kit.
GUNS = '{ "weapon_smg1", "weapon_pistol", "weapon_ar2", "weapon_shotgun" }'
NPCS = {
    "friendly": ("Friendly, unarmed", "", {"SquadName": "resistance"}, '{ "" }', 0),
    "rebel": ("Friendly, armed", "armed", {"SquadName": "resistance"}, GUNS, 0),
    "medic": ("Friendly medic, armed", "medic", {"SquadName": "resistance"}, '{ "weapon_smg1", "weapon_pistol" }', 131080),
    "hostile": ("Hostile, armed", "hostile", {"SquadName": "overwatch", "Hostile": "1"}, GUNS, 0),
    "brawler": ("Hostile, crowbar only", "hostile, crowbar", {"SquadName": "overwatch", "Hostile": "1"}, '{ "weapon_crowbar" }', 0),
}


def _npc(slug, name, model, kind):
    _, suffix, keys, weapons, flags = NPCS[kind]
    label = f"{name} ({suffix})" if suffix else name
    keys = ", ".join(['citizentype = "4"', *(f'{k} = "{v}"' for k, v in keys.items())])
    return [f'list.Set("NPC", "headmorph_{slug}{"" if kind == "friendly" else "_" + kind}", {{', f'\tName = "{label}",', '\tClass = "npc_citizen",',
            f'\tModel = "{model}",', '\tCategory = "Headmorph",', f"\tKeyValues = {{ {keys} }},", *([f"\tSpawnFlags = {flags},"] if flags else []),
            f"\tWeapons = {weapons}", "})"]


def _as_painted(head: Head, npc: bodies.Look, player: bodies.Look) -> bodies.Look:
    """Some NPCs wear another cut of the same outfit than the player, which has other places on the picture. If it is painted, they dress alike."""
    (a, b) = (x.clothes or x.frame for x in (npc, player))
    if a.rsplit("/", 1)[1] == b.rsplit("/", 1)[1] or "/group0" not in b:
        return npc
    worn = bodies.stock(b)
    if not any(paint.body_part(worn, i) in head.paint for i in bodies.body_meshes(worn)):
        return npc
    return bodies.Look(npc.frame, x if base_mod.exists(x := b.replace("models/player/", "models/humans/")) else b, npc.own)


def build(head: Head, title: str, outfit="group01", body="auto", more=(), npcs=("friendly",), slug=None) -> dict[str, bytes]:
    """more: other outfits the player model can change into. npcs: which of `NPCS` to list. slug: a name for its files, if not the title's."""
    if outfit not in OUTFITS or any(o not in OUTFITS for o in more):
        raise ValueError("unknown outfit")
    if body not in bodies.BODIES and not body.startswith("addon:"):
        raise ValueError("unknown body")
    slug = slug or slugify(title)
    files: dict[str, bytes] = {}
    models, worn = {}, bodies.choose(head.base.key, body, outfit, "player")
    for kind in ("player", "npc") if npcs else ("player",):
        look = bodies.choose(head.base.key, body, outfit, kind)
        if look is None:
            continue
        if kind == "npc" and worn:
            look = _as_painted(head, look, worn)
        others = [x for o, x in bodies.choices(head.base.key, body, more) if o != outfit] if kind == "player" else []
        name = f"headmorph/{slug}/{kind}"
        matdir = f"models/headmorph/{slug}/{kind}"
        b, mats = assemble(head, look, others)
        # Our folder is searched first, so reusing Valve's material names overrides them per model.
        _materials(head, mats, matdir, files)
        b.mdl.add_material_dir(matdir.replace("/", "\\") + "\\")
        b.mdl.rename(name + ".mdl")
        if any(e.look == "lens" for e in head.extras):
            b.mdl.set_flag(mdl.TRANSLUCENT_TWOPASS)
        files[f"models/{name}.mdl"], files[f"models/{name}.vvd"] = b.mdl.finish()
        files[f"models/{name}.dx90.vtx"] = bytes(b.mdl.vtx)
        c, frame = base_mod.where(look.frame)
        if c.has(frame + ".phy"):
            files[f"models/{name}.phy"] = c.read(frame + ".phy")
        for x in b.mdl.includes() if b.content else ():
            # Animations that came with the addon. Never its copies of the game's own, which would replace them for everyone.
            for part in (x, x[:-4] + ".ani"):
                if part in c.addon.files and not vpk.find_content().has(part):
                    files[part] = c.read(part)
        models[kind] = f"models/{name}.mdl"
    _share(files)

    safe = re.sub(r'[\\"\n\r]', "", title)[:60] or "Headmorph"
    lua = ["-- Generated by headmorph"]
    if head.credits:
        lua.append("-- " + credit(head))
    if "player" in models:
        arms = hands(head, slug, files, worn) or ARMS + ".mdl"
        lua += [f'player_manager.AddValidModel("{safe}", "{models["player"]}")',
                f'player_manager.AddValidHands("{safe}", "{arms}", 0, "0000000")',
                f'list.Set("PlayerOptionsModel", "{safe}", "{models["player"]}")']
    for kind in NPCS:
        if "npc" in models and kind in npcs:
            lua += _npc(slug, safe, models["npc"], kind)
    files[f"lua/autorun/headmorph_{slug}.lua"] = ("\n".join(lua) + "\n").encode()
    return files


def _share(files):
    """The player and NPC use many identical textures, so keep one copy of each."""
    first, moved = {}, {}
    for k in [k for k in files if k.endswith(".vtf")]:
        same = first.setdefault(files[k], k)
        if same != k:
            moved[k[len("materials/") : -4]] = same[len("materials/") : -4]
            del files[k]
    for k in [k for k in files if k.endswith(".vmt")]:
        text = files[k].decode("latin1")
        for old, new in moved.items():
            text = text.replace(f'"{old}"', f'"{new}"')
        files[k] = text.encode("latin1")


def package(files: dict[str, bytes], title: str) -> bytes:
    return gma.write(title, files)


def install(files: dict[str, bytes], title: str, addons: Path | None = None) -> Path:
    """Write a loose addon folder into the local GMod install, replacing a previous export."""
    addons = addons or vpk.gmod_addons_dir()
    if addons is None:
        raise FileNotFoundError("Garry's Mod is not installed on the machine running headmorph.")
    root = addons / f"headmorph_{slugify(title)}"
    for name, data in files.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    for old in (root / "lua/autorun").glob("headmorph_*.lua"):  # heads that were in this pack last time
        if f"lua/autorun/{old.name}" not in files:
            old.unlink()
    return root
