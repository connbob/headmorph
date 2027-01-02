"""s&box export: a wearable head for Facepunch's Human model.

The head ships as a `.clothing` item that hides the Human's own head. s&box bone-merges clothing
and copies any morph whose name matches, so the ARKit-style names below are all that is needed for
the Human's facial animation and lip-sync to drive it.
"""
from __future__ import annotations

import io
import json

import numpy as np

from . import bodies, eyes, fbx, fit, morph, texture, wear
from .base import UNIT
from .export_gmod import _img, slugify
from .morph import LIP_IN_BOT, LIP_IN_TOP
from .pipeline import Head, credit

# Eye midpoint relative to the Human's `head` bone, cm (its "eyes" attachment). X up, Y forward.
EYES_IN_HEAD = np.array([10.25, 7.6, 0.0])
HEAD_HEIGHT = 160.0  # where the head bone sits in the exported file; any value works for merging
SCALE = 0.3937  # the Human's own cm -> inch modifier

# HL2 flex records that already sculpt an ARKit shape on this exact topology: (flex, weight).
FLEXES = {
    "jawOpen": [("AU27", 1.1)],
    "mouthSmile": [("AU12", 1.0)],
    "mouthFrown": [("AU15", 1.0)],
    "mouthUpperUp": [("AU10", 0.9)],
    "mouthLowerDown": [("AU16", 0.8)],
    "mouthStretch": [("AU20", 1.0)],
    "mouthPress": [("AU24", 1.0)],
    "mouthPucker": [("AU18", 1.0)],
    "mouthFunnel": [("AU22", 1.0)],
    "mouthShrugLower": [("AU17", 1.0)],
    "browInnerUp": [("AU1", 1.0)],
    "browOuterUp": [("AU2", 1.0)],
    "browDown": [("AU4", 1.0)],
    "cheekSquint": [("AU6", 1.0)],
    "eyeSquint": [("AU6", 0.6)],
    "noseSneer": [("AU9", 1.0)],
}
SIDED = {"mouthSmile", "mouthFrown", "mouthUpperUp", "mouthLowerDown", "mouthStretch", "mouthPress", "browOuterUp",
         "browDown", "cheekSquint", "eyeSquint", "noseSneer"}
FROM_MODEL = ["cheekPuff", "jawForward", "jawLeft", "jawRight", "mouthLeft", "mouthRight", "mouthDimple_L",
              "mouthDimple_R", "mouthRollLower", "mouthRollUpper", "mouthShrugUpper"]


# Some citizens have very exaggerated flexes; HL2 never plays them at full weight but s&box may.
LIMIT = {"jawOpen": 2.2, "mouthPucker": 0.9, "mouthFunnel": 1.0, "mouthSmile": 1.1, "mouthShrugLower": 0.8,
         "mouthLowerDown": 0.8, "mouthLeft": 1.0, "mouthRight": 1.0}


def flex_fields(head: Head):
    """Every flex as per-vertex deltas in face space, split into left/right halves."""
    m = head.base.mdl
    F = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
    out: dict[tuple[str, str], np.ndarray] = {}
    lids, lids_moved = [], morph.lids(head.warp.sliders)
    for mesh in m.meshes:
        for fx in mesh.flexes:
            d, side = m.flex_deltas(fx)
            d = np.einsum("nij,nj->ni", head.jac[fx.verts], d @ F.T) * UNIT
            if fx.name.startswith(("upper_", "lower_")):
                close, open_, lower = lids_moved
                d = d * (1 - {"close": lower if fx.name.startswith("lower") else close, "open": open_}.get(fx.lid, 0))
                lids.append((fx.name, fx.verts, d))
                continue
            # `side` runs 0..1 across the face and says how much each half of a pair moves a vertex.
            x = head.pos[fx.verts, 0]
            left = 1 / (1 + np.exp(-x / 0.35))
            name = fx.name[:-1] if fx.partner else fx.name
            for s, w in (("L", left), ("R", 1 - left)):
                a = out.setdefault((name, s), np.zeros((len(m.verts), 3)))
                if fx.targets[2] > 1 or not a.any():
                    # Paired records ramp through a half-way shape; the open-ended one is full strength.
                    keep = np.zeros_like(a)
                    keep[fx.verts] = d * w[:, None]
                    others = np.ones(len(a), bool)
                    others[mesh.start : mesh.start + mesh.count] = False
                    keep[others] = a[others]
                    a[:] = keep
    # Upper lids have a closing and an opening record; tell them apart by direction.
    for name, v, d in lids:
        part, s = name.split("_")
        s = "L" if head.pos[v, 0].mean() > 0 else "R"
        way = "down" if d[np.abs(d[:, 1]).argmax(), 1] < 0 else "up"
        a = out.setdefault((f"{part}_{way}", s), np.zeros((len(m.verts), 3)))
        use = np.abs(d).sum(1) > np.abs(a[v]).sum(1)
        a[v[use]] = d[use]
    return out


def morphs(head: Head) -> dict[str, np.ndarray]:
    from scipy.interpolate import RBFInterpolator

    F = flex_fields(head)
    n = len(head.pos)
    zero = np.zeros((n, 3))
    get = lambda name, s: F.get((name, s), zero)
    out = {}
    for name, parts in FLEXES.items():
        sides = {s: sum((get(f, s) * w for f, w in parts), zero.copy()) for s in "LR"}
        if name in SIDED:
            out[name + "_L"], out[name + "_R"] = sides["L"], sides["R"]
        else:
            out[name] = sides["L"] + sides["R"]
    # Shapes HL2 has no flex for come from the ICT face model, carried over at the landmarks.
    M = fit.model()
    idx = {k: i for i, k in enumerate(M["names"])}
    P = head.warp.target[:468]
    m = head.base.mdl
    reach = np.linalg.norm(head.pos[:, None, :2][:, 0] - P[[0]][:, :2], axis=1) < 30
    body = head.pos[:, 1] > head.warp.chin_y - 5
    for name in FROM_MODEL:
        use = [name] if name in idx else [name + "_L", name + "_R"]
        D = sum(M["expression"][idx[u]] for u in use)[:468].copy()
        D[LIP_IN_TOP] = D[LIP_IN_BOT] = (D[LIP_IN_TOP] + D[LIP_IN_BOT]) / 2
        near = np.zeros(n, bool)
        for i, me in enumerate(m.meshes):
            if i == head.base.face_mesh or "mouth" in head.base.material(me).lower():
                near[me.start : me.start + me.count] = True
        near &= reach & body
        f = RBFInterpolator(P, D, kernel="linear", smoothing=0.3, neighbors=40)(head.pos[near])
        dist = np.sqrt(((head.pos[near][:, None] - P[None, ::4]) ** 2).sum(-1)).min(1)
        d = zero.copy()
        d[near] = f * np.exp(-((np.maximum(dist - 1.5, 0) / 2.0) ** 2))[:, None]
        out[name] = d
    for name, d in out.items():
        cap = LIMIT.get(name.removesuffix("_L").removesuffix("_R"))
        peak = np.linalg.norm(d, axis=1).max()
        if cap and peak > cap:
            out[name] = d * (cap / peak)
    # Lids, then gaze. Gaze turns the eyeball itself, because the eyes are skinned to the head bone.
    eye_of = {}
    for i, e in eyes.eye_meshes(head.base):
        me = m.meshes[i]
        sl = slice(me.start, me.start + me.count)
        eye_of["L" if head.pos[sl, 0].mean() > 0 else "R"] = (sl, None)
    for s in "LR":
        close, open_, low_up = get("upper_down", s), get("upper_up", s), get("lower_up", s)
        out[f"eyeBlink_{s}"] = close + 0.5 * low_up
        out[f"eyeWide_{s}"] = open_ + 0.0
        k = 0 if (head.warp.eyes[0][0][0] > 0) == (s == "L") else 1
        c = head.warp.eyes[k][0] + head.warp.eyes[k][1]
        sl = eye_of[s][0]
        rel = head.pos[sl] - c
        outward = 1 if s == "L" else -1
        for name, axis, deg, lid in (("Down", 0, 25, 0.45 * close), ("Up", 0, -22, 0.8 * open_),
                                     ("In", 1, -28 * outward, zero), ("Out", 1, 28 * outward, zero)):
            from .geometry import rodrigues

            r = np.zeros(3)
            r[axis] = np.radians(deg)
            d = np.array(lid, float).copy()
            d[sl] = rel @ rodrigues(r).T - rel
            out[f"eyeLook{name}_{s}"] = d
    return out


def _png(a) -> bytes:
    b = io.BytesIO()
    _img(a).save(b, "PNG")
    return b.getvalue()


_KV = ("<!-- kv3 encoding:text:version{e21c7f3c-8a33-41c5-9977-a76d3a32aa0d} "
       "format:modeldoc30:version{8c2d7a91-9c42-4bf0-883a-5a3b1762d4f1} -->\n")


def _kv3(v, ind=0) -> str:
    t = "\t" * ind
    if isinstance(v, dict):
        rows = "".join(f"{t}\t{k} = {_kv3(x, ind + 1).lstrip()}\n" for k, x in v.items())
        return f"{t}{{\n{rows}{t}}}"
    if isinstance(v, list):
        if all(not isinstance(x, (dict, list)) for x in v):
            return "[ " + ", ".join(_kv3(x) for x in v) + " ]"
        return f"\n{t}[\n" + "".join(f"{_kv3(x, ind + 1)},\n" for x in v) + f"{t}]"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return json.dumps(v)
    return repr(float(v)) if isinstance(v, float) else str(v)


def _vmdl(path: str, remaps: dict[str, str]) -> bytes:
    lod = lambda thr, red, meshes: {
        "_class": "LODGroup", "switch_threshold": thr, "auto_simplify_mode": 0 if meshes else 1,
        "auto_reduction": red, "auto_max_error": 0.0, "auto_lock_border_vertices": True,
        "auto_protect_uv_seams": True, "meshes": meshes}
    children = [
        {"_class": "MaterialGroupList", "children": [{
            "_class": "DefaultMaterialGroup",
            "remaps": [{"from": a + ".vmat", "to": b} for a, b in remaps.items()],
            "use_global_default": False, "global_default_material": "materials/default.vmat"}]},
        {"_class": "RenderMeshList", "children": [{
            "_class": "RenderMeshFile", "name": "LOD0", "filename": path + ".fbx",
            "import_translation": [0.0, 0.0, 0.0], "import_rotation": [0.0, 0.0, 0.0], "import_scale": 1.0,
            "align_origin_x_type": "None", "align_origin_y_type": "None", "align_origin_z_type": "None",
            "parent_bone": "", "import_filter": {"exclude_by_default": False, "exception_list": []}}]},
        {"_class": "ModelModifierList", "children": [{
            "_class": "ModelModifier_ScaleAndMirror", "scale": SCALE, "mirror_x": False, "mirror_y": False,
            "mirror_z": False, "flip_bone_forward": False, "swap_left_and_right_bones": False}]},
        {"_class": "LODGroupList", "children": [lod(0.0, 0.5, ["LOD0"]), lod(20.0, 0.6, []), lod(45.0, 0.4, [])]},
    ]
    root = {"rootNode": {"_class": "RootNode", "children": children, "model_archetype": "",
                         "primary_associated_entity": "", "anim_graph_name": "", "base_model_name": ""}}
    return (_KV + _kv3(root)).encode()


def _vmat(shader: str, params: dict[str, str]) -> bytes:
    rows = "\n".join(f'\t{k} "{v}"' if not k.startswith("F_") else f"\t{k} {v}" for k, v in params.items())
    return f'// Generated by headmorph\n\nLayer0\n{{\n\tshader "shaders/{shader}.shader"\n\n{rows}\n}}\n'.encode()


def _textures(folder, name, tex, alpha=None, bump=None, morphs=False) -> dict[str, bytes]:
    """Material and textures for hair or glasses. alpha: None, "cut" for holes, "blend" for glass."""
    files = {f"{folder}/{name}_color.png": _png(tex[..., :3])}
    p = {"F_MORPH_SUPPORTED": "1"} if morphs else {}
    p |= {"TextureColor": f"{folder}/{name}_color.png", "TextureNormal": "materials/default/default_normal.tga",
          "TextureRoughness": "materials/default/default_rough.tga",
          "TextureAmbientOcclusion": "materials/default/default_ao.tga"}
    if alpha:
        files[f"{folder}/{name}_trans.png"] = _png(np.repeat(tex[..., 3:], 3, 2))
        p |= {"F_RENDER_BACKFACES": "1", "F_ALPHA_TEST" if alpha == "cut" else "F_TRANSLUCENT": "1",
              "TextureTranslucency": f"{folder}/{name}_trans.png"}
    if alpha == "cut":
        p["g_flAlphaTestReference"] = "0.5"
    if bump is not None:
        files[f"{folder}/{name}_normal.png"] = _png(bump[..., :3])
        p["TextureNormal"] = f"{folder}/{name}_normal.png"
    files[f"{folder}/{name}.vmat"] = _vmat("complex", p)
    return files


def build(head: Head, title: str) -> dict[str, bytes]:
    slug = slugify(title)
    folder = f"models/headmorph/{slug}"
    m = head.base.mdl
    uv = m.verts["uv"].astype(float)
    # Face space -> file space (Z up, facing +X), with the head bone lying along its own axes.
    to_world = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)
    bone = np.eye(4)
    bone[:3, 0], bone[:3, 1], bone[:3, 2] = [0, 0, 1], [1, 0, 0], [0, 1, 0]  # X up, Y forward, Z left
    bone[:3, 3] = [0, 0, HEAD_HEIGHT]
    eye_mid = bone[:3, :3] @ EYES_IN_HEAD + bone[:3, 3]
    warped_mid = np.mean([c + s for c, s, _ in head.warp.eyes], 0)
    placed, lit, necks = bodies.alone(head)
    pos = (placed - warped_mid) @ to_world.T + eye_mid
    nrm = lit @ to_world.T
    shapes = morphs(head)

    face = m.meshes[head.base.face_mesh]
    wanted = [("face", face, uv, head.painted_face()[..., :3])]
    for i, me in enumerate(m.meshes):
        if "mouth" in head.base.material(me).lower() and i in head.base.textures:
            wanted.append(("mouth", me, uv, head.base.textures[i][..., :3]))
    for i, e in eyes.eye_meshes(head.base):
        side = "l" if head.pos[m.meshes[i].start, 0] > 0 else "r"
        tex, flat = eyes.flat_eye(head.base, i, e, head.iris, head=head)
        u = uv.copy()
        u[m.meshes[i].start : m.meshes[i].start + m.meshes[i].count] = flat
        wanted.append((f"eye_{side}", m.meshes[i], u, tex))

    for i, me in enumerate(m.meshes):  # hair and hats modelled into the base head
        if head.base.kinds[i] in ("hair", "hat", "detail") and head.shown(i) and len(me.tris) and i in head.base.textures:
            t = head.tinted(i)
            wanted.append((f"{head.base.kinds[i]}_{i}", me, uv, head.base.textures[i] if t is None else t))

    meshes, files, remaps = [], {}, {}
    sheets = [(e, head.painted(e) if e.look == "skin" else None) for e in head.extras]
    sheets += [(wear.Extra(f.name + "_" * (j > 1) + str(j) * (j > 1), f.pos, f.normal, f.uv, f.tris, f.texture, "skin"), f.texture) for j, f in enumerate(necks[::-1])]
    for e, skin in sheets:
        mat = f"headmorph_{e.name}"
        q = (e.pos - warped_mid) @ to_world.T + eye_mid
        meshes.append(fbx.Mesh(f"{slug}_{e.name}", q, e.normal @ to_world.T, e.uv.astype(float), e.tris, mat,
                               {"head": np.ones(len(q))}, {}))
        remaps[mat] = f"{folder}/{e.name}.vmat"
        if e.look == "skin":  # the same finish as the face beside it
            files[f"{folder}/{e.name}_color.png"] = _png(skin[..., :3])
            rough = 1 - head.settings.shine * 0.4
            files[f"{folder}/{e.name}_rough.png"] = _png(np.full((16, 16, 3), rough, np.float32))
            files[f"{folder}/{e.name}.vmat"] = _vmat("skin", {
                "TextureColor": f"{folder}/{e.name}_color.png", "TextureRoughness": f"{folder}/{e.name}_rough.png",
                "TextureNormal": "materials/default/default_normal.tga", "TextureAmbientOcclusion": "materials/default/default_ao.tga",
                "TextureDiffuseFalloff": "materials/default/default_skin_diffusewarp.tga"})
            continue
        files |= _textures(folder, e.name, e.texture, {"hair": "cut", "lens": "blend"}.get(e.look))
    for name, me, u, tex in wanted:
        used, inv = np.unique(me.tris, return_inverse=True)
        mat = f"headmorph_{name}"
        meshes.append(fbx.Mesh(f"{slug}_{name}", pos[used], nrm[used], u[used], inv.reshape(-1, 3), mat,
                               {"head": np.ones(len(used))},
                               {k: (d[used] @ to_world.T) for k, d in shapes.items()}))
        remaps[mat] = f"{folder}/{name}.vmat"
        if name.startswith(("hair_", "hat_", "detail_")):
            files |= _textures(folder, name, tex, "cut" if head.base.see_through(int(name.split("_")[1])) else None, morphs=True)
            continue
        files[f"{folder}/{name}_color.png"] = _png(tex)
        shared = {"F_MORPH_SUPPORTED": "1", "TextureColor": f"{folder}/{name}_color.png",
                  "TextureNormal": "materials/default/default_normal.tga",
                  "TextureAmbientOcclusion": "materials/default/default_ao.tga"}
        if name == "face":
            if head.relief is not None:
                files[f"{folder}/{name}_normal.png"] = _png(head.relief[..., :3])
                shared["TextureNormal"] = f"{folder}/{name}_normal.png"
            files[f"{folder}/{name}.vmat"] = _vmat("skin", shared | {
                "TextureRoughness": f"{folder}/{name}_rough.png",
                "TextureDiffuseFalloff": "materials/default/default_skin_diffusewarp.tga"})
            # The facemap's alpha is Valve's shine mask, which inverts neatly into roughness.
            shine = head.face_tex[..., 3]
            shine = np.clip(shine / max(float(np.percentile(shine, 99)), 1e-3), 0, 1)
            rough = 1 - head.settings.shine * (0.28 + 0.25 * shine)
            files[f"{folder}/{name}_rough.png"] = _png(np.repeat(rough[..., None], 3, 2))
        else:
            files[f"{folder}/{name}.vmat"] = _vmat("complex", shared | {
                "TextureRoughness": "materials/default/default_rough.tga"})
    files[f"{folder}/{slug}.fbx"] = fbx.write(meshes, [fbx.Bone("head", bone)])
    files[f"{folder}/{slug}.vmdl"] = _vmdl(f"{folder}/{slug}", remaps)
    files[f"{folder}/{slug}.clothing"] = json.dumps({
        "Title": title[:60], "Category": "HeadSpecial", "Model": f"{folder}/{slug}.vmdl",
        "HumanAltModel": f"{folder}/{slug}.vmdl", "HumanAltFemaleModel": f"{folder}/{slug}.vmdl",
        "SlotsUnder": "Skin", "SlotsOver": 0, "HideBody": "Head", "DeformationMode": "None",
        "AllowTintSelect": False, "__references": [], "__version": 0}, indent=2).encode()
    thanks = f"\n  {credit(head)}\n" if head.credits else ""
    files["README.txt"] = (README.format(title=title, slug=slug) + thanks).encode()
    return files


README = """{title} - s&box head, made with headmorph

Install
  Copy the `models` folder into your s&box project's Assets folder. The editor compiles it.

Use
  Add {slug}.clothing to a Dresser component (or ClothingContainer) on a player using the Human
  model. It hides the Human's own head and follows its skeleton. Facial animation and lip-sync
  come across automatically because the morph names match.

If the neck shows a gap or overlap, wear something with a collar, or nudge import_translation on
the RenderMeshFile in {slug}.vmdl (centimetres).

Rights
  The mesh topology, hair and mouth textures come from Valve's Half-Life 2 citizens. That is normal
  for Garry's Mod, but do not assume you may publish it on sbox.game. Only publish likenesses of
  people who agreed to it.
"""
