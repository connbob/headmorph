"""The face on its own: its flat texture, as a picture or a Source material, and the bare face as a 3D file."""
from __future__ import annotations

import base64
import io
from dataclasses import replace

import numpy as np

from . import export_blender, export_gmod, sharing
from .pipeline import Head, credit

TARGETS = ("face_look", "face_png", "face_vtf", "face_glb", "face_obj")


def sheets(head: Head) -> dict[str, np.ndarray]:
    """The finished skin, paint included: the face, and the smooth scalp if the head has one."""
    out = {"face": head.painted_face()[..., :3]}
    return out | {e.name: head.painted(e)[..., :3] for e in head.extras if e.name == "scalp"}


def look(head: Head) -> dict:
    """For the page to show."""
    def picture(a):
        b = io.BytesIO()
        export_gmod._img(a).save(b, "JPEG", quality=93)
        return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()

    return {"sheets": [{"name": k, "size": len(a), "picture": picture(a)} for k, a in sheets(head).items()]}


def pictures(head: Head, slug: str) -> tuple[bytes, str]:
    files = {f"{slug}_{k}.png": export_blender._png(a) for k, a in sheets(head).items()}
    if len(files) == 1:
        return files.popitem()[1], f"{slug}_face.png"
    return sharing.zipped(files), f"{slug}_face_textures.zip"


def material(head: Head, title: str, slug: str) -> bytes:
    """What the game's own exports put on the face, under names of its own, so nothing in the game is replaced."""
    files, folder = {}, f"models/headmorph/{slug}"
    only = replace(head, extras=[e for e in head.extras if e.name == "scalp"])
    export_gmod._materials(only, [(head.base, head.base.face_mesh, "face", "face")], folder, files)
    names = [k[len("materials/") : -4] for k in files if k.endswith(".vmt")]
    files["README.txt"] = README.format(title=title, names="\n".join(f"  {n}" for n in names), credit=credit(head)).strip().encode() + b"\n"
    return sharing.zipped(files)


README = """{title} - face texture, made with headmorph

To use it in Garry's Mod, copy the `materials` folder into garrysmod. It doesn't change any of the
game's own textures. The materials are called:

{names}

The layout is the one Valve's model has, so it fits that head and anything made from it. The see-through
part of face.vtf says where the skin shines, so keep it if you edit the file.

{credit}
"""


def obj(head: Head, title: str, slug: str) -> bytes:
    """The bare face as .obj, .mtl and pictures, which nearly every 3D program opens."""
    lines, mtl, files, at, seen = [f"# {title}, made with headmorph", f"mtllib {slug}_face.mtl"], ["# made with headmorph"], {}, 1, None
    for p in sorted(export_blender.face_pieces(head), key=lambda p: p.object):
        m = p.material
        if p.object != seen:
            lines.append(f"o {(seen := p.object)}")
        lines += ["v %.6f %.6f %.6f" % tuple(x) for x in p.pos] + ["vt %.6f %.6f" % (u, 1 - v) for u, v in p.uv] + ["vn %.4f %.4f %.4f" % tuple(x) for x in p.normal]
        lines += [f"usemtl {m.name}"] + ["f " + " ".join(f"{i}/{i}/{i}" for i in t) for t in (p.tris + at).tolist()]
        at += len(p.pos)
        mtl += [f"newmtl {m.name}", "Kd 1 1 1", "Ks 0.1 0.1 0.1", "Ns 20"]
        if m.texture is not None:
            files[f"{slug}_{m.name}.png"] = export_blender._png(m.texture if m.alpha else m.texture[..., :3])
            mtl += [f"map_Kd {slug}_{m.name}.png"] + ([f"map_d {slug}_{m.name}.png"] if m.alpha else [])
    return sharing.zipped({f"{slug}_face.obj": "\n".join(lines).encode() + b"\n", f"{slug}_face.mtl": "\n".join(mtl).encode() + b"\n"} | files)


def make(head: Head, title: str, target: str) -> tuple[bytes, str]:
    """(file, its name) for one of TARGETS, apart from the first."""
    slug = export_gmod.slugify(title)
    if target == "face_png":
        return pictures(head, slug)
    if target == "face_vtf":
        return material(head, title, slug), f"{slug}_face_source.zip"
    if target == "face_glb":
        return export_blender.glb(export_blender.face_pieces(head), f"{title} face", note=credit(head)), f"{slug}_face.glb"
    return obj(head, title, slug), f"{slug}_face_obj.zip"
