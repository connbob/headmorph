"""Hair, heads, bodies and accessories from Garry's Mod addons on this computer, installed or brought in from a file.
Nothing is downloaded.

Only the start of each model is read to see what is in it. Looking still takes a while with many addons, so it happens in the
background, only when asked, and the list is remembered until the addons change.
"""
from __future__ import annotations

import hashlib
import json
import re
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from . import base, paths, scalp
from .base import UNIT
from .source import addons, mdl, vpk, vtf

_VERSION = 11
KINDS = ("hair", "head", "body", "wear")
_HAIR = re.compile(r"(?<!c)hair(?!y)", re.I)  # hair, not chair or a hairy arm
_NOT = re.compile(r"beard|facial|moust|mustache|goatee|stubble|brow|lash|scalp|c_arms|weapon|arms?_|vehicle|furniture|salon|dryer|brush|wheelchair|clip", re.I)
_WORN = re.compile(r"player|human|character|survivor|citizen|npc|pm|people|male", re.I)
_FEMALE = re.compile(r"female|girl|woman|women|lady|(^|[/_])fem([/_]|$)|f_anm", re.I)
# Sorts of accessory by the name of their material, the first that fits.
_WEAR = [("hat", re.compile(r"(?<!t)hat(?![a-z])|(?<![a-z])cap(?![a-z])|(patrol|police|ball|army|military|flat|snow|trucker)cap|helm(?![a-df-z])|beret|beanie|fedora|sombrero|tiara|crown(?![a-z])|turban|headwear", re.I)),
         ("mask", re.compile(r"mask|balaclava|bandana|respirator", re.I)),
         ("other", re.compile(r"goggle|headset|headphone|earring|earpiece|headband|monocle", re.I)),
         ("glasses", re.compile(r"glasses|glasslens|shades\d?(?![a-z])|aviator|spectacle|eyewear", re.I))]
_ALONE = re.compile(r"vehicle|/cars?|tdm|props?_|/props|fract|table|bottle|magnif|weapon|/w_|/v_|gib|broken|window|_hud|capsule|kitchen|whiskey|wine|drink|crown_|_crown|foot|render|vic|sky|tardis", re.I)  # not worn, whatever the name says
_ON_HEAD = re.compile(r"face|head|eye|hair|mouth|teeth|tongue|brow|lash|beard|lip|iris|cornea|pupil", re.I)
MOST = 30000  # vertices in one hairstyle or accessory
_EACH = 60  # of one kind, from one addon

state = {"running": False, "done": 0, "total": 0, "found": None, "error": None}
_lock = threading.Lock()


def _open(path):
    return addons.read_gma(path) if path.is_file() else addons.read_folder(path)


@dataclass
class Heading:
    """What the start of a model file says about it."""

    bones: list[str]
    names: list[str]  # materials
    meshes: list[tuple]  # (material, vertices, (part of the body, alternative for it))
    eyes: int  # eyeballs, as the model first appears
    flexes: int
    includes: list[str]  # models it takes animations from


def _heading(data: bytes) -> Heading:
    i = lambda o, n=1: struct.unpack_from(f"<{n}i", data, o)
    text = lambda o: data[o : data.index(b"\0", o)].decode("latin1")
    if data[:4] != b"IDST":
        raise ValueError
    n, at = i(156, 2)
    bones = [text(at + k * mdl.BONE_SIZE + i(at + k * mdl.BONE_SIZE)[0]) for k in range(n)]
    n, at = i(204, 2)
    names = [text(at + 64 * k + i(at + 64 * k)[0]) for k in range(n)]
    nref, _, at = i(220, 3)
    skin = struct.unpack_from(f"<{nref}h", data, at)
    meshes, eyes = [], 0
    nbp, bpo = i(232, 2)
    for b in range(nbp):
        bo = bpo + 16 * b
        _, models, _, mo = i(bo, 4)
        for m in range(models):
            o = bo + mo + m * mdl.MODEL_SIZE
            count, mesho = i(o + 72, 2)
            eyes += i(o + 100)[0] if m == 0 else 0
            for k in range(count):
                mat, _, nv = i(o + mesho + k * mdl.MESH_SIZE, 3)
                meshes.append((names[skin[mat]], nv, (b, m)))
    n, at = i(336, 2)
    includes = [text(at + 8 * k + i(at + 8 * k + 4)[0]).lower().replace("\\", "/") for k in range(n)]
    return Heading(bones, names, meshes, eyes, i(260)[0], includes)


_bare = lambda name: name.replace("\\", "/").rsplit("/", 1)[-1].lower()


def _label(path, mat="", want=None) -> str:
    words = [_bare(mat), path.rsplit("/", 1)[-1].removesuffix(".mdl")]
    name = next((w for w in words if want and want(w) and len(w) > 3), words[1])
    if re.fullmatch(r"(sun)?glass(es)?[_ ]?(lens(es)?|frames?|s)?\d*", name, re.I):  # named after one half of the pair
        name = "Sunglasses" if name.lower().startswith("sun") else "Glasses"
    return re.sub(r"[_\-]+", " ", name).strip().capitalize()[:40]


def sort_of(name: str) -> str | None:
    """hat, mask, glasses or other for the name of an accessory's material, else None."""
    if _HAIR.search(name) or re.search(r"hoodie|headcrab", name, re.I):
        return None
    return next((k for k, r in _WEAR if r.search(_bare(name))), None)


def kind_of(name: str, known, on_head: float) -> str:
    """See `Base.kinds`. on_head: the share of the mesh that moves with the head."""
    name = _bare(name)
    if known or on_head < 0.45:
        return known or "body"
    if re.search(r"mouth|teeth|tongue|gum", name):
        return "mouth"
    if _HAIR.search(name) and not _NOT.search(name):
        return "hair"
    return {"hat": "hat", "mask": "hat", "other": "hat", "glasses": "glasses"}.get(sort_of(name), "glasses" if "glass" in name else "detail")


@lru_cache(maxsize=1)
def _game():
    """(names of the game's own materials, the shapes of its own people)."""
    c = vpk.find_content()
    have = {n.rsplit("/", 1)[-1].rsplit(".", 1)[0] for v in c.vpks for n in v.entries if n.startswith("materials/")}
    people = set()
    for v in c.vpks:
        for n in v.entries:
            if n.endswith(".mdl") and n.startswith(("models/humans/", "models/player/")):
                try:
                    h = _heading(c.read(n))
                except (ValueError, IndexError, struct.error, KeyError, FileNotFoundError):
                    continue
                people |= {_about(_clothes(h)), *(_shape(m, nv) for m, nv, _ in h.meshes if re.search("face", m, re.I))}
    return have, people


def _shape(m, nv, size=""):
    return f"{_bare(m)}|{nv}|{size}"


def _about(meshes) -> str:
    """The same for things that differ only a little in shape, as clothes and hats do to fit each head."""
    size = {}
    for m, nv in meshes:
        size[_bare(m)] = size.get(_bare(m), 0) + nv
    return ",".join(sorted(f"{m}|{round(np.log(max(nv, 1)) * 4)}" for m, nv in size.items()))


def _clothes(h: Heading) -> list:
    return [(m, nv) for m, nv, (_, alt) in h.meshes if alt == 0 and nv and not _ON_HEAD.search(_bare(m)) and not sort_of(m)]


def _search(addon) -> list[dict]:
    """Everything in one addon that headmorph can use. Of those brought in by hand, every character's hair is offered, even if it is only painted on."""
    chosen = addon.path.parent == addons.IMPORTED
    own = {n.rsplit("/", 1)[-1].rsplit(".", 1)[0]: size for n, (_, size) in addon.files.items() if n.endswith((".vmt", ".vtf"))}
    out, seen = [], set()
    count = dict.fromkeys(KINDS, 0)

    def add(kind, n, what, shape, label, **more):
        if (kind, shape) in seen or count[kind] >= _EACH:
            return
        seen.add((kind, shape))
        count[kind] += 1
        tag = hashlib.sha1(f"{addon.path.name}|{n}|{what}".encode()).hexdigest()[:12]
        out.append(dict(id=tag, kind=kind, shape=shape, label=label, file=str(addon.path), title=addon.title[:80], addon=addon.id, model=n[:-4]) | more)

    for n in sorted(n for n in addon.files if n.endswith(".mdl")):
        file = n.rsplit("/", 1)[-1]
        hairy, wearable = bool(_HAIR.search(file)), sort_of(file[:-4])
        if _NOT.search(file) or n.startswith("models/pac/") or addon.files[n][1] > 40_000_000 or n[:-4] + ".vvd" not in addon.files:
            continue
        try:
            h = _heading(addon.read(n))
        except (ValueError, IndexError, struct.error, OSError, KeyError):
            continue
        headed = any(b.endswith("Head1") for b in h.bones)
        whole = headed and all(any(b.endswith(x) for b in h.bones) for x in ("Bip01_Neck1", "Bip01_Spine4", "Bip01_Pelvis", "L_Hand"))
        if not whole and len(h.bones) > 40:
            continue
        # Hair
        hair = {}
        for i, (m, nv, part) in enumerate(h.meshes):
            if nv >= 60 and (_HAIR.search(m) and not _NOT.search(m) or hairy and not headed):
                hair.setdefault(part, (m, []))[1].append((i, nv))
        found = False
        for m, ids in hair.values() if whole and (chosen or _WORN.search(n)) or hairy else ():
            key = ",".join(str(nv) for _, nv in ids)  # the same shape in another colour, or packed again in another addon
            if 200 <= sum(nv for _, nv in ids) <= MOST:
                found = True
                add("hair", n, [i for i, _ in ids], key, _label(n, m, _HAIR.search), meshes=[i for i, _ in ids], worn=headed)
        # Accessories, a set of meshes for each
        things = {}
        for i, (m, nv, part) in enumerate(h.meshes):
            sort = sort_of(m) if whole else wearable
            part = part if whole else 0
            lens = re.search(r"glass|lens", m, re.I) and not re.search("glasses", m, re.I)
            if whole and lens and any(p == part for p, _ in things):  # belongs to the frame, helmet or mask it is listed beside
                sort = sort if (part, sort) in things else next(s for p, s in things if p == part)
            if sort and nv:
                things.setdefault((part, sort), (m, []))[1].append((i, nv))
        if (whole or wearable and not _ALONE.search(n)) and not hairy:
            for (_, sort), (m, ids) in things.items():
                if 40 <= sum(nv for _, nv in ids) <= MOST:
                    key = f"{sort}|" + _about((h.meshes[i][0], nv) for i, nv in ids)
                    add("wear", n, [i for i, _ in ids], key, _label(n, m, sort_of) if whole else _label(n), meshes=[i for i, _ in ids], worn=whole, sort=sort)
        if not whole:
            continue
        have, people = _game()
        real = lambda m: _bare(m) in own or _bare(m) in have
        female = bool(_FEMALE.search(n) or any(_FEMALE.search(x) for x in h.includes))
        first = [(m, nv) for m, nv, (_, alt) in h.meshes if alt == 0 and nv]
        # Heads that can be reshaped, with the game's sort of eyes and a face that moves
        face = next(((m, nv) for m, nv in first if "facemap" in m.lower()), None) or next(((m, nv) for m, nv in first if re.search(r"face|head", _bare(m)) and nv > 300), None)
        if face and h.eyes == 2 and h.flexes > 20 and real(face[0]):
            mine = own.get(_bare(face[0]), "")
            if mine != "" or _shape(*face) not in people:
                add("head", n, "person", _shape(*face, mine), _label(n), female=female, flags=h.includes)
        if chosen and not found and face and _bare(face[0]) in own and h.eyes == 2:  # hair that is part of the head
            add("hair", n, "head", f"{addon.path.name}|{_bare(face[0])}", _label(n), meshes=[], worn=True)
        # Clothes
        worn = _clothes(h)
        clothes = _about(worn)
        if sum(nv for _, nv in worn) >= 800 and clothes not in people and sum(nv for m, nv in worn if real(m)) > 0.6 * sum(nv for _, nv in worn):
            add("body", n, "body", clothes, _label(n), female=female, flags=h.includes)
    return out


def _run(files):
    """Look through the addons that are new or changed since last time."""
    cache = paths.CACHE / "addon_parts.json"
    try:
        known = json.loads(cache.read_text())
        known = known["addons"] if known.get("version") == _VERSION else {}
    except (OSError, ValueError, KeyError):
        known = {}
    try:
        # Garry's Mod unpacks old downloads into its own folder, so the packed ones need not be opened as well.
        plain = {f.stem for f in files if f.suffix == ".gma"}
        files = [f for f in files if f.suffix != ".bin" or f.parent.name not in plain]

        def one(f):
            at = f.stat()
            stamp = f"{f}|{at.st_mtime_ns}|{at.st_size}"
            if stamp not in known:
                a = _open(f)
                known[stamp] = _search(a) if a is not None else []
            with _lock:
                state["done"] += 1
            return stamp

        with ThreadPoolExecutor(3) as pool:
            now = {stamp: known[stamp] for stamp in pool.map(one, files)}
        found, seen = [], set()
        for h in (h for hs in now.values() for h in hs):
            if (h["kind"], h["shape"]) not in seen:
                seen.add((h["kind"], h["shape"]))
                found.append(h)
        paths.write(cache, json.dumps({"version": _VERSION, "addons": now, "found": found}).encode())
        state["found"] = found
    except Exception as e:  # reported on the page
        state["error"] = f"Your addons could not be searched: {e}"
    state["running"] = False


_public = lambda found: [{k: h.get(k) for k in ("id", "kind", "label", "title", "sort")} for h in found]


def look() -> dict:
    """Start searching the installed addons if needed. Returns progress, and what there is once finished."""
    with _lock:
        if not state["running"] and (state["found"] is None or state["error"]):
            files = addons.installed()
            state.update(running=True, done=0, total=len(files), error=None)
            threading.Thread(target=_run, args=(files,), daemon=True).start()
    return dict(running=state["running"], done=state["done"], total=state["total"], error=state["error"],
                found=_public(state["found"] or []))


@lru_cache(maxsize=64)
def _in(path, changed) -> tuple:
    addon = addons.read_gma(path)
    return tuple(_search(addon)) if addon else ()


def _brought_in() -> list[dict]:
    return [h for f in addons.imported() for h in _in(f, f.stat().st_mtime_ns)]


def brought_in() -> list[dict]:
    """What there is in the addons someone chose by hand."""
    return _public(_brought_in())


def forget() -> None:
    """Drop everything read from addons, because a file may have been replaced."""
    from . import accessories, bodies

    for f in (donor, _source, base.load, bodies.stock, bodies._bare_throated, accessories.item):
        f.cache_clear()


def bring_in(path, name) -> dict:
    """Keep a copy of an addon file and list what is in it."""
    addon = addons.bring_in(path, name)
    forget()
    return dict(title=addon.title, found=_public(_in(addon.path, addon.path.stat().st_mtime_ns)))


def again() -> None:
    """Forget the list, so the next look starts afresh."""
    if not state["running"]:
        state["found"] = None


def find(tag: str) -> dict:
    for h in [*(state["found"] or []), *_brought_in()]:
        if h["id"] == tag:
            return h
    for h in _saved():
        if h["id"] == tag:
            return h
    raise LookupError("That came from an addon that is no longer in the list. Search your addons again or pick something else.")


def _saved() -> list[dict]:
    try:
        saved = json.loads((paths.CACHE / "addon_parts.json").read_text())
        return saved["found"] if saved["version"] == _VERSION else []
    except (OSError, ValueError, KeyError):
        return []


@lru_cache(maxsize=32)
def _source(file, title):
    addon = _open(Path(file)) if Path(file).exists() else None
    if addon is None:
        raise LookupError(f"The addon “{title}” is no longer installed.")
    return addons.Overlay(addon, vpk.find_content())


def source(tag: str):
    """(files, path of the model without its ending) of something found."""
    h = find(tag)
    return _source(h["file"], h["title"]), h["model"]


def _texture(c, m, name):
    """(RGBA texture, whether the game cuts it out by its alpha)."""
    path = base.find_texture(c, m, name)
    vmt = base.find_texture(c, m, name, ".vmt")
    text = c.read(vmt).decode("latin1") if vmt else ""
    if path is None:
        return np.dstack([np.full((8, 8, 3), 0.25, np.float32), np.ones((8, 8), np.float32)])
    im = vtf.read(c.read(path)).convert("RGBA")
    im.thumbnail((1024, 1024), Image.LANCZOS)
    a = np.asarray(im, np.float32) / 255
    ref = re.search(r'\$alphatestreference"?\s+"?([\d.]+)', text, re.I)
    holes = re.search(r'\$(alphatest|translucent|allowalphatocoverage)"?\s+"?1', text, re.I)
    if not holes or a[..., 3].max() < 0.3:
        a = np.dstack([a[..., :3], np.ones(a.shape[:2], np.float32)])
    elif not re.search(r'\$alphatest"?\s+"?1', text, re.I):  # soft-edged hair would lose its ends to a hard cut
        a = np.dstack([a[..., :3], np.clip(a[..., 3] * 2.6, 0, 1)])
    elif ref and 0.05 < float(ref[1]) < 0.95:  # ours is always cut half way
        a = np.dstack([a[..., :3], np.clip(a[..., 3] * 0.5 / float(ref[1]), 0, 1)])
    return a


def _on_head(m, ref):
    """A whole character's vertices, or something fixed to its head, as they would be on head `ref`."""
    k = next(i for i, n in enumerate(m.bone_names) if n.endswith("Head1"))
    kr = next(i for i, n in enumerate(ref.mdl.bone_names) if n.endswith("Head1"))
    T = ref.mdl.bone_to_pose[kr] @ m.pose_to_bone[k]
    pos = base.to_face(m.verts["pos"].astype(float) @ T[:3, :3].T + T[:3, 3], ref.origin)
    eyes = [me for me in m.meshes if me.materialtype == 1 or re.search(r"eye(?!b|l)|iris|cornea", m.materials[m.skins[0][me.material]], re.I)]
    if eyes:  # their eyes go where ours are
        mid = np.concatenate([pos[me.start : me.start + me.count] for me in eyes])
        mid = (mid.min(0) + mid.max(0)) / 2
        if np.linalg.norm(mid - [0, 0, 0.8]) < 8:
            pos = pos - mid + [0, 0, 0.8]
    return pos


def _wound(pos, m, tris):
    """Triangles turned to face the way the model's own normals do."""
    n = m.verts["normal"][tris].sum(1)
    v = m.verts["pos"][tris].astype(float)
    return tris[:, ::-1] if (np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]) * n).sum() < 0 else tris


def _finish_of(c, m, name) -> str:
    """How the game draws a material: lens (see-through), hair (cut out) or cloth (solid)."""
    vmt = base.find_texture(c, m, name, ".vmt")
    text = c.read(vmt).decode("latin1") if vmt else ""
    on = lambda k: re.search(rf'\${k}"?\s+"?1', text, re.I)
    return "hair" if on("alphatest") else "lens" if on("translucent") or on("additive") else "cloth"


def _pieces(c, m, meshes, pos, kind):
    uv, out = m.verts["uv"].astype(float), []
    for i in meshes:
        me = m.meshes[i]
        if not len(me.tris):
            continue
        name = m.materials[m.skins[0][me.material]]
        look = _finish_of(c, m, name)
        if look == "lens" and re.search(r"decal|shadow", name, re.I):
            continue
        tex = _texture(c, m, name)
        if look == "lens":
            path = base.find_texture(c, m, name)
            tex = np.asarray(vtf.read(c.read(path)).convert("RGBA"), np.float32) / 255 if path else np.full((8, 8, 4), [0.05, 0.05, 0.06, 0.5], np.float32)
            tex = np.dstack([tex[..., :3], np.clip(tex[..., 3], 0.12, 0.96)])
        elif look == "cloth" and kind == "glasses":
            look = "frame"
        out.append((pos, uv, _wound(pos, m, me.tris), tex, look))
    if not out:
        raise LookupError("That has no shape that can be read.")
    return out


def _spun(pos, degrees):
    """Turned to the left about the middle of the head."""
    a = np.radians(degrees)
    d = pos - scalp.CENTRE
    return scalp.CENTRE + np.stack([d[:, 0] * np.cos(a) + d[:, 2] * np.sin(a), d[:, 1], d[:, 2] * np.cos(a) - d[:, 0] * np.sin(a)], -1) if a else pos


def accessory(tag: str, turn=0.0):
    """Something to wear out of an addon, as an `accessories.Item`. turn: degrees."""
    from .accessories import Item

    h = find(tag)
    c, model = source(tag)
    if h["kind"] != "wear":
        raise LookupError("That isn't something to wear.")
    if not h["worn"]:
        return loose(c, model, h["sort"], turn, h["title"], h["meshes"])
    m = mdl.load(c, model)
    ref = base.load("female_04" if _FEMALE.search(model) else "male_07")
    ids = [i for i in h["meshes"] if i < len(m.meshes)]
    on = m.bone_mask("Head1")
    if not ids or np.mean([on[m.meshes[i].start : m.meshes[i].start + m.meshes[i].count].mean() for i in ids]) < 0.6:
        raise LookupError("That is worn on the body, not the head.")
    pos = _on_head(m, ref)
    own = [me for me in m.meshes if me.materialtype == 0 and len(me.tris) and re.search(r"face|head", m.materials[m.skins[0][me.material]], re.I)
           and on[me.start : me.start + me.count].mean() > 0.4]
    face = pos[np.unique(own[0].tris)] if own else ref.pos[np.unique(ref.face.tris)]
    return Item(h["sort"], _pieces(c, m, ids, _spun(pos, turn), h["sort"]), ref.lms, face, h["title"])


def _lopsided(p) -> float:
    """How far a shape is from being the same on its left and right (x), as a share of its size."""
    p = p[:: max(len(p) // 1500, 1)]
    q = p - (p.min(0) + p.max(0)) / 2
    return float(cKDTree(q).query(q * [-1, 1, 1])[0].mean() / np.ptp(q, axis=0).max())


def loose(c, path, kind, turn=0.0, title="", meshes=None):
    """A hat or the like made as a model of its own. Those with a head bone say where they go; the rest are set down on a head."""
    from .accessories import Item

    m = mdl.load(c, path)
    ref = base.load("male_07")
    face = ref.pos[np.unique(ref.face.tris)]
    ids = [i for i, me in enumerate(m.meshes) if len(me.tris) and (meshes is None or i in meshes)]
    if not ids:
        raise LookupError("That has no shape that can be read.")
    used = np.unique(np.concatenate([m.meshes[i].tris.ravel() for i in ids]))
    done = lambda pos: Item(kind, _pieces(c, m, ids, pos, kind), ref.lms, face, title)
    whole = bool(re.search(r"helm|mask|balaclava", path, re.I))  # comes down past the eyes
    level = re.search(r"goggle|monocle", path, re.I) or kind == "glasses"  # sits at eye height
    fixed = any(n.endswith("Head1") for n in m.bone_names)
    if fixed:
        pos = _spun(_on_head(m, ref), turn)
        fixed = np.linalg.norm((pos[used].min(0) + pos[used].max(0)) / 2 - [0, 4, -8]) < 14
    if not fixed:
        v = m.verts["pos"].astype(float)
        pos = np.stack([v[:, 1], v[:, 2], v[:, 0]], -1) * UNIT  # some of these look along +X, and the rest along -Y
        size = np.ptp(pos[used], axis=0)
        uneven = _lopsided(pos[used]), _lopsided(pos[used][:, [2, 1, 0]])
        if uneven[0] > 1.25 * uneven[1] + 0.02 or kind == "other" and max(uneven) < 0.05 and size[2] > 1.3 * size[0]:
            turn += 90
        size = np.ptp(pos[used], axis=0)
        if size.max() < (12 if kind == "hat" else 3) or size.max() > 130:
            pos = pos * ((22 if kind != "other" else 5) / size.max())
        pos = _spun(pos, turn)
    p = pos[used]
    size, mid = np.ptp(p, axis=0), (p.min(0) + p.max(0)) / 2
    if not fixed and re.search(r"bandana|scarf", path, re.I):  # tied over the nose
        return done(pos - mid + [0, -7.0, scalp.CENTRE[2] + 1.5])
    if kind == "other" and not fixed and not level and size[0] < 13:  # for one ear
        ear = (ref.lms[234] * [-1, 1, 1] + ref.lms[454]) / 2
        return done(pos - mid + ear + [size[0] / 2 - 1.0, 0, -1])
    if not level and (kind in ("hat", "other") or size[2] > 15):
        dome = scalp.Dome(ref.lms, face, earless=True)
        if not fixed:
            high = p[p[:, 1] > p[:, 1].min() + 0.55 * size[1]]  # leaves out a brim or peak
            pos = pos - [mid[0], p[:, 1].max(), (high[:, 2].min() + high[:, 2].max()) / 2] + [0, 45, scalp.CENTRE[2]]
        elif kind == "hat":
            pos = pos + [0, 4.0, 0]
        else:
            return done(pos)
        p = pos[used]
        roof = dome.at(np.array([[0, 1.0, 0.0]]), 0.4)[0, 1]
        # From as low as it may go without covering the eyes, raise it until the head fits inside.
        least = -22 if whole else -14 if kind == "other" else 1.5
        for drop in np.arange(np.percentile(p[:, 1], 6) - least, -10, -0.3):
            d = p - [0, drop, 0] - scalp.CENTRE
            r = np.linalg.norm(d, axis=1)
            n = d / r[:, None]
            room = r - dome.radius(n)
            top, band = n[:, 1] > 0.86, (n[:, 1] > 0.2) & (n[:, 1] < 0.75)
            if (top.sum() < 4 or np.percentile(room[top], 3) > 0.5) and (whole or band.sum() < 12 or np.percentile(room[band], 30) > -0.8) and p[:, 1].max() - drop > (roof if kind == "hat" or whole else 6):
                break
        return done(pos - [0, drop, 0])
    if not fixed:
        pos = pos - [mid[0], mid[1], p[:, 2].max()] + [0, 0.0 if level else -5.0, 0]
        q = pos[used]
        q = q[q[:, 2] > -6]
        from .accessories import _front

        ahead = _front(ref.pos[ref.face.tris].reshape(-1, 3))(q[:, :2])
        gap = (q[:, 2] - ahead)[ahead > -50]
        pos = pos + [0, 0, 0.25 - np.percentile(gap, 8) if len(gap) > 10 else 3.0]
    return done(pos)


@lru_cache(maxsize=12)
def donor(tag: str, size=1024) -> scalp.Donor:
    h = find(tag)
    c, _ = source(tag)
    if not h["meshes"]:  # hair that is part of the head
        try:
            d = scalp.donor_of(base.load(f"addon:{tag}"), h["title"], size)
        except (RuntimeError, ValueError) as e:
            raise LookupError("That character's hair could not be read.") from e
        if not d.pieces:
            raise LookupError("That character has no hair.")
        return d
    m = mdl.load(c, h["model"])
    ref = base.load("male_07" if not re.search(r"female|girl|woman|lady", h["model"] + h["title"], re.I) else "female_04")
    v = m.verts["pos"].astype(float)
    tris = [(i, m.meshes[i].tris) for i in h["meshes"] if i < len(m.meshes) and len(m.meshes[i].tris)]
    if not tris:
        raise LookupError("That hair has no shape that can be read.")
    ids = np.unique(np.concatenate([t.ravel() for _, t in tris]))
    dome = scalp.Dome(ref.lms, ref.pos[np.unique(ref.face.tris)])
    if h["worn"]:
        pos = _on_head(m, ref)
    else:  # made to be fixed to a head's eyes or bone, looking along +X
        pos = np.stack([v[:, 1], v[:, 2], v[:, 0]], -1) * UNIT
        p = pos[ids]
        size = np.ptp(p, axis=0)
        if size.max() < 8 or size.max() > 140:
            pos = pos * (24 / size.max())
            p = pos[ids]
        crown = dome.at(np.array([[0, 1.0, 0.05]]), 0.6)[0]
        rear = dome.at(np.array([[0, 0.2, -1.0]]), 1.2)[0]
        high = p[p[:, 1] > p[:, 1].max() - 14]  # the part on the skull rather than what hangs below
        pos = pos + [-(high[:, 0].min() + high[:, 0].max()) / 2, crown[1] - p[:, 1].max(), rear[2] - np.percentile(high[:, 2], 2)]
    # Only the part near the head: some hair meshes also carry clothing or a body.
    uv = m.verts["uv"].astype(float)
    pieces = []
    for i, t in tris:
        t = t[(np.abs(pos[t][..., 0]).max(1) < 40) & (pos[t][..., 1].min(1) > -80)]
        if len(t):
            pieces.append((pos, uv, t, _texture(c, m, m.materials[m.skins[0][m.meshes[i].material]])))
    p = pos[ids]
    if not pieces or p[:, 1].max() < 7 or np.abs(p[:, 0].mean()) > 12:
        raise LookupError("That hair doesn't sit on a head in a way headmorph understands.")
    d = scalp.Donor(ref.lms, dome, pieces, title=h["title"])
    d.paint = _roots(d)
    return d


def _roots(d: scalp.Donor):
    """Sheets of hair part here and there, over a scalp that was painted the same colour. Only the sheets come along, so paint one."""
    colour, on, near = d.colour(), [], []
    for pos, uv, t, tex in d.pieces:
        k = np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4], [1, 4, 4], [4, 1, 4], [4, 4, 1]], float)
        k /= k.sum(1, keepdims=True)
        spread = lambda a: np.einsum("kj,njc->nkc", k, a[t]).reshape(-1, a.shape[1])
        at = spread(uv) % 1 * [tex.shape[1] - 1, tex.shape[0] - 1]
        x = spread(pos)[tex[at[:, 1].astype(int), at[:, 0].astype(int), 3] > 0.4] - scalp.CENTRE
        r = np.linalg.norm(x, axis=1)
        n = x / np.maximum(r, 1e-6)[:, None]
        high = r - d.dome.radius(n)
        on.append(n[high < 6])
        near.append(n[high < 1.3])
    on, near = np.concatenate(on), np.concatenate(near)
    if colour is None or min(len(on), len(near)) < 40:
        return None
    k = np.arange(6000) + 0.5  # evenly spread over the skull
    y, a = 1 - 2 * k / len(k), np.pi * (1 + 5**0.5) * k
    n = np.stack([np.cos(a) * np.sqrt(1 - y * y), y, np.sin(a) * np.sqrt(1 - y * y)], -1)
    away = lambda q: np.degrees(2 * np.arcsin(np.clip(cKDTree(q).query(n, k=3)[0][:, 2] / 2, 0, 1)))
    ease = scalp.conform_step
    az, u = d.dome.place(n)
    m = ease(20, 9, away(on)) * ease(1.02, 0.86, u)
    # At the temples it often starts lower than hair does on the game's own heads.
    m = np.maximum(m, ease(9, 4, away(near)) * ease(1.6, 1.25, u) * ease(*np.radians([42, 62]), np.abs(az)))
    return n, np.broadcast_to(np.asarray(colour, np.float32) * 0.62, n.shape), m.astype(np.float32)
