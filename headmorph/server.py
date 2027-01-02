"""Web app: upload photos or a phone scan, preview the head, export it."""
from __future__ import annotations

import argparse
import base64
import functools
import hmac
import io
import ipaddress
import json
import logging
import os
import re
import secrets
import shutil
import socket
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field, model_validator

from . import BUILD, accessories, addon_parts, base, bodies, export_blender, export_gmod, export_sbox, eyes, facemap, geometry, handles, makeup, morph, paint, paths, pipeline, report, scalp, scan, sharing, updates, wear
from .source import vpk

try:
    import pi_heif

    pi_heif.register_heif_opener()
except ImportError:
    pass

log = logging.getLogger("headmorph")
WEB = Path(__file__).resolve().parent / "web"
STORE = paths.PROJECTS
MAX_PHOTO, MAX_VIDEO, MAX_PHOTOS = 40 << 20, 400 << 20, 16
MAX_SESSIONS = 24  # in memory; older ones reload from disk
MAX_PACK = 24  # heads in one addon

work = threading.Semaphore(2)  # heavy numpy jobs at once
pictures = threading.Semaphore(1)  # hair pictures wait for each other, never the other way round


class Session:
    """One person's head. Photos live in projects/<id>/ and nowhere else."""

    def __init__(self, sid: str):
        self.id, self.dir = sid, STORE / sid
        self.lock = threading.RLock()
        self.photos: OrderedDict[str, dict] = OrderedDict()
        self.version = 0
        self.job: dict | None = None  # {"label", "progress"} or {"error"}
        self.face = None
        self.cache: tuple | None = None
        self.drawn: tuple | None = None  # what the page is showing: (its mark, head, the vertices of each part, rotation)
        self.used = self.created = time.time()
        self.name = ""
        self.settings: dict | None = None  # as last sent by the page
        self.paint = paint.Layers()
        self.paint_base = self.laid = None  # the head the face was painted on; the paint as last carried to another
        self.paint_version = uuid.uuid4().hex[:8]

    @classmethod
    def open(cls, sid: str) -> "Session":
        s = cls(sid)
        meta = json.loads((s.dir / "session.json").read_text())
        s.name, s.settings = meta.get("name", ""), meta.get("settings")
        s.created = meta.get("created", s.created)
        for p in meta["photos"]:
            f = s.dir / f"{p['id']}.png"
            if f.exists():
                s.photos[p["id"]] = p | {"photo": pipeline.load_photo(f.read_bytes())}
                if (m := s.mask_file(p["id"])).exists():
                    s.photos[p["id"]]["photo"].mask = read_mask(m.read_bytes(), s.photos[p["id"]]["photo"])
        for f in sorted(s.dir.glob("paint_*.png")):
            if not paint.known(part := f.stem[6:]):
                continue
            if part.startswith("body_"):
                s.paint[part] = f.read_bytes()
            elif (a := paint.read(f.read_bytes(), paint.size_of(part))) is not None:
                s.paint[part] = a
        s.paint_base = meta.get("paint_base")
        s.version = 1
        return s

    def save(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        meta = [{k: v for k, v in p.items() if k != "photo"} for p in self.photos.values()]
        paths.write(self.dir / "session.json", json.dumps(
            {"name": self.name, "created": self.created, "settings": self.settings, "photos": meta,
             "paint_base": self.paint_base}).encode())

    def thumb_file(self, pid) -> Path:
        return self.dir / f"{pid}_thumb.jpg"

    def mask_file(self, pid) -> Path:
        return self.dir / f"{pid}_mask.png"

    def paint_file(self, part) -> Path:
        return self.dir / f"paint_{part}.png"

    def set_paint(self, part: str, layer: np.ndarray | None, on: str):
        """on: the base head whose layout it is in."""
        with self.lock:
            if layer is None:
                self.paint.pop(part, None)
                self.paint_file(part).unlink(missing_ok=True)
            else:
                if part not in self.paint and len(self.paint) >= paint.MOST:
                    raise ValueError("This head has paint on too many outfits. Remove the paint from some first.")
                self.paint.put(part, layer)
                paths.write(self.paint_file(part), self.paint.files()[part] if part.startswith("body_") else paint.write(layer))
            if part == "face":
                self.paint_base = on
            self.paint_version, self.laid = uuid.uuid4().hex[:8], None
            self.save()

    def layers(self, key: str) -> paint.Layers:
        """The paint as it goes on base head `key`."""
        with self.lock:
            out = paint.Layers(self.paint)
            if "face" in out and self.paint_base != key:
                if self.laid is None or self.laid[0] != key:
                    try:
                        moved = paint.carry(out["face"], base.load(self.paint_base), base.load(key))
                    except LookupError:  # made on a head from an addon that is gone
                        moved = None
                    self.laid = key, moved
                out["face"] = self.laid[1]
            return paint.Layers({k: v for k, v in out.items() if v is not None})

    def remember(self, body: "SettingsIn"):
        """Keep the latest settings with the head, so it can be reopened as it was."""
        new = body.model_dump()
        with self.lock:
            if new != self.settings:
                self.settings = new
                self.save()

    def drop(self, pid):
        self.photos.pop(pid)
        for f in (self.dir / f"{pid}.png", self.mask_file(pid), self.thumb_file(pid)):
            f.unlink(missing_ok=True)

    def changed(self):
        self.version += 1
        self.face = self.cache = None
        self.save()

    def add(self, data: bytes, name: str, skin=True) -> dict:
        ph = pipeline.load_photo(data)
        yaw, pitch = scan.pose(ph.view.lms)
        with self.lock:
            if len(self.photos) >= MAX_PHOTOS:
                raise pipeline.PhotoError(f"A head can use at most {MAX_PHOTOS} photos. Remove some first.")
            pid = uuid.uuid4().hex[:12]
            self.dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray((ph.rgb * 255 + 0.5).astype("u1")).save(self.dir / f"{pid}.png")
            self.thumb_file(pid).write_bytes(face_crop(ph))
            self.photos[pid] = dict(id=pid, name=Path(name).name[:80], yaw=round(yaw), pitch=round(pitch), shape=True,
                                    skin=skin, face_px=round(float(np.ptp(ph.view.lms[:, 0]))), photo=ph)
            self.changed()
            return self.photos[pid]

    def set_mask(self, pid, mask):
        with self.lock:
            self.photos[pid]["photo"].mask = mask
            if mask is None:
                self.mask_file(pid).unlink(missing_ok=True)
            else:  # stored re-encoded, never as received
                b = io.BytesIO()
                a = Image.fromarray((mask * 255).astype("u1"))
                red = [Image.new("L", a.size, v) for v in (229, 80, 60)]
                Image.merge("RGBA", [*red, a]).save(b, "PNG")
                paths.write(self.mask_file(pid), b.getvalue())
            self.changed()

    def solve(self):
        with self.lock:
            use = [p["photo"] for p in self.photos.values() if p["shape"]]
            if use and self.face is None:
                self.face = pipeline.solve(use)
            return self.face

    def head(self, st: pipeline.Settings) -> pipeline.Head:
        with self.lock:
            key = (self.version, repr(replace(st, makeup={})))
            if self.cache and self.cache[0] == key:
                h = self.cache[1]
                h.settings = replace(h.settings, makeup=st.makeup)  # it goes on a finished head
                h.paint = self.layers(h.base.key)
                return h
            face = self.solve()
            skin = [p["photo"] for p in self.photos.values() if p["skin"]]
            for p in self.photos.values():  # skin-only photos still need a camera of their own
                if p["skin"] and not p["shape"]:
                    pipeline.solve([p["photo"]])
            h = pipeline.make(face, skin, st, shape_photos=[p["photo"] for p in self.photos.values() if p["shape"]])
            h.paint = self.layers(h.base.key)
            self.cache = (key, h)
            return h

    def state(self) -> dict:
        return dict(id=self.id, version=self.version, job=self.job, name=self.name, settings=self.settings and modern(self.settings),
                    photos=[{k: v for k, v in p.items() if k != "photo"} | {"touched": p["photo"].mask is not None}
                            for p in self.photos.values()])


def face_crop(ph) -> bytes:
    """A small square picture of the face in a photo."""
    l = ph.view.lms[:, :2]
    c, r = (l.min(0) + l.max(0)) / 2, np.ptp(l, axis=0).max() * 0.72
    h, w = ph.rgb.shape[:2]
    r = min(r, w / 2, h / 2)  # keep the square inside the photo
    c = np.clip(c, [r, r], [w - r, h - r])
    im = Image.fromarray((ph.rgb * 255).astype("u1")).crop([int(c[0] - r), int(c[1] - r), int(c[0] + r), int(c[1] + r)])
    b = io.BytesIO()
    im.resize((320, 320), Image.LANCZOS).save(b, "JPEG", quality=88)
    return b.getvalue()


def read_mask(data: bytes, ph) -> np.ndarray:
    """A painted-out area, at the photo's size. Anything opaque in the image counts."""
    try:
        im = Image.open(io.BytesIO(data))
        if im.width * im.height > 40_000_000:
            raise ValueError
        im = im.getchannel("A") if im.mode == "RGBA" else im.convert("L")
    except Exception as e:
        raise HTTPException(422, "That mask could not be read.") from e
    h, w = ph.rgb.shape[:2]
    return np.asarray(im.resize((w, h), Image.BILINEAR), np.float32) / 255


sessions: OrderedDict[str, Session] = OrderedDict()
sessions_lock = threading.Lock()


def summary(sid: str) -> dict | None:
    """What the saved-heads list shows, without loading any photos. None for an empty or broken head."""
    f = STORE / sid / "session.json"
    try:
        meta = json.loads(f.read_text(encoding="utf8"))
        photos = sorted(meta["photos"], key=lambda p: abs(p["yaw"]))
    except (OSError, ValueError, KeyError):
        return None
    if not photos and not meta.get("name"):
        return None
    st = meta.get("settings") or {}
    return dict(id=sid, name=meta.get("name", ""), photos=len(photos), cover=photos[0]["id"] if photos else None,
                base=st.get("base", "male_07"), changed=f.stat().st_mtime)


def get(sid: str) -> Session:
    if not re.fullmatch(r"[0-9a-f]{32}", sid):
        raise HTTPException(404, "Unknown session")
    with sessions_lock:
        s = sessions.get(sid)
        if s is None:
            if not (STORE / sid / "session.json").exists():
                raise HTTPException(404, "Unknown session")
            s = sessions[sid] = Session.open(sid)
        s.used = time.time()
        sessions.move_to_end(sid)
        while len(sessions) > MAX_SESSIONS:
            old = next((k for k, v in sessions.items() if v.job is None or "error" in v.job), None)
            if old is None or old == sid:
                break
            sessions.pop(old)
        return s


def modern(d: dict) -> dict:
    """Settings saved by an older version, using the nearest of today's choices."""
    d = dict(d)
    if (old := d.get("hair_style")) in wear.RETIRED:
        d |= {"hair_style": "borrow", "hair_from": wear.RETIRED[old]}
    if d.get("hair_from") in ("barney", "kleiner", "magnusson", "cohrt"):  # no longer offered: hats, collars and bald patches came along
        d["hair_from"] = "male_06"
    if "accessories" not in d:  # hats and glasses had a choice each, and a rebel's hat came with the outfit
        hat, glasses, size = d.pop("hat", None), d.pop("glasses", None), d.pop("glasses_size", 1.0)
        d["accessories"] = [x for x in ({"male_07": "beanie_black", "odessa": "odessa"}.get(hat), glasses not in (None, "none") and "kleiner") if x]
        if size and size != 1 and "kleiner" in d["accessories"]:
            d["adjust"] = {"kleiner": [size, 0, 0, 0]}
    return d


ADDON = re.compile(r"addon:[0-9a-f]{12}")  # something found by `addon_parts`


class MakeupIn(BaseModel):
    style: str = ""
    colour: list[Annotated[float, Field(allow_inf_nan=False)]] | None = Field(None, min_length=3, max_length=3)
    strength: float = Field(0.7, ge=0, le=1)


class SettingsIn(BaseModel):
    base: str = "male_07"
    strength: float = Field(1.0, ge=0, le=morph.MOST)
    sliders: dict[str, float] = {}
    even_light: float = Field(0.6, ge=0, le=1)
    detail: float = Field(1.0, ge=0, le=2)
    grit: float = Field(0.35, ge=0, le=1)
    shine: float = Field(0.25, ge=0, le=1)
    stubble: float | None = Field(None, ge=0, le=1)
    hair: list[float] | None = Field(None, min_length=3, max_length=3)
    iris: list[float] | None = Field(None, min_length=3, max_length=3)
    skin: list[float] | None = Field(None, min_length=3, max_length=3)
    beard_colour: list[float] | None = Field(None, min_length=3, max_length=3)
    outline: float = Field(1.0, ge=0, le=1)
    extreme: bool = False  # only for the page: let sliders go further
    tidy: bool = True
    body_skin: bool = True
    depth: float = Field(0.5, ge=0, le=1)
    hair_style: Literal[tuple(wear.HAIR)] = "keep"
    hair_volume: float = Field(1.0, ge=0, le=2)
    hair_from: str = Field("female_04", pattern=r"^(addon:[0-9a-f]{12}|[a-z]+(_\d\d)?)$")
    hair_up: float = Field(0.0, ge=-6, le=6)
    hair_forward: float = Field(0.0, ge=-6, le=6)
    hair_size: float = Field(1.0, ge=0.6, le=1.6)
    smooth: float = Field(0.5, ge=0, le=1)
    rosy: float = Field(0.0, ge=0, le=1)
    makeup: dict[str, MakeupIn] = {}
    beard: Literal[tuple(wear.BEARD)] = "photo"
    accessories: list[str] = Field([], max_length=accessories.MOST)
    adjust: dict[str, Annotated[list[float], Field(min_length=4, max_length=4)]] = {}
    body: str = "auto"
    outfit: Literal[tuple(bodies.OUTFITS)] = "group01"
    more_outfits: list[Literal[tuple(bodies.OUTFITS)]] = Field([], max_length=len(bodies.OUTFITS))  # for the export: others to change into in the game
    npcs: list[Literal[tuple(export_gmod.NPCS)]] = Field(["friendly"], max_length=len(export_gmod.NPCS))  # for the export

    @model_validator(mode="before")
    @classmethod
    def newer(cls, d):
        return modern(d) if isinstance(d, dict) else d

    def settings(self, size: int) -> pipeline.Settings:
        if self.base not in base.LABELS and not ADDON.fullmatch(self.base):
            raise HTTPException(422, "Unknown base head")
        if self.body not in bodies.BODIES and not ADDON.fullmatch(self.body):
            raise HTTPException(422, "Unknown body")
        if any(x not in accessories.GAME and not ADDON.fullmatch(x) for x in self.accessories):
            raise HTTPException(422, "Unknown accessory")
        if not self.hair_from.startswith("addon:") and self.hair_from not in scalp.DONORS:
            raise HTTPException(422, "Unknown hairstyle")
        rgb = lambda c: tuple(min(max(float(x), 0), 1) for x in c) if c else None
        plain = self.model_dump(exclude={"extreme", "more_outfits", "npcs"}) | dict(
            sliders={k: v for k, v in self.sliders.items() if k in morph.SLIDERS and v}, hair=rgb(self.hair),
            iris=rgb(self.iris), skin=rgb(self.skin), beard_colour=rgb(self.beard_colour), size=size,
            makeup=makeup.tidy({k: dict(style=m.style, colour=rgb(m.colour), strength=m.strength) for k, m in self.makeup.items()}),
            accessories=tuple(dict.fromkeys(self.accessories)),
            adjust={k: tuple(float(np.clip(x, lo, hi)) for x, lo, hi in zip(v, accessories.LEAST, accessories.FURTHEST))
                    for k, v in self.adjust.items() if k in self.accessories and np.isfinite(v).all()})
        return pipeline.Settings(**plain)


class ExportIn(BaseModel):
    settings: SettingsIn
    title: str = Field("My Head", min_length=1, max_length=48)
    target: str
    size: int = 1024
    picture: str | None = Field(None, max_length=6 << 20)  # a data address, for the workshop


class PhotoPatch(BaseModel):
    shape: bool | None = None
    skin: bool | None = None


def b64(a, dtype="<f4") -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode()


def jpeg(a, q=90) -> str:
    b = io.BytesIO()
    export_gmod._img(a[..., :3]).save(b, "JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def png(a) -> str:
    b = io.BytesIO()
    export_gmod._img(a).save(b, "PNG", compress_level=1)
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


EXPRESSIONS = {"Talk": {"jawOpen": 0.7}, "Smile": {"mouthSmile_L": 1, "mouthSmile_R": 1, "cheekSquint_L": 0.5, "cheekSquint_R": 0.5},
               "Blink": {"eyeBlink_L": 1, "eyeBlink_R": 1}, "Frown": {"mouthFrown_L": 1, "mouthFrown_R": 1, "browDown_L": 1, "browDown_R": 1},
               "Surprise": {"browInnerUp": 1, "browOuterUp_L": 1, "browOuterUp_R": 1, "eyeWide_L": 1, "eyeWide_R": 1, "jawOpen": 0.35}}


def _tags(st) -> dict:
    """What the addon things in use are called, for a page that hasn't looked through the addons."""
    out = {}
    for tag in {st.base, st.body, st.hair_from, *st.accessories}:
        if tag.startswith("addon:"):
            try:
                out[tag] = {k: v for k, v in addon_parts.find(tag[6:]).items() if k in ("kind", "label", "title", "sort")}
            except LookupError:  # hair that was chosen once but isn't worn now
                pass
    return out


def drawn(h: pipeline.Head, at: bodies.Scene, fine=False):
    """Everything to draw: (kind, points, normals, uv, triangles, texture, None or how it is see-through, is it moved by expressions, name).
    The name says which paint goes on it, if any. fine: clothes sharp enough to look at closely."""
    m = h.base.mdl
    flat = {i: eyes.flat_eye(h.base, i, e, h.iris, head=h) for i, e in eyes.eye_meshes(h.base)}
    uv = m.verts["uv"]
    for i, me in enumerate(m.meshes):
        kind = h.base.kinds[i]
        if not len(me.tris) or kind == "body" or not h.shown(i):
            continue
        if i in flat:
            u = uv.copy()
            tex, u[me.start : me.start + me.count] = flat[i]
            yield "eye", at.pos, at.normal, u, me.tris, tex, None, True, ""
        elif kind == "face":
            yield "face", at.pos, at.normal, uv, me.tris, h.made_up(), None, True, "face"
        else:
            t = h.tinted(i)
            yield kind, at.pos, at.normal, uv, me.tris, h.base.textures.get(i) if t is None else t, "blend" if h.base.see_through(i) else None, kind == "mouth", ""
    for pos, normal, u, tris, b, i in at.body:
        if isinstance(i, np.ndarray):
            yield "neck", pos, normal, u, tris, i, None, False, bodies.piece_part(h, b)
            continue
        tex = bodies.sheet(b, i, h)
        if tex is not None:
            tex = tex if fine else tex[::2, ::2]
            if tex.shape[2] > 3 and bodies.dyed(b, i):  # player clothes are grey and tinted in game; show the default blue
                tint = tex[..., 3:]
                tex = tex[..., :3] * (1 - tint + tint * np.array([0.35, 0.5, 0.58]))
        yield "body", pos, normal, u, tris, tex, None, False, paint.body_part(b, i)
    for e, (pos, normal) in zip(h.extras, at.extras):
        yield ({"lens": "lens", "skin": "scalp"}.get(e.look, "wear"), pos, normal, e.uv, e.tris, e.texture,
               "blend" if e.look == "lens" else "cut" if e.look == "hair" else None, False, e.name)


def portrait(h: pipeline.Head, size=512, yaw=18) -> np.ndarray:
    """A picture of a finished head and shoulders."""
    at, parts, normals = bodies.scene(h, h.settings.body, h.settings.outfit), [], []
    for kind, pos, normal, u, tris, tex, alpha, _, name in drawn(h, at):
        tex = np.full((2, 2, 3), 0.5, np.float32) if tex is None else paint.over(tex, h.paint.get(name)) if kind in ("face", "scalp", "body", "neck") else tex
        parts.append((pos, tris, u, tex if alpha else tex[..., :3]))
        normals.append(normal)
    f = np.unique(h.base.face.tris)
    middle = (at.pos[f].min(0) + at.pos[f].max(0)) / 2
    big = geometry.render(parts, normals, geometry.orbit(yaw, middle + [0, -3.5, 0], distance=110, size=size * 2, fill=42), size * 2, _GREY)[0]
    return np.asarray(Image.fromarray(big).resize((size, size), Image.LANCZOS))


def preview(h: pipeline.Head, fine=False) -> dict:
    shapes = pipeline.stage("expressions", [h.pos], lambda: export_sbox.morphs(h))
    combo = {n: sum(shapes[k] * w for k, w in parts.items()) for n, parts in EXPRESSIONS.items()}
    at = bodies.scene(h, h.settings.body, h.settings.outfit)
    parts, layout, clothes = [], [], ((b, i) for *_, b, i in at.body if isinstance(b, base.Base))
    for kind, pos, normal, u, tris, tex, alpha, moves, name in drawn(h, at, fine):
        used, inv = np.unique(tris, return_inverse=True)
        layout.append((next((i for i, x in enumerate((at.pos, *(p for p, _ in at.extras))) if x is pos), None), used))
        bump = h.relief if kind == "face" else None
        twice = paint.twice(*next(clothes), tris) if kind == "body" else None
        parts.append(dict(kind=kind, name=name, twice=b64(twice, "u1") if twice is not None and twice.any() else None, pos=b64(pos[used]), normal=b64(normal[used]), uv=b64(u[used]), index=b64(inv.reshape(-1), "<u4"),
                          tex=None if tex is None else png(tex) if alpha else jpeg(tex), alpha=alpha, bump=png(bump[..., :3]) if bump is not None else None,
                          morphs={n: b64(d[used]) for n, d in combo.items() if np.abs(d[used]).max() > 1e-3} if moves else {}))
    # A head on another body is drawn where that body holds it, so its handles go along.
    f = np.unique(h.base.face.tris)
    k_, R, t = geometry.similarity(h.pos[f[::7]], at.pos[f[::7]])
    place = np.eye(4)
    place[:3, :3], place[:3, 3] = k_ * R, t
    turned = lambda m: {k: [round(float(x), 4) for x in k_ * R @ v] for k, v in m.items()}
    grips = [dict(name=g["name"], at=[round(float(x), 3) for x in k_ * R @ g["at"] + t], reach=g["reach"], middle=g["middle"], front=turned(g["front"]), side=turned(g["side"]))
             for g in handles.find(h)]
    h.on_page = uuid.uuid4().hex[:12], h, layout, k_ * R
    hexc = lambda c: None if c is None else "#" + "".join(f"{int(min(max(x, 0), 1) * 255):02x}" for x in c)
    return dict(mark=h.on_page[0], parts=parts, iris=hexc(h.iris), hair=hexc(h.hair_rgb), skin=hexc(h.cmap.dst if h.cmap else None),
                expressions=list(EXPRESSIONS), credit=pipeline.credit(h), names=_tags(h.settings), handles=grips, place=[round(float(x), 5) for x in place.ravel()], matched=scalp.DONORS.get(h.matched, ""))


# -- access -------------------------------------------------------------------------------------
class Access:
    token: str | None = None  # set when serving beyond this computer
    port = 7860
    lan = False
    window = False  # started from the control window, so help text can point to it


access = Access()
app = FastAPI(title="headmorph", docs_url=None, redoc_url=None, openapi_url=None)
_LOCAL = {"localhost", "127.0.0.1", "[::1]", "::1", "testserver"}


def _hostname(request: Request) -> str:
    h = request.headers.get("host", "")
    return h.rsplit(":", 1)[0] if not h.endswith("]") else h


def is_local(request: Request) -> bool:
    """True only for a browser on this machine, not for traffic relayed here by a proxy or tunnel."""
    peer = request.client.host if request.client else ""
    forwarded = any(k in request.headers for k in ("x-forwarded-for", "forwarded", "cf-connecting-ip"))
    return peer in ("127.0.0.1", "::1", "testclient") and _hostname(request) in _LOCAL and not forwarded


@app.middleware("http")
async def guard(request: Request, call_next):
    if access.token is None:
        # Local-only mode has no password, so refuse anything not addressed to localhost
        # (tunnels, DNS rebinding).
        if not is_local(request):
            return JSONResponse({"detail": "headmorph is set to this computer only. Turn on network access to share it."}, 403)
    else:
        key = request.query_params.get("k")
        ok = lambda v: bool(v) and hmac.compare_digest(v.encode(), access.token.encode())
        if ok(key) and request.method == "GET":
            q = "&".join(f"{k}={v}" for k, v in request.query_params.items() if k != "k" and re.fullmatch(r"\w+", v))
            r = RedirectResponse(request.url.path + (f"?{q}" if q else ""), 303)
            r.set_cookie("hm_key", access.token, httponly=True, samesite="lax", max_age=30 * 86400)
            return r
        if not ok(request.cookies.get("hm_key")):
            return HTMLResponse("<!doctype html><meta name=viewport content='width=device-width'><title>headmorph</title>"
                                "<body style='font:16px system-ui;background:#eaeaea;color:#333;padding:3rem 1.5rem'>"
                                "<h1 style='font-size:1.3rem'>You need the full link</h1><p>Open the address headmorph printed "
                                "when it started, or scan the QR code again.</p>", 401)
    # Browsers send Origin on cross-site writes; other sites must not be able to drive this app.
    origin = request.headers.get("origin")
    if request.method not in ("GET", "HEAD") and origin and origin.split("://")[-1] != request.headers.get("host"):
        return JSONResponse({"detail": "Cross-site request refused"}, 403)
    resp = await call_next(request)
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Referrer-Policy"] = "no-referrer"
    if request.url.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store"
    elif request.url.path == "/" or request.url.path.startswith("/static/"):
        resp.headers["Cache-Control"] = "no-cache"  # every copy uses the same address, so never show another one's page
    return resp


def lan_address() -> str | None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))  # picks the outbound interface; nothing is sent
            ip = s.getsockname()[0]
            return None if ipaddress.ip_address(ip).is_loopback else ip
        except OSError:
            return None


# -- routes -------------------------------------------------------------------------------------
@app.get("/")
def index():
    return HTMLResponse((WEB / "index.html").read_text("utf-8").replace("{build}", BUILD))


@functools.lru_cache(maxsize=128)
def _icon(name: str) -> bytes:
    return vpk.find_content().read(f"materials/icon16/{name}.png")


@app.get("/api/icon/{name}.png")
def icon(name: str):
    """One of the small icons in the game's own menus, read from the player's copy of the game."""
    if not re.fullmatch(r"[a-z0-9_]+", name):
        raise HTTPException(404)
    try:
        return Response(_icon(name), media_type="image/png")
    except FileNotFoundError as e:
        raise HTTPException(404) from e


@app.get("/phone")
def phone():
    return HTMLResponse((WEB / "phone.html").read_text("utf-8").replace("{build}", BUILD))


@app.get("/favicon.ico")
def favicon():
    return FileResponse(paths.ASSETS / "icon.svg", media_type="image/svg+xml")


@app.get("/api/info")
def info(request: Request):
    try:
        bases = [dict(id=k, label=base.LABELS[k]) for k in base.available()]
        problem = None
    except FileNotFoundError as e:
        bases, problem = [], str(e)
    local = is_local(request)
    return dict(bases=bases, problem=problem, sliders=morph.SLIDERS, sections={k: {n: v[1:] for n, v in x.items()} for k, x in morph.SECTIONS.items()}, shapes=morph.SHAPES, outfits=bodies.OUTFITS,
                bodies=bodies.available() if bases else {}, hair=wear.HAIR, beards=wear.BEARD, accessories=accessories.available() if bases else {}, npcs={k: v[0] for k, v in export_gmod.NPCS.items()}, most_pack=MAX_PACK, donors=scalp.DONORS, makeup=makeup.choices(), most=morph.MOST, wear_most=accessories.MOST, local=local, lan=access.lan, window=access.window,
                can_install=local and problem is None and vpk.gmod_addons_dir() is not None)


_GREY = 0.62  # behind every picture


def _eyes(b, iris=None, head=None) -> dict:
    """{mesh: (texture, uv)} for eyeballs, which the game paints in its own way."""
    out = {}
    for i, e in eyes.eye_meshes(b):
        me, uv = b.mdl.meshes[i], b.mdl.verts["uv"].copy()
        tex, uv[me.start : me.start + me.count] = eyes.flat_eye(b, i, e, iris, size=128, head=head)
        out[i] = tex, uv
    return out


def _picture(name: str, draw) -> bytes:
    """A small picture, drawn once and then kept. draw() returns (parts, normals, camera at 360 pixels)."""
    f = paths.CACHE / f"{name.replace(':', '_')}.jpg"
    if not f.exists():
        out = io.BytesIO()
        img = geometry.render(*draw(), 360, _GREY)[0]
        Image.fromarray(img).resize((180, 180), Image.LANCZOS).save(out, "JPEG", quality=88)
        paths.write(f, out.getvalue())
    return f.read_bytes()


def _as_shipped(path, key, cam):
    b = base.load_model(path, key)
    parts, normals = base.render_parts(b)
    order = [i for i, me in enumerate(b.mdl.meshes) if len(me.tris)]
    for i, (tex, uv) in _eyes(b).items():
        if i in order:
            pos, tris = parts[order.index(i)][:2]
            parts[order.index(i)] = pos, tris, uv, tex
    for at, i in enumerate(order):  # holes in hair, and glasses that can be seen through
        if b.see_through(i) and i in b.textures and b.textures[i].shape[-1] == 4:
            parts[at] = (*parts[at][:3], b.textures[i])
    return parts, normals, cam


def base_thumb(key: str) -> bytes:
    cam = geometry.orbit(18, np.array([0, -2.0, 0]), size=360, fill=33)
    return _picture(f"head6_{key}", lambda: _as_shipped(base.model_path(key), key, cam))


def body_thumb(key: str) -> bytes:
    cam = geometry.orbit(18, np.array([0, -24.0, -8]), distance=220, size=360, fill=86)
    return _picture(f"body6_{key}", lambda: _as_shipped(base.model_path(key), key, cam))


def _worn(st: pipeline.Settings, cam):
    """A finished head without a body, to show what it is wearing."""
    h = pipeline.make(None, [], st, size=256)
    pupils, parts, normals = _eyes(h.base, h.iris, h), [], []
    for i, me in enumerate(h.base.mdl.meshes):
        if len(me.tris) and (i in pupils or h.base.kinds[i] == "face"):
            tex, uv = pupils.get(i) or (h.face_tex[..., :3], h.base.mdl.verts["uv"])
            parts.append((h.pos, me.tris, uv, tex))
            normals.append(h.normal)
    for e in h.extras:
        parts.append((e.pos, e.tris, e.uv, e.texture))
        normals.append(e.normal)
    return parts, normals, cam


def hair_thumb(key: str) -> bytes:
    on = "female_01" if key.startswith(("female", "alyx", "mossman", "addon")) else "male_07"
    cam = geometry.orbit(38, np.array([0, -1.5, -5]), size=360, fill=33)
    return _picture(f"hair7_{key}", lambda: _worn(pipeline.Settings(base=on, hair_style="borrow", hair_from=key), cam))


def wear_thumb(key: str) -> bytes:
    cam = geometry.orbit(28, np.array([0, 1.0, -4]), size=360, fill=36)
    return _picture(f"wear6_{key}", lambda: _worn(pipeline.Settings(base="male_07", hair_style="none", accessories=(key,)), cam))


_PICTURES = {"bases": (base_thumb, base.LABELS), "bodies": (body_thumb, ()), "hair": (hair_thumb, scalp.DONORS), "wear": (wear_thumb, accessories.GAME)}


@app.get("/api/{shelf}/{key}.jpg")
def picture(shelf: str, key: str):
    if shelf not in _PICTURES:
        raise HTTPException(404)
    draw, ours = _PICTURES[shelf]
    if key not in ours and not ADDON.fullmatch(key):
        raise HTTPException(404)
    try:
        with pictures:
            return Response(draw(key), media_type="image/jpeg")
    except (LookupError, ValueError, OSError) as e:  # not something that can be used
        raise HTTPException(404, str(e)) from e
    except Exception as e:  # files made by strangers can be broken in any way
        log.exception("no picture of %s", key)
        raise HTTPException(404, "That can't be read.") from e


@app.get("/api/addons/mine")
def imported_addons():
    return addon_parts.brought_in()


@app.post("/api/addons/mine")
async def import_addon(request: Request, file: UploadFile = File(...)):
    if not is_local(request):
        raise HTTPException(403, "Addons can only be imported on the computer running headmorph.")
    paths.CACHE.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=paths.CACHE, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            while part := await file.read(1 << 22):
                f.write(part)
        return await run_in_threadpool(addon_parts.bring_in, Path(tmp), file.filename or "addon")
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    finally:
        Path(tmp).unlink(missing_ok=True)


@app.post("/api/addons")
def search_addons(again: bool = False):
    """Look through the addons installed on this computer. Ask repeatedly until `running` is false."""
    if again:
        addon_parts.again()
    return addon_parts.look()


@app.post("/api/sessions")
def create():
    sid = uuid.uuid4().hex
    s = Session(sid)
    s.save()
    with sessions_lock:
        sessions[sid] = s
    return s.state()


@app.get("/api/sessions/{sid}")
def state(sid: str):
    return get(sid).state()


class NameIn(BaseModel):
    name: str = Field(max_length=48)


@app.get("/api/library")
def library(request: Request, ids: str = ""):
    """Saved heads, newest first. Other devices only get heads whose private id they already know."""
    if is_local(request):
        known = [d.name for d in STORE.iterdir() if d.is_dir()] if STORE.exists() else []
    else:
        known = ids.split(",")[:200]
    found = [s for k in known if re.fullmatch(r"[0-9a-f]{32}", k) and (s := summary(k))]
    return sorted(found, key=lambda s: -s["changed"])


@app.patch("/api/sessions/{sid}")
def rename(sid: str, body: NameIn):
    s = get(sid)
    with s.lock:
        s.name = body.name.strip()
        s.save()
    return s.state()


@app.post("/api/sessions/{sid}/duplicate")
def duplicate(sid: str):
    s = get(sid)
    new = uuid.uuid4().hex
    with s.lock:
        s.save()
        shutil.copytree(s.dir, STORE / new)
        meta = json.loads((STORE / new / "session.json").read_text(encoding="utf8"))
        meta |= {"name": f"{s.name or 'Head'} copy"[:48], "created": time.time()}
        paths.write(STORE / new / "session.json", json.dumps(meta).encode())
    return {"id": new}


@app.delete("/api/sessions/{sid}")
def delete(sid: str):
    s = get(sid)
    with sessions_lock:
        sessions.pop(sid, None)
    shutil.rmtree(s.dir, ignore_errors=True)
    return {"ok": True}


@app.post("/api/sessions/{sid}/photos")
async def add_photos(sid: str, files: list[UploadFile] = File(...)):
    s = get(sid)
    added, errors = [], []
    for f in files[:MAX_PHOTOS]:
        data = await f.read(MAX_PHOTO + 1)
        name = f.filename or "photo"
        try:
            if len(data) > MAX_PHOTO:
                raise pipeline.PhotoError("That file is over 40 MB.")
            p = await run_in_threadpool(s.add, data, name)
            added.append(p["id"])
        except pipeline.PhotoError as e:
            errors.append(dict(name=name, error=str(e)))
    return s.state() | dict(added=added, errors=errors)


@app.post("/api/sessions/{sid}/scan")
async def add_scan(sid: str, file: UploadFile = File(...)):
    s = get(sid)
    with s.lock:
        if s.job and "error" not in s.job:
            raise HTTPException(409, "A scan is already being processed.")
        s.job = {"label": "Receiving scan", "progress": 0.0}
    tmp = Path(tempfile.mkdtemp(prefix="headmorph_"))
    path = tmp / "scan.mov"
    try:
        size = 0
        with open(path, "wb") as out:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > MAX_VIDEO:
                    raise HTTPException(413, "That video is over 400 MB. Record 10 to 20 seconds.")
                out.write(chunk)
    except BaseException:
        s.job = None
        shutil.rmtree(tmp, ignore_errors=True)
        raise

    def run():
        try:
            with work:
                tick = lambda f: s.job.update(label="Finding the best frames", progress=round(f, 2))
                picks = scan.pick(path, tick)
                with s.lock:  # a new scan replaces the previous one but keeps uploaded photos
                    for pid in [k for k, p in s.photos.items() if p["name"].startswith("Scan ")]:
                        s.drop(pid)
                n = 0
                for rgb, skin, yaw in picks:
                    b = io.BytesIO()
                    Image.fromarray(rgb).save(b, "BMP")
                    try:
                        s.add(b.getvalue(), f"Scan {yaw:+d}°", skin)
                        n += 1
                    except pipeline.PhotoError:
                        continue
                s.job = None if n else {"error": "No usable frames in that video. Try brighter light."}
        except ValueError as e:
            s.job = {"error": str(e)}
        except Exception:
            log.exception("scan failed")
            s.job = {"error": "The scan could not be processed."}
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    threading.Thread(target=run, daemon=True).start()
    return s.state()


@app.patch("/api/sessions/{sid}/photos/{pid}")
def patch_photo(sid: str, pid: str, body: PhotoPatch):
    s = get(sid)
    with s.lock:
        if pid not in s.photos:
            raise HTTPException(404)
        for k, v in body.model_dump(exclude_none=True).items():
            s.photos[pid][k] = v
        s.changed()
    return s.state()


@app.delete("/api/sessions/{sid}/photos/{pid}")
def delete_photo(sid: str, pid: str):
    s = get(sid)
    with s.lock:
        if pid not in s.photos:
            raise HTTPException(404)
        s.drop(pid)
        s.changed()
    return s.state()


@app.get("/api/sessions/{sid}/photos/{pid}.jpg")
def photo_image(sid: str, pid: str):
    # Served from disk where possible, so listing saved heads doesn't have to open them all.
    if re.fullmatch(r"[0-9a-f]{32}", sid) and re.fullmatch(r"[0-9a-f]{12}", pid) and (f := STORE / sid / f"{pid}_thumb.jpg").exists():
        return FileResponse(f, media_type="image/jpeg")
    s = get(sid)
    if pid not in s.photos:
        raise HTTPException(404)
    data = face_crop(s.photos[pid]["photo"])
    s.thumb_file(pid).write_bytes(data)
    return Response(data, media_type="image/jpeg")


@app.get("/api/sessions/{sid}/photos/{pid}/full.jpg")
def photo_full(sid: str, pid: str):
    """The whole photo as the app uses it, for picking colours and painting parts out."""
    s = get(sid)
    if pid not in s.photos:
        raise HTTPException(404)
    b = io.BytesIO()
    export_gmod._img(s.photos[pid]["photo"].rgb).save(b, "JPEG", quality=92)
    return Response(b.getvalue(), media_type="image/jpeg")


@app.get("/api/sessions/{sid}/photos/{pid}/camera")
def photo_camera(sid: str, pid: str, head: str = "male_07"):
    """Where a photo was taken from, relative to base head `head`, for laying it over the model."""
    s = get(sid)
    if pid not in s.photos or head not in base.LABELS and not ADDON.fullmatch(head):
        raise HTTPException(404)
    try:
        b = base.load(head)
    except LookupError as e:
        raise HTTPException(404) from e
    with work, s.lock:
        face, ph = s.solve(), s.photos[pid]["photo"]
        neutral = face.neutral if face and s.photos[pid]["shape"] else pipeline.solve([ph]).neutral
    v = ph.view
    k, R, t = geometry.similarity(neutral[morph.SKIN] + np.load(morph.BIAS)[morph.SKIN], b.lms[morph.SKIN])
    turn = v.R @ R.T
    shift = k * v.t - turn @ t
    l = v.lms[morph.SKIN, :2]
    centre, reach = (l.min(0) + l.max(0)) / 2, float(np.ptp(l, axis=0).max())
    return dict(at=(-turn.T @ shift).tolist(), right=turn[0].tolist(), up=turn[1].tolist(), back=turn[2].tolist(), f=float(v.f),
                size=list(v.size), centre=centre.tolist(), reach=reach)


@app.get("/api/sessions/{sid}/photos/{pid}/mask.png")
def get_mask(sid: str, pid: str):
    s = get(sid)
    if pid not in s.photos or not s.mask_file(pid).exists():
        raise HTTPException(404)
    return FileResponse(s.mask_file(pid), media_type="image/png")


@app.put("/api/sessions/{sid}/photos/{pid}/mask")
async def set_mask(sid: str, pid: str, request: Request):
    """Store the painted-out area of a photo. An empty request clears it."""
    s = get(sid)
    if pid not in s.photos:
        raise HTTPException(404)
    if int(request.headers.get("content-length") or 0) > 20 << 20:
        raise HTTPException(413, "That mask is too large.")
    data = await request.body()
    ph = s.photos[pid]["photo"]
    mask = read_mask(data, ph) if data else None
    if mask is not None and mask.max() < 0.05:
        mask = None
    s.set_mask(pid, mask)
    return s.state()


@app.get("/api/sessions/{sid}/paint/{part}.png")
def get_paint(sid: str, part: str, head: str = "male_07"):
    """Paint as it goes on base head `head`."""
    s = get(sid)
    if not paint.known(part) or head not in base.LABELS and not ADDON.fullmatch(head):
        raise HTTPException(404)
    with work:
        try:
            layer = dict(s.layers(head)).get(part)
        except LookupError as e:
            raise HTTPException(404) from e
    if layer is None:
        raise HTTPException(404)
    return Response(layer if isinstance(layer, bytes) else paint.write(layer), media_type="image/png")


@app.put("/api/sessions/{sid}/paint/{part}")
async def set_paint(sid: str, part: str, request: Request, head: str):
    """Store what was painted on base head `head`. An empty request clears it."""
    s = get(sid)
    if not paint.known(part) or head not in base.LABELS and not ADDON.fullmatch(head):
        raise HTTPException(404)
    if int(request.headers.get("content-length") or 0) > 20 << 20:
        raise HTTPException(413, "That paint is too large.")
    data = await request.body()
    try:
        layer = await run_in_threadpool(paint.read, data, paint.size_of(part)) if data else None
        await run_in_threadpool(s.set_paint, part, layer, head)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    return {"version": s.paint_version}


@app.get("/api/sessions/{sid}/suggest")
def suggest(sid: str):
    with work:
        f = get(sid).solve()
        return [dict(id=k, mm=round(v, 1)) for k, v in pipeline.suggest_bases(f)] if f else []


@app.post("/api/sessions/{sid}/preview")
def make_preview(sid: str, body: SettingsIn, whole: bool = False):
    """whole: the page is looking at the whole body."""
    s = get(sid)
    s.remember(body)
    try:
        with work:
            h = s.head(body.settings(512))
            out = preview(h, whole)
            s.drawn = h.on_page
            return out | {"paint": {"version": s.paint_version, "base": h.base.key, "parts": list(h.paint)}}
    except LookupError as e:
        raise HTTPException(422, str(e.args[0]) if e.args else "Something chosen from an addon can't be used.") from e


@app.get("/api/sessions/{sid}/moves")
def slider_moves(sid: str, mark: str, names: str):
    """What one step of each slider does to every point of the head the page is showing, in `scale` cm."""
    s = get(sid)
    if s.drawn is None or s.drawn[0] != mark:
        raise HTTPException(409, "The head has changed since.")
    _, h, layout, turn = s.drawn
    found = handles.moves(h, names.split(",")[: len(morph.SLIDERS)])
    small = lambda d: b64(np.clip(d @ turn.T * 1000, -32767, 32767).round(), "<i2")
    return dict(scale=0.001, moves={k: [None if i is None or not np.abs(d[i][used]).max() > 5e-4 else small(d[i][used]) for i, used in layout] for k, d in found.items()})


@app.post("/api/sessions/{sid}/makeup")
def make_up(sid: str, body: SettingsIn):
    """Only the face, for when nothing but the makeup has changed."""
    s = get(sid)
    s.remember(body)
    try:
        with work:
            return {"tex": jpeg(s.head(body.settings(512)).made_up())}
    except LookupError as e:
        raise HTTPException(422, str(e.args[0]) if e.args else "Something chosen from an addon can't be used.") from e


@app.post("/api/sessions/{sid}/export")
def export(sid: str, body: ExportIn, request: Request):
    s = get(sid)
    if body.size not in (512, 1024, 2048):
        raise HTTPException(422, "Texture size must be 512, 1024 or 2048")
    if body.target == "install" and not is_local(request):
        raise HTTPException(403, "Installing only works in a browser on the computer that runs headmorph.")
    slug = export_gmod.slugify(body.title)
    s.remember(body.settings)
    with work:
        try:
            h = s.head(body.settings.settings(body.size))
        except LookupError as e:
            raise HTTPException(422, str(e.args[0]) if e.args else "Something chosen from an addon can't be used.") from e
        if body.target in ("gma", "gmod", "install", "kit"):
            files = _addon(h, body.settings, body.title)
            if body.target == "install":
                try:
                    return {"installed": str(export_gmod.install(files, body.title))}
                except FileNotFoundError as e:
                    raise HTTPException(409, str(e)) from e
            if body.target == "kit":
                picture = None
                if m := re.match(r"data:image/(?:jpeg|png);base64,", body.picture or ""):
                    try:
                        picture = base64.b64decode(body.picture[m.end():], validate=True)
                    except ValueError as e:
                        raise HTTPException(422, "That picture could not be read.") from e
                try:
                    return _file(sharing.kit(body.title, [body.title], files, picture or _jpg(portrait(h)), [h], _publisher(request)), f"{slug}_workshop.zip")
                except ValueError as e:
                    raise HTTPException(422, str(e)) from e
            return _file(*_packed(files, body.title, body.target))
        if body.target == "sbox":
            return _file(sharing.zipped(export_sbox.build(h, body.title)), f"{slug}_sbox.zip")
        if body.target in export_blender.TARGETS:
            only_head = export_blender.TARGETS[body.target]
            try:
                return _file(export_blender.build(h, body.title, only_head), f"{slug}{'_head' if only_head else ''}.glb")
            except LookupError as e:
                raise HTTPException(422, str(e.args[0]) if e.args else "That can't be exported.") from e
        if body.target == "face_look":
            return facemap.look(h)
        if body.target in facemap.TARGETS:
            return _file(*facemap.make(h, body.title, body.target))
    raise HTTPException(422, "Unknown export target")


def _addon(h, st: SettingsIn, title, slug=None) -> dict[str, bytes]:
    return export_gmod.build(h, title, st.outfit, st.body, [o for o in st.more_outfits if o != st.outfit], tuple(st.npcs), slug)


def _packed(files, title, target) -> tuple[bytes, str]:
    slug = export_gmod.slugify(title)
    if target == "gma":
        return export_gmod.package(files, title), f"{slug}.gma"
    return sharing.zipped({f"headmorph_{slug}/{k}": v for k, v in files.items()}), f"{slug}_gmod.zip"


def _jpg(a: np.ndarray) -> bytes:
    b = io.BytesIO()
    Image.fromarray(a).save(b, "JPEG", quality=92)
    return b.getvalue()


def _publisher(request) -> str | None:
    """The game's own tool for publishing, if it is on the computer the steps will be followed on."""
    at = vpk.gmod_addons_dir() if is_local(request) else None
    tool = at and at.parents[1] / "bin/gmpublish.exe"
    return str(tool) if tool and tool.exists() else None


# -- several heads in one addon -------------------------------------------------------------------
class PackIn(BaseModel):
    ids: list[Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]] = Field(min_length=1, max_length=MAX_PACK)
    title: str = Field("My Heads", min_length=1, max_length=48)
    target: Literal["gma", "gmod", "install", "kit"]
    size: Literal[512, 1024, 2048] = 1024


packs: OrderedDict[str, dict] = OrderedDict()  # finished files wait here to be fetched


def _names(heads: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """(title, file name) for each (name, id), all different."""
    out, used = [], set()
    for n, (name, _) in enumerate(heads, 1):
        name = name or f"Head {n}"
        title, k = name, 1
        while title.lower() in used or export_gmod.slugify(title)[:16] in used:
            k += 1
            title = f"{k} {name}"
        used |= {title.lower(), export_gmod.slugify(title)[:16]}
        out.append((title, export_gmod.slugify(title)[:16]))
    return out


def _grid(pictures: list[np.ndarray]) -> np.ndarray:
    n = int(np.ceil(np.sqrt(len(pictures))))
    rows = int(np.ceil(len(pictures) / n))
    cell = 512 // n
    out = np.full((512, 512, 3), int(_GREY * 255), np.uint8)
    top = (512 - rows * cell) // 2
    for i, p in enumerate(pictures):
        row = min(n, len(pictures) - i // n * n)  # the last row may be short, so centre it
        y, x = top + i // n * cell, (512 - row * cell) // 2 + i % n * cell
        out[y : y + cell, x : x + cell] = np.asarray(Image.fromarray(p).resize((cell, cell), Image.LANCZOS))
    return out


def _make_pack(job: dict, body: PackIn, tool):
    files, heads, pictures, skipped = {}, [], [], []
    todo = []
    for sid in dict.fromkeys(body.ids):
        try:
            todo.append((get(sid).name, sid))
        except HTTPException:
            skipped.append("A head that was deleted")
    names = _names(todo)
    for i, ((title, slug), (_, sid)) in enumerate(zip(names, todo)):
        job |= {"done": i, "label": f"Making {title}"}
        s = get(sid)
        st = SettingsIn(**(s.settings or {}))
        try:
            with work:
                h = s.head(st.settings(body.size))
                files |= _addon(h, st, title, f"{export_gmod.slugify(body.title)[:12]}_{slug}")
                if body.target == "kit":
                    pictures.append(portrait(h, 512 if len(todo) == 1 else 256))
            heads.append((title, h if h.credits else None))
        except (LookupError, HTTPException, ValueError) as e:
            skipped.append(f"{title}: {(e.detail if isinstance(e, HTTPException) else str(e.args[0]) if e.args else '') or 'it could not be made'}")
        finally:
            s.cache = None  # two dozen finished heads would fill the memory
    job |= {"skipped": skipped, "label": "Packing"}
    if not heads:
        raise ValueError("None of those heads could be made. " + " ".join(skipped))
    export_gmod._share(files)
    if body.target == "install":
        job["installed"] = str(export_gmod.install(files, body.title))
    elif body.target == "kit":
        slug = export_gmod.slugify(body.title)
        job["file"] = sharing.kit(body.title, [t for t, _ in heads], files, _jpg(_grid(pictures)), [h for _, h in heads if h], tool), f"{slug}_workshop.zip"
    else:
        job["file"] = _packed(files, body.title, body.target)
    job |= {"made": len(heads), "done": len(todo)}


@app.post("/api/packs")
def start_pack(body: PackIn, request: Request):
    """Put several saved heads in one addon, each as it was last set up. Ask `/api/packs/<id>` how far it is."""
    if body.target == "install" and not is_local(request):
        raise HTTPException(403, "Installing only works in a browser on the computer that runs headmorph.")
    if any(j["state"] == "working" for j in packs.values()):
        raise HTTPException(409, "Another pack is being made. Wait for it to finish.")
    pid, tool = uuid.uuid4().hex, _publisher(request)
    job = packs[pid] = dict(state="working", label="Starting", done=0, total=len(body.ids), skipped=[])
    while len(packs) > 2:
        packs.popitem(last=False)

    def run():
        try:
            _make_pack(job, body, tool)
            job["state"] = "ready"
        except (ValueError, FileNotFoundError) as e:
            job.update(state="failed", error=str(e))
        except Exception:
            log.exception("pack failed")
            job.update(state="failed", error="The pack could not be made.")

    threading.Thread(target=run, daemon=True).start()
    return {"id": pid}


def _pack(pid) -> dict:
    if pid not in packs:
        raise HTTPException(404, "That pack is no longer here. Make it again.")
    return packs[pid]


@app.get("/api/packs/{pid}")
def pack_progress(pid: str):
    return {k: v for k, v in _pack(pid).items() if k != "file"}


@app.get("/api/packs/{pid}/file")
def pack_file(pid: str):
    job = _pack(pid)
    if "file" not in job:
        raise HTTPException(404, "That pack isn't ready.")
    return _file(*job["file"])


# -- heads as files -------------------------------------------------------------------------------
@app.get("/api/sessions/{sid}/share")
def share(sid: str):
    """One head as a file someone else can open and carry on with. It contains the photos."""
    s = get(sid)
    with s.lock:
        photos = []
        for p in s.photos.values():
            b = io.BytesIO()
            export_gmod._img(p["photo"].rgb).save(b, "JPEG", quality=95)
            mask = s.mask_file(p["id"])
            photos.append(dict(picture=b.getvalue(), mask=mask.read_bytes() if mask.exists() else None, shape=p["shape"], skin=p["skin"]))
        st = SettingsIn(**(s.settings or {}))
        data = sharing.wrap(s.name, st.model_dump(), photos, {"base": s.paint_base, "parts": s.paint.files()}, _tags(st))
        return _file(data, f"{export_gmod.slugify(s.name)}.headmorph")


def _without_missing(st: SettingsIn, known: dict) -> tuple[SettingsIn, list[str]]:
    """Settings with the nearest ordinary choice in place of anything from addons this computer doesn't have."""
    lost, missing = {}, []

    def here(tag):
        if not tag.startswith("addon:"):
            return True
        try:
            addon_parts.find(tag[6:])
            return True
        except LookupError:
            d = known.get(tag) if isinstance(known.get(tag), dict) else {}
            part, title = (re.sub(r"\s+", " ", str(d.get(k) or ""))[:80] for k in ("label", "title"))
            missing.append(f"“{part}” from the addon “{title}”" if title else "Something from an addon")
            return False

    if not here(st.base):
        lost["base"] = "male_07"
    if not here(st.body):
        lost["body"] = "auto"
    if st.hair_style == "borrow" and not here(st.hair_from):
        lost |= {"hair_style": "keep", "hair_from": "female_04"}
    worn = [x for x in st.accessories if here(x)]
    return st.model_copy(update=lost | {"accessories": worn, "adjust": {k: v for k, v in st.adjust.items() if k in worn}}), missing


def _open_shared(data: bytes) -> dict:
    got = sharing.unwrap(data)
    try:
        st = SettingsIn(**got["settings"])
        st, missing = _without_missing(st, got["addons"])
        st.settings(512)  # refuses anything unknown
    except (ValueError, TypeError, HTTPException) as e:
        raise ValueError("That head uses choices this version doesn't know. Update headmorph to open it.") from e
    s = Session(uuid.uuid4().hex)
    try:
        s.name, s.settings, failed = got["name"], st.model_dump(), 0
        for i, p in enumerate(got["photos"][:MAX_PHOTOS], 1):
            try:
                new = s.add(p["picture"], f"Photo {i}", p["skin"])
            except pipeline.PhotoError:
                failed += 1
                continue
            new["shape"] = p["shape"]
            if p["mask"]:
                s.set_mask(new["id"], read_mask(p["mask"], new["photo"]))
        for part, png_ in got["paint"]["parts"].items():
            on = got["paint"]["base"]
            if part != "face" or on in base.LABELS:
                if (layer := paint.read(png_, paint.size_of(part))) is not None:
                    s.set_paint(part, layer, on)
        s.save()
    except BaseException:
        shutil.rmtree(s.dir, ignore_errors=True)
        raise
    with sessions_lock:
        sessions[s.id] = s
    return dict(id=s.id, name=s.name, missing=list(dict.fromkeys(missing)), failed=failed)


@app.post("/api/heads")
async def open_shared(file: UploadFile = File(...)):
    data = await file.read(sharing.MOST + 1)
    if len(data) > sharing.MOST:
        raise HTTPException(413, "That file is too big to be a head.")
    try:
        return await run_in_threadpool(_open_shared, data)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


# -- help -----------------------------------------------------------------------------------------
class UpdatesIn(BaseModel):
    on: bool | None = None
    now: bool = False


@app.post("/api/updates")
def look_for_update(body: UpdatesIn, request: Request):
    if not is_local(request):
        raise HTTPException(403, "Only the computer running headmorph can look for a newer version.")
    if body.on is not None:
        updates.enable(body.on)
    return updates.check(body.now)


class ReportIn(BaseModel):
    note: str = Field("", max_length=4000)
    errors: list[Annotated[str, Field(max_length=2000)]] = Field([], max_length=50)
    session: str | None = None
    photos: bool = False


@app.post("/api/report")
def problem_report(body: ReportIn, request: Request):
    """Everything useful for finding out what went wrong. Photos only if asked for."""
    st, photos = None, []
    if body.session:
        s = get(body.session)
        st = s.settings
        for p in s.photos.values():
            b = io.BytesIO()
            if body.photos:
                export_gmod._img(p["photo"].rgb).save(b, "JPEG", quality=90)
            facts = {k: p[k] for k in ("yaw", "pitch", "face_px", "shape", "skin")} | {"size": list(p["photo"].rgb.shape[1::-1]), "touched": p["photo"].mask is not None}
            photos.append((facts, b.getvalue() or None))
    local = is_local(request)
    about = {"Garry's Mod": "found" if vpk.gmod_addons_dir() else "not found", "Browser": request.headers.get("user-agent", "")[:200],
             "Opened from": "this computer" if local else "another device", "Network access": "on" if access.lan else "off"}
    return _file(report.build(body.note, body.errors, st, photos, about, local), f"headmorph_report_{time.strftime('%Y%m%d_%H%M')}.zip")


def _file(data: bytes, name: str) -> Response:
    return Response(data, media_type="application/octet-stream",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.get("/api/sessions/{sid}/phone")
def phone_link(sid: str, request: Request):
    get(sid)
    if not access.lan:
        return dict(url=None)
    import segno

    host = request.headers.get("host", "")
    if _hostname(request) in _LOCAL:  # the phone cannot reach "localhost"
        ip = lan_address()
        if ip is None:
            return dict(url=None)
        host = f"{ip}:{access.port}"
    scheme = request.headers.get("x-forwarded-proto", request.url.scheme)
    url = f"{'https' if scheme == 'https' else 'http'}://{host}/phone?s={sid}&k={access.token}"
    return dict(url=url, svg=segno.make(url, error="m").svg_data_uri(scale=6, dark="#23281f", light="#eef1ea", border=3))


app.mount("/static", StaticFiles(directory=WEB), name="static")


def _token() -> str:
    f = STORE / ".access_key"
    STORE.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        f.write_text(secrets.token_urlsafe(12))
        f.chmod(0o600)
    return f.read_text().strip()


def prepare(progress=lambda done, total: None):
    """Draw each base head's picture once, then keep it. Raises FileNotFoundError if the game is missing."""
    todo = [k for k in base.available() if not (paths.CACHE / f"head6_{k}.jpg").exists()]
    for i, key in enumerate(todo):
        progress(i, len(todo))
        base_thumb(key)
    if todo:
        progress(len(todo), len(todo))


class Runner:
    """The web server on a background thread, so a window or terminal can start and stop it."""

    def __init__(self):
        self.server = self.thread = self.error = None

    @property
    def running(self) -> bool:
        return bool(self.thread and self.thread.is_alive() and self.server.started)

    def start(self, port: int, lan: bool, timeout=20.0):
        """Returns once connections are accepted. Raises OSError if the port is taken."""
        import uvicorn

        # Try both addresses whichever we want: systems let another program hold one while we take the
        # other, and browsers could then reach either.
        for host in ("0.0.0.0", "127.0.0.1"):
            self._bind(host, port).close()
        sock = self._bind("0.0.0.0" if lan else "127.0.0.1", port)
        access.port, access.lan, access.token = port, lan, _token() if lan else None
        self.server = uvicorn.Server(uvicorn.Config(app, log_config=None, timeout_graceful_shutdown=3))
        self.thread = threading.Thread(target=self.server.run, kwargs={"sockets": [sock]}, daemon=True)
        self.thread.start()
        end = time.time() + timeout
        while not self.server.started:
            if not self.thread.is_alive() or time.time() > end:
                sock.close()
                raise RuntimeError("The server did not start. See the log for details.")
            time.sleep(0.05)

    @staticmethod
    def _bind(host, port):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        # Windows would otherwise let two programs share the port and split the traffic.
        exclusive = getattr(socket, "SO_EXCLUSIVEADDRUSE", None)
        try:
            sock.setsockopt(socket.SOL_SOCKET, exclusive or socket.SO_REUSEADDR, 1)
            sock.bind((host, port))
        except OSError:
            sock.close()
            raise
        return sock

    def stop(self):
        if self.server:
            self.server.should_exit = True
            self.thread.join(8)
        self.server = self.thread = None

    @staticmethod
    def urls() -> tuple[str, str | None]:
        """(address on this computer, address for other devices or None)."""
        # The version is part of the address, or a browser could show a page it kept from an older copy.
        key = f"?v={BUILD}" + (f"&k={access.token}" if access.token else "")
        ip = lan_address() if access.lan else None
        return f"http://localhost:{access.port}/{key}", f"http://{ip}:{access.port}/{key}" if ip else None


def main():
    p = argparse.ArgumentParser(prog="headmorph", description="Turn photos into HL2-style heads.")
    p.add_argument("--lan", action="store_true", help="let phones and other computers connect, using a private link")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args()
    try:
        prepare(lambda i, n: print(f"\r  Drawing base heads {i}/{n} (first run only)", end="\n" if i == n else "", flush=True))
    except FileNotFoundError as e:
        raise SystemExit(f"\n  {e}") from None
    run = Runner()
    try:
        run.start(a.port, a.lan)
    except OSError:
        raise SystemExit(f"  Port {a.port} is already in use. Try --port {a.port + 1}.") from None
    here, network = run.urls()
    print(f"\n  On this computer:  {here}")
    if network:
        print(f"  On your network:   {network}\n  Anyone with that link can use the app. Delete projects/.access_key to change it.")
    else:
        print("  Add --lan for phone scanning and sharing.")
    print("  Press Ctrl+C to stop.\n")
    if not a.no_browser:
        import webbrowser

        webbrowser.open(here)
    try:
        while run.running:
            time.sleep(0.5)
    except KeyboardInterrupt:
        run.stop()


if __name__ == "__main__":
    main()
