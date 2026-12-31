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
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field, model_validator

from . import BUILD, accessories, addon_parts, base, bodies, export_gmod, export_sbox, eyes, geometry, handles, morph, paths, pipeline, scalp, scan, texture, wear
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
        self.used = self.created = time.time()
        self.name = ""
        self.settings: dict | None = None  # as last sent by the page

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
        s.version = 1
        return s

    def save(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        meta = [{k: v for k, v in p.items() if k != "photo"} for p in self.photos.values()]
        paths.write(self.dir / "session.json", json.dumps(
            {"name": self.name, "created": self.created, "settings": self.settings, "photos": meta}).encode())

    def thumb_file(self, pid) -> Path:
        return self.dir / f"{pid}_thumb.jpg"

    def mask_file(self, pid) -> Path:
        return self.dir / f"{pid}_mask.png"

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

    def solve(self):
        with self.lock:
            use = [p["photo"] for p in self.photos.values() if p["shape"]]
            if use and self.face is None:
                self.face = pipeline.solve(use)
            return self.face

    def head(self, st: pipeline.Settings) -> pipeline.Head:
        with self.lock:
            key = (self.version, repr(st))
            if self.cache and self.cache[0] == key:
                return self.cache[1]
            face = self.solve()
            skin = [p["photo"] for p in self.photos.values() if p["skin"]]
            for p in self.photos.values():  # skin-only photos still need a camera of their own
                if p["skin"] and not p["shape"]:
                    pipeline.solve([p["photo"]])
            h = pipeline.make(face, skin, st, shape_photos=[p["photo"] for p in self.photos.values() if p["shape"]])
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
    depth: float = Field(0.5, ge=0, le=1)
    hair_style: Literal[tuple(wear.HAIR)] = "keep"
    hair_volume: float = Field(1.0, ge=0, le=2)
    hair_from: str = Field("female_04", pattern=r"^(addon:[0-9a-f]{12}|[a-z]+(_\d\d)?)$")
    hair_up: float = Field(0.0, ge=-6, le=6)
    hair_forward: float = Field(0.0, ge=-6, le=6)
    hair_size: float = Field(1.0, ge=0.6, le=1.6)
    smooth: float = Field(0.5, ge=0, le=1)
    rosy: float = Field(0.0, ge=0, le=1)
    beard: Literal[tuple(wear.BEARD)] = "photo"
    accessories: list[str] = Field([], max_length=accessories.MOST)
    adjust: dict[str, Annotated[list[float], Field(min_length=4, max_length=4)]] = {}
    body: str = "auto"
    outfit: Literal[tuple(bodies.OUTFITS)] = "group01"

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
        plain = self.model_dump(exclude={"extreme"}) | dict(
            sliders={k: v for k, v in self.sliders.items() if k in morph.SLIDERS and v}, hair=rgb(self.hair),
            iris=rgb(self.iris), skin=rgb(self.skin), beard_colour=rgb(self.beard_colour), size=size,
            accessories=tuple(dict.fromkeys(self.accessories)),
            adjust={k: tuple(float(np.clip(x, lo, hi)) for x, lo, hi in zip(v, accessories.LEAST, accessories.FURTHEST))
                    for k, v in self.adjust.items() if k in self.accessories and np.isfinite(v).all()})
        return pipeline.Settings(**plain)


class ExportIn(BaseModel):
    settings: SettingsIn
    title: str = Field("My Head", min_length=1, max_length=48)
    target: str
    size: int = 1024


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


def _names(st: pipeline.Settings) -> dict:
    """What the addon things in use are called, for a page that hasn't looked through the addons."""
    out = {}
    for tag in {st.base, st.body, st.hair_from, *st.accessories}:
        if tag.startswith("addon:"):
            try:
                out[tag] = {k: v for k, v in addon_parts.find(tag[6:]).items() if k in ("kind", "label", "title", "sort")}
            except LookupError:  # hair that was chosen once but isn't worn now
                pass
    return out


def preview(h: pipeline.Head) -> dict:
    m = h.base.mdl
    shapes = pipeline.stage("expressions", [h.pos], lambda: export_sbox.morphs(h))
    combo = {n: sum(shapes[k] * w for k, w in parts.items()) for n, parts in EXPRESSIONS.items()}
    flat = {i: eyes.flat_eye(h.base, i, e, h.iris, head=h) for i, e in eyes.eye_meshes(h.base)}
    uv = m.verts["uv"]
    at = bodies.scene(h, h.settings.body, h.settings.outfit)
    parts = []

    def add(kind, pos, normal, u, tris, tex, alpha=None, bump=None, morphs={}):
        used, inv = np.unique(tris, return_inverse=True)
        parts.append(dict(kind=kind, pos=b64(pos[used]), normal=b64(normal[used]), uv=b64(u[used]), index=b64(inv.reshape(-1), "<u4"),
                          tex=None if tex is None else png(tex) if alpha else jpeg(tex), alpha=alpha, bump=png(bump[..., :3]) if bump is not None else None,
                          morphs={n: b64(d[used]) for n, d in morphs.items() if np.abs(d[used]).max() > 1e-3}))

    for i, me in enumerate(m.meshes):
        kind = h.base.kinds[i]
        if not len(me.tris) or kind == "body" or not h.shown(i):
            continue
        if i in flat:
            u = uv.copy()
            tex, u[me.start : me.start + me.count] = flat[i]
            add("eye", at.pos, at.normal, u, me.tris, tex, morphs=combo)
        elif kind == "face":
            add("face", at.pos, at.normal, uv, me.tris, h.face_tex, bump=h.relief, morphs=combo)
        else:
            t = h.tinted(i)
            add(kind, at.pos, at.normal, uv, me.tris, h.base.textures.get(i) if t is None else t,
                "blend" if h.base.see_through(i) else None, morphs=combo if kind == "mouth" else {})
    for pos, normal, u, tris, b, i in at.body:
        if isinstance(i, np.ndarray):
            add("neck", pos, normal, u, tris, i)
            continue
        tex = bodies.sheet(b, i, h)
        if tex is not None:
            tex = tex[::2, ::2]
            if tex.shape[2] > 3 and (re.search(r"blendtintbybasealpha.{0,4}1", b.vmt(i)) if b.content else "/player/" in b.path):  # player clothes are grey and tinted in game; show the default blue
                tint = tex[..., 3:]
                tex = tex[..., :3] * (1 - tint + tint * np.array([0.35, 0.5, 0.58]))
        add("body", pos, normal, u, tris, tex)
    for e, pos in zip(h.extras, at.extras):
        add({"lens": "lens", "skin": "scalp"}.get(e.look, "wear"), pos, e.normal, e.uv, e.tris, e.texture,
            "blend" if e.look == "lens" else "cut" if e.look == "hair" else None)
    # A head on another body is drawn where that body holds it, so its handles go along.
    f = np.unique(h.base.face.tris)
    k_, R, t = geometry.similarity(h.pos[f[::7]], at.pos[f[::7]])
    place = np.eye(4)
    place[:3, :3], place[:3, 3] = k_ * R, t
    grips = [dict(name=g["name"], at=[round(float(x), 3) for x in k_ * R @ g["at"] + t],
                  moves={k: [round(float(x), 4) for x in R @ v] for k, v in g["moves"].items()}) for g in handles.find(h)]
    hexc = lambda c: None if c is None else "#" + "".join(f"{int(min(max(x, 0), 1) * 255):02x}" for x in c)
    return dict(parts=parts, iris=hexc(h.iris), hair=hexc(h.hair_rgb), skin=hexc(h.cmap.dst if h.cmap else None),
                expressions=list(EXPRESSIONS), credit=pipeline.credit(h), names=_names(h.settings), handles=grips, place=[round(float(x), 5) for x in place.ravel()], matched=scalp.DONORS.get(h.matched, ""))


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
    return dict(bases=bases, problem=problem, sliders=morph.SLIDERS, skull=list(morph.SKULL_SLIDERS), outfits=bodies.OUTFITS,
                bodies=bodies.available() if bases else {}, hair=wear.HAIR, beards=wear.BEARD, accessories=accessories.available() if bases else {}, donors=scalp.DONORS, most=morph.MOST, wear_most=accessories.MOST, local=local, lan=access.lan, window=access.window,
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
    return _picture(f"hair6_{key}", lambda: _worn(pipeline.Settings(base=on, hair_style="borrow", hair_from=key), cam))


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
    with s.lock:
        ph.mask = mask
        if mask is None:
            s.mask_file(pid).unlink(missing_ok=True)
        else:  # stored re-encoded, never as received
            b = io.BytesIO()
            a = Image.fromarray((mask * 255).astype("u1"))
            red = [Image.new("L", a.size, v) for v in (229, 80, 60)]
            Image.merge("RGBA", [*red, a]).save(b, "PNG")
            paths.write(s.mask_file(pid), b.getvalue())
        s.changed()
    return s.state()


@app.get("/api/sessions/{sid}/suggest")
def suggest(sid: str):
    with work:
        f = get(sid).solve()
        return [dict(id=k, mm=round(v, 1)) for k, v in pipeline.suggest_bases(f)] if f else []


@app.post("/api/sessions/{sid}/preview")
def make_preview(sid: str, body: SettingsIn):
    s = get(sid)
    s.remember(body)
    try:
        with work:
            return preview(s.head(body.settings(512)))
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
    with work:
        try:
            h = s.head(body.settings.settings(body.size))
        except LookupError as e:
            raise HTTPException(422, str(e.args[0]) if e.args else "Something chosen from an addon can't be used.") from e
        if body.target in ("gma", "gmod", "install"):
            files = export_gmod.build(h, body.title, body.settings.outfit, body.settings.body)
            if body.target == "install":
                try:
                    return {"installed": str(export_gmod.install(files, body.title))}
                except FileNotFoundError as e:
                    raise HTTPException(409, str(e)) from e
            if body.target == "gma":
                return _file(export_gmod.package(files, body.title), f"{slug}.gma")
            return _file(_zip({f"headmorph_{slug}/{k}": v for k, v in files.items()}), f"{slug}_gmod.zip")
        if body.target == "sbox":
            return _file(_zip(export_sbox.build(h, body.title)), f"{slug}_sbox.zip")
    raise HTTPException(422, "Unknown export target")


def _zip(files: dict[str, bytes]) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        for k, v in files.items():
            z.writestr(k, v)
    return b.getvalue()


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
