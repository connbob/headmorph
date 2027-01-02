"""Photos + settings -> a finished head, independent of any export format."""
from __future__ import annotations

import io
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field, replace

import numpy as np
from PIL import Image, ImageOps

from . import accessories, addon_parts, base, bodies, conform, eyes, fit, landmarks, makeup, morph, paint, scalp, texture, wear

FACE_PX = 1100  # photos are reduced so the face is about this many pixels across


class PhotoError(ValueError):
    pass


def load_photo(data: bytes) -> texture.Photo:
    try:
        im = Image.open(io.BytesIO(data))
        if im.width * im.height > 120_000_000:
            raise PhotoError("That image is too large.")
        im = ImageOps.exif_transpose(im)
    except PhotoError:
        raise
    except Exception as e:
        raise PhotoError("That file could not be read as an image.") from e
    if im.mode in ("RGBA", "LA", "P"):  # flatten cut-outs onto grey rather than black
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, (128, 128, 128, 255)), im)
    im = im.convert("RGB")
    im.thumbnail((3000, 3000), Image.LANCZOS)
    lms = landmarks.detect(np.asarray(im))
    if lms is None:
        raise PhotoError("No face found. Use a clear photo turned no more than about 60° from the camera.")
    face = np.ptp(lms[:, 0])
    if face < 90:
        raise PhotoError(f"The face is only {face:.0f} pixels wide. Use a closer or higher-resolution photo.")
    if face > FACE_PX:
        k = FACE_PX / face
        size = (round(im.width * k), round(im.height * k))
        lms = lms * [size[0] / im.width, size[1] / im.height, k]
        im = im.resize(size, Image.LANCZOS)
    return texture.Photo(np.asarray(im, np.float32) / 255, fit.View(lms, im.size))


@dataclass
class Settings:
    base: str = "male_07"
    strength: float = 1.0
    sliders: dict = field(default_factory=dict)
    even_light: float = 0.6
    detail: float = 1.0
    grit: float = 0.35
    hair: tuple | None = None  # rgb 0..1
    iris: tuple | None = None
    stubble: float | None = None  # None = decide from the photo
    size: int = 1024
    shine: float = 0.25  # 0 is matte, 1 is what Valve gives the citizens
    outline: float = 1.0  # how far the skull follows the head's edge in the photos
    hair_style: str = "keep"
    hair_volume: float = 1.0  # 0..2
    hair_from: str = "female_04"  # whose hair, when hair_style is "borrow"
    hair_up: float = 0.0  # cm
    hair_forward: float = 0.0
    hair_size: float = 1.0
    beard: str = "photo"
    beard_colour: tuple | None = None  # the same as the hair unless given
    accessories: tuple = ()  # hats, glasses and so on, by their names in `accessories`
    adjust: dict = field(default_factory=dict)  # how each was moved by hand, see `accessories.fit_all`
    smooth: float = 0.5  # evens out the sides of the face and the neck, 0..1
    rosy: float = 0.0  # flushed cheeks and nose, 0..1
    depth: float = 0.5  # raised pores and creases, 0..1
    skin: tuple | None = None  # skin colour to aim for
    body: str = "auto"
    outfit: str = "group01"
    body_skin: bool = True  # bare skin on an addon's body takes the head's colour
    tidy: bool = True  # work around stray hair, glasses, shadows and shine
    makeup: dict = field(default_factory=dict)  # {kind: {style, colour, strength}}, see `makeup`. Nothing else is worked out from it.


@dataclass
class Head:
    settings: Settings
    base: base.Base
    warp: morph.HeadWarp
    pos: np.ndarray
    normal: np.ndarray
    jac: np.ndarray
    face_tex: np.ndarray
    cmap: texture.ColourMap | None
    iris: np.ndarray | None
    extras: list[wear.Extra] = field(default_factory=list)
    hidden: frozenset = frozenset()  # kinds of base mesh left out
    hair_rgb: tuple | None = None
    relief: np.ndarray | None = None  # normal map for the face
    credits: list = field(default_factory=list)  # addons that parts of this head come from
    matched: str = ""  # hairstyle picked to match the photos
    paint: dict = field(default_factory=dict)  # laid over the skin by hand, see `paint`. Only for what is exported or drawn.
    _made_up: tuple = (None, None)

    def made_up(self):
        """The face with makeup on. `face_tex` stays bare, as the neck, hands and body take their colour from it."""
        worn = repr(self.settings.makeup)
        if self._made_up[0] != worn:
            self._made_up = worn, makeup.over(self.base, self.face_tex, self.settings.makeup, bodies.tone(self), "hair" not in self.hidden)
        return self._made_up[1]

    def painted_face(self):
        return paint.over(self.made_up(), self.paint.get("face"))

    def painted(self, e: wear.Extra):
        """The texture of one of `extras`, with any paint on it."""
        return paint.over(e.texture, self.paint.get(e.name) if e.look == "skin" else None)

    def tinted(self, i):
        """Valve's modelled hair in the chosen colour, or None to leave it alone."""
        if self.settings.hair is None or self.base.kinds[i] != "hair" or i not in self.base.textures:
            return None
        t = self.base.textures[i]
        if t.shape[2] < 4:
            t = np.dstack([t, np.ones(t.shape[:2], np.float32)])
        return scalp.tinted(t, self.settings.hair)

    def shown(self, i) -> bool:
        return self.base.kinds[i] not in self.hidden


def credit(head: Head) -> str:
    """Who to ask before publishing this head, or nothing."""
    by = {}
    for what, title in head.credits:
        name = re.sub(r"[^ -~]|[\"\\\\{}]", "", title)[:80]  # it ends up inside files, so only plain letters
        by.setdefault(name, []).append("accessories" if what == "accessory" else what)
    if not by:
        return ""
    parts = ", ".join(f"{' and '.join(dict.fromkeys(v))} from '{k}'" for k, v in by.items())
    return f"Made with parts of Garry's Mod addons: {parts}. Ask {'its author' if len(by) == 1 else 'their authors'} before publishing it."


def solve(photos: list[texture.Photo]) -> fit.Face:
    return fit.fit([p.view for p in photos])


def suggest_bases(face: fit.Face, n=3) -> list[tuple[str, float]]:
    """Base heads ordered by how little they would need to be deformed (mean mm)."""
    from .geometry import similarity

    T = face.neutral + np.load(morph.BIAS)
    out = []
    for k in base.available():
        L = base.load(k).lms
        s, R, t = similarity(T[:468], L[:468])
        out.append((k, float(10 * np.linalg.norm(s * T[:468] @ R.T + t - L[:468], axis=1).mean())))
    return sorted(out, key=lambda x: x[1])[:n]


_stages: OrderedDict = OrderedDict()
_stages_lock = threading.Lock()


def stage(key, uses, build):
    """Reuse an earlier result while everything it was made from is unchanged. `uses`: objects compared by identity."""
    key = (key, *(id(x) for x in uses))
    with _stages_lock:
        if key in _stages:
            _stages.move_to_end(key)
            return _stages[key][1]
    out = build()
    with _stages_lock:
        _stages[key] = uses, out  # holding `uses` keeps their ids from being given to something else
        while len(_stages) > 24:
            _stages.popitem(last=False)
    return out


def make(face: fit.Face | None, photos: list[texture.Photo], st: Settings, size=None, shape_photos=None) -> Head:
    """photos: used for skin. shape_photos: used for the outline and hair, the same ones unless given."""
    b = base.load(st.base)
    size = size or st.size
    seen = photos if shape_photos is None else shape_photos
    pixels = [x for p in [*photos, None, *seen] for x in ((p.rgb, p.mask, p.view) if p else (None,))]
    worn = [accessories.item(t, (st.adjust.get(t) or accessories.PLAIN)[3]) for t in st.accessories]
    hat = any(i.kind == "hat" for i in worn)
    if hat and st.hair_style == "keep" and "hat" in b.kinds:
        st = replace(st, hair_style="none")  # there is nothing under a hat that belongs to the head, such as Odessa's
    found, looked = stage("hair colour", pixels, lambda: texture.look_for_hair(seen))
    matched = ""
    if st.hair_style == "photo":  # the game's hairstyle nearest to theirs, or none if they are shaved or bald
        near = stage("nearest hair", pixels, lambda: scalp.closest(seen, found)) if found else []
        matched = near[0][0] if near else ""
        st = replace(st, hair_style="borrow" if near else "none" if looked else "keep", hair_from=matched or st.hair_from)
    bare = st.hair_style != "keep"
    # The edge of the head in the photos includes the hair, so a bare skull must not grow to meet it.
    outline = 0.0 if bare and found is not None else st.outline
    glasses = tuple(t for t, i in zip(st.accessories, worn) if i.kind == "glasses")
    loose = tuple(t for t in st.accessories if t not in glasses)

    def shape():
        warp = morph.build(b, face.neutral if face else None, st.strength, st.sliders, seen, outline)
        warp.bare, warp.beard = bare, st.beard
        pos, normal, jac = morph.apply(b, warp)
        lids = warp.lids
        if bare or loose:
            ids = np.unique(b.face.tris)
            hidden = bare and (st.base in scalp.NO_EARS or st.base == "alyx")
            dome = scalp.Dome(warp.target, pos[ids], warp, warp.source, bare and st.base in scalp.NO_EARS, scalp.slimness(b) if hidden else 1.0, bodies.own_nape(b))
            if loose:
                top = np.unique(np.concatenate([me.tris.ravel() for me, k in zip(b.mdl.meshes, b.kinds) if k in ("face", "hair") and len(me.tris)]))
                got = accessories.fit_all(loose, st.adjust, warp.target, dome, [], wear.solid(pos, b.face.tris), None if bare else wear.Skull(pos[top]))
                warp.hats = [e for kind, es in got if kind == "hat" for e in es]
                warp.worn = [e for kind, es in got if kind != "hat" for e in es]
                warp.masks = [e for kind, es in got if kind == "mask" for e in es if e.look == "cloth"]
            if bare:  # long hair leaves lumps at the back of the neck, which needs covering as well
                n0 = wear._unit(b.pos[ids] - conform.CENTRE)
                deep = np.linalg.norm(b.pos[ids] - conform.CENTRE, axis=1) - np.linalg.norm(wear.bare(b, b.lms)[ids] - conform.CENTRE, axis=1)
                low = (n0[:, 2] < -0.35) & (n0[:, 1] < -0.45) & (b.pos[ids, 1] > b.lms[152, 1] - 3)
                dome.nape = dome.earless or bool((deep[low] > 0.9).sum() > 12)
                if st.base == "alyx":  # her head stops behind the jaw, where her hair would hide it
                    dome.side = (84, 104)
            warp.dome = dome
            pos = morph.cover(b, warp, pos)
            if bare:
                pos, normal = scalp.iron(b, pos, normal, dome)
        return warp, pos, normal, jac, pos - lids  # last: with the eyelids as they were, which is how photos see them

    warp, pos, normal, jac, plain = stage(("shape", st.strength, repr(sorted(st.sliders.items())), outline, bare, st.beard, loose, repr([st.adjust.get(t) for t in loose])),
                                   [b, face, *pixels], shape)
    borrowed = None
    if st.hair_style == "borrow":
        detail = 1024 if size > 256 else 384  # small pictures need less
        borrowed = addon_parts.donor(st.hair_from[6:], detail) if st.hair_from.startswith("addon:") else scalp.donor(st.hair_from, detail)
    hair = st.hair or found or (borrowed and borrowed.colour()) or (0.16, 0.11, 0.08)
    look = (st.hair_style, borrowed and st.hair_from, found, st.beard, hair, st.hair, st.even_light, st.detail, st.grit, st.stubble, st.tidy, st.skin, st.smooth, st.rosy, st.beard_colour, size)

    def skin():
        tex, cmap = texture.build(b, warp, plain, normal, photos, size, st.even_light, st.detail, st.grit, st.hair,
                                  st.stubble, st.hair_style, st.beard, hair, st.tidy, st.skin, st.smooth, st.rosy, st.beard_colour)
        bumpy = st.depth > 0 and (photos or st.beard not in ("photo", "none"))
        top = None
        if bare:
            ids, bary = texture.uv_layout(b, b.face, size)
            P = texture.raster.interpolate(ids, bary, b.face.tris, pos)
            hairs = scalp.underpaint(borrowed, warp.dome, st.hair or found) if borrowed else None
            roots = found or (0.16, 0.11, 0.08) if st.hair_style == "none" else hair  # a shaved scalp shows a shadow, never a dye
            top = crown(warp.dome, tex, P, ids >= 0, st.hair_style, roots, hairs,
                        (wear.solid(pos, b.face.tris), wear.solid(normal, b.face.tris),
                         wear.solid(texture.raster.vertex_normals(pos, b.face.tris, b.weld), b.face.tris)))
            if hairs:
                c, a = hairs(P)
                tex = np.dstack([tex[..., :3] + (c - tex[..., :3]) * (a * (ids >= 0))[..., None], tex[..., 3]]).astype(np.float32)
        return tex, cmap, texture.relief(tex, st.depth) if bumpy else None, top

    tex, cmap, relief, top = stage(("skin", look, st.depth), [pos, *pixels], skin)
    iris = np.array(st.iris) if st.iris else texture.iris_colour(photos)
    extras = dress(b, warp, pos, st, found, borrowed, glasses)
    if top is not None and (warp.hats or warp.masks):
        top = replace(top, pos=scalp.under_hat(top.pos, warp.hats, masks=warp.masks))
    extras = [e for e in (top, *warp.hats) if e is not None] + extras
    hidden = {"glasses"} | ({"hair", "hat"} if bare else set()) | ({"hat"} if warp.hats else set())
    credits = [("hair", borrowed.title)] if borrowed and borrowed.title else []
    credits += [("head", addon_parts.find(st.base[6:])["title"])] if st.base.startswith("addon:") else []
    credits += [("body", addon_parts.find(st.body[6:])["title"])] if st.body.startswith("addon:") else []
    credits += [("accessory", i.title) for i in worn if i.title]
    head = Head(st, b, warp, pos, normal, jac, tex, cmap, iris, extras, frozenset(hidden), hair, relief, credits, matched)
    if warp.dome is not None and warp.dome.earless:
        head.extras.append(scalp.ears(warp.dome, bodies.tone(head)))
    rims = stage("eye rims", [b, pos, tex], lambda: eyes.rims(b, warp, pos, tex))
    head.extras += [rims] if rims is not None else []
    if st.base == "alyx" or (st.base in ("eli", "breen") and st.body != "auto"):  # jaws that are open at the back
        wall = scalp.jaw_wall(b, pos, normal, bodies.neck_colour(head))
        head.extras += [wall] if wall is not None else []
    return head


# How much hair colour shows on the bare scalp of each style.
_SHADE = {"bald": 0.0, "none": 0.13, "buzz": 0.72, "borrow": 0.95}


def crown(dome, tex, P, inside, look, hair, painted, face):
    """The smooth top of the head, coloured from the finished face."""
    L = dome.L
    stray = scalp.hairness(tex[..., :3], P, inside, L, scalp.skin_tone(tex[..., :3], P, inside, L))
    brow = inside & (np.linalg.norm(P - L[151], axis=-1) < 1.2)
    gloss = float(np.median(tex[brow][:, 3])) if brow.any() else 0.35
    return scalp.cap(dome, scalp.Skin(tex, P, inside, L, stray), hair, _SHADE[look], gloss=gloss, face=face, edge=0.84 if look == "borrow" else 1.0,
                     painted=painted, size=min(512, len(tex)))


def dress(b, warp, pos, st: Settings, found, borrowed=None, glasses=()) -> list[wear.Extra]:
    """Fit the chosen hair and accessories to the finished head. found: hair colour seen in the photos. borrowed: whose hair to wear."""
    out = []
    if borrowed:
        out = scalp.hair_from(borrowed, warp.dome, st.hair or found, st.hair_volume, st.hair_up, st.hair_forward, st.hair_size)
        if warp.hats or warp.masks:
            for e in out:
                e.pos = scalp.under_hat(e.pos, warp.hats, masks=warp.masks)
                wear.finish(e)
    if glasses:
        eyes = [(c + s, r) for c, s, r in warp.eyes]
        out += [e for _, es in accessories.fit_all(glasses, st.adjust, warp.target, warp.dome, eyes, wear.solid(pos, b.face.tris)) for e in es]
    return out + warp.worn
