"""Heads as single files to pass on, and everything needed to put an addon on the Steam Workshop."""
from __future__ import annotations

import io
import json
import re
import zipfile

from PIL import Image, ImageOps

from . import BUILD, export_gmod, paint

FORMAT = 1
MOST, MOST_EACH = 300 << 20, 40 << 20  # bytes


def zipped(files: dict[str, bytes]) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        for k, v in files.items():
            z.writestr(k, v)
    return b.getvalue()


def wrap(name: str, settings: dict | None, photos: list[dict], painted: dict, addons: dict) -> bytes:
    """photos: [{"picture": jpeg, "mask": png or None, "shape", "skin"}]. painted: {"base", "parts": {part: png}}. addons: {tag: what it is}."""
    files, listed = {}, []
    for i, p in enumerate(photos, 1):
        files[f"photos/{i}.jpg"] = p["picture"]
        if p["mask"]:
            files[f"photos/{i}_mask.png"] = p["mask"]
        listed.append({"shape": bool(p["shape"]), "skin": bool(p["skin"])})
    files |= {f"paint/{k}.png": v for k, v in painted["parts"].items()}
    about = dict(format=FORMAT, version=BUILD, name=name, settings=settings, photos=listed, paint_base=painted["base"], addons=addons)
    return zipped({"head.json": json.dumps(about, indent=1).encode()} | files)


def unwrap(data: bytes) -> dict:
    """What `wrap` was given. Raises ValueError, in words for the person who chose the file."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            inside = {i.filename: i for i in z.infolist()}
            if sum(i.file_size for i in inside.values()) > MOST or any(i.file_size > MOST_EACH for i in inside.values()):
                raise ValueError("That file is too big to be a head.")
            read = lambda n: z.read(n) if n in inside else None
            about = json.loads(read("head.json") or b"null")
            if not isinstance(about, dict) or not isinstance(about.get("format"), int):
                raise ValueError("That isn't a head saved by headmorph.")
            if about["format"] > FORMAT:
                raise ValueError("That head was saved by a newer version of headmorph. Update yours to open it.")
            photos = []
            for i, p in enumerate((about.get("photos") or [])[:64], 1):
                if picture := read(f"photos/{i}.jpg"):
                    photos.append(dict(picture=picture, mask=read(f"photos/{i}_mask.png"), shape=p.get("shape") is not False, skin=p.get("skin") is not False))
            layers = [k for n in inside if (m := re.fullmatch(r"paint/(\w+)\.png", n)) and paint.known(k := m[1])][: paint.MOST]
            painted = dict(base=about.get("paint_base"), parts={k: read(f"paint/{k}.png") for k in layers})
            addons = about.get("addons") if isinstance(about.get("addons"), dict) else {}
            return dict(name=str(about.get("name") or "")[:48], settings=about.get("settings") or {}, photos=photos, paint=painted, addons=addons)
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError, AttributeError, KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError("That isn't a head saved by headmorph, or the file is damaged.") from e


# -- workshop -----------------------------------------------------------------------------------
def icon(picture: bytes) -> bytes:
    """The 512 x 512 JPEG the workshop asks for, whatever was sent. Raises ValueError."""
    try:
        im = Image.open(io.BytesIO(picture))
        if im.width * im.height > 40_000_000:
            raise ValueError
        im = im.convert("RGB")
    except Exception as e:
        raise ValueError("That picture could not be read.") from e
    b = io.BytesIO()
    ImageOps.fit(im, (512, 512), Image.LANCZOS).save(b, "JPEG", quality=92)
    return b.getvalue()


def authors(heads) -> list[dict]:
    """Every addon these heads use: [{"title", "parts", "page"}], with its workshop page if it has one."""
    from . import addon_parts

    by: dict[str, dict] = {}
    for h in heads:
        for what, title in h.credits:
            d = by.setdefault(title, dict(title=title, parts=[], page=None))
            if what not in d["parts"]:
                d["parts"].append(what)
        st = h.settings
        for tag in {st.base, st.body, st.hair_from, *st.accessories}:
            if tag.startswith("addon:"):
                try:
                    a = addon_parts.find(tag[6:])
                except LookupError:
                    continue
                if a["title"] in by and re.fullmatch(r"\d{6,12}", str(a.get("addon", ""))):
                    by[a["title"]]["page"] = f"https://steamcommunity.com/sharedfiles/filedetails/?id={a['addon']}"
    return list(by.values())


def kit(title: str, names: list[str], files: dict[str, bytes], picture: bytes, heads, tool: str | None) -> bytes:
    """A zip with the addon, its picture, a description and what to do. tool: gmpublish on this computer."""
    slug = export_gmod.slugify(title)
    ask = authors(heads)
    words = [f"{title}", "", "Player models and NPCs for Garry's Mod:" if len(names) > 1 else "A player model and NPC for Garry's Mod."]
    words += [f"- {n}" for n in names] if len(names) > 1 else []
    words += ["", "Find them under Player Model, and under NPCs > Headmorph."]
    if ask:
        words += ["", "With thanks to the authors of:"] + [f"- {a['title']}" + (f" ({a['page']})" if a["page"] else "") for a in ask]
    words += ["", "Made with headmorph."]
    run = f'"{tool}"' if tool else '"C:\\Program Files (x86)\\Steam\\steamapps\\common\\GarrysMod\\bin\\gmpublish.exe"'
    steps = [f"Putting “{title}” on the Steam Workshop", "", "headmorph hasn't published anything. These steps do.", "", "BEFORE YOU START", ""]
    if ask:
        steps += ["Parts of this came from other people's addons. Ask each author first, and don't publish it if they say no:"]
        steps += [f"  [ ] {a['title']} ({', '.join(a['parts'])})" + (f"\n      {a['page']}" if a["page"] else "") for a in ask] + [""]
    steps += ["  [ ] Everyone whose face this is has agreed to it being public.", "", "PUBLISH IT", "",
              "1. Extract this zip to a folder, such as C:\\headmorph. It won't work from inside the zip.",
              "2. Open Steam and sign in to the account that owns Garry's Mod.",
              "3. Open the Start menu, type cmd and press Enter.",
              "4. Type this on one line, changing C:\\headmorph to your folder:", "",
              f'   {run} create -icon "C:\\headmorph\\icon.jpg" -addon "C:\\headmorph\\{slug}.gma"', "",
              "5. It prints an address and a number. Open the address, paste in the text from description.txt, and check the picture.",
              "6. It starts out hidden. When you're happy with it, set its visibility to public on that page.", "",
              "To change it later, export again and use the number from step 5:", "",
              f'   {run} update -id NUMBER -addon "C:\\headmorph\\{slug}.gma"', ""]
    text = lambda rows: "\r\n".join("\r\n".join(r.split("\n")) for r in rows).encode("utf-8-sig")
    return zipped({f"{slug}.gma": export_gmod.package(files, title), "icon.jpg": icon(picture), "description.txt": text(words), "How to publish.txt": text(steps)})
