<img src="assets/icon.svg" width="64" height="64" alt="">

# headmorph

Turns photos, or a phone scan, into Half-Life 2 style heads for Garry's Mod and s&box. It runs on your own computer, in
your browser.

![The headmorph page: three photos on the left, the finished head in the middle, base heads on the right](docs/app.jpg)

- One photo is enough. More angles, or a slow head turn filmed on a phone, give a truer nose and jaw.
- 26 base heads from the game, on any body and in any outfit.
- The game's own hairstyles and beards in any colour, plus hats and glasses.
- Heads, bodies, hair and accessories from addons you already have.
- More than 50 shape sliders, or drag on the face itself.
- One-click makeup, and scars, freckles and tattoos painted straight onto the head, the body and the clothes.
- Exports a player model, NPCs and first-person hands for Garry's Mod, a head for s&box, or the whole character for
  Blender. One player model can carry several outfits, and one addon can hold up to 24 heads.

## Download

You need 64-bit Windows and Garry's Mod installed through Steam.

1. Get `headmorph-0.8.0.zip` from [Releases](https://github.com/connbob/headmorph/releases) (about 210 MB).
2. Extract the whole zip. It won't run from inside it.
3. Double-click `headmorph.cmd`, choose who can connect, and press **Start**. The app opens in your browser.

The app isn't signed, so Windows may warn: choose **More info**, then **Run anyway**. To scan with a phone, choose
**Phones and other computers on my network**, and if Windows asks about the firewall, allow Python on private networks.

Your heads, settings and the log are kept in `%LOCALAPPDATA%\headmorph\data`, so a new version finds them again. To
uninstall, delete that folder and the one you extracted.

On a Mac, [run it from source](#run-from-source).

## Examples

Every picture here was made with the app. The faces are the game's own characters, some with their features changed, so
no real person is shown.

**From photos to a head.** The three pictures on the left went in as the photos. The head on the right came out, built on
Male 07 and wearing a rebel outfit.

![Three photos of a face, and the head made from them](docs/photos-to-head.jpg)

**Any head on any body.** The neck is reshaped to meet the collar, and the collar is
lined where it is too wide. On low necklines it runs into the body's own skin.

![Female 03 as a male rebel, Male 07 in G-Man's suit, G-Man as a medic, and Alyx in Barney's jacket](docs/bodies.jpg)

**Hair and beards.** Each one comes from a character in the game and is refitted to the new head.

![A bald head with a goatee, dark red hair, short hair with a moustache and glasses, and grey hair with a grey beard](docs/hair.jpg)

**Hats and glasses.** Each has sliders for size and position.

![A top hat with glasses, a green beanie with sunglasses, a grey knitted hat, and a graduation cap with glasses](docs/accessories.jpg)

**Sliders.** The same head four times. The last one has **Crazy features** ticked.

![One head as it comes, with a heavy jaw, with a thin face, and with an enormous chin and nose](docs/sliders.jpg)

**Paint.** Drawn on the head in the app, and part of the texture in both games.

![The Paint tab beside a bald head with a scar, freckles, eye shadow and a star on the forehead](docs/paint.jpg)

**Paint the whole body.** You can also show the clothing's flat texture layout and paint on that.

![A jumper with two yellow stripes and a white star painted on it, and its texture layout in a window beside it](docs/body.jpg)

| Shape | Accessories |
|---|---|
| ![Shape sliders beside a head, with a dot on its nose saying what dragging it does](docs/shape.jpg) | ![The accessory pictures and sliders](docs/extras.jpg) |

## Use it

1. Add one or more photos, or press **Scan with phone** (needs network access turned on) and record a slow head turn.
2. Pick a base head. It supplies the ears and mouth, and the hair and body unless you choose others. A gold mark means a
   close match.
3. Choose a body and outfit. Any head goes on any body, so a female base head can go on a male body and the other way
   round. The neck is reshaped to meet the collar.
4. Adjust, then **Export**.

- **Hair:** every hairstyle is a real one from the game's own characters, and any of them goes on any head, in any
  colour. **Closest match to my photos** picks the nearest one. **Bald** gives a round head with no hair at all.
- **Import an addon:** choose a `.gma`, `.bin` or `.zip`, or drop it on the page, and its heads, bodies, hairstyles and
  accessories join their lists. Steam keeps Garry's Mod addons in `steamapps\workshop\content\4000`. You can also tick
  **Look in my installed addons**. Nothing is downloaded and the addons aren't changed. What you use is copied into your
  export, and it belongs to the addon's author, so ask them before you publish it.
- **Accessories:** hats, glasses, sunglasses and masks from the game or from addons. Click a picture to put one on, and
  again to take it off. Each has sliders for size and position. Outfits never add a hat by themselves.
- **Beards** come from the game's own characters, in any colour.
- **Colours:** type a hex code, or press the dropper beside skin, eyes or hair to pick from a photo or anywhere on screen.
- **Move the view:** the buttons above the head turn it to an exact side, angled, front or back view. **Whole body** shows the
  full outfit, and **Face only** hides the hair, hats, glasses and body. Or drag beside the head to turn it, use the wheel to
  zoom, and Shift and right-drag to slide.
- **Shape the face by hand:** point at part of the face to see what it changes and which way, then drag. From the side you get
  other places to drag, such as the bridge of the nose, and how far the brow and chin stick out. **Undo** and **Redo** (Ctrl+Z,
  Ctrl+Y) step through changes.
- **Sliders:** drag them, or type a percentage. The **Shape** tab also has ready-made noses, eyes, mouths and jaws, and
  **Surprise me** for a random face. Tick **Crazy features** to take the sliders far past the usual limits. Dragging on the face
  always keeps to the usual range.
- **Overlay photo** lays a see-through photo over the head from the same angle, so you can line the head up with it.
- **Touch up** on a photo paints over anything that shouldn't end up on the skin.
- **Paint:** open the **Paint** tab and drag on the head. There is a brush, freckles, scars, an eraser, and tattoos from a few
  shapes, your own words or a picture file. **Undo** works there too. Paint stays in place when you change the shape or the base
  head. It doesn't go on modelled hair, hats or glasses.
- **Paint the whole body:** press **Whole body** and paint on the clothes, hands and neck as well. Each outfit keeps its own paint.
  Some clothes use one bit of picture in two places, such as both hands, and the page tells you when that happens. In Garry's
  Mod the paint shows on the player model, its outfits, the NPCs and your first-person arms.
- **Makeup:** at the top of the **Paint** tab. Pick a look, from Natural to Goth, or set lips, eye shadow, eyeliner, blush, eyebrows,
  contour, highlight and foundation yourself, each with its own style, colour and strength. It follows the face when you change its
  shape or base head, and paint goes on top.
- **Show texture layout** on the **Paint** tab opens the flat picture behind the face or clothes, with lines showing how it wraps
  round the model. Paint on it directly, or download it with or without the lines.
- **Face texture** shows the flat picture wrapped round the face, which modders call the facemask or facemap, paint included.
  Download it as a PNG or a Source material, or take the bare face as `.glb` or `.obj`.
- **Bodies from addons** take the head's skin colour on bare hands, arms and legs. If it colours something that isn't skin, turn
  off **Match the body's skin to the head** on the **Head** tab.
- **Saved heads:** heads save themselves as you work. **New head** starts another one and keeps the last.
- **Share a head:** under **Saved heads**, **Share** saves a `.headmorph` file. Someone else can open it with **Open a shared
  head**, or drop it on the page, and carry on editing. It has the photos in it, so only send it to people you trust. Anything
  from an addon isn't included: they need the same addon.
- **Several heads in one addon:** tick them under **Saved heads**, then press **Export ticked as one addon**.
- **Outfits and NPCs:** in **Export**, tick the outfits to change into and the kinds of NPC you want: friendly, armed, medic,
  hostile, or hostile with a crowbar. In the game, the outfits are on a slider under **Player Model**.
- **Steam Workshop:** the Workshop kit has the addon, a picture, a description and the steps to publish it, with the authors to ask
  first if you used their addons. headmorph itself never publishes anything.
- **Something wrong?** **Help** saves a problem report to send on, with your name, folders and photos left out.

| Export | What you get |
|---|---|
| Garry's Mod | Player model with matching first-person hands, and NPCs, with Valve's rig, flexes, lip-sync and hitboxes intact. No `studiomdl` needed. |
| s&box | FBX with ARKit-style morphs, hair and glasses, `.vmdl`, materials, and a `.clothing` item that replaces the Human's head. |
| Blender | One `.glb` with the head, body, hair and accessories as separate objects, with textures, skeleton and expressions as shape keys. In Blender: **File > Import > glTF 2.0**. |

Each photo has two switches. **Shape** uses it for the 3D fit; **Skin** uses it for the texture. Turn Skin off for a
photo with bad lighting or glasses, for example.

## Limits

- NPCs of story characters use a citizen's skeleton wearing the character's clothes.
- s&box only gets the head, with a little neck, so skin and clothes below that stay out.
- Clothes cut differently don't share paint, so paint made with one base head's outfit may not show with another's.
- In s&box long hair is fixed to the head, so it doesn't rest on the shoulders or swing.
- Outfits to change into work on the citizen bodies only, not on story characters or bodies from addons.
- Mossman, Female 06 and Female 07 have no full ears under their hair, so they borrow a pair when it is taken off.
- Addon hair is fixed to the head, so long hair from an addon won't swing. A few styles need the size and position sliders.
- Addon characters are used as they first appear: other outfits hidden inside the same model can't be chosen.
- Addon heads need the same kind of eyes and moving face as the game's own, so cartoon and scanned heads aren't listed.

## Run from source

Needs [uv](https://docs.astral.sh/uv/) and Garry's Mod installed through Steam. Works on macOS and Windows.

```
git clone https://github.com/connbob/headmorph
cd headmorph
uv run headmorph          # this computer only
uv run headmorph --lan    # also phones and other computers, through a private link
uv run headmorph-window   # the same control window as the Windows download
```

The first run spends a few seconds drawing pictures of the 26 base heads. If Steam is somewhere unusual, set
`HEADMORPH_STEAM_COMMON` to your `steamapps/common` folder.

## How it works

1. MediaPipe finds 478 landmarks in each photo (`landmarks.py`).
2. The ICT face model is fitted to all photos together, separating identity from expression, pose and lens (`fit.py`).
3. A smooth warp moves the HL2 head onto that shape. Lids stay on the eyeballs and the neck seam stays put (`morph.py`).
4. The skull follows the head's outline in the photos (`conform.py`).
5. Photos are cleaned up, projected into Valve's UV layout and blended with the original facemap (`texture.py`).
6. A smooth skull goes over the old scalp for every new hairstyle, and hair, beards, hats and glasses from other models
   are refitted to it (`scalp.py`, `beards.py`, `accessories.py`). Addons are read by `addon_parts.py`.
7. The head is fitted to the chosen body (`bodies.py`). The compiled MDL, VVD and VTX are patched directly
   (`source/mdl.py`), or written as FBX (`fbx.py`).
8. Paint is kept as a see-through layer over the finished skin (`paint.py`, `web/paint.js`).
9. Dragging on the face bends the head in the page with the exact movement each slider causes, worked out by `handles.py` and
   `morph.py` and applied in `web/sculpt.js`.

It takes a few seconds on the processor, so no particular graphics card is needed.

## Privacy and sharing

Photos stay on the computer running headmorph, in `projects/` (or the data folder above); deleting a head
under **Saved heads** deletes them. Other devices only see heads whose private link they already have.

When the app opens it asks GitHub for the number of the latest version, at most twice a day. Nothing about you or your heads is
sent, and you can turn it off under **Help**. Nothing else goes online.

With network access on, anyone who has the link can use the app, over plain HTTP, so use it on networks you trust. To
reach it from outside, put it behind something that adds HTTPS, such as Tailscale, instead of opening a port on your
router.

Exports contain Valve's meshes and textures. That is normal for Garry's Mod; don't assume it is allowed on sbox.game.
Only make heads of people who are happy for you to.

## Development

```
uv run pytest
```

Most tests need Garry's Mod installed and are skipped without it.

`uv run tools/build_windows.py` builds the zip in `dist/`, on Windows, macOS or Linux. Add `--exe` for a single file that
unpacks itself, which needs NSIS. The other scripts in `tools/` rebuild the files in `data/`.

## Licence and credits

headmorph is free to use, change and share under the [MIT licence](LICENSE).

It uses the [ICT face model](https://github.com/USC-ICT/ICT-FaceKit),
[MediaPipe](https://github.com/google-ai-edge/mediapipe) and [three.js](https://threejs.org). Their licences are in
[THIRD_PARTY.md](THIRD_PARTY.md).

This is a fan project. It isn't made or endorsed by Valve or Facepunch Studios. None of their models or textures are in
this repository or the download: the app reads them from your own copy of the game. The pictures above show them on
screen.
