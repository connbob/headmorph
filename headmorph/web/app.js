import * as THREE from "three";
import { OrbitControls } from "/static/vendor/OrbitControls.js";
const [{ painter }, { wholeBody }, { flatView }, { sculptor }, { facemap }, { makeupControls }] = await Promise.all(["paint", "body", "flat", "sculpt", "facemap", "makeup"].map((n) => import(`/static/${n}.js${new URL(import.meta.url).search}`)));  // never ones kept from an older copy

const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...kids) => { const n = Object.assign(document.createElement(tag), props); n.append(...kids); return n; };

async function api(path, opts = {}) {
  if (opts.json) opts = { ...opts, method: opts.method || "POST", body: JSON.stringify(opts.json), headers: { "Content-Type": "application/json" } };
  const r = await fetch("/api/" + path, opts);
  if (!r.ok) {
    const d = await r.json().catch(() => ({}));
    if (r.status !== 404) noteTrouble(`${opts.method || "GET"} ${path.split("?")[0]}: ${r.status} ${JSON.stringify(d.detail || "")}`);
    throw Object.assign(new Error(typeof d.detail === "string" ? d.detail : "Something went wrong. Check the headmorph window for details."), { status: r.status });
  }
  return r;
}
const getJson = async (p, o) => (await api(p, o)).json();
const trouble = [];  // for a problem report
const noteTrouble = (t) => { trouble.push(`${new Date().toLocaleTimeString()} ${t}`.slice(0, 1900)); if (trouble.length > 50) trouble.shift(); };
addEventListener("error", (e) => noteTrouble(e.error?.stack || e.message));
addEventListener("unhandledrejection", (e) => noteTrouble(e.reason?.stack || String(e.reason)));

// ---- state
let info, session, version = -1, hasPhotos = false, baseChosen = false, comparing = false;
const defaults = { base: "male_07", strength: 1, sliders: {}, even_light: 0.6, detail: 1, grit: 0.35, shine: 0.25, stubble: null, hair: null, iris: null,
  skin: null, outline: 1, tidy: true, body_skin: true, depth: 0.5, hair_style: "keep", hair_volume: 1,
  hair_from: "female_04", hair_up: 0, hair_forward: 0, hair_size: 1, smooth: 0.5, rosy: 0, makeup: {}, extreme: false,
  beard: "photo", beard_colour: null, accessories: [], adjust: {}, body: "auto", outfit: "group01", more_outfits: [], npcs: ["friendly"] };
let settings = structuredClone(defaults);
const known = () => JSON.parse(localStorage.getItem("headmorph_ids") || "[]");
const persist = () => {
  localStorage.setItem("headmorph", JSON.stringify({ id: session, settings, baseChosen }));
  localStorage.setItem("headmorph_ids", JSON.stringify([session, ...known().filter((x) => x !== session)].slice(0, 200)));
};
let photos = [], shown = {};  // shown: colours the server chose, for the swatches

// ---- viewport
const view = $("view");
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
view.prepend(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(24, 1, 1, 1000);
const orbit = new OrbitControls(camera, renderer.domElement);
orbit.minDistance = 25; orbit.maxDistance = 260; orbit.enableDamping = true;
orbit.mouseButtons = { LEFT: THREE.MOUSE.ROTATE, MIDDLE: THREE.MOUSE.PAN, RIGHT: THREE.MOUSE.ROTATE };  // holding Shift slides instead
// The middle of the head. Another body may hold it higher, lower or further forward than its own.
const middle = () => { const p = new THREE.Vector3(0, -2.5, -4); return shown.place ? p.applyMatrix4(new THREE.Matrix4().set(...shown.place)) : p; };
let centred = middle();
const whole = wholeBody({ button: $("whole"), orbit, camera, view, parts: () => head.children,
  sides: () => ["--l", "--r"].map((n) => parseFloat(getComputedStyle(document.documentElement).getPropertyValue(n)) || 0),
  top: () => $("tools").parentElement.getBoundingClientRect().bottom - view.getBoundingClientRect().top,
  before: () => lay.on && (setLay(false), true), changed: () => { if (whole.on) mask.set(false); lookAhead(); paintShown(); if (whole.on) refresh(0); } });
function lookAhead() {  // straight on, dropping any movement that was still dying down
  orbit.enableDamping = false; orbit.update();
  centred = middle(); const [at, far] = whole.frame(centred, 90); orbit.target.copy(at); camera.position.copy(at).add(new THREE.Vector3(0, 1.5, far)); camera.zoom = 1; camera.updateProjectionMatrix();
  orbit.update(); orbit.enableDamping = true;
}
function follow() { const m = middle(), d = m.clone().sub(centred); if (d.length() < 0.05) return; centred = m; orbit.target.add(d); camera.position.add(d); }
$("home").onclick = () => { turning = null; lookAhead(); lay.zoom = 1; lay.dx = lay.dy = 0; aim(); };
// Exact views: level with the head, straight from one side, and as close as the camera was.
const VIEWS = [["◀ Side", 90, "The exact side of the head, facing left"], ["◀ Angled", 45, "Turned half way to the left"], ["Front", 0, "Straight on"],
  ["Angled ▶", -45, "Turned half way to the right"], ["Side ▶", -90, "The exact side of the head, facing right"], ["Back", 180, "The back of the head"]];
let turning = null;
for (const [label, yaw, title] of VIEWS) $("views").append(el("button", { className: "btn", textContent: label, title, onclick: () => lookFrom(yaw) }));
function lookFrom(yaw) {
  const m = middle(), P = shown.place && new THREE.Matrix4().set(...shown.place), way = new THREE.Vector3(Math.sin(yaw * Math.PI / 180), 0, Math.cos(yaw * Math.PI / 180));
  if (P) way.transformDirection(P);
  orbit.enableDamping = false; orbit.update(); centred = m;
  const off = camera.position.clone().sub(orbit.target), now = new THREE.Spherical().setFromVector3(off), goal = new THREE.Spherical().setFromVector3(way);
  const round = (goal.theta - now.theta + 3 * Math.PI) % (2 * Math.PI) - Math.PI;  // the short way round
  turning = { at: performance.now(), from: orbit.target.clone(), to: whole.frame(m, 0)[0], r: now.radius, phi: now.phi, dphi: goal.phi - now.phi, theta: now.theta, dtheta: round, long: matchMedia("(prefers-reduced-motion: reduce)").matches ? 1 : 260 };
}
function turn() {
  if (!turning) return;
  const T = turning, t = Math.min(1, (performance.now() - T.at) / T.long), k = t * t * (3 - 2 * t);
  orbit.target.lerpVectors(T.from, T.to, k);
  camera.position.setFromSphericalCoords(T.r, T.phi + T.dphi * k, T.theta + T.dtheta * k).add(orbit.target);
  if (t === 1) { turning = null; orbit.update(); orbit.enableDamping = true; }
}
orbit.addEventListener("start", () => { if (turning) { turning = null; orbit.enableDamping = true; } });
scene.add(new THREE.HemisphereLight(0xdfe8ee, 0x55503f, 1.7));
const key = new THREE.DirectionalLight(0xfff1dc, 2.3); key.position.set(-35, 45, 70); scene.add(key);
const rim = new THREE.DirectionalLight(0xa8c4dd, 1.3); rim.position.set(50, 25, -50); scene.add(rim);
const head = new THREE.Group(); scene.add(head);
lookAhead();
new ResizeObserver(() => {
  const { clientWidth: w, clientHeight: h } = view;
  const css = getComputedStyle(document.documentElement), px = (n) => parseFloat(css.getPropertyValue(n)) || 0;
  lay.off = (px("--r") - px("--l")) / 2;  // the panels are not equally wide, so the middle is a little to the left
  renderer.setSize(w, h, false); camera.aspect = w / Math.max(h, 1); camera.setViewOffset(w, h, lay.off, 0, w, h); aim();
}).observe(view);

const bytes = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer;
// A photo laid over the head, seen from where it was taken.
const lens = new THREE.PerspectiveCamera(), lay = { on: false, cam: null, zoom: 1, dx: 0, dy: 0, off: 0 };
lens.matrixAutoUpdate = false;
const eye = () => (lay.on && lay.cam ? lens : camera);
function aim() {
  if (!lay.on || !lay.cam) return;
  const c = lay.cam, [W, H] = c.size, { clientWidth: w, clientHeight: h } = view, r = c.reach * 0.95 / lay.zoom;
  const k = h / (2 * r), x = c.centre[0] - r * w / h + lay.dx + lay.off / k, y = c.centre[1] - r + lay.dy;
  lay.k = k;
  lens.matrix.makeBasis(new THREE.Vector3(...c.right), new THREE.Vector3(...c.up), new THREE.Vector3(...c.back)).setPosition(...c.at);
  if (shown.place) lens.matrix.premultiply(new THREE.Matrix4().set(...shown.place));  // a head on another body is drawn where that body holds it
  lens.matrixWorldNeedsUpdate = true;
  lens.fov = 2 * Math.atan(H / 2 / c.f) * 180 / Math.PI; lens.aspect = W / H; lens.near = 1; lens.far = 2000;
  lens.setViewOffset(W, H, x, y, 2 * r * w / h, 2 * r); lens.updateMatrixWorld(true);
  Object.assign($("overlay").style, { width: `${W * k}px`, height: `${H * k}px`, left: `${-x * k}px`, top: `${-y * k}px`, opacity: $("layFade").value });
}
async function layPhoto() {
  const pid = $("layPhoto").value, turn = (lay.turn = (lay.turn || 0) + 1);
  if (!lay.on || !pid) return;
  const c = await getJson(`sessions/${session}/photos/${pid}/camera?head=${settings.base}`).catch(() => null);
  if (turn !== lay.turn || !c) return;
  const src = `/api/sessions/${session}/photos/${pid}/full.jpg`;
  if (!$("overlay").src.endsWith(src)) $("overlay").src = src;
  lay.cam = c; lay.key = `${settings.base}|${version}|${pid}`; $("overlay").hidden = !lay.on; aim();
}
function setLay(on, pid) {
  lay.on = on && hasPhotos; $("layBox").hidden = !lay.on; $("overlay").hidden = !lay.on || !lay.cam; orbit.enabled = !lay.on; $("views").hidden = lay.on;
  $("lay").setAttribute("aria-pressed", String(lay.on));
  if (lay.on) { if (pid) $("layPhoto").value = pid; lay.zoom = 1; lay.dx = lay.dy = 0; layPhoto(); }
  explain(); showCompare();
}
$("lay").onclick = () => { if (hasPhotos) setLay(!lay.on); else hint("Add a photo first. It can then be laid over the head."); };
$("layOff").onclick = () => setLay(false);
$("layPhoto").onchange = () => { lay.dx = lay.dy = 0; layPhoto(); };
$("layFade").oninput = aim;
view.addEventListener("wheel", (e) => { if (!lay.on) return; e.preventDefault(); lay.zoom = Math.min(8, Math.max(0.4, lay.zoom * Math.exp(-e.deltaY * 0.001))); aim(); }, { passive: false });
view.addEventListener("contextmenu", (e) => e.preventDefault());
function explain() {
  if (brush.on) return ($("keys").textContent = "Drag on the head or body to paint. Right-drag to turn, Shift + right-drag to slide, scroll to zoom.");
  $("keys").textContent = lay.on ? "Drag on the face to shape it. Drag beside it to slide the picture, scroll to zoom."
    : "Drag on the face to shape it. Drag beside it, or right-drag, to turn. Scroll to zoom.";
}

// ---- painting on the head
const brush = painter(renderer, {
  view, eye, parts: () => head.children.filter((m) => m.visible), place: () => (shown.place ? new THREE.Matrix4().set(...shown.place) : null), said: (t) => hint(t), changed: () => { buttons(); paintShown(); }, made: () => { order.push("paint"); undone = []; touchedAt = 0; },
  save: async (part, body, base) => (await getJson(`sessions/${session}/paint/${part}?head=${base}`, { method: "PUT", body })).version,
  load: (part, base, v) => api(`sessions/${session}/paint/${part}.png?head=${base}&v=${v}`).then((r) => r.blob()).catch(() => null),
});
let paintShown = () => {};
const ring = el("i", { className: "ring", hidden: true }); view.append(ring);
function paintMode(on) {
  brush.on = on; sculpt.on = !on; sculpt.leave(); ring.hidden = true; brush.leave(); surface.style.cursor = "";
  if (on) still();
  buttons(); explain();
}
function still() {  // paint goes on a face at rest
  expression = null;
  for (const b of $("bar").children) b.setAttribute("aria-pressed", "false");
  for (const m of head.children) m.morphTargetInfluences?.fill(0);
}
const flat = flatView(renderer, { brush, el, still, whole: () => whole.on, parts: () => head.children, mark: markAt, save: (b, n) => save(b, n), changed: () => { paintShown(); if (flat.on) refresh(0); } });
function markAt(hit) {  // where the brush is on the model, while it is over the flat picture
  ring.hidden = !hit || brush.tool === "picture"; if (ring.hidden) return;
  const [x, y] = onScreen(hit.at), front = brush.touch(x, y);
  drawRing(x, y, brush.across(hit)); ring.classList.toggle("behind", !front || front.at.distanceTo(hit.at) > 1.5);
}
function showRing(x, y) {
  const hit = brush.touch(x, y), r = brush.tool === "picture" ? null : brush.across(hit);
  ring.hidden = !r; surface.style.cursor = r ? "crosshair" : ""; ring.classList.remove("behind"); flat.point(hit);
  drawRing(x, y, r);
}
function drawRing(x, y, r) {
  if (r) Object.assign(ring.style, { width: `${2 * r}px`, height: `${2 * r}px`, transform: `translate(${x - r}px,${y - r}px)` });
}

// ---- moving features by hand
const words = {};  // what each slider is called and does
const sculpt = sculptor({
  view, eye, head, place: () => (shown.place ? new THREE.Matrix4().set(...shown.place) : null), words, said: (t) => hint(t), extreme: () => settings.extreme,
  values: () => settings.sliders, set: (k, v) => (settings.sliders[k] = v), changed: () => { syncers.forEach((f) => f()); refresh(350, true); }, done: () => refresh(0),
  load: (names, mark) => getJson(`sessions/${session}/moves?mark=${mark}&names=${names}`),
});
const where = (e) => { const r = view.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
let slide = null;
const surface = renderer.domElement;
view.addEventListener("pointerdown", (e) => {
  if (e.target !== surface) return;
  if (brush.on && e.button === 0) {
    still();
    if (brush.down(...where(e))) { e.stopPropagation(); e.preventDefault(); document.activeElement?.blur?.(); surface.setPointerCapture(e.pointerId); return; }
  }
  const [x, y] = where(e);
  if (e.button === 0 && !brush.on && sculpt.down(x, y, e.pointerType === "touch")) {
    e.stopPropagation(); e.preventDefault(); document.activeElement?.blur?.(); surface.setPointerCapture(e.pointerId);
  } else if (lay.on) { slide = [x, y]; surface.setPointerCapture(e.pointerId); }
}, true);
view.addEventListener("pointermove", (e) => {
  const [x, y] = where(e);
  if (brush.on && (brush.busy || !e.buttons)) {
    if (brush.busy) e.stopPropagation();
    if (e.target !== surface) { ring.hidden = true; brush.leave(); flat.point(null); return; }
    for (const p of brush.busy ? (e.getCoalescedEvents?.() || [e]).slice(-6) : [e]) brush.move(...where(p));
    showRing(x, y);
  } else if (sculpt.busy) { e.stopPropagation(); sculpt.move(x, y);
  } else if (slide) {
    lay.dx -= (x - slide[0]) / lay.k; lay.dy -= (y - slide[1]) / lay.k; slide = [x, y]; aim();
  } else if (!e.buttons) { if (e.target !== surface) sculpt.leave(); else surface.style.cursor = sculpt.hover(x, y) ? "grab" : ""; }
}, true);
for (const n of ["pointerup", "pointercancel"]) view.addEventListener(n, (e) => {
  slide = null;
  if (brush.busy) { e.stopPropagation(); brush.up(); return; }
  if (!sculpt.busy) return;
  e.stopPropagation(); sculpt.up();
}, true);

view.addEventListener("pointerleave", () => { ring.hidden = true; brush.leave(); flat.point(null); sculpt.leave(); });
explain();

let expression = null, expressionOn = {}, exprStart = 0;

async function showHead(data) {
  const pictures = new Map(await Promise.all([...new Set(data.parts.flatMap((p) => [p.tex, p.bump]).filter(Boolean))].map(async (src) => {
    const im = new Image(); im.src = src; await im.decode().catch(() => null); return [src, im];  // ready before the old head goes, so nothing flickers
  })));
  sculpt.leave();
  for (const m of [...head.children]) { m.geometry.dispose(); m.material.map?.dispose(); m.material.normalMap?.dispose(); m.material.dispose(); head.remove(m); }
  for (const p of data.parts) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(bytes(p.pos)), 3));
    g.setAttribute("normal", new THREE.BufferAttribute(new Float32Array(bytes(p.normal)), 3));
    g.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(bytes(p.uv)), 2));
    g.setIndex(new THREE.BufferAttribute(new Uint32Array(bytes(p.index)), 1));
    const names = Object.keys(p.morphs);
    if (names.length) {
      g.morphTargetsRelative = true;
      g.morphAttributes.position = names.map((n) => Object.assign(new THREE.BufferAttribute(new Float32Array(bytes(p.morphs[n])), 3), { name: n }));
    }
    const mat = new THREE.MeshPhysicalMaterial({ roughness: p.kind === "eye" ? 0.25 : 0.6, color: p.tex ? 0xffffff : 0x777777 });
    const load = (src) => {
      const t = new THREE.Texture(pictures.get(src)); t.needsUpdate = true;
      t.flipY = false; t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = 8;
      return t;
    };
    if (p.tex) { mat.map = load(p.tex); mat.map.colorSpace = THREE.SRGBColorSpace; }
    if (p.bump) mat.normalMap = load(p.bump);
    if (p.alpha) mat.side = THREE.DoubleSide;
    if (p.alpha === "cut") mat.alphaTest = 0.5;
    if (p.alpha === "blend") { mat.transparent = true; mat.alphaTest = 0.02; mat.depthWrite = p.kind !== "lens"; }
    if (["face", "scalp", "body", "neck"].includes(p.kind)) brush.dress(mat, p.name);
    head.add(Object.assign(new THREE.Mesh(g, mat), { name: p.kind, userData: { part: p.name, twice: p.twice && new Uint8Array(bytes(p.twice)) }, renderOrder: p.kind === "lens" ? 2 : p.alpha === "blend" ? 1 : 0 }));
  }
  showShine(); mask.sync(); brush.sync(data.paint);
}
async function newFace(src) {  // only the picture on it
  const t = await new THREE.TextureLoader().loadAsync(src), faces = head.children.filter((m) => m.name === "face");
  t.flipY = false; t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = 8; t.colorSpace = THREE.SRGBColorSpace;
  for (const m of faces) { m.material.map?.dispose(); m.material.map = t; }
}
function showShine() { for (const m of head.children) if (!["eye", "lens"].includes(m.name)) m.material.specularIntensity = m.name === "wear" ? 0.3 : settings.shine; }

function buildBar(names) {
  if ($("bar").childElementCount) return;
  for (const n of names) {
    const b = el("button", { className: "btn", textContent: n });
    b.setAttribute("aria-pressed", "false");
    b.onclick = () => {
      if (brush.on) openTab("head");
      expression = expression === n ? null : n; exprStart = performance.now();
      for (const o of $("bar").children) o.setAttribute("aria-pressed", String(o.textContent === expression));
    };
    $("bar").append(b);
  }
}
function showCompare() { $("compare").hidden = !comparing || !hasPhotos || lay.on; $("cmp").setAttribute("aria-pressed", String(comparing && hasPhotos)); }
$("cmp").onclick = () => { if (!hasPhotos) return hint("Add a photo first."); comparing = !comparing; showCompare(); };

renderer.setAnimationLoop((t) => {
  turn(); orbit.update();
  for (const m of head.children) {
    if (!m.morphTargetDictionary || m.name === "glow") continue;
    for (const [n, i] of Object.entries(m.morphTargetDictionary)) {
      let goal = n === expression ? 1 : 0;
      const dt = (t - exprStart) / 1000;
      if (goal && n === "Talk") goal = Math.max(0, 0.45 + 0.35 * Math.sin(dt * 11) + 0.3 * Math.sin(dt * 6.3));
      if (goal && n === "Blink") goal = dt % 2 < 0.25 ? 1 : 0;
      expressionOn[n] ??= 0;
      m.morphTargetInfluences[i] += (goal - m.morphTargetInfluences[i]) * 0.3;
    }
  }
  if (info) sculpt.frame(t);
  flat.draw();
  renderer.render(scene, eye());
});

// ---- undo: every change to the settings, with quick ones in a row counted as one
// On the Paint tab, paint and settings are undone in the order they were done. Elsewhere only settings are.
let past = [], future = [], now = "", touchedAt = 0, order = [], undone = [];
const buttons = () => { $("undo").disabled = !past.length && !(brush.on && brush.canUndo); $("redo").disabled = !future.length && !(brush.on && brush.canRedo); };
function note() {
  const s = JSON.stringify(settings), t = performance.now();
  if (s === now) return;
  if (now && t - touchedAt > 700) { past.push(now); past = past.slice(-100); future = []; order = [...order, "settings"].slice(-200); undone = []; }
  now = s; touchedAt = t; buttons();
}
function step(from, to) {
  if (!from.length) return;
  to.push(now); now = from.pop(); settings = JSON.parse(now); touchedAt = 0;
  pickBase(settings.base, false); syncers.forEach((f) => f()); buttons(); refresh(0);
}
function back(from, to, isPaint, paint, isSet, set) {
  for (let i = from.length - 1; i >= 0; i--) {
    const k = from[i], painted = k === "paint";
    if (painted && !brush.on) continue;
    from.splice(i, 1);
    if (painted ? !isPaint() : !isSet()) continue;  // gone since, as paint can't be undone past a change of base head
    to.push(k);
    return painted ? paint() : set();
  }
}
$("undo").onclick = () => back(order, undone, () => brush.canUndo, brush.undo, () => past.length, () => step(past, future));
$("redo").onclick = () => back(undone, order, () => brush.canRedo, brush.redo, () => future.length, () => step(future, past));
addEventListener("keydown", (e) => {
  if (!(e.ctrlKey || e.metaKey) || document.querySelector("dialog[open]") || document.activeElement?.matches("input:not([type=range],[type=checkbox])")) return;
  const k = e.key.toLowerCase();
  if (k === "z" && !e.shiftKey) $("undo").click(); else if (k === "y" || k === "z") $("redo").click(); else return;
  e.preventDefault();
});

// ---- preview requests: only the newest settings matter
let busy = false, dirty = false, timer, waiting = 0, hintTimer, drawn = "";  // drawn: everything but the makeup, as last shown
function status(text, bad = false) { $("status").hidden = !text; $("status").textContent = text || ""; $("status").classList.toggle("bad", bad); }
function hint(text) { $("hint").textContent = text; $("hint").hidden = false; clearTimeout(hintTimer); hintTimer = setTimeout(() => ($("hint").hidden = true), 6000); }
function refresh(delay = 140, calm = false) {  // calm: the head already shows the change, so wait for a pause
  note(); persist(); clearTimeout(timer);
  const t = performance.now(); if (calm) waiting = t; else waiting ||= t;  // keep up during a long drag as well
  timer = setTimeout(run, Math.max(0, Math.min(delay, waiting + 450 - t)));
}
async function run() {
  waiting = 0;
  if (busy) { dirty = true; return; }
  busy = true; dirty = false;
  status(head.children.length ? "Updating" : "Building head");
  await brush.flush();
  const sent = structuredClone(settings), fine = whole.on || flat.on, rest = JSON.stringify([session, version, fine, { ...sent, makeup: 0 }]);
  try {
    if (rest === drawn) await newFace((await getJson(`sessions/${session}/makeup`, { json: sent })).tex);
    else {
      const d = await getJson(`sessions/${session}/preview${fine ? "?whole=1" : ""}`, { json: sent });  // clothes sharp enough to see closely
      await showHead(d); shown = d; sculpt.show(d, sent.sliders); buildBar(d.expressions);
      follow(); aim(); paintShown(); tellAddons();
      for (const k of ["iris", "hair", "skin"]) if (!settings[k] && d[k]) { $(k).value = d[k]; $(k + "Hex").value = d[k]; }
      $("credit").hidden = !d.credit; $("credit").textContent = d.credit;
      $("matched").hidden = settings.hair_style !== "photo";
      $("matched").textContent = d.matched ? `Closest match: ${d.matched}. To choose another, pick “Choose from the pictures” above.` : "No matching hair was found in your photos.";
      if (lay.on && lay.key !== `${settings.base}|${version}|${$("layPhoto").value}`) layPhoto();
      drawn = rest;
    }
    status(""); $("openExport").disabled = false;
  } catch (e) { status(e.message, true); }
  busy = false;
  if (dirty) run();
}

// ---- photos
function renderPhotos(s) {
  hasPhotos = s.photos.length > 0; photos = s.photos;
  $("photos").replaceChildren(...s.photos.map((p) => {
    const flag = (k, label, title) => {
      const c = el("input", { type: "checkbox", checked: p[k] });
      c.onchange = () => update(getJson(`sessions/${session}/photos/${p.id}`, { method: "PATCH", json: { [k]: c.checked } }));
      return el("label", { title }, c, label);
    };
    const x = el("button", { className: "x", textContent: "×" });
    x.setAttribute("aria-label", `Remove ${p.name}`);
    x.onclick = () => update(getJson(`sessions/${session}/photos/${p.id}`, { method: "DELETE" }));
    const touch = el("button", { className: "btn touch", textContent: p.touched ? "Touched up" : "Touch up", title: "Paint out hair, glasses or marks" });
    touch.onclick = () => openPhoto({ pid: p.id });
    const over = el("button", { className: "btn", textContent: "Overlay", title: "Lay this photo over the head" });
    over.onclick = () => setLay(true, p.id);
    const side = Math.abs(p.yaw) < 12 ? "Front" : `${Math.abs(p.yaw)}° ${p.yaw > 0 ? "right" : "left"} of frame`;
    return el("li", {}, el("img", { src: `/api/sessions/${session}/photos/${p.id}.jpg`, alt: "", loading: "lazy" }),
      el("div", { style: "min-width:0" }, el("div", { className: "name", textContent: p.name, title: p.name }),
        el("div", { className: "dim", textContent: p.face_px < 220 ? `${side}, low resolution` : side })), x,
      el("div", { className: "acts" }, flag("shape", "Shape", "Use this photo for the shape of the head"), flag("skin", "Skin", "Use this photo for the skin"), touch, over));
  }));
  $("tips").hidden = s.photos.length > 2;
  const sorted = [...s.photos].sort((a, b) => Math.abs(a.yaw) - Math.abs(b.yaw)), front = sorted[0];
  if (front) $("compare").firstElementChild.src = `/api/sessions/${session}/photos/${front.id}.jpg`;
  const was = $("layPhoto").value;
  $("layPhoto").replaceChildren(...sorted.map((p) => new Option(`${Math.abs(p.yaw) < 12 ? "Front" : Math.abs(p.yaw) + "°"}: ${p.name}`, p.id)));
  if (s.photos.some((p) => p.id === was)) $("layPhoto").value = was;
  if (!front && lay.on) setLay(false);
  showCompare();
}
function showErrors(list) { $("errors").replaceChildren(...list.map((e) => el("p", { textContent: e.name ? `${e.name}: ${e.error}` : e.error }))); }

async function applyState(s) {
  const j = s.job;
  $("job").hidden = !j || !!j.error;
  if (j && !j.error) { $("jobLabel").textContent = j.label; $("jobBar").value = j.progress; if ($("phoneDlg").open) $("phoneDlg").close(); }
  if (j?.error) showErrors([{ error: j.error }]);
  if (s.version === version || (j && !j.error)) return;
  version = s.version;
  if (document.activeElement !== $("name")) $("name").value = s.name;
  renderPhotos(s);
  syncers.forEach((f) => f());
  if (hasPhotos) {
    const best = await getJson(`sessions/${session}/suggest`).catch(() => []);
    for (const b of $("bases").children) b.classList.toggle("hint", best.some((x) => x.id === b.dataset.id));
    if (!baseChosen && best[0]) pickBase(best[0].id, false);
  }
  refresh(0);
}
async function update(promise) { try { await applyState(await promise); } catch (e) { showErrors([{ error: e.message }]); } }

async function upload(files) {
  const shared = files.find((f) => HEAD.test(f.name));
  if (shared) return openShared(shared);
  const addons = files.filter((f) => ADDON.test(f.name));
  if (addons.length) importAddon(addons);
  files = files.filter((f) => !ADDON.test(f.name));
  if (!files.length) return;
  showErrors([]); status(files.length > 1 ? `Reading ${files.length} photos` : "Reading photo");
  const f = new FormData();
  for (const x of files) f.append("files", x);
  try {
    const r = await getJson(`sessions/${session}/photos`, { method: "POST", body: f });
    status(""); showErrors(r.errors); await applyState(r);
  } catch (e) { status(""); showErrors([{ error: e.message }]); }
}
$("choose").onclick = () => $("files").click();
$("files").onchange = (e) => { upload([...e.target.files]); e.target.value = ""; };
let depth = 0;
addEventListener("dragenter", (e) => { e.preventDefault(); depth++; $("drop").classList.add("over"); });
addEventListener("dragleave", () => { if (--depth <= 0) { depth = 0; $("drop").classList.remove("over"); } });
addEventListener("dragover", (e) => e.preventDefault());
addEventListener("drop", (e) => { e.preventDefault(); depth = 0; $("drop").classList.remove("over"); upload([...e.dataTransfer.files]); });
addEventListener("paste", (e) => upload([...(e.clipboardData?.files || [])]));

// ---- controls
function pickBase(id, byUser = true) {
  settings.base = id; if (byUser) baseChosen = true;
  for (const b of $("bases").children) b.setAttribute("aria-pressed", String(b.dataset.id === id));
}
function slider(parent, label, get, set, min, max, step = 0.05, far = null, unit = "%", after = refresh) {  // far: [min, max] while crazy features are on
  const input = el("input", { type: "range", min, max, step }), k = unit === "%" ? 100 : 1;
  const box = el("input", { className: "field", inputMode: "decimal", autocomplete: "off", spellcheck: false }), num = el("span", { className: "num" }, box);
  num.dataset.unit = unit;
  const range = () => (far && settings.extreme ? far : [min, max]);
  const write = () => String(+(get() * k).toFixed(k === 1 ? 1 : 0));
  const show = () => {
    [input.min, input.max] = range(); input.value = get();
    if (document.activeElement !== box) box.value = write();
  };
  input.setAttribute("aria-label", label); box.setAttribute("aria-label", `${label}, typed`);
  input.oninput = () => { set(+input.value); show(); after(); };
  const reset = () => { set(+input.dataset.def); box.blur(); show(); after(); };
  input.dataset.def = get();
  const put = (v, wait) => {
    const [lo, hi] = range(), c = Math.max(lo, Math.min(hi, v));
    if (c !== v) hint(far && !settings.extreme ? `${label} goes from ${lo * k} to ${hi * k}. Tick “Crazy features” on the Shape tab to go much further.` : `${label} goes from ${+(lo * k).toFixed(1)} to ${+(hi * k).toFixed(1)}.`);
    set(c); input.value = c; after(wait);
  };
  const read = () => { const s = box.value.trim().replace("%", "").replace("cm", "").replace("°", "").replace(",", ".").trim(); return s !== "" && Number.isFinite(+s) ? +s / k : null; };
  box.oninput = () => { const v = read(), [lo, hi] = range(); if (v !== null && v >= lo && v <= hi) put(v, 350); };
  box.onfocus = () => box.select();
  box.onblur = () => { const v = read(); if (v !== null && Math.abs(v - get()) > 0.004) put(v, 0); show(); box.value = write(); };
  box.onkeydown = (e) => {
    if (e.key === "Enter") { box.blur(); return; }
    if (e.key === "Escape") { box.value = write(); box.blur(); return; }
    const d = { ArrowUp: 1, ArrowDown: -1 }[e.key];
    if (d) { e.preventDefault(); put(+(get() + d * (k === 100 ? 0.01 : 0.1) * (e.shiftKey ? 10 : 1)).toFixed(3), 200); box.value = write(); }
  };
  const name = el("span", { textContent: label });
  const row = el("div", { className: "slider", title: "Double-click the slider to reset it, or type a value" }, name, input, num);
  input.ondblclick = name.ondblclick = reset;
  parent.append(row);
  show();
  return show;
}
const hex2rgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255);
const rgb2hex = (c) => "#" + c.map((x) => Math.round(x * 255).toString(16).padStart(2, "0")).join("");
let syncers = [];
function colour(parent, id, label, k, auto, start) {
  const c = el("input", { type: "color", id, value: start }), t = el("input", { type: "checkbox" });
  const hex = el("input", { className: "field hex", id: id + "Hex", maxLength: 7, value: start, spellcheck: false, autocomplete: "off" });
  c.setAttribute("aria-label", label); hex.setAttribute("aria-label", `${label}, hex code`);
  const sync = () => { t.checked = !!settings[k]; if (settings[k]) c.value = hex.value = rgb2hex(settings[k]); hex.classList.remove("wrong"); };
  const use = (h, wait = 0) => { settings[k] = hex2rgb(h); sync(); refresh(wait); };
  c.oninput = () => use(c.value, 250);
  hex.oninput = () => {
    const m = /^#?([0-9a-f]{6}|[0-9a-f]{3})$/i.exec(hex.value.trim());
    hex.classList.toggle("wrong", !m);
    if (!m) return;
    const full = "#" + (m[1].length === 3 ? [...m[1]].map((x) => x + x).join("") : m[1]).toLowerCase();
    settings[k] = hex2rgb(full); t.checked = true; c.value = full; refresh(250);
  };
  hex.onblur = () => { hex.value = c.value; hex.classList.remove("wrong"); };
  t.onchange = () => { settings[k] = t.checked ? hex2rgb(c.value) : null; refresh(); };
  const pick = el("button", { className: "btn dropper", title: `Pick ${label.toLowerCase()} from a photo` });
  pick.innerHTML = '<svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M8.500 4.500l3 3M9.500 5.500L3 12v1.500h1.500L11 7M10 6l2.200-2.700a1 1 0 0 1 1.500 1.500L11 7z"/></svg>';
  pick.setAttribute("aria-label", pick.title);
  pick.onclick = () => openPhoto({ pick: label, done: (h) => use(h) });
  parent.append(el("div", { className: "colour" }, el("span", { textContent: label }), el("label", { className: "row" }, t, auto), el("div", { className: "row" }, c, el("label", { className: "hexlabel" }, "Hex", hex), pick)));
  syncers.push(() => (pick.hidden = !hasPhotos && !window.EyeDropper));
  syncers.push(sync); sync();
}
function choice(parent, label, k, options) {
  const s = el("select", { className: "field" }, ...Object.entries(options).map(([v, t]) => new Option(t, v)));
  s.onchange = () => { settings[k] = s.value; syncers.forEach((f) => f()); refresh(0); };
  const box = el("label", { className: "stack" }, label, s);
  parent.append(box); syncers.push(() => (s.value = settings[k]));
  return box;
}
function tick(parent, label, get, set) {
  const c = el("input", { type: "checkbox" });
  c.onchange = () => { set(c.checked); syncers.forEach((f) => f()); refresh(0); };
  const box = el("label", { className: "row" }, c, el("span", {}, label));
  parent.append(box); syncers.push(() => (c.checked = get()));
  return box;
}
// ---- pictures to choose from
// The first time, each has to be worked out. One at a time, what is on screen first, and never while the head is updating or an
// addon is being read. A browser only sends a few requests at once, so a full grid would hold everything else up.
const todo = [];
let drawing = false;
async function draw() {
  if (drawing) return;
  drawing = true;
  for (;;) {
    await new Promise((ok) => setTimeout(ok, busy || addons.reading ? 120 : 0));
    if (busy || addons.reading) continue;
    let next = todo.findIndex(({ b }) => { const r = b.getBoundingClientRect(), box = b.parentElement?.getBoundingClientRect(); return r.height && r.bottom > Math.max(0, box.top) && r.top < Math.min(innerHeight, box.bottom); });
    if (next < 0) next = todo.findIndex((t) => t.early);
    if (next < 0) break;
    const { im, b, src } = todo.splice(next, 1)[0];
    await new Promise((ok) => { im.onload = ok; im.onerror = () => { b.classList.add("broken"); b.disabled = true; ok(); }; im.src = src; });  // an error: nothing that can be used
  }
  drawing = false;
}
for (const n of ["scroll", "click", "toggle", "resize"]) addEventListener(n, () => setTimeout(draw, 60), { capture: true, passive: true });
function card(shelf, id, label, title, choose, early = false) {
  const im = el("img", { alt: "" }), b = el("button", { title }, im, el("span", { textContent: label }));
  todo.push({ im, b, src: `/api/${shelf}/${id}.jpg`, early });
  b.dataset.id = id; b.onclick = () => { choose(id); syncers.forEach((f) => f()); refresh(0); };
  return b;
}

// ---- things from Garry's Mod addons: one import and one search, for hair, heads, bodies and accessories alike
const ADDON = /\.(gma|bin|zip)$/i, HEAD = /\.headmorph$/i, isAddon = (id) => id.startsWith("addon:");
const KIND = { head: ["heads", "head", "bases", "head"], body: ["bodies", "body", "bodies", "head"], hair: ["hairstyles", "hairstyle", "hair", "hair"], wear: ["accessories", "accessory", "wear", "extras"] };  // many, one, where pictures are, tab
const addons = { mine: [], found: [], on: localStorage.getItem("headmorph_addons") === "1", note: "", said: "", failed: false, reading: false, begun: false, turn: 0, show: [] };
const about = (id) => shown.names?.[id] || [...addons.mine, ...addons.found].find((h) => `addon:${h.id}` === id);
const tellAddons = () => addons.show.forEach((f) => f());
const addonFile = el("input", { type: "file", accept: ".gma,.bin,.zip", multiple: true, hidden: true, id: "addonFile" });
document.body.append(addonFile);
addonFile.onchange = () => { importAddon([...addonFile.files]); addonFile.value = ""; };
async function importAddon(files) {
  if (!info.local) return showErrors([{ error: "Addons can only be imported on the computer running headmorph." }]);
  for (const x of files) {
    addons.said = `Reading ${x.name}`; addons.reading = true; tellAddons(); status(addons.said);
    const f = new FormData(); f.append("file", x);
    try {
      const r = await getJson("addons/mine", { method: "POST", body: f }), n = {};
      for (const h of r.found) n[h.kind] = (n[h.kind] || 0) + 1;
      const got = Object.keys(KIND).filter((k) => n[k]);
      addons.said = got.length ? `${r.title}: added ${got.map((k) => `${n[k]} ${KIND[k][n[k] === 1 ? 1 : 0]}`).join(", ")}.` : `${r.title}: no hair, heads, bodies or accessories that can be used were found in it.`;
      addons.mine = await getJson("addons/mine").catch(() => addons.mine);
      const here = [...$("tabs").children].find((t) => t.getAttribute("aria-selected") === "true").dataset.tab;
      if (got.length && !got.some((k) => KIND[k][3] === here)) openTab(KIND[got[0]][3]);
      if (n.hair && !$("hairBox").closest("[data-page]").hidden && settings.hair_style !== "borrow") { settings.hair_style = "borrow"; syncers.forEach((f) => f()); refresh(0); }
    } catch (e) { addons.said = `${x.name}: ${e.message}`; }
    addons.reading = false; status(""); hint(addons.said); tellAddons();
  }
}
async function searchAddons(again = false) {
  const turn = ++addons.turn;
  addons.found = []; addons.note = addons.on ? "Looking through your addons" : ""; addons.failed = false; tellAddons();
  while (addons.on) {
    const r = await getJson(`addons?again=${again}`, { method: "POST" }).catch((e) => ({ error: e.message, found: [] }));
    again = false;
    if (turn !== addons.turn) return;
    if (r.running) { addons.note = `Looking through your addons: ${r.done} of ${r.total}`; addons.show.forEach((f) => f(true)); await new Promise((ok) => setTimeout(ok, 700)); continue; }
    addons.found = r.found; addons.note = r.error || ""; addons.failed = !!r.error; tellAddons();
    return;
  }
}
// A choice of one kind of thing. use(id) puts it on, worn(id) says whether it is.
function shelf(kind, use, worn) {
  const [many, , pictures] = KIND[kind], grid = el("div", { className: "hairs tall" }), kept = new Map();
  const find = el("input", { className: "field", type: "search", placeholder: `Search ${many} by name or addon`, autocomplete: "off" });
  const said = el("p", { className: "dim", role: "status" }), note = el("p", { className: "dim" });
  const add = el("button", { className: "btn", textContent: "Import an addon" }), t = el("input", { type: "checkbox" });
  icon(add, "package_add"); add.onclick = () => addonFile.click();
  t.onchange = () => { addons.on = t.checked; localStorage.setItem("headmorph_addons", t.checked ? "1" : "0"); searchAddons(); };
  const own = el("div", { className: "row wrap" }, add, el("label", { className: "row grow" }, t, el("span", {}, "Look in my installed addons")));
  own.hidden = !info.local;
  add.title = "Choose a .gma, .bin or .zip, or drop it on the page. Steam keeps Garry's Mod addons in steamapps\\workshop\\content\\4000.";
  const box = el("div", { className: "stack" }, el("div", { className: "sub", textContent: `${many[0].toUpperCase()}${many.slice(1)} from addons` }), own, said, note, find, grid);
  let had = "";
  const mark = () => { for (const b of grid.children) b.setAttribute("aria-pressed", String(worn(b.dataset.id))); };
  const show = (progress = false) => {
    t.checked = addons.on; add.disabled = addons.reading; said.textContent = addons.said; said.hidden = !addons.said;
    const all = new Map();
    for (const h of [...addons.mine, ...addons.found]) if (h.kind === kind) all.set(`addon:${h.id}`, h);
    for (const [id, h] of Object.entries(shown.names || {})) if (h.kind === kind && worn(id) && !all.has(id)) all.set(id, h);  // in use, but not looked for
    note.replaceChildren(addons.note || (addons.on ? `${addons.found.filter((h) => h.kind === kind).length} found in your installed addons. ` : ""));
    if (addons.on && (!addons.note || addons.failed)) { const b = el("button", { className: "link", textContent: "Search again" }); b.onclick = () => searchAddons(true); note.append(b); }
    note.hidden = !addons.on; find.hidden = all.size < 9; grid.hidden = !all.size;
    if (progress === true) return;
    const words = find.hidden ? [] : find.value.toLowerCase().split(/\s+/).filter(Boolean);
    const ids = [...all].filter(([, h]) => words.every((w) => `${h.label} ${h.title} ${h.sort || ""}`.toLowerCase().includes(w))).map(([id]) => id), sign = ids.join();
    if (sign !== had) {
      had = sign;
      for (const id of ids) if (!kept.has(id)) { const h = all.get(id); kept.set(id, card(pictures, id, h.label, `${h.label}, from ${h.title}`, use)); }
      grid.replaceChildren(...ids.map((id) => kept.get(id)));
      setTimeout(draw, 60);
    }
    mark();
  };
  find.oninput = () => show();
  addons.show.push(show); syncers.push(mark); show();
  return box;
}
function hairPicker() {
  const pick = (id) => { settings.hair_from = id; settings.hair_style = "borrow"; }, worn = (id) => id === settings.hair_from;
  const grid = el("div", { className: "hairs" }, ...Object.entries(info.donors).map(([id, label]) => card("hair", id, label, label, pick, true)));
  const box = el("div", { className: "stack" }, el("div", { className: "sub", textContent: "Hair from the game" }), grid, shelf("hair", pick, worn));
  syncers.push(() => { box.hidden = settings.hair_style !== "borrow"; for (const b of grid.children) b.setAttribute("aria-pressed", String(worn(b.dataset.id))); });
  return box;
}
// ---- hats, glasses and the like: any of them together, but one hat and one pair of glasses at a time
const PLAIN = [1, 0, 0, 0];  // size, up, forward, turn
const sortOf = (id) => (info.accessories[id] || about(id))?.sort || "other";
function wearIt(id) {
  const on = settings.accessories.includes(id), sort = sortOf(id);
  let list = settings.accessories.filter((x) => x !== id);
  if (!on) {
    if (sort !== "other") list = list.filter((x) => sortOf(x) !== sort);
    if (list.length >= info.wear_most) return hint(`A head can wear up to ${info.wear_most} things. Take something off first.`);
    list.push(id);
  }
  settings.accessories = list;
  settings.adjust = Object.fromEntries(Object.entries(settings.adjust).filter(([k]) => list.includes(k)));
}
function accessoryPicker(parent) {
  const worn = (id) => settings.accessories.includes(id), on = el("div", { className: "stack" });
  const grid = el("div", { className: "hairs" }, ...Object.entries(info.accessories).map(([id, a]) => card("wear", id, a.label, a.label, wearIt, true)));
  let had = "", rows = [];
  const show = () => {
    for (const b of grid.children) b.setAttribute("aria-pressed", String(worn(b.dataset.id)));
    const sign = settings.accessories.map((id) => `${id}|${about(id)?.label}`).join();
    if (sign !== had) {
      had = sign; rows = [];
      on.replaceChildren(...settings.accessories.map((id) => {
        const off = el("button", { className: "btn", textContent: "Take off" }); off.onclick = () => { wearIt(id); syncers.forEach((f) => f()); refresh(0); };
        const label = info.accessories[id]?.label || about(id)?.label || "From an addon";
        const box = el("div", { className: "worn" }, el("div", { className: "row" }, el("b", { className: "grow", textContent: label }), off));
        [["Size", 0.5, 2, 0.01, "%"], ["Up and down", -10, 10, 0.1, "cm"], ["Back and forward", -10, 10, 0.1, "cm"], ["Turn", -180, 180, 1, "°"]].forEach(([name, min, max, step, unit], i) => {
          if (i === 3 && sortOf(id) === "glasses" && !isAddon(id)) return;
          rows.push(slider(box, name, () => (settings.adjust[id] || PLAIN)[i], (v) => {
            const a = [...(settings.adjust[id] || PLAIN)]; a[i] = v;
            if (a.every((x, j) => x === PLAIN[j])) delete settings.adjust[id]; else settings.adjust[id] = a;
          }, min, max, step, null, unit));
          box.lastElementChild.querySelector("input").dataset.def = PLAIN[i];
        });
        return box;
      }));
    }
    rows.forEach((f) => f());
  };
  addons.show.push(show); syncers.push(show);
  parent.append(on, el("p", { className: "dim", textContent: "Click a picture to put it on, and again to take it off. Outfits never add a hat by themselves." }), grid, shelf("wear", wearIt, worn));
}
const icon = (b, name) => b.prepend(el("img", { className: "ico", src: `/api/icon/${name}.png`, alt: "", onerror: (e) => e.target.remove() }));
for (const b of document.querySelectorAll("[data-icon]")) icon(b, b.dataset.icon);
function openTab(id) {
  for (const t of $("tabs").children) { const on = t.dataset.tab === id; t.setAttribute("aria-selected", String(on)); t.tabIndex = on ? 0 : -1; }
  for (const p of document.querySelectorAll("[data-page]")) p.hidden = p.dataset.page !== id;
  localStorage.setItem("headmorph_tab", id);
  if (brush.on !== (id === "paint")) paintMode(id === "paint");
}
for (const t of $("tabs").children) t.onclick = () => openTab(t.dataset.tab);
$("tabs").onkeydown = (e) => {
  const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key], all = [...$("tabs").children];
  if (d) { const t = all.at((all.indexOf(document.activeElement) + d) % all.length); openTab(t.dataset.tab); t.focus(); }
};
openTab(["hair", "skin", "shape", "paint", "extras"].find((x) => x === localStorage.getItem("headmorph_tab")) || "head");

// ---- the Paint tab
const TOOLS = {  // what each starts with
  brush: { label: "Brush", icon: "paintbrush", size: 0.5, strength: 0.8, colour: "#a3232f" },
  freckles: { label: "Freckles", icon: "asterisk_orange", size: 1.8, strength: 0.55, colour: "#7a4526" },
  scar: { label: "Scar", icon: "cut_red", size: 0.22, strength: 0.85, colour: "#d9a396" },
  picture: { label: "Tattoo", icon: "picture", size: 2, strength: 0.9, colour: "#27302f" },
  erase: { label: "Erase", icon: "cross", size: 0.8, strength: 1, colour: "#ffffff" },
};
const SWATCHES = ["#1b1a1a", "#f2efe9", "#a3232f", "#c9536b", "#d98a8a", "#6d3b66", "#2f5c8f", "#3f7f86", "#4c5a34", "#7d7348", "#d8a63a", "#7a4526"];
const heart = (c) => { c.moveTo(256, 470); c.bezierCurveTo(-60, 250, 60, 20, 256, 150); c.bezierCurveTo(452, 20, 572, 250, 256, 470); };
const poly = (...p) => (c) => { p.forEach(([x, y], i) => (i ? c.lineTo(x, y) : c.moveTo(x, y))); c.closePath(); };
const SHAPES = {
  Heart: heart,
  Star: poly(...Array.from({ length: 10 }, (_, i) => { const a = i * Math.PI / 5, r = i % 2 ? 96 : 240; return [256 + r * Math.sin(a), 268 - r * Math.cos(a)]; })),
  Teardrop: (c) => { c.moveTo(256, 30); c.bezierCurveTo(300, 190, 400, 260, 400, 345); c.arc(256, 345, 144, 0, Math.PI); c.bezierCurveTo(112, 260, 212, 190, 256, 30); },
  Lightning: poly([300, 16], [110, 290], [236, 290], [190, 496], [402, 200], [272, 200]),
  Cross: poly([216, 20], [296, 20], [296, 140], [416, 140], [416, 220], [296, 220], [296, 492], [216, 492], [216, 220], [96, 220], [96, 140], [216, 140]),
  Stripes: (c) => { for (const y of [70, 210, 350]) poly([20, y + 24], [470, y], [492, y + 60], [40, y + 88])(c); },
};
const paintTool = { now: "brush", ...JSON.parse(localStorage.getItem("headmorph_paint") || "{}") };
for (const [k, t] of Object.entries(TOOLS)) paintTool[k] = { size: t.size, strength: t.strength, colour: t.colour, ...paintTool[k] };
if (!TOOLS[paintTool.now]) paintTool.now = "brush";
function paintControls(parent) {
  const own = () => paintTool[paintTool.now], board = document.createElement("canvas"), b = board.getContext("2d");
  let shape = "Heart", words = "", mine = null;
  const grid = el("div", { className: "choices" }, ...Object.entries(TOOLS).map(([k, t]) => {
    const n = el("button", { className: "btn", textContent: t.label }); icon(n, t.icon); n.dataset.id = k;
    n.onclick = () => { paintTool.now = k; use(); };
    return n;
  }));
  const shapes = el("div", { className: "choices four" }, ...[...Object.keys(SHAPES), "Words", "Your own"].map((k) => {
    const n = el("button", { className: "btn", textContent: k }); n.dataset.id = k;
    n.onclick = () => { if (k === "Your own") { file.click(); if (!mine) return; } shape = k; use(); if (k === "Words") text.focus(); };
    return n;
  }));
  const file = el("input", { type: "file", accept: "image/*", hidden: true }), text = el("input", { className: "field", maxLength: 40, placeholder: "Type the words", autocomplete: "off" });
  text.setAttribute("aria-label", "Words"); text.oninput = () => { words = text.value; use(); };
  file.onchange = async () => { const im = file.files[0] && await createImageBitmap(file.files[0]).catch(() => null); file.value = ""; if (!im) return hint("That picture could not be read."); mine = im; shape = "Your own"; use(); };
  const colour = el("input", { type: "color" }), hex = el("input", { className: "field hex", maxLength: 7, spellcheck: false, autocomplete: "off" });
  colour.setAttribute("aria-label", "Paint colour"); hex.setAttribute("aria-label", "Paint colour, hex code");
  const dye = (h) => { own().colour = h; use(); };
  colour.oninput = () => dye(colour.value);
  hex.oninput = () => { const m = /^#?([0-9a-f]{6})$/i.exec(hex.value.trim()); hex.classList.toggle("wrong", !m); if (m) { own().colour = `#${m[1].toLowerCase()}`; use(false); } };
  hex.onblur = () => use();
  const pick = el("button", { className: "btn", textContent: "From a photo" }); pick.onclick = () => openPhoto({ pick: "Paint colour", done: dye });
  const dyes = el("div", { className: "stack" }, el("div", { className: "row" }, colour, hex, pick), el("div", { className: "dyes" }, ...SWATCHES.map((c) => { const n = el("button", { title: c }); n.style.background = c; n.onclick = () => dye(c); return n; })));
  const box = el("div", { className: "stack" }), rows = [], row = (...a) => { rows.push(slider(box, ...a, () => use())); return box.lastElementChild; };
  const sizes = [[12, 0.02], [40, 0.05]].map(([most, step]) => row("Size", () => own().size * 2, (v) => (own().size = v / 2), 0.1, most, step, null, "cm"));  // across. The body needs larger ones
  row("Strength", () => own().strength, (v) => (own().strength = v), 0.05, 1, 0.01, null, "%");
  const soft = row("Soft edge", () => paintTool.soft ?? 0.5, (v) => (paintTool.soft = v), 0, 1, 0.01, null, "%"), turn = row("Turn", () => paintTool.turn ?? 0, (v) => (paintTool.turn = v), -180, 180, 1, null, "°");
  const both = el("input", { type: "checkbox" }); both.onchange = () => { paintTool.mirror = both.checked; use(); };
  const layout = el("input", { type: "checkbox" }); layout.onchange = () => flat.set(layout.checked);
  const kept = el("p", { className: "dim" }), doubled = el("p", { className: "dim", textContent: "In the game, some of these clothes use one bit of picture in two places, such as both hands. You'll be told when paint lands on one." });
  const clear = el("button", { className: "btn", textContent: "Remove all paint" }); icon(clear, "bin"); clear.onclick = () => brush.clear();
  parent.append(grid, shapes, text, dyes, box, el("label", { className: "row" }, both, el("span", {}, "Both sides at once")), clear, kept,
    el("label", { className: "row" }, layout, el("span", {}, "Show texture layout")), doubled,
    el("p", { className: "dim", textContent: "Paint goes on skin and clothes, not on modelled hair, hats or glasses. Press “Whole body” above to reach everything. On the head it stays in place when you change the shape or the base head, and each outfit keeps its own." }),
    el("p", { className: "dim", textContent: "s&box only gets the head, so paint below it is for Garry's Mod." }));
  document.body.append(file);
  function stamp() {  // what the tattoo brush puts down
    brush.tall = 1;
    if (shape === "Your own") {
      const k = Math.min(1, 1024 / Math.max(mine.width, mine.height)); board.width = Math.round(mine.width * k); board.height = Math.round(mine.height * k);
      b.drawImage(mine, 0, 0, board.width, board.height); brush.tall = board.height / board.width;
    } else if (shape === "Words") {
      const font = "700 150px Georgia, serif"; b.font = font;
      board.width = Math.min(2048, Math.max(64, Math.ceil(b.measureText(words).width) + 40)); board.height = 220; brush.tall = board.height / board.width;
      b.font = font; b.fillStyle = own().colour; b.textBaseline = "middle"; b.textAlign = "center"; b.fillText(words, board.width / 2, 110, board.width - 20);
    } else { board.width = board.height = 512; b.fillStyle = own().colour; b.beginPath(); SHAPES[shape](b); b.fill(); }
    brush.picture?.dispose(); brush.picture = null;
    if (shape === "Words" && !words.trim()) return;
    const t = (brush.picture = new THREE.CanvasTexture(board)); t.premultiplyAlpha = true; t.anisotropy = 4;
  }
  let drawnFor = "";
  function use(all = true) {
    const k = paintTool.now, o = own();
    if (k === "scar") o.size = Math.min(o.size, 1.5);
    Object.assign(brush, { tool: k, size: o.size, strength: o.strength, soft: paintTool.soft ?? 0.5, colour: hex2rgb(o.colour), turn: paintTool.turn ?? 0, mirror: !!paintTool.mirror, plainMirror: shape === "Words" });
    const sign = [shape, o.colour, words, mine?.width, mine?.height].join();
    if (k === "picture" && (sign !== drawnFor || shape === "Your own")) { stamp(); drawnFor = sign; }
    else if (k !== "picture") { brush.tall = 1; drawnFor = ""; }
    for (const n of grid.children) n.setAttribute("aria-pressed", String(n.dataset.id === k));
    for (const n of shapes.children) n.setAttribute("aria-pressed", String(n.dataset.id === shape));
    shapes.hidden = turn.hidden = k !== "picture"; text.hidden = k !== "picture" || shape !== "Words"; soft.hidden = !["brush", "erase"].includes(k);
    dyes.hidden = k === "erase" || (k === "picture" && shape === "Your own"); both.checked = !!paintTool.mirror; colour.value = o.colour;
    if (all) { hex.value = o.colour; hex.classList.remove("wrong"); }
    sizes.forEach((n, i) => (n.hidden = (i === 1) !== (whole.on || o.size > 6)));
    rows.forEach((f) => f()); localStorage.setItem("headmorph_paint", JSON.stringify(paintTool));
  }
  let big = null;
  paintShown = () => {
    const n = brush.elsewhere;
    clear.disabled = !brush.any; layout.checked = flat.on; doubled.hidden = !brush.twice;
    kept.hidden = !n; kept.textContent = `${n === 1 ? "Another outfit has" : "Other outfits have"} paint too. It is kept until you remove it there.`;
    if (big !== whole.on) { big = whole.on; use(); }
  };
  use(); paintShown();
}

const story = (id) => !/^(fe)?male_/.test(id);
const ownClothes = () => (settings.body === "auto" ? story(settings.base) : !["male", "female"].includes(settings.body));
function buildControls() {
  for (const list of Object.values(info.sections)) for (const [k, ends] of Object.entries(list)) words[k] = [info.sliders[k], ...ends];
  $("bases").replaceChildren(...info.bases.map((b) => {
    const n = el("button", { title: b.label }, el("img", { src: `/api/bases/${b.id}.jpg`, alt: b.label, loading: "lazy" }));
    n.dataset.id = b.id; n.onclick = () => { pickBase(b.id); syncers.forEach((f) => f()); refresh(0); };
    return n;
  }));
  const add = (box, k, label, min, max, unit) => { syncers.push(slider($(box), label, () => settings[k], (v) => (settings[k] = v), min, max, 0.05, null, unit)); return $(box).lastElementChild; };
  const saved = settings; settings = structuredClone(defaults);  // so "reset" returns to defaults
  // Head
  const body = choice($("bodyBox"), "Body", "body", info.bodies).querySelector("select");
  syncers.push(() => {  // one from an addon isn't in the list
    [...body.options].filter((o) => isAddon(o.value) && o.value !== settings.body).forEach((o) => o.remove());
    if (isAddon(settings.body) && body.value !== settings.body) { body.append(new Option(about(settings.body)?.label || "From an addon", settings.body)); body.value = settings.body; }
  });
  const outfit = choice($("bodyBox"), "Outfit", "outfit", info.outfits);
  syncers.push(() => (outfit.hidden = ownClothes()));
  const alike = tick($("bodyBox"), "Match the body's skin to the head", () => settings.body_skin, (v) => (settings.body_skin = v));
  alike.title = "Gives bare hands, arms and legs the head's skin colour. Turn it off if it colours something that isn't skin.";
  syncers.push(() => (alike.hidden = !isAddon(settings.body)));
  exportChoices();
  $("bodyBox").append(shelf("body", (id) => (settings.body = settings.body === id ? "auto" : id), (id) => id === settings.body));
  $("baseBox").append(shelf("head", (id) => pickBase(id), (id) => id === settings.base));
  // Hair
  const H = $("hairBox"), style = choice(H, "Hairstyle", "hair_style", info.hair).querySelector("select");
  syncers.push(() => { for (const o of style.options) if (o.value === "photo") o.hidden = o.disabled = !hasPhotos && settings.hair_style !== "photo"; });
  H.append(el("p", { id: "matched", className: "dim", hidden: true }));
  colour(H, "hair", "Hair colour", "hair", "Custom", "#4a3425");
  for (const [k, label, min, max, unit] of [["hair_size", "Size", 0.6, 1.6], ["hair_volume", "Volume", 0, 2], ["hair_up", "Up and down", -4, 4, "cm"], ["hair_forward", "Back and forward", -4, 4, "cm"]]) {
    const row = add("hairBox", k, label, min, max, unit); syncers.push(() => (row.hidden = !["borrow", "photo"].includes(settings.hair_style)));
  }
  H.append(hairPicker());
  // Skin
  colour($("colours"), "skin", "Skin colour", "skin", "Custom", "#a87f66");
  colour($("colours"), "iris", "Eye colour", "iris", "Custom", "#6b5a3c");
  add("look", "smooth", "Smooth sides, neck", 0, 1); add("look", "even_light", "Even lighting", 0, 1); add("look", "detail", "Skin detail", 0, 2); add("look", "grit", "HL2 grit", 0, 1);
  syncers.push(slider($("look"), "Shine", () => settings.shine, (v) => { settings.shine = v; showShine(); }, 0, 1));
  add("look", "depth", "Pores and creases", 0, 1); add("look", "rosy", "Rosy skin", 0, 1);
  tick($("look"), "Remove shine, stray hair and shadows", () => settings.tidy, (v) => (settings.tidy = v));
  // Shape
  tick($("crazy"), "Crazy features", () => settings.extreme, (v) => {
    settings.extreme = v;
    if (v) return;
    settings.strength = Math.min(settings.strength, 1.5);
    for (const k in settings.sliders) settings.sliders[k] = Math.max(-1, Math.min(1, settings.sliders[k]));
  });
  $("crazy").append(el("p", { className: "dim", textContent: `Lets every slider here go ${info.most} times further. Dragging on the face keeps to the usual range.` }));
  const redo = () => { syncers.forEach((f) => f()); refresh(0); };
  $("crazy").after(el("div", { className: "choices" },
    Object.assign(el("button", { className: "btn", textContent: "Surprise me", title: "A random shape" }), { onclick: () => {
      for (const k in info.sliders) settings.sliders[k] = Math.round((Math.random() + Math.random() - 1) * 80) / 100;  // mostly small changes
      redo();
    } }), Object.assign(el("button", { className: "btn", textContent: "Mix it up a little", title: "Small random changes to the shape as it is" }), { onclick: () => {
      for (const k in info.sliders) { const v = settings.sliders[k] || 0; if (Math.abs(v) <= 1) settings.sliders[k] = Math.round(Math.max(-1, Math.min(1, v + (Math.random() - 0.5) * 0.4)) * 100) / 100; }
      redo();
    } }), Object.assign(el("button", { className: "btn", textContent: "Reset shape" }), { onclick: () => { settings.sliders = {}; redo(); } })));
  const opened = new Set(JSON.parse(localStorage.getItem("headmorph_open") || '["Eyes","Nose"]'));
  for (const [part, list] of Object.entries(info.sections)) {
    const body = el("div", { className: "stack" }), box = el("details", { className: "cat", open: opened.has(part) }, el("summary", { textContent: part }), body);
    box.ontoggle = () => { opened[box.open ? "add" : "delete"](part); localStorage.setItem("headmorph_open", JSON.stringify([...opened])); };
    $("shape").append(box);
    const give = (values) => { for (const k in list) delete settings.sliders[k]; Object.assign(settings.sliders, values); sculpt.need(Object.keys(list)); redo(); };
    if (info.shapes[part]) body.append(el("div", { className: "choices four" }, ...Object.entries(info.shapes[part]).map(([name, values]) => Object.assign(el("button", { className: "btn", textContent: name }), { onclick: () => give(values) }))));
    for (const [k, [minus, plus]] of Object.entries(list)) {
      syncers.push(slider(body, info.sliders[k], () => settings.sliders[k] || 0, (v) => (settings.sliders[k] = v), -1, 1, 0.01, [-info.most, info.most], "%",
        (wait) => { sculpt.need([k]); refresh(wait ?? 300, true); }));
      const row = body.lastElementChild; row.classList.add("ends"); row.append(el("small", { textContent: minus }), el("small", { textContent: plus }));
      row.onpointerenter = () => sculpt.light([k]); row.onpointerleave = () => sculpt.light(null);
    }
    const b = el("button", { className: "btn", textContent: "Reset these sliders" }); b.onclick = () => give({}); icon(b, "arrow_refresh"); body.append(b);
  }
  syncers.push(slider($("likeness"), "Face", () => settings.strength, (v) => (settings.strength = v), 0, 1.5, 0.05, [0, info.most]));
  add("likeness", "outline", "Skull", 0, 1);
  // Paint
  makeupControls($("makeupBox"), { el, icon, slider, syncers, refresh, openPhoto, hex2rgb, rgb2hex, all: info.makeup, photos: () => hasPhotos, worn: () => settings.makeup, wear: (m) => (settings.makeup = m) });
  paintControls($("paintBox"));
  // Extras
  accessoryPicker($("wearBox"));
  choice($("beardBox"), "Beard", "beard", info.beards);
  const tint = el("div"); $("beardBox").append(tint);
  colour(tint, "beard_colour", "Beard colour", "beard_colour", "Custom", "#3a2a20");
  syncers.push(() => (tint.hidden = settings.beard === "none"));
  const st = el("select", { className: "field" }, new Option("Match my photos", ""), new Option("Keep from base head", "1"), new Option("Remove", "0"));
  st.onchange = () => { settings.stubble = st.value === "" ? null : +st.value; refresh(); };
  $("beardBox").append(el("label", { className: "stack" }, "Stubble painted on the base head", st));
  syncers.push(() => (st.value = settings.stubble === null ? "" : String(settings.stubble)));
  settings = saved; syncers.forEach((f) => f());
}

// ---- dialogs
$("phone").onclick = async () => {
  const r = await getJson(`sessions/${session}/phone`).catch(() => ({ url: null }));
  $("phoneOn").hidden = !r.url; $("phoneOff").hidden = !!r.url;
  if (r.url) $("phoneOn").querySelector("img").src = r.svg;
  $("phoneDlg").showModal();
};
// What else goes into the Garry's Mod export. Kept with the head, so a pack can use it too.
function exportChoices() {
  const many = (box, k, options) => box.append(...Object.entries(options).map(([id, label]) => {
    const c = el("input", { type: "checkbox" }), row = el("label", { className: "row" }, c, el("span", {}, label));
    c.onchange = () => { settings[k] = Object.keys(options).filter((x) => (x === id ? c.checked : settings[k].includes(x))); syncers.forEach((f) => f()); refresh(0); };
    syncers.push(() => { const worn = k === "more_outfits" && settings.outfit === id; c.checked = worn || settings[k].includes(id); c.disabled = worn; });
    return row;
  }));
  many($("moreOutfits"), "more_outfits", info.outfits); many($("npcKinds"), "npcs", info.npcs);
  syncers.push(() => ($("moreBox").hidden = ownClothes()));
}
let pack = null;  // ids of saved heads, when several go in one addon
function openExport(ids = null) {
  pack = ids; $("exportMsg").textContent = ""; $("exportMsg").style.color = "";
  for (const n of document.querySelectorAll("#exportDlg .one")) n.hidden = !!pack || (n.id === "moreBox" && ownClothes());
  $("exportTitle").textContent = pack ? `Export ${pack.length} heads as one addon` : "Export";
  $("packNote").hidden = !pack; $("credit").hidden = !!pack || !shown.credit;
  if (!pack) { const n = $("name").value.trim(); if (n) $("title").value = n; else if ($("title").value === "My Heads") $("title").value = "My Head"; } else $("title").value = "My Heads";
  $("exportDlg").showModal();
}
$("openExport").onclick = () => openExport();
function save(blob, name) { const url = URL.createObjectURL(blob); el("a", { href: url, download: name }).click(); setTimeout(() => URL.revokeObjectURL(url), 10000); }
const nameOf = (r) => /filename="([^"]+)"/.exec(r.headers.get("content-disposition"))[1];
function snapshot() {  // the head as it is now, square, for the workshop
  const size = new THREE.Vector2(), ratio = renderer.getPixelRatio(), c = camera.clone(), out = el("canvas", { width: 512, height: 512 }), g = out.getContext("2d"), sky = g.createLinearGradient(0, 0, 0, 512);
  for (const m of head.children) m.visible = true;
  renderer.getSize(size); c.clearViewOffset(); c.aspect = 1; c.updateProjectionMatrix();
  renderer.setPixelRatio(1); renderer.setSize(1024, 1024, false); renderer.render(scene, c);
  sky.addColorStop(0, "#5f9fd6"); sky.addColorStop(1, "#dbe9ee"); g.fillStyle = sky; g.fillRect(0, 0, 512, 512); g.imageSmoothingQuality = "high"; g.drawImage(renderer.domElement, 0, 0, 512, 512);
  mask.sync(); renderer.setPixelRatio(ratio); renderer.setSize(size.x, size.y, false); renderer.render(scene, eye());
  return out.toDataURL("image/jpeg", 0.92);
}
// ---- the face on its own
const mask = facemap({
  parts: () => head.children.filter((m) => m.name !== "glow"), save, nameOf, changed: () => { if (mask.only && whole.on) whole.set(false); },
  ask: async (target, size) => { await brush.flush(); return api(`sessions/${session}/export`, { json: { settings, title: $("name").value.trim() || "My Head", target, size } }); },
});
const INSTALLED = "Installed. Restart Garry's Mod, then look under Player Model, or NPCs > Headmorph. Files are in ";
async function exportPack(target, title, size, msg) {
  const { id } = await getJson("packs", { json: { ids: pack, title, size, target } });
  for (;;) {
    const j = await getJson(`packs/${id}`), left = j.skipped.length ? ` Left out: ${j.skipped.join(" ")}` : "";
    if (j.state === "failed") throw new Error(j.error);
    if (j.state === "ready") {
      if (j.installed) return (msg.textContent = INSTALLED + j.installed + "." + left);
      const r = await api(`packs/${id}/file`), name = nameOf(r);
      save(await r.blob(), name); return (msg.textContent = `Downloaded ${name}, with ${j.made} head${j.made === 1 ? "" : "s"}.${left}`);
    }
    msg.textContent = `${j.label}, ${Math.min(j.done + 1, j.total)} of ${j.total}`;
    await new Promise((ok) => setTimeout(ok, 500));
  }
}
for (const b of document.querySelectorAll("[data-target]")) b.onclick = async () => {
  const all = document.querySelectorAll("[data-target]"), msg = $("exportMsg");
  all.forEach((x) => (x.disabled = true)); msg.style.color = ""; msg.textContent = "Exporting";
  try {
    await brush.flush();
    const target = b.dataset.target + (b.dataset.target === "blender" && $("blenderHead").checked ? "_head" : ""), title = $("title").value.trim() || (pack ? "My Heads" : "My Head"), size = +$("size").value;
    if (pack) await exportPack(target, title, size, msg);
    else {
      const r = await api(`sessions/${session}/export`, { json: { settings, title, target, size, ...(target === "kit" ? { picture: snapshot() } : {}) } });
      if (target === "install") msg.textContent = INSTALLED + (await r.json()).installed;
      else { const name = nameOf(r); save(await r.blob(), name); msg.textContent = `Downloaded ${name}.${target === "kit" ? " Open “How to publish.txt” in it for the steps." : ""}`; }
    }
  } catch (e) { msg.style.color = "var(--bad)"; msg.textContent = e.message; }
  all.forEach((x) => (x.disabled = false));
};
// ---- one photo, large: take a colour from it, or paint parts out
const canvas = $("photoCanvas"), ctx = canvas.getContext("2d", { willReadFrequently: true });
const paint = document.createElement("canvas"), pctx = paint.getContext("2d");
let photoJob = null, picture = null, last = null, loading = 0;
function redraw() {
  if (!picture) return;
  ctx.drawImage(picture, 0, 0);
  if (!photoJob?.pick) { ctx.globalAlpha = 0.55; ctx.drawImage(paint, 0, 0); ctx.globalAlpha = 1; }
}
async function showPhoto(pid) {
  const turn = ++loading, image = (src) => new Promise((ok) => { const i = new Image(); i.onload = () => ok(i); i.onerror = () => ok(null); i.src = src; });
  const base = `/api/sessions/${session}/photos/${pid}`, p = photos.find((x) => x.id === pid);
  const [im, mask] = await Promise.all([image(`${base}/full.jpg`), p?.touched && !photoJob.pick ? image(`${base}/mask.png?v=${version}`) : null]);
  if (turn !== loading || !im) return;
  photoJob.pid = pid; picture = im;
  canvas.width = paint.width = im.naturalWidth; canvas.height = paint.height = im.naturalHeight;
  if (mask) pctx.drawImage(mask, 0, 0);
  for (const b of $("photoStrip").children) b.setAttribute("aria-pressed", String(b.dataset.id === pid));
  redraw();
}
function openPhoto(job) {
  if (!photos.length && !job.pick) return;
  photoJob = job; picture = null; ctx.clearRect(0, 0, canvas.width, canvas.height); $("swatch").style.background = "";
  $("photoTitle").textContent = job.pick ? `Pick ${job.pick.toLowerCase()}` : "Touch up photo";
  $("photoHelp").textContent = job.pick ? "Choose a spot without glare or shadow." : "Paint over anything that shouldn't be on the skin, such as stray hair, glasses or a hand. Other photos, or the other side of the face, fill the gap.";
  $("paintTools").hidden = !!job.pick; $("pickTools").hidden = $("photoStrip").hidden = !job.pick;
  $("photoSave").textContent = job.pick ? "Use this colour" : "Save"; $("photoSave").disabled = !!job.pick; $("eraser").checked = false;
  $("photoStrip").replaceChildren(...photos.map((p) => {
    const b = el("button", { title: p.name }, el("img", { src: `/api/sessions/${session}/photos/${p.id}.jpg`, alt: p.name }));
    b.dataset.id = p.id; b.onclick = () => showPhoto(p.id);
    return b;
  }));
  $("screenPick").hidden = !window.EyeDropper || !job.pick;
  $("photoDlg").showModal();
  if (!photos.length) return;
  showPhoto(job.pid || [...photos].sort((a, b) => Math.abs(a.yaw) - Math.abs(b.yaw))[0].id);
}
const spot = (e) => { const r = canvas.getBoundingClientRect(), k = canvas.width / r.width; return [(e.clientX - r.left) * k, (e.clientY - r.top) * k, k]; };
function average(x, y) {
  redraw();
  const n = Math.max(2, Math.round(canvas.width / 250)), d = ctx.getImageData(x - n, y - n, 2 * n + 1, 2 * n + 1).data, c = [0, 0, 0];
  let seen = 0;
  for (let i = 0; i < d.length; i += 4) if (d[i + 3]) { seen++; for (const j of [0, 1, 2]) c[j] += d[i + j]; }
  return rgb2hex(c.map((v) => v / Math.max(seen, 1) / 255));
}
canvas.onpointerdown = (e) => {
  if (!picture) return;
  const [x, y] = spot(e);
  if (photoJob.pick) {
    photoJob.hex = average(x, y); $("swatch").style.background = photoJob.hex; $("photoSave").disabled = false;
    ctx.strokeStyle = "#fff"; ctx.lineWidth = canvas.width / 300; ctx.beginPath(); ctx.arc(x, y, canvas.width / 60, 0, 7); ctx.stroke();
    return;
  }
  canvas.setPointerCapture(e.pointerId); last = [x, y]; stroke(e);
};
function stroke(e) {
  const [x, y, k] = spot(e);
  pctx.globalCompositeOperation = $("eraser").checked ? "destination-out" : "source-over";
  pctx.strokeStyle = "#e5503c"; pctx.lineCap = "round"; pctx.lineWidth = $("brush").value * k * 0.6;
  pctx.beginPath(); pctx.moveTo(...last); pctx.lineTo(x + 0.01, y); pctx.stroke();
  last = [x, y]; redraw();
}
canvas.onpointermove = (e) => { if (last) stroke(e); };
canvas.onpointerup = canvas.onpointercancel = () => (last = null);
$("paintClear").onclick = () => { pctx.clearRect(0, 0, paint.width, paint.height); redraw(); };
$("screenPick").onclick = async () => {
  const job = photoJob, c = await new EyeDropper().open().catch(() => null);
  if (c) { $("photoDlg").close(); job.done(c.sRGBHex); }
};
for (const b of document.querySelectorAll("dialog .shut")) b.onclick = () => b.closest("dialog").close();
$("photoCancel").onclick = () => $("photoDlg").close();
$("photoSave").onclick = async () => {
  const job = photoJob; $("photoDlg").close();
  if (job.pick) return job.done(job.hex);
  if (!picture) return;
  const body = await new Promise((ok) => paint.toBlob(ok, "image/png"));
  update(getJson(`sessions/${session}/photos/${job.pid}/mask`, { method: "PUT", body }));
};

// ---- saved heads
$("name").onchange = () => { persist(); update(getJson(`sessions/${session}`, { method: "PATCH", json: { name: $("name").value } })); };
$("name").onkeydown = (e) => { if (e.key === "Enter") $("name").blur(); };
function goTo(id) { localStorage.setItem("headmorph", JSON.stringify({ id, settings: defaults, baseChosen: false })); location.reload(); }
$("fresh").onclick = async () => {
  if (!hasPhotos && !$("name").value.trim()) await api(`sessions/${session}`, { method: "DELETE" }).catch(() => {});  // nothing worth keeping
  localStorage.removeItem("headmorph"); location.reload();
};
const ticked = new Set();
function showTicked() { $("packUp").disabled = !ticked.size; $("packUp").lastChild.textContent = ticked.size ? `Export ${ticked.size} as one addon` : "Export ticked as one addon"; }
$("packUp").onclick = async () => { await brush.flush(); $("libraryDlg").close(); openExport([...ticked]); };
const headFile = el("input", { type: "file", accept: ".headmorph", hidden: true }); document.body.append(headFile);
$("openShared").onclick = () => headFile.click();
headFile.onchange = () => { const f = headFile.files[0]; headFile.value = ""; if (f) openShared(f); };
async function openShared(f) {
  const said = (t, bad) => { $("libraryMsg").textContent = t; $("libraryMsg").style.color = bad ? "var(--bad)" : ""; };
  if (!$("libraryDlg").open) { listHeads(); $("libraryDlg").showModal(); }
  said(`Opening ${f.name}`);
  try {
    const d = new FormData(); d.append("file", f);
    const r = await getJson("heads", { method: "POST", body: d });
    localStorage.setItem("headmorph_ids", JSON.stringify([r.id, ...known()]));
    const lost = [r.missing.length ? `You don't have ${r.missing.join(", or ")}, so the nearest ordinary choice is used. Import the addon and choose it again to get it back.` : "", r.failed ? `${r.failed} of its photos could not be used.` : ""].filter(Boolean).join(" ");
    said(`${r.name || "The head"} is in your list now. ${lost}`); listHeads();
  } catch (e) { said(`${f.name}: ${e.message}`, true); }
}
async function listHeads() {
  showTicked();
  const all = await getJson(`library?ids=${known().join(",")}`).catch(() => []);
  $("heads").replaceChildren(...all.map((h) => {
    const button = (text, act) => { const b = el("button", { className: "btn", textContent: text }); b.onclick = () => act(b); return b; };
    const current = h.id === session;
    const open = button(current ? "Open now" : "Open", () => goTo(h.id)); open.disabled = current;
    const remove = button("Delete", async (b) => {
      if (b.dataset.sure !== "1") { b.dataset.sure = "1"; b.textContent = "Delete for good?"; setTimeout(() => { b.dataset.sure = ""; b.textContent = "Delete"; }, 4000); return; }
      await api(`sessions/${h.id}`, { method: "DELETE" }); ticked.delete(h.id);
      if (current) { localStorage.removeItem("headmorph"); location.reload(); } else listHeads();
    });
    const when = new Date(h.changed * 1000).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });
    const tickBox = el("input", { type: "checkbox", checked: ticked.has(h.id) }); tickBox.setAttribute("aria-label", `Include ${h.name || "this head"} in an addon`);
    tickBox.onchange = () => {
      if (tickBox.checked && ticked.size >= info.most_pack) { tickBox.checked = false; $("libraryMsg").textContent = `An addon can hold up to ${info.most_pack} heads.`; return; }
      ticked[tickBox.checked ? "add" : "delete"](h.id); showTicked();
    };
    const give = button("Share", async () => {
      $("libraryMsg").style.color = "";
      try { await brush.flush(); const r = await api(`sessions/${h.id}/share`), name = nameOf(r); save(await r.blob(), name); $("libraryMsg").textContent = `Saved ${name}.${h.photos ? " It has the photos in it, so only send it to people you trust." : ""}`; }
      catch (e) { $("libraryMsg").textContent = e.message; }
    });
    give.title = "Save this head as a file that someone else can open and change";
    return el("li", {}, tickBox, el("img", { src: h.cover ? `/api/sessions/${h.id}/photos/${h.cover}.jpg` : `/api/bases/${h.base}.jpg`, alt: "", loading: "lazy" }),
      el("div", { className: "grow" }, el("div", { className: "name", textContent: h.name || "Unnamed head" }),
        el("div", { className: "dim", textContent: `${h.photos} photo${h.photos === 1 ? "" : "s"}, ${when}` })),
      open, give, button("Duplicate", async () => { const d = await getJson(`sessions/${h.id}/duplicate`, { method: "POST" }); localStorage.setItem("headmorph_ids", JSON.stringify([d.id, ...known()])); listHeads(); }), remove);
  }));
  if (!all.length) $("heads").append(el("li", { className: "dim", textContent: "Nothing saved yet. Add a photo to start a head." }));
}
$("library").onclick = () => { $("libraryMsg").textContent = ""; listHeads(); $("libraryDlg").showModal(); };

// ---- help: a newer version, and problem reports
function showUpdate(u) {
  $("update").hidden = !u.newer; $("update").href = $("updateLink").href = u.page; $("updateLink").hidden = !u.newer; $("updateText").textContent = u.newer ? `Get version ${u.newer}` : "";
  $("updateOn").checked = u.on;
  $("updateSaid").textContent = u.newer ? `Version ${u.newer} is out. You have ${u.version}. Your heads and settings are kept when you move to it.` : u.problem || "";
}
$("help").onclick = () => { $("reportMsg").textContent = ""; $("reportPhotos").checked = false; $("helpDlg").showModal(); };
$("updateOn").onchange = async () => showUpdate(await getJson("updates", { json: { on: $("updateOn").checked } }));
$("updateNow").onclick = async () => {
  $("updateNow").disabled = true; $("updateSaid").textContent = "Checking";
  try { const u = await getJson("updates", { json: { now: true } }); showUpdate(u); if (!u.newer && !u.problem) $("updateSaid").textContent = "You have the latest version."; } catch (e) { $("updateSaid").textContent = e.message; }
  $("updateNow").disabled = false;
};
$("reportSave").onclick = async () => {
  try {
    const r = await api("report", { json: { note: $("reportNote").value, errors: trouble, session: session || null, photos: $("reportPhotos").checked } }), name = nameOf(r);
    save(await r.blob(), name); $("reportMsg").textContent = `Saved ${name}.`;
  } catch (e) { $("reportMsg").textContent = e.message; }
};

// ---- start
(async () => {
  try {
    info = await getJson("info");
    $("updateBox").hidden = !info.local;
    if (info.local) getJson("updates", { json: {} }).then(showUpdate).catch(() => {});
    if (info.problem) return status(info.problem, true);
    const saved = JSON.parse(localStorage.getItem("headmorph") || "null");
    let s = null;
    if (saved) {
      s = await getJson(`sessions/${saved.id}`).catch((e) => { if (e.status !== 404) throw e; return null; });
      if (s) { settings = { ...structuredClone(defaults), ...(s.settings || saved.settings) }; baseChosen = !!s.settings || saved.baseChosen; }
    }
    s ??= await getJson("sessions", { method: "POST" });
    session = s.id;
    buildControls(); pickBase(settings.base, false);
    if (info.local) { getJson("addons/mine").then((r) => { addons.mine = r; tellAddons(); }).catch(() => {}); if (addons.on) searchAddons(); }
    $("install").hidden = !info.can_install;
    $(info.window ? "lanWindow" : "lanCommand").hidden = false;
    await applyState(s);
    setInterval(async () => { if (!document.hidden) { const n = await getJson(`sessions/${session}`).catch(() => null); if (n) applyState(n); } }, 1500);
  } catch (e) { status(e.message, true); }
})();
