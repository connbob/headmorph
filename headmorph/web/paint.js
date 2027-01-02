// Painting straight onto the head and body. Each brush mark is drawn into the textures' own layouts by distance in 3D, so it crosses seams cleanly,
// and goes from one texture to the next. There is a layer of paint for each texture: the face, the scalp, the neck and every set of clothes.
import * as THREE from "three";

const KEEP = 12, PAINTED = /^(face|scalp|neck|body_\w+)$/;
const sizeOf = (part) => (part.startsWith("body_") ? 2048 : part === "neck" ? 512 : 1024);  // the same as in paint.py
const KIND = { brush: 0, erase: 1, freckles: 2, scar: 3, picture: 4 };
const V = (...a) => new THREE.Vector3(...a);

const MARK = {
  vertexShader: `varying vec3 P, N; uniform vec2 tile;
    void main() { P = position; N = normal; gl_Position = vec4((uv - tile) * 2. - 1., 0., 1.); }`,
  fragmentShader: `varying vec3 P, N; uniform vec3 a[2], b[2], n[2], right[2], up[2]; uniform int count, kind; uniform float r, tall; uniform sampler2D picture;
    vec3 hash(vec3 p) { p = fract(p * vec3(.1031, .1030, .0973)); p += dot(p, p.yxz + 33.33); return fract((p.xxy + p.yxx) * p.zyx); }
    float noise(vec3 p) { vec3 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f); float s = 0.;
      for (int k = 0; k < 8; k++) { vec3 o = vec3(k & 1, (k >> 1) & 1, k >> 2), w = mix(1. - f, f, o); s += hash(i + o + 50.).x * w.x * w.y * w.z; } return s; }
    float near(vec3 p) { float most = 0.;
      for (int i = 0; i < count; i++) { vec3 d = b[i] - a[i]; float t = clamp(dot(p - a[i], d) / max(dot(d, d), 1e-6), 0., 1.); most = max(most, 1. - distance(p, a[i] + d * t) / r); } return most; }
    bool faces(float least) { for (int i = 0; i < count; i++) if (dot(normalize(N), n[i]) > least && distance(P, b[i]) < max(r * 3., 6.)) return true; return false; }
    void main() {
      if (kind < 0) { gl_FragColor = vec4(1.); return; }
      if (kind == 4) {
        vec4 c = vec4(0.);
        for (int i = 0; i < count; i++) {
          vec3 d = P - b[i]; vec2 q = vec2(dot(d, right[i]) / (2. * r), dot(d, up[i]) / (2. * r * tall)) + .5;
          if (all(greaterThan(q, vec2(0.))) && all(lessThan(q, vec2(1.))) && abs(dot(d, n[i])) < r * max(tall, 1.) + 1. && dot(normalize(N), n[i]) > .1) c = max(c, texture2D(picture, q));
        }
        gl_FragColor = c; return;
      }
      if (!faces(-.2)) discard;
      float x = near(P), dots = 0.;
      if (kind == 3 && x > 0.) x = clamp(x + (noise(P * 4.5) - .5) * .5, 0., 1.);
      if (kind == 2) for (int i = -1; i < 2; i++) for (int j = -1; j < 2; j++) for (int k = -1; k < 2; k++) {
        vec3 g = floor(P * 2.6) + vec3(i, j, k), h = hash(g + 90.), m = hash(g + 17.);
        vec3 at = (g + h) / 2.6; float size = mix(.045, .13, m.x * m.x);
        if (m.y < smoothstep(0., .8, near(at)) * .85) dots = max(dots, smoothstep(size, size * .45, distance(P, at)) * mix(.45, 1., m.z));
      }
      gl_FragColor = vec4(max(x, 0.), dots, 0., 1.);
    }`,
};
const LAY = {
  vertexShader: "varying vec2 q; void main() { q = uv; gl_Position = vec4(position.xy, 0., 1.); }",
  fragmentShader: `varying vec2 q; uniform sampler2D under, mark, covered; uniform int kind; uniform vec3 colour; uniform float strength, soft, pixel;
    void main() {
      vec4 u = texture2D(under, q); vec2 at = q;
      if (pixel > 0. && texture2D(covered, q).r < .5) {  // just past the edge of the layout, carry on what is beside it, so no line shows where two edges meet
        float best = 9.;
        for (int i = -3; i < 4; i++) for (int j = -3; j < 4; j++) { float d = length(vec2(i, j)); vec2 o = q + vec2(i, j) * pixel; if (d < best && texture2D(covered, o).r > .5) { best = d; at = o; } }
      }
      vec4 s = texture2D(mark, at); float a = smoothstep(0., max(soft, .05), s.r); vec3 c = colour;
      if (kind < 0) { gl_FragColor = u; return; }
      if (kind == 1) { gl_FragColor = u * (1. - a * strength); return; }
      if (kind == 2) a = s.g;
      if (kind == 3) { a = smoothstep(0., .3, s.r); c = mix(colour * vec3(.66, .38, .38), colour, smoothstep(.3, .62, s.r)); }
      if (kind == 4) { a = s.a; c = s.rgb / max(s.a, .001); }
      a *= strength; gl_FragColor = vec4(c * a, a) + u * (1. - a);
    }`,
};
const bare = { depthTest: false, depthWrite: false, toneMapped: false };

// tell: {parts(): meshes, eye(), view, place(): Matrix4 or null, save(part, blob or null) -> version, load(part, base, version) -> blob or null, changed(), said(text)}
export function painter(renderer, tell) {
  const target = (n) => new THREE.WebGLRenderTarget(n, n, { depthBuffer: false, generateMipmaps: false });
  const blank = target(1), spare = {};  // blank: stands in for every layer with nothing on it
  const take = (n) => spare[n]?.pop() || target(n), give = (t) => { if (!t || t === blank) return; const s = (spare[t.width] ??= []); if (s.length < 3) s.push(t); else t.dispose(); };
  const two = () => [V(), V()];
  const mark = new THREE.ShaderMaterial({ ...MARK, ...bare, side: THREE.DoubleSide, blending: THREE.CustomBlending, blendEquation: THREE.MaxEquation, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor,
    uniforms: { a: { value: two() }, b: { value: two() }, n: { value: two() }, right: { value: two() }, up: { value: two() }, count: { value: 1 }, kind: { value: 0 }, r: { value: 1 }, tall: { value: 1 }, picture: { value: null }, tile: { value: new THREE.Vector2() } } });
  const lay = new THREE.ShaderMaterial({ ...LAY, ...bare, blending: THREE.NoBlending,
    uniforms: { under: { value: null }, mark: { value: null }, covered: { value: null }, kind: { value: -1 }, colour: { value: V() }, strength: { value: 1 }, soft: { value: 0.5 }, pixel: { value: 0 } } });
  const flat = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1), sheet = new THREE.Scene(), cloth = new THREE.Scene();
  sheet.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), lay)); sheet.children[0].frustumCulled = false;

  const part = {};  // ready: what the computer running headmorph has kept of it is here
  const make = (k) => ({ size: sizeOf(k), layer: blank, shown: null, mark: null, covered: null, of: "", map: { value: blank.texture }, used: false, ready: false, asked: "", told: 0 });
  let past = [], future = [], version = null, base = null, latest = null, seen = new Set(), dirty = new Set(), sending = new Set(), timer, saving = Promise.resolve(), stroke = null, hovering = false;
  const wipe = (t) => { renderer.setRenderTarget(t); renderer.clear(); renderer.setRenderTarget(null); };
  renderer.setClearColor(0x000000, 0); wipe(blank);  // until something is drawn, clearing would leave it solid
  const draw = (scene, t) => { const auto = renderer.autoClear; renderer.autoClear = false; renderer.setRenderTarget(t); renderer.render(scene, flat); renderer.setRenderTarget(null); renderer.autoClear = auto; };
  const worn = () => { const by = {}; for (const m of tell.parts()) if (part[m.userData.part]) (by[m.userData.part] ??= []).push(m); return by; };  // the meshes drawn now, by part

  const self = {
    tool: "brush", size: 0.5, strength: 0.8, soft: 0.5, colour: [0.7, 0.1, 0.15], turn: 0, mirror: false, picture: null, tall: 1, plainMirror: false, on: false, worn,
    get canUndo() { return !!newest(past); }, get canRedo() { return !!newest(future); }, get any() { return Object.keys(worn()).some((k) => part[k].used); },
    // Painted clothes that aren't worn now, and whether any worn now have a texture that shows in two places.
    get elsewhere() { const on = worn(); return [...new Set([...(latest?.parts || []), ...Object.keys(part).filter((k) => part[k].used)])].filter((k) => k.startsWith("body_") && !on[k] && (part[k]?.used ?? true)).length; },
    get twice() { return tell.parts().some((m) => part[m.userData.part] && m.userData.twice); },
    map: (k) => part[k]?.map.value,
  };

  // Show the paint on a mesh that has just been made.
  self.dress = (material, name) => {
    if (!PAINTED.test(name)) return;
    part[name] ??= make(name);
    material.onBeforeCompile = (s) => {
      s.uniforms.paintMap = part[name].map;
      s.fragmentShader = s.fragmentShader.replace("#include <common>", `#include <common>
        uniform sampler2D paintMap;
        vec3 seenAs(vec3 c) { return mix(c * 12.92, pow(max(c, 1e-5), vec3(1. / 2.4)) * 1.055 - .055, step(.0031308, c)); }
        vec3 lightOf(vec3 c) { return mix(c / 12.92, pow((c + .055) / 1.055, vec3(2.4)), step(.04045, c)); }`)
        .replace("#include <map_fragment>", `#include <map_fragment>
        vec4 painted = texture2D(paintMap, fract(vMapUv));
        diffuseColor.rgb = lightOf(seenAs(diffuseColor.rgb) * (1. - painted.a) + painted.rgb);`);
    };
    material.customProgramCacheKey = () => "painted";
  };

  // ---- where the pointer touches
  const ray = new THREE.Raycaster();
  function touch(x, y) {
    const { clientWidth: w, clientHeight: h } = tell.view;
    ray.setFromCamera(new THREE.Vector2(x / w * 2 - 1, 1 - y / h * 2), tell.eye());
    const hit = ray.intersectObjects(tell.parts().filter((m) => part[m.userData.part] || ["body", "neck"].includes(m.name)), false)[0];
    if (!hit) return null;
    return { at: hit.point.clone(), n: (hit.normal || hit.face.normal).clone().normalize(), part: hit.object.userData.part, uv: hit.uv, mesh: hit.object, tri: hit.faceIndex };
  }
  const mirrored = () => { const P = tell.place(), flip = new THREE.Matrix4().makeScale(-1, 1, 1); return P ? P.clone().multiply(flip).multiply(P.clone().invert()) : flip; };
  const along = (v, m) => v.clone().transformDirection(m);
  self.across = (hit) => {  // how big the brush is on screen there
    if (!hit) return null;
    const c = tell.eye(), side = new THREE.Vector3().setFromMatrixColumn(c.matrixWorld, 0), on = (p) => p.project(c).x / 2 * tell.view.clientWidth;
    return Math.abs(on(hit.at.clone().addScaledVector(side, self.size)) - on(hit.at.clone()));
  };

  // ---- marks
  function stamp(from, to) {
    const u = mark.uniforms, M = mirrored();
    let twice = self.mirror;
    if (twice && self.tool === "picture") {  // near the middle the two would overlap, so put down one, right in the middle
      const other = to.at.clone().applyMatrix4(M);
      if (other.distanceTo(to.at) < self.size) { to = from = { at: other.add(to.at).multiplyScalar(0.5), n: along(to.n, M).add(to.n).normalize() }; twice = false; }
    }
    u.kind.value = KIND[self.tool]; u.r.value = self.size; u.tall.value = self.tall; u.picture.value = self.picture; u.count.value = twice ? 2 : 1;
    const P = tell.place(), high = (v) => (P ? v.transformDirection(P) : v), N = to.n;
    let top = high(V(0, 1, 0)); if (Math.abs(top.dot(N)) > 0.92) top = high(V(0, 0, -1));
    const right = top.clone().cross(N).normalize(), up = N.clone().cross(right), a = self.turn * Math.PI / 180;
    [right, up].forEach((v) => v.applyAxisAngle(N, a));
    const set = (i, A, B, n, r, t) => { u.a.value[i].copy(A); u.b.value[i].copy(B); u.n.value[i].copy(n); u.right.value[i].copy(r); u.up.value[i].copy(t); };
    set(0, from.at, to.at, N, right, up);
    const r2 = along(right, M); if (self.plainMirror) r2.negate();  // words must still read the right way round
    set(1, from.at.clone().applyMatrix4(M), to.at.clone().applyMatrix4(M), along(N, M), r2, along(up, M));
    const spots = [from.at, to.at, ...(twice ? [u.a.value[1], u.b.value[1]] : [])], reach = reaches();
    for (const [k, ms] of Object.entries(worn())) {
      const p = part[k], close = ms.filter((m) => { const g = m.geometry; if (!g.boundingBox) g.computeBoundingBox(); return spots.some((s) => g.boundingBox.distanceToPoint(s) < reach); });
      if (!close.length) continue;
      const sign = ms.map((m) => m.geometry.uuid).join();
      if (p.of !== sign) { p.of = sign; p.covered ??= take(p.size); wipe(p.covered); u.kind.value = -1; for (const m of ms) lineUp(m, p.covered); u.kind.value = KIND[self.tool]; }
      if (!p.mark) { p.mark = take(p.size); wipe(p.mark); }
      for (const m of close) lineUp(m, p.mark);
    }
    cloth.children.length = 0;
  }
  const reaches = () => self.size * (self.tool === "picture" ? Math.hypot(1, self.tall) : 1) + 1.5;
  function lineUp(m, t) {  // draw a mesh into its own layout, once for each time the texture repeats across it
    const d = m.userData;
    if (!d.tiles) {
      const a = m.geometry.attributes.uv.array; let lo = [9, 9], hi = [-9, -9]; d.tiles = [];
      for (let i = 0; i < a.length; i += 2) for (const j of [0, 1]) { lo[j] = Math.min(lo[j], a[i + j]); hi[j] = Math.max(hi[j], a[i + j]); }
      const [x0, y0] = lo.map((v) => Math.floor(v + 0.01)), [x1, y1] = hi.map((v) => Math.ceil(v - 0.01));
      for (let x = x0; x < x1; x++) for (let y = y0; y < y1 && d.tiles.length < 16; y++) d.tiles.push([x, y]);
    }
    const copy = new THREE.Mesh(m.geometry, mark); copy.frustumCulled = false; cloth.children = [copy];
    for (const [x, y] of d.tiles) { mark.uniforms.tile.value.set(x, y); draw(cloth, t); }
  }
  function show(finished = false) {
    const u = lay.uniforms;
    u.kind.value = KIND[self.tool]; u.colour.value.set(...self.colour); u.strength.value = self.strength; u.soft.value = self.soft;
    for (const p of Object.values(part)) {
      if (!p.mark) continue;
      u.pixel.value = finished || p.size < 2048 ? Math.max(p.size, 1024) / 1024 / p.size : 0;  // on the largest, the edges wait until the mark is finished
      p.shown ??= take(p.size); u.under.value = p.layer.texture; u.mark.value = p.mark.texture; u.covered.value = p.covered.texture;
      draw(sheet, p.shown); p.map.value = p.shown.texture;
    }
  }
  function drop() {  // forget the mark being made
    for (const p of Object.values(part)) { if (p.mark) give(p.mark); if (p.shown) give(p.shown); p.mark = p.shown = null; p.map.value = p.layer.texture; }
    hovering = false;
  }
  function remember(step) { tell.made?.(); past.push(step); while (past.length > KEEP) Object.values(past.shift()).forEach((x) => give(x.layer)); future.forEach((s) => Object.values(s).forEach((x) => give(x.layer))); future = []; }
  // Is a triangle of this mesh within r of any of these places? And if so, does its bit of the texture show somewhere else too?
  const tri = new THREE.Triangle(), on = V();
  function touches(m, spots, r, within) {
    const g = m.geometry, a = g.attributes.position, ids = g.index.array, mid = V(); let found = 0;
    for (let i = 0; i < ids.length; i += 3) {
      tri.setFromAttributeAndIndices(a, ids[i], ids[i + 1], ids[i + 2]); tri.getMidpoint(mid);
      const far = Math.sqrt(Math.max(mid.distanceToSquared(tri.a), mid.distanceToSquared(tri.b), mid.distanceToSquared(tri.c)));
      for (const s of spots) {
        if (mid.distanceToSquared(s) > (far + r) ** 2) continue;
        const d = tri.closestPointToPoint(s, on).distanceTo(s);
        if (d > r) continue;
        if (!m.userData.twice) return { on: true, twice: 0 };
        found ||= -1;
        if (d < within && m.userData.twice[i / 3]) return { on: true, twice: m.userData.twice[i / 3] };
      }
    }
    return { on: !!found, twice: 0 };
  }
  const TWICE = ["", "In the game, the left and right of these clothes share this bit of picture, so paint here shows on both sides.",
    "In the game, this bit of picture is used in more than one place on these clothes, so paint here shows in all of them."];
  function keep() {
    const M = mirrored(), spots = self.mirror ? [...stroke, ...stroke.map((p) => p.clone().applyMatrix4(M))] : stroke, step = {};
    show(true);
    for (const [k, ms] of Object.entries(worn())) {
      const p = part[k];
      if (!p.shown) continue;
      const got = ms.map((m) => touches(m, spots, reaches(), self.size));
      if (!got.some((g) => g.on)) continue;
      step[k] = { layer: p.layer, used: p.used };
      p.layer = p.shown; p.shown = null; p.used = true; touched(k);
      const t = Math.max(...got.map((g) => g.twice));
      if (t && self.tool !== "erase" && !(p.told & t)) { p.told |= t; tell.said(TWICE[t]); }
    }
    if (Object.keys(step).length) remember(step);
    stroke = null; drop(); tell.changed();
  }
  // The newest step that changes something on show, and what of it can be changed without disturbing later ones on clothes that aren't worn now.
  function newest(list) {
    const on = worn(), held = new Set();
    for (let i = list.length - 1; i >= 0; i--) {
      const free = Object.keys(list[i]).filter((k) => !held.has(k));
      if (free.some((k) => on[k])) return [i, free];
      free.forEach((k) => held.add(k));
    }
    return null;
  }
  const swap = (from, to) => {
    const got = newest(from); if (!got) return;
    const [i, names] = got, step = from[i], back = {};
    for (const k of names) { back[k] = { layer: part[k].layer, used: part[k].used }; Object.assign(part[k], step[k]); delete step[k]; touched(k); }
    if (!Object.keys(step).length) from.splice(i, 1);
    to.push(back); drop(); tell.changed();
  };
  self.undo = () => swap(past, future);
  self.redo = () => swap(future, past);
  self.clear = () => {  // from what is on show
    const step = {};
    for (const k of Object.keys(worn())) if (part[k].used) { step[k] = { layer: part[k].layer, used: true }; part[k].layer = blank; part[k].used = false; touched(k); }
    if (Object.keys(step).length) remember(step);
    drop(); tell.changed();
  };

  let last = null;
  self.touch = touch;
  let pen = null;
  // find(x, y): what is at a place, on the model unless the flat picture is asking.
  self.down = (x, y, find = touch) => {
    const hit = find(x, y); pen = [x, y];
    if (!hit) return false;
    if (self.tool === "picture" && !self.picture) { tell.said("Choose a picture first."); return true; }
    if (Object.keys(worn()).some((k) => !part[k].ready)) { tell.said("The paint on this is still loading. Try again in a moment."); fetchMissing(); return true; }
    drop(); stroke = [hit.at]; last = hit; stamp(hit, hit); show();
    return true;
  };
  self.move = (x, y, find = touch) => {
    const hit = find(x, y), [x0, y0] = pen || [x, y]; pen = [x, y];
    if (!stroke) {
      if (self.tool !== "picture" || !self.picture) return;
      drop();  // a picture shows where it would go
      if (hit) { stamp(hit, hit); show(); hovering = true; }
      return;
    }
    if (!hit) { last = null; return; }
    if (self.tool === "picture") { for (const p of Object.values(part)) if (p.mark) wipe(p.mark); stroke = [hit.at]; stamp(hit, hit); show(); return; }
    // A quick hand goes a long way between two reports, above all with the whole body in view, so follow the surface in between.
    const near = Math.max(0.5, self.size), n = last && last.at.distanceTo(hit.at) > near ? Math.min(24, Math.ceil(Math.hypot(x - x0, y - y0) / 4)) : 1;
    for (let i = 1; i <= n; i++) {
      const h = i === n ? hit : find(x0 + (x - x0) * i / n, y0 + (y - y0) * i / n);
      if (h) { stroke.push(h.at); stamp(last && last.at.distanceTo(h.at) < near * 3 + 1 ? last : h, h); }
      last = h;
    }
    show();
  };
  self.up = () => { if (stroke) keep(); last = null; };
  self.leave = () => { if (hovering) drop(); };
  Object.defineProperty(self, "busy", { get: () => !!stroke });

  // ---- to and from the computer running headmorph
  function touched(k) { dirty.add(k); clearTimeout(timer); timer = setTimeout(self.flush, 600); }
  function picture(k) {  // as a PNG, or null if there is nothing
    if (part[k].layer === blank) return null;
    const size = part[k].size, n = size * size * 4, raw = new Uint8Array(n), out = new ImageData(size, size), d = out.data;
    renderer.readRenderTargetPixels(part[k].layer, 0, 0, size, size, raw);
    let any = false;
    for (let i = 0; i < n; i += 4) { const a = raw[i + 3]; if (!a) continue; any = true; for (let j = 0; j < 3; j++) d[i + j] = Math.min(255, raw[i + j] * 255 / a); d[i + 3] = a; }
    if (!any) return null;
    const c = new OffscreenCanvas(size, size); c.getContext("2d").putImageData(out, 0, 0);
    return c.convertToBlob({ type: "image/png" });
  }
  self.flush = () => {
    clearTimeout(timer);
    const todo = [...dirty], on = base; dirty = new Set(); todo.forEach((k) => sending.add(k));
    if (todo.length) saving = saving.then(async () => {
      for (const k of todo) {
        try { version = await tell.save(k, await picture(k), on); seen.add(version); }
        catch (e) { dirty.add(k); tell.said(`The paint could not be saved. ${e.message}`); }
        sending.delete(k);
      }
    });
    return saving;
  };
  function forget() { for (const s of [...past, ...future]) Object.values(s).forEach((x) => give(x.layer)); past = []; future = []; stroke = null; drop(); }
  // now: {version, base, parts} of a head that has just been drawn.
  self.sync = async (now) => {
    const moved = now.base !== base, strange = !seen.has(now.version) && (moved || !dirty.size);
    if (moved || strange) {
      forget(); version = now.version; seen.add(version); base = now.base;
      for (const [k, p] of Object.entries(part)) if (strange || k === "face") { p.ready = false; p.asked = ""; }
    }
    latest = now;
    const on = worn(), undoable = new Set([...past, ...future].flatMap(Object.keys));
    for (const [k, p] of Object.entries(part)) {  // clothes that were taken off: they come back from the computer running headmorph
      if (on[k]) continue;
      p.told = 0; give(p.covered); p.covered = null; p.of = "";
      if (!undoable.has(k) && !dirty.has(k) && !sending.has(k)) { give(p.layer); delete part[k]; }
    }
    await fetchMissing(); tell.changed();
  };
  const fetchMissing = () => Promise.all(Object.keys(worn()).map(async (k) => {
    const p = part[k], now = latest, want = `${now?.base} ${now?.version}`;
    if (p.ready || !now || p.asked === want) return;
    p.asked = want;
    const there = now.parts.includes(k), blob = there ? await tell.load(k, now.base, now.version) : null;
    if (part[k] !== p || p.asked !== want || p.ready) return;
    p.asked = "";
    if (there && !blob) return;  // tried again when it is next needed
    p.ready = true;
    if (dirty.has(k)) return;
    give(p.layer); p.layer = blank; p.used = !!blob; p.map.value = blank.texture;
    if (!blob) return;
    const im = await createImageBitmap(blob, { premultiplyAlpha: "premultiply" });
    const t = new THREE.Texture(im); t.flipY = false; t.generateMipmaps = false; t.minFilter = THREE.LinearFilter; t.needsUpdate = true;
    p.layer = take(p.size); lay.uniforms.kind.value = -1; lay.uniforms.pixel.value = 0; lay.uniforms.under.value = t; draw(sheet, p.layer); t.dispose(); im.close();
    if (!p.shown) p.map.value = p.layer.texture;
  }));
  return self;
}
