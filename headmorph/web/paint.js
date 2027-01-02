// Painting straight onto the head. Each brush mark is drawn into the texture's own layout by distance in 3D, so it crosses seams cleanly.
import * as THREE from "three";

const SIZE = 1024, KEEP = 12, PARTS = ["face", "scalp"];
const KIND = { brush: 0, erase: 1, freckles: 2, scar: 3, picture: 4 };
const V = (...a) => new THREE.Vector3(...a);

const MARK = {
  vertexShader: `varying vec3 P, N; 
    void main() { P = position; N = normal; gl_Position = vec4(uv * 2. - 1., 0., 1.); }`,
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
  fragmentShader: `#define SIZE ${SIZE}.
    varying vec2 q; uniform sampler2D under, mark, covered; uniform int kind; uniform vec3 colour; uniform float strength, soft;
    void main() {
      vec4 u = texture2D(under, q); vec2 at = q;
      if (texture2D(covered, q).r < .5) {  // just past the edge of the layout, carry on what is beside it, so no line shows where two edges meet
        float best = 9.;
        for (int i = -3; i < 4; i++) for (int j = -3; j < 4; j++) { float d = length(vec2(i, j)); vec2 o = q + vec2(i, j) / SIZE; if (d < best && texture2D(covered, o).r > .5) { best = d; at = o; } }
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
  const target = () => new THREE.WebGLRenderTarget(SIZE, SIZE, { depthBuffer: false, generateMipmaps: false });
  const spare = [], take = () => spare.pop() || target(), give = (t) => { if (spare.length < 4) spare.push(t); else t.dispose(); };
  const two = () => [V(), V()];
  const mark = new THREE.ShaderMaterial({ ...MARK, ...bare, side: THREE.DoubleSide, blending: THREE.CustomBlending, blendEquation: THREE.MaxEquation, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor,
    uniforms: { a: { value: two() }, b: { value: two() }, n: { value: two() }, right: { value: two() }, up: { value: two() }, count: { value: 1 }, kind: { value: 0 }, r: { value: 1 }, tall: { value: 1 }, picture: { value: null } } });
  const lay = new THREE.ShaderMaterial({ ...LAY, ...bare, blending: THREE.NoBlending,
    uniforms: { under: { value: null }, mark: { value: null }, covered: { value: null }, kind: { value: -1 }, colour: { value: V() }, strength: { value: 1 }, soft: { value: 0.5 } } });
  const flat = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1), sheet = new THREE.Scene(), cloth = new THREE.Scene();
  sheet.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), lay)); sheet.children[0].frustumCulled = false;

  const part = Object.fromEntries(PARTS.map((k) => [k, { layer: target(), shown: null, mark: null, covered: target(), of: null, map: { value: null }, used: false }]));
  let past = [], future = [], version = null, base = null, seen = new Set(), dirty = new Set(), timer, saving = Promise.resolve(), stroke = null, hovering = false;
  const wipe = (t) => { renderer.setRenderTarget(t); renderer.clear(); renderer.setRenderTarget(null); };
  for (const k of PARTS) { wipe(part[k].layer); part[k].map.value = part[k].layer.texture; }
  const draw = (scene, t) => { const auto = renderer.autoClear; renderer.autoClear = false; renderer.setRenderTarget(t); renderer.render(scene, flat); renderer.setRenderTarget(null); renderer.autoClear = auto; };
  const meshes = () => tell.parts().filter((m) => part[m.userData.part]);

  const self = {
    tool: "brush", size: 0.5, strength: 0.8, soft: 0.5, colour: [0.7, 0.1, 0.15], turn: 0, mirror: false, picture: null, tall: 1, plainMirror: false, on: false,
    get canUndo() { return past.length > 0; }, get canRedo() { return future.length > 0; }, get any() { return PARTS.some((k) => part[k].used); },
  };

  // Show the paint on a mesh that has just been made.
  self.dress = (material, name) => {
    if (!part[name]) return;
    material.onBeforeCompile = (s) => {
      s.uniforms.paintMap = part[name].map;
      s.fragmentShader = s.fragmentShader.replace("#include <common>", `#include <common>
        uniform sampler2D paintMap;
        vec3 seenAs(vec3 c) { return mix(c * 12.92, pow(max(c, 1e-5), vec3(1. / 2.4)) * 1.055 - .055, step(.0031308, c)); }
        vec3 lightOf(vec3 c) { return mix(c / 12.92, pow((c + .055) / 1.055, vec3(2.4)), step(.04045, c)); }`)
        .replace("#include <map_fragment>", `#include <map_fragment>
        vec4 painted = texture2D(paintMap, vMapUv);
        diffuseColor.rgb = lightOf(seenAs(diffuseColor.rgb) * (1. - painted.a) + painted.rgb);`);
    };
    material.customProgramCacheKey = () => "painted";
  };

  // ---- where the pointer touches
  const ray = new THREE.Raycaster();
  function touch(x, y) {
    const { clientWidth: w, clientHeight: h } = tell.view;
    ray.setFromCamera(new THREE.Vector2(x / w * 2 - 1, 1 - y / h * 2), tell.eye());
    const hit = ray.intersectObjects(tell.parts().filter((m) => m.userData.part || ["body", "neck"].includes(m.name)), false)[0];
    if (!hit || !part[hit.object.userData.part]) return null;
    return { at: hit.point.clone(), n: (hit.normal || hit.face.normal).clone().normalize() };
  }
  const mirrored = () => { const P = tell.place(), flip = new THREE.Matrix4().makeScale(-1, 1, 1); return P ? P.clone().multiply(flip).multiply(P.clone().invert()) : flip; };
  const along = (v, m) => v.clone().transformDirection(m);
  self.ring = (x, y) => {  // how big the brush is on screen there
    const hit = touch(x, y);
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
    for (const m of meshes()) {
      const p = part[m.userData.part];
      p.mark ??= (() => { const t = take(); wipe(t); return t; })();
      const copy = new THREE.Mesh(m.geometry, mark); copy.frustumCulled = false; cloth.children.length = 0; cloth.children.push(copy);
      if (p.of !== m.geometry) { p.of = m.geometry; u.kind.value = -1; wipe(p.covered); draw(cloth, p.covered); u.kind.value = KIND[self.tool]; }
      draw(cloth, p.mark);
    }
    cloth.children.length = 0;
  }
  function show() {
    const u = lay.uniforms;
    u.kind.value = KIND[self.tool]; u.colour.value.set(...self.colour); u.strength.value = self.strength; u.soft.value = self.soft;
    for (const k of PARTS) {
      const p = part[k];
      if (!p.mark) continue;
      p.shown ??= take(); u.under.value = p.layer.texture; u.mark.value = p.mark.texture; u.covered.value = p.covered.texture;
      draw(sheet, p.shown); p.map.value = p.shown.texture;
    }
  }
  function drop() {  // forget the mark being made
    for (const k of PARTS) { const p = part[k]; if (p.mark) give(p.mark); if (p.shown) give(p.shown); p.mark = p.shown = null; p.map.value = p.layer.texture; }
    hovering = false;
  }
  function remember(step) { tell.made?.(); past.push(step); while (past.length > KEEP) Object.values(past.shift()).forEach((x) => give(x.layer)); future.forEach((s) => Object.values(s).forEach((x) => give(x.layer))); future = []; }
  function keep() {
    const near = self.size * (self.tool === "picture" ? Math.hypot(1, self.tall) : 1) + 1.5, M = mirrored(), spots = self.mirror ? [...stroke, ...stroke.map((p) => p.clone().applyMatrix4(M))] : stroke, step = {};
    for (const m of meshes()) {
      const k = m.userData.part, p = part[k], a = m.geometry.attributes.position, q = V();
      let on = false;
      for (let i = 0; i < a.count && !on; i++) { q.fromBufferAttribute(a, i); on = spots.some((s) => s.distanceToSquared(q) < near * near); }
      if (!on || !p.shown) continue;
      step[k] = { layer: p.layer, used: p.used };
      p.layer = p.shown; p.shown = null; p.used = true; touched(k);
    }
    if (Object.keys(step).length) remember(step);
    stroke = null; drop(); tell.changed();
  }
  const swap = (from, to) => {
    const step = from.pop(); if (!step) return;
    const back = {};
    for (const [k, x] of Object.entries(step)) { back[k] = { layer: part[k].layer, used: part[k].used }; Object.assign(part[k], x); touched(k); }
    to.push(back); drop(); tell.changed();
  };
  self.undo = () => swap(past, future);
  self.redo = () => swap(future, past);
  self.clear = () => {
    const step = {};
    for (const k of PARTS) if (part[k].used) { step[k] = { layer: part[k].layer, used: true }; part[k].layer = take(); wipe(part[k].layer); part[k].used = false; touched(k); }
    if (Object.keys(step).length) remember(step);
    drop(); tell.changed();
  };

  let last = null;
  self.down = (x, y) => {
    const hit = touch(x, y); if (!hit) return false;
    if (self.tool === "picture" && !self.picture) { tell.said("Choose a picture first."); return true; }
    drop(); stroke = [hit.at]; last = hit; stamp(hit, hit); show();
    return true;
  };
  self.move = (x, y) => {
    if (!stroke) {
      if (self.tool !== "picture" || !self.picture) return;
      const hit = touch(x, y); drop();  // a picture shows where it would go
      if (hit) { stamp(hit, hit); show(); hovering = true; }
      return;
    }
    const hit = touch(x, y); if (!hit) { last = null; return; }
    if (self.tool === "picture") { for (const k of PARTS) if (part[k].mark) wipe(part[k].mark); stroke = [hit.at]; stamp(hit, hit); show(); return; }
    const from = last && last.at.distanceTo(hit.at) < Math.max(3, self.size * 3) ? last : hit;
    stroke.push(hit.at); stamp(from, hit); last = hit; show();
  };
  self.up = () => { if (stroke) keep(); last = null; };
  self.leave = () => { if (hovering) drop(); };
  Object.defineProperty(self, "busy", { get: () => !!stroke });

  // ---- to and from the computer running headmorph
  function touched(k) { dirty.add(k); clearTimeout(timer); timer = setTimeout(self.flush, 600); }
  function picture(k) {  // as a PNG, or null if there is nothing
    const n = SIZE * SIZE * 4, raw = new Uint8Array(n), out = new ImageData(SIZE, SIZE), d = out.data;
    renderer.readRenderTargetPixels(part[k].layer, 0, 0, SIZE, SIZE, raw);
    let any = false;
    for (let i = 0; i < n; i += 4) { const a = raw[i + 3]; if (!a) continue; any = true; for (let j = 0; j < 3; j++) d[i + j] = Math.min(255, raw[i + j] * 255 / a); d[i + 3] = a; }
    if (!any) return null;
    const c = new OffscreenCanvas(SIZE, SIZE); c.getContext("2d").putImageData(out, 0, 0);
    return c.convertToBlob({ type: "image/png" });
  }
  self.flush = () => {
    clearTimeout(timer);
    const todo = [...dirty], on = base; dirty = new Set();
    if (todo.length) saving = saving.then(async () => {
      for (const k of todo) {
        try { version = await tell.save(k, await picture(k), on); seen.add(version); }
        catch (e) { dirty.add(k); tell.said(`The paint could not be saved. ${e.message}`); }
      }
    });
    return saving;
  };
  // now: {version, base, parts} of a head that has just been drawn.
  self.sync = async (now) => {
    const moved = now.base !== base;
    if (!moved && (seen.has(now.version) || dirty.size)) return;
    base = now.base; version = now.version; seen.add(version);
    for (const s of [...past, ...future]) Object.values(s).forEach((x) => give(x.layer));
    past = []; future = []; stroke = null; drop();
    await Promise.all(PARTS.map(async (k) => {
      const blob = now.parts.includes(k) ? await tell.load(k, now.base, now.version) : null, p = part[k];
      if (version !== now.version || base !== now.base || dirty.has(k)) return;
      p.used = !!blob; wipe(p.layer);
      if (!blob) return;
      const im = await createImageBitmap(blob, { premultiplyAlpha: "premultiply" });
      const t = new THREE.Texture(im); t.flipY = false; t.generateMipmaps = false; t.minFilter = THREE.LinearFilter; t.needsUpdate = true;
      lay.uniforms.kind.value = -1; lay.uniforms.under.value = t; draw(sheet, p.layer); t.dispose(); im.close();
    }));
    tell.changed();
  };
  return self;
}
