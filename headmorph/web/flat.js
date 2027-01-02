// The texture being painted, laid out flat, beside the head: the finished picture with the paint on it, and the lines of the model over it.
// Painting here puts the brush down at that place on the model, so the marks are the same and cross from one piece to the next.
import * as THREE from "three";

const LOOK = {
  vertexShader: "varying vec2 q; void main() { q = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }",
  fragmentShader: `varying vec2 q; uniform sampler2D skin, paint;
    void main() { vec3 c = texture2D(skin, q).rgb; c = mix(c * 12.92, pow(max(c, 1e-5), vec3(1. / 2.4)) * 1.055 - .055, step(.0031308, c));
      vec4 p = texture2D(paint, q); gl_FragColor = vec4(c * (1. - p.a) + p.rgb, 1.); }`,
};

// tell: {brush, parts(): meshes, still(), mark(place or null), changed(), save(blob, name), el}
export function flatView(renderer, tell) {
  const { brush, el } = tell, self = { on: false };
  const which = el("select", { className: "field" }), lines = el("input", { type: "checkbox", checked: true }), down = el("button", { className: "btn", textContent: "Download this picture" });
  which.setAttribute("aria-label", "Which texture to show");
  const shut = el("button", { className: "shut", textContent: "×" }), bar = el("div", { className: "title" }, el("h2", { textContent: "Texture layout" }), shut);
  const pane = el("canvas"), ring = el("i", { className: "ring", hidden: true }), hold = el("div", { className: "pane" }, pane, ring);
  const box = el("section", { className: "flat", hidden: true }, bar, el("div", { className: "row" }, which, el("label", { className: "row", title: "Show how the model is laid out on the picture" }, lines, el("span", {}, "Lines"))), hold,
    el("div", { className: "row" }, el("span", { className: "dim grow", textContent: "Paint here or on the model. Right-drag slides, scroll zooms." }), down));
  shut.setAttribute("aria-label", "Close"); box.setAttribute("aria-label", "Texture layout"); down.title = "Saves the lines too, while they are ticked";
  document.body.append(box);
  const ctx = pane.getContext("2d");

  const look = new THREE.ShaderMaterial({ ...LOOK, side: THREE.DoubleSide, depthTest: false, depthWrite: false, toneMapped: false, uniforms: { skin: { value: null }, paint: { value: null } } });
  const scene = new THREE.Scene(), quad = new THREE.Mesh(new THREE.PlaneGeometry(1, 1).translate(0.5, 0.5, 0), look), cam = new THREE.OrthographicCamera(0, 1, 0, 1, 0, 10);
  const pen = (color, opacity) => new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color, opacity, transparent: true, depthTest: false, depthWrite: false, toneMapped: false }));
  const dark = pen(0x000000, 0.45), light = pen(0xffffff, 0.6);
  dark.renderOrder = 1; light.renderOrder = 2; cam.position.z = 5;
  for (const m of [quad, dark, light]) { m.frustumCulled = false; scene.add(m); }

  let sheet = "", sign = "", wide = 1, at = { x: 0.5, y: 0.5, k: 0.01 }, fitted = "", pan = null, painting = false;
  const label = (k, all) => {
    if (k === "face") return "Face";
    if (k === "scalp") return "Top of the head";
    if (k === "neck") return "Neck";
    const same = all.filter((x) => x.startsWith("body_") && /skin/.test(x) === /skin/.test(k)), name = /skin/.test(k) ? "Skin of the body" : "Clothes";
    return same.length > 1 ? `${name} ${same.indexOf(k) + 1}` : name;
  };
  const meshes = () => tell.parts().filter((m) => m.userData.part === sheet);

  // ---- which bit of the model each place on the picture belongs to
  const known = new WeakMap(), BINS = 64;
  function layout(m) {  // the corners of every triangle on the picture, the lines between them, and a grid to look them up in
    const g = m.geometry;
    if (known.has(g)) return known.get(g);
    const ids = g.index.array, uv = g.attributes.uv.array, n = ids.length / 3, q = new Float32Array(n * 6), bins = Array.from({ length: BINS * BINS }, () => []), edges = [], had = new Set();
    for (let t = 0; t < n; t++) {
      const c = [0, 1, 2].map((i) => ids[t * 3 + i]), off = [0, 1].map((j) => Math.floor((uv[c[0] * 2 + j] + uv[c[1] * 2 + j] + uv[c[2] * 2 + j]) / 3));
      c.forEach((v, i) => { q[t * 6 + i * 2] = uv[v * 2] - off[0]; q[t * 6 + i * 2 + 1] = uv[v * 2 + 1] - off[1]; });
      for (let i = 0; i < 3; i++) {
        const a = c[i], b = c[(i + 1) % 3], key = Math.min(a, b) * 1e6 + Math.max(a, b);
        if (had.has(key)) continue;
        had.add(key); edges.push(q[t * 6 + i * 2], q[t * 6 + i * 2 + 1], 0, q[t * 6 + (i + 1) % 3 * 2], q[t * 6 + (i + 1) % 3 * 2 + 1], 0);
      }
      const bin = (j, f) => Math.max(0, Math.min(BINS - 1, Math.floor(f(q[t * 6 + j], q[t * 6 + 2 + j], q[t * 6 + 4 + j]) * BINS)));
      for (let y = bin(1, Math.min); y <= bin(1, Math.max); y++) for (let x = bin(0, Math.min); x <= bin(0, Math.max); x++) bins[y * BINS + x].push(t);
    }
    const got = { q, bins, edges }; known.set(g, got);
    return got;
  }
  function find(u, v) {  // the place on the model there, like one the pointer touches
    if (!(u >= 0 && v >= 0 && u < 1 && v < 1)) return null;
    for (const m of meshes()) {
      const { q, bins } = layout(m), g = m.geometry;
      for (const t of bins[Math.floor(v * BINS) * BINS + Math.floor(u * BINS)]) {
        const [ax, ay, bx, by, cx, cy] = q.subarray(t * 6, t * 6 + 6), area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
        if (Math.abs(area) < 1e-12) continue;
        const a = ((bx - u) * (cy - v) - (cx - u) * (by - v)) / area, b = ((cx - u) * (ay - v) - (ax - u) * (cy - v)) / area, c = 1 - a - b;
        if (Math.min(a, b, c) < -1e-4) continue;
        const mix = (k) => { const p = new THREE.Vector3(), x = new THREE.Vector3(); [a, b, c].forEach((w, i) => p.addScaledVector(x.fromBufferAttribute(g.attributes[k], g.index.array[t * 3 + i]), w)); return p; };
        return { at: mix("position"), n: mix("normal").normalize(), part: sheet, uv: new THREE.Vector2(u, v), mesh: m, tri: t };
      }
    }
    return null;
  }
  function across(hit) {  // the brush's size here, in pixels: how large a centimetre is on the picture
    const t = hit.tri, ids = hit.mesh.geometry.index.array, [A, B, C] = [0, 1, 2].map((i) => new THREE.Vector3().fromBufferAttribute(hit.mesh.geometry.attributes.position, ids[t * 3 + i]));
    const [ax, ay, bx, by, cx, cy] = layout(hit.mesh).q.subarray(t * 6, t * 6 + 6), real = B.sub(A).cross(C.sub(A)).length();
    return brush.size * Math.sqrt(Math.abs((bx - ax) * (cy - ay) - (cx - ax) * (by - ay)) * wide / Math.max(real, 1e-9)) / at.k;
  }

  // ---- drawing it
  function fit() {  // the part of the picture that is in use
    let lo = [1, 1], hi = [0, 0];
    for (const m of meshes()) { const { q } = layout(m); for (let i = 0; i < q.length; i++) { lo[i % 2] = Math.min(lo[i % 2], q[i]); hi[i % 2] = Math.max(hi[i % 2], q[i]); } }
    lo = lo.map((v) => Math.max(0, v)); hi = hi.map((v) => Math.min(1, v));
    at = { x: (lo[0] + hi[0]) / 2 * wide, y: (lo[1] + hi[1]) / 2, k: 1.06 * Math.max((hi[0] - lo[0]) * wide / hold.clientWidth, (hi[1] - lo[1]) / hold.clientHeight) };
  }
  function prepare() {  // false if there is nothing to show yet
    const names = [...new Set(tell.parts().map((m) => m.userData.part))].filter((k) => brush.map(k)), order = (k) => ["face", "scalp", "neck"].indexOf(k) + 1 || 9;
    names.sort((a, b) => order(a) - order(b));
    if (!names.length) return false;
    if (!names.includes(sheet)) sheet = names.find((k) => k.startsWith("body_") && sheet.startsWith("body_")) || (tell.whole() && names.find((k) => k.startsWith("body_"))) || names[0];
    const list = names.join();
    if (which.dataset.list !== list) { which.dataset.list = list; which.replaceChildren(...names.map((k) => new Option(label(k, names), k))); }
    which.value = sheet;
    const ms = meshes(), skin = ms[0].material.map, image = skin?.image;
    if (!image?.width) return false;
    wide = image.width / image.height; look.uniforms.skin.value = skin; look.uniforms.paint.value = brush.map(sheet);
    for (const m of [quad, dark, light]) m.scale.x = wide;
    const now = ms.map((m) => m.geometry.uuid).join();
    if (now !== sign) {
      sign = now;
      const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(ms.flatMap((m) => layout(m).edges), 3));
      dark.geometry.dispose(); dark.geometry = light.geometry = g;
    }
    if (fitted !== sheet) { fitted = sheet; fit(); }
    dark.visible = light.visible = lines.checked;
    return true;
  }
  // Uses a corner of the large view before the head is drawn there, and copies it over.
  self.draw = () => {
    box.hidden = !self.on || !brush.on;
    if (box.hidden || !prepare()) return;
    const ratio = renderer.getPixelRatio(), full = renderer.getSize(new THREE.Vector2()), w = Math.min(hold.clientWidth, full.x), h = Math.min(hold.clientHeight, full.y), W = Math.floor(w * ratio), H = Math.floor(h * ratio);
    if (!W || !H) return;
    if (pane.width !== W || pane.height !== H) { pane.width = W; pane.height = H; }
    Object.assign(cam, { left: at.x - w / 2 * at.k, right: at.x + w / 2 * at.k, top: at.y - h / 2 * at.k, bottom: at.y + h / 2 * at.k }); cam.updateProjectionMatrix();
    dark.position.set(at.k, at.k, 0);
    renderer.setViewport(0, 0, w, h); renderer.setScissor(0, 0, w, h); renderer.setScissorTest(true); renderer.setClearColor(0x4b5054, 1);
    renderer.render(scene, cam);
    renderer.setScissorTest(false); renderer.setViewport(0, 0, full.x, full.y); renderer.setClearColor(0x000000, 0);
    ctx.drawImage(renderer.domElement, 0, renderer.domElement.height - H, W, H, 0, 0, W, H);
  };
  down.onclick = async () => {
    if (!prepare()) return;
    const most = sheet.startsWith("body_") ? 2048 : 1024, W = Math.round(most * Math.min(wide, 1)), H = Math.round(most / Math.max(wide, 1)), t = new THREE.WebGLRenderTarget(W, H, { depthBuffer: false });
    Object.assign(cam, { left: 0, right: wide, top: 1, bottom: 0 }); cam.updateProjectionMatrix(); dark.position.set(wide / W, 1 / H, 0);
    renderer.setRenderTarget(t); renderer.render(scene, cam);
    const raw = new Uint8Array(W * H * 4); renderer.readRenderTargetPixels(t, 0, 0, W, H, raw); renderer.setRenderTarget(null); t.dispose();
    const c = new OffscreenCanvas(W, H); c.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(raw.buffer), W, H), 0, 0);
    tell.save(await c.convertToBlob({ type: "image/png" }), `${which.selectedOptions[0].text.toLowerCase().replaceAll(" ", "_")}_${lines.checked ? "layout" : "texture"}.png`);
  };

  // ---- the pointer
  const where = (e) => { const r = hold.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  const under = (x, y) => find((at.x + (x - hold.clientWidth / 2) * at.k) / wide, at.y + (y - hold.clientHeight / 2) * at.k);
  function showRing(hit) {
    ring.hidden = !hit || brush.tool === "picture";
    if (ring.hidden) return;
    const r = Math.max(across(hit), 2), x = (hit.uv.x - Math.floor(hit.uv.x)) * wide, y = hit.uv.y - Math.floor(hit.uv.y);
    Object.assign(ring.style, { width: `${2 * r}px`, height: `${2 * r}px`, transform: `translate(${(x - at.x) / at.k + hold.clientWidth / 2 - r}px,${(y - at.y) / at.k + hold.clientHeight / 2 - r}px)` });
  }
  self.point = (hit) => {  // where the brush is on the model
    if (!self.on || box.hidden) return;
    if (brush.busy && hit?.part && hit.part !== sheet && brush.map(hit.part)) { sheet = hit.part; prepare(); }
    showRing(hit?.part === sheet ? hit : null);
  };
  hold.onpointerdown = (e) => {
    e.preventDefault(); document.activeElement?.blur?.(); hold.setPointerCapture(e.pointerId);
    const [x, y] = where(e);
    if (e.button === 0) { tell.still(); painting = brush.down(x, y, under); }
    if (!painting) pan = [x, y];
  };
  hold.onpointermove = (e) => {
    const [x, y] = where(e);
    if (pan) { at.x -= (x - pan[0]) * at.k; at.y -= (y - pan[1]) * at.k; pan = [x, y]; return; }
    for (const p of painting ? (e.getCoalescedEvents?.() || [e]).slice(-6) : [e]) brush.move(...where(p), under);
    const hit = under(x, y);
    hold.style.cursor = hit ? "crosshair" : ""; showRing(hit); tell.mark(hit);
  };
  hold.onpointerup = hold.onpointercancel = () => { if (painting) brush.up(); painting = false; pan = null; };
  hold.onpointerleave = () => { if (painting) return; ring.hidden = true; tell.mark(null); brush.leave(); };
  hold.oncontextmenu = (e) => e.preventDefault();
  hold.addEventListener("wheel", (e) => {
    e.preventDefault();
    const [x, y] = where(e), dx = x - hold.clientWidth / 2, dy = y - hold.clientHeight / 2, k = Math.min(0.02, Math.max(0.00005, at.k * Math.exp(e.deltaY * 0.001)));
    at.x += dx * (at.k - k); at.y += dy * (at.k - k); at.k = k; ring.hidden = true;
  }, { passive: false });

  which.onchange = () => { sheet = which.value; };
  self.set = (on) => { self.on = on; if (on) fitted = ""; tell.changed(); };
  shut.onclick = () => self.set(false);
  bar.onpointerdown = (e) => {  // drag it about by its title
    if (e.target === shut) return;
    const r = box.getBoundingClientRect(), dx = e.clientX - r.left, dy = e.clientY - r.top; bar.setPointerCapture(e.pointerId);
    bar.onpointermove = (m) => Object.assign(box.style, { left: `${Math.max(0, Math.min(innerWidth - r.width, m.clientX - dx))}px`, top: `${Math.max(0, Math.min(innerHeight - 60, m.clientY - dy))}px`, bottom: "auto" });
  };
  bar.onpointerup = bar.onpointercancel = () => (bar.onpointermove = null);
  return self;
}
