// Shaping the head by dragging on it. The head bends with the exact movement each slider causes, sent by the computer running headmorph.
import * as THREE from "three";

const V = (a) => new THREE.Vector3(...a);
const SOLID = ["face", "scalp", "hair", "eye", "mouth"];  // what can be taken hold of
const SIDEWAYS = 50;  // degrees from straight ahead at which the side's own places take over

// tell: {view, eye(), head: Group, place(): Matrix4 or null, values(): {slider: value}, set(slider, value), words: {slider: [label, minus, plus]}, load(names, mark), changed(), done(), said(text), extreme()}
export function sculptor(tell) {
  const dots = tell.view.querySelector("#grips"), card = Object.assign(document.createElement("div"), { className: "card", hidden: true });
  tell.view.append(card);
  let grips = [], mark = null, built = {}, fields = new Map(), asked = new Set(), bent = "", hot = null, held = null, side = false, lastEye = "", still = 0, small = false, glowing = null, glow = [];
  const self = { on: true };
  const parts = () => tell.head.children.filter((m) => m.name !== "glow");
  const onScreen = (p) => { const q = p.clone().project(tell.eye()); return [(q.x + 1) / 2 * tell.view.clientWidth, (1 - q.y) / 2 * tell.view.clientHeight]; };
  const from = () => new THREE.Vector3().setFromMatrixPosition(tell.eye().matrixWorld);
  const list = (g) => Object.entries(side ? g.side : g.front);

  // ---- a head that has just been drawn
  self.show = (data, sliders) => {
    mark = data.mark; built = sliders; bent = ""; glow = []; glowing = null;
    // The old movements nearly fit, so they do until the new ones are here.
    const sizes = parts().map((m) => m.geometry.attributes.position.array.length);
    for (const [k, f] of fields) if (f.length !== sizes.length || f.some((a, i) => a && a.length !== sizes[i])) fields.delete(k);
    const again = [...new Set([...(held ? held.pull.map(([k]) => k) : []), ...Object.keys(differ())])];
    asked.clear();
    if (again.length) self.need(again);
    const was = hot && grips.indexOf(hot), name = hot?.name;
    dots.replaceChildren();
    grips = data.handles.map((g) => {
      const dot = document.createElement("i"); dots.append(dot);
      return { ...g, dot, at: V(g.at), front: Object.fromEntries(Object.entries(g.front).map(([k, v]) => [k, V(v)])), side: Object.fromEntries(Object.entries(g.side).map(([k, v]) => [k, V(v)])) };
    });
    settle(); lastEye = "";
    hot = was !== null && grips[was]?.name === name ? grips[was] : null;
    if (held) { if (hot) held.grip = hot; else held = null; }
    if (hot) light(list(hot).map(([k]) => k));
  };
  // Tie each place to the nearest point of the surface, so it stays there whatever the camera or the head does.
  function settle() {
    const meshes = parts().filter((m) => SOLID.includes(m.name)), q = new THREE.Vector3(), ray = new THREE.Raycaster();
    for (const g of grips) {
      let best = Infinity;
      for (const m of meshes) {
        if (m.name === "hair" && !/head/.test(g.name)) continue;
        const a = m.geometry.attributes.position.array;
        for (let i = 0; i < a.length; i += 3) { const d = (a[i] - g.at.x) ** 2 + (a[i + 1] - g.at.y) ** 2 + (a[i + 2] - g.at.z) ** 2; if (d < best) { best = d; g.mesh = m; g.i = i; } }
      }
      if (!g.mesh) { g.n = V([0, 0, 1]); continue; }
      g.n = q.fromArray(g.mesh.geometry.attributes.normal.array, g.i).clone().normalize();
      ray.set(g.at.clone().addScaledVector(g.n, 2), g.n.clone().negate()); ray.far = 4;
      const hit = ray.intersectObjects(meshes.filter((m) => m.name !== "hair" || /head/.test(g.name)), false).sort((a, b) => Math.abs(a.distance - 2) - Math.abs(b.distance - 2))[0];
      if (hit && Math.abs(hit.distance - 2) < 1.2) g.at.copy(hit.point);
      g.rest = q.fromArray(g.mesh.geometry.attributes.position.array, g.i).clone();
    }
  }

  // ---- movement
  function differ() {
    const now = tell.values(), out = {};
    for (const k of new Set([...Object.keys(now), ...Object.keys(built)])) { const d = (now[k] || 0) - (built[k] || 0); if (Math.abs(d) > 1e-4) out[k] = d; }
    return out;
  }
  self.need = async (names) => {
    const want = names.filter((k) => tell.words[k] && !asked.has(k));
    if (!want.length || !mark) return;
    want.forEach((k) => asked.add(k));
    const on = mark, got = await tell.load(want, on).catch(() => null);
    if (on !== mark) return;
    if (!got) { want.forEach((k) => asked.delete(k)); return; }
    for (const [k, list] of Object.entries(got.moves)) fields.set(k, list.map((s) => s && Float32Array.from(new Int16Array(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer), (x) => x * got.scale)));
    bent = ""; if (glowing) { const g = glowing; glowing = null; light(g); }
  };
  // Shading for a bent surface: how much its own facets turned, added to the normals it came with.
  function shade(m, rest, moved) {
    const u = m.userData, a = m.geometry.attributes.position.array, t = m.geometry.index.array, n = m.geometry.attributes.normal;
    u.normals ??= n.array.slice();
    if (!moved) { n.array.set(u.normals); n.needsUpdate = true; return; }
    if (!u.weld) {
      const seen = new Map(); u.weld = new Uint32Array(rest.length / 3);
      for (let i = 0; i < rest.length; i += 3) { const k = `${Math.round(rest[i] * 500)},${Math.round(rest[i + 1] * 500)},${Math.round(rest[i + 2] * 500)}`; if (!seen.has(k)) seen.set(k, seen.size); u.weld[i / 3] = seen.get(k); }
      u.welds = seen.size; u.facets = facets(rest, t, u.weld, u.welds);
    }
    const f = facets(a, t, u.weld, u.welds), o = n.array, b = u.normals;
    for (let i = 0; i < o.length; i += 3) {
      const w = u.weld[i / 3] * 3, x = b[i] + f[w] - u.facets[w], y = b[i + 1] + f[w + 1] - u.facets[w + 1], z = b[i + 2] + f[w + 2] - u.facets[w + 2], l = Math.hypot(x, y, z) || 1;
      o[i] = x / l; o[i + 1] = y / l; o[i + 2] = z / l;
    }
    n.needsUpdate = true;
  }
  function facets(a, t, weld, count) {
    const out = new Float32Array(count * 3);
    for (let i = 0; i < t.length; i += 3) {
      const p = t[i] * 3, q = t[i + 1] * 3, r = t[i + 2] * 3, ux = a[q] - a[p], uy = a[q + 1] - a[p + 1], uz = a[q + 2] - a[p + 2], vx = a[r] - a[p], vy = a[r + 1] - a[p + 1], vz = a[r + 2] - a[p + 2];
      const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
      for (const k of [t[i], t[i + 1], t[i + 2]]) { const w = weld[k] * 3; out[w] += x; out[w + 1] += y; out[w + 2] += z; }
    }
    for (let i = 0; i < out.length; i += 3) { const l = Math.hypot(out[i], out[i + 1], out[i + 2]) || 1; out[i] /= l; out[i + 1] /= l; out[i + 2] /= l; }
    return out;
  }
  function bend() {
    const d = Object.entries(differ()).filter(([k]) => fields.has(k)), sign = JSON.stringify(d);
    if (sign === bent) return;
    const idle = bent === "" && !d.length; bent = sign;
    if (idle) return;
    parts().forEach((m, j) => {
      const p = m.geometry.attributes.position, a = p.array, use = d.map(([k, v]) => [fields.get(k)[j], v]).filter(([f]) => f);
      const r = (m.userData.rest ??= a.slice());
      a.set(r);
      for (const [f, v] of use) for (let i = 0; i < a.length; i++) a[i] += f[i] * v;
      p.needsUpdate = true;
      if (["face", "scalp"].includes(m.name)) shade(m, r, use.length > 0);
      m.geometry.boundingSphere = null;
    });
  }

  // ---- a soft light on what would move
  function light(names) {
    const key = names && names.join();
    if (key === (glowing && glowing.join())) return;
    for (const g of glow) tell.head.remove(g);
    glow = []; glowing = names;
    if (!names) return;
    const all = names.map((k) => fields.get(k)).filter(Boolean);
    if (!all.length) return;
    parts().forEach((m, j) => {
      if (!["face", "scalp"].includes(m.name)) return;
      const n = m.geometry.attributes.position.count, much = new Float32Array(n);
      for (const f of all) {
        if (!f[j]) continue;
        let most = 1e-6; const one = new Float32Array(n);
        for (let i = 0; i < n; i++) { one[i] = Math.hypot(f[j][3 * i], f[j][3 * i + 1], f[j][3 * i + 2]); most = Math.max(most, one[i]); }
        for (let i = 0; i < n; i++) much[i] = Math.max(much[i], one[i] / most);
      }
      const c = new Float32Array(n * 4);
      for (let i = 0; i < n; i++) { c[4 * i] = 0.35; c[4 * i + 1] = 0.75; c[4 * i + 2] = 1; c[4 * i + 3] = 0.42 * Math.max(0, (much[i] - 0.25) / 0.75) ** 1.3; }
      m.geometry.setAttribute("color", new THREE.BufferAttribute(c, 4));
      const o = new THREE.Mesh(m.geometry, new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 }));
      o.name = "glow"; o.renderOrder = 3; o.raycast = () => {};
      if (m.morphTargetInfluences) o.morphTargetInfluences = m.morphTargetInfluences;
      glow.push(o); tell.head.add(o);
    });
  }
  self.light = (names) => { if (held || hot) return; if (names) self.need(names); light(names); };

  // ---- every frame
  self.frame = (t) => {
    bend();
    const eye = tell.eye(), at = from(), now = eye.matrixWorld.elements.map((x) => x.toFixed(3)).join() + eye.projectionMatrix.elements[0];
    if (now !== lastEye) { lastEye = now; still = t; }
    const P = tell.place(), look = P ? at.clone().applyMatrix4(P.clone().invert()) : at;
    const round = Math.abs(Math.atan2(look.x, look.z + 4)) * 180 / Math.PI, profile = round > SIDEWAYS && round < 115;  // the middle line is then the edge of the face
    if (!held) side = round > SIDEWAYS;
    const check = still && t - still > 120;  // once the camera rests, look for places hidden behind a nose or an ear
    const walls = check && parts().filter((m) => SOLID.includes(m.name) && !(m.name === "hair")), ray = check && new THREE.Raycaster();
    const close = tell.view.clientHeight * eye.projectionMatrix.elements[5] / 2 / at.distanceTo(P ? new THREE.Vector3().setFromMatrixPosition(P) : new THREE.Vector3());  // pixels to a cm
    small = close < 7;  // the whole body is in view, too far away to take hold of a nose
    for (const g of grips) {
      g.now = g.at.clone();
      if (g.mesh && bent && bent !== "[]") g.now.sub(g.rest).add(new THREE.Vector3().fromArray(g.mesh.geometry.attributes.position.array, g.i));
      const way = at.clone().sub(g.now), far = way.length(); way.divideScalar(far);
      if (check) { ray.set(g.now.clone().addScaledVector(g.n, 0.2), way); ray.far = far; g.hidden = !(profile && g.middle) && ray.intersectObjects(walls, false).some((h) => h.distance > 0.3); } else if (still === t) g.hidden = false;
      // Only what can be done from here: a drag can't push something straight away from you.
      g.live = list(g).filter(([, v]) => v.length() > 0.01 && Math.sqrt(Math.max(0, 1 - (v.dot(way) / v.length()) ** 2)) > 0.45);
      g.seen = g.live.length > 0 && !g.hidden && g.n.dot(way) > (profile && g.middle ? -1 : /ear/.test(g.name) ? -0.5 : /head|Ear|Jaw/.test(g.name) ? -0.25 : 0.08);
      const [x, y] = onScreen(g.now); g.x = x; g.y = y;
      g.dot.style.transform = `translate(${x}px,${y}px)`; g.dot.className = `${g.seen && self.on && !small && !(g.name === "Eye" && close < 40) ? "on" : ""} ${g === hot ? "hot" : ""}`;
    }
    if (check) still = 0;
    if (hot) explain();
  };
  const arrow = (k, v) => {  // which way on the screen this slider carries the place
    const [x0, y0] = onScreen(hot.now), [x1, y1] = onScreen(hot.now.clone().addScaledVector(v, 0.1));
    return Math.abs(x1 - x0) > Math.abs(y1 - y0) ? (x1 > x0 ? ["←", "→"] : ["→", "←"]) : (y1 < y0 ? ["↓", "↑"] : ["↑", "↓"]);
  };
  let said = "";
  function explain() {
    const rows = (held ? held.live : hot.live).map(([k, v]) => { const [label, minus, plus] = tell.words[k], [a, b] = held ? held.arrows[k] : arrow(k, v); return [label, `${a} ${minus}`, `${b} ${plus}`, Math.round((tell.values()[k] || 0) * 100)]; });
    const sign = hot.name + JSON.stringify(rows);
    if (sign !== said) {
      said = sign;
      card.replaceChildren(Object.assign(document.createElement("b"), { textContent: hot.name }), ...rows.map(([label, a, b, v]) => {
        const r = document.createElement("div"), one = (tag, text) => Object.assign(document.createElement(tag), { textContent: text });
        const first = /[←↑]/.test(a) ? [a, b] : [b, a];
        r.append(one("span", label), one("em", `${v}%`), ...first.map((t) => one("small", t))); return r;
      }));
    }
    card.hidden = false;
    const w = card.offsetWidth, h = card.offsetHeight, css = getComputedStyle(document.documentElement), edge = tell.view.clientWidth - (parseFloat(css.getPropertyValue("--r")) || 0);
    const left = hot.x + 26 + w > edge ? hot.x - 26 - w : hot.x + 26;
    card.style.transform = `translate(${Math.round(Math.max(4, left))}px,${Math.round(Math.min(tell.view.clientHeight - h - 4, Math.max(4, hot.y - h / 2)))}px)`;
  }

  // ---- the pointer
  const ray = new THREE.Raycaster();
  function pick(x, y, reach) {  // the place under the pointer: a dot, or else whatever part of the face it is on
    let best = null, d = reach;
    for (const g of grips) if (g.seen) { const k = Math.hypot(g.x - x, g.y - y); if (k < d) { d = k; best = g; } }
    if (best) return best;
    ray.setFromCamera(new THREE.Vector2(x / tell.view.clientWidth * 2 - 1, 1 - y / tell.view.clientHeight * 2), tell.eye());
    const hit = ray.intersectObjects(parts().filter((m) => m.visible), false)[0];
    if (!hit || !["face", "eye", "mouth", "scalp"].includes(hit.object.name)) return null;
    d = 2;
    for (const g of grips) if (g.seen) { const k = g.now.distanceTo(hit.point) / g.reach; if (k < d) { d = k; best = g; } }
    return best;
  }
  function take(g) {
    if (g === hot) return;
    hot = g; said = "";
    if (!g) { card.hidden = true; light(null); return; }
    const names = list(g).map(([k]) => k);
    self.need(names); light(names);
  }
  self.hover = (x, y) => { take(self.on && !small ? pick(x, y, 12) : null); return !!hot; };
  self.leave = () => { if (!held) take(null); };
  self.down = (x, y, touch) => {
    if (!self.on || small) return false;
    take(pick(x, y, touch ? 26 : 12));
    if (!hot) return false;
    const now = tell.values();
    held = { grip: hot, x, y, live: hot.live, arrows: Object.fromEntries(hot.live.map(([k, v]) => [k, arrow(k, v)])), start: Object.fromEntries(hot.live.map(([k]) => [k, now[k] || 0])) };
    const [x0, y0] = onScreen(hot.now);  // how far each slider carries this place across the screen
    held.pull = hot.live.map(([k, v]) => { const [x1, y1] = onScreen(hot.now.clone().addScaledVector(v, 0.1)); return [k, (x1 - x0) * 10, (y1 - y0) * 10]; });
    dots.classList.add("held");
    return true;
  };
  self.move = (x, y) => {
    // The smallest slider changes that bring the place under the pointer.
    const P = held.pull, dx = x - held.x, dy = y - held.y, soft = 0.02 * Math.max(...P.map(([, a, b]) => a * a + b * b)) + 1e-6;
    const a = P.map(([, x, y], i) => P.map(([, u, v], j) => x * u + y * v + (i === j ? soft : 0))), b = P.map(([, x, y]) => x * dx + y * dy);
    const s = P.length === 1 ? [b[0] / a[0][0]] : (() => { const D = a[0][0] * a[1][1] - a[0][1] * a[1][0]; return [(b[0] * a[1][1] - a[0][1] * b[1]) / D, (a[0][0] * b[1] - b[0] * a[1][0]) / D]; })();
    let over = false;
    P.forEach(([k], i) => {  // always within the usual range, unless a slider has already taken it further
      const v0 = held.start[k], v = v0 + s[i], c = Math.max(Math.min(-1, v0), Math.min(Math.max(1, v0), v));
      if (Math.abs(v - c) > 0.25) over = true;
      tell.set(k, Math.round(c * 100) / 100);
    });
    if (over) tell.said(tell.extreme() ? "That's as far as dragging goes. Use the sliders on the Shape tab to go further." : "That's as far as it goes. Tick “Crazy features” on the Shape tab and its sliders go much further.");
    tell.changed();
  };
  self.up = () => { if (!held) return; held = null; dots.classList.remove("held"); take(null); tell.done(); };
  Object.defineProperty(self, "busy", { get: () => !!held });
  return self;
}
