// The switch between looking at the head and at the whole body. The body is always there below the head; this moves back to fit it all in.
import * as THREE from "three";

// tell: {button, orbit, camera, view, parts(): meshes, sides(): [left, right] taken by the panels, changed(), before()}
export function wholeBody(tell) {
  const self = { on: false }, { button, orbit, camera, view } = tell, NEAR = orbit.maxDistance;
  // Where to look and from how far. `at` is the middle of the head, `far` the usual distance to it.
  self.frame = (at, far) => {
    const box = new THREE.Box3();
    if (self.on) for (const m of tell.parts()) { m.geometry.computeBoundingBox(); box.union(m.geometry.boundingBox); }
    if (box.isEmpty()) return [at, far];
    const size = box.getSize(new THREE.Vector3()), { clientWidth: w, clientHeight: h } = view, [l, r] = tell.sides(), k = Math.tan(camera.fov * Math.PI / 360);
    const free = Math.max((w - l - r) / w, 0.3), tall = Math.max((h - 150) / h, 0.3);  // what the panels and buttons leave
    const away = Math.max(size.y / 2 / k / tall, size.x / 2 / k / (w / h) / free) + size.z / 2;
    return [box.getCenter(new THREE.Vector3()).add(new THREE.Vector3(0, -0.02 * size.y, 0)), Math.min(away, orbit.maxDistance)];
  };
  self.set = (on) => {
    self.on = on; button.setAttribute("aria-pressed", String(on));
    orbit.maxDistance = on ? 900 : NEAR; orbit.zoomToCursor = on;  // so the wheel goes to whatever is under the pointer, such as a sleeve
    tell.changed();
  };
  button.onclick = () => self.set(tell.before() || !self.on);
  return self;
}
