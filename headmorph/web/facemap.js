// The face on its own: its flat texture in a dialog with downloads, and a switch that hides everything else on the head.
const SKIN = ["face", "eye", "mouth", "scalp", "detail"], GOLD = "#f2b630";

// The lines of a mesh's flat layout: [inside ones, the edges of its pieces], each four numbers from 0 to 1.
function outline(geometry) {
  const uv = geometry.attributes.uv, index = geometry.index.array, sides = new Map();
  for (let i = 0; i < index.length; i += 3) {
    const p = [0, 1, 2].map((k) => [uv.getX(index[i + k]), uv.getY(index[i + k])]);
    const [dx, dy] = [0, 1].map((k) => Math.floor((p[0][k] + p[1][k] + p[2][k]) / 3));  // a few sit one whole picture along
    for (let k = 0; k < 3; k++) {
      const a = p[k], b = p[(k + 1) % 3], line = [a[0] - dx, a[1] - dy, b[0] - dx, b[1] - dy];
      const names = [line.slice(0, 2), line.slice(2)].map((q) => q.map((x) => Math.round(x * 8192)).join()).sort().join("|"), had = sides.get(names);
      if (had) had.n++; else sides.set(names, { line, n: 1 });
    }
  }
  const all = [...sides.values()];
  return [all.filter((s) => s.n > 1).map((s) => s.line), all.filter((s) => s.n === 1).map((s) => s.line)];
}

// tell: {parts(): meshes, changed(), ask(target, size): Promise of a response, save(blob, name), nameOf(response)}
export function facemap(tell) {
  const $ = (id) => document.getElementById(id), canvas = $("faceCanvas"), g = canvas.getContext("2d");
  let sheets = [], shown = "face", turn = 0, saving = false;
  const self = { only: false };

  self.sync = () => { for (const m of tell.parts()) m.visible = !self.only || SKIN.includes(m.name) || m.userData.part === "eyerims"; };
  self.set = (on) => { self.only = on; $("faceOnly").setAttribute("aria-pressed", String(on)); self.sync(); };
  $("faceOnly").onclick = () => { self.set(!self.only); tell.changed(); };

  const said = (text, bad = false) => { $("faceMsg").textContent = text; $("faceMsg").style.color = bad ? "var(--bad)" : ""; };
  function draw() {
    const s = sheets.find((x) => x.name === shown) || sheets[0];
    if (!s) return;
    canvas.width = canvas.height = s.size; g.drawImage(s.image, 0, 0, s.size, s.size);
    for (const b of $("faceSheets").children) b.setAttribute("aria-pressed", String(b.dataset.id === s.name));
    const mesh = $("faceLines").checked && tell.parts().find((m) => m.userData.part === s.name);
    if (!mesh) return;
    outline(mesh.geometry).forEach((lines, edge) => {
      const path = new Path2D(), k = s.size;
      for (const [a, b, c, d] of lines) { path.moveTo(a * k, b * k); path.lineTo(c * k, d * k); }
      for (const [colour, wide] of edge ? [["rgb(0 0 0 / .7)", 3.4], [GOLD, 1.7]] : [["rgb(255 255 255 / .38)", 0.7]]) { g.strokeStyle = colour; g.lineWidth = wide * k / 640; g.stroke(path); }
    });
  }
  async function load() {  // the head on the page is ready at 512, so that shows at once and the chosen size follows
    const mine = ++turn, size = +$("faceSize").value, note = (t) => saving || said(t);
    try {
      for (const s of sheets.length || size === 512 ? [size] : [512, size]) {
        note(sheets.length ? `Drawing it at ${s}` : "Drawing the texture");
        const got = (await (await tell.ask("face_look", s)).json()).sheets;
        await Promise.all(got.map(async (x) => { x.image = new Image(); x.image.src = x.picture; await x.image.decode(); }));
        if (mine !== turn || !$("faceDlg").open) return;
        sheets = got; if (!sheets.some((x) => x.name === shown)) shown = "face";
        $("faceSheets").hidden = sheets.length < 2; draw();
      }
      note("");
    } catch (e) { if (mine === turn) said(e.message, true); }
  }
  for (const b of $("faceSheets").children) b.onclick = () => { shown = b.dataset.id; draw(); };
  $("faceLines").onchange = draw; $("faceSize").onchange = () => { saving = false; load(); };
  const open = () => { $("exportDlg").close(); sheets = []; shown = "face"; saving = false; canvas.width = canvas.height = 64; $("faceSheets").hidden = true; $("faceDlg").showModal(); load(); };
  $("openFace").onclick = $("exportFace").onclick = open;
  for (const b of document.querySelectorAll("[data-face]")) b.onclick = async () => {
    const all = document.querySelectorAll("[data-face]");
    all.forEach((x) => (x.disabled = true)); saving = true; said("Saving");
    try { const r = await tell.ask(b.dataset.face, +$("faceSize").value), name = tell.nameOf(r); tell.save(await r.blob(), name); said(`Downloaded ${name}.`); } catch (e) { said(e.message, true); }
    all.forEach((x) => (x.disabled = false));
  };
  return self;
}
