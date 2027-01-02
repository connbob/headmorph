// Makeup: whole looks in one click, then each kind with its style, colour and strength. It is part of the head's settings, unlike paint.
const ORDER = ["lips", "shadow", "liner", "blush", "brows", "contour", "highlight", "foundation"];
const START = { lips: 0.75, shadow: 0.65, liner: 0.9, blush: 0.5, brows: 0.6, contour: 0.5, highlight: 0.5, foundation: 0.5 };

// page: {el, icon, slider, syncers, refresh, openPhoto, hex2rgb, rgb2hex, all: {kinds, looks}, worn(): settings.makeup, wear(new settings.makeup), photos(): are there any}
export function makeupControls(parent, page) {
  const { el, all, hex2rgb, rgb2hex } = page, last = {};  // last: how each was when it was taken off
  let open = null;  // the kind whose own colour and strength are shown
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  const ordered = (worn) => Object.fromEntries(Object.entries(worn).sort(([a], [b]) => ORDER.indexOf(a) - ORDER.indexOf(b)).map(([k, w]) => [k, [w.style, w.colour && rgb2hex(w.colour), w.strength]]));
  const change = (worn, wait = 0) => { page.wear(worn); show(); page.refresh(wait); };
  const start = (k) => last[k] || { style: Object.keys(all.kinds[k].styles)[0], colour: k === "foundation" ? null : hex2rgb(all.kinds[k].colours[0]), strength: START[k] };
  const put = (k, part, wait) => { if (!page.worn()[k]) open = k; change({ ...page.worn(), [k]: { ...(page.worn()[k] || start(k)), ...part } }, wait); };
  const take = (k) => { const { [k]: off, ...rest } = page.worn(); last[k] = off; change(rest); };

  const looks = el("div", { className: "choices looks" }, ...Object.entries(all.looks).map(([name, look]) => {
    const b = el("button", { className: "btn", textContent: name }); b.onclick = () => { open = null; change(structuredClone(look)); }; b.look = look;
    return b;
  }));
  const none = el("button", { className: "btn", textContent: "Remove makeup" }); page.icon(none, "bin"); none.onclick = () => change({});

  const rows = el("div", { className: "stack" });
  const shows = ORDER.map((k) => {
    const { label, styles, colours } = all.kinds[k], on = el("input", { type: "checkbox" }), worn = () => page.worn()[k];
    on.onchange = () => (on.checked ? put(k, {}) : take(k));
    const style = el("select", { className: "field" }, ...Object.entries(styles).map(([v, t]) => new Option(t, v)));
    style.setAttribute("aria-label", `${label}, style`); style.onchange = () => put(k, { style: style.value });
    const dye = (h, wait) => put(k, { colour: hex2rgb(h) }, wait);
    const dyes = el("div", { className: "dyes" }, ...colours.map((c) => {
      const b = el("button", { title: `${label} ${c}` }); b.style.background = b.dataset.c = c; b.setAttribute("aria-label", b.title); b.onclick = () => dye(c);
      return b;
    }));
    const colour = el("input", { type: "color" }), hex = el("input", { className: "field hex", maxLength: 7, spellcheck: false, autocomplete: "off" });
    colour.setAttribute("aria-label", `${label}, colour`); hex.setAttribute("aria-label", `${label}, hex code`);
    colour.oninput = () => dye(colour.value, 120);
    hex.oninput = () => { const m = /^#?([0-9a-f]{6})$/i.exec(hex.value.trim()); hex.classList.toggle("wrong", !m); if (m) dye(`#${m[1].toLowerCase()}`, 120); };
    hex.onblur = () => show();
    const pick = el("button", { className: "btn", textContent: "From a photo" }); pick.onclick = () => page.openPhoto({ pick: label, done: (h) => dye(h) });
    const own = el("button", { className: "btn", textContent: "Match the skin" }); own.onclick = () => put(k, { colour: null });
    const more = el("div", { className: "stack" }, el("div", { className: "row" }, colour, hex, k === "foundation" ? own : pick));
    const strength = page.slider(more, "Strength", () => worn()?.strength ?? START[k], (v) => { if (worn()) page.wear({ ...page.worn(), [k]: { ...worn(), strength: v } }); mark(); }, 0, 1, 0.01, null, "%", (w = 90) => page.refresh(w));
    more.lastElementChild.querySelectorAll("input").forEach((i) => i.setAttribute("aria-label", `${label}, strength${i.type === "range" ? "" : ", typed"}`));
    const wider = el("button", { className: "btn" }); wider.onclick = () => { open = open === k ? null : k; show(); };
    const head = el("div", { className: "row" }, el("label", { className: "row" }, on, el("span", { textContent: label })), wider, style);
    const box = el("div", { className: "stack kind" }, head, dyes, more); box.dataset.kind = k;
    rows.append(box);
    return () => {
      const w = worn(), h = w?.colour && rgb2hex(w.colour);
      on.checked = !!w; style.hidden = wider.hidden = !w; more.hidden = !w || open !== k;
      wider.textContent = open === k ? "Less" : "More"; wider.title = `${label}: your own colour, and how strong it is`; wider.setAttribute("aria-expanded", String(open === k)); box.classList.toggle("on", !!w);
      for (const b of dyes.children) b.setAttribute("aria-pressed", String(b.dataset.c === h));
      own.setAttribute("aria-pressed", String(!!w && !w.colour)); pick.hidden = !page.photos() && !window.EyeDropper;
      if (!w) return;
      style.value = w.style; if (h) colour.value = h;
      if (document.activeElement !== hex) { hex.value = h || ""; hex.classList.remove("wrong"); }
      strength();
    };
  });
  const mark = () => {
    const now = ordered(page.worn());
    for (const b of looks.children) b.setAttribute("aria-pressed", String(same(now, ordered(b.look))));
    none.disabled = !Object.keys(page.worn()).length;
  };
  const show = () => { shows.forEach((f) => f()); mark(); };
  parent.append(looks, el("details", { className: "rows" }, el("summary", { textContent: "Choose each part yourself" }), rows), none, el("p", { className: "dim", textContent: "Makeup follows the face when you change its shape or the base head. Paint goes on top of it." }));
  page.syncers.push(show); show();
}
