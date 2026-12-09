/* Shared code for the CelLab pages: reading the real automaton files, a small engine
   for cell automata (the same rules as cellab/engine_cells.py, for the cases it covers),
   the painting palettes and the saved colour choices. */
(function () {
  const FILES = window.CELLAB_FILES || { automata: {}, experiments: {} };
  const PALETTES = window.PALETTES || [];
  const CL = {};
  window.CL = CL;

  /* ---------------- files ---------------- */
  /* edits made in the Editor page are kept in the browser and win over the files on disk */
  CL.edits = () => { try { return JSON.parse(localStorage.getItem("cellab.edits") || "{}"); } catch (_) { return {}; } };
  CL.saveEdit = (path, text) => { const e = CL.edits(); e[path] = text; localStorage.setItem("cellab.edits", JSON.stringify(e)); };
  CL.dropEdit = path => { const e = CL.edits(); delete e[path]; localStorage.setItem("cellab.edits", JSON.stringify(e)); };
  CL.original = path => FILES.automata[path];
  CL.automata = () => { const ed = CL.edits(); return Object.keys(FILES.automata).map(path => {
    const text = ed[path] !== undefined ? ed[path] : FILES.automata[path];
    let data = null; try { data = JSON.parse(text); } catch (_) {}
    return { path, data, text, edited: ed[path] !== undefined };
  }); };
  CL.experiments = () => Object.keys(FILES.experiments).map(path => {
    let data = null; try { data = JSON.parse(FILES.experiments[path]); } catch (_) {}
    return { path, data, text: FILES.experiments[path] };
  });
  CL.experimentFor = autPath => CL.experiments().find(e => e.data && e.data.automaton === autPath) || null;
  CL.current = () => localStorage.getItem("cellab.current") || "automata/forest_fire_stochastic.json";
  CL.setCurrent = p => localStorage.setItem("cellab.current", p);

  /* ---------------- colours ---------------- */
  const rgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
  const lum = h => { const c = rgb(h).map(v => { v /= 255; return v <= .03928 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4; }); return .2126 * c[0] + .7152 * c[1] + .0722 * c[2]; };
  const dist = (a, b) => { const p = rgb(a), q = rgb(b); return Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]); };
  const mix = (a, b, t) => "#" + rgb(a).map((v, i) => Math.round(v * (1 - t) + rgb(b)[i] * t).toString(16).padStart(2, "0")).join("");
  const sat = h => { const [r, g, b] = rgb(h); return Math.max(r, g, b) - Math.min(r, g, b); };
  Object.assign(CL, { rgb, lum, dist, mix, PALETTES });

  /* k colours as different from each other (and from the fixed ones) as possible, darkest first */
  CL.pickDistinct = function (colors, k, fixed = []) {
    if (k <= 0) return [];
    if (k >= colors.length) return colors.slice().sort((a, b) => lum(a) - lum(b));
    let best = null, score = -1;
    const go = (start, chosen) => {
      if (chosen.length === k) {
        const all = chosen.concat(fixed); let s = Infinity;
        for (let i = 0; i < all.length; i++) for (let j = i + 1; j < all.length; j++) s = Math.min(s, dist(all[i], all[j]));
        if (s > score) { score = s; best = chosen.slice(); }
        return;
      }
      for (let i = start; i < colors.length; i++) go(i + 1, [...chosen, colors[i]]);
    };
    go(0, []);
    return best.sort((a, b) => lum(a) - lum(b));
  };

  /* ---------------- colour choices (kept in the browser, apart from the automaton files) ---------------- */
  const hashName = s => [...s].reduce((h, c) => (h * 31 + c.charCodeAt(0)) >>> 0, 7);
  CL.savedChoices = () => { try { return JSON.parse(localStorage.getItem("cellab.choices") || "{}"); } catch (_) { return {}; } };
  CL.saveChoice = (name, choice) => { const all = CL.savedChoices(); all[name] = choice; localStorage.setItem("cellab.choices", JSON.stringify(all)); };
  CL.forgetChoice = name => { const all = CL.savedChoices(); delete all[name]; localStorage.setItem("cellab.choices", JSON.stringify(all)); };
  CL.autoPalette = name => PALETTES[hashName(name) % PALETTES.length].id;
  /* the choice in use: the saved one, else the one being edited this session, else automatic */
  CL.choiceFor = aut => {
    const saved = CL.savedChoices()[aut.name];
    if (saved) return { ...saved, locked: { ...(saved.locked || {}) }, saved: true };
    try { const draft = JSON.parse(sessionStorage.getItem("cellab.draft." + aut.name) || "null"); if (draft) return { ...draft, saved: false }; } catch (_) {}
    return { palette: CL.autoPalette(aut.name), locked: {}, saved: false, auto: true };
  };
  CL.keepDraft = (aut, choice) => sessionStorage.setItem("cellab.draft." + aut.name, JSON.stringify({ palette: choice.palette, locked: choice.locked || {} }));
  CL.painting = id => PALETTES.find(p => p.id === id) || PALETTES[0];
  CL.sourceColors = (aut, choice) => choice.palette === "file" ? aut.states.map(s => s.color) : CL.painting(choice.palette).colors;
  CL.colorsFor = (aut, choice) => {
    const names = aut.states.map(s => s.name), locked = choice.locked || {};
    if (choice.palette === "file") return aut.states.map(s => locked[s.name] || s.color);
    const pal = CL.painting(choice.palette).colors;
    const free = names.filter(n => !locked[n]);
    const fixed = names.filter(n => locked[n]).map(n => locked[n]);
    const picked = CL.pickDistinct(pal.filter(c => !fixed.includes(c)), free.length, fixed);
    let i = 0;
    return names.map(n => locked[n] || picked[i++] || pal[(i - 1) % pal.length]);
  };

  /* the room takes its light from the painting */
  CL.paintChrome = (aut, choice) => {
    const pal = CL.sourceColors(aut, choice);
    const darks = pal.slice().sort((a, b) => lum(a) - lum(b)).slice(0, 3);
    const tone = darks.sort((a, b) => sat(b) - sat(a))[0];
    const accent = pal.filter(c => lum(c) > .18).sort((a, b) => sat(b) - sat(a))[0] || "#ECE8E1";
    const root = document.documentElement.style;
    root.setProperty("--wall", mix(tone, "#141519", .42));
    root.setProperty("--wall-deep", mix(tone, "#0b0b0d", .78));
    root.setProperty("--accent", accent);
    root.setProperty("--on-accent", lum(accent) > .35 ? "#16161a" : "#ffffff");
  };
  CL.credit = (aut, choice) => {
    if (choice.palette === "file") return "Culorile din fișierul automatului";
    const p = CL.painting(choice.palette);
    return `Culori după <i>${p.painting}</i>, ${p.artist}, ${p.year}`;
  };

  /* ---------------- engine ---------------- */
  CL.rng = seed => { let s = (seed >>> 0) || 1; return () => (s = (s * 1664525 + 1013904223) >>> 0) / 4294967296; };
  const NB = {
    moore: [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]],
    von_neumann: [[-1, 0], [0, -1], [0, 1], [1, 0]]
  };
  const EXPR = /^\s*count\((\w+)\)\s*(>=|<=|==|!=|>|<)\s*(?:count\((\w+)\)|(\d+(?:\.\d+)?))\s*$/;
  const OPS = { ">": (a, b) => a > b, "<": (a, b) => a < b, ">=": (a, b) => a >= b, "<=": (a, b) => a <= b, "==": (a, b) => a === b, "!=": (a, b) => a !== b };

  /* returns {ok:true, ...compiled} or {ok:false, why} */
  CL.compile = function (aut, overrides = {}) {
    if (!aut || aut.kind !== "cells") return { ok: false, why: "Automatele cu agenți rulează doar în aplicația Python." };
    const type = aut.neighborhood && aut.neighborhood.type;
    if (!NB[type]) return { ok: false, why: "Automatele 1D (Rule 30, Traffic) rulează doar în aplicația Python." };
    if (aut.variables && aut.variables.length) return { ok: false, why: "Automatele cu valori numerice (grains, heat) rulează doar în aplicația Python." };
    const names = aut.states.map(s => s.name), idx = Object.fromEntries(names.map((n, i) => [n, i]));
    const params = { ...(aut.parameters || {}), ...overrides };
    const val = x => typeof x === "string" ? params[x] : x;
    let why = null;
    const cond = c => {
      if (!c) return () => true;
      if (c.all) { const fs = c.all.map(cond); return n => fs.every(f => f(n)); }
      if (c.any) { const fs = c.any.map(cond); return n => fs.some(f => f(n)); }
      if (c.not) { const f = cond(c.not); return n => !f(n); }
      if (c.count !== undefined) {
        const ids = [].concat(c.count).map(s => idx[s]);
        return n => {
          let k = 0; for (const i of ids) k += n[i];
          if (c.min !== undefined && k < val(c.min)) return false;
          if (c.max !== undefined && k > val(c.max)) return false;
          if (c.in !== undefined && !c.in.map(val).includes(k)) return false;
          return true;
        };
      }
      if (c.expr) {
        const m = EXPR.exec(c.expr);
        if (!m) { why = `Formula „${c.expr}” se calculează doar în aplicația Python.`; return () => false; }
        const a = idx[m[1]], b = m[3] !== undefined ? idx[m[3]] : null, num = m[4] !== undefined ? +m[4] : null, op = OPS[m[2]];
        return n => op(n[a], b !== null ? n[b] : num);
      }
      why = "O condiție din reguli se calculează doar în aplicația Python."; return () => false;
    };
    const rules = (aut.rules || []).map(r => {
      if (r.set) why = "Regulile cu „set” rulează doar în aplicația Python.";
      const from = r.from === "*" ? null : new Set([].concat(r.from).map(s => idx[s]));
      return { from, to: idx[r.to], when: cond(r.when), p: r.probability === undefined ? 1 : val(r.probability) };
    });
    if (why) return { ok: false, why };
    const deterministic = rules.every(r => r.p >= 1);
    return { ok: true, names, idx, params, rules, nb: NB[type], deterministic, k: names.length };
  };

  /* initial state from the experiment (random / fill / pattern / manual) */
  CL.initWorld = function (aut, exp, opts = {}) {
    const comp = opts.comp, names = aut.states.map(s => s.name), idx = Object.fromEntries(names.map((n, i) => [n, i]));
    const sym = Object.fromEntries(aut.states.map((s, i) => [s.symbol, i]));
    const w = (exp && exp.world) || { rows: 40, cols: 40, boundary: "toroidal" };
    const init = (exp && exp.initial_state && exp.initial_state.cells) || { mode: "random", proportions: Object.fromEntries(names.map(n => [n, 1 / names.length])) };
    let rows = w.rows, cols = w.cols;
    if (init.mode !== "manual" && opts.size) rows = cols = opts.size;
    const world = {
      rows, cols, grid: new Uint8Array(rows * cols),
      boundary: opts.boundary || (w.boundary === "fixed" ? "fixed" : "toroidal"),
      outside: w.outside && idx[w.outside.state] !== undefined ? idx[w.outside.state] : 0
    };
    const rand = CL.rng(opts.seed !== undefined ? opts.seed : (exp && exp.seed) || 1);
    world.rand = rand;
    if (init.mode === "random") {
      const props = opts.proportions || init.proportions;
      const ent = Object.entries(props).map(([n, p]) => [idx[n], p]);
      const total = ent.reduce((s, e) => s + e[1], 0) || 1;
      for (let i = 0; i < world.grid.length; i++) {
        let r = rand() * total, s = ent[ent.length - 1][0];
        for (const [id, p] of ent) { if (r < p) { s = id; break; } r -= p; }
        world.grid[i] = s;
      }
    } else if (init.mode === "fill") world.grid.fill(idx[init.state] || 0);
    else if (init.mode === "pattern") {
      world.grid.fill(idx[init.background] || 0);
      const pat = init.pattern, ph = pat.length, pw = pat[0].length;
      let [r0, c0] = init.position || [0, 0];
      if (rows !== w.rows || cols !== w.cols) { r0 = Math.floor((rows - ph) / 2); c0 = Math.floor((cols - pw) / 2); }
      pat.forEach((line, y) => [...line].forEach((ch, x) => { if (sym[ch] !== undefined) world.grid[(r0 + y) * cols + c0 + x] = sym[ch]; }));
    } else if (init.mode === "manual") {
      init.grid.forEach((line, y) => [...line].forEach((ch, x) => { world.grid[y * cols + x] = sym[ch] || 0; }));
    }
    world.mode = init.mode;
    return world;
  };

  CL.step = function (world, comp) {
    const { rows, cols, grid } = world, next = new Uint8Array(grid.length), n = new Array(comp.k);
    for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
      n.fill(0);
      for (const [dy, dx] of comp.nb) {
        let yy = y + dy, xx = x + dx;
        if (world.boundary === "toroidal") { yy = (yy + rows) % rows; xx = (xx + cols) % cols; n[grid[yy * cols + xx]]++; }
        else if (yy < 0 || xx < 0 || yy >= rows || xx >= cols) n[world.outside]++;
        else n[grid[yy * cols + xx]]++;
      }
      const s = grid[y * cols + x];
      let out = s;
      for (const r of comp.rules) {
        if (r.from && !r.from.has(s)) continue;
        if (!r.when(n)) continue;
        if (r.p < 1 && world.rand() >= r.p) continue;
        out = r.to; break;
      }
      next[y * cols + x] = out;
    }
    world.grid = next;
  };
  CL.counts = (world, k) => { const c = new Array(k).fill(0); for (const s of world.grid) c[s]++; return c; };
  CL.fingerprint = grid => { let h = 0x811c9dc5; for (let i = 0; i < grid.length; i++) { h ^= grid[i]; h = Math.imul(h, 0x01000193) >>> 0; } return h.toString(16).padStart(8, "0"); };

  CL.drawGrid = (canvas, world, colors, cell) => {
    const { rows, cols, grid } = world;
    canvas.width = cols * cell; canvas.height = rows * cell;
    const x = canvas.getContext("2d");
    x.fillStyle = colors[0]; x.fillRect(0, 0, canvas.width, canvas.height);
    for (let s = 1; s < colors.length; s++) {
      x.fillStyle = colors[s];
      for (let i = 0; i < grid.length; i++) if (grid[i] === s) x.fillRect((i % cols) * cell, Math.floor(i / cols) * cell, cell, cell);
    }
  };

  /* ---------------- page chrome ---------------- */
  CL.topBar = (active, fileHtml = "") => {
    const links = [["Simulare", "index.html"], ["Editor", "editor.html"], ["Palete", "palettes.html"], ["Întrebări", "questions.html"], ["Rulări salvate", "runs.html"], ["Set de date", null]];
    const el = document.createElement("header"); el.className = "top";
    el.innerHTML = `<a class="brand" href="index.html">Cel<em>Lab</em></a>
      <nav class="nav" aria-label="Secțiuni">${links.map(([t, h]) => h
        ? `<a href="${h}"${t === active ? ' aria-current="page"' : ""}>${t}</a>`
        : `<a class="later" aria-disabled="true" title="Pagina asta nu e făcută încă">${t}</a>`).join("")}</nav>
      <div class="file" id="topFile">${fileHtml}</div>`;
    document.body.prepend(el);
  };
  let toastT;
  CL.say = msg => {
    let t = document.getElementById("toast");
    if (!t) { t = document.createElement("div"); t.id = "toast"; t.className = "toast"; t.setAttribute("role", "status"); document.body.append(t); }
    t.textContent = msg; t.classList.add("show"); clearTimeout(toastT); toastT = setTimeout(() => t.classList.remove("show"), 1800);
  };
  CL.esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
})();
