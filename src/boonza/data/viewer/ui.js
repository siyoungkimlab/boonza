// The window around the view: the top bar (menus and actions), the popup menu, the
// side bar (the models, and the representations of the current one), the status bar
// (the selection's geometry to edit), the view's own buttons and trackball, the command
// line and the panels.  Commands that change what is drawn act on the selected atoms, or
// on all of them if none are.

import { colorAtoms, colorResidues, isColor, named } from "./colors.js";
import { MOUSE_MODES } from "./mouse.js";
import { breathe, canEncode, crc32, h264, timeText, zipper } from "./movie.js";
import { histogram } from "./volume.js";
import { GRIDS, PROBES } from "./surface.js";

const $ = id => document.getElementById(id);
const el = (tag, props = {}, ...kids) => {
  const e = Object.assign(document.createElement(tag), props);
  for (const k of kids) e.append(k);
  return e;
};
// every row of colors (carbons, one color, a model's own) in one shared order; the
// rows differ only in what they leave out (carbons skip red and blue, an oxygen's
// and a nitrogen's element colors)
const CARBONS = ["white", "gray", "orange", "yellow", "green", "cyan", "slate", "purple", "magenta", "salmon"];
const SINGLE = ["white", "gray", "red", "orange", "yellow", "green", "cyan", "blue", "purple", "magenta", "pink", "wheat"];
const ELEMENTS = ["H", "C", "N", "O", "S", "P", "F", "Cl", "Br", "I"];

export function setupUI(app) {
  const { state } = app;

  // --- menus ------------------------------------------------------------------------
  // an item: {label, run, sub: [...] | () => [...], checked: () => bool, off: () => bool,
  // key}, or "-" for a separator

  let openMenus = [];
  function closeMenus(from = 0) {
    for (const m of openMenus.splice(from)) m.remove();
    for (const t of document.querySelectorAll(".menutitle.open")) if (!from) t.classList.remove("open");
  }
  function menu(items, x, y, depth = 0) {
    closeMenus(depth);
    const div = el("div", { className: "menu" });
    for (const it of typeof items === "function" ? items() : items) {
      if (it === "-") { div.append(el("div", { className: "sep" })); continue; }
      const sub = it.sub;
      const off = it.off && it.off();
      const row = el("div", { className: `item${sub ? " sub" : ""}${off ? " disabled" : ""}${it.checked && it.checked() ? " checked" : ""}` },
                     it.label);
      if (it.key) row.append(el("span", { className: "key" }, it.key));
      row.onmouseenter = () => {
        closeMenus(depth + 1);
        if (sub && !off) {
          const r = row.getBoundingClientRect();
          const m = menu(sub, r.right - 2, r.top - 5, depth + 1);
          const w = m.getBoundingClientRect().width;
          if (r.right - 2 + w > innerWidth) m.style.left = `${Math.max(0, r.left - w + 2)}px`;  // no room: to the left
        }
      };
      row.onclick = e => {
        e.stopPropagation();
        if (off || sub) return;
        closeMenus();
        it.run();
      };
      div.append(row);
    }
    document.body.append(div);
    // keep it on the screen
    const r = div.getBoundingClientRect();
    div.style.left = `${Math.max(0, Math.min(x, innerWidth - r.width - 2))}px`;
    div.style.top = `${Math.max(0, Math.min(y, innerHeight - r.height - 2))}px`;
    openMenus[depth] = div;
    return div;
  }
  window.addEventListener("pointerdown", e => {
    if (!e.target.closest(".menu") && !e.target.closest(".menutitle") && !e.target.closest(".pick")
        && !e.target.closest("#rep-presets")) closeMenus();
  });

  // --- what is drawn: representations ------------------------------------------------

  const STYLE_LABEL = Object.fromEntries(app.REP_STYLES);
  const classIds = (m, k) => app.range(m.topo.natoms).filter(a => m.topo.atoms.class[a] === k);

  // a new representation of these atoms in each model; the last one made is the current one
  function addRep(pairs, { style = "lines", color = "element", sel = null, label = null } = {}) {
    let last = null;
    for (const [m, ids] of pairs) {
      if (!m?.state || !ids.length) continue;
      const rep = app.makeRep(m, { ids, sel, label: label || sel || describeAtoms(m, ids), style, color });
      m.reps.push(rep);
      m.currentRep = rep.id;
      app.aggregate(m);
      last = [m, rep];
    }
    app.rebuild();
    if (last) { state.current = last[0].index; app.onReps(last[0]); }
    return last?.[1] || null;
  }

  // a few words for a set of atoms: a residue, a molecule, so many atoms
  function describeAtoms(m, ids) {
    const A = m.topo.atoms, R = m.topo.residues;
    if (ids.length === m.topo.natoms) return "all";
    const res = [...new Set(ids.map(a => A.residue[a]))];
    if (res.length === 1) return `${R.name[res[0]]}${R.resid[res[0]]}${ids.length < m.topo.residueAtoms[res[0]].length ? ` (${ids.length} atoms)` : ""}`;
    if (res.length <= 4) return res.map(r => `${R.name[r]}${R.resid[r]}`).join(" ");
    return `${ids.length} atoms`;
  }

  // these atoms drawn by no representation (their ribbons, surfaces and atoms alike)
  function hideAtoms(pairs, what = null) {
    for (const [m, ids] of pairs) {
      if (!m?.state) continue;
      const out = new Set(ids);
      for (const rep of m.reps) {
        let any = false;
        for (const a of out) if (rep.mask[a]) { rep.mask[a] = 0; any = true; }
        if (!any) continue;
        rep.version++;
        if (rep.sel && what) rep.sel = `(${rep.sel}) and not (${what})`;
        else rep.sel = null;
        app.colorRep(m, rep);
      }
      m.reps = m.reps.filter(r => r.mask.some(x => x));
      app.aggregate(m);
    }
    app.rebuild();
    app.onReps(app.currentModel());
  }

  // these atoms drawn in this style only: out of the other atom representations, into a new one
  function showAs(pairs, style, what = null) {
    for (const [m, ids] of pairs) {
      if (!m?.state || app.isRibbon({ style }) || style === "surface") continue;
      for (const rep of m.reps) {
        if (app.isRibbon(rep) || rep.style === "surface") continue;
        let any = false;
        for (const a of ids) if (rep.mask[a]) { rep.mask[a] = 0; any = true; }
        if (any) rep.sel = rep.sel && what ? `(${rep.sel}) and not (${what})` : null;
      }
      m.reps = m.reps.filter(r => r.mask.some(x => x));
    }
    return addRep(pairs, { style, sel: what });
  }

  // A new or changed residue has to be visible.  In a cartoon-only view its atoms
  // belong to the ribbon alone, which draws no side chain, so a mutation or a
  // conversion would land out of sight until the user adds a representation.
  function reveal(m, ids) {
    if (!m?.state || !ids?.length) return;
    const A = m.topo.atoms;
    // heavy atoms, and never the builderH representations: those hold hydrogens
    // alone and come and go with the dock, so an edited residue whose hydrogens
    // they carry would look drawn while its new side chain is nowhere to be seen
    const heavy = ids.filter(a => A.element[a] !== "H");
    if (!heavy.length) return;
    const drawn = m.reps.some(rep => !rep.builderH && !app.isRibbon(rep)
                                     && rep.style !== "surface"
                                     && heavy.some(a => rep.mask[a]));
    // addRep, not showAs: showAs takes the atoms out of every representation
    // that holds them and drops any it leaves empty, which is right for "show
    // these instead" and wrong here -- an edited residue has to become visible
    // without disturbing what the user already set up
    if (!drawn) addRep([[m, ids]], { style: "sticks" });
  }

  // these atoms in this color wherever they are drawn
  // atomsOnly: the atoms' own colors, the ribbons over them left as they are
  function colorIn(pairs, spec, atomsOnly = false) {
    for (const [m, ids] of pairs) {
      if (!m?.state) continue;
      for (const rep of m.reps) {
        if (rep.style === "surface") continue;
        if (atomsOnly && app.isRibbon(rep)) continue;
        if (spec === "element" && app.isRibbon(rep)) continue;  // a ribbon has no element
        const mine = ids.filter(a => rep.mask[a]);
        if (!mine.length) continue;
        if (mine.length === app.repIds(rep).length) { rep.color = spec; rep.tinted = false; app.colorRep(m, rep); continue; }
        if (app.isRibbon(rep)) {
          const res = [...new Set(mine.map(a => m.topo.atoms.residue[a]))].filter(r => m.topo.residues.trace[r] >= 0 || m.topo.strandAtoms[r]);
          colorResidues(named(spec) ? spec : spec.startsWith("element/") ? spec.split("/")[1] : spec, res, m.topo, m.ss, rep.rgb);
          rep.custom = true;
        } else {
          colorAtoms(spec, mine, m.topo, m.ss, rep.rgb);
          rep.custom = true;
        }
        rep.tinted = false;
      }
    }
    app.rebuild();
    app.onReps(app.currentModel());
  }

  // these atoms drawn at this radius (Å) wherever they are sticks, balls or spheres;
  // 0: their own sizes again
  function sizeIn(pairs, radius) {
    for (const [m, ids] of pairs) {
      if (!m?.state) continue;
      for (const rep of m.reps) {
        if (rep.style === "surface" || app.isRibbon(rep)) continue;
        const mine = ids.filter(a => rep.mask[a]);
        if (!mine.length) continue;
        if (!rep.size || rep.size.length !== m.topo.natoms) rep.size = new Float32Array(m.topo.natoms);
        for (const a of mine) rep.size[a] = radius;
      }
    }
    app.rebuild();
  }

  function forTargets(fn) {
    for (const [m, ids] of app.targets()) fn(m, ids);
    app.rebuild();
  }

  function labels(mode) {
    if (mode !== "off") state.labelMode = mode;
    forTargets((m, ids) => { for (const a of ids) m.state.labels[a] = mode === "off" ? 0 : 1; });
  }

  async function serverSelect(m, sel) {
    try { return Array.from(await app.selectIds(m, sel)); } catch (e) { app.message(e.message, true); return []; }
  }
  const pocketSelection = m => app.pocketSelection(m.topo);

  // The pocket's distance, one slider wherever it matters (under the representations, in
  // Minimize and Dynamics): every copy moves together, and what is drawn follows
  let pocketTimer = null, pocketTicket = 0;
  function pocketRow() {
    const input = el("input", { type: "range", min: 2, max: 12, step: 0.5, value: state.pocket, className: "pocket-slider",
                                title: "whole residues with an atom this near the ligand are its pocket: what is drawn, selected and minimized" });
    const shown = el("output", {}, `${state.pocket} Å`);
    input.oninput = () => {
      state.pocket = +input.value;
      localStorage.setItem("boonza.pocket", input.value);
      for (const r of document.querySelectorAll(".pocket-row")) {
        r.querySelector("input").value = input.value;
        r.querySelector("output").textContent = `${input.value} Å`;
      }
      clearTimeout(pocketTimer);
      pocketTimer = setTimeout(redrawPockets, 150);
    };
    return el("label", { className: "pocket-row" }, "Pocket", input, shown);
  }
  // the binding site representations, at the distance chosen: a later move wins the race
  async function redrawPockets() {
    const ticket = ++pocketTicket;
    for (const m of app.live().filter(o => o.state)) {
      const reps = m.reps.filter(r => r.label === "binding site");
      if (!reps.length) continue;
      const text = pocketSelection(m);
      let ids;
      try { ids = await serverSelect(m, text); } catch (e) { app.message(e.message, true); return; }
      if (ticket !== pocketTicket) return;
      for (const rep of reps) {
        rep.mask.fill(0);
        for (const a of ids) rep.mask[a] = 1;
        rep.sel = text; rep.version++;
        app.colorRep(m, rep);
      }
      app.repsChanged(m);
    }
  }
  if (!app.STATIC) $("rep-pocket").append(pocketRow());  // a static page has its selections made already

  // the ligand and its pocket in view; drawn as the binding site preset if neither is drawn
  async function focusLigand() {
    const m = app.currentModel();
    if (!m?.topo) return;
    const lig = await serverSelect(m, `same residue as (${m.topo.ligand})`);
    if (!lig.length) { app.message("no ligand: right-click it and Set as Ligand", true); return; }
    const pocket = await serverSelect(m, pocketSelection(m));
    if (![...lig, ...pocket].some(a => m.state.show[a])) await preset(m, "site");
    const [c, r] = app.bounds(m, [...lig, ...pocket]);
    app.flyTo(c, Math.max(r, 8));
  }

  // --- selection commands --------------------------------------------------------------

  function selectWhere(test, mode = "set") {
    if (mode === "set") app.clearSelection();
    for (const m of app.shownModels()) {
      const ids = app.range(m.topo.natoms).filter(a => test(m, a));
      if (ids.length) app.select(m, ids, "add");
    }
    app.rebuild(); app.onSelection();
  }
  async function selectServer(make, models = app.shownModels()) {
    app.clearSelection();
    for (const m of models) {
      const ids = await serverSelect(m, make(m));
      if (ids.length) app.select(m, ids, "add");
    }
    app.rebuild(); app.onSelection();
  }
  // a chain by its name, without the water and ions a file files under the same name
  // (a PDB entry's waters are in chains A and B too)
  const chainOf = (m, a) => m.topo.chains.name[m.topo.residues.chain[m.topo.atoms.residue[a]]];
  function chainItems() {
    const names = new Set();
    for (const m of app.shownModels()) for (const c of m.topo.residues.chain) names.add(m.topo.chains.name[c]);
    return [...names].map(name => ({ label: name.trim() || "(no name)",
      run: () => selectWhere((m, a) => m.topo.atoms.class[a] !== 2 && chainOf(m, a) === name) }));
  }
  function extend(how) {
    for (const [m, ids] of app.selection()) {
      const A = m.topo.atoms, more = new Set(ids);
      if (how === "residues") for (const a of ids) for (const b of m.topo.residueAtoms[A.residue[a]]) more.add(b);
      if (how === "chains") {
        const chains = new Set(ids.map(a => m.topo.residues.chain[A.residue[a]]));
        for (let a = 0; a < m.topo.natoms; a++) if (chains.has(m.topo.residues.chain[A.residue[a]])) more.add(a);
      }
      if (how === "molecules") {
        const frags = new Set(ids.map(a => A.fragment[a]));
        for (let a = 0; a < m.topo.natoms; a++) if (frags.has(A.fragment[a])) more.add(a);
      }
      if (how === "hydrogens") for (const a of ids) for (const b of m.topo.bondsOf[a]) if (A.element[b] === "H") more.add(b);
      app.select(m, [...more], "add");
    }
  }
  async function extendNear(cutoff = 4.5) {
    for (const [m, ids] of app.selection()) {
      const more = await serverSelect(m, `same residue as (within ${cutoff} of index ${ids.join(" ")})`);
      app.select(m, more, "add");
    }
  }
  function invert() {
    for (const m of app.shownModels()) for (let a = 0; a < m.topo.natoms; a++) m.state.sel[a] ^= 1;
    app.rebuild(); app.onSelection();
  }

  // which atoms a click can pick: receptor, ligand, solvent, ribbons
  const PICKABLE = [["Protein and other receptor atoms", 0], ["Ligand", 1], ["Solvent", 2], ["Ribbons", 3]];
  const selectItems = () => [
    { label: "All", run: () => selectWhere(() => true), key: "Ctrl A" },
    { label: "None", run: () => { app.clearSelection(); app.rebuild(); app.onSelection(); }, key: "Esc" },
    { label: "Invert", run: invert },
    "-",
    { label: "Ligand", run: () => selectServer(m => `same residue as (${m.topo.ligand})`) },
    { label: "Binding Site", run: () => selectServer(pocketSelection) },
    { label: "Receptor", run: () => selectWhere((m, a) => m.topo.atoms.class[a] === 0) },
    { label: "Chain", sub: chainItems },
    { label: "Solvent", run: () => selectWhere((m, a) => m.topo.atoms.class[a] === 2) },
    { label: "Water", run: () => selectServer(() => "water") },
    { label: "Ions", run: () => selectServer(m => (m.topo.cg ? m.topo.solvent : "ions")) },
    { label: "Hydrogens", run: () => selectWhere((m, a) => m.topo.atoms.element[a] === "H") },
    { label: "Element", sub: [
      ...["C", "N", "O", "S", "P"].map(e => ({ label: e, run: () => selectWhere((m, a) => m.topo.atoms.element[a] === e) })),
      { label: "Halogens", run: () => selectWhere((m, a) => ["F", "Cl", "Br", "I"].includes(m.topo.atoms.element[a])) },
    ] },
    "-",
    { label: "Grow", sub: extendItems },
    { label: "Clickable", sub: () => PICKABLE.map(([label, k]) => ({ label, checked: () => state.masks[k],
      run: () => { state.masks[k] = !state.masks[k]; } })) },
    { label: "Show Picked Residues Whole", checked: () => showSelResidues, run: () => {
      showSelResidues = !showSelResidues;
      try { localStorage.setItem("boonza.selResidues", showSelResidues ? "1" : "0"); } catch (e) { /* not kept */ }
      markSelectedResidues();
      app.rebuild();
      app.draw();
    } },
    "-",
    { label: "By Expression…", run: () => openCLI("select ") },
  ];
  const extendItems = () => [
    { label: "To Residues", run: () => extend("residues") },
    { label: "To Chains", run: () => extend("chains") },
    { label: "To Molecules", run: () => extend("molecules") },
    { label: "Their Hydrogens", run: () => extend("hydrogens") },
    { label: "Within 4.5 Å", run: () => extendNear() },
  ];

  // --- view items ------------------------------------------------------------------------

  const ATOM_STYLES = app.REP_STYLES.filter(([s]) => !["cartoon", "tube", "surface"].includes(s));
  const showAsItems = () => ATOM_STYLES.map(([s, label]) => ({ label, run: () => showAs(app.targets(), s) }));
  const labelItems = () => [
    ...[["Name", "name"], ["Element", "element"], ["Residue", "residue"], ["Charge", "charge"]]
      .map(([l, mode]) => ({ label: l, run: () => labels(mode) })),
    "-",
    { label: "Off", run: () => labels("off") },
  ];
  function toggleSiteNumbers(on = !state.siteNumbers) {
    state.siteNumbers = on;
    localStorage.setItem("boonza.sitenumbers", on ? "1" : "0");
    app.rebuild();
  }
  function togglePocketNumbers() {
    state.pocketNumbers = !state.pocketNumbers;
    app.message(`pocket numbers ${state.pocketNumbers ? "shown" : "hidden"}`);
    app.rebuild();
  }
  function setHydrogens(mode) {
    state.hydrogens = mode;
    $("f-hydrogens").textContent = `H: ${mode}`;
    app.rebuild();
  }
  function cycleHydrogens() {
    setHydrogens({ polar: "all", all: "none", none: "polar" }[state.hydrogens]);
    app.message(`hydrogens: ${{ all: "all shown", polar: "polar ones shown", none: "hidden" }[state.hydrogens]}`);
  }
  function toggleContacts() {
    state.contacts = !state.contacts;
    app.refreshContacts().then(app.rebuild);
  }
  function toggleAxes() {
    state.axes = !state.axes;
    app.draw();  // drawn over the view, with it: the button follows in drawAxes
  }
  function toggleCell() {
    state.cell = !state.cell;
    $("f-cell").classList.toggle("on", state.cell);
    app.rebuild();
  }
  // on unless it has been turned off: a ligand's numbers are what the window is for
  function toggleLigProps() {
    state.ligProps = state.ligProps === false;
    localStorage.setItem("boonza.ligprops", state.ligProps ? "1" : "0");
    refreshLigProps();
  }
  // View | Protein Family: the family's well-known segments (a kinase's activation loop,
  // hinge, ...), each in a color of its own over whatever the model is colored by, on
  // every model shown that has such a domain; the rest of the protein keeps its colors.
  // The panel names them: a segment's square turns its color off and on, its name
  // selects its residues.  Chosen again, the colors go.
  const FAMILIES = {
    kinase: { title: "Kinase",
              colors: { gly: "green", lys: "blue", alphac: "orange", gatekeeper: "magenta", hinge: "cyan",
                        catalytic: "yellow", dfg: "purple", aloop: "red" } },
  };
  const familyOff = new Set();  // the segments (by key) whose color is turned off
  // a model's color per residue: its segment's, unless that one is turned off
  function paintFamily(m) {
    const F = m.topo.family, colors = FAMILIES[F.name].colors;
    F.color = F.segment.map(k => (k && !familyOff.has(k) ? named(colors[k]) : null));
    F.key = F.segment.map(k => (k && !familyOff.has(k) ? k : null));
    recolor(m);
  }
  const familyOn = name => app.shownModels().some(m => m.topo.family?.name === name);
  function recolor(m) {
    for (const rep of m.reps) app.colorRep(m, rep);
  }
  async function toggleFamily(name) {
    const models = app.shownModels();
    if (familyOn(name)) {
      for (const m of models) if (m.topo.family) { delete m.topo.family; recolor(m); }
      if (panels.family) { panels.family.remove(); delete panels.family; }
      app.rebuild();
      return;
    }
    let found = 0;
    for (const m of models) {
      let out;
      try { out = await app.getJSON(`api/family?m=${m.index}&family=${name}&i=${Math.min(state.frame, m.topo.nframes - 1)}`); }
      catch (e) { app.message(e.message, true); return; }
      if (!out.domains.length) continue;
      const segment = new Array(m.topo.residues.name.length).fill(null);
      for (const d of out.domains) for (const [k] of out.regions) for (const r of d.regions[k] || []) segment[r] = k;
      m.topo.family = { name, segment, regions: out.regions, domains: out.domains };
      paintFamily(m);
      found += out.domains.length;
    }
    if (!found) { app.message(`no ${name} domain found in what is shown`, true); return; }
    app.rebuild();
    familyPanel(name);
  }
  function familyPanel(name) {
    const F = FAMILIES[name];
    panel("family", F.title, body => {
      const models = app.shownModels().filter(m => m.topo.family?.name === name);
      for (const m of models) for (const d of m.topo.family.domains) {
        const R = m.topo.residues;
        body.append(el("p", { className: "help", style: "margin: 0 0 4px" },
                       `${models.length > 1 ? `${m.name}, ` : ""}chain ${d.chain || "-"}${d.like ? ` · reads most like ${d.like}` : ""}`));
        for (const [k, label] of m.topo.family.regions) {
          const rs = d.regions[k];
          if (!rs?.length) continue;
          // the square: this segment's color off or on, in every model (hollow: off)
          const sw = el("span", { className: "swatch", title: "click: this segment's color off or on" });
          sw.style.cssText = `cursor: pointer; flex: none; box-sizing: border-box; background: ${familyOff.has(k) ? "transparent" : swatchColor(F.colors[k])}`
            + (familyOff.has(k) ? `; border: 2px solid ${swatchColor(F.colors[k])} !important` : "");
          sw.onclick = () => {
            if (!familyOff.delete(k)) familyOff.add(k);
            for (const x of models) paintFamily(x);
            app.rebuild();
            familyPanel(name);
          };
          const at = r => `${R.name[r]}${R.resid[r]}`;
          const text = el("span", { style: "flex: 1; cursor: pointer", title: "click: select these residues (Shift: add them)" }, label);
          const where = el("span", { className: "what", style: "width: auto; cursor: pointer", title: text.title },
                           rs.length > 1 ? `${at(rs[0])}–${at(rs[rs.length - 1])}` : at(rs[0]));
          text.onclick = where.onclick = e => {
            app.select(m, rs.flatMap(r => m.topo.residueAtoms[r]), e.shiftKey ? "add" : "set");
            app.rebuild(); app.onSelection();
          };
          if (familyOff.has(k)) text.style.opacity = where.style.opacity = 0.55;
          body.append(row(sw, text, where));
        }
      }
      body.append(el("p", { className: "help" }, "Found from the sequence: the catalytic loop, DFG and the end of the activation loop "
        + "as motifs, the rest by alignment to known kinases. Check a residue that matters. A square turns its segment's color off or on; View | Protein Family | Kinase again takes them all off."));
    });
  }

  const viewItems = () => [
    { label: "Representations", run: () => toggleSide(), checked: () => !$("window").classList.contains("nomodels") },
    "-",
    { label: "Fit All", run: () => app.viewAll(), key: "W" },
    { label: "Center on Selection", run: () => app.centerView() },
    { label: "Focus on Ligand", run: focusLigand },
    { label: "Reset", run: () => app.resetView(), key: "R" },
    "-",
    { label: "Show Selection As", sub: showAsItems },
    { label: "Hide Selection", run: () => hideAtoms(app.targets()) },
    { label: "Add Surface", sub: surfaceItems },
    { label: "Labels", sub: labelItems },
    { label: "Protein Family", sub: [
      { label: "Kinase", run: () => toggleFamily("kinase"), checked: () => familyOn("kinase") },
    ] },
    { label: "Hydrogens", sub: [
      { label: "All", run: () => setHydrogens("all"), checked: () => state.hydrogens === "all" },
      { label: "Polar", run: () => setHydrogens("polar"), checked: () => state.hydrogens === "polar" },
      { label: "None", run: () => setHydrogens("none"), checked: () => state.hydrogens === "none" },
    ] },
    "-",
    { label: "Contacts", run: toggleContacts, checked: () => state.contacts },
    { label: "Pocket Numbers", run: togglePocketNumbers, checked: () => state.pocketNumbers },
    { label: "Binding Site Numbers", run: () => { toggleSiteNumbers(); if (panels.sites) sitesPanel(); }, checked: () => state.siteNumbers,
      off: () => !app.live().some(m => m.sites) },
    { label: "Unit Cell", run: toggleCell, checked: () => !!state.cell },
    { label: "Axes (xyz)", run: toggleAxes, checked: () => !!state.axes },
    { label: "Secondary Structure of Each Frame", run: () => { state.ssEachFrame = !state.ssEachFrame; app.setFrame(state.frame); },
      checked: () => !!state.ssEachFrame },
    { label: "2D Ligand", run: toggle2D, checked: () => !$("lig2d").hidden },
    { label: "Ligand Numbers", run: toggleLigProps, checked: () => state.ligProps !== false },
    { label: "Membrane Guides…", run: () => guidesPanel(), checked: () => !!state.membrane },
    { label: "Trackball", run: toggleTrackball, checked: () => !$("trackball").hidden },
    "-",
    { label: "Fog…", run: fogPanel },
    { label: "Clipping…", run: zclipPanel },
    { label: "Projection", sub: [
      { label: "Orthographic", run: () => projection(true), checked: () => app.camera.ortho },
      { label: "Perspective", run: () => projection(false), checked: () => !app.camera.ortho },
    ] },
    { label: "Lighting", sub: [
      { label: "Standard", run: () => lighting(false), checked: () => !app.renderer.publication },
      { label: "Outlines and Occlusion", run: () => lighting(true), checked: () => app.renderer.publication },
    ] },
    { label: "Theme", sub: themeItems },
    { label: "Full Screen", run: () => document.documentElement.requestFullscreen?.(), key: "F12" },
  ];
  // View | Add Surface: a surface representation of the selected atoms, else of each
  // shown model's receptor (else of all but its solvent)
  const SURFACES = [["hydrophobic", "Hydrophobic"], ["electrostatic", "Electrostatic"], ["white", "One Color"]];
  const surfaceItems = () => [
    ...SURFACES.map(([kind, label]) => ({ label, run: () => addSurface(kind) })),
    "-",
    { label: "Resolution", sub: () => GRIDS.map(([h, label]) => ({ label, run: () => surfaceGrid(h),
      checked: () => state.surfaceGrid === h })) },
    { label: "Probe Radius", sub: () => [
      ...PROBES.map(([r, label]) => ({ label, run: () => surfaceProbe(r), checked: () => state.surfaceProbe === r })),
      ...(PROBES.some(([r]) => r === state.surfaceProbe) ? []
        : [{ label: `${state.surfaceProbe} Å (surface probe N)`, run: () => {}, checked: () => true }]),
    ] },
  ];
  // the radius of the probe rolled over the atoms (A): a larger one merges atoms further
  // apart into one smoother surface, a smaller one follows each atom
  function surfaceProbe(r) {
    state.surfaceProbe = r;
    localStorage.setItem("boonza.surfaceProbe", String(r));
    app.rebuild();
    app.message(`surface probe ${r} Å` + (r > 1.4 ? ": atoms further apart merge, grooves fill in" : r < 1.4 ? ": the surface follows each atom more closely" : " (a water)"));
  }
  // the surface's grid spacing (A; beads twice it): finer is smoother and slower
  function surfaceGrid(h) {
    state.surfaceGrid = h;
    localStorage.setItem("boonza.surfaceGrid", String(h));
    app.rebuild();
  }
  function surfaceAtoms(m) {
    const A = m.topo.atoms, all = app.range(m.topo.natoms);
    const receptor = all.filter(a => A.class[a] === 0);
    return receptor.length ? receptor : all.filter(a => A.class[a] !== 2);
  }
  function addSurface(kind) {
    const sel = app.selection();
    const pairs = sel.length ? sel : app.shownModels().map(m => [m, surfaceAtoms(m)]);
    const rep = addRep(pairs, { style: "surface", color: kind, label: sel.length ? null : "receptor" });
    if (!rep) return;
    for (const [m] of pairs) if (kind === "electrostatic") forceFieldCharges(m);
    app.message(surfaceNote(kind));
  }
  const surfaceNote = kind => kind === "electrostatic" ? "electrostatic surface: red −10 to blue +10 kcal/(mol·e) (Coulomb, ε = 4r, 1.4 Å off the surface)"
    : kind === "hydrophobic" ? "hydrophobic surface: the lipophilicity potential, dark cyan −20 (hydrophilic) to dark goldenrod +20 (lipophilic)" : "molecular surface";
  // an electrostatic surface's charges: the force field's (Amber ff19SB, hydrogens
  // added on a copy), once per topology, for a structure that has none of its own
  async function forceFieldCharges(m) {
    const t = m.topo;
    if (app.STATIC || t.cg || t.q_source !== "template" || t.qAssigned) return;
    t.qAssigned = true;
    try {
      const out = await app.busy("assigning Amber ff19SB charges for the surface",
                                 () => app.post("api/surface_charges", { m: m.index }));
      if (m.topo !== t) return;  // the model changed meanwhile
      t.atoms.q = out.q;
      for (const rep of m.reps) if (rep.style === "surface") rep.version++;
      app.rebuild();
      app.message(`electrostatic surface: Amber ff19SB charges on ${out.assigned} of ${out.natoms} atoms`
        + `${out.assigned < out.natoms ? " (the rest by residue)" : ""}; red −10 to blue +10 kcal/(mol·e)`);
    } catch (e) {
      app.message(`${e.message}\nthe surface's charges are by residue`, true);
    }
  }

  const themeItems = () => [
    { label: "Dark", run: () => theme("dark"), checked: () => document.body.classList.contains("dark") },
    { label: "Light", run: () => theme("light"), checked: () => document.body.classList.contains("light") },
  ];
  function lighting(on) {
    app.renderer.publication = on;
    localStorage.setItem("boonza.lighting", on ? "publication" : "standard");
    app.draw();
  }
  app.renderer.publication = localStorage.getItem("boonza.lighting") === "publication";
  function projection(ortho) {
    app.camera.ortho = ortho;
    localStorage.setItem("boonza.projection", ortho ? "ortho" : "persp");
    app.draw();
  }
  app.camera.ortho = localStorage.getItem("boonza.projection") !== "persp";

  // a session or a setting from before the themes were renamed
  const THEMES = { blanc: "light", noir: "dark", light: "light", dark: "dark" };
  app.setTheme = name => theme(name);
  function theme(name) {
    name = THEMES[name] || "dark";
    document.body.className = name;
    app.renderer.background = name === "dark" ? [0, 0, 0] : [1, 1, 1];
    localStorage.setItem("boonza.theme", name);
    if (state.cell) app.rebuild(); else app.draw();  // the box's ink is the background's opposite
  }

  // Render: how the view looks on screen (lighting, projection, background), and a
  // picture of it, drawn larger in detail and finished (outlines, occlusion), with the
  // labels: a PNG that carries its print resolution
  const PICTURE_SIZES = [["view3", "3 × the view"], ["view2", "2 × the view"], ["view4", "4 × the view"],
    ["col1", "1 journal column (3.5 in)"], ["col2", "2 journal columns (7 in)"],
    ["slide", "slide (1920 × 1080)"], ["uhd", "3840 × 2160"], ["custom", "custom"]];
  const MOVIE_SIZES = [["view", "the view"], ["view2", "2 × the view"], ["720", "1280 × 720"], ["1080", "1920 × 1080"],
    ["2160", "3840 × 2160"]];
  function renderPanel() {
    panel("picture", "Render", body => {
      const w0 = app.canvas.clientWidth, h0 = app.canvas.clientHeight;
      // on screen
      const pub = el("input", { type: "checkbox", checked: app.renderer.publication });
      pub.onchange = () => lighting(pub.checked);
      const ortho = el("input", { type: "checkbox", checked: app.camera.ortho });
      ortho.onchange = () => projection(ortho.checked);
      const dark = el("input", { type: "checkbox", checked: document.body.classList.contains("dark") });
      dark.onchange = () => theme(dark.checked ? "dark" : "light");
      body.append(el("h4", {}, "On screen"),
                  row(el("label", {}, pub, " outlines and ambient occlusion")),
                  row(el("label", {}, ortho, " orthographic (no perspective)")),
                  row(el("label", {}, dark, " dark background")),
                  el("h4", {}, "Picture"));
      const saved = (k, d) => { try { return localStorage.getItem(`boonza.picture.${k}`) ?? d; } catch (e) { return d; } };
      const keep = (k, v) => { try { localStorage.setItem(`boonza.picture.${k}`, v); } catch (e) { /* not kept */ } };
      const select = (pairs, value) => {
        const s = el("select");
        for (const [v, l] of pairs) s.add(new Option(l, v, false, v === value));
        return s;
      };
      const size = select(PICTURE_SIZES, saved("size", "view3"));
      const width = el("input", { type: "number", min: 16, max: 16000, style: "width:70px" });
      const height = el("input", { type: "number", min: 16, max: 16000, style: "width:70px" });
      const dpi = el("input", { type: "number", min: 72, max: 2400, value: saved("dpi", 300), style: "width:56px" });
      const fill = () => {
        const d = +dpi.value || 300, v = size.value;
        const set = (w, h) => { width.value = Math.round(w); height.value = Math.round(h); };
        if (v.startsWith("view")) set(+v[4] * w0, +v[4] * h0);
        else if (v === "col1" || v === "col2") { const w = (v === "col1" ? 3.5 : 7) * d; set(w, w * h0 / w0); }
        else if (v === "slide") set(1920, 1080);
        else if (v === "uhd") set(3840, 2160);
        info();
      };
      const info = () => {
        const d = +dpi.value || 300;
        note.textContent = `${width.value} × ${height.value} px = ${(width.value / d).toFixed(2)} × ${(height.value / d).toFixed(2)} in at ${d} dpi`
          + (Math.abs(width.value / height.value - w0 / h0) > 0.01 ? " · a different shape from the view: more or less is seen at the sides" : "");
      };
      const note = el("p", { className: "help" });
      size.onchange = () => { keep("size", size.value); fill(); };
      dpi.oninput = () => { keep("dpi", dpi.value); if (size.value.startsWith("col")) fill(); else info(); };
      width.oninput = height.oninput = () => { size.value = "custom"; info(); };
      const quality = select([["2", "good (2 × 2 samples)"], ["3", "fine (3 × 3)"], ["4", "finest (4 × 4)"]], saved("quality", "3"));
      quality.onchange = () => keep("quality", quality.value);
      const back = select([["white", "white"], ["black", "black"], ["none", "transparent"], ["view", "as the view"]], saved("back", "none"));
      back.onchange = () => keep("back", back.value);
      const check = (key, label, on) => {
        const box = el("input", { type: "checkbox", checked: saved(key, on ? "1" : "0") === "1" });
        box.onchange = () => keep(key, box.checked ? "1" : "0");
        return [box, el("label", {}, box, ` ${label}`)];
      };
      const [outline, outlineLabel] = check("outline", "outlines", true);
      const [ao, aoLabel] = check("ao", "ambient occlusion (shade in crevices)", true);
      const [fog, fogLabel] = check("fog", "fog (depth cue)", false);
      const [labels, labelsLabel] = check("labels", "labels and measurements", true);
      const font = el("input", { type: "number", min: 4, max: 36, value: saved("font", 8), style: "width:46px" });
      font.onchange = () => keep("font", font.value);
      const render = async () => {
        const w = Math.round(+width.value), h = Math.round(+height.value);
        if (!(w >= 16 && h >= 16 && w <= 16000 && h <= 16000)) throw new Error("a picture is 16 to 16000 pixels on a side");
        const bg = { white: [1, 1, 1], black: [0, 0, 0] }[back.value] || null;
        app.message(`drawing a ${w} × ${h} picture…`);
        await new Promise(ok => setTimeout(ok, 30));  // let the message show
        const pic = app.withPictureScene(r => r.picture(app.camera, w, h, { outline: outline.checked, ao: ao.checked,
          background: bg, transparent: back.value === "none", fog: fog.checked, quality: +quality.value }));
        const dark = back.value === "black" || (back.value === "view" && document.body.classList.contains("dark"));
        if (labels.checked) drawLabels(pic, (+font.value || 8) / 72 * (+dpi.value || 300), dark);
        const blob = await new Promise(ok => pic.toBlob(ok, "image/png"));
        return [withDpi(new Uint8Array(await blob.arrayBuffer()), +dpi.value || 300), pic];
      };
      const go = button("Save PNG", async () => {
        try {
          const [png, pic] = await render();
          const name = (state.title || app.currentModel()?.name || "boonza").replace(/[\s:/·+]+/g, "_").replace(/_+$/, "");
          el("a", { href: URL.createObjectURL(new Blob([png], { type: "image/png" })), download: `${name}-${state.frame + 1}.png` }).click();
          app.message(`saved a ${pic.width} × ${pic.height} picture (${dpi.value} dpi) to your downloads`);
        } catch (e) { app.message(e.message, true); }
        app.draw();
      }, "blue");
      const copy = button("Copy", async () => {
        try {
          // the clipboard is asked for at once, the picture still to come: Safari allows it only
          // while the click is fresh, and drawing the picture takes longer than that
          const drawn = render();
          const png = drawn.then(([png]) => new Blob([png], { type: "image/png" }));
          await navigator.clipboard.write([new ClipboardItem({ "image/png": png })]);
          const [, pic] = await drawn;
          app.message(`copied a ${pic.width} × ${pic.height} picture`);
        } catch (e) { app.message(`could not copy the picture: ${e.message}`, true); }
        app.draw();
      });
      body.append(row(el("span", { className: "what" }, "size"), size));
      body.append(row(el("span", { className: "what" }, "pixels"), width, el("span", {}, "×"), height,
                      el("span", { className: "what", style: "width:auto" }, "dpi"), dpi));
      body.append(note);
      body.append(row(el("span", { className: "what" }, "quality"), quality));
      body.append(row(el("span", { className: "what" }, "background"), back));
      body.append(row(outlineLabel), row(aoLabel), row(fogLabel),
                  row(labelsLabel, el("span", { className: "what", style: "width:auto;margin-left:6px" }, "size (pt)"), font));
      body.append(row(go, copy));
      body.append(el("p", { className: "help" }, "Drawn in tiles at several samples per pixel, so any size is sharp: "
        + "rounder sticks and ribbons than on screen, lines drawn as thin sticks, the selection's pink left out."));

      // a movie: that picture of each frame of the trajectory, of the view turning, or both
      const traj = app.nframes() > 1;
      const number = (value, min, max, key = null, w = 50) => {
        const box = el("input", { type: "number", min, max, value: key ? saved(key, value) : value, style: `width:${w}px` });
        box.oninput = () => { if (key) keep(key, box.value); plan(); };
        return box;
      };
      const first = number(1, 1, app.nframes(), null, 62), last = number(app.nframes(), 1, app.nframes(), null, 62);
      const step = number(Math.max(1, parseInt($("stride").value) || 1), 1, app.nframes());
      const turn = select([...(traj ? [["none", "no turning"]] : []), ["spin", "a full turn"], ["rock", "rocking"]],
                          saved("turn", traj ? "none" : "spin"));
      const period = number(6, 0.5, 600, "period"), swing = number(20, 1, 180, "swing");
      const every = el("span", {}, "every"), seconds = el("span", {}, "s"), by = el("span", {}, "by ±"), degrees = el("span", {}, "°");
      const movieSize = select(MOVIE_SIZES, saved("movieSize", "view"));
      const fps = number(30, 1, 120, "fps", 46);
      const format = select([["mp4", "MP4 (H.264)"], ["zip", "PNG frames (zip)"]], canEncode() ? saved("movie", "mp4") : "zip");
      format.options[0].disabled = !canEncode();
      const length = el("p", { className: "help" });
      // the time of each picture, written in its corner: only the run knows how far
      // apart its frames are, so that is a box to fill (filled where the run wrote it down)
      const model = app.currentModel();
      const [clock, clockLabel] = check("clock", "time", true);
      const between = el("input", { type: "number", min: 0, step: "any", placeholder: "not known", style: "width:74px",
                                    value: model?.frameNs ?? model?.sitesForm?.interval_ns ?? "",
                                    title: "ns between two frames of the trajectory: left empty, no time is written" });
      between.oninput = () => { if (model) model.frameNs = between.value; };
      if (traj && model && between.value === "") {
        app.getJSON(`api/sites_defaults?m=${model.index}`).then(d => {
          if (d.interval_ns && between.value === "") between.value = d.interval_ns;
        }).catch(() => { /* not known: the box stays empty */ });
      }
      const unit = select([["ns", "ns"], ["us", "\u00b5s"]], saved("clockUnit", "ns"));
      unit.onchange = () => keep("clockUnit", unit.value);
      const corner = select([["bl", "lower left"], ["br", "lower right"], ["tl", "upper left"], ["tr", "upper right"],
                             ["bc", "lower middle"], ["tc", "upper middle"]], saved("clockAt", "bl"));
      corner.onchange = () => keep("clockAt", corner.value);
      const clockFont = el("input", { type: "number", min: 4, max: 96, value: saved("clockFont", 16), style: "width:46px" });
      clockFont.onchange = () => keep("clockFont", clockFont.value);
      const clockDigits = el("input", { type: "number", min: 0, max: 6, value: saved("clockDigits", 1), style: "width:40px" });
      clockDigits.onchange = () => keep("clockDigits", clockDigits.value);
      // what the movie is: its pictures (a frame of the trajectory each, when there is
      // one), the angle the view is turned by in each, and their size
      const plan = () => {
        const f = Math.min(Math.max(+fps.value || 30, 1), 120), per = Math.max(+period.value || 6, 0.1) * f;
        let frames = null;
        if (traj) {
          const n = app.nframes(), a = Math.min(Math.max(Math.round(+first.value) || 1, 1), n);
          const b = Math.min(Math.max(Math.round(+last.value) || n, a), n), s = Math.max(1, Math.round(+step.value) || 1);
          frames = [];
          for (let i = a; i <= b; i += s) frames.push(i - 1);
        }
        const count = frames ? frames.length : Math.max(2, Math.round(per));
        const amp = Math.min(Math.max(+swing.value || 20, 0), 180) * Math.PI / 180;
        const angle = k => turn.value === "spin" ? 2 * Math.PI * k / per : turn.value === "rock" ? amp * Math.sin(2 * Math.PI * k / per) : 0;
        const cw = app.canvas.clientWidth, ch = app.canvas.clientHeight, v = movieSize.value;
        let [w, h] = v === "view" ? [cw, ch] : v === "view2" ? [2 * cw, 2 * ch] : [Math.round(+v * 16 / 9), +v];
        if (format.value === "mp4") { w -= w % 2; h -= h % 2; }  // H.264 takes even sizes
        for (const x of [every, period, seconds]) x.style.display = turn.value === "none" ? "none" : "";
        for (const x of [by, swing, degrees]) x.style.display = turn.value === "rock" ? "" : "none";
        length.textContent = `${count} pictures of ${w} × ${h}: ${(count / f).toFixed(1)} s at ${f} a second`
          + (traj || turn.value === "spin" ? "" : " (one swing each way)");
        return { fps: f, frames, count, angle, w, h };
      };
      turn.onchange = () => { keep("turn", turn.value); plan(); };
      movieSize.onchange = () => { keep("movieSize", movieSize.value); plan(); };
      format.onchange = () => { keep("movie", format.value); plan(); };
      let filming = null;  // the movie being made: { stop } once Stop is pressed
      const film = button("Save Movie", async () => {
        if (filming) { filming.stop = true; return; }
        const job = filming = { stop: false };
        film.textContent = "Stop";
        const cam = app.camera, home = { rot: cam.rot, center: cam.center, frame: state.frame };
        let sink = null, said = null, moved = false;
        try {
          const p = plan(), mp = format.value === "mp4";
          if (!(p.w >= 16 && p.h >= 16)) throw new Error("the view is too small for a movie");
          const name = (state.title || app.currentModel()?.name || "boonza").replace(/[\s:/·+]+/g, "_").replace(/_+$/, "");
          // an MP4 has no see-through background: the view's stands in for it
          const transparent = !mp && back.value === "none";
          const bg = { white: [1, 1, 1], black: [0, 0, 0] }[back.value] || null;
          const dark = back.value === "black" || (!transparent && back.value !== "white" && document.body.classList.contains("dark"));
          const px = (+font.value || 8) / 8 * 11 * p.h / app.canvas.clientHeight;  // 8 pt: as large as on screen
          if (state.playing) app.play();
          while (state.loading) await new Promise(ok => setTimeout(ok, 10));
          sink = mp ? await h264(p.w, p.h, p.fps) : zipper();
          const digits = String(p.count).length;
          const ns = +between.value, timed = p.frames && clock.checked && ns > 0;
          const clockPx = (+clockFont.value || 16) / 8 * 11 * p.h / app.canvas.clientHeight;
          await app.withPictureScenes(async r => {
            for (let k = 0; k < p.count && !job.stop; k++) {
              if (p.frames) {
                moved = true;
                await app.setFrame(p.frames[k]);
                if (state.frame !== p.frames[k]) throw new Error(`frame ${p.frames[k] + 1} could not be shown: the movie stops there`);
                app.readAhead(p.frames.slice(k + 1, k + 4));
              }
              cam.rot = home.rot.slice(); cam.center = home.center.slice();
              cam.rotate(0, 1, 0, p.angle(k));
              const pic = r.picture(cam, p.w, p.h, { outline: outline.checked, ao: ao.checked, background: bg, transparent,
                                                     fog: fog.checked, quality: +quality.value });
              if (labels.checked) drawLabels(pic, px, dark);
              if (timed) drawTime(pic, timeText(p.frames[k] * ns, unit.value, +clockDigits.value), clockPx, dark, corner.value);
              if (mp) await sink.add(pic.getContext("2d").getImageData(0, 0, p.w, p.h).data);
              else {
                const png = await new Promise(ok => pic.toBlob(ok, "image/png"));
                sink.add(`${name}-${String(k + 1).padStart(digits, "0")}.png`, new Uint8Array(await png.arrayBuffer()));
              }
              app.message(`movie: picture ${k + 1} of ${p.count} drawn (Stop ends it)`);
              await breathe();  // the message, and a press of Stop
            }
          });
          if (job.stop) said = ["the movie was stopped: nothing saved"];
          else {
            const blob = await sink.finish(), file = mp ? `${name}.mp4` : `${name}-frames.zip`;
            sink = null;
            el("a", { href: URL.createObjectURL(blob), download: file }).click();
            said = [`saved ${file} to your downloads: ${p.count} pictures of ${p.w} × ${p.h}, `
              + (mp ? `${(p.count / p.fps).toFixed(1)} s` : `to join at ${p.fps} a second`) + `, ${(blob.size / 1e6).toFixed(1)} MB`];
          }
        } catch (e) { said = [e.message, true]; }
        sink?.cancel?.();
        cam.rot = home.rot; cam.center = home.center;
        filming = null; film.textContent = "Save Movie";
        if (moved) await app.setFrame(home.frame);
        app.message(...said);
        app.draw();
      }, "blue");
      body.append(el("h4", {}, "Movie"));
      if (traj) body.append(row(el("span", { className: "what" }, "frames"), first, el("span", {}, "to"), last, el("span", {}, "step"), step));
      if (traj) {
        body.append(row(clockLabel, between, el("span", {}, "ns a frame \u00b7 in"), unit));
        body.append(row(el("span", { className: "what" }, ""), el("span", {}, "size (pt)"), clockFont, el("span", {}, "decimals"), clockDigits));
        body.append(row(el("span", { className: "what" }, ""), el("span", {}, "at the"), corner));
      }
      body.append(row(el("span", { className: "what" }, "view"), turn, every, period, seconds, by, swing, degrees));
      body.append(row(el("span", { className: "what" }, "size"), movieSize, fps, el("span", {}, "pictures a second")));
      body.append(row(el("span", { className: "what" }, "file"), format));
      body.append(length, row(film));
      body.append(el("p", { className: "help" }, "Each picture is drawn as above (quality, background, outlines, labels), so a movie takes a "
        + "while: a second or so a picture at the larger sizes. The view turns about its upright axis. "
        + (canEncode() ? "" : "This browser has no video encoder for this page (it needs localhost or https), so the frames are saved for "
          + "another program to join: ffmpeg -framerate 30 -pattern_type glob -i '*.png' -pix_fmt yuv420p movie.mp4")));
      plan();
      fill();
    });
  }

  // the labels (atom labels, meters, pocket numbers) onto a picture, `px` pixels high
  function drawLabels(pic, px, dark) {
    const g = pic.getContext("2d");
    g.textAlign = "center"; g.textBaseline = "middle"; g.lineJoin = "round";
    for (const div of $("labels").children) {
      const v = app.camera.toView(JSON.parse(div.dataset.at));
      if (v[2] >= -0.5) continue;
      const [x, y] = app.camera.screen(v, pic.width, pic.height);
      const pocket = div.classList.contains("pocket"), meter = div.classList.contains("meter");
      const size = px * (pocket ? 1.3 : 1);
      g.font = `${pocket || meter ? "bold " : ""}${size}px Arial, Helvetica, sans-serif`;
      g.lineWidth = Math.max(1, size * 0.22);
      g.strokeStyle = dark ? "#000" : "#fff";
      g.fillStyle = meter ? (dark ? "#ffd34d" : "#a67c00") : dark ? "#fff" : "#000";
      g.strokeText(div.textContent, x, y);
      g.fillText(div.textContent, x, y);
    }
  }

  // the time of a movie's picture, `px` pixels high, at one of its corners or the
  // middle of its lower or upper edge (`at`: b or t, then l, c or r)
  function drawTime(pic, text, px, dark, at = "bl") {
    const g = pic.getContext("2d"), pad = px * 0.7;
    g.textAlign = { l: "left", c: "center", r: "right" }[at[1]];
    g.textBaseline = at[0] === "t" ? "top" : "alphabetic"; g.lineJoin = "round";
    g.font = `${px}px Arial, Helvetica, sans-serif`;
    g.lineWidth = Math.max(1, px * 0.18);
    g.strokeStyle = dark ? "#000" : "#fff";
    g.fillStyle = dark ? "#fff" : "#000";
    const x = { l: pad, c: pic.width / 2, r: pic.width - pad }[at[1]], y = at[0] === "t" ? pad : pic.height - pad;
    g.strokeText(text, x, y);
    g.fillText(text, x, y);
  }

  // a PNG with its resolution (a pHYs chunk after IHDR), so it places at its size in print
  function withDpi(png, dpi) {
    const chunk = new Uint8Array(21), view = new DataView(chunk.buffer), ppm = Math.round(dpi / 0.0254);
    view.setUint32(0, 9);
    chunk.set([0x70, 0x48, 0x59, 0x73], 4);  // "pHYs"
    view.setUint32(8, ppm); view.setUint32(12, ppm); chunk[16] = 1;  // per meter
    view.setUint32(17, crc32(chunk.subarray(4, 17)));
    const out = new Uint8Array(png.length + 21);
    out.set(png.subarray(0, 33)); out.set(chunk, 33); out.set(png.subarray(33), 54);
    return out;
  }

  // --- editing ----------------------------------------------------------------------

  // the one model the selected atoms are in
  function editTarget(need = 1) {
    const sel = app.selection();
    if (sel.length !== 1 || sel[0][1].length < need) {
      app.message(need === 1 ? "select atoms (in one model) first" : `select ${need} atoms first`, true);
      return null;
    }
    return sel[0];
  }
  // one edit at a time: one sent while another is still on the server would name
  // atoms by indices that edit is about to change
  let editing = false;
  async function serverEdit(m, url, body, topology = true) {
    if (editing) { app.message("an edit is still running: wait for it to finish", true); return null; }
    editing = true;
    try {
      const out = await app.post(url, { m: m.index, ...body });
      // charges alone changed: the page's own are set, the topology is not fetched again
      if (out.topology === false && out.charges && m.topo) for (const [a, q] of out.charges) m.topo.atoms.charge[a] = q;
      await app.reloadModel(m, out.topology ?? topology, out.was);
      return out;
    } catch (e) { failed(e); return null; }
    finally { editing = false; }
  }
  // an error that names atoms (the residues no force field could be made for): they
  // are selected and centered on, so what is wrong is seen and not only read
  function failed(e) {
    const m = e.atoms?.length ? state.models[e.m] : null;
    if (m && m.topo && !m.closed) {
      if (!m.shown) app.show([m], true);
      app.select(m, e.atoms.filter(a => a < m.topo.natoms));
      app.centerView();
      app.message(`${e.message}\nthose atoms are selected`, true);
    } else app.message(e.message, true);
  }
  // a formal charge set, and said: nothing else on the page shows that it happened
  async function setCharge(m, atoms, value) {
    const out = await serverEdit(m, "api/edit", { op: "charge", atoms, value, hydrogens: autoH() });
    if (!out?.charges) return out;
    const q = `${value > 0 ? "+" : ""}${value}`, n = out.charges.length, h = out.hydrogens || 0;
    app.message(`formal charge ${q} on ${n === 1 ? app.atomLabel(m, out.charges[0][0], false) : `${n} atoms`}`
      + (h ? `; ${Math.abs(h)} hydrogen${Math.abs(h) > 1 ? "s" : ""} ${h > 0 ? "added" : "removed"}` : ""));
    return out;
  }
  const autoH = () => localStorage.getItem("boonza.autoH") !== "0";
  // the model a command acts on: the selection's, else the current one
  function actingModel() {
    const m = app.selection()[0]?.[0] || app.currentModel();
    if (!m || m.closed || !m.topo) { app.message("no model: build one (Builder) or open one (File | Open)", true); return null; }
    return m;
  }
  async function edit(op, value) {
    const t = editTarget(op === "bond" ? 2 : 1);
    if (!t) return;
    const [m, atoms] = t;
    if (op === "bond" && atoms.length !== 2) { app.message("select the bond's two atoms", true); return; }
    if (op === "charge") { await setCharge(m, atoms, value); return; }
    await serverEdit(m, "api/edit", { op, atoms, value, hydrogens: op === "name" ? false : autoH() });
  }
  // Undo and Redo step back through one history of both kinds of change: how the
  // models look (their representations, labels and colors: kept here, as snapshots)
  // and edits to a model (atoms, bonds, positions: undone by the server)
  const REP_KEYS = ["id", "sel", "label", "style", "color", "on", "tinted", "material", "opacity", "custom", "version", "fresh"];
  const looks = new WeakMap();  // model -> { state, snap }: how it looked after the last step
  const steps = [], undone = [];
  let replaying = false;
  const snapshot = m => ({ reps: m.reps.map(r => ({ ...r, mask: r.mask.slice(), rgb: r.rgb?.slice() ?? null })),
                           labels: m.state.labels.slice(), color: m.color, tintAll: m.tintAll });
  const same = (a, b) => {
    if (a === b) return true;
    if (!a || !b || a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
    return true;
  };
  const sameLook = (m, snap) => m.color === snap.color && m.tintAll === snap.tintAll
    && same(m.state.labels, snap.labels) && m.reps.length === snap.reps.length
    && m.reps.every((r, k) => { const o = snap.reps[k]; return REP_KEYS.every(key => r[key] === o[key]) && same(r.mask, o.mask) && same(r.rgb, o.rgb); });
  const remember = step => {
    steps.push(step);
    if (steps.length > 50) steps.shift();
    undone.length = 0;
  };
  app.onRebuild = models => {
    if (replaying) return;
    const changed = [];
    for (const m of models) {
      if (!m.state) continue;
      const was = looks.get(m);
      if (was?.state === m.state && sameLook(m, was.snap)) continue;
      // a model loaded again after an edit starts afresh: the edit is its step
      if (was?.state === m.state) changed.push([m, was.snap]);
      looks.set(m, { state: m.state, snap: snapshot(m) });
    }
    if (changed.length) remember({ look: changed });
  };
  const reloadModel = app.reloadModel;
  app.reloadModel = async (m, topology, was = null, later = false) => {
    if (!replaying) remember({ edit: m, before: m.state ? snapshot(m) : null });
    const out = await reloadModel(m, topology, was, later);
    if (!later) markBuilderH();  // new hydrogens, and a state built again: mark them once more
    app.afterReload?.(m);  // atoms have moved: the Membrane Builder plans again around them
    return out;
  };
  // a model just loaded again takes a look its atoms fit (what an edit undone or redone had)
  function lookAgain(m, snap) {
    if (snap && m.state && snap.labels.length === m.state.labels.length) {
      m.reps = snap.reps.map(r => ({ ...r, mask: r.mask.slice(), rgb: r.rgb?.slice() ?? null }));
      m.state.labels.set(snap.labels);
      m.color = snap.color; m.tintAll = snap.tintAll;
      app.repsChanged(m);
    }
    if (m.state) looks.set(m, { state: m.state, snap: snapshot(m) });
  }
  function putLook(pairs) {  // the snapshots back; how the models look now, to go the other way
    const now = [];
    for (const [m, snap] of pairs) {
      const was = looks.get(m);
      if (m.closed || was?.state !== m.state || snap.labels.length !== m.state.labels.length) continue;
      now.push([m, was.snap]);
      lookAgain(m, snap);
    }
    return now;
  }
  async function undo(redo = false) {
    const from = redo ? undone : steps, to = redo ? steps : undone;
    const step = from.pop();
    if (!step) {
      if (redo) { app.message("nothing to redo"); return; }
      // nothing done here: what the server keeps (an edit from before, say)
      const m = actingModel();
      if (!m) return;
      replaying = true;
      try { if (await serverEdit(m, "api/undo", {})) { undone.push({ edit: m }); app.message("undone"); } } finally { replaying = false; }
      return;
    }
    replaying = true;
    try {
      if (step.look) {
        to.push({ look: putLook(step.look) });
        app.onModels?.();
      } else {
        const m = step.edit, now = m.state ? snapshot(m) : null;
        const out = await serverEdit(m, redo ? "api/redo" : "api/undo", {});
        if (!out) return;
        lookAgain(m, redo ? step.after : step.before);
        to.push({ ...step, [redo ? "before" : "after"]: now });
      }
      app.message(redo ? "redone" : "undone");
    } finally { replaying = false; }
  }
  async function deleteSelected() {
    const sel = app.selection();
    if (!sel.length) { app.message("nothing selected to delete: click atoms, drag a box, or use Select", true); return; }
    let gone = 0;
    for (const [m, ids] of sel) {
      if (ids.length === m.topo.natoms) { await closeModel(m); gone += ids.length; continue; }
      const out = await serverEdit(m, "api/edit", { op: "delete", atoms: ids, hydrogens: autoH() });
      if (!out) return;  // its error is showing
      gone += ids.length;
    }
    app.message(`deleted ${gone} atom${gone === 1 ? "" : "s"} (and their hydrogens) · Edit | Undo puts them back`);
  }
  async function hydrogens(what) {
    const m = actingModel();
    if (!m) return;
    const sel = app.selected(m);
    const A = m.topo.atoms;
    const pool = sel.length ? sel : app.range(m.topo.natoms);
    if (what === "delete") {
      const hs = pool.filter(a => A.element[a] === "H");
      if (hs.length) await serverEdit(m, "api/edit", { op: "delete", atoms: hs, hydrogens: false });
    } else if (!sel.length && m.topo.residues.kind.some(k => k === 1)) {
      // a protein: every hydrogen as the force field names it (templates), then ligands'
      const out = await busyEdit(m, "adding hydrogens from the force field's templates", { op: "protonate" });
      if (!out) return;
      const notes = [];
      if (out.backbone?.length) notes.push(`backbone completed for ${out.backbone.join(", ")}`);
      if (out.rebuilt.length) notes.push(`side chains built for ${out.rebuilt.join(", ")}`);
      if (out.ligand_charges?.length) notes.push(`charged as at pH 7: ${out.ligand_charges.join("; ")}`);
      if (out.alternates) notes.push(`${out.alternates} alternate-location atoms dropped`);
      if (out.incomplete.length) notes.push(`incomplete, left as they are: ${out.incomplete.join(", ")}`);
      if (out.skipped.length) notes.push(`${out.skipped.join(", ")} by valence (${out.ligand_hydrogens} H)`);
      app.message(`added ${out.hydrogens} hydrogens with ff19SB's names to ${out.residues} residues `
        + `(charged termini, Lys/Arg/Asp/Glu charged, His as HIE)${notes.length ? "; " + notes.join("; ") : ""}`,
        out.incomplete.length > 0);
    } else {
      const heavy = pool.filter(a => A.element[a] !== "H");
      if (heavy.length) await serverEdit(m, "api/edit", { op: "hydrogens", atoms: heavy });
    }
  }

  // restraints (Edit | Restraints): 0 free, 1 restrained, 2 frozen
  function constrain(kind) {
    const sel = app.selection();
    if (!sel.length && kind !== "freeall") { app.message("select atoms first", true); return; }
    if (kind === "freeall") for (const m of app.shownModels()) m.state.constraint.fill(0);
    for (const [m, ids] of sel) for (const a of ids) {
      if (kind === "unfix") { if (m.state.constraint[a] === 2) m.state.constraint[a] = 0; }
      else m.state.constraint[a] = { tether: 1, fix: 2, free: 0 }[kind];
    }
    const counts = constraintCounts(app.currentModel());
    app.message(`frozen ${counts.fixed}, restrained ${counts.tethered}`);
    // the panels that say what is held, and offer what moves only where nothing is
    if (panels.minimize) minimizePanel();
    if (panels.dynamics) dynamicsPanel();
  }
  // the restrained and frozen atoms, selected: nothing in the view marks them otherwise
  function selectConstrained() {
    app.clearSelection();
    for (const m of app.shownModels()) {
      const c = m.state.constraint, ids = app.range(c.length).filter(a => c[a]);
      if (ids.length) app.select(m, ids, "add");
    }
    app.rebuild(); app.onSelection();
  }
  // positional restraints, in the panels they act in (Edit | Restraints is the same)
  function restraintRows(body, m) {
    const c = constraintCounts(m);
    body.append(el("h3", {}, "Positional restraints"));
    body.append(row(button("Restrain Selection", () => constrain("tether")), button("Freeze Selection", () => constrain("fix"))));
    body.append(row(button("Release Selection", () => constrain("free")), button("Release All", () => constrain("freeall"))));
    if (c.fixed || c.tethered) {
      body.append(row(el("span", { className: "what" }, `${c.tethered} restrained, ${c.fixed} frozen`),
                      button("Select Them", selectConstrained)));
      body.append(el("p", { className: "help" }, "These atoms are what is held and the rest is free. Release All goes "
        + "back to the choices of what moves."));
    } else {
      body.append(el("p", { className: "help" }, "Select atoms (Ctrl-click takes a residue), then restrain them: each "
        + "is held by a spring to the position it has when the run starts, of the strength below; a frozen atom "
        + "does not move at all. With any set, they are what is held and everything else is free, in place of "
        + "the choices of what moves. Hydrogens are never held."));
    }
    return c;
  }
  function constraintCounts(m) {
    const c = m?.state?.constraint || [];
    let fixed = 0, tethered = 0;
    for (const x of c) { if (x === 2) fixed++; else if (x === 1) tethered++; }
    return { fixed, tethered };
  }

  // how the solvent is modelled; "rf" is what the minimizer has always done
  const SOLVENTS = [["rf", "Reaction field", "vacuum with a 12 Å reaction field at water's dielectric (ε 78.3): what OpenMM does with a cutoff, and what Minimize has always used"],
                    ["gb", "Implicit solvent", "Generalized Born (OBC2, Amber's mbondi2 radii) on top of it: burying a polar atom costs its desolvation, which a reaction field alone never charges for"],
                    ["vacuum", "Vacuum", "no screening at all (ε 1): salt bridges and charged groups pull far too hard"]];
  function solventChoice(body, store = "boonza.solvent") {
    let solvent = localStorage.getItem(store) || "rf";
    const choices = SOLVENTS.map(([key, label, why]) => {
      const b = button(label, () => {
        solvent = key;
        localStorage.setItem(store, key);
        choices.forEach(x => x.classList.toggle("armed", x === b));
      });
      b.title = why;
      b.classList.toggle("armed", key === solvent);
      return b;
    });
    body.append(el("p", { className: "help" }, "Solvent. There is no explicit water either way; "
      + "implicit solvent is the one that makes burying a polar group cost something."));
    body.append(row(...choices));
    return () => solvent;
  }

  // the force field of what Amber ff19SB has no template for (a ligand); GAFF2 is what
  // boonza md uses by default, OpenFF needs bash install.sh --openff
  const LIGAND_FFS = [["gaff-2.11", "GAFF2", "GAFF 2.11 from AmberTools, with AM1-BCC charges: boonza md's default"],
                      ["openff-2.2.1", "OpenFF 2.2.1", "OpenFF Sage 2.2.1 through openmmforcefields; it specifies AM1-BCC charges"],
                      ["openff-2.3.0", "OpenFF 2.3.0", "OpenFF Sage 2.3.0 through openmmforcefields; it specifies NAGL charges"]];
  const CHARGE_MODELS = [["auto", "Its own", "what the force field specifies: NAGL for OpenFF 2.3.0, AM1-BCC before it"],
                         ["am1bcc", "AM1-BCC", "AmberTools' sqm, at a conformer built from the bonds: seconds for a drug, minutes for a large ligand"],
                         ["nagl", "NAGL", "openff-nagl's graph network, trained on AM1-BCC: no quantum calculation, under a second at any size"]];
  // the choice as a request carries it; one the page no longer offers is GAFF2
  function ligandFF() {
    let ligandff = localStorage.getItem("boonza.ligandff");
    if (!LIGAND_FFS.some(([k]) => k === ligandff)) ligandff = "gaff-2.11";
    let charge_model = localStorage.getItem("boonza.chargeModel");
    if (!ligandff.startsWith("openff") || !CHARGE_MODELS.some(([k]) => k === charge_model)) charge_model = "auto";
    return { ligandff, charge_model };
  }
  const ligandFFName = (ligandff, charge_model = "auto") => {
    const name = LIGAND_FFS.find(([k]) => k === ligandff)?.[1] ?? ligandff;
    if (!String(ligandff).startsWith("openff")) return name;
    const q = charge_model === "auto" ? (ligandff === "openff-2.3.0" ? "nagl" : "am1bcc") : charge_model;
    return `${name}, ${q === "nagl" ? "NAGL" : "AM1-BCC"} charges`;
  };
  // what a Minimize or Dynamics message says of it: nothing for the default
  const ligandFFNote = body => (String(body.ligandff).startsWith("openff")
    ? `; ligands with ${ligandFFName(body.ligandff, body.charge_model)}` : "");
  const forceFieldName = () => { const f = ligandFF(); return `Amber ff19SB, ${ligandFFName(f.ligandff, f.charge_model)} for ligands`; };
  // every open panel's buttons show the one choice: each registers how to redraw its own
  const ligandFFArms = new Set();
  function ligandFFShown() {
    for (const arm of [...ligandFFArms]) if (!arm()) ligandFFArms.delete(arm);  // its panel closed
  }
  function ligandFFChoice(body) {
    const have = state.ligandffs || { names: {}, nagl: true };
    const missing = "not installed: bash install.sh --openff adds openmmforcefields, the OpenFF force fields and NAGL";
    const arm = () => {
      const { ligandff, charge_model } = ligandFF();
      ffs.forEach(([key, b]) => b.classList.toggle("armed", key === ligandff));
      const openff = ligandff.startsWith("openff");
      charges.forEach(([key, b]) => {
        b.classList.toggle("armed", openff ? key === charge_model : key === "am1bcc");
        b.disabled = !openff || (key === "nagl" && !have.nagl);
      });
      return body.isConnected;
    };
    const ffs = LIGAND_FFS.map(([key, label, why]) => {
      const b = button(label, () => {
        localStorage.setItem("boonza.ligandff", key);
        if (!key.startsWith("openff")) localStorage.setItem("boonza.chargeModel", "auto");
        ligandFFShown();
      });
      const there = have.names[key] !== false;
      b.title = there ? why : `${why} (${missing})`;
      b.disabled = !there;
      return [key, b];
    });
    const charges = CHARGE_MODELS.map(([key, label, why]) => {
      const b = button(label, () => {
        localStorage.setItem("boonza.chargeModel", key);
        ligandFFShown();
      });
      b.title = key === "nagl" && !have.nagl ? `${why} (${missing})` : why;
      return [key, b];
    });
    arm();
    ligandFFArms.add(arm);
    body.append(el("p", { className: "help" }, "Ligand force field: what a molecule Amber ff19SB has no template for gets. "
      + "OpenFF is for free ligands; one bonded to the protein, or a non-standard residue, takes GAFF2 beside it. "
      + "A model that carries its own force field (a boonza md run) keeps it."));
    body.append(row(...ffs.map(([, b]) => b)));
    body.append(row(el("span", { className: "what" }, "Charges"), ...charges.map(([, b]) => b)));
  }

  // what moves in each way to minimize; the rest is fixed
  const MIN_MODES = [["both", "Pocket + ligand", "the ligand and its pocket free"],
                     ["all", "Protein + ligand", "everything free"],
                     ["ligand", "Ligand", "the ligand free"],
                     ["pocket", "Pocket", "the pocket free, the ligand held"],
                     ["protein", "Protein", "the protein free, the ligand held"]];
  // what a mode's message says of what was held (nothing, when everything is free)
  const heldHow = (out, restraint) => (out.mobile === "all" ? "everything free"
    : `${MIN_MODES.find(([k]) => k === out.mobile)?.[2] ?? out.mobile}, `
      + (out.held_atoms ? `the rest's heavy atoms held (${restraint} kcal/mol/Å², moved at most ${out.held_max} Å)`
        : `the rest frozen (${out.fixed_atoms} atoms, none moved)`));
  // what becomes of the atoms a mode does not free: frozen where they are (hydrogens
  // too), or their heavy atoms on springs.  One choice, for Minimize and Dynamics both.
  const REST = [["frozen", "Frozen", "the rest does not move at all, hydrogens included"],
                ["springs", "Springs", "the rest's heavy atoms are held by springs of the strength below and its "
                  + "hydrogens are free: a crystal structure's strain can relax, and the rest moves a little "
                  + "(up to about 1 Å minimizing, more in dynamics)"]];
  const restNow = () => (localStorage.getItem("boonza.minRest") === "springs" ? "springs" : "frozen");
  // the row that chooses it; ``spring``: the restraint's row, shown while it is used
  function restRow(spring) {
    const show = () => { spring.style.display = restNow() === "springs" ? "" : "none"; };
    const choices = REST.map(([key, label, title]) => {
      const b = button(label, () => {
        localStorage.setItem("boonza.minRest", key);
        choices.forEach(x => x.classList.toggle("armed", x === b));
        show();
      });
      b.title = title;
      b.classList.toggle("armed", key === restNow());
      return b;
    });
    show();
    return row(el("span", { className: "what" }, "The rest"), ...choices);
  }
  // what preparing a model for the force field did, before a minimize or dynamics
  function preparedNote(p, model) {
    const notes = [];
    if (p.backbone?.length) notes.push(`backbone completed for ${p.backbone.join(", ")} (a charged terminus each)`);
    if (p.rebuilt?.length) notes.push(`side chains built for ${p.rebuilt.join(", ")}`);
    if (p.ligand_charges?.length) notes.push(`charged as at pH 7: ${p.ligand_charges.join("; ")}`);
    if (p.incomplete?.length) notes.push(`incomplete residues left as they are: ${p.incomplete.join(", ")}`);
    return `${model.name} prepared first: ${p.hydrogens} hydrogens (charged termini, Lys/Arg +, Asp/Glu −, His as HIE)`
      + (notes.length ? `; ${notes.join("; ")}` : "") + " (Edit | Undo takes it back). ";
  }
  async function minimize({ mode = null, restraint = null } = {}) {
    const m = actingModel();
    if (!m) return;
    if (!m.topo?.editable) { app.message("this model cannot be minimized", true); return; }
    mode = mode || localStorage.getItem("boonza.minMode") || "both";
    const c = m.state.constraint, body = { m: m.index, path: true, rem: localStorage.getItem("boonza.rem") === "1",
                                           solvent: localStorage.getItem("boonza.solvent") || "rf", ...ligandFF() };
    if (c.some(x => x)) {  // Edit | Restraints: those, not a mode
      body.restraint = restraint ?? +(localStorage.getItem("boonza.restraint") || 10);
      body.fixed = app.range(c.length).filter(a => c[a] === 2);
      body.tethered = app.range(c.length).filter(a => c[a] === 1);
    } else Object.assign(body, { mode, pocket: state.pocket, rest: restNow(), restraint: restraint ?? +(localStorage.getItem("boonza.restraint") || 10) });
    try {
      const out = await app.busy("minimizing (the first time sets up the force field)", () => app.post("api/minimize", body));
      // a model without hydrogens got them first (the receptor, or this one): its atoms changed
      const added = out.protonated && state.models[out.protonated.m];
      if (added && added !== m) await app.reloadModel(added, true);
      await app.reloadModel(m, added === m);
      const how = out.mobile === "constraints" ? `${out.fixed_atoms} frozen, ${out.held_atoms} restrained`
        : heldHow(out, body.restraint)
          + (out.receptor ? ` in ${out.receptor} (whose positions stay: every design shares it)` : "");
      const first = added ? preparedNote(out.protonated, added) : "";
      const rem = out.rem_energy_before !== undefined
        ? ` (after REM: soft E ${out.rem_energy_before} → ${out.rem_energy_after})` : "";
      app.message(`${first}Minimized: E ${out.energy_before} → ${out.energy_after} kJ/mol${rem}; ${how}`
        + (out.mobile_rmsd ? `; moved atoms RMSD ${out.mobile_rmsd} Å (largest ${out.mobile_max} Å)` : "")
        + (out.solvent && out.solvent !== "rf" ? `; ${out.solvent_how}` : "") + ligandFFNote(body));
      if (out.path) showPath(out.path, m);
    } catch (e) { failed(e); }
  }

  async function dynamics({ mode = null, restraint = null, picoseconds = null } = {}) {
    const m = actingModel();
    if (!m) return;
    if (!m.topo?.editable) { app.message("this model cannot be run", true); return; }
    mode = mode || localStorage.getItem("boonza.minMode") || "both";
    const ps = picoseconds ?? +(localStorage.getItem("boonza.mdPs") || 10);
    const T = +(localStorage.getItem("boonza.mdT") || 300);
    const c = m.state.constraint;
    const body = { m: m.index, path: true, picoseconds: ps, temperature: T,
                   solvent: localStorage.getItem("boonza.solvent") || "rf", ...ligandFF(),
                   minimize_first: localStorage.getItem("boonza.mdMin") !== "0" };
    if (c.some(x => x)) {
      body.restraint = restraint ?? +(localStorage.getItem("boonza.restraint") || 10);
      body.fixed = app.range(c.length).filter(a => c[a] === 2);
      body.tethered = app.range(c.length).filter(a => c[a] === 1);
    } else Object.assign(body, { mode, pocket: state.pocket, rest: restNow(), restraint: restraint ?? +(localStorage.getItem("boonza.restraint") || 10) });
    try {
      const out = await app.busy(`running ${ps} ps of dynamics`, () => app.post("api/dynamics", body));
      const added = out.protonated && state.models[out.protonated.m];
      if (added && added !== m) await app.reloadModel(added, true);
      await app.reloadModel(m, added === m);
      const how = out.mobile === "constraints" ? `${out.fixed_atoms} frozen, ${out.held_atoms} restrained`
        : heldHow(out, body.restraint);
      app.message(`${added ? preparedNote(out.protonated, added) : ""}${out.picoseconds} ps at ${out.temperature} K (${out.steps} steps): `
        + `E ${out.energy_before} → ${out.energy_after} kJ/mol, mean ${out.energy_mean}; ${how}`
        + (out.mobile_rmsd ? `; moved atoms RMSD ${out.mobile_rmsd} Å (largest ${out.mobile_max} Å)` : "")
        + `; ${out.solvent_how}` + ligandFFNote(body));
      if (out.path) showPath(out.path, m);
    } catch (e) { failed(e); }
  }

  // --- Analyze | Binding Energy: MM/GBSA of the ligand, nothing moved ------------------------
  // The frame shown, or every frame of a trajectory.  The force field is the file's when it
  // carries one (a boonza md run), else the one Minimize sets up, so a structure without
  // hydrogens gets them first and is reloaded.  A design with a receptor is scored in it.
  const GB_MODELS = ["GBn2", "OBC2", "OBC1", "HCT", "GBn"];
  async function gbsa({ all = false } = {}) {
    const m = actingModel();
    if (!m) return;
    const body = { m: m.index, model: localStorage.getItem("boonza.gbModel") || "GBn2",
                   salt: +(localStorage.getItem("boonza.gbSalt") || 0), frame: app.frameOf(m), all,
                   stride: +(localStorage.getItem("boonza.gbStride") || 1), ...ligandFF() };
    try {
      const out = await app.busy(all ? "MM/GBSA over the frames" : "MM/GBSA (the first time may set up the force field)",
                                 () => app.post("api/gbsa", body));
      const added = out.protonated && state.models[out.protonated.m];
      if (added && added !== m) await app.reloadModel(added, true);
      if (out.topology || added === m) await app.reloadModel(m, true);
      const f = v => (v > 0 ? "+" : "") + v.toFixed(1);
      const terms = `vdW ${f(out.vdw)}, elec ${f(out.elec)}, GB ${f(out.gb)}, SA ${f(out.sa)}`;
      const over = out.frames > 1
        ? ` over ${out.frames} frames (± ${out.sem.toFixed(1)}; best ${f(out.best)} at frame ${out.best_frame + 1}, second half ${f(out.late)})`
        : ` at frame ${body.frame + 1}`;
      app.message(`${added ? preparedNote(out.protonated, added) : ""}ΔG ${f(out.dg)} kcal/mol${over}: ${terms}; `
        + `${out.ligand_atoms} ligand atoms against ${out.receptor_atoms}`
        + (out.receptor ? ` of ${out.receptor}` : "") + ` (${out.how})`);
    } catch (e) { app.message(e.message, true); }
  }

  function gbsaPanel() {
    panel("gbsa", "Binding Energy (MM/GBSA)", body => {
      const m = app.currentModel();
      const store = (key, value) => localStorage.setItem(key, value);
      body.append(el("p", { className: "help" }, "Single-trajectory MM/GBSA: the energy of the frame as the complex, "
        + "the receptor alone and the ligand alone, the water replaced by a Generalized Born model; the difference "
        + "is what binding is worth. For ranking poses of one ligand in one protein, not an absolute binding free "
        + "energy. Nothing moves; the force field is the file's, or the one Minimize sets up."));
      const model = el("select", {});
      const chosen = localStorage.getItem("boonza.gbModel") || "GBn2";
      for (const k of GB_MODELS) model.append(el("option", { value: k, selected: k === chosen }, k));
      model.onchange = () => store("boonza.gbModel", model.value);
      const salt = el("input", { type: "number", value: localStorage.getItem("boonza.gbSalt") || 0, min: 0, step: 0.05, style: "width:60px" });
      salt.onchange = () => store("boonza.gbSalt", salt.value);
      body.append(row(el("span", { className: "what" }, "Model"), model,
                      el("span", { className: "what" }, "Salt"), salt, el("span", {}, "M")));
      ligandFFChoice(body);
      body.append(row(button("ΔG of this frame", () => gbsa(), "blue")));
      if ((m?.topo?.nframes ?? 1) > 1) {
        const stride = el("input", { type: "number", value: localStorage.getItem("boonza.gbStride") || 1, min: 1, step: 1, style: "width:60px" });
        stride.onchange = () => store("boonza.gbStride", stride.value);
        body.append(row(el("span", { className: "what" }, "Every"), stride, el("span", {}, "th frame"),
                        button("ΔG over the trajectory", () => gbsa({ all: true }), "blue")));
      }
      body.append(el("p", { className: "help" }, "Amber's GB models as OpenMM implements them (GBn2 is Amber's choice), "
        + "with Amber's radii read off the elements and bonds; the nonpolar term is 0.0072 kcal/mol/Å² times the "
        + "solvent-accessible area buried. Each frame is made whole and the ligand imaged beside the receptor first. "
        + "A design with a receptor is scored in it."));
    });
  }

  // --- the frames of a trajectory: whole, centered, superposed -------------------------
  // what boonza view --fit, --center, --glue and --no-whole set when it starts, changed
  // on the trajectory that is open
  function fitPanel() {
    const now = app.currentModel();
    const m = now?.sites ? state.models[now.sites.of] : now;  // a result of Binding Sites: its trajectory
    const usable = m?.topo && m.topo.nframes >= 2 && !m.closed;
    if (usable && !m.fitForm) {
      // not fitted yet: the fit offered is the protein's alpha carbons, or its backbone beads
      const g = m.topo.glue || {};
      m.fitForm = { fit: g.fit || g.backbone || "", center: g.center || "", glue: g.glue || "", whole: g.whole !== false };
    }
    panel("fit", "Align Trajectory", body => {
      if (!usable) {
        body.append(el("p", { className: "help" }, "This needs a trajectory: open the structure with one "
          + "(boonza view solvated.dms trajectory.dcd)."));
        return;
      }
      const form = m.fitForm, g = m.topo.glue || {};
      const field = (key, props = {}) => {
        const box = el("input", { value: form[key] ?? "", spellcheck: false, style: "flex:1;min-width:250px", ...props });
        box.oninput = () => { form[key] = box.value; };
        box.onkeydown = e => { if (e.key === "Enter") apply(); };
        return box;
      };
      const whole = el("input", { type: "checkbox", checked: form.whole });
      whole.onchange = () => { form.whole = whole.checked; };
      const apply = async (given = {}) => {
        const to = { whole: form.whole, center: String(form.center).trim(), fit: String(form.fit).trim(),
                     glue: String(form.glue).trim(), ...given };
        try {
          await app.busy("fitting the frames", () => app.post("api/glue", { m: m.index, ...to }));
          m.topo.glue = { backbone: m.topo.glue?.backbone, whole: to.whole, center: to.center || null, fit: to.fit || null, glue: to.glue || null };
          // the frames in hand were drawn the old way
          m.frames.clear(); await app.setFrame(state.frame);
          fitPanel();
          const moved = state.models.some(x => x.sites?.of === m.index && !x.closed);
          app.message((to.fit ? `every frame is superposed onto the first on ${to.fit}` : "the frames are not superposed")
            + (moved ? ". The binding sites found before were measured in the earlier fit: they no longer sit where they are drawn; find them again." : ""));
        } catch (e) { app.message(e.message, true); }
      };
      const what = text => el("span", { className: "what" }, text);
      body.append(el("p", { className: "help" }, "How every frame of this trajectory is drawn. Fit superposes each frame onto the first "
        + "on the atoms given, so the protein stays still and what moves is seen against it."),
        row(what("fit"), field("fit", { placeholder: "none, e.g. protein and name CA", title: "the atoms every frame is superposed on, onto the first frame (boonza view --fit)" })),
        row(what("center"), field("center", { placeholder: "none", title: "wrap the box around these atoms (boonza view --center)" })),
        row(what("glue"), field("glue", { placeholder: "none, e.g. protein", title: "keep the molecules touching these atoms together across the box, however the frame wrapped them (boonza view --glue)" })),
        row(what("whole"), el("label", {}, whole, " molecules split across the box are made whole")),
        row(button("Apply", () => apply(), "blue"), button("No Fit", () => apply({ fit: "" })),
            button("As Written", () => apply({ whole: false, center: "", fit: "", glue: "" }))),
        el("p", { className: "help" }, "Now: " + (g.fit ? `fitted on ${g.fit}` : "not fitted")
          + (g.center ? ` · centered on ${g.center}` : "") + (g.glue ? ` · ${g.glue} kept together` : "")
          + (g.whole === false ? " · molecules as the run wrote them" : " · molecules whole")
          + ". As Written draws the frames as they are in the file."));
    });
  }

  // --- binding sites: where the ligand goes over the trajectory shown ------------------
  //
  // boonza sites, run here on the trajectory that is open rather than read from a folder
  // it wrote: the sites as a table and as numbers in the view, and the density they were
  // found in as a map (mapsPanel).  One trajectory is one run, and the panel says so:
  // what the command says about runs agreeing is not here to be said.
  // Every box starts at what the analysis would use if left alone -- the selections worked
  // out for this system (a swim's probes are found by their chain), boonza sites' own
  // numbers, and the frame interval and temperature of the run the file came from when
  // its folder says -- so what is run is what is read, and changing one is editing it.
  const SITES_CHOICES = {
    rank: [["occupied", "how long it is held"], ["pocket", "the pocket: room and enclosure"],
           ["agreement", "how many copies chose it"], ["burial", "enclosure alone"]],
    radius: [["sigma", "spheres of half sigma"], ["rmin", "spheres of half rmin"], ["beads", "each atom or bead a point"],
             ["point", "the molecule one point"]],
    shell: [["center", "2 Å from a centre"], ["surface", "clear of the surfaces"], ["none", "no near edge"]],
  };
  // what a result's table can be put in order of, once it is found: [label, the number
  // a site is ranked by, larger first unless `up`].  The first four are boonza sites' own
  // rankings; the sites keep the numbers they were found with, whatever the order
  const SITES_ORDERS = {
    found: ["as found", null],
    occupied: ["occupied", s => s.occupancy],
    pocket: ["pocket (room × burial)", s => s.volume * s.burial],
    agreement: ["copies", s => s.copies],
    burial: ["burial", s => s.burial],
    volume: ["pocket volume", s => s.volume],
    arrivals: ["arrivals", s => s.arrivals],
    stay: ["residence time", s => s.residence_ns],
    dG: ["ΔG (most negative first)", s => s.dG, true],
  };
  async function sitesPanel() {
    // the model the analysis reads, and the result looked at: a result is a model of
    // its own (a sphere a site, its density shown with it), so the current model is
    // either one of those or the trajectory itself
    const now = app.currentModel();
    const result = now?.sites ? now : null;
    const m = result ? state.models[result.sites.of] : now;
    const usable = m?.topo && m.topo.nframes >= 2 && !m.closed;
    if (usable && !m.sitesForm) {
      try {
        const d = await app.getJSON(`api/sites_defaults?m=${m.index}`);
        m.sitesForm = { ...d, first: 1, last: d.nframes, stride: 1, interval_ns: d.interval_ns ?? "",
                        auto: { align: d.align, glue: d.glue, receptor: d.receptor } };
      } catch (e) { app.message(e.message, true); return; }
    }
    panel("sites", "Binding Sites", body => {
      body.append(el("p", { className: "help" }, "Where the ligand goes over this trajectory, as boonza sites finds it: "
        + "the places its centre is found many times more often than wandering through the box would explain, each "
        + "with the pocket it sits in. Every copy of the ligand counts."));
      if (!usable) {
        body.append(el("p", { className: "help" }, "This needs a trajectory: open the structure with one "
          + "(boonza view solvated.dms trajectory.dcd)."));
        return;
      }
      const form = m.sitesForm;
      const field = (key, props = {}) => {
        const box = el("input", { value: form[key] ?? "", spellcheck: false, ...props });
        box.oninput = () => { form[key] = box.value; };
        return box;
      };
      const wide = { style: "flex:1;min-width:250px" }, short = { type: "number", step: "any", style: "width:64px" };
      const ligand = field("ligand", { ...wide, title: "the ligand's atoms, every copy of it" });
      const align = field("align", { ...wide, title: "the atoms each frame is superposed on (boonza sites --fit)" });
      const glue = field("glue", { ...wide, title: "atoms whose molecules are made whole and kept together across the box in every frame: "
        + "a receptor of several chains is otherwise in several periodic images" });
      const receptor = field("receptor", { ...wide, title: "what a pocket is measured against: a site with no pocket in it is not reported" });
      // the others follow the ligand while they are still as they were worked out
      ligand.onchange = async () => {
        try {
          const d = await app.getJSON(`api/sites_defaults?m=${m.index}&ligand=${encodeURIComponent(ligand.value.trim())}`);
          for (const [key, box] of [["align", align], ["glue", glue], ["receptor", receptor]]) {
            if (form[key] === form.auto[key]) { form[key] = box.value = d[key]; }
            form.auto[key] = d[key];
          }
        } catch (e) { app.message(e.message, true); }
      };
      const choice = key => {
        const s = el("select");
        for (const [v, l] of SITES_CHOICES[key]) s.add(new Option(`${v} — ${l}`, v, false, v === form[key]));
        s.onchange = () => { form[key] = s.value; };
        return s;
      };
      const periodic = el("input", { type: "checkbox", checked: form.periodic !== false });
      periodic.onchange = () => { form.periodic = periodic.checked; };
      const find = button("Find the sites", async () => {
        try {
          const first = Math.max(1, Math.round(+form.first) || 1), last = Math.min(m.topo.nframes, Math.round(+form.last) || m.topo.nframes);
          const stride = Math.max(1, Math.round(+form.stride) || 1);
          const read = Math.ceil(Math.max(0, last - first + 1) / stride), began = performance.now();
          const out = await app.busy(`finding where the ligand goes over ${read} frames`, () => app.post("api/sites", {
            m: m.index, ligand: String(form.ligand).trim(), align: String(form.align).trim(), glue: String(form.glue).trim(),
            receptor: String(form.receptor).trim(),
            enrichment: form.enrichment, spacing: form.spacing, radius: form.radius, rank: form.rank, shell: form.shell,
            buried: form.buried, min_volume: form.min_volume, first: first - 1, last, stride,
            interval_ns: +form.interval_ns || null, temperature: form.temperature, hysteresis: form.hysteresis,
            periodic: form.periodic !== false }));
          // the result is a model of its own, current now: its table is what the panel shows
          for (const info of out.models.slice(state.models.length)) state.models.push(app.newModel(info, state.models.length));
          await app.addMaps(out.maps);
          const made = state.models[out.added[0]];
          if (made) { state.current = made.index; await app.show([made]); }
          // the frames are drawn as the sites were measured: the ones in hand are not
          if (out.refit) { m.frames.clear(); await app.setFrame(state.frame); } else app.rebuild();
          app.onModels();
          await sitesPanel();
          if (panels.maps) mapsPanel();
          const took = `${read} frames in ${((performance.now() - began) / 1000).toFixed(0)} s`;
          app.message(out.sites.length ? `${out.sites.length} binding site${out.sites.length === 1 ? "" : "s"} (${took}): click one in the table to go to it`
            : "no site: nowhere is the ligand found that much more often than bulk explains (a lower enrichment finds weaker ones)");
        } catch (e) { app.message(e.message, true); }
      }, "blue");
      const what = text => el("span", { className: "what" }, text), also = text => el("span", { className: "what", style: "width:auto;margin-left:8px" }, text);
      body.append(row(what("ligand"), ligand), row(what("fit"), align), row(what("glue"), glue), row(what("receptor"), receptor),
                  row(what("frames"), field("first", { ...short, min: 1, step: 1 }), el("span", {}, "to"), field("last", { ...short, min: 1, step: 1 }),
                      el("span", {}, "every"), field("stride", { ...short, min: 1, step: 1, style: "width:50px" })),
                  row(what("time step"), field("interval_ns", { ...short, min: 0, placeholder: "none", title: "ns between the trajectory's frames" }),
                      el("span", {}, form.from_run ? "ns between frames (the run's own setting)" : "ns between frames: with it, residence times and ΔG")),
                  row(what("enrichment"), field("enrichment", { ...short, min: 1 }), el("span", {}, "× bulk: how much more visited a site must be")));
      const more = el("details", { open: !!form.more });
      more.ontoggle = () => { form.more = more.open; };
      more.append(el("summary", { className: "help", style: "cursor:pointer" }, "More options (boonza sites' own, at its defaults)"),
                  row(what("rank by"), choice("rank")),
                  row(what("occupancy"), choice("radius")),
                  row(what("pocket edge"), choice("shell")),
                  row(what("grid"), field("spacing", { ...short, min: 0.25 }), el("span", {}, "Å"),
                      also("buried"), field("buried", { ...short, min: 0, max: 1, title: "how enclosed a pocket must be: 0 open water, 1 shut in" }),
                      also("smallest"), field("min_volume", { ...short, min: 0, title: "the smallest pocket reported" }), el("span", {}, "Å³")),
                  row(what("for rates"), field("temperature", { ...short, min: 1 }), el("span", {}, "K"),
                      also("leave at"), field("hysteresis", { ...short, min: 1, title: "a copy leaves a site at this many times the distance it enters at" }),
                      el("span", {}, "× the way in")),
                  row(el("label", {}, periodic, " the box is periodic")));
      body.append(more, row(find, button("Defaults", async () => { m.sitesForm = null; await sitesPanel(); })));
      const others = app.live().filter(x => x.sites && x.sites.of === m.index);
      if (!result) {
        if (others.length) body.append(el("p", { className: "help" }, `${others.length} result${others.length === 1 ? "" : "s"} of this trajectory `
          + "in the models' list (binding sites): click one for its table; its box shows and hides its sites and their density."));
        return;
      }
      const got = result.sites;
      const num = (v, d = 1) => v === null || v === undefined ? "–" : Number(v).toFixed(d);
      const rates = got.interval_ns != null;
      const heads = [["site", "as numbered in the view"], ["occupied", "share of the frames in which a copy is here"],
        ["pocket Å³", "the room of the pocket it sits in"], ["burial", "how enclosed that pocket is: 1 shut in, 0 open water"],
        ["copies", "ligand copies that visited"], ["arrivals", "separate visits: leaving and coming back counts twice"],
        ...(rates ? [["stay ns", "residence time, from completed departures"], ["ΔG", "kcal/mol, from the site's occupancy: RT ln of the free ligand concentration times the time the site is empty over the time it is occupied"]] : [])];
      // the order of the table: boonza sites' rankings and the other columns, chosen here
      // or by a click on a heading (again: the other way round)
      const order = result.sitesOrder || (result.sitesOrder = { by: "found", flip: false });
      const [, measure, up] = SITES_ORDERS[order.by] || SITES_ORDERS.found;
      const listed = got.sites.map((s, k) => [s, k]);
      if (measure) {
        const value = s => { const v = measure(s); return v === null || v === undefined || Number.isNaN(v) ? null : v; };
        listed.sort(([a, i], [b, j]) => {
          const x = value(a), y = value(b);
          if (x === null || y === null) return x === y ? i - j : x === null ? 1 : -1;  // what was not measured: last
          return ((up ? x - y : y - x) || i - j) * (order.flip ? -1 : 1);
        });
      } else if (order.flip) listed.reverse();
      const sortBy = by => { order.flip = order.by === by ? !order.flip : false; order.by = by; sitesPanel(); };
      const column = { site: "found", occupied: "occupied", "pocket Å³": "volume", burial: "burial", copies: "agreement", arrivals: "arrivals",
                       "stay ns": "stay", "ΔG": "dG" };  // fmt: skip
      const table = el("table", { className: "sites-table" });
      table.append(el("tr", {}, ...heads.map(([h, title]) => {
        const th = el("th", { title: `${title} — click to order the table by it` }, h + (order.by === column[h] ? (order.flip ? " ▲" : " ▼") : ""));
        th.onclick = () => sortBy(column[h]);
        return th;
      })));
      listed.forEach(([s, k]) => {
        const cells = [k, `${(100 * s.occupancy).toFixed(1)}%`, s.volume ? num(s.volume, 0) : "–", s.volume ? num(s.burial, 2) : "–",
          s.copies, s.arrivals, ...(rates ? [num(s.residence_ns, 1), s.dG == null ? "–" : `${s.dG > 0 ? "+" : ""}${num(s.dG, 2)}`] : [])];
        const tr = el("tr", { title: (s.rates || (rates && s.dG == null ? "no ΔG: the site is never empty, or never entered, in this trajectory. " : ""))
          + `click: frame ${s.frame + 1}, where a copy sits in it, with the pocket's atoms selected` }, ...cells.map(c => el("td", {}, String(c))));
        tr.onclick = async () => {
          await app.setFrame(s.frame);
          app.select(m, s.pocket, "set");
          app.flyTo(s.center, 14);
        };
        table.append(tr);
      });
      const ranking = el("select", { title: "the order of the table; the sites keep the numbers they were found with" });
      for (const [key, [label]] of Object.entries(SITES_ORDERS)) {
        if ((key === "stay" || key === "dG") && !rates) continue;
        ranking.add(new Option(label, key, false, key === order.by));
      }
      ranking.onchange = () => { order.by = ranking.value; order.flip = false; sitesPanel(); };
      const numbers = el("input", { type: "checkbox", checked: state.siteNumbers });
      numbers.onchange = () => toggleSiteNumbers(numbers.checked);
      const notes = [`${got.frames} of ${got.of} frames read, ${got.copies} ligand cop${got.copies === 1 ? "y" : "ies"}; `
        + `${(100 * got.bulk).toFixed(0)}% of their time in bulk.`];
      if (got.drift && got.drift[1] >= 2) notes.push(`The protein moved up to ${got.drift[1].toFixed(1)} Å from the first frame once superposed: `
        + "its pockets are measured against a shape it no longer has.");
      notes.push("One trajectory is one run: nothing here says whether another run would agree. boonza sites pools runs.");
      if (got.refit) notes.push(`The frames are now drawn as they were measured (molecules whole, the receptor kept together, fitted on ${got.align}), so a site stays where it is drawn.`);
      const ran = got.settings || {};
      const how = `Found with: ligand ${got.ligand} · fit ${got.align} · glue ${got.glue} · receptor ${got.receptor} · enrichment ${got.enrichment} · `
        + `frames ${got.first + 1} to ${got.last} every ${got.stride} · ranked by ${ran.rank} · ${ran.radius} occupancy · `
        + `${ran.shell} edge · grid ${ran.spacing} Å` + (got.interval_ns ? ` · ${got.interval_ns} ns between the frames read` : "");
      body.append(el("h4", {}, result.name),
                  row(el("span", { className: "what" }, "order by"), ranking,
                      el("label", { style: "margin-left:10px" }, numbers, " site numbers in the view")),
                  table, el("p", { className: "help" }, notes.join(" ")),
                  el("p", { className: "help" }, how),
                  row(button("Density level…", () => mapsPanel())));
    });
  }

  // --- a minimization played back: the atoms as they moved, the energy by iteration ----------
  let playback = null;
  function stopPath() {
    if (!playback) return;
    clearInterval(playback.timer);
    playback.restore();
    playback = null;
  }
  function showPath(path, m) {
    stopPath();
    const parts = path.models.map(x => ({ ...x, model: state.models[x.m] })).filter(x => x.model?.pos);
    if (!parts.length || path.iterations.length < 2) return;
    // where each model is now (after the minimization), and what playback last drew
    const base = parts.map(x => x.model.pos), drawn = parts.map(x => x.model.pos);
    const last = path.iterations.length - 1;
    const ran = (path.stages || [])[0]?.[0] === "dynamics";  // a run, not a minimization
    const E = path.energy, eMin = Math.min(...E.map(([, e]) => e)), eMax = Math.max(...E.map(([, e]) => e));
    const energyAt = it => { let e = E[0][1]; for (const [k, v] of E) { if (k > it) break; e = v; } return e; };
    const pb = { frame: last, timer: null };
    pb.restore = () => {  // back to where they ended, unless something else moved them since
      parts.forEach((x, k) => { if (x.model.pos === drawn[k]) x.model.pos = base[k]; });
      app.rebuild();
    };
    playback = pb;
    // the energy on a log scale above its lowest, so the long tail shows past the first drop
    const W = 340, H = 170, L = 50, R = 8, T = 8, B = 22;
    const itMax = path.iterations[last] || 1;
    const x = it => L + it / itMax * (W - L - R);
    const y = e => T + (1 - Math.log10(e - eMin + 1) / Math.log10(eMax - eMin + 1 || 10)) * (H - T - B);
    const curve = E.map(([k, e], i) => `${i ? "L" : "M"}${x(k).toFixed(1)},${y(e).toFixed(1)}`).join("");
    const div = el("div", { className: "plot" });
    div.innerHTML = `<svg viewBox="0 0 ${W} ${H}"><text x="4" y="${T + 8}">${Math.round(eMax)}</text>`
      + `<text x="4" y="${H - B}">${Math.round(eMin)}</text><text x="${W - R}" y="${H - 8}" text-anchor="end">${itMax}</text>`
      + `<text x="${L}" y="${H - 8}">0</text><text x="${(L + W) / 2}" y="${H - 8}" text-anchor="middle">${ran ? "step" : "iteration"}</text>`
      + (path.stages || []).slice(1).map(([name, k]) => `<line x1="${x(k)}" x2="${x(k)}" y1="${T}" y2="${H - B}" `
        + `stroke="rgba(128,128,128,0.6)" stroke-dasharray="3,3"/><text x="${x(k) + 3}" y="${T + 18}">${name}</text>`).join("")
      + ((path.stages || []).length > 1 ? `<text x="${L + 3}" y="${T + 18}">${path.stages[0][0]}</text>` : "")
      + `<path d="${curve}" fill="none" stroke="#f08c00" stroke-width="1.8"/>`
      + `<line class="now" y1="${T}" y2="${H - B}" stroke="#2e7d32" stroke-width="1.5"/></svg>`;
    const svg = div.querySelector("svg"), now = svg.querySelector(".now");
    const slider = el("input", { type: "range", min: 0, max: last, value: last, style: "width:240px" });
    const label = el("span", {});
    const play = button("▶ Play", () => {
      if (pb.timer) { clearInterval(pb.timer); pb.timer = null; play.textContent = "▶ Play"; return; }
      if (pb.frame >= last) show(0);
      play.textContent = "❚❚ Pause";
      pb.timer = setInterval(() => {
        if (pb.frame >= last) { clearInterval(pb.timer); pb.timer = null; play.textContent = "▶ Play"; return; }
        show(pb.frame + 1);
      }, 80);
    });
    function show(f) {
      pb.frame = f;
      parts.forEach((x, k) => {
        const out = base[k].slice(), xyz = x.frames[f];
        x.atoms.forEach((a, i) => { out[3 * a] = xyz[3 * i]; out[3 * a + 1] = xyz[3 * i + 1]; out[3 * a + 2] = xyz[3 * i + 2]; });
        x.model.pos = drawn[k] = out;
      });
      app.rebuild();
      const it = path.iterations[f];
      now.setAttribute("x1", x(it)); now.setAttribute("x2", x(it));
      slider.value = f;
      label.textContent = `${ran ? "step" : "iteration"} ${it} · E ${energyAt(it).toFixed(1)} kJ/mol`;
    }
    slider.oninput = () => show(+slider.value);
    svg.onclick = e => {  // the frame nearest the iteration clicked
      const r = svg.getBoundingClientRect(), it = ((e.clientX - r.left) / r.width * W - L) / (W - L - R) * itMax;
      let f = 0;
      path.iterations.forEach((k, i) => { if (Math.abs(k - it) < Math.abs(path.iterations[f] - it)) f = i; });
      show(f);
    };
    const pn = panel("minpath", `${ran ? "Dynamics" : "Minimization"} of ${m.name}`, body => {
      body.append(div, row(play, slider), row(label));
      body.append(el("p", { className: "help" }, `Potential energy (kJ/mol, log scale above the lowest) by ${ran ? "step of the run" : "iteration of the minimizer"}; `
        + "the atoms as they were at that point. Click the plot or drag the slider; "
        + `closing this puts them where the ${ran ? "run" : "minimization"} ended.`
        + ((path.stages || []).length > 1 ? " With REM the first stage's energy is the soft one, not the force field's." : "")));
    });
    pn.querySelector(".title button").addEventListener("click", stopPath);
    show(last);
  }

  function measureMeter() {
    const t = editTarget(2);
    if (!t) return;
    const [m, atoms] = t;
    if (atoms.length > 4) { app.message("a measurement is 2, 3 or 4 atoms", true); return; }
    state.meters.push({ model: m, atoms: orderChain(m, atoms) });
    app.rebuild();
  }

  // selected atoms in the order of the bonds between them (selection order is lost)
  function orderChain(m, atoms) {
    if (atoms.length < 3) return atoms;
    const set = new Set(atoms), nb = a => m.topo.bondsOf[a].filter(b => set.has(b));
    const end = atoms.find(a => nb(a).length === 1);
    if (end === undefined) return atoms;
    const out = [end];
    while (out.length < atoms.length) {
      const next = nb(out[out.length - 1]).find(b => !out.includes(b));
      if (next === undefined) return atoms;
      out.push(next);
    }
    return out;
  }

  // --- menu bar ------------------------------------------------------------------------

  const menus = {
    File: () => [
      { label: "Open…", run: openPanel, key: "Ctrl O" },
      { label: "Open from This Computer…", run: browse },
      { label: "Fetch from PDB…", run: fetchPanel },
      "-",
      { label: "Save Model…", run: savePanel, key: "Ctrl S" },
      { label: "Download", sub: () => DOWNLOADS.map(([fmt, label]) => ({ label, run: () => download(fmt) })) },
      { label: "Save Session…", run: saveSessionPanel },
      "-",
      { label: "Render Picture…", run: renderPanel },
      "-",
      { label: "Close Model", run: () => closeModel() },
    ],
    Edit: () => [
      { label: "Undo", run: () => undo(), key: "Ctrl Z" },
      { label: "Redo", run: () => undo(true), key: "Ctrl Y" },
      "-",
      { label: "Delete", run: deleteSelected, key: "Del" },
      { label: "Copy SMILES", run: copySmiles, key: "Ctrl C" },
      { label: "Copy Sequence", run: () => copySequence(!!sequenceText(true)),
        off: () => !sequenceText(false) },
      { label: "Rename Residue or Chain…", run: relabelPanel },
      "-",
      { label: "Hydrogens", sub: [
        { label: "Add Hydrogens", run: () => hydrogens("add") },
        { label: "Delete Hydrogens", run: () => hydrogens("delete") },
      ] },
      { label: "Restraints", sub: constrainItems },
      { label: "Set Selection as Ligand", run: chooseLigand },
    ],
    Select: selectItems,
    View: viewItems,
    Build: () => [
      { label: "Molecule Builder", run: builderPanel, checked: () => !$("ldock").hidden && dockTab === "builder" },
      { label: "Protein Builder", run: () => openDock("protein"), checked: () => !$("ldock").hidden && dockTab === "protein" },
      { label: "Membrane Builder…", run: () => membranePanel(), checked: () => !!panels.membrane },
      { label: "Clean Up Geometry", run: cleanUp },
      { label: "Join Overlapping Pieces", run: joinPieces, off: () => !app.currentModel()?.topo?.overlaps },
      { label: "Turn About Helix Axis", run: () => helixBar(), checked: () => !$("helixbar").hidden },
      "-",
      { label: "Superpose Models…", run: () => alignPanel(), off: () => app.live().length < 2 },
    ],
    Analyze: () => [
      { label: "Assign Force Field", run: assignForceField },
      { label: "Minimize…", run: minimizePanel },
      { label: "Minimize Ligand Only", run: () => minimize({ mode: "ligand" }) },
      { label: "Dynamics…", run: dynamicsPanel },
      { label: "Binding Energy (MM/GBSA)…", run: gbsaPanel },
      { label: "Binding Sites (Free Binding)…", run: () => sitesPanel(), off: () => app.nframes() < 2 },
      { label: "Torsion Profile…", run: () => profilePanel() },
      { label: "Ramachandran Plot…", run: () => ramaPanel() },
      "-",
      { label: "Contacts", run: toggleContacts, checked: () => state.contacts },
      { label: "Hydrogen Bonds…", run: hbondPanel, checked: () => !!state.hbonds },
      { label: "Measure", sub: measureItems },
      "-",
      { label: "Trajectory Player", run: () => { $("player").hidden = app.nframes() < 2; },
        off: () => app.nframes() < 2 },
      { label: "Align Trajectory (Fit, Center)…", run: () => fitPanel(), checked: () => !!panels.fit, off: () => app.nframes() < 2 },
    ],
    Window: () => [
      { label: "Models and Representations", run: toggleSide, checked: () => !$("window").classList.contains("nomodels") },
      { label: "Sequence", run: () => toggleSequence(), checked: () => !$("seqbar").hidden },
      { label: "Builder", run: builderPanel, checked: () => !$("ldock").hidden },
      { label: "Density Maps…", run: () => mapsPanel() },
      { label: "Command Line", run: () => openCLI(), key: "Space" },
      { label: "Python Console", run: togglePython, key: "`", off: () => !app.PYTHON },
    ],
    Help: () => [
      { label: "Mouse…", run: () => mousePanel() },
      { label: "Keys…", run: () => app.message("Space: command line · Ctrl Z / Ctrl Y: undo, redo · Del: delete · ←/→: frames · ↑/↓: next model · R: reset the view · W: fit all · F12: full screen · Esc: close menus, put a message away, else select none") },
    ],
  };
  // restraints for Minimize: 0 free, 1 restrained (a spring to where it is), 2 frozen
  const constrainItems = () => [
    { label: "Restrain Selection", run: () => constrain("tether") },
    { label: "Freeze Selection", run: () => constrain("fix") },
    { label: "Unfreeze Selection", run: () => constrain("unfix") },
    { label: "Release Selection", run: () => constrain("free") },
    "-",
    { label: "Release All", run: () => constrain("freeall") },
  ];
  const measureItems = () => [
    { label: "Measure Selection (2-4 atoms)", run: measureMeter },
    { label: "Clear Measurements", run: () => { state.meters = []; app.rebuild(); } },
  ];

  for (const [name, items] of Object.entries(menus)) {
    const t = el("div", { className: "menutitle" }, name);
    t.onclick = () => {
      const open = t.classList.contains("open");
      closeMenus();
      if (open) return;
      t.classList.add("open");
      const r = t.getBoundingClientRect();
      menu(items, r.left, r.bottom + 4);
    };
    t.onmouseenter = () => { if (document.querySelector(".menutitle.open") && !t.classList.contains("open")) t.click(); };
    $("menus").append(t);
  }

  // the models open, for the popup
  function modelItems() {
    return [
      ...app.live().map(m => ({ label: m.name, checked: () => m.shown,
                                run: () => { app.state.current = m.index; app.show([m], !m.shown); } })),
      "-",
      { label: "Models and Representations", run: toggleSide },
    ];
  }

  async function chooseLigand() {
    const t = editTarget();
    if (!t) return;
    const [m, atoms] = t;
    try {
      const out = await app.post("api/set_ligand", { m: m.index, atoms });
      m.topo.ligand = out.ligand;
      if (out.reps) {  // the defaults name the old ligand in their selections
        m.topo.reps = out.reps;
        m.reps = [];
        app.applyReps(m, await Promise.all(app.pocketReps(m.topo, out.reps).map(async r =>
          ({ ...r, ids: r.ids || await serverSelect(m, r.sel) }))));
        app.repsChanged(m);
      }
      app.message("ligand chosen: Focus on Ligand, Binding Site, contacts and Minimize use it");
      await app.refreshContacts();
      app.rebuild();
    } catch (e) { app.message(e.message, true); }
  }

  // --- popup menu (right button) -------------------------------------------------------------

  // what an atom is, with its force field: index, charge, sigma, epsilon, type
  app.describeAtom = async (m, a) => {
    const fc = m.topo.atoms.charge?.[a] ?? 0;
    const label = `${app.atomLabel(m, a)} · formal charge ${fc > 0 ? "+" : ""}${fc}`;
    app.message(label);
    try {
      const info = await app.getJSON(`api/atom?m=${m.index}&a=${a}`);
      const ff = info.charge === undefined
        ? "  · no force field yet (Minimize, or Analyze | Assign Force Field, gives one)"
        : `  · partial charge ${info.charge.toFixed(4)} e · σ ${info.sigma?.toFixed(3) ?? "–"} Å · ε ${info.epsilon?.toFixed(4) ?? "–"} kcal/mol`
          + `${info.type ? ` · type ${info.type}` : ""}${info.force_field === "assigned" ? ` (Amber ff19SB/${ligandFFName(info.ligandff ?? "gaff-2.11").split(",")[0]})` : ""}`;
      app.message(`${label}${ff}`);
    } catch (e) { /* the label alone */ }
  };
  async function assignForceField() {
    const m = actingModel();
    if (!m) return;
    if (!m.topo?.editable) { app.message("this model has no atoms to assign a force field to", true); return; }
    try {
      await app.busy(`assigning the force field (${forceFieldName()})`, () => app.post("api/assign_ff", { m: m.index, ...ligandFF() }));
      const sel = app.selected(m);
      if (sel.length === 1) await app.describeAtom(m, sel[0]);
      else app.message(`force field assigned (${forceFieldName()}): click an atom to see its charge, σ and ε`);
    } catch (e) { app.message(e.message, true); }
  }

  // delete these atoms of a model: all of them closes it
  async function removeAtoms(m, ids, what) {
    if (ids.length >= m.topo.natoms) { await closeModel(m); return; }
    const out = await serverEdit(m, "api/edit", { op: "delete", atoms: ids, hydrogens: autoH() });
    if (out) app.message(`deleted ${what} (${ids.length} atoms) · Edit | Undo puts it back`);
  }
  // the atoms of what a right click landed on: its atom, residue, molecule
  function clicked(hit) {
    if (!hit) return null;
    const m = hit.model, A = m.topo.atoms;
    const a = hit.atom ?? hit.atoms?.[0] ?? m.topo.residues.trace[hit.residue];
    if (a === undefined || a < 0) return null;
    const r = A.residue[a], R = m.topo.residues;
    // the molecule as double-click takes it: bonded atoms of its kind (a heme on its
    // histidine is the heme, not the chain)
    const molecule = app.range(m.topo.natoms).filter(b => A.fragment[b] === A.fragment[a] && A.class[b] === A.class[a]);
    return { m, a, residue: m.topo.residueAtoms[r], molecule, resName: `${R.name[r]}${R.resid[r]}`,
             molName: molecule.length === m.topo.residueAtoms[r].length ? `${R.name[r]}${R.resid[r]}` : `molecule of ${R.name[r]}${R.resid[r]}` };
  }

  // Set as Ligand: the selection when there is one (a residue chosen stays that
  // residue, a whole fragment stays the fragment), the molecule under the cursor
  // otherwise.  Selecting the molecule over a selection was how choosing one
  // protein residue turned its whole chain into the ligand, chain and all.
  function ligandPick(c) {
    const item = ligandItem(c.m);
    if (!item) return { label: `Set ${c.molName} as Ligand`, pick: () => app.select(c.m, c.molecule) };
    return { label: item.label, pick: () => {} };
  }
  // the same item wherever a selection is right-clicked -- the view, the sequence,
  // the selection's and a model's row in the list: what is selected in ``m``, named,
  // becomes the ligand.  Nothing selected in it: no item.
  function ligandItem(m) {
    const sel = m?.topo && app.selection().find(([model, ids]) => model === m && ids.length);
    if (!sel) return null;
    const R = m.topo.residues, of = m.topo.atoms.residue;
    const res = [...new Set(sel[1].map(k => of[k]))];
    const what = sel[1].length === m.topo.natoms ? "everything"
      : res.length === 1 ? `${R.name[res[0]]}${R.resid[res[0]]}`
      : `${res.length} selected residues`;
    return { label: `Set ${what} as Ligand`, run: chooseLigand };
  }
  // for a menu: the item, or nothing
  const ligandItems = m => (i => (i ? [i] : []))(ligandItem(m));

  // Set Chirality: R/S for any centre, D/L as well on an amino acid's alpha carbon.
  // What it is now is shown, so it is clear what is being turned over, and an atom
  // that is no stereocentre says so rather than offering an edit that cannot work.
  async function chiralityPanel(m, a) {
    let info;
    try {
      info = await app.getJSON(`api/stereocentre?m=${m.index}&a=${a}`);
    } catch (e) { app.message(e.message, true); return; }
    const name = m.topo.atoms.name[a];
    panel("chirality", `Chirality of ${name}`, body => {
      if (info.error) {
        body.append(el("p", { className: "help" }, info.error));
        return;
      }
      const now = info.cip, dl = info.dl;
      body.append(el("p", { className: "what" },
        now ? `${name} is ${now}${dl ? ` — ${dl}` : ""}` : `${name} has no configuration assigned`));
      const set = async want => {
        try {
          const out = await app.post("api/set_chirality", { m: m.index, atom: a, want });
          await app.reloadModel(m, false);
          app.message(out.changed
            ? `${name}: ${out.was} → ${out.is}, ${out.moved} atoms moved (Edit | Undo takes it back)`
            : `${name} is already ${out.is}`);
          if (panels["chirality"]) { panels["chirality"].remove(); delete panels["chirality"]; }
        } catch (e) { app.message(e.message, true); }
      };
      if (!now) {
        body.append(el("p", { className: "help" }, "RDKit assigns it none: its four branches "
          + "are not all different, or it has fewer than four."));
        return;
      }
      body.append(row(...["R", "S"].map(w => button(w, () => set(w), w === now ? "blue" : ""))));
      if (info.alpha) {
        body.append(el("p", { className: "help" }, "An alpha carbon, so D and L name it too "
          + "(L is S for every amino acid but cysteine, whose sulfur outranks its carboxyl)."));
        body.append(row(...["D", "L"].map(w => button(w, () => set(w), w === dl ? "blue" : ""))));
      }
      body.append(el("p", { className: "help" }, "Amber is what it is now; click the other to "
        + "turn it over. Its two smallest branches are swapped — "
        + `here ${info.branches.map(b => b.length).join(", ")} atoms — rigidly, by the half turn `
        + "about their bisector, so bond lengths and angles inside them are kept; the rest is "
        + "then relaxed with the centre held. If it does not come out as asked, nothing is "
        + "changed."));
    });
  }

  app.popup = (x, y, hit = null) => menu(() => [
    ...(c => c ? [
      { label: `${c.molName}${hit.atom !== undefined ? ` · ${c.m.topo.atoms.name[c.a]}` : ""}`, off: () => true },
      { label: "Select Molecule", run: () => app.select(c.m, c.molecule) },
      // what is selected becomes the ligand, as chooseLigand already takes it: a
      // residue stays that residue.  Only with nothing selected does the molecule
      // under the cursor stand in, which is what clicking a ligand means
      (p => ({ label: p.label, run: () => { p.pick(); chooseLigand(); } }))(ligandPick(c)),
      // The selected part, when one is selected, and the atom under the cursor
      // otherwise: in a structure of a thousand superposed parts the cursor atom is
      // one of dozens within a few A of it, so a selection is what was meant.  The
      // item names the part either way, before it is clicked.
      // a triage folder written with --all-frames has each run's first and last frame
      // beside its pose (the frame that stands for the run): any of the three
      ...(c.m.topo.sources ? [(t => (c.m.topo.source_frames?.length
        ? { label: `Open Source of ${t.name}`, sub: [
            { label: "Representative Frame (the pose here)", run: () => openSource(c.m, t.a) },
            ...c.m.topo.source_frames.map(k => ({ label: SOURCE_FRAME[k], run: () => openSource(c.m, t.a, k) }))] }
        : { label: `Open Source of ${t.name}`, run: () => openSource(c.m, t.a) }))(sourceTarget(c))] : []),  // fmt: skip
      { label: `Delete Molecule (${c.molecule.length} atoms)`, run: () => removeAtoms(c.m, c.molecule, c.molName) },
      { label: `Delete Residue ${c.resName}`, run: () => removeAtoms(c.m, c.residue, c.resName) },
      ...(hit.atom !== undefined ? [{ label: `Delete Atom ${c.m.topo.atoms.name[c.a]}`, run: () => removeAtoms(c.m, [c.a], `atom ${c.m.topo.atoms.name[c.a]}`) }] : []),
      ...(hit.atom !== undefined ? [{ label: "Set Chirality…", run: () => chiralityPanel(c.m, c.a) }] : []),
      { label: "Copy Its SMILES", run: () => { app.select(c.m, c.molecule); copySmiles(); } },
      { label: "Copy Molecule Into", sub: copyIntoItems(c.m, c.molecule) },
      { label: "Clone Molecule as New Model", run: () => cloneAtoms(c.m, c.molecule) },
      { label: "Center on It", run: () => { const [cc, r] = app.bounds(c.m, c.molecule); app.flyTo(cc, Math.max(r, 6)); } },
      "-",
      ...kinItems(c.m),
      ...(c.m.topo.atoms.class[c.a] === 1 || isSeries(c.m) ? [...seriesItems(c.m, c.molecule), "-"] : []),
    ] : [])(clicked(hit)),
    { label: "Fit All", run: () => app.viewAll(), key: "W" },
    { label: "Center on Selection", run: () => app.centerView() },
    { label: "Focus on Ligand", run: focusLigand },
    "-",
    { label: "Show Selection As", sub: showAsItems },
    { label: "Hide Selection", run: () => hideAtoms(app.targets()) },
    { label: "New Representation of Selection", run: () => newRepFromSelection() },
    { label: "Color Carbons of Selection", sub: carbonItems },
    { label: "Add Surface", sub: surfaceItems },
    { label: "Labels", sub: labelItems },
    "-",
    { label: "Select", sub: selectItems },
    { label: "Grow Selection", sub: extendItems },
    { label: "Models", sub: modelItems },
    "-",
    { label: "Copy SMILES", run: copySmiles },
    { label: "Clone Selection as New Model", run: () => cloneSelection() },
    { label: "Split Selection Off as New Model", run: () => cloneSelection(true) },
    { label: "Create Series from Selection", run: () => { const t = editTarget(); if (t) createSeries(...t); } },
    { label: "Rename Residue or Chain…", run: relabelPanel },
    { label: "Delete", run: deleteSelected },
  ], x, y);

  // --- series: designs of a ligand, a model each, saved together as one SDF ----------------

  // a cavity pocket and what came with it (its pharmacophore and, grouped as
  // "frame K", its medoid's CG frame and probe molecules), tied by rank: each offers
  // the others in its menu, and the pocket row's md button shows the whole set together
  const kinGroup = g => g === "pockets" || g === "pharmacophore" || /^frame \d+$/.test(g);
  const kinOf = m => kinGroup(m.group) && m.row?.rank !== undefined
    ? app.live().filter(o => o !== m && kinGroup(o.group) && o.row?.rank === m.row.rank) : [];
  function kinItems(m) {
    const kin = kinOf(m);
    if (!kin.length) return [];
    const pocket = m.group === "pockets" ? m : kin.find(o => o.group === "pockets");
    return [
      ...(pocket ? [{ label: `Look at ${pocket.name} with Its Frame and Probes`, run: () => lookAtPocket(pocket) }] : []),
      ...kin.map(o => ({ label: `${o.shown ? "Hide" : "Show"} ${o.name}`,
        run: () => { state.current = o.index; app.show([o], !o.shown); } })),
      "-",
    ];
  }
  // one pocket with everything found with it -- its site, pharmacophore, CG frame and
  // probe molecules shown together, every other pocket's hidden -- looked at
  async function lookAtPocket(m) {
    const mine = [m, ...kinOf(m)];
    const away = app.live().filter(o => o.shown && kinGroup(o.group) && !mine.includes(o));
    if (away.length) await app.show(away, false);
    state.current = m.index;
    await app.show(mine, true);
    const [c, r] = app.bounds(m, app.range(m.topo.natoms));
    app.flyTo(c, Math.max(r, 6));
    const rest = mine.filter(o => o !== m).map(o => o.name).join(", ");
    app.message(rest ? `${m.name} with ${rest}` : m.name);
  }

  const isSeries = m => m?.group?.startsWith("series");
  const seriesGroups = () => [...new Set(app.live().filter(isSeries).map(o => o.group))];
  // a molecule's items, the same in the view's popup and on its row in the model list:
  // start a series from it or join an open one; a member's: the next design, a series
  // started from it, its way to another series, and the series' own.  ``atoms``: the
  // molecule clicked in the view; from the list (null) the model's ligand, else all of it
  function seriesItems(m, atoms = null) {
    const create = { label: "Create Series from It", run: async () => { const a = atoms || await designAtoms(m); if (a) createSeries(m, a); } };
    if (!isSeries(m)) return [
      create,
      ...seriesGroups().map(g => ({ label: `Add to ${g}`, run: () => joinSeries(m, atoms, g) })),
    ];
    const others = seriesGroups().filter(g => g !== m.group);
    const members = app.live().filter(o => o.group === m.group);
    const after = members.slice(members.indexOf(m));
    return [
      { label: "New Analogue (a copy of this)", run: () => newAnalogue(m) },
      create,
      { label: "Move to", sub: [
        ...others.map(g => ({ label: g, run: () => joinSeries(m, null, g, true) })),
        { label: "A New Series", run: () => splitSeries([m]), off: () => members.length < 2 },
      ] },
      ...(others.length ? [{ label: "Copy to", sub: others.map(g => ({ label: g, run: () => joinSeries(m, null, g, false) })) }] : []),
      "-",
      ...seriesOwnItems(m, members, after, others),
    ];
  }
  // the model's atoms a series is started from, from the list: its ligand when it has
  // one among other things, a small molecule whole
  async function designAtoms(m) {
    try { await app.load(m); } catch (e) { app.message(e.message, true); return null; }
    const cls = m.topo.atoms.class, lig = app.range(m.topo.natoms).filter(a => cls[a] === 1);
    if (lig.length) return lig;
    if (m.topo.natoms <= 300) return app.range(m.topo.natoms);
    app.message(`${m.name} has no ligand: select the molecule in the view, then right-click it`, true);
    return null;
  }
  // what is about the whole series: on any member, and on the series' header
  function seriesOwnItems(m, members = app.live().filter(o => o.group === m.group), after = [],
                          others = seriesGroups().filter(g => g !== m.group)) {
    return [
      ...(after.length && after.length < members.length ? [{ label: `Split ${m.group} Here (this and what follows: ${after.length})`, run: () => splitSeries(after) }] : []),
      ...(others.length ? [{ label: `Merge ${m.group} into`, sub: others.map(g => ({ label: g, run: () => mergeSeries(m.group, g) })) }] : []),
      { label: "Note…", run: () => notePanel(m) },
      { label: "Receptor", sub: () => [
        ...app.live().filter(o => !isSeries(o)).map(o => ({ label: o.name, checked: () => m.receptor === o.index,
                                                             run: () => setReceptor(m.group, o.index) })),
        "-",
        { label: "None", checked: () => m.receptor === undefined, run: () => setReceptor(m.group, null) },
      ] },
      { label: `${m.group} as a Table`, run: () => seriesTablePanel(m.group) },
      { label: `Save ${m.group} as SDF…`, run: () => saveSeriesPanel(m.group) },
      { label: `Download ${m.group} (SDF)`, run: () => downloadSeries(m.group) },
      "-",
      { label: `ADME Report of ${m.group} (HTML)`, run: () => downloadReport(m.group) },
      { label: `Save ${m.group}'s Report as HTML…`, run: () => saveReportPanel(m.group) },
    ];
  }
  // designs moved between series: the listing again, and what hangs on a design's receptor
  async function regrouped(out) {
    relist(out);
    await app.refreshContacts();
    app.rebuild();
  }
  // these designs of one series as a new series of their own
  async function splitSeries(models) {
    const from = models[0].group;
    try {
      const out = await app.post("api/series_split", { members: models.map(o => o.index) });
      await regrouped(out);
      pickedModels.clear();
      const to = state.models[out.moved[0]].group;
      app.message(`${to}: ${models.length === 1 ? models[0].name : `${models.length} designs`} split off ${from}`);
    } catch (e) { app.message(e.message, true); }
  }
  async function mergeSeries(group, into) {
    try {
      const out = await app.post("api/series_merge", { group, into });
      await regrouped(out);
      app.message(`${into}: the ${out.moved.length} design${out.moved.length === 1 ? "" : "s"} of ${group} moved in `
        + "(a name already there was numbered on)");
    } catch (e) { app.message(e.message, true); }
  }
  // several models picked in the list, into series ``group``: its designs moved, anything else added
  async function joinMany(models, group) {
    let n = 0;
    for (const m of models) {
      if (m.group === group) continue;
      await joinSeries(m, null, group, true, true);
      n++;
    }
    pickedModels.clear();
    app.onModels();
    app.message(`${group}: ${n} model${n === 1 ? "" : "s"} moved in`);
  }
  async function createSeries(m, atoms) {
    try {
      const out = await app.post("api/series", { m: m.index, atoms, frame: Math.min(state.frame, m.topo.nframes - 1) });
      await addModels(out, false);
      app.clearSelection();
      const first = state.models[out.added[0]];
      app.message(`${first.group}: ${first.name}, a copy of the ligand · change it with the Builder; `
        + "right-click it for New Analogue and Save as SDF");
    } catch (e) { app.message(e.message, true); }
  }
  async function newAnalogue(m) {
    try {
      const out = await app.post("api/series_add", { m: m.index });
      for (const info of out.models.slice(state.models.length)) state.models.push(app.newModel(info, state.models.length));
      const next = state.models[out.added[0]];
      await app.solo(next);  // the new design alone of its series, over what it sits in
      app.message(`${next.name}: a copy of ${m.name} · ← and → step through ${m.group}`);
    } catch (e) { app.message(e.message, true); }
  }
  // a ligand becomes series ``group``'s next design: clicked atoms (or a model of
  // frames) as a copy, a whole free model moved in as it is; a design of another series
  // is moved (``move``, as a row dragged over is) or copied.  ``quiet``: one of many
  async function joinSeries(m, atoms, group, move = false, quiet = false) {
    if (m.group === group) { app.message(`${m.name} is already in ${group}`); return; }
    try {
      const known = state.models.length, was = m.name, from = m.group;
      const out = await app.post("api/series_join", { m: m.index, atoms, group, move,
                                                       frame: Math.min(state.frame, (m.topo?.nframes ?? 1) - 1) });
      for (const info of out.models.slice(known)) state.models.push(app.newModel(info, state.models.length));
      const member = state.models[out.added[0]];
      if (out.added[0] < known && isSeries({ group: from })) {  // a design, as it is, to another series
        await regrouped(out);
        if (!quiet) app.message(`${group}: ${was} moved in from ${from}${member.name !== was ? ` as ${member.name} (${was} is taken there)` : ""}`);
        return;
      }
      relist(out);  // a moved model's new name, group and receptor
      if (out.added[0] < known && member.topo) await app.reloadModel(member, true);  // hydrogens it may have gained
      if (quiet) return;
      await app.solo(member);
      app.message(out.added[0] < known ? `${group}: ${was} moved in as ${member.name}`
        : `${member.name}: a copy of ${was}, ${group}'s next design`);
    } catch (e) { app.message(e.message, true); }
  }
  // the page's models take the server's listing (names, groups, receptors, notes) as it is now
  function relist(out) {
    out.models.forEach((info, k) => {
      const m = state.models[k];
      if (!m) return;
      m.name = info.name;
      m.group = info.group;
      m.row = info.row;
      if (info.receptor === undefined) delete m.receptor; else m.receptor = info.receptor;
    });
    app.onModels();
  }
  async function setReceptor(group, receptor) {
    try {
      relist(await app.post("api/series_receptor", { group, receptor }));
      await app.refreshContacts();
      app.rebuild();
      app.message(receptor === null ? `${group}: no receptor` : `${group}: designs made against ${state.models[receptor].name} `
        + "(contacts and Minimize use it)");
    } catch (e) { app.message(e.message, true); }
  }
  function notePanel(m) {
    panel("note", `Note on ${m.name}`, body => {
      const input = el("input", { value: m.row?.note || "", style: "width:320px", spellcheck: true, placeholder: "what this design tries" });
      const go = button("Keep", async () => {
        try {
          relist(await app.post("api/series_note", { m: m.index, note: input.value }));
          panels.note?.remove(); delete panels.note;
        } catch (e) { app.message(e.message, true); }
      }, "blue");
      input.onkeydown = e => { if (e.key === "Enter") go.click(); };
      body.append(row(input, go), el("p", { className: "help" }, "Shown in the model list and saved with the series (SDF field note)."));
      setTimeout(() => input.focus(), 0);
    }, [innerWidth / 2 - 200, 90]);
  }
  // a series as a table: a row per member, a column per SDF field.  Click a row to
  // look at that member alone, a column's header to sort by it (again: the other way);
  // tick rows to plot only those (none ticked: every member)
  const picked = {};  // series -> the indices of its ticked members
  // series -> the member last clicked in its table or plot, marked in both until it is
  // clicked again or the plot's background is
  const focus = {};
  const lookAt = m => { focus[m.group] = m.index; app.solo(m); };
  const unfocus = group => { delete focus[group]; app.onModels(); };
  // series -> each member's properties as RDKit computes them from its structure (MW,
  // cLogP, ...), named apart from the SDF's own fields; not saved with the series
  const computed = {}, computing = {};
  const value = (m, c) => m.row?.[c] ?? computed[m.group]?.[m.index]?.[c];
  async function compute(group) {
    if (computing[group]) { computing[group] = "again"; return; }  // an edit while asking
    computing[group] = true;
    try {
      const { properties } = await app.post("api/series_properties", { group });
      const own = new Set(app.live().filter(m => m.group === group).flatMap(m => Object.keys(m.row || {})));
      const named = {};
      for (const [k, props] of Object.entries(properties)) {
        named[k] = Object.fromEntries(Object.entries(props).map(([c, v]) => [own.has(c) ? `${c} (calc)` : c, v]));
      }
      if (JSON.stringify(named) !== JSON.stringify(computed[group])) {
        computed[group] = named;
        for (const kind of ["table", "plot", "histogram"]) panels[`${kind} ${group}`]?.redraw?.();
      }
    } catch (e) { app.message(e.message, true); }
    const again = computing[group] === "again";
    computing[group] = false;
    if (again) compute(group);
  }
  function seriesTablePanel(group) {
    const id = `table ${group}`;
    // the columns sorted on, most significant first: [{column, descending}].  A plain
    // click on a heading starts again from that column; a shift-click adds it as the
    // next key, which is what "first by X, then by Y" means
    let keys = [], chosen = [];
    panel(id, group, (body, p) => {
      const draw = () => {
        const members = app.live().filter(m => m.group === group);
        if (!members.length) { p.remove(); delete panels[id]; return; }
        const ticked = picked[group] ??= new Set();
        for (const k of ticked) if (!members.some(m => m.index === k)) ticked.delete(k);  // closed
        compute(group);  // its computed columns, again if a member was edited
        const fields = [], calc = [];
        for (const m of members) for (const k of Object.keys(m.row || {})) if (!fields.includes(k)) fields.push(k);
        for (const m of members) for (const k of Object.keys(computed[group]?.[m.index] || {})) if (!calc.includes(k)) calc.push(k);
        const columns = [...fields, ...calc];
        keys = keys.filter(k => k.column === "name" || columns.includes(k.column));  // a field may be gone
        const rows = keys.length ? [...members].sort(byColumns(keys)) : members;
        // a column of numbers as a histogram, two against each other
        const numeric = columns.filter(c => members.some(m => typeof value(m, c) === "number"));
        const tools = [];
        const pick = k => {
          const s = el("select");
          for (const c of numeric) s.add(new Option(c, c));
          s.value = numeric.includes(chosen[k]) ? chosen[k] : numeric[Math.min(k, numeric.length - 1)];
          s.onchange = () => { chosen[k] = s.value; };
          return s;
        };
        const which = el("span", { className: "help" }, ticked.size ? `${ticked.size} ticked` : "every member");
        if (numeric.length >= 2) {
          const xs = pick(0), ys = pick(1);
          tools.push(row(el("span", { className: "what" }, "plot"), ys, "against", xs,
                         button("Plot", () => scatterPanel(group, xs.value, ys.value), "blue"), which));
        }
        if (numeric.length) {
          const hs = pick(2);
          tools.push(row(el("span", { className: "what" }, "histogram"), hs,
                         button("Histogram", () => histogramPanel(group, hs.value), "blue"),
                         numeric.length < 2 ? which : ""));
        }
        const tick = (k, on) => {
          if (on) ticked.add(k); else ticked.delete(k);
          draw(); panels[`plot ${group}`]?.redraw?.(); panels[`histogram ${group}`]?.redraw?.();
        };
        const t = el("table", { className: "series-table" });
        const head = t.createTHead().insertRow();
        const all = el("input", { type: "checkbox", title: "tick or untick every row", checked: ticked.size === members.length });
        all.indeterminate = ticked.size > 0 && ticked.size < members.length;
        all.onchange = () => {
          for (const m of members) if (all.checked) ticked.add(m.index); else ticked.delete(m.index);
          draw(); panels[`plot ${group}`]?.redraw?.(); panels[`histogram ${group}`]?.redraw?.();
        };
        head.append(el("th", { className: "tick" }, all));
        for (const c of ["name", ...columns]) {
          const made = calc.includes(c);
          const rank = keys.findIndex(k => k.column === c);
          // the number is the order the keys are applied in; one key alone needs none
          const mark = rank < 0 ? "" : ` ${keys.length > 1 ? rank + 1 : ""}${keys[rank].descending ? "↓" : "↑"}`;
          const th = el("th", { className: made ? "calc" : "", title: `${made ? "computed by RDKit from the structure (not in the SDF) · " : ""}sort by ${c} (shift-click to sort within the columns already chosen)` },
                        c + mark);
          th.onclick = e => {
            if (e.shiftKey) {
              // already a key: turn that one round, leaving its place in the order
              if (rank >= 0) keys[rank].descending = !keys[rank].descending;
              else keys.push({ column: c, descending: false });
            } else {
              // the only key already: turn it round.  Otherwise it becomes the only key
              keys = [{ column: c, descending: keys.length === 1 && rank === 0 && !keys[0].descending }];
            }
            draw();
          };
          head.append(th);
        }
        const tbody = t.createTBody();
        for (const m of rows) {
          const tr = tbody.insertRow();
          if (m.index === focus[group]) tr.className = "current";
          const box = el("input", { type: "checkbox", checked: ticked.has(m.index), title: "plot this one" });
          box.onclick = e => e.stopPropagation();  // a tick, not a look at it
          box.onchange = () => tick(m.index, box.checked);
          tr.insertCell().append(box);
          for (const v of [m.name, ...columns.map(c => value(m, c))]) {
            const td = tr.insertCell();
            td.textContent = cell(v);
            td.title = td.textContent;
          }
          tr.onclick = () => m.index === focus[group] ? unfocus(group) : lookAt(m);
        }
        body.replaceChildren(...tools, el("div", { className: "series-scroll" }, t));
      };
      p.redraw = draw;
      draw();
    }).classList.add("resizable");
  }
  // one column of a series against another: a point per member that has both (the
  // ticked ones, if any are; click a point to look at that member), with Pearson's r
  // and Spearman's rho
  function scatterPanel(group, xc, yc) {
    const id = `plot ${group}`;
    const W = 480, H = 420, L = 56, B = 40, T0 = 10, R0 = 12;
    const log = { x: false, y: false };
    let degree = 1;  // of the least-squares polynomial drawn through the points; 0: none
    let white = false;  // drawn for a white page (black text) or a black one (white text)
    panel(id, `${group}: ${yc} against ${xc}`, (body, p) => {
      const head = el("div", { className: "help", style: "margin:0 0 6px" });
      const box = el("div", { className: "plot scatter" });
      const scale = axis => {
        const b = el("input", { type: "checkbox" });
        b.onchange = () => { log[axis] = b.checked; draw(); };
        return el("label", {}, b, ` log ${axis}`);
      };
      const file = `${group}_${yc}_vs_${xc}`.replace(/[^\w.-]+/g, "_");
      const order = el("input", { type: "number", min: 0, max: 6, step: 1, value: degree, style: "width:42px",
                                  title: "the fitted polynomial's degree (1: a straight line; 0: no line)" });
      order.onchange = () => { degree = Math.max(0, Math.min(6, Math.round(+order.value) || 0)); order.value = degree; draw(); };
      const fitNote = el("div", { className: "help" });
      const paper = el("input", { type: "checkbox", checked: white });
      paper.onchange = () => { white = paper.checked; box.classList.toggle("white", white); };
      body.append(head, box, fitNote, row(scale("x"), scale("y"), el("label", {}, "fit degree ", order), el("label", { title: "for a white page: black text and lines (else white, for a black one); saved with a clear background either way" }, paper, " white"), el("span", { style: "flex:1" }),
        button("SVG", () => savePlot(box, file, "svg", white)), button("PNG", () => savePlot(box, file, "png", white))));
      const draw = () => {
        const ticked = picked[group]?.size ? picked[group] : null;
        const have = app.live().filter(m => m.group === group && (!ticked || ticked.has(m.index)))
          .filter(m => Number.isFinite(value(m, xc)) && Number.isFinite(value(m, yc)));
        // a log axis has no place for zero or below
        const pts = have.filter(m => (!log.x || value(m, xc) > 0) && (!log.y || value(m, yc) > 0));
        const left = have.length - pts.length;
        const some = `${ticked ? "ticked " : ""}members`;
        const dropped = left ? ` · ${left} left out (not positive, on a log axis)` : "";
        fitNote.textContent = "";
        if (pts.length < 2) { head.textContent = `fewer than two ${some} have both ${xc} and ${yc}${dropped}`; box.innerHTML = ""; return; }
        const f = axis => log[axis] ? Math.log10 : v => v;  // value -> where it is plotted
        const X = pts.map(m => f("x")(value(m, xc))), Y = pts.map(m => f("y")(value(m, yc)));
        const span = v => { const lo = Math.min(...v), hi = Math.max(...v), pad = (hi - lo || Math.abs(lo) || 1) * 0.06; return [lo - pad, hi + pad]; };
        const [x0, x1] = span(X), [y0, y1] = span(Y);
        const x = v => L + (v - x0) / (x1 - x0) * (W - L - R0), y = v => T0 + (y1 - v) / (y1 - y0) * (H - T0 - B);
        const ticks = (axis, lo, hi) => axisTicks(log[axis], lo, hi);
        const grid = ticks("x", x0, x1).map(([v, s]) => `<line x1="${x(v)}" x2="${x(v)}" y1="${T0}" y2="${H - B}" class="grid"/><text x="${x(v)}" y="${H - B + 16}" text-anchor="middle">${s}</text>`).join("")
          + ticks("y", y0, y1).map(([v, s]) => `<line x1="${L}" x2="${W - R0}" y1="${y(v)}" y2="${y(v)}" class="grid"/><text x="${L - 5}" y="${y(v) + 4}" text-anchor="end">${s}</text>`).join("");
        const dots = pts.map((m, k) => `<circle cx="${x(X[k]).toFixed(1)}" cy="${y(Y[k]).toFixed(1)}" r="${m.index === focus[group] ? 6.5 : 4.5}" class="${m.index === focus[group] ? "on" : ""}" data-k="${k}"><title>${esc(m.name)}: ${esc(xc)} ${cell(value(m, xc))}, ${esc(yc)} ${cell(value(m, yc))}</title></circle>`).join("");
        // the fit, in what is drawn (the logs, on a log axis); it needs more points than terms
        let curve = "";
        const fit = degree && pts.length > degree ? polyfit(X, Y, degree) : null;
        if (fit) {
          const at = v => fit.reduce((s, c, k) => s + c * v ** k, 0);
          const path = Array.from({ length: 121 }, (_, k) => x0 + (x1 - x0) * k / 120)
            .map((v, k) => `${k ? "L" : "M"}${x(v).toFixed(1)} ${y(at(v)).toFixed(1)}`).join("");
          curve = `<clipPath id="fitclip${++plotClips}"><rect x="${L}" y="${T0}" width="${W - L - R0}" height="${H - T0 - B}"/></clipPath><path d="${path}" class="fit" clip-path="url(#fitclip${plotClips})"/>`;
          const fy = Y.map((_, k) => at(X[k])), my = Y.reduce((s, v) => s + v, 0) / Y.length;
          const r2 = 1 - Y.reduce((s, v, k) => s + (v - fy[k]) ** 2, 0) / Y.reduce((s, v) => s + (v - my) ** 2, 0);
          const vx = log.x ? `log ${xc}` : xc, vy = log.y ? `log ${yc}` : yc, num = c => +c.toPrecision(4);
          const terms = fit.map((c, k) => k === 0 ? `${num(c)}` : `${c < 0 ? "−" : "+"} ${Math.abs(num(c))}·x${k > 1 ? "^" + k : ""}`);
          fitNote.textContent = `fit: y = ${terms.join(" ")} (y: ${vy}, x: ${vx}) · R² ${r2.toFixed(3)}`;
        } else if (degree) fitNote.textContent = `a degree ${degree} fit needs more than ${degree} points`;
        box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">${grid}${curve}<text x="${(L + W - R0) / 2}" y="${H - 6}" text-anchor="middle">${esc(xc)}</text><text transform="translate(14 ${(T0 + H - B) / 2}) rotate(-90)" text-anchor="middle">${esc(yc)}</text>${dots}</svg>`;
        for (const c of box.querySelectorAll("circle")) {
          c.onclick = e => { e.stopPropagation(); const m = pts[+c.dataset.k]; m.index === focus[group] ? unfocus(group) : lookAt(m); };
        }
        box.querySelector("svg").onclick = () => { if (group in focus) unfocus(group); };
        // r of what is drawn (the logs, on a log axis); rho is the same either way
        head.textContent = `${pts.length} ${some} · Pearson r ${pearson(X, Y).toFixed(2)}${log.x || log.y ? " (as plotted)" : ""}`
          + ` · Spearman ρ ${pearson(ranks(X), ranks(Y)).toFixed(2)}${dropped}`;
      };
      p.redraw = draw;
      draw();
    });
    // a window to drag larger by its corner: the plot fills its width
    Object.assign(panels[id].style, { width: "560px" });
    panels[id].classList.add("resizable");
  }
  // one column of a series as a histogram: how many members (the ticked ones, if any
  // are) fall in each bin, with their names on hovering a bar; the clicked member is a
  // dot under its bin
  function histogramPanel(group, c) {
    const id = `histogram ${group}`;
    const W = 480, H = 380, L = 48, B = 40, T0 = 10, R0 = 12;
    let logx = false, bins = 0, white = false;  // bins 0: Sturges' rule, log2 n + 1
    panel(id, `${group}: ${c}`, (body, p) => {
      const head = el("div", { className: "help", style: "margin:0 0 6px" });
      const box = el("div", { className: "plot scatter" });
      const lx = el("input", { type: "checkbox" });
      lx.onchange = () => { logx = lx.checked; draw(); };
      const nb = el("input", { type: "number", min: 0, max: 200, step: 1, value: bins, style: "width:48px",
                               title: "how many bins (0: Sturges' rule, log2 n + 1)" });
      nb.onchange = () => { bins = Math.max(0, Math.min(200, Math.round(+nb.value) || 0)); nb.value = bins; draw(); };
      const paper = el("input", { type: "checkbox", checked: white });
      paper.onchange = () => { white = paper.checked; box.classList.toggle("white", white); };
      const file = `${group}_${c}_histogram`.replace(/[^\w.-]+/g, "_");
      body.append(head, box, row(el("label", {}, lx, " log x"), el("label", {}, "bins ", nb),
        el("label", { title: "for a white page: black text and lines (else white, for a black one); saved with a clear background either way" }, paper, " white"),
        el("span", { style: "flex:1" }),
        button("SVG", () => savePlot(box, file, "svg", white)), button("PNG", () => savePlot(box, file, "png", white))));
      const draw = () => {
        const ticked = picked[group]?.size ? picked[group] : null;
        const have = app.live().filter(m => m.group === group && (!ticked || ticked.has(m.index)) && Number.isFinite(value(m, c)));
        const pts = have.filter(m => !logx || value(m, c) > 0);
        const some = `${ticked ? "ticked " : ""}members`;
        const dropped = have.length > pts.length ? ` · ${have.length - pts.length} left out (not positive, on a log axis)` : "";
        if (!pts.length) { head.textContent = `no ${some} have ${c}${dropped}`; box.innerHTML = ""; return; }
        const V = pts.map(m => value(m, c)), X = V.map(v => logx ? Math.log10(v) : v);
        const n = bins || Math.ceil(Math.log2(X.length)) + 1;
        let lo = Math.min(...X), hi = Math.max(...X);
        if (hi === lo) { lo -= 0.5; hi += 0.5; }
        const w = (hi - lo) / n, counts = new Array(n).fill(0), names = Array.from({ length: n }, () => []);
        const binOf = v => Math.min(n - 1, Math.floor((v - lo) / w));
        X.forEach((v, k) => { counts[binOf(v)]++; names[binOf(v)].push(pts[k].name); });
        const top = Math.max(...counts) * 1.08;
        const x = v => L + (v - lo) / (hi - lo) * (W - L - R0), y = v => T0 + (1 - v / top) * (H - T0 - B);
        const grid = axisTicks(logx, lo, hi).map(([v, s]) => `<text x="${x(v)}" y="${H - B + 16}" text-anchor="middle">${s}</text>`).join("")
          + axisTicks(false, 0, top).filter(([v]) => Number.isInteger(v)).map(([v, s]) => `<line x1="${L}" x2="${W - R0}" y1="${y(v)}" y2="${y(v)}" class="grid"/><text x="${L - 5}" y="${y(v) + 4}" text-anchor="end">${s}</text>`).join("");
        const edge = k => { const v = lo + k * w; return cell(logx ? +(10 ** v).toPrecision(3) : +v.toPrecision(4)); };
        const bars = counts.map((k, i) => k ? `<rect class="bar" x="${x(lo + i * w).toFixed(1)}" y="${y(k).toFixed(1)}" width="${(x(lo + w) - x(lo)).toFixed(1)}" height="${(y(0) - y(k)).toFixed(1)}"><title>${esc(c)} ${edge(i)} to ${edge(i + 1)}: ${k}\n${esc(names[i].slice(0, 20).join(", "))}${names[i].length > 20 ? ", ..." : ""}</title></rect>` : "").join("");
        const f = pts.find(m => m.index === focus[group]);
        const mark = f ? `<circle class="on" r="6" cx="${x(logx ? Math.log10(value(f, c)) : value(f, c)).toFixed(1)}" cy="${(y(0) - 7).toFixed(1)}"><title>${esc(f.name)}: ${esc(c)} ${cell(value(f, c))}</title></circle>` : "";
        box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">${grid}${bars}<line x1="${L}" x2="${W - R0}" y1="${y(0)}" y2="${y(0)}" class="grid"/><text x="${(L + W - R0) / 2}" y="${H - 6}" text-anchor="middle">${esc(c)}</text><text transform="translate(14 ${(T0 + H - B) / 2}) rotate(-90)" text-anchor="middle">members</text>${mark}</svg>`;
        const dot = box.querySelector("circle.on");
        if (dot) dot.onclick = () => unfocus(group);
        const sorted = [...V].sort((a, b) => a - b), mid = sorted.length / 2;
        const median = sorted.length % 2 ? sorted[Math.floor(mid)] : (sorted[mid - 1] + sorted[mid]) / 2;
        const mean = V.reduce((s, v) => s + v, 0) / V.length;
        head.textContent = `${pts.length} ${some} · ${n} bins${logx ? " (in log)" : ""} · median ${cell(+median.toPrecision(4))} · mean ${cell(+mean.toPrecision(4))} · range ${cell(sorted[0])} to ${cell(sorted[sorted.length - 1])}${dropped}`;
      };
      p.redraw = draw;
      draw();
    });
    Object.assign(panels[id].style, { width: "560px" });
    panels[id].classList.add("resizable");
  }
  const esc = s => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;");
  // an axis's ticks, [where, label]: plain steps; on a log axis (lo and hi in log10) the
  // decades, with 2 and 5 between them when it spans few, or plain steps within a decade
  function axisTicks(log, lo, hi) {
    const linear = (lo, hi) => {
      const step = 10 ** Math.floor(Math.log10((hi - lo) / 4)), s = [1, 2, 5, 10].map(k => k * step).find(k => (hi - lo) / k <= 5);
      const out = [];
      for (let v = Math.ceil(lo / s) * s; v <= hi; v += s) out.push(+v.toPrecision(12));
      return out.map(v => [v, cell(v)]);
    };
    if (!log) return linear(lo, hi);
    const at = m => { const out = []; for (let d = Math.floor(lo); d <= Math.ceil(hi); d++) for (const k of m) { const t = Math.log10(k) + d; if (t >= lo && t <= hi) out.push(t); } return out; };
    const ts = hi - lo < 2 ? at([1, 2, 5]) : at([1]);
    if (ts.length >= 2) return ts.map(t => [t, cell(+(10 ** t).toPrecision(3))]);
    return linear(10 ** lo, 10 ** hi).filter(([v]) => v > 0).map(([v, s]) => [Math.log10(v), s]);
  }
  // a plot as a file, on a clear background: its SVG with the page's styles written into
  // it (Arial; black text and lines for a white page, white for a black one), editable in
  // Illustrator; or that drawn 4x as a PNG
  function savePlot(box, name, fmt, white = false) {
    const ink = white ? "#000" : "#fff", rule = white ? "#c8c8c8" : "#555";
    const svg = box.querySelector("svg");
    if (!svg) return;
    const out = svg.cloneNode(true);
    out.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    for (const t of out.querySelectorAll("text")) Object.assign(t.style, { font: "12px Arial, sans-serif", fill: ink });
    for (const g of out.querySelectorAll(".grid")) Object.assign(g.style, { stroke: rule, strokeWidth: "0.6" });
    for (const f of out.querySelectorAll(".fit")) Object.assign(f.style, { fill: "none", stroke: ink, strokeWidth: "1.2" });
    for (const r of out.querySelectorAll(".bar")) Object.assign(r.style, { fill: "#5b8def", stroke: "rgba(0,0,0,0.45)", strokeWidth: "0.5" });
    for (const c of out.querySelectorAll("circle")) {
      Object.assign(c.style, { fill: c.classList.contains("on") ? "#ff73d9" : "#5b8def", stroke: "rgba(0,0,0,0.45)", strokeWidth: "0.5" });
    }
    const text = new XMLSerializer().serializeToString(out);
    const save = (blob, ext) => el("a", { href: URL.createObjectURL(blob), download: `${name}.${ext}` }).click();
    if (fmt === "svg") { save(new Blob([text], { type: "image/svg+xml" }), "svg"); return; }
    const img = new Image(), k = 4, w = +svg.getAttribute("width"), h = +svg.getAttribute("height");
    img.onload = () => {
      const c = el("canvas", { width: w * k, height: h * k });
      c.getContext("2d").drawImage(img, 0, 0, w * k, h * k);
      c.toBlob(b => save(b, "png"), "image/png");
    };
    img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(text);
  }
  // the least-squares polynomial of ``degree`` through (x, y): its coefficients, constant
  // first.  Solved on x centred and scaled, then expanded back, so high degrees stay sound
  let plotClips = 0;  // each drawn fit's clip, its own id
  function polyfit(x, y, degree) {
    const n = degree + 1, mx = x.reduce((s, v) => s + v, 0) / x.length;
    const sx = Math.max(...x.map(v => Math.abs(v - mx))) || 1, u = x.map(v => (v - mx) / sx);
    const A = Array.from({ length: n }, (_, i) => Array.from({ length: n + 1 }, (_, j) =>
      j < n ? u.reduce((s, v) => s + v ** (i + j), 0) : u.reduce((s, v, k) => s + y[k] * v ** i, 0)));
    for (let i = 0; i < n; i++) {  // Gauss-Jordan with partial pivoting
      const p = A.slice(i).reduce((b, r, k) => Math.abs(r[i]) > Math.abs(A[b][i]) ? i + k : b, i);
      [A[i], A[p]] = [A[p], A[i]];
      if (!A[i][i]) return null;
      for (let k = 0; k < n; k++) if (k !== i) { const f = A[k][i] / A[i][i]; for (let j = i; j <= n; j++) A[k][j] -= f * A[i][j]; }
    }
    const b = A.map((r, i) => r[n] / r[i]);  // in u = (x - mx) / sx; expand to x
    const out = new Array(n).fill(0);
    const binom = (m, k) => { let c = 1; for (let t = 1; t <= k; t++) c = c * (m - t + 1) / t; return c; };
    for (let m = 0; m < n; m++) for (let k = 0; k <= m; k++) out[k] += b[m] / sx ** m * binom(m, k) * (-mx) ** (m - k);
    return out;
  }
  function pearson(a, b) {
    const n = a.length, ma = a.reduce((s, v) => s + v, 0) / n, mb = b.reduce((s, v) => s + v, 0) / n;
    let sab = 0, saa = 0, sbb = 0;
    for (let k = 0; k < n; k++) { sab += (a[k] - ma) * (b[k] - mb); saa += (a[k] - ma) ** 2; sbb += (b[k] - mb) ** 2; }
    return saa && sbb ? sab / Math.sqrt(saa * sbb) : NaN;
  }
  // ranks from 1, ties sharing their mean rank
  function ranks(v) {
    const order = v.map((x, k) => k).sort((i, j) => v[i] - v[j]), out = new Array(v.length);
    for (let i = 0; i < order.length;) {
      let j = i;
      while (j + 1 < order.length && v[order[j + 1]] === v[order[i]]) j++;
      for (let k = i; k <= j; k++) out[order[k]] = (i + j) / 2 + 1;
      i = j + 1;
    }
    return out;
  }
  function saveSeriesPanel(group) {
    pathPanel("series", `Save ${group}`, `${group.replace(/\s+/g, "_")}.sdf`, async path => {
      try {
        const out = await app.post("api/series_save", { group, path });
        app.message(`saved ${group}: ${out.path} (one record per design; File | Open brings it back as a series)`);
        panels.series?.remove(); delete panels.series;
      } catch (e) { app.message(e.message, true); }
    });
  }
  // every design's properties as one self-contained page (physicochemical, logD and
  // ionisation, solubility, the BOILED-Egg, the druglikeness filters, PAINS and Brenk):
  // computed where boonza view runs, from the structures, and never sent anywhere
  async function downloadReport(group) {
    const n = app.live().filter(m => m.group === group).length;
    await app.busy(`working out the properties of ${n} design${n === 1 ? "" : "s"}`, async () => {
      try {
        const r = await fetch("api/series_report", { method: "POST", headers: { "Content-Type": "application/json", "X-Boonza-Token": app.TOKEN },
          body: JSON.stringify({ group }) });
        if (!r.ok) throw new Error((await r.json()).error || r.statusText);
        const name = /filename="([^"]+)"/.exec(r.headers.get("Content-Disposition") || "")?.[1] || "series.html";
        const url = URL.createObjectURL(await r.blob());
        el("a", { href: url, download: name }).click();
        // and opened, since a report is to be read: the download is the copy to keep
        window.open(url, "_blank", "noopener");
        app.message(`${name}: ${n} design${n === 1 ? "" : "s"} · logD, solubility, absorption, `
          + "druglikeness and alerts, all worked out here from the structures");
      } catch (e) { app.message(e.message, true); }
    });
  }
  function saveReportPanel(group) {
    pathPanel("report", `Save ${group}'s Report`, `${group.replace(/\s+/g, "_")}.html`, async path => {
      try {
        const out = await app.busy("working out the properties", () => app.post("api/series_report_save", { group, path }));
        app.message(`saved ${group}'s report: ${out.path} (open it in a browser)`);
        panels.report?.remove(); delete panels.report;
      } catch (e) { app.message(e.message, true); }
    });
  }
  async function downloadSeries(group) {
    try {
      const r = await fetch("api/series_download", { method: "POST", headers: { "Content-Type": "application/json", "X-Boonza-Token": app.TOKEN },
        body: JSON.stringify({ group }) });
      if (!r.ok) throw new Error((await r.json()).error || r.statusText);
      const name = /filename="([^"]+)"/.exec(r.headers.get("Content-Disposition") || "")?.[1] || "series.sdf";
      el("a", { href: URL.createObjectURL(await r.blob()), download: name }).click();
      app.message(`downloaded ${name}`);
    } catch (e) { app.message(e.message, true); }
  }

  // --- the view's own buttons, the status bar ---------------------------------------------------

  trackball(app);
  function toggleTrackball() {
    $("trackball").hidden = !$("trackball").hidden;
    try { localStorage.setItem("boonza.trackball", $("trackball").hidden ? "0" : "1"); } catch (e) { /* not kept */ }
  }
  try { $("trackball").hidden = localStorage.getItem("boonza.trackball") === "0"; } catch (e) { /* shown */ }

  $("vt-whole").onclick = () => app.viewAll();
  $("vt-center").onclick = () => app.centerView();
  $("vt-site").onclick = () => focusLigand();
  $("vt-reset").onclick = () => app.resetView();

  // Kept views, at the bottom left: + View keeps where the camera is (its angle, center
  // and zoom, not what is drawn) as v1, v2 ...; a click on one turns the view back to it.
  // They are saved with a session.
  function drawViews(current = null) {
    const bar = $("views");
    for (const b of [...bar.querySelectorAll("button.kept")]) b.remove();
    for (const v of state.views) {
      const b = el("button", { className: `kept${v === current ? " on" : ""}`,
                               title: `${v.name}: click to look from here again · right-click: update, rename, delete` }, v.name);
      b.onclick = () => { app.flyToView(v.camera); drawViews(v); };
      b.oncontextmenu = e => {
        e.preventDefault();
        menu([
          { label: "Update to the View Now", run: () => { v.camera = app.cameraView(); drawViews(v); app.message(`${v.name}: the view now`); } },
          { label: "Rename…", run: () => { const name = prompt("The view's name", v.name)?.trim(); if (name) { v.name = name; drawViews(current); } } },
          { label: "Delete", run: () => { state.views = state.views.filter(o => o !== v); drawViews(); } },
          "-",
          { label: "Delete All Views", run: () => { state.views = []; drawViews(); } },
        ], e.clientX, e.clientY - 110);
      };
      bar.append(b);
    }
  }
  function saveView() {
    const taken = new Set(state.views.map(v => v.name));
    let k = state.views.length + 1;
    while (taken.has(`v${k}`)) k++;
    const v = { name: `v${k}`, camera: app.cameraView() };
    state.views.push(v);
    drawViews(v);
    app.message(`view ${v.name} kept: click it at the bottom left to look from here again`);
  }
  $("views-save").onclick = saveView;
  app.onViews = () => drawViews();
  $("vt-2d").onclick = () => toggle2D();
  $("vt-fog").onclick = fogPanel;
  $("vt-clip").onclick = zclipPanel;
  $("f-hydrogens").onclick = cycleHydrogens;
  $("f-cell").onclick = toggleCell;
  $("f-axes").onclick = toggleAxes;
  function toggle2D() {
    const on = $("lig2d").hidden;
    $("lig2d").hidden = !on;
    $("vt-2d").classList.toggle("on", on);
    if (on) refresh2D();
  }
  // how the 2D drawing is laid out and what it shows.  All of it is about the
  // picture: none of it touches the structure
  const draw2D = { which: 0, rotate: 0, flip: "", branches: [], layout: 0,
                   hydrogens: "none", stereo: false, dark: null,
                   // the bond being swung: {i, j} with the j side the one that moves
                   picked: null,
                   at: "" };  // which molecule the picture is of  // fmt: skip
  // the layout is of one molecule: stepping to another starts its picture afresh
  function reset2D(keepWhich = true) {
    const which = keepWhich ? draw2D.which : 0;
    Object.assign(draw2D, { which, rotate: 0, flip: "", branches: [], layout: 0,
                            picked: null, at: "" });  // fmt: skip
  }
  // how far the picked bond is swung now
  const swungBy = () => {
    const p = draw2D.picked;
    return p ? (draw2D.branches.find(b => b[0] === p.i && b[1] === p.j)?.[2] ?? 0) : 0;
  };
  function swingTo(degrees) {
    const p = draw2D.picked;
    if (!p) return;
    const was = draw2D.branches.find(b => b[0] === p.i && b[1] === p.j);
    if (was) was[2] = degrees; else draw2D.branches.push([p.i, p.j, degrees]);
    refresh2D();
  }
  // Turning the swinging half in the drawing that is already there.  RDKit labels
  // every path it draws with the atoms it belongs to (class="bond-3 atom-4 atom-5"),
  // so the pieces that move are those whose atoms are all on the far side; each gets
  // an SVG rotation about the pivot.  The y axis points down in a drawing and up in a
  // molecule, so the angle is negated to turn the same way the server will.
  function previewer(m, out, bond, far, from) {
    const place = new Map(out.atoms.map((a, k) => [a, k]));
    const pivot = out.coords[place.get(bond.j)] || [0, 0];
    // the pivot counts as moving: a rotation about it leaves it where it is, and the
    // bonds that radiate from it have to swing with the atoms they lead to, or the
    // drawing comes apart while the slider is moving
    const mine = new Set([...far].filter(a => place.has(a)).map(a => place.get(a)));
    const svg = $("lig2d").querySelector(".lig2d-svg svg");
    // the nearest atom to a point of the drawing, for the pieces that carry no atom
    // of their own: RDKit draws a few small marks after the bonds with no class at
    // all, and left where they were they stay behind as dots over a molecule that has
    // moved on
    const nearest = (x, y) => {
      let best = -1, far = Infinity;
      out.coords.forEach(([cx, cy], k) => {
        const d = (cx - x) ** 2 + (cy - y) ** 2;
        if (d < far) { far = d; best = k; }
      });
      return best;
    };
    const parts = [];
    for (const node of svg ? svg.querySelectorAll("path, ellipse, circle, line, text") : []) {
      const names = String(node.getAttribute("class") || "").split(/\s+/);
      const atoms = names.filter(x => /^atom-\d+$/.test(x)).map(x => +x.slice(5));
      if (atoms.length) {
        if (atoms.every(a => mine.has(a))) parts.push(node);
        continue;
      }
      // no atom named: take the middle of what it draws and ask which atom it is on
      const numbers = String(node.getAttribute("d") || "").match(/-?\d+(\.\d+)?/g);
      if (!numbers || numbers.length < 2) continue;
      let sx = 0, sy = 0, n = 0;
      for (let k = 0; k + 1 < numbers.length; k += 2) { sx += +numbers[k]; sy += +numbers[k + 1]; n++; }
      if (!n) continue;
      const who = nearest(sx / n, sy / n);
      if (who >= 0 && mine.has(who)) parts.push(node);
    }
    // the atom spots and the bond handles are not in the drawing but over it, so a
    // transform does not reach them: they are put where their atoms have gone, or
    // they sit there through the turn as dots over a molecule that has moved out from
    // under them
    const marks = [];
    for (const node of $("lig2d").querySelectorAll(".lig2d-svg .hit, .lig2d-svg .turn")) {
      const on = String(node.dataset.on || "").split(",").map(Number);
      const [bx, by] = String(node.dataset.at || "").split(",").map(Number);
      if (!on.length || !Number.isFinite(bx)) continue;
      if (!on.every(a => place.has(a) && mine.has(place.get(a)))) continue;
      marks.push({ node, bx, by });
    }
    return degrees => {
      const by = -(degrees - from);
      for (const node of parts) {
        node.setAttribute("transform", `rotate(${by.toFixed(2)} ${pivot[0]} ${pivot[1]})`);
      }
      const a = (by * Math.PI) / 180, cos = Math.cos(a), sin = Math.sin(a);
      for (const mark of marks) {
        const dx = mark.bx - pivot[0], dy = mark.by - pivot[1];
        mark.node.style.left = `${pivot[0] + dx * cos - dy * sin}px`;
        mark.node.style.top = `${pivot[1] + dx * sin + dy * cos}px`;
      }
    };
  }

  // the atoms on the far side of bond i-j, j's side: what swinging it moves
  function sideOf(m, i, j) {
    const seen = new Set([j]), stack = [j];
    while (stack.length) {
      const a = stack.pop();
      for (const b of m.topo.bondsOf[a]) {
        if (a === j && b === i) continue;
        if (b === i) return null;  // a ring: no side of its own
        if (!seen.has(b)) { seen.add(b); stack.push(b); }
      }
    }
    return seen;
  }
  // every ligand of every model on show, in one list.  The panel used to look at the
  // current model alone, so opening a receptor beside an SDF of designs drew whatever
  // the receptor was carrying -- a glycol, say -- and there was no way from there to
  // the designs at all, since each of them is a model of its own
  let ligands2D = { key: "", list: [] };
  async function ligandList() {
    // shown, whether or not the page has loaded it yet: shownModels() wants a topology
    // and a design straight out of an SDF has not been opened, so the whole series was
    // missing from the list
    const shown = app.live().filter(x => x.shown);
    const key = shown.map(x => x.index).join(",");
    if (ligands2D.key === key) return ligands2D.list;
    let list = [];
    try {
      const out = await app.getJSON(`api/ligands?ms=${shown.map(x => x.index).join(",")}`);
      list = out.ligands || [];
    } catch (e) {  // an exported page has no server to ask: the current model alone
      list = [];
    }
    ligands2D = { key, list };
    return list;
  }
  // Which ligand the left-hand panels are about: the molecule of the selection, else
  // the one stepped to.  The 2D drawing and the properties readout both come through
  // here, so the picture and the numbers beside it can never be of different molecules.
  async function ligandTarget() {
    const sel = app.selection();
    let m = sel[0]?.[0], within = draw2D.which, all = [];  // all: the ligands to step through
    const ids = sel[0]?.[1] || [];
    if (!m) {
      all = await ligandList();
      if (all.length) {
        draw2D.which = Math.max(0, Math.min(draw2D.which, all.length - 1));
        const pick = all[draw2D.which];
        m = state.models[pick.m];
        within = pick.k;
      } else {
        m = app.currentModel();
        within = 0;
      }
    }
    if (!m?.topo) {
      try { await app.load(m); } catch (e) { /* the caller says so */ }
    }
    return m?.topo ? { m, ids, within, all } : null;
  }
  // --- the ligand's numbers, top left, live while it is built -------------------------
  //
  // MW, heavy atoms, logP and logD of whichever ligand the 2D panel is about, recomputed
  // on the same trigger as the drawing, so an added methyl or a swapped ring is answered
  // at once rather than at the end of the session.  It is affordable because it is cheap:
  // about 9 ms on the server, of which logD is 2.  The numbers are the report's own, so
  // a design cannot read one logD in the corner of the window and another in its report.
  //
  // The last numbers stay up, dimmed, while the next are fetched: blanking them made the
  // panel flicker on every edit, and a number that is one edit old and visibly so is
  // easier to read than no number at all.
  const LIGPROPS = [["MW", "MW", "molecular weight"],
                    ["heavy atoms", "N heavy", "heavy atoms (hydrogens not counted)"],
                    ["cLogP", "logP", "Crippen logP (the WLOGP of SwissADME)"],
                    ["logD", "logD", "logP corrected for what is ionised at pH 7.4"]];
  let pendingProps = 0;
  async function refreshLigProps() {
    const box = $("ligprops");
    if (state.ligProps === false) { box.hidden = true; box.dataset.at = ""; return; }
    const ticket = ++pendingProps;
    box.classList.add("stale");
    let out = null;
    try {
      const target = await ligandTarget();
      if (ticket !== pendingProps) return;
      if (target) out = await app.getJSON(
        `api/ligprops?m=${target.m.index}&which=${target.within}&sel=${target.ids.slice(0, 400).join(",")}`);
    } catch (e) {  // an exported page has no server to ask, and says nothing about it
      out = null;
    }
    if (ticket !== pendingProps) return;
    box.classList.remove("stale");
    if (!out || out.error || out.MW === undefined) { box.hidden = true; box.dataset.at = ""; return; }
    box.innerHTML = "";
    const add = (cls, text, title = "") => {
      const d = document.createElement("div");
      d.className = cls; d.textContent = text; d.title = title;
      box.append(d);
    };
    add("h", out.name || "ligand", out.formula || "");
    for (const [key, label, title] of LIGPROPS) {
      const v = out[key];
      add("k", label, title);
      add("v", v === null || v === undefined ? "--" : String(v),
          v === null ? "RDKit would not have this molecule" : title);
    }
    box.dataset.at = out.name || "ligand";
    box.hidden = false;
  }
  let pending2D = 0;
  async function refresh2D() {
    if ($("lig2d").hidden) return;
    const ticket = ++pending2D;
    const target = await ligandTarget();
    if (ticket !== pending2D) return;
    if (!target) return;
    const { m, ids, within, all } = target;
    const drawing = `${m.index}:${within}:${ids.join(",")}`;
    if (draw2D.at !== drawing) {  // another molecule: its own picture, not the last one's
      Object.assign(draw2D, { rotate: 0, flip: "", branches: [], layout: 0, picked: null });
      draw2D.at = drawing;
    }
    const dark = (draw2D.dark ?? document.body.classList.contains("dark")) ? 1 : 0;
    const how = `&which=${within}&h=${draw2D.hydrogens}&stereo=${draw2D.stereo ? 1 : 0}`
      + `&rotate=${draw2D.rotate}&flip=${draw2D.flip}&layout=${draw2D.layout}`
      + `&branches=${encodeURIComponent(JSON.stringify(draw2D.branches))}`;
    try {
      const out = await app.getJSON(`api/ligand2d?m=${m.index}&dark=${dark}&sel=${ids.slice(0, 400).join(",")}${how}`);
      if (ticket !== pending2D) return;
      const box = $("lig2d").querySelector(".lig2d-svg");
      box.innerHTML = out.svg;
      const whose = app.live().filter(x => x.shown).length > 1 ? `${m.name}: ` : "";
      say2D(`${whose}${out.name}  ·  click an atom to select it · click a bond to swing it`);
      out.coords.forEach(([x, y], k) => {
        const hit = el("div", { className: "hit", title: m.topo.atoms.name[out.atoms[k]] });
        hit.dataset.on = String(out.atoms[k]);
        hit.dataset.at = `${x},${y}`;
        Object.assign(hit.style, { left: `${x}px`, top: `${y}px` });
        hit.onclick = e => {
          // with a bond picked, an atom says which half should move
          const p = draw2D.picked, a = out.atoms[k];
          if (p && !e.shiftKey) {
            const far = sideOf(m, p.i, p.j);
            if (far && a !== p.i && a !== p.j) {
              if (!far.has(a)) flipSide(m);
              return;
            }
          }
          // the same atom again lets it go, as clicking past it does
          const now = app.selected(m);
          if (!e.shiftKey && now.length === 1 && now[0] === a) { drop2D(true); return; }
          app.select(m, [a], e.shiftKey ? "toggle" : "set");
        };
        box.append(hit);
      });
      // a handle on each bond a branch can be swung about, to pull apart groups the
      // layout has drawn over each other.  The picture moves, not the structure
      const at = new Map(out.atoms.map((a, k) => [a, out.coords[k]]));
      for (const [i, j] of rotatableBonds(m, at)) {
        const [xi, yi] = at.get(i), [xj, yj] = at.get(j);
        const A = m.topo.atoms.name;
        const p = draw2D.picked;
        const on = p && ((p.i === i && p.j === j) || (p.i === j && p.j === i));
        const turn = el("div", { className: `turn${on ? " on" : ""}`,
                                 title: on ? "click again: the other side swings"
                                   : `click to swing ${A[i]}-${A[j]} in the drawing` });  // fmt: skip
        turn.dataset.on = `${i},${j}`;
        turn.dataset.at = `${(xi + xj) / 2},${(yi + yj) / 2}`;
        Object.assign(turn.style, { left: `${(xi + xj) / 2}px`, top: `${(yi + yj) / 2}px` });
        turn.onclick = e => pickBond(e, m, [i, j]);
        box.append(turn);
      }
      tools2D(m, { ...out, all, at: draw2D.which });
    } catch (e) {
      $("lig2d").querySelector(".lig2d-title").textContent = e.message;
      $("lig2d").querySelector(".lig2d-svg").innerHTML = "";
    }
  }

  const say2D = text => { $("lig2d").querySelector(".lig2d-title").textContent = text; };

  // the drawing's own controls, under it: which ligand, how it is turned, what it
  // shows, and taking it away as a picture
  function tools2D(m, out) {
    const bar = $("lig2d").querySelector(".lig2d-tools");
    bar.innerHTML = "";
    const b = (label, title, run, on = false) => {
      const x = el("button", { className: on ? "on" : "", title }, label);
      x.onclick = run;
      bar.append(x);
      return x;
    };
    const again = () => refresh2D();
    // every ligand on show, across the models: a receptor's and each design of a
    // series alike, since a series is a model per design
    const all = out.all || [], many = all.length, at = out.at ?? 0;
    const naming = x => (x.model && x.label !== x.model ? `${x.label} (${x.model})` : x.label);
    if (many > 1 && out.which >= 0) {
      b("‹", "the ligand before this one", () => {
        reset2D(false);
        draw2D.which = (at - 1 + many) % many;
        again();
      });
      bar.append(el("span", { className: "which", title: all.map(naming).join(", ") },
                    `${at + 1}/${many}`));  // fmt: skip
      b("›", "the next ligand", () => {
        reset2D(false);
        draw2D.which = (at + 1) % many;
        again();
      });
    } else if (out.which < 0) {
      bar.append(el("span", { className: "which", title: "the molecule of the selection" }, "sel"));
    }
    b("⟲", "turn it 15° anticlockwise", () => { draw2D.rotate -= 15; again(); });
    b("⟳", "turn it 15° clockwise", () => { draw2D.rotate += 15; again(); });
    b("↔", "mirror it left to right", () => { draw2D.flip = draw2D.flip === "x" ? "" : "x"; again(); },
      draw2D.flip === "x");  // fmt: skip
    b("↕", "mirror it top to bottom", () => { draw2D.flip = draw2D.flip === "y" ? "" : "y"; again(); },
      draw2D.flip === "y");  // fmt: skip
    b("↺", "lay it out again, from another starting point (and undo any swung bonds)",
      () => { const which = draw2D.which; reset2D(); draw2D.which = which;
              draw2D.layout = Math.floor(Math.random() * 10000) + 1; again(); });  // fmt: skip
    const H = { none: "H−", polar: "H±", all: "H+" };
    const NEXT = { none: "polar", polar: "all", all: "none" };
    b(H[draw2D.hydrogens], "hydrogens: none, polar, or all of them",
      () => { draw2D.hydrogens = NEXT[draw2D.hydrogens]; again(); },
      draw2D.hydrogens !== "none");  // fmt: skip
    b("R/S", "mark the stereocentres RDKit can assign",
      () => { draw2D.stereo = !draw2D.stereo; again(); }, draw2D.stereo);  // fmt: skip
    b(draw2D.dark ?? document.body.classList.contains("dark") ? "☾" : "☀",
      "draw it light or dark, whatever the page is: a figure usually wants it light",
      () => { draw2D.dark = !(draw2D.dark ?? document.body.classList.contains("dark")); again(); },
      draw2D.dark !== null);  // fmt: skip
    b("copy", "copy the drawing as SVG: it pastes into Illustrator or Inkscape as "
      + "shapes, not as pixels", () => copy2D(out));  // fmt: skip
    b("svg", `save ${out.name}.svg, which stays sharp at any size`, () => save2D(out));
    swingRow(m, out);
  }

  // the picked bond's own row: which half of it swings, and how far
  function swingRow(m, out) {
    const p = draw2D.picked;
    const row = $("lig2d").querySelector(".lig2d-swing");
    row.innerHTML = "";
    row.hidden = !p;
    if (!p) return;
    const A = m.topo.atoms.name;
    const far = sideOf(m, p.i, p.j);
    if (!far) {  // the picked bond turned out to close a ring: nothing can swing
      row.append(el("span", { className: "which" }, `${A[p.i]}-${A[p.j]} is in a ring: it has no side to swing`));
      return;
    }
    const moving = far.size - 1;
    const side = el("button", { title: "swing the other half of the bond instead" },
                    `${A[p.i]}–${A[p.j]} ⇄`);  // fmt: skip
    side.onclick = () => flipSide(m);
    const at = swungBy();
    const slider = el("input", { type: "range", min: -180, max: 180, step: 1, value: Math.round(at),
                                 title: `swing ${A[p.j]} and the ${moving} atom${moving === 1 ? "" : "s"} on its side` });  // fmt: skip
    const readout = el("span", { className: "which" }, `${Math.round(at)}°`);
    // While the slider moves, the half that swings is turned here, in the drawing that
    // is already on the page -- one transform, no asking anyone.  Asking the server
    // for a new picture at every step was never going to be smooth: each one is a
    // whole molecule laid out and drawn again, and they queue up behind the slider.
    // The server draws it once, properly, when the slider is let go
    const preview = previewer(m, out, p, far, at);
    slider.oninput = () => {
      readout.textContent = `${+slider.value}°`;
      preview(+slider.value);
    };
    slider.onchange = () => swingTo(+slider.value);
    const zero = el("button", { title: "put this bond back where the layout had it" }, "0");
    zero.onclick = () => { slider.value = 0; readout.textContent = "0°"; swingTo(0); };
    const done = el("button", { title: "leave this bond alone" }, "✕");
    done.onclick = () => { draw2D.picked = null; refresh2D(); };
    row.append(side, slider, readout, zero, done);
  }
  // the drawing is vector: it is copied as SVG, which an illustrator opens as shapes
  async function copy2D(out) {
    const svg = $("lig2d").querySelector(".lig2d-svg svg");
    if (!svg) return;
    const text = new XMLSerializer().serializeToString(svg);
    try {
      // as an image where the browser will take one, and as the markup either way, so
      // it pastes into a drawing program and into an editor alike
      if (navigator.clipboard && window.ClipboardItem) {
        const blob = new Blob([text], { type: "image/svg+xml" });
        await navigator.clipboard.write([new ClipboardItem({
          "image/svg+xml": blob, "text/plain": new Blob([text], { type: "text/plain" }) })]);  // fmt: skip
      } else {
        await navigator.clipboard.writeText(text);
      }
      app.message(`${out.name}: copied as SVG · paste it into Illustrator or Inkscape`);
    } catch (e) {
      try {
        await navigator.clipboard.writeText(text);
        app.message(`${out.name}: copied as SVG`);
      } catch (err) { app.message(`could not reach the clipboard: use svg to save it`, true); }
    }
  }
  function save2D(out) {
    const svg = $("lig2d").querySelector(".lig2d-svg svg");
    if (!svg) return;
    const text = new XMLSerializer().serializeToString(svg);
    const url = URL.createObjectURL(new Blob([text], { type: "image/svg+xml" }));
    el("a", { href: url, download: `${out.name || "ligand"}.svg` }).click();
    app.message(`${out.name}.svg saved`);
  }

  // the bonds a torsion can be turned about: a single bond between two drawn heavy
  // atoms that each carry another heavy atom, and that is not in a ring -- a ring
  // bond has no side that can turn on its own.  (api/dihedral would refuse those
  // anyway; they are left without a handle so nothing is offered that cannot be done)
  function rotatableBonds(m, drawn) {
    const heavy = a => m.topo.atoms.element[a] !== "H";
    const B = m.topo.bonds, out = [];
    for (let k = 0; k < B.i.length; k++) {
      const i = B.i[k], j = B.j[k];
      if ((B.order[k] || 1) !== 1 || !drawn.has(i) || !drawn.has(j)) continue;
      if (m.topo.bondsOf[i].filter(heavy).length < 2) continue;
      if (m.topo.bondsOf[j].filter(heavy).length < 2) continue;
      if (joinedWithout(m, i, j)) continue;
      out.push([i, j]);
    }
    return out;
  }
  // i and j still joined when their own bond is left out: the bond closes a ring
  function joinedWithout(m, i, j) {
    const seen = new Set([i]), stack = [i];
    while (stack.length) {
      const a = stack.pop();
      for (const b of m.topo.bondsOf[a]) {
        if (a === i && b === j) continue;  // not across the bond itself
        if (b === j) return true;
        if (!seen.has(b)) { seen.add(b); stack.push(b); }
      }
    }
    return false;
  }

  // Clicking a bond picks it; the slider under the drawing then swings one side of
  // it, by as much as is wanted and back again.  Dragging the bond itself was all
  // there was before, and a drag is a poor way to land on an angle.
  //
  // Only the DRAWING moves.  A 2D diagram is a picture: a real torsion is turned in
  // the view itself (Alt + drag, or the Dihedral field below it).
  function pickBond(e, m, atoms) {
    e.preventDefault();
    e.stopPropagation();
    const [i, j] = atoms;
    const p = draw2D.picked;
    // the same bond again lets it go.  Which half moves is chosen with the button, or
    // by clicking an atom on the half that is standing still
    if (p && ((p.i === i && p.j === j) || (p.i === j && p.j === i))) {
      drop2D(true);
      return;
    }
    draw2D.picked = { i, j };
    refresh2D();
  }
  // Letting go of what was picked: the bond, and the selection with it.  Clicking the
  // same thing again, or past everything -- in the drawing or in the view -- says so.
  function drop2D(selection = false) {
    const had = draw2D.picked;
    draw2D.picked = null;
    if (selection && app.selection().length) {
      app.clearSelection();
      app.rebuild();
      app.onSelection();  // which draws the panel again
      return;
    }
    if (had) refresh2D();
  }
  // a click on the drawing, but not on anything in it
  $("lig2d").addEventListener("click", e => {
    if (e.target.closest(".hit, .turn, .lig2d-tools, .lig2d-swing")) return;
    drop2D(true);
  });
  // and a click in the view itself: the drawing is of what is going on there, so a
  // bond picked in it is no longer what the eye is on
  $("view").addEventListener("pointerdown", () => {
    if (draw2D.picked) { draw2D.picked = null; setTimeout(refresh2D, 0); }
  });

  // which side swings.  The bond is written the other way round and the angle negated,
  // which leaves the two halves in the same places relative to each other and moves
  // the other one from here on.  The drawing as a whole may come out turned: it is
  // laid out again around its own middle, and that middle has moved
  function flipSide(m) {
    const p = draw2D.picked;
    if (!p) return;
    const at = swungBy();
    draw2D.branches = draw2D.branches.filter(b => !(b[0] === p.i && b[1] === p.j));
    draw2D.picked = { i: p.j, j: p.i };
    if (at) draw2D.branches.push([p.j, p.i, -at]);
    refresh2D();
  }


  // the footer editing area: what the selection is, and its geometry to edit
  app.onSelection = () => {
    state.selHidden = false;  // a new selection is one to see
    refreshSelRow();
    markSelectedResidues();  // every atom of a picked residue, ribbon or not
    markBuilderH();  // a selection of its own brings its hydrogens out, in the Builder
    markCharge();
    refreshProteinBuilder();
    if (!$("helixbar").hidden) helix.refresh();
    ramaRefresh?.();
    footerEdit();
    footerSmiles();
    refreshSmilesBox();
    refreshChiralityBox();
    paintSequence();
  };
  function footerEdit() {
    setTimeout(refresh2D, 0);
    setTimeout(refreshLigProps, 0);  // the ligand's numbers, on the drawing's trigger
    const box = $("footer-edit");
    box.innerHTML = "";
    const sel = app.selection();
    const m = sel.length === 1 ? sel[0][0] : app.currentModel();
    $("f-cell").hidden = !(m?.box && m.box.flat().some(x => x));  // a periodic box: it can be drawn
    if (!m || !m.topo) return;
    const n = sel.reduce((k, [, ids]) => k + ids.length, 0);
    if (!n) {
      const R = m.topo.residues;
      box.append(el("span", { className: "what" },
        `${m.name}: ${m.topo.natoms} atoms, ${R.name.length} residues, ${m.topo.chains.name.length} chains`));
      return;
    }
    // one residue, whole (a ribbon clicked, a double-click): its name, number and chain
    const res = sel.length === 1 ? [...new Set(sel[0][1].map(a => m.topo.atoms.residue[a]))] : [];
    if (n > 1 && res.length === 1 && n === m.topo.residueAtoms[res[0]].length) {
      residueFields(box, m, sel[0][1]);
      return;
    }
    if (sel.length > 1 || n > 4) { box.append(el("span", { className: "what" }, `${n} atoms selected`)); return; }
    const atoms = orderChain(m, sel[0][1]);
    const { value } = n > 1 ? app.measure(m, atoms) : { value: 0 };
    const editable = m.topo.editable;
    const field = (v, digits, apply) => {
      const input = el("input", { value: v.toFixed(digits) });
      input.onkeydown = e => { if (e.key === "Enter") apply(+input.value); };
      const go = el("button", {}, "Apply");
      go.onclick = () => apply(+input.value);
      if (!editable) { input.disabled = true; go.disabled = true; }
      return [input, go];
    };
    if (n === 1) {
      const a = atoms[0];
      const name = el("input", { className: "name", value: m.topo.atoms.name[a] });
      name.onkeydown = e => { if (e.key === "Enter") edit("name", name.value); };
      name.disabled = !editable;
      box.append(el("span", { className: "what" }, "Atom"), name,
                 el("span", { className: "what" }, `[${m.topo.atoms.element[a]}]`));
      residueFields(box, m, atoms);
    } else if (n === 2) {
      const bonded = m.topo.bondsOf[atoms[0]].includes(atoms[1]);
      box.append(el("span", { className: "what" }, "Distance"),
                 ...field(value, 3, v => bonded ? serverEdit(m, "api/set_distance", { atoms, value: v }, false)
                                                : app.message("only a bond's length can be set", true)));
      if (bonded && editable) rotateWheel(box, m, atoms);
    } else if (n === 3) {
      box.append(el("span", { className: "what" }, "Angle"),
                 ...field(value, 2, v => serverEdit(m, "api/set_angle", { atoms, value: v }, false)));
    } else {
      box.append(el("span", { className: "what" }, "Dihedral"),
                 ...field(value, 2, v => serverEdit(m, "api/set_dihedral", { atoms, angle: v }, false)));
      const prof = el("button", {}, "Profile");
      prof.onclick = () => profilePanel(m, atoms);
      if (editable) box.append(prof);
    }
  }

  // the footer's residue name, number and chain, for one atom or one residue: Enter applies
  function residueFields(box, m, atoms) {
    const R = m.topo.residues, r = m.topo.atoms.residue[atoms[0]];
    const was = { name: R.name[r], resid: `${R.resid[r]}${R.insertion[r].trim()}`, chain: m.topo.chains.name[R.chain[r]] };
    const fields = {
      name: el("input", { className: "name", value: was.name, title: "residue name" }),
      resid: el("input", { className: "short", value: was.resid, title: "residue number (52A: with an insertion code)" }),
      chain: el("input", { className: "short", value: was.chain, title: "chain" }),
    };
    const apply = async () => {
      const value = {};
      for (const [k, f] of Object.entries(fields)) if (f.value.trim() !== was[k]) value[k] = f.value;
      if (!Object.keys(value).length) return;
      if (!await serverEdit(m, "api/edit", { op: "residue", atoms, value, hydrogens: false })) return;
      app.select(m, atoms, "set");  // relabelling keeps the atoms where they were
      app.message(`${was.name}${was.resid}: relabelled`);
    };
    for (const f of Object.values(fields)) {
      f.onkeydown = e => { if (e.key === "Enter") apply(); };
      f.disabled = !m.topo.editable;
    }
    box.append(el("span", { className: "what" }, "Residue"), fields.name, fields.resid,
               el("span", { className: "what" }, "Chain"), fields.chain);
  }

  // two bonded atoms: the Rotate wheel turns the bond, and Profile plots its energy
  async function rotateWheel(box, m, atoms) {
    let d;
    try { d = await app.post("api/dihedral", { m: m.index, atoms }); } catch (e) { return; }
    const wheel = el("input", { type: "range", min: -180, max: 180, step: 1, value: Math.round(d.angle),
                                title: `Rotate: ${d.atoms.map(a => m.topo.atoms.name[a]).join("–")}` });
    const label = el("span", { className: "what" }, `${d.name ? d.name.replace("chi", "χ") + " " : ""}${d.angle.toFixed(1)}°`);
    const turn = { ...d, model: m, base: m.pos.slice() };
    // the smaller side of the bond turns, until ⇄ says to turn the other one
    let other = d.other;
    const named = side => m.topo.atoms.name[side === "c" ? d.atoms[2] : d.atoms[1]];
    const swap = el("button", {}, "⇄");
    const retitle = () => {
      swap.title = `turning the ${named(turn.side)} side, ${turn.moving.length} atoms; `
                 + `click for the ${named(other.side)} side, ${other.moving.length}`;
    };
    retitle();
    const commit = () => serverEdit(m, "api/set_dihedral",
                                    { atoms: d.atoms, angle: +wheel.value, side: turn.side }, false);
    wheel.oninput = () => { app.turnDihedral(turn, +wheel.value); label.textContent = `${wheel.value}°`; };
    wheel.onchange = commit;
    swap.onclick = () => {
      // a-b-c-d ends at the same angle whichever side turns, so put the atoms back
      // where they were and turn the other side to that same angle
      m.pos = turn.base.slice();
      const was = { moving: turn.moving, sign: turn.sign, side: turn.side };
      Object.assign(turn, other);
      other = was;
      retitle();
      app.turnDihedral(turn, +wheel.value);
      if (+wheel.value !== Math.round(d.angle)) commit();
      app.message(`turning the ${named(turn.side)} side: ${turn.moving.length} atoms`);
    };
    const prof = el("button", {}, "Profile");
    prof.onclick = () => profilePanel(m, d.atoms, turn.side);
    box.append(el("span", { className: "what" }, "Rotate"), wheel, label, swap, prof);
  }

  // --- command line -------------------------------------------------------------------------------

  // The command line sits where the atom information does -- both are at the top left of
  // the view -- so opening it used to cover what the atom under the pointer is, which is
  // exactly what someone typing a selection wants to read.  Everything at that corner
  // moves down by the line's own height instead, measured rather than guessed, so it
  // stays right whatever the font or the zoom does to it.
  function clearsCLI() {
    const cli = $("cli");
    const h = cli.hidden ? 0 : cli.offsetHeight + 6;
    $("stage").style.setProperty("--cli-h", `${h}px`);
  }
  function openCLI(text = "") {
    $("cli").hidden = false;
    clearsCLI();
    $("cli-input").value = text;
    $("cli-input").focus();
  }
  const closeCLI = () => {
    $("cli").hidden = true;
    clearsCLI();
    $("cli-input").blur();
  };
  addEventListener("resize", clearsCLI);  // the line wraps at a narrow width
  clearsCLI();  // and right from the start, whichever way the line begins
  $("btn-cli").onclick = () => $("cli").hidden ? openCLI() : closeCLI();
  $("cli-close").onclick = closeCLI;
  // Enter runs a command and the line stays, empty, for the next; up and down bring
  // back the ones before; Esc, ✕ or Command again closes it
  const cliHistory = [];
  let cliAt = 0;
  $("cli").onsubmit = async e => {
    e.preventDefault();
    const input = $("cli-input"), text = input.value.trim();
    if (!text) return;
    if (cliHistory.at(-1) !== text) cliHistory.push(text);
    cliAt = cliHistory.length;
    input.value = "";
    await command(text);
  };
  $("cli-input").onkeydown = e => {
    const input = $("cli-input");
    if (e.key === "Escape") closeCLI();
    else if (e.key === "ArrowUp" && cliAt > 0) { e.preventDefault(); input.value = cliHistory[--cliAt]; }
    else if (e.key === "ArrowDown" && cliAt < cliHistory.length) { e.preventDefault(); input.value = cliHistory[++cliAt] ?? ""; }
  };

  // models by number (as the side bar lists them), by name, or all: "2", "1,3", "1FNA"
  function modelsNamed(spec) {
    const open = state.models.filter(m => !m.closed);
    if (spec === "all") return open;
    const out = [];
    for (const w of spec.split(",").filter(Boolean)) {
      const m = /^\d+$/.test(w) ? state.models[+w - 1] : open.find(m => m.name === w)
        ?? open.find(m => m.name.toLowerCase().includes(w.toLowerCase()));
      if (!m || m.closed) throw new Error(`no model ${w}: the side bar numbers them`);
      if (!out.includes(m)) out.push(m);
    }
    return out;
  }

  async function command(text) {
    if (!text) return;
    // "... in 2": the command acts on those models (shown first if hidden), not on every shown one
    let models = null;
    const at = text.match(/^(.*?)\s+in\s+(\S+)$/);
    if (at && !text.startsWith("model")) {
      try { models = modelsNamed(at[2]); } catch (e) { app.message(e.message, true); return; }
      text = at[1];
      const hidden = models.filter(m => !m.shown || !m.topo);
      if (hidden.length) await app.show(hidden);
      app.clearSelection();
      state.current = models[0].index;
      app.onSelection();
    }
    const [word, ...rest] = text.split(/\s+/);
    // a whole argument in quotes, as a shell takes it: the quotes go ("resname PL", a
    // path with spaces); a quoted value inside a selection (resname "PL") stays the
    // selection language's regex or literal
    const unquote = s => { const q = s.match(/^(["'])([\s\S]*)\1$/); return q && !q[2].includes(q[1]) ? q[2] : s; };
    const arg = unquote(rest.join(" "));
    // the atoms of a selection in each model (or the models named), else the targets
    const pairsOf = async sel => {
      sel = sel && unquote(sel);
      if (!sel && !models) return app.targets();
      const out = [];
      for (const m of models || app.shownModels()) out.push([m, sel ? await serverSelect(m, sel) : app.range(m.topo.natoms)]);
      return out;
    };
    const STYLE_WORDS = app.REP_STYLES.map(([s]) => s).join("|");
    switch (word) {
      case "help":
        app.message("a selection selects atoms (boonza's language, e.g. resname LIG or within 5 of resname LIG)\n"
          + `drawing: rep SEL [${STYLE_WORDS}] [COLOR] adds a representation · show SEL [STYLE] · hide SEL · `
          + "style STYLE [SEL] (those atoms in that style only) · color SCHEME [SEL] · label name|element|residue|charge|off [SEL] · "
          + "material opaque|glossy|matte|transparent|ghost · opacity 0.5 (the current representation's) · "
          + "surface [hydrophobic|electrostatic|COLOR] [coarse|standard|fine] [probe N] · center [SEL] · fit · focus · reset · smooth N (a trajectory, averaged over N frames on either side)\n"
          + "editing: select SEL · minimize · dynamics [PS] · ligandff gaff|openff-2.2.1|openff-2.3.0 [auto|am1bcc|nagl] · undo · redo · open PATH|PDB-ID · save PATH\n"
          + "models: model 2|1,3|NAME|all shows those alone · end a command with in 2 (or in 1,3, in NAME) to act on those models only");
        return;
      case "model": {  // show these models alone
        let these;
        try { these = modelsNamed(arg || "all"); } catch (e) { app.message(e.message, true); return; }
        const others = state.models.filter(m => m.shown && !these.includes(m));
        if (others.length) await app.show(others, false);
        await app.show(these);
        state.current = these[0].index;
        app.onSelection();
        app.message(`showing ${these.map(m => `${m.index + 1} ${m.name}`).join(", ")}`);
        return;
      }
      case "select": await selectServer(() => arg, models || undefined); return;
      case "rep": case "show": {  // rep SEL [STYLE] [COLOR]: the last words, when they are a style and a color
        const words = [...rest];
        let color = "element", style = "lines";
        if (words.length && isColor(words[words.length - 1]) && words.length > 1 && !app.repStyle(words[words.length - 1])) color = words.pop();
        if (words.length && app.repStyle(words[words.length - 1])) style = app.repStyle(words.pop());
        const sel = unquote(words.join(" ")) || (app.selection().length ? null : "all");
        addRep(await pairsOf(sel), { style, color, sel });
        return;
      }
      case "hide": hideAtoms(await pairsOf(arg), arg || null); return;
      case "material": case "opacity": {  // the current representation's: material NAME, opacity 0-1 (or %)
        const m = app.currentModel(), rep = currentRep(m);
        if (!rep) { app.message("no representation: make one first (rep SEL)", true); return; }
        if (word === "material") {
          if (!app.MATERIALS.some(([k]) => k === arg)) { app.message(`materials: ${app.MATERIALS.map(([k]) => k).join(", ")}`, true); return; }
          setRepMaterial(m, rep, arg);
        } else {
          const v = parseFloat(arg);
          if (!(v > 0)) { app.message("opacity 0.5 (or 50%)", true); return; }
          rep.opacity = Math.min(1, v > 1 ? v / 100 : v);
          app.repsChanged(m);
        }
        return;
      }
      case "center": if (arg) await selectServer(() => arg, models || undefined); app.centerView(); return;
      case "style": {
        const [s, ...sel] = rest;
        const style = app.repStyle(s);
        if (!style) { app.message(`styles: ${STYLE_WORDS.replaceAll("|", ", ")}`, true); return; }
        const what = unquote(sel.join(" "));
        if (app.isRibbon({ style }) || style === "surface") addRep(await pairsOf(what), { style, color: style === "surface" ? "white" : "ss", sel: what || null });
        else showAs(await pairsOf(what), style, what || null);
        return;
      }
      case "color": {
        const [c, ...sel] = rest;
        if (!isColor(c)) { app.message("colors: element, element/green, element/bfactor, chain, restype, resname, ss, spectrum, bfactor, or a name", true); return; }
        colorIn(await pairsOf(sel.join(" ")), c);
        return;
      }
      case "label": {
        const [mode, ...sel] = rest;
        if (mode !== "off") state.labelMode = mode;
        for (const [m, ids] of await pairsOf(sel.join(" "))) for (const a of ids) m.state.labels[a] = mode === "off" ? 0 : 1;
        app.rebuild();
        return;
      }
      case "minimize": await minimize(); return;
      case "ligandff": {  // ligandff [gaff|openff-2.2.1|openff-2.3.0] [auto|am1bcc|nagl]
        if (args[0]) {
          const want = args[0].toLowerCase(), q = (args[1] || "auto").toLowerCase();
          const ff = LIGAND_FFS.find(([k, label]) => k === want || label.toLowerCase().replace(" ", "-") === want
            || (want.startsWith("gaff") && k.startsWith("gaff")))?.[0];
          if (!ff) { app.message(`ligandff is ${LIGAND_FFS.map(([k]) => k).join(", ")}`, true); return; }
          if (!CHARGE_MODELS.some(([k]) => k === q)) { app.message("charges are auto, am1bcc or nagl", true); return; }
          if (state.ligandffs?.names[ff] === false) { app.message(`${ff} is not installed: bash install.sh --openff`, true); return; }
          if (q === "nagl" && !ff.startsWith("openff")) { app.message("NAGL charges go with an OpenFF force field", true); return; }
          localStorage.setItem("boonza.ligandff", ff);
          localStorage.setItem("boonza.chargeModel", ff.startsWith("openff") ? q : "auto");
          ligandFFShown();
        }
        app.message(`force field: ${forceFieldName()} (used the next time one is set up)`);
        return;
      }
      case "dynamics": case "md": await dynamics(args[0] ? { picoseconds: +args[0] } : {}); return;
      case "undo": await undo(); return;
      case "redo": await undo(true); return;
      case "open": await openPath(arg); return;
      case "save": await savePath(arg); return;
      case "focus": await focusLigand(); return;
      case "fit": app.viewAll(); return;
      case "smooth": {  // smooth N: the trajectory's smoothing window; smooth 0 or off: none
        const n = arg === "off" ? 0 : parseInt(arg);
        if (!(n >= 0)) { app.message("smooth N: each atom drawn at its average over N frames on either side (0 or off: as it is)", true); return; }
        $("smooth").value = Math.min(n, +$("smooth").max);
        await app.setFrame(state.frame);
        return;
      }
      case "surface": {  // surface [hydrophobic|electrostatic|COLOR] [coarse|standard|fine] [probe N]
        const grids = { coarse: 1.0, standard: 0.5, fine: 0.3 };
        const at = rest.indexOf("probe");
        if (at >= 0) {  // probe N: the probe's radius in A, for the surfaces drawn and those to come
          const r = parseFloat(rest[at + 1]);
          if (!(r >= 0.5 && r <= 10)) { app.message("surface probe N: the probe's radius in Å, from 0.5 to 10 (1.4: a water)", true); return; }
          rest.splice(at, 2);
          surfaceProbe(r);
          if (!rest.length) return;
        }
        for (const w of rest) if (w in grids) surfaceGrid(grids[w]);
        const kind = rest.find(w => ["electrostatic", "hydrophobic"].includes(w) || (named(w) && !(w in grids)));
        if (kind || !rest.length) addSurface(kind || "hydrophobic");
        return;
      }
      case "reset": app.resetView(); return;
      default: await selectServer(() => text, models || undefined);  // a selection
    }
  }

  // --- the Python console ---------------------------------------------------------------------------

  const pyHistory = [];
  let pyAt = 0;
  function togglePython() {
    if (!app.PYTHON) { app.message("the Python console is offered only when boonza view listens on 127.0.0.1", true); return; }
    const box = $("pyconsole");
    box.hidden = !box.hidden;
    if (!box.hidden) {
      if (!$("py-out").textContent) pyPrint("boonza view, Python. model0, model1 …: the models (boonza Systems); m: the current one; "
        + "sel: its selected atoms (an AtomSel); models: all of them (also by name).\n"
        + "view.select(atoms), view.show(atoms, style=...), view.hide, view.color(atoms, \"cyan\"), view.label, view.center: "
        + "atoms are a selection string, an AtomSel or indices; model=1 for another model.\n"
        + "Changes to a model (positions, atoms, bonds, charges) show up after the line, and Edit | Undo undoes them.\n", "");
      $("py-input").focus();
    }
  }
  function pyPrint(text, cls) {
    const span = el("span", { className: cls }, text);
    $("py-out").append(span);
    $("py-out").scrollTop = $("py-out").scrollHeight;
  }
  // a line typed in, or (script: its file's name) the script boonza view was started with, which
  // the server holds and runs itself
  async function runPython(code, script = "") {
    if (!script && !code.trim()) return;
    if (script) pyPrint(`>>> # ${script}\n`, "in");
    else {
      pyHistory.push(code); pyAt = pyHistory.length;
      pyPrint(code.split("\n").map((l, k) => (k ? "... " : ">>> ") + l).join("\n") + "\n", "in");
    }
    const m = app.selection()[0]?.[0] || app.currentModel();
    const sel = app.selected(m);
    try {
      const out = await app.post("api/python", script ? { script: true, m: m.index, sel } : { code, m: m.index, sel });
      const failed = /Traceback|Error/.test(out.output);
      if (out.output) pyPrint(out.output.endsWith("\n") ? out.output : out.output + "\n", failed ? "err" : "");
      if (script && failed) {  // a script that failed says so where it can be read
        $("pyconsole").hidden = false;
        app.message(`${script}: ${out.output.trim().split("\n").pop()}`, true);
      }
      for (const c of out.changed) {
        const model = state.models[c.m];
        if (model?.topo) await app.reloadModel(model, c.topology);
      }
      await doActions(out.actions);
    } catch (e) { pyPrint(e.message + "\n", "err"); }
  }
  async function doActions(actions) {
    for (const a of actions) {
      const m = state.models[a.m];
      if (!m) continue;
      if (!m.shown) await app.show([m]);
      await app.load(m);
      const st = m.state;
      if (a.do === "select") app.select(m, a.ids, a.add ? "add" : "set");
      else if (a.do === "show") addRep([[m, a.ids]], { style: app.repStyle(a.style || "lines") || "lines" });
      else if (a.do === "hide") hideAtoms([[m, a.ids]]);
      else if (a.do === "color") colorIn([[m, a.ids]], a.scheme);
      else if (a.do === "label") { if (a.mode !== "off") state.labelMode = a.mode; for (const k of a.ids) st.labels[k] = a.mode === "off" ? 0 : 1; }
      else if (a.do === "center" && a.ids.length) { const [c, r] = app.bounds(m, a.ids); app.flyTo(c, Math.max(r, 6)); }
    }
    app.rebuild();
  }
  $("btn-py").onclick = togglePython;
  app.runScript = name => runPython("", name);
  if (!app.PYTHON) $("btn-py").disabled = true;
  $("py-input").onkeydown = e => {
    const input = $("py-input");
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      const code = input.value;
      input.value = ""; input.rows = 1;
      runPython(code);
    } else if (e.key === "Enter") {
      input.rows = Math.min(8, input.value.split("\n").length + 1);
    } else if (e.key === "ArrowUp" && !input.value.slice(0, input.selectionStart).includes("\n") && pyHistory.length) {
      e.preventDefault(); pyAt = Math.max(0, pyAt - 1); input.value = pyHistory[pyAt];
    } else if (e.key === "ArrowDown" && !input.value.slice(input.selectionEnd).includes("\n") && pyAt < pyHistory.length) {
      e.preventDefault(); pyAt += 1; input.value = pyHistory[pyAt] ?? "";
    } else if (e.key === "Escape") {
      togglePython();
    }
    e.stopPropagation();
  };

  // --- keys -----------------------------------------------------------------------------------------

  window.addEventListener("keydown", e => {
    const typing = e.target.tagName === "INPUT" && !["range", "checkbox"].includes(e.target.type) || ["SELECT", "TEXTAREA"].includes(e.target.tagName);
    if (e.key === "Escape") {  // what is open closes; with nothing open, the selection clears
      const open = openMenus.some(Boolean) || !$("cli").hidden || app.toolActive();
      closeMenus(); if (!$("cli").hidden) closeCLI(); if (app.toolActive()) app.dropTool(); app.message("");
      if (!open && !typing && app.selection().length) { app.clearSelection(); app.rebuild(); app.onSelection(); }
      return;
    }
    if (typing) return;
    const ctrl = e.ctrlKey || e.metaKey;
    if (ctrl && e.key.toLowerCase() === "c" && !String(window.getSelection())) {
      e.preventDefault();
      // picked in the sequence bar: its letters; picked in the view: the molecules' SMILES
      if (seqLast && !$("seqbar").hidden && sequenceText(true)) copySequence(true); else copySmiles();
      return;
    }
    if (ctrl && e.key.toLowerCase() === "z") { e.preventDefault(); undo(e.shiftKey); }
    else if (ctrl && e.key.toLowerCase() === "y") { e.preventDefault(); undo(true); }
    else if (ctrl && e.key.toLowerCase() === "a") { e.preventDefault(); selectWhere(() => true); }
    else if (ctrl && e.key.toLowerCase() === "o") { e.preventDefault(); openPanel(); }
    else if (ctrl && e.key.toLowerCase() === "s") { e.preventDefault(); savePanel(); }
    else if (e.key === " ") { e.preventDefault(); openCLI(); }
    else if (e.key === "`") { e.preventDefault(); togglePython(); }
    else if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); deleteSelected(); }
    else if (e.key === "ArrowRight") app.setFrame(state.frame + 1);
    else if (e.key === "ArrowLeft") app.setFrame(state.frame - 1);
    else if (e.key === "ArrowDown" && app.live().length > 1) { e.preventDefault(); stepModel(1); }
    else if (e.key === "ArrowUp" && app.live().length > 1) { e.preventDefault(); stepModel(-1); }
    else if (e.key === "r" || e.key === "R") app.resetView();
    else if (e.key === "w" || e.key === "W") app.viewAll();
    else if (e.key === "F12") document.documentElement.requestFullscreen?.();
    // n, c, o, f, h: the clicked atom becomes that element (r and w are taken by the view)
    else if (!ctrl && !e.altKey && ELEMENT_KEYS[e.key.toLowerCase()] && app.selection().length) elementKey(ELEMENT_KEYS[e.key.toLowerCase()]);
  });
  const ELEMENT_KEYS = { n: "N", c: "C", o: "O", f: "F", h: "H" };
  const ELEMENT_KEY_MAX = 10;  // a key meant for one atom never rewrites a residue or a chain
  function elementKey(element) {
    const sel = app.selection();
    const n = sel.reduce((k, [, ids]) => k + ids.length, 0);
    if (sel.length > 1 || n > ELEMENT_KEY_MAX) {
      app.message(`${element}: select at most ${ELEMENT_KEY_MAX} atoms of one model (${n} selected)`, true);
      return;
    }
    if (!sel[0][0].topo.editable) { app.message("this model cannot be edited (a trajectory or a set of points)", true); return; }
    applyToAtoms({ kind: "element", value: element }, sel);
  }

  // --- the player -----------------------------------------------------------------------------------

  $("slider").oninput = () => app.setFrame(parseInt($("slider").value));
  $("play").onclick = () => app.play();
  $("smooth").onchange = () => app.setFrame(state.frame);
  window.addEventListener("resize", app.draw);

  // --- files to and from this computer -----------------------------------------------------------

  const DOWNLOADS = [["pdb", "PDB"], ["cif", "mmCIF"], ["sdf", "SDF (each molecule)"], ["mae", "Maestro (.mae)"],
                     ["dms", "DMS"], ["gro", "GROMACS (.gro)"]];
  // the selection's model and atoms (else the current model, whole) as a file in Downloads
  async function download(fmt, m = null, atoms = null) {
    const sel = app.selection();
    m = m || sel[0]?.[0] || app.currentModel();
    if (!m?.topo) { app.message("no model to download", true); return; }
    atoms = atoms ?? (sel.find(([x]) => x === m)?.[1] || []);
    try {
      const r = await fetch("api/download", { method: "POST", headers: { "Content-Type": "application/json", "X-Boonza-Token": app.TOKEN },
        body: JSON.stringify({ m: m.index, fmt, atoms, frame: Math.min(state.frame, m.topo.nframes - 1) }) });
      if (!r.ok) throw new Error((await r.json()).error || r.statusText);
      const name = /filename="([^"]+)"/.exec(r.headers.get("Content-Disposition") || "")?.[1] || `model.${fmt}`;
      el("a", { href: URL.createObjectURL(await r.blob()), download: name }).click();
      app.message(`downloaded ${name}${atoms.length && fmt !== "sdf" ? ` (${atoms.length} selected atoms)` : ""}`);
    } catch (e) { app.message(e.message, true); }
  }
  // files from this computer (dropped on the window, or picked): sent to boonza view and opened
  async function uploadFiles(files) {
    for (const f of files) {
      try {
        const r = await app.busy(`opening ${f.name}`, () => fetch("api/upload", { method: "POST", body: f,
          headers: { "X-Boonza-Token": app.TOKEN, "X-Filename": encodeURIComponent(f.name) } }));
        const out = await r.json();
        if (!r.ok) throw new Error(out.error || r.statusText);
        await addModels(out);
        app.message(`opened ${f.name}: ${out.added.length} model${out.added.length === 1 ? "" : "s"}`);
      } catch (e) { app.message(`${f.name}: ${e.message}`, true); }
    }
  }
  function browse() {
    const input = el("input", { type: "file", multiple: true });
    input.onchange = () => { panels.open?.remove(); delete panels.open; uploadFiles([...input.files]); };
    input.click();
  }
  if (!app.STATIC) {
    const files = e => [...(e.dataTransfer?.types || [])].includes("Files");
    window.addEventListener("dragover", e => { if (!files(e)) return; e.preventDefault(); $("stage").classList.add("dropping"); });
    window.addEventListener("dragleave", e => { if (!e.relatedTarget) $("stage").classList.remove("dropping"); });
    window.addEventListener("drop", e => {
      if (!files(e)) return;
      e.preventDefault();
      $("stage").classList.remove("dropping");
      uploadFiles([...e.dataTransfer.files]);
    });
  }

  // copy a model's atoms (a built ligand) into another model, where they are
  const copyIntoItems = (m, atoms) => () => {
    const others = app.live().filter(o => o !== m);
    return others.length ? others.map(o => ({ label: o.name, run: () => copyInto(m, o, atoms) }))
      : [{ label: "(no other model)", off: () => true }];
  };
  async function copyInto(m, o, atoms) {
    try {
      await app.load(o);
      const out = await app.post("api/copy_into", { m: m.index, into: o.index, atoms,
                                                     frame: Math.min(state.frame, m.topo.nframes - 1) });
      state.current = o.index;
      await app.reloadModel(o, true);
      await app.show([o]);
      app.message(`copied ${out.added} atoms of ${m.name} into ${o.name} · Edit | Undo with ${o.name} current takes them out`);
    } catch (e) { app.message(e.message, true); }
  }

  // A new model of these atoms (none: all of them) where they are, in the frame on
  // screen.  ``off``: out of this one too, with their hydrogens, as an edit Edit | Undo
  // takes back.
  async function cloneAtoms(m, ids, off = false) {
    if (off) {
      const A = m.topo.atoms, out = new Set(ids);
      for (const a of ids) for (const b of m.topo.bondsOf[a]) if (A.element[b] === "H") out.add(b);
      ids = [...out];
      if (ids.length >= m.topo.natoms) { app.message("that is every atom: clone it instead", true); return; }
    }
    try {
      const out = await app.post("api/clone", { m: m.index, atoms: ids, frame: Math.min(state.frame, m.topo.nframes - 1) });
      if (off && !await serverEdit(m, "api/edit", { op: "delete", atoms: ids, hydrogens: false })) return;
      app.clearSelection();
      await addModels(out, false);
      const made = state.models[out.added[0]];
      app.message(`${made.name}: ${off ? `split off ${m.name} (Edit | Undo puts the atoms back in it)` : `a copy from ${m.name}`}, a model of its own`);
    } catch (e) { app.message(e.message, true); }
  }
  async function cloneSelection(off = false) {
    const sel = app.selection();
    if (!sel.length) { app.message("select atoms first", true); return; }
    if (!off && sel.length > 1) return cloneMerged(sel);
    for (const [m, ids] of sel) await cloneAtoms(m, ids, off);
  }
  // atoms selected across several models (a CG frame and its probes, say): one new
  // model of them all, so File | Save Model keeps them together
  async function cloneMerged(sel) {
    try {
      const [first, ids] = sel[0];
      const out = await app.post("api/clone", { m: first.index, atoms: ids,
                                                 frame: Math.min(state.frame, first.topo.nframes - 1) });
      for (const info of out.models.slice(state.models.length)) state.models.push(app.newModel(info, state.models.length));
      const made = state.models[out.added[0]];
      for (const [m, more] of sel.slice(1))  // into the clone before its first load
        await app.post("api/copy_into", { m: m.index, into: made.index, atoms: more,
                                           frame: Math.min(state.frame, m.topo.nframes - 1) });
      app.clearSelection();
      state.current = made.index;
      await app.show([made]);
      app.message(`${made.name}: the selection from ${sel.map(([m]) => m.name).join(", ")} as one model`);
    } catch (e) { app.message(e.message, true); }
  }
  // A model apart into one model per chain or molecule, in a group, with the original
  // hidden and untouched: chain A of a homodimer can then be aligned onto chain B
  async function splitModel(m, by) {
    try {
      await app.load(m);
      const out = await app.post("api/split", { m: m.index, by, frame: Math.min(state.frame, m.topo.nframes - 1) });
      await addModels(out, false);
      await app.show(out.added.map(k => state.models[k]));
      await app.show([m], false);
      app.message(`${m.name} split into ${out.added.length} models · Align On… in a model's right-click menu superposes them`);
    } catch (e) { app.message(e.message, true); }
  }

  // Analyze | Ramachandran Plot: phi and psi of each residue of the current model at this
  // frame, over the regions residues usually take; the selected residues are marked, and
  // a click on a point selects its residue (Shift: adds or takes it away)
  const RAMA_CLUSTERS = [  // phi, psi, spread of each, weight: where residues are found
    [-63, -43, 15, 15, 1], [-120, 130, 25, 25, 0.8], [-65, 145, 15, 20, 0.7], [-90, 0, 20, 15, 0.3], [57, 47, 12, 12, 0.25],
    // and the broad bands around them that are allowed, if less often taken
    [-100, 30, 35, 55, 0.12], [-115, 160, 45, 40, 0.15], [-80, -40, 35, 30, 0.12], [65, 30, 18, 25, 0.08]];
  const ramaDensity = (phi, psi) => {
    const wrap = d => ((d + 540) % 360) - 180;
    let s = 0;
    for (const [p, q, sp, sq, w] of RAMA_CLUSTERS) s += w * Math.exp(-(wrap(phi - p) ** 2) / (2 * sp * sp) - (wrap(psi - q) ** 2) / (2 * sq * sq));
    return s;
  };
  const FAVORED = 0.35, ALLOWED = 0.06;
  // phi, psi of each residue with a backbone and bonded neighbors on both sides
  function phiPsi(m) {
    const T = m.topo, A = T.atoms, R = T.residues;
    const atom = (r, name) => T.residueAtoms[r].find(a => A.name[a] === name);
    const close = (a, b) => a !== undefined && b !== undefined && Math.hypot(...app.xyz(m, a).map((x, d) => x - app.xyz(m, b)[d])) < 2.0;
    const out = [];
    for (let r = 1; r < R.name.length - 1; r++) {
      if (R.kind[r] !== 1) continue;
      const n = atom(r, "N"), ca = atom(r, "CA"), c = atom(r, "C"), cp = atom(r - 1, "C"), nn = atom(r + 1, "N");
      if ([n, ca, c].some(a => a === undefined) || !close(cp, n) || !close(c, nn)) continue;
      out.push({ r, phi: app.measure(m, [cp, n, ca, c]).value, psi: app.measure(m, [n, ca, c, nn]).value });
    }
    return out;
  }
  let ramaRefresh = null;
  app.onFrame = () => ramaRefresh?.();
  function ramaPanel() {
    const m = app.selection()[0]?.[0] || app.currentModel();
    if (!m?.topo) { app.message("no model", true); return; }
    if (m.topo.cg) { app.message("a Ramachandran plot needs an all-atom protein (N, CA and C of each residue)", true); return; }
    const W = 330, H = 330, L = 34, B = 26, T0 = 8, R0 = 8;
    const x = phi => L + (phi + 180) / 360 * (W - L - R0), y = psi => T0 + (180 - psi) / 360 * (H - T0 - B);
    // the regions, drawn once as a small picture the plot stretches: favored darker than allowed
    const N = 72, pic = el("canvas", { width: N, height: N }), g = pic.getContext("2d"), img = g.createImageData(N, N);
    const accent = getComputedStyle(document.body).getPropertyValue("--accent").trim() || "#f0a23b";
    const rgb = /^#([0-9a-f]{6})$/i.test(accent) ? [0, 2, 4].map(k => parseInt(accent.slice(1 + k, 3 + k), 16)) : [240, 162, 59];
    for (let row = 0; row < N; row++) {
      for (let col = 0; col < N; col++) {
        const d = ramaDensity(-180 + (col + 0.5) * 360 / N, 180 - (row + 0.5) * 360 / N), k = 4 * (row * N + col);
        img.data.set([...rgb, d >= FAVORED ? 95 : d >= ALLOWED ? 38 : 0], k);
      }
    }
    g.putImageData(img, 0, 0);
    const cells = `<image href="${pic.toDataURL()}" x="${L}" y="${T0}" width="${W - L - R0}" height="${H - T0 - B}" preserveAspectRatio="none"/>`;
    const ticks = [-180, -90, 0, 90, 180].map(v => `<line x1="${x(v)}" x2="${x(v)}" y1="${T0}" y2="${H - B}" class="grid"/>`
      + `<line x1="${L}" x2="${W - R0}" y1="${y(v)}" y2="${y(v)}" class="grid"/>`
      + `<text x="${x(v)}" y="${H - 10}" text-anchor="middle">${v}</text><text x="${L - 4}" y="${y(v) + 3}" text-anchor="end">${v}</text>`).join("");
    panel("rama", "Ramachandran Plot", body => {
      const head = el("div", { className: "help", style: "margin:0 0 6px" });
      const box = el("div", { className: "plot rama" });
      const legend = el("div", { className: "help" });
      body.append(head, box, legend);
      const draw = () => {
        if (!m.topo || m.closed) return;
        const pts = phiPsi(m), A = m.topo.atoms, Rr = m.topo.residues;
        const picked = new Set(app.selected(m).map(a => A.residue[a]));
        const kind = r => Rr.name[r] === "GLY" ? "gly" : Rr.name[r] === "PRO" ? "pro" : "res";
        const dots = pts.map(p => `<circle cx="${x(p.phi).toFixed(1)}" cy="${y(p.psi).toFixed(1)}" r="${picked.has(p.r) ? 3.6 : 2.6}" class="${kind(p.r)}${picked.has(p.r) ? " on" : ""}" data-r="${p.r}"><title>${Rr.name[p.r]} ${Rr.resid[p.r]}${Rr.insertion[p.r].trim()} ${m.topo.chains.name[Rr.chain[p.r]] || ""}: φ ${p.phi.toFixed(0)}°, ψ ${p.psi.toFixed(0)}°</title></circle>`).join("");
        box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">${cells}${ticks}<text x="${(L + W) / 2}" y="${H}" text-anchor="middle">φ</text><text x="9" y="${(T0 + H - B) / 2}" text-anchor="middle">ψ</text>${dots}</svg>`;
        for (const c of box.querySelectorAll("circle")) c.onclick = e => app.select(m, m.topo.residueAtoms[+c.dataset.r], e.shiftKey ? "toggle" : "set");
        const general = pts.filter(p => kind(p.r) === "res");
        const fav = general.filter(p => ramaDensity(p.phi, p.psi) >= FAVORED).length;
        const out = general.filter(p => ramaDensity(p.phi, p.psi) < ALLOWED).length;
        head.textContent = `${m.name}${app.nframes() > 1 ? `, frame ${state.frame + 1}` : ""}: ${pts.length} residues`
          + (picked.size ? `, ${pts.filter(p => picked.has(p.r)).length} selected` : "")
          + (general.length ? ` · ${Math.round(100 * fav / general.length)}% favored, ${out} outside (glycine and proline aside)` : "");
      };
      legend.innerHTML = '<span class="key res"></span> residue <span class="key gly"></span> glycine <span class="key pro"></span> proline · '
        + "shaded: where residues are usually found (darker: favored), a rough guide rather than a validation. "
        + "Click a point to select its residue, Shift to add it.";
      draw();
      ramaRefresh = () => { if (box.isConnected) draw(); else ramaRefresh = null; };
    });
  }

  // Analyze | Hydrogen Bonds: between two selections, drawn green and dashed
  const HBOND_SETS = [["@ligand", "the ligand and the rest"], ["@sel", "the selection and the rest"],
    ["@chains", "chains (every interface)"], ["protein|water", "protein and water"], ["custom", "two selections…"]];
  function hbondPanel() {
    panel("hbonds", "Hydrogen Bonds", body => {
      const kind = el("select");
      for (const [v, l] of HBOND_SETS) kind.add(new Option(l, v));
      if (app.selection().length) kind.value = "@sel";
      const a = el("input", { placeholder: "selection A, e.g. chain A", spellcheck: false, style: "width:220px" });
      const b = el("input", { placeholder: "selection B (empty: the rest)", spellcheck: false, style: "width:220px" });
      const custom = [row(el("span", { className: "what" }, "A"), a), row(el("span", { className: "what" }, "B"), b)];
      const sync = () => custom.forEach(r => { r.style.display = kind.value === "custom" ? "" : "none"; });
      kind.onchange = sync;
      const result = el("p", { className: "help" });
      const go = button("Show", async () => {
        const v = kind.value;
        state.hbonds = v === "@sel" ? { sel: true } : v === "custom" ? { a: a.value.trim(), b: b.value.trim() || null }
          : v === "protein|water" ? { a: "protein", b: "water" } : { a: v, b: null };
        if (v === "custom" && !state.hbonds.a) { app.message("give selection A", true); return; }
        if (v === "@sel" && !app.selection().length) { app.message("select atoms first", true); return; }
        const { n, how } = await app.busy("finding hydrogen bonds", () => app.refreshHbonds());
        // the residues at both ends, so no bond hangs in the air: in sticks, those not drawn yet
        const ends = app.shownModels().map(m => {
          const ids = new Set();
          for (const [i, j] of m.hbonds || []) {
            for (const r of [m.topo.atoms.residue[i], m.topo.atoms.residue[j]]) {
              for (const a of m.topo.residueAtoms[r]) if (!m.state.show[a]) ids.add(a);
            }
          }
          return [m, [...ids]];
        });
        if (ends.some(([, ids]) => ids.length)) addRep(ends, { style: "sticks", label: "hydrogen-bonded residues" });
        else app.rebuild();
        result.textContent = `${n} hydrogen bond${n === 1 ? "" : "s"} (${how})`;
        app.message(result.textContent);
      }, "blue");
      const clear = button("Clear", () => {
        state.hbonds = null;
        for (const m of app.live()) m.hbonds = [];
        app.rebuild(); result.textContent = "";
      });
      body.append(row(el("span", { className: "what" }, "between"), kind), ...custom, row(go, clear), result);
      body.append(el("p", { className: "help" }, "With hydrogens: donor-acceptor within 3.5 Å and D-H…A above 120°. "
        + "Without (most PDB entries): N and O of different residues within 3.5 Å; Edit | Hydrogens | "
        + "Add Hydrogens adds them. Followed frame by frame."));
      sync();
    }, [innerWidth / 2 - 180, 80]);
  }

  // --- panels -----------------------------------------------------------------------------------------

  const panels = {};
  function panel(id, title, build, where = null) {
    if (panels[id]) {  // rebuilt (a count in it changed): where it was, not back at the start
      if (!where && panels[id].isConnected) where = [panels[id].offsetLeft, panels[id].offsetTop];
      panels[id].remove(); delete panels[id];
    }
    const p = el("div", { className: "panel" });
    const close = el("button", { title: "close" }, "✕");
    close.onclick = () => { p.remove(); delete panels[id]; };
    const bar = el("div", { className: "title" }, el("span", {}, title), close);
    const body = el("div", { className: "body" });
    p.append(bar, body);
    build(body, p);
    $("panels").append(p);
    // by default beside the button bar, anchored on the right so a panel that grows
    // (a plot arriving) stays on the screen
    if (where) { p.style.left = `${where[0]}px`; p.style.top = `${where[1]}px`; }
    else { p.style.right = "96px"; p.style.top = `${40 + Object.keys(panels).length * 28}px`; }
    let start = null;
    bar.onpointerdown = e => {
      if (e.target.closest("button")) return;  // the close button: a click, not a drag
      start = [e.clientX - p.offsetLeft, e.clientY - p.offsetTop];
      p.style.left = `${p.offsetLeft}px`; p.style.right = "auto";
      bar.setPointerCapture(e.pointerId);
    };
    bar.onpointermove = e => { if (start) { p.style.left = `${e.clientX - start[0]}px`; p.style.top = `${e.clientY - start[1]}px`; } };
    bar.onpointerup = () => { start = null; };
    panels[id] = p;
    return p;
  }
  const row = (...kids) => el("div", { className: "row" }, ...kids);
  const button = (label, run, cls = "") => { const b = el("button", { className: cls }, label); b.onclick = run; return b; };

  // --- the builder, docked on the left: atoms and groups; amino acids and caps ---------------

  const AMINO = ["ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET",
    "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"];
  let dockTab = "builder";

  function openDock(tab = dockTab) {
    dockTab = tab;
    $("ldock").hidden = false;
    $("window").classList.add("docked");
    for (const b of document.querySelectorAll("#ldock-tabs [data-tab]")) b.classList.toggle("on", b.dataset.tab === tab);
    const body = $("ldock-body");
    body.innerHTML = "";
    (tab === "protein" ? proteinBuilder : atomBuilder)(body);
    if (tab === "builder") {  // molecules grow at their hydrogens, so every hydrogen of
      // what the view draws has to be in a representation, and pickable -- a receptor's
      // as much as a ligand's, since an edited residue stays in its chain and is
      // classed with it.  Which of them are drawn is markBuilderH's business.
      const atomRep = r => r.on && !app.isRibbon(r) && r.style !== "surface";
      for (const m of app.shownModels()) {
        const A = m.topo.atoms, n = m.topo.natoms;
        for (const rep of m.reps) {
          if (!atomRep(rep)) continue;
          let grew = false;
          for (let a = 0; a < n; a++) {
            if (A.element[a] !== "H" || rep.mask[a]) continue;
            if (m.topo.bondsOf[a].some(b => rep.mask[b])) { rep.mask[a] = 1; grew = true; }
          }
          if (grew) app.colorRep(m, rep);
        }
        app.aggregate(m);
      }
      markBuilderH();
    }
    app.draw();
  }
  // While a Builder tool is armed, the hydrogens a molecule grows from are drawn
  // whatever the H setting says: the ligand's, and those of whatever is selected -- an
  // edited residue of the chain, which is classed with the receptor, is reached that
  // way.  The rest of a structure keeps the setting, and so does the ligand of a view
  // whose Builder merely sits open (every view opens with it): the H button kept
  // looking dead for ligands until the panel was closed.
  function markBuilderH() {
    // the Protein Builder too, for the selection's only: a mutated or added residue's
    // hydrogens, to see they are where they should be (its ligands keep the H setting)
    const on = !$("ldock").hidden && (dockTab === "builder" || dockTab === "protein");
    const ligands = dockTab === "builder" && app.toolActive();
    // every loaded model, not only those shown: a hidden one keeps no stale representation
    for (const m of app.live().filter(o => o.state)) {
      const A = m.topo.atoms, mark = m.state.showH;
      if (!mark) continue;
      mark.fill(0);
      // the representation of the previous marks goes whatever happens: the marks
      // follow the selection, and a rep left behind would draw a stale pocketful of
      // hydrogens -- and, with the heavy atoms it carries, a receptor's every N-H and
      // C-H over the cartoon, in pieces where the atom between them has no hydrogen
      m.reps = m.reps.filter(r => !r.builderH);
      if (on) {
        for (let a = 0; a < m.topo.natoms; a++) {
          if (A.element[a] !== "H") continue;
          const heavy = m.topo.bondsOf[a][0];
          if (heavy === undefined) continue;
          if ((ligands && A.class[heavy] === 1) || m.state.sel[heavy] || m.state.sel[a]) mark[a] = 1;
        }
        // a selected hydrogen whose heavy atom only a ribbon draws is in no atom
        // representation at all: its residue gets one, every atom of it.  (A hydrogen
        // with its heavy atom alone drew a residue in pieces: the C and O of a backbone
        // and whatever else carries no hydrogen were missing, and their bonds with
        // them.)  Only the selection's: a residue read as protein but bonded to no
        // other, at a gap, is classed with the ligands without being the ligand, and
        // the ribbon is all that was asked of it.
        const atomRep = r => r.on && !app.isRibbon(r) && r.style !== "surface";
        const left = new Set();
        for (let a = 0; a < m.topo.natoms; a++) {
          if (!mark[a] || m.reps.some(r => atomRep(r) && r.mask[a])) continue;
          const heavy = m.topo.bondsOf[a][0];
          if (heavy === undefined || !(m.state.sel[heavy] || m.state.sel[a])) continue;
          if (!m.reps.some(r => r.on && app.isRibbon(r) && r.mask[heavy])) continue;
          for (const b of m.topo.residueAtoms[A.residue[heavy]]) left.add(b);
        }
        if (left.size) {
          const rep = app.makeRep(m, { ids: [...left], label: "hydrogens", style: "sticks" });
          rep.builderH = true;
          m.reps.push(rep);
        }
      }
      app.aggregate(m);
    }
    app.rebuild();
  }

  // Every atom of a residue something in it is selected: a cartoon draws no side
  // chain, so picking a residue in a ribbon otherwise shows nothing of what was
  // picked.  One representation holds them all and is rebuilt as the selection
  // moves, so nothing accumulates; residues already drawn as atoms are left to
  // the representation that draws them.
  let showSelResidues = true;
  try { showSelResidues = localStorage.getItem("boonza.selResidues") !== "0"; } catch (e) { /* not kept */ }

  function markSelectedResidues() {
    for (const m of app.live().filter(o => o.state)) {
      const had = m.reps.some(r => r.selResidues);
      m.reps = m.reps.filter(r => !r.selResidues);
      const A = m.topo.atoms, want = new Set();
      if (showSelResidues && m.state.sel) {
        const residues = new Set();
        for (let a = 0; a < m.topo.natoms; a++) if (m.state.sel[a]) residues.add(A.residue[a]);
        const drawnBy = rep => rep.on && !rep.builderH && !rep.selResidues
                               && !app.isRibbon(rep) && rep.style !== "surface";
        for (const r of residues) {
          const atoms = m.topo.residueAtoms[r] || [];
          const heavy = atoms.filter(a => A.element[a] !== "H");
          if (!heavy.length) continue;
          if (m.reps.some(rep => drawnBy(rep) && heavy.some(a => rep.mask[a]))) continue;
          for (const a of atoms) want.add(a);
        }
      }
      if (want.size) {
        const rep = app.makeRep(m, { ids: [...want], label: "selected residues", style: "sticks" });
        rep.selResidues = true;
        m.reps.push(rep);
      }
      if (want.size || had) { app.aggregate(m); app.repsChanged(m); }
    }
  }

  function closeDock() {
    setTool(null);
    $("ldock").hidden = true;
    $("window").classList.remove("docked");
    markBuilderH();  // the hydrogens it marked go back to the H setting
    app.draw();
  }
  function toggleDock(tab) { if (!$("ldock").hidden && dockTab === tab) closeDock(); else openDock(tab); }
  for (const b of document.querySelectorAll("#ldock-tabs [data-tab]")) b.onclick = () => openDock(b.dataset.tab);
  $("ldock-close").onclick = closeDock;
  const grid = (cls = "grid") => el("div", { className: cls });

  // Draw tools: pick one, then click in the view -- a hydrogen grows the molecule from
  // it, an atom is changed, a bond takes the order, empty space starts a new molecule.
  // With atoms selected, a tool acts on them at once instead.
  const ELEMENT_SMILES = { C: "C", N: "N", O: "O", S: "S", P: "P", F: "F", Cl: "Cl", Br: "Br", I: "I" };
  const RINGS = [["Benzene", "c1ccccc1"], ["Pyridine", "c1ccncc1"], ["Pyrimidine", "c1cncnc1"], ["Pyrrole", "c1cc[nH]c1"],
    ["Imidazole", "c1c[nH]cn1"], ["Pyrazole", "c1cn[nH]c1"], ["Thiophene", "c1ccsc1"], ["Furan", "c1ccoc1"],
    ["Cyclopropane", "C1CC1"], ["Cyclobutane", "C1CCC1"], ["Azetidine", "C1CNC1"], ["Oxetane", "C1COC1"],
    ["Cyclopentane", "C1CCCC1"], ["Cyclohexane", "C1CCCCC1"], ["Piperidine", "C1CCNCC1"],
    ["Piperazine", "C1CNCCN1"], ["Morpholine", "C1COCCN1"], ["Naphthalene", "c1ccc2ccccc2c1"], ["Indole", "c1ccc2[nH]ccc2c1"]];
  let tool = null;  // {kind: element|smiles|bond|charge|erase, value, label}

  function setTool(next) {
    const same = tool && next && tool.kind === next.kind && tool.value === next.value;
    const was = !!tool;
    tool = same ? null : next;
    for (const b of document.querySelectorAll("#ldock [data-tool]")) b.classList.toggle("armed", !!tool && b.dataset.tool === `${tool.kind}:${tool.value}`);
    $("stage").classList.toggle("drawing", !!tool);
    if (tool) app.message(toolHelp(tool));
    else app.message("");
    // a tool grows molecules at hydrogens: the ligand's come out while one is armed
    if (!!tool !== was) markBuilderH();
  }
  function toolHelp(t) {
    if (t.kind === "bond") return `${t.label}: click a bond (Esc: done)`;
    if (t.kind === "charge") return `charge ${t.label}: click an atom (Esc: done)`;
    if (t.kind === "erase") return "Erase: click an atom or a bond to remove it (Esc: done)";
    if (t.ring) return `${t.label}: click a hydrogen to grow it from, an atom to build it through, a bond to fuse it on, or empty space for a new molecule (Esc: done)`;
    return `${t.label}: click a hydrogen to grow from it, ${t.kind === "element" ? "an atom to make it " + t.value + ", " : "an atom to attach it, "}`
      + "or empty space for a new molecule (Esc: done)";
  }
  app.toolActive = () => !!tool;
  app.dropTool = () => setTool(null);

  // a tool's button: with atoms selected it acts on them, else it is picked up
  // The charge buttons show the formal charge of what is selected: the one every
  // selected atom has is outlined (none when they differ, or it is past -1..+1), so a
  // click on an atom says what it is and a click on a button is seen to have taken
  function markCharge() {
    const sel = app.selection();
    const charges = new Set(sel.flatMap(([m, atoms]) => atoms.map(a => m.topo.atoms.charge?.[a] ?? 0)));
    const q = charges.size === 1 ? [...charges][0] : null;
    for (const b of document.querySelectorAll('#ldock [data-tool^="charge:"]')) {
      const is = q !== null && b.dataset.tool === `charge:${q}`;
      b.classList.toggle("current", is);
      b.title = is ? `the formal charge of the selected atom${sel[0][1].length > 1 || sel.length > 1 ? "s" : ""}` : "";
    }
  }
  function toolButton(label, next, cls = "") {
    const b = button(label, () => {
      const sel = app.selection();
      if (sel.length && next.kind !== "erase") { applyToAtoms(next, sel); return; }
      setTool(next);
    }, cls);
    b.dataset.tool = `${next.kind}:${next.value}`;
    if (tool && tool.kind === next.kind && tool.value === next.value) b.classList.add("armed");
    return b;
  }

  async function applyToAtoms(t, sel) {
    if (t.kind === "bond" && sel.length > 1) {
      app.message("those atoms are in two models, and a bond is within one: right-click one model, Copy Into the other, then bond them", true);
      return;
    }
    const [m, atoms] = sel[0];
    if (t.kind === "element") await serverEdit(m, "api/edit", { op: "element", atoms, value: t.value, hydrogens: autoH() });
    else if (t.kind === "charge") await setCharge(m, atoms, t.value);
    else if (t.kind === "bond") {
      if (atoms.length !== 2) { app.message(`select the bond's two atoms, not ${atoms.length} (or click a bond with the tool)`, true); return; }
      const names = atoms.map(a => m.topo.atoms.name[a]).join("–");
      const [p, q] = atoms.map(a => app.xyz(m, a));
      const d = Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
      if (t.value === 0) {
        if (!m.topo.bondsOf[atoms[0]].includes(atoms[1])) { app.message(`${names} are not bonded`, true); return; }
        if (!await serverEdit(m, "api/edit", { op: "bond", atoms, value: 0, hydrogens: autoH() })) return;
        app.message(`bond broken: ${names} · Edit | Undo puts it back`);
        return;
      }
      if (!await serverEdit(m, "api/edit", { op: "bond", atoms, value: t.value, hydrogens: autoH() })) return;
      // the atoms stay where they are: a bond made across a gap is as long as the gap
      app.message(`${t.label}: ${names}, ${d.toFixed(2)} Å · Edit | Undo takes it back`
        + (d > 2.2 ? " · long for a bond, the atoms were not moved: Clean Up with them selected brings them together" : ""));
    } else if (t.kind === "smiles" && t.ring) {
      // a ring on a selected atom is built through it, on a selected bond fused on it
      const A = m.topo.atoms;
      if (atoms.length === 1 && A.element[atoms[0]] === "H") await serverEdit(m, "api/edit", { op: "attach", atoms, value: t.value, hydrogens: false });
      else if (atoms.length > 2 || (atoms.length === 2 && !m.topo.bondsOf[atoms[0]].includes(atoms[1]))) app.message(`${t.label}: select one atom, or the two atoms of a bond (${atoms.length} selected)`, true);
      else if (await serverEdit(m, "api/edit", { op: "fuse", atoms, value: t.value, hydrogens: false })) app.message(`${t.label} ${atoms.length === 2 ? "fused on the bond" : "built through the atom"} · Edit | Undo takes it back`);
    } else if (t.kind === "smiles") await serverEdit(m, "api/edit", { op: "attach", atoms: [atoms[0]], value: t.value, hydrogens: false });
  }

  // the model new molecules go into: the current one if it can take them, else a new one
  const canTake = m => m && !m.closed && m.shown && m.topo?.editable;
  async function newMolecule(smiles, center, intoNew = false) {
    const m = app.currentModel();
    try {
      if (!intoNew && canTake(m)) {
        await serverEdit(m, "api/edit", { op: "molecule", value: { smiles, centre: center } });
      } else {
        const out = await app.busy("building", () => app.post("api/build", { smiles, centre: center }));
        await addModels(out, false);
        setHydrogens("all");
      }
      app.message(`added ${smiles}: grow it by clicking its hydrogens with a tool`);
    } catch (e) { app.message(e.message, true); }
  }

  // a click in the view while a tool is picked up: true when the tool took it
  app.applyTool = (hit, x, y) => {
    if (!tool) return false;
    const t = tool;
    (async () => {
      if (!hit) {
        if (t.kind === "element" || t.kind === "smiles") await newMolecule(t.kind === "element" ? ELEMENT_SMILES[t.value] || t.value : t.value, app.unproject(x, y));
        return;
      }
      const m = hit.model;
      if (!m.topo.editable) { app.message("this model cannot be edited (a trajectory or a set of points)", true); return; }
      const A = m.topo.atoms;
      let atom = hit.atom;
      if (atom === undefined && hit.atoms) {
        if (t.kind === "bond" || t.kind === "erase") {
          await serverEdit(m, "api/edit", { op: "bond", atoms: hit.atoms, value: t.kind === "erase" ? 0 : t.value, hydrogens: autoH() });
          return;
        }
        if (t.ring && hit.atoms.every(a => A.element[a] !== "H")) {  // a ring fused on the bond
          await serverEdit(m, "api/edit", { op: "fuse", atoms: hit.atoms, value: t.value, hydrogens: false });
          return;
        }
        atom = app.nearerAtom(hit.model, hit.atoms, x, y);
      }
      if (atom === undefined) { app.message("click an atom or a bond", true); return; }
      if (t.kind === "bond") { app.message("click a bond (between two atoms), not an atom", true); return; }
      if (t.kind === "erase") { await serverEdit(m, "api/edit", { op: "delete", atoms: [atom], hydrogens: autoH() }); return; }
      if (t.kind === "charge") { await setCharge(m, [atom], t.value); return; }
      if (t.kind === "element" && A.element[atom] !== "H") {
        await serverEdit(m, "api/edit", { op: "element", atoms: [atom], value: t.value, hydrogens: autoH() });
        return;
      }
      if (t.ring && A.element[atom] !== "H") {  // a ring built through the atom
        await serverEdit(m, "api/edit", { op: "fuse", atoms: [atom], value: t.value, hydrogens: false });
        return;
      }
      const smiles = t.kind === "element" ? ELEMENT_SMILES[t.value] : t.value;
      if (!smiles) { app.message("hydrogens grow from atoms: pick C, N, O or a group", true); return; }
      await serverEdit(m, "api/edit", { op: "attach", atoms: [atom], value: smiles, hydrogens: false });
    })();
    return true;
  };

  // SMILES of the selected molecules (else of the current model's ligands)
  // exact: of the atoms themselves (each bonded piece), not the molecules they are in
  async function smilesOf(m, ids = [], exact = false) {
    return (await app.getJSON(`api/smiles?m=${m.index}&sel=${ids.slice(0, 5000).join(",")}${exact ? "&exact=1" : ""}`)).molecules;
  }
  async function copyText(text) {
    try { await navigator.clipboard.writeText(text); return true; } catch (e) {
      const ta = el("textarea", { value: text });
      document.body.append(ta); ta.select();
      const ok = document.execCommand("copy");
      ta.remove();
      return ok;
    }
  }
  async function copySmiles() {
    const sel = app.selection();
    const m = sel[0]?.[0] || app.currentModel();
    if (!m?.topo) { app.message("no molecule: build or open one", true); return; }
    try {
      const mols = (await smilesOf(m, sel[0]?.[1] || [])).filter(x => x.smiles);
      if (!mols.length) { app.message("no molecule with a SMILES here: select one (double-click picks a molecule)", true); return; }
      const text = mols.map(x => x.smiles).join("\n");
      app.message((await copyText(text)) ? `copied: ${mols.map(x => x.smiles).join("  ")}` : `could not reach the clipboard: ${text}`);
    } catch (e) { app.message(e.message, true); }
  }
  app.copySmiles = copySmiles;

  // the builder's SMILES box: what is selected, or the model's molecules
  let smilesTicket = 0;
  async function refreshSmilesBox() {
    const box = document.querySelector("#ldock .smiles-box");
    if (!box) return;
    const ticket = ++smilesTicket;
    const sel = app.selection();
    const m = sel[0]?.[0] || app.currentModel();
    box.innerHTML = "";
    if (!m?.topo || m.closed) { box.append(el("p", { className: "help" }, "Nothing built yet.")); return; }
    let mols;
    try { mols = await smilesOf(m, sel[0]?.[1] || []); } catch (e) { mols = []; }
    if (ticket !== smilesTicket) return;
    if (!mols.length) { box.append(el("p", { className: "help" }, "Select a molecule (double-click it) to see its SMILES.")); return; }
    for (const x of mols.slice(0, 12)) {
      const text = el("code", { title: x.smiles || x.note }, x.smiles || x.note);
      const copy = button("Copy", async () => app.message((await copyText(x.smiles)) ? `copied ${x.smiles}` : x.smiles));
      copy.disabled = !x.smiles;
      box.append(el("div", { className: "smiles-row" }, el("span", { className: "what" }, `${x.name} · ${x.heavy}`), text, copy));
      if (x.smiles && x.note) box.append(el("p", { className: "help" }, x.note));
    }
    box.append(row(
      ...(mols.length > 1 ? [button("Copy all", async () => {
        const all = mols.filter(x => x.smiles).map(x => x.smiles).join("\n");
        app.message((await copyText(all)) ? `copied ${mols.length} SMILES` : all);
      })] : []),
      button("Download SDF", () => download("sdf", m, sel[0]?.[1] || []))));
  }

  // The Builder's Chirality section, live on the selection: select one atom and it
  // says whether it is a stereocentre and which hand it is, so a centre can be read
  // without opening anything and turned over in one click.  Amber is what it is
  // now, as everywhere else in this dock, and the plain button beside it is the
  // other hand -- it used to be the other way round, which read as "click the
  // highlighted one" and turned the centre over by accident.
  let chiralTicket = 0;
  async function refreshChiralityBox() {
    const box = document.querySelector("#ldock .chirality-box");
    if (!box) return;
    const ticket = ++chiralTicket;
    const say = (...kids) => {
      if (ticket !== chiralTicket) return;  // a later selection already answered
      box.innerHTML = "";
      box.append(...kids);
    };
    const help = t => el("p", { className: "help" }, t);
    const sel = app.selection();
    if (sel.length !== 1 || sel[0][1].length !== 1) {
      say(help("Select one atom — the centre — to read and change its configuration."));
      return;
    }
    const [m, atoms] = sel[0];
    const a = atoms[0], name = m.topo.atoms.name[a];
    let info;
    try { info = await app.getJSON(`api/stereocentre?m=${m.index}&a=${a}`); }
    catch (e) { say(help(e.message)); return; }
    if (info.error) { say(el("p", { className: "what" }, `${name}: ${info.error}`)); return; }
    const now = info.cip, dl = info.dl;
    if (!now) {
      say(el("p", { className: "what" }, `${name} has no configuration assigned`),
          help("RDKit assigns it none: its four branches are not all different, or it has "
             + "fewer than four."));
      return;
    }
    const set = async want => {
      const out = await serverEdit(m, "api/set_chirality", { atom: a, want });
      if (!out) return;
      app.message(out.changed
        ? `${name}: ${out.was} → ${out.is}, ${out.moved} atoms moved (Edit | Undo takes it back)`
        : `${name} is already ${out.is}`);
      refreshChiralityBox();
    };
    const seg = (options, cur) =>
      row(...options.map(w => button(w, () => set(w), w === cur ? "armed" : "")));
    const kids = [el("p", { className: "what" }, `${name} is ${now}${dl ? ` — ${dl}` : ""}`),
                  seg(["R", "S"], now)];
    if (info.alpha) {
      kids.push(seg(["D", "L"], dl));
      kids.push(help("An alpha carbon, so D and L name it too (L is S for every amino acid but "
                   + "cysteine, whose sulfur outranks its carboxyl)."));
    }
    kids.push(help(`Amber is what it is now; click the other to turn it over. Its two smallest `
                 + `branches — here ${info.branches.map(b => b.length).join(", ")} atoms — swap `
                 + `places rigidly, so nothing is rebuilt.`));
    say(...kids);
  }

  function atomBuilder(body) {
    body.append(el("h3", {}, "SMILES"));
    body.append(el("div", { className: "smiles-box" }));
    refreshSmilesBox();
    body.append(el("p", { className: "help" }, "Pick a tool, then click in the view: a hydrogen grows the molecule "
      + "from it, an atom changes, empty space starts a new molecule. With atoms selected, a tool acts on them. Esc puts the tool down."));
    body.append(el("h3", {}, "Chirality"));
    body.append(el("div", { className: "chirality-box" }));
    refreshChiralityBox();
    body.append(el("h3", {}, "Atoms"));
    const g = grid();
    for (const e of ELEMENTS) if (e !== "H") g.append(toolButton(e, { kind: "element", value: e, label: e }));
    g.append(toolButton("H", { kind: "element", value: "H", label: "H" }));
    g.append(toolButton("Erase", { kind: "erase", value: "", label: "Erase" }));
    body.append(g);
    const other = el("input", { placeholder: "other element (e.g. Se)", spellcheck: false });
    body.append(row(other, button("Pick", () => other.value.trim() && setTool({ kind: "element", value: other.value.trim(), label: other.value.trim() }))));
    body.append(el("h3", {}, "Hydrogens, geometry"));
    body.append(row(button("Add / Adjust H", () => hydrogens("add")), button("Delete H", () => hydrogens("delete")),
                    button("Clean Up", cleanUp)));
    body.append(row(button("Delete selected", deleteSelected), button("Undo", () => undo()), button("Redo", () => undo(true))));
    const auto = el("input", { type: "checkbox", checked: autoH() });
    auto.onchange = () => localStorage.setItem("boonza.autoH", auto.checked ? "1" : "0");
    body.append(row(el("label", {}, auto, " adjust hydrogens after each edit")));
    body.append(el("h3", {}, "Bonds and charges"));
    // No bond breaks it: the two selected atoms', or the bond clicked with it
    const breaker = toolButton("No bond", { kind: "bond", value: 0, label: "No bond" });
    breaker.title = "Break the bond between the two selected atoms, or click a bond with it";
    body.append(row(...[["Single", 1], ["Double", 2], ["Triple", 3]].map(([l, v]) => toolButton(l, { kind: "bond", value: v, label: `${l} bond` })), breaker));
    body.append(row(...[["−1", -1], ["0", 0], ["+1", 1]].map(([l, v]) => toolButton(l, { kind: "charge", value: v, label: l }))));
    setTimeout(markCharge, 0);  // once the panel is in the page: what is selected now
    body.append(el("h3", {}, "Rings"));
    const rings = grid("grid wide");
    for (const [n, smi] of RINGS) {
      const b = toolButton("", { kind: "smiles", value: smi, label: n, ring: true }, "group");
      b.title = `${n}: ${smi} (on a selected atom, built through it; on a bond, fused on it)`;
      b.append(el("span", {}, n), el("small", {}, smi));
      rings.append(b);
    }
    body.append(rings);
    body.append(el("h3", {}, "Functional groups"));
    const fg = grid("grid wide");
    for (const [n, smi] of Object.entries(app.state.groups || {})) {  // the name, its SMILES below
      const b = toolButton("", { kind: "smiles", value: smi, label: n }, "group");
      b.title = `${n}: ${smi} (the first atom bonds)`;
      b.append(el("span", {}, n), el("small", {}, smi));
      fg.append(b);
    }
    body.append(fg);
    const smiles = el("input", { placeholder: "a group as SMILES, first atom bonds", spellcheck: false });
    body.append(row(smiles, button("Pick", () => smiles.value.trim() && setTool({ kind: "smiles", value: smiles.value.trim(), label: smiles.value.trim() }))));
    body.append(el("h3", {}, "New molecule from SMILES"));
    const mol = el("input", { placeholder: "e.g. CC(=O)Oc1ccccc1C(=O)O", spellcheck: false });
    const fresh = el("input", { type: "checkbox", checked: !canTake(app.currentModel()) || app.currentModel()?.group !== "built" });
    const add = button("Add", () => mol.value.trim() && newMolecule(mol.value.trim(), app.camera.center.slice(), fresh.checked));
    mol.onkeydown = e => { if (e.key === "Enter") add.click(); };
    body.append(row(mol, add), row(el("label", {}, fresh, " as a new model")));
    body.append(el("p", { className: "help" }, "Clean Up relaxes the selected molecules (else every small molecule) "
      + "with MMFF94, alone. Alt + middle drag moves the selected atoms, Alt + left drag turns a selected bond."));
  }

  async function cleanUp() {
    const m = actingModel();
    if (!m) return;
    const sel = app.selected(m);
    const out = await busyEdit(m, "cleaning up", { op: "cleanup", atoms: sel });
    if (out) app.message(`cleaned up ${out.molecules} molecule${out.molecules === 1 ? "" : "s"} (${out.forcefield})`);
  }

  // a molecule drawn in pieces, each capped with the next one's first atoms: the caps go
  // and the pieces are bonded where they sat on each other.  A backbone that runs
  // through the joins is found then, and drawn as a cartoon
  async function joinPieces() {
    const m = actingModel();
    if (!m) return;
    const had = (m.topo.strands || []).length;
    const out = await serverEdit(m, "api/edit", { op: "join" });
    if (!out) return;
    const strands = m.topo.strands || [];
    const ids = [...new Set(strands.flatMap(run => run.map(([t]) => t)))];
    const ribbon = m.reps.some(r => app.isRibbon(r) && ids.some(a => r.mask[a]));
    // in the colour of the molecule's carbons, as the ribbon it would have opened with
    const carbon = m.reps.map(r => /^element\/(.+)$/.exec(r.color || "")?.[1]).find(Boolean);
    if (ids.length && !ribbon) addRep([[m, ids]], { style: "cartoon", color: carbon || "element", label: "backbone" });
    app.message(`joined ${out.molecules[0]} overlapping pieces into ${out.molecules[1] === 1 ? "one molecule" : out.molecules[1] + " molecules"} `
      + `(${out.joined} doubled atoms and their hydrogens removed)`
      + (strands.length > had ? ": its backbone is drawn as a cartoon" : "") + ". Undo puts the pieces back.");
  }

  // a helix turned about its own axis, and moved along it: which side chains face a
  // partner, and the register, with the helix left where it lies (Build | Turn About
  // Helix Axis).  Two sliders at the bottom middle of the view, as a bond's Rotate
  // wheel is at its corner.  The selected atoms' molecules move, or the whole current
  // model; the axis is the server's, read from the trace.  A slider says how far the
  // molecule is from where it stood when the bar opened; while it is dragged the atoms
  // are turned here, and the server moves them (one step for Undo) when it is let go
  const helix = { aim: null, done: [0, 0], drag: null, pos: null, asked: 0, busy: false };
  function helixBar(show = $("helixbar").hidden) {
    const bar = $("helixbar");
    bar.hidden = !show;
    bar.innerHTML = "";
    helix.aim = helix.drag = null;
    if (!show) return;
    const slider = (max, step) => el("input", { type: "range", min: -max, max, step, value: 0, disabled: true });
    const number = () => el("input", { className: "num", value: "0", disabled: true });
    const turn = slider(180, 1), slide = slider(15, 0.1), deg = number(), len = number();
    turn.title = "turn about the helix axis: + is clockwise seen from the N terminus";
    slide.title = "move along the helix axis: + is toward the C terminus";
    const note = el("span", { className: "note" });
    const zero = button("0", () => { turn.value = slide.value = 0; show2(); commit(); });
    zero.title = "back to where it stood when this opened";
    const close = button("✕", () => helixBar(false));
    const show2 = () => { deg.value = `${+turn.value}`; len.value = `${+slide.value}`; };
    // the turn and the slide, from where the drag began, about the axis as it was aimed
    const preview = () => {
      const g = helix.aim;
      if (!g) return;
      const m = g.model;
      if (!helix.drag) helix.drag = { base: m.pos.slice(), from: helix.done.slice() };
      const p = helix.drag.base, out = p.slice(), u = g.axis, c = g.centre;
      const t = (+turn.value - helix.drag.from[0]) * Math.PI / 180, cs = Math.cos(t), sn = Math.sin(t);
      const d = +slide.value - helix.drag.from[1];
      for (const a of g.atoms) {
        const v = [0, 1, 2].map(k => p[3 * a + k] - c[k]);
        const dot = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
        const cr = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        for (let k = 0; k < 3; k++) out[3 * a + k] = c[k] + v[k] * cs + cr[k] * sn + u[k] * dot * (1 - cs) + d * u[k];
      }
      m.pos = out;
      app.rebuild();
    };
    const commit = async () => {
      const g = helix.aim;
      if (!g) return;
      const m = g.model, want = [+turn.value, +slide.value];
      const degrees = want[0] - helix.done[0], along = +(want[1] - helix.done[1]).toFixed(3);
      const back = helix.drag;
      helix.drag = null;
      if (!degrees && !along) return;
      helix.busy = true;  // the reload it brings is this turn, not someone else's move
      let out;
      try { out = await serverEdit(m, "api/turn_helix", { atoms: g.picked, degrees, slide: along }, false); }
      finally { helix.busy = false; }
      if (!out) {  // refused: the atoms and the sliders go back
        if (back) { m.pos = back.base; app.rebuild(); }
        [turn.value, slide.value] = helix.done; show2();
        return;
      }
      helix.done = want;
      app.message(`${g.picked.length ? "the selected atoms' molecules" : m.name}: `
        + `${degrees ? `turned ${degrees}° about the helix axis` : ""}${degrees && along ? ", " : ""}`
        + `${along ? `moved ${along} Å along it` : ""}. Undo puts it back.`);
      await aim(true);
    };
    // what would move, and about which axis: asked again when the selection changes, and
    // the sliders start from 0 again when the atoms are not where the last turn left them
    const aim = async (kept = false) => {
      if (helix.busy) return;
      const m = actingModel(), mine = ++helix.asked;
      let g = null, why = "";
      if (!m || !m.topo.editable) why = m ? `${m.name} cannot be edited` : "no model";
      else {
        const picked = app.selected(m);
        try { g = { ...await app.post("api/helix_axis", { m: m.index, atoms: picked }), model: m, picked }; }
        catch (e) { why = e.message; }
      }
      if (mine !== helix.asked || bar.hidden) return;
      const same = g && helix.aim && g.model === helix.aim.model && g.atoms.length === helix.aim.atoms.length
        && `${g.picked}` === `${helix.aim.picked}` && g.model.pos === helix.pos;
      if (!(kept || same)) { helix.done = [0, 0]; turn.value = slide.value = 0; show2(); }
      helix.aim = g;
      helix.pos = g ? g.model.pos : null;
      for (const x of [turn, slide, deg, len, zero]) x.disabled = !g;
      note.textContent = g ? `${g.picked.length ? "selected molecules" : g.model.name}: ${g.atoms.length} atoms, `
        + `axis from ${g.trace} trace atoms` : why;
      note.title = g ? `helix radius ${g.radius} Å. Select four or more residues of one helix to use that helix's axis`
        : why;
    };
    helix.refresh = () => aim();
    for (const [s, n] of [[turn, deg], [slide, len]]) {
      s.oninput = () => { show2(); preview(); };
      s.onchange = commit;
      s.onpointerdown = () => { if (helix.aim && helix.aim.model.pos !== helix.pos) aim(); };
      n.onkeydown = e => {
        if (e.key !== "Enter") return;
        const v = parseFloat(n.value);
        if (!Number.isFinite(v)) { app.message("a number", true); show2(); return; }
        s.value = Math.max(+s.min, Math.min(+s.max, v)); show2(); commit();
      };
    }
    bar.append(el("span", { className: "what" }, "Helix turn"), turn, deg, el("span", { className: "what" }, "°"),
               el("span", { className: "what" }, "slide"), slide, len, el("span", { className: "what" }, "Å"),
               zero, note, close);
    aim();
  }

  // the selected residues, as the Protein Builder says them
  function selectedResidues() {
    const out = [];
    for (const [m, ids] of app.selection()) {
      const seen = new Set(ids.map(a => m.topo.atoms.residue[a]));
      for (const r of seen) out.push(`${m.topo.residues.name[r]}${m.topo.residues.resid[r]}`);
    }
    return out.length ? `Selected: ${out.slice(0, 8).join(", ")}${out.length > 8 ? "…" : ""}`
      : "Select an atom of each residue to mutate (Ctrl-click takes the residue).";
  }
  let proteinSelected = null, extendWith = "ALA", newSequence = "", newConformation = "helix";
  function refreshProteinBuilder() {
    if (proteinSelected?.isConnected) proteinSelected.textContent = selectedResidues();
  }
  function proteinBuilder(body) {
    body.append(el("h3", {}, "New Peptide"));
    const seq = el("input", { placeholder: "sequence, e.g. ACDEFK", spellcheck: false, value: newSequence });
    seq.oninput = () => { newSequence = seq.value; };
    const conf = el("select", { title: "the backbone it is built in" },
      ...["helix", "sheet", "extended", "polyproline"].map(c => el("option", { value: c, selected: c === newConformation }, c)));
    conf.onchange = () => { newConformation = conf.value; };
    const build = () => newPeptide(seq.value, conf.value);
    seq.onkeydown = e => { if (e.key === "Enter") build(); };
    body.append(row(seq), row(conf, button("Build", build, "blue")));
    body.append(el("p", { className: "help" }, "A peptide of its own, as a new model, from one-letter codes: one "
      + "letter is enough to start from, and Mutate, Extend and Caps below take it from there. Termini charged "
      + "(NH3+, COO-), Lys, Arg, Asp and Glu charged as at pH 7, His as HIE."));
    body.append(el("h3", {}, "Mutate"));
    proteinSelected = el("p", { className: "help" }, selectedResidues());
    body.append(proteinSelected);
    const g = grid();
    for (const aa of AMINO) g.append(button(aa, () => mutate(aa)));
    body.append(g);
    body.append(el("p", { className: "help" }, "The backbone stays; the side chain is built and turned to the "
      + "rotamer that clashes least; Lys, Arg, Asp and Glu charged as at pH 7."));
    body.append(el("h3", {}, "Sulfono-\u03b3-AA"));
    const pat = el("select", { title: "the pattern along the selected run" },
      el("option", { value: "unit" }, "one unit (two residues)"),
      el("option", { value: "homogeneous" }, "homogeneous L (left-handed)"),
      el("option", { value: "homogeneous-D" }, "homogeneous D (right-handed)"),
      el("option", { value: "1:1" }, "1:1 \u03b1/sulfono hybrid"),
      el("option", { value: "2:1" }, "2:1 \u03b1/D-sulfono hybrid"),
      el("option", { value: "3:1" }, "3:1 (sulfonyls on two faces)"));
    const r2 = el("select", { title: "R2, the sulfonyl's substituent" },
      ...SULFONO_R2.map(([v, lab]) => el("option", { value: v }, lab)));
    body.append(row(pat, r2));
    body.append(row(button("Convert Selection", () => pat.value === "unit" ? sulfono(r2.value) : sulfonoRun(pat.value, r2.value))));
    body.append(el("p", { className: "help" }, "Consecutive amino acids become sulfono-\u03b3-AA units (residue "
      + "SGA): every pair, or a pair after each kept \u03b1 residue (1:1), or after two (2:1). The crystals fold "
      + "homogeneous L left-handed and the hybrids right-handed; homogeneous D is L's mirror, so right-handed "
      + "too. Each unit's first residue keeps its side chain on the chiral carbon; the second's nitrogen "
      + "takes the sulfonyl, carrying R2. The atoms stay on the \u03b1 trace, which is not these helices' own "
      + "fold: minimize or run boonza md (GAFF2 knows SGA) to relax it."));
    body.append(el("h3", {}, "Extend"));
    const pick = el("select", { title: "the amino acid to add" },
      ...AMINO.map(aa => el("option", { value: aa, selected: aa === extendWith }, aa)));
    pick.onchange = () => { extendWith = pick.value; };
    body.append(row(pick, button("Add", () => extendChain("auto"), "blue"),
                    button("at N", () => extendChain("N")), button("at C", () => extendChain("C"))));
    body.append(el("p", { className: "help" }, "Adds the amino acid to the piece of chain the selected residue is in "
      + "(not a mutation): a chain cut in the middle, or with a gap, grows at the terminus the cut made. Add goes "
      + "the way the selection says: the residue that starts its piece grows at N, the one that ends it at C, "
      + "and elsewhere the one end nothing is bonded to. Where both are open (a lone residue, one in the "
      + "middle), say which with at N or at C. A trans peptide bond, turned to clash least; the terminus, charged "
      + "or not, moves on to it. The new residue is selected, its hydrogens shown, ready for the next."));
    body.append(el("h3", {}, "Separate Residue"));
    const resName = el("input", { placeholder: "name (UNL)", style: "width:90px", maxLength: 4 });
    body.append(row(resName, button("Make Selection a Residue", () => splitResidue(resName.value))));
    body.append(el("p", { className: "help" }, "The selected atoms of one residue (a group grown on a side chain, "
      + "say) become a residue of their own, at the end of the chain, their bonds kept."));
    body.append(el("h3", {}, "Caps"));
    body.append(row(button("ACE (N terminus)", () => capChains("N")), button("NME (C terminus)", () => capChains("C"))));
    body.append(row(button("Both ends", () => capChains("both"))));
    body.append(el("p", { className: "help" }, "On the chains of the selected atoms, or every chain if none are "
      + "selected: a trans peptide bond, Amber's names (ACE: C O CH3; NME: N H CH3)."));
  }
  async function newPeptide(sequence, conformation) {
    sequence = sequence.replace(/\s+/g, "").toUpperCase();
    if (!sequence) { app.message("type a sequence in one-letter codes, e.g. ACDEFK", true); return; }
    try {
      const out = await app.busy(`building ${sequence.length > 12 ? `${sequence.length} residues` : sequence}`,
        () => app.post("api/build", { sequence, conformation, centre: app.camera.center.slice() }));
      await addModels(out, true);
      setHydrogens("all");
      app.message(`built ${sequence.length > 12 ? `a peptide of ${sequence.length} residues` : sequence} (${conformation}): select a residue to mutate it or extend from it`);
    } catch (e) { app.message(e.message, true); }
  }
  async function mutate(aa) {
    const t = editTarget();
    if (!t) return;
    const out = await busyEdit(t[0], `mutating to ${aa}`, { op: "mutate", atoms: t[1], value: aa });
    if (!out) return;
    if (out.made?.length) { app.select(t[0], out.made); reveal(t[0], out.made); }
    app.message(`mutated to ${aa}`);
    openDock("protein");
  }
  // two residues become one sulfono-gamma-AA unit (Cai lab foldamers): the first
  // keeps its side chain on the chiral carbon, the second's rides the sulfonyl
  const SULFONO_R2 = [["inherit", "side chain of the 2nd residue"], ["Methyl", "methyl"],
                      ["Phenyl", "phenyl"], ["Benzyl", "benzyl"],
                      ["4-Chlorophenyl", "4-chlorophenyl"], ["2-Naphthyl", "2-naphthyl"]];
  async function sulfono(r2) {
    const t = editTarget();
    if (!t) return;
    const out = await busyEdit(t[0], "converting to sulfono-\u03b3-AA", { op: "sulfono", atoms: t[1], value: r2 });
    if (!out) return;
    if (out.made?.length) { app.select(t[0], out.made); reveal(t[0], out.made); }
    app.message(out.note || "two residues became one sulfono-\u03b3-AA unit (SGA)");
    openDock("protein");
  }
  async function sulfonoRun(pattern, r2) {
    const t = editTarget();
    if (!t) return;
    const out = await busyEdit(t[0], "converting to sulfono-\u03b3-AA", { op: "sulfono_run", atoms: t[1], value: { pattern, r2 } });
    if (!out) return;
    if (out.made?.length) { app.select(t[0], out.made); reveal(t[0], out.made); }
    app.message(out.note || "the run became sulfono-\u03b3-AA units (SGA)");
    openDock("protein");
  }
  async function extendChain(end) {
    const t = editTarget();
    if (!t) return;
    const out = await busyEdit(t[0], `adding ${extendWith}`, { op: "extend", atoms: t[1], value: { end, residue: extendWith } });
    if (!out) return;
    if (out.made?.length) app.select(t[0], out.made);
    app.message(`${extendWith} added at the ${out.note || `${end} terminus`}`);
  }
  async function splitResidue(name) {
    const t = editTarget();
    if (!t) return;
    const out = await busyEdit(t[0], "making a residue", { op: "split", atoms: t[1], value: name });
    if (!out) return;
    if (out.made?.length) app.select(t[0], out.made);
    const m = t[0], r = out.made?.length ? m.topo.atoms.residue[out.made[0]] : null;
    app.message(r === null ? "made a residue" : `made residue ${app.residueLabel(m, r)}`);
  }
  async function capChains(end) {
    const sel = app.selection();
    const m = sel[0]?.[0] || app.currentModel();
    const out = await busyEdit(m, "capping", { op: "cap", atoms: sel[0]?.[1] || [], value: end });
    if (!out) return;
    // a cap is a residue of its own: a cartoon draws none of it, so show it
    if (out.made?.length) { app.select(m, out.made); reveal(m, out.made); }
    app.message(out.note || (end === "both" ? "capped with ACE and NME" : `capped with ${end === "N" ? "ACE" : "NME"}`));
  }
  async function busyEdit(m, what, body) {
    try {
      const out = await app.busy(what, () => app.post("api/edit", { m: m.index, ...body }));
      await app.reloadModel(m, true);
      return out;
    } catch (e) { app.message(e.message, true); return null; }
  }
  function builderPanel() { toggleDock("builder"); }

  // the selected residues' name, number and chain (Edit | Rename Residue or Chain)
  function relabelPanel() {
    const t = editTarget();
    if (!t) return;
    const [m, atoms] = t, R = m.topo.residues;
    const rs = [...new Set(atoms.map(a => m.topo.atoms.residue[a]))].sort((a, b) => a - b);
    const common = f => { const v = new Set(rs.map(f)); return v.size === 1 ? [...v][0] : ""; };
    const number = `${R.resid[rs[0]]}${R.insertion[rs[0]].trim()}`;
    const what = rs.length === 1 ? `${R.name[rs[0]]}${number}` : `${rs.length} residues`;
    panel("relabel", "Residue and Chain", body => {
      const field = v => el("input", { value: v, placeholder: "keep", style: "width:70px" });
      const name = field(common(r => R.name[r])), resid = field(number);
      const chain = field(common(r => m.topo.chains.name[R.chain[r]]));
      body.append(el("p", { className: "help" }, `${what} of ${m.name}. A blank field stays as it is; `
        + "more than one residue are numbered on from the number. A chain name no other chain has "
        + "renames the chains the residues fill; otherwise the residues move to that chain."));
      body.append(row(el("span", { className: "what" }, "Residue name"), name));
      body.append(row(el("span", { className: "what" }, "Residue number"), resid));
      body.append(row(el("span", { className: "what" }, "Chain"), chain));
      const apply = async () => {
        // the number as it was is not sent: it would renumber the residues after the first
        const value = { name: name.value, resid: resid.value === number ? "" : resid.value, chain: chain.value };
        const out = await serverEdit(m, "api/edit", { op: "residue", atoms, value, hydrogens: false });
        if (out) app.message(`${what}: relabelled`);
      };
      for (const f of [name, resid, chain]) {
        f.onkeydown = e => { if (e.key === "Enter") apply(); };
        f.disabled = !m.topo.editable;
      }
      body.append(row(button("Apply", apply, "blue")));
    });
  }

  function minimizePanel() {
    panel("minimize", "Energy Minimize", body => {
      const m = app.currentModel();
      const c = restraintRows(body, m);
      const k = el("input", { type: "number", value: localStorage.getItem("boonza.restraint") || 10, min: 0, step: 1, style: "width:60px" });
      k.onchange = () => localStorage.setItem("boonza.restraint", k.value);
      const spring = row(el("span", { className: "what" }, "Restraint"), k, el("span", {}, "kcal/mol/Å²"));
      if (c.fixed || c.tethered) {
        body.append(spring, row(button("Minimize", () => minimize({ restraint: +k.value }), "blue")));
      } else {
        let mode = localStorage.getItem("boonza.minMode") || "both";
        const choices = MIN_MODES.map(([key, label]) => {
          const b = button(label, () => {
            mode = key;
            localStorage.setItem("boonza.minMode", key);
            choices.forEach(x => x.classList.toggle("armed", x === b));
          });
          b.classList.toggle("armed", key === mode);
          return b;
        });
        body.append(el("p", { className: "help" }, "What moves. The rest is frozen: no atom of it moves, hydrogens "
          + "included, so away from the site the structure stays the one that was opened. On springs instead, its "
          + "heavy atoms give a little and its hydrogens are free, which lets a crystal structure's strain relax. "
          + "The pocket is the whole residues within the distance below of the ligand. Choose, then press Minimize."));
        body.append(row(...choices), pocketRow(), restRow(spring), spring);
        body.append(row(button("Minimize", () => minimize({ mode, restraint: +k.value }), "blue")));
        if (m?.receptor !== undefined) body.append(el("p", { className: "help" }, "A design is minimized in its receptor "
          + `(${state.models[m.receptor]?.name ?? "none"}); it keeps its new positions, the receptor its own.`));
      }
      solventChoice(body);
      ligandFFChoice(body);
      const rem = el("input", { type: "checkbox", checked: localStorage.getItem("boonza.rem") === "1" });
      rem.onchange = () => localStorage.setItem("boonza.rem", rem.checked ? "1" : "0");
      body.append(row(el("label", { title: "for a structure that clashes: Lennard-Jones and Coulomb made soft and bounded "
        + "(A 100, C 50 kJ/mol, as mstool's REM), then the force field; nothing holds chirality meanwhile" },
        rem, " REM first (soft potentials, for clashes)")));
      body.append(el("p", { className: "help" }, "Hydrogens are never on springs; a structure without any (or a design's receptor) "
        + "gets them first, as Add / Adjust H adds them. Force field: Amber ff19SB, and the ligand's as chosen above "
        + "(AM1-BCC charges are computed at a conformer built from the bonds, the same in every pose); "
        + "the solvent as chosen above, with a 12 Å cutoff. The minimization plays back after."));
    });
  }

  function dynamicsPanel() {
    panel("dynamics", "Molecular Dynamics", body => {
      const m = app.currentModel();
      const num = (store, value, min, step, width = "60px") => {
        const i = el("input", { type: "number", value: localStorage.getItem(store) || value, min, step, style: `width:${width}` });
        i.onchange = () => localStorage.setItem(store, i.value);
        return i;
      };
      const ps = num("boonza.mdPs", 10, 0.1, 1);
      const T = num("boonza.mdT", 300, 0, 10);
      const k = num("boonza.restraint", 10, 0, 1);
      const spring = row(el("span", { className: "what" }, "Restraint"), k, el("span", {}, "kcal/mol/Å²"));
      body.append(el("p", { className: "help" }, "Langevin dynamics, 1 fs steps with no bond constraints "
        + "(a frozen atom may not share a constraint with a moving one). Unlike minimizing, this can cross a "
        + "barrier and will not return to where it started: Edit | Undo takes the old positions back."));
      body.append(row(el("span", { className: "what" }, "Length"), ps, el("span", {}, "ps"),
                      el("span", { className: "what" }, "Temperature"), T, el("span", {}, "K")));
      let mode = localStorage.getItem("boonza.minMode") || "both";
      const c = restraintRows(body, m);
      if (!(c.fixed || c.tethered)) {
        const choices = MIN_MODES.map(([key, label]) => {
          const b = button(label, () => {
            mode = key;
            localStorage.setItem("boonza.minMode", key);
            choices.forEach(x => x.classList.toggle("armed", x === b));
          });
          b.classList.toggle("armed", key === mode);
          return b;
        });
        body.append(el("p", { className: "help" }, "What moves; the rest is frozen (no atom of it moves), or its "
          + "heavy atoms are held by springs."));
        body.append(row(...choices), pocketRow(), restRow(spring));
      }
      body.append(spring);
      solventChoice(body);
      ligandFFChoice(body);
      const first = el("input", { type: "checkbox", checked: localStorage.getItem("boonza.mdMin") !== "0" });
      first.onchange = () => localStorage.setItem("boonza.mdMin", first.checked ? "1" : "0");
      body.append(row(el("label", { title: "dynamics started on a clash blows up; minimizing first takes the strain out" },
        first, " Minimize first")));
      body.append(row(button("Run Dynamics", () => dynamics({ mode, restraint: +k.value, picoseconds: +ps.value }), "blue")));
      body.append(el("p", { className: "help" }, "The run plays back after, as a minimization does. "
        + "A design in a receptor cannot be run yet: open the complex itself."));
    });
  }

  async function profilePanel(m = null, atoms = null, side = "smaller") {
    if (!m) {
      const t = editTarget(2);
      if (!t) return;
      [m, atoms] = t;
      if (atoms.length !== 2 && atoms.length !== 4) { app.message("select a bond (2 atoms) or 4 atoms", true); return; }
    }
    const p = panel("profile", "Torsion Profile", body => { body.append(el("p", { className: "help" }, "computing…")); });
    const body = p.querySelector(".body");
    try {
      const d = await app.post("api/dihedral", { m: m.index, atoms: orderChain(m, atoms), side });
      const scan = await app.busy("torsion profile", () => app.post("api/dihedral_scan", { m: m.index, atoms: d.atoms, step: 10, side, ...ligandFF() }));
      body.innerHTML = "";
      const name = d.name ? `${d.name.replace("chi", "χ")}: ` : "";
      body.append(el("div", {}, `${name}${d.atoms.map(a => m.topo.atoms.name[a]).join("–")}`));
      body.append(plot(scan, async angle => {
        await serverEdit(m, "api/set_dihedral", { atoms: d.atoms, angle, side }, false);
        marker(angle);
      }));
      const alone = d.atoms && scan.alone_atoms ? ` (${scan.alone_atoms} atoms)` : "";
      body.append(el("p", { className: "help" }, "Energy (kcal/mol, from each curve's lowest) as the bond turns, "
        + `the rest rigid. Orange: in its surroundings; red bands: clashes, not allowed. Blue dotted: the residue `
        + `or molecule alone${alone}. Yellow dashes: the angle now; green: set. Click to set the angle.`));
      app.message("");
    } catch (e) { body.innerHTML = ""; body.append(el("p", { className: "help" }, e.message)); }
  }

  let marker = () => {};
  // two curves: in context (the rest rigid; angles that clash are forbidden,
  // shaded) and the residue or molecule alone (dotted)
  function plot(scan, onPick) {
    const W = 340, H = 190, L = 34, R = 6, T = 8, B = 22;
    const iso = scan.isolated || scan.torsion, ctx = scan.total;
    const finite = [...iso, ...ctx].filter(v => v < 40);
    const top = Math.min(40, Math.max(5, Math.ceil(Math.max(...finite, 1) * 1.25)));
    const x = a => L + (a + 180) / 360 * (W - L - R);
    const y = e => T + (1 - Math.min(e, top) / top) * (H - T - B);
    const step = scan.angles.length > 1 ? scan.angles[1] - scan.angles[0] : 10;
    // a curve, broken where it leaves the scale
    const path = vs => {
      let d = "", pen = false;
      vs.forEach((e, k) => {
        if (e > top) { pen = false; return; }
        d += `${pen ? "L" : "M"}${x(scan.angles[k]).toFixed(1)},${y(e).toFixed(1)}`;
        pen = true;
      });
      return d;
    };
    const forbidden = ctx.map((e, k) => e > top
      ? `<rect x="${x(scan.angles[k] - step / 2).toFixed(1)}" y="${T}" width="${(x(step) - x(0)).toFixed(1)}" height="${H - T - B}" fill="rgba(229,57,53,0.18)"/>` : "").join("");
    const ticks = [-180, -90, 0, 90, 180].map(a => `<line x1="${x(a)}" x2="${x(a)}" y1="${T}" y2="${H - B}" stroke="rgba(128,128,128,0.3)"/>`
      + `<text x="${x(a)}" y="${H - 8}" text-anchor="middle">${a}°</text>`).join("");
    const div = el("div", { className: "plot" });
    div.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${forbidden}${ticks}<text x="4" y="${T + 8}">${top}</text><text x="4" y="${H - B}">0</text>
      <path d="${path(ctx)}" fill="none" stroke="#f08c00" stroke-width="1.8"/>
      <path d="${path(iso)}" fill="none" stroke="#3fa0ff" stroke-width="1.6" stroke-dasharray="4,3"/>
      <line class="now" y1="${T}" y2="${H - B}" stroke="#2e7d32" stroke-width="1.5"/>
      <line x1="${x(scan.current)}" x2="${x(scan.current)}" y1="${T}" y2="${H - B}" stroke="#d4a000" stroke-dasharray="3,3"/></svg>`;
    const svg = div.querySelector("svg");
    marker = angle => { const l = svg.querySelector(".now"); l.setAttribute("x1", x(angle)); l.setAttribute("x2", x(angle)); };
    marker(scan.current);
    svg.onclick = e => {
      const r = svg.getBoundingClientRect();
      const angle = Math.round(((e.clientX - r.left) / r.width * W - L) / (W - L - R) * 360 - 180);
      if (angle >= -180 && angle <= 180) onPick(angle);
    };
    return div;
  }

  // --- the side bar: the models (on/off, color, the table's data), and below them the
  // representations of the current one: each a selection, a style and a color, switched
  // on and off, edited, added and deleted one by one -------------------------------------

  // a preset: the model's representations replaced by these [atoms, style, color];
  // "keep" keeps the color the atoms have now (a site's points), "carbon" the ligand's
  // carbons in the model's own ligand color
  const PRESETS = [
    ["default", "Default", null],
    ["site", "Binding site", [["polymer", "cartoon", "chain"], ["pocket", "sticks", "element"], ["ligand", "sticks", "carbon"]]],
    ["ribbon", "Cartoon", [["polymer", "cartoon", "ss"]]],
    ["ribbonlig", "Cartoon + ligand", [["polymer", "cartoon", "ss"], ["ligand", "sticks", "carbon"]]],
    ["ribbonpocket", "Cartoon + pocket lines", [["polymer", "cartoon", "chain"], ["pocket", "lines", "element"], ["ligand", "sticks", "carbon"]]],
    ["ribbonlines", "Cartoon + lines", [["polymer", "cartoon", "ss"], ["nosolvent", "lines", "element"]]],
    ["ribbonspace", "Cartoon + ligand spheres", [["polymer", "cartoon", "ss"], ["ligand", "spheres", "carbon"]]],
    ["lig", "Ligand", [["ligand", "sticks", "keep"]]],
    ["ligspace", "Ligand spheres", [["ligand", "spheres", "keep"]]],
    ["line", "Lines", [["all", "lines", "element"]]],
    ["stick", "Sticks", [["all", "sticks", "element"]]],
    ["ballstick", "Ball & stick", [["all", "ballstick", "element"]]],
    ["space", "Spheres", [["all", "spheres", "element"]]],
    ["surface", "Surface + ligand", [["receptor", "surface", "hydrophobic"], ["ligand", "sticks", "carbon"]]],
  ];
  const MODEL_COLORS = [["default", "Default"], ["chain", "By chain"], ...CARBONS.map(c => [c, c])];

  async function presetAtoms(m, what) {
    const A = m.topo.atoms, R = m.topo.residues, all = app.range(m.topo.natoms);
    if (what === "all") return all;
    if (what === "nosolvent") return all.filter(a => A.class[a] !== 2);
    if (what === "receptor") return surfaceAtoms(m);
    if (what === "polymer") return all.filter(a => R.trace[A.residue[a]] >= 0);
    if (what === "ligand") return serverSelect(m, `same residue as (${m.topo.ligand})`);
    if (what === "pocket") return serverSelect(m, pocketSelection(m));
    return [];
  }
  const PRESET_SEL = { all: "all", nosolvent: "not (water or ions)", ligand: null, pocket: null, polymer: null, receptor: null };
  const PRESET_LABEL = { all: "all", nosolvent: "all but solvent", ligand: "ligand", pocket: "binding site",
                         polymer: "polymer", receptor: "receptor" };

  async function preset(m, kind) {
    await app.load(m);
    const spec = PRESETS.find(([k]) => k === kind)?.[2];
    if (spec === undefined) return;
    const before = m.reps;
    m.reps = [];
    if (spec === null) {  // the model's own: what it came with
      app.applyReps(m, await Promise.all(app.pocketReps(m.topo, m.topo.reps).map(async r => ({ ...r, ids: r.ids || await serverSelect(m, r.sel) }))));
    } else {
      for (const [what, style, color] of spec) {
        const ids = await presetAtoms(m, what);
        if (!ids.length) continue;
        let c = color;
        if (color === "carbon") c = `element/${m.topo.carbon || "green"}`;
        if (color === "keep") c = before.find(r => !app.isRibbon(r) && r.style !== "surface" && r.mask[ids[0]])?.color || "element";
        const rep = app.makeRep(m, { ids, sel: PRESET_SEL[what] || null, label: PRESET_LABEL[what], style, color: c });
        m.reps.push(rep);
        if (style === "surface" && c === "electrostatic") forceFieldCharges(m);
      }
    }
    m.currentRep = m.reps[0]?.id;
    app.repsChanged(m);
  }

  // a model's own color: every representation it has not been given a color of its own
  function colorModel(m, spec) {
    if (!m.state) return;
    m.color = spec;
    m.tintAll = true;
    m.autoColor = false;  // its own, until a Color by button is pressed
    for (const rep of m.reps) {
      if (!rep.tinted) continue;
      if (spec === "chain" && rep.color !== "chain") {
        if (app.isRibbon(rep)) rep.color = "chain";
        else if (rep.color.startsWith("element")) rep.color = "element/chain";
      }
      app.colorRep(m, rep);
    }
    app.repsChanged(m);
  }

  // the representations of the current model, and the one being edited.  The two
  // scheme lists hold the shared schemes in the same order (each leads with its
  // style's usual one); a ribbon's is the atoms' without the element entries
  const SCHEMES_ATOMS = [["element", "Element"], ["ss", "Secondary structure"], ["chain", "Chain"],
                         ["spectrum", "Spectrum (N to C)"], ["restype", "Residue type"], ["resname", "Residue name"],
                         ["bfactor", "B-factor"], ["element/bfactor", "Element, carbons by B-factor"]];
  const SCHEMES_RIBBON = [["ss", "Secondary structure"], ["chain", "Chain"], ["spectrum", "Spectrum (N to C)"],
                          ["restype", "Residue type"], ["resname", "Residue name"], ["bfactor", "B-factor"]];
  const SCHEMES_SURFACE = [["hydrophobic", "Hydrophobic"], ["electrostatic", "Electrostatic"]];
  const rgbCss = c => `rgb(${c.map(x => Math.round(x * 255)).join(",")})`;

  function chipColor(rep) {
    if (rep.custom) return "conic-gradient(#e53935, #ffd54f, #4d4, #3bd, #66f, #e5c, #e53935)";
    const c = rep.color, [scheme, carbon] = c.split("/");
    if (c === "element/bfactor") return "linear-gradient(135deg, #33f, #fff 30%, #f33 55%, #3355ff 55% 75%, #ff2a2a 75%)";
    if (scheme === "element") return carbon && named(carbon) ? `linear-gradient(135deg, ${rgbCss(named(carbon))} 55%, #3355ff 55% 75%, #ff2a2a 75%)`
      : "linear-gradient(135deg, #999 55%, #3355ff 55% 75%, #ff2a2a 75%)";
    if (named(c)) return rgbCss(named(c));
    return { chain: "linear-gradient(135deg,#5c5 33%,#3bd 33% 66%,#e5c 66%)", ss: "linear-gradient(135deg,#e53935 50%,#ffd54f 50%)",
             spectrum: "linear-gradient(90deg,#3355ff,#33ddff,#4d4,#fe3,#f43)", electrostatic: "linear-gradient(90deg,#d63027,#fff,#3061db)",
             hydrophobic: "linear-gradient(90deg,#008b8b,#fff,#b8860b)", bfactor: "linear-gradient(90deg,#33f,#fff,#f33)" }[c]
      || "linear-gradient(135deg,#ccc 50%,#888 50%)";
  }
  const colorName = c => {
    const [scheme, carbon] = c.split("/");
    if (c === "element/bfactor") return "element, carbons by B-factor";
    if (scheme === "element") return carbon ? `element, ${carbon} C` : "element";
    return [...SCHEMES_ATOMS, ...SCHEMES_RIBBON, ...SCHEMES_SURFACE].find(([k]) => k === c)?.[1].toLowerCase() || c;
  };

  function currentRep(m) {
    if (!m?.reps?.length) return null;
    return m.reps.find(r => r.id === m.currentRep) || m.reps[0];
  }

  function repsPanel() {
    const m = app.currentModel(), list = $("rep-list"), edit = $("rep-edit");
    list.innerHTML = ""; edit.innerHTML = "";
    $("reps-model").textContent = m && !m.closed ? `${m.index + 1}  ${m.name}` : "";
    $("reps-model").title = m?.name || "";
    for (const b of ["rep-dup", "rep-del"]) $(b).disabled = !currentRep(m);
    $("rep-new").disabled = $("rep-presets").disabled = !m?.state || m.closed;
    if (!m?.state || m.closed) { list.append(el("p", { className: "mgroup" }, m && !m.closed ? "loading…" : "no model")); edit.hidden = true; return; }
    const cur = currentRep(m);
    for (const rep of m.reps) {
      const row = el("div", { className: `rep${rep.on ? " on" : " off"}${rep === cur ? " current" : ""}`,
                              title: `${STYLE_LABEL[rep.style]} · ${rep.custom ? "colors of its own" : colorName(rep.color)} · ${rep.sel || rep.label} (${app.repIds(rep).length} atoms)` });
      const eye = el("button", { className: "eye", title: rep.on ? "drawn: click to hide" : "hidden: click to draw" });
      eye.onclick = e => { e.stopPropagation(); rep.on = !rep.on; app.repsChanged(m); };
      const chip = el("span", { className: "chip" });
      chip.style.background = chipColor(rep);
      const x = el("button", { className: "x", title: "delete this representation" }, "✕");
      x.onclick = e => { e.stopPropagation(); deleteRep(m, rep); };
      const alpha = app.repAlpha(rep);
      row.append(eye, el("span", { className: "style" }, STYLE_LABEL[rep.style], ...(alpha < 1 ? [el("small", {}, ` ${Math.round(100 * alpha)}%`)] : [])), chip,
                 el("span", { className: "what" }, rep.label || rep.sel), x);
      row.onclick = () => { m.currentRep = rep.id; repsPanel(); };
      row.ondblclick = () => { rep.on = !rep.on; app.repsChanged(m); };
      // a row dragged up or down the list takes that place in the order
      row.draggable = true;
      row.ondragstart = e => {
        e.dataTransfer.setData("boonza/rep", String(rep.id));
        e.dataTransfer.effectAllowed = "move";
        row.classList.add("dragged");
      };
      row.ondragend = () => row.classList.remove("dragged");
      const below = e => { const box = row.getBoundingClientRect(); return e.clientY > box.top + box.height / 2; };
      const clear = () => row.classList.remove("drop-above", "drop-below");
      row.ondragover = e => {
        if (![...e.dataTransfer.types].includes("boonza/rep")) return;
        e.preventDefault();
        e.dataTransfer.dropEffect = "move";
        clear();
        row.classList.add(below(e) ? "drop-below" : "drop-above");
      };
      row.ondragleave = clear;
      row.ondrop = e => {
        if (![...e.dataTransfer.types].includes("boonza/rep")) return;
        e.preventDefault();
        clear();
        moveRep(m, e.dataTransfer.getData("boonza/rep"), rep, below(e));
      };
      list.append(row);
    }
    if (!m.reps.length) list.append(el("p", { className: "mgroup" }, "nothing drawn: + New, or a preset"));
    edit.hidden = !cur;
    if (cur) repEditor(m, cur, edit);
  }

  function repEditor(m, rep, box) {
    const sel = el("textarea", { value: rep.sel ?? "", rows: 2, spellcheck: false,
                                 placeholder: rep.sel ? "" : `${rep.label}: type a selection to replace them` });
    const apply = button("Apply", () => setRepSelection(m, rep, sel.value.trim()));
    sel.onkeydown = e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); apply.click(); } e.stopPropagation(); };
    const picked = button("Use selected atoms", () => {
      const ids = app.selected(m);
      if (!ids.length) { app.message("nothing selected in this model", true); return; }
      rep.mask = new Uint8Array(m.topo.natoms);
      for (const a of ids) rep.mask[a] = 1;
      rep.sel = null; rep.label = describeAtoms(m, ids); rep.version++;
      app.colorRep(m, rep); app.repsChanged(m);
    });
    box.append(el("div", { className: "lab" }, "Atoms"), sel, el("div", { className: "row", style: "margin-top:4px" }, apply, picked));
    // style
    const seg = el("div", { className: "seg" });
    for (const [s, label] of app.REP_STYLES) {
      const b = button(label, () => setRepStyle(m, rep, s), rep.style === s ? "on" : "");
      seg.append(b);
    }
    box.append(el("div", { className: "lab" }, "Style"), seg);
    // color: a scheme, carbons of a color, or one color
    const schemes = rep.style === "surface" ? SCHEMES_SURFACE : app.isRibbon(rep) ? SCHEMES_RIBBON : SCHEMES_ATOMS;
    // a surface has only these two schemes, so they are both on show and a click
    // apart, the way Style and Material are chosen; a list of two hid half of what a
    // surface is for behind a menu.  Neither is lit when the surface wears one color,
    // which is the dot below
    const segScheme = el("div", { className: "seg" });
    for (const [k, label] of schemes) {
      segScheme.append(button(label, () => setRepColor(m, rep, k),
                              !rep.custom && rep.color === k ? "on" : ""));  // fmt: skip
    }
    const scheme = el("select");
    scheme.add(new Option(rep.custom ? "colors of its own" : schemes.some(([k]) => k === rep.color.split("/")[0]) ? "" : `${colorName(rep.color)}`, "", false, true));
    for (const [k, label] of schemes) scheme.add(new Option(label, k, false, !rep.custom && (rep.color === k || (k === "element" && rep.color.startsWith("element") && rep.color !== "element/bfactor"))));
    scheme.onchange = () => scheme.value && setRepColor(m, rep, scheme.value);
    const dots = (label, names, spec, title) => {
      const d = el("div", { className: "dots" }, el("span", { className: "dots-label" }, label));
      for (const c of names) {
        const b = el("button", { className: `dot${rep.color === spec(c) ? " on" : ""}`, title: title(c) });
        b.style.background = rgbCss(named(c));
        b.onclick = () => setRepColor(m, rep, spec(c));
        d.append(b);
      }
      return d;
    };
    box.append(el("div", { className: "lab" }, "Color"),
               rep.style === "surface" ? segScheme : el("div", { className: "row" }, scheme));  // fmt: skip
    if (!app.isRibbon(rep) && rep.style !== "surface") box.append(dots("carbons", CARBONS, c => `element/${c}`, c => `element, ${c} carbons`));
    box.append(dots("one color", SINGLE, c => c, c => c));
    // material: how it shines and how opaque it is; the slider sets opacity apart from it
    const mat = el("div", { className: "seg" });
    for (const [k, label] of app.MATERIALS) mat.append(button(label, () => setRepMaterial(m, rep, k), rep.material === k ? "on" : ""));
    const alpha = app.repAlpha(rep);
    const slider = el("input", { type: "range", min: 5, max: 100, step: 5, value: Math.round(100 * alpha), className: "opacity" });
    // typed as well as dragged, like the number filters below
    const pct = el("input", { className: "cut", type: "number", min: 5, max: 100, step: 5, value: Math.round(100 * alpha) });
    const setAlpha = v => {
      if (!Number.isFinite(v)) return;
      v = Math.min(100, Math.max(5, Math.round(v)));
      rep.opacity = v / 100;
      slider.value = v;
      app.rebuild();
    };
    slider.oninput = () => { setAlpha(+slider.value); pct.value = slider.value; };
    slider.onchange = () => app.repsChanged(m);
    pct.onchange = () => { setAlpha(+pct.value); pct.value = Math.round(100 * app.repAlpha(rep)); app.repsChanged(m); };
    pct.onkeydown = e => { if (e.key === "Enter") pct.blur(); e.stopPropagation(); };
    box.append(el("div", { className: "lab" }, "Material"), mat,
               el("div", { className: "row", style: "margin-top:5px" }, el("span", { className: "dots-label" }, "opacity"),
                  slider, pct, el("span", { className: "pct" }, "%")));
    numberRows(m, box);
    const n = app.repIds(rep).length;
    box.append(el("div", { className: "note" }, `${n} atom${n === 1 ? "" : "s"}${rep.tinted && m.color && m.color !== "default" ? ` · the model's ${m.color.replace("+chain", ", by chain,")} over it` : ""}`));
  }

  // --- filter by a number on the atoms -------------------------------------------------
  // A model can carry per-atom numbers (what each pose of a merged docking set did in
  // MD, a B-factor).  One slider a number keeps the atoms whose value is in range.  An
  // atom with no value is left as it was: a filter has nothing to say about a number
  // that was never measured, and hiding those atoms would take the one protein a merged
  // set of ligands sits on with them.  The filter is the model's, not one
  // representation's, since it decides which of its atoms are drawn at all.
  function numberTests(m) {
    return Object.entries(m.numberFilters || {})
      .map(([name, f]) => [m.topo.numbers?.[name], f])
      .filter(([vals]) => vals);  // fmt: skip
  }
  // Which atoms a filter is about at all: those carrying a value for any of the
  // model's numbers.  The rest -- the one protein a merged set of ligands sits on --
  // is never filtered.  A part that should have had a number and has none is not
  // exempt though: it fails, or a cutoff of 0.5 keeps the 16 poses under it together
  // with the 195 that were never measured, which is not what anyone asked for.
  function inScope(m) {
    if (m._scope) return m._scope;
    const scope = new Uint8Array(m.topo.natoms);
    for (const vals of Object.values(m.topo.numbers || {})) {
      for (let a = 0; a < scope.length; a++) {
        if (!scope[a] && vals[a] !== null && vals[a] !== undefined) scope[a] = 1;
      }
    }
    m._scope = scope;
    return scope;
  }
  function passes(tests, scope, a) {
    if (!scope[a]) return true;  // not a part these numbers describe
    for (const [vals, f] of tests) {
      const v = vals[a];
      if (v === null || v === undefined) return false;  // should have had one; has none
      if (f.above ? !(v >= f.cut) : !(v <= f.cut)) return false;
    }
    return true;
  }
  function applyNumbers(m) {
    const tests = numberTests(m), scope = inScope(m);
    for (const rep of m.reps) {
      if (!rep.full) rep.full = rep.mask.slice();  // what it was before any filter
      for (let a = 0; a < rep.mask.length; a++) {
        rep.mask[a] = rep.full[a] && passes(tests, scope, a) ? 1 : 0;
      }
      rep.version++;
      app.colorRep(m, rep);
    }
    app.aggregate(m);
    app.rebuild();
    // What the count means: the residues the filters actually judge, not every
    // residue left drawn.  An atom with no value passes, so counting those would
    // add the protein and every unmeasured part to the number and leave it
    // nothing like the same selection typed out.
    const kept = new Set(), parts = new Set(), R = m.topo.atoms.residue;
    for (let a = 0; a < R.length; a++) {
      if (!scope[a]) continue;  // not a part the numbers describe
      parts.add(R[a]);
      if (passes(tests, scope, a)) kept.add(R[a]);
    }
    return [kept.size, parts.size];
  }
  //: one row a number, appended to the representations panel under Opacity
  function numberRows(m, box) {
    const nums = m.topo?.numbers || {};
    const names = Object.keys(nums);
    if (!names.length) return;
    m.numberFilters = m.numberFilters || {};
    const count = el("div", { className: "note" });
    const rows = [];
    const show = () => {
      const [kept, measured] = applyNumbers(m);
      count.textContent = measured
        ? `${kept} of ${measured} drawn \u00b7 the rest of the model is untouched`
        : "nothing here carries these numbers";  // fmt: skip
      for (const f of rows) f();
    };
    box.append(el("div", { className: "lab" }, "Filter the model by a number"));
    for (const name of names) {
      // a loop, not Math.min(...vals): spreading an array of 40,000 numbers into a
      // call is enough to overflow the stack
      let lo = Infinity, hi = -Infinity, seen = 0;
      for (const v of nums[name]) {
        if (v === null || v === undefined) continue;
        seen++;
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
      if (!seen) continue;
      const f = m.numberFilters[name] || (m.numberFilters[name] = { above: false, cut: hi });
      const dir = button(f.above ? "\u2265" : "\u2264", () => {
        f.above = !f.above;
        show();
      });
      const slider = el("input", { type: "range", min: lo, max: hi,
                                   step: (hi - lo) / 200 || 1, value: f.cut, className: "opacity" });  // fmt: skip
      // typed as well as dragged: a slider cannot hit 1.5 exactly on a range of
      // 0.314 to 16.703, and a cutoff worth using is usually a round number
      const read = el("input", { className: "cut", type: "number", step: (hi - lo) / 200 || 1 });
      const set = v => {
        if (!Number.isFinite(v)) return;
        f.cut = Math.min(hi, Math.max(lo, v));
        show();
      };
      slider.oninput = () => set(+slider.value);
      slider.onchange = () => app.repsChanged(m);
      read.onchange = () => { set(+read.value); app.repsChanged(m); };
      read.onkeydown = e => { if (e.key === "Enter") read.blur(); e.stopPropagation(); };
      rows.push(() => {
        dir.textContent = f.above ? "\u2265" : "\u2264";
        slider.value = f.cut;
        if (document.activeElement !== read) read.value = String(+f.cut.toFixed(3));
        const off = f.above ? f.cut <= lo : f.cut >= hi;
        dir.classList.toggle("on", !off);
      });
      box.append(el("div", { className: "row filter", title: name },
                    el("span", { className: "dots-label" }, name), dir, slider, read));  // fmt: skip
    }
    box.append(count);
    show();
  }

  async function setRepSelection(m, rep, text) {
    if (!text) return;
    let ids;
    try { ids = Array.from(await app.selectIds(m, text)); } catch (e) { app.message(e.message, true); return; }
    rep.mask = new Uint8Array(m.topo.natoms);
    for (const a of ids) rep.mask[a] = 1;
    rep.sel = text; rep.label = text; rep.version++;
    app.colorRep(m, rep);
    app.repsChanged(m);
    app.message(`${text}: ${ids.length} atom${ids.length === 1 ? "" : "s"}`);
  }
  function setRepStyle(m, rep, style) {
    const was = rep.style;
    rep.style = style;
    // a color that means nothing in the new style: that style's usual one
    if (style === "surface" && !["electrostatic", "hydrophobic"].includes(rep.color) && !named(rep.color)) rep.color = "hydrophobic";
    else if (was === "surface" && ["electrostatic", "hydrophobic"].includes(rep.color)) rep.color = app.isRibbon(rep) ? "ss" : "element";
    rep.version++;
    // colors given atom by atom (a script's view.color, the color tool) stay when the
    // atoms are only drawn another way; a surface or a ribbon keeps its colors otherwise
    const atoms = s => s !== "surface" && !app.isRibbon({ style: s });
    if (!(rep.custom && rep.rgb && atoms(was) && atoms(style))) app.colorRep(m, rep);
    if (style === "surface" && rep.color === "electrostatic") forceFieldCharges(m);
    app.repsChanged(m);
  }
  function setRepColor(m, rep, spec) {
    rep.color = spec; rep.tinted = false;
    app.colorRep(m, rep);
    if (rep.style === "surface" && spec === "electrostatic") forceFieldCharges(m);
    app.repsChanged(m);
  }
  function setRepMaterial(m, rep, name) {
    rep.material = name;
    rep.opacity = null;  // the material's own
    app.repsChanged(m);
  }
  // the representation with id `id` moved to just before (or after) `target` in the list
  function moveRep(m, id, target, after) {
    const moved = m.reps.find(r => String(r.id) === String(id));
    if (!moved || moved === target) return;
    const rest = m.reps.filter(r => r !== moved);
    rest.splice(rest.indexOf(target) + (after ? 1 : 0), 0, moved);
    if (rest.every((r, k) => r === m.reps[k])) return;
    m.reps = rest;
    app.repsChanged(m);
  }
  function deleteRep(m, rep) {
    m.reps = m.reps.filter(r => r !== rep);
    if (m.currentRep === rep.id) m.currentRep = m.reps[Math.max(0, m.reps.length - 1)]?.id;
    app.repsChanged(m);
  }
  // + New: the selected atoms of this model, else a copy of the current representation's atoms
  function newRepFromSelection() {
    const m = app.selection()[0]?.[0] || app.currentModel();
    if (!m?.state) return;
    const ids = app.selected(m);
    if (ids.length) { addRep([[m, ids]], { style: "sticks" }); return; }
    const cur = currentRep(m);
    if (cur) addRep([[m, app.repIds(cur)]], { style: "lines", sel: cur.sel, label: cur.label });
    else addRep([[m, app.range(m.topo.natoms)]], { style: "lines", sel: "all" });
  }
  $("rep-new").onclick = newRepFromSelection;
  $("rep-dup").onclick = () => {
    const m = app.currentModel(), cur = currentRep(m);
    if (!cur) return;
    const copy = app.makeRep(m, { mask: cur.mask.slice(), sel: cur.sel, label: cur.label, style: cur.style, color: cur.color,
                                  tinted: cur.tinted, material: cur.material, opacity: cur.opacity });
    if (cur.custom) { copy.rgb = cur.rgb.slice(); copy.custom = true; }
    m.reps.splice(m.reps.indexOf(cur) + 1, 0, copy);
    m.currentRep = copy.id;
    app.repsChanged(m);
  };
  $("rep-del").onclick = () => { const m = app.currentModel(), cur = currentRep(m); if (cur) deleteRep(m, cur); };
  $("rep-presets").onclick = () => {
    const m = app.currentModel();
    if (!m?.state) return;
    const r = $("rep-presets").getBoundingClientRect();
    const box = menu(PRESETS.map(([k, label]) => ({ label, run: () => preset(m, k) })), r.left, r.bottom + 4);
    box.style.left = `${Math.max(0, r.right - box.getBoundingClientRect().width)}px`;
  };
  app.onReps = m => { if (!m || m === app.currentModel()) repsPanel(); };

  // the side bar: shown or put away; its split between models and representations dragged
  function toggleSide() {
    $("window").classList.toggle("nomodels");
    $("btn-reps").classList.toggle("on", !$("window").classList.contains("nomodels"));
    app.draw();
  }
  $("btn-reps").onclick = toggleSide;
  $("btn-reps").classList.add("on");
  {
    const split = $("side-split"), sec = $("models-sec");
    let start = null;
    split.onpointerdown = e => { start = [e.clientY, sec.getBoundingClientRect().height]; split.setPointerCapture(e.pointerId); };
    split.onpointermove = e => {
      if (!start) return;
      const h = Math.max(70, Math.min($("rdock").clientHeight - 160, start[1] + e.clientY - start[0]));
      sec.style.setProperty("--models-h", `${h}px`);
    };
    split.onpointerup = () => { start = null; };
  }

  // a choice on a model's row: a button and a menu, so that choosing what it
  // already says does it again (a <select> only acts on a change)
  function picker(title, options, current, pick) {
    const label = () => options.find(([v]) => v === current())?.[1] ?? current();
    const b = el("button", { className: "pick", title }, label());
    b.onclick = () => {
      const r = b.getBoundingClientRect();
      menu(options.map(([v, l]) => ({ label: l, checked: () => current() === v,
                                      run: async () => { await pick(v); b.textContent = label(); } })),
           r.left, r.bottom);
    };
    return b;
  }

  // (sel): the selection as an entry above the models, as in PyMOL.  Its box turns the
  // highlight off and on without letting go of the selection, its picker colors the
  // atoms, and its right-click menu is what can be done to them.  The highlight is drawn
  // over an atom's color, so coloring takes it off to show what was done.
  const HIGHLIGHTS = [["default", "pink"], ...["yellow", "cyan", "green", "orange", "red", "blue", "magenta", "white"].map(c => [c, c])];
  const ATOM_COLORS = [["element", "by element"], ["chain", "by chain"], ...["white", "gray", "red", "orange",
    "yellow", "green", "cyan", "blue", "slate", "purple", "magenta", "salmon"].map(c => [c, c])];
  function colorSelection(spec) {
    const sel = app.selection();
    if (!sel.length) return;
    colorIn(sel, spec);
    state.selHidden = true;
    app.rebuild();
    refreshSelRow();
    app.message("colored · the highlight is off to show it: tick (sel) to bring it back");
  }
  // the selection's carbons in one color, every other atom (and the ribbon) as it was
  function colorCarbons(color) {
    const drawn = (m, a) => m.reps.some(rep => rep.mask[a] && rep.style !== "surface" && !app.isRibbon(rep));
    const carbons = app.selection().map(([m, ids]) => [m, ids.filter(a => m.topo.atoms.element[a] === "C")]);
    if (!carbons.some(([, ids]) => ids.length)) { app.message("no carbons selected", true); return; }
    const sel = carbons.map(([m, ids]) => [m, ids.filter(a => drawn(m, a))]).filter(([, ids]) => ids.length);
    if (!sel.length) { app.message("these carbons are drawn only as a ribbon: show them as sticks (Show Selection As) first", true); return; }
    colorIn(sel, color, true);
    state.selHidden = true;
    app.rebuild();
    refreshSelRow();
    app.message(`${sel.reduce((n, [, ids]) => n + ids.length, 0)} carbons colored ${color === "bfactor" ? "by B-factor" : color} · the highlight is off to show it: tick (sel) to bring it back`);
  }
  const carbonItems = () => [["bfactor", "by B-factor"], ...ATOM_COLORS.slice(2)].map(([v, label]) => ({ label, run: () => colorCarbons(v) }));
  const highlightItems = () => HIGHLIGHTS.map(([v, label]) => ({ label, checked: () => state.selColor === v, run: () => {
    state.selHidden = false;
    app.setSelectionColor(v);
    refreshSelRow();
  } }));
  const selMenu = () => [
    { label: "Color", sub: () => ATOM_COLORS.map(([v, label]) => ({ label, run: () => colorSelection(v) })) },
    { label: "Color Carbons", sub: carbonItems },
    { label: "Highlight Color", sub: highlightItems },
    "-",
    { label: "Show As", sub: showAsItems },
    { label: "Hide", run: () => hideAtoms(app.selection()) },
    { label: "New Representation", run: () => newRepFromSelection() },
    { label: "Labels", sub: labelItems },
    { label: "Center", run: () => app.centerView() },
    "-",
    ...(sel => (sel.length === 1 ? ligandItems(sel[0][0]) : []))(app.selection()),
    { label: "Clone as New Model", run: () => cloneSelection() },
    { label: "Split Off as New Model", run: () => cloneSelection(true) },
    { label: "Copy SMILES", run: copySmiles },
    { label: "Delete", run: deleteSelected },
    "-",
    { label: "Clear", run: () => { app.clearSelection(); app.rebuild(); app.onSelection(); } },
  ];
  function refreshSelRow() {
    const box = $("rdock-sel"), sel = app.selection();
    box.innerHTML = "";
    box.hidden = !sel.length;
    if (!sel.length) return;
    const n = sel.reduce((k, [, ids]) => k + ids.length, 0);
    const on = el("input", { type: "checkbox", checked: !state.selHidden, title: "the highlight: off keeps the selection, and shows the atoms' own color" });
    on.onchange = () => { state.selHidden = !on.checked; app.rebuild(); };
    const sw = el("span", { className: "swatch", title: "the highlight's color" });
    sw.style.background = state.selColor === "default" ? "rgb(255,115,217)" : swatchColor(state.selColor);
    sw.onclick = e => menu(highlightItems(), e.clientX, e.clientY);
    const name = el("span", { className: "name", title: "the selection: right-click for what can be done to it" }, `(sel) ${n} atom${n === 1 ? "" : "s"}`);
    const color = el("button", { className: "pick", title: "color these atoms" }, "color");
    color.onclick = () => {
      const r = color.getBoundingClientRect();
      menu(ATOM_COLORS.map(([v, label]) => ({ label, run: () => colorSelection(v) })), r.left, r.bottom);
    };
    // their radius (Å) as sticks, balls or spheres, typed for fine control; empty or 0:
    // their own size again
    const size = el("input", { type: "number", className: "size", min: 0, step: 0.1, placeholder: "size Å",
                               title: "these atoms' radius (Å) as sticks, balls or spheres (Enter); empty or 0: their own size" });
    size.onchange = () => {
      const r = Math.max(0, +size.value || 0);
      sizeIn(sel, r);
      app.message(r ? `${n} atom${n === 1 ? "" : "s"} at ${r} Å radius` : "their own sizes again");
    };
    const x = el("button", { className: "x", title: "clear the selection" }, "✕");
    x.onclick = () => { app.clearSelection(); app.rebuild(); app.onSelection(); };
    const row = el("div", { className: "mrow on" }, el("div", { className: "top" }, on, sw, name, color, size, x));
    row.oncontextmenu = e => { e.preventDefault(); menu(selMenu(), e.clientX, e.clientY); };
    box.append(row);
  }

  function swatchColor(spec) {
    if (spec === "default" || !spec) return "linear-gradient(135deg,#e53935 50%,#ffd54f 50%)";
    if (spec === "chain") return "linear-gradient(135deg,#5c5 33%,#3bd 33% 66%,#e5c 66%)";
    if (spec.endsWith("+chain")) {
      const c = named(spec.slice(0, -6)) || [0.5, 0.5, 0.5], css = f => `rgb(${c.map(x => Math.round((f >= 0 ? x + (1 - x) * f : x * (1 + f)) * 255)).join(",")})`;
      return `linear-gradient(135deg,${css(0)} 33%,${css(-0.28)} 33% 66%,${css(0.3)} 66%)`;
    }
    const c = named(spec) || [0.5, 0.5, 0.5];
    return `rgb(${c.map(x => Math.round(x * 255)).join(",")})`;
  }

  // Several models picked in the list: Shift + click takes the rows from the current
  // model to the clicked one, Ctrl (Cmd) + click one row in or out.  A right-click on a
  // picked row is then about all of them: the others superposed on it, shown, closed.
  const pickedModels = new Set();
  function pickModel(e, m) {
    const order = sortedModels();
    if (e.shiftKey) {
      let i = order.findIndex(o => o.index === state.current), j = order.indexOf(m);
      if (i < 0) i = j;
      pickedModels.clear();
      for (let k = Math.min(i, j); k <= Math.max(i, j); k++) pickedModels.add(order[k].index);
    } else if (e.ctrlKey || e.metaKey) {
      if (!pickedModels.size && order.some(o => o.index === state.current)) pickedModels.add(state.current);
      if (pickedModels.has(m.index)) pickedModels.delete(m.index); else pickedModels.add(m.index);
    } else {
      return false;
    }
    modelsDock();
    const n = pickedModels.size;
    if (n > 1) app.message(`${n} models picked: right-click one of them to superpose the others on it`);
    return true;
  }
  // every other pickedModels model onto ``ref``, each by itself: one that cannot be (a ligand
  // has no sequence to align) is named and left where it is
  // ``atoms`` (ca, backbone): those atoms paired in order, with no alignment at all --
  // models of one system (a set of predictions of it) have the same atoms in the same
  // order, and that is the quickest and the exact way to fit them
  const PAIRED = { ca: cg => (cg ? "name BB GC" : "protein and name CA"),
                   backbone: cg => (cg ? "name BB" : "protein and backbone") };
  // a model whose backbone was found from its bonds (a peptide mimic that is one ligand
  // residue: no alpha carbons, no sequence): the atoms of it that stand where alpha
  // carbons would, as a selection -- what it is superposed on.  Else null
  const alphaLike = m => {
    const ids = (m.topo.alphas || []).flat();
    return ids.length && !m.topo.residues.kind.some(k => k) ? `index ${ids.join(" ")}` : null;
  };
  async function alignPicked(ref, method, atoms = null) {
    const mobiles = app.live().filter(m => pickedModels.has(m.index) && m !== ref);
    const done = [], failed = [];
    await app.busy("superposing", async () => {
      await Promise.all([ref, ...mobiles].map(m => app.load(m)));
      for (const m of mobiles) {
        try {
          const how = atoms ? { sel: PAIRED[atoms](m.topo.cg), ref_sel: PAIRED[atoms](ref.topo.cg) } : {};
          // a backbone found from bonds has neither: the atoms of it that stand for alpha carbons
          if (atoms) Object.assign(how, { sel: alphaLike(m) || how.sel, ref_sel: alphaLike(ref) || how.ref_sel });
          // no sequence to align on either side: by structure, on what stands for the alpha carbons
          const by = !atoms && method === "matchmaker" && (alphaLike(m) || alphaLike(ref)) ? "cealign" : method;
          const out = await app.post("api/align", { m: m.index, ref: ref.index, method: by, ...how, ref_frame: app.frameOf(ref) });
          // drawn once, after the last: drawing after each one builds the whole scene
          // again every time, which was all of the wait (forty models: half a minute)
          await app.reloadModel(m, false, null, true);
          done.push([m, out.rmsd]);
        } catch (e) { failed.push(`${m.name}: ${e.message}`); }
      }
      if (done.length) await app.redraw();
    });
    if (done.length) {
      await app.show([ref, ...done.map(([m]) => m)]);
      app.centerView();
    }
    const said = done.length ? `${done.length} model${done.length === 1 ? "" : "s"} onto ${ref.name}: RMSD `
      + `${done.map(([m, r]) => `${m.name} ${r} Å`).join(", ")}. Undo puts each back.` : "";
    app.message([said, ...failed].filter(Boolean).join(" · "), !done.length);
  }
  // the picked models and the series: into an open one, or (designs of one series, not
  // all of it) a new series of their own
  function pickedSeriesItems(models) {
    const groups = new Set(models.map(m => m.group));
    const own = groups.size === 1 && isSeries(models[0]) ? models[0].group : null;
    const split = own && models.length < app.live().filter(o => o.group === own).length;
    const into = seriesGroups().filter(g => g !== own);
    const items = [
      ...(split ? [{ label: `Move These ${models.length} to a New Series`, run: () => splitSeries(models) }] : []),
      ...into.map(g => ({ label: `Move These ${models.length} to ${g}`, run: () => joinMany(models, g) })),
    ];
    return items.length ? [...items, "-"] : [];
  }
  function pickedMenu(ref) {
    const these = () => app.live().filter(m => pickedModels.has(m.index));
    const n = pickedModels.size;
    return [
      { label: `Align the Other${n > 2 ? ` ${n - 1}` : ""} On This`, sub: [
        { label: "By Sequence (matchmaker)", run: () => alignPicked(ref, "matchmaker") },
        { label: "By Structure Only (CE)", run: () => alignPicked(ref, "cealign") },
        "-",
        { label: "Alpha Carbons, in Order (same system)", run: () => alignPicked(ref, "pair", "ca") },
        { label: "Backbone, in Order (same system)", run: () => alignPicked(ref, "pair", "backbone") }] },
      "-",
      { label: `Show Only These ${n}`, run: async () => {
        const mine = these();
        await app.show(app.live().filter(m => !mine.includes(m)), false);
        await app.show(mine);
      } },
      { label: "Show", run: () => app.show(these()) },
      { label: "Hide", run: () => app.show(these(), false) },
      { label: "Representations", sub: () => pickedReps(these()) },
      "-",
      ...pickedSeriesItems(these()),
      { label: `Close These ${n}`, run: async () => { for (const m of these()) await closeModel(m); } },
    ];
  }

  // the representations of the picked models, one entry for each kind (a style and what
  // it draws: Sticks · binding site), ticked where every model that has it draws it.
  // Choosing one hides it in them all, or draws it in them all if none had it drawn
  const repKind = rep => `${rep.style}|${rep.label || rep.sel}`;
  function pickedReps(models) {
    const kinds = new Map();
    for (const m of models) for (const rep of m.reps) {
      const k = repKind(rep);
      if (!kinds.has(k)) kinds.set(k, { label: `${STYLE_LABEL[rep.style]} · ${rep.label || rep.sel}`, reps: [] });
      kinds.get(k).reps.push(rep);
    }
    const waiting = models.filter(m => !m.topo).length;
    const set = async (k, on) => {
      await Promise.all(models.map(m => app.load(m)));  // one not opened yet has its own to hide
      let n = 0;
      for (const m of models) {
        const mine = m.reps.filter(rep => (k === null || repKind(rep) === k) && rep.on !== on);
        if (!mine.length) continue;
        for (const rep of mine) rep.on = on;
        if (m.state) app.aggregate(m);
        n++;
      }
      app.rebuild();  // once for them all: one step to undo
      app.onReps(app.currentModel());
      app.message(n ? `${on ? "drawn" : "hidden"} in ${n} model${n > 1 ? "s" : ""}` : "nothing to change");
    };
    const items = [...kinds].map(([k, kind]) => ({
      label: kind.label, checked: () => kind.reps.every(rep => rep.on),
      run: () => set(k, !kind.reps.some(rep => rep.on)) }));
    if (!items.length) items.push({ label: waiting ? "not opened yet: Show them first" : "none", off: () => true });
    return [...items, "-",
      { label: "Draw Them All", run: () => set(null, true) },
      { label: "Hide Them All", run: () => set(null, false) }];
  }

  // a double-click on a model's row: that model alone, and the view on it.  One click
  // only makes it the current model: the view stays where it was put (a click used to
  // move it, with no way back).  The list hears it, since a click draws the rows again
  $("rdock-list").ondblclick = e => {
    const row = e.target.closest(".mrow");
    if (!row || row.dataset.model === undefined || e.target.closest("button, input")) return;
    if (e.shiftKey || e.ctrlKey || e.metaKey) return;
    const m = state.models[+row.dataset.model];
    if (m && !m.closed) app.solo(m);
  };

  function modelsDock() {
    const list = $("rdock-list");
    list.innerHTML = "";
    const alive = new Set(app.live().map(m => m.index));
    for (const i of [...pickedModels]) if (!alive.has(i)) pickedModels.delete(i);
    const sort = $("rdock-sort");
    if (!sort.options.length || sort.dataset.columns !== state.columns.join("|")) {
      sort.innerHTML = "";
      sort.add(new Option("as listed", ""));
      for (const c of ["name", ...state.columns.filter(c => c !== "name")]) {
        sort.add(new Option(`by ${c} ↑`, `${c}|0`)); sort.add(new Option(`by ${c} ↓`, `${c}|1`));
      }
      sort.dataset.columns = state.columns.join("|");
    }
    let group = null;
    for (const m of sortedModels()) {
      if (m.group !== group && !state.sort?.column) {
        group = m.group;
        if (group) list.append(groupHeader(group));
      }
      const row = el("div", { className: `mrow${m.shown ? " on" : ""}${m.index === state.current ? " current" : ""}${pickedModels.has(m.index) ? " picked" : ""}` });
      row.dataset.model = m.index;
      // with several models picked, the box of any one of them shows or hides them all
      const withPicked = pickedModels.has(m.index) && pickedModels.size > 1;
      const box = el("input", { type: "checkbox", checked: m.shown,
                                title: withPicked ? `show or hide the ${pickedModels.size} picked models`
                                                  : "show" });  // fmt: skip
      box.onchange = async () => {
        state.current = m.index;
        const these = pickedModels.has(m.index) && pickedModels.size > 1
          ? app.live().filter(x => pickedModels.has(x.index)) : [m];  // fmt: skip
        if (box.checked && these.length > 50
            && !confirm(`Show all ${these.length} picked models? Each one loads.`)) {
          box.checked = false;
          return;
        }
        await app.show(these, box.checked);
        if (these.length > 1)
          app.message(`${these.length} models ${box.checked ? "shown" : "hidden"}`);
      };
      const sw = el("span", { className: "swatch" });
      sw.style.background = swatchColor(m.swatch || m.color);
      const name = el("span", { className: "name", title: `${m.name} (model ${m.index + 1}, for "in ${m.index + 1}" `
        + "on the command line): double-click to show it alone and look at it; Shift or Ctrl + click picks several models, "
        + "to superpose (right-click one of them)" }, el("span", { className: "num" }, `${m.index + 1}`), m.name);
      const colors = m.color && !MODEL_COLORS.some(([v]) => v === m.color) ? [...MODEL_COLORS, [m.color, m.autoColor ? "auto" : "its own"]] : MODEL_COLORS;
      const color = picker("color", colors, () => m.color || "default", async v => {
        await app.load(m); colorModel(m, v); sw.style.background = swatchColor(m.swatch || v);
      });
      const x = el("button", { className: "x", title: "close this model" }, "✕");
      x.onclick = () => closeModel(m);
      const extras = [];
      if (m.group === "pockets") {  // the pocket in its MD frame, one click
        const fr = kinOf(m).find(o => o.name.startsWith("frame "));
        const md = fr && /md frame (\d+)/.exec(fr.name)?.[1];
        if (fr) {
          const b = el("button", { className: "table-btn", title: `look at ${m.name} in MD frame ${md ?? "?"}: `
            + "the coarse-grained protein and probe molecules of its medoid, this pocket's set alone" }, md ? `md ${md}` : "md");
          b.onclick = e => { e.stopPropagation(); lookAtPocket(m); };
          extras.push(b);
        }
      }
      row.append(el("div", { className: "top" }, box, sw, name, ...extras, color, x));
      // a click on the row (not on its controls): this model's representations below
      row.onmousedown = e => { if (e.shiftKey) e.preventDefault(); };  // Shift + click picks rows, not their text
      row.onclick = async e => {
        if (e.target.closest("button, input")) return;
        if (pickModel(e, m)) return;
        pickedModels.clear();
        if (m.index === state.current && e.detail > 1) return;  // the second click of a double-click
        state.current = m.index;
        await app.load(m);
        modelsDock(); repsPanel();
        // a Binding Sites result: its table (and the panel follows the model while open)
        if (m.sites || panels.sites) sitesPanel();
      };
      row.oncontextmenu = e => {
        e.preventDefault();
        if (pickedModels.has(m.index) && pickedModels.size > 1) { menu(pickedMenu(m), e.clientX, e.clientY); return; }
        menu([
          { label: "Show Only This", run: () => { for (const o of app.live()) o.shown = o === m; app.solo(m); } },
          { label: m.shown ? "Hide" : "Show", run: () => { state.current = m.index; app.show([m], !m.shown); } },
          { label: "Center", run: async () => { await app.show([m]); const [c, r] = app.bounds(m, app.range(m.topo.natoms)); app.flyTo(c, Math.max(r, 6)); } },
          "-",
          { label: "Select All of It", run: async () => { await app.show([m]); app.select(m, app.range(m.topo.natoms)); } },
          { label: "Copy SMILES", run: async () => { await app.show([m]); app.clearSelection(); state.current = m.index; copySmiles(); } },
          ...ligandItems(m),
          ...kinItems(m),
          ...seriesItems(m), "-",
          { label: "Align On…", run: () => alignPanel(m.index), off: () => app.live().length < 2 },
          { label: "Copy Into", sub: copyIntoItems(m, []) },
          { label: "Clone as New Model", run: async () => { await app.load(m); cloneAtoms(m, []); } },
          { label: "Split", sub: [["By Chain", "chain"], ["By Molecule", "molecule"]]
            .map(([label, by]) => ({ label, run: () => splitModel(m, by) })) },
          { label: "Download", sub: () => DOWNLOADS.map(([fmt, label]) => ({ label, run: async () => { await app.load(m); download(fmt, m, []); } })) },
          { label: "Save…", run: async () => { await app.show([m]); app.clearSelection(); state.current = m.index; app.rebuild(); savePanel(); } },
          "-",
          { label: "Close", run: () => closeModel(m) },
        ], e.clientX, e.clientY);
      };
      // a row dragged onto a series (its header or a member) joins it as a design
      row.draggable = true;
      row.ondragstart = e => {
        e.dataTransfer.setData("boonza/model", String(m.index));
        e.dataTransfer.effectAllowed = "copyMove";
      };
      if (isSeries(m)) seriesDrop(row, m.group);
      const data = Object.entries(m.row || {}).filter(([k]) => k !== "name" && k !== "SMILES");  // a series' SMILES: in its table
      if (data.length) row.append(el("div", { className: "data", title: data.map(([k, v]) => `${k} ${cell(v)}`).join("\n") },
        data.map(([k, v]) => `${k} ${cell(v)}`).join(" · ")));
      list.append(row);
    }
  }
  // what a dragged model row lands on to join series ``group``
  function seriesDrop(node, group) {
    node.ondragover = e => {
      if (![...e.dataTransfer.types].includes("boonza/model")) return;
      e.preventDefault();
      e.dataTransfer.dropEffect = "move";
      node.classList.add("drop-into");
    };
    node.ondragleave = () => node.classList.remove("drop-into");
    node.ondrop = e => {
      if (![...e.dataTransfer.types].includes("boonza/model")) return;
      e.preventDefault();
      node.classList.remove("drop-into");
      const from = state.models[+e.dataTransfer.getData("boonza/model")];
      if (from) joinSeries(from, null, group, true);  // a design of another series: moved
    };
  }
  $("rdock-sort").onchange = () => {
    const [column, desc] = $("rdock-sort").value.split("|");
    state.sort = column ? { column, descending: desc === "1" } : null;
    modelsDock();
  };
  // Color by: how the models are told apart (main.js colorBy)
  const colorByBar = $("rdock-color");
  const markColorBy = () => { for (const b of colorByBar.querySelectorAll("button")) b.classList.toggle("on", b.dataset.by === state.colorBy); };
  for (const b of colorByBar.querySelectorAll("button")) b.onclick = () => { app.setColorBy(b.dataset.by); markColorBy(); modelsDock(); };
  markColorBy();
  $("rdock-all").onclick = () => app.show(app.live(), true);
  $("rdock-none").onclick = () => app.show(app.live().filter(m => m.index !== state.current), false);
  app.onModels = () => {
    modelsDock(); repsPanel();
    for (const p of Object.values(panels)) p.redraw?.();  // a series' table
    setTimeout(refresh2D, 0);  // a model shown or hidden changes what there is to draw
  };
  // a group's header: its box shows or hides every model in it (all the pockets, say)
  function groupHeader(group) {
    const members = state.models.filter(m => m.group === group && !m.closed);
    const on = members.filter(m => m.shown).length;
    const box = el("input", { type: "checkbox", checked: on === members.length, title: `show or hide every ${group} model` });
    box.indeterminate = on > 0 && on < members.length;
    box.onchange = async () => {
      if (box.checked && members.length > 50 && !confirm(`Show all ${members.length} ${group} models? Each one loads.`)) {
        box.checked = false;
        return;
      }
      await app.show(members, box.checked);
    };
    const header = el("label", { className: "mgroup" }, box, ` ${group} (${members.length})`);
    if (isSeries({ group }) && members.length) {  // its table: a row per member, a column per field
      const t = el("button", { className: "table-btn", title: `${group} as a table: its SDF fields, sortable, to plot` }, "table");
      t.onclick = e => { e.preventDefault(); e.stopPropagation(); seriesTablePanel(group); };
      const sdf = el("button", { className: "table-btn", title: `download ${group} as one SDF, a record per member` }, "sdf");
      sdf.onclick = e => { e.preventDefault(); e.stopPropagation(); downloadSeries(group); };
      const html = el("button", { className: "table-btn", title: `${group} as an ADME report: logD and ionisation, `
        + "solubility, gut absorption and brain penetration, the druglikeness filters, PAINS and Brenk alerts and a "
        + "drawing of every design, as one HTML page worked out here" }, "html");
      html.onclick = e => { e.preventDefault(); e.stopPropagation(); downloadReport(group); };
      header.append(t, sdf, html);
    }
    if (isSeries({ group }) && members.length) {
      header.oncontextmenu = e => {
        e.preventDefault();
        menu(seriesOwnItems(members.find(m => m.index === state.current) || members[members.length - 1]), e.clientX, e.clientY);
      };
      seriesDrop(header, group);
    }
    return header;
  }


  const cell = v => typeof v === "number" ? (Number.isInteger(v) ? String(v) : v.toFixed(3).replace(/0+$/, "").replace(/\.$/, "")) : v ?? "";
  function sortedModels() {
    const list = app.live();
    const { column, descending } = state.sort || {};
    if (!column) {
      // as listed, each group in one piece where its first model is: a design made after
      // another file was opened is listed with its series, not after that file
      const first = new Map();
      list.forEach((m, k) => { if (m.group && !first.has(m.group)) first.set(m.group, k); });
      const at = list.map((m, k) => (m.group ? first.get(m.group) : k));
      return list.map((m, k) => k).sort((a, b) => at[a] - at[b] || a - b).map(k => list[k]);
    }
    return [...list].sort(byColumn(column, descending));
  }
  // models in order of a column of their rows; those without it last
  // text compared with its digits read as numbers: LIG2 before LIG10, not after it
  const NATURAL = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" }).compare;
  // one column, 0 where the two are equal on it -- which is what lets a second key
  // decide.  A model without the column sorts last whichever way round it is
  function onColumn(column, descending) {
    const key = m => column === "name" ? m.name : value(m, column);
    return (a, b) => {
      const x = key(a), y = key(b);
      if (x === y) return 0;
      if (x === undefined || x === null) return 1;
      if (y === undefined || y === null) return -1;
      // names end in a number far more often than not (LIG2, 2PM14), and plain text
      // order puts 2PM14 before 2PM2; NATURAL compares the digits as digits
      const c = typeof x === "number" && typeof y === "number" ? x - y : NATURAL(String(x), String(y));
      return descending ? -c : c;
    };
  }
  function byColumn(column, descending) {
    const compare = onColumn(column, descending);
    // equal on the column: the order they came in, so a sort is repeatable
    return (a, b) => compare(a, b) || a.index - b.index;
  }
  // models in order of several columns at once: the first key, then the second within
  // it, and so on.  Where every key is equal the models keep the order they came in,
  // so a column that is the same everywhere changes nothing
  function byColumns(keys) {
    const each = keys.map(k => onColumn(k.column, k.descending));
    return (a, b) => {
      for (const compare of each) {
        const c = compare(a, b);
        if (c) return c;
      }
      return a.index - b.index;
    };
  }
  function stepModel(by) {
    const now = app.currentModel();
    const list = sortedModels().filter(m => m.group === now.group);
    const next = list[Math.min(Math.max(list.indexOf(now) + by, 0), list.length - 1)];
    if (next && next !== now) app.solo(next);
  }
  $("btn-render").onclick = () => {  // a second click puts it away, as Sequence does the sequence
    if (panels.picture) { panels.picture.remove(); delete panels.picture; } else renderPanel();
  };
  $("btn-min").onclick = minimizePanel;
  $("btn-md").onclick = dynamicsPanel;
  $("btn-dg").onclick = () => gbsa();

  // --- the sequence, above the view: click a residue to select it (drag or Shift: a
  // run of them; Ctrl: add or take away), right click to mutate, center or show it ------

  const ONE = { ALA: "A", ARG: "R", ASN: "N", ASP: "D", CYS: "C", GLN: "Q", GLU: "E", GLY: "G", HIS: "H", ILE: "I",
    LEU: "L", LYS: "K", MET: "M", PHE: "F", PRO: "P", SER: "S", THR: "T", TRP: "W", TYR: "Y", VAL: "V",
    HID: "H", HIE: "H", HIP: "H", HSD: "H", HSE: "H", HSP: "H", CYX: "C", CYM: "C", ASH: "D", GLH: "E", LYN: "K",
    MSE: "M", SEP: "S", TPO: "T", PTR: "Y", DA: "A", DC: "C", DG: "G", DT: "T", DU: "U", A: "A", C: "C", G: "G",
    U: "U", T: "T", RA: "A", RC: "C", RG: "G", RU: "U", ADE: "A", CYT: "C", GUA: "G", THY: "T", URA: "U" };
  const letter = name => ONE[name.toUpperCase()] || (name.length === 1 ? name : "X");
  // a residue of the chain itself: traced, or an amino acid or nucleotide the trace
  // missed (a broken backbone), or a unit standing for two
  const seqPolymer = (m, r) => !!(m.topo.residues.kind[r] || m.topo.residues.mimics?.[r]
    || (m.topo.residues.name[r].toUpperCase() in ONE && m.topo.residueAtoms[r].length > 3));
  // a ligand's residue (neither the receptor's nor solvent): a * on its chain's line
  const seqLigand = (m, r) => !seqPolymer(m, r) && m.topo.atoms.class[m.topo.residueAtoms[r][0]] === 1;
  let seqKey = "", seqAnchor = null, seqDrag = null;

  function toggleSequence(on = $("seqbar").hidden) {
    $("seqbar").hidden = !on;
    try { localStorage.setItem("boonza.sequence", on ? "1" : "0"); } catch (e) { /* not kept */ }
    seqKey = "";
    paintSequence();
    app.draw();
  }
  $("btn-seq").onclick = () => toggleSequence();

  // per shown model, its chains' traced residues (amino acids, nucleotides, Martini's BB),
  // and the ligands of each chain after them (a chain of ligands alone has a line too)
  function sequenceChains() {
    const out = [];
    for (const m of app.shownModels()) {
      const R = m.topo.residues, C = m.topo.chains, chains = new Map();
      for (let r = 0; r < R.name.length; r++) {
        if (!m.topo.residueAtoms[r].length || !seqPolymer(m, r)) continue;
        if (!chains.has(R.chain[r])) chains.set(R.chain[r], []);
        chains.get(R.chain[r]).push(r);
      }
      // a ligand goes at the end of the line of the chain it is named for (a PDB file's
      // ligand is a chain record of its own with its protein's letter), else on its own
      const named = c => C.name[c] || C.segid[c] || "-";
      const polymers = [...chains.keys()];
      for (let r = 0; r < R.name.length; r++) {
        if (!m.topo.residueAtoms[r].length || !seqLigand(m, r)) continue;
        const c = chains.has(R.chain[r]) ? R.chain[r]
          : polymers.find(k => named(k) === named(R.chain[r])) ?? R.chain[r];
        if (!chains.has(c)) chains.set(c, []);
        chains.get(c).push(r);
      }
      for (const [c, rs] of chains) out.push({ m, chain: named(c), rs });
    }
    return out;
  }

  function buildSequence() {
    const bar = $("seqbar");
    bar.innerHTML = "";
    const lines = sequenceChains();
    bar.classList.toggle("none", !lines.length);  // nothing to show: no room taken
    if (!lines.length) return;
    const many = new Set(lines.map(l => l.m)).size > 1;
    for (const { m, chain, rs } of lines) {
      const R = m.topo.residues, ss = m.ss || [];
      const nlig = rs.filter(r => seqLigand(m, r)).length;
      const label = el("span", { className: "seqlabel", title: `${m.name}, chain ${chain}: ${rs.length - nlig} residues`
                                 + (nlig ? `, ${nlig} ligand${nlig === 1 ? "" : "s"} (*)` : "") },
                       many ? `${m.name.slice(0, 8)} ${chain}` : chain);
      const res = el("div", { className: "seqres" });
      let prev = null;
      for (const r of rs) {
        if (seqLigand(m, r)) {  // set off from the chain; its number says nothing of a gap
          if (prev !== null && !seqLigand(m, prev)) res.append(el("span", { className: "gap" }, ""));
          const s = el("span", { className: "aa lig" }, "*");
          s.dataset.m = m.index; s.dataset.r = r;
          s.title = `${R.name[r]} ${R.resid[r]}${R.insertion[r].trim()} · ligand · chain ${chain}`;
          res.append(s);
          prev = r;
          continue;
        }
        if (prev !== null && R.resid[r] - R.resid[prev] > 1)
          res.append(el("span", { className: "gap", title: `${R.resid[r] - R.resid[prev] - 1} residues not in the structure` }, "·"));
        const mim = R.mimics?.[r] || "";
        const s = el("span", { className: `aa ss-${ss[r] || "C"}${mim ? " unit" : ""}` },
                     mim ? mim.toLowerCase() : letter(R.name[r]));
        s.dataset.m = m.index; s.dataset.r = r;
        if (R.resid[r] % 10 === 0) s.dataset.n = R.resid[r];
        s.title = mim
          ? `${R.name[r]} ${R.resid[r]} · one sulfono-\u03b3-AA unit standing for ${mim[0]} and ${mim[1]} · chain ${chain}`
          : `${R.name[r]} ${R.resid[r]}${R.insertion[r].trim()} · chain ${chain}`;
        res.append(s);
        prev = r;
      }
      bar.append(el("div", { className: "seqline" }, label, res));
    }
  }

  // build when the models or their atoms change; mark the selected residues
  function paintSequence() {
    const bar = $("seqbar");
    if (bar.hidden) return;
    const key = app.shownModels().map(m => `${m.index}:${m.topo.natoms}:${m.topo.version}`).join("|");
    if (key !== seqKey) { seqKey = key; buildSequence(); }
    const picked = new Map();
    for (const [m, ids] of app.selection()) picked.set(m.index, new Set(ids.map(a => m.topo.atoms.residue[a])));
    for (const s of bar.querySelectorAll(".aa")) s.classList.toggle("sel", !!picked.get(+s.dataset.m)?.has(+s.dataset.r));
  }

  // residues from one to another along a chain's line
  function residueRun(m, r0, r1) {
    const line = sequenceChains().find(l => l.m === m && l.rs.includes(r0) && l.rs.includes(r1));
    if (!line) return [r1];
    const [i, j] = [line.rs.indexOf(r0), line.rs.indexOf(r1)].sort((a, b) => a - b);
    return line.rs.slice(i, j + 1);
  }
  const residueAtoms = (m, rs) => rs.flatMap(r => m.topo.residueAtoms[r]);
  const seqTarget = e => e.target.closest?.(".aa");

  // the letters of the bar as text: its residues are picked by dragging, which selects
  // atoms and no text, so the browser's own Copy has nothing to take
  const seqLetter = (m, r) => m.topo.residues.mimics?.[r]?.toLowerCase() || letter(m.topo.residues.name[r]);
  // one line a chain; ``picked``: only the selected residues (chains without any left out)
  function sequenceText(picked = false, only = null) {
    const lines = [];
    for (const { m, rs } of sequenceChains()) {
      if (only && !(only.m === m && rs.includes(only.r))) continue;
      const on = picked ? new Set(app.selected(m).map(a => m.topo.atoms.residue[a])) : null;
      const text = rs.filter(r => !seqLigand(m, r) && (!on || on.has(r))).map(r => seqLetter(m, r)).join("");
      if (text) lines.push(text);
    }
    return lines.join("\n");
  }
  async function copySequence(picked = false, only = null) {
    const text = sequenceText(picked, only);
    if (!text) { app.message(picked ? "no residue of the sequence is selected" : "no sequence to copy", true); return; }
    const n = text.replace(/\n/g, "").length, shown = text.length > 120 ? `${text.slice(0, 120)}…` : text;
    app.message((await copyText(text)) ? `copied ${n} residue${n === 1 ? "" : "s"}: ${shown}`
      : `could not reach the clipboard: ${text}`);
  }
  // Copy (Ctrl/Cmd C) takes the sequence while the bar is what was last clicked in
  let seqLast = false;
  window.addEventListener("pointerdown", e => { seqLast = !!e.target.closest?.("#seqbar"); }, true);

  $("seqbar").addEventListener("pointerdown", e => {
    const s = seqTarget(e);
    if (!s || e.button !== 0) return;
    e.preventDefault();
    const m = state.models[+s.dataset.m], r = +s.dataset.r;
    const add = e.ctrlKey || e.metaKey;
    if (e.shiftKey && seqAnchor && seqAnchor.m === m) {
      app.select(m, residueAtoms(m, residueRun(m, seqAnchor.r, r)), add ? "add" : "set");
    } else {
      app.select(m, residueAtoms(m, [r]), add ? "toggle" : "set");
      seqAnchor = { m, r };
    }
    seqDrag = { m, r, add, before: add ? new Set(app.selected(m)) : null };
    $("seqbar").setPointerCapture(e.pointerId);
  });
  $("seqbar").addEventListener("pointermove", e => {
    if (!seqDrag) return;
    const s = document.elementFromPoint(e.clientX, e.clientY)?.closest?.(".aa");
    if (!s || +s.dataset.m !== seqDrag.m.index || +s.dataset.r === seqDrag.last) return;
    seqDrag.last = +s.dataset.r;
    const m = seqDrag.m, run = residueAtoms(m, residueRun(m, seqDrag.r, +s.dataset.r));
    app.select(m, seqDrag.add ? [...seqDrag.before, ...run] : run, "set");
  });
  $("seqbar").addEventListener("pointerup", () => { seqDrag = null; });
  $("seqbar").addEventListener("dblclick", () => app.centerView());
  $("seqbar").addEventListener("contextmenu", e => {
    e.preventDefault();
    const s = seqTarget(e);
    if (s) {
      const m = state.models[+s.dataset.m], r = +s.dataset.r;
      if (!app.selected(m).some(a => m.topo.atoms.residue[a] === r)) app.select(m, residueAtoms(m, [r]), "set");
    }
    const sel = app.selection();
    // the chain under the pointer: a letter of it, or its label
    const line = e.target.closest?.(".seqline")?.querySelector(".aa");
    const here = line ? { m: state.models[+line.dataset.m], r: +line.dataset.r } : null;
    const copying = [
      { label: "Copy Selected Sequence", run: () => copySequence(true), key: "Ctrl C", off: () => !sequenceText(true) },
      { label: "Copy This Chain's Sequence", run: () => copySequence(false, here), off: () => !here },
      { label: "Copy Every Sequence", run: () => copySequence(false) },
    ];
    if (!sel.length) { menu(copying, e.clientX, e.clientY); return; }
    const [m, ids] = sel[0];
    const names = [...new Set(ids.map(a => m.topo.atoms.residue[a]))].map(r => `${m.topo.residues.name[r]}${m.topo.residues.resid[r]}`);
    const what = names.length > 3 ? `${names.length} residues` : names.join(", ");
    const picked = [...new Set(ids.map(a => m.topo.atoms.residue[a]))];
    const chainOnly = picked.every(r => seqPolymer(m, r));  // a ligand is not mutated
    menu([
      ...copying,
      "-",
      // as a right click in the view words it, and does it
      ...ligandItems(m),
      { label: `Mutate ${what} to`, sub: () => AMINO.map(aa => ({ label: `${aa} (${ONE[aa]})`, run: () => mutate(aa) })),
        off: () => !m.topo.editable || !chainOnly },
      { label: "Convert to Sulfono-\u03b3-AA, sulfonyl:", sub: () => SULFONO_R2.map(([v, lab]) => ({ label: lab, run: () => sulfono(v) })),
        off: () => !m.topo.editable || new Set(ids.map(a => m.topo.atoms.residue[a])).size !== 2 },
      { label: "Convert Run to Sulfono-\u03b3-AA", sub: () => [["homogeneous", "homogeneous L (left-handed)"], ["homogeneous-D", "homogeneous D (right-handed)"], ["1:1", "1:1 \u03b1/sulfono hybrid"], ["2:1", "2:1 \u03b1/D-sulfono hybrid"], ["3:1", "3:1 (sulfonyls on two faces)"]].map(([v, lab]) => ({ label: lab, run: () => sulfonoRun(v, "inherit") })),
        off: () => !m.topo.editable || new Set(ids.map(a => m.topo.atoms.residue[a])).size < 2 },
      { label: "Rename or Renumber…", run: relabelPanel, off: () => !m.topo.editable },
      "-",
      { label: "Center", run: () => app.centerView() },
      { label: "Show as Sticks", run: () => addRep([[m, ids]], { style: "sticks" }) },
      { label: "Show Selection As", sub: showAsItems },
      { label: "Hide Atoms", run: () => hideAtoms([[m, ids.filter(a => !m.topo.residues.trace.includes(a))]]) },
      { label: "Color", sub: () => SINGLE.map(c => ({ label: c, run: () => colorIn([[m, ids]], c) })) },
      { label: "Labels", sub: labelItems },
      "-",
      { label: "Copy SMILES", run: copySmiles },
      { label: "Clone Selection as New Model", run: () => cloneSelection() },
      // a ligand, or a design of a series: what the view offers for one
      ...(picked.some(r => seqLigand(m, r)) || isSeries(m) ? seriesItems(m, ids) : []),
      "-",
      { label: "Delete", run: deleteSelected },
    ], e.clientX, e.clientY);
  });

  // the selection's SMILES in the footer, for a small molecule
  let footTicket = 0;
  async function footerSmiles() {
    const ticket = ++footTicket;
    const sel = app.selection();
    if (sel.length !== 1) return;
    const [m, ids] = sel[0];
    if (!m.topo) return;
    let mols;  // whatever is selected: a ligand, a residue of the chain, a water
    try { mols = (await smilesOf(m, ids, true)).filter(x => x.smiles); } catch (e) { return; }
    if (ticket !== footTicket || !mols.length) return;
    const text = mols.map(x => x.smiles).join(".");
    $("footer-edit").append(el("span", { className: "what" }, "SMILES"), el("code", { className: "smiles", title: text }, text),
      button("Copy", async () => app.message((await copyText(text)) ? `copied ${text}` : text)));
  }

  // the Builder is what a view opens with: it is the panel most of a session is spent
  // in, and opening it by hand was a click every time.  A page restored with its own
  // layout, or anything that has already opened a panel, is left as it is.
  app.onReady = () => {
    if (!$("ldock").hidden || !Object.keys(app.state.groups || {}).length) return;
    openDock("builder");
  };

  // an empty view (nothing given, or the last model closed): the builder, to start
  app.onMaps = () => mapsPanel();
  app.onEmpty = () => {
    openDock("builder");
    setHydrogens("all");
    app.message("An empty view: pick an atom or a ring in the Builder and click in the view to start a molecule, "
      + "or type its SMILES. File | Open and File | Fetch from PDB bring in structures.");
  };


  // Help | Mouse: boonza's own mouse, or the one of ChimeraX or PyMOL (mouse.js)
  const MOUSE_ROWS = {
    boonza: [
      ["Left click", "select an atom (a bond: its two atoms; a ribbon: its residue)"],
      ["Shift / Ctrl click", "toggle / the whole residue"], ["Double / triple click", "the residue / the molecule"],
      ["Left drag", "select a box (Shift adds, Ctrl takes residues)"], ["Click away", "clear the selection"],
      ["Middle drag", "rotate (in the perimeter: about z)"], ["Shift + middle", "pan"], ["Ctrl + middle", "zoom"],
      ["Middle click", "center of rotation (away from atoms: reset)"], ["Wheel", "zoom"],
      ["Alt + middle", "rotate the selected atoms"], ["Shift + Alt + middle", "translate the selected atoms"],
      ["Alt + left drag", "turn the selected bond"], ["Right click", "the popup menu"], ["Right drag", "zoom"],
    ],
    chimerax: [
      ["Left drag", "rotate (in the perimeter: about z)"], ["Middle or right drag", "move"], ["Wheel", "zoom"],
      ["Left click", "select an atom (a bond: its two atoms; a ribbon: its residue); away: clear"],
      ["Shift + left click", "toggle"], ["Double / triple click", "the residue / the molecule"],
      ["Ctrl + left click / drag", "select too / a box (Shift toggles)"], ["Ctrl + double-click", "the popup menu"],
      ["Right click", "the popup menu"], ["Middle click", "center of rotation (away from atoms: reset)"],
      ["Alt + left drag", "rotate the selected atoms"], ["Alt + middle or right drag", "translate the selected atoms"],
      ["Shift + Alt + left drag", "turn the selected bond"],
    ],
    pymol: [
      ["Left drag", "rotate (in the perimeter: about z)"], ["Middle drag", "move"], ["Right drag", "zoom"],
      ["Left click", "select an atom (a bond: its two atoms; a ribbon: its residue); away: clear"],
      ["Shift + left click", "toggle"], ["Double / triple click", "the residue / the molecule"],
      ["Middle click", "center of rotation (away from atoms: reset)"], ["Right click", "the popup menu"],
      ["Shift + left / middle drag", "a box added to / taken from the selection"],
      ["Shift + right drag", "clip (up and down: the front; left and right: the back)"],
      ["Ctrl + left drag", "move"], ["Ctrl + middle or right click", "select one atom"],
      ["Ctrl + Shift + left click", "select one residue"], ["Ctrl + Shift + middle click", "center of rotation"],
      ["Wheel", "the slab's thickness (Shift: move it; Ctrl: zoom)"],
      ["Alt + left drag", "rotate the selected atoms"], ["Alt + middle drag", "translate the selected atoms"],
      ["Shift + Alt + left drag", "turn the selected bond"],
    ],
  };
  const MOUSE_NAMES = { boonza: "boonza (the default)", chimerax: "ChimeraX", pymol: "PyMOL (3-Button Viewing)" };
  app.clipChanged = () => {  // the planes moved by the mouse: the button says so
    const c = app.camera.zclip;
    $("vt-clip").classList.toggle("on", c[0] < 1 || c[1] < 1);
  };

  const MOUSE_SHORT = { boonza: "boonza", chimerax: "ChimeraX", pymol: "PyMOL" };
  app.onMouseMode = () => { $("f-mouse").textContent = `Mouse: ${MOUSE_SHORT[state.mouseMode]}`; };
  function setMouseMode(mode) {
    state.mouseMode = mode;
    localStorage.setItem("boonza.mouseMode", mode);
    app.onMouseMode();
    const p = panels.mouse;  // its table is that mode's: an open panel is drawn again where it is
    if (p) mousePanel([p.offsetLeft, p.offsetTop]);
    app.message(`mouse: ${MOUSE_NAMES[mode]} · Help | Mouse lists what each button does`);
  }
  // the button at the bottom: the three modes, and the table of the one in use
  $("f-mouse").onclick = () => {
    const r = $("f-mouse").getBoundingClientRect();
    menu([...MOUSE_MODES.map(k => ({ label: MOUSE_NAMES[k], checked: () => state.mouseMode === k, run: () => setMouseMode(k) })),
          "-", { label: "What Each Button Does…", run: () => mousePanel() }], r.left, r.top - 110);
  };

  function mousePanel(where = null) {
    panel("mouse", "Mouse", body => {
      const mode = el("select", { id: "mouse-mode" });
      for (const k of MOUSE_MODES) mode.append(el("option", { value: k, selected: k === state.mouseMode }, MOUSE_NAMES[k]));
      mode.onchange = () => setMouseMode(mode.value);
      body.append(row(el("span", { className: "what" }, "Mode"), mode));
      const t = el("table", { className: "mouse-table" });
      const rows = [...MOUSE_ROWS[state.mouseMode], ["Shift (hover)", "what an atom is"], ["Space", "command line"]];
      for (const [k, v] of rows) { const tr = t.insertRow(); tr.insertCell().textContent = k; tr.insertCell().textContent = v; }
      body.append(t);
      if (state.mouseMode === "boonza") {
        const two = el("input", { type: "checkbox", checked: state.twoButton });
        two.onchange = () => { state.twoButton = two.checked; localStorage.setItem("boonza.twoButton", two.checked ? "1" : "0"); };
        body.append(row(el("label", {}, two, " two-button mouse: the right button is the middle one; Alt alone opens the popup")));
      }
      const pad = el("input", { type: "checkbox", checked: state.trackpad });
      pad.onchange = () => { state.trackpad = pad.checked; localStorage.setItem("boonza.trackpad", pad.checked ? "1" : "0"); };
      body.append(row(el("label", {}, pad, " trackpad: a two-finger swipe rotates (in the perimeter: about z), "
        + "Shift + swipe pans, a pinch zooms")));
      body.append(el("p", { className: "help" }, "On a Mac, Ctrl is Cmd and Alt is Option."
        + (state.mouseMode === "boonza" ? " Without a middle button, use the trackpad or two-button setting, or another mode." : "")));
    }, where);
  }

  // Build | Membrane Builder: a coarse-grained membrane in water, flat, a vesicle or a
  // tube, of lipids picked from the force field's own files, around copies of a protein
  // or with none.  The guides are part of it: two surfaces a hydrophobic thickness apart
  // about the midsurface, which is z = 0 at the origin with +z the normal -- the frame
  // boonza's builders take the protein in (martini/membrane.py, protein_origin, "as OPM
  // orients structures"), so a protein turned and slid against the guides is placed for
  // the build with nothing to convert.  See membraneGuides() in main.js.  30 Å is the
  // default and the one to use; the panel says what the other common values mean.
  const MEMBRANE_PRESETS = [
    [30, "3.0 nm — hydrophobic core of a fluid POPC/POPE bilayer, and the mean hydrophobic thickness in OPM"],
    [34, "3.4 nm — a cholesterol-rich plasma membrane"],
    [38, "3.8 nm — phosphate to phosphate, not the hydrophobic core: a TM domain aligned to this buries polar surface"],
  ];
  const MEMBRANE_SHAPES = [["bilayer", "Bilayer (flat)"], ["trilayer", "Trilayer (lipid droplet)"], ["vesicle", "Sphere (vesicle)"], ["tube", "Cylinder (tube)"]];
  // the resolutions: an all-atom membrane is to be built in Martini 3, equilibrated and
  // mapped back, which is not written yet, so it is listed and cannot be chosen
  const MEMBRANE_MODELS = [["aa", "All-atom (not yet)"], ["martini2", "Martini 2"], ["martini3", "Martini 3"],
                           ["martini3.lipidome", "Martini 3, lipidome"]];
  // a Martini bead's kind is the letter of its type after the size (S, T): what the
  // drawing of a lipid is coloured by
  const BEAD_KINDS = { Q: ["#e8a33d", "charged"], P: ["#4a90d9", "polar"], N: ["#5fb878", "intermediate"],
                       C: ["#9aa0a6", "apolar"] };
  const beadKind = type => BEAD_KINDS[String(type).replace(/^[ST]/, "")[0]] || ["#b48ad8", "other"];
  // what the builder is set to, kept while the page is open so the panel comes back as
  // it was left; the guides are state.membrane, which a saved session carries
  const mb = { shape: "bilayer", model: "martini3", upper: [["POPC", 1]], lower: [["POPC", 1]], same: true,
               protein: "", copies: 1, distance: 3, x: "", y: "", radius: 8, length: 10, apl: 60, water: 2.5,
               salt: 0.15, elastic: true, folder: "", d: 30, query: "", shown: null, report: null, lipids: {},
               made: [], ns: 1, T: 310, npt: true, between: [["TO", 1]], sep: 6, numbers: false, ekJ: 700, enm: 0.9 };
  // one lipid as its force field has it: the beads of its topology, laid out straight
  // with the head up, bonded as it bonds them, each named and coloured by its kind
  function drawLipid(canvas, lipid) {
    const g = canvas.getContext("2d"), W = canvas.width, H = canvas.height;
    g.clearRect(0, 0, W, H);
    if (!lipid) return;
    // seen from the side its tails are widest apart from: the layout stacks the beads
    // along z and sets the tails side by side, in whichever direction it came out
    const n = lipid.beads.length, Z = k => lipid.xyz[3 * k + 2];
    let sxx = 0, sxy = 0, syy = 0, mx = 0, my = 0;
    for (let k = 0; k < n; k++) { mx += lipid.xyz[3 * k] / n; my += lipid.xyz[3 * k + 1] / n; }
    for (let k = 0; k < n; k++) {
      const x = lipid.xyz[3 * k] - mx, y = lipid.xyz[3 * k + 1] - my;
      sxx += x * x; sxy += x * y; syy += y * y;
    }
    const turn = 0.5 * Math.atan2(2 * sxy, sxx - syy), cx = Math.cos(turn), cy = Math.sin(turn);
    const X = k => 2 * ((lipid.xyz[3 * k] - mx) * cx + (lipid.xyz[3 * k + 1] - my) * cy);  // twice as wide: room for the names
    let x0 = Infinity, x1 = -Infinity, z0 = Infinity, z1 = -Infinity;
    for (let k = 0; k < n; k++) { x0 = Math.min(x0, X(k)); x1 = Math.max(x1, X(k)); z0 = Math.min(z0, Z(k)); z1 = Math.max(z1, Z(k)); }
    const scale = Math.min((W - 90) / Math.max(x1 - x0, 1), (H - 30) / Math.max(z1 - z0, 1), 9);
    const px = k => W / 2 + (X(k) - (x0 + x1) / 2) * scale, py = k => H / 2 - (Z(k) - (z0 + z1) / 2) * scale;
    g.strokeStyle = getComputedStyle(canvas).color; g.lineWidth = 2; g.globalAlpha = 0.55;
    for (const [i, j] of lipid.bonds) { g.beginPath(); g.moveTo(px(i), py(i)); g.lineTo(px(j), py(j)); g.stroke(); }
    g.globalAlpha = 1; g.font = "10px sans-serif"; g.textBaseline = "middle";
    const r = 6.5;
    for (let k = 0; k < n; k++) {
      g.fillStyle = beadKind(lipid.types[k])[0];
      g.beginPath(); g.arc(px(k), py(k), r, 0, 2 * Math.PI); g.fill();
    }
    g.fillStyle = getComputedStyle(canvas).color;
    for (let k = 0; k < n; k++) {  // a name on the outer side of its bead
      const left = px(k) < W / 2 - 1;
      g.textAlign = left ? "right" : "left";
      g.fillText(lipid.beads[k], px(k) + (left ? -r - 3 : r + 3), py(k));
    }
  }
  // the side (nm) of the square the lipids counted out cover, the larger leaflet's; the
  // protein's own area is added when it is built
  function countedSide() {
    const sum = l => l.reduce((a, p) => a + (+p[1] || 0), 0);
    return Math.sqrt(Math.max(sum(mb.upper), mb.same ? 0 : sum(mb.lower)) * (+mb.apl || 60)) / 10;
  }
  async function membranePanel(where = null) {
    if (mb.model !== "aa" && !mb.lipids[mb.model]) {
      try { mb.lipids[mb.model] = (await app.getJSON(`api/lipids?model=${mb.model}`)).lipids; }
      catch (e) { app.message(e.message, true); mb.lipids[mb.model] = []; }
    }
    const lipids = mb.lipids[mb.model] || [], byName = new Map(lipids.map(l => [l.name, l]));
    const flat = mb.shape === "bilayer" || mb.shape === "trilayer", oil = mb.shape === "trilayer";
    const curved = !flat, leafName = curved ? ["Outer", "Inner"] : ["Upper", "Lower"];
    const again = () => membranePanel();
    panel("membrane", "Membrane Builder", whole => {
      // what is built on the left, what it is made of on the right
      const body = el("div", { className: "mb-col" }), right = el("div", { className: "mb-col" });
      whole.append(el("div", { className: "mb-cols" }, body, right));
      const pick = (pairs, value, set) => {
        const s = el("select");
        for (const [v, l] of pairs) { const o = new Option(l, v, false, v === value); o.disabled = v === "aa"; s.add(o); }
        s.onchange = () => { set(s.value); again(); };
        return s;
      };
      const number = (key, props = {}) => {
        const i = el("input", { type: "number", value: mb[key], style: "width:62px", ...props });
        i.onchange = i.oninput = () => { mb[key] = i.value === "" ? "" : +i.value; guides(); };
        return i;
      };
      const what = text => el("span", { className: "mb-what" }, text);
      // the guides: on while the box is ticked, and following the shape and its radius
      if (mb.guides === undefined) mb.guides = true;  // on when the builder is first opened
      else mb.guides = !!state.membrane;
      const on = el("input", { type: "checkbox", checked: mb.guides });
      const d = el("input", { type: "range", min: 20, max: 45, step: 0.5, value: mb.d });
      const shown = el("output", {}, `${(mb.d / 10).toFixed(1)} nm`);
      const note = el("div", { className: "note" }, "");
      const guides = () => {
        mb.d = +d.value;
        shown.textContent = `${(mb.d / 10).toFixed(1)} nm`;
        const near = MEMBRANE_PRESETS.reduce((a, b) => Math.abs(b[0] - mb.d) < Math.abs(a[0] - mb.d) ? b : a);
        note.textContent = oil ? "a trilayer: z = 0 is the middle of the neutral lipids, and each monolayer lies between a pair of planes — move the protein up or down to the one it belongs in"
          : Math.abs(near[0] - mb.d) <= 1 ? near[1]
          : "the guides are the hydrophobic boundary; the midsurface is z = 0 at the origin, +z the normal (the outside of a curved membrane)";
        // a bilayer's planes are the size asked for, and follow it as it is typed
        const counted = flat && mb.numbers;
        const x = counted ? 5 * countedSide() : 5 * (+mb.x || 0), y = counted ? x : 5 * (+mb.y || 0) || x;
        state.membrane = !on.checked ? null : { d: mb.d, radius: null, span: x > 0 ? [x, y] : null, shape: mb.shape,
                                                sep: oil ? 10 * (+mb.sep || 0) : 0,
                                                R: 10 * (+mb.radius || 0), length: 10 * (+mb.length || 0) };
        app.rebuild();
        showPlan();  // every field that is typed in comes through here
      };
      on.onchange = d.oninput = guides;
      body.append(row(what("Shape"), pick(MEMBRANE_SHAPES, mb.shape, v => { mb.shape = v; mb.report = null;
                    // the neutral lipids of a trilayer are the lipidome's
                    if (v === "trilayer" && mb.model === "martini3") { mb.model = "martini3.lipidome"; mb.shown = null; } })),
                  row(what("Resolution"), pick(MEMBRANE_MODELS, mb.model, v => { mb.model = v; mb.report = null; mb.shown = null; })));
      if (flat) {
        if (mb.numbers) {
          // the plan says it exactly, the protein's area counted: this is until it answers
          mb.sizeNote = el("span", { className: "note" }, `about ${countedSide().toFixed(1)} × ${countedSide().toFixed(1)}`);
          body.append(row(what("Size (nm)"), mb.sizeNote,
            el("span", { className: "note" }, ": what the lipids counted out cover, and the protein beside them")));
        }
        else body.append(row(what("Size (nm)"), number("x", { placeholder: "fit", min: 3, step: 1 }), " × ",
                             number("y", { placeholder: "= x", min: 3, step: 1 })));
        if (oil) body.append(row(what("Between (nm)"), number("sep", { min: 2, step: 1 }),
                                 el("span", { className: "note" }, " of neutral lipids between the two leaflets")));
      } else {
        const r = [what("Radius (nm)"), number("radius", { min: 3, step: 1 })];
        if (mb.shape === "tube") r.push(" length ", number("length", { min: 3, step: 1 }));
        body.append(row(...r));
      }
      // the protein: an all-atom model, as it lies against the guides
      const models = app.live().filter(m => !m.topo || !m.topo.cg);
      const prot = el("select");
      prot.add(new Option("none: the membrane alone", "", false, mb.protein === ""));
      for (const m of models) prot.add(new Option(m.name, String(m.index), false, String(m.index) === String(mb.protein)));
      if (!models.some(m => String(m.index) === String(mb.protein))) mb.protein = "";
      prot.onchange = () => { mb.protein = prot.value; again(); };
      body.append(row(what("Protein"), prot));
      if (mb.protein !== "") {
        const net = el("input", { type: "checkbox", checked: mb.elastic, title: "an elastic network holds the fold of the coarse-grained protein" });
        net.onchange = () => { mb.elastic = net.checked; };
        // a distance is between copies: one protein is asked to keep none (from its own
        // images through the box), and the size typed or the lipids counted out stand
        const several = Math.round(+mb.copies || 1) > 1;
        const copies = number("copies", { min: 1, step: 1 });
        copies.addEventListener("change", () => { if ((Math.round(+mb.copies || 1) > 1) !== several) again(); });
        body.append(row(what("Copies"), copies, ...(several ? [" at least ", number("distance", { min: 0, step: 0.5 }), " nm apart"] : [])),
                    row(what(""), el("label", {}, net, " elastic network"), " ",
                        number("ekJ", { min: 0, step: 50 }), " kJ/mol/nm² within ", number("enm", { min: 0.3, step: 0.1 }), " nm"));
      }
      body.append(row(el("label", {}, on, " guides"), d, shown), note);

      // the lipids: each leaflet a list of name and share
      const leaflet = (key, title) => {
        const box = el("div", { className: "mb-leaflet" }, el("div", { className: "mb-what", style: "width:auto" }, title));
        mb[key].forEach(([name, share], k) => {
          const n = el("input", { type: "number", min: 0, step: 1, value: share, style: "width:48px" });
          n.onchange = n.oninput = () => {
            mb[key][k][1] = Math.max(0, +n.value || 0);
            if (flat && mb.numbers && key !== "between") guides();  // the planes are the size the numbers come to
            else showPlan();
          };
          const tag = el("span", { className: "mb-lipid", title: "show this lipid" }, name);
          tag.onclick = () => { mb.shown = name; again(); };
          const x = el("button", { title: "take it out" }, "✕");
          x.onclick = () => { mb[key].splice(k, 1); again(); };
          box.append(row(tag, n, x));
        });
        if (!mb[key].length) box.append(el("div", { className: "note" }, "no lipid yet: find one below"));
        return box;
      };
      const same = el("input", { type: "checkbox", checked: mb.same });
      same.onchange = () => { mb.same = same.checked; if (!mb.same) mb.lower = mb.upper.map(p => [...p]); again(); };
      const leaves = el("div", { className: "mb-leaflets" }, leaflet("upper", mb.same ? "Both leaflets" : `${leafName[0]} leaflet`));
      if (!mb.same) leaves.append(leaflet("lower", `${leafName[1]} leaflet`));
      if (oil) leaves.append(leaflet("between", "Between them"));
      // shares of a membrane of the size typed, or the lipids counted out and the size theirs
      const counting = pick([["shares", "shares of each, in any unit"], ["numbers", "the number of each"]],
                            flat && mb.numbers ? "numbers" : "shares", v => { mb.numbers = v === "numbers"; mb.report = null; });
      counting.disabled = !flat;
      counting.title = flat ? "" : "a vesicle or a tube is the size of its radius: its lipids are given as shares";
      right.append(el("div", { className: "mb-head", style: "margin-top:0" }, "Lipids — ", counting,
                      flat && mb.numbers && oil ? " (between: shares)" : ""), leaves,
                  row(el("label", {}, same, ` ${leafName[1].toLowerCase()} leaflet as the ${leafName[0].toLowerCase()} one`)));

      // find a lipid: what the force field's files hold, by name as it is typed, and the
      // one under the pointer drawn as that force field has it
      const find = el("input", { placeholder: `find a lipid (${lipids.length} in ${MEMBRANE_MODELS.find(p => p[0] === mb.model)[1]})`,
                                 value: mb.query, spellcheck: false, style: "width:150px" });
      const list = el("div", { className: "mb-list" }), canvas = el("canvas", { width: 190, height: 200, className: "mb-canvas" });
      const caption = el("div", { className: "note" }, "");
      const add = key => { if (mb.shown && !mb[key].some(p => p[0] === mb.shown)) { mb[key].push([mb.shown, 1]); again(); } };
      const adders = mb.same ? [button("Add", () => add("upper"))]
        : [button(`Add to ${leafName[0].toLowerCase()}`, () => add("upper")), button(`Add to ${leafName[1].toLowerCase()}`, () => add("lower"))];
      if (oil) adders.push(button("Add between", () => add("between")));
      const show = name => {
        mb.shown = name;
        const l = byName.get(name);
        drawLipid(canvas, l);
        caption.textContent = !l ? "" : `${l.name}: ${l.beads.length} beads, charge ${l.charge > 0 ? "+" : ""}${l.charge}`;
        for (const b of adders) b.disabled = !l;
        for (const item of list.children) item.classList.toggle("on", item.textContent === name);
      };
      const fill = () => {
        mb.query = find.value;
        const q = find.value.trim().toUpperCase();
        const hits = lipids.filter(l => l.name.toUpperCase().includes(q))
          .sort((a, b) => (b.name.toUpperCase().startsWith(q) - a.name.toUpperCase().startsWith(q)) || a.name.localeCompare(b.name));
        list.replaceChildren(...hits.map(l => {
          const item = el("div", { className: "mb-item" }, l.name);
          item.onmouseenter = () => show(l.name);
          item.onclick = () => show(l.name);
          item.ondblclick = () => add("upper");
          return item;
        }));
        if (!hits.length) list.append(el("div", { className: "note" }, "no lipid of that name in this force field"));
        if (q && hits.length) show(hits[0].name);
      };
      find.oninput = fill;
      find.onkeydown = e => { if (e.key === "Enter") add("upper"); };
      right.append(row(find, ...adders),
                  el("div", { className: "mb-find" }, list, el("div", {}, canvas, caption)),
                  el("div", { className: "note" }, ...Object.values(BEAD_KINDS).flatMap(([c, n]) =>
                    [el("span", { style: `color:${c}` }, "● "), `${n}  `]),
                    el("br"), "A lipid is drawn as this force field has it: its beads, read from the force field's own lipid files."));
      fill();
      show(byName.has(mb.shown) ? mb.shown : (mb.upper[0] && byName.has(mb.upper[0][0]) ? mb.upper[0][0] : null));

      const folder = el("input", { value: mb.folder, placeholder: "folder for boonza md (optional)", style: "width:230px", spellcheck: false });
      folder.onchange = () => { mb.folder = folder.value.trim(); };
      body.append(row(what("Area / lipid"), number("apl", { min: 30, step: 1 }), " Å²  water ", number("water", { min: 0.5, step: 0.5 }),
                      " nm  salt ", number("salt", { min: 0, step: 0.05 }), " M"),
                  row(what("Write to"), folder));
      mb.planBox = el("div", { className: "mb-plan" });
      app.afterReload = showPlan;  // a protein moved or turned against the guides
      body.append(mb.planBox, row(button("Build", build, "blue")));
      if (mb.report) body.append(reportTable(mb.report));
      const made = builtModel();
      if (made) {
        const ns = number("ns", { min: 0.01, step: 0.5 }), T = number("T", { min: 1, step: 10 });
        const npt = el("input", { type: "checkbox", checked: mb.npt });
        npt.onchange = () => { mb.npt = npt.checked; };
        body.append(row(what("Run"), ns, " ns at ", T, " K ",
                        el("label", { title: "1 bar: a bilayer's x and y together and its z free, a vesicle's or a tube's box as one. Off: the box stays as built" }, npt, " 1 bar"),
                        button("Run", run, "blue")),
                    el("div", { className: "note" }, `Coarse-grained dynamics of ${made.name} from where it is now: minimized, stepped up to 20 fs, `
                      + "then run here, on this machine. It plays back after; Edit | Undo takes the start back. A long run is boonza md's."));
      }
      guides();
    }, where || [Math.max(10, innerWidth - 1120), 60]);

    function reportTable(r) {
      const t = el("table", { className: "mb-report" });
      const nm2 = a => a || a === 0 ? `${(a / 100).toFixed(1)} nm²` : "—";
      t.append(el("tr", {}, ...["leaflet", "lipids", "protein area", "lipid area", "total area", "area / lipid"].map(h => el("th", {}, h))));
      for (const leaf of r.leaflets) {
        const total = Object.values(leaf.lipids).reduce((a, b) => a + b, 0);
        t.append(el("tr", {}, el("td", {}, leaf.leaflet),
          el("td", {}, `${total}: ` + Object.entries(leaf.lipids).map(([n, c]) => `${c} ${n}`).join(", ")),
          el("td", {}, r.copies && leaf.protein_area ? nm2(leaf.protein_area) : "—"),
          el("td", {}, nm2(leaf.lipid_area)), el("td", {}, nm2(leaf.total_area)),
          el("td", {}, leaf.area_per_lipid ? `${leaf.area_per_lipid.toFixed(1)} Å²` : "—")));
      }
      const box = el("div", {}, leftOut(r.left_out), t, el("div", { className: "note" },
        `${r.model}, ${r.beads} beads in ${r.box.join(" × ")} nm; ${r.solvent.W} water beads, ${r.solvent.NA} Na⁺, ${r.solvent.CL} Cl⁻.`
        + (r.numbers ? " The lipids are the numbers asked for, and the box is what they cover."
           : r.copies ? " A leaflet the protein takes more of holds fewer lipids, in the shares asked for." : "")
        + (r.folder ? ` Written to ${r.folder}: boonza md ${r.folder}/topol.top --model ${mb.model.split(".")[0]}`
                      + (r.shape === "bilayer" || r.shape === "trilayer" ? " --barostat membrane" : "") + " runs it." : "")));
      return box;
    }
    // the membrane Run acts on: the current model if it was built here, else the last one built
    function builtModel() {
      const live = m => m && !m.closed && mb.made.includes(m.index);
      const now = app.currentModel();
      return live(now) ? now : state.models.filter(live).pop() || null;
    }
    async function run() {
      const m = builtModel();
      if (!m) return;
      const body = { m: m.index, nanoseconds: +mb.ns, temperature: +mb.T, pressure: mb.npt, path: true };
      try {
        // the whole of it is the job: the run, then loading what it left -- the corner's box
        // stays until the membrane is drawn as it is now
        const out = await app.busy(`running ${body.nanoseconds} ns of ${m.name}`, async () => {
          const ran = await app.job("api/membrane_run", body,
            f => { if (f > 0) app.message(`running ${m.name}: ${(f * body.nanoseconds).toFixed(2)} of ${body.nanoseconds} ns…`); });
          app.message(`${m.name}: the run is done, loading it…`);
          await app.reloadModel(m, false);
          return ran;
        });
        app.message(`${m.name}: ${out.nanoseconds} ns at ${out.temperature} K (${out.steps} steps of 20 fs), `
          + `E ${out.energy_before} → ${out.energy_after} kJ/mol, box ${out.box.join(" × ")} nm`
          + (out.folder ? `; ${out.folder} is written again as it is now, for boonza md to go on from` : ""));
        if (out.path) showPath(out.path, m);
      } catch (e) { app.message(e.message, true); }
    }
    // what is asked for as the panel stands: Build's request, and the plan's before it.
    // {error} when it cannot be built yet.
    function request() {
      const shares = pairs => Object.fromEntries(pairs.filter(p => p[1] > 0));
      const upper = shares(mb.upper), lower = mb.same ? null : shares(mb.lower);
      if (!Object.keys(upper).length || (lower && !Object.keys(lower).length)) {
        return { error: "a leaflet needs a lipid: find one in the list and add it" };
      }
      const m = mb.protein === "" ? null : state.models[+mb.protein];
      const body = { shape: mb.shape, model: mb.model, upper, lower, protein: m ? m.index : null,
                     frame: m && m === app.currentModel() ? state.frame : 0, copies: m ? Math.max(1, Math.round(+mb.copies || 1)) : 1,
                     distance: m && Math.round(+mb.copies || 1) > 1 ? +mb.distance || 0 : null, size: mb.x === "" ? null : [+mb.x, ...(mb.y === "" ? [] : [+mb.y])],
                     radius: +mb.radius, length: +mb.length, area_per_lipid: +mb.apl, water: +mb.water, salt: +mb.salt,
                     elastic: mb.elastic, elastic_kJ: +mb.ekJ || 700, elastic_nm: +mb.enm || 0.9, folder: mb.folder || null,
                     between: oil ? shares(mb.between) : null, separation: oil ? +mb.sep : null,
                     numbers: flat && mb.numbers };
      if (body.numbers && [upper, lower || {}].some(l => Object.values(l).some(n => n !== Math.round(n)))) {
        return { error: "numbers of lipids are whole: 120 POPC, not 7.5" };
      }
      if (oil && !Object.keys(body.between).length) {
        return { error: "a trilayer needs a neutral lipid between its leaflets: find one (TO is triolein) and add it between" };
      }
      return { body, m };
    }
    // What building it now would come to, under the fields: the size, and each leaflet's
    // protein area, lipid area and lipids.  Asked again at every change of a field and
    // whenever the protein is moved or turned, so it is read before Build is clicked.
    function showPlan() {
      const box = mb.planBox;
      if (!box) return;
      clearTimeout(mb.planTimer);
      mb.planTimer = setTimeout(async () => {
        if (!box.isConnected) return;  // the panel was closed, or drawn again with another box
        const asked = request();
        if (asked.error) { box.replaceChildren(el("div", { className: "note" }, asked.error)); return; }
        const ticket = mb.planTicket = (mb.planTicket || 0) + 1;
        try {
          const { plan } = await app.post("api/membrane_plan", asked.body);
          if (ticket !== mb.planTicket || !box.isConnected) return;  // a later change has asked since
          box.replaceChildren(planTable(plan));
          if (plan.numbers && plan.size) {  // the size the numbers come to: said above, and the guides' planes
            if (mb.sizeNote?.isConnected) mb.sizeNote.textContent = plan.size.map(v => v.toFixed(2)).join(" × ");
            if (state.membrane) { state.membrane.span = plan.size.map(v => 5 * v); app.rebuild(); }
          }
        } catch (e) {
          if (ticket === mb.planTicket && box.isConnected) box.replaceChildren(el("div", { className: "note err" }, e.message));
        }
      }, 200);
    }
    function planTable(p) {
      const t = el("table", { className: "mb-report" });
      const nm2 = a => a || a === 0 ? `${(a / 100).toFixed(1)} nm²` : "—";
      const names = p.shape === "vesicle" || p.shape === "tube" ? { upper: "outer", lower: "inner" } : {};
      t.append(el("tr", {}, ...["leaflet", "lipids", "protein area", "lipid area", "total area", "area / lipid"].map(h => el("th", {}, h))));
      for (const leaf of p.leaflets) {
        t.append(el("tr", {}, el("td", {}, names[leaf.leaflet] || leaf.leaflet),
          el("td", {}, `${p.exact ? "" : "≈ "}${leaf.number}: ` + Object.entries(leaf.lipids).map(([n, c]) => `${c} ${n}`).join(", ")),
          el("td", {}, leaf.protein_area ? nm2(leaf.protein_area) : "—"),
          el("td", {}, nm2(leaf.lipid_area)), el("td", {}, nm2(leaf.total_area)),
          el("td", {}, leaf.area_per_lipid ? `${leaf.area_per_lipid.toFixed(1)} Å²` : "—")));
      }
      const size = p.size ? `${p.size.map(v => v.toFixed(2)).join(" × ")} nm` : p.shape === "tube" ? `radius ${p.radius / 10} nm, ${p.length / 10} nm long` : `radius ${p.radius / 10} nm`;
      return el("div", {}, leftOut(p.left_out), el("div", { className: "mb-what", style: "margin-top:8px;width:auto" }, `Before building: ${size}`), t,
        el("div", { className: "note" }, p.exact
          ? "What Build will make of the fields as they are and the protein where it is now; it follows both."
          : "About what Build will make: on a curved membrane a lipid that would touch the protein is left out, which only placing them tells."));
    }
    // what of the protein's model the membrane is built without: said, since nothing else
    // says it and a holo structure would be run as an apo one
    function leftOut(list) {
      if (!list || !list.length) return "";
      const each = list.map(x => `${x.name} (${x.residues > 1 ? `${x.residues} residues` : `${x.atoms} atoms`})`).join(", ");
      return el("div", { className: "note mb-warn" },
        `Not coarse-grained, and left out of the membrane: ${each}. Only the protein is built; a bound lipid or a ligand is not in it.`);
    }
    async function build() {
      const asked = request();
      if (asked.error) { app.message(asked.error, true); return; }
      const { body, m } = asked;
      try {
        const out = await app.busy(`building the ${mb.shape}${m ? ` around ${m.name}` : ""}`, () => app.job("api/membrane", body));
        mb.report = out.report;
        mb.made.push(...out.added);
        state.membrane = null;  // the guides are about the protein where it was, not the box that was built
        await addModels(out);
        membranePanel();
        const n = out.report.leaflets.reduce((a, l) => a + Object.values(l.lipids).reduce((x, y) => x + y, 0), 0);
        app.message(`${state.models[out.added[0]].name}: ${n} lipids, ${out.report.beads} beads`);
      } catch (e) { app.message(e.message, true); }
    }
  }
  // View | Membrane Guides: the bilayer's planes and the sphere alone, for looking at where
  // a structure lies; the builder (below) has them too, for each shape it builds
  function guidesPanel() {
    panel("guides", "Membrane Guides", body => {
      const g = state.membrane || { d: 30, radius: null, span: null };
      const on = el("input", { type: "checkbox", checked: true });
      const d = el("input", { type: "range", min: 20, max: 45, step: 0.5, value: g.d });
      const shown = el("output", {}, `${(g.d / 10).toFixed(1)} nm`);
      const tied = el("input", { type: "checkbox", checked: g.radius == null,
                                 title: "the sphere inscribed between the planes, touching both" });
      const r = el("input", { type: "range", min: 2, max: 30, step: 0.5, value: g.radius ?? g.d / 2 });
      const note = el("div", { className: "note" }, "");
      const say = () => {
        const near = MEMBRANE_PRESETS.reduce((a, b) => Math.abs(b[0] - +d.value) < Math.abs(a[0] - +d.value) ? b : a);
        note.textContent = Math.abs(near[0] - +d.value) <= 1 ? near[1]
          : "the planes are the hydrophobic boundary, the midplane is z = 0 (what boonza's bilayer builder expects)";
      };
      const apply = () => {
        r.disabled = tied.checked;
        if (tied.checked) r.value = +d.value / 2;
        shown.textContent = `${(+d.value / 10).toFixed(1)} nm`;
        say();
        state.membrane = on.checked ? { d: +d.value, radius: tied.checked ? null : +r.value, span: null } : null;
        app.rebuild();
      };
      on.onchange = tied.onchange = apply;
      d.oninput = r.oninput = apply;
      apply();  // opening it shows them
      body.append(el("p", { className: "help" }, "Two planes about z = 0 and a sphere at the origin (0, 0, 0): where a bilayer "
        + "is, to see where a structure lies in x, y and z. Build | Membrane Builder has the guides of a vesicle and a tube, and sizes these to the membrane it will build."));
      body.append(row(el("label", {}, on, " show the guides")),
                  row(el("span", { className: "what" }, "Apart"), d, shown),
                  row(el("label", {}, tied, " sphere inscribed"), r),
                  note);
    }, [innerWidth - 700, innerHeight - 300]);
  }
  // Density maps (main.js: mapLayers): each one's level, and how its surface is drawn.
  // The slider runs faster at the top of a map that is all positive (a density: most of
  // its range is a few peaks, and the levels worth looking at are near the bottom).
  const fmtLevel = v => Math.abs(v) >= 1000 || (v !== 0 && Math.abs(v) < 0.01) ? v.toExponential(2) : String(+v.toPrecision(3));
  function mapsPanel() {
    panel("maps", "Density Maps", body => {
      const live = state.maps.filter(m => !m.closed);
      if (!live.length) {
        body.append(el("p", { className: "help" }, "No map is open. File | Open takes a .dx file (boonza sites writes "
          + "density.dx), an MRC or CCP4 map (.mrc, .map, .ccp4, gzipped or not), a Gaussian cube or an MTZ of map coefficients, and so does boonza view "
          + "on the command line, beside the structure."));
        return;
      }
      for (const m of live) {
        const span = m.max - m.min || 1, curved = m.min >= 0;
        const toLevel = t => m.min + span * (curved ? t ** 3 : t), toSlider = v => { const t = Math.min(1, Math.max(0, (v - m.min) / span)); return curved ? Math.cbrt(t) : t; };
        const on = el("input", { type: "checkbox", checked: m.shown });
        const slider = el("input", { type: "range", min: 0, max: 1, step: 0.001, value: toSlider(m.level), style: "width:100%;margin:0" });
        // how much of the map is at each value, over the slider and on its scale: the level is
        // where the tall heap of nothing much (solvent, bulk) has ended.  Dragged like the slider
        const BINS = 160;
        const hist = el("canvas", { width: 2 * BINS, height: 72, className: "map-hist",
                                    title: "how much of the map is at each value (the heights on a log scale); the line is the level — drag it" });
        const picture = () => {
          if (!m.values) return;
          m.hist = m.hist || histogram(m.values, BINS, toSlider);
          const g = hist.getContext("2d"), W = hist.width, H = hist.height, css = getComputedStyle(document.body);
          const top = Math.log1p(Math.max(...m.hist)) || 1;
          g.clearRect(0, 0, W, H);
          g.fillStyle = css.getPropertyValue("--muted") || "#888";
          m.hist.forEach((n, k) => { const h = n ? Math.max(1, (H - 2) * Math.log1p(n) / top) : 0; g.fillRect(k * W / BINS, H - h, W / BINS, h); });
          for (const [v, c] of [[m.level, css.getPropertyValue("--accent") || "#f0a23b"], ...(m.both ? [[-m.level, "#db3833"]] : [])]) {
            g.fillStyle = c;
            g.fillRect(Math.round(toSlider(v) * (W - 2)), 0, 2, H);
          }
        };
        const drag = e => {
          const box = hist.getBoundingClientRect();
          m.level = toLevel(Math.min(1, Math.max(0, (e.clientX - box.left) / box.width)));
          slider.value = toSlider(m.level); level.value = fmtLevel(m.level);
          apply();
        };
        hist.onpointerdown = e => { hist.setPointerCapture(e.pointerId); m.dragging = true; drag(e); };
        hist.onpointermove = e => { if (m.dragging && hist.hasPointerCapture(e.pointerId)) drag(e); };
        hist.onpointerup = hist.onpointercancel = () => { m.dragging = false; apply(); };
        const level = el("input", { type: "number", value: fmtLevel(m.level), step: "any", style: "width:76px" });
        const style = el("select");
        for (const [v, l] of [["surface", "surface"], ["mesh", "mesh"]]) style.add(new Option(l, v, false, v === m.style));
        const color = el("input", { type: "color", value: m.color });
        const colorBy = el("select", { title: "by density: from the level (blue) to the highest the map gets inside what is drawn (red) — "
          + "where a ligand was most" });
        const ofResult = m.of !== null && state.models[m.of]?.sites;  // a Binding Sites result's density
        for (const [v, l] of [["density", "by density (hot spots)"], ["one", "one colour"], ...(ofResult ? [["sites", "by binding site"]] : [])]) {
          colorBy.add(new Option(l, v, false, v === m.colorBy));
        }
        const alpha = el("input", { type: "range", min: 0.1, max: 1, step: 0.05, value: m.alpha, style: "width:90px" });
        const both = el("input", { type: "checkbox", checked: m.both });
        const note = el("p", { className: "help" });
        const say = () => {
          // a map in σ already (an MTZ's, of its whole cell) is not measured again in the part held
          const sigma = m.unit ? `in ${m.unit} of the unit cell's density` : m.sigma ? `${((m.level - m.mean) / m.sigma).toFixed(1)} σ over the mean` : "";
          note.textContent = `${m.counts.join(" × ")} points, values ${fmtLevel(m.min)} to ${fmtLevel(m.max)}`
            + ` · level ${fmtLevel(m.level)}${sigma ? ` (${sigma})` : ""}`
            + (m.shown && m.drawn ? ` · ${m.drawn.triangles} triangles${m.drawn.triangles ? "" : ": nothing reaches this level"}` : "")
            + (m.shown && m.drawn?.step > 1 ? ` (every ${m.drawn.step} points while the level moves)` : "")
            + (m.colorBy === "density" && m.drawn?.range && m.drawn.triangles
              ? ` · blue ${fmtLevel(m.drawn.range[0])} to red ${fmtLevel(m.drawn.range[1])}, the highest inside what is drawn` : "")
            + (m.colorBy === "sites" ? " · a colour for each site; grey is no site's" : "");
        };
        const apply = () => { alpha.disabled = m.style === "mesh"; color.disabled = m.colorBy !== "one"; app.redrawMaps(); say(); picture(); };
        on.onchange = () => { m.shown = on.checked; apply(); };
        slider.oninput = () => { m.dragging = true; m.level = toLevel(+slider.value); level.value = fmtLevel(m.level); apply(); };
        slider.onchange = () => { m.dragging = false; apply(); };  // let go: the whole grid
        level.onchange = () => {
          if (!Number.isFinite(+level.value) || level.value === "") { level.value = fmtLevel(m.level); return; }
          m.level = +level.value; slider.value = toSlider(m.level); apply();
        };
        style.onchange = () => { m.style = style.value; apply(); };
        color.oninput = () => { m.color = color.value; apply(); };
        colorBy.onchange = () => { m.colorBy = colorBy.value; apply(); };
        alpha.oninput = () => { m.alpha = +alpha.value; apply(); };
        both.onchange = () => { m.both = both.checked; apply(); };
        const close = button("✕", async () => {
          try { await app.post("api/map_close", { i: m.index }); } catch (e) { /* closed here all the same */ }
          m.closed = true; m.values = m.drawn = null;
          app.rebuild();
          mapsPanel();
        });
        close.title = "close this map";
        body.append(row(el("label", { style: "flex:1" }, on, ` ${m.name}`), close),
                    row(el("span", { className: "what" }, "level"), el("div", { style: "flex:1;min-width:150px" }, hist, slider), level),
                    row(el("span", { className: "what" }, "drawn as"), style, el("span", {}, "opacity"), alpha),
                    row(el("span", { className: "what" }, "colour"), colorBy, color));
        if (m.min < 0 && m.max > 0) body.append(row(el("label", {}, both, " and at minus the level, in red")));
        body.append(note);
        alpha.disabled = m.style === "mesh"; color.disabled = m.colorBy !== "one";
        say(); picture();
      }
    });
  }
  function fogPanel() {
    panel("fog", "Fog", body => {
      const f = app.renderer.fog;
      const on = el("input", { type: "checkbox", checked: f.on });
      const start = el("input", { type: "range", min: 0, max: 1, step: 0.01, value: f.start });
      const strength = el("input", { type: "range", min: 0, max: 1, step: 0.01, value: f.strength });
      const apply = () => { f.on = on.checked; f.start = +start.value; f.strength = +strength.value; app.draw(); $("vt-fog").classList.toggle("on", f.on); };
      on.onchange = start.oninput = strength.oninput = apply;
      body.append(row(el("label", {}, on, " depth cue")), row(el("span", { className: "what" }, "Start"), start),
                  row(el("span", { className: "what" }, "Strength"), strength));
    }, [innerWidth - 700, innerHeight - 230]);
  }
  // Clipping, as ChimeraX's Side View has it: the scene seen from the side -- the eye
  // on the left looking right, turning as the view turns -- with the two planes as
  // upright lines to drag.  Between them is what is drawn; drag there to move both.
  // Atoms can be left out of clipping (a ligand kept whole in a slab through its pocket)
  function zclipPanel() {
    panel("zclip", "Clipping", (body, p) => {
      const cam = app.camera, W = 320, H = 200, X0 = 30, X1 = W - 8;
      const cv = el("canvas", { className: "sideview", title: "the scene from the side, the eye on the left: drag a line to "
        + "move that plane, between the lines to move both; double-click: no clipping" });
      cv.style.width = `${W}px`; cv.style.height = `${H}px`;
      const info = el("p", { className: "help" }), kept = el("span", { className: "what", style: "width:auto" });
      // the atoms drawn (a sample of them), found again only when the scene is built again
      let sample = null, scene = null;
      const atoms = () => {
        if (scene === app.renderer.drawn && sample) return sample;
        scene = app.renderer.drawn; sample = [];
        const models = app.shownModels(), total = models.reduce((k, m) => k + m.topo.natoms, 0);
        const every = Math.max(1, Math.ceil(total / 12000));
        for (const m of models) {
          const R = m.topo.residues, A = m.topo.atoms, ids = [];
          for (let a = 0; a < m.topo.natoms; a++) {
            const r = A.residue[a], lig = A.class[a] === 1;
            const on = m.drawn?.[a] || (R.trace[r] === a && m.state.ribbon[r]);
            if (on && (lig || m.state.noclip[a] || a % every === 0)) ids.push(a);
          }
          sample.push([m, ids]);
        }
        return sample;
      };
      const depth = () => cam.radius * 1.5;                    // the scene's, each side of the center
      const scale = () => (X1 - X0) / (2 * depth());            // pixels per A
      const xOf = d => (X0 + X1) / 2 + d * scale();             // d: A behind the center
      const planes = () => [xOf(-cam.zclip[0] * depth()), xOf(cam.zclip[1] * depth())];
      const side = () => {
        const dpr = window.devicePixelRatio || 1;
        if (cv.width !== W * dpr) { cv.width = W * dpr; cv.height = H * dpr; }
        const g = cv.getContext("2d"), css = getComputedStyle(document.body);
        const color = k => css.getPropertyValue(k).trim();
        g.setTransform(dpr, 0, 0, dpr, 0, 0);
        g.clearRect(0, 0, W, H);
        const sc = scale(), [xf, xb] = planes(), r = cam.rot, c = cam.center;
        // what the planes cut away, shaded
        g.fillStyle = color("--line"); g.globalAlpha = 0.45;
        g.fillRect(X0, 0, Math.max(xf - X0, 0), H); g.fillRect(xb, 0, Math.max(X1 - xb, 0), H);
        g.globalAlpha = 1;
        // the eye and what it sees: level lines (orthographic) or a cone
        const hh = cam.halfHeight() * sc, xe = xOf(-cam.distance);
        g.strokeStyle = color("--muted"); g.lineWidth = 1; g.setLineDash([3, 3]);
        g.beginPath();
        for (const sgn of [-1, 1]) {
          if (cam.ortho) { g.moveTo(14, H / 2 + sgn * hh); g.lineTo(X1, H / 2 + sgn * hh); }
          else { const k = Math.tan(cam.fov / 2) * sgn; g.moveTo(Math.max(xe, 14), H / 2 + k * (Math.max(xe, 14) - xe)); g.lineTo(X1, H / 2 + k * (X1 - xe)); }
        }
        g.stroke(); g.setLineDash([]);
        g.fillStyle = color("--muted");
        g.beginPath(); g.moveTo(4, H / 2 - 6); g.lineTo(15, H / 2); g.lineTo(4, H / 2 + 6); g.closePath(); g.fill();
        // the atoms: depth across, the view's up upward
        const text = color("--text"), accent = color("--accent");
        for (const [m, ids] of atoms()) {
          const pos = m.pos, cls = m.topo.atoms.class, nc = m.state.noclip;
          for (const a of ids) {
            const px = pos[3 * a] - c[0], py = pos[3 * a + 1] - c[1], pz = pos[3 * a + 2] - c[2];
            const x = xOf(-(r[6] * px + r[7] * py + r[8] * pz)), y = H / 2 - (r[3] * px + r[4] * py + r[5] * pz) * sc;
            if (x < X0 - 2 || x > X1 + 2) continue;
            const lig = cls[a] === 1, out = !nc[a] && (x < xf || x > xb);
            g.globalAlpha = out ? 0.22 : lig || nc[a] ? 1 : 0.6;
            g.fillStyle = nc[a] ? accent : lig ? "#3fbf5f" : text;
            const w = lig || nc[a] ? 2.6 : 1.4;
            g.fillRect(x - w / 2, y - w / 2, w, w);
          }
        }
        g.globalAlpha = 1;
        // the planes
        g.strokeStyle = accent; g.fillStyle = accent; g.lineWidth = 2;
        for (const x of [xf, xb]) {
          g.beginPath(); g.moveTo(x, 0); g.lineTo(x, H); g.stroke();
          g.fillRect(x - 4, H / 2 - 9, 8, 18);
        }
        const f = -cam.zclip[0] * depth(), bk = cam.zclip[1] * depth(), sign = v => `${v < 0 ? "−" : "+"}${Math.abs(v).toFixed(1)}`;
        info.textContent = cam.zclip[0] >= 1 && cam.zclip[1] >= 1 ? "Nothing is clipped. Drag a line inward: the left one is the front plane (toward you), the right one the back."
          : `front ${sign(f)} Å · back ${sign(bk)} Å from the view's center · slab ${(bk - f).toFixed(1)} Å`;
        $("vt-clip").classList.toggle("on", cam.zclip[0] < 1 || cam.zclip[1] < 1);
      };
      // dragging: a plane, or (between them) both
      let drag = null;
      const at = e => e.clientX - cv.getBoundingClientRect().left;
      const hit = x => {
        const [xf, xb] = planes();
        if (x <= xf + 7 && x - xf <= (xb - xf) / 2) return "front";
        return x >= xb - 7 ? "back" : "both";
      };
      cv.onpointerdown = e => { drag = { what: hit(at(e)), x: at(e), clip: cam.zclip.slice() }; cv.setPointerCapture(e.pointerId); move(e); };
      const move = e => {
        if (!drag) { cv.style.cursor = hit(at(e)) === "both" ? "grab" : "ew-resize"; return; }
        const d = (at(e) - drag.x) / scale() / depth();  // how far, as a fraction of the depth
        let [fr, bk] = drag.clip;
        if (drag.what === "front") fr = (at(e) < X0 + 3 ? 1 : fr - d);
        else if (drag.what === "back") bk = (at(e) > X1 - 3 ? 1 : bk + d);
        else { const lo = Math.max(-1 - bk, fr - 1), hi = Math.min(1 - bk, fr + 1), t = Math.min(Math.max(d, lo), hi); fr -= t; bk += t; }
        cam.setClip(fr, bk);
        app.draw();
      };
      cv.onpointermove = move;
      cv.onpointerup = cv.onpointercancel = () => { drag = null; };
      const reset = () => { cam.setClip(1, 1); app.draw(); };
      cv.ondblclick = reset;
      // what the planes leave whole
      const count = n => { kept.textContent = n ? `${n} atom${n === 1 ? "" : "s"} never clipped` : "everything is clipped"; };
      const never = (pairs, what) => {
        if (!pairs.length) { app.message(`${what}: nothing to leave out of clipping`, true); return; }
        count(app.setNoClip(pairs));
        app.message(`${what}: drawn whole whatever the planes cut (the orange points in the side view)`);
      };
      const ligands = () => app.shownModels().map(m => [m, app.range(m.topo.natoms).filter(a => m.topo.atoms.class[a] === 1)]).filter(([, ids]) => ids.length);
      // a residue kept or cut whole by where its centre is (the default), or each atom cut
      // where a plane crosses it
      const whole = el("input", { type: "checkbox", checked: app.renderer.byResidue });
      whole.onchange = () => { app.renderer.byResidue = whole.checked; app.draw(); };
      body.append(cv, info,
        row(el("label", { title: "off: each atom cut where a plane crosses it" }, whole, " clip whole residues")),
        row(button("No Clipping", reset), button("Slab on Selection", () => {
          // the planes around the selected atoms, 4 A clear of them each side
          const sel = app.selection();
          if (!sel.length) { app.message("select the atoms the slab is to hold", true); return; }
          let lo = Infinity, hi = -Infinity;
          const r = cam.rot, c = cam.center;
          for (const [m, ids] of sel) for (const a of ids) {
            const d = -(r[6] * (m.pos[3 * a] - c[0]) + r[7] * (m.pos[3 * a + 1] - c[1]) + r[8] * (m.pos[3 * a + 2] - c[2]));
            lo = Math.min(lo, d); hi = Math.max(hi, d);
          }
          cam.setClip(-(lo - 4) / depth(), (hi + 4) / depth());
          app.draw();
        })),
        row(el("span", { className: "what" }, "Never clip"), button("Selection", () => never(app.selection(), "the selection")),
            button("Ligands", () => never(ligands(), "the ligands")), button("Clip Everything", () => count(app.setNoClip()))),
        row(kept));
      count(app.live().reduce((k, m) => k + (m.state ? m.state.noclip.reduce((x, y) => x + y, 0) : 0), 0));
      p.side = side;
      side();
    }, [innerWidth - 700, innerHeight - 420]);
  }
  app.onDraw = () => { if (panels.zclip?.isConnected) panels.zclip.side(); };

  // boonza on the models: fetch a PDB entry, superpose one model on another
  function fetchPanel() {
    panel("fetch", "Fetch from PDB", body => {
      const input = el("input", { placeholder: "PDB ID, e.g. 1IRK", size: 12, spellcheck: false });
      const go = button("Fetch", async () => {
        const id = input.value.trim();
        if (!id) return;
        try {
          const out = await app.busy(`downloading ${id.toUpperCase()} from RCSB`, () => app.post("api/fetch", { id }));
          await addModels(out);
          panels.fetch?.remove(); delete panels.fetch;
          app.message(`${id.toUpperCase()}: opened (saved as ${id.toUpperCase()}.cif where boonza view runs)`);
        } catch (e) { app.message(e.message, true); }
      }, "blue");
      input.onkeydown = e => { if (e.key === "Enter") go.click(); };
      body.append(row(input, go));
      body.append(el("p", { className: "help" }, "mmCIF from files.rcsb.org, kept in the folder boonza view was started in."));
      setTimeout(() => input.focus(), 0);
    }, [innerWidth / 2 - 160, 80]);
  }

  // superpose one model on another: on all of each, or on chains, residue ranges and
  // atoms chosen for each side (or any selection), by sequence, structure or atom for atom
  const ALIGN_METHODS = [["matchmaker", "Sequence alignment (matchmaker, whole chains)"],
                         ["superpose", "Fit matched residues (paired by sequence)"],
                         ["pair", "Fit atom for atom (in order)"],
                         ["cealign", "Structure only (CE, remote homologs)"]];
  const ALIGN_ATOMS = [["ca", "alpha carbons"], ["backbone", "backbone"], ["heavy", "all heavy atoms"]];
  async function alignPanel(mobileIndex = null) {
    const models = app.live();
    if (models.length < 2) { app.message("superposing needs two models: open another", true); return; }
    await Promise.all(models.map(m => app.load(m)));
    panel("align", "Superpose", body => {
      const mob = mobileIndex ?? app.currentModel().index;
      // onto: a shown model with chains of the same kind (protein onto protein), else any other
      const kinds = m => new Set(m.topo.residues.kind.filter(k => k));
      const same = m => [...kinds(m)].some(k => kinds(state.models[mob]).has(k));
      const others = models.filter(m => m.index !== mob);
      const other = others.find(m => m.shown && same(m)) || others.find(same) || others.find(m => m.shown) || others[0];
      const side = (chosen, label) => {
        const model = el("select");
        for (const m of models) model.add(new Option(`${m.index + 1}  ${m.name}`, m.index, false, m.index === chosen));
        const chain = el("select");
        const residues = el("input", { placeholder: "all, or 10-120 150-160", spellcheck: false, style: "width:150px" });
        const sel = el("input", { placeholder: "or any selection (replaces the rest)", spellcheck: false, style: "width:290px" });
        const count = el("span", { className: "what", style: "width:auto" });
        const chains = () => {
          const m = state.models[+model.value], C = m.topo.chains;
          chain.innerHTML = "";
          chain.add(new Option("all chains", ""));
          for (const c of [...new Set(C.name.map((n, k) => n || C.segid[k]).filter(Boolean))]) chain.add(new Option(`chain ${c}`, c));
        };
        chains();
        model.onchange = () => { chains(); refresh(); };
        chain.onchange = residues.oninput = sel.oninput = () => refresh();
        body.append(el("h4", {}, label), row(model, chain), row(el("span", { className: "what" }, "residues"), residues),
                    row(sel), row(count));
        return { model, chain, residues, sel, count };
      };
      const a = side(mob, "Move"), b = side(other.index, "Onto");
      const method = el("select"), atoms = el("select");
      for (const [v, l] of ALIGN_METHODS) method.add(new Option(l, v));
      for (const [v, l] of ALIGN_ATOMS) atoms.add(new Option(l, v));
      method.onchange = atoms.onchange = () => refresh();
      body.append(el("h4", {}, "How"), row(el("span", { className: "what" }, "method"), method),
                  row(el("span", { className: "what" }, "atoms"), atoms));
      // the selection a side's choices make
      const selection = (s, kind) => {
        if (s.sel.value.trim()) return s.sel.value.trim();
        const m = state.models[+s.model.value], parts = [];
        if (s.chain.value) parts.push(`chain ${s.chain.value}`);
        const ranges = s.residues.value.trim().split(/[\s,]+/).filter(Boolean).map(r => r.replace(/^(-?\d+)-(-?\d+)$/, "$1 to $2"));
        if (ranges.length) parts.push(`resid ${ranges.join(" ")}`);
        if (kind !== "cealign") {
          const at = atoms.value;
          // a backbone found from bonds: the atoms of it that stand where alpha carbons would
          const own = at === "heavy" ? null : alphaLike(m);
          parts.push(own ? `(${own})` : at === "heavy" ? "not hydrogen" : at === "backbone" ? (m.topo.cg ? "name BB" : "backbone")
            : m.topo.cg ? "name BB GC" : "name CA");
        }
        return parts.join(" and ");
      };
      // neither a sequence nor residues to pair in a backbone found from bonds
      const bare = () => [a, b].some(s => alphaLike(state.models[+s.model.value]));
      const restricted = s => !!(s.sel.value.trim() || s.residues.value.trim());
      // matchmaker takes whole chains: a residue range or a selection fits matched residues instead
      const how = () => {
        const kind = method.value === "matchmaker" && (restricted(a) || restricted(b)) ? "superpose" : method.value;
        if (!bare() || kind === "pair" || kind === "cealign") return kind;
        // as many atoms on each side: in order; else the structures are compared (CE)
        return a.n != null && a.n === b.n ? "pair" : "cealign";
      };
      let ticket = 0;
      async function refresh() {
        const t0 = ++ticket, kind = how();
        atoms.disabled = kind === "matchmaker" || kind === "cealign";
        for (const s of [a, b]) {
          if (kind === "matchmaker") { s.count.textContent = s.chain.value ? `chain ${s.chain.value}` : "every chain tried"; continue; }
          const q = selection(s, bare() ? "pair" : kind);
          try {
            const ids = await app.selectIds(state.models[+s.model.value], q || "all");
            if (t0 !== ticket) return;
            s.n = ids.length;
            const own = alphaLike(state.models[+s.model.value]) && q.includes("index ");
            const what = own ? "atoms of the backbone found from its bonds, where alpha carbons would be" : q || "all";
            s.count.textContent = `${ids.length} atoms: ${what.length > 90 ? what.slice(0, 90) + "…" : what}`;
          } catch (e) { if (t0 === ticket) { s.n = null; s.count.textContent = e.message; } }
        }
      }
      const go = button("Superpose", async () => {
        const m = state.models[+a.model.value], r = state.models[+b.model.value];
        if (m === r) { app.message("pick two different models", true); return; }
        const kind = how();
        const req = { m: m.index, ref: r.index, method: kind, ref_frame: app.frameOf(r) };
        if (kind === "matchmaker") Object.assign(req, { chain: a.chain.value || null, ref_chain: b.chain.value || null });
        else Object.assign(req, { sel: selection(a, kind) || null, ref_sel: selection(b, kind) || null });
        try {
          const out = await app.busy("superposing", () => app.post("api/align", req));
          m.shown = r.shown = true;
          await app.reloadModel(m, false);
          await app.show([m, r]);
          app.centerView();
          const id = out.identity != null ? `, sequence identity ${(100 * out.identity).toFixed(0)}%` : "";
          const all = out.full_rmsd != null ? ` (all ${out.paired} pairs: ${out.full_rmsd} Å)` : "";
          const swap = kind === method.value ? "" : bare() ? " (a backbone found from its bonds has no sequence: "
            + (kind === "pair" ? "atom for atom, in order)" : "by structure)") : " (residues chosen: fitted matched residues)";
          app.message(`${m.name} onto ${r.name}${out.chain ? ` (its chain ${out.chain}, the best fit of its chains)` : ""} by ${out.method}${swap}: RMSD ${out.rmsd} Å over ${out.pairs} atom pairs${all}${id}. Undo puts it back.`);
        } catch (e) { app.message(e.message, true); }
      }, "blue");
      body.append(row(go));
      body.append(el("p", { className: "help" }, "Residues: numbers and ranges (10-120 150-160). Fit matched residues "
        + "pairs one atom a residue by aligning the two sequences and drops the pairs far apart; atom for atom pairs "
        + "the two selections in order, as many on each side. The moving model's coordinates change: "
        + "Edit | Undo restores them, File | Save Model keeps them."));
      refresh();
    }, [innerWidth / 2 - 220, 70]);
  }

  async function addModels(out, look = true) {
    const empty = !app.shownModels().length;
    for (const info of out.models.slice(state.models.length)) state.models.push(app.newModel(info, state.models.length));
    const first = state.models[out.added[0]];
    state.current = first.index;
    await app.show([first]);
    if (empty) app.resetView();
    else if (look) app.centerView();
  }

  // open and save: paths on the server (where the files are)
  function pathPanel(id, title, value, run) {
    return panel(id, title, body => {
      const input = el("input", { value, style: "width:360px", spellcheck: false,
                                  placeholder: id === "open" ? "a path, or a PDB ID (e.g. 1IRK)" : "" });
      const go = button(title.split(" ")[0], () => run(input.value.trim()), "blue");
      input.onkeydown = e => { if (e.key === "Enter") go.click(); };
      body.append(row(input, go));
      body.append(el("p", { className: "help" }, "A path on the machine boonza view runs on: a structure, a saved session (.bview), "
        + "or a folder of boonza modes, triage or cavity; or a PDB ID (e.g. 1IRK), downloaded from RCSB."));
      setTimeout(() => input.focus(), 0);
    }, [innerWidth / 2 - 220, 80]);
  }
  function openPanel() {
    const p = pathPanel("open", "Open File", "", async path => { if (await openPath(path)) panels.open?.remove(); });
    p.querySelector(".body").append(row(button("Browse this computer…", browse)),
      el("p", { className: "help" }, "Or drop files anywhere on the window."));
  }
  function savePanel() {
    const m = actingModel();
    if (!m) return;
    const base = (m.topo?.path || m.name).replace(/(\.[A-Za-z0-9]+)?(\.gz|\.bz2)?$/, "_edited$1");
    pathPanel("save", "Save Model", base, async p => { if (await savePath(p)) panels.save?.remove(); });
  }
  function saveSessionPanel() {
    const base = (state.title || "session").replace(/[\s:+]+/g, "_").replace(/\.[A-Za-z0-9]+$/, "");
    pathPanel("session", "Save Session", `${base}.bview`, async p => {
      try {
        const out = await app.busy("saving the session", () => app.post("api/save_session", { path: p, page: app.pageState() }));
        app.message(`saved the session: ${out.path} (open it with boonza view, or File | Open)`);
        panels.session?.remove(); delete panels.session;
      } catch (e) { app.message(e.message, true); }
    });
  }
  async function openPath(path) {
    try {
      const id = /^[0-9][A-Za-z0-9]{3}$/.test(path);  // a PDB ID, unless a file is named so
      const out = id ? await app.busy(`opening ${path.toUpperCase()} (from RCSB unless it is a file here)`,
                                      () => app.post("api/open", { path }))
                     : await app.post("api/open", { path });
      const maps = await app.addMaps(out.maps);
      if (out.added.length) await addModels(out);
      else if (maps.length) {  // a map adds no model: it is drawn over what is here
        const alone = !app.shownModels().length;
        app.rebuild();
        if (alone) app.resetView();
      }
      if (maps.length) mapsPanel();
      if (path.endsWith(".bview") && out.page) await app.restorePage(out.page);
      app.message(maps.length && !out.added.length
        ? `opened ${path}: a density map, drawn at ${fmtLevel(maps[0].level)} (its level is in Window | Density Maps)`
        : `opened ${path}: ${out.added.length} model(s)`);
      return true;
    } catch (e) { app.message(e.message, true); return false; }
  }
  // A structure assembled from parts -- every pose of a docking run on one protein,
  // say -- can record where each part came from, as a `source` atom property.  This
  // opens that file: the whole complex the clicked molecule is a piece of.  It comes
  // from its own run in its own frame, so it is put onto the model it came from.
  //: which part Open Source of… acts on: the selected residue, else the one clicked
  function sourceTarget(c) {
    const R = c.m.topo.residues, of = c.m.topo.atoms.residue;
    const named = k => `${R.name[of[k]]}${R.resid[of[k]]}`;
    for (const [model, ids] of app.selection()) {
      if (model !== c.m || !ids.length) continue;
      const res = new Set();
      for (const k of ids) res.add(of[k]);
      if (res.size === 1) return { a: ids[0], name: named(ids[0]) };
      return { a: null, name: `${res.size} selected residues` };
    }
    return { a: c.a, name: c.molName };
  }

  const SOURCE_FRAME = { initial: "First Frame", last: "Last Frame" };
  async function openSource(m, a, frame = null) {
    if (a === null || a === undefined) {
      app.message("select one residue, or right-click the one you want", true);
      return;
    }
    let path;
    try {
      path = (await app.getJSON(`api/atom?m=${m.index}&a=${a}`)).properties?.source;
    } catch (e) { app.message(e.message, true); return; }
    if (!path) { app.message("this atom records no source structure", true); return; }
    if (frame) {  // RUN_pose.mae -> RUN_last.mae
      const at = path.lastIndexOf("_pose.");
      if (at < path.lastIndexOf("/")) { app.message("this part has only the one frame", true); return; }
      path = `${path.slice(0, at)}_${frame}.${path.slice(at + 6)}`;
    }
    // the same file asked for twice is the model already open, not a second copy:
    // opening one a click piles up superposed copies of the same structure
    const name = path.split("/").pop();
    let opened = state.models.find(x => !x.closed && x !== m && x.name === name);
    if (opened) {
      app.message(`${name} is already open`);
    } else {
      const before = state.models.length;
      if (!await openPath(path)) return;
      opened = state.models[before];
      try {
        const out = await app.post("api/align", { m: opened.index, ref: m.index, method: "matchmaker", ref_frame: app.frameOf(m) });
        await app.reloadModel(opened, false);
        app.message(`${name} onto ${m.name}: RMSD ${out.rmsd} Å over ${out.pairs} atom pairs`
          + (frame ? ` \u00b7 the run's ${SOURCE_FRAME[frame].toLowerCase()}` : " \u00b7 the frame its pose was taken from"));  // fmt: skip
      } catch (e) {  // it is open either way, in its own frame
        app.message(`${name} is open, but not superposed: ${e.message}`, true);
      }
    }
    // The complex alone.  solo would hide only the other files opened here and leave
    // the model they came from drawn -- but that model has a protein of its own, and
    // two proteins superposed, two cofactors, and this ligand lost among a thousand
    // others is not a structure anybody can read.  The cloud comes back from its box
    // in the model list.
    for (const x of app.live()) x.shown = x === opened;
    await app.show([opened]);
    app.centerView();
    app.message(`${opened.name} alone \u00b7 tick ${m.name} in the list to bring it back`);
  }
  async function savePath(path) {
    const m = actingModel();
    if (!m) return false;
    try {
      const out = await app.post("api/save", { m: m.index, path });
      app.message(out.warning ? `saved ${out.path} · ${out.warning}` : `saved ${out.path}`, !!out.warning);
      return true;
    }
    catch (e) { app.message(e.message, true); return false; }
  }
  async function closeModel(which = null) {
    const m = which || app.currentModel();
    if (!m || m.closed) return;
    try {
      await app.post("api/close", { m: m.index });
      m.closed = true; m.shown = false;
      for (const map of state.maps) if (map.of === m.index) { map.closed = true; map.values = map.drawn = null; }  // a result's density
      state.meters = state.meters.filter(x => x.model !== m);
      const rest = app.live();
      app.setColorBy(null);  // one model left keeps its own colors
      if (rest.length) {
        state.current = rest[0].index;
        if (!app.shownModels().length) await app.show([rest[0]]);
      }
      app.rebuild(); app.onModels(); app.onSelection();
      app.message(`closed ${m.name}`);
      if (!rest.length) app.onEmpty();
    } catch (e) { app.message(e.message, true); }
  }

  theme(localStorage.getItem("boonza.theme") || "dark");  // black by default
  setHydrogens(state.hydrogens);
  $("seqbar").hidden = localStorage.getItem("boonza.sequence") === "0";
  const onModels = app.onModels;
  app.onModels = () => { onModels(); paintSequence(); };
}

// --- the trackball: turn the view by dragging a ball, without a mouse's middle button --------

function trackball(app) {
  const svg = $("ball"), box = $("trackball");
  const R = 38, RING = 48;  // the ball and the ring around it, in the 100 x 100 viewBox
  let translate = false;
  // the ball's great circles turn with the view; the ring around it turns about z
  function paint() {
    if (box.hidden) return;
    const r = app.camera.rot, lines = [];
    for (const axis of [0, 1, 2]) {
      const pts = [];
      for (let k = 0; k <= 48; k++) {
        const t = 2 * Math.PI * k / 48;
        const u = axis === 0 ? [0, Math.cos(t), Math.sin(t)] : axis === 1 ? [Math.cos(t), 0, Math.sin(t)] : [Math.cos(t), Math.sin(t), 0];
        const v = [0, 1, 2].map(i => r[3 * i] * u[0] + r[3 * i + 1] * u[1] + r[3 * i + 2] * u[2]);
        pts.push([50 + (R - 1) * v[0], 50 - (R - 1) * v[1], v[2]]);
      }
      for (let k = 0; k < pts.length - 1; k++) {
        const front = pts[k][2] + pts[k + 1][2] > 0;
        lines.push(`<line x1="${pts[k][0].toFixed(1)}" y1="${pts[k][1].toFixed(1)}" x2="${pts[k + 1][0].toFixed(1)}" y2="${pts[k + 1][1].toFixed(1)}" `
          + `style="stroke: var(${front ? "--accent" : "--muted"})" stroke-width="${front ? 1.8 : 0.9}" opacity="${front ? 1 : 0.45}"/>`);
      }
    }
    svg.innerHTML = `<defs><radialGradient id="ball-shade" cx="38%" cy="32%" r="70%">
        <stop offset="0" style="stop-color: var(--hover)"/><stop offset="1" style="stop-color: var(--field)"/></radialGradient></defs>
      <circle cx="50" cy="50" r="${(R + RING) / 2}" fill="none" style="stroke: var(--line)" stroke-width="${RING - R}" opacity="0.7"/>
      <circle cx="50" cy="50" r="${R}" fill="url(#ball-shade)" style="stroke: var(--line)"/>${lines.join("")}`;
  }
  const draw = app.draw;
  app.draw = () => { draw(); paint(); };
  new MutationObserver(paint).observe(box, { attributes: true, attributeFilter: ["hidden"] });
  paint();

  // a point relative to the ball's centre, in ball radii, y up
  function where(e) {
    const b = svg.getBoundingClientRect(), px = Math.min(b.width, b.height) / 100 * R;
    return [(e.clientX - b.left - b.width / 2) / px, -(e.clientY - b.top - b.height / 2) / px];
  }
  // on the ball's front half (outside it: on its rim)
  function onBall([x, y]) {
    const d = Math.hypot(x, y);
    return d < 1 ? [x, y, Math.sqrt(1 - d * d)] : [x / d, y / d, 0];
  }

  $("ball-mode").onclick = () => {
    translate = !translate;
    $("ball-mode").textContent = translate ? "✥" : "⟳";
    $("ball-mode").classList.toggle("on", translate);
  };
  let drag = null;
  svg.addEventListener("contextmenu", e => e.preventDefault());
  svg.addEventListener("pointerdown", e => {
    if (e.button !== 0) return;
    app.stopFlight();
    const p = where(e);
    drag = { x: e.clientX, y: e.clientY, p, z: Math.hypot(...p) > 1, alt: e.altKey, ctrl: e.ctrlKey || e.metaKey };
    if (drag.alt && !app.beginMove()) drag.alt = false;
    svg.setPointerCapture(e.pointerId);
    e.preventDefault();
  });
  svg.addEventListener("pointermove", e => {
    if (!drag) { svg.style.cursor = Math.hypot(...where(e)) > 1 ? "alias" : ""; return; }
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    const p0 = drag.p, p1 = where(e);
    drag.x = e.clientX; drag.y = e.clientY; drag.p = p1;
    if (drag.ctrl) { app.camera.zoom(Math.exp(dy * 0.01)); app.draw(); return; }
    if (translate) {
      if (drag.alt) app.translateSelected(dx * 3, dy * 3);
      else {
        const s = 2 * app.camera.distance * Math.tan(app.camera.fov / 2) / 300;
        app.camera.pan(dx * s, -dy * s); app.draw();
      }
      return;
    }
    let turn;
    if (drag.z) {  // the ring: the angle swept about the ball's centre
      turn = [0, 0, 1, Math.atan2(p1[1], p1[0]) - Math.atan2(p0[1], p0[0])];
    } else {       // the ball: the point grabbed stays under the pointer
      const a = onBall(p0), b = onBall(p1);
      const c = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
      turn = [...c, Math.atan2(Math.hypot(...c), a[0] * b[0] + a[1] * b[1] + a[2] * b[2])];
    }
    if (drag.alt) app.rotateSelected(...turn);
    else { app.camera.rotate(...turn); app.draw(); }
  });
  const end = () => {
    if (drag?.alt) app.endMove();
    drag = null;
  };
  svg.addEventListener("pointerup", end);
  svg.addEventListener("pointercancel", end);
  box.addEventListener("wheel", e => { e.preventDefault(); app.camera.zoom(Math.exp(e.deltaY * 0.0015)); app.draw(); }, { passive: false });
}
