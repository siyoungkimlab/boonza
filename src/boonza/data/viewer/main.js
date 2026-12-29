// The page's core: the models (each a structure, pose or set of spheres the server
// holds), each drawn by its representations, the scene, picking, moving atoms, and
// frames.  mouse.js binds the mouse; ui.js builds the menus, side bar and panels.
//
// A representation is a set of a model's atoms drawn one way: a style (lines, sticks,
// ball and stick, spheres, cartoon, tube, surface), a color scheme and a switch.  A
// model has as many as it likes and they add up: the same atom can be a line in one
// and a sphere in another.

import { Camera } from "./camera.js";
import { colorAtoms, colorResidues, named, RIBBON_SCHEMES } from "./colors.js";
import { buildScene, setDetail, setHighlight, smoothed, STYLES } from "./geometry.js";
import { Renderer } from "./gl.js";
import { setupMouse } from "./mouse.js";
import { surface } from "./surface.js";
import { setupUI } from "./ui.js";
import { blocks, corners, heat, highest, isosurface, peaksFrom, wireframe } from "./volume.js";

const $ = id => document.getElementById(id);
const canvas = $("view");
const renderer = new Renderer(canvas);
const camera = new Camera();
const CACHE_BYTES = 256e6;  // frames kept in the page, over all models
const CONTACT_COLOR = [0.2, 0.75, 1];
const METER_COLOR = [0.95, 0.75, 0.1];
const HBOND_COLOR = [0.3, 0.9, 0.45];
const STYLE = Object.fromEntries(STYLES.map((s, k) => [s, k]));

// the representations' styles, as the page names them, and the atom style each draws
const REP_STYLES = [["lines", "Lines"], ["sticks", "Sticks"], ["ballstick", "Ball & stick"],
                    ["spheres", "Spheres"], ["cartoon", "Cartoon"], ["tube", "Tube"], ["surface", "Surface"]];
const ATOM_STYLE = { lines: STYLE.line, sticks: STYLE.stick, ballstick: STYLE.ballstick, spheres: STYLE.space };
const RIBBON = new Set(["cartoon", "tube"]);
// other names a style goes by (the server's, the command line's)
const STYLE_ALIAS = { line: "lines", stick: "sticks", ballline: "ballstick", space: "spheres", sphere: "spheres",
                      picked: "ballstick", vdw: "spheres", ribbon: "cartoon" };
const repStyle = s => (REP_STYLES.some(([k]) => k === s) ? s : STYLE_ALIAS[s]) || null;
// a representation's material: how opaque it is and how it shines; its opacity can be
// set apart from the material's own
const MATERIALS = [["opaque", "Opaque", 1, 1], ["glossy", "Glossy", 1, 2.5], ["matte", "Matte", 1, 0],
                   ["transparent", "Transparent", 0.5, 1], ["ghost", "Ghost", 0.2, 0.3]];
const material = name => MATERIALS.find(([k]) => k === name) || MATERIALS[0];
const repAlpha = rep => Math.round(100 * (rep.opacity ?? material(rep.material)[2])) / 100;
const repShine = rep => material(rep.material)[3];

const state = {
  title: "", columns: [], models: [], current: 0, frame: 0,
  maps: [],                          // density maps (newMap), drawn over the models
  playing: false, pending: null, loading: false,
  masks: [true, true, true, true],  // pickable: receptor, ligand, solvent, ribbons
  hydrogens: "polar",               // shown: all, polar, none
  contacts: false, meters: [], labelMode: "name", pocketNumbers: true, busy: 0,
  siteNumbers: localStorage.getItem("boonza.sitenumbers") !== "0",  // "site 3" at each binding site found
  views: [],                         // kept views: { name, camera } (flyToView)
  colorBy: "modelchain",             // how models are told apart (colorBy below)
  selColor: localStorage.getItem("boonza.selColor") || "default",  // the selection's highlight
  pocket: +(localStorage.getItem("boonza.pocket") || 5),  // A: residues this near the ligand are its pocket
  selHidden: false,                 // (sel) unticked: still selected, not highlighted
  surfaceGrid: +(localStorage.getItem("boonza.surfaceGrid") || 0.5),  // A, View | Add Surface | Resolution
  surfaceProbe: +(localStorage.getItem("boonza.surfaceProbe") || 1.4),  // A, View | Add Surface | Probe Radius
  // the ligand's MW, heavy atoms, logP and logD, top left: on unless turned off
  ligProps: localStorage.getItem("boonza.ligprops") !== "0",
  // the membrane guides: null (off) or {d, radius, span} in A, and for a curved membrane
  // {shape: vesicle|tube, R, length} -- Build | Membrane Builder
  membrane: null,
};

// --- server ----------------------------------------------------------------

// a static page (boonza.viewer.export): what the server would answer, as files in data/
const STATIC = document.querySelector('meta[name="boonza-static"]')?.content === "1";
function apiURL(url) {
  if (!STATIC) return url;
  const u = new URL(url, location.href);
  const name = u.pathname.split("/").pop();
  const keys = ["m", "i"].filter(k => u.searchParams.has(k)).map(k => `-${k}${u.searchParams.get(k)}`).join("");
  return `data/${name}${keys}${name === "frame" ? ".bin" : ".json"}`;
}

async function getJSON(url) {
  const r = await fetch(apiURL(url));
  if (STATIC && !r.ok) throw new Error("not on this page: it needs boonza view");
  const out = await r.json();
  if (!r.ok) throw new Error(out.error || r.statusText);
  return out;
}

// the token the server wrote into this page: every request that changes something carries it
const TOKEN = document.querySelector('meta[name="boonza-token"]')?.content || "";
const PYTHON = document.querySelector('meta[name="boonza-python"]')?.content === "1";
// the file boonza view --script was given: run once the models are up
const SCRIPT = document.querySelector('meta[name="boonza-script"]')?.content || "";

async function post(url, body = {}) {
  if (STATIC) throw new Error("this page shows models only: editing, minimizing and selections typed in need boonza view");
  const r = await fetch(url, { method: "POST", body: JSON.stringify(body),
                               headers: { "Content-Type": "application/json", "X-Boonza-Token": TOKEN } });
  const out = await r.json();
  // an error about particular atoms carries them (and their model), to be shown
  if (!r.ok) throw Object.assign(new Error(out.error || r.statusText), { atoms: out.atoms, m: out.m });
  return out;
}

// A request that may take minutes (building a membrane, running one): the server answers
// at once with a job, asked after until it is done -- a browser gives one request about a
// minute before it reports that loading failed.  ``progress`` hears how far it is (0..1).
async function job(url, body = {}, progress = null) {
  const began = Date.now();
  showProgress(0, began);  // at once: that it is running is the first thing to be sure of
  try {
    const { job: id } = await post(url, body);
    for (;;) {
      await new Promise(r => setTimeout(r, 500));
      const s = await getJSON(`api/job?id=${id}`);
      if ("done" in s) {  // the page still has it to load and draw: said, not left at 98%
        showProgress(1, began, "done: loading it");
        return s.done;
      }
      showProgress(s.progress || 0, began, null, s.stage);
      if (progress) progress(s.progress || 0);
    }
  } catch (e) {
    $("progress").hidden = true;
    throw e;
  }
}

// What a job is doing, in the view's top right corner: its name, how far it is, how long
// it has run and about how long it has to go.  Before its first step is counted (a run
// minimizes and warms up first) the bar moves from side to side: running, nothing to count.
const clock = s => s < 60 ? `${Math.round(s)} s` : `${Math.floor(s / 60)} min ${String(Math.round(s % 60)).padStart(2, "0")} s`;
function showProgress(f, began, said = null, stage = null) {
  const box = $("progress"), spent = (Date.now() - began) / 1000;
  box.hidden = false;
  box.querySelector(".what").textContent = state.doing || "working";
  box.querySelector(".bar").classList.toggle("waiting", !(f > 0));
  box.querySelector(".bar i").style.width = f > 0 ? `${(100 * f).toFixed(1)}%` : "";
  box.querySelector(".how").textContent = said ? `${said} · ${clock(spent)}` : f > 0
    ? `${Math.round(100 * f)}% · ${clock(spent)}${f < 1 && spent > 3 ? ` · about ${clock(spent * (1 - f) / f)} left` : ""}`
    : `${stage || "starting"} · ${clock(spent)}`;
}

async function getFrame(model, i) {
  if (model.frames.has(i)) return model.frames.get(i);
  // one already on its way (read ahead, for a movie) is waited for, not asked for again
  const coming = model.coming || (model.coming = new Map());
  if (!coming.has(i)) coming.set(i, readFrame(model, i).finally(() => coming.delete(i)));
  return coming.get(i);
}

// the frames a movie draws next, asked for while it draws this one
function readAhead(frames) {
  for (const i of frames) for (const m of shownModels()) {
    if (i < m.topo.nframes) getFrame(m, i).catch(() => { /* said when it is its turn */ });
  }
}

async function readFrame(model, i) {
  const r = await fetch(apiURL(`api/frame?m=${model.index}&i=${i}`));
  if (!r.ok) throw new Error(STATIC ? `frame ${i + 1} is not on this page` : (await r.json()).error);
  let f;
  if (STATIC) {  // positions, then the box's nine numbers
    const all = new Float32Array(await r.arrayBuffer()), n = all.length - 9, b = all.subarray(n);
    f = { pos: all.slice(0, n), box: [[b[0], b[1], b[2]], [b[3], b[4], b[5]], [b[6], b[7], b[8]]] };
  } else {
    f = { pos: new Float32Array(await r.arrayBuffer()), box: JSON.parse(r.headers.get("X-Box")) };
  }
  const loaded = state.models.filter(m => m.topo).reduce((n, m) => n + m.topo.natoms, 0);
  // never fewer than a smoothing window and the frame after it, or every step reads it all again
  const keep = Math.max(2 * smoothing() + 2, Math.floor(CACHE_BYTES / (Math.max(loaded, 1) * 12)));
  if (model.frames.size >= keep) model.frames.delete(model.frames.keys().next().value);
  model.frames.set(i, f);
  return f;
}

// The frame as it is drawn: itself, or with a smoothing window (the player's "smooth",
// as VMD's) each atom's average over that many frames on either side -- fewer at the
// ends of the trajectory.  Only the drawing: the server reads the frames as they are,
// so selections, contacts and every analysis are of the frame, not of the average.
const SMOOTH_MOST = 50;
function smoothing() { return Math.min(SMOOTH_MOST, Math.max(0, parseInt($("smooth").value) || 0)); }
async function drawnFrame(model, i, nframes = model.topo.nframes) {
  const w = smoothing(), first = Math.max(0, i - w), last = Math.min(nframes - 1, i + w);
  if (last === first) return getFrame(model, i);
  const frames = await Promise.all(range(last - first + 1).map(k => getFrame(model, first + k)));
  return smoothed(frames, i - first);
}

// a long call (minimize, a profile): the Cancel button lights while it runs
async function busy(what, call) {
  state.busy++;
  state.doing = what;
  $("btn-cancel").disabled = false;
  message(`${what}…`);
  try {
    return await call();
  } finally {
    state.busy--;
    $("progress").hidden = true;
    $("btn-cancel").disabled = state.busy === 0;
  }
}

// --- messages -------------------------------------------------------------------

function message(text, error = false) {
  const el = $("message");
  el.innerHTML = "";
  if (!text) return;
  const span = document.createElement("span");
  span.textContent = text;
  if (error) span.className = "err";
  el.appendChild(span);
}

function atomLabel(model, a, long = true) {
  const { atoms: A, residues: R, chains: C } = model.topo;
  const r = A.residue[a];
  const chain = C.name[R.chain[r]] || C.segid[R.chain[r]] || "-";
  const q = A.charge && A.charge[a] ? ` ${A.charge[a] > 0 ? "+" : ""}${A.charge[a]}` : "";
  const where = state.models.filter(m => !m.closed).length > 1 ? `${model.name}  ` : "";
  const res = `${chain}:${R.name[r]}${R.resid[r]}${R.insertion[r].trim()}`;
  return long ? `${where}${res} ${A.name[a]}  (${A.element[a]}${q}, atom ${a})` : `${res} ${A.name[a]}`;
}

// a residue as the messages name it: chain:NAME resid (the model first, with several open)
function residueLabel(model, r) {
  const { residues: R, chains: C } = model.topo;
  const chain = C.name[R.chain[r]] || C.segid[R.chain[r]] || "-";
  const where = state.models.filter(m => !m.closed).length > 1 ? `${model.name}  ` : "";
  return `${where}${chain}:${R.name[r]}${R.resid[r]}${R.insertion[r].trim()}`;
}

// --- models and their state ---------------------------------------------------------

const live = () => state.models.filter(m => !m.closed);
const shownModels = () => state.models.filter(m => m.shown && m.topo && !m.closed);
const currentModel = () => state.models[state.current];

function newModel(info, index) {
  return { ...info, index, topo: null, loading: null, frames: new Map(), contacts: [], reps: [] };
}

// what every atom carries apart from its representations: selected, constrained,
// labeled; and what the representations add up to (worked out by aggregate)
function initialState(model) {
  const topo = model.topo, n = topo.natoms, nres = topo.residues.name.length;
  return {
    sel: new Uint8Array(n), constraint: new Uint8Array(n), labels: new Uint8Array(n),
    show: new Uint8Array(n), style: new Uint8Array(n), ribbon: new Uint8Array(nres),
    // hydrogens drawn whatever the H setting says: the Builder marks the ones a
    // molecule can grow from, so the rest of a structure stays as it was
    showH: new Uint8Array(n),
    noclip: new Uint8Array(n),  // left whole by the clipping planes (Clipping | Never clip)
    size: new Float32Array(n),  // a radius set for the atom (Å), the largest of its representations'; 0: its own
  };
}

// --- representations ----------------------------------------------------------------

let repSerial = 0;

// a representation of these atoms (ids, or a mask): {sel, label, style, color, on}
function makeRep(model, { ids = null, mask = null, sel = null, label = null, style = "lines", color = "element",
                          on = true, tinted = true, material = "opaque", opacity = null }) {
  const n = model.topo.natoms;
  if (!mask) { mask = new Uint8Array(n); for (const a of ids || []) mask[a] = 1; }
  const rep = { id: ++repSerial, sel, label: label || sel || "picked atoms", mask, style: repStyle(style) || "lines",
                color, on, tinted, material, opacity, custom: false, version: 0, rgb: null };
  colorRep(model, rep);
  return rep;
}

const repIds = rep => { const out = []; for (let a = 0; a < rep.mask.length; a++) if (rep.mask[a]) out.push(a); return out; };
const isRibbon = rep => RIBBON.has(rep.style);

// the residues a ribbon representation draws: those of its atoms with a trace, or with
// a backbone found in them (topo.strands: a peptide-like ligand's, traced by its atoms)
function repResidues(model, rep) {
  const topo = model.topo, R = topo.residues, A = topo.atoms, on = new Uint8Array(R.name.length);
  for (let a = 0; a < rep.mask.length; a++) {
    if (rep.mask[a] && (R.trace[A.residue[a]] >= 0 || topo.strandAtoms[A.residue[a]])) on[A.residue[a]] = 1;
  }
  const out = [];
  for (let r = 0; r < on.length; r++) if (on[r]) out.push(r);
  return out;
}

// a ribbon's color per residue: the ribbon schemes, a color, else the scheme of its traced atoms
function ribbonColors(model, spec, residues, out) {
  const topo = model.topo;
  if (spec === "element/bfactor") spec = "bfactor";  // a ribbon has no carbons: its trace by B-factor
  if (RIBBON_SCHEMES.includes(spec) || named(spec)) { colorResidues(spec, residues, topo, model.ss, out); return; }
  const [scheme, carbon] = spec.split("/");
  if (scheme === "element") { colorResidues(carbon && named(carbon) ? carbon : "white", residues, topo, model.ss, out); return; }
  const trace = residues.map(r => topo.residues.trace[r] >= 0 ? topo.residues.trace[r] : topo.strandAtoms[r][0]);
  const tmp = new Float32Array(topo.natoms * 3);
  colorAtoms(spec, trace, topo, model.ss, tmp);
  residues.forEach((r, k) => { for (let d = 0; d < 3; d++) out[3 * r + d] = tmp[3 * trace[k] + d]; });
}

// a protein family's segments (View | Protein Family; topo.family: per residue its
// segment's key and color, null where there is none or its color is turned off) go over
// all of it: a segment's ribbon and carbons in its color, the rest as it was
// a representation's colors, from its scheme, then the model's own color over them
// (its receptor's carbons and its ribbon -- beads, whose protein a class does not tell
// from a ligand, too -- or, chosen in the list, every carbon), so models of a group are
// told apart at a glance
function colorRep(model, rep) {
  const topo = model.topo, n = topo.natoms, nres = topo.residues.name.length;
  if (rep.style === "surface") { rep.version++; return; }
  if (isRibbon(rep)) {
    if (!rep.rgb || rep.rgb.length !== nres * 3) rep.rgb = new Float32Array(nres * 3);
    const residues = repResidues(model, rep);
    ribbonColors(model, rep.color, residues, rep.rgb);
    const tint = rep.tinted && model.color && model.color !== "default" ? model.color : null;
    if (tint) {
      const own = topo.cg || model.tintAll ? residues
        : residues.filter(r => topo.residueAtoms[r].some(a => topo.atoms.class[a] === 0));
      colorResidues(tint, own, topo, model.ss, rep.rgb);
    }
    if (topo.family) for (const r of residues) if (topo.family.color[r]) rep.rgb.set(topo.family.color[r], 3 * r);
    rep.custom = false;
    return;
  }
  if (!rep.rgb || rep.rgb.length !== n * 3) rep.rgb = new Float32Array(n * 3);
  const ids = repIds(rep);
  colorAtoms(rep.color, ids, topo, model.ss, rep.rgb);
  const tint = rep.tinted && rep.color.startsWith("element") && model.color && model.color !== "default" ? model.color : null;
  if (tint) {
    const own = model.tintAll ? ids : ids.filter(a => topo.atoms.class[a] === 0);
    colorAtoms(`element/${tint}`, own, topo, model.ss, rep.rgb);
    // a ligand still wearing its session's default carbons takes the model's own hue,
    // plain (no chain shading): two models' ligands both green said "model 1"
    // wherever they appeared.  One colored by the server (a mode's) or by hand
    // (tinted is off then) keeps its color.
    if (!model.tintAll && rep.color === `element/${topo.carbon || "green"}`) {
      const lig = ids.filter(a => topo.atoms.class[a] === 1);
      if (lig.length) colorAtoms(`element/${tint.split("+")[0]}`, lig, topo, model.ss, rep.rgb);
    }
  }
  if (topo.family) {
    const F = topo.family, A = topo.atoms;
    for (const a of ids) if (F.key[A.residue[a]] && (topo.cg || A.element[a] === "C")) rep.rgb.set(F.color[A.residue[a]], 3 * a);
  }
  rep.custom = false;
}

// the representations drawn: what they add up to per atom (shown, the widest style,
// a ribbon), for picking, fitting the view and the labels
function aggregate(model) {
  const st = model.state, topo = model.topo;
  st.show.fill(0); st.style.fill(0); st.ribbon.fill(0);
  if (!st.size || st.size.length !== st.show.length) st.size = new Float32Array(st.show.length);
  st.size.fill(0);
  const RADIUS = [1, 2, 3, 3, 4];  // line, stick, ball and line, ball and stick, space: which is widest
  for (const rep of model.reps) {
    if (!rep.on || rep.style === "surface") continue;
    if (isRibbon(rep)) { for (const r of repResidues(model, rep)) st.ribbon[r] = 1; continue; }
    const k = ATOM_STYLE[rep.style];
    for (let a = 0; a < rep.mask.length; a++) {
      if (!rep.mask[a]) continue;
      if (!st.show[a] || RADIUS[k] > RADIUS[st.style[a]]) st.style[a] = k;
      st.show[a] = 1;
      if (rep.size && rep.size[a] > st.size[a]) st.size[a] = rep.size[a];
    }
  }
  return st;
}

// the selection's highlight color: a color's name, or "default" (pink)
function setSelectionColor(spec) {
  state.selColor = spec;
  setHighlight(named(spec));
  localStorage.setItem("boonza.selColor", spec);
  rebuild();
}
setHighlight(named(state.selColor));

// the pocket: every use of it reads this, so what is drawn, Select | Binding Site and
// what Minimize moves agree.  Beads touch further apart: a bead's reaches 1 A more
function pocketSelection(topo) {
  const lig = topo.ligand;
  return topo.cg
    ? `(same residue as ((same residue as name BB GC PX) and within ${state.pocket + 1} of (${lig}))) and not (${lig})`
    : `(same residue as ((protein or nucleic) and within ${state.pocket} of (${lig}))) and not (${lig})`;
}
// a model's own representations, with its binding site at the distance chosen
function pocketReps(topo, reps) {
  return reps.map(r => (r.label === "binding site" && !r.ids ? { ...r, sel: pocketSelection(topo) } : r));
}

function applyReps(model, reps) {
  for (const r of reps) model.reps.push(makeRep(model, { ids: r.ids, sel: r.sel, label: r.label, style: r.style, color: r.color }));
}

// the model's representations changed: drawn again, and the side bar told
function repsChanged(model) {
  if (model?.state) aggregate(model);
  rebuild();
  app.onReps(model);
}

// atoms worth knowing apart: hydrogens, and those on carbon (hidden when only polar ones show)
function hydrogenFlags(topo) {
  const n = topo.natoms, h = new Uint8Array(n), nonpolar = new Uint8Array(n);
  const B = topo.bonds, el = topo.atoms.element;
  for (let a = 0; a < n; a++) h[a] = el[a] === "H" ? 1 : 0;
  for (let k = 0; k < B.i.length; k++) {
    const i = B.i[k], j = B.j[k];
    if (h[i] && el[j] === "C") nonpolar[i] = 1;
    if (h[j] && el[i] === "C") nonpolar[j] = 1;
  }
  return { h, nonpolar };
}

// how the models are told apart, over what each representation's own scheme draws:
//   modelchain  each model's receptor (ribbon and carbons) in its own color, a shade of
//               it per chain, the ligands as they are; one model alone keeps its colors
//   model       every carbon and ribbon in the model's color
//   chain       every carbon and ribbon by chain
// a model given a color of its own (its color picker) keeps it, until a mode is chosen again
// ChimeraX's colors for a newly opened model, in its order (atomic_color_names): pale,
// and far apart (green then cyan, once first and second, were not)
const MODEL_HUES = ["tan", "skyblue", "plum", "lightgreen", "salmon", "lightgray", "deeppink", "gold", "dodgerblue", "purple"];
// how a model left to the viewer is colored: [the color, whether every rep takes it]
function autoColor(model) {
  const hue = MODEL_HUES[model.index % MODEL_HUES.length];
  const mode = state.colorBy;
  return mode === "chain" ? ["chain", true] : mode === "model" ? [hue, true]
    : live().length > 1 ? [`${hue}+chain`, false] : ["default", false];
}
function colorBy(model) {
  const [spec, all] = autoColor(model);
  model.color = spec; model.tintAll = all; model.autoColor = true;
  for (const rep of model.reps) if (rep.tinted) colorRep(model, rep);
}
function setColorBy(mode) {
  if (mode) state.colorBy = mode;
  for (const m of live()) if (m.state && (mode || m.autoColor)) colorBy(m);
  rebuild();
  app.onReps(currentModel());
}

async function load(model) {
  if (model.topo) return model;
  if (!model.loading) {
    model.loading = (async () => {
      const topo = await getJSON(`api/topology?m=${model.index}`);
      topo.spectrum = spectrum(topo);
      topo.residueAtoms = topo.residues.name.map(() => []);
      topo.atoms.residue.forEach((r, a) => topo.residueAtoms[r].push(a));
      topo.flags = hydrogenFlags(topo);
      topo.bondsOf = bondIndex(topo);
      // per residue, the atoms a backbone found inside it is traced through (else nothing)
      topo.strandAtoms = {};
      for (const run of topo.strands || []) for (const [t] of run) {
        const mine = topo.strandAtoms[topo.atoms.residue[t]] ||= [];
        if (!mine.includes(t)) mine.push(t);
      }
      const f = await drawnFrame(model, Math.min(state.frame, topo.nframes - 1), topo.nframes);
      model.pos = f.pos; model.box = f.box; model.ss = topo.ss;
      model.topo = topo;
      const old = model.keep;  // the state before a reload, to carry over by atom name
      model.state = initialState(model);
      if (old) carryOver(old, model);
      else {
        model.reps = [];
        applyReps(model, await Promise.all(pocketReps(topo, topo.reps).map(async r => ({ ...r, ids: r.ids || await selectIds(model, r.sel) }))));
      }
      if (!old && topo.overlaps) message(overlapNote(model));
      // a new model: colored as the others are; one more may set the others apart too
      const fresh = !old && model.color === undefined;
      if (fresh) colorBy(model);
      aggregate(model);
      // only when that changes how another is colored (the first of two, opened alone):
      // drawing them all again for every model of a hundred was most of the wait to open
      // them, and whoever loads a model draws it
      const stale = m => { const [spec, all] = autoColor(m); return m.color !== spec || m.tintAll !== all; };
      if (fresh && live().some(m => m !== model && m.state && m.autoColor && stale(m))) setColorBy(null);
      // a numbered model (a pocket, a site) is labeled at its ligand -- the site's points
      // -- when it has one, not at the middle of the protein drawn with it
      if (model.label) model.labelIds = await selectIds(model, `same residue as (${topo.ligand})`).catch(() => null);
      model.keep = null;
      return model;
    })().catch(e => { model.loading = null; throw e; });
  }
  return model.loading;
}

function bondIndex(topo) {
  const out = topo.atoms.name.map(() => []);
  const B = topo.bonds;
  for (let k = 0; k < B.i.length; k++) { out[B.i[k]].push(B.j[k]); out[B.j[k]].push(B.i[k]); }
  return out;
}

const range = n => Array.from({ length: n }, (_, k) => k);

function atomKey(topo, a) {
  const R = topo.residues, r = topo.atoms.residue[a];
  return `${R.chain[r]}|${R.resid[r]}|${R.insertion[r]}|${R.name[r]}|${topo.atoms.name[a]}`;
}

// after an edit that changed the atoms: every atom keeps its state and its place in
// each representation, found by name; new atoms (added hydrogens) take their bonded
// neighbor's
function carryOver(old, model) {
  const topo = model.topo, st = model.state, n = topo.natoms;
  const from = new Map();
  old.keys.forEach((k, a) => from.set(k, a));
  const found = new Int32Array(n).fill(-1);
  const byIndex = old.was && old.was.length === n;  // the server said which atom was which
  for (let a = 0; a < n; a++) {
    const o = byIndex ? (old.was[a] >= 0 ? old.was[a] : undefined) : from.get(atomKey(topo, a));
    if (o === undefined) continue;
    found[a] = o;
    st.sel[a] = old.sel[o]; st.constraint[a] = old.constraint[o]; st.labels[a] = old.labels[o];
    if (old.noclip) st.noclip[a] = old.noclip[o];
  }
  const masks = old.reps.map(rep => { const m = new Uint8Array(n); for (let a = 0; a < n; a++) if (found[a] >= 0) m[a] = rep.mask[found[a]]; return m; });
  // new atoms (a group, a side chain, hydrogens) join what the atoms they hang on are
  // in: spread outward through the bonds, never selected
  const known = found.map(o => o >= 0 ? 1 : 0);
  let grew = true;
  while (grew) {
    grew = false;
    for (let a = 0; a < n; a++) {
      if (known[a]) continue;
      // a neighbor of its own residue first: a metal put back joins its heme, not the histidine
      const r = topo.atoms.residue[a];
      const nb = topo.bondsOf[a].find(b => known[b] && topo.atoms.residue[b] === r) ?? topo.bondsOf[a].find(b => known[b]);
      if (nb === undefined) continue;
      for (const m of masks) m[a] = m[nb];
      st.noclip[a] = st.noclip[nb];
      known[a] = 1; grew = true;
    }
  }
  model.reps = old.reps.map((rep, k) => {
    const out = { ...rep, mask: masks[k], rgb: null, version: rep.version + 1 };
    const custom = rep.custom && rep.style !== "surface";
    colorRep(model, out);
    if (custom && isRibbon(rep)) {  // its own colors, residue by residue, through their traced atoms
      const T = topo.residues.trace;
      for (let r = 0; r < T.length; r++) {
        const o = T[r] >= 0 ? found[T[r]] : -1;
        if (o >= 0) for (let d = 0; d < 3; d++) out.rgb[3 * r + d] = rep.rgb[3 * old.residue[o] + d];
      }
      out.custom = true;
    } else if (custom) {  // its own colors, atom by atom, where the atom was there
      for (let a = 0; a < n; a++) {
        const o = found[a];
        if (o >= 0 && topo.atoms.element[a] === old.element[o]) for (let d = 0; d < 3; d++) out.rgb[3 * a + d] = rep.rgb[3 * o + d];
      }
      out.custom = true;
    }
    if (rep.size) {  // the sizes set by hand, atom by atom, where the atom was there
      out.size = new Float32Array(n);
      for (let a = 0; a < n; a++) if (found[a] >= 0) out.size[a] = rep.size[found[a]];
    }
    return out;
  });
  // a new molecule, bonded to nothing that was there: sticks (built ones: ball and
  // stick), colored by element, in a representation of its own
  const fresh = range(n).filter(a => !known[a]);
  if (fresh.length) {
    const style = model.group === "built" ? "ballstick" : "sticks";
    const into = model.reps.find(r => r.fresh && r.style === style && r.on);
    if (into) { for (const a of fresh) into.mask[a] = 1; colorRep(model, into); }
    else model.reps.push(Object.assign(makeRep(model, { ids: fresh, label: "new atoms", style }), { fresh: true }));
  }
}

// a molecule drawn in overlapping pieces (atoms of separate molecules on each other):
// what to do about it, said when the model opens
function overlapNote(model) {
  return `${model.name}: ${model.topo.overlaps} atoms of separate molecules sit on each other: a molecule drawn in `
    + "overlapping pieces. Build | Join Overlapping Pieces makes it one (its backbone then has a cartoon).";
}

// after an edit: positions again, and with new atoms the topology too
// ``was``: each atom's index before the edit (-1: new), when the server sent it
// ``later``: nothing is drawn again here -- the caller moves many models and draws
// them once (app.redraw), since each drawing builds the whole scene over
async function reloadModel(model, topology, was = null, later = false) {
  model.frames.clear();
  if (topology) {
    const st = model.state, topo = model.topo;
    model.keep = { ...st, reps: model.reps, keys: range(topo.natoms).map(a => atomKey(topo, a)), element: topo.atoms.element,
                   residue: topo.atoms.residue, was };
    model.topo = null;
    model.loading = null;
    await load(model);
  } else {
    const f = await getFrame(model, 0);
    model.pos = f.pos; model.box = f.box;
  }
  if (!later) await redraw();
}
async function redraw() {
  await refreshContacts();
  rebuild();
  app.onSelection();
}

async function selectIds(model, sel) {
  if (STATIC) {  // only those the export worked out
    const ids = model.topo?.selections?.[sel];
    if (!ids) throw new Error("selections typed in need boonza view");
    return Int32Array.from(ids);
  }
  const frame = model.topo ? Math.min(state.frame, model.topo.nframes - 1) : 0;
  return Int32Array.from((await post("api/select", { m: model.index, sel, frame })).ids);
}

function nframes() {
  return Math.max(1, ...shownModels().map(m => m.topo.nframes));
}

// the frame a model is showing: the slider's, clamped to what the model has.  What is
// drawn of a trajectory is this frame glued, not the structure it was opened with, so
// anything measured against a model server-side has to say which frame it means
function frameOf(model) {
  return model?.topo ? Math.min(state.frame, model.topo.nframes - 1) : 0;
}

async function show(models, on = true) {
  for (const m of models) m.shown = on;
  // a model tied to a frame of another (a site and the MD frame it was found in):
  // that model comes along, at that frame
  const linked = on ? models.filter(m => m.frame) : [];
  for (const m of linked) {
    const target = state.models.find(t => t.name === m.frame.model && !t.closed);
    if (target && !models.includes(target)) { target.shown = true; models = [...models, target]; }
  }
  try {
    await Promise.all(models.filter(() => on).map(load));
  } catch (e) {
    message(e.message, true);
  }
  const last = linked[linked.length - 1];
  if (last) { await setFrame(last.frame.i); app.onModels(); return; }
  await refreshContacts();
  updatePlayer();
  rebuild();
  app.onModels();
  app.onSelection();
}

// one model of its group shown, made current, looked at (its ligand and pocket)
async function solo(model) {
  for (const m of live()) if (m.group === model.group) m.shown = m === model;
  state.current = model.index;
  await show([model]);
  const ids = interesting(model);
  if (ids.length) { const [c, r] = bounds(model, ids); flyTo(c, r + (model.topo.cg ? 10 : 6)); }
}

function interesting(model) {
  const st = model.state, out = [];
  const many = model.topo.natoms;
  for (let a = 0; a < many; a++) if (st.show[a]) out.push(a);
  return out.length && out.length < many / 2 ? out : range(many);
}

// --- selection ---------------------------------------------------------------------

function selected(model) {
  const out = [];
  if (!model.state) return out;
  const s = model.state.sel;
  for (let a = 0; a < s.length; a++) if (s[a]) out.push(a);
  return out;
}

// every selected atom, model by model: [[model, [atoms]], ...]
function selection() {
  return shownModels().map(m => [m, selected(m)]).filter(([, ids]) => ids.length);
}

// the atoms a render command acts on: the selected ones, or all if none are
function targets() {
  const sel = selection();
  return sel.length ? sel : shownModels().map(m => [m, range(m.topo.natoms)]);
}

function clearSelection() {
  for (const m of shownModels()) m.state.sel.fill(0);
}

// mode: set (only these), add, toggle, remove
function select(model, ids, mode = "set") {
  if (mode === "set") clearSelection();
  const s = model.state.sel;
  if (mode === "toggle") {
    const all = ids.every(a => s[a]);
    for (const a of ids) s[a] = all ? 0 : 1;
  } else {
    for (const a of ids) s[a] = mode === "remove" ? 0 : 1;
  }
  if (state.current !== model.index && ids.length) state.current = model.index;
  rebuild();
  app.onSelection();
}

// what the clipping planes leave whole: ``pairs`` [[model, atoms], ...] added to it
// (on) or taken out; with no pairs, everything is clipped again.  Returns how many
// atoms are left out now
function setNoClip(pairs = null, on = true) {
  if (!pairs) for (const m of live()) m.state?.noclip.fill(0);
  else for (const [m, ids] of pairs) for (const a of ids) m.state.noclip[a] = on ? 1 : 0;
  rebuild();
  return live().reduce((k, m) => k + (m.state ? m.state.noclip.reduce((x, y) => x + y, 0) : 0), 0);
}

// --- render state ----------------------------------------------------------------

function visibleAtom(model, a) {
  const st = model.state, f = model.topo.flags;
  if (!st.show[a]) return false;
  if (f.h[a] && !st.showH[a]
      && (state.hydrogens === "none" || state.hydrogens === "polar" && f.nonpolar[a])) return false;
  return true;
}

let drawQueued = false;
function draw() {
  if (drawQueued) return;
  drawQueued = true;
  requestAnimationFrame(() => { drawQueued = false; renderer.draw(camera); placeLabels(); drawAxes(); });  // (placeLabels: app.onDraw too)
}

// The x, y and z directions in the lower left of the view, as VMD draws its axes: red,
// green and blue, each a line from the middle that turns with the view.  The camera's
// rows are the screen's right, up and toward-the-eye directions, so an axis's screen
// direction is its column; the one toward the eye goes on top.
const AXES = [["x", "#e6194b"], ["y", "#3cb44b"], ["z", "#4f8cff"]];
function drawAxes() {
  const svg = document.getElementById("axes");
  document.getElementById("f-axes")?.classList.toggle("on", !!state.axes);
  if (!svg) return;
  svg.style.display = state.axes ? "" : "none";
  if (!state.axes) return;
  const r = camera.rot;
  svg.innerHTML = AXES.map(([name, color], i) => ({ name, color, x: 30 * r[i], y: -30 * r[3 + i], z: r[6 + i] }))
    .sort((a, b) => a.z - b.z)
    .map(a => `<line x1="0" y1="0" x2="${a.x.toFixed(1)}" y2="${a.y.toFixed(1)}" stroke="${a.color}" stroke-width="3.5" stroke-linecap="round"/>`
      + `<text x="${(1.4 * a.x).toFixed(1)}" y="${(1.4 * a.y).toFixed(1)}" fill="${a.color}">${a.name}</text>`)
    .join("");
}

function cellLines(box, origin = null) {
  if (!box || !box.flat().some(x => x)) return [];
  const [a, b, c] = box, out = [], o = origin || [0, 0, 0];
  const corner = (i, j, k) => [0, 1, 2].map(d => o[d] + i * a[d] + j * b[d] + k * c[d]);
  for (const [i, j, k] of [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]])
    for (const [di, dj, dk] of [[1, 0, 0], [0, 1, 0], [0, 0, 1]]) {
      if (i + di > 1 || j + dj > 1 || k + dk > 1) continue;
      out.push(...corner(i, j, k), ...corner(i + di, j + dj, k + dk));
    }
  return out;
}

// --- membrane guides ------------------------------------------------------------------
//
// Two planes perpendicular to z, at z = +-d/2, with a sphere at the origin: what a
// protein is turned and slid against while it is being placed in a bilayer.
//
// The midplane is z = 0, which is not an arbitrary choice -- it is the convention
// boonza's own builder already works in.  `bilayer()` in martini/membrane.py puts the
// membrane's midplane at the centre of the box and, with `protein_origin`, the protein's
// own z = 0 there, "as OPM orients structures".  So a protein lined up against these
// guides is lined up for that call, with nothing to convert.
//
// `d` is therefore a HYDROPHOBIC thickness, not a phosphate-to-phosphate distance: the
// acyl-chain region a transmembrane surface has to span.  30 A is a fluid POPC/POPE
// bilayer and the mean hydrophobic thickness of the a-helical membrane proteins in OPM;
// ~32-35 A with 30% cholesterol.  The phosphates sit about 38-40 A apart, which is a
// different surface -- aligning a TM domain to that buries polar surface in the chains.
//
// The sphere is inscribed between the planes (radius d/2 unless told otherwise), so it
// touches both: whether the protein is centred, and how deep it sits, are then read at a
// glance rather than measured.
function emptyLayer(alpha, shine, noclip) {
  return { alpha, shine, noclip,
    spheres: { center: new Float32Array(0), radius: new Float32Array(0), color: new Float32Array(0) },
    cylinders: { a: new Float32Array(0), b: new Float32Array(0), radius: new Float32Array(0), color: new Float32Array(0) },
    mesh: { position: new Float32Array(0), normal: new Float32Array(0), color: new Float32Array(0), index: new Uint32Array(0) },
    lines: { position: new Float32Array(0), color: new Float32Array(0) } };
}

// how far the planes reach in x and y: around whatever is shown, so they frame the
// protein instead of ending inside it
function membraneSpan(models) {
  let r = 0;
  for (const m of models) {
    const p = m.pos;
    if (!p) continue;
    for (let a = 0; a < p.length; a += 3) {
      const x = Math.abs(p[a]), y = Math.abs(p[a + 1]);
      if (x > r) r = x;
      if (y > r) r = y;
    }
  }
  return Math.max(25, r * 1.15);
}

// The planes and the sphere, as two layers: a barely-there fill, and the lines that do
// the actual work.  They are drawn as wireframe for a reason -- the camera starts
// looking down z, which is exactly face-on to these planes, and a filled plane then
// washes the whole view; and a solid sphere at the origin is buried inside the protein,
// which is where it is least useful.  A grid and three great circles stay readable from
// every angle and never hide what is being placed.  Two layers, not one, because a
// layer is drawn front-fragment-only (gl.js), so a single one would let the fill swallow
// its own lines.
const MEMBRANE_GRID = 10;  // Å between the grid lines on each plane
// A curved membrane's guides: the same two surfaces, d apart about the midsurface, as
// the two spheres of a vesicle or the two cylinders of a tube.  The protein stays where
// it is -- the origin is still the point of the midsurface it sits at and +z is still the
// normal, now pointing out of the vesicle or the tube -- so the centre of curvature is at
// z = -R, and a tube runs along x.  Lines only, as the planes' grid is.
function curvedGuides(models, g) {
  const wire = emptyLayer(0.8, 1, true), line = [], lc = [];
  const PLANE = [0.35, 0.62, 1.0], N = 72, R = g.R;
  const arc = (at, n = N) => {  // a closed curve from a function of its angle
    for (let k = 0; k < n; k++) {
      line.push(...at((k / n) * 2 * Math.PI), ...at(((k + 1) / n) * 2 * Math.PI));
      lc.push(...PLANE, ...PLANE);
    }
  };
  for (const r of [R + g.d / 2, R - g.d / 2]) {
    if (r <= 0) continue;
    if (g.shape === "vesicle") {
      for (let k = 0; k < 6; k++) {  // meridians through the pole the protein is at
        const c = Math.cos(k * Math.PI / 6), s = Math.sin(k * Math.PI / 6);
        arc(a => [r * Math.sin(a) * c, r * Math.sin(a) * s, r * Math.cos(a) - R]);
      }
      for (let k = 1; k < 6; k++) {  // and parallels
        const z = r * Math.cos(k * Math.PI / 6), q = r * Math.sin(k * Math.PI / 6);
        arc(a => [q * Math.cos(a), q * Math.sin(a), z - R]);
      }
    } else {
      const half = Math.max((g.length || 0) / 2, 25);
      for (let x = -half; x <= half + 1e-6; x += Math.min(MEMBRANE_GRID, 2 * half))
        arc(a => [x, r * Math.sin(a), r * Math.cos(a) - R]);
      for (let k = 0; k < 12; k++) {
        const y = r * Math.sin(k * Math.PI / 6), z = r * Math.cos(k * Math.PI / 6) - R;
        line.push(-half, y, z, half, y, z);
        lc.push(...PLANE, ...PLANE);
      }
    }
  }
  wire.lines = { position: new Float32Array(line), color: new Float32Array(lc) };
  return [wire];
}
function membraneGuides(models, g) {
  if (g.shape === "vesicle" || g.shape === "tube") return curvedGuides(models, g);
  // the planes reach past what is shown, or to the size asked for (g.span: half of x and y)
  const half = g.d / 2, fit = g.span || membraneSpan(models);
  const [sx, sy] = Array.isArray(fit) ? fit : [fit, fit];
  const radius = g.radius ?? half;
  const fill = emptyLayer(0.1, 0, true), wire = emptyLayer(0.8, 1, true);
  const pos = [], nrm = [], col = [], idx = [], line = [], lc = [];
  const PLANE = [0.35, 0.62, 1.0], BALL = [1.0, 0.72, 0.2];
  const corners = [[-sx, -sy], [sx, -sy], [sx, sy], [-sx, sy]];
  // a trilayer: each monolayer's pair of planes, g.sep of neutral lipids between them
  const lift = (g.sep || 0) / 2;
  const levels = lift > 0 ? [[1, lift + half], [1, lift], [-1, -lift], [-1, -lift - half]] : [[1, half], [-1, -half]];
  for (const [side, z] of levels) {
    const base = pos.length / 3;
    for (const [x, y] of corners) { pos.push(x, y, z); nrm.push(0, 0, side); col.push(...PLANE); }
    idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
    for (let k = 0; k < 4; k++) {  // the border, so a plane seen edge on is still there
      line.push(...corners[k], z, ...corners[(k + 1) % 4], z);
      lc.push(...PLANE, ...PLANE);
    }
    // and a grid across it, which is what makes the plane read as a surface face-on
    const step = MEMBRANE_GRID;
    for (let t = -Math.floor(sx / step) * step; t <= sx; t += step) {
      line.push(t, -sy, z, t, sy, z);
      lc.push(...PLANE, ...PLANE);
    }
    for (let t = -Math.floor(sy / step) * step; t <= sy; t += step) {
      line.push(-sx, t, z, sx, t, z);
      lc.push(...PLANE, ...PLANE);
    }
  }
  fill.mesh = { position: new Float32Array(pos), normal: new Float32Array(nrm),
                color: new Float32Array(col), index: new Uint32Array(idx) };
  // the sphere as its three great circles: a guide to turn against, never an object in
  // the way.  Inscribed between the planes by default, so it touches both
  if (radius > 0) {
    const N = 72;
    for (const axis of [0, 1, 2]) {
      for (let k = 0; k < N; k++) {
        for (const a of [(k / N) * 2 * Math.PI, ((k + 1) / N) * 2 * Math.PI]) {
          const u = Math.cos(a) * radius, v = Math.sin(a) * radius;
          line.push(axis === 0 ? 0 : u, axis === 0 ? u : axis === 1 ? 0 : v, axis === 2 ? 0 : v);
          lc.push(...BALL);
        }
      }
    }
  }
  // which side is up: an arrow from the origin out through the +z plane.  The two planes
  // are alike, and a protein goes in one way round
  const top = levels[0][1], tip = top + 16, head = 5, UP = [1.0, 0.35, 0.3];
  const stroke = (...p) => { line.push(...p); lc.push(...UP, ...UP); };
  stroke(0, 0, 0, 0, 0, tip);
  for (const [x, y] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) stroke(0, 0, tip, x * head * 0.5, y * head * 0.5, tip - head);
  wire.lines = { position: new Float32Array(line), color: new Float32Array(lc) };
  return [fill, wire];
}

// --- density maps ------------------------------------------------------------------
//
// A map is a grid of numbers from a file (maps.py), drawn as the surface where it
// crosses a level: see-through, or as a mesh of lines.  The page holds the grid, so
// the level follows its slider; the surface is made again only when the level changes.

const MAP_COLORS = ["#4f9dff", "#f0a23b", "#57c26f", "#d86bd0", "#e5e04a"];
const MAP_NEGATIVE = [0.86, 0.22, 0.2];  // the surface at minus the level, where a map has both signs
// a colour a binding site, for a density coloured by sites: told apart, not ordered
const SITE_PALETTE = ["#f0a23b", "#4f9dff", "#57c26f", "#d86bd0", "#e5e04a", "#3fd0c9", "#f26d6d", "#9b8cff", "#b5d94a",
                      "#ff9ec4", "#c9a37a", "#8fd3ff"].map(named);  // fmt: skip
const SITE_REACH = 10;  // A: density farther than this from every site is no site's (grey)

function newMap(info, index) {
  return { index, name: info.name, closed: !!info.closed, of: info.of ?? null, counts: info.counts, origin: info.origin, delta: info.delta,
           min: info.min, max: info.max, mean: info.mean, sigma: info.sigma, level: info.level,
           shown: true, style: "surface", color: MAP_COLORS[index % MAP_COLORS.length], alpha: 0.55, both: false,
           // "density" (the default): by how high the map gets inside the surface, cold to
           // hot -- where a ligand was most; "one": its colour; "sites": a colour for each
           // binding site of the result it belongs to
           colorBy: "density", unit: info.unit || "",
           // a map that knows how it is looked at (an MTZ's: a mesh of one colour) says so
           ...(info.look || {}),
           values: null, drawn: null };  // fmt: skip
}

// the maps of a listing that are new here, each with its grid fetched; returns them
async function addMaps(list) {
  const added = [];
  for (const info of (list || []).slice(state.maps.length)) {
    const m = newMap(info, state.maps.length);
    state.maps.push(m);
    if (!m.closed) added.push(m);
  }
  await Promise.all(added.map(async m => {
    const r = await fetch(apiURL(`api/map?i=${m.index}`));
    if (!r.ok) throw new Error(`the map ${m.name} could not be read`);
    m.values = new Float32Array(await r.arrayBuffer());
  }));
  return added;
}

// the step a map is cut at while its level is being dragged: such that about two
// million points are read, which is quick enough to follow the slider
function coarseStep(counts) {
  const n = counts[0] * counts[1] * counts[2];
  let step = 1;
  while (n / step ** 3 > 2.5e6 && step < 8) step *= 2;
  return step;
}

function mapLayers() {
  const out = [];
  for (const m of state.maps) {
    if (!m.shown || m.closed || !m.values) continue;
    // a result's density is shown and hidden with the result (its box in the models' list)
    if (m.of !== null && !(state.models[m.of]?.shown && !state.models[m.of].closed)) continue;
    // while the level's slider is held, a large map is cut on every second or fourth
    // point: the surface follows the hand, and is made whole when it is let go
    const step = m.dragging ? coarseStep(m.counts) : 1;
    const key = `${m.level}|${m.both}|${step}`;
    if (m.drawn?.key !== key) {
      const t0 = performance.now();
      m.known = m.known || blocks(m.values, m.counts);
      const parts = [isosurface(m.values, m.counts, m.origin, m.delta, m.level, false, { step, known: m.known })];
      if (m.both) parts.push(isosurface(m.values, m.counts, m.origin, m.delta, m.level, true, { step, known: m.known }));
      m.drawn = { key, step, parts, wires: [], peaks: [], triangles: parts.reduce((n, p) => n + p.index.length / 3, 0),
                  ms: performance.now() - t0 };
    }
    // by density: from the level (cold) to the highest the map gets inside what is
    // drawn (hot), on a log scale where the map is a density -- its peaks are orders
    // of magnitude over its shoulders, and a straight scale would paint all but one cold
    let top = 0;
    if (m.colorBy === "density") {
      // the highest value near each point of the grid: worked out once for the map, then looked up
      m.high = m.high || [];
      m.drawn.parts.forEach((mesh, k) => {
        if (m.drawn.peaks[k]) return;
        m.high[k] = m.high[k] || highest(m.values, m.counts, 3, k === 1);
        m.drawn.peaks[k] = peaksFrom(m.high[k], m.counts, mesh);
      });
      for (const p of m.drawn.peaks) for (const x of p) if (x > top) top = x;
      m.drawn.range = [Math.abs(m.level), top];
    }
    // by sites: each vertex is the nearest site's, of the result this density belongs to
    const sites = m.colorBy === "sites" ? state.models[m.of]?.sites?.sites : null;
    if (sites && !m.drawn.owner) {
      m.drawn.owner = m.drawn.parts.map(mesh => {
        const P = mesh.position, own = new Int32Array(P.length / 3).fill(-1);
        for (let v = 0; v < own.length; v++) {
          let best = SITE_REACH * SITE_REACH;
          for (let s = 0; s < sites.length; s++) {
            const c = sites[s].center, d = (P[3 * v] - c[0]) ** 2 + (P[3 * v + 1] - c[1]) ** 2 + (P[3 * v + 2] - c[2]) ** 2;
            if (d < best) { best = d; own[v] = s; }
          }
        }
        return own;
      });
    }
    const lo = Math.abs(m.level), logs = lo > 0 && top > lo;
    const warmth = x => top > lo ? (logs ? Math.log(Math.max(x, lo) / lo) / Math.log(top / lo) : (x - lo) / (top - lo)) : 1;
    m.drawn.parts.forEach((mesh, k) => {
      const rgb = k ? MAP_NEGATIVE : named(m.color) || [0.31, 0.62, 1];
      const hot = m.colorBy === "density" ? m.drawn.peaks[k] : null, own = sites ? m.drawn.owner[k] : null;
      const of = v => hot ? heat(warmth(hot[v])) : own ? (own[v] < 0 ? [0.55, 0.55, 0.58] : SITE_PALETTE[own[v] % SITE_PALETTE.length]) : rgb;
      // a colour a vertex, or for a mesh a colour for the vertex each line's end is
      const paint = which => {
        const n = which ? which.length : mesh.position.length / 3, c = new Float32Array(3 * n);
        if (!hot && !own) {  // one colour: nothing to ask of each vertex
          for (let v = 0; v < 3 * n; v += 3) { c[v] = rgb[0]; c[v + 1] = rgb[1]; c[v + 2] = rgb[2]; }
          return c;
        }
        for (let v = 0; v < n; v++) c.set(of(which ? which[v] : v), 3 * v);
        return c;
      };
      if (m.style === "mesh") {
        const wire = m.drawn.wires[k] || (m.drawn.wires[k] = wireframe(mesh));
        const layer = emptyLayer(1, 0, false);
        layer.lines = { position: wire.position, color: paint(wire.vertex) };
        out.push(layer);
      } else {
        const layer = emptyLayer(Math.min(m.alpha, 0.999), 1, false);  // its own layer, even at full strength
        layer.mesh = { position: mesh.position, normal: mesh.normal, color: paint(null), index: mesh.index };
        out.push(layer);
      }
    });
  }
  return out;
}

// a surface representation's mesh: made again when its atoms move, or its coloring,
// atoms, the resolution or the probe's radius change.  Electrostatic and hydrophobic color it by property;
// a color name paints it that color, anything else leaves it plain
function surfaceOf(m, rep) {
  const grid = state.surfaceGrid, probe = state.surfaceProbe, s = rep.mesh;
  const kind = ["electrostatic", "hydrophobic"].includes(rep.color) ? rep.color : "plain";
  if (s && s.pos === m.pos && s.version === rep.version && s.grid === grid && s.probe === probe && s.color === rep.color) return s.mesh;
  const t0 = performance.now();
  const ids = repIds(rep);
  if (!ids.length) return null;
  const mesh = surface(m, ids, kind, grid, probe);
  const c = kind === "plain" ? named(rep.color) : null;
  if (c) for (let v = 0; v < mesh.color.length; v += 3) { mesh.color[v] = c[0]; mesh.color[v + 1] = c[1]; mesh.color[v + 2] = c[2]; }
  rep.mesh = { pos: m.pos, version: rep.version, grid, probe, color: rep.color, mesh };
  if (performance.now() - t0 > 2000) message(`surface: ${mesh.index.length / 3} triangles in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
  return mesh;
}

// the scene: each shown model's representations, one drawing each, then the
// selection's highlight where no representation draws a selected atom
function modelItems(m) {
  const st = m.state, topo = m.topo, n = topo.natoms, R = topo.residues;
  const nres = R.name.length;
  aggregate(m);
  const none = new Uint8Array(n), noRibbon = new Uint8Array(nres);
  // a picture leaves out the selection's highlight, as does (sel) unticked
  const selected = state.picture || state.selHidden ? none : st.sel;
  const drawn = new Uint8Array(n), traced = new Uint8Array(n), items = [];
  const base = { topo, pos: m.pos, ss: m.ss };
  const look = rep => ({ alpha: repAlpha(rep), shine: repShine(rep) });
  // atoms left out of clipping are a drawing of their own (a layer the planes leave
  // whole); a bond from one to a clipped atom is drawn half by each, as between
  // representations
  const nc = st.noclip, free = nc.some(x => x);
  const part = (mask, keep) => { const out = new Uint8Array(n); for (let a = 0; a < n; a++) if (mask[a] && !!nc[a] === keep) out[a] = 1; return out; };
  // what the model draws, across its representations: a bond between two of them is
  // drawn half by each (geometry.js)
  const reach = new Uint8Array(n);
  for (const rep of m.reps) {
    if (!rep.on || rep.style === "surface") continue;
    // a ribbon draws one atom of a residue, the one it is traced through: half a bond to
    // any other (a backbone's CA to the CB left out, a C to the next N) ends in mid-air,
    // a cylinder out of nowhere.  A side chain over the ribbon still meets it, at its CA
    if (isRibbon(rep)) {
      for (const r of repResidues(m, rep)) {
        if (R.trace[r] >= 0) reach[R.trace[r]] = 1;
        for (const t of m.topo.strandAtoms[r] || []) reach[t] = 1;
      }
      continue;
    }
    for (let a = 0; a < n; a++) if (rep.mask[a] && visibleAtom(m, a)) reach[a] = 1;
  }
  for (const rep of m.reps) {
    if (!rep.on) continue;
    if (rep.style === "surface") {
      const mesh = surfaceOf(m, rep);
      // a surface is one skin: left out of clipping when every atom under it is
      const whole = free && rep.mask.every((x, a) => !x || nc[a]);
      if (mesh) items.push({ ...base, ...look(rep), noclip: whole, state: { show: none, style: none, rgb: null, sel: none, ribbon: noRibbon }, surface: mesh });
      continue;
    }
    if (isRibbon(rep)) {
      const ribbon = new Uint8Array(nres), sel = new Uint8Array(n);
      for (const r of repResidues(m, rep)) {
        ribbon[r] = 1;
        for (const t of R.trace[r] >= 0 ? [R.trace[r]] : m.topo.strandAtoms[r]) { traced[t] = 1; sel[t] = selected[t]; }
      }
      // (a ribbon is one piece, clipped unless every residue of it is left out)
      const whole = free && ribbon.every((x, r) => !x || (R.trace[r] >= 0 ? nc[R.trace[r]] : m.topo.strandAtoms[r].every(t => nc[t])));
      items.push({ ...base, ...look(rep), noclip: whole, state: { show: none, style: none, rgb: null, sel, ribbon, ribbonRGB: rep.rgb, ribbonStyle: rep.style } });
      continue;
    }
    // shown atoms, through the hydrogen filter
    const show = new Uint8Array(n), sel = new Uint8Array(n);
    for (let a = 0; a < n; a++) if (rep.mask[a] && visibleAtom(m, a)) { show[a] = 1; drawn[a] = 1; sel[a] = selected[a]; }
    const style = new Uint8Array(n).fill(ATOM_STYLE[rep.style]);
    if (!free) { items.push({ ...base, ...look(rep), state: { show, style, rgb: rep.rgb, sel, ribbon: noRibbon, reach, size: rep.size } }); continue; }
    for (const keep of [false, true]) {
      const mine = part(show, keep);
      if (mine.some(x => x)) items.push({ ...base, ...look(rep), noclip: keep, state: { show: mine, style, rgb: rep.rgb, sel: part(sel, keep), ribbon: noRibbon, reach, size: rep.size } });
    }
  }
  // the selected atoms nothing draws: a pink ball each; contacts, bonds and meters dashed
  const loose = new Uint8Array(n);
  for (let a = 0; a < n; a++) loose[a] = selected[a] && !drawn[a] && !traced[a] ? 1 : 0;
  const dashes = [];
  // a design's contacts end on its receptor's atoms (a model of their own, drawn or not)
  if (state.contacts) for (const [i, j, , r] of m.contacts || []) {
    const other = r === undefined ? m : state.models[r];
    if (other?.pos && (other === m || other.shown)) dashes.push([...xyz(m, i), ...xyz(other, j), ...CONTACT_COLOR]);
  }
  if (state.hbonds) for (const [i, j] of m.hbonds || []) dashes.push([...xyz(m, i), ...xyz(m, j), ...HBOND_COLOR]);
  for (const meter of state.meters) {
    if (meter.model !== m) continue;
    const a = meter.atoms;
    for (let k = 0; k + 1 < a.length; k++) dashes.push([...xyz(m, a[k]), ...xyz(m, a[k + 1]), ...METER_COLOR]);
  }
  items.push({ ...base, state: { show: none, style: none, rgb: null, sel: loose, ribbon: noRibbon }, dashes });
  m.drawn = drawn;
  return items;
}

function rebuild() {
  const models = shownModels();
  app.onRebuild?.(models);  // a change in how they look is a step to undo
  const scene = buildScene(models.flatMap(modelItems));
  showSummary();
  if (state.cell) {
    const extra = models.flatMap(m => cellLines(m.box, m.topo?.box_origin));
    if (extra.length) {
      boxSticks(scene.layers[0], extra);  // the opaque, plain layer
      takeIn(extra);
    }
  }
  // the membrane guides go in as their own see-through layers, after the opaque ones
  if (state.membrane) scene.layers.push(...membraneGuides(models, state.membrane));
  state.sceneRest = scene.layers.slice();  // all but the maps: kept for redrawMaps
  withMaps(scene);
  renderer.setScene(scene);
  makeLabels();
  draw();
}

// the density maps' layers into a scene of everything else
function withMaps(scene) {
  const maps = mapLayers();
  if (maps.length) {  // lines are solid: before whatever is see-through, as the renderer expects
    scene.layers.push(...maps);
    scene.layers = [...scene.layers.filter(l => l.alpha >= 1), ...scene.layers.filter(l => l.alpha < 1)];
  }
}

// The scene again when only a density map changed (its level, its look): the models
// are neither built again nor sent to the card again, which is most of what a
// rebuild costs and what a level being dragged cannot wait for.
function redrawMaps() {
  if (!state.sceneRest) { rebuild(); return; }
  const scene = { layers: state.sceneRest.slice() };
  withMaps(scene);
  renderer.setScene(scene);
  draw();
}

const xyz = (m, a) => [m.pos[3 * a], m.pos[3 * a + 1], m.pos[3 * a + 2]];

// a picture: the scene drawn in detail (rounder sticks and ribbons, lines as sticks),
// without the selection's highlight; ``draw(renderer)`` makes it, then the screen's is back
function withPictureScene(draw) {
  state.picture = true;
  setDetail(2); renderer.detail = 2;
  try {
    rebuild();
    return draw(renderer);
  } finally {
    state.picture = false;
    setDetail(1); renderer.detail = 1;
    rebuild();
  }
}

// many pictures (a movie): the detailed scene stays while ``work(renderer)`` goes
// through them, whatever it changes on the way (the frame, the camera)
async function withPictureScenes(work) {
  state.picture = true;
  renderer.holding = true;  // the pictures' targets, until the last one
  setDetail(2); renderer.detail = 2;
  try {
    rebuild();
    return await work(renderer);
  } finally {
    renderer.holding = false; renderer.release();
    state.picture = false;
    setDetail(1); renderer.detail = 1;
    rebuild();
  }
}

// --- labels: atom labels, meters, pocket numbers ------------------------------------

function labelText(m, a) {
  const { atoms: A, residues: R } = m.topo, r = A.residue[a];
  switch (state.labelMode) {
    case "element": return A.element[a];
    case "residue": return `${R.name[r]}${R.resid[r]}`;
    case "charge": return A.charge[a] ? `${A.charge[a] > 0 ? "+" : ""}${A.charge[a]}` : "";
    default: return A.name[a];
  }
}

function addLabel(at, text, cls = "") {
  const div = document.createElement("div");
  div.className = `label ${cls}`;
  div.textContent = text;
  div.dataset.at = JSON.stringify(at);
  $("labels").appendChild(div);
}

function makeLabels() {
  $("labels").innerHTML = "";
  let count = 0;
  for (const m of shownModels()) {
    if (m.label && state.pocketNumbers) addLabel(bounds(m, m.labelIds?.length ? m.labelIds : range(m.topo.natoms))[0], m.label, "pocket");
    // the binding sites found over its trajectory (Analyze | Binding Sites), numbered as listed
    if (state.siteNumbers) for (const [k, s] of (m.sites?.sites || []).entries()) addLabel(s.center, `site ${k}`, "pocket");
    const lab = m.state.labels;
    for (let a = 0; a < lab.length && count < 600; a++) {
      if (lab[a] && m.drawn[a]) { addLabel(xyz(m, a), labelText(m, a)); count++; }
    }
  }
  for (const meter of state.meters) {
    if (!meter.model.shown || meter.model.closed) continue;
    const { value, at } = measure(meter.model, meter.atoms);
    addLabel(at, meter.atoms.length === 2 ? value.toFixed(2) : `${value.toFixed(1)}°`, "meter");
  }
}

function placeLabels() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  for (const div of $("labels").children) {
    const v = camera.toView(JSON.parse(div.dataset.at));
    if (v[2] >= -0.5) { div.style.display = "none"; continue; }
    const [x, y] = camera.screen(v, w, h);
    div.style.display = "";
    div.style.left = `${x}px`;
    div.style.top = `${y}px`;
  }
  app.onDraw?.();  // the view was drawn: what follows it (the Clipping panel's side view)
}

// a distance (2 atoms), angle (3) or dihedral (4) and where to write it
function measure(m, atoms) {
  const p = atoms.map(a => xyz(m, a));
  const sub = (u, v) => u.map((x, d) => x - v[d]);
  const dot = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
  const crs = (u, v) => [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
  const len = u => Math.hypot(...u);
  const mid = (u, v) => u.map((x, d) => (x + v[d]) / 2);
  if (p.length === 2) return { value: len(sub(p[1], p[0])), at: mid(p[0], p[1]) };
  if (p.length === 3) {
    const u = sub(p[0], p[1]), v = sub(p[2], p[1]);
    return { value: Math.acos(Math.max(-1, Math.min(1, dot(u, v) / len(u) / len(v)))) * 180 / Math.PI, at: p[1] };
  }
  const b0 = sub(p[0], p[1]), b1 = sub(p[2], p[1]), b2 = sub(p[3], p[2]);
  const n1 = b1.map(x => x / len(b1));
  const v = sub(b0, n1.map(x => x * dot(b0, n1))), w = sub(b2, n1.map(x => x * dot(b2, n1)));
  return { value: Math.atan2(dot(crs(n1, v), w), dot(v, w)) * 180 / Math.PI, at: mid(p[1], p[2]) };
}

// --- camera ---------------------------------------------------------------------

function bounds(model, ids) {
  const { pos } = model;
  const c = [0, 0, 0];
  for (const a of ids) for (let d = 0; d < 3; d++) c[d] += pos[3 * a + d] / ids.length;
  let r = 0;
  for (const a of ids) r = Math.max(r, Math.hypot(pos[3 * a] - c[0], pos[3 * a + 1] - c[1], pos[3 * a + 2] - c[2]));
  return [c, r];
}

let flight = 0;
function flyTo(center, radius, ms = 400) {
  const from = { center: camera.center.slice(), distance: camera.distance, radius: camera.radius };
  const to = new Camera();
  to.fit(center, radius, canvas.clientWidth / canvas.clientHeight);
  const start = performance.now(), id = ++flight;
  camera.pivot = null;
  const step = now => {
    if (id !== flight) return;
    const x = Math.min((now - start) / ms, 1), e = x * x * (3 - 2 * x);
    camera.center = from.center.map((v, d) => v + (to.center[d] - v) * e);
    camera.distance = from.distance * Math.pow(to.distance / from.distance, e);
    camera.radius = from.radius + (to.radius - from.radius) * e;
    renderer.draw(camera);
    placeLabels();
    if (x < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}
const stopFlight = () => { flight++; };

// a view kept (the v1, v2 ... at the bottom left): where the camera is, not what is drawn
const cameraView = () => ({ rot: camera.rot.slice(), center: camera.center.slice(), distance: camera.distance,
                            radius: camera.radius, ortho: camera.ortho, zclip: camera.zclip.slice(),
                            pivot: camera.pivot ? camera.pivot.slice() : null });
// a rotation (row-major 3x3) as a quaternion [w, x, y, z], and back
function quaternion(m) {
  const t = m[0] + m[4] + m[8];
  let q;
  if (t > 0) { const s = 2 * Math.sqrt(t + 1); q = [s / 4, (m[7] - m[5]) / s, (m[2] - m[6]) / s, (m[3] - m[1]) / s]; }
  else if (m[0] > m[4] && m[0] > m[8]) { const s = 2 * Math.sqrt(1 + m[0] - m[4] - m[8]); q = [(m[7] - m[5]) / s, s / 4, (m[1] + m[3]) / s, (m[2] + m[6]) / s]; }
  else if (m[4] > m[8]) { const s = 2 * Math.sqrt(1 + m[4] - m[0] - m[8]); q = [(m[2] - m[6]) / s, (m[1] + m[3]) / s, s / 4, (m[5] + m[7]) / s]; }
  else { const s = 2 * Math.sqrt(1 + m[8] - m[0] - m[4]); q = [(m[3] - m[1]) / s, (m[2] + m[6]) / s, (m[5] + m[7]) / s, s / 4]; }
  return q;
}
function rotationOf([w, x, y, z]) {
  return [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
          2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
          2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)];
}
// turn, move and zoom to a kept view, the short way round
function flyToView(view, ms = 450) {
  const from = cameraView(), id = ++flight;
  const qa = quaternion(from.rot);
  let qb = quaternion(view.rot);
  let cos = qa.reduce((s, v, k) => s + v * qb[k], 0);
  if (cos < 0) { qb = qb.map(v => -v); cos = -cos; }
  const angle = Math.acos(Math.min(cos, 1));
  camera.ortho = view.ortho;
  camera.pivot = null;
  const start = performance.now();
  const step = now => {
    if (id !== flight) return;
    const x = ms > 0 ? Math.min((now - start) / ms, 1) : 1, e = x * x * (3 - 2 * x);
    if (x >= 1) {
      Object.assign(camera, { rot: view.rot.slice(), center: view.center.slice(), distance: view.distance,
                              radius: view.radius, zclip: view.zclip.slice(), pivot: view.pivot ? view.pivot.slice() : null });
    } else {
      const sa = angle > 1e-4 ? Math.sin((1 - e) * angle) / Math.sin(angle) : 1 - e;
      const sb = angle > 1e-4 ? Math.sin(e * angle) / Math.sin(angle) : e;
      const q = qa.map((v, k) => sa * v + sb * qb[k]), len = Math.hypot(...q);
      camera.rot = rotationOf(q.map(v => v / len));
      camera.center = from.center.map((v, d) => v + (view.center[d] - v) * e);
      camera.distance = from.distance * Math.pow(view.distance / from.distance, e);
      camera.radius = from.radius + (view.radius - from.radius) * e;
      camera.zclip = from.zclip.map((v, d) => v + (view.zclip[d] - v) * e);
    }
    renderer.draw(camera);
    placeLabels();
    if (x < 1) requestAnimationFrame(step);
    else app.clipChanged?.();
  };
  requestAnimationFrame(step);
}

// the atoms drawn, as flat xyz (subsampled), for fitting the view
function drawnXYZ(only = null) {
  const out = [];
  for (const m of shownModels()) {
    const n = m.topo.natoms, every = Math.max(1, Math.floor(n / 5000));
    const ribbonAtoms = new Set(m.topo.residues.trace.filter((t, r) => t >= 0 && m.state.ribbon[r]));
    for (const [r, ts] of Object.entries(m.topo.strandAtoms)) if (m.state.ribbon[r]) for (const t of ts) ribbonAtoms.add(t);
    for (let a = 0; a < n; a += only ? 1 : every) {
      if (only ? !only.has(`${m.index}:${a}`) : !(m.drawn?.[a] || ribbonAtoms.has(a))) continue;
      out.push(...xyz(m, a));
    }
  }
  if (!out.length && !only) for (const m of shownModels()) out.push(...m.pos);
  // a ticked box is framed with the atoms, as it is drawn with them
  if (!only && state.cell) for (const m of shownModels()) out.push(...cellLines(m.box, m.topo?.box_origin));
  // a map and nothing else: the view frames its grid
  if (!out.length && !only) for (const m of state.maps) if (m.shown && !m.closed) out.push(...corners(m.counts, m.origin, m.delta));
  return out;
}

// The box as a stick along each edge (cellLines' pairs of ends).  A line is one pixel
// wide, and its grey came out dark under the outlines, so the box was hard to see:
// sticks a 250th of its longest edge across (0.25 to 2 A), light on a dark background
// and dark on a light one.
function boxSticks(layer, ends) {
  const n = ends.length / 6, a = [], b = [], radius = [], color = [];
  let longest = 0;
  for (let k = 0; k < 6 * n; k += 6)
    longest = Math.max(longest, Math.hypot(ends[k + 3] - ends[k], ends[k + 4] - ends[k + 1], ends[k + 5] - ends[k + 2]));
  const r = Math.min(Math.max(longest / 250, 0.25), 2), bg = renderer.background || [0, 0, 0];
  const ink = bg[0] + bg[1] + bg[2] > 1.5 ? 0.3 : 0.85;
  const clip = [];  // an edge is clipped (by residue) where its middle is
  for (let k = 0; k < 6 * n; k += 6) {
    a.push(ends[k], ends[k + 1], ends[k + 2]); b.push(ends[k + 3], ends[k + 4], ends[k + 5]);
    radius.push(r); color.push(ink, ink, ink);
    clip.push((ends[k] + ends[k + 3]) / 2, (ends[k + 1] + ends[k + 4]) / 2, (ends[k + 2] + ends[k + 5]) / 2);
  }
  const more = (old, add) => { const out = new Float32Array(old.length + add.length); out.set(old); out.set(add, old.length); return out; };
  const c = layer.cylinders;
  layer.cylinders = { a: more(c.a, a), b: more(c.b, b), radius: more(c.radius, radius), color: more(c.color, color),
                      ...(c.clip ? { clip: more(c.clip, clip) } : {}) };
}

// The clipping planes and the fog reach as far as the scene's radius around the view's
// center, and the atoms set it.  A box reaches further -- a slab's is mostly vacuum, its
// far face 20 nm past the atoms -- and was clipped away, so a ticked Box drew nothing;
// while it is drawn, the radius takes in its corners too.  The view itself stays put.
function takeIn(flat) {
  const c = camera.center;
  for (let k = 0; k < flat.length; k += 3)
    camera.radius = Math.max(camera.radius, Math.hypot(flat[k] - c[0], flat[k + 1] - c[1], flat[k + 2] - c[2]));
}

function sphereOf(flat) {
  const n = flat.length / 3;
  if (!n) return [[0, 0, 0], 10];
  const c = [0, 0, 0];
  for (let a = 0; a < n; a++) for (let d = 0; d < 3; d++) c[d] += flat[3 * a + d] / n;
  let r = 0;
  for (let a = 0; a < n; a++) r = Math.max(r, Math.hypot(flat[3 * a] - c[0], flat[3 * a + 1] - c[1], flat[3 * a + 2] - c[2]));
  return [c, r + 2];
}

// Center: the selected atoms, else everything drawn
function centerView(animate = true) {
  const sel = selection();
  const keys = sel.length ? new Set(sel.flatMap(([m, ids]) => ids.map(a => `${m.index}:${a}`))) : null;
  const [c, r] = sphereOf(drawnXYZ(keys));
  if (animate) flyTo(c, Math.max(r, 6));
  else { camera.fit(c, Math.max(r, 6), canvas.clientWidth / canvas.clientHeight); draw(); }
}

// everything drawn in view, turned as it is (Fit All)
function viewAll() {
  const [c, r] = sphereOf(drawnXYZ());
  flyTo(c, Math.max(r, 6));
}

function resetView() {
  stopFlight();
  camera.orient(drawnXYZ());
  camera.pivot = null;
  camera.fit(...sphereOf(drawnXYZ()), canvas.clientWidth / canvas.clientHeight);
  draw();
}

// the point under screen (x, y), in the plane through the view's center facing the eye
function unproject(x, y) {
  const r = camera.rot, scale = 2 * camera.distance * Math.tan(camera.fov / 2) / canvas.clientHeight;
  const vx = (x - canvas.clientWidth / 2) * scale, vy = -(y - canvas.clientHeight / 2) * scale;
  return [0, 1, 2].map(d => camera.center[d] + r[d] * vx + r[3 + d] * vy);
}

// of a bond's two atoms, the one nearer screen (x, y)
function nearerAtom(m, atoms, x, y) {
  const project = projector();
  const d = a => { const p = project(m, a); return p ? Math.hypot(p[0] - x, p[1] - y) : Infinity; };
  return d(atoms[0]) <= d(atoms[1]) ? atoms[0] : atoms[1];
}

// --- picking -----------------------------------------------------------------------

// a function giving an atom's [screen x, screen y, view z, pixels per Å], or null
function projector() {
  const w = canvas.clientWidth, h = canvas.clientHeight, [near, far] = camera.clip(), [front] = camera.range();
  const r = camera.rot, c = camera.center, dist = camera.distance;
  return (m, a) => {
    const px = m.pos[3 * a] - c[0], py = m.pos[3 * a + 1] - c[1], pz = m.pos[3 * a + 2] - c[2];
    const vz = r[6] * px + r[7] * py + r[8] * pz - dist;
    // clipped away (an atom left out of clipping: only when behind the eye's own plane)
    if (m.state.noclip[a] ? vz > -front : vz > -near || vz < -far) return null;
    const v = [r[0] * px + r[1] * py + r[2] * pz, r[3] * px + r[4] * py + r[5] * pz, vz];
    const [sx, sy, scale] = camera.screen(v, w, h);
    return [sx, sy, vz, scale];
  };
}

const pickable = (m, a) => state.masks[m.topo.atoms.class[a]];

// what is under (x, y): {model, atom}, {model, atoms: [i, j]} for a bond, {model,
// residue} for a ribbon, or null.  An atom wins only inside what is drawn of it (its
// ball, or a stick's joint), so a click along a bond picks the bond: the torsion
const SIZE = { atoms: [0, 0.2, 0.25, 0.25, 1], beads: [0, 0.6, 0.5, 0.5, 1] };  // per style; x radius for balls, space
function drawnRadius(m, a) {
  const st = m.state.style[a], s = (m.topo.cg ? SIZE.beads : SIZE.atoms)[st];
  if (st !== STYLE.line && m.state.size?.[a] > 0) return m.state.size[a];  // set by hand (size)
  if (st === STYLE.ballline || st === STYLE.ballstick || st === STYLE.space) return s * m.topo.atoms.radius[a];
  return m.state.sel[a] ? Math.max(s, 0.35) : s;
}
// how far (Å) from a ribbon's trace a click still picks it: about a helix's half width;
// the trace breaks where the ribbon does (geometry.js's MAXGAP)
const RIBBON_REACH = 1.1, MAXGAP = { 1: 4.6, 2: 8.5 };
function pick(x, y) {
  const project = projector();
  let atom = null, atomZ = -Infinity, loose = null, looseD = 7, ribbon = null, ribbonZ = -Infinity;
  for (const m of shownModels()) {
    const R = m.topo.residues;
    for (let a = 0; a < m.topo.natoms; a++) {
      const drawn = m.drawn[a], r = m.topo.atoms.residue[a];
      const onRibbon = !drawn && state.masks[3] && R.trace[r] === a && m.state.ribbon[r];
      if (!drawn && !onRibbon) continue;
      if (drawn && !pickable(m, a)) continue;
      const p = project(m, a);
      if (!p) continue;
      const d = Math.hypot(p[0] - x, p[1] - y);
      if (onRibbon) continue;  // the ribbon is picked along its trace, below
      const inside = Math.max(3, drawnRadius(m, a) * p[3]);
      if (d < inside && p[2] > atomZ) { atom = { model: m, atom: a }; atomZ = p[2]; }
      if (d < looseD) { loose = { model: m, atom: a }; looseD = d; }
    }
  }
  if (atom) return atom;
  // a ribbon: the click within its width of the trace between two residues picks the
  // nearer of them, the frontmost ribbon winning
  if (state.masks[3]) for (const m of shownModels()) {
    const R = m.topo.residues;
    // a ribbon whose atoms are drawn is picked as atoms, not as a ribbon -- unless
    // the only thing drawing them is the representation a selection brings up, which
    // would otherwise take the residue you just picked out of the picker
    const onlyPicked = a => m.reps.some(rep => rep.on && rep.selResidues && rep.mask[a])
      && !m.reps.some(rep => rep.on && !rep.selResidues && !isRibbon(rep)
                             && rep.style !== "surface" && rep.mask[a]);  // fmt: skip
    const on = r => r >= 0 && r < R.trace.length && R.trace[r] >= 0 && m.state.ribbon[r]
      && (!m.drawn[R.trace[r]] || onlyPicked(R.trace[r]));
    for (let r = 0; r < R.trace.length; r++) {
      if (!on(r)) continue;
      const p = project(m, R.trace[r]);
      if (!p) continue;
      const reach = Math.max(5, RIBBON_REACH * p[3]);
      // the residue's own stretch: half way to each traced neighbour in its chain
      for (const q of [r - 1, r + 1]) {
        const joined = on(q) && R.chain[q] === R.chain[r] && R.kind[q] === R.kind[r]
          && Math.hypot(...[0, 1, 2].map(k => m.pos[3 * R.trace[q] + k] - m.pos[3 * R.trace[r] + k])) <= (MAXGAP[R.kind[r]] ?? 4.6);
        const n = joined ? project(m, R.trace[q]) : null;
        const e = n ? [(p[0] + n[0]) / 2, (p[1] + n[1]) / 2, (p[2] + n[2]) / 2] : p;
        const dx = e[0] - p[0], dy = e[1] - p[1], len2 = dx * dx + dy * dy;
        const t = len2 ? Math.max(0, Math.min(1, ((x - p[0]) * dx + (y - p[1]) * dy) / len2)) : 0;
        const d = Math.hypot(p[0] + t * dx - x, p[1] + t * dy - y), z = p[2] + t * (e[2] - p[2]);
        if (d < reach && z > ribbonZ) { ribbon = { model: m, residue: r }; ribbonZ = z; }
      }
    }
  }
  // a bond: the click near its drawn line or stick
  let bond = null, bestD = Infinity;
  for (const m of shownModels()) {
    const B = m.topo.bonds;
    for (let k = 0; k < B.i.length; k++) {
      const i = B.i[k], j = B.j[k];
      if (!m.drawn[i] || !m.drawn[j] || !pickable(m, i) || !pickable(m, j)) continue;
      const p = project(m, i), q = project(m, j);
      if (!p || !q) continue;
      const dx = q[0] - p[0], dy = q[1] - p[1], len2 = dx * dx + dy * dy || 1;
      const t = Math.max(0, Math.min(1, ((x - p[0]) * dx + (y - p[1]) * dy) / len2));
      const d = Math.hypot(p[0] + t * dx - x, p[1] + t * dy - y);
      const reach = Math.max(4, 0.3 * (p[3] + q[3]) / 2);
      if (d < reach && d < bestD) { bestD = d; bond = { model: m, atoms: [i, j] }; }
    }
  }
  return bond || ribbon || loose;
}

// atoms (and ribbon residues) drawn inside a screen rectangle: [[model, ids], ...]
function inRect(x0, y0, x1, y1) {
  const project = projector(), out = [];
  for (const m of shownModels()) {
    const ids = [], R = m.topo.residues;
    for (let a = 0; a < m.topo.natoms; a++) {
      const r = m.topo.atoms.residue[a];
      const ribbon = state.masks[3] && R.trace[r] === a && m.state.ribbon[r];
      if (!(m.drawn[a] && pickable(m, a)) && !ribbon) continue;
      const p = project(m, a);
      if (!p || p[0] < x0 || p[0] > x1 || p[1] < y0 || p[1] > y1) continue;
      if (m.drawn[a]) ids.push(a);
      else ids.push(...m.topo.residueAtoms[r]);
    }
    if (ids.length) out.push([m, ids]);
  }
  return out;
}

// --- moving the selected atoms (Alt + mouse) ------------------------------------------

let moving = null;

function beginMove() {
  const sel = selection();
  if (!sel.length) return false;
  const [m, picked] = sel[0];
  if (!m.topo.editable) { message("this model cannot be edited", true); return false; }
  m.pos = m.pos.slice();  // a working copy: the cached frame stays as it was
  moving = { model: m, ids: withHydrogens(m, picked), start: m.pos.slice() };
  return true;
}

// The atoms to move with `ids`: a hydrogen goes where the atom it is on goes.  With the
// nonpolar hydrogens hidden they are not in a selection made in the view, and left behind
// they are bonds stretched across the screen.  A hydrogen selected by itself moves alone.
function withHydrogens(m, ids) {
  const B = m.topo.bonds, el = m.topo.atoms.element, on = new Uint8Array(m.topo.natoms);
  for (const a of ids) on[a] = 1;
  const more = [];
  for (let k = 0; k < B.i.length; k++) {
    for (const [h, heavy] of [[B.i[k], B.j[k]], [B.j[k], B.i[k]]]) {
      if (el[h] === "H" && el[heavy] !== "H" && on[heavy] && !on[h]) { on[h] = 1; more.push(h); }
    }
  }
  return more.length ? [...ids, ...more] : ids;
}

// rotate the selected atoms about their center: view-space axis and angle
function rotateSelected(ax, ay, az, angle) {
  if (!moving) return;
  const m = moving.model, ids = moving.ids, r = camera.rot;
  // the axis in world space
  const w = [0, 1, 2].map(d => r[d] * ax + r[3 + d] * ay + r[6 + d] * az);
  const n = Math.hypot(...w) || 1;
  const u = w.map(x => x / n);
  const c = [0, 0, 0];
  for (const a of ids) for (let d = 0; d < 3; d++) c[d] += m.pos[3 * a + d] / ids.length;
  const cs = Math.cos(angle), sn = Math.sin(angle);
  for (const a of ids) {
    const v = [0, 1, 2].map(d => m.pos[3 * a + d] - c[d]);
    const dot = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    const cr = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    for (let d = 0; d < 3; d++) m.pos[3 * a + d] = c[d] + v[d] * cs + cr[d] * sn + u[d] * dot * (1 - cs);
  }
  rebuild();
}

// translate the selected atoms by (dx, dy) screen pixels, or dz along the view
function translateSelected(dx, dy, dz = 0) {
  if (!moving) return;
  const m = moving.model, r = camera.rot;
  const scale = 2 * camera.distance * Math.tan(camera.fov / 2) / canvas.clientHeight;
  const v = [dx * scale, -dy * scale, dz * scale];
  const w = [0, 1, 2].map(d => r[d] * v[0] + r[3 + d] * v[1] + r[6 + d] * v[2]);
  for (const a of moving.ids) for (let d = 0; d < 3; d++) m.pos[3 * a + d] += w[d];
  rebuild();
}

// set the moving side of a dihedral to `angle` (a preview: commit with set_dihedral)
function turnDihedral(d, angle) {
  const m = d.model, p = d.base, [, b, c] = d.atoms;
  const B = xyzOf(p, b), C = xyzOf(p, c);
  let ax = C.map((x, k) => x - B[k]);
  const n = Math.hypot(...ax);
  ax = ax.map(x => x / n);
  const t = d.sign * (angle - d.angle) * Math.PI / 180, cs = Math.cos(t), sn = Math.sin(t);
  const out = p.slice();
  for (const a of d.moving) {
    const v = [0, 1, 2].map(k => p[3 * a + k] - C[k]);
    const dot = ax[0] * v[0] + ax[1] * v[1] + ax[2] * v[2];
    const cr = [ax[1] * v[2] - ax[2] * v[1], ax[2] * v[0] - ax[0] * v[2], ax[0] * v[1] - ax[1] * v[0]];
    for (let k = 0; k < 3; k++) out[3 * a + k] = C[k] + v[k] * cs + cr[k] * sn + ax[k] * dot * (1 - cs);
  }
  m.pos = out;
  rebuild();
}
const xyzOf = (p, a) => [p[3 * a], p[3 * a + 1], p[3 * a + 2]];

async function endMove() {
  if (!moving) return;
  const { model: m, ids } = moving;
  moving = null;
  const flat = [];
  for (const a of ids) flat.push(...xyz(m, a));
  try {
    await post("api/set_positions", { m: m.index, atoms: ids, xyz: flat });
    await app.reloadModel(m, false);  // through the app: an edit for Undo
  } catch (e) {
    message(e.message, true);
  }
}

// --- frames ----------------------------------------------------------------------

function updatePlayer() {
  const n = nframes();
  $("player").hidden = n < 2;
  $("slider").max = n - 1;
  if (state.frame >= n) state.frame = n - 1;
  $("slider").value = state.frame;
  $("frame-label").textContent = `frame ${state.frame + 1} / ${n}`;
}

async function refreshContacts() {
  if (state.hbonds) await refreshHbonds();
  if (!state.contacts) return;
  await Promise.all(shownModels().map(async m => {
    const i = Math.min(state.frame, m.topo.nframes - 1);
    try { m.contacts = (await getJSON(`api/contacts?m=${m.index}&i=${i}`)).contacts; }
    catch (e) { m.contacts = []; }
  }));
}

// hydrogen bonds between two selections (Analyze | Hydrogen Bonds), in each shown model
async function refreshHbonds() {
  const { b, sel } = state.hbonds;
  let n = 0, how = "";
  const found = new Set();  // the methods of the models that found some
  await Promise.all(shownModels().map(async m => {
    const frame = Math.min(state.frame, m.topo.nframes - 1);
    const a = sel ? selected(m) : state.hbonds.a;  // the selection: in the models that have one
    if (sel && !a.length) { m.hbonds = []; return; }
    try {
      const out = await post("api/hbonds", { m: m.index, a, b, frame });
      m.hbonds = out.pairs; n += out.pairs.length;
      if (out.pairs.length) found.add(out.method); else how = how || out.method;
    } catch (e) { m.hbonds = []; how = e.message; }
  }));
  return { n, how: found.size ? [...found].join("; ") : how };
}

async function setFrame(i) {
  const n = nframes();
  i = ((i % n) + n) % n;
  if (state.loading) { state.pending = i; return; }
  state.loading = true;
  try {
    await Promise.all(shownModels().map(async m => {
      const k = Math.min(i, m.topo.nframes - 1);
      const f = await drawnFrame(m, k);
      if (state.ssEachFrame) m.ss = (await getJSON(`api/ss?m=${m.index}&i=${k}`)).ss;
      m.pos = f.pos; m.box = f.box;
    }));
    state.frame = i;
    await refreshContacts();
    updatePlayer();
    rebuild();
    app.onFrame();
  } catch (e) {
    message(e.message, true);
    state.playing = false;
  } finally {
    state.loading = false;
  }
  if (state.pending !== null) {
    const p = state.pending;
    state.pending = null;
    await setFrame(p);
  }
}

function stride() { return Math.max(1, parseInt($("stride").value) || 1); }

async function play() {
  state.playing = !state.playing;
  $("play").textContent = state.playing ? "⏸" : "▶";
  while (state.playing) {
    const t = performance.now();
    await setFrame(state.frame + stride());
    await new Promise(ok => setTimeout(ok, Math.max(0, 33 - (performance.now() - t))));
  }
  $("play").textContent = "▶";
}

// per residue, 0..1 along its chain's traced residues (spectrum colors)
function spectrum(topo) {
  const R = topo.residues, out = new Float32Array(R.chain.length);
  const byChain = new Map();
  R.chain.forEach((c, r) => { if (!byChain.has(c)) byChain.set(c, []); byChain.get(c).push(r); });
  for (const rs of byChain.values()) {
    const traced = rs.filter(r => R.trace[r] >= 0);
    const along = traced.length > 1 ? traced : rs;
    along.forEach((r, k) => { out[r] = along.length > 1 ? k / (along.length - 1) : 0; });
    let last = 0;
    const set = new Set(along);
    for (const r of rs) { if (set.has(r)) last = out[r]; else out[r] = last; }
  }
  return out;
}

// --- sessions: the page's state, saved with the models and put back ---------------------

const ARRAYS = { sel: Uint8Array, constraint: Uint8Array, labels: Uint8Array, noclip: Uint8Array };
function toB64(a) {
  const bytes = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
  let s = "";
  for (let k = 0; k < bytes.length; k += 0x8000) s += String.fromCharCode(...bytes.subarray(k, k + 0x8000));
  return btoa(s);
}
function fromB64(text, Type) {
  const s = atob(text), bytes = new Uint8Array(s.length);
  for (let k = 0; k < s.length; k++) bytes[k] = s.charCodeAt(k);
  return new Type(bytes.buffer);
}

function pageState() {
  const models = {};
  for (const m of live()) {
    if (!m.state) { models[m.index] = { shown: m.shown }; continue; }
    const st = {};
    for (const k of Object.keys(ARRAYS)) st[k] = toB64(m.state[k]);
    const reps = m.reps.map(r => ({ sel: r.sel, label: r.label, style: r.style, color: r.color, on: r.on,
                                    tinted: r.tinted, material: r.material, opacity: r.opacity,
                                    mask: toB64(r.mask), ...(r.custom ? { rgb: toB64(r.rgb) } : {}),
                                    ...(r.size ? { size: toB64(r.size) } : {}) }));
    models[m.index] = { shown: m.shown, color: m.color, tintAll: !!m.tintAll, natoms: m.topo.natoms, state: st, reps };
  }
  return {
    camera: { rot: camera.rot, center: camera.center, distance: camera.distance, radius: camera.radius,
              ortho: camera.ortho, zclip: camera.zclip, pivot: camera.pivot },
    theme: document.body.className, current: state.current, frame: state.frame, smooth: smoothing(),
    hydrogens: state.hydrogens, contacts: state.contacts, labelMode: state.labelMode, masks: state.masks,
    fog: renderer.fog, clipAtoms: !renderer.byResidue, cell: !!state.cell, axes: !!state.axes, membrane: state.membrane, views: state.views,
    meters: state.meters.map(x => ({ m: x.model.index, atoms: x.atoms })), models,
    // each open map's level and look, by its index (the grids are in the session file)
    maps: Object.fromEntries(state.maps.filter(m => !m.closed).map(m =>
      [m.index, { level: m.level, shown: m.shown, style: m.style, color: m.color, alpha: m.alpha, both: m.both, colorBy: m.colorBy }])),
  };
}

// a session saved when every atom had one style and one color: a representation
// for each style used, with the atoms' colors, and one for the ribbon
function repsFromAtoms(m, saved) {
  const show = fromB64(saved.show, Uint8Array), style = fromB64(saved.style, Uint8Array);
  const rgb = fromB64(saved.rgb, Float32Array), out = [];
  const names = { [STYLE.line]: "lines", [STYLE.stick]: "sticks", [STYLE.ballline]: "ballstick",
                  [STYLE.ballstick]: "ballstick", [STYLE.space]: "spheres" };
  for (const style_ of new Set(Object.values(names))) {
    const ids = range(show.length).filter(a => show[a] && names[style[a]] === style_);
    if (!ids.length) continue;
    const rep = makeRep(m, { ids, label: "atoms", style: style_ });
    rep.rgb.set(rgb.subarray(0, rep.rgb.length)); rep.custom = true;
    out.push(rep);
  }
  const ribbon = fromB64(saved.ribbon, Uint8Array), R = m.topo.residues;
  const traced = range(ribbon.length).filter(r => ribbon[r] && R.trace[r] >= 0);
  if (traced.length) {
    const rep = makeRep(m, { ids: traced.flatMap(r => m.topo.residueAtoms[r]), label: "ribbon",
                             style: saved.ribbonStyle === "tube" ? "tube" : "cartoon", color: "ss" });
    if (saved.ribbonRGB) rep.rgb.set(fromB64(saved.ribbonRGB, Float32Array).subarray(0, rep.rgb.length));
    out.unshift(rep);
  }
  return out;
}

let appliedPage = null;
async function restorePage(page) {
  if (!page || page === appliedPage) return;
  appliedPage = page;
  const offset = page.offset || 0;
  const where = old => offset + page.indices.indexOf(Number(old));
  for (const [old, saved] of Object.entries(page.models || {})) {
    const m = state.models[where(old)];
    if (!m) continue;
    m.shown = saved.shown;
    if (!saved.state) continue;
    await load(m);
    if (m.topo.natoms !== saved.natoms) continue;
    for (const [k, Type] of Object.entries(ARRAYS)) if (saved.state[k]) m.state[k] = fromB64(saved.state[k], Type);  // (noclip: newer sessions)
    m.color = saved.color; m.tintAll = !!saved.tintAll; m.autoColor = false;
    if (saved.reps) {
      m.reps = saved.reps.map(r => {
        const rep = makeRep(m, { mask: fromB64(r.mask, Uint8Array), sel: r.sel, label: r.label, style: r.style,
                                 color: r.color, on: r.on, tinted: r.tinted, material: r.material || "opaque",
                                 opacity: r.opacity ?? null });
        if (r.rgb) { rep.rgb = fromB64(r.rgb, Float32Array); rep.custom = true; }
        if (r.size) rep.size = fromB64(r.size, Float32Array);
        return rep;
      });
    } else if (saved.state.show) {
      m.reps = repsFromAtoms(m, saved.state);  // a session saved before representations
    }
    aggregate(m);
  }
  state.meters = (page.meters || []).map(x => ({ model: state.models[where(x.m)], atoms: x.atoms })).filter(x => x.model);
  for (const [old, saved] of Object.entries(page.maps || {})) {
    const at = (page.mapIndices || []).indexOf(Number(old));
    const map = at < 0 ? null : state.maps[(page.mapOffset || 0) + at];
    if (map) Object.assign(map, saved);
  }
  if (Object.keys(page.maps || {}).length) app.onMaps();
  Object.assign(state, { hydrogens: page.hydrogens ?? state.hydrogens, contacts: !!page.contacts,
                         labelMode: page.labelMode || state.labelMode, masks: page.masks || state.masks,
                         cell: !!page.cell, axes: !!page.axes, membrane: page.membrane || null,
                         views: page.views || [] });
  app.onViews?.();
  if (page.fog) Object.assign(renderer.fog, page.fog);
  renderer.byResidue = !page.clipAtoms;
  if (page.theme) app.setTheme?.(page.theme);
  const c = page.camera;
  if (c) Object.assign(camera, { rot: c.rot, center: c.center, distance: c.distance, radius: c.radius,
                                 ortho: c.ortho, zclip: c.zclip, pivot: c.pivot });
  if (page.current !== undefined && state.models[where(page.current)]) state.current = where(page.current);
  $("smooth").value = page.smooth || 0;
  await show(live().filter(m => m.shown));
  if (page.frame) await setFrame(page.frame);
}

// --- the app, as mouse.js and ui.js see it ------------------------------------------------

const app = {
  state, camera, renderer, canvas,
  getJSON, post, job, busy, message, atomLabel, residueLabel, setColorBy,
  live, shownModels, currentModel, load, show, solo, reloadModel, selectIds, newModel, applyReps,
  selected, selection, targets, select, clearSelection, visibleAtom, setNoClip, setSelectionColor, pocketSelection, pocketReps,
  rebuild, redraw, draw, flyTo, flyToView, cameraView, stopFlight, centerView, resetView, viewAll, bounds, measure, xyz,
  pick, inRect, unproject, nearerAtom, beginMove, rotateSelected, translateSelected, turnDihedral, endMove,
  setFrame, readAhead, play, nframes, frameOf, updatePlayer, refreshContacts, refreshHbonds, TOKEN,
  range, STYLE, pageState, restorePage, PYTHON, withPictureScene, withPictureScenes, addMaps, redrawMaps,
  REP_STYLES, MATERIALS, makeRep, colorRep, repIds, isRibbon, repStyle, repsChanged, aggregate, repAlpha,
  onSelection: () => {}, onModels: () => {}, onEmpty: () => {}, onReps: () => {}, onFrame: () => {}, onMaps: () => {},  // ui.js fills these in
};
app.STATIC = STATIC;
window.boonzaView = app;  // for scripting the page (and testing it)

// a few numbers about the whole view (pocket RMSD, burial, ...), top right, and
// under them the current model's own (a site's distance to the ligand, ...)
function showSummary() {
  const m = state.models[state.current];
  const own = m && m.shown ? m.summary || [] : [];
  const key = `${state.current}:${!!m?.shown}:${(state.summary || []).length}`;
  const box = $("summary");
  if (box.dataset.key === key) return;
  box.dataset.key = key;
  box.innerHTML = "";
  const add = (cls, text, title = "") => {
    const d = document.createElement("div");
    d.className = cls; d.textContent = text; d.title = title;
    box.append(d);
  };
  for (const { label, value, title } of state.summary || []) { add("k", label, title); add("v", value, title); }
  if (own.length) {
    add("h", m.name, m.group);
    for (const { label, value, title } of own) { add("k", label, title); add("v", value, title); }
  }
  box.hidden = !box.children.length;
}

async function main() {
  if (STATIC) document.documentElement.classList.add("static");  // (the theme sets body's class)
  setupUI(app);
  setupMouse(app);
  try {
    const listing = await getJSON("api/models");
    state.title = listing.title;
    state.columns = listing.columns;
    state.summary = listing.summary || [];
    state.ligandffs = listing.ligandffs || null;  // which ligand force fields are installed
    state.groups = listing.groups || {};  // the builder's functional groups: name -> SMILES
    state.models = listing.models.map((m, index) => newModel(m, index));
    document.title = listing.title ? `${listing.title} · boonza` : "boonza";
    try { await addMaps(listing.maps); } catch (e) { message(e.message, true); }
    if (!state.models.length) {  // an empty view: build something, or open it
      rebuild();
      if (state.maps.length) { resetView(); app.onMaps(); }  // or a map alone, to look at
      else app.onEmpty();
      return;
    }
    const first = state.models.find(m => m.shown) || state.models[0];
    first.shown = true;
    state.current = first.index;
    await show(state.models.filter(m => m.shown));
    resetView();
    showSummary();
    if (listing.page) await restorePage(listing.page);
    app.onSelection();
    app.onReady?.();
    if (state.maps.length) app.onMaps();
    const n = shownModels().reduce((k, m) => k + m.topo.natoms, 0);
    const intro = `${listing.title || "boonza"}: ${n} atoms${live().length > 1 ? `, ${live().length} models` : ""}`;
    message(intro);
    setTimeout(() => { if ($("message").textContent === intro) message(""); }, 4000);
    // said after the count, and left standing: what is drawn is not yet the molecule
    const pieces = shownModels().find(m => m.topo.overlaps);
    if (pieces) message(overlapNote(pieces));
    if (SCRIPT) await app.runScript(SCRIPT);
  } catch (e) {
    message(e.message, true);
    throw e;
  }
}

main();
