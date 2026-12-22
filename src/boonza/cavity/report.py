"""What a trajectory's pockets are, as a table and a PyMOL view.

``pockets.csv``: one row per pocket, in ``rank`` order (COLUMNS):

  rank        its place under ``--rank`` (traj.RANKINGS; p_max by default)
  Vmax        its largest site over the frames, A^3 (what p_max is a function of
              under volume200: p_max = 1 / (1 + exp(-0.1 sqrt(Vmax))))
  Vmedian     the median volume of its sites, A^3 (over traj.MAX_MEDIAN_VOLUME a
              pocket goes after every other, whatever its p)
  p_max       its best frame's SiteScore as a probability, 1 / (1 + exp(-score))
  <rank>      the value it is ranked by, when ``--rank`` is not p_max
  md_frame    the MD frame to view it in: its medoid's, the frame frame_<rank>_md<F>
              and sites_<rank> are written in (the top ``--top``), and the frame
              LVC and PVN are measured in
  DCA, DCC    with a holo ligand: its centre to the ligand's nearest heavy atom and
              to the ligand's centroid, A (boonza.sites.dca, dcc; PPc is DCA < 4 A)
  LVC, PVN    the share of the ligand's volume in its medoid site and of that site
              within 2 A of the ligand (boonza.pockets.overlap.volume_overlap)
  fill        sqrt(LVC x PVN)
  centre_x/y/z  its centre, the mean centre of all its sites, in the run's fitted
              frame (that of the frame files, apo and holo)
  occupancy   the share of the analysed frames it is open in
  core_residues  the residues lining at least half its sites

``view.pml`` (run from anywhere: it loads its files relative to itself), in the
run's fitted frame:

  apo             the all-atom apo structure, superposed on the run (if given)
  beads           the protein's beads in the first frame (off at the start)
  pocket_<rank>   a group per pocket, holding
    site_<rank>     its medoid site, coloured by rank (the top 20 each its own
                    colour, the rest grey), labelled with rank, Vmax, occupancy
                    and the medoid's MD frame, and with a holo ligand DCA and fill
    sites_<rank>    the site of every frame it is in, as small dots (off); the
                    file links each frame's points as site finding does, so
                    "show lines, sites_<rank>" draws how they connect
    frame_<rank>    the protein in the medoid's frame: beads as spheres and its
                    bonds as lines, without the elastic network (off)
    probes_<rank>   the probe molecules (chain LIG) with a bead within PROBE_NEAR
                    of the site in that frame (off)
    pharm_<rank>    the pharmacophore hotspots of the pocket over the whole run
                    (each hotspot goes to the one pocket at it most often), a
                    sphere each: colour its family (donor sky blue, acceptor
                    salmon, cation blue, anion red, aromatic orange, hydrophobe
                    green), radius its extent (a ball of the hotspot region's
                    volume: where the feature may sit), and a label, hidden at
                    the start ("show labels, pharm_<rank>"): family, enrichment
                    over bulk and distinct probe molecules (off)

Scenes: ``overview`` (the view as it opens) and ``pocket_<rank>`` (that pocket
alone, zoomed), as buttons at the foot of the viewer, PgUp/PgDn or ``scene
<name>``; and the commands ``overview`` and ``only <rank>`` (that pocket alone):
turning a group on turns on everything in it, and a scene is the way back.

``view.cxc`` draws the same in ChimeraX (``open view.cxc``; it opens its files beside
itself): the apo as a cartoon, the holo's ligand as sticks, every drawn pocket's medoid
site coloured as in view.pml and labelled, and each pocket's frame, probes, site points
and hotspots as models of their own, hidden, listed at its head.

``view.py`` is a boonza view script (``boonza view OUT --script OUT/view.py``): boonza
view draws the folder as it is, and the script adds the core residues of the best
SCRIPT_TOP pockets as sticks in each pocket's colour and centres the first.

Probes and hotspots are shown only: site finding and ranking never use them.
"""

from __future__ import annotations

import csv
import warnings
from pathlib import Path

import numpy as np

PROBE_NEAR = 3.0  # A
#: pockets.csv's columns, in order; DCA to fill only with a holo ligand, and the value
#: of --rank after p_max when that is another ranking
COLUMNS = ("rank", "Vmax", "Vmedian", "p_max", "md_frame", "DCA", "DCC", "LVC", "PVN",
           "fill", "centre_x", "centre_y", "centre_z", "occupancy", "core_residues")  # fmt: skip
#: pharmacophore colours, by boonza.pharmacophore.CODES
PHARM_COLORS = {"DON": "skyblue", "ACC": "salmon", "CAT": "blue", "ANI": "red",
                "ARO": "orange", "HYD": "green"}  # fmt: skip
CODES = {"Donor": "DON", "Acceptor": "ACC", "Aromatic": "ARO", "Hydrophobe": "HYD",
         "PosIonizable": "CAT", "NegIonizable": "ANI"}  # fmt: skip
MAX_SERIAL = 99999  # PDB atom serials: a pocket's frames beyond it are drawn without lines
#: one RGB per rank, the single source every view script defines its own colours from, so
#: a pocket is the same colour in PyMOL, ChimeraX, VMD and boonza view whatever each
#: program's own palette holds.  The first ten are pockets.view.RANK_COLORS as PyMOL
#: renders them, so folders written before this look unchanged; the rest avoid red and
#: yellow (a cartoon's helices and strands), blue (the holo ligand) and white (the
#: probes).  It runs to 30 because --top may draw more than the twenty it held, and a
#: pocket past the end is GREY -- indistinguishable from its neighbours, so the palette
#: should grow rather than the ranks fall off it.
RANK_RGB = ("#00ffff", "#00ff00", "#ff8000", "#bf00bf", "#ff00ff",
            "#bfff40", "#00bfbf", "#8080ff", "#ffa6d9", "#fcd1a5",
            "#c4b300", "#ff80ff", "#a6512b", "#a6e6a6", "#ff0080",
            "#b88c4d", "#8e391c", "#999919", "#b38080", "#85bf00",
            "#00e6a0", "#c080ff", "#5c8a3c", "#e6a68c", "#00a6d9",
            "#a60080", "#6b8e8e", "#d9b3ff", "#4d7fa6", "#8ca600")  # fmt: skip
GREY = "#808080"  #: every rank past RANK_RGB
#: VMD has no named colour per rank, so the script redefines these ColorIDs; 0-12 are left
#: alone, so the protein (tan, silver) and the ligand (blue) keep VMD's own colours
VMD_COLOR_IDS = tuple(range(13, 13 + len(RANK_RGB)))


def _vmd_color_id(rank: int) -> int:
    """The VMD ColorID view.vmd redefines for this rank."""
    return VMD_COLOR_IDS[(rank - 1) % len(VMD_COLOR_IDS)]


def rank_rgb(rank: int) -> str:
    """The rank's colour as #rrggbb."""
    return RANK_RGB[rank - 1] if 1 <= rank <= len(RANK_RGB) else GREY


def _floats(hexcolor: str) -> tuple[float, float, float]:
    h = hexcolor.lstrip("#")
    return tuple(round(int(h[i : i + 2], 16) / 255, 3) for i in (0, 2, 4))  # type: ignore[return-value]


def pymol_rank_colors(ranks) -> list[str]:
    """PyMOL lines defining one colour per rank, named ``rank_<k>``, from RANK_RGB."""
    return [f"set_color rank_{k}, [{', '.join(f'{c:.3f}' for c in _floats(rank_rgb(k)))}]"
            for k in ranks]  # fmt: skip


#: pockets whose core residues view.py shows
SCRIPT_TOP = 3


def ligand_residues(system, sel: str) -> tuple[str, str]:
    """The residues ``sel`` picks in ``system`` by chain, number and name, as a boonza
    and a PyMOL selection: these still hold once the structure is written out and read
    again, where atom indices do not."""
    res = system.residues
    picked = sorted(set(np.asarray(system.atoms["residue"])[system.select(sel).ids].tolist()))
    ours, pymol = [], []
    for r in picked:
        chain = str(system.chains["name"][res["chain"][r]]).strip()
        name, resid = str(res["name"][r]).strip(), int(res["resid"][r])
        ours.append(" and ".join([*([f"chain {chain}"] if chain else []), f"resid {resid}",
                                  f"resname {name}"]))  # fmt: skip
        pymol.append(" and ".join([*([f"chain {chain}"] if chain else []), f"resi {resid}",
                                   f"resn {name}"]))  # fmt: skip
    if not picked:
        raise ValueError(f"the ligand selection {sel!r} picks no atoms")
    return " or ".join(f"({x})" for x in ours), " or ".join(f"({x})" for x in pymol)


def write_ligand(out: Path, file: str, sel: str) -> None:
    """ligand.json: which residues of which written structure are the ligand, for
    boonza view (viewer.outputs.from_cavity)."""
    import json

    (out / "ligand.json").write_text(
        json.dumps({"file": file, "selection": sel}) + "\n", encoding="utf-8"
    )


def _residue_names(system, residues) -> str:
    res = system.residues
    out = []
    for r in sorted(residues):
        chain = str(system.chains["name"][res["chain"][r]]).strip()
        out.append(f"{chain}:{str(res['name'][r]).strip()}{int(res['resid'][r])}"
                   f"{str(res['insertion'][r]).strip()}")  # fmt: skip
    return " ".join(out)


BOND_MAX = 5.5  # A: longer bonds of a frame are restraints (Martini 2.2's sheet bonds)


def _sites_pdb(path: Path, pocket, spacing: float) -> None:
    """Every frame's site of ``pocket``, one residue per frame, with a CONECT bond for
    pair of its points that touch on the grid (sites.TOUCH, as site finding groups them)."""
    from .sites import TOUCH, _pairs

    atoms, bonds, n = [], [], 0
    for s in sorted(pocket.sites, key=lambda s: s.frame):
        if n + len(s.xyz) > MAX_SERIAL:
            break
        ijk = np.rint(s.xyz / spacing).astype(np.int64)
        bi, bj = _pairs(ijk, TOUCH)
        for x, y, z in s.xyz:
            n += 1
            atoms.append(f"HETATM{n:5d}  C   FRM F{s.frame % 10000:4d}    "
                         f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C")  # fmt: skip
        first = n - len(s.xyz) + 1
        bonds += [(first + i, first + j) for i, j in zip(bi, bj, strict=True)]
    conect = [f"CONECT{a:5d}{b:5d}" for a, b in bonds]
    path.write_text("\n".join(atoms + conect + ["END"]) + "\n", encoding="utf-8")


def _chimerax_color(rank: int) -> str:
    return rank_rgb(rank)


def chimerax_residues(system, residues) -> str:
    """Residues (indices into ``system.residues``) as a ChimeraX spec by chain and
    number, ``/A:833,834/B:12`` (``:833`` where a residue has no chain), so it holds in
    any file of the same structure."""
    res = system.residues
    by_chain: dict[str, list[int]] = {}
    for r in sorted(set(int(x) for x in residues)):
        chain = str(system.chains["name"][res["chain"][r]]).strip()
        by_chain.setdefault(chain, []).append(int(res["resid"][r]))
    return "".join(f"{'/' + c if c else ''}:{','.join(map(str, sorted(set(ids))))}"
                   for c, ids in by_chain.items())  # fmt: skip


def boonza_residues(system, residues) -> str:
    """Residues as a boonza selection by chain and number, for another file of the same
    structure: ``(chain A and resid 833 834) or (chain B and resid 12)``."""
    res = system.residues
    by_chain: dict[str, list[int]] = {}
    for r in sorted(set(int(x) for x in residues)):
        chain = str(system.chains["name"][res["chain"][r]]).strip()
        by_chain.setdefault(chain, []).append(int(res["resid"][r]))
    parts = [" and ".join([*([f"chain {c}"] if c else []),
                           f"resid {' '.join(map(str, sorted(set(ids))))}"])
             for c, ids in by_chain.items()]  # fmt: skip
    return " or ".join(f"({x})" for x in parts)


def _write_vmd(out: Path, head: str, objects, fmt: str, apo_file, holo_file) -> Path:
    """view.vmd: view.pml's scene in VMD (``cd`` here, then ``vmd -e view.vmd``).

    The pockets are one molecule, sites.pqr, with a representation per pocket selected by
    its rank (its residue number there) -- not the per-frame sites_<rank>.pdb files, whose
    CONECT records give a grid point up to 26 bonds and trip VMD's limit of 12.  VMD has
    no colour name per rank, so the script redefines ColorIDs VMD_COLOR_IDS to RANK_RGB:
    a pocket is the colour it is in view.pml, view.cxc and view.py.  Those IDs keep their
    new values for the rest of the VMD session; 0-12 are untouched, so the protein and
    ligand colours below are VMD's own.
    """
    lines = [f"# {head}",
             "# VMD: cd to this folder, then `vmd -e view.vmd`.  Pockets are coloured as in",
             "# view.pml, view.cxc and view.py.  `pocket <rank>` shows one pocket alone,",
             "# `overview` shows them all again.",
             "display projection orthographic", "display depthcue off",
             "color Display Background black", "axes location off",
             "# one colour per rank, the same RGB the other three scripts use"]  # fmt: skip
    for k, _ in objects:
        r, g, b = _floats(rank_rgb(k))
        lines.append(f"color change rgb {_vmd_color_id(k)} {r:.3f} {g:.3f} {b:.3f}")
    n = -1
    if apo_file is not None:
        n += 1
        lines += [f"mol new {apo_file} waitfor all", f"mol rename {n} apo",
                  f"mol modstyle 0 {n} NewCartoon", f"mol modcolor 0 {n} ColorID 5",
                  f"mol modmaterial 0 {n} Transparent"]  # fmt: skip
    if holo_file is not None:
        n += 1
        lines += [f"mol new {holo_file} waitfor all", f"mol rename {n} holo",
                  f"mol modstyle 0 {n} NewCartoon", f"mol modcolor 0 {n} ColorID 0",
                  f"mol modselect 0 {n} protein",
                  "# the holo ligand, to compare with where the pockets are",
                  "mol representation Licorice 0.2 12 12", "mol color Name",
                  'mol selection "not protein and not water and not hydrogen"',
                  f"mol addrep {n}", f"mol off {n}"]  # fmt: skip
    n += 1
    lines += [f"mol new beads.{fmt} waitfor all", f"mol rename {n} beads",
              f"mol modstyle 0 {n} VDW 0.35 12", f"mol modcolor 0 {n} ColorID 6",
              f"mol modmaterial 0 {n} Transparent"]  # fmt: skip
    if apo_file is not None:
        lines.append(f"mol off {n}")
    n += 1
    sites = n
    lines += ["# every pocket, one representation each, picked out by its rank",
              "mol new sites.pqr waitfor all", f"mol rename {sites} pockets",
              f"mol delrep 0 {sites}"]  # fmt: skip
    for k, _ in objects:
        lines += ["mol representation VDW 0.45 12", f"mol color ColorID {_vmd_color_id(k)}",
                  f'mol selection "resid {k}"', "mol material Opaque",
                  f"mol addrep {sites}"]  # fmt: skip
    ranks = [k for k, _ in objects]
    lines += ["# `pocket <rank>`: that pocket alone; `overview`: all of them",
              f"set _sites {sites}", f"set _ranks {{{' '.join(map(str, ranks))}}}",
              "proc overview {} {",
              "  global _sites _ranks",
              "  for {set r 0} {$r < [llength $_ranks]} {incr r} { mol showrep $_sites $r on }",
              "  display resetview",
              "}",
              "proc pocket {rank} {",
              "  global _sites _ranks",
              "  set r 0",
              "  foreach k $_ranks {",
              "    mol showrep $_sites $r [expr {$k == $rank}]",
              "    incr r",
              "  }",
              "  display resetview",
              "}",
              "overview"]  # fmt: skip
    path = out / "view.vmd"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_chimerax(
    out: Path, head: str, objects, drawn, fmt: str, apo_file, holo_file, holo_ligand_spec
) -> Path:
    """view.cxc: view.pml's scene in ChimeraX, its models numbered as they are opened."""
    lines = [f"# {head}",
             "# ChimeraX: open view.cxc (File > Open), from anywhere: its files are opened",
             "# beside it.  Pockets are coloured as in view.pml.  'show #N models' turns on",
             "# a hidden model below; 'view #S:K' goes to pocket K.",
             "set bgColor black", "lighting soft"]  # fmt: skip
    body, n = [], 0
    if apo_file is not None:
        n += 1
        body += [f"open {apo_file}", f"hide #{n} atoms", f"cartoon #{n}", f"color #{n} wheat",
                 f"transparency #{n} 45 target c"]  # fmt: skip
        lines.append(f"# #{n} apo: the apo structure, superposed on the run")
    if holo_file is not None:
        n += 1
        lig = f"#{n}{holo_ligand_spec}"
        body += [f"open {holo_file}", f"hide #{n} atoms", f"cartoon hide #{n}",
                 f"show {lig} atoms", f"style {lig} stick", f"color {lig} & C dodgerblue",
                 f"color {lig} byhetero"]  # fmt: skip
        lines.append(f"# #{n} holo: its ligand as sticks ('cartoon #{n}' compares the folds)")
    n += 1
    beads = n
    body += [f"open beads.{fmt}", f"style #{n} sphere", f"color #{n} gray",
             f"transparency #{n} 60 target a"]  # fmt: skip
    if apo_file is not None:
        body.append(f"hide #{n} models")
    lines.append(f"# #{n} beads: the protein's beads in the first frame")
    n += 1
    sites = n
    body += ["open sites.pqr", f"style #{n} sphere", f"size #{n} atomRadius 0.5"]
    for k, label, _ in drawn:
        body += [f"color #{n}:{k} {_chimerax_color(k)}",
                 f'label #{n}:{k} residues text "{label}" height 1.2 color white']  # fmt: skip
    lines.append(f"# #{n} pockets: each drawn pocket's medoid site, residue K for rank K")
    for k, names in objects:
        color = _chimerax_color(k)
        n += 1
        body += [
            f"open {names['sites']}",
            f"style #{n} sphere",
            f"size #{n} atomRadius 0.3",
            f"color #{n} {color}",
            f"transparency #{n} 60 target a",
            f"hide #{n} models",
        ]
        own = [f"#{n} its sites in every frame"]
        n += 1
        body += [f"open {names['frame']}", f"style #{n} sphere", f"color #{n} gray",
                 f"transparency #{n} 50 target a", f"hide #{n} models"]  # fmt: skip
        own.append(f"#{n} the protein in its medoid's frame")
        if "probes" in names:
            n += 1
            body += [f"open {names['probes']}", f"style #{n} stick", f"color #{n} white",
                     f"hide #{n} models"]  # fmt: skip
            own.append(f"#{n} the probes there then")
        if "pharm" in names:
            n += 1
            body += [
                f"open {names['pharm']}",
                f"style #{n} sphere",
                f"hide #{n} models",
                *[
                    f"size #{n}@@serial_number={j} atomRadius {r:.2f}"
                    for j, r in enumerate(names["radii"], 1)
                ],
                *[f"color #{n}:{code} {PHARM_COLORS[code]}" for code in PHARM_COLORS],
            ]
            own.append(f"#{n} its pharmacophore hotspots")
        lines.append(f"# pocket {k}: " + ", ".join(own))
    lines += body
    lines += [f"view #{1 if apo_file is not None else beads}",
              f"# the best pocket: view #{sites}:1"]  # fmt: skip
    path = out / "view.cxc"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_view_script(out: Path, head: str, protein: str, cores) -> Path:
    """view.py: a boonza view script for this folder.  ``cores``: [(rank, boonza
    selection of its core residues)] of the best pockets."""

    lines = [f"# {head}",
             "# A boonza view script.  From anywhere:",
             "#   boonza view <this folder> --script <this folder>/view.py",
             "# boonza view draws the folder (the protein, the ligand, every pocket); this adds",
             f"# the core residues of the best {len(cores)} pockets (pockets.csv core_residues, as",
             "# the run numbers them) as sticks in each pocket's colour, and centres pocket 1.",
             f"protein = {protein!r}",
             "cores = {"]  # fmt: skip
    lines += [f"    {k}: {sel!r}," for k, sel in cores]
    colours = {k: rank_rgb(k) for k, _ in cores}
    lines += ["}",
              f"colours = {colours!r}",
              "for rank, sel in cores.items():",
              "    view.show(sel, model=protein, style='sticks')",
              "    view.color(sel, colours[rank], model=protein)",
              "view.center(model='pocket 1')"]  # fmt: skip
    path = out / "view.py"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _drawable(system, ids, xyz):
    """The beads ``ids`` at ``xyz``, without bonds longer than BOND_MAX: what a viewer
    should draw lines along (the elastic network is gone already from a view system)."""
    s = system.clone(ids)
    s.positions = np.asarray(xyz, float)
    if s.nbonds:
        i, j = np.asarray(s.bonds["i"]), np.asarray(s.bonds["j"])
        length = np.linalg.norm(s.positions[i] - s.positions[j], axis=1)
        if (length > BOND_MAX).any():
            s.delete_bonds(np.flatnonzero(length > BOND_MAX))
    return s


def _pharm_pdb(path: Path, spots) -> None:
    """Hotspots as one atom each: residue name the family's code, B-factor its
    enrichment, occupancy its distinct probe molecules."""
    path.write_text("".join(
        f"HETATM{n:5d}  X   {CODES[h.family]} H{n % 10000:4d}    "
        f"{h.center[0]:8.3f}{h.center[1]:8.3f}{h.center[2]:8.3f}"
        f"{min(h.ligands, 999):6.2f}{min(h.enrichment, 999.99):6.2f}           X\n"
        for n, h in enumerate(spots, 1)) + "END\n", encoding="utf-8")  # fmt: skip


def write(out, model: str, pockets, n_frames: int, every: int, system, ids, coords,
          pids=None, pcoords=None, apo=None, top: int | None = None,
          rank: str = "p_max", spots=None, view_system=None, holo=None,
          holo_ligand: str | None = None, ligand=None, apo_format: str = "pdb",
          holo_format: str = "pdb", max_median_volume: float | None = None,
          representative: str | None = None,
          timing: dict | None = None) -> Path:  # fmt: skip
    """pockets.csv and view.pml for ``pockets`` (traj.consensus, any order) under ``out``.

    ``coords``/``pcoords``: protein/probe positions of the analysed frames (frame k is MD
    frame k * every).  ``apo``: an all-atom System already superposed on the run.
    ``top``: draw only the best ``top`` pockets (all are in the table).  ``rank``: the
    traj.RANKINGS value that orders them.  ``spots``: the run's pharmacophore hotspots
    (pharm.hotspots).  ``view_system``: the run's system without its bands (its
    view.dms, boonza's for_viewing), atom for atom as ``system``, for the frames' bonds.
    ``holo``, ``holo_ligand``, ``ligand``: a holo structure superposed on the run, its
    ligand's selection and that ligand's heavy atoms there: every pocket is measured
    against it -- DCA and DCC from its centre, LVC, PVN and fill of its medoid site.
    ``apo_format``,
    ``holo_format``: what apo and holo (with its ligand) are written as, their inputs'
    own (pockets.cli.structure_format), so an MAE keeps its bond orders.
    ``max_median_volume``: pockets of median volume over this many A^3 go last under
    every ranking (traj.ranked; None: traj.MAX_MEDIAN_VOLUME, 0: by value alone).
    ``timing``: gets the seconds of ranking and of measuring against the ligand.

    ``representative``: which site stands for a pocket (traj.REPRESENTATIVES; None:
    traj.REPRESENTATIVE).  A pocket is shown and measured by that site, in that site's
    frame, and located by its centre (traj.Pocket.centre) whatever the choice."""
    from ..io import save
    from ..pockets import view as BV
    from .pharm import assign
    from .presets import preset
    from .structure import _against
    from .traj import MAX_MEDIAN_VOLUME, REPRESENTATIVE, ranked

    if max_median_volume is None:
        max_median_volume = MAX_MEDIAN_VOLUME
    representative = REPRESENTATIVE if representative is None else representative
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for old in [*out.glob("frame_*.*"), *out.glob("frames_*.*"), *out.glob("sites_*.*"),
                *out.glob("probes_*.*"),
                *out.glob("pharm_*.*"), *out.glob("frames.pqr"), *out.glob("apo.*"),
                *out.glob("holo.*"), *out.glob("ligand.*")]:  # fmt: skip
        old.unlink()  # from an earlier writing
    from time import perf_counter

    t0 = perf_counter()
    summaries = {id(p): p.summary(n_frames) for p in pockets}
    pockets = ranked(pockets, summaries, rank, max_median_volume)
    timing = {} if timing is None else timing
    timing.update(ranking=perf_counter() - t0, ligand=0.0)
    spacing = preset(model)["spacing"]
    fmt = "mae" if system.nbonds else "pdb"
    pids = np.zeros(0, int) if pids is None else pids
    pres = np.asarray(system.atoms["residue"])[pids]
    spots = spots or []
    owned = assign(spots, pockets)
    rows, drawn, objects = [], [], []
    shown_site = {}
    for k, p in enumerate(pockets, 1):
        s = summaries[id(p)]
        site, centre = p.representative(representative, spacing), p.centre
        shown_site[k] = site
        f = site.frame
        near = np.zeros(len(pids), bool)
        if len(pids):
            d2 = ((pcoords[f][:, None] - site.xyz[None]) ** 2).sum(-1).min(1)
            near = np.isin(pres, np.unique(pres[d2 <= PROBE_NEAR**2]))
        mine = owned[k - 1]
        row = {
            "rank": k,
            "Vmax": round(s["max_volume"], 1),
            "Vmedian": round(s["median_volume"], 1),
            "p_max": round(s["p_max"], 3),
        }
        if rank not in ("p_max", "occupancy"):
            row[rank] = round(s[rank], 3)
        row["md_frame"] = f * every
        verdict = ""
        if ligand is not None:
            from ..sites import dca, dcc

            t1 = perf_counter()
            m = _against(site, spacing, ligand)
            dist = {
                "DCA": round(dca(centre[None], ligand), 2),
                "DCC": round(dcc(centre[None], ligand), 2),
            }
            fill = round(float(np.sqrt(m["LVC"] * m["PVN"])), 3)
            row.update({**dist, "LVC": m["LVC"], "PVN": m["PVN"], "fill": fill})
            verdict = f" DCA {dist['DCA']:.1f} fill {fill:.2f}"
            timing["ligand"] += perf_counter() - t1
        row.update({**{f"centre_{a}": round(float(v), 2)
                       for a, v in zip("xyz", centre, strict=True)},
                    "occupancy": round(s["occupancy"], 3),
                    "core_residues": _residue_names(system, p.core)})  # fmt: skip
        rows.append(row)
        if top is not None and k > top:
            continue
        label = (f"{k} Vmax {s['max_volume']:.0f} occ {s['occupancy']:.2f} "
                 f"md frame {f * every}{verdict}")  # fmt: skip
        drawn.append((k, label, centre))
        frame = _drawable(view_system or system, ids, coords[f])
        names = {"frame": f"frame_{k}_md{f * every}.{fmt}", "sites": f"sites_{k}.pdb"}
        _sites_pdb(out / names["sites"], p, spacing)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            save(frame, out / names["frame"])
            if near.any():
                mols = system.clone(pids[near])
                mols.positions = np.asarray(pcoords[f][near], float)
                names["probes"] = f"probes_{k}_md{f * every}.{fmt}"
                save(mols, out / names["probes"])
        if mine:
            names["pharm"] = f"pharm_{k}.pdb"
            _pharm_pdb(out / names["pharm"], mine)
            names["radii"] = [h.radius for h in mine]
            names["labels"] = [f"{CODES[h.family]} x{h.enrichment:.0f} {h.ligands}p" for h in mine]
        objects.append((k, names))
    with open(out / "pockets.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["rank"])
        w.writeheader()
        w.writerows(rows)

    shown = {k for k, *_ in drawn}
    BV.write_pqr(out / "sites.pqr", [(k, shown_site[k].xyz, spacing / 2) for k in shown])
    beads = _drawable(view_system or system, ids, coords[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        save(beads, out / f"beads.{fmt}")
        if apo is not None:
            save(apo.select("protein").clone(), out / f"apo.{apo_format}")
        if holo is not None:  # the holo structure as given, superposed on the run
            save(holo, out / f"holo.{holo_format}")
            lig_sel, lig_pymol = ligand_residues(holo, holo_ligand)
            write_ligand(out, f"holo.{holo_format}", lig_sel)
    lines = [f"# boonza cavity: pockets of a {model} run ({n_frames} frames, every {every}th MD "
             f"frame, {len(pockets)} pockets ranked by {rank}, the best {len(drawn)} drawn)",
             "# each pocket is a group, pocket_<rank>: site_<rank> (its medoid site, the",
             "# top 10 each its own colour), sites_<rank> (every frame's site points),",
             "# frame_<rank> (the protein in the medoid's frame, no elastic network),",
             "# probes_<rank> (the probes there",
             "# then) and pharm_<rank> (the run's pharmacophore hotspots in the pocket:",
             "# donor sky blue, acceptor salmon, cation blue, anion red, aromatic orange,",
             "# hydrophobe green)", *BV.PREAMBLE]  # fmt: skip
    if apo is not None:
        lines += [f"load apo.{apo_format}, apo"]
    if holo is not None:
        lines += [f"load holo.{holo_format}, holo", f"create ligand, holo and ({lig_pymol})"]
    lines += [f"load beads.{fmt}, beads", "set connect_mode, 1", "load sites.pqr, sites_all",
              "set connect_mode, 0", "hide everything", "bg_color black",
              "set ray_opaque_background, 0"]  # fmt: skip
    if apo is not None:
        lines += ["show cartoon, apo", "color wheat, apo", "set cartoon_transparency, 0.45, apo"]
    if holo is not None:
        lines += ["show cartoon, holo", "color lightblue, holo",
                  "# click holo in the object panel to compare the folds", "disable holo",
                  "show sticks, ligand and not hydro", "color tv_blue, ligand and elem C",
                  "set stick_radius, 0.3, ligand"]  # fmt: skip
    lines += ["show spheres, beads", "set sphere_scale, 0.35, beads", "color grey70, beads",
              "set sphere_transparency, 0.6, beads"]  # fmt: skip
    lines += [] if apo is None else ["disable beads"]
    lines += ["# one colour per rank, the same RGB as view.cxc, view.vmd and view.py use",
              *pymol_rank_colors([k for k, _ in objects])]  # fmt: skip
    lines += BV.pocket_object_lines("sites_all", drawn, color=lambda k: f"rank_{k}")
    for k, names in objects:
        color = f"rank_{k}"
        lines += [f"set sphere_scale, 0.5, pocket_{k}", "set connect_mode, 1",
                  f"load {names['sites']}, sites_{k}", "set connect_mode, 0",
                  f"hide everything, sites_{k}",
                  f"show spheres, sites_{k}", f"set sphere_scale, 0.15, sites_{k}",
                  f"set sphere_transparency, 0.6, sites_{k}", f"color {color}, sites_{k}",
                  f"disable sites_{k}", f"load {names['frame']}, frame_{k}",
                  f"hide everything, frame_{k}", f"show spheres, frame_{k}",
                  f"show lines, frame_{k}", f"set line_width, 2, frame_{k}",
                  f"set sphere_scale, 0.35, frame_{k}", f"color grey70, frame_{k}",
                  f"set sphere_transparency, 0.5, frame_{k}", f"disable frame_{k}"]  # fmt: skip
        members = [f"site_{k}", f"sites_{k}", f"frame_{k}"]
        if "probes" in names:
            lines += [f"load {names['probes']}, probes_{k}", f"hide everything, probes_{k}",
                      f"show sticks, probes_{k}", f"show spheres, probes_{k}",
                      f"set sphere_scale, 0.3, probes_{k}", f"set stick_radius, 0.15, probes_{k}",
                      f"color white, probes_{k}", f"disable probes_{k}"]  # fmt: skip
            members.append(f"probes_{k}")
        if "pharm" in names:
            lines += [f"load {names['pharm']}, pharm_{k}", f"hide everything, pharm_{k}",
                      f"show spheres, pharm_{k}", f"set sphere_transparency, 0.3, pharm_{k}",
                      *[f"alter pharm_{k} and id {n}, vdw={r:.2f}"
                        for n, r in enumerate(names["radii"], 1)],
                      "rebuild",
                      *[f'label pharm_{k} and id {n}, "{t}"'
                        for n, t in enumerate(names["labels"], 1)],
                      f"hide labels, pharm_{k}",
                      *[f"color {c}, pharm_{k} and resn {code}"
                        for code, c in PHARM_COLORS.items()],
                      f"disable pharm_{k}"]  # fmt: skip
            members.append(f"pharm_{k}")
        lines += [f"set_name pocket_{k}, site_{k}", f"group pocket_{k}, {' '.join(members)}",
                  f"group pocket_{k}, action=close"]  # fmt: skip
    lines += ["# the whole protein in view",
              "zoom apo, 5" if apo is not None else "zoom beads, 5"]  # fmt: skip
    # scenes: turning a group on turns on all it holds, so the way back to a tidy view is
    # a stored one -- PgUp/PgDn step through them, "scene overview" returns to the start
    pocket_names = " ".join(f"pocket_{k}" for k, _ in objects)
    lines += ["# scenes: overview (this view) and pocket_<rank> (that pocket alone, zoomed),",
              "# stepped through with PgUp and PgDn, or 'scene <name>'",
              "scene overview, store"]  # fmt: skip
    for k, _ in objects:
        lines += [f"disable {pocket_names}", f"enable pocket_{k}",
                  f"disable sites_{k} frame_{k} probes_{k} pharm_{k}",
                  f"zoom site_{k}, 10", f"scene pocket_{k}, store"]  # fmt: skip
    ranks = [k for k, _ in objects]
    lines += ["scene overview, recall", "set scene_buttons, 1",
              "# commands: 'overview' (the view as it opened), 'only <rank>' (that pocket's",
              "# site alone, the other pockets off)",
              "python",
              "from pymol import cmd",
              f"_ranks = {ranks}",
              "def overview():",
              "    cmd.scene('overview', 'recall')",
              "def only(rank):",
              "    k = int(rank)",
              "    cmd.disable(' '.join(f'pocket_{j}' for j in _ranks))",
              "    cmd.enable(f'pocket_{k}')",
              "    cmd.enable(f'site_{k}')",
              "    extra = ('sites', 'frame', 'probes', 'pharm')",
              "    cmd.disable(' '.join(f'{o}_{k}' for o in extra))",
              "    cmd.zoom(f'site_{k}', 10)",
              "cmd.extend('overview', overview)",
              "cmd.extend('only', only)",
              "python end"]  # fmt: skip
    view = out / "view.pml"
    view.write_text("\n".join(lines) + "\n", encoding="utf-8")
    head = lines[0][2:]  # the run, as view.pml's first line says it
    lig_cx = ""
    if holo is not None:
        lig_res = np.asarray(holo.atoms["residue"])[holo.select(lig_sel).ids]
        lig_cx = chimerax_residues(holo, lig_res)
    _write_chimerax(out, head, objects, drawn, fmt,
                    f"apo.{apo_format}" if apo is not None else None,
                    f"holo.{holo_format}" if holo is not None else None, lig_cx)  # fmt: skip
    _write_vmd(out, head, objects, fmt,
               f"apo.{apo_format}" if apo is not None else None,
               f"holo.{holo_format}" if holo is not None else None)  # fmt: skip
    cores = [(k, boonza_residues(system, p.core))
             for k, p in enumerate(pockets[:SCRIPT_TOP], 1) if p.core]  # fmt: skip
    _write_view_script(out, head, "apo" if apo is not None else "beads", cores)
    return view
