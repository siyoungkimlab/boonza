"""One model of the viewer: a system, optionally a trajectory, and what to draw.

boonza does the reading, bonds, selections, secondary structure and periodic
fixing (Glue); coarse-grained systems (Martini, SIRAH, any beads) are told
apart by their spacing and drawn with bead radii.

What a model shows when it opens is the protein as a cartoon, the pocket
(whole residues within 5 A of the ligand, hydrogens only where polar) and
the ligand, as boonza modes' PyMOL session shows a pose.
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np

CACHE = 64  # glued frames kept on the server

#: metals, which are ions here even when the file bonds them to the residues around
#: them (CONECT records, a .mae's zero-order bonds): the selection keyword ``ions``
#: takes only atoms with no bonds, so a zinc bonded to its histidines was the ligand
METALS = (
    "Li Na K Rb Cs Be Mg Ca Sr Ba Al Ga Sc Ti V Cr Mn Fe Co Ni Cu Zn Y Zr Mo Ru Rh "
    "Pd Ag Cd Sn W Re Os Ir Pt Au Hg Tl Pb La Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm Yb Lu"
)
#: ions: unbonded atoms, and metals in a residue of their own (a heme's iron is the heme's)
IONS = f"(ions or (element {METALS} and not (same residue as (not element {METALS}))))"
#: the ligand when none is named: what is not polymer, solvent, ions or membrane
LIGAND = f"not (protein or nucleic or water or {IONS} or lipid)"
#: atoms drawn as sticks: heavy atoms, and hydrogens only on N, O and S
POCKET = 5.0  # A: residues this near the ligand are the pocket
#: nonpolar hydrogens left out of a selection: for the merged poses view, where
#: every pose is drawn at once (the single-structure defaults keep all of them
#: and let the view's H setting decide what is drawn)
POLAR = "(not hydrogen or withinbonds 1 of (element N O S))"
WATER_NEAR = 6.0  # A: a water this near the molecule is on it
WATER_FAR = 0.25  # waters may be further than that, and still be a crystal's
ION_BOUND = 2.6  # A: an ion this near an N, O or S of the molecule is bound to it
POLAR_CONTACT = 3.5  # A: N/O pairs between ligand and the rest drawn as contacts

# Coarse-grained models: the selection keywords (protein, water, ions) are
# atomistic, so residues are picked by name.  The cartoon traces the bead at the
# alpha carbon (Martini BB, SIRAH GC) or the phosphate (SIRAH PX).
CG_TRACE = {"BB": 1, "GC": 1, "PX": 2}
CG_BACKBONE = "BB GN GC GO PX"
CG_IONS = 'ION NA CL "NA+" "CL-" K "K+" CA "CA+" "CA2+" MG ZN'
CG_SOLVENT = "W PW WF SOL HOH WAT TIP3 " + CG_IONS
CG_POLYMER = f"(same residue as name {' '.join(CG_TRACE)})"
CG_LIGAND = f"not {CG_POLYMER} and not resname {CG_SOLVENT}"
# beads touch at about sigma (4-5 A), so a bead's pocket reaches further than an atom's
CG_POCKET = 6.0
# a bead with no size from its force field or type: Martini's regular bead,
# sigma 4.7 A
CG_RADIUS = 2.35


def is_coarse_grained(system) -> bool:
    """Whether particles sit farther apart than bonded atoms do.

    Every atom of an atomistic structure has a neighbor within 1.65 A (C-H 1.1,
    C-C 1.54, water O-H 0.96), except lone ions.  Beads are 2.5-5 A apart (SIRAH
    keeps N-CA-O spacing on its backbone, so not every bead), whatever model or
    names they use.
    """
    from ..spatial import pairs_within

    n = system.natoms
    if n < 2:
        return False
    i, j, _ = pairs_within(np.asarray(system.positions, np.float64), 1.65)
    near = np.zeros(n, bool)
    near[i] = near[j] = True
    # leave out ions and lone beads, unless nothing is bonded (e.g. a .gro)
    many = np.bincount(system.fragids)[system.fragids] > 1 if system.nbonds else np.ones(n, bool)
    return bool(many.any() and near[many].mean() < 0.8)


#: P-SEA's reference geometry for alpha carbons: (d2, d3, d4, dihedral, angle) of a helix
#: and of a strand.  Martini's BB bead sits at the backbone's centroid (N, CA, C, O),
#: not on the alpha carbon; its references are P-SEA's shifted by the difference
#: between BB and CA in an ideal helix and strand (boonza.peptide, "helix" and
#: "sheet": helix d2 4.81 vs 5.66 A, d3 4.98 vs 5.23, d4 6.66 vs 6.81, dihedral 60.2
#: vs 47.9, angle 97.3 vs 93.0; a strand barely differs).  The tolerances are P-SEA's.
PSEA = {
    "CA": {"H": (5.5, 5.3, 6.4, 50.0, 89.0), "E": (6.7, 9.9, 12.4, -170.0, 124.0)},
    "BB": {"H": (4.65, 5.05, 6.25, 62.3, 93.3), "E": (6.72, 10.0, 12.47, -170.0, 124.0)},
}
PSEA_TOLERANCE = (0.5, 0.5, 0.6, 20.0, 12.0)  # helix
PSEA_TOLERANCE_E = (0.6, 0.9, 1.1, 45.0, 14.0)  # strand


def trace_secondary_structure(pos, chain, kind, bead: str = "CA") -> list[str]:
    """Helix (H), strand (E) or coil (C) per residue from its traced bead alone (the
    alpha carbon, Martini BB, SIRAH GC), as P-SEA assigns it: the distances to the
    beads two, three and four along and the virtual bond angle and dihedral.  Helices
    run at least 5 residues, strands 3, and a strand needs a partner strand (a bead of
    another strand within 5.5 A), so a stretched coil is not called one.  ``pos``:
    one position per residue (NaN where none), ``chain``: per residue, ``kind``: 1 for
    amino acids.  ``bead``: "CA" (alpha carbons, SIRAH GC) or "BB" (Martini)."""
    n = len(pos)
    ss = np.array(["C" if k == 1 else "" for k in kind], dtype=object)
    ok = np.isfinite(pos).all(1) & (np.asarray(kind) == 1)

    def linked(i, j):  # i..j in one chain, nothing missing, no gap
        if j >= n or not ok[i : j + 1].all() or len(set(chain[i : j + 1])) > 1:
            return False
        return bool((np.linalg.norm(np.diff(pos[i : j + 1], axis=0), axis=1) < 4.6).all())

    def dist(i, j):
        return float(np.linalg.norm(pos[i] - pos[j]))

    def dihedral(a, b, c, d):
        b0, b1, b2 = pos[a] - pos[b], pos[c] - pos[b], pos[d] - pos[c]
        b1 = b1 / np.linalg.norm(b1)
        v, w = b0 - b0 @ b1 * b1, b2 - b2 @ b1 * b1
        return float(np.degrees(np.arctan2(np.cross(b1, v) @ w, v @ w)))

    def angle(a, b, c):
        u, v = pos[a] - pos[b], pos[c] - pos[b]
        return float(
            np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))
        )

    ref = PSEA[bead]
    hd2, hd3, hd4, ha, ht = ref["H"]
    ed2, ed3, ed4, ea, et = ref["E"]
    th, te = PSEA_TOLERANCE, PSEA_TOLERANCE_E
    helix = np.zeros(n, bool)
    strand = np.zeros(n, bool)
    for i in range(n):
        if linked(i, i + 4):
            d2, d3, d4 = dist(i, i + 2), dist(i, i + 3), dist(i, i + 4)
            helix[i] |= abs(d2 - hd2) < th[0] and abs(d3 - hd3) < th[1] and abs(d4 - hd4) < th[2]
            strand[i] |= abs(d2 - ed2) < te[0] and abs(d3 - ed3) < te[1] and abs(d4 - ed4) < te[2]
        if i >= 1 and linked(i - 1, i + 2):
            a, t = dihedral(i - 1, i, i + 1, i + 2), angle(i - 1, i, i + 1)
            helix[i] |= abs(a - ha) < th[3] and abs(t - ht) < th[4]
            strand[i] |= abs(((a - ea + 180) % 360) - 180) < te[3] and abs(t - et) < te[4]

    def runs(flags, shortest):
        out = np.zeros(n, bool)
        i = 0
        while i < n:
            j = i
            while j < n and flags[j] and (j == i or linked(j - 1, j)):
                j += 1
            if j - i >= shortest:
                out[i:j] = True
            i = max(j, i + 1)
        return out

    h = runs(helix, 5)
    e = runs(strand & ~h, 3)
    # a strand pairs with another strand
    idx = np.flatnonzero(e)
    for i in idx:
        partners = [j for j in idx if abs(j - i) > 3 and dist(i, j) < 5.5]
        if not partners:
            e[i] = False
    e = runs(e, 3)
    ss[h] = "H"
    ss[e & ~h] = "E"
    return [str(x) for x in ss]


def strand_secondary_structure(pos) -> list[str]:
    """Helix (H), strand (E) or coil (C) for each point of a backbone found from bonds
    (:func:`boonza.analyze.backbone_strands`), from the trace alone.  What P-SEA calls
    an alpha helix or a strand is one; so is any other regular helix, which a foldamer
    makes with numbers of its own (a sulfono-gamma-AA helix has four alpha-like atoms a
    turn, 5.1 A from one to the fourth on, where an alpha helix has 6.4): four
    consecutive points whose virtual dihedral is 10 to 80 degrees, of one hand, and
    whose virtual angles are 75 to 115, in runs of at least five points."""
    pos = np.asarray(pos, float)
    n = len(pos)
    ss = np.array(trace_secondary_structure(pos, [0] * n, [1] * n, "CA"), dtype=object)
    if n < 5:
        return [str(x) for x in ss]
    step = np.linalg.norm(np.diff(pos, axis=0), axis=1)

    def angle(a, b, c):
        u, v = pos[a] - pos[b], pos[c] - pos[b]
        return np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))

    def dihedral(a, b, c, d):
        b0, b1, b2 = pos[a] - pos[b], pos[c] - pos[b], pos[d] - pos[c]
        b1 = b1 / np.linalg.norm(b1)
        v, w = b0 - b0 @ b1 * b1, b2 - b2 @ b1 * b1
        return np.degrees(np.arctan2(np.cross(b1, v) @ w, v @ w))

    for hand in (1, -1):
        turn = np.zeros(n, bool)
        for i in range(n - 3):
            t = hand * dihedral(i, i + 1, i + 2, i + 3)
            if ((step[i : i + 3] < 4.6).all() and 10 < t < 80
                    and all(75 < angle(k, k + 1, k + 2) < 115 for k in (i, i + 1))):  # fmt: skip
                turn[i : i + 4] = True
        i = 0
        while i < n:
            j = i
            while j < n and turn[j]:
                j += 1
            if j - i >= 5:
                ss[i:j] = "H"
            i = max(j, i + 1)
    return [str(x) for x in ss]


def bead_radii(system) -> np.ndarray:
    """Radius of each bead: sigma/2 from its force field, else from its type's table."""
    from ..pockets.core import bead_radii as table_radii
    from ..sites import particle_radii

    ids = np.arange(system.natoms)
    if "nonbonded" in system.table_names:
        r = particle_radii(system, ids)
    elif "type" in system.atoms.props:
        types = system.atoms["type"]
        r = max((table_radii(types, m) for m in ("martini3", "martini2", "sirah")),
                key=lambda r: np.isfinite(r).sum())  # fmt: skip
    else:
        r = np.full(system.natoms, np.nan)
    return np.where(np.isfinite(r) & (r > 0.5), r, CG_RADIUS)


def crystal_water(system) -> str | None:
    """The selection of a structure's crystal waters, or None if it has none.  By name,
    HOH, and by where they are, since a water box can be called HOH too: a crystal's
    waters sit on the molecule (at most 4% of them over 6 A from it in 1HHO, 1LYZ, 2TRX
    and 1TEN), and most of a box's do not (75% in a solvated lysozyme)."""
    sel = "water and resname HOH"
    oxygens = len(system.select(f"{sel} and not hydrogen"))
    if not oxygens:
        return None
    near = system.select(f"{sel} and not hydrogen and "
                         f"within {WATER_NEAR:g} of (not water and not hydrogen)")  # fmt: skip
    return sel if 1 - len(near) / oxygens <= WATER_FAR else None


#: the charge of a lone ion, as the force fields give it (iron is Fe3+ in them)
ION_CHARGES = {3: 1, 11: 1, 19: 1, 55: 1, 12: 2, 20: 2, 38: 2, 25: 2, 27: 2, 28: 2, 29: 2,
               30: 2, 48: 2, 80: 2, 26: 3, 9: -1, 17: -1, 35: -1, 53: -1}  # fmt: skip


def charge_ions(system) -> int:
    """A lone ion's formal charge, as the force field charges it, in place: an atom of
    those elements alone in its residue (bonded to nothing, or only to other residues,
    as a metal by CONECT) whose charge is 0, as a PDB file leaves it.  A metal inside
    its molecule (a heme's iron) keeps its own.  Returns how many were charged."""
    anum = np.asarray(system.atoms["anum"])
    q = np.asarray(system.atoms["formal_charge"]).copy()
    want = np.array([ION_CHARGES.get(int(z), 0) for z in anum])
    cand = np.flatnonzero((want != 0) & (q == 0))
    if not len(cand):
        return 0
    res = np.asarray(system.atoms["residue"])
    alone = np.bincount(res, minlength=system.nresidues)[res[cand]] == 1
    cand = cand[alone]
    q[cand] = want[cand]
    system.atoms["formal_charge"] = q
    return len(cand)


def crystal_ions(system, run: bool = False) -> str | None:
    """The selection of a structure's crystal ions, or None if it has none.  A
    crystal's sit on the molecule, as its waters do (crystal_water).  A simulation's are
    the box's salt, put where waters were: the structure is one when its waters are a
    box, its ions mostly off the molecule, or it is a run (``run``).  Then only ions
    bound to the molecule are a crystal's (a zinc on its histidines, kept by the prep)."""
    n = len(system.select(IONS))
    if not n:
        return None
    solute = f"not water and not {IONS} and not hydrogen"
    near = len(system.select(f"{IONS} and within {WATER_NEAR:g} of ({solute})"))
    box = (run or 1 - near / n > WATER_FAR
           or (len(system.select("water")) and crystal_water(system) is None))  # fmt: skip
    if not box:
        return IONS
    bound = f"{IONS} and within {ION_BOUND:g} of ({solute} and element N O S)"
    return bound if len(system.select(bound)) else None


def default_reps(system, cg: bool, ligand: str | None = None, carbon: str = "green",
                 water: bool = True) -> list:  # fmt: skip
    """Cartoon, pocket and ligand (and crystal ions and waters), each where its
    selection has atoms.  ``water``: False leaves the waters out whatever they are (a
    trajectory's are bulk by then, wherever the first frame has them), and the ions
    but those bound to the molecule."""
    if cg:
        lig = ligand or CG_LIGAND
        reps = [
            (CG_POLYMER, "cartoon", "chain", "polymer"),
            (f"(same residue as ({CG_POLYMER} and within {CG_POCKET:g} of ({lig}))) "
             f"and not ({lig})", "ballstick", "restype", "binding site"),
            (f"({lig}) and not resname {CG_SOLVENT}", "ballstick", carbon, "ligand"),
            (f"resname {CG_IONS}", "spheres", "resname", "ions"),
        ]  # fmt: skip
    else:
        lig = ligand or LIGAND
        reps = [
            ("protein or nucleic", "cartoon", "chain", "protein or nucleic"),
            # closed off: 'same residue as' takes everything after it
            # every hydrogen is in these, nonpolar ones included: what is drawn of them
            # is the view's own setting (H: polar, the default, all, none), and a
            # hydrogen left out of the representation could not be shown by it, picked,
            # or grown from in the Builder
            (f"(same residue as ((protein or nucleic) and within {POCKET:g} of ({lig}))) "
             f"and not ({lig})", "sticks", "element", "binding site"),
            (f"same residue as ({lig})", "sticks", f"element/{carbon}", "ligand"),
        ]  # fmt: skip
        # a peptide-like ligand's backbone, found from its bonds where no residue is
        # traced (a pseudopeptide that is one residue): a thin ribbon through it
        if system.nbonds:
            from ..analyze import backbone_strands

            polymer = np.zeros(system.natoms, bool)
            polymer[system.select("(protein and name CA) or (nucleic and name P)").ids] = True
            traced = np.zeros(system.nresidues, bool)
            res = np.asarray(system.atoms["residue"])
            traced[res[polymer]] = True
            runs = backbone_strands(system, ~traced[res])
            if runs:
                ids = sorted({t for run in runs for t, _ in run})
                reps.append(("index " + " ".join(map(str, ids)), "cartoon", carbon, "backbone"))
        ions = crystal_ions(system, run=not water)
        if ions:
            reps.append((f"({ions}) and not ({lig})", "spheres", "element", "ions"))
        crystal = crystal_water(system) if water else None
        if crystal:
            reps.append((f"({crystal}) and not ({lig})", "ballstick", "element", "water"))
    out = [{"sel": sel, "style": style, "color": color, "label": label}
           for sel, style, color, label in reps if len(system.select(sel))]  # fmt: skip
    # the ligand's carbons are the colour that stands out; the cartoon keeps its own
    # scheme, chain by chain.  (It used to be painted white wherever a ligand had a
    # colour, which threw away the one thing that tells a receptor from the peptide
    # bound to it.)
    if not any(r["style"] != "spheres" for r in out):  # no polymer, no ligand: just atoms
        out = [{"sel": "all", "style": "ballstick" if cg else "sticks", "color": "element"}]
    return out


class MemoryTrajectory:
    """Frames held in memory (the structures of a multi-structure file), read as a
    trajectory is: positions (nframes, natoms, 3), boxes (nframes, 3, 3) or none."""

    def __init__(self, positions, boxes=None):
        self.positions = np.asarray(positions, np.float32)
        n = len(self.positions)
        self.boxes = np.zeros((n, 3, 3)) if boxes is None else np.asarray(boxes, float)
        self.natoms = self.positions.shape[1]

    def __len__(self) -> int:
        return len(self.positions)

    def read(self, indices, atoms=None):
        from ..trajectory import Frames

        idx = np.asarray(indices, np.int64)
        pos = self.positions[idx] if atoms is None else self.positions[idx][:, atoms]
        zeros = np.zeros(len(idx))
        return Frames(idx, pos, self.boxes[idx], zeros, zeros.astype(np.int64))


class _AsDrawn:
    """The frames of a session as it draws them -- molecules whole, the glued ones
    together, superposed -- read as a trajectory is.  An analysis that reads these
    measures what is on the screen: raw frames have a protein of several chains in
    several periodic images, and a fit on those is a fit on nothing."""

    def __init__(self, session, frames):
        self.session, self.frames = session, np.asarray(frames, np.int64)
        self.natoms = session.system.natoms

    def __len__(self) -> int:
        return len(self.frames)

    def chunks(self, size: int = 256, atoms=None):
        from ..trajectory import Frames

        s = self.session
        ids = slice(None) if atoms is None else np.asarray(atoms, np.int64)
        for start in range(0, len(self.frames), size):
            idx = self.frames[start : start + size]
            xyz, boxes = [], []
            for i in idx:  # not through the cache: a pass over the run would empty it
                pos, box = s._raw(int(i))
                if s.glue is not None:
                    pos, box = s.glue(pos, box)
                xyz.append(np.asarray(pos, np.float64)[ids])
                boxes.append(np.asarray(box, np.float64))
            zeros = np.zeros(len(idx))
            yield Frames(idx, np.array(xyz), np.array(boxes), zeros, zeros.astype(np.int64))


def _plain(v):
    """A value JSON can hold: a numpy scalar as a Python one, and a float that is
    not finite as None rather than a NaN a browser would choke on."""
    if isinstance(v, np.floating | float):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, np.integer | int):
        return int(v)
    return str(v)


def _gbsa_report(got, which, model: str, salt: float) -> dict:
    """What the page shows of a binding energy: the summary of boonza.gbsa.GBSA,
    rounded, with the frame it was taken on named as the page counts frames."""
    out = {k: round(v, 2) if isinstance(v, float) else v for k, v in got.summary().items()}
    out["best_frame"] = int(which[out.get("best_frame", 0)]) if which else 0
    out["frame_indices"] = [int(i) for i in which]
    out["per_frame"] = [round(float(x), 2) for x in got.total]
    out["model"] = model
    out["salt"] = salt
    out["ligand_atoms"] = got.natoms.get("ligand", 0)
    out["receptor_atoms"] = got.natoms.get("receptor", 0)
    out["how"] = (f"{model}, {salt:g} M salt" if salt else f"{model}, no salt") \
        + ", nonpolar term 0.0072 kcal/mol/Å² × area buried"  # fmt: skip
    return out


def _lay_out_2d(mol, local, rotate: float = 0.0, flip: str = "", branches=()) -> None:
    """Move a molecule's 2D drawing about, in place.  Only the picture changes: these
    are the drawing's own coordinates, not the structure's, and nothing here is saved.

    ``branches`` are applied first, each swinging the j side of bond i-j about j, so
    overlapping groups can be pulled apart; then the mirror, then the turn.  ``local``
    maps the structure's atom to its place in ``mol``."""
    from rdkit.Geometry import Point3D

    conf = mol.GetConformer()
    xy = [[conf.GetAtomPosition(k).x, conf.GetAtomPosition(k).y] for k in range(mol.GetNumAtoms())]

    def turn(points, about, degrees):
        a = math.radians(degrees)
        cos, sin = math.cos(a), math.sin(a)
        for k in points:
            dx, dy = xy[k][0] - about[0], xy[k][1] - about[1]
            xy[k] = [about[0] + dx * cos - dy * sin, about[1] + dx * sin + dy * cos]

    for item in branches or ():
        try:
            i, j, degrees = int(item[0]), int(item[1]), float(item[2])
        except (TypeError, ValueError, IndexError):
            continue
        if i not in local or j not in local:
            continue
        a, b = local[i], local[j]
        bond = mol.GetBondBetweenAtoms(a, b)
        if bond is None:
            continue
        # the j side: everything reachable from b without going back over the bond.
        # A bond in a ring has no side of its own -- the walk comes back round to a --
        # so it is left alone, as it is in the structure
        side, stack, ring = {b}, [b], False
        while stack:
            at = stack.pop()
            for nb in mol.GetAtomWithIdx(at).GetNeighbors():
                k = nb.GetIdx()
                if at == b and k == a:
                    continue
                if k == a:
                    ring = True
                    break
                if k not in side:
                    side.add(k)
                    stack.append(k)
            if ring:
                break
        if ring:
            continue
        turn(side - {b}, xy[b], degrees)
    if flip in ("x", "y"):
        which = 0 if flip == "x" else 1
        middle = sum(p[which] for p in xy) / len(xy) if xy else 0.0
        for k in range(len(xy)):
            xy[k][which] = 2 * middle - xy[k][which]
    if rotate:
        cx = sum(p[0] for p in xy) / len(xy) if xy else 0.0
        cy = sum(p[1] for p in xy) / len(xy) if xy else 0.0
        turn(range(len(xy)), [cx, cy], rotate)
    for k, (x, y) in enumerate(xy):
        conf.SetAtomPosition(k, Point3D(float(x), float(y), 0.0))


class Session:
    """A system, optionally a trajectory, and the Glue applied to its frames.

    ``atoms``: a selection kept for viewing (default all); the trajectory is
    read for those atoms only.  ``whole``, ``center`` and ``fit`` set up a
    :class:`boonza.Glue` on the viewed atoms (``fit`` onto the first frame);
    ``whole`` defaults to on with a trajectory.  ``glue``: molecules touching
    these atoms are kept together across the box, which is what a receptor and
    the ligand bound to it need when a frame wrapped them into different
    images.  ``ligand``: the selection the
    pocket and contacts are about, ``carbon`` its carbons' colour.  ``reps``
    replace the default representations, ``radii`` the atoms' radii (spheres
    from a file of points), ``cg`` the coarse-grained guess.  ``sizes``: radii
    for some atoms only, by selection (a site's points kept with its protein).
    """

    #: the force field of ligands the force fields have no template for, and where an
    #: OpenFF ligand's charges come from: the viewer's (Viewer.set_ligandff)
    ligandff, charge_model = "gaff-2.11", "auto"

    def __init__(self, system, trajectory=None, atoms=None, whole: bool | None = None,
                 center: str | None = None, fit: str | None = None, glue: str | None = None,
                 title: str = "",
                 ligand: str | None = None, carbon: str = "green", reps=None, radii=None,
                 cg: bool | None = None, sizes: dict[str, float] | None = None,
                 numbers=()):  # fmt: skip
        #: per-atom numbers the page may filter on with a slider, by property name.
        #: Named, not all of them: each is an array as long as the atoms, and a
        #: structure made of many parts can carry a dozen.
        self.numbers = tuple(numbers or ())
        self.sizes = dict(sizes or {})
        if atoms is None:
            self.ids = None
            self.system = system
        else:
            ids = system.select(atoms).ids if isinstance(atoms, str) else np.asarray(atoms)
            if len(ids) == 0:
                raise ValueError(f"no atoms in {atoms!r}")
            self.ids = np.asarray(ids, dtype=np.int64)
            self.system = system.clone(self.ids)
        self.trajectory = trajectory
        if trajectory is not None and trajectory.natoms != system.natoms:
            raise ValueError(f"the trajectory has {trajectory.natoms} atoms, "
                             f"the structure {system.natoms}")  # fmt: skip
        self.title = title
        self.cg = is_coarse_grained(self.system) if cg is None else bool(cg)
        # a structure without bond orders (PDB, mmCIF) gets them from names and geometry
        self.guessed_orders = 0
        if not self.cg and radii is None and self.system.nbonds:
            from ..bondorders import guess_bond_orders

            self.guessed_orders = guess_bond_orders(self.system)
        if not self.cg and radii is None:
            charge_ions(self.system)
        self.ligand = ligand
        self.carbon = carbon
        self.reps = reps
        self.radii = None if radii is None else np.asarray(radii, float)
        self.version = 0  # bumped by every edit, so the page knows to reload
        self._lock = threading.RLock()
        self._cache: OrderedDict = OrderedDict()
        self._ss: dict = {}
        self.set_glue(trajectory is not None if whole is None else whole, center, fit, glue)

    @property
    def nframes(self) -> int:
        return len(self.trajectory) if self.trajectory is not None else 1

    def backbone_selection(self) -> str:
        """What a trajectory of this system is superposed on when nothing says: the
        protein's alpha carbons, else the backbone beads a coarse-grained one has
        (empty: neither)."""
        s = self.system
        if len(s.select("protein and name CA")):
            return "protein and name CA"
        beads = [n for n in CG_BACKBONE.split() if len(s.select(f"name {n}"))]
        return f"name {' '.join(beads)}" if beads else ""

    def set_glue(self, whole: bool = True, center: str | None = None,
                 fit: str | None = None, glue: str | None = None) -> None:  # fmt: skip
        """Change the periodic fixing and fitting; frames are recomputed."""
        from ..glue import Glue

        s = self.system
        for sel in (center, fit, glue):
            if sel and len(s.select(sel)) == 0:
                raise ValueError(f"no atoms in {sel!r}")
        with self._lock:
            self.whole, self.center, self.fit = bool(whole), center or None, fit or None
            self.glued = glue or None
            if self.whole or self.center or self.fit or self.glued:
                self.glue = Glue(s, glue=self.glued, center=self.center, fit=self.fit,
                                 whole="all" if self.whole else None,
                                 wrap=self.center is not None)  # fmt: skip
                if self.fit:
                    # fit onto the first frame, whatever frame is asked for first --
                    # as it is drawn: raw, its molecules may sit in different images
                    self.glue(*self._raw(0))
            else:
                self.glue = None
            self._cache.clear()
            self._ss.clear()

    def _raw(self, i: int):
        if self.trajectory is None:
            return self.system.positions, self.system.cell
        f = self.trajectory.read([i], atoms=self.ids)
        return f.positions[0], f.boxes[0]

    def frame(self, i: int):
        """Positions (natoms, 3) float32 and box (3, 3) of frame ``i``, glued."""
        if not 0 <= i < self.nframes:
            raise IndexError(f"frame {i} of {self.nframes}")
        with self._lock:
            if i in self._cache:
                self._cache.move_to_end(i)
                return self._cache[i]
            pos, box = self._raw(i)
            if self.glue is not None:
                pos, box = self.glue(pos, box)
            out = (np.ascontiguousarray(pos, dtype="<f4"), np.asarray(box, dtype=np.float64))
            self._cache[i] = out
            if len(self._cache) > CACHE:
                self._cache.popitem(last=False)
            return out

    def _box(self, box):
        """The box distances wrap in: a trajectory's; a structure's crystal cell is not
        one (it would put symmetry mates' contacts in the asymmetric unit)."""
        return box if self.trajectory is not None and box.any() else None

    def select(self, text: str, frame: int = 0) -> np.ndarray:
        pos, box = self.frame(frame)
        return self.system.select(text, pos=pos.astype(np.float64), cell=self._box(box)).ids

    def family(self, name: str = "kinase", frame: int = 0) -> dict:
        """A protein family's well-known segments in this model (View | Protein Family):
        ``regions`` the family's (key, name) in chain order, ``domains`` what was found,
        each with its chain (name, and index ``c``), the reference it reads most like and
        its residues by key."""
        from ..kinase_regions import REGIONS, kinase_regions

        if name != "kinase":
            raise ValueError(f"no protein family {name!r} (there is: kinase)")
        ss = self.ss(frame)
        with self._lock:
            found = kinase_regions(self.system, ss=ss if any(ss) else None)
            names = self.system.chains["name"]
            domains = [{"chain": str(names[d["chain"]]), "c": d["chain"], "like": d["like"],
                        "regions": d["regions"]} for d in found]  # fmt: skip
        return {"family": name, "regions": [list(r) for r in REGIONS], "domains": domains}

    def ss(self, frame: int = 0) -> list[str]:
        """Simplified DSSP per residue ("H", "E", "C", "" for non-protein)."""
        from ..secondary import dssp

        with self._lock:
            if frame not in self._ss:
                if self.cg and self.radii is None:  # beads: from the trace alone
                    codes = self._trace_ss(frame)
                elif self.cg or len(self.system.select("protein and name CA")) == 0:
                    codes = [""] * self.system.nresidues
                else:
                    pos, box = self.frame(frame)
                    row = dssp(self.system, pos.astype(np.float64), simplified=True,
                               box=self._box(box))[0]  # fmt: skip
                    codes = ["" if c == "NA" else str(c) for c in row]
                if len(self._ss) > CACHE:
                    self._ss.clear()
                self._ss[frame] = codes
            return self._ss[frame]

    def _trace_ss(self, frame: int) -> list[str]:
        s = self.system
        names = [str(x) for x in s.atoms["name"]]
        atom_res = np.asarray(s.atoms["residue"])
        pos = np.full((s.nresidues, 3), np.nan)
        kind = np.zeros(s.nresidues, np.int64)
        frame_pos = self.frame(frame)[0]
        for a, name in enumerate(names):
            if CG_TRACE.get(name) == 1:
                pos[atom_res[a]] = frame_pos[a]
                kind[atom_res[a]] = 1
        chain = np.asarray(s.residues["chain"])
        bead = "BB" if "BB" in names else "CA"
        return trace_secondary_structure(pos, chain, kind, bead)

    def contacts(self, frame: int = 0) -> list:
        """Polar contacts of the ligand: N/O pairs between it and the rest (not water)
        within POLAR_CONTACT, as ``[i, j, distance]``.  A distance, not an H-bond
        test, so structures without hydrogens show them too."""
        if self.cg:
            return []
        lig = f"same residue as ({self.ligand or LIGAND})"
        a = self.select(f"({lig}) and element N O", frame)
        if not len(a):
            return []
        b = self.select(f"(not ({lig})) and not water and element N O and "
                        f"within {POLAR_CONTACT:g} of ({lig})", frame)  # fmt: skip
        if not len(b):
            return []
        pos = self.frame(frame)[0].astype(np.float64)
        d = np.linalg.norm(pos[a][:, None] - pos[b][None], axis=2)
        i, j = np.nonzero(d <= POLAR_CONTACT)
        return [[int(a[x]), int(b[y]), round(float(d[x, y]), 2)] for x, y in zip(i, j, strict=True)]

    def _source_frames(self) -> list:
        """Which other frames of a part's run can be opened beside its pose: boonza
        triage --all-frames writes RUN_initial and RUN_last next to RUN_pose."""
        s = self.system
        if "source" not in s.atoms.props:
            return []
        first = next((str(x) for x in s.atoms["source"] if "_pose." in Path(str(x)).name), None)
        if first is None:
            return []
        f = Path(first)
        return [k for k in ("initial", "last")
                if f.with_name(f.name.replace("_pose.", f"_{k}.")).is_file()]  # fmt: skip

    def topology(self) -> dict:
        """Everything the page needs once: atoms, residues, chains, bonds, defaults."""
        from ..elements import radii, symbol
        from .properties import charges, hydrophobicity, lipophilicity

        s = self.system
        A, R, C = s._atoms, s._residues, s._chains
        anum = np.asarray(A.column("anum"), dtype=np.int64)
        atom_res = np.asarray(A.column("residue"), dtype=np.int64)
        res_chain = np.asarray(R.column("chain"), dtype=np.int64)

        # per residue: the atom traced by the cartoon and the one that orients it
        trace = np.full(s.nresidues, -1, np.int64)
        guide = np.full(s.nresidues, -1, np.int64)
        kind = np.zeros(s.nresidues, np.int64)  # 1 protein, 2 nucleic
        if self.cg:
            names = np.array([str(x) for x in A.column("name")])
            for name, k in CG_TRACE.items():
                ids = np.flatnonzero(names == name)
                trace[atom_res[ids]] = ids
                kind[atom_res[ids]] = k
        elif self.radii is None:
            for sel, k, which in (("protein and name CA", 1, trace),
                                  ("protein and name O", 1, guide),
                                  ("nucleic and name P", 2, trace),
                                  ("nucleic and name \"C1'\"", 2, guide)):  # fmt: skip
                ids = s.select(sel).ids
                which[atom_res[ids]] = ids
                if which is trace:
                    kind[atom_res[ids]] = k

        # a peptide-like backbone where no residue is traced -- a pseudopeptide or a
        # mimic that is one ligand residue, atoms named anyhow: found from the bonds
        strands, alphas = [], []
        if not self.cg and self.radii is None and s.nbonds:
            from ..analyze import backbone_strands

            strands = backbone_strands(s, (trace < 0)[atom_res])
            if strands:
                from ..analyze import backbone_alphas

                alphas = backbone_alphas(s, (trace < 0)[atom_res])
        xyz = np.asarray(s.positions, float)
        strand_ss = [strand_secondary_structure(xyz[[t for t, _ in run]]) for run in strands]
        # atoms of separate molecules on each other: a molecule drawn in overlapping
        # pieces, which Build | Join Overlapping Pieces makes one (no backbone, no
        # ribbon and no force field until then)
        overlapping = 0
        if not self.cg and self.radii is None and self.trajectory is None and s.nbonds:
            from .edit import overlaps

            overlapping = len(overlaps(s))

        if self.radii is not None:
            radius = self.radii
        else:
            radius = bead_radii(s) if self.cg else radii(anum)
        radius = np.array(radius, float)
        for sel, r in self.sizes.items():
            radius[s.select(sel).ids] = r
        carbon = self.carbon
        reps = self.reps or default_reps(s, self.cg, self.ligand, carbon, self.trajectory is None)
        # classes, for the R, S and L picking buttons: 0 receptor, 1 ligand, 2 solvent
        klass = np.ones(s.natoms, np.int64)
        if self.radii is None:
            poly = CG_POLYMER if self.cg else "protein or nucleic"
            solvent = f"resname {CG_SOLVENT}" if self.cg else f"water or {IONS}"
            ids = s.select(poly).ids
            if not self.cg:  # a link of a chain: an amino acid's N, CA, C and O alone are
                # no protein (a peptide-like ligand of one residue carries them too).
                # Every atom of a link counts, not only those the atom-name reading
                # finds: an edited residue inside the chain keeps its atoms' names to
                # itself, and intersecting with the reading made an island of it
                from ..analyze import chain_residues, end_caps

                linked = np.zeros(s.nresidues, bool)
                linked[chain_residues(s, bridge=True)] = True
                # an ACE or NME/NMA cap is bonded to the chain on one side only, but it
                # is the chain's end: a molecule picked from the chain takes it along
                for cap, (capped, _) in end_caps(s).items():
                    if linked[capped]:
                        linked[cap] = True
                # and so is a C-terminal amide's NH2, a residue of one nitrogen bonded
                # to a link's carbon (often named NH2 or NMA without its methyl)
                res = np.asarray(s.atoms["residue"])
                anum = np.asarray(s.atoms["anum"])
                for i, j in zip(np.asarray(s.bonds["i"]), np.asarray(s.bonds["j"]), strict=True):
                    for n, c in ((i, j), (j, i)):
                        rn = res[n]
                        if (anum[n] == 7 and anum[c] == 6 and not linked[rn] and linked[res[c]]
                                and np.count_nonzero((res == rn) & (anum > 1)) == 1):  # fmt: skip
                            linked[rn] = True
                ids = np.flatnonzero(linked[np.asarray(s.atoms["residue"])])
            klass[ids] = 0
            klass[s.select(solvent).ids] = 2
        bonds = s.bonds
        if self.radii is None:
            q = charges(s, self.cg)
        else:
            q = np.zeros(s.natoms)
        has_charges = bool(np.any(np.asarray(s.atoms["charge"]) != 0))
        return {
            "title": self.title,
            # the surface's charges (atoms.q): the file's own partial charges, or
            # by residue (the page then asks for the force field's: surface_charges)
            "q_source": "file" if has_charges else "template",
            "path": str(self.path) if getattr(self, "path", None) else "",
            "editable": self.trajectory is None and self.radii is None,
            # the corner the box is drawn from, when it is not the origin (a membrane
            # built about the origin, where its guides were)
            "box_origin": getattr(self, "box_origin", None),
            "guessed_orders": self.guessed_orders,
            "version": self.version,
            "natoms": s.natoms,
            "nframes": self.nframes,
            "cg": self.cg,
            "ligand": self.ligand or (CG_LIGAND if self.cg else LIGAND),
            "carbon": self.carbon,  # the ligand's carbons' colour
            "solvent": f"resname {CG_SOLVENT}" if self.cg else f"water or {IONS}",
            # a structure assembled from parts can say where each part came from
            "sources": "source" in s.atoms.props,
            "source_frames": self._source_frames(),
            "numbers": self._numbers(),
            "atoms": {
                "name": [str(x) for x in A.column("name")],
                "element": [symbol(int(z)) if z > 0 else "X" for z in anum.tolist()],
                "radius": np.round(radius, 3).tolist(),
                "residue": atom_res.tolist(),
                "bfactor": (
                    np.round(np.asarray(s.atoms["bfactor"], float), 2).tolist()
                    if "bfactor" in s.atoms.props
                    else [0.0] * s.natoms
                ),
                "charge": np.asarray(A.column("formal_charge"), dtype=np.int64).tolist(),
                # what a surface is coloured by (properties.py)
                "q": np.round(q, 3).tolist(),
                "lipo": np.round(hydrophobicity(s, q, self.cg), 2).tolist(),
                # atoms: each one's share of log P, for the lipophilicity potential
                **({} if self.cg else {"fi": np.round(lipophilicity(s), 3).tolist()}),
                "class": klass.tolist(),
                "fragment": np.asarray(s.fragids, dtype=np.int64).tolist(),
            },  # fmt: skip
            "residues": {
                "name": [str(x) for x in R.column("name")],
                # what a sulfono-gamma-AA unit stands for ("LF"), for the sequence bar
                "mimics": self._mimics(s, atom_res),
                "resid": [int(x) for x in R.column("resid")],
                "insertion": [str(x) for x in R.column("insertion")],
                "chain": res_chain.tolist(),
                "trace": trace.tolist(),
                "guide": guide.tolist(),
                "kind": kind.tolist(),
            },
            # backbones the residues do not trace, each [[trace atom, guide atom (-1:
            # none), code], ...]
            # and how it is drawn there: helix (H), strand (E) or coil (C), from the trace
            "strands": [
                [[int(t), int(g), c] for (t, g), c in zip(run, codes, strict=True)]
                for run, codes in zip(strands, strand_ss, strict=True)
            ],  # fmt: skip
            # and the atoms of each that stand where alpha carbons would, to superpose on
            "alphas": alphas,
            "overlaps": overlapping,
            "chains": {
                "name": [str(x) for x in C.column("name")],
                "segid": [str(x) for x in C.column("segid")],
            },
            "bonds": {
                "i": np.asarray(bonds["i"], dtype=np.int64).tolist(),
                "j": np.asarray(bonds["j"], dtype=np.int64).tolist(),
                "order": np.asarray(bonds["order"], dtype=np.int64).tolist(),
            },
            "ss": self.ss(0),
            "glue": {
                "whole": self.whole,
                "center": self.center,
                "fit": self.fit,
                "glue": self.glued,
                "backbone": self.backbone_selection(),
            },
            "reps": reps,
        }

    # --- editing -----------------------------------------------------------------

    UNDO = 30  # edits that can be undone

    def _editable(self) -> None:
        if self.trajectory is not None:
            raise ValueError("editing works on a structure, not a trajectory: "
                             "save a frame and open that")  # fmt: skip
        if self.radii is not None:
            raise ValueError("these are spheres from a file, not a molecule")

    def _remember(self) -> None:
        self._undo = getattr(self, "_undo", [])
        self._undo.append((self.system.copy(), getattr(self, "topo_version", 0), self.ids,
                           self.radii))  # fmt: skip
        del self._undo[: -self.UNDO]
        self._redo = []  # a new edit ends what could be redone

    def _changed(self, topology: bool, keep_forcefield: bool = False) -> dict:
        """After an edit: caches dropped, versions bumped (the page reloads).  A
        topology changed leaves the force field the file came with describing atoms that
        are not there, or missing new ones, and their charges: it goes (Minimize and
        Dynamics parameterize afresh), unless ``keep_forcefield`` (a relabeling)."""
        if topology and not keep_forcefield:
            for name in list(self.system.table_names):
                self.system.del_table(name)
        self.version += 1
        if topology:
            self.topo_version = getattr(self, "topo_version", 0) + 1
        self.set_glue(self.whole, None, None, self.glued)
        return {"version": self.version, "topology": topology, "natoms": self.system.natoms,
                "undo": len(getattr(self, "_undo", []))}  # fmt: skip

    def edit(self, op: str, atoms=(), value=None, hydrogens: bool = True) -> dict:
        """One edit (see boonza.viewer.edit): ``op`` is element, charge, bond, delete,
        hydrogens or join (overlapping pieces into one molecule); ``hydrogens`` adjusts
        the touched atoms' hydrogens after it.  The result's ``picked`` is where
        ``atoms`` went (-1 for deleted ones)."""
        from ..elements import atomic_number, symbol
        from . import edit

        s = self.system
        atoms = [int(a) for a in atoms]
        if any(not 0 <= a < s.natoms for a in atoms):
            raise IndexError("atom index out of range")
        if op == "delete" and (self.trajectory is not None or self.radii is not None):
            return self._drop(atoms)
        self._editable()
        if not atoms and op not in ("molecule", "cap", "cleanup", "protonate", "join"):
            raise ValueError("pick atoms first")
        if op == "molecule":  # a new molecule from SMILES, at the view's centre
            from .edit import add_molecule

            centre, smiles = value["centre"], value["smiles"]
            with self._lock:
                self._remember()
                try:
                    add_molecule(self.system, smiles, np.asarray(centre, float))
                except Exception:
                    self.system = self._undo.pop()[0]
                    raise
                return {**self._changed(topology=True), "picked": []}
        if op == "cap" and not atoms:  # every chain
            atoms = list(range(s.natoms))
        if op == "cleanup":  # positions only
            return self._geometry_edit(lambda s: edit.clean_up(s, atoms))
        if (
            op == "join"
        ):  # pieces that overlap (each capped with the next one's atoms): one molecule
            with self._lock:
                self._remember()
                try:
                    report = edit.join_overlaps(s)
                except Exception:
                    self.system = self._undo.pop()[0]
                    raise
                self._param = None
                index = np.asarray(report.pop("index"))
                was = np.full(s.natoms, -1, np.int64)
                was[index[index >= 0]] = np.flatnonzero(index >= 0)
                return {**self._changed(topology=True), **report, "picked": [],
                        "was": was.tolist()}  # fmt: skip
        if op == "protonate":  # the force field's hydrogens: amino acids and water by template
            with self._lock:
                self._remember()
                try:
                    # the rest (ligands, cofactors) by valence, charged as at pH 7
                    report = edit.prepare(s)
                except Exception:
                    self.system = self._undo.pop()[0]
                    raise
                self._param = None
                return {**self._changed(topology=True), **report, "picked": []}
        with self._lock:
            self._remember()
            before = s.natoms
            s.atoms["view_edit"] = np.arange(1, s.natoms + 1, dtype=np.int64)  # follows atoms
            touched = list(atoms)
            made = None  # the atoms of a residue the edit made, for the page to select
            note = ""  # a caveat of the edit, for the page to show
            try:
                if op == "element":
                    # a hydrogen made heavy grows from where it is (a C becomes CH3, at
                    # a C-C bond's length), as clicking it with the tool does
                    z = atomic_number(str(value))
                    grow = [a for a in atoms if z > 1 and s.atoms["anum"][a] == 1
                            and edit.neighbors(s, a)]  # fmt: skip
                    edit.set_element(s, [a for a in atoms if a not in grow], value)
                    for h in grow:
                        now = int(np.flatnonzero(np.asarray(s.atoms["view_edit"]) == h + 1)[0])
                        new = edit.attach(s, edit.neighbors(s, now)[0][0], now, symbol(z))
                        mark = np.asarray(s.atoms["view_edit"]).copy()
                        mark[new[0]] = h + 1  # the picked hydrogen is the new atom now
                        s.atoms["view_edit"] = mark
                    if grow:  # indices moved; the grown atoms have their hydrogens
                        mark = np.asarray(s.atoms["view_edit"]).tolist()
                        touched = [mark.index(a + 1) for a in atoms if a not in grow]
                elif op == "charge":
                    edit.set_charge(s, atoms, int(value))
                elif op == "bond":
                    if len(atoms) != 2:
                        raise ValueError("pick the two atoms of the bond")
                    edit.set_bond(s, atoms[0], atoms[1], int(value))
                elif op == "delete":
                    adj = edit.bonded(s)
                    near = {b for a in atoms for b, _ in edit.neighbors(s, a, adj)} - set(atoms)
                    index = edit.delete(s, atoms)
                    touched = [int(index[b]) for b in near if index[b] >= 0]
                elif op == "hydrogens":
                    hydrogens = True
                elif op == "attach":  # a functional group in place of a hydrogen
                    a = atoms[0]
                    if s.atoms["anum"][a] == 1:
                        anchor, leaving = edit.neighbors(s, a)[0][0], a
                    else:
                        hs = [b for b, _ in edit.neighbors(s, a) if s.atoms["anum"][b] == 1]
                        if not hs and edit.hydrogens_wanted(s, a):  # no hydrogens (a PDB
                            edit.add_hydrogens(s, a, 1)  # entry): one where it would be
                            hs = [s.natoms - 1]
                        if not hs:
                            raise ValueError("select a hydrogen, or an atom with room for one")
                        anchor, leaving = a, hs[0]
                    smiles = edit.GROUPS.get(str(value), str(value))
                    edit.attach(s, anchor, leaving, smiles)
                    hydrogens = False
                elif op == "fuse":  # a ring through an atom, or fused on a bond
                    edit.fuse(s, atoms, str(value))
                    hydrogens = False
                elif op == "mutate":
                    rs = sorted({int(s.atoms["residue"][a]) for a in atoms})
                    for r in rs:
                        edit.mutate(s, r, str(value))
                    # the page shows them: a mutated side chain in a cartoon-only
                    # view belongs to the ribbon, which draws no side chain
                    made = [a for r in rs for a in s.residue_atoms(r)]
                    hydrogens = False
                elif op == "cap":
                    chains = sorted(
                        {int(s.residues["chain"][s.atoms["residue"][a]]) for a in atoms}
                    )
                    # every chain, where nothing is picked: water, ions and ligands have
                    # no terminus to cap and are no reason to fail: what can be capped is
                    cname = lambda c: str(s.chains["name"][c]).strip() or "?"  # noqa: E731
                    ends = {"N": "N", "C": "C", "both": "NC"}[str(value)]
                    # a chain cut in the middle, or one with a gap, is more than one
                    # piece, and the cut made termini of its own: the pieces to cap are
                    # the ones the picked atoms are in, or all of them where nothing is
                    picked = {}
                    for a in atoms:
                        r = int(s.atoms["residue"][a])
                        picked.setdefault(int(s.residues["chain"][r]), set()).add(r)
                    everything = len(atoms) == s.natoms
                    # named by residue, since each cap renumbers the residues after it
                    want = []
                    for c in chains:
                        for run in edit.pieces(s, c):
                            if not (everything or picked.get(c, set()) & set(run)):
                                continue
                            for end in ends:
                                r = run[0] if end == "N" else run[-1]
                                want.append((c, str(s.residues["name"][r]),
                                             int(s.residues["resid"][r]), end))  # fmt: skip
                    capped, why = [], []
                    for c, name, resid, end in want:
                        r = next((x for x in range(s.nresidues)
                                  if int(s.residues["chain"][x]) == c
                                  and str(s.residues["name"][x]) == name
                                  and int(s.residues["resid"][x]) == resid), None)  # fmt: skip
                        if r is None:
                            continue
                        try:
                            r = edit.cap(s, c, end, residue=r)
                        except ValueError as e:
                            if "no amino acids" not in str(e):
                                why.append(f"chain {cname(c)} {name}{resid} {end}: {e}")
                            continue
                        # a later cap reorders the residues: keep what names this one
                        capped.append((c, str(s.residues["name"][r]),
                                       int(s.residues["resid"][r])))  # fmt: skip
                    if not capped:
                        raise ValueError("; ".join(why) or "no amino acid chain to cap")
                    where = {(int(s.residues["chain"][r]), str(s.residues["name"][r]),
                              int(s.residues["resid"][r])): r
                             for r in range(s.nresidues)}  # fmt: skip
                    made = [a for t in capped for a in s.residue_atoms(where[t])]
                    per_chain = {}
                    for c, n, resid in capped:
                        per_chain.setdefault(c, []).append(f"{n}{resid}")
                    note = "; ".join(f"chain {cname(c)}: {', '.join(v)}"
                                     for c, v in sorted(per_chain.items()))  # fmt: skip
                    # a cap built where a cut was has the other piece in its place
                    x = np.asarray(s.positions, float)
                    anum, res_of = np.asarray(s.atoms["anum"]), np.asarray(s.atoms["residue"])
                    tight = []
                    for t in capped:
                        r = where[t]
                        mine = [a for a in s.residue_atoms(r) if anum[a] > 1]
                        joined = {int(res_of[y]) for a in mine
                                  for y, _ in edit.neighbors(s, a)}  # fmt: skip
                        others = np.flatnonzero((anum > 1) & ~np.isin(res_of, list(joined | {r})))
                        if not len(others) or not mine:
                            continue
                        d = np.linalg.norm(x[mine][:, None, :] - x[others][None, :, :], axis=2)
                        if d.min() >= edit.CAP_CONTACT:
                            continue
                        hit = int(res_of[others[d.min(0).argmin()]])
                        near = f"{s.residues['name'][hit]}{int(s.residues['resid'][hit])}"
                        tight.append(f"{t[1]}{t[2]} is {d.min():.1f} Å from {near}")
                    if tight:
                        note += "; " + ", ".join(tight)
                    if why:
                        note += "; not " + "; ".join(why)
                    hydrogens = False
                elif op == "extend":  # an amino acid more at a chain's N or C terminus
                    chains = sorted(
                        {int(s.residues["chain"][s.atoms["residue"][a]]) for a in atoms}
                    )
                    if len(chains) != 1:
                        raise ValueError("select atoms of one chain")
                    # the piece the picked residues are in, as capping has it: a chain
                    # cut in the middle or with a gap has termini of its own there, and
                    # the chain's first and last residue are not what was picked
                    picked = {int(s.atoms["residue"][a]) for a in atoms}
                    runs = [x for x in edit.pieces(s, chains[0]) if picked & set(x)]
                    if not runs:
                        raise ValueError("no amino acid among the selected atoms")
                    end = str(value.get("end") or "auto").upper()[:1]
                    if end == "A":  # the way the piece is open, or the picked end of it
                        if len(runs) > 1:
                            raise ValueError("the selection spans pieces of the chain: "
                                             "select a residue of the one to grow")  # fmt: skip
                        end = edit.open_end(s, runs[0], picked)
                    run = runs[0] if end == "N" else runs[-1]
                    r = edit.extend(s, chains[0], end, str(value["residue"]), residue=run[0])
                    note = f"{end} terminus"
                    made = s.residue_atoms(r)
                    hydrogens = False
                elif op == "sulfono":  # two amino acids become one sulfono-gamma-AA unit
                    rs = sorted({int(s.atoms["residue"][a]) for a in atoms})
                    r, note = edit.convert_sulfono(s, rs, str(value or "inherit"))
                    made = s.residue_atoms(r)
                    hydrogens = False
                elif op == "sulfono_run":  # a run of amino acids becomes units, patterned
                    rs = sorted({int(s.atoms["residue"][a]) for a in atoms})
                    v = value or {}
                    made_rs, note = edit.convert_sulfono_run(
                        s, rs, str(v.get("r2") or "inherit"),
                        str(v.get("pattern") or "homogeneous"))  # fmt: skip
                    made = [a for r in made_rs for a in s.residue_atoms(r)]
                    hydrogens = False
                elif op == "split":  # the atoms a residue of their own
                    r = edit.split_residue(s, atoms, str(value or ""))
                    made = s.residue_atoms(r)
                    hydrogens = False
                elif op == "residue":  # name, number, chain of the atoms' residues
                    fields = ("name", "resid", "chain")
                    edit.relabel(s, atoms, **{k: value.get(k, "") for k in fields})
                    hydrogens = False
                elif op == "name":
                    if len(atoms) != 1 or not str(value).strip():
                        raise ValueError("pick one atom and give it a name")
                    names = np.asarray(s.atoms["name"]).astype(object)
                    names[atoms[0]] = str(value).strip()[:8]
                    s.atoms["name"] = names.astype(str)
                    hydrogens = False
                else:
                    raise ValueError(f"unknown edit {op!r}")
                # a new or changed atom gets its hydrogens, in a structure without
                # any (a PDB entry) too; a deletion there leaves its neighbors bare
                bare = not (np.asarray(s.atoms["anum"]) == 1).any()
                if hydrogens and not (op == "delete" and bare):
                    edit.adjust_hydrogens(s, [a for a in touched if a < s.natoms])
            except Exception:
                self.system = self._undo.pop()[0]
                raise
            # where the picked atoms are now (-1: deleted); added hydrogens carry 0
            tags = s.atoms["view_edit"].tolist()
            where = {int(k) - 1: i for i, k in enumerate(tags) if k}
            s.atoms.del_prop("view_edit")
            # and every atom's index before the edit (-1: new), for the page to carry
            # its representations, selection and labels over by index, not by name
            # (names repeat: chains A of protein and of water, a resid in two chains)
            relabel = op in ("residue", "name", "split")  # the same atoms and bonds
            out = {**self._changed(topology=True, keep_forcefield=relabel),
                   "picked": [where.get(a, -1) for a in atoms],
                   "was": [int(k) - 1 for k in tags]}  # fmt: skip
            if op == "charge":
                # what it did, for the page to say; and with no hydrogen added or
                # removed the atoms and bonds are the ones the page has: it sets the
                # charges it shows and reloads nothing (the force field above is
                # still dropped: its charges were for the old formal charges)
                q = s.atoms["formal_charge"]
                out["charges"] = [[a, int(q[a])] for a in out["picked"] if a >= 0]
                out["hydrogens"] = int(s.natoms - before)
                if s.natoms == before and out["was"] == list(range(before)):
                    out["topology"] = False
                    del out["was"]
            if made is not None:
                out["made"] = [int(a) for a in made]
            if note:
                out["note"] = note
            return out

    def _drop(self, atoms) -> dict:
        """Delete from a trajectory's view, or points of a set of spheres: the atoms
        (and their hydrogens) leave what is drawn; the file and trajectory stay."""
        from .edit import bonded, neighbors

        if not atoms:
            raise ValueError("pick atoms first")
        s = self.system
        gone = set(atoms)
        adj, anum = bonded(s), np.asarray(s.atoms["anum"])
        for a in atoms:
            gone |= {b for b, _ in neighbors(s, a, adj) if anum[b] == 1}
        keep = np.setdiff1d(np.arange(s.natoms), sorted(gone))
        if not len(keep):
            raise ValueError("that is every atom: close the model instead (File | Close)")
        with self._lock:
            self._remember()
            full = np.arange(s.natoms) if self.ids is None else self.ids
            self.ids = np.asarray(full[keep], np.int64)
            self.system = s.clone(keep)
            if self.radii is not None:
                self.radii = self.radii[keep]
            picked = np.full(s.natoms, -1, np.int64)
            picked[keep] = np.arange(len(keep))
            # a clone of the rest keeps the terms among it
            return {
                **self._changed(topology=True, keep_forcefield=True),
                "picked": picked[atoms].tolist(),
            }

    def smiles(self, atoms=(), exact: bool = False) -> list[dict]:
        """SMILES of each molecule the atoms are in (default: every molecule that is not
        polymer, water or ions): canonical, isomeric, hydrogens implicit.  ``exact``:
        of the atoms themselves, each bonded piece of them, whatever they are (a
        residue of a chain, a ligand read as protein, a water), a bond cut where the
        piece ends filled with hydrogen."""
        from rdkit import Chem

        from ..chem import remove_hs, to_rdkit

        s = self.system
        if self.radii is not None:
            return []
        frag = np.asarray(s.fragids)
        if exact and len(atoms):  # the pieces the atoms make, bonded among themselves
            picked = sorted({int(a) for a in atoms})
            parent = {a: a for a in picked}

            def root(a):
                while parent[a] != a:
                    parent[a] = parent[parent[a]]
                    a = parent[a]
                return a

            for i, j in zip(s.bonds["i"].tolist(), s.bonds["j"].tolist(), strict=True):
                if i in parent and j in parent:
                    parent[root(i)] = root(j)
            pieces: dict = {}
            for a in picked:
                pieces.setdefault(root(a), []).append(a)
            frag = np.full(s.natoms, -1, np.int64)
            for k, piece in enumerate(pieces.values()):
                frag[piece] = k
            frags = list(range(len(pieces)))
        elif len(atoms):
            frags = sorted({int(frag[int(a)]) for a in atoms})
        else:
            small = CG_LIGAND if self.cg else "not (protein or nucleic or water or ions)"
            ids = s.select(small).ids
            frags = sorted({int(f) for f in frag[ids]})
        out = []
        for f in frags[:50]:
            ids = np.flatnonzero(frag == f)
            heavy = int((np.asarray(s.atoms["anum"])[ids] > 1).sum())
            r = int(s.atoms["residue"][ids[0]])
            name = str(s.residues["name"][r])
            if self.cg:
                out.append({"name": name, "atoms": len(ids), "heavy": heavy, "smiles": "",
                            "note": "beads have no SMILES"})  # fmt: skip
                continue
            if heavy > 300:
                out.append({"name": name, "atoms": len(ids), "heavy": heavy, "smiles": "",
                            "note": f"{heavy} heavy atoms: too large for a SMILES"})  # fmt: skip
                continue
            try:
                mol = to_rdkit(s, ids, sanitize=True, implicit_hydrogens=True)
                text = Chem.MolToSmiles(remove_hs(mol))
                note = ""
            except Exception as e:  # a valence RDKit rejects (a metal, a half-built atom)
                mol = to_rdkit(s, ids, sanitize=False, implicit_hydrogens=False)
                text = Chem.MolToSmiles(mol)
                note = f"not a valid molecule ({str(e).splitlines()[0][:80]})"
            out.append({"name": name, "atoms": len(ids), "heavy": heavy, "smiles": text,
                        "note": note})  # fmt: skip
        return out

    #: what Download writes, by extension
    FORMATS = ("pdb", "cif", "sdf", "mae", "dms", "gro")

    def molecules(self, atoms=()) -> list[np.ndarray]:
        """The atoms of each molecule ``atoms`` are in (default: each small molecule)."""
        s = self.system
        frag = np.asarray(s.fragids)
        if len(atoms):
            frags = sorted({int(frag[int(a)]) for a in atoms})
        else:
            small = CG_LIGAND if self.cg else "not (protein or nucleic or water or ions)"
            frags = sorted({int(f) for f in frag[s.select(small).ids]})
        return [np.flatnonzero(frag == f) for f in frags]

    def export(self, fmt: str, atoms=(), frame: int = 0) -> tuple[bytes, str]:
        """The model (or ``atoms``) as a file's bytes and a name for it, at ``frame``.
        SDF holds one entry per molecule: those of ``atoms``, else the small ones."""
        import tempfile
        from pathlib import Path

        from ..io import save
        from ..io.sdf import save_sdf

        fmt = fmt.lower().lstrip(".")
        if fmt not in self.FORMATS:
            raise ValueError(f"download as one of {', '.join(self.FORMATS)}")
        s = self.system.clone()
        s.positions = np.asarray(self.frame(frame)[0], float)
        atoms = [int(a) for a in atoms]
        stem = Path(self.title or "model").name.split(".")[0].replace(" ", "_") or "model"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"out.{fmt}"
            if fmt == "sdf":
                mols = self.molecules(atoms)
                if not mols:
                    raise ValueError("no molecule to write: select one (double-click it)")
                if sum(len(m) for m in mols) > 20000:
                    raise ValueError("SDF is for molecules: select the ligands to write")
                for k, ids in enumerate(mols):
                    save_sdf(s.clone(ids), path, append=k > 0)
                name = f"{stem}_{'molecules' if len(mols) > 1 else 'molecule'}.sdf"
            else:
                save(s.clone(atoms) if atoms else s, path)
                name = f"{stem}{'_selection' if atoms else ''}.{fmt}"
            return path.read_bytes(), name

    def hbonds(self, a: str, b: str | None = None, frame: int = 0) -> dict:
        """Hydrogen bonds between selections ``a`` and ``b`` (default: ``a`` and the
        rest).  With hydrogens, by geometry (D-A within 3.5 A, D-H...A above 120
        degrees, as viewers draw them); without, N and O pairs within 3.5 A of different
        residues."""
        from ..hbonds import hbonds

        if self.cg or self.radii is not None:
            raise ValueError("hydrogen bonds need atoms, not beads or points")
        s = self.system
        pos, box = self.frame(frame)
        pos = np.asarray(pos, np.float64)
        chains = a == "@chains"  # every interface: pairs of atoms in different chains

        def side(x):
            if isinstance(x, list | tuple | np.ndarray):
                return np.asarray(x, np.int64)
            if x == "@ligand":
                x = f"same residue as ({self.ligand or LIGAND})"
            return self.select("not water" if x == "@chains" else x, frame)

        A = side(a)
        B = A if chains else side(b) if b else np.setdiff1d(np.arange(s.natoms), A)
        if not len(A) or not len(B):
            raise ValueError("no atoms on one side")
        anum = np.asarray(s.atoms["anum"])
        both = np.union1d(A, B)
        # hydrogens placed: most nitrogens carry one (a ligand built with them beside a
        # crystal structure without them does not count)
        bi, bj = np.asarray(s.bonds["i"]), np.asarray(s.bonds["j"])
        with_h = np.zeros(s.natoms, bool)
        with_h[bi[anum[bj] == 1]] = True
        with_h[bj[anum[bi] == 1]] = True
        nitrogens = both[anum[both] == 7]
        if len(nitrogens) and with_h[nitrogens].mean() > 0.5:
            box = self._box(box)
            r = hbonds(
                s,
                pos,
                box=box if box is not None else np.zeros((3, 3)),
                between=(A, B),
                d_a_cutoff=3.5,
                angle_cutoff=120.0,
            )  # a viewer's, looser than MD's
            found = zip(r.donor, r.acceptor, r.distance, strict=True)
            pairs = [[int(d), int(x), round(float(dist), 2)] for d, x, dist in found]
            how = "D-A within 3.5 A, D-H...A above 120 degrees"
        else:
            res = np.asarray(s.atoms["residue"])
            na = A[np.isin(anum[A], (7, 8))]
            nb = B[np.isin(anum[B], (7, 8))]
            pairs = []
            if len(na) and len(nb):
                d = np.linalg.norm(pos[na][:, None] - pos[nb][None], axis=2)
                i, j = np.nonzero((d <= 3.5) & (res[na][:, None] != res[nb][None]))
                pairs = [[int(na[x]), int(nb[y]), round(float(d[x, y]), 2)]
                         for x, y in zip(i, j, strict=True)]  # fmt: skip
            how = "no hydrogens: N and O pairs within 3.5 A"
        if chains:
            chain = np.asarray(s.residues["chain"])[np.asarray(s.atoms["residue"])]
            pairs = [p for p in pairs if chain[p[0]] != chain[p[1]]]
        return {"pairs": pairs, "method": how}

    def undo(self) -> dict:
        if not getattr(self, "_undo", None):
            raise ValueError("nothing to undo")
        with self._lock:
            self._redo = getattr(self, "_redo", [])
            self._redo.append((self.system, getattr(self, "topo_version", 0), self.ids,
                               self.radii))  # fmt: skip
            self.system, self.topo_version, self.ids, self.radii = self._undo.pop()
            return self._changed(topology=True, keep_forcefield=True)  # the one it had

    def redo(self) -> dict:
        if not getattr(self, "_redo", None):
            raise ValueError("nothing to redo")
        with self._lock:
            self._undo.append((self.system, getattr(self, "topo_version", 0), self.ids,
                               self.radii))  # fmt: skip
            self.system, self.topo_version, self.ids, self.radii = self._redo.pop()
            return self._changed(topology=True, keep_forcefield=True)

    def _geometry_edit(self, change) -> dict:
        """A change of positions only (``change(system)`` returns a report)."""
        self._editable()
        with self._lock:
            self._remember()
            try:
                report = change(self.system)
            except Exception:
                self.system = self._undo.pop()[0]
                raise
            return {**self._changed(topology=False), **(report or {})}

    def set_positions(self, atoms, xyz) -> dict:
        """Put ``atoms`` at ``xyz`` (A): atoms moved with the mouse."""
        atoms = np.asarray(atoms, np.int64)
        xyz = np.asarray(xyz, float).reshape(-1, 3)
        if len(atoms) != len(xyz):
            raise ValueError("one position per atom")

        def change(s):
            pos = np.array(s.positions, float)
            pos[atoms] = xyz
            s.positions = pos

        return self._geometry_edit(change)

    def set_distance(self, atoms, length: float) -> dict:
        from .edit import set_distance

        a, b = (int(x) for x in atoms)
        return self._geometry_edit(lambda s: {"value": round(set_distance(s, a, b, length), 4)})

    def helix_trace(self, atoms=()) -> tuple[np.ndarray, np.ndarray]:
        """What a turn about a helix's axis moves and the trace its axis is read from:
        ``(atoms, trace atoms)``.  The whole molecules of ``atoms`` move (every atom,
        with none given), and the trace is their alpha carbons in order, or for a
        backbone found from bonds the atoms that stand for them; where ``atoms``
        themselves hold four or more of those (one helix of several, selected), the
        axis is that helix's."""
        from ..analyze import backbone_alphas

        s = self.system
        picked = np.unique(np.asarray(list(atoms), np.int64))
        if len(picked):
            frag = np.asarray(s.fragids)
            moving = np.flatnonzero(np.isin(frag, frag[picked]))
        else:
            moving = np.arange(s.natoms)
        if self.cg:
            trace = s.select("name BB GC").ids
        else:
            trace = s.select("protein and name CA").ids
        trace = trace[np.isin(trace, moving)]
        if not len(trace) and s.nbonds and not self.cg:
            trace = np.array([a for run in backbone_alphas(s, moving) for a in run], np.int64)
        own = trace[np.isin(trace, picked)]
        if len(own) >= 4:
            trace = own
        if len(trace) < 4:
            raise ValueError(
                "no backbone to read an axis from: select a helix (four residues of it "
                "or more), or atoms of a molecule with one"
            )
        return moving, trace

    def helix_axis(self, atoms=()) -> dict:
        """The axis a turn of ``atoms`` would be about and what it would move (see
        helix_trace), for the page to show the turn while its slider is dragged."""
        from . import edit

        moving, trace = self.helix_trace(atoms)
        centre, axis, radius = edit.helix_axis(np.asarray(self.system.positions, float)[trace])
        return {"atoms": [int(a) for a in moving], "trace": int(len(trace)),
                "radius": round(float(radius), 2), "axis": [float(x) for x in axis],
                "centre": [float(x) for x in centre]}  # fmt: skip

    def turn_helix(self, atoms=(), degrees: float = 0.0, slide: float = 0.0) -> dict:
        """Turn the molecules of ``atoms`` (all, with none) by ``degrees`` about the
        axis of their helix and move them ``slide`` A along it, N to C: which side
        chains face a partner, and the register, without tilting the helix.  The axis
        is read from the trace (see helix_trace) each time, so turns add up."""
        from . import edit

        degrees, slide = float(degrees), float(slide)
        if not (np.isfinite(degrees) and np.isfinite(slide)):
            raise ValueError("an angle in degrees and a distance in Å")

        def change(s):
            moving, trace = self.helix_trace(atoms)
            centre, axis, radius = edit.helix_axis(np.asarray(s.positions, float)[trace])
            edit.turn_about_axis(s, moving, centre, axis, degrees, slide)
            return {"degrees": degrees, "slide": slide, "atoms": int(len(moving)),
                    "trace": int(len(trace)), "radius": round(radius, 2),
                    "axis": [round(float(x), 4) for x in axis],
                    "centre": [round(float(x), 3) for x in centre]}  # fmt: skip

        return self._geometry_edit(change)

    def set_angle(self, atoms, degrees: float) -> dict:
        from .edit import set_angle

        a, b, c = (int(x) for x in atoms)
        return self._geometry_edit(lambda s: {"value": round(set_angle(s, a, b, c, degrees), 3)})

    @staticmethod
    def _mimics(s, atom_res) -> list:
        if "sga_pair" not in s.atoms.props:
            return [""] * s.nresidues
        out = [""] * s.nresidues
        for a, pair in enumerate(np.asarray(s.atoms["sga_pair"])):
            if pair:
                out[int(atom_res[a])] = str(pair)
        return out

    def _numbers(self) -> dict:
        """The atom properties named in ``numbers``, one value an atom, for the
        page's sliders.

        A value that is not finite goes out as null.  A filter has nothing to say
        about an atom whose number was never measured, and the page leaves such an
        atom as it was rather than hiding it -- so filtering a merged set of
        ligands by what each one's run did does not take the protein with it.  A
        string property is not a number and is left out.
        """
        out = {}
        A = self.system.atoms
        for name in self.numbers:
            if name not in A.props:
                continue
            col = np.asarray(A[name])
            if col.dtype.kind in "iub":
                out[name] = [int(v) for v in col.tolist()]
            elif col.dtype.kind == "f":
                vals = np.round(col.astype(float), 3)
                out[name] = [None if not np.isfinite(v) else v for v in vals.tolist()]
        return out

    def align(self, reference, method: str = "matchmaker", sel: str | None = None,
              ref_sel: str | None = None, chain: str | None = None,
              ref_chain: str | None = None, ref_frame: int | None = None) -> dict:  # fmt: skip
        """Superpose this model onto ``reference`` (a Session) with boonza: matchmaker
        (sequence alignment and pruning, as ChimeraX; ``chain`` and ``ref_chain`` pick
        the chains), cealign (structure only), superpose (one atom a residue, paired by
        sequence) or pair (``sel`` atom for atom onto ``ref_sel``, in order, no pruning).
        ``sel`` and ``ref_sel`` (default: ``sel``) are the atoms of each that count, by
        default the alpha carbons; the whole model moves.  A model whose backbone is
        found from its bonds (a peptide mimic that is one ligand residue) has no alpha
        carbons and no sequence: cealign and pair take the atoms of its backbone that
        stand where alpha carbons would (boonza.analyze.backbone_alphas).
        ``ref_frame``: the frame of a reference that is a trajectory (default: its
        first), superposed onto as it is drawn -- glued, wrapped and fitted.  Its
        structure's own positions are the ones it was loaded with, which a run has
        since wrapped by whole lattice vectors, and superposing onto those leaves the
        two a box apart."""
        from ..align import superpose
        from ..matchmaker import matchmaker

        if method not in ("matchmaker", "cealign", "superpose", "pair"):
            raise ValueError("method: matchmaker, cealign, superpose or pair")
        ref = reference.system
        if reference.trajectory is not None:
            # the frame on screen, not the structure the trajectory was opened with
            i = 0 if ref_frame is None else max(0, min(int(ref_frame), reference.nframes - 1))
            pos, _ = reference.frame(i)
            ref = ref.clone(np.arange(ref.natoms))
            ref.positions = np.asarray(pos, dtype=np.float64)
        sides = (("this model", self.system, sel), ("the reference", ref, ref_sel or sel))
        for name, s, q in sides:
            if q and not len(s.select(q)):
                raise ValueError(f"no atoms of {name} in {q!r}")

        def found(s):
            """The alpha-like atoms of a backbone found from bonds, in a model no
            residue of which is traced (else nothing)."""
            if not s.nbonds or len(s.select("name CA BB GC or (nucleic and name P)")):
                return []
            from ..analyze import backbone_alphas

            return [a for run in backbone_alphas(s) for a in run]

        def alphas(s, q):
            """``q``, or with none given the alpha carbons -- of a model that has
            none, the atoms of a backbone found from its bonds that stand for them."""
            ids = [] if q else found(s)
            return q or ("index " + " ".join(map(str, ids)) if ids else "name CA")

        # a backbone found from bonds has no sequence to align: by structure, or in order
        bare = [name for name, s, _ in sides if found(s)]
        if bare and method in ("matchmaker", "superpose"):
            raise ValueError(f"{bare[0]} has no residues with a sequence to align "
                             "(a backbone found from its bonds): superpose by structure "
                             "only (CE), or atom for atom")  # fmt: skip

        def change(s):
            if method == "matchmaker":
                r = matchmaker(s, ref, mobile_chain=chain or None,
                               reference_chain=ref_chain or None)  # fmt: skip
                a, b = r.aligned_mobile, r.aligned_reference
                pairs = [(x, y) for x, y in zip(a, b, strict=True) if x != "-" and y != "-"]
                same = sum(1 for x, y in pairs if x == y)
                return {"rmsd": round(float(r.rmsd), 3), "full_rmsd": round(float(r.full_rmsd), 3),
                        "pairs": int(len(r.kept)), "paired": int(len(r.mobile_atoms)),
                        "identity": round(same / len(pairs), 3) if pairs else None}  # fmt: skip
            if method == "cealign":
                r, onto = self._ce_best(s, ref, sel or None, ref_sel or sel or None)
                return {"rmsd": round(float(r.rmsd), 3), "pairs": int(len(r.mobile_atoms)),
                        "z_score": round(float(r.z_score), 2), "chain": onto}  # fmt: skip
            if method == "pair":
                qa, qb = alphas(s, sel), alphas(ref, ref_sel or sel)
                a, b = s.select(qa), ref.select(qb)
                if len(a) != len(b):
                    raise ValueError("atom for atom needs as many atoms on each side: "
                                     f"{len(a)} and {len(b)}")  # fmt: skip
                r = superpose(s, ref, sel=qa, ref_sel=qb, match="order", cutoff=None)
                return {"rmsd": round(float(r.rmsd), 3), "pairs": int(r.n_used)}
            r = superpose(s, ref, sel=sel or "protein and name CA", ref_sel=ref_sel or None)
            return {"rmsd": round(float(r.rmsd), 3), "pairs": int(r.n_used)}

        out = self._geometry_edit(change)
        return {**out, "method": method}

    @staticmethod
    def _ce_best(s, ref, sel, ref_sel):
        """CE of ``s`` onto ``ref``, and onto each chain of ``ref`` by itself where it
        has several: ``(the best result, applied; the chain it is onto, or None for the
        reference as a whole)``.  CE keeps the longest path it finds, so a short helix
        set against a receptor and the peptide bound to it is strung along the receptor,
        loosely, when it lies on the peptide almost atom for atom.  The results are
        ranked as a TM-score ranks them -- every pair counts, by how close it is --
        and one chain is taken only where it is clearly better than the whole."""
        from ..ce import _guide_atoms, cealign

        def score(r):
            return len(r.mobile_atoms) / (1.0 + (float(r.rmsd) / 3.0) ** 2)

        best, onto, failed = None, None, None
        try:
            best = cealign(s, ref, sel=sel, ref_sel=ref_sel, apply=False)
        except (ValueError, RuntimeError) as e:  # no path through the whole: a chain may do
            failed = e
        guide = _guide_atoms(ref, ref_sel)
        chain = np.asarray(ref.residues["chain"])[np.asarray(ref.atoms["residue"])[guide]]
        if len(set(chain.tolist())) > 1:
            top = 1.2 * score(best) if best else 0.0
            for c in dict.fromkeys(chain.tolist()):
                ids = guide[chain == c]
                if len(ids) < 8:
                    continue
                try:
                    r = cealign(s, ref, sel=sel, ref_sel="index " + " ".join(map(str, ids)),
                                apply=False)  # fmt: skip
                except (ValueError, RuntimeError):
                    continue
                if score(r) > top:
                    best, top, onto = r, score(r), str(ref.chains["name"][c])
        if best is None:
            raise failed
        s.positions = best.apply(s.positions)
        if s.cell.any():
            s.cell = s.cell @ best.rotation.T
        return best, onto

    def atom_info(self, a: int, assign: bool = False) -> dict:
        """What an atom is, and its force field: the partial charge and Lennard-Jones
        sigma (A) and epsilon (kcal/mol) from the file's force field, else from the one
        Minimize uses once it is assigned (``assign`` assigns it now)."""
        from .edit import neighbors

        s = self.system
        a = int(a)
        if not 0 <= a < s.natoms:
            raise IndexError(f"atom {a} of {s.natoms}")
        r = int(s.atoms["residue"][a])
        out = {"index": a, "name": str(s.atoms["name"][a]), "anum": int(s.atoms["anum"][a]),
               "formal_charge": int(s.atoms["formal_charge"][a]),
               "mass": round(float(s.atoms["mass"][a]), 3),
               "residue": f"{s.residues['name'][r]}{int(s.residues['resid'][r])}",
               "bonds": [[int(b), int(o)] for b, o in neighbors(s, a)]}  # fmt: skip
        # whatever else the file put on the atom, so clicking one tells you
        props = {p: _plain(s.atoms[p][a]) for p in s.atoms.props}
        if props:
            out["properties"] = props
        source, sys_, k = None, None, a
        if "nonbonded" in s.table_names:
            source, sys_ = "file", s
        elif self.radii is None and (assign or getattr(self, "_param", None) is not None):
            # a click describes with the force field there is: only Assign makes one
            have = getattr(self, "_param", None)
            fresh = have is not None and have[0][0] == getattr(self, "topo_version", 0)
            sys_ = have[1] if fresh and not assign else self._parameterized()
            order = np.asarray(sys_.atoms["view_index"])
            k = int(np.flatnonzero(order == a)[0])
            source = "assigned"
        if sys_ is not None:
            out["charge"] = round(float(sys_.atoms["charge"][k]), 4)
            nb = sys_.table("nonbonded")
            rows = np.flatnonzero(np.asarray(nb.atoms)[:, 0] == k)
            if len(rows):
                pid = int(np.asarray(nb.param_ids)[rows[0]])
                for key in ("sigma", "epsilon", "type"):
                    if key in nb.params.props:
                        v = nb.params[key][pid]
                        out[key] = str(v) if key == "type" else round(float(v), 4)
            out["force_field"] = source
            if source == "assigned":
                out["ligandff"] = self._param[0][1]
        return out

    def set_ligand(self, atoms) -> dict:
        """These atoms (whole residues) are the ligand: pocket, contacts, minimize.

        With the default representations in use, the new ones are returned too: they
        name the ligand and its pocket in their selections, so choosing a different
        ligand leaves them drawing the one before it.  Representations of your own are
        left alone (``reps`` is then None here)."""
        atoms = [int(a) for a in atoms]
        if not atoms:
            raise ValueError("select the ligand's atoms first")
        self.ligand = "same residue as index " + " ".join(map(str, atoms))
        reps = None
        if self.reps is None:
            reps = default_reps(self.system, self.cg, self.ligand, self.carbon,
                                self.trajectory is None)  # fmt: skip
        return {"ligand": self.ligand, "reps": reps}

    def stereocentre(self, atom: int) -> dict:
        """What an atom is as a stereocentre (see :func:`edit.stereocentre`), for the
        menu to offer R/S, and D/L on an alpha carbon."""
        from .edit import stereocentre

        return stereocentre(self.system, int(atom))

    def set_chirality(self, atom: int, want: str) -> dict:
        """Turn a stereocentre over to ``want`` (R, S, D or L), its two smallest
        branches swapped, nothing minimized (:func:`edit.set_chirality`)."""
        from .edit import set_chirality

        self._editable()
        with self._lock:
            self._remember()
            try:
                report = set_chirality(self.system, int(atom), want)
            except Exception:
                self.system = self._undo.pop()[0]
                raise
            return {**self._changed(topology=False), **report}

    def save(self, path) -> dict:
        """Write the structure; with a warning when the format cuts something short
        (a residue name past PDB's 4 characters)."""
        from ..io import _format, save

        save(self.system, path)
        out = {"path": str(path)}
        if _format(path, None) == ".pdb":
            long = sorted({str(n) for n in self.system.residues["name"] if len(str(n)) > 4})
            if long:
                out["warning"] = (f"PDB keeps 4 characters of a residue name: {', '.join(long[:5])}"
                                  + (" ..." if len(long) > 5 else "") + " cut short; MAE or DMS "
                                  "keep them whole")  # fmt: skip
        return out

    def surface_charges(self) -> dict:
        """The charges an electrostatic surface is coloured by: the force field's
        (edit.amber_charges) where it has templates, the residue charges elsewhere;
        made once per topology."""
        from .edit import amber_charges
        from .properties import charges

        key = getattr(self, "topo_version", 0)
        cached = getattr(self, "_surface_q", None)
        if cached is None or cached[0] != key:
            q = charges(self.system, self.cg)
            own = np.any(np.asarray(self.system.atoms["charge"]) != 0)
            if self.cg or self.radii is not None or own:  # beads, points, or its own
                out = {"q": q, "assigned": 0}
            else:
                amber, has = amber_charges(self.system)
                q[has] = amber[has]
                out = {"q": q, "assigned": int(has.sum())}
            self._surface_q = (key, out)
        out = self._surface_q[1]
        return {"q": np.round(out["q"], 4).tolist(), "assigned": out["assigned"],
                "natoms": self.system.natoms, "force_field": "Amber ff19SB"}  # fmt: skip

    def _ready(self, log=print):
        """The force-field copy, the structure prepared first when it is not ready for
        it (straight from the PDB: no hydrogens, a backbone cut at CA, a ligand without
        its charges) -- see boonza.viewer.edit.prepare.  Returns it and what preparing
        did (None when it was not needed).  Under the lock, after _remember."""
        from . import edit

        anum = np.asarray(self.system.atoms["anum"])
        if (anum == 1).any():
            try:
                return self._parameterized(log=log), None
            except Exception as e:  # noqa: BLE001 -- prepared below, or this is raised
                first = e
        else:
            first = None
        work = self.system.copy()
        polymer = work.select("protein or nucleic").ids
        bare = not (anum[polymer] == 1).any() if len(polymer) else first is None
        before = work.natoms
        report = edit.prepare(work, polymer=bare)
        if work.natoms == before and not bare:  # nothing to prepare: the error stands
            raise first
        self.system = work
        self._param = None
        self.topo_version = getattr(self, "topo_version", 0) + 1
        try:
            p = self._parameterized(log=log)
        except Exception as e:
            if first is not None:
                raise first from e
            raise
        return p, report

    def _unready(self) -> None:
        """A failed minimize or dynamics: back to the structure before it (preparing
        it, too, is undone)."""
        self.system, version = self._undo.pop()[:2]
        if version != getattr(self, "topo_version", 0):
            self.topo_version, self._param = version, None

    def _parameterized(self, log=print):
        """The force-field copy for energies, kept until the topology changes."""
        from .edit import parameterize

        key = (getattr(self, "topo_version", 0), self.ligandff, self.charge_model)
        cached = getattr(self, "_param", None)
        if cached is None or cached[0] != key:
            try:
                self._param = (key, parameterize(self.system, log=log, ligandff=self.ligandff,
                                                 charge_model=self.charge_model))  # fmt: skip
            except Exception as e:
                if getattr(e, "atoms", None):  # this model's atoms, for the page
                    e.session = self
                raise
        p = self._param[1]
        p.positions = np.asarray(self.system.positions)[np.asarray(p.atoms["view_index"])]
        return p

    def dihedral(self, atoms, side: str = "smaller") -> dict:
        """The a-b-c-d angle and the atoms that turn with it.  Two bonded atoms are
        the bond: its outer atoms are chosen (boonza.viewer.edit.dihedral_from_bond).

        ``side`` picks which side of the bond turns, the smaller by default.  Both are
        returned -- ``other`` is the one not picked -- so that the viewer can turn the
        other without asking again."""
        from .edit import dihedral_angle, dihedral_from_bond, dihedral_name, rotating_side

        self._editable()
        atoms = [int(x) for x in atoms]
        if len(atoms) == 2:
            atoms = dihedral_from_bond(self.system, *atoms)
        elif len(atoms) != 4:
            raise ValueError("pick a bond (two atoms) or four atoms")
        a, b, c, d = atoms
        moving, sign = rotating_side(self.system, b, c, side)
        far, far_sign = rotating_side(self.system, b, c, "b" if sign > 0 else "c")
        return {"angle": round(dihedral_angle(self.system.positions, a, b, c, d), 2),
                "atoms": atoms, "name": dihedral_name(self.system, atoms),
                "moving": moving.tolist(), "sign": sign,
                "side": "c" if sign > 0 else "b",
                "other": {"moving": far.tolist(), "sign": far_sign,
                          "side": "b" if sign > 0 else "c"}}  # fmt: skip

    def set_dihedral(self, atoms, degrees: float, side: str = "smaller") -> dict:
        from .edit import set_dihedral

        self._editable()
        with self._lock:
            self._remember()
            angle = set_dihedral(self.system, *(int(x) for x in atoms), float(degrees),
                                 side=side)  # fmt: skip
            return {**self._changed(topology=False), "angle": round(angle, 2)}

    def dihedral_scan(self, atoms, step: float = 10.0, side: str = "smaller") -> dict:
        from .edit import dihedral_scan

        self._editable()
        with self._lock:
            return dihedral_scan(self.system, *(int(x) for x in atoms), self._parameterized(),
                                 step=step, alone=self._alone(int(atoms[1])),
                                 side=side)  # fmt: skip

    def _alone(self, a: int) -> list[int]:
        """What "isolated" means for atom a: its residue in a polymer, else its molecule."""
        s = self.system
        if self.radii is None and len(s.select(f"index {a} and (protein or nucleic)")):
            return [int(x) for x in s.residue_atoms(int(s.atoms["residue"][a]))]
        frag = s.fragids
        return np.flatnonzero(frag == frag[a]).tolist()

    def ligand_molecules(self) -> list[dict]:
        """Every ligand of the structure, biggest first: the atom each starts from and
        what to call it.  The 2D panel steps through these -- a structure with four
        ligands used to show only the largest of them, with no way to the rest."""
        s = self.system
        ids = s.select(f"same residue as ({self.ligand or LIGAND})").ids
        if not len(ids):
            return []
        anum = np.asarray(s.atoms["anum"])
        heavy = ids[anum[ids] > 1]
        ids = heavy if len(heavy) else ids
        frag = s.fragids
        polymer = set(s.select("protein or nucleic").ids.tolist())
        residue = np.asarray(s.atoms["residue"])
        out, seen = [], set()
        for a in ids.tolist():
            if a in polymer:
                continue
            mine = np.flatnonzero(frag == frag[a])
            # one bonded to the protein (a heme, a covalent ligand) is taken by its own
            # residue instead, or its fragment would be the whole chain
            if polymer & set(mine.tolist()):
                key = ("residue", int(residue[a]))
                mine = np.flatnonzero(residue == residue[a])
            else:
                key = ("fragment", int(frag[a]))
            if key in seen:
                continue
            seen.add(key)
            r = int(s.atoms["residue"][a])
            chain = str(s.chains["name"][int(s.residues["chain"][r])]).strip()
            label = f"{str(s.residues['name'][r]).strip()}{int(s.residues['resid'][r]) or ''}"
            named = (f"{label} {chain}" if chain else label) or "ligand"
            out.append({"atom": int(a), "label": named, "size": int((anum[mine] > 1).sum())})
        out.sort(key=lambda x: -x["size"])
        return out

    def _ligand_molecule(self, atoms=(), which: int = 0):
        """Which ligand is meant, as ``(its atoms, its heavy atoms, every ligand, which)``:
        the molecule of the selected ``atoms``, else ``which`` of :meth:`ligand_molecules`.

        The 2D panel and the properties readout both go through this, so the picture and
        the numbers beside it are always of the same molecule."""
        s = self.system
        frag = s.fragids
        lig = [
            a for a in atoms if len(s.select(f"index {a} and not (protein or nucleic or water)"))
        ]
        found = self.ligand_molecules()
        if not lig:
            if not found:
                raise ValueError("no ligand: choose one (Ligand | Choose Ligand)")
            which = max(0, min(int(which), len(found) - 1))
            lig = [found[which]["atom"]]
        mol_atoms = np.flatnonzero(np.isin(frag, frag[lig]))
        polymer = set(s.select("protein or nucleic").ids.tolist())
        if polymer & set(mol_atoms.tolist()):  # bonded to the protein (heme, a covalent
            # ligand): the ligand's own residues
            res = set(np.asarray(s.atoms["residue"])[lig].tolist())
            mol_atoms = np.flatnonzero(np.isin(np.asarray(s.atoms["residue"]), list(res)))
        anum = np.asarray(s.atoms["anum"])
        keep = [int(a) for a in mol_atoms if anum[a] > 1]
        return mol_atoms, keep, found, which

    def ligand_name(self, atoms=(), which: int = 0) -> str:
        """What to call the ligand meant -- its residue name and number."""
        s = self.system
        keep = self._ligand_molecule(atoms, which)[1]
        r = int(s.atoms["residue"][keep[0]])
        return f"{s.residues['name'][r]}{int(s.residues['resid'][r]) or ''}".strip() or "ligand"

    def ligand_properties(self, atoms=(), which: int = 0) -> dict:
        """The four numbers worth watching while a ligand is edited: its molecular
        weight, its heavy-atom count, its Crippen logP and its logD at pH 7.4.

        Cheap enough to recompute on every edit -- about 9 ms, of which logD is 2 --
        which is the point: the readout is live, so an added methyl or a swapped ring is
        answered at once rather than at the end.  The numbers are the same ones
        :mod:`boonza.viewer.admet` puts in the ADME report, computed the same way, so a
        design cannot read one value in the corner of the window and another in its
        report.  ``MW`` and ``heavy atoms`` come from the structure itself and so survive
        a molecule RDKit will not have (a metal its valence rules reject); ``cLogP`` and
        ``logD`` are then ``None``, since neither means anything without a sanitized
        molecule."""
        from ..chem import to_rdkit
        from ..elements import _MSYS_MASSES

        s = self.system
        mol_atoms, keep, found, which = self._ligand_molecule(atoms, which)
        # A structure's own masses where it has them, the elements' where it does not:
        # the column defaults to 0.0, so a built or PDB-read system carries none, and an
        # edited one carries a mass for the atoms the edit touched and zero for the rest
        # -- which is why this fills in atom by atom.  Summing the column as it stands
        # made an edited ligand's MW the mass of the one atom that had just been changed.
        mass = np.asarray(s.atoms["mass"], dtype=float)[mol_atoms]
        missing = ~(mass > 0)
        if missing.any():
            anum = np.asarray(s.atoms["anum"])[mol_atoms][missing]
            mass = mass.copy()
            mass[missing] = _MSYS_MASSES[np.clip(anum, 0, len(_MSYS_MASSES) - 1)]
        out = {
            "name": self.ligand_name(atoms, which),
            "MW": round(float(mass.sum()), 2),
            "heavy atoms": len(keep),
            "cLogP": None,
            "logD": None,
            "pH": 7.4,
            "molecules": found,
            "which": which if not atoms else -1,
        }
        try:
            from . import admet

            mol = to_rdkit(s, keep, sanitize=True, implicit_hydrogens=True)
            props = admet.properties(mol, out["pH"])
        except Exception:  # RDKit absent, or a molecule its valence rules reject
            return out
        # MW from the sanitized molecule, whose implicit hydrogens are the right count
        # even where the structure was handed over without any
        out.update({"MW": props["MW"], "heavy atoms": props["heavy atoms"],
                    "cLogP": props["cLogP"], "logD": props["logD"],
                    "ionised form": props["ionised form"],
                    "formula": props["formula"]})  # fmt: skip
        return out

    def ligand2d(self, atoms=(), dark: bool = True, width: int = 360, height: int = 260,
                 which: int = 0, hydrogens: str = "none", stereo: bool = False,
                 rotate: float = 0.0, flip: str = "", branches=(),
                 layout: int = 0) -> dict:  # fmt: skip
        """A 2D drawing (SVG, RDKit) of a ligand: the molecule of the selected atoms,
        else ``which`` of :meth:`ligand_molecules`.  ``atoms`` (selected) are
        highlighted; ``coords`` say where each atom is drawn.

        The rest is how it is drawn, and none of it touches the structure -- this is a
        picture to read and to put in a figure:

        ``hydrogens``  none, polar (those on N, O, S ...) or all
        ``stereo``     R/S and E/Z marked where RDKit can assign them
        ``rotate``     the whole drawing turned, in degrees
        ``flip``       "x" or "y": mirrored
        ``branches``   [[i, j, degrees], ...]: in the drawing, the j side of bond i-j
                       swung about j, to pull overlapping groups apart.  The atoms are
                       the structure's own, and only the picture moves
        ``layout``     another starting point for the layout, when the first is awkward
        """
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from rdkit.Chem.Draw import rdMolDraw2D

        from ..chem import to_rdkit

        s = self.system
        mol_atoms, keep, found, which = self._ligand_molecule(atoms, which)
        anum = np.asarray(s.atoms["anum"])
        if hydrogens != "none":  # the hydrogens drawn are part of the molecule drawn
            bonded = {}
            for i, j in zip(np.asarray(s.bonds["i"]), np.asarray(s.bonds["j"]), strict=True):
                bonded.setdefault(int(i), []).append(int(j))
                bonded.setdefault(int(j), []).append(int(i))
            heavy_set = set(keep)
            for a in mol_atoms.tolist():
                if anum[a] != 1:
                    continue
                on = [b for b in bonded.get(int(a), []) if b in heavy_set]
                if on and (hydrogens == "all" or anum[on[0]] != 6):
                    keep.append(int(a))
            keep.sort()
        if len(keep) > 300:
            raise ValueError("that molecule is too large for a 2D drawing")
        try:
            mol = to_rdkit(s, keep, sanitize=True, implicit_hydrogens=hydrogens == "none")
        except Exception:  # a metal RDKit's valence rules reject (heme's iron)
            mol = to_rdkit(s, keep, sanitize=False, implicit_hydrogens=False)
            mol.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(mol)
        AllChem.Compute2DCoords(mol, canonOrient=True)
        if layout:  # another starting point, when the first one reads badly
            try:
                AllChem.Compute2DCoords(mol, canonOrient=False, clearConfs=True,
                                        coordMap={}, nFlipsPerSample=3,
                                        nSample=10, sampleSeed=int(layout))  # fmt: skip
            except Exception:
                pass
        local = {a: k for k, a in enumerate(keep)}
        _lay_out_2d(mol, local, rotate=rotate, flip=flip, branches=branches)
        draw = rdMolDraw2D.MolDraw2DSVG(width, height)
        opts = draw.drawOptions()
        if dark:
            rdMolDraw2D.SetDarkMode(opts)
        opts.setBackgroundColour((0, 0, 0, 0))
        opts.clearBackground = False
        if stereo:
            opts.addStereoAnnotation = True
        hi = [local[a] for a in atoms if a in local]
        draw.DrawMolecule(mol, highlightAtoms=hi,
                          highlightAtomColors={k: (1.0, 0.45, 0.85) for k in hi})  # fmt: skip
        draw.FinishDrawing()
        coords = [
            [round(p.x, 1), round(p.y, 1)]
            for p in (draw.GetDrawCoords(k) for k in range(len(keep)))
        ]
        r = int(s.atoms["residue"][keep[0]])
        name = f"{s.residues['name'][r]}{int(s.residues['resid'][r]) or ''}".strip() or "ligand"
        return {"svg": draw.GetDrawingText(), "atoms": keep, "coords": coords, "name": name,
                "width": width, "height": height, "molecules": found,
                "which": which if not atoms else -1}  # fmt: skip

    def _what_moves(self, mode, fixed, tethered, mobile, pocket=POCKET, rest="frozen"):
        """(fixed, tethered, mobile, frozen) for a ``mode`` -- both (the ligand and its
        pocket free), all (everything free), ligand, pocket or protein (all but the
        ligand) -- or what was given.  ``rest``: what becomes of the atoms a mode does
        not free.  ``frozen`` (the default): they do not move at all, hydrogens
        included, so the structure away from the site is the one that was opened.
        ``springs``: their heavy atoms are held by springs and their hydrogens are
        free, which lets a crystal structure's strain relax but moves them (measured on
        2HYY: up to 1 A minimizing, over 2 A in 10 ps of dynamics).  ``pocket``: the
        distance that defines it.  What minimize and dynamics both take."""
        from .edit import pocket_selection

        if mode is not None:
            lig = f"same residue as ({self.ligand or LIGAND})"
            site = f"({pocket_selection(lig, pocket)}) and not ({lig})"
            what = {"both": f"({lig}) or ({site})", "all": "all", "ligand": lig, "pocket": site,
                    "protein": f"not ({lig})"}.get(mode)  # fmt: skip
            if what is None:
                raise ValueError(f"mode is both, all, ligand, pocket or protein, not {mode!r}")
            free = self.system.select(what).ids
            if not len(free):
                raise ValueError("nothing to move: choose the ligand (right-click it, "
                                 "Set as Ligand)")  # fmt: skip
            if rest not in ("frozen", "springs"):
                raise ValueError(f"rest is frozen or springs, not {rest!r}")
            if rest == "frozen":
                return [], [], mobile, np.setdiff1d(np.arange(self.system.natoms), free)
            heavy = np.flatnonzero(np.asarray(self.system.atoms["anum"]) > 1)
            return [], np.setdiff1d(heavy, free), mobile, None
        if not any(len(x) for x in (fixed, tethered) if x is not None):
            mobile = mobile or pocket_selection(self.ligand or LIGAND)
        return fixed, tethered, mobile, None

    def _forcefield_copy(self):
        """``(p, prepared, order)``: the system with a force field on it, for energies
        that move nothing.  The file's own when it carries one with its hydrogens (a
        boonza md run); otherwise the one Minimize sets up, the structure prepared
        first if it has to be (``prepared`` then says what was done, and the edit is
        on the undo list).  ``order`` maps ``p``'s atoms to this system's.  Under the
        lock."""
        anum = np.asarray(self.system.atoms["anum"])
        if {"nonbonded", "stretch_harm"} <= set(self.system.table_names) and (anum == 1).any():
            return self.system, None, np.arange(self.system.natoms, dtype=np.int64)
        self._remember()
        try:
            p, prepared = self._ready()
        except Exception:
            self._unready()
            raise
        if prepared is None:
            self._undo.pop()  # nothing changed: nothing to undo
        return p, prepared, np.asarray(p.atoms["view_index"], dtype=np.int64)

    def sites_selections(self, ligand: str | None = None) -> dict:
        """The three selections Binding Sites works with, as it would choose them for
        this system: ``ligand`` (every copy of what binds), ``align`` (what each frame
        is superposed on) and ``receptor`` (what a pocket is measured against).

        The ligand is the view's own (``--ligand``) when it was given one; else the
        chain a swim puts its ligands or probes in; else, for a coarse-grained run
        with a ``probes.json`` beside it, those residues; else whatever is not
        polymer, water or ions.  A coarse-grained system has no alpha carbons, so it
        is aligned on its backbone beads -- the receptor's, since a probe has
        backbone beads of its own and a fit on those is a fit on what moves.  Given
        ``ligand``, the other two are worked out around it."""
        import json
        import re

        from ..md.cgswim import PROBE_CHAIN
        from ..md.monitor import CG_BACKBONE
        from ..probemap import SOLVENT_NAMES
        from ..symmetry import DEFAULT_LIGAND

        s = self.system
        solvent = f"resname {' '.join(SOLVENT_NAMES)}"
        if not ligand:
            chains = sorted(c for c in {str(x).strip() for x in s.chains["name"]}
                            if re.fullmatch(PROBE_CHAIN + r"\d*", c))  # fmt: skip
            probes: list[str] = []
            for folder in self._run_folders():
                if (folder / "probes.json").is_file():
                    probes = json.loads((folder / "probes.json").read_text("utf-8"))["probes"]
                    break
            if self.ligand:
                ligand = self.ligand
            elif chains:
                ligand = f"chain {' '.join(chains)}"
            elif probes:
                ligand = f"(resname {' '.join(dict.fromkeys(probes))}) and not {solvent}"
            else:
                ligand = DEFAULT_LIGAND
        if len(s.select("protein and name CA")):
            align = "protein and name CA"
        else:
            beads = [n for n in CG_BACKBONE if len(s.select(f"name {n}"))]
            align = f"(name {' '.join(beads or CG_BACKBONE)}) and not ({ligand})"
        # the receptor is what is left without the ligand and the solvent -- by what
        # they are as well as by the coarse-grained names: an all-atom water called
        # SOL or TIP3 is in no list of names, and a pocket measured against the
        # water around the protein is measured against the wrong thing
        # what is kept together across the box: what the view glues already, else the
        # molecules of the fit
        return {"ligand": ligand, "align": align, "glue": self.glued or align,
                "receptor": f"not ({ligand}) and not (water or ions) "
                            f"and not {solvent}"}  # fmt: skip

    def _run_folders(self) -> list:
        """Where the files of the run this structure came from would be: its folder and
        the one above (``sim_0/md/solvated.dms`` has its probes.json and md.toml there)."""
        here = getattr(self, "path", None)
        return [] if here is None else [Path(here).parent, Path(here).parent.parent]

    def sites_defaults(self, ligand: str | None = None) -> dict:
        """Every setting of :meth:`binding_sites` as it stands when not given: the
        selections (:meth:`sites_selections`), ``boonza sites``' own defaults, and --
        where the structure sits in the folder of a ``boonza md`` or ``swim`` run -- the
        time between frames and the temperature that run wrote down, which is what
        the command reads them from too."""
        import tomllib

        from ..md.config import TEMPERATURE
        from ..sites import BURIED, MIN_VOLUME

        wrote: dict = {}
        for folder in self._run_folders():
            for name in ("final.toml", "md.toml"):
                if not wrote and (folder / name).is_file():
                    try:
                        wrote = tomllib.loads((folder / name).read_text(encoding="utf-8"))
                    except (OSError, tomllib.TOMLDecodeError):
                        wrote = {}
        interval = wrote.get("production_report_interval_ns")
        return {**self.sites_selections(ligand), "enrichment": 20.0, "spacing": 1.0,
                "radius": "sigma", "rank": "occupied", "shell": "center", "buried": BURIED,
                "min_volume": MIN_VOLUME, "hysteresis": 2.0, "periodic": True,
                "interval_ns": float(interval) if interval else None,
                "temperature": float(wrote.get("temperature", TEMPERATURE)),
                "from_run": bool(interval), "nframes": self.nframes}  # fmt: skip

    def binding_sites(self, ligand: str | None = None, align: str | None = None,
                      receptor: str | None = None, glue: str | None = None,
                      enrichment: float = 20.0,
                      spacing: float = 1.0, radius: str = "sigma", rank: str = "occupied",
                      shell: str = "center", buried: float | None = None,
                      min_volume: float | None = None, first: int = 0,
                      last: int | None = None, stride: int = 1,
                      interval_ns: float | None = None, temperature: float | None = None,
                      hysteresis: float = 2.0, periodic: bool = True):  # fmt: skip
        """Where the ligand goes over the trajectory shown (:func:`boonza.sites`, as
        ``boonza sites`` runs it), worked out here rather than read from a folder:
        ``(report, density)``, the density a :class:`~boonza.viewer.maps.Map` of how
        often a ligand's centre is at each point against what bulk explains.

        What is measured is the frames as they are drawn, so a site is where it is
        shown in every frame.  For that they are drawn, from here on, with molecules
        whole, the molecules of ``align`` kept together across the box (unless the
        view glues something already) and superposed on ``align``, on the first frame
        (``report["refit"]`` when that changed what is shown).  Raw frames will not
        do: a receptor of several chains sits in several periodic images there, and
        a fit on those measures every site against a protein that is not one.

        ``ligand``, ``align``, ``glue`` and ``receptor`` are selections, each chosen
        for the system when not given (:meth:`sites_selections`); ``glue`` is what is
        kept together across the box, ``receptor`` what a pocket is measured against,
        and a site with no pocket in it is not reported.
        ``enrichment``, ``spacing``, ``radius``, ``rank``, ``shell``, ``buried`` and
        ``min_volume`` are :func:`boonza.sites`' own, with its defaults.

        The frames read are ``first`` up to ``last`` (not included; the end when
        None), every ``stride``-th.  ``interval_ns`` is the time between the
        trajectory's frames, and with it each site has its residence time and dG
        (:func:`boonza.kinetics`, at ``temperature`` and ``hysteresis``); the stride
        is counted in, as a run read every tenth frame is measured against ten times
        the interval.  One trajectory is one run: what `boonza sites` says about
        agreement between runs is not here to be said."""
        from ..kinetics import kinetics
        from ..md.config import TEMPERATURE
        from ..sites import LEAST_COUNT, sites
        from .maps import Map

        if self.trajectory is None or self.nframes < 2:
            raise ValueError("binding sites are found over a trajectory: open the structure "
                             "with its trajectory")  # fmt: skip
        s = self.system
        chosen = self.sites_selections(ligand)
        ligand = chosen["ligand"]
        align, pocket = align or chosen["align"], receptor or chosen["receptor"]
        glued = glue or self.glued or align
        for what, sel, least in (("the ligand", ligand, 1), ("the atoms to align on", align, 3),
                                 ("the receptor", pocket, 4),
                                 ("the atoms to keep together", glued, 1)):  # fmt: skip
            if len(s.select(sel)) < least:
                raise ValueError(f"{what}: {sel!r} selects {len(s.select(sel))} atoms here")
        stride = max(int(stride), 1)
        first = min(max(int(first), 0), self.nframes - 1)
        last = self.nframes if last is None else min(max(int(last), first + 1), self.nframes)
        window = slice(first, last, stride)
        frames = np.arange(self.nframes)[window]
        if len(frames) < 2:
            raise ValueError(f"frames {first + 1} to {last}, every {stride}: fewer than two")
        extra = {} if buried is None else {"buried": float(buried)}
        if min_volume is not None:
            extra["min_volume"] = float(min_volume)
        with self._lock:
            # the frames as they are drawn are what is measured, so they have to be
            # drawn fit to measure: whole, superposed on the atoms asked for, and the
            # molecules those atoms are in kept together across the box -- a receptor
            # of several chains is otherwise in several periodic images
            refit = self.fit != align or self.glued != glued or not self.whole
            if refit:
                self.set_glue(True, self.center, align, glued)
            reference = s.clone()
            drawn = self.frame(0)
            reference.positions = np.asarray(drawn[0], dtype=np.float64)
            reference.cell = np.asarray(drawn[1], dtype=np.float64)  # turned with the fit
            run = _AsDrawn(self, frames)
            found = sites(s, [run], reference, ligand=ligand, align=align,
                          spacing=float(spacing), enrichment=float(enrichment),
                          periodic=bool(periodic), pocket_protein=pocket, rank=rank,
                          radius=radius, shell=shell, **extra)  # fmt: skip
        protein = np.asarray(s.select(pocket).ids, dtype=np.int64)
        xyz = np.asarray(reference.positions)[protein]
        between = float(interval_ns) * stride if interval_ns else None
        listed = []
        for k, site in enumerate(found):
            rows = found.frames(k)  # (run, copy, frame) of the frames read
            # the frame to look at it in: where a copy sat nearest the site's densest point
            near = np.linalg.norm(found.centroids[site.points] - site.peak_point(), axis=1)
            around = site.pocket_points()
            around = around if len(around) else np.asarray(site.center, float)[None]
            lo, hi = around.min(0) - POCKET, around.max(0) + POCKET
            box = np.flatnonzero(((xyz >= lo) & (xyz <= hi)).all(1))
            close = np.zeros(len(box), bool)
            for start in range(0, len(around), 256):
                d = np.linalg.norm(xyz[box][:, None] - around[None, start : start + 256], axis=2)
                close |= (d <= POCKET).any(1)
            one = {"center": site.center.tolist(), "peak": site.peak_point().tolist(),
                   "occupancy": site.occupancy, "volume": site.volume, "burial": site.burial,
                   "copies": site.copies, "arrivals": site.arrivals, "spread": site.spread,
                   "frame": int(frames[rows[int(np.argmin(near)), 2]]),
                   "pocket": protein[box[close]].tolist()}  # fmt: skip
            if between:
                try:
                    r = kinetics(s, found, k, interval_ns=between,
                                 temperature=float(temperature or TEMPERATURE),
                                 hysteresis=float(hysteresis))  # fmt: skip
                    one.update({"residence_ns": r.residence_ns, "dG": r.dG, "KD": r.KD,
                                "dG_interval": list(r.dG_interval), "events": r.events,
                                "consistent": bool(r.consistent)})  # fmt: skip
                except ValueError as e:
                    one["rates"] = str(e)
            listed.append(one)
        drift = np.asarray(found.drift if found.drift is not None else [], float)
        report = {"sites": listed, "frames": int(len(frames)), "of": self.nframes,
                  "first": first, "last": last, "stride": stride,
                  "copies": int(len(np.unique(found.where[:, 1]))),
                  "bulk": float((found.labels < 0).mean()) if len(found.labels) else 1.0,
                  "drift": [float(np.median(drift)), float(drift.max())] if len(drift) else None,
                  "ligand": ligand, "align": align, "receptor": pocket, "glue": glued,
                  "enrichment": float(enrichment), "interval_ns": between,
                  "refit": refit,
                  # everything it was run with, to tell one result from another
                  "settings": {"spacing": float(spacing), "radius": radius, "rank": rank,
                               "shell": shell, "buried": buried, "min_volume": min_volume,
                               "temperature": float(temperature or TEMPERATURE),
                               "hysteresis": float(hysteresis),
                               "periodic": bool(periodic)}}  # fmt: skip
        d = found.density
        # drawn first at what made a cell part of a site: that many times bulk, and
        # never fewer visits than a site takes -- in a short run one visit to a cell
        # is already many times bulk, and the map would be every place a copy passed
        start = max(float(enrichment), LEAST_COUNT / max(float(d.expected), 1e-12))
        density = Map("where the ligand goes", np.asarray(d.enrichment, np.float32),
                      np.asarray(d.origin, float) + 0.5 * d.spacing, np.eye(3) * d.spacing,
                      start=start)  # fmt: skip
        return report, density

    def gbsa(self, model: str = "GBn2", salt: float = 0.0, frame: int = 0,
             all_frames: bool = False, stride: int = 1) -> dict:  # fmt: skip
        """MM/GBSA binding energy of the ligand (boonza.gbsa), kcal/mol: on the frame
        shown, or on every ``stride``-th frame of a trajectory with ``all_frames``.
        Nothing moves.  The force field is the file's when it carries one, else the
        one Minimize sets up, the structure prepared first if it has to be (hydrogens
        added: an edit, undone with Undo).  ``model`` by Amber's name (boonza.gbsa.MODELS),
        ``salt`` in mol/L."""
        from ..gbsa import gbsa

        lig = np.asarray(self.system.select(self.ligand or LIGAND).ids, dtype=np.int64)
        if not len(lig):
            raise ValueError("choose the ligand (right-click it, Set as Ligand)")
        if all_frames and self.trajectory is not None:
            which = list(range(0, self.nframes, max(int(stride), 1)))
        else:
            which = [int(frame)]
        with self._lock:
            p, prepared, order = self._forcefield_copy()
            back = np.full(self.system.natoms, -1, dtype=np.int64)
            back[order] = np.arange(len(order))
            xyz, boxes = [], []
            for i in which:
                pos, box = self.frame(i)
                xyz.append(np.asarray(pos, dtype=np.float64)[order])
                # a structure's crystal cell is not a box to image in (_box)
                boxes.append(box if self.trajectory is not None else np.zeros((3, 3)))
            got = gbsa(p, np.asarray(xyz), ligand=back[lig], model=model, salt=salt,
                       box=np.asarray(boxes))  # fmt: skip
            out = _gbsa_report(got, which, model, salt)
            if prepared is not None:
                out.update(self._changed(topology=True))
                out["prepared"] = prepared
        return out

    def minimize(self, mobile: str | None = None, restraint: float = 10.0, fixed=None,
                 tethered=None, mode: str | None = None, path: bool = False,
                 rem: bool = False, solvent: str = "rf",
                 pocket: float = POCKET, rest: str = "frozen") -> dict:  # fmt: skip
        """Relax ``mobile`` (default the ligand and its pocket), the other heavy atoms
        restrained; or, given ``fixed`` and ``tethered`` atoms (Constrain), those
        held and the rest free; or by ``mode``, the rest frozen (``rest`` "springs": its
        heavy atoms restrained and its hydrogens free, see :meth:`_what_moves`): both
        (the ligand and its pocket free), all (nothing restrained), ligand (the ligand alone),
        pocket (the pocket alone) or protein (all but the ligand); ``pocket``: within what
        distance of the ligand a residue is in its pocket.
        Hydrogens are never restrained (a frozen one does not move).  ``path``: how it
        went, step by step; ``rem``:
        soft nonbonded interactions first (boonza.rem); ``solvent``: rf (a reaction
        field, the default), vacuum, or gb (Generalized Born implicit solvent)."""
        from .edit import minimize

        self._editable()
        fixed, tethered, mobile, frozen = self._what_moves(
            mode, fixed, tethered, mobile, pocket, rest
        )
        constrained = mode is not None or any(len(x) for x in (fixed, tethered) if x is not None)
        with self._lock:
            self._remember()
            try:
                p, prepared = self._ready()
                report = minimize(self.system, None if constrained else mobile,
                                  restraint=restraint, parameterized=p,
                                  fixed=fixed if constrained else None,
                                  tethered=tethered if constrained else None,
                                  path=path, rem=rem, solvent=solvent,
                                  frozen=frozen)  # fmt: skip
            except Exception:
                self._unready()
                raise
            how = mode or ("constraints" if constrained else mobile)
            return {**self._changed(topology=prepared is not None), **report, "mobile": how,
                    "prepared": prepared}  # fmt: skip

    def dynamics(self, mobile: str | None = None, restraint: float = 10.0, fixed=None,
                 tethered=None, mode: str | None = None, path: bool = False,
                 solvent: str = "rf", picoseconds: float = 10.0, temperature: float = 300.0,
                 minimize_first: bool = True, pocket: float = POCKET,
                 seed: int = 0, rest: str = "frozen") -> dict:  # fmt: skip
        """Molecular dynamics instead of minimization, with the same choice of what
        moves (``mobile``, ``mode`` and its ``rest``, or Constrain's ``fixed`` and
        ``tethered``) and the
        same ``solvent``.  ``picoseconds`` at ``temperature`` K, minimized first unless
        told otherwise, so a barrier the minimizer cannot cross can be crossed here.
        ``seed``: the thermostat's random numbers, for a run that repeats (0: a new
        one each time)."""
        from .edit import dynamics

        self._editable()
        fixed, tethered, mobile, frozen = self._what_moves(
            mode, fixed, tethered, mobile, pocket, rest
        )
        constrained = mode is not None or any(len(x) for x in (fixed, tethered) if x is not None)
        with self._lock:
            self._remember()
            try:
                p, prepared = self._ready()
                report = dynamics(self.system, None if constrained else mobile,
                                  restraint=restraint, parameterized=p,
                                  fixed=fixed if constrained else None,
                                  tethered=tethered if constrained else None,
                                  path=path, solvent=solvent, picoseconds=picoseconds,
                                  temperature=temperature,
                                  minimize_first=minimize_first, seed=seed,
                                  frozen=frozen)  # fmt: skip
            except Exception:
                self._unready()
                raise
            how = mode or ("constraints" if constrained else mobile)
            return {**self._changed(topology=prepared is not None), **report, "mobile": how,
                    "prepared": prepared}  # fmt: skip
