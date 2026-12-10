"""Martini membranes, after insane: lipids on a lattice in two leaflets, water
around them, ions, and optionally proteins across the membrane.  The membrane
is flat (:func:`bilayer`), a sphere (:func:`vesicle`) or a cylinder
(:func:`tube`); the three share everything but where the lattice lies."""

from __future__ import annotations

import copy
import os
from pathlib import Path

import numpy as np

# where lipids go and how much room a protein takes is no force field's: boonza.membrane
from ..membrane import (  # noqa: F401
    APART,
    ASIDE,
    CORE,
    DISTANCE,
    FOOTPRINT,
    GOLDEN,
    LUMEN,
    ROTATIONS,
    SHAPES,
    Lipid,
)
from ..membrane import apart as _apart
from ..membrane import areas as _areas
from ..membrane import lay as _lay
from ..membrane import sphere_points as _sphere_points
from ..membrane import turn as _turn
from .build import Martinized
from .solvate import CLASH, SEAM, _tile

BEAD = 4.7  # Å between bonded beads in a template, about a Martini bond
LEVEL = 3.3  # Å between bead levels in a template, as insane stacks them
SPREAD = 4.0  # Å between a lipid's tails in a template


def lipid_templates(itps, names=None) -> dict[str, Lipid]:
    """Templates for the molecule types in ``itps`` (Martini lipid topologies).

    A template is built from the molecule's graph (its bonds, constraints and
    virtual-site parents), as insane builds lipids: bead levels 3.3 Å apart
    down from the first bead (the head), chains zig-zagging so that bonded
    beads stay about a bond apart, branches (a phospholipid's two tails)
    side by side.  Constraints are then brought to their lengths, virtual
    sites put where their parents place them, and the molecule turned so its
    long axis is along z, head up.  Minimization does the rest.
    """
    from ..io.gromacs import _Preprocessor, _Topology

    pre = _Preprocessor(None, [os.fspath(Path(p).parent) for p in itps])
    for p in itps:
        pre.read(os.fspath(p))
    top = _Topology(pre.records)
    out = {}
    for name, mol in top.molecules.items():
        if names is not None and name not in names:
            continue
        atoms = mol.lines("atoms")
        adj = [set() for _ in atoms]
        edges = [(int(t[0]) - 1, int(t[1]) - 1) for s in ("bonds", "constraints")
                 for t in mol.lines(s)]  # fmt: skip
        sites = _virtual_sites(mol)
        edges += [(site, p) for site, parents, _ in sites for p in parents]
        for i, j in edges:
            adj[i].add(j)
            adj[j].add(i)
        xyz = _straight(adj)
        constraints = [(int(t[0]) - 1, int(t[1]) - 1, float(t[3]) * 10)
                       for t in mol.lines("constraints") if len(t) > 3]  # fmt: skip
        xyz = _place(xyz, constraints, sites)
        charge = sum(float(t[6]) for t in atoms if len(t) > 6)
        bonds = sorted({(min(i, j), max(i, j)) for i, j in edges})
        out[name] = Lipid(name, [t[4] for t in atoms], xyz, charge, bonds,
                          [t[1] for t in atoms])  # fmt: skip
    missing = set(names or ()) - set(out)
    if missing:
        raise ValueError(f"no topology for {', '.join(sorted(missing))} in the given files")
    return out


def _virtual_sites(mol) -> list:
    """(site, parents, construction) for each virtual site, in file order."""
    out = []
    for t in mol.lines("virtual_sitesn"):
        funct = int(t[1])
        if funct == 3:
            parents = [int(x) - 1 for x in t[2::2]]
            w = [float(x) for x in t[3::2]]
        else:  # geometry or mass: the template does not tell them apart
            parents = [int(x) - 1 for x in t[2:]]
            w = [1.0] * len(parents)
        out.append((int(t[0]) - 1, parents, ("average", np.array(w) / sum(w))))
    for t in mol.lines("virtual_sites2"):
        out.append((int(t[0]) - 1, [int(t[1]) - 1, int(t[2]) - 1], ("lc2", float(t[4]))))
    for t in mol.lines("virtual_sites3"):
        parents = [int(x) - 1 for x in t[1:4]]
        abc = [float(x) for x in t[5:8]]
        out.append((int(t[0]) - 1, parents, ("lc3" if t[4] == "1" else "out3", abc)))
    return out


def _straight(adj) -> np.ndarray:
    """Beads down a tree from bead 0, a level at a time; branches side by side."""
    n = len(adj)
    parent, order, seen = {0: None}, [0], {0}
    for i in order:  # breadth first
        for j in sorted(adj[i]):
            if j not in seen:
                seen.add(j)
                parent[j] = i
                order.append(j)
    for k in range(n):  # a piece not connected to the head: hang it under the head
        if k not in seen:
            seen.add(k)
            parent[k] = 0
            order.append(k)
    children = {k: [j for j in order if parent.get(j) == k] for k in range(n)}
    # Every branch ends at the same depth: a tail that hangs from a bead nearer the
    # head (the one on GL1, where GL2 is bonded below it) has as many beads as the
    # other and would end a level short of it, leaving half the tails of a leaflet
    # that far from the midplane.  So a branch with fewer beads to go than the longest
    # takes longer steps, as long as a bond allows.
    below = np.zeros(n, int)  # beads under each one, down its longest branch
    for i in reversed(order):
        if parent[i] is not None:
            below[parent[i]] = max(below[parent[i]], below[i] + 1)
    bottom = -LEVEL * below[0]
    xyz, level = np.zeros((n, 3)), np.zeros(n, int)
    for i in order[1:]:
        p = parent[i]
        sibs = children[p]
        level[i] = level[p] + 1
        step = min(max((xyz[p][2] - bottom) / (below[i] + 1), LEVEL), 0.95 * BEAD)
        zig = np.sqrt(BEAD**2 - step**2)
        offset = (sibs.index(i) - (len(sibs) - 1) / 2) * SPREAD
        xyz[i] = xyz[p] + [offset, zig * (1 if level[i] % 2 else -1) / 2, -step]
    return xyz


def _place(xyz, constraints, sites) -> np.ndarray:
    # beads the layout put on one spot have no direction to be pushed apart in
    xyz = xyz + np.random.default_rng(0).normal(0, 0.3, xyz.shape)
    for _ in range(500):  # constraints to their lengths, pair by pair
        worst = 0.0
        for i, j, d in constraints:
            v = xyz[j] - xyz[i]
            r = np.linalg.norm(v)
            worst = max(worst, abs(r - d))
            corr = (r - d) / 2 * v / max(r, 1e-6)
            xyz[i] += corr
            xyz[j] -= corr
        if worst < 1e-4:
            break
    for site, parents, (kind, c) in sites:
        p = xyz[parents]
        if kind == "average":
            xyz[site] = c @ p
        elif kind == "lc2":
            xyz[site] = (1 - c) * p[0] + c * p[1]
        else:
            rij, rik = p[1] - p[0], p[2] - p[0]
            xyz[site] = p[0] + c[0] * rij + c[1] * rik
            if kind == "out3":
                xyz[site] += c[2] / 10 * np.cross(rij, rik)  # c per nm; Å here
    # the long axis along z, the head up, the deepest bead at z = 0
    centered = xyz - xyz.mean(0)
    axis = np.linalg.svd(centered, full_matrices=False)[2][0]
    if centered[0] @ axis < 0:
        axis = -axis
    z = np.array([0.0, 0.0, 1.0])
    v, cos = np.cross(axis, z), float(axis @ z)
    if np.linalg.norm(v) > 1e-9:
        k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        rot = np.eye(3) + k + k @ k / (1 + cos)
    else:
        rot = np.eye(3) if cos > 0 else np.diag([1.0, -1.0, -1.0])
    out = centered @ rot.T
    return out - [0.0, 0.0, out[:, 2].min()]


def _local(protein: Martinized, protein_origin: bool, protein_shift: float) -> np.ndarray:
    """The protein's beads about the point of the membrane it sits at: its center
    in x and y, and along z its center or, with ``protein_origin``, its z = 0."""
    if protein.solvent:
        raise ValueError("the protein is already solvated")
    x = np.asarray(protein.positions, float)
    center = x.mean(0)
    if protein_origin:
        center[2] = 0.0
    return x - center + [0.0, 0.0, protein_shift]


def _fill(templates, lipid_itps, leaves, labels, height, cell, protein, placed, areas,
          salt, martini, lipid_clash, spacing, seed, shape: dict,
          limits=None, surface=None, aside=False, bound=()) -> Martinized:  # fmt: skip
    """Lipids on ``leaves``, then water and ions: what the shapes have in common.

    ``height`` gives a point's distance from the midsurface, positive on the
    first leaflet's side; ``placed`` is the protein's copies where they go,
    each in the protein's own bead order.  ``bound``: (name, beads) of lipids that
    are in place already; they come first among the lipids.
    """
    from ..spatial import min_dist2, pairs_within

    rng = np.random.default_rng(seed)
    prot = np.vstack([*placed, *[xyz for _, xyz in bound]]) if placed else None
    leaflets = _lay(templates, leaves, prot, cell, spacing, lipid_clash, rng, limits, aside)
    lipids = [xyz for leaflet in leaflets for _, xyz in leaflet]
    if not lipids:
        raise ValueError("no lipid fits: the membrane is too small for what is put in it")
    solute = np.vstack(([prot] if prot is not None else []) + lipids)
    h = height(np.vstack(lipids))
    box = np.diag(cell)

    def allowed(w, apart):
        """Of the water ``w``: what is outside the membrane's core, clear of the
        lipids and the protein, and ``apart`` from the water before it in ``w``."""
        hw = height(w)
        # water reaches among the head groups, as far in as the phosphates
        w = w[(hw > h.max() - HEADS) | (hw < h.min() + HEADS)]
        w = w[min_dist2(w, solute, CLASH, cell=cell) > CLASH**2]
        i, j, _ = pairs_within(w, apart, cell=cell)
        gone = np.zeros(len(w), bool)
        for a, b in zip(i.tolist(), j.tolist(), strict=True):
            if not gone[a] and not gone[b]:
                gone[b] = True
        return w[~gone]

    w = allowed(_tile(box), SEAM)
    # Water cut out of a box of water leaves a layer of nothing on everything it was
    # cut around, and a membrane is two faces as wide as the box: an eighth of the
    # water short, which a run makes up by drawing the box in -- sideways too, and the
    # lipids take tens of nanoseconds to push it out again.  So the holes are filled,
    # from the same water moved over: a bead goes in wherever none is near.
    for shift in FILL_SHIFTS:
        more = allowed((_tile(box) + np.asarray(shift) * FILL) % box, FILL)
        if len(more):
            more = more[min_dist2(more, w, FILL, cell=cell) > FILL**2]
            w = np.vstack([w, more])

    copies = len(placed)
    charge = 0.0 if protein is None else copies * sum(
        count * sum(float(n["charge"]) for n in mol.nodes)
        for mol, count in zip(protein.molecules, protein.molecule_copies, strict=True))  # fmt: skip
    charge += sum(templates[name].charge for leaflet in leaflets for name, _ in leaflet)
    charge += sum(templates[name].charge for name, _ in bound)
    net = round(charge)
    if abs(charge - net) > 1e-6:
        raise ValueError(f"the system carries a charge of {charge:g}, not a whole number")
    pairs = int(salt / 55.345 * (4 * len(w) - abs(net))) if salt > 0 else 0
    n_na, n_cl = pairs + max(-net, 0), pairs + max(net, 0)
    far = np.flatnonzero(min_dist2(w, solute, 5.0, cell=cell) > 25.0)
    if len(far) < n_na + n_cl:
        raise ValueError(f"not enough water for {n_na + n_cl} ions")
    picked = rng.permutation(far)[: n_na + n_cl]
    na, cl = w[picked[:n_na]], w[picked[n_na:]]
    w = np.delete(w, picked, axis=0)

    blocks = []
    if protein is None:
        out = Martinized([], np.zeros((0, 3)), None)
    else:
        # copies of a molecule follow one another in a topology, so the beads go
        # molecule by molecule, each one's copies together
        out = copy.deepcopy(protein)
        start = 0
        for mol, count in zip(out.molecules, protein.molecule_copies, strict=True):
            n = count * len(mol.nodes)
            blocks += [x[start : start + n] for x in placed]
            mol.positions = list(placed[0][start : start + len(mol.nodes)] / 10)  # nm
            start += n
        if copies > 1:
            out.copies = [c * copies for c in protein.molecule_copies]
    groups, layers, report = [], [], []
    for name in dict.fromkeys(n for n, _ in bound):  # the bound lipids, one kind together
        same = [xyz for n, xyz in bound if n == name]
        blocks += same
        groups.append((name, len(same), templates[name].names))
        layers.append("bound")
    held = {name: n for name, n, _ in groups}
    for label, leaflet, (sites, _, _), area in zip(labels, leaflets, leaves, areas, strict=True):
        counts: dict[str, int] = {}
        for name in dict.fromkeys(n for n, _ in leaflet):  # lipids of one kind together
            same = [xyz for n, xyz in leaflet if n == name]
            blocks += same
            groups.append((name, len(same), templates[name].names))
            layers.append(label)
            counts[name] = len(same)
        report.append({"leaflet": label, "lipids": counts, "sites": len(sites),
                       "protein_area": round(area * copies, 1)})  # fmt: skip
        if surface is not None and label != "between":
            # the leaflet's own area, what of it is lipid, and that for each lipid
            lipid = surface - area * copies
            n = sum(counts.values())
            report[-1].update(
                total_area=round(surface, 1),
                lipid_area=round(lipid, 1),
                area_per_lipid=round(lipid / n, 1) if n else None,
            )
    out.positions = np.vstack([*blocks, w, na, cl])
    out.cell = cell
    out.lipids = groups
    out.lipid_layers = layers
    out.includes = [Path(p).resolve() for p in lipid_itps]
    out.solvent = [("W", len(w)), ("NA", len(na)), ("CL", len(cl))]
    out.martini = martini
    out.membrane = {**shape, "copies": copies, "leaflets": report}
    if held:
        out.membrane["bound"] = held
    return out


def _start(lipid_itps, first, second, protein, martini, copies, more=()):
    from . import VERSIONS

    if martini not in VERSIONS:
        raise ValueError(f"martini must be one of {', '.join(map(str, VERSIONS))}, not {martini!r}")
    if protein is not None and protein.martini != martini:
        raise ValueError(f"the protein is Martini {protein.martini}, the membrane Martini "
                         f"{martini}; they cannot be mixed in one system")  # fmt: skip
    if copies < 1 or (copies > 1 and protein is None):
        raise ValueError("'copies' counts the protein in the membrane: one or more of one given")
    if copies > 1 and protein.go is not None:
        raise ValueError("a Go model's contacts are written between bead types, so copies of "
                         "the protein would be drawn to each other by them: build one copy, "
                         "or the copies with an elastic network")  # fmt: skip
    second = first if second is None else second
    templates = lipid_templates(lipid_itps, set(first) | set(second) | set(more))
    # from the midsurface, of the leaflets' lipids (not of what lies between them)
    reach = max(templates[n].xyz[:, 2].max() for n in set(first) | set(second)) + CORE
    return second, templates, float(reach)


#: How near (Å) a lipid's bead is put to a protein's when lipids are moved aside and
#: not left out: beads are soft, and what matters is that the leaflet has its lipids.
CLOSE = 3.0
#: How far in from a leaflet's outermost bead water is put: to about its phosphates.
HEADS = 5.0
#: The least distance (Å) from a water bead to one added to fill a hole -- bulk
#: Martini water has its first neighbours at 4.7 -- and the ways the water is moved
#: over to find the holes, in units of it.
FILL = 4.3
FILL_SHIFTS = ((0.5, 0.5, 0.5), (0.5, 0.0, 0.25), (0.0, 0.5, 0.75), (0.25, 0.25, 0.0))


#: Å^3 a bead takes in a liquid of chains, by size (regular, small, tiny): what the
#: number of molecules between two leaflets is counted from.  Triolein comes to
#: 1.56 nm^3 against the 1.62 of its density; pressure coupling settles the rest.
BEAD_VOLUME = {"R": 110.0, "S": 80.0, "T": 55.0}


def _volume(template) -> float:
    return sum(BEAD_VOLUME.get(t[0], BEAD_VOLUME["R"]) for t in template.types)


def _between(templates, between: dict, lx, ly, mid, separation):
    """Layers of the molecules that fill ``separation`` Å between two leaflets, as
    :func:`_lay` takes leaflets: as many molecules as that volume holds, on lattices
    stacked through it, the layers pointing up and down in turn."""
    share = np.array([float(v) for v in between.values()])
    if (share < 0).any() or share.sum() <= 0:
        raise ValueError("'between' gives each molecule's share, e.g. {'TO': 1}")
    share = share / share.sum()
    volume = float(share @ [_volume(templates[n]) for n in between])
    tall = max(float(templates[n].xyz[:, 2].max()) for n in between)
    if separation < tall:
        raise ValueError(f"{separation / 10:.1f} nm between the leaflets is less than a "
                         f"molecule there is long ({tall / 10:.1f} nm): the leaflets need "
                         "that much between them at least")  # fmt: skip
    layers = max(1, round(separation / (tall + 4.7)))
    thick = separation / layers
    per_layer = lx * ly * thick / volume
    nx = max(1, round(lx / np.sqrt(lx * ly / per_layer)))
    ny = max(1, round(per_layer / nx))
    gx, gy = lx / nx, ly / ny
    leaves = []
    for k in range(layers):
        up = k % 2 == 0
        low = mid - separation / 2 + k * thick + (thick - tall) / 2  # of the molecules
        z = low - CORE if up else low + tall + CORE
        sites = np.array([((i + 0.5 + 0.5 * (k % 2)) * gx, (j + 0.25 + 0.5 * (i % 2)) * gy, z)
                          for i in range(nx) for j in range(ny)])  # fmt: skip
        normal = np.tile([0.0, 0.0, 1.0 if up else -1.0], (len(sites), 1))
        leaves.append((sites, normal, between))
    return leaves


def _flat(local, upper, lower, size, numbers, area_per_lipid, copies, protein_distance,
          reach, lift, overlap) -> dict:  # fmt: skip
    """What a flat membrane comes to before a lipid is placed: its x and y, the lattice,
    the area the protein takes of each leaflet and how many lipids each then holds
    (``limits``; None where a leaflet takes every site).  :func:`bilayer` builds from
    it and :func:`plan` reports it, so what is promised is what is built."""
    nx = int(np.ceil(np.sqrt(copies)))
    ny = int(np.ceil(copies / nx))
    need = None
    if local is not None and (copies > 1 or protein_distance is not None):
        width = 2 * float(np.hypot(local[:, 0], local[:, 1]).max())
        need = width + (DISTANCE if protein_distance is None else protein_distance)
    if size is None:
        lx, ly = (100.0, 100.0) if need is None else (max(100.0, nx * need),
                                                      max(100.0, ny * need))  # fmt: skip
    else:
        lx, ly = np.broadcast_to(np.asarray(size, float), (2,))
    areas = _areas(local, reach, lift)
    wanted = None
    if numbers:
        # the lipids are counted out, and the box is what they and the protein cover
        if size is not None:
            raise ValueError("with numbers of lipids the size follows from them: leave it out")
        wanted = []
        for leaflet in (upper, lower):
            if any(float(n) != int(n) or n < 0 for n in leaflet.values()):
                raise ValueError("numbers of lipids are whole and not negative")
            wanted.append(int(sum(leaflet.values())))
        side = np.sqrt(max(n * area_per_lipid + copies * a
                           for n, a in zip(wanted, areas, strict=True)))  # fmt: skip
        lx = ly = float(side if need is None else max(side, nx * need, ny * need))
    if overlap not in ("remove", "shift"):
        raise ValueError(f"overlap is 'remove' or 'shift', not {overlap!r}")
    per_row_x = max(1, round(lx / np.sqrt(area_per_lipid)))
    per_row_y = max(1, round(lx * ly / area_per_lipid / per_row_x))
    limits = None
    if wanted is not None:
        limits = list(wanted)
    elif overlap == "shift" and local is not None:
        # what each leaflet holds is the area the protein leaves it
        limits = [round(per_row_x * per_row_y * max(0.0, 1 - copies * a / (lx * ly)))
                  for a in areas]  # fmt: skip
    return {"lx": float(lx), "ly": float(ly), "nx": nx, "ny": ny, "need": need, "areas": areas,
            "per_row_x": per_row_x, "per_row_y": per_row_y, "limits": limits}  # fmt: skip


def _shared(shares: dict, n: int) -> dict:
    """``n`` lipids dealt out by ``shares`` as the lattice deals them: each the one
    furthest behind its share."""
    names = list(shares)
    share = np.array([float(shares[k]) for k in names])
    share = share / share.sum()
    count = np.zeros(len(names), int)
    for _ in range(int(n)):
        count[int(np.argmax(share * (count.sum() + 1) - count))] += 1
    return {k: int(c) for k, c in zip(names, count, strict=True) if c}


def plan(lipid_itps, shape: str, upper: dict, lower: dict | None = None, *, size=None,
         numbers: bool = False, between: dict | None = None, separation: float = 60.0,
         radius: float = 80.0, length: float = 100.0, area_per_lipid: float = 60.0,
         points=None, copies: int = 1, protein_distance: float | None = None) -> dict:  # fmt: skip
    """What :func:`membrane` would build, without building it: the size, and for each
    leaflet the area the protein covers in it, the area left to the lipids, how many
    lipids that holds and of which kinds.  It is the builder's own arithmetic
    (:func:`_flat`), so a flat membrane's numbers are the ones a build then reports; a
    vesicle's or a tube's are near (``exact`` False with a protein), lipids there being
    left out where they would touch it, which only placing them tells.

    ``points``: the protein's particles (Å) as they will be built -- a coarse-grained
    protein's beads -- in the membrane's frame, z = 0 its midplane (a vesicle's or a
    tube's surface), one copy.  Areas are Å^2, lengths Å.
    """
    if shape not in SHAPES:
        raise ValueError(f"a membrane is one of {', '.join(SHAPES)}, not {shape!r}")
    flat = shape in ("bilayer", "trilayer")
    lower = upper if not lower else lower
    if not flat and numbers:
        raise ValueError(f"a {shape} is the size of its radius: its lipids are shares")
    between = (between or {}) if shape == "trilayer" else {}
    templates = lipid_templates(lipid_itps, set(upper) | set(lower) | set(between))
    reach = float(max(templates[n].xyz[:, 2].max() for n in set(upper) | set(lower)) + CORE)
    local = None
    if points is not None and len(points):
        local = np.array(points, float)
        local[:, :2] -= local[:, :2].mean(0)
    copies = int(copies) if local is not None else 1
    out = {"shape": shape, "numbers": bool(numbers), "exact": True}
    if flat:
        lift = float(separation) / 2 if shape == "trilayer" else 0.0
        f = _flat(local, upper, lower, size, numbers, area_per_lipid, copies, protein_distance,
                  reach, lift, "shift")  # fmt: skip
        sites = f["per_row_x"] * f["per_row_y"]
        held = f["limits"] or [sites, sites]
        surfaces, areas = [f["lx"] * f["ly"]] * 2, f["areas"]
        out["size"] = [f["lx"], f["ly"]]
    else:
        if radius < reach + LUMEN:
            raise ValueError(f"a {shape} of these lipids needs a radius of "
                             f"{(reach + LUMEN) / 10:.1f} nm at least")  # fmt: skip
        areas = _areas(local, reach)
        middle = reach / 2
        if shape == "vesicle":
            surfaces = [4 * np.pi * (radius + s * middle) ** 2 for s in (1, -1)]
            sites = [max(1, round(a / area_per_lipid)) for a in surfaces]
        else:
            surfaces, sites = [], []
            for s in (1, -1):
                around = 2 * np.pi * (radius + s * middle)
                ring = max(3, round(around / np.sqrt(area_per_lipid)))
                surfaces.append(around * length)
                sites.append(ring * max(1, round(around * length / area_per_lipid / ring)))
        held = [round(n * max(0.0, 1 - copies * a / s))
                for n, a, s in zip(sites, areas, surfaces, strict=True)]  # fmt: skip
        out.update(radius=float(radius), exact=local is None)
        if shape == "tube":
            out["length"] = float(length)
    out["leaflets"] = []
    for label, shares, n, area, surface in zip(("upper", "lower"), (upper, lower), held, areas,
                                               surfaces, strict=True):  # fmt: skip
        lipid = surface - copies * area
        out["leaflets"].append({
            "leaflet": label,
            "lipids": ({k: int(v) for k, v in shares.items() if v} if numbers
                       else _shared(shares, n)),
            "number": int(n),
            "protein_area": round(copies * area, 1),
            "total_area": round(float(surface), 1),
            "lipid_area": round(float(lipid), 1),
            "area_per_lipid": round(float(lipid) / n, 1) if n else None,
        })  # fmt: skip
    return out


def bilayer(lipid_itps, upper: dict, lower: dict | None = None, size=None,
            area_per_lipid: float = 60.0, water: float = 25.0, salt: float = 0.15,
            protein: Martinized | None = None, protein_origin: bool = False,
            protein_shift: float = 0.0, martini: int = 3,
            lipid_clash: float | None = None, seed: int = 0, copies: int = 1,
            protein_distance: float | None = None, between: dict | None = None,
            separation: float = 0.0, overlap: str = "shift",
            numbers: bool = False, bound: dict | None = None) -> Martinized:  # fmt: skip
    """A Martini lipid bilayer in water, optionally around proteins, as insane builds one.

    ``upper``/``lower``: lipid name -> share in each leaflet (``lower`` is
    ``upper`` by default), for molecule types in ``lipid_itps`` (Martini's
    lipid and sterol topologies).  The membrane is ``size`` Å square (or
    (x, y)) with lipids on the lattice nearest ``area_per_lipid`` Å² per
    lipid, lies in the xy plane with its midplane at the box's center, and
    has ``water`` Å of water beyond its lipids on each side (and beyond the
    protein).  Each lipid is a straight template from its topology, turned
    about its axis the way, of 12 tried at random, that keeps it farthest
    from the lipids already around it.

    ``protein``: a martinized system (from :func:`boonza.martinize`),
    oriented with the membrane normal along z.  Its center goes to the
    middle of the box; along z, its center goes to the midplane, or with
    ``protein_origin`` its z = 0 does (as OPM orients structures), then it
    moves by ``protein_shift`` Å.  No lipid is put with a bead within
    ``lipid_clash`` Å of a protein bead (3 by default, beads being soft and
    the first minimization parting them; 4.5 with ``overlap="remove"``), and
    the lipids of a leaflet keep the shares asked for, so a protein that
    takes more of one leaflet than of the other leaves that leaflet fewer
    lipids of the same composition.  The result's ``membrane`` says what was
    built: each leaflet's lipids, the area the protein covers in it
    (``protein_area``), the leaflet's own (``total_area``, the box's), what
    is left to the lipids (``lipid_area``) and that for each of them
    (``area_per_lipid``), in Å².
    Water and ions are then added as :func:`boonza.martini.solvate` adds them.

    ``copies`` of the protein go on a grid, as square as their number allows,
    with ``protein_distance`` Å (30 by default) at least between one copy and
    the next -- and between a copy and its own periodic image, which is what
    the distance means for a single protein.  A copy's width is that of the
    circle around it, so the distance holds however the copies turn.  Without
    ``size`` the membrane is as large as the copies need (100 Å at least); a
    ``size`` too small for them is an error.  For one protein the distance is
    asked for only when ``protein_distance`` is given.

    ``overlap``: what becomes of a lipid that would touch the protein.
    ``"shift"`` (the default) moves it aside, as mstool's builder does.  Each
    leaflet holds what the area the protein leaves it holds -- the box's, less
    the protein's footprint in that leaflet, over the lattice's area a lipid --
    so a protein wider on one side leaves that leaflet fewer lipids, by its
    area and no more.  The lipids on sites clear of the protein stay on them;
    the ones the protein left no site go, one at a time, where there is most
    room, which is the ring around the protein that sites a lipid apart could
    not use, as near it as ``lipid_clash``.  ``"remove"`` leaves those out and
    moves nothing, as insane does and as a vesicle or a tube always does:
    fewer lipids, by that ring, and a gap around the protein for the run to
    close.

    ``numbers``: ``upper`` and ``lower`` are then how many of each lipid a
    leaflet has, not shares, and ``size`` is left out: the box is the square
    that the larger leaflet covers, its lipids at ``area_per_lipid`` and the
    protein's footprint beside them, so the other leaflet, given fewer than
    that holds, starts with room to spare.  Every lipid asked for is placed,
    on the lattice and, past its sites, where there is most room.

    ``between`` makes it a trilayer, the model of a lipid droplet's surface: the
    two leaflets ``separation`` Å apart, and the space between them filled with
    the molecules named, by share -- ``between={"TO": 1}, separation=60.0`` for
    six nanometers of triolein under two monolayers.  As many molecules go in as
    that volume holds (counted from their beads, so roughly: let the pressure
    settle it), in layers on lattices, straight as the lipids are; a run melts
    them.  z = 0 is still the middle of it all, so a protein meant for one
    monolayer is put there with ``protein_shift`` or by its own coordinates.

    ``bound``: lipids that are already where they belong -- one in the protein's
    binding site, say -- as {lipid name: [beads, ...]}, each an array of that
    lipid's beads (Å, in its topology's order) in the coordinates ``protein`` has.
    They go where the protein goes, keep their places, and are a lipid like any
    other in the topology and in the run: nothing holds them.  The membrane's own
    lipids and the water are put around them as around the protein, whose area in
    a leaflet they add to.

    ``martini``: which Martini the lipid topologies are, 3 or 2.  It picks
    the water and ions written beside them and the parameter file the
    topology includes; it does not change how the bilayer is built, which
    reads every bead and bond from ``lipid_itps``.
    """
    between = between or {}
    bound = {k: [np.asarray(x, float) for x in v] for k, v in (bound or {}).items() if len(v)}
    if bound and protein is None:
        raise ValueError("'bound' lipids are bound to the protein: give it")
    if not between and separation:
        raise ValueError("'separation' is what 'between' fills: give both, or neither")
    if between and separation <= 0:
        raise ValueError("'between' fills the 'separation' between the leaflets: give it, in Å")
    lower, templates, reach = _start(lipid_itps, upper, lower, protein, martini, copies,
                                     (*between, *bound))  # fmt: skip
    lift = separation / 2
    local = None if protein is None else _local(protein, protein_origin, protein_shift)
    # what takes room in the membrane: the protein, and the lipids bound to it, which
    # are moved as it is
    solid, held = local, []
    if bound:
        moved = local[0] - np.asarray(protein.positions, float)[0]
        for name, each in bound.items():
            for xyz in each:
                if xyz.shape != templates[name].xyz.shape:
                    beads = templates[name].names
                    raise ValueError(f"a bound {name} has {len(beads)} beads "
                                     f"({' '.join(beads)}), not {len(xyz)}")  # fmt: skip
                held.append((name, xyz + moved))
        solid = np.vstack([local, *[xyz for _, xyz in held]])
    flat = _flat(solid, upper, lower, size, numbers, area_per_lipid, copies, protein_distance,
                 reach, lift, overlap)  # fmt: skip
    lx, ly, nx, ny, need = flat["lx"], flat["ly"], flat["nx"], flat["ny"], flat["need"]
    areas, per_row_x, per_row_y = flat["areas"], flat["per_row_x"], flat["per_row_y"]
    if lipid_clash is None:
        lipid_clash = CLOSE if overlap == "shift" else 4.5
    gx, gy = lx / per_row_x, ly / per_row_y
    beyond = 0.0 if solid is None else float(np.abs(solid[:, 2]).max())
    height = 2 * (max(reach + lift, beyond) + water)
    mid = height / 2

    cell = np.diag([lx, ly, height])
    placed = []
    if local is not None:
        centers = [np.array([(k % nx + 0.5) * lx / nx, (k // nx + 0.5) * ly / ny, mid])
                   for k in range(copies)]  # fmt: skip
        if need is not None:
            fits = f"{nx * need / 10:.1f} x {ny * need / 10:.1f} nm"
            _apart(centers, [lx, ly, 0.0], need, copies, f"make the membrane {fits} at least")
        placed = [local + c for c in centers]
        held = [(name, xyz + c) for c in centers for name, xyz in held]

    def leaf(rows_x, rows_y, sign, shares):
        """A leaflet's lattice of that many rows across the box."""
        sx, sy = lx / rows_x, ly / rows_y
        sites = np.array([((i + 0.5) * sx, (j + 0.25 + 0.5 * (i % 2)) * sy, mid + sign * lift)
                          for i in range(rows_x) for j in range(rows_y)])  # fmt: skip
        return sites, np.tile([0.0, 0.0, float(sign)], (len(sites), 1)), shares

    leaves = [leaf(per_row_x, per_row_y, 1, upper), leaf(per_row_x, per_row_y, -1, lower)]
    limits = flat["limits"]
    filling = _between(templates, between, lx, ly, mid, separation) if between else []
    shape = {"shape": "bilayer", "size": [float(lx), float(ly)], "overlap": overlap,
             "numbers": bool(numbers)}  # fmt: skip
    if limits is not None:
        limits = limits + [None] * len(filling)
    if between:
        shape = {**shape, "shape": "trilayer", "separation": float(separation)}
    out = _fill(templates, lipid_itps, leaves + filling,
                ("upper", "lower", *["between"] * len(filling)), lambda x: x[:, 2] - mid,
                cell, protein, placed, areas + [0.0] * len(filling),
                salt, martini, lipid_clash, max(gx, gy), seed, shape, limits,
                surface=float(lx * ly), aside=limits is not None, bound=held)  # fmt: skip
    if between:  # the layers were a way to fill it: one entry for what is between
        layers = [x for x in out.membrane["leaflets"] if x["leaflet"] == "between"]
        counts: dict[str, int] = {}
        for layer in layers:
            for name, n in layer["lipids"].items():
                counts[name] = counts.get(name, 0) + n
        whole = {"leaflet": "between", "lipids": counts, "protein_area": 0.0,
                 "sites": sum(x["sites"] for x in layers)}  # fmt: skip
        out.membrane["leaflets"] = out.membrane["leaflets"][:2] + [whole]
    return out


def vesicle(lipid_itps, outer: dict, inner: dict | None = None, radius: float = 80.0,
            area_per_lipid: float = 60.0, water: float = 25.0, salt: float = 0.15,
            protein: Martinized | None = None, protein_origin: bool = False,
            protein_shift: float = 0.0, martini: int = 3,
            lipid_clash: float = 4.5, seed: int = 0, copies: int = 1,
            protein_distance: float | None = None) -> Martinized:  # fmt: skip
    """A Martini vesicle in a cube of water: a bilayer closed on itself.

    ``radius`` (Å) is that of the midsurface, where the two leaflets meet.
    ``outer``/``inner`` are the leaflets' lipids, as :func:`bilayer`'s
    ``upper``/``lower``.  A leaflet's lipids are spread evenly over the
    sphere, as many as ``area_per_lipid`` allows on the surface through the
    middle of that leaflet -- so the outer leaflet holds more lipids than the
    inner one, by more the smaller the vesicle.  Water fills the cube,
    ``water`` Å beyond the vesicle on every side, and the vesicle's inside.

    ``protein``: as for :func:`bilayer`, with its z the membrane normal and
    +z the outside.  One copy sits at the vesicle's +z pole; ``copies`` are
    spread evenly over the sphere, each turned so that its own z points
    outward, and ``protein_distance`` Å (30 by default) at least are kept
    between the circles around them.

    The numbers inside a vesicle are fixed once it is closed: neither water
    nor lipids cross the membrane in a simulation of ordinary length, so the
    lipids of the two leaflets and the water enclosed stay what was built.
    """
    inner, templates, reach = _start(lipid_itps, outer, inner, protein, martini, copies)
    if radius < reach + LUMEN:
        least = (reach + LUMEN) / 10
        raise ValueError(f"a vesicle of these lipids needs a radius of {least:.1f} nm at least; "
                         f"{radius / 10:.1f} leaves the inner leaflet no room")  # fmt: skip
    local = None if protein is None else _local(protein, protein_origin, protein_shift)
    out = max(reach, 0.0 if local is None else float(local[:, 2].max()))
    edge = 2 * (radius + out + water)
    cell = np.diag([edge] * 3)
    center = np.full(3, edge / 2)
    middle = reach / 2  # of a leaflet, from the midsurface: where its area is counted
    leaves = []
    for sign, fractions in ((1, outer), (-1, inner)):
        n = max(1, round(4 * np.pi * (radius + sign * middle) ** 2 / area_per_lipid))
        normals = _sphere_points(n)
        leaves.append((center + radius * normals, sign * normals, fractions))
    placed = []
    if local is not None:
        normals = _sphere_points(copies)
        width = 2 * float(np.hypot(local[:, 0], local[:, 1]).max())
        need = width + (DISTANCE if protein_distance is None else protein_distance)
        if copies > 1:
            _apart(center + radius * normals, [0.0] * 3, need, copies, "make the vesicle larger")
        placed = [local @ _turn(n).T + center + radius * n for n in normals]
    return _fill(templates, lipid_itps, leaves, ("outer", "inner"),
                 lambda x: np.linalg.norm(x - center, axis=1) - radius, cell, protein, placed,
                 _areas(local, reach), salt, martini, lipid_clash, np.sqrt(area_per_lipid), seed,
                 {"shape": "vesicle", "radius": float(radius)})  # fmt: skip


def tube(lipid_itps, outer: dict, inner: dict | None = None, radius: float = 50.0,
         length: float = 100.0, area_per_lipid: float = 60.0, water: float = 25.0,
         salt: float = 0.15, protein: Martinized | None = None,
         protein_origin: bool = False, protein_shift: float = 0.0, martini: int = 3,
         lipid_clash: float = 4.5, seed: int = 0, copies: int = 1,
         protein_distance: float | None = None) -> Martinized:  # fmt: skip
    """A Martini membrane tube: a bilayer rolled into a cylinder along z.

    ``radius`` (Å) is that of the midsurface and ``length`` the box's z, which
    the tube spans, so it is endless through the periodic boundary.
    ``outer``/``inner`` and the count of lipids in each leaflet are as for
    :func:`vesicle`: ``area_per_lipid`` on the surface through the middle of
    the leaflet.  Water fills the inside of the tube and the box around it,
    ``water`` Å beyond the lipids in x and y.

    ``protein``: as for :func:`bilayer`, with its z the membrane normal, +z
    the outside and its x along the tube.  ``copies`` wind around the tube,
    evenly along it and a golden angle apart around it, at least
    ``protein_distance`` Å (30 by default) between the circles around them;
    for one protein that is asked of its periodic images along the tube, and
    only when ``protein_distance`` is given.
    """
    inner, templates, reach = _start(lipid_itps, outer, inner, protein, martini, copies)
    if radius < reach + LUMEN:
        least = (reach + LUMEN) / 10
        raise ValueError(f"a tube of these lipids needs a radius of {least:.1f} nm at least; "
                         f"{radius / 10:.1f} leaves the inner leaflet no room")  # fmt: skip
    local = None if protein is None else _local(protein, protein_origin, protein_shift)
    out = max(reach, 0.0 if local is None else float(local[:, 2].max()))
    edge = 2 * (radius + out + water)
    cell = np.diag([edge, edge, length])
    axis = np.array([edge / 2, edge / 2, 0.0])
    middle = reach / 2
    spacing = np.sqrt(area_per_lipid)
    leaves = []
    for sign, fractions in ((1, outer), (-1, inner)):
        around = 2 * np.pi * (radius + sign * middle)
        ring = max(3, round(around / spacing))
        rows = max(1, round(around * length / area_per_lipid / ring))
        a = np.array([2 * np.pi * (i + 0.5 * (j % 2)) / ring
                      for j in range(rows) for i in range(ring)])  # fmt: skip
        z = np.repeat((np.arange(rows) + 0.5) * length / rows, ring)
        normals = np.column_stack([np.cos(a), np.sin(a), np.zeros(len(a))])
        leaves.append((axis + radius * normals + np.outer(z, [0, 0, 1]), sign * normals,
                       fractions))  # fmt: skip
    placed = []
    if local is not None:
        k = np.arange(copies)
        a = k * GOLDEN
        normals = np.column_stack([np.cos(a), np.sin(a), np.zeros(copies)])
        centers = axis + radius * normals + np.outer((k + 0.5) * length / copies, [0, 0, 1])
        if copies > 1 or protein_distance is not None:
            width = 2 * float(np.hypot(local[:, 0], local[:, 1]).max())
            need = width + (DISTANCE if protein_distance is None else protein_distance)
            _apart(centers, [0.0, 0.0, length], need, copies, "make the tube longer or wider")
        along = np.array([0.0, 0.0, 1.0])
        # the protein's x along the tube, its z outward: columns are where x, y, z go
        placed = [local @ np.column_stack([along, np.cross(n, along), n]).T + c
                  for n, c in zip(normals, centers, strict=True)]  # fmt: skip
    return _fill(templates, lipid_itps, leaves, ("outer", "inner"),
                 lambda x: np.hypot(x[:, 0] - axis[0], x[:, 1] - axis[1]) - radius, cell,
                 protein, placed, _areas(local, reach), salt, martini, lipid_clash, spacing,
                 seed, {"shape": "tube", "radius": float(radius),
                        "length": float(length)})  # fmt: skip


#: The shapes a membrane is built in.


def membrane(lipid_itps, shape: str, upper: dict, lower: dict | None = None, *, size=None,
             numbers: bool = False, between: dict | None = None, separation: float = 60.0,
             radius: float = 80.0, length: float = 100.0, **common) -> Martinized:  # fmt: skip
    """A membrane of ``shape`` (:data:`SHAPES`): what ``boonza md`` and the viewer's
    Membrane Builder both build with, so that one cannot be asked for what the other
    cannot.  ``upper``/``lower`` are the outer and inner leaflets of a curved one;
    ``size`` and ``numbers`` are a flat membrane's, ``between``/``separation`` a
    trilayer's, ``radius`` a vesicle's and a tube's and ``length`` a tube's.  The
    rest goes to :func:`bilayer`, :func:`vesicle` or :func:`tube` as it is.  Å.
    """
    if shape not in SHAPES:
        raise ValueError(f"a membrane is one of {', '.join(SHAPES)}, not {shape!r}")
    flat = shape in ("bilayer", "trilayer")
    if numbers and not flat:
        raise ValueError(f"a {shape} is the size of its radius: its lipids are given as shares, "
                         "not numbers")  # fmt: skip
    if between and shape != "trilayer":
        raise ValueError("lipids between the leaflets make a trilayer: shape = 'trilayer'")
    if shape == "trilayer":
        if not between:
            raise ValueError("a trilayer has neutral lipids between its leaflets: "
                             "give them, e.g. TO (triolein)")  # fmt: skip
        common = {**common, "between": between, "separation": float(separation)}
    if common.get("bound") and not flat:
        raise ValueError(f"lipids bound to the protein are built into a flat membrane, not a "
                         f"{shape}")  # fmt: skip
    if flat:
        if numbers:  # the lipids are counted out, and the size follows from them
            common, size = {**common, "numbers": True}, None
        return bilayer(lipid_itps, upper, lower or None, size=size, **common)
    if shape == "vesicle":
        return vesicle(lipid_itps, upper, lower or None, radius=float(radius), **common)
    return tube(lipid_itps, upper, lower or None, radius=float(radius), length=float(length),
                **common)  # fmt: skip
