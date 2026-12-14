"""Residue and atom classification: protein, nucleic, water, lipid; backbone, sidechain.

Follows msys ``Analyze()`` so that selection macros such as ``protein`` and
``backbone`` select the same atoms as msys.
"""

from __future__ import annotations

import numpy as np

RES_OTHER, RES_PROTEIN, RES_NUCLEIC, RES_WATER, RES_LIPID = range(5)
ATOM_OTHER, ATOM_PROBACK, ATOM_PROSIDE, ATOM_NUCBACK = range(4)

WATER_NAMES = [
    "H2O",
    "HH0",
    "OHH",
    "HOH",
    "OH2",
    "SOL",
    "WAT",
    "TIP",
    "TIP2",
    "TIP3",
    "TIP4",
    "SPC",
]
#: Martini's water, which is one bead standing for four waters, and its
#: antifreeze.  A one-residue probe of a tryptophan is called W too, so a
#: residue counts as this water only when it is that one bead and the bead
#: carries the name as well.
CG_WATER_NAMES = ["W", "WF"]
LIPID_NAMES = ["DLPE", "DMPC", "DPPC", "GPC", "LPPC", "PALM", "PC", "PGCL", "POPC", "POPE", "POPS"]

_BACKBONE = {"CA": ATOM_PROBACK, "C": ATOM_PROBACK, "O": ATOM_PROBACK, "N": ATOM_PROBACK}
_BACKBONE.update(
    dict.fromkeys(
        ["P", "O1P", "O2P", "OP1", "OP2", "C3*", "C3'", "O3*", "O3'", "C4*", "C4'",
         "C5*", "C5'", "O5*", "O5'"],
        ATOM_NUCBACK,
    )
)  # fmt: skip
_TERMINAL = {
    "OT1": ATOM_PROBACK, "OT2": ATOM_PROBACK, "OX1": ATOM_PROBACK, "O1": ATOM_PROBACK,
    "O2": ATOM_PROBACK, "H5T": ATOM_NUCBACK, "H3T": ATOM_NUCBACK,
}  # fmt: skip


def classify(system) -> tuple[np.ndarray, np.ndarray]:
    """Return (residue type per residue, atom type per atom) as int8 arrays."""
    natoms, nres = system.natoms, system.nresidues
    restype = np.zeros(nres, np.int8)
    atomtype = np.zeros(natoms, np.int8)
    if natoms == 0:
        return restype, atomtype

    res = system._atoms.column("residue")
    anum = system._atoms.column("anum")
    real = anum >= 1
    bi, bj = system._bonds.column("i"), system._bonds.column("j")
    # bonds to atoms with atomic number 0 (pseudo particles) do not count
    degree = np.bincount(bi[anum[bj] != 0], minlength=natoms) + np.bincount(
        bj[anum[bi] != 0], minlength=natoms
    )

    # water: by residue name, or three real atoms O(-H)2 with no other bonds
    water = np.isin(system._residues.column("name"), WATER_NAMES)
    count = lambda mask: np.bincount(res[mask], minlength=nres)  # noqa: E731
    candidate = (count(real) == 3) & (count(anum == 8) == 1) & (count(anum == 1) == 2)
    same = res[bi] == res[bj]
    oh = same & (np.minimum(anum[bi], anum[bj]) == 1) & (np.maximum(anum[bi], anum[bj]) == 8)
    n_oh = np.bincount(res[bi][oh], minlength=nres)
    o_deg = np.bincount(res[anum == 8], weights=degree[anum == 8], minlength=nres)
    h_deg = np.bincount(res[anum == 1], weights=degree[anum == 1], minlength=nres)
    water |= candidate & (n_oh == 2) & (o_deg == 2) & (h_deg == 2)
    name = system._atoms.column("name")
    bead = np.isin(name, CG_WATER_NAMES) & np.isin(
        system._residues.column("name")[res], CG_WATER_NAMES
    )
    water |= (count(bead) == 1) & (count(real) == 1)
    restype[water] = RES_WATER

    off, order = system._csr("rescsr", nres, res)
    sizes = np.diff(off)
    lipid = ~water & (sizes >= 4) & np.isin(system._residues.column("name"), LIPID_NAMES)
    restype[lipid] = RES_LIPID

    adj_off, adj_nbr, _ = system._adjacency()
    names = system._atoms.column("name").tolist()
    anum_l = anum.tolist()
    res_l = res.tolist()
    deg_l = degree.tolist()

    def nbrs(a):
        return adj_nbr[adj_off[a] : adj_off[a + 1]].tolist()

    for r in np.flatnonzero(~water & ~lipid & (sizes >= 4)).tolist():
        atoms = order[off[r] : off[r + 1]].tolist()
        if _is_cap(atoms, anum_l, deg_l, nbrs):
            restype[r] = RES_PROTEIN
            continue
        npro = nnuc = 0
        ca = c = n = -1
        seen = set()
        for a in atoms:
            nm = names[a]
            if nm in seen:
                continue
            seen.add(nm)
            t = _BACKBONE.get(nm)
            if t is None:
                t = ATOM_OTHER
                want = _TERMINAL.get(nm)
                if want is not None and any(atomtype[b] == want for b in nbrs(a)):
                    t = want
            elif nm == "CA":
                ca = a
            elif nm == "C":
                c = a
            elif nm == "N":
                n = a
            atomtype[a] = t
            npro += t == ATOM_PROBACK
            nnuc += t == ATOM_NUCBACK
        if (
            npro >= 4
            and min(ca, c, n) >= 0
            and n in nbrs(ca)
            and c in nbrs(ca)
            and n not in nbrs(c)
        ):
            restype[r] = RES_PROTEIN
            _sidechain(r, ca, atomtype, anum_l, names, res_l, nbrs)
        elif nnuc >= 4:
            restype[r] = RES_NUCLEIC
        else:
            atomtype[atoms] = ATOM_OTHER
    return restype, atomtype


def chain_residues(system, bridge: bool = False) -> np.ndarray:
    """Indices of the residues that are part of a chain: read as protein or
    nucleic acid, and bonded to another residue that is.

    The reading alone goes by atom names, which a free molecule can share: SAH
    carries an amino acid's N, CA and C, and ATP, GDP or FAD a nucleotide's
    phosphate and ribose.  Only a bond into the next residue makes one a link of
    the chain, as a modified or D-amino acid is.

    ``bridge``: also count a residue bonded to links on both sides, whatever its
    atoms are called.  An edited residue -- a backbone atom deleted or renamed,
    a substituent added -- sits inside the chain and is read as part of it, while
    a cofactor bonded to one residue only (a heme on its histidine) is not.  For
    what a chain looks like on screen, rather than what a force field or a
    coarse-grained mapping can name.
    """
    res = system._atoms.column("residue")
    polymer = np.zeros(system.nresidues, bool)
    polymer[res[system.select("protein or nucleic").ids]] = True
    ri, rj = res[system._bonds.column("i")], res[system._bonds.column("j")]
    between = ri != rj
    link = between & polymer[ri] & polymer[rj]
    found = np.unique(np.concatenate([ri[link], rj[link]])) if link.any() else np.zeros(0, int)
    if not bridge:
        return found
    chain = np.zeros(system.nresidues, bool)
    chain[found] = True
    a, b = ri[between], rj[between]
    for _ in range(system.nresidues):  # a run of edited residues joins one at a time
        reached = np.zeros(system.nresidues, np.int64)
        for p, q in ((a, b), (b, a)):
            np.add.at(reached, p, chain[q].astype(np.int64))
        inside = (reached >= 2) & ~chain
        if not inside.any():
            break
        chain |= inside
    return np.flatnonzero(chain)


def backbone_strands(system, atoms=None, least: int = 3) -> list[list[tuple[int, int]]]:
    """The peptide-like backbones among ``atoms`` (ids or a mask; default all), read
    from the bonds alone -- no residue or atom name is looked at, so a pseudopeptide or
    a peptide mimic drawn as one ligand residue has one too.

    A unit is a nitrogen, one to four atoms after it (carbons that are no carbonyl, or
    nitrogens) and a carbonyl carbon: N-C-C(=O) of an amino acid, with room for a beta
    or gamma one, for an aza unit and for the six atoms of a gamma-AA unit
    (N-C-C-N-C-C(=O), its second nitrogen sulfonylated or acylated).  Units are joined
    where one's carbonyl carbon is bonded to the next one's nitrogen, and the longest
    runs taken, each atom in one run only (an Asp or Gln side chain ends in a carbonyl
    too, and leads nowhere).

    Returns the runs of at least ``least`` units, N to C, each a list of ``(trace,
    guide)``: the atom a ribbon runs through and the one that orients it.  An amino
    acid gives one point, its alpha carbon and its carbonyl oxygen (a beta or gamma
    one the middle atom of its N...C path).  A unit of six takes the place of two
    amino acids and gives two points, as N-CA-C(=O)-N-CA-C(=O) would: the atom after
    its first nitrogen (no carbonyl follows it: guide -1) and the one after its second,
    with the carbonyl oxygen.  A ring of units (a cyclic peptide) ends on its first
    point again.
    """
    runs, oxygen = _backbone_runs(system, atoms, least)
    out = []
    for run in runs:
        ring = len(run) > 1 and run[0] is run[-1]
        points = []
        for c, path in run[:-1] if ring else run:
            if len(path) == 6:
                points += [(path[1], -1), (path[4], oxygen[c])]
            else:
                points.append((path[len(path) // 2], oxygen[c]))
        out.append([*points, points[0]] if ring else points)
    return out


def backbone_alphas(system, atoms=None, least: int = 3) -> list[list[int]]:
    """The atoms of each backbone :func:`backbone_strands` finds that stand where alpha
    carbons would, N to C: the atom after each unit's nitrogen, and in a unit of six
    (N-C-C-N-C-C(=O), a gamma-AA unit, which takes the place of two amino acids) the
    atom after its second nitrogen too.  They are 3.6 to 3.8 A apart, as alpha carbons
    are, so a backbone that has no residues can be superposed on one that has -- or on
    a protein -- through them (:func:`boonza.cealign`, ``boonza view``'s Superpose)."""
    out = []
    for run in _backbone_runs(system, atoms, least)[0]:
        if len(run) > 1 and run[0] is run[-1]:  # a ring of units ends on its first
            run = run[:-1]
        out.append([path[k] for _, path in run for k in range(1, len(path) - 1, 3)])
    return out


def _backbone_runs(system, atoms, least: int):
    """The runs behind :func:`backbone_strands`: each a list of units ``(carbonyl carbon,
    the path from the nitrogen to it)``; and every carbonyl carbon's oxygen."""
    anum = np.asarray(system._atoms.column("anum"), np.int64)
    n = len(anum)
    mask = np.ones(n, bool)
    if atoms is not None:
        atoms = np.asarray(atoms)
        mask = atoms.astype(bool) if atoms.dtype == bool else np.isin(np.arange(n), atoms)
    bi = np.asarray(system._bonds.column("i"), np.int64)
    bj = np.asarray(system._bonds.column("j"), np.int64)
    order = np.asarray(system._bonds.column("order"), np.int64)
    keep = mask[bi] & mask[bj] & (anum[bi] > 1) & (anum[bj] > 1)
    degree = np.bincount(np.concatenate([bi, bj]), minlength=n)  # hydrogens counted
    if not keep.any() or not (mask & (anum == 7)).any():
        return [], {}
    ordered = bool((order[keep] > 1).any())  # a file without bond orders: by the bonds' count
    nbrs: dict[int, list[int]] = {}
    double: set[tuple[int, int]] = set()
    for i, j, o in zip(bi[keep].tolist(), bj[keep].tolist(), order[keep].tolist(), strict=True):
        nbrs.setdefault(i, []).append(j)
        nbrs.setdefault(j, []).append(i)
        if o == 2:
            double.update(((i, j), (j, i)))

    def carbonyl(c: int) -> int:
        """The oxygen (or sulfur) of carbonyl carbon ``c``, else -1."""
        if anum[c] != 6 or degree[c] > 3:  # (a carbon with a hydroxyl and its hydrogens has four)
            return -1
        for o in nbrs[c]:
            if anum[o] in (8, 16) and len(nbrs[o]) == 1 and (not ordered or (c, o) in double):
                return o
        return -1

    oxygen = {c: o for c in nbrs if (o := carbonyl(c)) >= 0}
    # the units of each nitrogen: (carbonyl carbon, the path from N to it)
    units: dict[int, list[tuple[int, list[int]]]] = {}
    for start in sorted(a for a in nbrs if anum[a] == 7):
        paths, found = {start: [start]}, []
        shell = [start]
        for _ in range(5):  # four atoms between, then the carbonyl
            nxt = []
            for a in shell:
                for b in nbrs[a]:
                    if b in paths:
                        continue
                    if b in oxygen:
                        if a != start:  # an amide's own carbonyl is no unit of its nitrogen
                            paths[b] = [*paths[a], b]
                            found.append((b, paths[b]))
                    elif anum[b] in (6, 7):
                        paths[b] = [*paths[a], b]
                        nxt.append(b)
            shell = nxt
        if found:
            units[start] = found
    if not units:
        return [], {}
    after = {c: [x for x in nbrs[c] if anum[x] == 7 and x in units] for c in oxygen}

    def longest(start: int, used: set[int]) -> list[tuple[int, list[int]]]:
        """The longest run of units from nitrogen ``start`` through atoms not ``used``,
        the shorter unit where two run as far."""
        best: list = []
        stack = [(start, [], frozenset())]
        while stack:
            at, run, seen = stack.pop()
            grew = False
            for c, path in units.get(at, ()):
                if seen & set(path) or used & set(path):
                    continue
                grew = True
                here = [*run, (c, path)]
                ahead = [x for x in after[c] if x not in path]
                if not ahead:
                    ahead = [-1]
                for x in ahead:
                    if x == start and len(here) >= least:  # a ring of units: closed
                        here = [*here, here[0]]
                        x = -1
                    stack.append((x, here, seen | set(path)))
            if not grew:
                key = (len(run), -sum(len(p) for _, p in run))
                if run and key > (len(best), -sum(len(p) for _, p in best)):
                    best = run
        return best

    # a run starts at a nitrogen no carbonyl leads to, or (a ring) anywhere
    led = {x for c in after for x in after[c]}
    out, used = [], set()
    for starts in (sorted(set(units) - led), sorted(units)):
        while True:
            runs = [longest(a, used) for a in starts if a not in used]
            run = max(runs, key=len, default=[])
            if len(run) < least:
                break
            # a run found from the second nitrogen of a gamma-AA unit (no carbonyl
            # leads to it, so it is a start) begins with the unit's second half, as
            # N-C-C(=O): the whole unit, where its first half is free
            c0, half = run[0]
            if len(half) == 3 and not (len(run) > 1 and run[0] is run[-1]):
                mine = {a for _, path in run for a in path}
                for found in units.values():
                    for c, path in found:
                        lead = set(path[:-3])
                        if (c == c0 and len(path) == 6 and path[-3:] == half
                                and not lead & (used | mine)):  # fmt: skip
                            run = [(c, path), *run[1:]]
                            break
                    else:
                        continue
                    break
            out.append(run)
            used.update(a for _, path in run for a in path)
    out.sort(key=lambda run: run[0][1][len(run[0][1]) // 2])
    return out, oxygen


def end_caps(system) -> dict[int, tuple[int, str]]:
    """The capping groups at chain ends: cap residue -> (the residue it caps,
    ``"N"`` or ``"C"``, the end of that residue it caps).

    An ACE is CH3-C(=O) with its carbonyl bonded to a residue's backbone N, an
    NME (or NMA) N-CH3 with its N bonded to a residue's backbone C.  They are
    read by their heavy atoms, whatever the residue is called and whether or
    not the file has hydrogens; an acetyl on a lysine's side chain is bonded to
    no backbone and is no cap.
    """
    restype, atomtype = classify(system)
    res = system._atoms.column("residue")
    anum = system._atoms.column("anum")
    heavy = anum > 1
    off, order = system._csr("rescsr", system.nresidues, res)
    adj_off, adj_nbr, _ = system._adjacency()

    def nbrs(a):
        return [b for b in adj_nbr[adj_off[a] : adj_off[a + 1]].tolist() if heavy[b]]

    out = {}
    for r in range(system.nresidues):
        if restype[r] == RES_WATER:
            continue
        mine = [a for a in order[off[r] : off[r + 1]].tolist() if heavy[a]]
        elems = sorted(int(anum[a]) for a in mine)
        if elems not in ([6, 6, 8], [6, 7]):
            continue
        inside = {a: [b for b in nbrs(a) if res[b] == r] for a in mine}
        outside = [(a, b) for a in mine for b in nbrs(a) if res[b] != r]
        if len(outside) != 1:
            continue
        a, b = outside[0]
        if restype[res[b]] != RES_PROTEIN or atomtype[b] != ATOM_PROBACK:
            continue
        if elems == [6, 6, 8]:  # ACE: the carbonyl C, bonded to CH3 and O, onto an N
            ok = anum[a] == 6 and anum[b] == 7 and len(inside[a]) == 2
            end = "N"
        else:  # NME: the N, bonded to CH3, onto a carbonyl C
            ok = anum[a] == 7 and anum[b] == 6 and len(inside[a]) == 1
            end = "C"
        if ok:
            out[r] = (int(res[b]), end)
    return {r: v for r, v in out.items() if v[0] not in out}


def _sidechain(r, ca, atomtype, anum, names, res, nbrs) -> None:
    # pick a C-beta (the last heavy non-backbone neighbor), else a hydrogen
    cb = -1
    for b in nbrs(ca):
        if atomtype[b] == ATOM_PROBACK:
            continue
        if cb < 0:
            cb = b
        elif not (anum[b] == 1 or names[b].startswith("H")):
            cb = b
    if cb < 0:
        return
    queue = [cb]
    while queue:
        a = queue.pop(0)
        atomtype[a] = ATOM_PROSIDE
        queue += [b for b in nbrs(a) if atomtype[b] == ATOM_OTHER and res[b] == r]


def _is_cap(atoms, anum, degree, nbrs) -> bool:
    """ACE (CH3-C=O) or NME (NH-CH3) capping group, matched like msys' graph match."""
    real = [a for a in atoms if anum[a] >= 1]
    if len(real) != 6:
        return False
    elems = sorted(anum[a] for a in real)
    inside = set(real)
    if elems == [1, 1, 1, 6, 6, 8]:  # ACE: C(4)-3H, C(4)-C(3), C(3)=O(1)
        methyl = [a for a in real if anum[a] == 6 and degree[a] == 4]
        carbonyl = [a for a in real if anum[a] == 6 and degree[a] == 3]
        oxygen = [a for a in real if anum[a] == 8 and degree[a] == 1]
        if len(methyl) != 1 or len(carbonyl) != 1 or len(oxygen) != 1:
            return False
        m, c, o = methyl[0], carbonyl[0], oxygen[0]
        hs = [b for b in nbrs(m) if b in inside and anum[b] == 1 and degree[b] == 1]
        return c in nbrs(m) and o in nbrs(c) and len(hs) == 3
    if elems == [1, 1, 1, 1, 6, 7]:  # NME: C(4)-3H, C(4)-N(3), N-H
        carbon = [a for a in real if anum[a] == 6 and degree[a] == 4]
        nitrogen = [a for a in real if anum[a] == 7 and degree[a] == 3]
        if len(carbon) != 1 or len(nitrogen) != 1:
            return False
        c, n = carbon[0], nitrogen[0]
        hc = [b for b in nbrs(c) if b in inside and anum[b] == 1 and degree[b] == 1]
        hn = [b for b in nbrs(n) if b in inside and anum[b] == 1 and degree[b] == 1]
        return n in nbrs(c) and len(hc) == 3 and len(hn) == 1
    return False
