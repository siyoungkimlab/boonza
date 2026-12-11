"""A protein as beads: positions, force-field types and sizes.

An all-atom structure is mapped and typed by boonza: Martini 2 and 3 by
``martinize`` (each bead's type as the parameterized system carries it), SIRAH
by SIRAH's own map (``boonza.pockets.coarse_grain``, which keeps insertion
codes) with each bead's type from ``sirahize`` -- matched by chain, residue and
bead name, so the termini get their own types -- or, where sirahize fails on a
chain, from SIRAH's residue library.  A structure that is coarse-grained
already must carry its types (a .dms, or a .gro read with its topology).

The probes of an all-atom swim are mapped too (:func:`probe_map`), onto the beads
the same probe has in a coarse-grained swim, so a run of either resolution is
searched and drawn as one system of beads.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import cache

import numpy as np

from .forcefield import pair_table

MODELS = ("martini2", "martini3", "sirah")


@dataclass
class Beads:
    """The protein beads of one structure."""

    model: str
    xyz: np.ndarray  #: (n, 3) A
    types: np.ndarray  #: (n,) force-field type names
    type_index: np.ndarray  #: (n,) index into pair_table(model).types
    radius: np.ndarray  #: (n,) sigma/2 of each bead's self-pair, A

    def __len__(self) -> int:
        return len(self.xyz)


def from_arrays(model: str, xyz, types) -> Beads:
    table = pair_table(model)
    k = table.index(types)
    return Beads(model, np.asarray(xyz, float), np.asarray(types, str), k, table.sigma[k, k] / 2)


def _sirah_types(system, cg, atoms, cofactors: bool = False) -> list[str]:
    from .. import sirah
    from ..sirah.build import read_residues

    names = np.asarray(cg.atoms["name"])
    res = np.asarray(cg.atoms["residue"])
    key = [(str(cg.chains["name"][cg.residues["chain"][r]]).strip(), int(cg.residues["resid"][r]),
            str(cg.residues["insertion"][r]).strip(), str(n))
           for n, r in zip(names, res, strict=True)]  # fmt: skip
    found = {}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # its termini, as a run has them
            built = sirah.sirahize(system, atoms, cofactors=cofactors).system()
        bres = np.asarray(built.atoms["residue"])
        for n, r, t in zip(built.atoms["name"], bres, built.atoms["type"], strict=True):
            found[(str(built.chains["name"][built.residues["chain"][r]]).strip(),
                   int(built.residues["resid"][r]), str(built.residues["insertion"][r]).strip(),
                   str(n))] = str(t)  # fmt: skip
    except (IndexError, KeyError, ValueError):
        pass  # sirahize fails on some chains (1IGJ): the residue library below
    lib = read_residues()[0]
    out = []
    for (_, _, _, name), r in zip(key, res, strict=True):
        t = found.get(key[len(out)])
        if t is None:
            entry = lib.get(str(cg.residues["name"][r]).strip())
            t = {n: k for n, k, _ in entry.atoms}.get(name) if entry else None
        if t is None:
            raise ValueError(f"no SIRAH type for bead {name} of {cg.residues['name'][r]}")
        out.append(t)
    return out


def coarse_grain(system, model: str, atoms: str | None = None, with_system: bool = False,
                 cofactors: bool | None = None):  # fmt: skip
    """The protein of an all-atom ``system`` (or ``atoms`` of it) as ``model``'s beads,
    typed by boonza; with ``with_system`` also the coarse-grained System they come from
    (for drawing).  ``cofactors``: map what of ``atoms`` is no amino acid as inert beads
    (pockets.prepare.coarse_grain); by default, when ``atoms`` has any."""
    from ..pockets import prepare as pp

    atoms = atoms or f"protein and {pp.NOT_PROBES}"
    if cofactors is None:
        cofactors = bool(len(system.select(f"({atoms}) and not protein").ids))
    cg = pp.coarse_grain(system, model, atoms, cofactors=cofactors)
    if model == "sirah":
        types = _sirah_types(system, cg, atoms, cofactors)
    else:
        types = [str(t) for t in cg.atoms["type"]]
    beads = from_arrays(model, cg.positions, types)
    return (beads, cg) if with_system else beads


def from_system(system, model: str, ids=None) -> Beads:
    """Beads of a coarse-grained ``system`` that carries its types (a run's .dms)."""
    from ..pockets import prepare as pp

    ids = pp.protein_ids(system) if ids is None else np.asarray(ids)
    types = [str(t) for t in np.asarray(system.atoms["type"])[ids]]
    return from_arrays(model, np.asarray(system.positions)[ids], types)


def _positions(system, model: str, atoms: str | None = None,
               cofactors: bool = False) -> np.ndarray:  # fmt: skip
    """``model``'s bead positions of the protein of ``system``, at full precision:
    martinize's own (its System is read back through a .gro, which keeps 0.01 A, and
    reads Martini 3's whole nonbonded table to do it) or SIRAH's map.  The beads and
    their order are :func:`coarse_grain`'s."""
    from ..pockets import prepare as pp

    atoms = atoms or f"protein and {pp.NOT_PROBES}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if model == "sirah":
            from ..sirah import map_structure

            beads = map_structure(system, atoms, cofactors=cofactors)
            return np.array([b.position for b in beads], float)
        from ..martini import martinize

        m = martinize(system, atoms, forcefield=pp.FORCEFIELDS[model], cofactors=cofactors)
        return np.asarray(m.positions, float)


@dataclass
class BeadMap:
    """An all-atom protein mapped onto ``model``'s beads, frame by frame.

    ``cg`` is the beads of the first frame as a System, typed (its ``type`` column) and
    named as the residues they come from; a frame's beads are the same beads, placed
    by boonza's own mapper on that frame's atoms.  Calling the map on a frame
    (natoms, 3) or on frames (nframes, natoms, 3) gives their beads.
    """

    model: str
    cg: object
    atoms: object  #: the mapped atoms as a structure-only System, to put each frame in
    fast: bool = True  #: positions alone (_positions), not a whole typed mapping
    selection: str | None = None  #: what of ``atoms`` is mapped (None: the protein)
    cofactors: bool = False  #: the rest of it as inert beads, a heme or a metal

    def __len__(self) -> int:
        return self.cg.natoms

    def __call__(self, xyz) -> np.ndarray:
        xyz = np.asarray(xyz)
        frames = xyz[None] if xyz.ndim == 2 else xyz
        out = np.empty((len(frames), self.cg.natoms, 3), np.float32)
        for k, x in enumerate(frames):
            t = self.atoms.copy()
            t.positions = np.asarray(x, float)
            if self.fast:
                out[k] = _positions(t, self.model, self.selection, self.cofactors)
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    out[k] = coarse_grain(t, self.model, self.selection,
                                          cofactors=self.cofactors).xyz  # fmt: skip
        return out[0] if xyz.ndim == 2 else out


def bead_map(system, ids, model: str, xyz=None) -> BeadMap:
    """The map of the atoms ``ids`` of an all-atom ``system`` onto ``model``'s beads,
    typed on the structure at ``xyz`` (by default its own positions).

    Each frame is mapped as a coarse-grained run of it would be built: Martini's
    beads as martinize places them, SIRAH's on the atoms its map names.  Only the
    positions are made again a frame, which is martinize alone (0.01-0.04 s for a
    protein of 150 residues), not the whole typed system (a second, most of it reading
    Martini 3's nonbonded table).  The frames come whole, so there is no box for the
    mapper to wrap them into.  What of ``ids`` is no amino acid (a cofactor the
    receptor was asked to hold) is mapped as Martini and SIRAH hold a cofactor, an
    inert bead on each heavy atom.
    """
    sub = system.clone(np.asarray(ids), structure_only=True)
    sub.cell = np.zeros((3, 3))
    if xyz is not None:
        sub.positions = np.asarray(xyz, float)
    cofactors = bool(len(sub.select("not protein").ids))
    selection = "all" if cofactors else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        beads, cg = coarse_grain(sub, model, selection, with_system=True, cofactors=cofactors)
    if "type" not in cg.atoms.props:
        cg.atoms.add_prop("type", str, "")
    cg.atoms["type"] = np.asarray(beads.types, str)
    fast = _positions(sub, model, selection, cofactors)
    # the same beads in the same order, but for the 0.01 A a .gro keeps
    same = fast.shape == (cg.natoms, 3) and np.abs(fast - beads.xyz).max() < 0.02
    return BeadMap(model, cg, sub, bool(same), selection, cofactors)


#: The caps an all-atom swim puts on each end of a peptide probe
#: (md.swim.peptide_library).  A coarse-grained probe has no caps, so they are no
#: beads of its: an amino acid is one BB under Martini, GN, GC and GO under SIRAH.
CAPS = ("ACE", "NME")
#: Residue names an all-atom probe may carry that the one-letter table does not.
_ALIASES = {"HIE": "H", "HID": "H", "HIP": "H", "CYX": "C"}
#: The backbone atoms an amino acid's side chain is matched without.  Proline's
#: side chain is its whole ring, nitrogen and alpha carbon included.
_BACKBONE_ATOMS = ("N", "CA", "C", "O", "OXT")


def _letter(resname) -> str | None:
    from ..martini.probes import ALL_LETTERS

    name = str(resname).strip().upper()
    return ALL_LETTERS.get(name) or _ALIASES.get(name)


def _is_letter(resname) -> bool:
    """Whether ``resname`` is a one-letter code, as a side-chain probe is named."""
    from ..martini.probes import ALL_LETTERS

    return str(resname).strip().upper() in set(ALL_LETTERS.values())


def _backbone_beads(model: str) -> tuple[str, ...]:
    if model == "sirah":
        from ..sirah.probes import BACKBONE_BEADS
    else:
        from ..martini.probes import BACKBONE_BEADS
    return tuple(BACKBONE_BEADS)


def _peptide_beads(pep, model: str) -> tuple[np.ndarray, list[str]]:
    """``model``'s beads of the peptide ``pep``, mapped as a coarse-grained probe is
    (martini.probes, sirah.probes): their positions and names."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if model == "sirah":
            from ..sirah import sirahize

            m = sirahize(pep, "protein", termini="Neutral")
            return np.asarray(m.positions, float), [b.name for b in m.molecules[0].beads]
        from ..martini.build import martinize
        from ..pockets.prepare import FORCEFIELDS

        m = martinize(pep, "protein and not element H", ss=False, scfix=False,
                      neutral_termini=True, forcefield=FORCEFIELDS[model])  # fmt: skip
        return np.asarray(m.positions, float), [n["atomname"] for n in m.molecules[0].nodes]


@cache
def _weights(sequence: str, model: str):
    """``(weights, atoms, beads, peptide)``: each of ``model``'s beads of the probe
    ``sequence`` as a weighted average of its atoms -- ``weights[b, a]`` is the share
    of ``atoms[a]``, a (residue index, atom name), in bead ``beads[b]`` -- and the
    peptide they were read from.

    The peptide and the mapper are the ones a coarse-grained probe is made from, so
    these are that probe's beads.  A bead is an average of atoms (Martini's centres
    of heavy atoms, SIRAH's atoms, a polar hydrogen among them: the BPG of Ser, Thr
    and Cys), so moving one atom moves each bead by its share; the weights are read
    off the mapper that way, an atom at a time, and checked to give its beads.
    """
    from .. import peptide

    pep = peptide(sequence, conformation="extended")
    x0 = np.asarray(pep.positions, float)
    f0, names = _peptide_beads(pep, model)
    weights = np.zeros((len(f0), pep.natoms))
    for a in range(pep.natoms):
        moved = pep.copy()
        x = x0.copy()
        x[a, 0] += 1.0
        moved.positions = x
        weights[:, a] = _peptide_beads(moved, model)[0][:, 0] - f0[:, 0]
    weights[np.abs(weights) < 1e-6] = 0.0
    if not (np.allclose(weights.sum(1), 1.0, atol=1e-4)
            and np.abs(weights @ x0 - f0).max() < 1e-3):  # fmt: skip
        raise ValueError(f"{model}'s beads of {sequence} are not averages of its atoms")
    res = np.asarray(pep.atoms["residue"])
    atoms = [(int(res[a]), str(pep.atoms["name"][a]).strip()) for a in range(pep.natoms)]
    return weights, atoms, names, pep


def _templates(wanted, model: str) -> dict:
    """The coarse-grained probes ``wanted``, (sequence, side_chain) pairs, as a swim
    of ``model`` builds them: {pair: System}.  Martini's are built together, as one
    topology read back once, since reading Martini's nonbonded table is most of what
    building one takes (a second under Martini 3)."""
    from dataclasses import replace

    from ..pockets.prepare import FORCEFIELDS

    wanted = list(dict.fromkeys(wanted))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if model == "sirah":
            from ..sirah.probes import probe

            return {(q, sc): probe(q, side_chain=sc).system() for q, sc in wanted}
        from ..martini.probes import probe

        parts = [probe(q, forcefield=FORCEFIELDS[model], side_chain=sc) for q, sc in wanted]
        joined = replace(parts[0], molecules=[m.molecules[0] for m in parts],
                         positions=np.vstack([m.positions for m in parts]),
                         names=[m.names[0] for m in parts], copies=[])  # fmt: skip
        s = joined.system()
    out, first = {}, 0
    for pair, m in zip(wanted, parts, strict=True):
        out[pair] = s.clone(np.arange(first, first + len(m.positions)))
        first += len(m.positions)
    return out


def _graph(system, atoms):
    """``atoms`` of ``system`` as a graph of their bonds, each node its element."""
    import networkx as nx

    anum = np.asarray(system.atoms["anum"])
    keep = {int(a) for a in atoms}
    g = nx.Graph()
    g.add_nodes_from((a, {"anum": int(anum[a])}) for a in keep)
    g.add_edges_from((int(i), int(j)) for i, j in zip(system.bonds["i"], system.bonds["j"],
                                                      strict=True)
                     if i in keep and j in keep)  # fmt: skip
    return g


def _side_chain_match(copy, letter: str, model: str) -> dict[int, tuple[int, str]]:
    """The atoms of a side-chain probe -- ``copy``, the graph of its bonds, each node
    its element -- matched onto amino acid ``letter``'s side chain: the heavy atoms by
    element and bonds, and a hydrogen where the two atoms it hangs on carry as many
    (a hydroxyl's or a thiol's, which SIRAH puts a bead on).  Atom -> (0, its name in
    the amino acid)."""
    from networkx.algorithms import isomorphism

    _, _, _, pep = _weights(letter, model)
    names = [str(n).strip() for n in pep.atoms["name"]]
    anum = np.asarray(pep.atoms["anum"])
    drop = ("C", "O", "OXT") if letter == "P" else _BACKBONE_ATOMS
    side = [a for a in range(pep.natoms) if anum[a] > 1 and names[a] not in drop]
    heavy = copy.subgraph([a for a, e in copy.nodes(data="anum") if e > 1])
    match = isomorphism.GraphMatcher(_graph(pep, side), heavy,
                                     node_match=lambda x, y: x["anum"] == y["anum"])  # fmt: skip
    found = next(match.subgraph_isomorphisms_iter(), None)  # amino acid atom -> probe atom
    if found is None:
        raise ValueError(f"a side-chain probe {letter} whose atoms are not {letter}'s "
                         "side chain")  # fmt: skip
    out = {probe: (0, names[t]) for t, probe in found.items()}
    whole = _graph(pep, range(pep.natoms))
    for t, probe in found.items():
        ht = [h for h in whole[t] if anum[h] == 1]
        hp = [h for h in copy[probe] if copy.nodes[h]["anum"] == 1]
        if len(ht) == len(hp):
            out.update({b: (0, names[a]) for a, b in zip(ht, hp, strict=True)})
    return out


@dataclass
class ProbeMap:
    """The probes of an all-atom run as ``model``'s beads, frame by frame.

    ``cg`` is the probe beads as a System in the probe chain, each copy the
    coarse-grained probe a swim of ``model`` would have put there (its names,
    types, charges and force field, which is what types a SIRAH bead), placed on
    the first frame, in the run's box.  A bead of a frame is a weighted average of
    its copy's atoms, ``src`` (positions in the probe atoms the map was made of) by
    ``weight``.  Calling the map on the probe atoms of a frame (natoms, 3) or of
    frames (nframes, natoms, 3) gives their beads.
    """

    cg: object
    src: np.ndarray  #: (beads, k) the probe atoms each bead averages, padded
    weight: np.ndarray  #: (beads, k) their shares, each row summing to 1
    skipped: tuple = ()  #: residue names of the copies no probe library has

    def __len__(self) -> int:
        return 0 if self.cg is None else self.cg.natoms

    def __call__(self, xyz) -> np.ndarray:
        xyz = np.asarray(xyz, float)
        frames = xyz[None] if xyz.ndim == 2 else xyz
        if not len(self):
            out = np.zeros((len(frames), 0, 3), np.float32)
        else:
            out = (frames[:, self.src] * self.weight[None, :, :, None]).sum(2)
            out = out.astype(np.float32)
        return out[0] if xyz.ndim == 2 else out


def probe_map(system, pids, model: str, xyz=None) -> ProbeMap:
    """The probes ``pids`` of an all-atom ``system`` (an all-atom swim's probe chain)
    mapped onto ``model``'s beads, placed at ``xyz`` (the probe atoms' positions,
    by default their own).

    Each copy becomes the probe a coarse-grained swim of ``model`` has: a peptide
    probe (SingleAminoAcid18, the dipeptides), capped ACE to NME, is mapped without
    its caps, one BB (Martini) or GN, GC and GO (SIRAH) for each amino acid and its
    side-chain beads; a side-chain probe (SingleAminoAcidSideChain18), a small
    molecule, is matched onto its amino acid's side chain and given that side
    chain's beads alone.  Each bead is the average of its atoms that the copy has,
    by the shares the coarse-grained probe is mapped with; a ring side chain has no
    CB, and its first bead is averaged over the rest of its atoms.  Copies no probe
    library has (a ligand of a swim from an SDF file) are left out.
    """
    import networkx as nx

    from ..pockets.prepare import PROBE_CHAIN

    pids = np.asarray(pids, int)
    at = {int(a): k for k, a in enumerate(pids)}
    xyz = np.asarray(system.positions, float)[pids] if xyz is None else np.asarray(xyz, float)
    anum = np.asarray(system.atoms["anum"])
    names = [str(n).strip() for n in system.atoms["name"]]
    res_of = np.asarray(system.atoms["residue"])
    rnames = [str(n).strip() for n in system.residues["name"]]
    bonded = nx.Graph()
    bonded.add_nodes_from((int(a), {"anum": int(anum[a])}) for a in pids)
    i, j = np.asarray(system.bonds["i"]), np.asarray(system.bonds["j"])
    inside = np.isin(i, pids) & np.isin(j, pids)
    bonded.add_edges_from(zip(i[inside].tolist(), j[inside].tolist(), strict=True))
    found, skipped = [], []  # (sequence, side_chain, atom of each (residue, name))
    for copy in sorted((sorted(c) for c in nx.connected_components(bonded)), key=min):
        residues = list(dict.fromkeys(res_of[copy].tolist()))
        body = [r for r in residues if rnames[r].upper() not in CAPS]
        letters = [_letter(rnames[r]) for r in body]
        if body and all(letters) and all(len(rnames[r]) > 1 for r in body):
            where = {(body.index(res_of[a]), names[a]): a for a in copy if res_of[a] in body}
            found.append(("".join(letters), False, where))
        elif len(body) == 1 and _is_letter(rnames[body[0]]):
            q = rnames[body[0]].upper()
            match = _side_chain_match(bonded.subgraph(copy), q, model)
            found.append((q, True, {v: k for k, v in match.items()}))
        else:
            skipped.append("-".join(rnames[r] for r in residues))
    if skipped:
        warnings.warn(f"left out probes no library has: {' '.join(sorted(set(skipped)))}",
                      stacklevel=2)  # fmt: skip
    if not found:
        return ProbeMap(None, np.zeros((0, 1), int), np.zeros((0, 1)), tuple(skipped))
    templates = _templates([(q, sc) for q, sc, _ in found], model)
    backbone = _backbone_beads(model)
    rows, parts = [], []
    for q, side_chain, where in found:
        weights, atoms, beads, _ = _weights(q, model)
        keep = [b for b, n in enumerate(beads) if not (side_chain and n in backbone)]
        placed = templates[(q, side_chain)].copy()
        if [str(n) for n in placed.atoms["name"]] != [beads[b] for b in keep]:
            raise ValueError(f"{model}'s probe {q} is not the beads it is mapped onto")
        cols = np.array([at[where[a]] if a in where else -1 for a in atoms])
        for b in keep:
            share = np.where(cols >= 0, weights[b], 0.0)
            if share.sum() <= 0:
                raise ValueError(f"no atom of bead {beads[b]} of probe {q} is in it")
            rows.append((cols[share > 0], share[share > 0] / share.sum()))
        placed.chains["name"] = np.array([PROBE_CHAIN] * placed.nchains, dtype=object)
        done = sum(p.nresidues for p in parts)
        placed.residues["resid"] = np.arange(done + 1, done + placed.nresidues + 1)
        parts.append(placed)
    k = max(len(c) for c, _ in rows)
    src = np.zeros((len(rows), k), int)
    weight = np.zeros((len(rows), k))
    for r, (c, w) in enumerate(rows):
        src[r, : len(c)], weight[r, : len(w)] = c, w
    cg = parts[0]
    for p in parts[1:]:
        cg.append(p)
    cg.cell = np.asarray(system.cell, float)  # the run's box: the bulk a hotspot is measured on
    m = ProbeMap(cg, src, weight, tuple(skipped))
    cg.positions = np.asarray(m(xyz), float)
    return m
