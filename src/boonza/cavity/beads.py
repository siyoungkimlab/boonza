"""A protein as beads: positions, force-field types and sizes.

An all-atom structure is mapped and typed by boonza: Martini 2 and 3 by
``martinize`` (each bead's type as the parameterized system carries it), SIRAH
by SIRAH's own map (``boonza.pockets.coarse_grain``, which keeps insertion
codes) with each bead's type from ``sirahize`` -- matched by chain, residue and
bead name, so the termini get their own types -- or, where sirahize fails on a
chain, from SIRAH's residue library.  A structure that is coarse-grained
already must carry its types (a .dms, or a .gro read with its topology).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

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
