"""A coarse-grained water that becomes an ion, so an edge may change the charge.

A mutation that changes the peptide's net charge -- a lysine to an alanine, an
aspartate to an asparagine -- leaves the two end states with different total
charges, which an Ewald sum cannot compare: each state is neutralized by its own
uniform background, and the difference those two backgrounds make is not the
difference the mutation makes.  The answer boonza's ligand edges have used since
they were written (:mod:`boonza.fep.prep`) is to turn a water far from the solute
into an ion of the opposite charge in state B, so both states are neutral and
both hold the same particles.

SIRAH's water is four beads where its ion is one, and that does not stand in the
way: one bead becomes the ion and the other three become dummies, exactly as a
water's oxygen becomes a sodium and its two hydrogens become dummies.  It is in
fact the easier of the two, because SIRAH gives every bead of ``WT4`` and every
ion the same mass -- 50 amu, which it must be, the bead being one particle in
both states -- and already excludes the four beads of a water from one another,
so the dummies neither see the ion nor need a mass fixed.  All-atom water needs
both of those looked after.

One thing a coarse-grained dummy needs that an all-atom one does not.  An
all-atom dummy is a particle whose epsilon is zero; a bead's Lennard-Jones is
not its own but the table's, read from its type, so there is no epsilon on the
bead to zero.  The bead is given a *type* of zero sigma and zero epsilon instead
(:data:`boonza.fep.cgtable.DUMMY`), which every combining rule takes to nothing
against everything.  That type goes in state B's own force field, not in the
hybrid, so state B is an ordinary system -- an ion and three dummies -- that can
be parameterized and run and compared on its own, and the merged table carries
the dummy type like any other.

The four beads of such a water are part of the alchemical change, so they go in
the hybrid's core rather than its environment: their charges move from the
water's to the ion's with ``lambda_electrostatics_core``, and their Lennard-Jones
from ``WT``'s to the ion's and the dummy's with ``lambda_sterics``.  The bonds
that hold the four together are the same in both states, so they are on at every
lambda and add a constant, and the free energy of the ion itself cancels between
the complex leg and the solvent leg, which carry the same change.

Which bead becomes the ion is picked by charge: ``WT4``'s beads carry -0.41,
-0.41, +0.41 and +0.41, and the four sit at the corners of a tetrahedron, so they
are alike in every way but sign.  Giving ``NaW``'s +1 to a bead that is already
+0.41 is a smaller step than giving it to one at -0.41, and a smaller step is
better sampled.
"""

from __future__ import annotations

import numpy as np

#: how far from the solute a water must be to become an ion (nm), as the
#: all-atom path asks (:data:`boonza.fep.prep.ALCHEMICAL_WATER_NM`)
ALCHEMICAL_WATER_NM = 0.8
#: and how far two of them must be from each other (nm)
APART_NM = 1.0
#: farther than this counts as this far, so the search needs no full distance matrix
REACH_NM = 3.0

#: SIRAH's water, and the ion a change of net charge is balanced with: state B
#: holding more positive charge is balanced by chloride, as all-atom does it
WATER = "WT4"
#: the beads SIRAH's WT4 is built from, in the order its topology lists them
WATER_BEADS = ("WN1", "WN2", "WP1", "WP2")


def ion_for(dq: float) -> str:
    """The ion that balances state B holding ``dq`` more charge than state A."""
    if dq > 0:
        return "ClW"
    if dq < 0:
        return "NaW"
    raise ValueError("a net charge that does not change needs no ion")


def _ion_parameters(name: str) -> tuple[float, float, float]:
    """``name``'s charge (e), sigma (A) and epsilon (kcal/mol), from SIRAH's own files.

    Read from the force field rather than from the box, so a box without salt in
    it can still be given an ion.
    """
    from .. import sirah
    from ..omm import KCAL, NM

    charge = None
    for raw in sirah.read("sirah_ions.itp").splitlines():
        line = raw.split(";")[0].split()
        if len(line) >= 7 and line[1] == name and line[3] == name:
            charge = float(line[6])
            break
    sigma = epsilon = None
    section = None
    for raw in sirah.read("ffnonbonded.itp").splitlines():
        line = raw.split(";")[0].strip()
        if not line:
            continue
        if line.startswith("["):
            section = line.strip("[] ").strip()
            continue
        parts = line.split()
        if section == "atomtypes" and len(parts) >= 6 and parts[0] == name:
            sigma, epsilon = float(parts[4]) / NM, float(parts[5]) / KCAL
            break
    if charge is None or sigma is None:
        raise ValueError(f"SIRAH has no ion called {name!r}")
    return charge, sigma, epsilon


def _param_id(s, name: str, sigma: float, epsilon: float) -> int:
    """The row of ``s``'s nonbonded table for bead type ``name``, appended if absent.

    A box with salt in it already holds the ion's row; one without gets it from
    the force field, which is the row the solvated box would have had.  The dummy
    type is never in a box and is always appended.
    """
    from .cgtable import TOLERANCE

    nb = s.tables["nonbonded"]
    types = [str(x) for x in np.asarray(nb.params["type"])]
    for k, got in enumerate(types):
        if got != name:
            continue
        have = (float(nb.params["sigma"][k]), float(nb.params["epsilon"][k]))
        if max(abs(a - b) for a, b in zip(have, (sigma, epsilon), strict=True)) > TOLERANCE:
            raise ValueError(f"the box's {name!r} is {have} where it should be "
                             f"{(sigma, epsilon)}")  # fmt: skip
        return k
    return int(nb.params.add_param(type=name, sigma=sigma, epsilon=epsilon))


def _retype(s, atom: int, pid: int) -> None:
    """Bead ``atom`` of ``s`` takes nonbonded param row ``pid``."""
    nb = s.tables["nonbonded"]
    term = np.flatnonzero(np.asarray(nb.atoms[:, 0], np.int64) == atom)
    if len(term) != 1:
        raise ValueError(f"bead {atom} has {len(term)} nonbonded terms, not one")
    nb.set_params([int(term[0])], [pid])


def _first_atom(s) -> np.ndarray:
    """The first atom of each residue (-1 where a residue holds none)."""
    out = np.full(s.nresidues, -1, np.int64)
    which, where = np.unique(np.asarray(s.atoms["residue"], np.int64), return_index=True)
    out[which] = where  # np.unique gives the first occurrence of each
    return out


def _solvent(s) -> np.ndarray:
    """Which atoms of ``s`` are water or ion, by the residue they are in."""
    from ..sirah.build import ION_BEADS

    # np.isin reads the residue names where astype(str) cannot: they are a StringDType
    solvent = sorted({WATER, "WLS"} | set(ION_BEADS))
    here = np.isin(np.asarray(s.residues["name"]), solvent)
    return here[np.asarray(s.atoms["residue"], np.int64)]


def alchemical_waters(s, n: int, min_nm: float = ALCHEMICAL_WATER_NM) -> list[int]:
    """``n`` residues of ``s`` to become ions: the waters farthest from the solute,
    at least ``min_nm`` from it and :data:`APART_NM` from each other."""
    from ..spatial import min_dist2

    if n < 1:
        return []
    waters = np.flatnonzero(np.isin(np.asarray(s.residues["name"]), [WATER]))
    if not len(waters):
        raise ValueError(f"the box holds no {WATER} to turn into an ion")
    first = _first_atom(s)
    beads = first[waters]
    solvent = _solvent(s)
    solute = np.flatnonzero(~solvent)
    if not len(solute):
        raise ValueError("the box is all solvent: there is nothing to be far from")
    pos = np.asarray(s.positions, float)
    reach = 10.0 * REACH_NM
    d = np.sqrt(np.minimum(min_dist2(pos[beads], pos[solute], reach, cell=s.cell), reach**2))
    chosen: list[int] = []
    for k in np.argsort(-d, kind="stable").tolist():
        if len(chosen) == n or d[k] < 10.0 * min_nm:
            break
        if chosen and np.sqrt(min_dist2(pos[beads[[k]]], pos[beads[chosen]], 10.0 * APART_NM,
                                       cell=s.cell))[0] < 10.0 * APART_NM:  # fmt: skip
            continue
        chosen.append(int(k))
    if len(chosen) < n:
        raise ValueError(
            f"the box has no {n} water(s) {min_nm} nm from the solute and {APART_NM} nm from "
            "each other to turn into ions: give it more padding (--padding-nm)"
        )
    return [int(waters[k]) for k in chosen]


def water_to_ion(s, residue: int, name: str) -> tuple[int, list[int]]:
    """In ``s``, water ``residue`` becomes ion ``name``: which bead it became, and
    the beads left over as dummies.

    ``s`` is changed in place, so it is state B's own system and not a state A
    that something else still holds.  The bead that becomes the ion is the one
    whose charge already has the ion's sign; the other three lose their charge
    and take :data:`boonza.fep.cgtable.DUMMY`, a bead type of zero sigma and zero
    epsilon, which is what takes their Lennard-Jones away.  So state B is a force
    field's own system, an ion and three dummies and nothing hybrid about it, and
    the merged table carries the dummy type like any other.
    """
    from .cgtable import DUMMY

    residue_of = np.asarray(s.atoms["residue"], np.int64)
    idx = np.flatnonzero(residue_of == residue)
    got = sorted(str(x) for x in np.asarray(s.atoms["name"])[idx])
    if got != sorted(WATER_BEADS):
        raise ValueError(f"residue {residue} is {got}, not SIRAH's {sorted(WATER_BEADS)}: "
                         "only a four-bead WT4 becomes an ion")  # fmt: skip
    charge, sigma, epsilon = _ion_parameters(name)
    ion = _param_id(s, name, sigma, epsilon)
    dummy = _param_id(s, DUMMY, 0.0, 0.0)
    charges = np.asarray(s.atoms["charge"], float)[idx]
    # the bead already carrying the ion's sign: the smallest step in charge, and
    # the four are otherwise alike (one type, one mass, a tetrahedron's corners)
    becomes = int(idx[int(np.argmax(np.sign(charge) * charges))])
    dummies = [int(i) for i in idx if int(i) != becomes]
    s.atoms["charge"][becomes] = charge
    s.atoms["formal_charge"][becomes] = int(round(charge))
    _retype(s, becomes, ion)
    for i in dummies:
        s.atoms["charge"][i] = 0.0
        s.atoms["formal_charge"][i] = 0
        _retype(s, i, dummy)
    return becomes, dummies


def balance(s, dq: float, log=None) -> tuple[list[int], list[int]]:
    """Give state B's system ``s`` the ions that cancel ``dq``, its charge less A's.

    Returns the beads that became ions and the beads left over as dummies; every
    one of them, ions and dummies alike, must go in the hybrid's core rather than
    its environment, their charge and their type being what the edge changes.
    """
    n = int(round(abs(dq)))
    if abs(abs(dq) - n) > 1e-6:
        raise ValueError(f"a net charge change of {dq:+g} is not a whole number of ions")
    if not n:
        return [], []
    name = ion_for(dq)
    ions, dummies = [], []
    for residue in alchemical_waters(s, n):
        ion, rest = water_to_ion(s, residue, name)
        ions.append(ion)
        dummies += rest
    if log:
        log(f"  net charge {dq:+.0f}: {n} water(s) far from the solute become {name} in "
            f"state B, {len(dummies)} beads left over as dummies")  # fmt: skip
    return ions, dummies
