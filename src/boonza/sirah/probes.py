"""Dipeptide probes in SIRAH, as :mod:`boonza.martini.probes` builds them for Martini.

The reasoning is the same: SIRAH parameterizes every amino acid, so a
dipeptide is a probe that needs nothing new, while an arbitrary small
molecule would need work SIRAH has not done.  The probes are the same 105 of
the same 14 residues, so a surface mapped in one model can be read against
the other.

SIRAH is the finer of the two here -- its side chains are two to five beads
where Martini's are one or two -- so a probe's chemistry sits where the
groups are rather than at their centre.
"""

from __future__ import annotations

import copy
from functools import cache

import numpy as np

from ..martini.probes import (
    LETTERS,
    PROBE_RESIDUES,
    SIDE_CHAIN_SUFFIX,
    SINGLE_RESIDUES,
    probe_sequences,
    single_sequences,
)
from .build import sirahize

__all__ = ["LETTERS", "PROBE_RESIDUES", "PROBE_PREFIX", "SINGLE_RESIDUES", "probe",
           "probe_charge", "probe_sequences", "single_sequences"]  # fmt: skip

#: What a probe's molecule is called in the topology.  Its beads keep the
#: sequence as their residue name, which is what selects them, but the
#: ``[ moleculetype ]`` cannot be ``KW``: SIRAH's potassium is already called
#: that, and the second definition of a name silently loses to the first.
PROBE_PREFIX = "probe_"


#: The backbone beads, which a side-chain probe leaves out.
BACKBONE_BEADS = ("GN", "GC", "GO")


@cache
def _built(sequence: str, side_chain: bool = False):
    from .. import peptide

    aa = peptide(sequence, conformation="extended")
    m = sirahize(aa, "protein", termini="Neutral")
    if len(m.molecules) != 1:
        raise ValueError(f"{sequence} did not map into one molecule")
    for bead in m.molecules[0].beads:  # the probe's own name, not the protein's
        bead.residue = sequence
    m.molecules[0].name = PROBE_PREFIX + sequence
    if side_chain:
        if len(sequence) != 1:
            raise ValueError(f"a side-chain probe is one amino acid's, not {sequence!r}")
        _without_beads(m, BACKBONE_BEADS)
        m.molecules[0].name = PROBE_PREFIX + sequence + SIDE_CHAIN_SUFFIX
    m.positions = m.positions - m.positions.mean(0)
    return m


def _without_beads(m, names) -> None:
    """``m``'s one molecule without the beads called ``names``, and every bonded
    term that reaches one; its 1-4 pairs are made again from what is left."""
    from .build import Molecule, _pairs_from

    mol = m.molecules[0]
    keep = [k for k, b in enumerate(mol.beads) if b.name not in names]
    if not keep:
        raise ValueError("a probe of backbone alone has no side chain to keep")
    new = {old: i for i, old in enumerate(keep)}

    def kept(rows):
        return [tuple(new[a] for a in row) for row in rows if all(a in new for a in row)]

    out = Molecule(name=mol.name, beads=[mol.beads[k] for k in keep],
                   types=[mol.types[k] for k in keep], charges=[mol.charges[k] for k in keep],
                   masses=[mol.masses[k] for k in keep], bonds=kept(mol.bonds),
                   angles=kept(mol.angles), dihedrals=kept(mol.dihedrals),
                   impropers=kept(mol.impropers), exclusions=kept(mol.exclusions))  # fmt: skip
    out.bond_params = {tuple(new[a] for a in key): v for key, v in mol.bond_params.items()
                       if all(a in new for a in key)}  # fmt: skip
    out.pairs = _pairs_from(out.dihedrals, out.bonds, out.angles)
    m.molecules[0] = out
    m.positions = np.asarray(m.positions)[keep]


def probe(sequence: str, side_chain: bool = False):
    """The dipeptide ``sequence`` (``"EK"``) mapped onto SIRAH beads, centered.

    Built once and copied, so the caller may move it.  Its ends are neutral,
    as a probe's should be: only the side chains carry charge.  ``side_chain``:
    one amino acid's side-chain beads alone, its GN, GC and GO left out.
    """
    return copy.deepcopy(_built(sequence.upper(), bool(side_chain)))


def probe_charge(sequence: str, side_chain: bool = False) -> float:
    """The probe's charge, which is its side chains'."""
    return sum(_built(sequence.upper(), bool(side_chain)).molecules[0].charges)
