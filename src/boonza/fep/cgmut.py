"""Mutations of a coarse-grained peptide, and the two end states of one edge.

An edge of a coarse-grained mutation network goes from one variant of a peptide
to another -- a residue swapped, or several -- and asks what that does to its
binding: ``ddG = dG(complex) - dG(peptide)``, the peptide's leg in water
standing for the unbound state, as a ligand's solvent leg does.

A variant is built all-atom and then mapped onto beads, rather than mutated
bead by bead: :func:`boonza.viewer.edit.mutate` already rebuilds a side chain
on the backbone and picks the rotamer that clashes least, and
:func:`boonza.sirah.sirahize` then gives the result SIRAH's own bead types and
charges from its residue library.  Making up a bead's position and its type by
hand would be making up the model.

The two states' beads are paired by where they sit -- chain, residue number,
insertion code and the bead's name -- which is the same key in both wherever
the residue did not change.  So:

* every bead of a residue neither state mutated, and the solvent, is the
  environment: one particle, one set of parameters;
* a bead the mutated residue has in both (its backbone ``GN``, ``GC``, ``GO``,
  and whatever of the side chain the two residues share) is the core: one
  particle whose type and charge move from A's to B's.  SIRAH types an alanine's
  alpha carbon ``Y2Ca`` and a leucine's ``GC``, so even a backbone bead changes;
* what only A has fades to a dummy, what only B has appears -- the side chain,
  a bead or four of it.

The beads only one state has are bonded to the core (a side chain hangs off its
backbone), which a hybrid topology allows: every term touching a unique bead
stays on at every lambda, so a dummy keeps its geometry and adds a constant that
cancels between the two legs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: what a bead is known by in both states: its place and its name, never the
#: residue SIRAH calls it (``sA`` against ``sT``), which the mutation changes
BeadKey = tuple[str, int, str, str]


@dataclass(frozen=True)
class Mutation:
    """One residue swapped: where it is, and what it becomes."""

    chain: str
    resid: int
    new: str
    insertion: str = ""

    def __str__(self) -> str:
        where = f"{self.chain}:{self.resid}{self.insertion}"
        return f"{where}:{self.new}"


@dataclass
class Variant:
    """A peptide with some residues swapped; ``name`` is what the edges call it."""

    name: str
    mutations: tuple[Mutation, ...] = ()

    @property
    def wild_type(self) -> bool:
        return not self.mutations


def parse_mutation(text: str) -> Mutation:
    """``"B:27:ALA"``, or ``"B:27A:ALA"`` with an insertion code, as a Mutation."""
    parts = text.split(":")
    if len(parts) != 3:
        raise ValueError(f"a mutation is CHAIN:RESID:RESNAME, not {text!r} "
                         "(for instance B:27:ALA)")  # fmt: skip
    chain, where, new = (p.strip() for p in parts)
    digits = "".join(c for c in where if c.isdigit() or c == "-")
    insertion = where[len(digits) :].strip()
    if not digits:
        raise ValueError(f"{text!r}: {where!r} is not a residue number")
    if not new.isalpha():
        raise ValueError(f"{text!r}: {new!r} is not a residue name")
    return Mutation(chain=chain, resid=int(digits), new=new.upper(), insertion=insertion)


def parse_variant(text: str) -> Variant:
    """``"K27A=B:27:ALA"``, or ``"B:27:ALA,B:59:ALA"`` named after its mutations."""
    name, _, rest = text.partition("=")
    if not rest:
        name, rest = "", name
    muts = tuple(parse_mutation(p) for p in rest.split(",") if p.strip())
    if not muts:
        raise ValueError(f"{text!r} names no mutation")
    return Variant(name=name.strip() or "+".join(str(m) for m in muts), mutations=muts)


def residue_index(s, chain: str, resid: int, insertion: str = "") -> int:
    """Which residue of ``s`` a mutation names; raises where that is not one residue."""
    res = s.residues
    chains = np.asarray(s.chains["name"])
    want = []
    for r in range(s.nresidues):
        if (str(chains[res["chain"][r]]).strip() == chain.strip()
                and int(res["resid"][r]) == resid
                and str(res["insertion"][r]).strip() == insertion.strip()):  # fmt: skip
            want.append(r)
    where = f"{chain}:{resid}{insertion}"
    if not want:
        raise ValueError(f"no residue {where} in the structure")
    if len(want) > 1:
        raise ValueError(f"{len(want)} residues are {where}")
    return want[0]


def build_variant(aa, variant: Variant, log=None):
    """``aa`` (all-atom, with hydrogens) with ``variant``'s residues swapped.

    The structure is copied, so the wild type the caller holds is untouched.
    """
    from ..viewer.edit import mutate

    out = aa.copy()
    for m in variant.mutations:
        r = residue_index(out, m.chain, m.resid, m.insertion)
        was = str(out.residues["name"][r])
        if was == m.new:
            raise ValueError(f"{m}: residue {m.chain}:{m.resid}{m.insertion} is {was} already")
        mutate(out, r, m.new)
        if log:
            log(f"  {m.chain}:{m.resid}{m.insertion} {was} -> {m.new}")
    return out


def bead_keys(built) -> list[BeadKey]:
    """Every bead of a :class:`boonza.sirah.Sirahized`, in the order it is built,
    by the key both states know it by."""
    out = [(b.chain, int(b.resid), b.insertion, b.name)
           for mol, copies in zip(built.molecules, built.molecule_copies, strict=True)
           for _ in range(copies) for b in mol.beads]  # fmt: skip
    if len(set(out)) != len(out):
        seen, twice = set(), set()
        for k in out:
            (twice if k in seen else seen).add(k)
        raise ValueError(
            f"{len(twice)} beads share a place and a name ({sorted(twice)[:3]}...), so the two "
            "states' beads cannot be paired by it; a chain that is a copy of another needs its "
            "own name"
        )
    return out


def bead_parameters(built) -> list[tuple[str, float]]:
    """Each bead's type and charge, in the same order as :func:`bead_keys`."""
    return [(mol.types[k], float(mol.charges[k]))
            for mol, copies in zip(built.molecules, built.molecule_copies, strict=True)
            for _ in range(copies) for k in range(mol.natoms)]  # fmt: skip


@dataclass
class Pairing:
    """How one edge's two end states line up, in bead indices of each."""

    core: dict[int, int] = field(default_factory=dict)
    environment: dict[int, int] = field(default_factory=dict)
    unique_old: list[int] = field(default_factory=list)
    unique_new: list[int] = field(default_factory=list)
    #: beads whose type or charge changes, which must be in the core
    changed: list[int] = field(default_factory=list)

    @property
    def mapped(self) -> int:
        return len(self.core) + len(self.environment)


def pair_states(old, new, mutated: set[tuple[str, int, str]] | None = None) -> Pairing:
    """Pair two sirahized states' beads by place and name.

    ``mutated``: the residues an edge changes, as ``(chain, resid, insertion)``;
    every bead of one goes in the core even where its parameters do not change,
    so the residue is one alchemical unit.  A bead outside them whose type or
    charge differs between the states is put in the core too rather than passed
    off as environment, and a bead that moved is left where A has it.
    """
    ka, kb = bead_keys(old), bead_keys(new)
    pa, pb = bead_parameters(old), bead_parameters(new)
    where_b = {k: i for i, k in enumerate(kb)}
    out = Pairing()
    mutated = mutated or set()
    for i, k in enumerate(ka):
        j = where_b.get(k)
        if j is None:
            out.unique_old.append(i)
            continue
        changed = pa[i] != pb[j]
        if changed:
            out.changed.append(i)
        if changed or (k[0], k[1], k[2]) in mutated:
            out.core[i] = j
        else:
            out.environment[i] = j
    taken = set(out.core.values()) | set(out.environment.values())
    out.unique_new = [j for j in range(len(kb)) if j not in taken]
    return out


def charge(built) -> float:
    """A built state's net charge, its solvent included."""
    from ..sirah.build import read_residues

    total = sum(copies * sum(mol.charges) for mol, copies
                in zip(built.molecules, built.molecule_copies, strict=True))  # fmt: skip
    if built.solvent:
        library, _ = read_residues()
        for name, count in built.solvent:
            entry = library.get(name)
            if entry is not None:
                total += count * sum(c for _n, _t, c in entry.atoms)
    return float(total)
