"""One Lennard-Jones table over both end states of a coarse-grained hybrid.

A coarse-grained force field states its Lennard-Jones per pair of bead types
rather than per bead: SIRAH's table holds 39 pairs whose sigma and epsilon are
not what the combining rule would give them -- a backbone bead against water,
a charged side chain against a neutral one -- so a hybrid cannot carry a sigma
and an epsilon on each particle and combine them as an all-atom one does.  It
carries the table instead, and each bead carries two indices into it: the type
it has in state A and the type it has in state B.

The two end states are parameterized separately, so each numbers its types its
own way: type 5 of A's system and type 5 of B's are different beads.  Here they
are merged by the name the force field gives them (``nonbonded``'s ``type``
column, ``A1C``, ``C2Cr``, ``WT4``...), which is the same name in both, and the
merged table is indexed over the union.  A pair of one state's type with the
other's -- a side-chain bead of A against a backbone bead as B types it --
occurs in a hybrid and in neither end state, so it is taken from an override
where either state has one and from the combining rule otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..omm import KCAL, NM, _combine

#: how far two states' entries for one type may differ before it is two types
TOLERANCE = 1e-9

#: The bead type of a dummy: sigma and epsilon of zero, so every combining rule
#: and every pair gives it nothing, and its row and column of the table are zero.
#:
#: An all-atom dummy is a particle whose epsilon is zero, which a bead cannot be:
#: a bead's Lennard-Jones is not its own but the table's, read from its type.  So
#: a bead is turned off by being given this type instead, in the force field of
#: the state where it is a dummy (:func:`boonza.fep.cgion.water_to_ion`), and the
#: merge below then carries it like any other type.  A force field's own names
#: have no parentheses, so it cannot clash with one of them.
DUMMY = "(dummy)"


@dataclass
class PairTable:
    """The merged table, and where each state's particles sit in it.

    ``acoef`` and ``bcoef`` are 4 eps sigma^12 and 4 eps sigma^6 in OpenMM's
    units (kJ/mol nm^12, kJ/mol nm^6), as :func:`boonza.omm.to_openmm` writes
    them, so the hybrid's energy is ``acoef/r^12 - bcoef/r^6``.
    """

    types: list[str]  # the type names, index into the table
    acoef: np.ndarray  # (n, n)
    bcoef: np.ndarray  # (n, n)
    old_index: np.ndarray  # old system's atom -> table index
    new_index: np.ndarray  # new system's atom -> table index

    @property
    def size(self) -> int:
        return len(self.types)

    def flat(self) -> tuple[list[float], list[float]]:
        """``acoef`` and ``bcoef`` as OpenMM's Discrete2DFunction wants them."""
        return (self.acoef.ravel(order="F").tolist(), self.bcoef.ravel(order="F").tolist())


def _entries(s) -> tuple[dict[str, tuple[float, float]], dict[tuple[str, str], tuple], np.ndarray]:
    """One system's types by name, its overrides by name pair, and its atoms' names."""
    nb = s.tables.get("nonbonded")
    if nb is None or not len(nb.params):
        raise ValueError("the system has no nonbonded table: nothing to coarse-grain")
    if "type" not in nb.params.props:
        raise ValueError("the nonbonded table has no 'type' column, so the two end states' "
                         "types cannot be matched by name; a coarse-grained hybrid "
                         "needs it")  # fmt: skip
    names = [str(x) for x in np.asarray(nb.params["type"])]
    sigma = np.asarray(nb.params["sigma"], float)
    eps = np.asarray(nb.params["epsilon"], float)
    by_name = {}
    for k, name in enumerate(names):
        got = (float(sigma[k]), float(eps[k]))
        if (
            name in by_name
            and max(abs(a - b) for a, b in zip(by_name[name], got, strict=True)) > TOLERANCE
        ):
            raise ValueError(f"type {name!r} appears twice with different parameters")
        by_name[name] = got
    overrides = {}
    for (p, q), vals in nb.overrides.items():
        key = tuple(sorted((names[p], names[q])))
        overrides[key] = (float(vals["sigma"]), float(vals["epsilon"]))
    per_atom = np.empty(s.natoms, dtype=object)
    per_atom[:] = ""
    atoms = nb.atoms[:, 0]
    ids = np.asarray(nb.param_ids)
    for a, pid in zip(np.asarray(atoms).tolist(), ids.tolist(), strict=True):
        per_atom[a] = names[pid]
    return by_name, overrides, per_atom


def pair_table(old, new) -> PairTable:
    """The table both end states' beads index into (``old`` and ``new`` boonza Systems).

    Their types are merged by name; a name both hold must hold the same sigma
    and epsilon in each, or they are not the same bead and the hybrid would
    silently run one of them.  An override either state states is kept, and a
    pair neither states takes the combining rule.

    A state that holds dummies holds :data:`DUMMY` among its types, which merges
    like any other: it is zero against everything, in both states.
    """
    old_types, old_over, old_names = _entries(old)
    new_types, new_over, new_names = _entries(new)
    for name, got in new_types.items():
        if (
            name in old_types
            and max(abs(a - b) for a, b in zip(old_types[name], got, strict=True)) > TOLERANCE
        ):
            raise ValueError(
                f"bead type {name!r} is {old_types[name]} in state A and {got} in state B: "
                "the two states must come from one force field"
            )
    merged = {**old_types, **new_types}
    if merged.get(DUMMY, (0.0, 0.0)) != (0.0, 0.0):
        raise ValueError(f"bead type {DUMMY!r} is {merged[DUMMY]}, not the zero a dummy is")
    names = sorted(merged)
    where = {name: k for k, name in enumerate(names)}
    rule = (old.nonbonded_info.vdw_rule or "arithmetic/geometric").lower()
    if rule != (new.nonbonded_info.vdw_rule or "arithmetic/geometric").lower():
        raise ValueError("the two states' combining rules differ")
    sigma = np.array([merged[n][0] for n in names], float)
    eps = np.array([merged[n][1] for n in names], float)
    ss, ee = _combine(rule, sigma[:, None], eps[:, None], sigma[None, :], eps[None, :])
    ss, ee = np.array(ss, float), np.array(ee, float)
    for source, which in ((old_over, "A"), (new_over, "B")):
        for (a, b), (s_, e_) in source.items():
            i, j = where[a], where[b]
            other = new_over if which == "A" else old_over
            if (a, b) in other:
                s2, e2 = other[(a, b)]
                if abs(s2 - s_) > TOLERANCE or abs(e2 - e_) > TOLERANCE:
                    raise ValueError(f"types {a!r} and {b!r} are overridden differently in the "
                                     "two states")  # fmt: skip
            ss[i, j] = ss[j, i] = s_
            ee[i, j] = ee[j, i] = e_
    acoef = 4 * ee * ss**12 * KCAL * NM**12
    bcoef = 4 * ee * ss**6 * KCAL * NM**6
    missing = [n for n, got in ((a, old_names[a]) for a in range(old.natoms)) if not got]
    if missing:
        raise ValueError(f"{len(missing)} atoms of state A have no nonbonded type")
    missing = [n for n, got in ((a, new_names[a]) for a in range(new.natoms)) if not got]
    if missing:
        raise ValueError(f"{len(missing)} atoms of state B have no nonbonded type")
    return PairTable(
        types=names,
        acoef=acoef,
        bcoef=bcoef,
        old_index=np.array([where[n] for n in old_names], np.int64),
        new_index=np.array([where[n] for n in new_names], np.int64),
    )
