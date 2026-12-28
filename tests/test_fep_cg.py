"""A coarse-grained hybrid: exact at its ends, and the identity when nothing changes.

SIRAH keeps its Lennard-Jones in a table of bead-type pairs, 39 of whose
entries are not what the combining rule would give them, so the hybrid carries
the table and each bead carries the type it has in either state.  What is
checked here is that this changes no energy it should not: at lambda 0 the
hybrid is state A, at lambda 1 it is state B, and a state hybridized with
itself is itself at every lambda.

Crambin (1CRN) is the structure; the mutations are of its own residues, so
nothing is downloaded and nothing is fitted.
"""

import types
from pathlib import Path

import numpy as np
import pytest

import boonza
from boonza.fep import cgmut, lambdas

openmm = pytest.importorskip("openmm")

DATA = Path(__file__).parent / "data" / "sirah"
#: the double-precision platform: these are equalities, not estimates
PLATFORM = "Reference"


def _args(**over):
    out = types.SimpleNamespace(termini="Charged", strict_mapping=False, saltM=0.15,
                                cutoff_nm=1.2)  # fmt: skip
    for k, v in over.items():
        setattr(out, k, v)
    return out


@pytest.fixture(scope="module")
def crambin():
    return boonza.load(DATA / "1CRN_ph7.pdb")


def _energies(system, positions, params=None, kinds=None):
    """Each force's energy (kJ/mol) by name; ``kinds``: only these force classes."""
    for g, f in enumerate(system.getForces()):
        f.setForceGroup(g)
    c = openmm.Context(system, openmm.VerletIntegrator(0.001),
                       openmm.Platform.getPlatformByName(PLATFORM))  # fmt: skip
    c.setPeriodicBoxVectors(*system.getDefaultPeriodicBoxVectors())
    c.setPositions(np.asarray(positions) * openmm.unit.nanometer)
    for name, value in (params or {}).items():
        c.setParameter(name, value)
    out = {}
    for g, f in enumerate(system.getForces()):
        if kinds and type(f).__name__ not in kinds:
            continue
        out[f.getName()] = c.getState(getEnergy=True, groups={g}).getPotentialEnergy(
        ).value_in_unit(openmm.unit.kilojoule_per_mole)  # fmt: skip
    return out


def _small(crambin, padding=2.0):
    """Crambin sirahized and solvated thinly: small enough for the Reference platform."""
    from boonza.sirah import sirahize, solvate

    return solvate(sirahize(crambin, "protein"), padding=padding, seed=1)


@pytest.mark.slow
def test_the_pair_table_is_merged_by_bead_type_name(crambin):
    from boonza.fep.cgtable import pair_table

    s = _small(crambin).system()
    table = pair_table(s, s)
    assert table.size == len(set(table.types))
    assert table.acoef.shape == (table.size, table.size)
    # a table merged with itself must be that table, overrides and all
    nb = s.tables["nonbonded"]
    names = [str(x) for x in np.asarray(nb.params["type"])]
    assert nb.overrides, "SIRAH states pairs the combining rule does not give"
    for (p, q), vals in nb.overrides.items():
        i, j = table.types.index(names[p]), table.types.index(names[q])
        sigma, eps = vals["sigma"], vals["epsilon"]
        a = 4 * eps * sigma**12 * 4.184 * 0.1**12
        assert table.acoef[i, j] == pytest.approx(a, rel=1e-12)
        assert table.acoef[i, j] == table.acoef[j, i]
    # and every bead must have a type in it
    assert (table.old_index >= 0).all()
    assert len(table.old_index) == s.natoms


@pytest.mark.slow
def test_a_state_hybridized_with_itself_is_itself(crambin):
    """A null perturbation: the hybrid's energy is the system's at every lambda.

    This is what caught the table's coefficients being written as ``a + 1 - step(a)``,
    which in single precision left a hundredth of a coefficient of order 1e-5 and so
    144 of 170077 kJ/mol.
    """
    from boonza.fep.cgtable import pair_table
    from boonza.fep.hybrid import build
    from boonza.omm import to_openmm
    from boonza.sirah import OPENMM_OPTIONS

    s = _small(crambin).system()
    options = {**OPENMM_OPTIONS, "cutoff": 12.0}
    _, sys_a, _ = to_openmm(s, **options)
    _, sys_b, _ = to_openmm(s, **options)
    n = sys_a.getNumParticles()
    xyz = np.asarray(s.positions, float) / 10.0
    hyb = build(sys_a, sys_b, xyz, xyz, {i: i for i in range(6)},
                {i: i for i in range(6, n)}, table=pair_table(s, s))  # fmt: skip
    assert not hyb.unique_old and not hyb.unique_new
    plain = sum(_energies(sys_a, xyz).values())
    for x in (0.0, 0.25, 0.5, 1.0):
        got = sum(_energies(hyb.system, hyb.positions, lambdas.values(x)).values())
        assert got == pytest.approx(plain, rel=1e-12), f"at lambda {x}"


def test_a_hybrid_without_the_table_is_refused(crambin):
    """A coarse-grained system's Lennard-Jones is in its table: a hybrid built
    without it would silently run beads with no Lennard-Jones at all."""
    from boonza.fep.hybrid import build
    from boonza.omm import to_openmm
    from boonza.sirah import OPENMM_OPTIONS

    s = _small(crambin).system()
    options = {**OPENMM_OPTIONS, "cutoff": 12.0}
    _, sys_a, _ = to_openmm(s, **options)
    _, sys_b, _ = to_openmm(s, **options)
    n = sys_a.getNumParticles()
    xyz = np.asarray(s.positions, float) / 10.0
    with pytest.raises(ValueError, match="pair table"):
        build(sys_a, sys_b, xyz, xyz, {0: 0}, {i: i for i in range(1, n)})


@pytest.mark.slow
@pytest.mark.parametrize("spec,unique_old,unique_new", [
    ("A:7:PHE", 0, 2),   # isoleucine grows a ring
    ("A:21:ALA", 2, 0),  # threonine loses its side chain
    ("A:9:LEU", 0, 1),
])  # fmt: skip
def test_the_mutation_is_mapped_onto_the_beads(crambin, spec, unique_old, unique_new):
    """The backbone is the core, the side chain what one state has and the other
    does not, and nothing outside the mutated residue moves or changes."""
    from boonza.sirah import sirahize

    variant = cgmut.parse_variant(spec)
    mutant = cgmut.build_variant(crambin, variant)
    wt, mu = sirahize(crambin, "protein"), sirahize(mutant, "protein")
    mutated = {(m.chain, m.resid, m.insertion) for m in variant.mutations}
    pairing = cgmut.pair_states(wt, mu, mutated)
    assert len(pairing.unique_old) == unique_old
    assert len(pairing.unique_new) == unique_new
    assert pairing.mapped + unique_old == wt.nbeads
    assert pairing.mapped + unique_new == mu.nbeads
    # every bead whose type or charge changed is in the core, not passed off as
    # environment, and all of them belong to the residue the edge mutates
    keys = cgmut.bead_keys(wt)
    assert set(pairing.changed) <= set(pairing.core)
    for i in pairing.changed:
        assert (keys[i][0], keys[i][1], keys[i][2]) in mutated
    # the environment must be identical in both, which is what the hybrid assumes
    pa, pb = cgmut.bead_parameters(wt), cgmut.bead_parameters(mu)
    for i, j in pairing.environment.items():
        assert pa[i] == pb[j]


@pytest.mark.slow
def test_a_leg_is_exact_at_both_of_its_ends(crambin):
    """At lambda 0 the hybrid interacts as state A does and at lambda 1 as state B,
    at one and the same geometry: B's own beads reach nothing at lambda 0, A's reach
    nothing at lambda 1.

    Compared force by force rather than in total, because a dummy keeps its bonded
    terms at every lambda -- that is what makes its contribution a constant that
    cancels between the two legs -- so the totals are not meant to agree.
    """
    from boonza.fep import cgprep

    nonbonded = {"NonbondedForce", "CustomNonbondedForce"}
    leg = cgprep.build_leg(crambin, cgmut.Variant("WT"), cgmut.parse_variant("A:7:PHE"),
                           _args(), padding_nm=0.4, log=lambda *a: None, seed=1)  # fmt: skip
    h = leg.hybrid
    n_a, n_b = leg.old_system.getNumParticles(), leg.new_system.getNumParticles()
    x_a = h.positions[:n_a]
    x_b = np.array([h.positions[h.new_to_hybrid[j]] for j in range(n_b)])

    def exceptions(system, positions, params=None):
        """The softened 1-4 pairs, which the plain states keep in their NonbondedForce."""
        got = _energies(system, positions, params, kinds={"CustomBondForce"})
        return got.get("hybrid_exceptions", 0.0)

    for which, state, positions, x in (("A", leg.old_system, x_a, 0.0),
                                       ("B", leg.new_system, x_b, 1.0)):  # fmt: skip
        theirs = sum(_energies(state, positions, kinds=nonbonded).values())
        ours = sum(_energies(h.system, h.positions, lambdas.values(x), nonbonded).values())
        ours += exceptions(h.system, h.positions, lambdas.values(x))
        assert ours == pytest.approx(theirs, rel=1e-11), f"state {which} at lambda {x}"


#: a charge-changing mutation of crambin's own residues, and the ion that balances
#: it: an arginine lost takes a sodium with it, a glutamate lost a chloride
CHARGED = (("A:17:ALA", -1, "NaW"), ("A:23:ALA", +1, "ClW"),
           ("A:10:ALA,A:17:ALA", -2, "NaW"))  # fmt: skip


@pytest.mark.slow
@pytest.mark.parametrize(("spec", "dq", "ion"), CHARGED)
def test_a_charge_changing_edge_turns_waters_into_ions(crambin, spec, dq, ion):
    """One bead of a water far from the solute becomes the ion and the other three
    become dummies, so both states are neutral and both hold the same particles."""
    from boonza.fep import cgion, cgprep
    from boonza.fep.cgtable import DUMMY

    leg = cgprep.build_leg(crambin, cgmut.Variant("WT"), cgmut.parse_variant(spec),
                           _args(), padding_nm=0.7, log=lambda *a: None, seed=1)  # fmt: skip
    assert leg.charge_change == dq
    assert len(leg.ions) == abs(dq) and len(leg.dummies) == 3 * abs(dq)
    # the whole point: an ion costs no particles, so the solvent is the same in both
    # (the mutation itself still takes side-chain beads away, which a dummy covers)
    residue = np.asarray(leg.new.atoms["residue"], np.int64)
    for i in leg.ions:
        where = np.flatnonzero(residue == residue[i])
        assert len(where) == 4
        assert (np.asarray(leg.old.atoms["residue"], np.int64) == residue[i]).sum() == 4
    for state in (leg.old, leg.new):
        assert sum(float(q) for q in state.atoms["charge"]) == pytest.approx(0.0, abs=1e-6)
    types = {i: str(t) for i, t in zip(
        np.asarray(leg.new.tables["nonbonded"].atoms[:, 0]).tolist(),
        np.asarray(leg.new.tables["nonbonded"].params["type"])[
            np.asarray(leg.new.tables["nonbonded"].param_ids)], strict=True)}  # fmt: skip
    for i in leg.ions:
        assert types[i] == ion
        assert float(leg.new.atoms["charge"][i]) == pytest.approx(1.0 if dq < 0 else -1.0)
    for i in leg.dummies:
        assert types[i] == DUMMY
        assert float(leg.new.atoms["charge"][i]) == 0.0
        assert str(leg.old.atoms["name"][i]) in cgion.WATER_BEADS  # a water bead in A
    # every one of the four is in the core rather than the environment: its charge
    # and its type are what the edge changes.  The solvent is the tail of both
    # systems, so a solvent bead's index in A is its index in B less the difference
    offset = leg.old.natoms - leg.new.natoms
    for i in leg.ions + leg.dummies:
        assert i + offset in leg.hybrid.core
        assert i + offset not in leg.hybrid.environment


@pytest.mark.slow
def test_the_dummy_type_is_zero_against_everything(crambin):
    """A bead is turned off by its type, there being no epsilon of its own to zero,
    so that type's row and column of the merged table must be exactly zero."""
    from boonza.fep import cgprep
    from boonza.fep.cgtable import DUMMY, pair_table

    leg = cgprep.build_leg(crambin, cgmut.Variant("WT"), cgmut.parse_variant("A:17:ALA"),
                           _args(), padding_nm=0.7, log=lambda *a: None, seed=1)  # fmt: skip
    table = pair_table(leg.old, leg.new)
    k = table.types.index(DUMMY)
    assert not table.acoef[k].any() and not table.acoef[:, k].any()
    assert not table.bcoef[k].any() and not table.bcoef[:, k].any()
    # and state A, which has no dummy, uses the type nowhere
    assert not (table.old_index == k).any()
    assert (table.new_index == k).sum() == len(leg.dummies)


@pytest.mark.slow
@pytest.mark.parametrize(("spec", "dq", "_ion"), CHARGED)
def test_a_charge_changing_leg_is_exact_at_both_of_its_ends(crambin, spec, dq, _ion):
    """The ion and its dummies change nothing the hybrid should not: at lambda 0 it
    interacts as the box of water does, at lambda 1 as the box with the ion in it.

    This is what says the trick is sound rather than merely plausible -- state B is
    an ordinary system, an ion and three dummies, that can be parameterized on its
    own and compared with.
    """
    from boonza.fep import cgprep

    kinds = {"NonbondedForce", "CustomNonbondedForce"}
    leg = cgprep.build_leg(crambin, cgmut.Variant("WT"), cgmut.parse_variant(spec),
                           _args(), padding_nm=0.7, log=lambda *a: None, seed=1)  # fmt: skip
    h = leg.hybrid
    n_b = leg.new_system.getNumParticles()
    x_a = h.positions[: leg.old_system.getNumParticles()]
    x_b = np.array([h.positions[h.new_to_hybrid[j]] for j in range(n_b)])
    for which, state, positions, x in (("A", leg.old_system, x_a, 0.0),
                                       ("B", leg.new_system, x_b, 1.0)):  # fmt: skip
        theirs = sum(_energies(state, positions, kinds=kinds).values())
        ours = sum(_energies(h.system, h.positions, lambdas.values(x), kinds).values())
        ours += _energies(h.system, h.positions, lambdas.values(x),
                          kinds={"CustomBondForce"}).get("hybrid_exceptions", 0.0)  # fmt: skip
        assert ours == pytest.approx(theirs, rel=1e-11), f"state {which} at lambda {x}"


def test_a_vanishing_pair_keeps_the_sigma_it_has():
    """A pair real in one state and absent in the other must interpolate its sigma
    between that one real sigma and itself, not between it and whatever a zero
    coefficient's (a/b)^(1/6) happens to give.

    This is the one thing an end-state check cannot see.  A zero coefficient needs
    a 1 in its denominator to stay finite, and those 1s left sigma at
    (1/1)^(1/6) = 1 nm, twice any bead's.  At lambda 0 and lambda 1 that sigma is
    multiplied by an epsilon of exactly zero, so both ends stayed exact to 1e-15;
    in between, sigma is interpolated while epsilon is interpolated separately, so
    the pair carried a 0.7 nm sigma with a real epsilon beside it and repelled its
    neighbours by 1e5 kJ/mol.  Exact at both ends, and explosive between them.
    """
    import openmm
    from openmm import unit

    from boonza.fep.hybrid import _TABLE_PAIRS, SOFTCORE_ALPHA

    sigma, epsilon = 0.45, 0.6  # nm, kJ/mol: a WT bead's own, near enough
    a0, b0 = 4 * epsilon * sigma**12, 4 * epsilon * sigma**6
    f = openmm.CustomNonbondedForce(_TABLE_PAIRS)
    # a real bead type (0) and a dummy (1), which is zero against everything
    f.addTabulatedFunction("acoef", openmm.Discrete2DFunction(2, 2, [a0, 0.0, 0.0, 0.0]))
    f.addTabulatedFunction("bcoef", openmm.Discrete2DFunction(2, 2, [b0, 0.0, 0.0, 0.0]))
    f.addGlobalParameter("softcore_alpha", SOFTCORE_ALPHA)
    for p in ("lambda_sterics_core", "lambda_electrostatics_core",
              "lambda_sterics_insert", "lambda_sterics_delete"):  # fmt: skip
        f.addGlobalParameter(p, 0.0)
    for p in ("tA", "tB", "unique_old", "unique_new"):
        f.addPerParticleParameter(p)
    f.setNonbondedMethod(f.NoCutoff)
    system = openmm.System()
    for _ in range(2):
        system.addParticle(1.0)
        f.addParticle([0, 1, 0, 0])  # core, as a water's beads are: real in A, dummy in B
    system.addForce(f)
    context = openmm.Context(system, openmm.VerletIntegrator(0.001),
                             openmm.Platform.getPlatformByName(PLATFORM))  # fmt: skip

    def energy(r, x):
        context.setPositions([(0, 0, 0), (r, 0, 0)])
        context.setParameter("lambda_sterics_core", x)
        state = context.getState(getEnergy=True)
        return state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

    # a core pair has lambda_soft zero, so no softcore lift: the energy is the
    # plain Lennard-Jones of the one real sigma, its epsilon scaled by 1 - lambda
    for r in (0.3, 0.45, 0.6, 1.0):
        for x in (0.0, 0.25, 0.5, 0.75, 1.0):
            want = 4 * (1 - x) * epsilon * ((sigma / r) ** 12 - (sigma / r) ** 6)
            assert energy(r, x) == pytest.approx(want, rel=1e-9, abs=1e-9), f"r {r}, lambda {x}"
    # and the bug as the number it was: a sigma of 0.725 nm at r = 0.3 nm
    assert abs(energy(0.3, 0.5)) < 1e3 < 4 * 0.5 * epsilon * (0.725 / 0.3) ** 12


def test_an_alchemical_water_is_far_from_the_solute(crambin):
    """A water that becomes an ion must be out in the solvent, and two of them apart,
    or the ion's own free energy would not cancel between the two legs."""
    from boonza.fep import cgion
    from boonza.spatial import min_dist2

    s = _small(crambin, padding=12.0).system()
    chosen = cgion.alchemical_waters(s, 2)
    assert len(chosen) == 2 and len(set(chosen)) == 2
    first = cgion._first_atom(s)
    pos = np.asarray(s.positions, float)
    solute = np.flatnonzero(~cgion._solvent(s))
    beads = first[chosen]
    d = np.sqrt(min_dist2(pos[beads], pos[solute], 40.0, cell=s.cell))
    assert d.min() >= 10.0 * cgion.ALCHEMICAL_WATER_NM
    apart = np.sqrt(min_dist2(pos[beads[:1]], pos[beads[1:]], 40.0, cell=s.cell))
    assert apart.min() >= 10.0 * cgion.APART_NM
    with pytest.raises(ValueError, match="more padding"):
        cgion.alchemical_waters(s, 10_000)


def test_a_mutation_names_one_residue(crambin):
    assert str(cgmut.parse_mutation("B:27:ALA")) == "B:27:ALA"
    assert cgmut.parse_mutation("B:27A:ala").insertion == "A"
    assert cgmut.parse_variant("K27A=B:27:ALA").name == "K27A"
    assert len(cgmut.parse_variant("B:27:ALA,B:59:ALA").mutations) == 2
    for bad in ("B:27", "27:ALA", "B:x:ALA", "B:27:4"):
        with pytest.raises(ValueError):
            cgmut.parse_mutation(bad)
    with pytest.raises(ValueError, match="no residue"):
        cgmut.build_variant(crambin, cgmut.parse_variant("Z:999:ALA"))
