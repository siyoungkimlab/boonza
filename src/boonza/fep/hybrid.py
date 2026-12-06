"""A hybrid-topology OpenMM system for a relative free energy: ligand A to B.

Two systems that differ only in one ligand -- the environment (protein, water,
ions, cofactors) atom for atom the same -- are joined into one, after perses
and openfe's ``HybridTopologyFactory``.  The atoms the mapping pairs (the core)
are one particle whose parameters move from A's to B's; A's other atoms
(unique old) fade to dummies and B's (unique new) appear from them, at their
own positions.  Particles are A's system in order, then B's unique atoms.

Valence terms: those among core atoms (and the environment) move from A's to
B's with lambda_bonds, _angles, _torsions; those touching a unique atom stay
on throughout, so a dummy keeps its geometry and adds a constant (cancelling
between the complex and solvent legs) to the free energy.
CMAP terms go as the torsions do: the protein's stay, and one on the ligand's own
backbone (a pseudopeptide) moves from A's map to B's with lambda_torsions.

Nonbonded: a NonbondedForce carries all electrostatics (charges move through
parameter offsets) and the environment's Lennard-Jones; a CustomNonbondedForce
carries every Lennard-Jones pair touching the ligand, with Gapsys' softcore
for the unique atoms.  1-4 pairs touching a unique atom move to a
CustomBondForce, softened alike.  A's and B's unique atoms never meet.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

ONE_4PI_EPS0 = 138.935456  # kJ mol^-1 nm e^-2
#: Gapsys' softcore (openfe's default)
SOFTCORE_ALPHA = 0.85

_GAPSYS = (
    "U_sterics = select(step(r - r_LJ), 4*epsilon*x*(x-1.0), U_sterics_quad);"
    "U_sterics_quad = Force*(((r - r_LJ)^2)/2 - (r - r_LJ)) + U_sterics_cut;"
    "U_sterics_cut = 4*epsilon*((sigma/r_LJ)^6)*(((sigma/r_LJ)^6) - 1.0);"
    "Force = -4*epsilon*((-12*sigma^12)/(r_LJ^13) + (6*sigma^6)/(r_LJ^7));"
    "x = (sigma/r)^6;"
    "r_LJ = softcore_alpha*((26/7)*(sigma^6)*lambda_soft)^(1/6);"
)
_PAIRS = (
    "U_sterics;" + _GAPSYS
    + "lambda_soft = new_interaction*(1.0 - lambda_sterics_insert)"
    " + old_interaction*lambda_sterics_delete;"
    "epsilon = (1-lambda_sterics)*epsilonA + lambda_sterics*epsilonB;"
    "sigma = (1-lambda_sterics)*sigmaA + lambda_sterics*sigmaB;"
    "lambda_sterics = core_interaction*lambda_sterics_core"
    " + new_interaction*lambda_sterics_insert + old_interaction*lambda_sterics_delete;"
    "core_interaction = delta(unique_old1+unique_old2+unique_new1+unique_new2);"
    "new_interaction = max(unique_new1, unique_new2);"
    "old_interaction = max(unique_old1, unique_old2);"
    "epsilonA = sqrt(epsilonA1*epsilonA2); epsilonB = sqrt(epsilonB1*epsilonB2);"
    "sigmaA = 0.5*(sigmaA1 + sigmaA2); sigmaB = 0.5*(sigmaB1 + sigmaB2);"
)  # fmt: skip
_EXCEPTIONS = (
    "U_electrostatics + U_sterics;" + _GAPSYS
    + "lambda_soft = new_interaction*(1.0 - lambda_sterics_insert)"
    " + old_interaction*lambda_sterics_delete;"
    "U_electrostatics = (lambda_electrostatics_insert*unique_new"
    " + unique_old*(1 - lambda_electrostatics_delete))*ONE_4PI_EPS0*chargeProd/r;"
    f"ONE_4PI_EPS0 = {ONE_4PI_EPS0!r};"
    "epsilon = (1-lambda_sterics)*epsilonA + lambda_sterics*epsilonB;"
    "sigma = (1-lambda_sterics)*sigmaA + lambda_sterics*sigmaB;"
    "lambda_sterics = new_interaction*lambda_sterics_insert"
    " + old_interaction*lambda_sterics_delete;"
    "new_interaction = delta(1-unique_new); old_interaction = delta(1-unique_old);"
)  # fmt: skip

#: A coarse-grained force field states its Lennard-Jones per pair of bead types
#: (boonza.fep.cgtable), so the pair force looks the pair up in one table twice
#: -- once with the types the beads have in A, once with B's -- instead of
#: combining a sigma and an epsilon carried on each particle.  A bead that only
#: one state has carries that state's type as both of its indices, so the lookup
#: is always a real entry and the state it does not belong to is switched off by
#: its epsilon alone, exactly as a zeroed epsilon does in the all-atom hybrid.
#: sigma and epsilon come back out of the table as (a/b)^(1/6) and b^2/(4a); a
#: type with no Lennard-Jones at all (a dummy a water's leftover beads become, an
#: inert bead standing in for a cofactor's atom) has a = b = 0, and the 1 put in
#: each denominator keeps that finite and its epsilon zero.  The 1 that stands in
#: for a zero coefficient is chosen with select rather than added and taken away
#: again: a coefficient is of order 1e-5 (4 eps sigma^12 in nm), and adding one to
#: that and subtracting it leaves a hundredth of it in single precision, which
#: cost 144 of 170077 kJ/mol before this was written the other way.
#:
#: But a zero coefficient's sigma may not be left to those 1s.  They would make
#: it (1/1)^(1/6) = 1 nm, twice any bead's, and sigma is interpolated between the
#: two states while epsilon is interpolated separately, so a pair real in one
#: state and absent in the other would carry a sigma of 0.7 nm at the middle of
#: the schedule with a real epsilon beside it -- 1e5 kJ/mol of repulsion against
#: any bead within it, and a leg that is exact at both of its ends and explodes
#: between them.  So a state with no Lennard-Jones takes the other state's sigma
#: instead, and nothing but its epsilon switches it off, which is what an
#: all-atom dummy does.  A pair absent in both states keeps the 1: its epsilon is
#: zero at every lambda, so its sigma never reaches the energy.
_TABLE = (
    "epsilonA = A_on*bA^2/(4*aA_s); epsilonB = B_on*bB^2/(4*aB_s);"
    # a state whose pair has no Lennard-Jones takes the other state's sigma, so
    # the interpolation between them is the one real sigma and not a step away
    # from it: the vanishing state is switched off by its epsilon alone
    "sigmaA = select(aA_real, sA, select(aB_real, sB, 1));"
    "sigmaB = select(aB_real, sB, select(aA_real, sA, 1));"
    "sA = (aA_s/bA_s)^(1/6); sB = (aB_s/bB_s)^(1/6);"
    "aA_real = step(aA - 1e-30)*step(bA - 1e-30);"
    "aB_real = step(aB - 1e-30)*step(bB - 1e-30);"
    "A_on = 1 - new_interaction; B_on = 1 - old_interaction;"
    "aA_s = select(step(aA - 1e-30), aA, 1); bA_s = select(step(bA - 1e-30), bA, 1);"
    "aB_s = select(step(aB - 1e-30), aB, 1); bB_s = select(step(bB - 1e-30), bB, 1);"
    "aA = acoef(tA1, tA2); bA = bcoef(tA1, tA2);"
    "aB = acoef(tB1, tB2); bB = bcoef(tB1, tB2);"
)
#: OpenMM reads a definition into the expressions before it, so everything a line
#: uses is defined on a later one: the table's lookups come before the flags they
#: are switched by, which is the reverse of how they read.
_TABLE_PAIRS = (
    "U_sterics;" + _GAPSYS
    + "lambda_soft = new_interaction*(1.0 - lambda_sterics_insert)"
    " + old_interaction*lambda_sterics_delete;"
    "epsilon = (1-lambda_sterics)*epsilonA + lambda_sterics*epsilonB;"
    "sigma = (1-lambda_sterics)*sigmaA + lambda_sterics*sigmaB;"
    "lambda_sterics = core_interaction*lambda_sterics_core"
    " + new_interaction*lambda_sterics_insert + old_interaction*lambda_sterics_delete;"
    + _TABLE
    + "core_interaction = delta(unique_old1+unique_old2+unique_new1+unique_new2);"
    "new_interaction = max(unique_new1, unique_new2);"
    "old_interaction = max(unique_old1, unique_old2);"
)  # fmt: skip
#: and the same, shifted to zero at the cutoff as GROMACS's potential-shift does
#: (boonza.martini, boonza.sirah run that way).  The shift is taken from the
#: interpolated sigma and epsilon, so at either end it is exactly that state's.
_TABLE_PAIRS_SHIFT = _TABLE_PAIRS.replace(
    "U_sterics;", "U_sterics - 4*epsilon*((sigma/RC)^12 - (sigma/RC)^6);", 1
)

#: forces a system may hold: the ones boonza.omm.to_openmm makes for an Amber
#: all-atom system, a coarse-grained one's pair table, and what boonza md adds
_KNOWN = {"HarmonicBondForce", "HarmonicAngleForce", "PeriodicTorsionForce", "NonbondedForce",
          "CMAPTorsionForce", "MonteCarloBarostat", "CMMotionRemover",
          "CustomExternalForce", "CustomNonbondedForce"}  # fmt: skip


def _table_shift(f):
    """Whether a CustomNonbondedForce is a coarse-grained pair table: True shifted
    to zero at the cutoff, False plain, None not a pair table at all.  The
    expressions are the ones :func:`boonza.omm.to_openmm` writes."""
    names = [f.getPerParticleParameterName(k) for k in range(f.getNumPerParticleParameters())]
    funcs = sorted(f.getTabulatedFunctionName(k) for k in range(f.getNumTabulatedFunctions()))
    if names != ["t"] or funcs != ["acoef", "bcoef"]:
        return None
    expression = f.getEnergyFunction().strip()
    if expression == "acoef(t1, t2)/r^12 - bcoef(t1, t2)/r^6":
        return False
    rc = _md(f.getCutoffDistance())
    if rc > 0 and expression == (f"acoef(t1, t2)*(1/r^12 - {1 / rc**12!r}) "
                                 f"- bcoef(t1, t2)*(1/r^6 - {1 / rc**6!r})"):  # fmt: skip
        return True
    return None


def _is_pair_table(f) -> bool:
    return _table_shift(f) is not None


def _own_table(f) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One state's own table (acoef, bcoef) and its particles' type indices."""
    funcs = {f.getTabulatedFunctionName(k): f.getTabulatedFunction(k)
             for k in range(f.getNumTabulatedFunctions())}  # fmt: skip
    out = []
    for name in ("acoef", "bcoef"):
        size, _, values = funcs[name].getFunctionParameters()
        out.append(np.asarray(values, float).reshape(size, size).T)
    types = np.array([int(f.getParticleParameters(i)[0]) for i in range(f.getNumParticles())],
                     np.int64)  # fmt: skip
    return out[0], out[1], types


def _md(x) -> float:
    """A float in OpenMM's units (nm, kJ/mol, e, rad), quantity or not."""
    return float(x.value_in_unit_system(_unit().md_unit_system)) if hasattr(x, "unit") else float(x)


def _unit():
    import openmm.unit as u

    return u


@dataclass
class Hybrid:
    """The hybrid system and its bookkeeping."""

    system: object  # openmm.System
    positions: np.ndarray  # nm, particles of system
    old_to_hybrid: np.ndarray
    new_to_hybrid: np.ndarray
    core: list[int]  # hybrid indices
    unique_old: list[int]
    unique_new: list[int]
    environment: list[int]
    lambda_parameters: tuple = field(default_factory=tuple)

    def set_lambda(self, context, x: float) -> None:
        """Put master lambda ``x`` into ``context`` (one made of this system)."""
        from .lambdas import values

        for name, value in values(x).items():
            context.setParameter(name, value)


def build(old_system, new_system, old_positions, new_positions, core: dict[int, int],
          environment: dict[int, int], softcore_alpha: float = SOFTCORE_ALPHA,
          table=None) -> Hybrid:  # fmt: skip
    """The hybrid of ``old_system`` (ligand A's) and ``new_system`` (B's).

    ``core`` maps A's ligand atoms to B's (the atom mapping); ``environment``
    maps every other atom of A's system to B's (identical in parameters).
    Positions in nm.  The old system's unmapped atoms are A's unique atoms,
    the new system's B's.

    ``table``: where the two systems carry their Lennard-Jones in a table of
    bead-type pairs rather than on each particle -- a coarse-grained force
    field -- the merged table both states index into
    (:func:`boonza.fep.cgtable.pair_table`).
    """
    return _Builder(old_system, new_system, old_positions, new_positions, core, environment,
                    softcore_alpha, table).build()  # fmt: skip


class _Builder:
    def __init__(self, old, new, old_pos, new_pos, core, env, alpha, table=None):
        import openmm

        self.mm = openmm
        self.old, self.new, self.alpha = old, new, float(alpha)
        self.table, self.lj_shift = table, False
        n_old, n_new = old.getNumParticles(), new.getNumParticles()
        self.core = {int(a): int(b) for a, b in core.items()}
        self.env = {int(a): int(b) for a, b in env.items()}
        if set(self.core) & set(self.env) or set(self.core.values()) & set(self.env.values()):
            raise ValueError("an atom is in both the core and the environment")
        unique_old = sorted(set(range(n_old)) - set(self.core) - set(self.env))
        mapped_new = set(self.core.values()) | set(self.env.values())
        unique_new = sorted(set(range(n_new)) - mapped_new)
        self.old_to_hybrid = np.arange(n_old)
        self.new_to_hybrid = np.full(n_new, -1, dtype=np.int64)
        for a, b in {**self.core, **self.env}.items():
            self.new_to_hybrid[b] = a
        for k, b in enumerate(unique_new):
            self.new_to_hybrid[b] = n_old + k
        self.n = n_old + len(unique_new)
        self.hybrid_to_old = {h: h for h in range(n_old)}
        self.hybrid_to_new = {int(h): b for b, h in enumerate(self.new_to_hybrid)}
        self.cls = np.zeros(self.n, dtype=np.int8)  # 0 env, 1 core, 2 unique old, 3 unique new
        self.cls[list(self.core)] = 1
        self.cls[unique_old] = 2
        self.cls[n_old:] = 3
        self.core_h = sorted(self.core)
        self.uo_h = unique_old
        self.un_h = list(range(n_old, self.n))
        self.env_h = sorted(self.env)
        pos = np.zeros((self.n, 3))
        pos[:n_old] = np.asarray(old_pos, float).reshape(-1, 3)
        pos[n_old:] = np.asarray(new_pos, float).reshape(-1, 3)[unique_new]
        self.positions = pos
        self.forces_old = self._forces(old, "A")
        self.forces_new = self._forces(new, "B")
        self._check_table()

    def _forces(self, system, which):
        out = {}
        for f in system.getForces():
            kind = type(f).__name__
            if kind not in _KNOWN:
                raise NotImplementedError(
                    f"ligand {which}'s system has a {kind} ({f.getName()!r}): a hybrid "
                    "cannot take it yet")  # fmt: skip
            if kind == "CustomNonbondedForce" and not _is_pair_table(f):
                raise NotImplementedError(
                    f"ligand {which}'s system has a CustomNonbondedForce {f.getName()!r} "
                    "that is not a pair table of a coarse-grained force field: a hybrid "
                    "cannot take it yet")  # fmt: skip
            if kind == "CustomExternalForce" and f.getEnergyFunction().strip() != "c":
                raise NotImplementedError(f"ligand {which}'s system has a CustomExternalForce "
                                          f"{f.getName()!r} that is not a constant")  # fmt: skip
            if kind in out and kind not in ("PeriodicTorsionForce", "CustomExternalForce"):
                raise NotImplementedError(f"ligand {which}'s system has two {kind}s")
            out.setdefault(kind, []).append(f)
        if "NonbondedForce" not in out:
            raise ValueError(f"ligand {which}'s system has no NonbondedForce")
        return out

    def is_(self, h, kind) -> bool:
        return self.cls[h] == {"env": 0, "core": 1, "uo": 2, "un": 3}[kind]

    # --- particles and constraints -------------------------------------------------

    def build(self) -> Hybrid:
        mm = self.mm
        h = mm.System()
        self.h = h
        for i in range(self.n):
            if self.cls[i] == 3:
                m = _md(self.new.getParticleMass(self.hybrid_to_new[i]))
            elif self.cls[i] == 1:  # the mean of the two (openfe)
                m = 0.5 * (_md(self.old.getParticleMass(i))
                           + _md(self.new.getParticleMass(self.core[i])))  # fmt: skip
            else:
                m = _md(self.old.getParticleMass(i))
            h.addParticle(m)
        h.setDefaultPeriodicBoxVectors(*self.old.getDefaultPeriodicBoxVectors())
        self._constraints()
        for kind in ("MonteCarloBarostat", "CMMotionRemover"):
            for f in self.forces_old.get(kind, []):
                h.addForce(mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(f)))
        self._bonds()
        self._angles()
        self._torsions()
        self._cmap()
        self._constants()
        self._nonbonded()
        from .lambdas import PARAMETERS

        return Hybrid(system=h, positions=self.positions, old_to_hybrid=self.old_to_hybrid,
                      new_to_hybrid=self.new_to_hybrid, core=self.core_h, unique_old=self.uo_h,
                      unique_new=self.un_h, environment=self.env_h,
                      lambda_parameters=PARAMETERS)  # fmt: skip

    def _constraints(self):
        seen = {}
        for system, to_h in ((self.old, self.old_to_hybrid), (self.new, self.new_to_hybrid)):
            for k in range(system.getNumConstraints()):
                i, j, d = system.getConstraintParameters(k)
                a, b = sorted((int(to_h[i]), int(to_h[j])))
                d = _md(d)
                if (a, b) in seen:
                    if abs(seen[a, b] - d) > 1e-6:
                        raise ValueError(f"atoms {a} and {b} are constrained to {seen[a, b]:.4f} "
                                         f"nm in A and {d:.4f} nm in B: leave one of them out "
                                         "of the mapping")  # fmt: skip
                    continue
                seen[a, b] = d
                self.h.addConstraint(a, b, d)

    # --- valence terms --------------------------------------------------------------

    def _changing(self, atoms) -> bool:
        """A term among core atoms (any environment ones too) moves from A to B."""
        c = self.cls[list(atoms)]
        return bool((c == 1).any() and not (c >= 2).any())

    def _bonds(self):
        mm = self.mm
        std = mm.HarmonicBondForce()
        custom = mm.CustomBondForce(
            "0.5*K*(r-length)^2; K = (1-lambda_bonds)*K1 + lambda_bonds*K2;"
            "length = (1-lambda_bonds)*length1 + lambda_bonds*length2")  # fmt: skip
        custom.addGlobalParameter("lambda_bonds", 0.0)
        for p in ("length1", "K1", "length2", "K2"):
            custom.addPerBondParameter(p)
        old = self._terms("HarmonicBondForce", self.old, self.old_to_hybrid, 2)
        new = self._terms("HarmonicBondForce", self.new, self.new_to_hybrid, 2)
        self._valence(std.addBond, custom.addBond, old, new, lambda p: (p[0], p[1]),
                      lambda r, k: (r, 0.0))  # fmt: skip
        self._add(std, "hybrid_bonds")
        self._add(custom, "hybrid_core_bonds")

    def _angles(self):
        mm = self.mm
        std = mm.HarmonicAngleForce()
        custom = mm.CustomAngleForce("0.5*K*(theta-angle)^2; K = (1-lambda_angles)*K1"
                                     " + lambda_angles*K2; angle = (1-lambda_angles)*angle1"
                                     " + lambda_angles*angle2")  # fmt: skip
        custom.addGlobalParameter("lambda_angles", 0.0)
        for p in ("angle1", "K1", "angle2", "K2"):
            custom.addPerAngleParameter(p)
        old = self._terms("HarmonicAngleForce", self.old, self.old_to_hybrid, 3)
        new = self._terms("HarmonicAngleForce", self.new, self.new_to_hybrid, 3)
        self._valence(std.addAngle, custom.addAngle, old, new, lambda p: (p[0], p[1]),
                      lambda a, k: (a, 0.0))  # fmt: skip
        self._add(std, "hybrid_angles")
        self._add(custom, "hybrid_core_angles")

    def _terms(self, kind, system, to_h, n):
        """{sorted hybrid atoms: (atoms in order, [params])} of a force kind."""
        out = {}
        forces = (self.forces_old if system is self.old else self.forces_new).get(kind, [])
        for f in forces:
            what = {2: "Bond", 3: "Angle"}[n]
            get, count = getattr(f, f"get{what}Parameters"), getattr(f, f"getNum{what}s")()
            for k in range(count):
                *atoms, p0, p1 = get(k)
                atoms = tuple(int(to_h[a]) for a in atoms)
                key = atoms if atoms[0] < atoms[-1] else atoms[::-1]
                if key in out:
                    raise NotImplementedError(f"two {kind} terms for atoms {key}")
                out[key] = (atoms, (_md(p0), _md(p1)))
        return out

    def _valence(self, add_std, add_custom, old, new, params, absent):
        for key, (atoms, p) in old.items():
            if self._changing(atoms):
                q = new.get(key, (None, absent(*p)))[1]
                add_custom(*atoms, [p[0], p[1], q[0], q[1]])
            elif not (self.cls[list(atoms)] == 3).any():
                add_std(*atoms, *params(p))
        for key, (atoms, p) in new.items():
            if self._changing(atoms):
                if key not in old:
                    q = absent(*p)
                    add_custom(*atoms, [q[0], q[1], p[0], p[1]])
            elif (self.cls[list(atoms)] == 3).any():
                add_std(*atoms, *params(p))
            elif not (self.cls[list(atoms)] == 2).any() and key not in old:
                raise ValueError(f"ligand B's system has a term for atoms {atoms} that A's lacks "
                                 "although none of them changes")  # fmt: skip

    def _torsions(self):
        mm = self.mm
        std = mm.PeriodicTorsionForce()
        expr = "K*(1+cos(periodicity*theta-phase))"
        old_core = mm.CustomTorsionForce(f"(1-lambda_torsions)*{expr}")
        new_core = mm.CustomTorsionForce(f"lambda_torsions*{expr}")
        for f in (old_core, new_core):
            f.addGlobalParameter("lambda_torsions", 0.0)
            for p in ("periodicity", "phase", "K"):
                f.addPerTorsionParameter(p)
        for system, to_h, core_force, mine in (
            (self.old, self.old_to_hybrid, old_core, 2),
            (self.new, self.new_to_hybrid, new_core, 3),
        ):
            forces = (self.forces_old if system is self.old else self.forces_new).get(
                "PeriodicTorsionForce", [])  # fmt: skip
            for f in forces:
                for k in range(f.getNumTorsions()):
                    *atoms, n, phase, K = f.getTorsionParameters(k)
                    atoms = [int(to_h[a]) for a in atoms]
                    c = self.cls[atoms]
                    if self._changing(atoms):
                        core_force.addTorsion(*atoms, [float(n), _md(phase), _md(K)])
                    elif (c == mine).any() or (mine == 2 and not (c >= 2).any()):
                        # unique atoms' torsions stay on; the environment's from A
                        std.addTorsion(*atoms, int(n), _md(phase), _md(K))
        self._add(std, "hybrid_torsions")
        self._add(old_core, "hybrid_core_torsions_A")
        self._add(new_core, "hybrid_core_torsions_B")

    def _cmap(self):
        """CMAP terms, as the torsions go: one among core atoms (a ligand that is part
        peptide carries the protein's CMAP on its own backbone) moves from A's map to
        B's with lambda_torsions; one that touches a unique atom stays on throughout;
        the environment's are A's.  A core term with the same map at both ends does
        not move at all."""
        mm = self.mm
        std, old_core, new_core = (mm.CMAPTorsionForce() for _ in range(3))
        maps: dict[tuple, dict[tuple, int]] = {}

        def add(force, grid, atoms):
            mine = maps.setdefault(id(force), {})
            if grid not in mine:
                mine[grid] = force.addMap(grid[0], list(grid[1]))
            force.addTorsion(mine[grid], *atoms)

        terms = []
        for forces, to_h in ((self.forces_old, self.old_to_hybrid),
                             (self.forces_new, self.new_to_hybrid)):  # fmt: skip
            mine = {}
            for f in forces.get("CMAPTorsionForce", []):
                grids = []
                for k in range(f.getNumMaps()):
                    size, energy = f.getMapParameters(k)
                    grids.append((int(size), tuple(round(_md(e), 9) for e in energy)))
                for k in range(f.getNumTorsions()):
                    m, *atoms = f.getTorsionParameters(k)
                    atoms = tuple(int(to_h[a]) for a in atoms)
                    if atoms in mine:
                        raise NotImplementedError(f"two CMAP terms for atoms {atoms}")
                    mine[atoms] = grids[m]
            terms.append(mine)
        old, new = terms
        for atoms, grid in old.items():
            c = self.cls[list(atoms)]
            if self._changing(atoms):
                if new.get(atoms) == grid:
                    add(std, grid, atoms)
                else:
                    add(old_core, grid, atoms)
            elif not (c == 3).any():  # the environment's, and unique old atoms'
                add(std, grid, atoms)
        for atoms, grid in new.items():
            c = self.cls[list(atoms)]
            if self._changing(atoms):
                if old.get(atoms) != grid:
                    add(new_core, grid, atoms)
            elif (c == 3).any():
                add(std, grid, atoms)
        self._add(std, "hybrid_cmap")
        parts = [(name, weight, f) for name, weight, f in (
            ("cmapA", "(1-lambda_torsions)", old_core), ("cmapB", "lambda_torsions", new_core))
            if f.getNumTorsions()]  # fmt: skip
        if parts:
            # CMAPTorsionForce has no parameter to scale it by: each end's terms are a
            # collective variable of a force that weighs them
            cv = mm.CustomCVForce(" + ".join(f"{weight}*{name}" for name, weight, _ in parts))
            cv.addGlobalParameter("lambda_torsions", 0.0)
            for name, _, f in parts:
                cv.addCollectiveVariable(name, f)
            cv.setName("hybrid_core_cmap")
            self.h.addForce(cv)

    def _constants(self):
        """boonza's constant energies (cos terms written as constants): A's fade to B's."""
        mm = self.mm
        totals = []
        for forces in (self.forces_old, self.forces_new):
            total = 0.0
            for f in forces.get("CustomExternalForce", []):  # its total in global c
                names = [f.getGlobalParameterName(k) for k in range(f.getNumGlobalParameters())]
                total += f.getGlobalParameterDefaultValue(names.index("c")) * f.getNumParticles()
            totals.append(total)
        if not any(totals):
            return
        f = mm.CustomExternalForce("(1-lambda_torsions)*cA + lambda_torsions*cB")
        f.addGlobalParameter("lambda_torsions", 0.0)
        f.addPerParticleParameter("cA")
        f.addPerParticleParameter("cB")
        f.addParticle(0, [totals[0], totals[1]])
        self._add(f, "hybrid_constant")

    def _add(self, force, name):
        names = ("getNumBonds", "getNumAngles", "getNumTorsions", "getNumParticles")
        counts = [getattr(force, m)() for m in names if hasattr(force, m)]
        if counts and not any(counts):
            return
        force.setName(name)
        self.h.addForce(force)

    # --- nonbonded -------------------------------------------------------------------

    def _check_table(self) -> None:
        """A coarse-grained hybrid needs the merged table, and an all-atom one must
        not be given one; where there is a table, check it against each state's own."""
        shifts = []
        for forces in (self.forces_old, self.forces_new):
            got = forces.get("CustomNonbondedForce", [])
            shifts.append(_table_shift(got[0]) if got else None)
        if shifts[0] is None and shifts[1] is None:
            if self.table is not None:
                raise ValueError("a pair table was given, but neither state's Lennard-Jones "
                                 "comes from one")  # fmt: skip
            return
        if None in shifts:
            raise ValueError("one state's Lennard-Jones comes from a pair table and the "
                             "other's does not")  # fmt: skip
        if shifts[0] != shifts[1]:
            raise ValueError("one state's pair table is shifted to zero at the cutoff and "
                             "the other's is not")  # fmt: skip
        if self.table is None:
            raise ValueError(
                "these systems carry their Lennard-Jones in a pair table of bead types, so "
                "the hybrid needs the table both states' beads index into: pass table = "
                "boonza.fep.cgtable.pair_table(old, new)"
            )
        self.lj_shift = bool(shifts[0])
        for forces, which, index in ((self.forces_old, "A", self.table.old_index),
                                     (self.forces_new, "B", self.table.new_index)):  # fmt: skip
            a, b, types = _own_table(forces["CustomNonbondedForce"][0])
            if len(types) != len(index):
                raise ValueError(f"state {which}'s pair force holds {len(types)} particles "
                                 f"where the table places {len(index)}")  # fmt: skip
            # its own type indices against the merged table's, every pair of the
            # types it actually uses: a table built from the wrong systems, or merged
            # by a name that means something else in one of them, shows up here
            mine = {}
            for own, merged in zip(types.tolist(), index.tolist(), strict=True):
                if mine.setdefault(own, merged) != merged:
                    raise ValueError(f"state {which}'s bead type {own} is two types of the "
                                     "merged table")  # fmt: skip
            own = np.array(sorted(mine), np.int64)
            to = np.array([mine[k] for k in own.tolist()], np.int64)
            for source, got in ((a, self.table.acoef), (b, self.table.bcoef)):
                theirs = source[np.ix_(own, own)]
                ours = got[np.ix_(to, to)]
                bad = ~np.isclose(theirs, ours, rtol=1e-9, atol=1e-12)
                if bad.any():
                    i, j = (int(x[0]) for x in np.nonzero(bad))
                    raise ValueError(
                        f"the merged pair table disagrees with state {which}'s own for bead "
                        f"types {self.table.types[to[i]]!r} and {self.table.types[to[j]]!r}: "
                        f"{ours[i, j]:g} against {theirs[i, j]:g}"
                    )

    def _type_of(self, i: int, which: str) -> int:
        """Bead ``i``'s index into the pair table, in state ``which``.

        A bead only one state has carries that state's type as both indices, so
        every lookup is a real entry of the table and the state the bead does
        not belong to is switched off by its epsilon alone.
        """
        t, c = self.table, self.cls[i]
        if c == 2:  # A's own
            return int(t.old_index[i])
        if c == 3:  # B's own
            return int(t.new_index[self.hybrid_to_new[i]])
        if which == "A":
            return int(t.old_index[i])
        return int(t.new_index[self.core[i] if c == 1 else self.env[i]])

    def _lj_particle(self, i: int, a, b) -> list:
        """The pair force's parameters for particle ``i``: the table's two type
        indices, or A's and B's sigma and epsilon where there is no table.
        ``a`` and ``b`` are its (sigma, epsilon) in each state."""
        uo = 1 if self.cls[i] == 2 else 0
        un = 1 if self.cls[i] == 3 else 0
        if self.table is None:
            return [a[0], a[1], b[0], b[1], uo, un]
        ta, tb = self._type_of(i, "A"), self._type_of(i, "B")
        if self.cls[i] == 0 and ta != tb:
            raise ValueError(
                f"environment particle {i} is bead type {self.table.types[ta]!r} in state A "
                f"and {self.table.types[tb]!r} in state B; the environments must be the same"
            )
        return [float(ta), float(tb), uo, un]

    def _from_table(self, i: int, j: int, which: str) -> tuple[float, float]:
        """The (sigma nm, epsilon kJ/mol) the table gives beads ``i`` and ``j`` in
        state ``which``, for an exception one state has and the other does not."""
        t = self.table
        a = float(t.acoef[self._type_of(i, which), self._type_of(j, which)])
        b = float(t.bcoef[self._type_of(i, which), self._type_of(j, which)])
        if a <= 0 or b <= 0:
            return 1.0, 0.0
        return (a / b) ** (1 / 6), b * b / (4 * a)

    def _nonbonded(self):
        mm = self.mm
        old_nb = self.forces_old["NonbondedForce"][0]
        new_nb = self.forces_new["NonbondedForce"][0]
        tables = [f for forces in (self.forces_old, self.forces_new)
                  for f in forces.get("CustomNonbondedForce", [])]  # fmt: skip
        if any(f.getUseLongRangeCorrection() for f in tables):
            raise ValueError("build the systems without a long-range correction on the pair "
                             "table: a hybrid cannot carry it")  # fmt: skip
        if old_nb.getUseDispersionCorrection() or new_nb.getUseDispersionCorrection():
            # the ligand's Lennard-Jones leaves the NonbondedForce: its long-range
            # correction would no longer count it (openfe turns it off too)
            raise ValueError("build the systems without a dispersion correction: a hybrid "
                             "cannot carry it")  # fmt: skip
        nb = mm.NonbondedForce()
        method = old_nb.getNonbondedMethod()
        nb.setNonbondedMethod(method)
        nb.setCutoffDistance(old_nb.getCutoffDistance())
        nb.setEwaldErrorTolerance(old_nb.getEwaldErrorTolerance())
        nb.setPMEParameters(*old_nb.getPMEParameters())
        nb.setReactionFieldDielectric(old_nb.getReactionFieldDielectric())
        nb.setUseDispersionCorrection(False)
        nb.setUseSwitchingFunction(old_nb.getUseSwitchingFunction())
        nb.setSwitchingDistance(old_nb.getSwitchingDistance())
        for p in ("lambda_electrostatics_core", "lambda_sterics_core",
                  "lambda_electrostatics_delete", "lambda_electrostatics_insert"):  # fmt: skip
            nb.addGlobalParameter(p, 0.0)
        if self.table is not None:  # a coarse-grained force field's pair table
            rc = _md(old_nb.getCutoffDistance())
            expression = (_TABLE_PAIRS_SHIFT.replace("RC", repr(rc)) if self.lj_shift
                          else _TABLE_PAIRS)  # fmt: skip
            lj = mm.CustomNonbondedForce(expression)
            a, b = self.table.flat()
            n_types = self.table.size
            lj.addTabulatedFunction("acoef", mm.Discrete2DFunction(n_types, n_types, a))
            lj.addTabulatedFunction("bcoef", mm.Discrete2DFunction(n_types, n_types, b))
        else:
            lj = mm.CustomNonbondedForce(_PAIRS)
        lj.addGlobalParameter("softcore_alpha", self.alpha)
        for p in ("lambda_sterics_core", "lambda_electrostatics_core", "lambda_sterics_insert",
                  "lambda_sterics_delete"):  # fmt: skip
            lj.addGlobalParameter(p, 0.0)
        if self.table is not None:
            for p in ("tA", "tB", "unique_old", "unique_new"):
                lj.addPerParticleParameter(p)
        else:
            for p in ("sigmaA", "epsilonA", "sigmaB", "epsilonB", "unique_old", "unique_new"):
                lj.addPerParticleParameter(p)
        if method == nb.NoCutoff:
            lj.setNonbondedMethod(lj.NoCutoff)
        elif method == nb.CutoffNonPeriodic:
            lj.setNonbondedMethod(lj.CutoffNonPeriodic)
        else:
            lj.setNonbondedMethod(lj.CutoffPeriodic)
        lj.setCutoffDistance(old_nb.getCutoffDistance())
        lj.setUseSwitchingFunction(old_nb.getUseSwitchingFunction())
        lj.setSwitchingDistance(old_nb.getSwitchingDistance())
        lj.setUseLongRangeCorrection(False)

        def params(force, i):
            q, s, e = force.getParticleParameters(i)
            return _md(q), _md(s), _md(e)

        for i in range(self.n):
            c = self.cls[i]
            if c == 0:
                q, s, e = params(old_nb, i)
                nb.addParticle(q, s, 0.0 if self.table is not None else e)
                lj.addParticle(self._lj_particle(i, (s, e), (s, e)))
            elif c == 1:
                q, s, e = params(old_nb, i)
                q2, s2, e2 = params(new_nb, self.core[i])
                nb.addParticle(q, s, 0.0)
                nb.addParticleParameterOffset("lambda_electrostatics_core", i, q2 - q, 0, 0)
                lj.addParticle(self._lj_particle(i, (s, e), (s2, e2)))
            elif c == 2:
                q, s, e = params(old_nb, i)
                nb.addParticle(q, s, 0.0)
                nb.addParticleParameterOffset("lambda_electrostatics_delete", i, -q, 0, 0)
                lj.addParticle(self._lj_particle(i, (s, e), (s, 0.0)))
            else:
                q, s, e = params(new_nb, self.hybrid_to_new[i])
                nb.addParticle(0.0, s, 0.0)
                nb.addParticleParameterOffset("lambda_electrostatics_insert", i, q, 0, 0)
                lj.addParticle(self._lj_particle(i, (s, 0.0), (s, e)))
            if self.table is not None and e:
                raise ValueError(f"particle {i} carries Lennard-Jones in the NonbondedForce "
                                 "as well as in the pair table; it would be counted "
                                 "twice")  # fmt: skip
        self.nb, self.lj = nb, lj
        self.excluded = set()
        self._exceptions(old_nb, new_nb)
        if self.table is None:
            for g1, g2 in ((self.uo_h, self.core_h), (self.uo_h, self.env_h),
                           (self.un_h, self.core_h), (self.un_h, self.env_h),
                           (self.core_h, self.env_h), (self.core_h, self.core_h),
                           (self.un_h, self.un_h), (self.uo_h, self.uo_h)):  # fmt: skip
                if g1 and g2:
                    lj.addInteractionGroup(g1, g2)
        # with a pair table every pair goes through this force, the environment's
        # own included: their Lennard-Jones is the table's too, and the overrides in
        # it are not what combining a sigma and an epsilon per bead would give.  A
        # pair of two environment beads carries the same type in both states, so it
        # is the same energy at every lambda, as it must be
        self.h.addForce(nb)
        nb.setName("hybrid_nonbonded")
        lj.setName("hybrid_sterics")
        self.h.addForce(lj)
        if self.pairs.getNumBonds():
            self.pairs.setName("hybrid_exceptions")
            self.h.addForce(self.pairs)

    def _exclude(self, i, j, q, s, e):
        key = (min(i, j), max(i, j))
        if key in self.excluded:
            raise ValueError(f"atoms {key} get two exceptions")
        self.excluded.add(key)
        self.lj.addExclusion(i, j)
        return self.nb.addException(i, j, q, s, e)

    def _exceptions(self, old_nb, new_nb):
        mm = self.mm
        pairs = mm.CustomBondForce(_EXCEPTIONS)
        pairs.addGlobalParameter("softcore_alpha", self.alpha)
        for p in ("lambda_electrostatics_insert", "lambda_electrostatics_delete",
                  "lambda_sterics_insert", "lambda_sterics_delete"):  # fmt: skip
            pairs.addGlobalParameter(p, 0.0)
        for p in ("chargeProd", "sigmaA", "epsilonA", "sigmaB", "epsilonB", "unique_old",
                  "unique_new"):  # fmt: skip
            pairs.addPerBondParameter(p)
        self.pairs = pairs

        def exceptions(force, to_h):
            out = {}
            for k in range(force.getNumExceptions()):
                i, j, q, s, e = force.getExceptionParameters(k)
                a, b = int(to_h[i]), int(to_h[j])
                out[min(a, b), max(a, b)] = (_md(q), _md(s), _md(e))
            return out

        old_ex = exceptions(old_nb, self.old_to_hybrid)
        new_ex = exceptions(new_nb, self.new_to_hybrid)

        def mixed(force, i, j):
            """What a pair of particles that no exception names interacts by: the
            combining rule, or the pair table where the force field keeps one."""
            qi, si, ei = (_md(x) for x in force.getParticleParameters(i))
            qj, sj, ej = (_md(x) for x in force.getParticleParameters(j))
            if self.table is None:
                return qi * qj, 0.5 * (si + sj), float(np.sqrt(ei * ej))
            which = "B" if force is new_nb else "A"
            to_h = self.new_to_hybrid if which == "B" else self.old_to_hybrid
            s_, e_ = self._from_table(int(to_h[i]), int(to_h[j]), which)
            return qi * qj, s_, e_

        for (a, b), (q, s, e) in old_ex.items():
            c = {int(self.cls[a]), int(self.cls[b])}
            if c == {0}:
                self._exclude(a, b, q, s, e)
            elif 2 in c:  # off in the NonbondedForce; softened in the pair force
                self._exclude(a, b, 0.0, s, 0.0)
                if q or e:
                    pairs.addBond(a, b, [q, s, e, s, 0.0, 1, 0])
            else:  # core (with core or environment): A's to B's
                na, nb_ = self.hybrid_to_new[a], self.hybrid_to_new[b]
                q2, s2, e2 = new_ex.get((min(a, b), max(a, b))) or mixed(new_nb, na, nb_)
                k = self._exclude(a, b, q, s, e)
                self.nb.addExceptionParameterOffset("lambda_electrostatics_core", k, q2 - q, 0, 0)
                self.nb.addExceptionParameterOffset("lambda_sterics_core", k, 0, s2 - s, e2 - e)
        for (a, b), (q, s, e) in new_ex.items():
            c = {int(self.cls[a]), int(self.cls[b])}
            if 3 in c:
                self._exclude(a, b, 0.0, s, 0.0)
                if q or e:
                    pairs.addBond(a, b, [q, s, 0.0, s, e, 0, 1])
            elif (min(a, b), max(a, b)) in old_ex:
                continue
            elif c == {0}:
                raise ValueError(f"atoms {a} and {b} of the environment are an exception in B "
                                 "but not in A: the environments must be the same")  # fmt: skip
            else:  # a core pair B excepts and A does not
                q1, s1, e1 = mixed(old_nb, a, b)
                k = self._exclude(a, b, q1, s1, e1)
                self.nb.addExceptionParameterOffset("lambda_electrostatics_core", k, q - q1, 0, 0)
                self.nb.addExceptionParameterOffset("lambda_sterics_core", k, 0, s - s1, e - e1)
        # A's and B's own atoms never meet
        for a, b in itertools.product(self.uo_h, self.un_h):
            self._exclude(a, b, 0.0, 1.0, 0.0)
