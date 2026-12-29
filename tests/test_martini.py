"""Martini in OpenMM: the terms GROMACS gives it, checked against GROMACS's own numbers.

The reference energies below were computed with GROMACS 2024.6, so these tests pin
boonza to GROMACS without needing it installed.
"""

import math

import numpy as np
import pytest

import boonza
from boonza.io.gromacs import load_top

mm = pytest.importorskip("openmm")
unit = pytest.importorskip("openmm.unit")

F = 138.935458  # kJ nm / (mol e^2)
MARTINI = {
    "nonbonded_method": "CutoffPeriodic",
    "cutoff": 11.0,
    "dispersion_correction": False,
    "epsilon_r": 15.0,
    "epsilon_rf": 0.0,
    "lj_shift": True,
}


def _gro(*beads):
    """A .gro with one bead per (resname, name, x, y) in nm, in a 5 nm box."""
    rows = [
        f"{1:5d}{r:<5s}{n:>5s}{k + 1:5d}{x:8.3f}{y:8.3f}{0:8.3f}"
        for k, (r, n, x, y) in enumerate(beads)
    ]
    return "t\n{}\n{}\n   5.00000   5.00000   5.00000\n".format(len(beads), "\n".join(rows))


def _load(tmp_path, top, gro):
    (tmp_path / "t.top").write_text(top, encoding="utf-8")
    (tmp_path / "t.gro").write_text(gro, encoding="utf-8")
    return load_top(tmp_path / "t.top", tmp_path / "t.gro")


def _energies(s, **kw):
    """Energy of every force, by name, in kJ/mol on the Reference platform."""
    _top, system, pos = boonza.to_openmm(s, **kw)
    for k, f in enumerate(system.getForces()):
        f.setForceGroup(k)
    platform = mm.Platform.getPlatformByName("Reference")
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), platform)
    ctx.setPeriodicBoxVectors(*system.getDefaultPeriodicBoxVectors())
    ctx.setPositions(pos)
    out = {}
    for k, f in enumerate(system.getForces()):
        e = ctx.getState(getEnergy=True, groups={k}).getPotentialEnergy()
        out[f.getName()] = out.get(f.getName(), 0.0) + e.value_in_unit(unit.kilojoule_per_mole)
    return out, system, ctx


def _coulomb(e):
    return sum(v for k, v in e.items() if k.startswith("nonbonded") and k != "nonbonded_vdw")


TWO_CHARGES = """[ defaults ]
1 2
[ atomtypes ]
Q  72.0 0.0 A 0.0 0.0
[ moleculetype ]
ION 1
[ atoms ]
1 Q 1 ION Q 1  1.0
[ moleculetype ]
CNT 1
[ atoms ]
1 Q 1 CNT Q 1 -1.0
[ system ]
two charges
[ molecules ]
ION 1
CNT 1
"""


def _pair(r):
    return _gro(("ION", "Q", 0.0, 0.0), ("CNT", "Q", r, 0.0))


@pytest.mark.parametrize(
    ("r", "gromacs"),
    [(0.47, -20.475773), (0.80, -13.804800), (1.00, -12.741800), (1.09, -12.631500)],
)
def test_the_reaction_field_is_gromacss(tmp_path, r, gromacs):
    """epsilon_rf = 0 is infinity, and with GROMACS's self and exclusion terms the
    energy is GROMACS's -- which is why it does not reach zero at the cutoff."""
    e, _, _ = _energies(_load(tmp_path, TWO_CHARGES, _pair(r)), **MARTINI)
    assert _coulomb(e) == pytest.approx(gromacs, abs=1e-3)


def test_the_reaction_field_is_not_a_plain_cutoff(tmp_path):
    """The difference that matters for dynamics: the force reaches zero at the cutoff."""
    _, _, ctx = _energies(_load(tmp_path, TWO_CHARGES, _pair(1.099)), **MARTINI)
    forces = ctx.getState(getForces=True).getForces(asNumpy=True)
    near_cutoff = np.linalg.norm(forces.value_in_unit(unit.kilojoule_per_mole / unit.nanometer)[1])
    plain = F / 15 / 1.099**2  # what a cutoff would still be pushing with
    assert near_cutoff < 0.01 * plain


@pytest.mark.parametrize(("r", "gromacs"), [(0.47, -19.707157), (1.00, -9.262364)])
def test_epsilon_rf_equal_to_epsilon_r_is_the_cutoff(tmp_path, r, gromacs):
    """The one setting that really is a plain cutoff, in GROMACS as here."""
    e, _, _ = _energies(_load(tmp_path, TWO_CHARGES, _pair(r)), **{**MARTINI, "epsilon_rf": 15.0})
    assert _coulomb(e) == pytest.approx(gromacs, abs=1e-3)
    assert gromacs == pytest.approx(-F / 15 / r, abs=1e-3)


LJ_PAIR = """[ defaults ]
1 2
[ atomtypes ]
C 72.0 0.0 A 0.0 0.0
[ nonbond_params ]
C C 1 0.47 3.5
[ moleculetype ]
B 1
[ atoms ]
1 C 1 B C 1 0.0
[ system ]
two beads
[ molecules ]
B 2
"""


def test_lj_is_shifted_to_zero_at_the_cutoff(tmp_path):
    def lj(r):
        return 4 * 3.5 * ((0.47 / r) ** 12 - (0.47 / r) ** 6)

    def boonza_lj(r, shift):
        gro = _gro(("B", "C", 0.0, 0.0), ("B", "C", r, 0.0))
        e, _, _ = _energies(_load(tmp_path, LJ_PAIR, gro), **{**MARTINI, "lj_shift": shift})
        return e["nonbonded_vdw"]

    assert boonza_lj(0.6, False) == pytest.approx(lj(0.6), abs=1e-5)
    assert boonza_lj(0.6, True) == pytest.approx(lj(0.6) - lj(1.1), abs=1e-5)
    assert abs(boonza_lj(1.099, True)) < 0.01 * abs(lj(1.1))  # almost nothing left at 1.099


ANGLES = """[ defaults ]
1 2
[ atomtypes ]
C 72.0 0.0 A 0.0 0.0
[ moleculetype ]
A 1
[ atoms ]
1 C 1 A B1 1 0.0
2 C 1 A B2 1 0.0
3 C 1 A B3 1 0.0
[ angles ]
1 2 3 {funct} 120.0 25.0
[ system ]
angle
[ molecules ]
A 1
"""


def _bent(deg):
    """Three beads 0.3 nm apart at the given angle, and the angle the .gro keeps."""
    th = math.radians(deg)
    x, y = round(0.3 * math.cos(th), 3), round(0.3 * math.sin(th), 3)
    gro = _gro(("A", "B1", 0.3, 0.0), ("A", "B2", 0.0, 0.0), ("A", "B3", x, y))
    return gro, math.atan2(y, x)


def _cosine(th):
    return 0.5 * 25 * (math.cos(th) - math.cos(math.radians(120))) ** 2


@pytest.mark.parametrize(
    ("funct", "table", "form"),
    [
        (2, "angle_cosine_harm", _cosine),
        (10, "angle_restricted", lambda th: _cosine(th) / math.sin(th) ** 2),
    ],
)
def test_martini_angles(tmp_path, funct, table, form):
    """GROMACS's cosine angles (type 2) and restricted bending (type 10)."""
    gro, theta = _bent(95.0)
    s = _load(tmp_path, ANGLES.format(funct=funct), gro)
    assert len(s.tables[table]) == 1
    e, _, _ = _energies(s, **MARTINI)
    assert e[table] == pytest.approx(form(theta), rel=1e-5)


def test_a_quartic_angle(tmp_path):
    """GROMACS's type 6, a polynomial in theta - theta0 to the fourth power: the Martini 3
    lipidome's angle at the hydroxyl of 3,3'-BMP, a double well with these numbers."""
    top = ANGLES.replace("{funct} 120.0 25.0", "6 130.0 1.5 0.0 -4.0 0.0 0.5")
    for deg in (95.0, 130.0, 170.0):
        gro, theta = _bent(deg)
        s = _load(tmp_path, top, gro)
        assert len(s.tables["angle_quartic"]) == 1
        d = theta - math.radians(130.0)
        e, _, _ = _energies(s, **MARTINI)
        assert e["angle_quartic"] == pytest.approx(1.5 - 4.0 * d**2 + 0.5 * d**4, abs=1e-4)


@pytest.mark.slow
def test_the_lipidomes_bmp_with_its_quartic_angle_is_built(tmp_path):
    from boonza.martini import LIPIDOME_LIPIDS, bilayer, parameters

    m = bilayer(parameters(*LIPIDOME_LIPIDS), {"POPC": 3, "DO3B": 1}, size=40.0)
    s = m.system()
    n = m.membrane["leaflets"][0]["lipids"]["DO3B"] + m.membrane["leaflets"][1]["lipids"]["DO3B"]
    assert len(s.tables["angle_quartic"]) == 2 * n  # one at each of its two hydroxyls


def test_restricted_bending_resists_straightening(tmp_path):
    """Why Martini uses it: the energy grows without bound toward 180 degrees."""

    def energy(deg):
        gro, _ = _bent(deg)
        e, _, _ = _energies(_load(tmp_path, ANGLES.format(funct=10), gro), **MARTINI)
        return e["angle_restricted"]

    assert energy(175) > 10 * energy(150) > 0


VSITE = """[ defaults ]
1 2
[ atomtypes ]
C 36.0 0.0 A 0.0 0.0
V 0.0 0.0 A 0.0 0.0
[ moleculetype ]
R 1
[ atoms ]
1 C 1 R A 1 0.0 36.0
2 C 1 R B 1 0.0 72.0
3 C 1 R C 1 0.0 36.0
4 C 1 R D 1 0.0 36.0
5 V 1 R S 1 0.0 0.0
[ virtual_sitesn ]
5 {funct} {parents}
[ system ]
ring
[ molecules ]
R 1
"""
RING = np.array([[0.0, 0.0], [0.4, 0.0], [0.4, 0.3], [0.0, 0.3]])


@pytest.mark.parametrize(
    ("funct", "parents", "weights"),
    [
        (1, "1 2 3 4", [1, 1, 1, 1]),  # centre of geometry
        (2, "1 2 3 4", [36, 72, 36, 36]),  # centre of mass
        (3, "1 1.0 2 3.0 3 0.0 4 0.0", [1, 3, 0, 0]),  # explicit weights
    ],
)
def test_virtual_sites_from_any_number_of_atoms(tmp_path, funct, parents, weights):
    beads = [("R", n, x, y) for n, (x, y) in zip("ABCD", RING, strict=True)]
    gro = _gro(*beads, ("R", "S", 0.0, 0.0))
    s = _load(tmp_path, VSITE.format(funct=funct, parents=parents), gro)
    assert len(s.tables["virtual_lc4"]) == 1
    _, system, ctx = _energies(s, nonbonded_method="CutoffPeriodic", cutoff=11.0)
    assert system.isVirtualSite(4)
    ctx.computeVirtualSites()
    site = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    w = np.array(weights, float)
    assert site[4][:2] == pytest.approx((RING * w[:, None]).sum(0) / w.sum(), abs=1e-6)


def test_a_site_that_lands_on_one_parent_is_excluded_from_it(tmp_path):
    """A weighted average whose weights collapse puts the site on that parent,
    where a nonbonded term between the two would divide by zero: OpenMM's
    Lennard-Jones is 1/0 at r = 0 and the energy comes back NaN.

    GROMACS's kernels step around the singularity and the topology excludes
    nothing, so boonza excludes the pair on the way into OpenMM, where it is
    worth nothing anyway.  A Go model's sites are the reason this matters --
    every one of them sits on its backbone bead -- but the reading is from the
    weights, so any site that collapses is caught.
    """
    beads = [("R", n, x, y) for n, (x, y) in zip("ABCD", RING, strict=True)]
    gro = _gro(*beads, ("R", "S", 0.0, 0.0))
    top = VSITE.format(funct=3, parents="1 1.0 2 0.0 3 0.0 4 0.0")
    s = _load(tmp_path, top, gro)
    e, system, ctx = _energies(s, nonbonded_method="CutoffPeriodic", cutoff=11.0)
    assert np.isfinite(sum(e.values()))  # and not NaN, which is what the exclusion is for
    ctx.computeVirtualSites()
    x = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    assert x[4] == pytest.approx(x[0], abs=1e-9)  # the site is on bead A
    force = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    n = force.getNumExceptions()
    pairs = {tuple(sorted(force.getExceptionParameters(k)[:2])) for k in range(n)}
    assert (0, 4) in pairs


def test_a_force_on_a_coincident_site_lands_on_its_parent(tmp_path):
    """A site sitting on its one parent carries what acts on it straight
    through: OpenMM builds it as a two-particle average over that parent twice,
    so its position is the parent's and the whole of the force lands there.

    That is what makes a Go model work at all -- every well acts between sites,
    and what it pulls on is the backbone beads they stand for.
    """
    beads = [("R", n, x, y) for n, (x, y) in zip("ABCD", RING, strict=True)]
    gro = _gro(*beads, ("R", "S", 0.0, 0.0))

    def pulled(partner):
        """Forces with bead A bonded to ``partner`` (the site, or bead B itself)."""
        top = VSITE.format(funct=1, parents="2")  # the site sits on bead B
        top = top.replace("[ system ]", f"[ bonds ]\n1 {partner} 1 0.50 1000\n[ system ]")
        s = _load(tmp_path, top, gro)
        assert len(s.tables["virtual_lc1"]) == 1
        _top, system, pos = boonza.to_openmm(s, nonbonded_method="CutoffPeriodic", cutoff=11.0)
        ctx = mm.Context(system, mm.VerletIntegrator(0.001),
                         mm.Platform.getPlatformByName("Reference"))  # fmt: skip
        ctx.setPeriodicBoxVectors(*system.getDefaultPeriodicBoxVectors())
        ctx.setPositions(pos)
        ctx.computeVirtualSites()
        state = ctx.getState(getForces=True, getEnergy=True)
        per_nm = unit.kilojoule_per_mole / unit.nanometer
        return (state.getForces(asNumpy=True).value_in_unit(per_nm),
                state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))  # fmt: skip

    through_site, e_site = pulled(5)
    direct, e_direct = pulled(2)
    assert e_site == pytest.approx(e_direct, abs=1e-9)
    assert through_site[:4] == pytest.approx(direct[:4], abs=1e-6)
    # beads A and B are 0.4 nm apart and the bond wants 0.5, so it pushes them
    # apart with k |r - r0| = 1000 * 0.1, and B is the one the site stands for
    assert through_site[1] == pytest.approx([100.0, 0.0, 0.0], abs=1e-6)


def test_a_coincident_site_that_would_interact_is_an_error(tmp_path):
    """Excluding the pair is only the same physics while it is worth nothing.
    A site with a Lennard-Jones of its own sitting on an atom is a topology
    GROMACS could not run either, so it is an error and not a finite number
    nobody can check."""
    beads = [("R", n, x, y) for n, (x, y) in zip("ABCD", RING, strict=True)]
    gro = _gro(*beads, ("R", "S", 0.0, 0.0))
    # both ends of the pair need a Lennard-Jones for it to be worth anything
    top = (VSITE.replace("V 0.0 0.0 A 0.0 0.0", "V 0.0 0.0 A 0.30 1.50")
                .replace("C 36.0 0.0 A 0.0 0.0", "C 36.0 0.0 A 0.30 1.50"))  # fmt: skip
    s = _load(tmp_path, top.format(funct=3, parents="1 1.0 2 0.0 3 0.0 4 0.0"), gro)
    with pytest.raises(NotImplementedError, match="sits on atom"):
        boonza.to_openmm(s, nonbonded_method="CutoffPeriodic", cutoff=11.0)


CONSTRAINED = """[ defaults ]
1 2
[ atomtypes ]
C 72.0 0.0 A 0.0 0.0
[ constrainttypes ]
C C 1 0.30
[ moleculetype ]
M 1
[ atoms ]
1 C 1 M A 1 0.0
2 C 1 M B 1 0.0
3 C 1 M C 1 0.0
[ constraints ]
1 2 1 0.25
2 3 1
[ system ]
t
[ molecules ]
M 1
"""


def test_constraints_are_kept_as_constraints(tmp_path):
    """They used to be read only as connectivity, which left the beads bonded in the
    topology and held by nothing; a length missing from the line comes from
    [ constrainttypes ]."""
    gro = _gro(("M", "A", 0.0, 0.0), ("M", "B", 0.25, 0.0), ("M", "C", 0.55, 0.0))
    s = _load(tmp_path, CONSTRAINED, gro)
    assert sorted(np.asarray(s.tables["constraint_ah1"].params["r1"])) == pytest.approx([2.5, 3.0])
    _, system, _ = _energies(s, nonbonded_method="CutoffPeriodic", cutoff=11.0)
    assert system.getNumConstraints() == 2


def test_what_the_options_refuse(tmp_path):
    s = _load(tmp_path, TWO_CHARGES, _pair(0.5))
    with pytest.raises(ValueError, match="epsilon_rf"):
        boonza.to_openmm(s, nonbonded_method="NoCutoff", epsilon_rf=0.0)


RIGID = """[ defaults ]
1 2
[ atomtypes ]
C 72.0 0.0 A 0.0 0.0
V 0.0 0.0 A 0.0 0.0
P 72.0 0.0 A 0.0 0.0
[ nonbond_params ]
C C 1 0.47 0.5
C V 1 0.47 0.5
V V 1 0.47 0.5
C P 1 0.47 0.5
V P 1 0.40 4.0
P P 1 0.47 0.5
[ moleculetype ]
RIG 1
[ atoms ]
1 C 1 RIG A 1 0.0 72.0
2 C 1 RIG B 2 0.0 72.0
3 C 1 RIG D 3 0.0 72.0
4 V 1 RIG O 4 0.5 0.0
5 V 1 RIG T 5 0.0 0.0
6 V 1 RIG L 6 -0.5 0.0
[ constraints ]
1 2 1 0.40
1 3 1 0.45
2 3 1 0.35
[ virtual_sites3 ]
4 1 2 3 4 0.6 0.3 1.8
5 1 2 3 1 0.3 0.3
[ virtual_sites2 ]
6 2 3 1 0.3
[ exclusions ]
1 2 3 4 5 6
2 3 4 5 6
3 4 5 6
4 5 6
5 6
[ moleculetype ]
PRB 1
[ atoms ]
1 P 1 PRB P 1 0.0
[ system ]
vsites
[ molecules ]
RIG 1
PRB 3
"""
RIGID_GRO = """vsites
9
    1RIG      A    1   2.000   2.000   2.000
    1RIG      B    2   2.400   2.000   2.000
    1RIG      D    3   2.150   2.417   2.000
    1RIG      O    4   0.000   0.000   0.000
    1RIG      T    5   0.000   0.000   0.000
    1RIG      L    6   0.000   0.000   0.000
    2PRB      P    7   2.285   2.125   2.750
    3PRB      P    8   2.165   2.125   1.550
    4PRB      P    9   2.800   2.125   2.000
   5.00000   5.00000   5.00000
"""


def test_virtual_sites_as_gromacs_builds_them(tmp_path):
    """virtual_sites3 (3 and 3out, as Martini 3's cholesterol uses) and
    virtual_sites2, placed by OpenMM from their parents: the energy is
    GROMACS's with the sites it builds (a 0-step md run, not -rerun, which
    takes sites as given).  The charged sites are excluded from each other,
    so the reaction field's exclusion term counts too."""
    s = _load(tmp_path, RIGID, RIGID_GRO)
    assert {t for t in s.table_names if t.startswith("virtual")} == {
        "virtual_lc2", "virtual_lc3", "virtual_out3"}  # fmt: skip
    _, system, ctx = _energies(s, **MARTINI)
    ctx.computeVirtualSites()
    energy = (
        ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    )
    assert energy == pytest.approx(-16.233511, abs=2e-4)  # GROMACS 2024.6
    x = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    a, b, c = x[0], x[1], x[2]
    assert x[3] == pytest.approx(a + 0.6 * (b - a) + 0.3 * (c - a) + 1.8 * np.cross(b - a, c - a))
    assert x[4] == pytest.approx(a + 0.3 * (b - a) + 0.3 * (c - a))
    assert x[5] == pytest.approx(0.7 * b + 0.3 * c)


def test_martini_2_lipids_against_gromacs(tmp_path):
    """The Martini 2 files boonza carries, on a bilayer of 128 DPPC (1536 beads).

    GROMACS 2024.6 rereads the same minimized .gro under the same reaction
    field and shifted Lennard-Jones: bond 421.644, G96 angle 435.416,
    LJ (SR) -28536.0, Coulomb (SR) -1081.11, potential -28760.1 kJ/mol.
    GROMACS reports one Coulomb number, so the three reaction-field tables are
    summed to meet it.
    """
    import gzip
    from pathlib import Path

    from boonza.martini import parameters

    data = Path(__file__).parent / "data" / "martini" / "DPPC_bilayer"
    gro = tmp_path / "min.gro"
    gro.write_bytes(gzip.decompress((data / "min.gro.gz").read_bytes()))
    files = parameters("martini_v2.2.itp", "martini_v2.0_lipids_all_201506.itp")
    top = tmp_path / "topol.top"
    top.write_text(
        "".join(f'#include "{p}"\n' for p in files)
        + "\n[ system ]\nDPPC bilayer\n\n[ molecules ]\nDPPC 64\nDPPC 64\n",
        encoding="utf-8",
    )

    s = boonza.load(top, coordinates=gro)
    assert s.natoms == 1536
    e = {k: v * 4.184 for k, v in boonza.openmm_energies(s, **MARTINI).items()}
    assert e["stretch_harm"] == pytest.approx(421.644, abs=0.01)
    assert e["angle_cosine_harm"] == pytest.approx(435.416, abs=0.01)
    assert e["nonbonded_vdw"] == pytest.approx(-28536.0, abs=0.1)
    coulomb = e["nonbonded"] + e["nonbonded_rf_exclusions"] + e["nonbonded_rf_self"]
    assert coulomb == pytest.approx(-1081.11, abs=0.01)
    assert e["total"] == pytest.approx(-28760.1, abs=0.1)


def test_martini_2_membrane_and_solvent_against_gromacs(tmp_path):
    """A bilayer boonza built and solvated as Martini 2, against GROMACS 2024.6.

    128 DPPC, 1177 waters and 26 ions (2739 beads), minimized by GROMACS and
    made whole: bond 747.725, G96 angle 571.457, LJ (SR) -67642.2,
    Coulomb (SR) -960.358, potential -67283.4 kJ/mol.  Water and ions are
    Martini 2's own (P4, Qd, Qa), which is what this pins: the same build
    under Martini 3 bead types would not reach these numbers.
    """
    import gzip
    from pathlib import Path

    from boonza.martini import IONS_FOR, LIPIDS_FOR, NONBONDED_FOR, parameters

    data = Path(__file__).parent / "data" / "martini" / "DPPC_bilayer_m2"
    gro = tmp_path / "min.gro"
    gro.write_bytes(gzip.decompress((data / "min.gro.gz").read_bytes()))
    files = parameters(NONBONDED_FOR[2], *LIPIDS_FOR[2], IONS_FOR[2])
    top = tmp_path / "topol.top"
    top.write_text(
        "".join(f'#include "{p}"\n' for p in files)
        + "\n[ system ]\nMartini system\n\n[ molecules ]\n"
        + "DPPC 64\nDPPC 64\nW 1177\nNA 13\nCL 13\n",
        encoding="utf-8",
    )

    s = boonza.load(top, coordinates=gro)
    assert s.natoms == 2739
    e = {k: v * 4.184 for k, v in boonza.openmm_energies(s, **MARTINI).items()}
    assert e["stretch_harm"] == pytest.approx(747.725, abs=0.01)
    assert e["angle_cosine_harm"] == pytest.approx(571.457, abs=0.01)
    assert e["nonbonded_vdw"] == pytest.approx(-67642.2, abs=0.1)
    coulomb = e["nonbonded"] + e["nonbonded_rf_exclusions"] + e["nonbonded_rf_self"]
    assert coulomb == pytest.approx(-960.358, abs=0.01)
    assert e["total"] == pytest.approx(-67283.4, abs=0.1)


@pytest.mark.slow
def test_every_lipid_of_the_lipidome_has_a_force_field_boonza_reads(tmp_path):
    """One of each in one topology: no bond, angle or dihedral type among some 690
    lipids that boonza has no table for (3,3'-BMP's quartic angle was one)."""
    from boonza.martini import LIPIDOME_LIPIDS, NONBONDED, lipid_templates, parameters

    files = parameters(*LIPIDOME_LIPIDS)
    names = list(lipid_templates(files))
    top = tmp_path / "all.top"
    top.write_text(
        "".join(f'#include "{f}"\n' for f in [*parameters(NONBONDED), *files])
        + "[ system ]\nall\n[ molecules ]\n"
        + "".join(f"{n} 1\n" for n in names),
        encoding="utf-8",
    )
    s = load_top(top)
    assert len(names) > 600 and s.natoms > 8000 and "angle_quartic" in s.tables


@pytest.mark.slow
def test_lysops_is_one_arm_of_bmp_under_the_head_of_ps():
    """boonza's own 18:1 lysoPS (OPS): no term of its own but the names of the
    lipidome's, the glycerol and tail of 3,3'-BMP and the head of DOPS."""
    from boonza.martini import LIPIDOME_LIPIDS, LYSOLIPIDS, bilayer, lipid_templates, parameters

    assert LIPIDOME_LIPIDS[-1] == LYSOLIPIDS
    text = parameters(LYSOLIPIDS)[0].read_text(encoding="utf-8")
    assert "NOT part of any Martini release" in text and "validated" in text
    t = lipid_templates(parameters(*LIPIDOME_LIPIDS), {"OPS", "DOPS", "DO3B"})
    ops, dops, bmp = t["OPS"], t["DOPS"], t["DO3B"]
    assert ops.names == ["CNO", "PO4", "OH1", "GL1", "C1A", "D2A", "C3A", "C4A"]
    assert ops.charge == dops.charge == -1 and ops.types[:2] == dops.types[:2]
    assert ops.types[2:] == bmp.types[1:7] and len(ops.bonds) == 7  # one chain
    m = bilayer(parameters(*LIPIDOME_LIPIDS), {"POPC": 9, "OPS": 1}, size=50.0)
    s = m.system()
    n = sum(leaf["lipids"]["OPS"] for leaf in m.membrane["leaflets"])
    assert n > 0 and len(s.tables["angle_quartic"]) == n
    assert float(np.asarray(s.atoms["charge"]).sum()) == pytest.approx(0, abs=1e-6)


def test_spacing_shares_a_curved_membrane_between_its_leaflets():
    """spacing, as gm.vesicle and gm.tube take it: the leaflets' middles that far apart,
    the lipids' length by default.  plan does the builders' arithmetic, so it shows it."""
    from boonza import martini as mt

    files = mt.lipid_files(3)
    for shape in ("vesicle", "tube"):
        plain = [x["number"] for x in mt.plan(files, shape, {"POPC": 1}, radius=100.0)["leaflets"]]
        wide = [x["number"] for x in mt.plan(files, shape, {"POPC": 1}, radius=100.0,
                                             spacing=60.0)["leaflets"]]  # fmt: skip
        assert wide[0] > plain[0] and wide[1] < plain[1], shape
    with pytest.raises(ValueError, match="flat membrane"):
        mt.membrane(files, "bilayer", {"POPC": 1}, spacing=30.0)


@pytest.mark.slow
@pytest.mark.parametrize("version", [2, 3])
def test_both_tails_of_a_lipid_end_at_the_midplane(version):
    """POPC's second tail hangs from a bead a level above the first one's and has as
    many beads, so laid out a level at a time it ended 3.3 Å short: half the tail ends
    of each leaflet stood off the midplane, a gap to see between the leaflets."""
    import sys

    from boonza import martini as mt

    core = sys.modules["boonza.martini.membrane"].CORE
    assert core == 2.0
    m = mt.bilayer(mt.lipid_files(version), {"POPC": 1}, size=50.0, martini=version)
    s = m.system()
    z = np.asarray(s.positions)[:, 2] - m.cell[2, 2] / 2
    names = np.asarray(s.atoms["name"])
    for tail in ("C4A", "C4B"):
        ends = z[names == tail]
        assert np.allclose(np.abs(ends), core, atol=0.6), tail


def test_where_lipids_go_is_no_force_fields():
    """The lattice, the lipids moved aside, a protein's area in a leaflet and the
    copies' distance are in boonza.membrane, which imports nothing of a model: Martini's
    builder brings its templates, water and lengths to it, as another model's will."""
    import sys
    from pathlib import Path

    import boonza.membrane as neutral
    from boonza import martini  # noqa: F401

    src = Path(neutral.__file__).read_text(encoding="utf-8")
    assert "martini" not in src.split('"""')[2] and "sirah" not in src
    built = sys.modules["boonza.martini.membrane"]
    assert built._lay is neutral.lay and built._areas is neutral.areas
    assert built.Lipid is neutral.Lipid and built.SHAPES == neutral.SHAPES
    # a model's lengths are arguments, a Martini bead's the defaults
    lipid = neutral.Lipid("X", ["A", "B"], np.array([[0.0, 0, 0], [0, 0, 4.0]]), 0.0)
    sites = np.array([[5.0, 5.0, 20.0]])
    leaves = [(sites, np.array([[0.0, 0, 1.0]]), {"X": 1})]
    cell = np.diag([10.0, 10.0, 40.0])
    for core in (2.0, 0.5):
        (leaf,) = neutral.lay({"X": lipid}, leaves, np.zeros((0, 3)), cell, 8.0, 3.0,
                              np.random.default_rng(0), core=core)  # fmt: skip
        assert leaf[0][1][:, 2].min() == pytest.approx(20.0 + core)


@pytest.mark.slow
def test_the_saturated_lysops_has_the_palmitoyl_tail_of_dpps():
    """PPS, 16:0 lysoPS: OPS with the tail the lipidome gives a 16-carbon chain -- a
    small bead and three regular ones, saturated, with DPPS's own bonds and angles."""
    from boonza.martini import LIPIDOME_LIPIDS, bilayer, lipid_files, lipid_templates, parameters

    files = parameters(*LIPIDOME_LIPIDS)
    t = lipid_templates(files, {"PPS", "OPS", "DPPS"})
    pps, ops, dpps = t["PPS"], t["OPS"], t["DPPS"]
    assert pps.names == ["CNO", "PO4", "OH1", "GL1", "C1A", "C2A", "C3A", "C4A"]
    assert pps.types[:4] == ops.types[:4]  # the head and the glycerol are OPS's
    assert pps.types[4:] == dpps.types[4:8] == ["SC1", "C1", "C1", "C1"]  # the tail is DPPS's
    assert pps.charge == -1 and len(pps.bonds) == 7
    text = parameters("boonza_martini3_lysolipids.itp")[0].read_text(encoding="utf-8")
    mine = text[text.index("  PPS           1") :]
    for term in ("b_GL_SC1_glyc", "b_SC1_C1_mid", "b_C1_C1_mid", "b_C1_C1_end",
                 "a_GL_C1_C1_glyc", "a_C1_C1_C1_def"):  # fmt: skip
        assert term in mine
    assert "C4h" not in mine and "D2A" not in mine  # no double bond in it
    m = bilayer(files, {"POPC": 9, "PPS": 1}, size=50.0)
    s = m.system()
    n = sum(leaf["lipids"]["PPS"] for leaf in m.membrane["leaflets"])
    assert n > 0 and float(np.asarray(s.atoms["charge"]).sum()) == pytest.approx(0, abs=1e-6)
    # it is the lipidome's: the 2021 lipids have no parameters by those names
    assert "PPS" not in lipid_templates(lipid_files("martini3"))
