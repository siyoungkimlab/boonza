"""boonza md: settings, restraints, the detachment monitor, and short simulations."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from test_gaff import AMBERHOME, _mapped, needs_amber

import boonza
from boonza.md import config, monitor, restraints
from boonza.md.config import parse_arguments
from boonza.md.prepare import build_system, components
from boonza.md.run import RunPaths, run_workflow

DIPEPTIDE = (
    "[CH3:1][C:2](=[O:3])[NH:4][C@@H:5]([CH3:6])[C:7](=[O:8])[NH:9][CH3:10]",
    ["ACE 1 CH3", "ACE 1 C", "ACE 1 O", "ALA 2 N", "ALA 2 CA", "ALA 2 CB", "ALA 2 C",
     "ALA 2 O", "NME 3 N", "NME 3 CH3"],
)  # fmt: skip
SHORT = ["--padding-nm", "0.8", "--platform", "CPU", "--equilibration-ns", "0.001",
         "--equilibration-report-interval-ns", "0.001", "--production-ns", "0.002",
         "--production-report-interval-ns", "0.001", "--checkpoint-interval-ns", "0.001",
         "--performance-interval-ns", "0.001"]  # fmt: skip

DATA_1TEN = Path(__file__).parent / "data" / "1TEN.pdb"


def quiet(*_):
    pass


@pytest.fixture(scope="module")
def dipeptide(tmp_path_factory):
    path = tmp_path_factory.mktemp("in") / "dipeptide.dms"
    boonza.save(_mapped(*DIPEPTIDE, "A"), path)
    return path


@pytest.fixture(scope="module")
def two_peptides(tmp_path_factory):
    a, b = _mapped(*DIPEPTIDE, "A"), _mapped(*DIPEPTIDE, "B")
    b.positions = b.positions + np.array([7.0, 0.0, 0.0])
    a.append(b)
    path = tmp_path_factory.mktemp("in") / "two.dms"
    boonza.save(a, path)
    return path


# ---- settings --------------------------------------------------------------------


def test_settings_precedence(tmp_path):
    toml = tmp_path / "s.toml"
    toml.write_text('production_ns = 5.0\nsaltM = 0.1\nforcefields = ["aa.amber.ff14SB", '
                    '["water.tip3p"]]\n', encoding="utf-8")  # fmt: skip
    a = parse_arguments(["x.pdb", "--config", str(toml), "--saltM", "0.2"])
    assert (a.production_ns, a.saltM) == (5.0, 0.2)
    assert a.forcefields == (("aa.amber.ff14SB",), ("water.tip3p",))
    assert {"production_ns", "saltM", "forcefields"} <= a.specified
    assert "temperature" not in a.specified
    d = parse_arguments(["x.pdb"])
    assert d.forcefields == config.DEFAULT_FORCEFIELDS
    assert (d.cutoff_nm, d.integration_fs, d.workdir) == (0.9, 2.0, "boonza_md")
    c = parse_arguments(["x", "-f", "aa.charmm.c36m", "-f", "water.tip3p_charmm"])
    assert c.cutoff_nm == 1.2
    m = parse_arguments(["x", "-f", "aa.amber.ff19SB", "-m", "aa.amber.phosaa19SB", "-f",
                         "water.tip3p"])  # fmt: skip
    assert m.forcefields == (("aa.amber.ff19SB", "aa.amber.phosaa19SB"), ("water.tip3p",))
    assert parse_arguments(["x", "--rem"]).rem and not parse_arguments(["x"]).rem
    assert parse_arguments(["x", "--hmr"]).integration_fs == 4.0
    assert parse_arguments(["x", "--hmr", "--integration-fs", "3"]).integration_fs == 3.0
    x = parse_arguments(["x", "-f", "amber19/protein.ff19SB.xml", "-f", "amber19/opc.xml"])
    assert config.forcefield_kind(x.forcefields) == "xml" and x.cutoff_nm == 0.9
    x = parse_arguments(["x", "-f", "charmm36_2024.xml", "-f", "charmm36_2024/water.xml"])
    assert x.cutoff_nm == 1.2
    assert parse_arguments(["x", "--charge", "LIG=-1"]).ligand_charges == {"LIG": -1}
    assert parse_arguments(["x", "--parent", "MSE=MET"]).parents == {"MSE": "MET"}
    r = parse_arguments(["x", "--repulsion-selection", "chain L", "--repulsion-kJ", "800"])
    assert (r.repulsion_selection, r.repulsion_distance_nm, r.repulsion_kJ) == ("chain L", 0.5, 800)
    sel = parse_arguments(["x", "--dihedral-restraint-selection", "chain A"])
    assert sel.dihedral_restraint_selection == "chain A"
    toml.write_text(
        'dihedral_restraint_selection = "chain A"\n', encoding="utf-8"
    )  # and in a settings file
    assert config.load_configuration(toml)["dihedral_restraint_selection"] == "chain A"
    ref = parse_arguments(["x", "--dihedral-restraint-reference", "xtal.dms"])
    assert ref.dihedral_restraint_reference == "xtal.dms"
    toml.write_text('dihedral_restraint_reference = "xtal.dms"\n', encoding="utf-8")
    assert config.load_configuration(toml)["dihedral_restraint_reference"] == "xtal.dms"


@pytest.mark.parametrize("argv", [
    ["x", "--proteinff", "amber19sb", "--waterff", "opc"],
    ["x", "-f", "amber19/protein.ff19SB.xml", "-f", "water.tip3p"],
    ["x", "-f", "amber19/protein.ff19SB.xml", "-m", "extra.xml"],
    ["x", "-f", "charmm36.xml", "-f", "amber14/tip3p.xml"],  # Amber's TIP3P for CHARMM
    ["x", "-f", "amber19-all.xml"],  # no water model
    ["x", "-f", "aa.charmm.c36m", "-f", "water.tip3p"],
    ["x", "-f", "aa.amber.ff14SB", "-f", "water.tip3p_charmm"],
    ["x", "--monitor-chain", "A", "--monitor-ligand", "ligand-0"],
    ["x", "--monitor-selection", "chain A", "--monitor-component", "component-0"],
    ["x", "-m", "aa.amber.phosaa19SB"],
    ["x", "--saltM", "-1"],
    ["x", "--charge", "LIG"],
    ["x", "--parent", "MSE"],
])  # fmt: skip
def test_settings_errors(argv):
    with pytest.raises(SystemExit):
        parse_arguments(argv)


def test_settings_file_errors(tmp_path):
    for text in ('temperatur = 300\n', 'hmr = "yes"\n', 'precision = "quad"\n',
                 'forcefields = [1]\n'):  # fmt: skip
        p = tmp_path / "bad.toml"
        p.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError):
            config.load_configuration(p)
    p.write_text(
        'proteinff = "amber19sb"\nwaterff = "opc"\n', encoding="utf-8"
    )  # ommflow's, replaced
    with pytest.raises(ValueError, match="list OpenMM XML files in forcefields"):
        config.load_configuration(p)


def test_ion_water_mismatch():
    default = config.DEFAULT_FORCEFIELDS
    assert config.ion_water_mismatch(default) is None
    assert config.ion_water_mismatch([["water.tip3p-fb"], ["ions.amber1jc.tip3p"]]) is None
    assert config.ion_water_mismatch([["water.tip3p_charmm"], ["ions.charmm36"]]) is None
    note = config.ion_water_mismatch([["water.opc"], ["ions.amber1jc.tip3p"],
                                      ["ions.amber1lm_iod.all"]])  # fmt: skip
    assert note == "ions.amber1jc.tip3p: fitted for another water model than water.opc"


def test_water_model_mismatch():
    fits = [
        config.DEFAULT_FORCEFIELDS,
        [["aa.charmm.c36m"], ["water.tip3p_charmm"]],
        [["aa.charmm.c36m"], ["water.tip4p2005"]],  # only TIP3P differs by family
        [["amber14-all.xml"], ["amber14/opc.xml"]],
        [["amber19/protein.ff19SB.xml"], ["amber19/tip3p.xml"]],
        [["charmm36_2024.xml"], ["charmm36_2024/water.xml"]],
        [["amber99sbildn.xml"], ["tip3p.xml"]],  # the older Amber files: top-level water
        [["my_protein.xml"], ["my_water.xml"]],  # your own files are not checked
    ]
    for spec in fits:
        assert config.water_model_mismatch(spec) is None, spec
    wrong = config.water_model_mismatch([["charmm36.xml"], ["amber14/tip3p.xml"]])
    assert wrong.startswith("amber14/tip3p.xml is not a water model of charmm36.xml; use one "
                            "of: charmm36/water.xml, ")  # fmt: skip
    none = config.water_model_mismatch([["amber19-all.xml"], ["amber19/lipid21.xml"]])
    assert none.startswith("amber19-all.xml needs one of its water models: amber19/tip3p.xml, ")
    assert config.water_model_mismatch([["charmm36.xml"], ["amber14-all.xml"], ["tip3p.xml"]])
    charmm = "aa.charmm.c36m takes CHARMM's TIP3P, water.tip3p_charmm, not water.tip3p"
    assert config.water_model_mismatch([["aa.charmm.c36m"], ["water.tip3p"]]) == charmm
    assert (config.water_model_mismatch([["aa.amber.ff14SB"], ["water.tip3p_charmm"]])
            == "aa.amber.ff14SB takes water.tip3p, not CHARMM's water.tip3p_charmm")  # fmt: skip


def test_final_settings_round_trip(tmp_path):
    a = parse_arguments(["x.pdb", "--production-ns", "2", "--charge", "LIG=-1",
                         "--checkpoint-interval-ns", "0.02"])  # fmt: skip
    path = tmp_path / "final.toml"
    config.write_settings(path, config.settings_of(a))
    back = config.load_configuration(path)
    assert back["production_ns"] == 2 and back["ligand_charges"] == {"LIG": -1}
    assert back["forcefields"] == config.DEFAULT_FORCEFIELDS
    b = parse_arguments(["--production-ns", "3"])
    config.restore_settings(b, path)
    assert (b.production_ns, b.checkpoint_interval_ns) == (3.0, 0.02)  # given, then saved
    config.commit_settings(b, path)
    assert config.load_configuration(path)["production_ns"] == 3.0


def test_default_configuration_is_valid(tmp_path):
    path = tmp_path / "t.toml"
    config.write_default_configuration(path)
    assert config.load_configuration(path)["saltM"] == 0.15


# ---- restraints and monitor --------------------------------------------------------


def test_restraint_well_sits_on_the_reference():
    theta0 = 0.7

    def energy(theta):
        return sum(k * (1 + math.cos(n * theta - (n * (theta0 + math.pi)) % (2 * math.pi)))
                   for n, k in restraints.fourier_terms(20.0))  # fmt: skip

    xs = np.linspace(-math.pi, math.pi, 4001)
    e = np.array([energy(x) for x in xs])
    assert abs(xs[np.argmin(e)] - theta0) < 2e-3
    h = 1e-4
    curvature = (energy(theta0 + h) - 2 * energy(theta0) + energy(theta0 - h)) / h**2
    assert curvature == pytest.approx(restraints._curvature(20.0), rel=1e-4)
    assert list(restraints.fourier_terms(-20.0)) == list(restraints.fourier_terms(20.0))


def test_backbone_torsions(dipeptide):
    s = boonza.load(dipeptide)
    names = s.atoms["name"]
    got = [(k, tuple(str(names[a]) for a in t)) for _, k, t in restraints.backbone_torsions(s)]
    assert got == [("phi", ("C", "N", "CA", "C")), ("psi", ("N", "CA", "C", "N"))]


@pytest.mark.slow
def test_restraints_bb_and_ss_on_a_helix():
    import openmm as mm

    s = boonza.peptide("AAAAAAAAAAAA", conformation="helix")
    counts = {}
    for mode in ("bb", "ss"):
        system = mm.System()
        for _ in range(s.natoms):
            system.addParticle(12.0)
        records, _ = restraints.add_dihedral_restraints(system, s, mode, 20.0)
        counts[mode] = len(records)
        assert system.getForce(0).getNumTorsions() == 6 * len(records)
    assert counts == {"bb": 22, "ss": 20}  # DSSP: CHHHHHHHHHHC; termini have one torsion
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(s.positions / 10)
    e0 = ctx.getState(getEnergy=True).getPotentialEnergy()._value
    ctx.setPositions(
        (s.positions + np.random.default_rng(0).normal(0, 0.3, s.positions.shape)) / 10
    )
    assert ctx.getState(getEnergy=True).getPotentialEnergy()._value > e0 + 10


@pytest.mark.slow
def test_restraints_follow_a_reference():
    import openmm as mm

    helix = boonza.peptide("AAAAAAAAAAAA", conformation="helix")
    s = boonza.peptide("AAAAAAAAAAAA", conformation="extended")

    def held(mode, reference):
        system = mm.System()
        for _ in range(s.natoms):
            system.addParticle(12.0)
        return restraints.add_dihedral_restraints(system, s, mode, 20.0, reference=reference)[0]

    with pytest.raises(ValueError, match="no backbone torsions"):  # extended: no helix, no sheet
        held("ss", None)
    records = held("ss", helix)
    assert len(records) == 20  # the reference's DSSP picks the residues ...
    phi = [r for r in records if r["angle"] == "phi"]
    assert all(-80 < r["reference_degrees"] < -40 for r in phi)  # ... and gives the targets
    assert all(abs(r["input_degrees"]) > 150 for r in phi)  # where the input is not
    assert len(held("bb", helix)) == 22
    other = helix.copy()  # a chain named otherwise still pairs residues by number and name
    other.chains["name"] = np.array(["X"])
    assert len(held("ss", other)) == 20
    short = boonza.peptide("AAAAAA", conformation="helix")  # residues it lacks are left free
    assert 0 < len(held("bb", short)) < 22


@pytest.fixture(scope="module")
def two_ligands(tmp_path_factory):
    """The dipeptide with a benzene (chain L) and a toluene (chain M) beside it."""
    s = _mapped(*DIPEPTIDE, "A")
    for smiles, name, chain, dx in (("c1ccccc1", "BNZ", "L", 6.5), ("Cc1ccccc1", "TOL", "M", -6.5)):
        lig = boonza.from_smiles(smiles, name=name)
        lig.chains["name"] = np.array([chain])
        lig.positions = lig.positions - lig.positions.mean(0) + s.positions.mean(0) + [dx, 0, 0]
        s.append(lig)
    path = tmp_path_factory.mktemp("in") / "two_ligands.dms"
    boonza.save(s, path)
    return path


def test_early_stop_target_with_several_ligands(tmp_path, two_ligands):
    from boonza.gaff import find_unmatched
    from boonza.md.prepare import component_table, load_input

    s = load_input(two_ligands)
    info = components(s, find_unmatched(s, [boonza.load_forcefield("aa.amber.ff19SB")]))
    table = component_table(info)
    assert "--monitor-ligand ligand-0" in table and "--monitor-ligand ligand-1" in table
    assert [c["ligand_id"] for c in info["components"]] == [None, "ligand-0", "ligand-1"]

    def pick(*argv):
        return monitor.select_target(info, parse_arguments(["x", "--early-stop", *argv]))["id"]

    assert pick("--monitor-ligand", "ligand-1") == "component-2"
    assert pick("--monitor-chain", "M") == "component-2"
    assert pick("--monitor-component", "component-1") == "component-1"
    from boonza.md.prepare import select_atoms

    info["selection"] = select_atoms(s, "resname TOL and not hydrogen")
    got = monitor.select_target(
        info, parse_arguments(["x", "--early-stop", "--monitor-selection", "resname TOL"])
    )
    assert got["_kind"] == "selection" and len(got["input_atom_indices"]) == 7
    assert got["chains"] == ["M"]
    for bad in ("resname XYZ", "hydrogen and resname TOL"):
        with pytest.raises(ValueError, match="no heavy atoms"):
            select_atoms(s, bad)
    for bad in ((), ("--monitor-ligand", "ligand-5"), ("--monitor-chain", "Z")):
        with pytest.raises(ValueError):
            pick(*bad)
    # a missing choice stops the run before anything is built (no AmberTools needed)
    work = tmp_path / "run"
    with pytest.raises(ValueError, match="2 ligands"):
        run_workflow(parse_arguments([str(two_ligands), "--workdir", str(work), *SHORT,
                                      "--early-stop"]), log=quiet)  # fmt: skip
    assert not work.exists()  # a refused new run leaves nothing, so the fixed command starts afresh
    work.mkdir()  # an empty directory (as batch schedulers make) is left empty
    with pytest.raises(ValueError, match="2 ligands"):
        run_workflow(parse_arguments([str(two_ligands), "--workdir", str(work), *SHORT,
                                      "--early-stop"]), log=quiet)  # fmt: skip
    assert work.is_dir() and not any(work.iterdir())


def test_repulsion_keeps_molecules_apart():
    import openmm as mm

    a, b = boonza.from_smiles("CC", name="ETH"), boonza.from_smiles("CC", name="ETH")
    b.positions = b.positions - b.positions.mean(0) + a.positions.mean(0) + [3.0, 0.0, 0.0]
    a.append(b)
    system = mm.System()
    for _ in range(a.natoms):
        system.addParticle(12.0)
    assert restraints.add_repulsion(system, a, "all", 0.5, 500.0) == 2
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(a.positions / 10)
    energy = ctx.getState(getEnergy=True).getPotentialEnergy()._value
    heavy = np.flatnonzero(a.atoms["anum"] > 1)
    frag = np.asarray(a.fragids)
    want = 0.0
    for i in heavy:
        for j in heavy:
            if i < j and frag[i] != frag[j]:  # different molecules only: C-C inside is excluded
                r = np.linalg.norm(a.positions[i] - a.positions[j]) / 10
                want += 500.0 * max(0.0, 0.5 - r) ** 2
    assert want > 0 and energy == pytest.approx(want, rel=1e-5)
    one = mm.System()
    for _ in range(a.natoms):
        one.addParticle(12.0)
    assert restraints.add_repulsion(one, a, "index 0 to 7", 0.5, 500.0) == 1  # one molecule
    assert one.getNumForces() == 0


def _particles(n, box=None):
    import openmm as mm

    system = mm.System()
    for _ in range(n):
        system.addParticle(12.0)
    if box is not None:
        system.setDefaultPeriodicBoxVectors(*(mm.Vec3(*row) for row in np.asarray(box)))
    return system


def _energy(system, positions_A):
    import openmm as mm

    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(np.asarray(positions_A, float) / 10)
    return ctx.getState(getEnergy=True).getPotentialEnergy()._value


@pytest.mark.slow
def test_distance_restraints_tie_one_selection_to_another():
    """Every atom of the first selection to every atom of the second, never within
    one; at the starting distance by default, so a fresh system feels nothing."""
    import openmm as mm

    s = boonza.peptide("AAAAA")
    pairs = [["resid 1 and name CA", "resid 3 to 4 and name CA"],
             ["resid 5 and name CB", "resid 2 and (name N or name C)"]]  # fmt: skip
    system = _particles(s.natoms)
    records = restraints.add_distance_restraints(system, s, pairs, 1000.0)
    ca = {r: int(s.select(f"resid {r} and name CA").ids[0]) for r in range(1, 6)}
    held = {frozenset((r["atom1"], r["atom2"])) for r in records}
    assert len(records) == 4  # 1 x 2, then 1 x 2: two sets, one per water say
    assert frozenset((ca[1], ca[3])) in held and frozenset((ca[3], ca[4])) not in held
    assert records[0]["label1"].endswith(":ALA1:CA") and records[0]["k_kJ_per_nm2"] == 1000.0
    (force,) = [f for f in system.getForces() if isinstance(f, mm.HarmonicBondForce)]
    assert force.getName() == "DistanceRestraints"
    assert _energy(system, s.positions) == pytest.approx(0.0, abs=1e-6)
    r = np.linalg.norm(s.positions[ca[1]] - s.positions[ca[3]]) / 10
    assert records[0]["start_nm"] == records[0]["r0_nm"] == pytest.approx(r, abs=1e-4)

    # one r0 for every spring: E = k/2 (r - r0)^2 summed over them
    fixed = _particles(s.natoms)
    records = restraints.add_distance_restraints(fixed, s, pairs, 1000.0, r0_nm=0.3)
    pos = np.asarray(s.positions, float) / 10
    want = sum(500.0 * (np.linalg.norm(pos[x["atom1"]] - pos[x["atom2"]]) - 0.3) ** 2
               for x in records)  # fmt: skip
    assert want > 0 and _energy(fixed, s.positions) == pytest.approx(want, rel=1e-5)
    assert all(x["r0_nm"] == 0.3 for x in records)

    # a pair named twice, or an atom in both selections, is one spring or none
    again = restraints.add_distance_restraints(_particles(s.natoms), s,
                                               [["resid 1 and name CA", "name CA and resid 1 to 2"],
                                                ["resid 2 and name CA", "resid 1 and name CA"]],
                                               1000.0)  # fmt: skip
    assert len(again) == 1
    with pytest.raises(ValueError, match="picks no atoms"):
        restraints.add_distance_restraints(_particles(s.natoms), s, [["resid 99", "resid 1"]], 1.0)
    assert not _particles(s.natoms).getNumForces()


def test_a_distance_restraint_can_be_flat_bottomed_and_linear():
    """Nothing within the flat bottom of r0; past it k/2 d^2, or with the linear shape
    k d -- a constant pull back however far the pair has gone, which a spring's is not.
    The pull comes on over 0.01 nm, so the force has no step at the edge."""
    import openmm as mm

    s = boonza.from_smiles("[Na+]", name="NA")
    s.append(boonza.from_smiles("[Cl-]", name="CL"))
    pair = [["resname NA", "resname CL"]]

    def energy(r_nm, **kw):
        s.positions = np.array([[0.0, 0.0, 0.0], [10.0 * r_nm, 0.0, 0.0]])
        system = _particles(2)
        start = s.positions.copy()
        s.positions = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])  # built 1 nm apart
        records = restraints.add_distance_restraints(system, s, pair, 20.0, r0_nm=1.0, **kw)
        return _energy(system, start), records[0], system

    # linear, flat within 0.5 nm of 1 nm: free from 0.5 to 1.5 nm
    kw = {"shape": "linear", "flat_nm": 0.5}
    for r in (0.6, 1.0, 1.5):
        assert energy(r, **kw)[0] == pytest.approx(0.0, abs=1e-9)
    s0 = restraints.LINEAR_ONSET
    e, rec, system = energy(2.5, **kw)
    assert e == pytest.approx(20.0 * (1.0 - s0 / 2), rel=1e-6)  # k d, less the rounded corner
    assert energy(3.5, **kw)[0] - e == pytest.approx(20.0, rel=1e-6)  # 20 kJ/mol each nm: constant
    assert energy(0.2, **kw)[0] == pytest.approx(20.0 * (0.3 - s0 / 2), rel=1e-6)  # both sides
    assert energy(1.5 + s0 / 2, **kw)[0] == pytest.approx(20.0 * s0 / 8, rel=1e-6)  # the onset
    assert rec["shape"] == "linear" and rec["flat_nm"] == 0.5 and rec["k_kJ_per_nm"] == 20.0
    (force,) = [f for f in system.getForces() if isinstance(f, mm.CustomBondForce)]
    assert force.getName() == "DistanceRestraints"

    # harmonic with a flat bottom: k/2 d^2 of what is past it
    assert energy(2.5, flat_nm=0.5)[0] == pytest.approx(10.0, rel=1e-6)
    assert energy(1.4, flat_nm=0.5)[0] == pytest.approx(0.0, abs=1e-9)
    # with neither it is OpenMM's own harmonic bond, as it has always been
    _, rec, system = energy(2.5)
    assert any(isinstance(f, mm.HarmonicBondForce) for f in system.getForces())
    assert "shape" not in rec and rec["k_kJ_per_nm2"] == 20.0
    with pytest.raises(ValueError, match="a shape is one of"):
        energy(2.0, shape="cubic")


@pytest.mark.slow
def test_a_distance_restraint_of_several_atoms_is_between_centres_of_mass():
    """A selection of several atoms is held by its centre of mass: one restraint a set,
    the pull shared among the group's atoms by their masses -- not a spring from every
    atom of one to every atom of the other, which --distance-restraint-between atoms is."""
    import openmm as mm

    s = boonza.peptide("AAAAA")
    pair = [["resid 1 and noh", "resid 5 and noh"]]
    system = _particles(s.natoms)
    for i, name in enumerate(s.atoms["name"].tolist()):
        system.setParticleMass(i, {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999}[str(name)[0]])
    (rec,) = restraints.add_distance_restraints(system, s, pair, 20.0, r0_nm=0.3, shape="linear",
                                                flat_nm=0.1, between="com")  # fmt: skip
    (force,) = [f for f in system.getForces() if isinstance(f, mm.CustomCentroidBondForce)]
    assert force.getNumBonds() == 1 and force.getNumGroups() == 2
    mass = np.array([system.getParticleMass(i)._value for i in range(s.natoms)])

    def centre(sel):
        ids = s.select(sel).ids
        return (s.positions[ids] * mass[ids, None]).sum(axis=0) / mass[ids].sum() / 10.0

    r = float(np.linalg.norm(centre(pair[0][1]) - centre(pair[0][0])))
    assert rec["start_nm"] == pytest.approx(r, abs=1e-4) and r > 0.5
    assert rec["atoms1"] == len(s.select(pair[0][0]).ids) > 1 and rec["between"] == "com"
    want = 20.0 * (r - 0.3 - 0.1 - restraints.LINEAR_ONSET / 2)
    assert _energy(system, s.positions) == pytest.approx(want, rel=1e-5)

    # by default r0 is where the centres start, and a fresh system feels nothing
    fresh = _particles(s.natoms)
    for i in range(s.natoms):
        fresh.setParticleMass(i, float(mass[i]))
    (rec,) = restraints.add_distance_restraints(fresh, s, pair, 1000.0, between="com")
    assert rec["r0_nm"] == rec["start_nm"] and rec["k_kJ_per_nm2"] == 1000.0
    assert _energy(fresh, s.positions) == pytest.approx(0.0, abs=1e-6)
    # every atom to every atom is still there to ask for, and is what the function does unasked
    each = restraints.add_distance_restraints(_particles(s.natoms), s, pair, 1000.0)
    assert len(each) == len(s.select(pair[0][0]).ids) * len(s.select(pair[0][1]).ids)
    with pytest.raises(ValueError, match="pick the same atoms"):
        same = [["resid 1", "resid 1"]]
        restraints.add_distance_restraints(_particles(s.natoms), s, same, 1.0, between="com")
    # the command's default is the centre of mass
    assert config.DEFAULTS["distance_restraint_between"] == "com"
    args = parse_arguments(["x.pdb", "--distance-restraint", "resid 1", "resid 5",
                            "--distance-restraint-between", "atoms"])  # fmt: skip
    assert args.distance_restraint_between == "atoms"


def test_a_linear_distance_restraint_is_asked_its_pull(capsys):
    """Its k is a force, kJ/mol/nm: the default is a spring's stiffness and would be a
    pull of 1000, so the linear shape has to be given one."""
    held = ["--distance-restraint", "resid 1 and name CA", "resid 5 and name CA"]
    with pytest.raises(SystemExit):
        parse_arguments(["x.pdb", *held, "--distance-restraint-shape", "linear"])
    assert "needs distance_restraint_kJ" in capsys.readouterr().err
    args = parse_arguments(["x.pdb", *held, "--distance-restraint-shape", "linear",
                            "--distance-restraint-kJ", "10", "--distance-restraint-flat-nm",
                            "0.8", "--distance-restraint-nm", "1.0"])  # fmt: skip
    assert args.distance_restraint_shape == "linear" and args.distance_restraint_flat_nm == 0.8
    assert config.DEFAULTS["distance_restraint_shape"] == "harmonic"
    assert config.DEFAULTS["distance_restraint_flat_nm"] == 0.0


@pytest.mark.slow
def test_distance_restraints_take_their_lengths_from_a_reference():
    helix = boonza.peptide("AAAAAAAAAAAA", conformation="helix")
    s = boonza.peptide("AAAAAAAAAAAA", conformation="extended")
    pairs = [["resid 2 and name O", "resid 6 and name N"]]  # an i, i+4 hydrogen bond
    (rec,) = restraints.add_distance_restraints(_particles(s.natoms), s, pairs, 1000.0,
                                                reference=helix)  # fmt: skip
    o, n = helix.select("resid 2 and name O").ids[0], helix.select("resid 6 and name N").ids[0]
    in_helix = float(np.linalg.norm(helix.positions[n] - helix.positions[o])) / 10.0
    assert rec["start_nm"] > 1.0 > rec["r0_nm"]  # far apart extended, near in the helix ...
    assert abs(rec["r0_nm"] - in_helix) < 1e-4  # ... and held at the helix's own distance
    with pytest.raises(ValueError, match="reference has no atom"):
        short = boonza.peptide("AAA", conformation="helix")
        restraints.add_distance_restraints(_particles(s.natoms), s, pairs, 1000.0, reference=short)


def test_a_distance_restraint_measures_across_the_box():
    """Two atoms at either side of a periodic box are 0.2 nm apart, not 2.8."""
    import openmm as mm

    s = boonza.from_smiles("[Na+]", name="NA")
    s.append(boonza.from_smiles("[Cl-]", name="CL"))
    s.positions = np.array([[1.0, 5.0, 5.0], [29.0, 5.0, 5.0]])
    system = _particles(2, box=np.eye(3) * 3.0)  # nm
    walls = mm.NonbondedForce()  # a periodic force makes the system periodic
    walls.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    walls.setCutoffDistance(1.0)
    for _ in range(2):
        walls.addParticle(0.0, 0.1, 0.0)
    system.addForce(walls)
    (rec,) = restraints.add_distance_restraints(system, s, [["resname NA", "resname CL"]], 1000.0)
    assert rec["start_nm"] == pytest.approx(0.2)
    assert _energy(system, s.positions) == pytest.approx(0.0, abs=1e-6)


def test_distance_restraints_from_the_command_line_and_a_file(tmp_path):
    args = parse_arguments([str(DATA_1TEN),
                            "--distance-restraint", "resid 10 and name O", "resid 20 and noh",
                            "--distance-restraint", "resid 11 and name O", "resid 30 and noh",
                            "--distance-restraint-nm", "0.28"])  # fmt: skip
    assert args.distance_restraints == [["resid 10 and name O", "resid 20 and noh"],
                                        ["resid 11 and name O", "resid 30 and noh"]]  # fmt: skip
    assert args.distance_restraint_nm == 0.28 and args.distance_restraint_kJ == 1000.0
    path = tmp_path / "final.toml"
    config.write_settings(path, config.settings_of(args))
    back = parse_arguments(["--config", str(path)])
    assert back.distance_restraints == args.distance_restraints
    assert back.distance_restraint_nm == 0.28
    # boonza fep takes the same springs, on its complex leg: see
    # tests/test_fep_hybrid.py, which holds a hybrid system with them
    bad = tmp_path / "bad.toml"
    bad.write_text('distance_restraints = [["resid 1"]]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="wrong type"):
        config.load_configuration(bad)


@pytest.mark.slow
def test_position_restraints_hold_atoms_where_they_start():
    """One spring per picked atom, to its own starting position: nothing is felt
    until an atom moves, and then k/2 d^2 for each one that has."""
    import openmm as mm

    s = boonza.peptide("AAAAA")
    system = _particles(s.natoms)
    records = restraints.add_position_restraints(
        system, s, ["name CA", "resid 2 and (name CA or name N)"], 1000.0)  # fmt: skip
    ca = s.select("name CA").ids.tolist()
    n2 = int(s.select("resid 2 and name N").ids[0])
    assert [r["atom"] for r in records] == [*ca, n2]  # an atom named twice is held once
    assert records[0]["label"].endswith(":ALA1:CA") and records[0]["k_kJ_per_nm2"] == 1000.0
    assert records[0]["x0_nm"] == pytest.approx(s.positions[ca[0]][0] / 10, abs=1e-4)
    (force,) = [f for f in system.getForces() if isinstance(f, mm.CustomExternalForce)]
    assert force.getName() == "PositionRestraints" and force.getNumParticles() == 6
    assert _energy(system, s.positions) == pytest.approx(0.0, abs=1e-6)
    moved = np.array(s.positions, float)
    moved[ca[0]] += [1.0, 2.0, 2.0]  # 3 A away
    moved[n2] += [0.0, 0.0, 1.0]  # 1 A
    free = int(s.select("resid 4 and name CB").ids[0])
    moved[free] += 5.0  # not held: costs nothing
    assert _energy(system, moved) == pytest.approx(500.0 * (0.3**2 + 0.1**2), rel=1e-5)

    with pytest.raises(ValueError, match="picks no atoms"):
        restraints.add_position_restraints(_particles(s.natoms), s, ["resid 99"], 1.0)
    # a massless particle (a virtual site) goes where its parents put it
    sites = _particles(s.natoms)
    sites.setParticleMass(ca[0], 0.0)
    assert len(restraints.add_position_restraints(sites, s, ["name CA"], 1.0)) == 4
    with pytest.raises(ValueError, match="only massless"):
        restraints.add_position_restraints(sites, s, [f"index {ca[0]}"], 1.0)


def test_a_position_restraint_measures_across_the_box():
    """An atom that has crossed the cell's face is 0.2 nm from its anchor, not 2.8."""
    import openmm as mm

    s = boonza.from_smiles("[Na+]", name="NA")
    s.positions = np.array([[1.0, 5.0, 5.0]])
    system = _particles(1, box=np.eye(3) * 3.0)  # nm
    walls = mm.NonbondedForce()  # a periodic force makes the system periodic
    walls.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    walls.setCutoffDistance(1.0)
    walls.addParticle(0.0, 0.1, 0.0)
    system.addForce(walls)
    restraints.add_position_restraints(system, s, ["resname NA"], 1000.0)
    assert _energy(system, [[29.0, 5.0, 5.0]]) == pytest.approx(500.0 * 0.2**2, rel=1e-5)


def _held_peptide(box, barostat=None, scaling="com"):
    """A peptide well away from the origin, one molecule, in a periodic system
    whose only energy is its position restraints'."""
    import openmm as mm

    s = boonza.peptide("AAAAA")
    s.positions = np.asarray(s.positions) + [20.0, 25.0, 15.0]
    system = _particles(s.natoms, box=box)
    bonds = mm.HarmonicBondForce()  # what makes it one molecule, to a barostat
    for i in range(s.natoms - 1):
        bonds.addBond(i, i + 1, 0.15, 0.0)
    system.addForce(bonds)
    walls = mm.NonbondedForce()  # a periodic force makes the system periodic
    walls.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    for _ in range(s.natoms):
        walls.addParticle(0.0, 0.1, 0.0)
    system.addForce(walls)
    restraints.add_position_restraints(system, s, ["name CA", "name N"], 1000.0, scaling)
    if barostat is not None:
        system.addForce(barostat)
    return s, system


@pytest.mark.slow
def test_position_restraint_anchors_follow_the_box():
    """A barostat moves a molecule as a body, its centre scaled with the box; the
    anchors go the same way (refcoord_scaling = com), so the move costs nothing."""
    import openmm as mm
    from openmm import unit

    s, system = _held_peptide(np.eye(3) * 4.0)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    start = np.asarray(s.positions, float) / 10

    def energy(box, xyz):
        ctx.setPeriodicBoxVectors(*(mm.Vec3(*row) for row in np.asarray(box, float)))
        ctx.setPositions(xyz)
        return ctx.getState(getEnergy=True).getPotentialEnergy()._value

    assert energy(np.eye(3) * 4.0, start) == pytest.approx(0.0, abs=1e-9)
    # each axis by its own factor, as a membrane's x-y and z: the centre scales,
    # the shape does not
    scale = np.array([1.05, 1.05, 0.93])
    centre = start.mean(axis=0)
    moved = start + centre * (scale - 1.0)
    assert energy(np.diag(4.0 * scale), moved) == pytest.approx(0.0, abs=1e-6)
    # atoms left where they were are now off their anchors by the centre's shift
    held = len(s.select("name CA or name N").ids)
    shift2 = float(((centre * (scale - 1.0)) ** 2).sum())
    assert energy(np.diag(4.0 * scale), start) == pytest.approx(500.0 * held * shift2, rel=1e-5)
    # and the springs still hold the shape: stretching the peptide with the box costs
    assert energy(np.diag(4.0 * scale), start * scale) > 0.1

    # under a barostat itself: the volume moves, the restraints never feel it
    barostat = mm.MonteCarloBarostat(1 * unit.bar, 300 * unit.kelvin, 1)
    s, system = _held_peptide(np.eye(3) * 4.0, barostat)
    integrator = mm.VerletIntegrator(1e-7)  # nothing moves but by the barostat
    ctx = mm.Context(system, integrator, mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(np.asarray(s.positions, float) / 10)
    boxes, worst = [], 0.0
    for _ in range(100):
        integrator.step(1)
        state = ctx.getState(getEnergy=True)
        boxes.append(state.getPeriodicBoxVectors()[0][0]._value)
        worst = max(worst, abs(state.getPotentialEnergy()._value))
    assert max(boxes) - min(boxes) > 0.01  # the box did change (nm)
    assert worst < 1e-6  # kJ/mol


@pytest.mark.slow
def test_position_restraint_anchors_stay_put_when_asked():
    """scaling = "none": fixed coordinates, whatever the box does (refcoord_scaling
    = no), so a molecule moved with the box is off its anchors."""
    import openmm as mm

    s, system = _held_peptide(np.eye(3) * 4.0, scaling="none")
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    start = np.asarray(s.positions, float) / 10
    ctx.setPeriodicBoxVectors(*(mm.Vec3(*row) for row in np.eye(3) * 4.2))
    ctx.setPositions(start)  # the box grew, the atoms did not move: nothing is felt
    assert ctx.getState(getEnergy=True).getPotentialEnergy()._value == pytest.approx(0, abs=1e-9)
    shift = start.mean(axis=0) * 0.05  # where a barostat would have put them
    ctx.setPositions(start + shift)
    held = len(s.select("name CA or name N").ids)
    want = 500.0 * held * float((shift**2).sum())
    assert ctx.getState(getEnergy=True).getPotentialEnergy()._value == pytest.approx(want, rel=1e-5)
    with pytest.raises(ValueError, match="scaling is 'com' or 'none'"):
        restraints.add_position_restraints(_particles(s.natoms), s, ["name CA"], 1.0, "all")


@pytest.mark.slow
def test_position_restraint_anchors_follow_a_triclinic_box():
    """A triclinic cell changes by one factor, read from its first vector."""
    import openmm as mm

    box = np.array([[4.0, 0.0, 0.0], [1.0, 4.0, 0.0], [-1.0, 1.5, 3.5]])
    s, system = _held_peptide(box)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    start = np.asarray(s.positions, float) / 10
    ctx.setPositions(start)
    assert ctx.getState(getEnergy=True).getPotentialEnergy()._value == pytest.approx(0, abs=1e-9)
    ctx.setPeriodicBoxVectors(*(mm.Vec3(*row) for row in box * 1.04))
    ctx.setPositions(start + start.mean(axis=0) * 0.04)
    assert ctx.getState(getEnergy=True).getPotentialEnergy()._value == pytest.approx(0, abs=1e-6)


def test_position_restraints_from_the_command_line_and_a_file(tmp_path):
    args = parse_arguments([str(DATA_1TEN), "--position-restraint", "protein and name CA",
                            "--position-restraint", "resname HOH and resid 301 and name O",
                            "--position-restraint-kJ", "500"])  # fmt: skip
    assert args.position_restraints == ["protein and name CA",
                                        "resname HOH and resid 301 and name O"]  # fmt: skip
    assert args.position_restraint_kJ == 500.0
    assert args.position_restraint_scaling == "com"  # the anchors follow the box
    fixed = parse_arguments([str(DATA_1TEN), "--position-restraint-scaling", "none"])
    assert fixed.position_restraint_scaling == "none"
    assert parse_arguments([str(DATA_1TEN)]).position_restraints is None  # nothing held
    path = tmp_path / "final.toml"
    config.write_settings(path, config.settings_of(args))
    back = parse_arguments(["--config", str(path)])
    assert back.position_restraints == args.position_restraints
    assert back.position_restraint_kJ == 500.0
    bad = tmp_path / "bad.toml"
    bad.write_text(
        'position_restraints = "protein"\n', encoding="utf-8"
    )  # a list, one selection a set
    with pytest.raises(ValueError, match="wrong type"):
        config.load_configuration(bad)
    with pytest.raises(SystemExit):  # a spring of no stiffness holds nothing
        parse_arguments([str(DATA_1TEN), "--position-restraint-kJ", "0"])


def test_monitor_measures_across_the_box(tmp_path):
    box = np.eye(3) * 3.0
    pos = np.array([[0.1, 0.0, 0.0], [2.9, 0.0, 0.0], [1.5, 1.5, 1.5]])
    dist, n = monitor.measure([0], [1, 2], pos, box, 0.3)
    assert dist == pytest.approx(0.2) and n == 1
    assert monitor.detachment_update(1.0, 0, 0.8, 0, 2) == (1, False)
    assert monitor.detachment_update(1.0, 0, 0.8, 1, 2) == (2, True)
    assert monitor.detachment_update(1.0, 3, 0.8, 1, 2) == (0, False)
    csv = tmp_path / "monitor.csv"
    row = dict.fromkeys(monitor.FIELDS, 0)
    for step in (10, 20, 20):
        monitor.append_row(csv, {**row, "step": step, "consecutive_detached_count": step // 10})
    assert (
        len(csv.read_text(encoding="utf-8").splitlines()) == 3
    )  # the repeated step is not written twice
    assert monitor.restore_count(csv, 15) == 1
    with pytest.raises(ValueError):
        monitor.append_row(csv, {**row, "step": 5})


def test_components(two_peptides):
    s = boonza.load(two_peptides)
    info = components(s, [[1]])
    assert [(c["id"], c["classification"], c["chains"]) for c in info["components"]] == [
        ("component-0", "modified", ["A"]), ("component-1", "standard", ["B"])]  # fmt: skip
    info = components(s, [[3, 4, 5]])
    assert info["components"][1]["ligand_id"] == "ligand-0"


# ---- simulations -------------------------------------------------------------------


@pytest.mark.slow
def test_a_run_holds_its_distance_restraints(tmp_path, dipeptide):
    work = tmp_path / "run"
    said = []
    run_workflow(parse_arguments([str(dipeptide), "--workdir", str(work), *SHORT,
                                  "--distance-restraint", "resname ACE and name O",
                                  "resname NME and name CH3",
                                  "--distance-restraint", "resname ALA and name CB",
                                  "resname NME and name N"]), log=said.append)  # fmt: skip
    p = RunPaths(work)
    assert "DistanceRestraints" in p.system_xml.read_text(encoding="utf-8")  # and so into restarts
    rows = list(__import__("csv").DictReader(p.distance_restraints_csv.open(encoding="utf-8")))
    assert len(rows) == 2 and rows[0]["label1"].endswith(":O")
    assert any(line.startswith("Distance restraints: 2 springs over 2 set(s)") for line in said)
    with pytest.raises(ValueError, match="cannot change distance_restraint_kJ"):
        run_workflow(parse_arguments(["--workdir", str(work), "--production-ns", "0.003",
                                      "--distance-restraint-kJ", "10"]), log=quiet)  # fmt: skip
    run_workflow(parse_arguments(["--workdir", str(work), "--production-ns", "0.003"]), log=quiet)


@pytest.mark.slow
def test_a_run_holds_its_position_restraints(tmp_path, dipeptide):
    work = tmp_path / "run"
    said = []
    run_workflow(parse_arguments([str(dipeptide), "--workdir", str(work), *SHORT,
                                  "--position-restraint", "name CA",
                                  "--position-restraint", "resname NME and noh"]),
                 log=said.append)  # fmt: skip
    p = RunPaths(work)
    assert "PositionRestraints" in p.system_xml.read_text(encoding="utf-8")  # and so into restarts
    rows = list(__import__("csv").DictReader(p.position_restraints_csv.open(encoding="utf-8")))
    built = boonza.load(p.solvated_dms)
    want = [*built.select("name CA").ids.tolist(),
            *built.select("resname NME and noh").ids.tolist()]  # fmt: skip
    assert [int(r["atom"]) for r in rows] == want
    # the anchors are the built system's positions, the frame the run is in
    assert float(rows[0]["x0_nm"]) == pytest.approx(built.positions[want[0]][0] / 10, abs=1e-4)
    assert any(line.startswith(f"Position restraints: {len(want)} atoms over 2 set(s)")
               for line in said)  # fmt: skip
    # held to within thermal reach of a 1000 kJ/mol/nm^2 spring, where a free
    # dipeptide diffuses
    final = boonza.load(p.final_dms)
    d = np.linalg.norm(final.positions[want] - built.positions[want], axis=1)
    assert d.max() < 3.0  # A
    assert any("anchors following the box" in line for line in said)
    with pytest.raises(ValueError, match="cannot change position_restraint_scaling"):
        run_workflow(parse_arguments(["--workdir", str(work), "--production-ns", "0.003",
                                      "--position-restraint-scaling", "none"]),
                     log=quiet)  # fmt: skip
    with pytest.raises(ValueError, match="cannot change position_restraints"):
        run_workflow(parse_arguments(["--workdir", str(work), "--production-ns", "0.003",
                                      "--position-restraint", "name N"]), log=quiet)  # fmt: skip
    run_workflow(parse_arguments(["--workdir", str(work), "--production-ns", "0.003"]), log=quiet)


@pytest.mark.slow
def test_new_run_and_restarts(tmp_path, dipeptide):
    work = tmp_path / "run"
    run_workflow(parse_arguments([str(dipeptide), "--workdir", str(work), *SHORT,
                                  "--dihedral-restraint", "bb"]), log=quiet)  # fmt: skip
    p = RunPaths(work)
    for f in ("solvated_dms", "solvated_pdb", "solvated_mae", "components_json", "system_xml",
              "integrator_xml", "checkpoint", "final_configuration", "equilibrated_dms",
              "equilibrated_pdb", "equilibrated_mae", "final_dms", "final_pdb", "final_mae",
              "equilibration_dcd", "equilibration_csv", "trajectory_dcd", "state_csv",
              "performance_csv", "hardware_csv", "dihedral_restraints_csv"):  # fmt: skip
        assert getattr(p, f).is_file(), f
    # the snapshots: a .dms keeps every atom where it sits and every decimal, a
    # .pdb rounds to 0.001 A, a .mae moves pseudo particles to the end
    final, system = boonza.load(p.final_dms), boonza.load(p.solvated_dms)
    assert [str(n) for n in final.atoms["name"]] == [str(n) for n in system.atoms["name"]]
    rounded = boonza.load(p.final_pdb)
    moved = np.abs(np.asarray(final.positions) - np.asarray(rounded.positions))
    assert moved.max() < 1e-3  # the same frame, to the PDB's own precision
    assert len(p.state_csv.read_text(encoding="utf-8").splitlines()) == 3  # header, 1 and 2 ps
    s = boonza.load(p.solvated_dms)
    assert "DihedralRestraint" in p.system_xml.read_text(encoding="utf-8")
    assert s.nresidues > 100 and "MonteCarloBarostat" in p.system_xml.read_text(encoding="utf-8")
    # a larger target resumes and appends
    run_workflow(parse_arguments(["--workdir", str(work), "--production-ns", "0.003"]), log=quiet)
    assert len(p.state_csv.read_text(encoding="utf-8").splitlines()) == 4
    assert config.load_configuration(p.final_configuration)["production_ns"] == 0.003
    run_workflow(parse_arguments(["--workdir", str(work)]), log=quiet)  # nothing left to do
    assert len(p.state_csv.read_text(encoding="utf-8").splitlines()) == 4
    with pytest.raises(ValueError, match="integration_fs"):
        run_workflow(parse_arguments(["--workdir", str(work), "--integration-fs", "1"]),
                     log=quiet)  # fmt: skip


@pytest.mark.slow
def test_early_stop_confirms_detachment(tmp_path, two_peptides):
    work = tmp_path / "es"
    argv = [str(two_peptides), "--workdir", str(work), *SHORT, "--production-ns", "0.004",
            "--early-stop", "--monitor-selection", "chain B", "--monitor-interval-ns", "0.001",
            "--pocket-cutoff-nm", "1.5", "--contact-cutoff-nm", "0.05",
            "--detach-cutoff-nm", "0.1"]  # fmt: skip
    run_workflow(parse_arguments(argv), log=quiet)
    p = RunPaths(work)
    status = json.loads(p.status_json.read_text(encoding="utf-8"))
    assert status["outcome"] == "detached" and status["final_production_step"] == 1000
    pocket = json.loads(p.pocket_json.read_text(encoding="utf-8"))
    assert (pocket["selector_kind"], pocket["selector_value"]) == ("selection", "chain B")
    assert len(pocket["ligand_atom_indices"]) == 22  # the whole second dipeptide
    with pytest.raises(ValueError, match="differs from the saved target"):
        run_workflow(parse_arguments(["--workdir", str(work), "--monitor-selection", "chain A"]),
                     log=quiet)  # fmt: skip
    rows = p.monitor_csv.read_text(encoding="utf-8").splitlines()
    assert len(rows) == 3 and rows[-1].endswith("true")
    run_workflow(parse_arguments(["--workdir", str(work)]), log=quiet)  # stays stopped
    assert p.monitor_csv.read_text(encoding="utf-8").splitlines() == rows


@pytest.mark.slow
def test_solvate_false_runs_the_input_as_it_is(tmp_path, dipeptide):
    from boonza.build import neutralize, solvate

    built = neutralize(solvate(boonza.load(dipeptide), thickness=8.0), concentration=0.15)
    path = tmp_path / "built.dms"
    boonza.save(built, path)
    args = parse_arguments([str(path), "--no-solvate"])
    assert args.solvate == "none"  # --no-solvate is the alias
    assert parse_arguments(["x"]).solvate == "box"
    assert parse_arguments(["x", "--solvate", "fill"]).solvate == "fill"
    toml = tmp_path / "old.toml"
    toml.write_text("solvate = false\n", encoding="utf-8")  # a boolean, from before fill was a mode
    assert config.load_configuration(toml)["solvate"] == "none"
    lines = []
    out, info = build_system(args, tmp_path, log=lines.append)
    assert out.natoms == built.natoms  # no water or ions added
    assert np.allclose(out.cell, built.cell)
    assert abs(out.atoms["charge"].sum()) < 1e-6
    assert any(line.startswith("System: ") for line in lines)
    assert info["components"][0]["production_atom_indices"][:2] == [0, 1]
    lines.clear()  # settings that no longer apply are named
    build_system(parse_arguments([str(path), "--no-solvate", "--saltM", "0.2"]), tmp_path,
                 log=lines.append)  # fmt: skip
    assert any("saltM is not used" in line for line in lines)
    with pytest.raises(ValueError, match="needs a periodic cell"):
        build_system(parse_arguments([str(dipeptide), "--no-solvate"]), tmp_path, log=quiet)


@pytest.mark.slow
def test_solvate_fill_uses_the_inputs_own_box(tmp_path, dipeptide):
    s = boonza.load(dipeptide)
    s.cell = np.diag([34.0, 34.0, 34.0])
    s.positions = s.positions - s.positions.mean(0)
    path = tmp_path / "boxed.dms"
    boonza.save(s, path)
    lines = []
    out, _ = build_system(parse_arguments([str(path), "--solvate", "fill", "--saltM", "0"]),
                          tmp_path, log=lines.append)  # fmt: skip
    assert np.allclose(np.diag(out.cell), 34.0)  # the input's own box, not a new one
    assert len(out.select("water").ids) > 300  # its empty space is filled
    assert any("Filled the input's box" in line for line in lines)
    lines.clear()  # padding does not apply, and is named
    build_system(parse_arguments([str(path), "--solvate", "fill", "--padding-nm", "1.5"]),
                 tmp_path, log=lines.append)  # fmt: skip
    assert any("padding_nm is not used" in line for line in lines)
    with pytest.raises(ValueError, match="needs a periodic cell"):
        build_system(parse_arguments([str(dipeptide), "--solvate", "fill"]), tmp_path, log=quiet)
    s.cell = np.array([[34.0, 0, 0], [3.0, 34.0, 0], [0, 0, 34.0]])
    boonza.save(s, path)
    with pytest.raises(ValueError, match="rectangular cell"):
        build_system(parse_arguments([str(path), "--solvate", "fill"]), tmp_path, log=quiet)


@pytest.mark.slow
def test_barostat_choices(tmp_path, dipeptide):
    a = parse_arguments(["x", "--barostat", "membrane", "--surface-tension", "20"])
    assert (a.barostat, a.surface_tension) == ("membrane", 20.0)
    assert parse_arguments(["x"]).barostat == "isotropic"
    with pytest.raises(SystemExit):  # a tension without the barostat that uses it
        parse_arguments(["x", "--surface-tension", "20"])
    work = tmp_path / "mb"
    run_workflow(parse_arguments([str(dipeptide), "--workdir", str(work), *SHORT,
                                  "--barostat", "membrane"]), log=quiet)  # fmt: skip
    xml = RunPaths(work).system_xml.read_text(encoding="utf-8")
    assert "MonteCarloMembraneBarostat" in xml
    along = tmp_path / "ax"  # z alone: x and y do not move
    run_workflow(parse_arguments([str(dipeptide), "--workdir", str(along), *SHORT,
                                  "--barostat", "axial"]), log=quiet)  # fmt: skip
    import openmm

    system = openmm.XmlSerializer.deserialize(RunPaths(along).system_xml.read_text("utf-8"))
    (b,) = [f for f in system.getForces() if isinstance(f, openmm.MonteCarloAnisotropicBarostat)]
    assert (b.getScaleX(), b.getScaleY(), b.getScaleZ()) == (False, False, True)
    with pytest.raises(SystemExit):  # a tension is the membrane barostat's
        parse_arguments(["x", "--barostat", "axial", "--surface-tension", "20"])
    dry = tmp_path / "nvt"
    run_workflow(parse_arguments([str(dipeptide), "--workdir", str(dry), *SHORT,
                                  "--barostat", "none"]), log=quiet)  # fmt: skip
    assert "Barostat" not in RunPaths(dry).system_xml.read_text(encoding="utf-8")


def test_openmm_xml_route_builds(tmp_path, dipeptide):
    args = parse_arguments([str(dipeptide), "-f", "amber19/protein.ff19SB.xml", "-f",
                            "amber19/tip3p.xml", "--padding-nm", "0.8"])  # fmt: skip
    lines = []
    s, info = build_system(args, tmp_path, log=lines.append)
    assert lines[0] == "Force fields: amber19/protein.ff19SB.xml, amber19/tip3p.xml"
    assert info["components"][0]["classification"] == "standard"
    assert {"stretch_harm", "angle_harm", "dihedral_trig", "nonbonded"} <= set(s.table_names)
    assert abs(s.atoms["charge"].sum()) < 1e-6


@needs_amber
def test_ligand_gets_gaff2_templates(tmp_path, dipeptide):
    s = boonza.load(dipeptide)
    bnz = boonza.from_smiles("c1ccccc1", name="BNZ")
    bnz.positions = bnz.positions + s.positions.mean(0) + np.array([6.5, 0.0, 0.0])
    s.append(bnz)
    path = tmp_path / "complex.dms"
    boonza.save(s, path)
    assert AMBERHOME is not None  # found through $AMBERHOME or PATH, as gaff2_patch finds it
    args = parse_arguments([str(path), "--padding-nm", "0.8"])
    out, info = build_system(args, tmp_path, log=quiet)
    assert [c["ligand_id"] for c in info["components"]] == [None, "ligand-0"]
    assert (tmp_path / "gaff2_patch" / "templates").is_file()
    lig = info["components"][1]["production_atom_indices"]
    assert abs(out.atoms["charge"][lig].sum()) < 1e-6


def test_load_input_gathers_split_residues(tmp_path):
    """Preparation tools write the hydrogens they add at the end of the file,
    which splits a residue in two; OpenMM refuses such a topology."""
    from boonza.md.prepare import load_input

    s = boonza.peptide("AAA")  # every heavy atom first, then every hydrogen
    res = s.atoms["residue"]
    assert 1 + np.count_nonzero(np.diff(res) != 0) > s.nresidues  # split as written
    path = tmp_path / "split.mae"
    boonza.save(s, path)
    with pytest.raises(ValueError, match="contiguous"):
        boonza.to_openmm(boonza.load(path))

    said = []
    got = load_input(path, log=said.append)
    out = got.atoms["residue"]
    assert 1 + np.count_nonzero(np.diff(out) != 0) == got.nresidues == s.nresidues
    assert got.natoms == s.natoms and got.nbonds == s.nbonds
    assert np.allclose(s.positions[got.atoms["md_index"] - 1], got.positions)
    assert said and "3 residue(s)" in said[0]
    top, _, _ = boonza.to_openmm(got)
    assert top.getNumAtoms() == s.natoms and top.getNumResidues() == s.nresidues


def test_split_residue_input_keeps_its_recorded_indices(tmp_path, dipeptide):
    """A file that keeps a residue in pieces is gathered, so the input's own
    order is no longer its order in the file; what components.json records
    must still point at the same atoms."""
    from boonza.md.prepare import load_input

    s = boonza.load(dipeptide)  # move the first residue's hydrogens to the end,
    first = s.atoms["residue"] == 0  # the way preparation tools write added ones
    moved = np.flatnonzero(first & (s.atoms["anum"] == 1))
    s.reorder_atoms(np.concatenate([np.setdiff1d(np.arange(s.natoms), moved), moved]))
    path = tmp_path / "split.mae"
    boonza.save(s, path)

    lines = []
    out, info = build_system(parse_arguments([str(path), "--saltM", "0"]), tmp_path,
                             log=lines.append)  # fmt: skip
    assert any("Gathered the atoms of 1 residue(s)" in line for line in lines)
    loaded = load_input(path)
    for c in info["components"]:
        a = np.asarray(c["input_atom_indices"])
        b = np.asarray(c["production_atom_indices"])
        assert (loaded.atoms["name"][a] == out.atoms["name"][b]).all()
        assert (loaded.atoms["anum"][a] == out.atoms["anum"][b]).all()


@pytest.mark.slow
def test_every_run_writes_what_a_viewer_opens(tmp_path, dipeptide):
    """view.dms is the file to open whatever the model, so one command line looks
    at any run: `vizard $D/view.dms $D/trajectory.dcd`.  An all-atom box has
    nothing to leave out of it -- no elastic network a viewer would draw as a
    hairball -- so its view is the solvated system itself, atom for atom and in
    the same order, which is what makes the trajectory line up with it."""
    work = tmp_path / "view"
    run_workflow(parse_arguments([str(dipeptide), "--workdir", str(work), *SHORT]), log=quiet)
    p = RunPaths(work)
    assert p.view_dms.is_file() and p.view_mae.is_file()
    view, solvated = boonza.load(p.view_dms), boonza.load(p.solvated_dms)
    assert view.natoms == solvated.natoms and view.nbonds == solvated.nbonds
    assert [str(n) for n in view.atoms["name"]] == [str(n) for n in solvated.atoms["name"]]
    assert np.allclose(np.asarray(view.positions), np.asarray(solvated.positions))


@pytest.mark.slow
def test_every_run_says_how_far_it_got(tmp_path, dipeptide):
    """status.json is not only for watched runs: 'has this finished, and where is it'
    should be one file to read whether or not a ligand is being followed."""
    work = tmp_path / "plain"
    run_workflow(parse_arguments([str(dipeptide), "--workdir", str(work), *SHORT]), log=quiet)
    p = RunPaths(work)
    doc = json.loads(p.status_json.read_text(encoding="utf-8"))
    assert doc["outcome"] == "target_reached"
    assert doc["early_stop_enabled"] is False
    assert doc["final_production_time_ns"] == pytest.approx(0.002)
    assert doc["final_production_step"] == 1000
    assert "ligand_id" not in doc and "consecutive_detached_count" not in doc
    assert not p.pocket_json.exists() and not p.monitor_csv.exists()  # those stay for the monitor

    longer = [*SHORT]  # resuming to a further target says so, from the same file
    longer[longer.index("--production-ns") + 1] = "0.004"
    run_workflow(parse_arguments(["--workdir", str(work), *longer]), log=quiet)
    doc = json.loads(p.status_json.read_text(encoding="utf-8"))
    assert doc["final_production_time_ns"] == pytest.approx(0.004)
    assert doc["target_production_ns"] == 0.004


def test_the_status_is_replaced_whole(tmp_path, monkeypatch):
    """A kill at the walltime used to catch the status file truncated and not yet
    written, and every later link of the chain then died reading its 0 bytes while
    the checkpoint beside it was fine. The write leaves no such window."""
    status = tmp_path / "status.json"
    monitor.write_status(status, {"outcome": "running", "final_production_step": 1000})
    seen = []

    def interrupted(*a, **k):  # a kill between writing the new file and the rename
        seen.append(json.loads(status.read_text(encoding="utf-8")))
        raise KeyboardInterrupt

    monkeypatch.setattr("os.replace", interrupted)
    with pytest.raises(KeyboardInterrupt):
        monitor.write_status(status, {"outcome": "target_reached", "final_production_step": 2000})
    assert seen == [{"outcome": "running", "final_production_step": 1000}]  # the old one, whole
    assert monitor.load_status(status)["final_production_step"] == 1000


def test_an_unreadable_status_says_what_to_do(tmp_path):
    """The one that was left behind read as 'Expecting value: line 1 column 1', which
    says nothing about which file, or that the run is recoverable."""
    status = tmp_path / "status.json"
    status.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="performance.csv") as e:
        monitor.load_status(status)
    assert "status.json" in str(e.value) and "0 bytes" in str(e.value)
    assert monitor.load_status(tmp_path / "absent.json") is None  # no file is still no status


@needs_amber  # two_ligands is parameterized with GAFF2
def test_a_watched_run_resumed_unwatched_keeps_what_it_found(tmp_path, two_ligands):
    # seeded: without one the velocities differ every run, so whether the ligand
    # reads as detached in two picoseconds is a coin toss, and this asserts what
    # the record says afterwards
    work = tmp_path / "was_watched"
    argv = [str(two_ligands), "--workdir", str(work), *SHORT, "--seed", "1", "--early-stop",
            "--monitor-ligand", "ligand-0", "--pocket-cutoff-nm", "0.8"]  # fmt: skip
    run_workflow(parse_arguments(argv), log=quiet)
    watched = json.loads(RunPaths(work).status_json.read_text(encoding="utf-8"))
    assert watched["early_stop_enabled"] is True and watched["ligand_id"] == "ligand-0"

    longer = [*SHORT]
    longer[longer.index("--production-ns") + 1] = "0.004"
    run_workflow(parse_arguments(["--workdir", str(work), *longer, "--no-early-stop"]), log=quiet)
    doc = json.loads(RunPaths(work).status_json.read_text(encoding="utf-8"))
    # the messages carry the record, so a failure here says what it found
    assert doc["early_stop_enabled"] is False, doc  # no longer watched
    assert doc["ligand_id"] == "ligand-0", doc  # but what it was watching is not forgotten
    assert doc["consecutive_detached_count"] == 0, doc
    assert doc["outcome"] in ("target_reached", "detached"), doc


@needs_amber
def test_a_detached_run_resumed_unwatched_keeps_what_it_found(tmp_path, two_ligands):
    """The other way this can go: the ligand really did leave, and then the run is
    resumed without early stop. What it found should survive that."""
    work = tmp_path / "detached"
    argv = [str(two_ligands), "--workdir", str(work), *SHORT, "--seed", "1", "--early-stop",
            "--monitor-ligand", "ligand-0", "--detach-cutoff-nm", "0.001",
            "--contact-cutoff-nm", "0.001", "--confirmation-checks", "1",
            "--monitor-interval-ns", "0.001", "--pocket-cutoff-nm", "0.8"]  # fmt: skip
    # the monitor interval matters: it defaults to 0.1 ns, and the run is 0.002
    run_workflow(parse_arguments(argv), log=quiet)
    gone = json.loads(RunPaths(work).status_json.read_text(encoding="utf-8"))
    assert gone["outcome"] == "detached", gone  # by construction: nothing counts as contact
    assert gone["ligand_id"] == "ligand-0" and gone["early_stop_enabled"] is True, gone

    longer = [*SHORT]
    longer[longer.index("--production-ns") + 1] = "0.004"
    run_workflow(parse_arguments(["--workdir", str(work), *longer, "--no-early-stop"]), log=quiet)
    doc = json.loads(RunPaths(work).status_json.read_text(encoding="utf-8"))
    assert doc["early_stop_enabled"] is False, doc
    assert doc["ligand_id"] == "ligand-0", doc  # what it found is not forgotten
    assert doc["outcome"] == "target_reached", doc  # and it ran on to the new target
    assert doc["final_production_time_ns"] == pytest.approx(0.004), doc


@pytest.mark.slow
def test_the_barostat_carries_the_seed(tmp_path, dipeptide):
    """The barostat draws its volume moves from its own generator, and one added
    to a context that already exists does not keep the seed it was given -- so an
    NPT run differed every time however it was seeded. It goes into the system
    before the context is made, asleep, and is woken when NPT starts."""
    import openmm as mm
    from openmm import unit

    from boonza.md.run import _barostat, _wake_barostat

    args = parse_arguments(["x", "--seed", "7"])
    asleep = _barostat(args, mm, unit, every=0)
    assert asleep.getFrequency() == 0 and asleep.getRandomNumberSeed() == 7
    system = mm.System()
    system.addForce(asleep)
    _wake_barostat(system, mm)
    assert system.getForce(0).getFrequency() == 25  # and the same object, so the same stream
    assert system.getForce(0).getRandomNumberSeed() == 7
    with pytest.raises(ValueError, match="no barostat"):
        _wake_barostat(mm.System(), mm)

    work = tmp_path / "seeded"  # and it reaches the system a restart is built from
    run_workflow(parse_arguments([str(dipeptide), "--workdir", str(work), *SHORT,
                                  "--seed", "7"]), log=quiet)  # fmt: skip
    written = RunPaths(work).system_xml.read_text(encoding="utf-8")
    barostat = [x for x in written.split("<Force") if "MonteCarloBarostat" in x][0]
    assert 'randomSeed="7"' in barostat and 'frequency="25"' in barostat


MARTINI_SHORT = ["--platform", "CPU", "--equilibration-ns", "0.001",
                 "--equilibration-report-interval-ns", "0.001", "--production-ns", "0.002",
                 "--production-report-interval-ns", "0.001",
                 "--checkpoint-interval-ns", "0.001",
                 "--performance-interval-ns", "0.001"]  # fmt: skip


def test_a_model_brings_its_own_defaults():
    """Martini runs hotter, with a long step and its own cut-off, and takes no
    force field: the parameters come with the beads.  Anything given by hand
    still wins."""
    aa = parse_arguments(["x.pdb"])
    assert (aa.model, aa.temperature, aa.integration_fs) == ("aa", 298.0, 2.0)
    assert aa.forcefields == config.DEFAULT_FORCEFIELDS

    cg = parse_arguments(["x.pdb", "--model", "martini3"])
    assert (cg.integration_fs, cg.cutoff_nm) == (20.0, 1.1)
    assert cg.temperature == aa.temperature  # one default temperature, whatever the model
    assert cg.forcefields == ()

    # defaults < the model's defaults < the command line
    mine = parse_arguments(["x.pdb", "--model", "martini2", "--temperature", "300"])
    assert (mine.temperature, mine.integration_fs) == (300.0, 20.0)


def test_a_model_refuses_what_belongs_to_the_other(tmp_path):
    """An all-atom setting under Martini is an error rather than a silent no-op."""
    with pytest.raises(SystemExit):
        parse_arguments(["x.pdb", "--model", "martini3", "--hmr"])
    with pytest.raises(SystemExit):
        parse_arguments(["x.pdb", "--model", "martini3", "-f", "aa.amber.ff19SB"])
    with pytest.raises(SystemExit):  # and a Martini setting in an all-atom run
        parse_arguments(["x.pdb", "--elastic"])
    with pytest.raises(SystemExit):  # a bilayer is coarse-grained by nature
        parse_arguments(["x.pdb", "--solvate", "membrane", "--upper", "POPC:1"])
    with pytest.raises(SystemExit):  # and it needs to know the lipids
        parse_arguments(["--model", "martini3", "--solvate", "membrane"])


def test_a_settings_file_of_defaults_is_not_a_model_conflict(tmp_path):
    """boonza writes every key into final.toml (and boonza swim into its own
    settings), so a key sitting there at its default must not read as one asked
    for -- that made every swim run fail with 'elastic needs a Martini model'."""
    path = tmp_path / "settings.toml"
    config.write_settings(path, config.settings_of(parse_arguments(["x.pdb"])))
    args = parse_arguments(["x.pdb", "--config", str(path)])
    assert args.model == "aa" and "elastic" in config.load_configuration(path)

    # a value that really differs is still refused
    path.write_text(
        path.read_text(encoding="utf-8").replace("elastic = false", "elastic = true"),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        parse_arguments(["x.pdb", "--config", str(path)])


def test_martini_needs_no_force_field_in_final_toml(tmp_path):
    """A Martini run has no force fields, and 'forcefields = []' would fail the
    settings file's own validation when the run is resumed."""
    args = parse_arguments(["x.pdb", "--model", "martini3"])
    path = tmp_path / "final.toml"
    config.write_settings(path, config.settings_of(args))
    assert "forcefields" not in path.read_text(encoding="utf-8")
    assert config.load_configuration(path)["model"] == "martini3"


@pytest.mark.slow
@pytest.mark.parametrize("model", ["martini2", "martini3"])
def test_boonza_md_runs_a_martini_bilayer(tmp_path, model):
    """A bilayer built from its composition alone -- no input structure --
    equilibrated with the timestep warm-up and run under a membrane barostat."""
    pytest.importorskip("openmm")
    work = tmp_path / "run"
    args = parse_arguments(
        ["--model", model, "--solvate", "membrane", "--upper", "DPPC:1", "--box-nm", "5.5",
         "--barostat", "membrane", "--workdir", str(work), "--seed", "1", *MARTINI_SHORT]
    )  # fmt: skip
    run_workflow(args, log=quiet)

    paths = RunPaths(work)
    assert paths.trajectory_dcd.is_file() and paths.checkpoint.is_file()
    saved = config.load_configuration(paths.final_configuration)
    assert saved["model"] == model
    assert saved["temperature"] == config.DEFAULTS["temperature"]  # shared by every model
    s = boonza.load(paths.solvated_dms)
    names = set(s.residues["name"].tolist())
    assert "DPPC" in names and "W" in names
    # the water is recorded as water, not as 1177 one-bead ions
    info = json.loads(paths.components_json.read_text(encoding="utf-8"))
    assert info["water_molecules"] > 100


@pytest.mark.slow
def test_boonza_md_martinizes_a_protein_and_solvates_it(tmp_path):
    """An all-atom PDB in, a coarse-grained trajectory out.

    1HHO carries haems, oxygens and a phosphate, which Martini cannot map, so
    the selection has to say that the protein alone is meant -- without it the
    run is refused rather than quietly leaving them out.
    """
    pytest.importorskip("openmm")
    work = tmp_path / "run"
    args = parse_arguments(
        ["tests/data/1HHO.pdb", "--model", "martini3", "--elastic", "--padding-nm", "0.8",
         "--cg-selection", "protein", "--gromacs", "--workdir", str(work), "--seed", "1",
         *MARTINI_SHORT]
    )  # fmt: skip
    run_workflow(args, log=quiet)
    s = boonza.load(RunPaths(work).solvated_dms)
    assert s.natoms < 4000  # 1HHO is 4779 atoms all-atom; martinized it is ~680 beads
    assert (work / "martini" / "topol.top").is_file()  # --gromacs: what GROMACS would need


@pytest.mark.slow
def test_a_martini_run_cannot_be_resumed_as_all_atom(tmp_path):
    """system.xml fixes the physics, so changing the model would say one thing
    and run another."""
    pytest.importorskip("openmm")
    work = tmp_path / "run"
    common = ["--solvate", "membrane", "--upper", "DPPC:1", "--box-nm", "5.5",
              "--workdir", str(work), "--seed", "1", *MARTINI_SHORT]  # fmt: skip
    run_workflow(parse_arguments(["--model", "martini3", *common]), log=quiet)
    again = parse_arguments(["--model", "aa", "--workdir", str(work), "--production-ns", "0.003"])
    with pytest.raises(ValueError, match="cannot resume a martini3 run as aa"):
        run_workflow(again, log=quiet)


#: OpenMM's clock adds one step size per step, and a step size such as 0.002 ps
#: has no exact binary form, so the sum falls behind by about this much a step
#: (measured: 0.05 steps by 50 million, 0.34 by 270 million).
CLOCK_DRIFT_PER_STEP = -1.3e-9


def _clocked(steps: int, dt_ps: float, counted: int):
    """A two-particle simulation whose clock reads what OpenMM's would after
    ``steps`` steps, drift included, with its step counter set to ``counted``."""
    mm = pytest.importorskip("openmm")
    from openmm import app, unit

    system = mm.System()
    for _ in range(2):
        system.addParticle(1.0 * unit.amu)
    force = mm.HarmonicBondForce()
    force.addBond(0, 1, 0.15, 1000.0)
    system.addForce(force)
    top = app.Topology()
    residue = top.addResidue("X", top.addChain())
    for name in ("A", "B"):
        top.addAtom(name, app.Element.getBySymbol("C"), residue)
    integrator = mm.LangevinMiddleIntegrator(
        300 * unit.kelvin, 1 / unit.picosecond, dt_ps * unit.picoseconds
    )
    sim = app.Simulation(top, system, integrator, mm.Platform.getPlatformByName("Reference"))
    sim.context.setPositions([[0, 0, 0], [0.15, 0, 0]])
    behind = steps * (1.0 + CLOCK_DRIFT_PER_STEP) * dt_ps
    sim.context.setTime(behind * unit.picoseconds)
    sim.context.setStepCount(counted)
    return sim, integrator.getStepSize()


@pytest.mark.parametrize("steps", [1000, 50_000_000, 269_650_000])
def test_a_long_run_resumes_at_its_own_step(steps):
    """A drifting clock must not look like a different integration_fs: boonza
    once read the checkpoint's time in steps and refused anything more than
    0.01 of a step from whole, which no run past about 50 million steps is."""
    from boonza.md.run import _current_steps

    sim, dt = _clocked(steps, 0.002, counted=steps)
    assert _current_steps(sim, dt) == steps
    raw = sim.context.getState().getTime() / dt  # what the old check measured
    assert steps < 50_000_000 or abs(raw - round(raw)) > 0.01


def test_an_older_checkpoint_counts_production_by_its_clock():
    """Before boonza zeroed OpenMM's step counter at production, the counter
    also held the equilibration steps; the clock, which boonza did zero, is
    then the production step."""
    from boonza.md.run import _current_steps

    production, equilibration = 5_000_000, 50_000
    sim, dt = _clocked(production, 0.002, counted=production + equilibration)
    assert _current_steps(sim, dt) == production


def _cg_complex(gap: float = 5.5):
    """A martinized receptor with a small peptide laid against it, solvated:
    what `boonza md --model martini3 --early-stop` is given."""
    pytest.importorskip("openmm")
    import pathlib

    import boonza
    from boonza.martini import martinize, solvate
    from boonza.martini.build import Martinized
    from boonza.md.prepare import _with_production_indices

    data = pathlib.Path(__file__).parent / "data"
    receptor = martinize(boonza.load(data / "1TEN.pdb").clone("protein"), elastic=True)
    peptide = martinize(boonza.peptide("KLVFF", conformation="extended"), neutral_termini=True)
    middle = receptor.positions.mean(0)
    edge = receptor.positions[np.argmax(np.linalg.norm(receptor.positions - middle, axis=1))]
    out = (edge - middle) / np.linalg.norm(edge - middle)
    peptide.positions = peptide.positions - peptide.positions.mean(0) + edge + gap * out
    box = np.full(3, float(np.ptp(receptor.positions, axis=0).max()) + 25.0)
    shift = box / 2 - middle
    m = solvate(
        Martinized(
            [*receptor.molecules, *peptide.molecules],
            np.vstack([receptor.positions + shift, peptide.positions + shift]),
            np.diag(box),
            [*receptor.names, "PEP"],
            receptor.ss,
            martini=3,
        ),
        box=box,
        salt=0.0,
    )
    s = m.system()
    s.atoms["md_index"] = np.arange(1, s.natoms + 1, dtype=np.int64)
    # the peptide keeps its residues' own names, so it is a component, not a
    # resname: one molecule of its own, after the receptor
    return _with_production_indices(s, s, components(s, []))


@pytest.mark.slow
def test_the_receptor_of_a_coarse_grained_run():
    """A Martini residue has one backbone bead and no N, CA or C to check, so
    the receptor has to be found by that bead; boonza once found none, and
    every target then looked unbound from the first frame."""
    import pathlib

    from boonza.md.monitor import _protein_atoms

    s, _ = _cg_complex()
    assert len(s.select("protein").ids) == 0  # no all-atom backbone to match
    found = _protein_atoms(s)
    beads = ~np.isin([str(x) for x in np.asarray(s.residues["name"])[s.atoms["residue"]]],
                     ["W", "ION"])  # fmt: skip
    assert found.sum() == beads.sum() > 100  # every bead of the receptor and the peptide
    aa = boonza.load(pathlib.Path(__file__).parent / "data" / "1TEN.pdb")
    assert _protein_atoms(aa).sum() == len(aa.select("protein").ids)  # all-atom unchanged


@pytest.mark.slow
def test_early_stop_finds_a_pocket_in_a_coarse_grained_run():
    """The peptide is bound at the start, so the monitor must say so."""
    s, info = _cg_complex()
    peptide = [c for c in info["components"] if len(c["production_atom_indices"]) == 15]
    assert len(peptide) == 1, "the peptide should be a component of its own"
    args = parse_arguments(["x.top", "--model", "martini3", "--early-stop",
                            "--monitor-component", peptide[0]["id"]])  # fmt: skip
    pos, box = np.asarray(s.positions) / 10.0, np.asarray(s.cell) / 10.0
    watched = monitor.initialize(s, pos, box, info, args)
    assert len(watched.pocket_atom_indices) >= 2
    assert len(watched.pocket_residues) >= 1
    assert watched.initial_contact_count > 0

    # the all-atom distance sees less of the same pocket, or none of it: where
    # exactly it falls depends on the structure, so only the order is asserted
    tight = parse_arguments(["x.top", "--model", "martini3", "--early-stop",
                             "--monitor-component", peptide[0]["id"],
                             "--pocket-cutoff-nm", "0.5"])  # fmt: skip
    try:
        smaller = len(monitor.initialize(s, pos, box, info, tight).pocket_atom_indices)
    except ValueError as e:  # nothing within 0.5 nm at all: the target reads as unbound
        assert "not bound at the start" in str(e)
        smaller = 0
    assert smaller < len(watched.pocket_atom_indices)


def test_martini_measures_contacts_at_bead_distances():
    """Beads of residues packed against each other sit about 0.53 nm apart,
    where all-atom heavy atoms touch at 0.4, so the monitor's distances move
    out with them -- and anything given by hand still wins."""
    cg = parse_arguments(["x.pdb", "--model", "martini3"])
    assert (cg.pocket_cutoff_nm, cg.contact_cutoff_nm, cg.detach_cutoff_nm) == (0.8, 0.7, 1.2)
    aa = parse_arguments(["x.pdb"])
    assert (aa.pocket_cutoff_nm, aa.contact_cutoff_nm, aa.detach_cutoff_nm) == (0.5, 0.5, 0.8)
    asked = parse_arguments(["x.pdb", "--model", "martini2", "--contact-cutoff-nm", "0.5"])
    assert asked.contact_cutoff_nm == 0.5 and asked.pocket_cutoff_nm == 0.8


def test_an_elastic_network_springs_the_beads_it_is_given():
    """Springs between selected beads, at the distances the structure starts with.

    What Martini calls a rubber band, for a model that has none: SIRAH holds its
    fold with torsions, so a network has to be added at run time rather than built
    into a topology.  The springs are forces and no part of the topology, so a
    held pair keeps every nonbonded interaction it had -- which is what GROMACS
    bond type 6 is for, and why Martini 2.2 uses it.
    """
    import openmm as mm

    s = boonza.peptide("AAAAAAAA")
    ca = np.asarray(s.select("name CA").ids, int)
    assert len(ca) == 8
    system = mm.System()
    for _ in range(s.natoms):
        system.addParticle(12.0)
    n = restraints.add_elastic_network(system, s, "name CA", upper_nm=0.9, k_kj=500.0,
                                      res_min_dist=2)  # fmt: skip
    # every CA pair within 9 A that is more than two residues apart, and no other
    xyz = np.asarray(s.positions, float)[ca] / 10.0
    resid = np.array([s.atom(int(a)).residue.resid for a in ca])
    want = sum(1 for i in range(len(ca)) for j in range(i + 1, len(ca))
               if abs(resid[i] - resid[j]) > 2
               and 0.05 <= np.linalg.norm(xyz[i] - xyz[j]) <= 0.9)  # fmt: skip
    assert n == want > 0
    (force,) = [f for f in system.getForces() if isinstance(f, mm.HarmonicBondForce)]
    assert force.getName() == "ElasticNetwork"
    # at the starting geometry every spring sits at its own rest length, so the
    # network costs nothing until the fold moves
    ctx = mm.Context(system, mm.VerletIntegrator(0.001),
                     mm.Platform.getPlatformByName("Reference"))  # fmt: skip
    ctx.setPositions(s.positions / 10)
    assert ctx.getState(getEnergy=True).getPotentialEnergy()._value == pytest.approx(0.0, abs=1e-6)
    # and it springs back when one is pulled
    moved = np.array(s.positions, float)
    moved[ca[0]] += [2.0, 0.0, 0.0]
    ctx.setPositions(moved / 10)
    assert ctx.getState(getEnergy=True).getPotentialEnergy()._value > 1.0

    # it holds only what it is given, and nothing within res_min_dist residues
    bare = mm.System()
    for _ in range(s.natoms):
        bare.addParticle(12.0)
    assert restraints.add_elastic_network(bare, s, "name CA", upper_nm=0.3) == 0  # too close
    held = {frozenset(force.getBondParameters(k)[:2]) for k in range(force.getNumBonds())}
    assert all(set(p) <= set(ca.tolist()) for p in held)  # CA only


@pytest.mark.slow
def test_the_elastic_network_leaves_out_what_is_already_close():
    """A pair closer than `lower_nm` is held by the force field already; a
    spring there only stiffens what it says, so it is not worth adding."""
    import openmm as mm

    import boonza
    from boonza.md.restraints import add_elastic_network

    s = boonza.peptide("A" * 16)

    def springs(lower_nm):
        fresh = mm.System()
        for _ in range(s.natoms):
            fresh.addParticle(1.0)
        return add_elastic_network(fresh, s, "name CA", lower_nm=lower_nm, upper_nm=1.2,
                                   res_min_dist=0)  # fmt: skip

    assert springs(0.05) > springs(0.5) > 0


def test_pseudopeptide_reaches_gaff2(tmp_path, dipeptide, monkeypatch):
    """--pseudopeptide (or pseudopeptide in the TOML) is what gaff2_patch is given: off
    unless asked, "protein" for the bare flag; a Martini run refuses it."""
    from boonza import gaff

    assert config.PSEUDOPEPTIDE == gaff.PSEUDOPEPTIDE
    s = boonza.load(dipeptide)
    lig = boonza.from_smiles("CC(=O)N[C@@H](C)C(=O)NCc1ccccc1", name="LIG")
    lig.positions = lig.positions + s.positions.mean(0) + np.array([9.0, 0.0, 0.0])
    s.append(lig)
    path = tmp_path / "complex.dms"
    boonza.save(s, path)
    given = []

    class Stop(Exception):
        pass

    def patch(*a, **kw):
        given.append(kw["pseudopeptide"])
        raise Stop

    monkeypatch.setattr(gaff, "gaff2_patch", patch)
    toml = tmp_path / "md.toml"
    toml.write_text('pseudopeptide = "types"\n', encoding="utf-8")
    for argv, want in (([], "off"), (["--pseudopeptide"], "protein"),
                       (["--pseudopeptide", "types"], "types"),
                       (["--config", str(toml)], "types")):  # fmt: skip
        with pytest.raises(Stop):
            build_system(parse_arguments([str(path), *argv]), tmp_path / "w", log=quiet)
        assert given[-1] == want
    with pytest.raises(SystemExit):
        parse_arguments(["x.pdb", "--model", "martini3", "--pseudopeptide"])
    with pytest.raises(SystemExit):
        parse_arguments(["x.pdb", "--pseudopeptide", "on"])


def test_charge_geometry_reaches_gaff2(tmp_path, dipeptide, monkeypatch):
    """--charge-geometry (or charge_geometry in the TOML) is what gaff2_patch is given,
    and is recorded; optimized unless asked; a Martini run refuses it."""
    from boonza import gaff

    assert config.CHARGE_GEOMETRIES == gaff.CHARGE_GEOMETRIES
    s = boonza.load(dipeptide)
    bnz = boonza.from_smiles("c1ccccc1", name="BNZ")
    bnz.positions = bnz.positions + s.positions.mean(0) + np.array([6.5, 0.0, 0.0])
    s.append(bnz)
    path = tmp_path / "complex.dms"
    boonza.save(s, path)
    given = []

    class Stop(Exception):
        pass

    def patch(*a, **kw):
        given.append(kw["charge_geometry"])
        raise Stop

    monkeypatch.setattr(gaff, "gaff2_patch", patch)
    toml = tmp_path / "md.toml"
    toml.write_text('charge_geometry = "reference"\n', encoding="utf-8")
    for argv, want in (([], "optimized"), (["--charge-geometry", "reference"], "reference"),
                       (["--config", str(toml)], "reference")):  # fmt: skip
        with pytest.raises(Stop):
            build_system(parse_arguments([str(path), *argv]), tmp_path / want, log=quiet)
        assert given[-1] == want
    with pytest.raises(SystemExit):
        parse_arguments(["x.pdb", "--model", "martini3", "--charge-geometry", "reference"])
    with pytest.raises(SystemExit):
        parse_arguments(["x.pdb", "--charge-geometry", "fast"])


def test_the_opm_option_is_gone_and_old_configurations_still_read():
    """--opm put the protein's own z = 0 at the midplane and did nothing else, under a
    name that promised an orientation; --shift-nm sets the depth.  A run written while
    it existed names it in its settings, and reads."""
    from boonza.md import config

    assert "opm" not in config.DEFAULTS and "opm" in config.RETIRED
    kept = config.check_settings({"opm": False, "temperature": 310.0}, "run.toml")
    assert "opm" not in kept and kept["temperature"] == 310.0
    with pytest.raises(SystemExit):
        config.build_parser().parse_args(["x.pdb", "--opm"])


@pytest.mark.slow
@pytest.mark.parametrize(
    "extra, shape, lipids",
    [
        (["--upper", "POPC:40,POPS:4", "--lower", "POPC:36", "--lipid-numbers"], "bilayer",
         [{"POPC": 40, "POPS": 4}, {"POPC": 36}]),
        (["--upper", "POPC:1", "--membrane-shape", "trilayer", "--between", "TO:1", "--between-nm",
          "4", "--size-nm", "5", "--lipid-itp", "martini3.lipidome"], "trilayer", None),
        (["--upper", "POPC:1", "--membrane-shape", "vesicle", "--radius-nm", "4"], "vesicle", None),
        (["--upper", "POPC:1", "--membrane-shape", "tube", "--radius-nm", "4", "--length-nm", "5"],
         "tube", None),
    ],
)  # fmt: skip
def test_boonza_md_builds_what_the_membrane_builder_builds(tmp_path, extra, shape, lipids):
    """Every membrane the viewer's builder can be asked for, boonza md can: a trilayer,
    a vesicle, a tube, the lipids counted out.  Both build with boonza.membrane."""
    from boonza.md.prepare import build_system

    args = parse_arguments(["--model", "martini3", "--solvate", "membrane", *extra,
                            "--workdir", str(tmp_path / "run")])  # fmt: skip
    s, _ = build_system(args, tmp_path / "run", quiet)
    names = set(s.residues["name"].tolist())
    assert "POPC" in names and "W" in names and ("TO" in names) == (shape == "trilayer")
    if lipids:  # counted out: exactly these, the size theirs
        n = lambda name: len(s.select(f"resname {name} and name PO4").ids)  # noqa: E731
        assert n("POPC") == 76 and n("POPS") == 4
        assert s.cell[0, 0] == pytest.approx(np.sqrt(44 * 60.0), abs=0.01)


def test_boonza_md_refuses_membrane_options_that_do_not_go_together(capsys):
    for extra, message in (
        (["--lipid-numbers", "--size-nm", "8"], "leave size_nm out"),
        (["--membrane-shape", "vesicle", "--lipid-numbers"], "not lipid_numbers"),
        (["--membrane-shape", "trilayer"], "go together"),
        (["--between", "TO:1"], "go together"),
        (["--membrane-shape", "tube", "--barostat", "membrane"], "takes 'isotropic'"),
    ):
        with pytest.raises(SystemExit):
            parse_arguments(["--model", "martini3", "--solvate", "membrane", "--upper", "POPC:1",
                             *extra])  # fmt: skip
        assert message in capsys.readouterr().err


@pytest.mark.slow
def test_hardware_csv_gains_a_row_per_execution(tmp_path, dipeptide):
    """hardware.csv says what each execution ran on: one row as the run starts, another
    when it resumes, so a chained run on mixed hardware can be told apart afterwards."""
    import csv as _csv

    from boonza.md import hardware

    work = tmp_path / "run"
    run_workflow(parse_arguments([str(dipeptide), "--workdir", str(work), *SHORT]), log=quiet)
    p = RunPaths(work)
    rows = list(_csv.DictReader(open(p.hardware_csv, encoding="utf-8")))
    assert len(rows) == 1
    assert list(rows[0]) == list(hardware.FIELDS)
    assert rows[0]["host"] and rows[0]["platform"] and rows[0]["openmm"]
    assert int(rows[0]["cpus"]) >= 1
    # resuming appends rather than replacing: the first execution is still there
    run_workflow(parse_arguments([str(dipeptide), "--workdir", str(work), *SHORT]), log=quiet)
    again = list(_csv.DictReader(open(p.hardware_csv, encoding="utf-8")))
    assert len(again) == 2
    assert again[0] == rows[0]
    assert again[1]["started"] >= rows[0]["started"]


def test_hardware_describes_the_machine_without_a_context():
    """A run that stops before it builds a simulation still says where it was."""
    from boonza.md import hardware

    row = hardware.describe()
    assert row["host"] and row["cpus"] and row["openmm"]
    assert row["platform"] == "" and row["device"] == ""


# -- GrimeMadsen (model = "gm"): a system built by boonza.grimemadsen, run as it is

GM_SHORT = ["--platform", "CPU", "--equilibration-ns", "0.01",
            "--equilibration-report-interval-ns", "0.005", "--production-ns", "0.02",
            "--production-report-interval-ns", "0.01", "--checkpoint-interval-ns", "0.01",
            "--performance-interval-ns", "0.01", "--seed", "1"]  # fmt: skip


@pytest.fixture(scope="module")
def gm_bilayer(tmp_path_factory):

    path = tmp_path_factory.mktemp("gm") / "bilayer.dms"
    boonza.save(
        boonza.bilayer({"PL": 9, "DG": 1}, size=60.0, temperature=298.0, model="wen2025"), path
    )
    return path


def test_gm_brings_the_model_s_own_settings():
    """A 50 fs step, a thermostat of 100 ps and 0 bar, as the model is run; nothing of
    water, cutoffs or Lennard-Jones, which it has none of."""
    a = parse_arguments(["x.dms", "--model", "gm"])
    assert (a.integration_fs, a.friction_per_ps, a.pressure) == (50.0, 0.01, 0.0)
    assert a.solvate == "none" and a.forcefields == ()
    assert a.cutoff_nm is None and a.dispersion_correction is None and a.lj_switch is None
    assert a.temperature == config.TEMPERATURE  # boonza md's, which the system must match
    saved = config.settings_of(a)
    assert saved["friction_per_ps"] == 0.01 and "cutoff_nm" not in saved
    for wrong in (["--hmr"], ["--solvate", "box"], ["--cutoff-nm", "1.5"], ["--elastic"],
                  ["--upper", "POPC:1"], ["--termini", "Neutral"], ["--rem"],
                  ["--early-stop", "--monitor-ligand", "ligand-0"], ["--saltM", "0.1"],
                  ["--dihedral-restraint", "bb"], ["--pressure", "-1"]):  # fmt: skip
        with pytest.raises(SystemExit):
            parse_arguments(["x.dms", "--model", "gm", *wrong])


def test_gm_leaves_every_other_model_as_it_was():
    """friction_per_ps is gm's alone: unset, and so written nowhere, for every other
    model, which keeps its 1/ps; and their membrane barostat keeps z free."""
    import openmm as mm
    from openmm import unit

    from boonza.md.run import _barostat

    for argv in (["x.pdb"], ["x.pdb", "--model", "martini3"], ["x.pdb", "--model", "martini2"],
                 ["x.pdb", "--model", "sirah"],
                 ["x.pdb", "--model", "martini3", "--structure-bias", "go"]):  # fmt: skip
        a = parse_arguments(argv)
        assert a.friction_per_ps is None and "friction_per_ps" not in config.settings_of(a)
        with pytest.raises(SystemExit):
            parse_arguments([*argv, "--friction-per-ps", "0.5"])
    aa = parse_arguments(["x.pdb", "--barostat", "membrane"])
    assert _barostat(aa, mm, unit).getZMode() == mm.MonteCarloMembraneBarostat.ZFree
    g = parse_arguments(["x.dms", "--model", "gm", "--barostat", "membrane"])
    assert _barostat(g, mm, unit).getZMode() == mm.MonteCarloMembraneBarostat.ZFixed


def test_a_saved_frame_has_each_molecule_whole_in_the_box():
    """A frame boonza md saves is wrapped as its trajectory is: a bonded pair outside a
    periodic box comes back inside it, still whole; without a box it stays where it is."""
    import openmm as mm
    from openmm import app

    from boonza.md.run import _frame_state

    for periodic in (True, False):
        system = mm.System()
        system.setDefaultPeriodicBoxVectors(mm.Vec3(2, 0, 0), mm.Vec3(0, 2, 0), mm.Vec3(0, 0, 2))
        bond = mm.HarmonicBondForce()
        bond.addBond(system.addParticle(1.0), system.addParticle(1.0), 0.1, 1000.0)
        bond.setUsesPeriodicBoundaryConditions(periodic)
        system.addForce(bond)
        sim = app.Simulation(app.Topology(), system, mm.VerletIntegrator(0.001),
                             mm.Platform.getPlatformByName("Reference"))  # fmt: skip
        sim.context.setPositions([mm.Vec3(2.65, -1.0, 4.5), mm.Vec3(2.75, -1.0, 4.5)])
        xyz = _frame_state(sim).getPositions(asNumpy=True)._value
        assert np.linalg.norm(xyz[1] - xyz[0]) == pytest.approx(0.1)
        if periodic:
            assert ((xyz.mean(0) >= 0) & (xyz.mean(0) < 2)).all()
        else:
            assert xyz[0] == pytest.approx([2.65, -1.0, 4.5])


@pytest.mark.slow
def test_boonza_md_runs_a_gm_membrane(tmp_path, gm_bilayer):
    """The system runs as boonza.grimemadsen.simulation would run it -- the same forces,
    a 50 fs step, a 0.01/ps thermostat, x and y coupled with z fixed -- with boonza md's
    checkpoints, status and resume; and its saved frames have each lipid whole in the box,
    though it began half a box over."""
    import openmm as mm

    from boonza import grimemadsen as gm

    shifted = boonza.load(gm_bilayer)
    shifted.positions = shifted.positions + np.diag(shifted.cell) * [0.5, 0.5, 0.0]
    start = tmp_path / "shifted.dms"
    boonza.save(shifted, start)
    work = tmp_path / "run"
    argv = [str(start), "--model", "gm", "--barostat", "membrane", "--workdir", str(work)]
    run_workflow(parse_arguments([*argv, *GM_SHORT]), log=quiet)
    p = RunPaths(work)
    for frame in (p.equilibrated_dms, p.final_dms):
        saved = boonza.load(frame)
        box = np.diag(saved.cell)
        lipid = np.asarray(saved.atoms["residue"])
        for r in np.unique(lipid):
            xyz = saved.positions[lipid == r]
            assert (np.ptp(xyz, axis=0) < box / 2).all()
            assert ((xyz.mean(0) >= 0) & (xyz.mean(0) < box)).all()
    status = json.loads(p.status_json.read_text())
    assert status["outcome"] == "target_reached" and status["final_production_step"] == 400
    integrator = mm.XmlSerializer.deserialize(p.integrator_xml.read_text())
    assert integrator.getStepSize()._value == pytest.approx(0.05)
    assert integrator.getFriction()._value == pytest.approx(0.01)
    system = mm.XmlSerializer.deserialize(p.system_xml.read_text())
    baro = [f for f in system.getForces() if isinstance(f, mm.MonteCarloMembraneBarostat)]
    assert baro and baro[0].getZMode() == mm.MonteCarloMembraneBarostat.ZFixed
    assert baro[0].getDefaultPressure()._value == 0.0
    # the same energy as gm.simulation's system, at the same positions
    s = boonza.load(p.final_dms)
    ref = gm.simulation(boonza.load(gm_bilayer), temperature=298.0, platform="Reference")
    ref.context.setPeriodicBoxVectors(*(s.cell / 10.0))
    ref.context.setPositions(s.positions / 10.0)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    ctx.setPeriodicBoxVectors(*(s.cell / 10.0))
    ctx.setPositions(s.positions / 10.0)
    mine = ctx.getState(getEnergy=True).getPotentialEnergy()._value
    theirs = ref.context.getState(getEnergy=True).getPotentialEnergy()._value
    assert mine == pytest.approx(theirs, rel=1e-9)
    # resumed from its checkpoint to a longer target
    longer = [*GM_SHORT]
    longer[longer.index("--production-ns") + 1] = "0.04"
    run_workflow(parse_arguments([*argv, *longer]), log=quiet)
    assert json.loads(p.status_json.read_text())["final_production_step"] == 800
    with pytest.raises(ValueError, match="friction_per_ps cannot change"):
        run_workflow(parse_arguments([*argv, *longer, "--friction-per-ps", "0.1"]), log=quiet)


def test_gm_periodic_is_gm_s_alone():
    """periodic is gm's: unset and written nowhere for every other model, which refuses
    it; gm is periodic unless asked, and without a box it takes no barostat."""
    for argv in (["x.pdb"], ["x.pdb", "--model", "martini3"], ["x.pdb", "--model", "martini2"],
                 ["x.pdb", "--model", "sirah"]):  # fmt: skip
        a = parse_arguments(argv)
        assert a.periodic is None and "periodic" not in config.settings_of(a)
        for flag in ("--periodic", "--no-periodic"):
            with pytest.raises(SystemExit):
                parse_arguments([*argv, flag])
    g = parse_arguments(["x.dms", "--model", "gm"])
    assert g.periodic is True and config.settings_of(g)["periodic"] is True
    assert parse_arguments(["x.dms", "--model", "gm", "--no-periodic", "--barostat",
                            "none"]).periodic is False  # fmt: skip
    for baro in ("isotropic", "membrane", "axial"):
        with pytest.raises(SystemExit):
            parse_arguments(["x.dms", "--model", "gm", "--no-periodic", "--barostat", baro])


@pytest.mark.slow
def test_boonza_md_runs_a_gm_vesicle_without_a_box(tmp_path):
    """periodic = false: no images, a wall inscribed in the cell and the centre of mass
    held still.  With the vesicle far from its images the forces are the periodic
    run's to the digit; the cell is kept as the box of the frames; and a resume cannot
    turn the boundaries back on."""
    import openmm as mm

    from boonza import grimemadsen as gm

    built = tmp_path / "vesicle.dms"
    boonza.save(
        boonza.vesicle({"PL": 1}, radius=40.0, padding=40.0, temperature=298.0, model="wen2025"),
        built,
    )
    work = tmp_path / "run"
    argv = [str(built), "--model", "gm", "--no-periodic", "--barostat", "none",
            "--workdir", str(work)]  # fmt: skip
    run_workflow(parse_arguments([*argv, *GM_SHORT]), log=quiet)
    p = RunPaths(work)
    assert json.loads(p.status_json.read_text())["outcome"] == "target_reached"
    system = mm.XmlSerializer.deserialize(p.system_xml.read_text())
    assert not system.usesPeriodicBoundaryConditions()
    names = [f.getName() for f in system.getForces()]
    assert "wall" in names and any(isinstance(f, mm.CMMotionRemover) for f in system.getForces())
    assert not any(isinstance(f, mm.MonteCarloBarostat) for f in system.getForces())
    s = boonza.load(p.final_dms)
    assert np.allclose(s.cell, boonza.load(built).cell)  # the built cell, not OpenMM's 2 nm
    # the same forces as the periodic model's at these positions, the wall at rest
    ref = gm.simulation(boonza.load(built), temperature=298.0, platform="Reference")
    ref.context.setPositions(s.positions / 10.0)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(s.positions / 10.0)
    mine = ctx.getState(getEnergy=True).getPotentialEnergy()._value
    theirs = ref.context.getState(getEnergy=True).getPotentialEnergy()._value
    assert mine == pytest.approx(theirs, rel=1e-9)
    longer = [*GM_SHORT]
    longer[longer.index("--production-ns") + 1] = "0.04"
    with pytest.raises(ValueError, match="periodic cannot change"):
        on = [str(built), "--model", "gm", "--periodic", "--barostat", "none"]
        run_workflow(parse_arguments([*on, "--workdir", str(work), *longer]), log=quiet)
    run_workflow(parse_arguments([*argv, *longer]), log=quiet)
    assert json.loads(p.status_json.read_text())["final_production_step"] == 800


def test_gm_periodic_refuses_what_does_not_fit_its_wall(tmp_path, gm_bilayer):
    """The wall is the sphere inscribed in the cell: a system reaching past it -- a
    bilayer, which spans its cell and needs its images -- is refused before anything
    runs, not squeezed."""
    with pytest.raises(ValueError, match="more room"):
        run_workflow(parse_arguments([str(gm_bilayer), "--model", "gm", "--no-periodic",
                                      "--barostat", "none", "--workdir", str(tmp_path / "run"),
                                      *GM_SHORT]), log=quiet)  # fmt: skip


def test_gm_runs_only_at_the_temperature_it_was_built_for(tmp_path, gm_bilayer):
    """Its parameters are kT turned into kcal/mol at 298 K: at 310 K they would be
    another model, so the run is refused before anything is built."""
    with pytest.raises(ValueError, match="built for 298 K"):
        run_workflow(parse_arguments([str(gm_bilayer), "--model", "gm", "--temperature", "310",
                                      "--workdir", str(tmp_path / "w"), *GM_SHORT]),
                     log=quiet)  # fmt: skip
    assert not (tmp_path / "w").exists()  # left as it was, so the fixed command starts afresh
    other = tmp_path / "aa.dms"
    boonza.save(_mapped(*DIPEPTIDE, "A"), other)
    with pytest.raises(ValueError, match="not a GrimeMadsen system"):
        run_workflow(parse_arguments([str(other), "--model", "gm",
                                      "--workdir", str(tmp_path / "x"), *GM_SHORT]),
                     log=quiet)  # fmt: skip


def test_a_swim_refuses_gm(tmp_path, gm_bilayer, capsys):
    from boonza.md.swim import main

    assert main([str(gm_bilayer), "--model", "gm", "--workdir", str(tmp_path / "s")]) == 1
    assert "boonza md --model gm" in capsys.readouterr().err
