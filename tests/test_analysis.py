"""boonza.analysis against MDAnalysis (RMSD, RMSF, Rg, RDF) and mdtraj (contacts, SASA, Rg)."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from test_hbonds import _index_sel

import boonza
from boonza.analysis import (
    radius_of_gyration,
    rdf,
    residue_contacts,
    rmsd_trajectory,
    rmsf,
    sasa,
)

HERE = Path(__file__).parent
DATA = Path("~/mdanalysis/testsuite/MDAnalysisTests/data").expanduser()
GRO, XTC = DATA / "adk_oplsaa.gro", DATA / "adk_oplsaa.xtc"


@pytest.fixture(scope="module")
def adk():
    if not GRO.exists():
        pytest.skip(f"{GRO} not found")
    mda = pytest.importorskip("MDAnalysis")
    s = boonza.load(GRO)
    frames = boonza.open_trajectory(XTC, s).read()
    return s, frames, mda.Universe(str(GRO), str(XTC))


def test_rmsd_rmsf_rg_match_mdanalysis(adk):
    from MDAnalysis.analysis.rms import RMSD, RMSF

    s, frames, u = adk
    ca = s.select("protein and name CA").ids
    sel = _index_sel(ca)
    ref = RMSD(u, select=sel).run().results.rmsd[:, 2]
    np.testing.assert_allclose(rmsd_trajectory(s, frames, ca), ref, atol=1e-4)
    ref_mass = RMSD(u, select=sel, weights="mass").run().results.rmsd[:, 2]
    np.testing.assert_allclose(rmsd_trajectory(s, frames, ca, weights="mass"), ref_mass,
                               atol=1e-4)  # fmt: skip
    got = rmsf(s, frames, ca)
    want = RMSF(u.select_atoms(sel)).run().results.rmsf
    np.testing.assert_allclose(got, want, atol=1e-3)
    prot = s.select("protein").ids
    group = u.select_atoms(_index_sel(prot))
    want_rg = [group.radius_of_gyration() for _ in u.trajectory]
    np.testing.assert_allclose(radius_of_gyration(s, frames, prot), want_rg, rtol=1e-5)
    assert rmsd_trajectory(s, frames, ca)[0] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("norm", ["rdf", "density", "none"])
def test_rdf_matches_mdanalysis(adk, norm):
    from MDAnalysis.analysis.rdf import InterRDF

    s, frames, u = adk
    ow = s.select("water and atomicnumber 8").ids
    g = u.select_atoms(_index_sel(ow))
    ref = InterRDF(g, g, nbins=40, range=(0.0, 8.0), norm=norm,
                   exclusion_block=(1, 1)).run(stop=3)  # fmt: skip
    first3 = boonza.trajectory.Frames(frames.indices[:3], frames.positions[:3], frames.boxes[:3],
                                      frames.times[:3], frames.steps[:3])  # fmt: skip
    centers, g_r, edges, counts = rdf(s, ow, ow, first3, nbins=40, range=(0.0, 8.0), norm=norm,
                                      exclusion_block=(1, 1))  # fmt: skip
    np.testing.assert_allclose(centers, ref.results.bins)
    # float32 distances in MDAnalysis may move a pair across a bin edge
    assert np.abs(counts - ref.results.count).max() <= 2
    np.testing.assert_allclose(g_r, ref.results.rdf, rtol=2e-3, atol=1e-9)
    if norm == "rdf":
        first_shell = centers[np.argmax(g_r)]
        assert 2.6 < first_shell < 3.0  # water O-O peak


def _mdtraj(path):
    from test_dssp import MDTRAJ_PYTHON, _mdtraj_available

    if not _mdtraj_available():
        pytest.skip("mdtraj not available; set BOONZA_MDTRAJ_PYTHON")
    r = subprocess.run([MDTRAJ_PYTHON, str(HERE / "mdtraj_oracle.py"), "analysis", str(path)],
                       capture_output=True, text=True, encoding="utf-8")  # fmt: skip
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@pytest.fixture(scope="module")
def lysozyme():
    path = HERE / "data" / "1LYZ.pdb"
    return boonza.load(path), _mdtraj(path)


@pytest.mark.slow
def test_contacts_match_mdtraj(lysozyme):
    s, ref = lysozyme
    assert s.natoms == ref["natoms"]
    for scheme, key in (("closest-heavy", "heavy"), ("ca", "ca")):
        d, pairs = residue_contacts(s, scheme=scheme)
        assert pairs.tolist() == ref[f"pairs_{key}"]
        np.testing.assert_allclose(d[0], np.array(ref[f"contacts_{key}"]) * 10, atol=2e-3)


def test_sasa_matches_mdtraj(lysozyme):
    s, ref = lysozyme
    atom = sasa(s)[0]
    want = np.array(ref["sasa"]) * 100  # nm^2 -> A^2
    point = 4 * np.pi * (1.70 + 1.4) ** 2 / 960  # one sphere point on a carbon, A^2
    off = np.abs(atom - want) > 1e-3 * np.maximum(want, 1)
    assert off.sum() <= 0.01 * len(atom)  # float rounding flips a few sphere points
    assert np.abs(atom - want).max() <= 3 * point
    assert atom.sum() == pytest.approx(want.sum(), rel=1e-4)
    res = sasa(s, mode="residue")[0]
    np.testing.assert_allclose(res.sum(), atom.sum(), rtol=1e-9)
    assert res.sum() == pytest.approx(np.sum(ref["residue_sasa"]) * 100, rel=1e-4)
    sub = sasa(s, atoms="resid 1 to 5")[0]
    ids = s.select("resid 1 to 5").ids
    np.testing.assert_allclose(sub[ids], atom[ids], atol=1e-6)
    assert (np.delete(sub, ids) == -1).all()


def test_rg_matches_mdtraj(lysozyme):
    s, ref = lysozyme
    assert radius_of_gyration(s, weights=None)[0] == pytest.approx(ref["rg"] * 10, rel=1e-5)


def test_contact_counts_fold_a_fingerprint_back_into_families():
    """A fingerprint is one block of residues a family, in FAMILIES order, so the
    counts are a row-wise test on that grid."""
    from boonza.pharmacophore import FAMILIES
    from boonza.triage import CONTACT, contact_counts

    n = len(FAMILIES)
    grid = np.zeros((n, 5))
    fam = {f: k for k, f in enumerate(FAMILIES)}
    grid[fam["Donor"], [0, 1]] = 1.0  # two residues held by a donor
    grid[fam["Acceptor"], [1, 2]] = 1.0  # one of them also by an acceptor, plus one more
    grid[fam["Hydrophobe"], [4]] = 1.0
    grid[fam["PosIonizable"], [3]] = CONTACT  # exactly at the threshold: counted

    got = contact_counts(grid.reshape(-1), FAMILIES)
    assert got["polar_contacts"] == 3  # residues 0, 1, 2, counted once each
    assert got["apolar_contacts"] == 1
    assert got["ionic_contacts"] == 1
    assert got["contact_residues"] == 5


def test_contact_counts_ignore_what_is_below_the_threshold():
    from boonza.pharmacophore import FAMILIES
    from boonza.triage import contact_counts

    weak = np.full(len(FAMILIES) * 4, 0.49)
    assert contact_counts(weak, FAMILIES) == {
        "polar_contacts": 0, "apolar_contacts": 0,
        "ionic_contacts": 0, "contact_residues": 0,
    }  # fmt: skip
    # a vector that is not a whole number of blocks says nothing rather than guessing
    assert contact_counts(np.zeros(len(FAMILIES) * 4 + 1), FAMILIES) == {}


def test_triage_measures_against_the_prepped_pose_too():
    """Both references, because they answer different questions: did the ligand
    hold still through production, and is it still where it was put.  Without a
    reference the three columns stay undefined rather than reading as zero."""
    import inspect

    from boonza.cli import TRIAGE_FIELDS
    from boonza.triage import Triage, triage

    assert "reference" in inspect.signature(triage).parameters
    blank = Triage()
    for c in ("from_input", "drifted_input", "input_move"):
        assert getattr(blank, c) != getattr(blank, c)  # nan: never measured
        assert c in TRIAGE_FIELDS
    # and they sit beside the ones against the first production frame
    assert TRIAGE_FIELDS.index("from_input") == TRIAGE_FIELDS.index("from_start_max") + 1


def _pair(constrained=False):
    """Two particles 0.3 nm apart along z in a 2 nm box: bonded where they want 0.2 nm,
    or held by a constraint."""
    import openmm as mm

    system = mm.System()
    system.setDefaultPeriodicBoxVectors(mm.Vec3(2, 0, 0), mm.Vec3(0, 2, 0), mm.Vec3(0, 0, 2))
    for _ in range(2):
        system.addParticle(10.0)
    if constrained:
        system.addConstraint(0, 1, 0.3)
    else:
        bond = mm.HarmonicBondForce()
        bond.addBond(0, 1, 0.2, 1000.0)
        system.addForce(bond)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions([mm.Vec3(1, 1, 0.85), mm.Vec3(1, 1, 1.15)])
    return ctx


def test_area_derivative_is_the_virial():
    from boonza.analysis import area_derivative

    ctx = _pair()
    # dU/de = k (r - r0) dr/de = 1000 * 0.1 * -0.3 kJ/mol, over the 4 nm^2 face
    assert area_derivative(ctx) == pytest.approx(-30.0 / 4.184 / 400.0, rel=1e-5)
    # the bond is one molecule: moved whole, it keeps its energy
    assert area_derivative(ctx, molecules=True) == pytest.approx(0.0, abs=1e-9)
    xyz = ctx.getState(getPositions=True).getPositions(asNumpy=True)._value
    assert np.allclose(xyz, [[1, 1, 0.85], [1, 1, 1.15]])  # put back as it was


def test_area_derivative_scales_molecules_under_constraints():
    from boonza.analysis import area_derivative

    ctx = _pair(constrained=True)
    assert area_derivative(ctx) == 0.0
    with pytest.raises(ValueError, match="constraints"):
        area_derivative(ctx, molecules=False)


@pytest.mark.slow
def test_leaflet_depth_follows_the_two_surfaces():
    from boonza.martini import parameters

    lipids = parameters("martini_v3.0.0_ffbonded_v2.itp", "martini_v3.0.0_phospholipids_PC_v2.itp")
    s = boonza.bilayer(
        {"POPC": 16}, numbers=True, salt=0, model="martini3", lipid_itps=lipids
    ).system()
    up, lo = "chain UPPER and name PO4", "chain LOWER and name PO4"
    phosphate = boonza.leaflet_depth(s, "name PO4", upper=up, lower=lo)
    upper = np.isin(np.unique(s.atoms["residue"][s.select("name PO4").ids]),
                    s.atoms["residue"][s.select(up).ids])  # fmt: skip
    assert np.allclose(phosphate[upper], 1.0, atol=0.05)
    assert np.allclose(phosphate[~upper], 0.0, atol=0.05)
    tails = boonza.leaflet_depth(s, "name C4A C4B", upper=up, lower=lo)  # the tails' ends
    assert ((tails > 0.25) & (tails < 0.75)).all()
    heads = boonza.leaflet_depth(s, "name NC3", upper=up, lower=lo)  # beyond the phosphates
    assert ((heads < 0) | (heads > 1)).all()
    # the same across the box's edges, and frame by frame
    moved = s.positions.copy()
    moved[:, 2] = (moved[:, 2] + 0.5 * s.cell[2, 2]) % s.cell[2, 2]
    moved[:, 0] = (moved[:, 0] + 0.3 * s.cell[0, 0]) % s.cell[0, 0]
    both = boonza.leaflet_depth(s, "name PO4", np.stack([s.positions, moved]), upper=up, lower=lo)
    assert both.shape == (2, 32) and np.allclose(both[0], both[1], atol=1e-6)
    # a surface with no atom within reach says so
    assert np.isnan(boonza.leaflet_depth(s, "name PO4", upper=up, lower=lo, reach=0.1)).any()
