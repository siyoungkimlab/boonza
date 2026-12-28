"""SIRAH: a coarse-grained force field whose parameters live in its topology.

The energies here are GROMACS 2024.6's for the very coordinates of the fixture
(see tests/data/sirah/0README), so they check the whole chain: the topology
boonza reads, the tables it builds, and what OpenMM makes of them.
"""

import gzip
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

import boonza
from boonza.md.config import parse_arguments

DATA = Path(__file__).parent / "data" / "sirah"
KJ = 4.184
#: GROMACS 2024.6, PME converged, for tests/data/sirah/peptide_wt4.dms.gz (kJ/mol).
GROMACS = {
    "bond": 2225.28,
    "angle": 428.592,
    "proper": 281.211,
    "improper": 33.2108,
    "lj14": 74.5446,
    "coulomb14": 213.78,
    "lj": 206934.0,
    "coulomb": -20122.7,
    "recip": 4480.69,
}


@pytest.fixture(scope="module")
def system(tmp_path_factory):
    out = tmp_path_factory.mktemp("sirah") / "peptide_wt4.dms"
    with gzip.open(DATA / "peptide_wt4.dms.gz", "rb") as src, out.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    return boonza.load(out)


def test_what_a_sirah_topology_holds(system):
    """Three beads a residue for the backbone, four for each water, and the
    tables SIRAH needs -- including the periodic dihedrals of its backbone,
    which go past the six multiplicities dihedral_trig can hold."""
    assert system.natoms == 930
    names = {str(n) for n in np.asarray(system.atoms["name"])}
    assert {"GN", "GC", "GO"} <= names  # the backbone
    assert {"WN1", "WN2", "WP1", "WP2"} <= names  # WT4
    assert {"stretch_harm", "angle_harm", "dihedral_trig", "dihedral_periodic",
            "pair_12_6_es", "nonbonded", "exclusion"} <= set(system.tables)  # fmt: skip
    assert len(system.table("dihedral_periodic")) > 0


def test_sirah_energies_are_gromacs_energies(system):
    """Term by term, with SIRAH's own settings: PME inside 1.2 nm, Lennard-Jones
    shifted to zero there, no dispersion correction."""
    pytest.importorskip("openmm")
    from boonza.sirah import OPENMM_OPTIONS

    e = boonza.openmm_energies(system, **OPENMM_OPTIONS, ewald_tolerance=1e-6)
    got = {k: v * KJ for k, v in e.items()}
    assert got["stretch_harm"] == pytest.approx(GROMACS["bond"], abs=0.05)
    assert got["angle_harm"] == pytest.approx(GROMACS["angle"], abs=0.05)
    assert got["dihedral_trig"] + got["dihedral_periodic"] == pytest.approx(
        GROMACS["proper"] + GROMACS["improper"], abs=0.05
    )
    assert got["nonbonded_vdw"] == pytest.approx(GROMACS["lj"], rel=1e-5)
    electrostatics = GROMACS["coulomb"] + GROMACS["recip"] + GROMACS["lj14"] + GROMACS["coulomb14"]
    assert got["nonbonded"] == pytest.approx(electrostatics, abs=5.0)
    assert got["total"] == pytest.approx(sum(GROMACS.values()), rel=1e-4)


def _minimal_top(dihedral_multiplicity: int, nonbond_override: bool) -> str:
    """Four beads in a line: one dihedral of the given multiplicity, and a 1-4
    pair whose parameters [ nonbond_params ] may override."""
    override = "  A  B  1  0.325  0.56\n" if nonbond_override else ""
    return f"""[ defaults ]
1 2 yes 0.5 0.8333

[ atomtypes ]
A  50.0  0.0  A  0.42  0.55
B  50.0  0.0  A  0.42  0.55

[ nonbond_params ]
{override}
[ moleculetype ]
CHAIN 3

[ atoms ]
1 A 1 RES X1 1 0.3 50.0
2 A 1 RES X2 2 -0.1 50.0
3 A 1 RES X3 3 -0.1 50.0
4 B 1 RES X4 4 -0.1 50.0

[ bonds ]
1 2 1 0.35 4000
2 3 1 0.35 4000
3 4 1 0.35 4000

[ pairs ]
1 4 1

[ dihedrals ]
1 2 3 4 9 -87.8 8.9 {dihedral_multiplicity}

[ system ]
four beads

[ molecules ]
CHAIN 1
"""


def _four_beads(tmp_path, multiplicity, override, angle_degrees=60.0):
    """The topology written out with a geometry of a known dihedral angle."""
    top = tmp_path / f"m{multiplicity}{'o' if override else ''}.top"
    top.write_text(_minimal_top(multiplicity, override), encoding="utf-8")
    phi = np.radians(angle_degrees)
    xyz = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [3.5, 0.0, 0.0],
                    [3.5, np.cos(phi), np.sin(phi)]])  # fmt: skip
    gro = tmp_path / top.with_suffix(".gro").name
    lines = ["four beads", f"{len(xyz)}"]
    for k, x in enumerate(xyz, start=1):
        lines.append(f"{1:5d}RES  {'X' + str(k):>5s}{k:5d}"
                     + "".join(f"{v / 10:8.3f}" for v in x))  # fmt: skip
    lines += ["  5.00000   5.00000   5.00000", ""]
    gro.write_text("\n".join(lines), encoding="utf-8")
    return boonza.load(top, coordinates=gro)


@pytest.mark.parametrize("multiplicity", [1, 3, 6, 7, 9])
def test_a_dihedral_of_any_multiplicity(tmp_path, multiplicity):
    """dihedral_trig holds multiplicities up to 6, as msys's does; SIRAH's
    backbone uses 7 and its force field goes to 9, which boonza once refused
    to read at all.  The energy is fc (1 + cos(n phi - phi0)) either way."""
    pytest.importorskip("openmm")
    from boonza.md.restraints import dihedral
    from boonza.sirah import OPENMM_OPTIONS

    s = _four_beads(tmp_path, multiplicity, override=False, angle_degrees=60.0)
    table = "dihedral_periodic" if multiplicity > 6 else "dihedral_trig"
    assert table in s.tables and len(s.table(table)) == 1
    e = boonza.openmm_energies(s, **OPENMM_OPTIONS)
    phi = dihedral(s.positions, [0, 1, 2, 3])  # radians, as the geometry came out
    fc = 8.9 / KJ  # kcal/mol
    want = fc * (1 + np.cos(multiplicity * phi - np.radians(-87.8)))
    assert e[table] == pytest.approx(want, abs=1e-6)


def test_generated_pairs_follow_nonbond_params(tmp_path):
    """gen-pairs builds a 1-4 interaction from the normal interaction of the two
    types, which [ nonbond_params ] overrides where it names them, scaled by
    fudgeLJ.  Taking the combination rule instead made SIRAH's LJ-14 2.2 times
    too large."""
    plain = _four_beads(tmp_path, 1, override=False)
    fixed = _four_beads(tmp_path, 1, override=True)
    sigma = {}
    for label, s in (("rule", plain), ("override", fixed)):
        t = s.table("pair_12_6_es")
        assert len(t) == 1
        a, b = float(t.values("aij")[0]), float(t.values("bij")[0])
        sigma[label] = (a / b) ** (1 / 6) / 10  # nm
        # fudgeLJ halves the interaction either way
        eps = b**2 / (4 * a) * KJ
        assert eps == pytest.approx(0.5 * 0.55 if label == "rule" else 0.5 * 0.56, rel=1e-6)
    assert sigma["rule"] == pytest.approx(0.42, rel=1e-6)
    assert sigma["override"] == pytest.approx(0.325, rel=1e-6)


def test_what_model_sirah_settles_on():
    """SIRAH's own mdp files: a 20 fs step and PME inside 1.2 nm.  The frame every
    0.1 ns is boonza's, for both coarse-grained models alike, and the temperature
    is not a model's to choose."""
    a = parse_arguments(["x.top", "--model", "sirah"])
    assert a.integration_fs == 20.0
    assert a.cutoff_nm == 1.2
    assert a.production_report_interval_ns == 0.1
    assert a.checkpoint_interval_ns == 0.1
    assert (a.monitor_interval_ns, a.confirmation_checks) == (0.2, 3)
    assert (a.pocket_cutoff_nm, a.contact_cutoff_nm, a.detach_cutoff_nm) == (0.8, 0.7, 1.2)
    # SIRAH keeps its own backbone terms, and holds the fold with springs of
    # its own: its topology has no rubber bands for martinize2 to build
    assert a.elastic is True
    assert a.elastic_network_selection == "name GC"


def test_one_temperature_for_every_model():
    """A force field's papers run at their own temperature; boonza's default is
    one number, whatever the model."""
    want = parse_arguments(["x.pdb"]).temperature
    for model in ("martini2", "martini3", "sirah"):
        assert parse_arguments(["x.top", "--model", model]).temperature == want


def test_sirah_refuses_what_belongs_to_martini(capsys):
    with pytest.raises(SystemExit):
        parse_arguments(["x.top", "--model", "sirah", "--neutral-termini"])
    assert "needs a Martini model" in capsys.readouterr().err


def test_a_run_can_be_built_dry(tmp_path):
    """Without water the beads still get a periodic box, since the run needs
    one; a membrane is not something SIRAH does here."""
    from boonza.md.prepare import build_sirah_system

    dry = parse_arguments([str(DATA / "1CRN_ph7.pdb"), "--model", "sirah", "--no-solvate",
                           "--workdir", str(tmp_path / "dry")])  # fmt: skip
    s, info = build_sirah_system(dry, tmp_path / "dry", log=lambda *_: None)
    assert s.natoms == PDB2GMX["atoms"]  # the protein alone
    assert np.any(np.asarray(s.cell))
    assert [c["id"] for c in info["components"]] == ["component-0"]

    with pytest.raises(SystemExit):  # a bilayer is Martini's, and is refused up front
        parse_arguments([str(DATA / "1CRN_ph7.pdb"), "--model", "sirah",
                         "--solvate", "membrane", "--upper", "POPC",
                         "--workdir", str(tmp_path / "m")])  # fmt: skip


def test_swim_refuses_a_ligand_library_in_sirah(tmp_path):
    """SIRAH swims dipeptide probes, as Martini does: an arbitrary small molecule
    is not something either model parameterizes."""
    from boonza.md.swim import main

    code = main([str(DATA / "1CRN_ph7.pdb"), "--model", "sirah", "--ligands", "library.sdf",
                 "--workdir", str(tmp_path / "swim")])  # fmt: skip
    assert code == 1


def test_coordinates_are_taken_unrounded_when_they_are_there(tmp_path):
    """A .gro rounds to 0.001 nm and a .pdb to 0.001 A, so a .dms or .mae of the
    same name is used first."""
    from boonza.md.prepare import _coordinates_beside

    (tmp_path / "topol.top").write_text("", encoding="utf-8")
    for name in ("cg.pdb", "cg.gro", "topol.gro", "topol.mae", "topol.dms"):
        (tmp_path / name).write_text("", encoding="utf-8")
        assert _coordinates_beside(tmp_path / "topol.top").name == name


@pytest.fixture(scope="module")
def crambin(tmp_path_factory):
    out = tmp_path_factory.mktemp("sirah") / "crambin_cg.dms"
    with gzip.open(DATA / "crambin_cg.dms.gz", "rb") as src, out.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    return boonza.load(out)


def _by_residue(system, feats):
    res = np.asarray(system.atoms["residue"])
    names = np.array([str(x) for x in np.asarray(system.residues["name"])])
    bead = np.asarray(system.atoms["name"])
    out: dict[str, set] = {}
    for family, atoms in feats:
        key = f"{names[res[atoms[0]]]}{int(res[atoms[0]])}"
        out.setdefault(key, set()).add((family, tuple(str(bead[a]) for a in atoms)))
    return out


def test_beads_keep_the_types_they_were_built_with(system):
    from boonza.sirah.features import bead_types, sirah_beads

    types = bead_types(system, range(6))
    assert types[:3] == ["GN", "Y2Ca", "GO"]  # alanine: backbone and its alpha carbon
    assert sirah_beads(system, range(system.natoms))
    from boonza.martini.features import martini_beads

    assert not martini_beads(system, range(6))  # not BB/SC1..., so not Martini's


def test_sirah_tells_a_donor_from_an_acceptor(crambin):
    """The point of the finer mapping: a hydroxyl is two beads, the oxygen and
    the hydrogen, so serine gives an acceptor and a donor rather than one bead
    that has to be called both, as Martini's is."""
    from boonza.pharmacophore import ligand_features

    found = _by_residue(crambin, ligand_features(crambin, "all")[0])
    serine = next(v for k, v in found.items() if k.startswith("sS"))
    assert ("Acceptor", ("BOG",)) in serine  # the hydroxyl oxygen
    assert ("Donor", ("BPG",)) in serine  # and its hydrogen, a bead of its own
    tyrosine = next(v for k, v in found.items() if k.startswith("sY"))
    assert ("Acceptor", ("BCE2",)) in tyrosine  # the phenol oxygen
    assert ("Donor", ("BCE1",)) in tyrosine  # the phenol hydrogen
    assert ("Aromatic", ("BCG",)) in tyrosine  # and the ring it hangs off


def test_sirah_rings_and_charges(crambin):
    """A ring's feature sits at the centre of its beads, however many SIRAH
    gives it: three for Phe, one for Tyr."""
    from collections import Counter

    from boonza.pharmacophore import ligand_features

    feats = ligand_features(crambin, "all")[0]
    found = _by_residue(crambin, feats)
    phe = next(v for k, v in found.items() if k.startswith("sF"))
    assert ("Aromatic", ("BCG", "BCE1", "BCE2")) in phe
    counts = Counter(f for f, _ in feats)
    assert counts["Aromatic"] == 3  # crambin's Phe13, Tyr29 and Tyr44
    # Arg and the amino terminus are cations, Asp and Glu anions
    assert counts["PosIonizable"] and counts["NegIonizable"]
    anions = {k for k, v in found.items() if any(f == "NegIonizable" for f, _ in v)}
    assert all(k[:2] in ("sD", "sE", "sG", "sT", "sN") or k.startswith("sC") for k in anions), (
        anions
    )


def test_histidine_follows_its_tautomer():
    """SIRAH gives both tautomers the same two ring-nitrogen types and tells
    them apart by charge: the one carrying the hydrogen is positive."""
    from boonza.sirah.features import BY_TYPE

    assert BY_TYPE["A5D"] == BY_TYPE["A5E"] == ("BY_CHARGE",)


def test_the_backbone_is_left_out_unless_asked(crambin):
    from boonza.pharmacophore import ligand_features

    plain = ligand_features(crambin, "all")[0]
    bead = np.asarray(crambin.atoms["name"])
    assert not [1 for _, at in plain if str(bead[at[0]]) in ("GN", "GO")]
    with_bb = ligand_features(crambin, "all", backbone=True)[0]
    families = {f for f, at in with_bb if str(bead[at[0]]) in ("GN", "GO")}
    assert families == {"Donor", "Acceptor"}  # the amide N donates, the carbonyl O accepts


def test_sites_align_a_sirah_run_on_its_own_backbone(crambin):
    """`boonza sites` and `boonza poses` need the backbone beads of whichever
    model they are given: BB under Martini, GN, GC and GO under SIRAH."""
    from boonza.cli import _backbone_selection, _coarse_grained

    assert _coarse_grained(crambin)
    assert _backbone_selection(crambin) == "name GN GC GO"
    # every residue has all three, the termini included
    assert len(crambin.select(_backbone_selection(crambin)).ids) == 3 * crambin.nresidues


def test_probes_can_be_named_when_there_is_no_probes_json(system, tmp_path):
    """boonza probes reads a Martini swim's probes.json, or takes the names, so
    it serves any coarse-grained run."""
    from boonza.probemap import probe_contacts

    m = probe_contacts(system, [(system, np.asarray(system.positions)[None])], ["WT4"])
    assert m.probes == ["WT4"]
    assert len(m.residues) == 8  # the peptide's residues, water left out
    labels, pooled = m.side_chains()
    assert labels == ["WT4"]  # not split into letters: it is not a dipeptide code
    assert pooled.max() > 0


#: What pdb2gmx -ff sirah builds from the same beads, with no terminus chosen --
#: and without crambin's three disulfides, which it does not make: its special
#: bonds come from specbond.dat, and that step is skipped for a chain it does not
#: recognise as protein.  SIRAH parameterizes the bridge all the same
#: (ffbonded.itp pairs Y5Sx with Y5Sx at 0.204 nm), so boonza makes it and says
#: here what that costs: three bonds, and the angles, dihedrals and 1-4 pairs
#: that follow from them.
PDB2GMX = {"atoms": 205, "bonds": 219, "pairs": 263, "angles": 285, "propers": 303,
           "impropers": 37}  # fmt: skip


@pytest.fixture(scope="module")
def crambin_all_atom():
    return boonza.load(DATA / "1CRN_ph7.pdb")


def test_beads_sit_where_sirah_puts_them(crambin_all_atom, crambin):
    """The map places each bead on one named atom, and the library fixes their
    order: the same beads, in the same order, as cgconv.pl and pdb2gmx give."""
    from boonza.sirah import map_structure

    beads = map_structure(crambin_all_atom)
    assert len(beads) == crambin.natoms
    assert [b.name for b in beads] == [str(n) for n in crambin.atoms["name"]]
    residue = np.asarray(crambin.atoms["residue"])
    names = np.array([str(x) for x in np.asarray(crambin.residues["name"])])
    assert [b.residue for b in beads] == list(names[residue])
    theirs = np.asarray(crambin.positions)
    mine = np.array([b.position for b in beads])
    # their coordinates came through a .gro, which rounds to 0.001 nm
    assert np.abs(mine - theirs).max() < 0.01


def test_the_topology_is_the_one_pdb2gmx_builds(crambin_all_atom):
    """Bonds from the library, angles and dihedrals from the bonds, 1-4 pairs
    from the dihedrals, impropers from the library: the counts pdb2gmx arrives
    at, every one, with the disulfides left out as pdb2gmx leaves them out."""
    from boonza.sirah import sirahize

    m = sirahize(crambin_all_atom, termini="None", disulfides=False)
    assert len(m.molecules) == 1
    mol = m.molecules[0]
    got = {"atoms": mol.natoms, "bonds": len(mol.bonds), "pairs": len(mol.pairs),
           "angles": len(mol.angles), "propers": len(mol.dihedrals),
           "impropers": len(mol.impropers)}  # fmt: skip
    assert got == PDB2GMX
    assert set(mol.masses) == {50.0}  # from atomtypes.atp, where SIRAH keeps them


def test_the_energies_are_the_ones_that_topology_gives(crambin_all_atom, crambin):
    """The test that matters: boonza's own topology against the one pdb2gmx
    built from the same beads, on the same coordinates."""
    pytest.importorskip("openmm")
    from boonza.sirah import sirahize

    mine = sirahize(crambin_all_atom, termini="None", disulfides=False).system()
    theirs = crambin.clone()
    theirs.positions = np.asarray(mine.positions)
    assert np.allclose(np.asarray(mine.atoms["charge"], float),
                       np.asarray(theirs.atoms["charge"], float))  # fmt: skip
    a = boonza.openmm_energies(mine, nonbonded_method="NoCutoff")
    b = boonza.openmm_energies(theirs, nonbonded_method="NoCutoff")
    assert set(a) == set(b)
    for term, value in a.items():
        assert value == pytest.approx(b[term], rel=1e-9, abs=1e-9), term


@pytest.mark.parametrize(("termini", "first_bead_charge"), [
    ("Charged", 0.60), ("Neutral", 0.40), ("None", 0.13),
])  # fmt: skip
def test_the_chain_ends_are_a_choice(crambin_all_atom, termini, first_bead_charge):
    """SIRAH's .tdb files give charged and neutral ends; 'None' leaves the
    residues' own charges, which is what pdb2gmx does when asked for none."""
    from boonza.sirah import sirahize

    mol = sirahize(crambin_all_atom, termini=termini).molecules[0]
    assert mol.beads[0].name == "GN"
    assert mol.charges[0] == pytest.approx(first_bead_charge)
    assert sum(mol.charges) == pytest.approx(sum(mol.charges), abs=0)  # whatever it sums to


def test_a_residue_sirah_does_not_know(tmp_path):
    from boonza.sirah import sirahize

    s = boonza.from_smiles("c1ccccc1O", name="LIG")
    with pytest.raises(ValueError, match="SIRAH's map has no LIG"):
        sirahize(s, "all")


def test_the_run_directory_carries_its_force_field(crambin_all_atom, tmp_path):
    """What is written runs elsewhere: the topology, the molecules, the force
    field beside them, and coordinates in both a lossless and a GROMACS form."""
    from boonza.sirah import sirahize

    top = sirahize(crambin_all_atom).save(tmp_path / "built")
    written = {p.name for p in top.parent.iterdir()}
    assert {"topol.top", "molecule_0.itp", "cg.dms", "cg.gro", "sirah.ff"} <= written
    ff = {p.name for p in (top.parent / "sirah.ff").iterdir()}
    # what the topology includes and what those include in turn, and no more:
    # the release's libraries, boxes, maps and documentation stay in the archive
    assert ff == {"forcefield.itp", "ffnonbonded.itp", "ffbonded.itp", "lipid_ffbonded.itp",
                  "solv.itp", "wls.itp", "wt4.itp", "sirah_ions.itp"}  # fmt: skip
    assert 'forcefield.itp"' in top.read_text(encoding="utf-8")


def test_the_carried_force_field(tmp_path):
    from boonza import sirah

    assert "aminoacids.rtp" in sirah.contents()
    assert sirah.read("aminoacids.rtp").startswith("[ bondedtypes ]")
    with pytest.raises(FileNotFoundError, match="not in the carried"):
        sirah.read("nothing.itp")
    # what the archive holds is the force field, not what a file browser left
    assert not [f for f in sirah.contents() if Path(f).name.startswith(".")]
    out = sirah.unpack(tmp_path)
    assert (out / "forcefield.itp").is_file()
    for name in ("aminoacids.rtp", "wt416.gro", "sirah_prot.map", "0README"):
        assert not (out / name).exists(), name  # read from the archive, not from here
    everything = sirah.unpack(tmp_path / "all", everything=True)
    assert (everything / "aminoacids.rtp").is_file()  # for pdb2gmx beside it
    assert (everything / "wt416.gro").is_file() and (everything / "0README").is_file()


def test_water_fills_the_box_as_sirah_equilibrated_it(crambin_all_atom):
    """WT4 comes from the force field's own box, tiled whole so the water meets
    itself as it was equilibrated; only the solute displaces any."""
    from boonza.sirah.build import EQUILIBRIUM_DENSITY, TILE_DENSITY, sirahize, solvate

    m = sirahize(crambin_all_atom)
    wet = solvate(m, padding=10.0, salt=0.15)
    counts = dict(wet.solvent)
    box = np.diag(np.asarray(wet.cell)) / 10.0
    volume = float(np.prod(box))
    assert counts["WT4"] > 300
    # the box grew to whole 1.72 nm tiles, so nothing is lost at the faces
    assert np.allclose(box / 1.72, np.round(box / 1.72), atol=1e-6)
    density = counts["WT4"] / volume
    assert 0.85 * EQUILIBRIUM_DENSITY < density < TILE_DENSITY
    # cut mid-tile instead and a slab of water goes missing at every face
    loose = solvate(m, padding=10.0, salt=0.15, fit=False)
    thinner = dict(loose.solvent)["WT4"] / float(np.prod(np.diag(np.asarray(loose.cell)) / 10))
    assert thinner < density


def test_the_ions_neutralize_and_salt_the_box(crambin_all_atom):
    """Counter-ions first, then pairs: one pair for every 34 waters is SIRAH's
    own reckoning of 0.15 M."""
    from boonza.sirah.build import sirahize, solvate

    m = sirahize(crambin_all_atom, termini="Charged")
    charge = sum(c for mol in m.molecules for c in mol.charges)
    wet = solvate(m, padding=10.0, salt=0.15)
    counts = dict(wet.solvent)
    assert round(charge + counts["NaW"] - counts["ClW"], 6) == 0  # the box is neutral
    pairs = min(counts["NaW"], counts["ClW"])
    assert pairs == pytest.approx(counts["WT4"] / 34, rel=0.25)

    salty = dict(solvate(m, padding=10.0, salt=0.30).solvent)
    assert min(salty["NaW"], salty["ClW"]) > pairs  # more salt, more pairs
    none = dict(solvate(m, padding=10.0, salt=0.0).solvent)
    assert min(none["NaW"], none["ClW"]) == 0  # only what neutralizes


def test_water_keeps_clear_of_the_solute(crambin_all_atom):
    from boonza.sirah.build import WATER_CLASH, sirahize, solvate
    from boonza.spatial import min_dist2

    m = sirahize(crambin_all_atom)
    wet = solvate(m, padding=10.0, salt=0.15)
    solute = (
        wet.nbeads
        - 4 * dict(wet.solvent)["WT4"]
        - dict(wet.solvent)["NaW"]
        - dict(wet.solvent)["ClW"]
    )
    xyz = np.asarray(wet.positions)
    cell = np.asarray(wet.cell)
    apart = np.sqrt(min_dist2(xyz[solute:], xyz[:solute], 2 * WATER_CLASH, cell=cell).min())
    assert apart >= WATER_CLASH - 1e-6


def test_a_solvated_run_is_built_and_runnable(crambin_all_atom, tmp_path):
    """`boonza md --model sirah protein.pdb` maps, fills the box and runs."""
    from boonza.md.prepare import build_sirah_system

    args = parse_arguments([str(DATA / "1CRN_ph7.pdb"), "--model", "sirah", "--gromacs",
                            "--workdir", str(tmp_path / "run")])  # fmt: skip
    s, info = build_sirah_system(args, tmp_path, log=lambda *_: None)
    names = {str(n) for n in s.residues["name"]}
    assert {"WT4", "NaW", "ClW"} <= names
    assert s.natoms > 1000 and np.any(np.asarray(s.cell))
    assert (tmp_path / "sirah" / "topol.top").is_file()
    assert "solv.itp" in (tmp_path / "sirah" / "topol.top").read_text(encoding="utf-8")


#: What pdb2gmx -ff sirah builds from the beads of tests/data/sirah/dna_duplex.pdb.
PDB2GMX_DNA = {"atoms": 238, "bonds": 276, "pairs": 342, "angles": 430, "propers": 580,
               "impropers": 0}  # fmt: skip


@pytest.fixture(scope="module")
def dna():
    return boonza.load(DATA / "dna_duplex.pdb")


def test_dna_maps_and_builds_as_pdb2gmx_does(dna):
    """A 20-mer duplex: the same beads in the same order, the same topology, and
    each strand its own molecule."""
    from boonza.sirah import map_structure, sirahize

    beads = map_structure(dna, "all")
    assert len(beads) == PDB2GMX_DNA["atoms"]
    m = sirahize(dna, "all", termini="None")
    assert len(m.molecules) == 2  # two strands
    got = {
        "atoms": sum(x.natoms for x in m.molecules),
        "bonds": sum(len(x.bonds) for x in m.molecules),
        "pairs": sum(len(x.pairs) for x in m.molecules),
        "angles": sum(len(x.angles) for x in m.molecules),
        "propers": sum(len(x.dihedrals) for x in m.molecules),
        "impropers": sum(len(x.impropers) for x in m.molecules),
    }
    assert got == PDB2GMX_DNA


def test_dna_energies_match_that_topology(dna, tmp_path):
    """Against the system pdb2gmx built from the same beads, term for term."""
    pytest.importorskip("openmm")
    import gzip
    import shutil

    from boonza.sirah import sirahize

    out = tmp_path / "dna_cg.dms"
    with gzip.open(DATA / "dna_cg.dms.gz", "rb") as src, out.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    theirs = boonza.load(out)
    mine = sirahize(dna, "all", termini="None").system()
    assert np.allclose(np.asarray(mine.atoms["charge"], float),
                       np.asarray(theirs.atoms["charge"], float))  # fmt: skip
    a = boonza.openmm_energies(mine, nonbonded_method="NoCutoff")
    b = boonza.openmm_energies(theirs, nonbonded_method="NoCutoff")
    for term, value in a.items():
        assert value == pytest.approx(b[term], rel=1e-9, abs=1e-9), term


def test_a_nucleotide_at_a_strand_end_is_its_own_residue(dna):
    """DAX in the middle, AX5 at the 5' end, AX3 at the 3': the .r2b table, the
    way pdb2gmx picks a building block by position."""
    from boonza.sirah import map_structure
    from boonza.sirah.build import read_variants

    variants = read_variants()
    assert variants["DAX"] == {"main": "DAX", "5": "AX5", "3": "AX3"}
    beads = map_structure(dna, "all")
    from boonza.sirah.build import _at_the_ends, read_residues

    library, _ = read_residues()
    _at_the_ends(beads, library)
    ends = {b.residue for b in beads if b.resid in (1, 20, 21, 40)}
    assert any(e.endswith(("3", "5")) for e in ends)
    middle = {b.residue for b in beads if b.resid == 10}
    assert all(e.startswith("D") for e in middle)  # DAX, DTX, DGX or DCX


def test_the_sugar_bead_is_renamed_as_sirah_renames_it():
    """The map calls it C1X, for the C1' it sits on, and the library calls it
    O3'; SIRAH's .arn file is what reconciles them."""
    from boonza.sirah.build import read_map, read_renames, read_residues

    assert read_renames() == {"C1X": "O3'"}
    library, _ = read_residues()
    assert "O3'" in {a[0] for a in library["DCX"].atoms}
    assert "C1X" in {bead for bead, _ in read_map()["DC"].beads}


def test_every_library_is_read_together():
    """Proteins, DNA and ions map alike, from the maps boonza carries."""
    from boonza.sirah.build import read_map, read_residues

    mapping = read_map()
    assert {"ALA", "DA", "DT", "DG", "DC"} <= set(mapping)
    library, bonded = read_residues()
    assert {"sA", "DAX", "NaW"} <= set(library)
    assert bonded.nrexcl == 3


def test_a_sirah_run_writes_a_view_file_with_the_beads_it_runs(crambin_all_atom, tmp_path):
    """One command line looks at any run, so a SIRAH run writes view.dms too --
    but there is nothing to leave out of it: SIRAH holds its fold with torsion
    terms rather than an elastic network.  So the view is the system itself, beads
    named as the run names them, since a viewer that knows amino acids draws its
    own bonds over beads it reads as a broken residue.  The mapping step writes
    none; the run does, beside its solvated.dms.
    """
    from boonza.md.prepare import build_sirah_system
    from boonza.md.run import RunPaths, _write_view

    args = parse_arguments([str(DATA / "1CRN_ph7.pdb"), "--model", "sirah", "--no-solvate",
                            "--workdir", str(tmp_path / "run")])  # fmt: skip
    s, _ = build_sirah_system(args, tmp_path, log=lambda *_: None)
    assert not (tmp_path / "view.dms").exists() and not (tmp_path / "view.mae").exists()
    built = boonza.load(tmp_path / "sirah" / "cg.dms")
    assert len(built.select("name GC").ids) > 40 and not len(built.select("name CA").ids)
    assert built.natoms == s.natoms

    _write_view(s, RunPaths(tmp_path), log=lambda *_: None)
    view = boonza.load(tmp_path / "view.dms")
    assert (tmp_path / "view.mae").is_file()
    assert view.natoms == s.natoms and view.nbonds == s.nbonds
    assert [str(n) for n in view.atoms["name"]] == [str(n) for n in s.atoms["name"]]
    assert len(view.select("name GC").ids) > 40 and not len(view.select("name CA").ids)


def test_sirah_viewing_can_keep_its_own_names(crambin_all_atom):
    from boonza.sirah import sirahize

    m = sirahize(crambin_all_atom)
    built = m.system()
    assert len(m.for_viewing(built, backbone_as_ca=False).select("name GC").ids) == len(
        built.select("name GC").ids
    )


# ---- probes swimming in SIRAH -------------------------------------------------------


@pytest.mark.slow
def test_the_sirah_probe_library():
    """The same 105 dipeptides as Martini's, mapped onto SIRAH beads, so a
    surface mapped in one model reads against the other."""
    from boonza.martini.probes import probe_charge as martini_charge
    from boonza.sirah.probes import PROBE_RESIDUES, probe, probe_charge, probe_sequences

    sequences = probe_sequences()
    assert len(sequences) == 105 == len(PROBE_RESIDUES) * (len(PROBE_RESIDUES) + 1) // 2
    for sequence in sequences:
        assert probe_charge(sequence) == pytest.approx(martini_charge(sequence))
    ek = probe("EK")
    assert len(ek.molecules) == 1 and ek.molecules[0].name == "probe_EK"
    assert {b.residue for b in ek.molecules[0].beads} == {"EK"}  # the probe's own name
    assert probe_charge("EK") == pytest.approx(0.0)  # Glu -1 and Lys +1
    assert probe_charge("RR") == pytest.approx(2.0)
    assert probe_charge("HH") == pytest.approx(0.0)  # histidine is neutral at pH 7
    assert np.allclose(ek.positions.mean(0), 0, atol=1e-6)  # centered, for placing
    assert probe("EK") is not probe("EK")  # a copy each time, for the caller to move


@pytest.mark.slow
def test_a_probe_is_built_from_conventional_names():
    """SIRAH maps beads onto named atoms -- serine's HG, tryptophan's HE1 -- so
    every probe maps only because the builder names them as a force field does."""
    from boonza.sirah.probes import probe

    for sequence in ("SS", "TT", "WW", "YY", "HH"):
        beads = probe(sequence).molecules[0].beads
        assert len(beads) > 6, sequence  # a backbone bead each, and side chains


@pytest.mark.slow
def test_a_prepared_sirah_swim(tmp_path):
    """`boonza swim --model sirah`: one directory per group, its probes in a box
    of WT4 water, and settings `boonza md` accepts."""
    import json

    from boonza.md.cgswim import prepare

    args = parse_arguments([str(DATA / "1CRN_ph7.pdb"), "--model", "sirah", "--gromacs",
                            "--workdir", str(tmp_path / "swim"), "--padding-nm", "1.0",
                            "--production-ns", "10"])  # fmt: skip
    sims = prepare(args, ["EK", "LL", "RR"], types=2, copies=2, log=lambda *_: None)
    assert len(sims) == 2
    d = sims[0]
    written = json.loads((d / "probes.json").read_text(encoding="utf-8"))
    assert written["copies"] == 2 and written["align"] == "name GC"
    top = (d / "sirah" / "topol.top").read_text(encoding="utf-8")
    for name in written["probes"]:
        # the molecule is probe_EK, so that a probe called KW cannot be taken
        # for SIRAH's potassium, while its beads are the residue EK
        assert f"probe_{name} 2" in top and f'#include "probe_{name}.itp"' in top
    assert "WT4" in top and (d / "sirah" / "sirah.ff" / "forcefield.itp").is_file()
    settings = parse_arguments(["--config", str(d / "md.toml")])
    assert settings.model == "sirah" and settings.solvate == "none"
    assert settings.integration_fs == 20.0  # SIRAH's own step, not Martini's
    # the probes have a chain of their own, as an all-atom swim's ligands do
    assert settings.repulsion_selection == "chain LIG" == f"chain {written['chain']}"
    # SIRAH's topology has no rubber bands, so the run holds the fold itself,
    # between the alpha carbons -- the probes, which carry GC beads of their
    # own, left out of it
    assert settings.elastic_network_selection == "name GC and not chain LIG"
    # the run reads cg.dms, which carries every parameter; topol.top and the
    # force field beside it are what GROMACS would read
    assert Path(settings.input_structure) == (d / "sirah" / "cg.dms").resolve()


def test_a_sirah_swim_is_neutral_and_runs(crambin_all_atom, tmp_path):
    from boonza.md.cgswim import build_sirah
    from boonza.sirah import OPENMM_OPTIONS, sirahize
    from boonza.sirah.probes import probe

    pytest.importorskip("openmm")
    protein = sirahize(crambin_all_atom)
    probes = [probe("RR"), probe("EE")]
    box = np.full(3, float(np.ptp(protein.positions, axis=0).max()) + 20.0)
    m = build_sirah(protein, probes, 2, box, np.random.default_rng(0), salt=0.15)
    assert m.molecule_copies == [1, 2, 2]
    charge = sum(c * sum(mol.charges)
                 for mol, c in zip(m.molecules, m.molecule_copies, strict=True))  # fmt: skip
    (_, _), (_, na), (_, cl) = m.solvent
    assert charge + na - cl == pytest.approx(0)
    s = m.system()
    assert s.natoms == m.nbeads
    assert {"RR", "EE"} <= {str(n) for n in s.residues["name"]}
    assert np.isfinite(boonza.openmm_energies(s, **OPENMM_OPTIONS)["total"])


@pytest.mark.slow
def test_a_sirah_swim_writes_the_beads_to_open(tmp_path):
    """No view file either: cg.dms is the system and the thing to look at, and a
    run started from it carries nothing to copy in."""
    from boonza.md.cgswim import prepare
    from boonza.md.prepare import build_sirah_system

    args = parse_arguments([str(DATA / "1CRN_ph7.pdb"), "--model", "sirah", "--padding-nm", "1.0",
                            "--workdir", str(tmp_path / "swim")])  # fmt: skip
    (d,) = prepare(args, ["EK"], types=1, copies=1, log=lambda *_: None)
    assert (d / "sirah" / "cg.dms").is_file()
    assert not (d / "sirah" / "view.dms").exists() and not (d / "sirah" / "view.mae").exists()
    run = parse_arguments(["--config", str(d / "md.toml")])
    s, _ = build_sirah_system(run, tmp_path, log=lambda *_: None)
    assert not (tmp_path / "view.dms").exists()
    assert len(s.select("name GC").ids) > 40 and not len(s.select("name CA").ids)


def test_sirahs_solvent_is_not_a_target_of_the_probes():
    """WT4 is water, though no oxygen and two hydrogens say so; a probe map
    counts the residues of the protein, not the box it swims in."""
    from boonza.probemap import SOLVENT_NAMES

    assert {"WT4", "NaW", "ClW", "W", "ION"} <= set(SOLVENT_NAMES)


@pytest.mark.slow
def test_a_built_system_runs_without_its_topology(crambin_all_atom, tmp_path):
    """cg.dms carries every parameter the topology gave it, so a run needs
    neither the topology nor the force field files beside it."""
    from boonza.md.prepare import build_sirah_system
    from boonza.sirah import sirahize
    from boonza.sirah.build import solvate

    built = solvate(sirahize(crambin_all_atom), padding=10.0, seed=0)
    built.save(tmp_path / "built")
    for gone in [tmp_path / "built" / "topol.top", *(tmp_path / "built" / "sirah.ff").iterdir()]:
        gone.unlink()
    args = parse_arguments([str(tmp_path / "built" / "cg.dms"), "--model", "sirah",
                            "--no-solvate", "--workdir", str(tmp_path / "run")])  # fmt: skip
    s, info = build_sirah_system(args, tmp_path / "run", log=lambda *_: None)
    assert s.natoms == built.nbeads
    assert {"WT4", "NaW", "ClW"} <= {str(n) for n in s.residues["name"]}
    assert "dihedral_periodic" in s.tables  # the parameters came with the file
    pytest.importorskip("openmm")
    from boonza.sirah import OPENMM_OPTIONS

    assert np.isfinite(boonza.openmm_energies(s, **OPENMM_OPTIONS)["total"])


@pytest.mark.slow
def test_the_file_for_viewing_is_not_a_file_to_run(tmp_path):
    """A Martini view has had its elastic network taken out, which its cts say,
    so running it would quietly let the fold go."""
    from boonza.martini import martinize
    from boonza.md.prepare import build_martini_system

    m = martinize(boonza.load(DATA.parent / "1TEN.pdb").clone("protein"), elastic=True)
    boonza.save(m.for_viewing(), tmp_path / "view.dms")
    args = parse_arguments([str(tmp_path / "view.dms"), "--model", "martini3", "--no-solvate",
                            "--workdir", str(tmp_path / "run")])  # fmt: skip
    with pytest.raises(ValueError, match="written for viewing"):
        build_martini_system(args, tmp_path / "run", log=lambda *_: None)


def test_a_sirah_run_is_read_with_the_types_its_features_need(crambin_all_atom, tmp_path):
    """Martini says what a bead stands for in the bead's name, so its names are
    enough; SIRAH says it in the force field's type, so a run has to bring its
    nonbonded table along or there is nothing to type it by.  An analysis skips
    the tables otherwise, since they are the slow part of a .dms."""
    from boonza.cli import _run_system
    from boonza.sirah import sirahize
    from boonza.sirah.features import bead_types, sirah_beads

    built = sirahize(crambin_all_atom).system()
    path = tmp_path / "solvated.dms"
    boonza.save(built, path)

    plain = _run_system(path)
    assert "nonbonded" not in plain.tables
    assert not sirah_beads(plain, plain.select("name GN GC GO").ids)  # nothing to read

    typed = _run_system(path, typed=True)
    assert "nonbonded" in typed.tables
    assert typed.natoms == built.natoms
    beads = typed.select("name GN").ids
    assert sirah_beads(typed, beads) and set(bead_types(typed, beads)) <= {"GN", "GNn", "GNz"}


def test_sirah_backbone_torsions_are_phi_and_psi(crambin_all_atom):
    """SIRAH's backbone is three beads a residue, bonded GN-GC-GO-GN(+1), so phi
    and psi are there as they are all-atom -- which is what a dihedral restraint
    holds.  Martini has one bead a residue and a torsion over four of them."""
    from boonza.md.restraints import coarse_grained, dihedral, sirah_torsions
    from boonza.sirah import sirahize

    m = sirahize(crambin_all_atom, "protein")
    s = m.system()
    assert coarse_grained(s) == "sirah"
    torsions = sirah_torsions(s)
    residues = {r for r, _, _ in torsions}
    assert {k for _, k, _ in torsions} == {"phi", "psi"}
    assert len(residues) == len(s.select("name GC").ids)  # every residue but the ends
    assert len(torsions) == 2 * len(residues) - 2  # the first has no phi, the last no psi
    for _, _, atoms in torsions:  # every one of them a bonded path
        assert len(set(atoms)) == 4
        for a, b in zip(atoms[:-1], atoms[1:], strict=True):
            assert b in s.bonded_atoms(a).tolist()
        assert -math.pi <= dihedral(s.positions, atoms) <= math.pi


def test_a_sirah_run_takes_dihedral_restraints(crambin_all_atom, tmp_path):
    """It holds its backbone with torsion terms of its own, which is why it needs
    no elastic network -- but a probe swim wants the fold held still, and the
    restraint is the only thing boonza has for that.  'ss' needs the DSSP codes,
    which are taken where the atoms still are and written beside the topology."""
    import openmm as mm

    from boonza.md.prepare import build_sirah_system, secondary_beside
    from boonza.md.restraints import add_dihedral_restraints

    args = parse_arguments([str(DATA / "1CRN_ph7.pdb"), "--model", "sirah", "--no-solvate",
                            "--dihedral-restraint", "ss", "--workdir",
                            str(tmp_path / "run")])  # fmt: skip
    assert args.dihedral_restraint == "ss"  # no longer refused
    s, _ = build_sirah_system(args, tmp_path, log=lambda *_: None)
    codes = secondary_beside(tmp_path / "sirah" / "topol.top")
    assert codes and len(codes) == len(s.select("name GC").ids)
    assert set(codes) <= set("HGIEBTSC")

    # the codes come from the atoms, so they are taken at the mapping and have to
    # survive everything after it -- filling the box with water above all
    from boonza.sirah import sirahize
    from boonza.sirah.build import solvate as solvate_sirah

    mapped = sirahize(crambin_all_atom, "protein")
    assert mapped.ss == codes
    assert solvate_sirah(mapped, padding=8.0, seed=1).ss == codes

    omm = mm.System()
    for _ in range(s.natoms):
        omm.addParticle(1.0)
    records, what = add_dihedral_restraints(omm, s, "ss", 20.0, None, codes)
    held = {r["residue"] for r in records} if records and "residue" in records[0] else None
    assert records and "helices and sheets" in what
    structured = sum(c in "HGIEB" for c in codes)
    assert 0 < len(records) <= 2 * structured
    assert held is None or len(held) <= structured
    # and 'bb' holds every residue it can, without needing the codes at all
    more, _ = add_dihedral_restraints(mm.System(), s, "bb", 20.0, None, None)
    assert len(more) > len(records)


def test_a_disulfide_is_a_bond_sirah_parameterizes(crambin_all_atom):
    """SIRAH's answer to a disulfide is a residue of its own and a bond between
    the sulfurs: `sX` carries no thiol hydrogen and types its BSG Y5Sx, and
    ffbonded.itp pairs Y5Sx with Y5Sx at 0.204 nm.  Leaving the bond out holds
    the fold with nothing but torsions, which is what a 2.0 A cutoff did -- every
    bridge of a crystal structure measures 2.03 to 2.08 and was missed.
    """
    from boonza.sirah import sirahize
    from boonza.sirah.build import DISULFIDE, disulfide_pairs

    assert DISULFIDE > 2.08  # or a real bridge is missed by hundredths of an angstrom
    pairs = disulfide_pairs(crambin_all_atom)
    assert len(pairs) == 3  # crambin's three, from the structure's own bonds

    m = sirahize(crambin_all_atom, termini="None")
    mol = m.molecules[0]
    sulfur = {k for k, b in enumerate(mol.beads) if b.name == "BSG"}
    bridges = [(a, b) for a, b in mol.bonds if a in sulfur and b in sulfur]
    assert len(bridges) == 3
    for a, b in bridges:  # at the length the force field asks for, 0.204 nm
        d = float(np.linalg.norm(mol.beads[a].position - mol.beads[b].position))
        assert 1.9 <= d <= 2.2
    assert all(mol.types[k] == "Y5Sx" for k in sulfur)  # cystine, not free cysteine
    assert not [b for b in mol.beads if b.name == "BPG" and b.residue == "sX"]

    without = sirahize(crambin_all_atom, termini="None", disulfides=False).molecules[0]
    assert len(mol.bonds) == len(without.bonds) + 3


def test_a_bridged_cysteine_is_one_whatever_the_file_calls_it(crambin_all_atom):
    """Its name in a structure is a convention; its sulfur's distance, or a bond
    the file carries, is the fact.  A file calling a bridged cysteine CYS would
    otherwise map it as a free one: a thiol hydrogen bead that is not there, and
    the wrong charge and type on the sulfur."""
    from boonza.sirah import sirahize

    plain = crambin_all_atom.clone()
    for r in range(plain.nresidues):
        if str(plain.residues["name"][r]).strip() == "CYX":
            plain.residue(r).name = "CYS"
    said = []
    renamed = sirahize(plain, termini="None", log=said.append)
    proper = sirahize(crambin_all_atom, termini="None")
    assert any("CYS as CYX" in line for line in said)
    assert renamed.nbeads == proper.nbeads
    assert renamed.molecules[0].types == proper.molecules[0].types
    assert np.allclose(renamed.molecules[0].charges, proper.molecules[0].charges)
    assert renamed.molecules[0].bonds == proper.molecules[0].bonds


def test_a_missing_atom_places_its_bead_instead_of_refusing(crambin_all_atom):
    """At this resolution a bead that cannot be mapped is not a reason to stop: a
    thiol or hydroxyl hydrogen a crystal structure never saw is 50 daltons of a
    group that is certainly there.  It is placed against the bead it bonds to and
    reported, and the first minimisation settles it; --strict-mapping refuses."""
    from boonza.sirah import sirahize
    from boonza.sirah.build import map_structure

    names = [str(n).strip() for n in crambin_all_atom.atoms["name"]]
    res = np.asarray(crambin_all_atom.atoms["residue"])
    rname = [str(x).strip() for x in crambin_all_atom.residues["name"]]
    wanted = ("HG", "HG1", "1HG")
    drop = {a for a in range(crambin_all_atom.natoms)
            if rname[int(res[a])] in ("SER", "THR") and names[a] in wanted}  # fmt: skip
    assert drop  # the hydroxyl hydrogens SIRAH puts a bead on
    cut = crambin_all_atom.clone([a for a in range(crambin_all_atom.natoms) if a not in drop])

    said = []
    m = sirahize(cut, termini="None", log=said.append)
    whole = sirahize(crambin_all_atom, termini="None")
    assert any("Placed" in line and "bond to" in line for line in said)
    assert m.nbeads == whole.nbeads  # the same beads, none dropped
    here = {(b.resid, b.name): b.position for b in m.molecules[0].beads}
    there = {(b.resid, b.name): b.position for b in whole.molecules[0].beads}
    off = [float(np.linalg.norm(here[k] - there[k])) for k in here]
    assert max(off) < 2.0  # near enough that a minimisation closes it
    assert sum(1 for x in off if x > 1e-6) == len(drop)  # and nothing else moved

    with pytest.raises(ValueError, match="missing atoms SIRAH maps beads onto"):
        map_structure(cut, "protein", None, strict=True)


# --- back to atoms ---------------------------------------------------------------------


def _heavy(s):
    chain = np.array([str(x).strip() for x in s.chains["name"]])[np.asarray(s.residues["chain"])]
    res, resid = np.asarray(s.atoms["residue"]), np.asarray(s.residues["resid"])
    return {(chain[res[a]], int(resid[res[a]]), str(s.atoms["name"][a]).strip()): a
            for a in range(s.natoms) if s.atoms["anum"][a] > 1}  # fmt: skip


def _hands(s):
    """The sign of each alpha carbon's N-CA-C-CB improper: its hand."""
    from boonza.sirah.backmapping import _held_torsions

    pos = np.asarray(s.positions, float)
    out = []
    for a, b, c, d, _ in _held_torsions(s):
        if str(s.atoms["name"][d]).strip() != "CB":
            continue
        b0, b1, b2 = pos[a] - pos[b], pos[c] - pos[b], pos[d] - pos[c]
        out.append(bool(np.dot(np.cross(np.cross(b0, b1), np.cross(b1, b2)), b1) > 0))
    return out


def test_bead_atoms_pairs_every_bead_with_the_atom_it_sits_on():
    from boonza.sirah import bead_atoms, sirahize

    aa = boonza.load(DATA / "1CRN_ph7.pdb")
    cg = sirahize(aa).system()
    beads, atoms = bead_atoms(cg, aa)
    assert sorted(beads.tolist()) == list(range(cg.natoms))
    np.testing.assert_allclose(np.asarray(cg.positions)[beads], np.asarray(aa.positions)[atoms],
                               atol=1e-3)  # fmt: skip


@pytest.mark.slow
def test_backmap_with_the_reference_follows_the_beads():
    from boonza.sirah import BackmapError, backmap, bead_atoms, sirahize

    aa = boonza.load(DATA / "1CRN_ph7.pdb")
    cg = sirahize(aa).system()
    # the frame is not the reference's: turned, moved, and every bead off by ~0.3 A
    rng = np.random.default_rng(1)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    frame = (
        np.asarray(cg.positions) @ q.T + [30.0, -12.0, 7.0] + rng.normal(0, 0.17, (cg.natoms, 3))
    )
    said = []
    placed = backmap(cg, aa, frame, minimize=False)
    out = backmap(cg, aa, frame, log=said.append)
    assert out.natoms == aa.natoms and out.atoms["name"].tolist() == aa.atoms["name"].tolist()
    assert out.atoms["formal_charge"].tolist() == aa.atoms["formal_charge"].tolist()
    assert out.nbonds == aa.nbonds
    np.testing.assert_array_equal(aa.positions, boonza.load(DATA / "1CRN_ph7.pdb").positions)
    beads, atoms = bead_atoms(cg, out)
    for s, limit in ((placed, 0.6), (out, 0.25)):  # rigid residues, then pulled onto the beads
        off = np.linalg.norm(np.asarray(s.positions)[atoms] - frame[beads], axis=1)
        assert np.sqrt((off**2).mean()) < limit
    assert _hands(out) == _hands(aa)
    omega = boonza.backbone_dihedrals(out)[2][0]
    assert np.nanmin(np.abs(omega)) > 150
    assert any("beads on their atoms" in line for line in said)
    with pytest.raises(BackmapError, match="positions for 205 beads"):
        backmap(cg, aa, frame[:-1])
    other = aa.copy()
    other.chains["name"] = np.array(["Z"] * other.nchains)
    with pytest.raises(BackmapError, match="no residue of the all-atom structure matches"):
        backmap(cg, other)


def test_backmap_puts_a_cap_with_its_neighbor_and_leaves_out_what_has_no_beads():
    from boonza.sirah import backmap, sirahize
    from boonza.viewer import edit

    aa = boonza.load(DATA / "1CRN_ph7.pdb")
    cg = sirahize(aa).system()
    capped = aa.copy()
    edit.cap(capped, 0, "N")
    water = capped.add_residue(name="HOH", chain=0, resid=900)
    capped.add_atom(int(getattr(water, "id", water)), name="O", anum=8, pos=[50.0, 50.0, 50.0])
    said = []
    shift = np.asarray(cg.positions) + [5.0, 0.0, 0.0]
    out = backmap(cg, capped, shift, minimize=False, log=said.append)
    names = [str(x) for x in out.residues["name"]]
    assert "ACE" in names and "HOH" not in names
    assert any("left out" in line and "HOH" in line for line in said)
    ace = out.select("resname ACE").ids
    was = capped.select("resname ACE").ids
    expected = np.asarray(capped.positions)[was] + [5.0, 0.0, 0.0]
    np.testing.assert_allclose(np.asarray(out.positions)[ace], expected, atol=1e-6)


@pytest.mark.slow
def test_backmap_without_a_reference_builds_the_protein():
    from boonza.sirah import BackmapError, backmap, from_beads, sirahize

    aa = boonza.load(DATA / "1CRN_ph7.pdb")
    cg = sirahize(aa).system()
    out = backmap(cg)
    assert boonza.sequence(out) == boonza.sequence(aa)
    assert out.natoms == aa.natoms  # every hydrogen, the charged termini's too
    assert sorted(_heavy(out)) == sorted(_heavy(aa))
    assert {str(n) for n in out.residues["name"]} >= {"CYX"}  # the three disulfides
    sg = [str(out.atoms["name"][a]).strip() for a in range(out.natoms)]
    assert (
        sum(sg[i] == "SG" == sg[j] for i, j in zip(out.bonds["i"], out.bonds["j"], strict=True))
        == 3
    )
    mine, theirs = _heavy(out), _heavy(aa)
    off = np.linalg.norm(np.asarray(out.positions)[[mine[k] for k in theirs]]
                         - np.asarray(aa.positions)[list(theirs.values())], axis=1)  # fmt: skip
    assert np.sqrt((off**2).mean()) < 0.6  # 0.28 A: what no bead fixes is the ends of Ile, Leu
    # SIRAH's own instructions are the closer of the two ways to build a residue
    for rules, limit in (("sirah", 0.5), ("ideal", 1.3)):
        raw = from_beads(cg, rules=rules)
        there = _heavy(raw)
        off = np.linalg.norm(np.asarray(raw.positions)[[there[k] for k in theirs]]
                             - np.asarray(aa.positions)[list(theirs.values())], axis=1)  # fmt: skip
        assert np.sqrt((off**2).mean()) < limit and raw.natoms == aa.natoms
    with pytest.raises(BackmapError, match="rules is"):
        from_beads(cg, rules="other")
    assert _hands(out) == _hands(aa)
    assert np.nanmin(np.abs(boonza.backbone_dihedrals(out)[2][0])) > 150


def test_backmap_command_takes_a_frame_of_a_trajectory(tmp_path, capsys):
    from boonza.cli import main
    from boonza.sirah import sirahize

    aa = boonza.load(DATA / "1CRN_ph7.pdb")
    cg = sirahize(aa).system()
    boonza.save(cg, str(tmp_path / "cg.dms"))
    with boonza.open_writer(str(tmp_path / "t.dcd"), cg.natoms) as w:
        for k in range(3):
            w.write(np.asarray(cg.positions) + [float(k), 0.0, 0.0])
    args = ["backmap", str(tmp_path / "cg.dms"), str(tmp_path / "aa.mae"),
            "-c", str(tmp_path / "t.dcd"), "-r", str(DATA / "1CRN_ph7.pdb"),
            "--no-minimize"]  # fmt: skip
    assert main(args) == 0
    last = boonza.load(str(tmp_path / "aa.mae"))
    np.testing.assert_allclose(
        last.positions, np.asarray(aa.positions) + [2.0, 0.0, 0.0], atol=2e-3
    )
    assert main([*args, "--frame", "0", "--frame", "1"]) == 0
    assert (tmp_path / "aa_00000.mae").exists() and (tmp_path / "aa_00001.mae").exists()
    assert main([*args, "--frame", "7"]) == 1
    assert "has 3 frames" in capsys.readouterr().err


def test_backmap_lays_nucleotides_on_their_beads():
    from boonza.sirah import BackmapError, backmap, bead_atoms, sirahize

    dna = boonza.load(DATA / "dna_duplex.pdb")
    cg = sirahize(dna, atoms="nucleic").system()
    # every bead, the one the topology calls O3' and the map C1X (on C1') too
    beads, atoms = bead_atoms(cg, dna)
    assert sorted(beads.tolist()) == list(range(cg.natoms))
    np.testing.assert_allclose(np.asarray(cg.positions)[beads], np.asarray(dna.positions)[atoms],
                               atol=1e-3)  # fmt: skip
    moved = np.asarray(cg.positions) + [0.0, 9.0, 0.0]
    out = backmap(cg, dna, moved, minimize=False)
    np.testing.assert_allclose(
        out.positions, np.asarray(dna.positions) + [0.0, 9.0, 0.0], atol=1e-6
    )
    with pytest.raises(BackmapError, match="no hydrogens"):  # this file has none
        backmap(cg, dna, moved)


def test_backmap_makes_a_wrapped_frame_whole():
    from boonza.sirah import backmap, sirahize

    aa = boonza.load(DATA / "1CRN_ph7.pdb")
    cg = sirahize(aa).system()
    side = 60.0
    box = np.eye(3) * side
    # the molecule across a box edge, as a trajectory writes it: cut in two
    wrapped = (np.asarray(cg.positions) - np.asarray(cg.positions).mean(axis=0)) % side
    assert np.ptp(wrapped, axis=0).max() > side / 2
    cut = backmap(cg, aa, wrapped, minimize=False)
    whole = backmap(cg, aa, wrapped, box=box, minimize=False)
    ca = aa.select("name CA").ids

    def spread(s):
        p = np.asarray(s.positions)[ca]
        return np.linalg.norm(p[:, None] - p[None], axis=2)

    np.testing.assert_allclose(spread(whole), spread(aa), atol=1e-3)
    assert np.abs(spread(cut) - spread(aa)).max() > side / 3


@pytest.mark.slow
def test_backmap_without_a_reference_builds_dna():
    from boonza import viparr
    from boonza.sirah import backmap, from_beads, read_table, sirahize

    table = read_table()
    assert table["sA"]["name"] == "ALA" and table["DAX"]["first"] == {"apply": "AX5"}
    assert table["sA"]["build"]["CB"] == ["+", ["CA", "N", "C"], [1.5, 109.0, -120.0]]
    dna = boonza.load(DATA / "dna_duplex.pdb")
    cg = sirahize(dna, atoms="nucleic").system()
    raw = from_beads(cg)
    names = sorted({str(n) for n in raw.residues["name"]})
    assert names == ["DA", "DC", "DC5", "DG", "DG3", "DT"]  # the strands' ends are their own
    heavy = raw.atoms["anum"] > 1
    assert int(heavy.sum()) == dna.natoms  # the file has no hydrogens
    assert int(raw.atoms["formal_charge"].sum()) == -38  # a phosphate each but the two 5' ends
    # every residue is its Amber template: atoms, hydrogens and bonds (adenine's H2,
    # which a bead sits on, is not added a second time)
    ff = viparr.load_forcefield("na.amber.bsc1")
    for r in range(raw.nresidues):
        tp = ff.template(str(raw.residues["name"][r]))
        have = sorted(str(raw.atoms["name"][a]) for a in raw.residue_atoms(r))
        assert have == sorted(n for n in tp.names if not n.startswith("$"))
    out = backmap(cg)
    rename = {"O1P": "OP1", "O2P": "OP2"}
    theirs = {(k[0], k[1], rename.get(k[2], k[2])): a for k, a in _heavy(dna).items()}
    mine = _heavy(out)
    assert sorted(mine) == sorted(theirs)
    off = np.linalg.norm(np.asarray(out.positions)[[mine[k] for k in theirs]]
                         - np.asarray(dna.positions)[list(theirs.values())], axis=1)  # fmt: skip
    assert np.sqrt((off**2).mean()) < 0.4  # 0.16 A


@pytest.mark.slow
def test_backmap_builds_swim_probes_the_reference_does_not_have():
    from boonza.sirah import backmap, bead_atoms, sirahize
    from boonza.sirah.probes import probe

    aa = boonza.load(DATA / "1CRN_ph7.pdb")
    protein = sirahize(aa).system()
    cg = protein.copy()
    for k, sequence in enumerate(("Y", "EK")):  # a single residue and a dipeptide
        p = probe(sequence).system()
        p.positions = np.asarray(p.positions) + [40.0 + 15 * k, 0.0, 0.0]
        p.chains["name"] = np.array(["LIG"] * p.nchains)
        p.residues["resid"] = np.asarray(p.residues["resid"]) + 900 + 10 * k
        cg.append(p)
    assert sorted({str(n) for n in cg.residues["name"]} & {"Y", "EK"}) == ["EK", "Y"]
    said = []
    out = backmap(cg, aa, log=said.append)
    probes = []  # in the order of the atoms, which is the order a file is written in
    for a in range(out.natoms):
        r = int(out.atoms["residue"][a])
        if str(out.chains["name"][out.residues["chain"][r]]) == "LIG" and (
            not probes or probes[-1][0] != r
        ):
            probes.append((r, str(out.residues["name"][r])))
    probes = [name for _, name in probes]
    # each with its caps, in order: a probe's ends are neutral beads
    assert probes == ["ACE", "TYR", "NME", "ACE", "GLU", "LYS", "NME"]
    assert any("built from their beads" in line for line in said)
    beads, atoms = bead_atoms(cg, out)
    assert sorted(beads.tolist()) == list(range(cg.natoms))
    off = np.linalg.norm(np.asarray(out.positions)[atoms] - np.asarray(cg.positions)[beads], axis=1)
    assert np.sqrt((off**2).mean()) < 0.3
    assert out.natoms > aa.natoms and _hands(out)[: len(_hands(aa))] == _hands(aa)


def _probes_on(aa, sequences, cg):
    """``cg`` with a probe of each sequence set around the protein's surface, far
    enough out to be clear of it and of each other."""
    from boonza.sirah.probes import probe

    centre = np.asarray(aa.positions).mean(axis=0)
    radius = np.linalg.norm(np.asarray(aa.positions) - centre, axis=1).max()
    for k, sequence in enumerate(sequences):
        p = probe(sequence).system()
        angle = 2 * np.pi * k / len(sequences)
        where = centre + np.array([np.cos(angle), np.sin(angle), 0.3]) * (radius + 5.0)
        p.positions = np.asarray(p.positions) - np.asarray(p.positions).mean(axis=0) + where
        p.chains["name"] = np.array(["LIG"] * p.nchains)
        p.residues["resid"] = np.asarray(p.residues["resid"]) + 900 + 10 * k
        cg.append(p)
    return cg


def _fragments(s, chain="LIG"):
    """{residue name: (atom names, formal charge)} of each residue of ``chain``."""
    names = np.array([str(x).strip() for x in s.chains["name"]])
    rc = names[np.asarray(s.residues["chain"])]
    res = np.asarray(s.atoms["residue"])
    fc = np.asarray(s.atoms["formal_charge"])
    out = {}
    for r in np.flatnonzero(rc == chain):
        mine = np.flatnonzero(res == r)
        out[str(s.residues["name"][r]).strip()] = (
            {str(s.atoms["name"][a]).strip() for a in mine},
            int(fc[mine].sum()),
        )
    return out


def test_backmap_cuts_swim_probes_down_to_their_side_chains():
    """``probe_side_chains``: a lone amino acid is laid on its beads whole, then its
    caps and backbone go and a hydrogen takes the place of whatever closed a valence.
    The side chain keeps its own charge; only the cut is neutral."""
    from boonza.sirah import backmap, sirahize

    aa = boonza.load(DATA / "1CRN_ph7.pdb")
    cg = _probes_on(aa, ("E", "K", "S", "V"), sirahize(aa).system())
    said = []
    out = backmap(cg, aa, minimize=False, probe_side_chains=True, log=said.append)
    assert any("backbones and caps dropped" in line for line in said)
    frags = _fragments(out)
    assert set(frags) == {"GLU", "LYS", "SER", "VAL"}  # no ACE, no NME
    # glutamate is propanoate: a methyl where CA was, and the side chain's own -1
    assert frags["GLU"] == ({"HCB", "CB", "HB2", "HB3", "CG", "HG2", "HG3", "CD", "OE1",
                             "OE2"}, -1)  # fmt: skip
    assert frags["SER"] == ({"HCB", "CB", "HB2", "HB3", "OG", "HG"}, 0)  # methanol
    assert frags["LYS"][1] == 1  # butylammonium: a probe's charge is its side chain's
    assert frags["VAL"][1] == 0
    for name, (atoms, _) in frags.items():  # the cut end is a hydrogen, named for it
        assert "HCB" in atoms, name
        assert not atoms & {"N", "CA", "C", "O", "HA"}, name
    for a in range(out.natoms):  # no hydrogen with two bonds, no radical left behind
        if np.asarray(out.atoms["anum"])[a] == 1:
            assert len(np.asarray(out.bonded_atoms(a)).ravel()) == 1


def test_backmap_leaves_a_probes_ring_whole_so_proline_stays_proline():
    """Proline's ring runs back through N and CA, so they are side chain as much as
    backbone: cutting at CA would leave propane, which says nothing about proline.  The
    ring is kept and capped at both ends instead, which makes it pyrrolidine."""
    from boonza.sirah import backmap, sirahize

    aa = boonza.load(DATA / "1CRN_ph7.pdb")
    cg = _probes_on(aa, ("P",), sirahize(aa).system())
    out = backmap(cg, aa, minimize=False, probe_side_chains=True)
    frags = _fragments(out)
    assert set(frags) == {"PRO"}
    atoms, charge = frags["PRO"]
    # pyrrolidine: the five ring atoms, a hydrogen where the carbonyl was and another
    # where the preceding residue was, and no carbonyl
    assert atoms == {"N", "CA", "CB", "CG", "CD", "HA", "HB2", "HB3", "HG2", "HG3",
                     "HD2", "HD3", "HN", "HCA"}  # fmt: skip
    assert charge == 0
    ring = {"N", "CA", "CB", "CG", "CD"}
    names = [str(x).strip() for x in out.atoms["name"]]
    rn = [str(x).strip() for x in out.residues["name"]]
    kept = [a for a in range(out.natoms) if rn[int(out.atoms["residue"][a])] == "PRO"]
    bonds = {frozenset((names[b.first.id], names[b.second.id])) for b in out.bonds
             if b.first.id in kept and b.second.id in kept}  # fmt: skip
    for pair in (("N", "CA"), ("CA", "CB"), ("CB", "CG"), ("CG", "CD"), ("CD", "N")):
        assert frozenset(pair) in bonds, f"the ring is broken at {pair}"
    assert frozenset(("HN", "HCA")) not in bonds  # not bonded to each other, as N-CA was
    assert {names[a] for a in kept} & ring == ring


@pytest.mark.slow
def test_backmap_leaves_a_dipeptide_probe_whole():
    """``probe_side_chains`` is for lone amino acids.  A dipeptide's two side chains
    are one molecule, and cutting it would make two that no longer record having been
    tethered, so it is left exactly as it is -- caps, backbone and all."""
    from boonza.sirah import backmap, sirahize

    aa = boonza.load(DATA / "1CRN_ph7.pdb")
    cg = _probes_on(aa, ("EK", "S"), sirahize(aa).system())
    said = []
    out = backmap(cg, aa, minimize=False, probe_side_chains=True, log=said.append)
    assert any("left whole, being no lone amino acid" in line for line in said)
    frags = _fragments(out)
    assert set(frags) == {"ACE", "GLU", "LYS", "NME", "SER"}
    assert {"N", "CA", "C", "O"} <= frags["GLU"][0]  # its backbone is still there
    assert frags["SER"][0] == {"HCB", "CB", "HB2", "HB3", "OG", "HG"}  # the lone one cut


def test_backmap_says_when_there_are_no_probes_to_cut_down():
    from boonza.sirah import backmap, sirahize

    aa = boonza.load(DATA / "1CRN_ph7.pdb")
    cg = sirahize(aa).system()
    said = []
    backmap(cg, aa, minimize=False, probe_side_chains=True, log=said.append)
    assert any("no probes here to cut down" in line for line in said)


@pytest.mark.slow
def test_backmap_keeps_hands_and_trans_bonds_against_the_beads():
    from boonza.sirah import backmap, sirahize

    aa = boonza.load(DATA / "1CRN_ph7.pdb")
    cg = sirahize(aa).system()
    # beads that sit as a mirror image at one residue: its side chain's first bead
    # through the plane of its backbone beads, which is the other hand
    names = [str(n) for n in cg.atoms["name"]]
    res = np.asarray(cg.atoms["residue"])
    r = next(r for r in range(cg.nresidues) if str(cg.residues["name"][r]) == "sF")
    at = {names[b]: b for b in np.flatnonzero(res == r)}
    frame = np.array(cg.positions, float)
    n, ca, o, side = (frame[at[k]] for k in ("GN", "GC", "GO", "BCG"))
    normal = np.cross(n - ca, o - ca)
    normal /= np.linalg.norm(normal)
    frame[at["BCG"]] = side - 2 * np.dot(side - ca, normal) * normal
    out = backmap(cg, aa, frame)
    assert _hands(out) == _hands(aa)
    assert np.nanmin(np.abs(boonza.backbone_dihedrals(out)[2][0])) > 150


@pytest.mark.slow
def test_backmap_is_one_entry_for_every_model(tmp_path, capsys):
    from boonza.cli import main
    from boonza.sirah import sirahize

    aa = boonza.load(DATA / "1CRN_ph7.pdb")
    cg = sirahize(aa).system()
    assert boonza.detect_model(cg) == "sirah" and boonza.detect_model(aa) is None
    dna = sirahize(boonza.load(DATA / "dna_duplex.pdb"), atoms="nucleic").system()
    assert boonza.detect_model(dna) == "sirah"
    out = boonza.backmap(cg, aa, minimize=False)  # found by its beads, and SIRAH's options
    np.testing.assert_allclose(out.positions, aa.positions, atol=1e-6)
    martini = boonza.martinize(aa).system()
    assert boonza.detect_model(martini) == "martini"
    with pytest.raises(ValueError, match="Martini beads cannot be turned back"):
        boonza.backmap(martini)
    with pytest.raises(ValueError, match="neither SIRAH's nor Martini's"):
        boonza.backmap(aa)
    with pytest.raises(ValueError, match="model is one of"):
        boonza.backmap(cg, model="other")
    boonza.save(cg, str(tmp_path / "cg.dms"))
    args = ["backmap", str(tmp_path / "cg.dms"), str(tmp_path / "aa.mae"),
            "-r", str(DATA / "1CRN_ph7.pdb"), "--no-minimize"]  # fmt: skip
    assert main(args) == 0 and "(sirah)" in capsys.readouterr().out
    assert main([*args, "--model", "martini"]) == 1
    assert "Martini beads cannot be turned back" in capsys.readouterr().err


@pytest.mark.slow
def test_a_sirah_side_chain_probe_leaves_its_backbone_out(crambin_all_atom):
    """SingleAminoAcidSideChain18 in SIRAH: no GN, GC or GO, the bonded terms that
    reached them gone, the side chain's charge -- the backbone's +0.4 and -0.4
    with them -- and the box still builds and holds together."""
    from boonza.md.cgswim import build_sirah
    from boonza.sirah import OPENMM_OPTIONS, sirahize
    from boonza.sirah.probes import probe, probe_charge, single_sequences

    pytest.importorskip("openmm")
    charges = {"R": 1, "K": 1, "D": -1, "E": -1}
    for q in single_sequences():
        whole, side = probe(q), probe(q, side_chain=True)
        names = [b.name for b in side.molecules[0].beads]
        assert names == [b.name for b in whole.molecules[0].beads
                         if b.name not in ("GN", "GC", "GO")]  # fmt: skip
        assert side.molecules[0].name == f"probe_{q}_sc"
        assert probe_charge(q, side_chain=True) == pytest.approx(charges.get(q, 0))
        mol = side.molecules[0]
        for rows in (mol.bonds, mol.pairs, mol.angles, mol.dihedrals, mol.impropers):
            assert all(max(row) < len(names) for row in rows)
        assert not mol.impropers or len(names) >= 4
    protein = sirahize(crambin_all_atom)
    probes = [probe(q, side_chain=True) for q in ("K", "D", "W", "V")]
    box = np.full(3, float(np.ptp(protein.positions, axis=0).max()) + 20.0)
    m = build_sirah(protein, probes, 2, box, np.random.default_rng(0), salt=0.15)
    s = m.system()
    assert s.natoms == m.nbeads
    assert np.isfinite(boonza.openmm_energies(s, **OPENMM_OPTIONS)["total"])
