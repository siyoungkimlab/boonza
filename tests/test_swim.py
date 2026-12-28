"""boonza swim: sizes, diverse dealing, ligand force fields, placement, simulations."""

import csv
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from test_gaff import AMBERHOME, _mapped, needs_amber

import boonza
from boonza import gaff, viparr
from boonza.md import swim
from boonza.md.config import parse_arguments
from boonza.md.run import run_workflow

DIPEPTIDE = (
    "[CH3:1][C:2](=[O:3])[NH:4][C@@H:5]([CH3:6])[C:7](=[O:8])[NH:9][CH3:10]",
    ["ACE 1 CH3", "ACE 1 C", "ACE 1 O", "ALA 2 N", "ALA 2 CA", "ALA 2 CB", "ALA 2 C",
     "ALA 2 O", "NME 3 N", "NME 3 CH3"],
)  # fmt: skip
SERIES = ["CCO", "CCCO", "CCCCO", "CCCCCO", "CCN", "CCCN", "CCCCN", "CCCCCN",
          "CC(=O)O", "CCC(=O)O", "CCCC(=O)O", "CCCCC(=O)O",
          "c1ccccc1", "Cc1ccccc1", "CCc1ccccc1", "CCCc1ccccc1"]  # fmt: skip
SHORT = ["--padding-nm", "1.0", "--platform", "CPU", "--equilibration-ns", "0.001",
         "--equilibration-report-interval-ns", "0.001", "--production-ns", "0.002",
         "--production-report-interval-ns", "0.001", "--checkpoint-interval-ns", "0.001",
         "--performance-interval-ns", "0.001"]  # fmt: skip


def quiet(*_):
    pass


@pytest.fixture(scope="module")
def protein(tmp_path_factory):
    path = tmp_path_factory.mktemp("in") / "protein.dms"
    boonza.save(_mapped(*DIPEPTIDE, "A"), path)
    return path


@pytest.fixture(scope="module")
def peptides(tmp_path_factory):
    """Four capped peptides in one SDF file (no residue information)."""
    lib = None
    for name, side in (("ala", "C"), ("gly", None), ("ser", "CO"), ("val", "C(C)C")):
        smi = f"CC(=O)N[C@@H]({side})C(=O)NC" if side else "CC(=O)NCC(=O)NC"
        s = boonza.from_smiles(smi, name=f"ace-{name}-nme")
        if lib is None:
            lib = s
        else:
            lib.append(s)
    path = tmp_path_factory.mktemp("in") / "peptides.sdf"
    boonza.save(lib, path)
    return path


# ---- which ligands go together ----------------------------------------------------


def test_simulation_sizes():
    assert swim.simulation_sizes(500, 5) == [5] * 100
    assert swim.simulation_sizes(501, 5) == [5] * 99 + [6]
    assert swim.simulation_sizes(502, 5) == [5] * 98 + [6, 6]
    assert swim.simulation_sizes(7, 5) == [7]
    assert swim.simulation_sizes(3, 5) == [3]
    with pytest.raises(ValueError):
        swim.simulation_sizes(10, 0)


def test_deal_spreads_similar_ligands():
    mols = [Chem.MolFromSmiles(s) for s in SERIES]
    groups = swim.deal(mols, 4)
    assert groups == swim.deal(mols, 4)  # deterministic
    series = [j // 4 for j in range(16)]  # alcohols, amines, acids, aromatics
    assert all(sorted(series[j] for j in g) == [0, 1, 2, 3] for g in groups)
    # the extra ligand of 17 goes to the last simulation
    more = swim.deal([*mols, Chem.MolFromSmiles("CCCCCCO")], 4)
    assert [len(g) for g in more] == [4, 4, 4, 5]
    # ligands with the same bond graph never share a simulation
    same = [Chem.MolFromSmiles(s) for s in ("CCO", "CCO", "CCO", "c1ccccc1", "CCN", "CCCl")]
    keys = [Chem.MolToSmiles(m) for m in same]
    for g in swim.deal(same, 2, keys=keys):
        assert len({keys[j] for j in g}) == len(g)


# ---- ligands ----------------------------------------------------------------------


def test_peptides_take_the_protein_force_field():
    ffs = [viparr.load_forcefield("aa.amber.ff14SB")]
    pep = boonza.from_smiles("CC(=O)N[C@@H](C)C(=O)NCC(=O)NC", name="PEP")
    split = swim.split_peptide(pep, ffs)
    assert split.residues["name"].tolist() == ["ACE", "ALA", "GLY", "NME"]
    assert (np.diff(split.atoms["residue"]) >= 0).all()  # residues contiguous
    assert gaff.find_unmatched(split, ffs) == []
    # a molecule with an amide that is not a peptide stays whole
    assert swim.split_peptide(boonza.from_smiles("CC(=O)NCc1ccccc1"), ffs) is None


def test_a_ligand_keeps_its_own_force_field():
    host = viparr.load_forcefield("aa.amber.ff14SB")
    ref = boonza.parameterize(_mapped(*DIPEPTIDE, "A"), [host])
    patch = viparr.patch_from_system(ref, "L000", "L000", rules=host.rules)
    one = swim._one_residue(ref.clone(structure_only=True), "L000")
    got = boonza.parameterize(one, [viparr.merge_forcefields(host, patch)])
    kinds = ("atoms", "residues", "chains", "cts", "bonds")
    assert [d for d in boonza.diff(got, ref, canonical=True) if d.kind not in kinds] == []
    assert np.allclose(got.atoms["charge"], ref.atoms["charge"])
    bad = ref.copy()
    bad.table("pair_12_6_es").params["qij"] = bad.table("pair_12_6_es").params["qij"] * 1.2
    with pytest.raises(viparr.ViparrError, match="1-4 pairs"):
        viparr.patch_from_system(bad, "L001", "L001", rules=host.rules)
    cmap = boonza.parameterize(_mapped(*DIPEPTIDE, "A"), ["aa.amber.ff19SB"])
    with pytest.raises(viparr.ViparrError, match="torsiontorsion_cmap"):
        viparr.patch_from_system(cmap, "L002", "L002")


def test_sdf_records_keep_their_own_name(tmp_path):
    lib = None
    for name, smi in (("FRAG000101", "CCO"), ("FRAG000102", "c1ccccc1"), ("", "CC(=O)N")):
        s = boonza.from_smiles(smi, name=name)
        if lib is None:
            lib = s
        else:
            lib.append(s)
    path = tmp_path / "frags.sdf"
    boonza.save(lib, path)
    ligands = swim.load_library(path, [viparr.load_forcefield("aa.amber.ff14SB")])
    assert [x.name for x in ligands[:2]] == ["FRAG000101", "FRAG000102"]
    # the record's own name becomes the residue name, whatever its length
    assert [x.system.residues["name"].tolist()[0] for x in ligands] == [
        "FRAG000101", "FRAG000102", "LIG",  # an unnamed record falls back to LIG
    ]  # fmt: skip
    assert swim._resname("ligand 7") == "LIG"  # the placeholder _entries makes up
    assert swim._resname("  two words ") == "two_words"


def test_a_library_is_a_file_or_a_probe_library(tmp_path):
    """boonza ships no fragment files: a library of fragments is a file of your
    own, and the libraries it offers by name are the probes it builds."""
    assert swim.bundled_libraries() == ["Dipeptide105", "Dipeptide196", "SingleAminoAcid18",
                                        "SingleAminoAcidSideChain18"]  # fmt: skip
    path = tmp_path / "frags.sdf"
    boonza.save(boonza.from_smiles("CCO", name="FRAG000101"), path)
    assert swim.find_library(path) == path
    # the message lists every library there is
    with pytest.raises(FileNotFoundError, match="Dipeptide105, Dipeptide196, SingleAminoAcid18"):
        swim.find_library("no-such-library")


def test_place_keeps_copies_apart(protein):
    prot = boonza.load(protein)
    ligs = [
        swim._one_residue(boonza.from_smiles(s), f"L00{k}")
        for k, s in enumerate(("CCO", "c1ccccc1"))
    ]
    edge = 30.0
    out = swim.place(prot, ligs, 3, edge, np.random.default_rng(0), clearance=3.0)
    assert out.natoms == prot.natoms + 3 * sum(lig.natoms for lig in ligs)
    heavy = out.atoms["anum"] > 1
    mol = np.asarray(out.fragids)
    pos = out.positions
    for f in np.unique(mol[prot.natoms :]):
        mine = heavy & (mol == f)
        rest = heavy & (mol != f)
        d = np.linalg.norm(pos[mine][:, None] - pos[rest][None], axis=-1)
        assert d.min() >= 3.0
    center = prot.positions.mean(0)
    assert (np.abs(pos - center) <= edge / 2 + 1e-6).all()
    again = swim.place(prot, ligs, 3, edge, np.random.default_rng(0), clearance=3.0)
    assert np.allclose(again.positions, pos)  # the same seed places them the same


# ---- simulations ------------------------------------------------------------------


@pytest.mark.slow
def test_swim_prepares_and_runs(tmp_path, protein, peptides):
    work = tmp_path / "swim"
    args = parse_arguments([str(protein), "--workdir", str(work), *SHORT,
                            "--dihedral-restraint", "bb", "--rem",
                            "--distance-restraint", "chain A and resname ACE and name O",
                            "chain A and resname NME and name N",
                            "--position-restraint", "chain A and name CA"])  # fmt: skip
    sims = swim.prepare(args, peptides, types=2, copies=2, log=quiet, repel=True)
    assert [d.name for d in sims] == ["sim_000", "sim_001"]
    rows = list(csv.DictReader((work / "assignment.csv").open(encoding="utf-8")))
    assert sorted(r["name"] for r in rows) == ["ace-ala-nme", "ace-gly-nme", "ace-ser-nme",
                                               "ace-val-nme"]  # fmt: skip
    assert all((work / "ligands" / f"L00{k}" / "standard").is_file() for k in range(4))
    lines = (work / "simulations.txt").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and lines[0].startswith("boonza md --config ")
    inp = boonza.load(sims[0] / "input.dms")
    assert int((inp.residues["name"] == "ACE").sum()) == 1 + 2 * 2  # protein + 2 x 2 copies
    settings = parse_arguments(["--config", str(sims[0] / "md.toml")])
    assert settings.repulsion_selection == "chain LIG"  # asked for, so on the ligands' chain
    assert settings.dihedral_restraint_selection == "not chain LIG"  # the ligands swim
    lig_rows = list(csv.DictReader((sims[0] / "ligands.csv").open(encoding="utf-8")))
    assert len(lig_rows) == 4 and lig_rows[0]["first_resid"] == "1"  # 2 types x 2 copies
    assert set(inp.chains["name"].tolist()) == {"A", "LIG"}
    assert settings.rem  # a run-time setting: the swim carries it to every run
    said = []
    run_workflow(settings, log=said.append)
    assert any(line.startswith("REM: soft energy") for line in said)
    # a run-time setting too: every run holds the springs on its own built system
    assert settings.distance_restraints == [["chain A and resname ACE and name O",
                                             "chain A and resname NME and name N"]]  # fmt: skip
    assert any(line.startswith("Distance restraints: 1 springs") for line in said)
    # and so are the position restraints: the protein's CA held, the ligands free
    assert settings.position_restraints == ["chain A and name CA"]
    held = list(csv.DictReader((sims[0] / "md" / "position_restraints.csv").open(encoding="utf-8")))
    assert len(held) == 1 and held[0]["label"].startswith("A:") and held[0]["label"].endswith(":CA")
    state = sims[0] / "md" / "state.csv"
    assert len(state.read_text(encoding="utf-8").splitlines()) == 3
    assert "LigandRepulsion" in (sims[0] / "md" / "system.xml").read_text(encoding="utf-8")
    restrained = list(
        csv.DictReader((sims[0] / "md" / "dihedral_restraints.csv").open(encoding="utf-8"))
    )
    assert {r["chain_id"] for r in restrained} == {"A"}  # the peptide ligands are not held
    # prepared again, the started simulation is left alone
    swim.prepare(args, peptides, types=2, copies=2, log=quiet)
    assert len(state.read_text(encoding="utf-8").splitlines()) == 3


def test_swim_with_a_parameterized_library(tmp_path, protein):
    host = viparr.load_forcefield("aa.amber.ff14SB")
    lig = boonza.parameterize(_mapped(*DIPEPTIDE, "B"), [host])
    lib = tmp_path / "ligands.dms"
    boonza.save(lig, lib)
    args = parse_arguments([str(protein), "--workdir", str(tmp_path / "swim"), "-f",
                            "aa.amber.ff14SB", "-f", "water.tip3p", "-f",
                            "ions.amber1jc.tip3p"])  # fmt: skip
    (sim,) = swim.prepare(args, lib, types=1, copies=2, log=quiet)
    placed = boonza.load(sim / "input.dms")
    lig = placed.residues["chain"] == int(np.flatnonzero(placed.chains["name"] == "LIG")[0])
    assert set(placed.residues["name"][lig].tolist()) == {"LIG"}  # told apart by resid
    settings = parse_arguments(["--config", str(sim / "md.toml")])
    # swim starts from boonza md's defaults: neither restraints nor repulsion
    assert settings.dihedral_restraint == "none"
    assert settings.repulsion_selection is None
    patch = tmp_path / "swim" / "ligands" / "L000" / "patch"
    assert (patch / "templates").is_file()
    from boonza.md.config import load_configuration
    from boonza.md.prepare import build_system

    settings = load_configuration(sim / "md.toml")
    assert str(patch.resolve()) in settings["forcefields"][0]
    built, info = build_system(parse_arguments(["--config", str(sim / "md.toml")]), sim,
                               log=quiet)  # fmt: skip
    assert not (sim / "gaff2_patch").exists()  # the ligand needed no GAFF2
    assert abs(built.atoms["charge"].sum()) < 1e-6


@needs_amber
def test_swim_parameterizes_small_molecules_once(tmp_path, protein):
    lib = None
    for smi in ("CCO", "Oc1ccccc1", "CC(=O)N"):
        s = boonza.from_smiles(smi)
        if lib is None:
            lib = s
        else:
            lib.append(s)
    path = tmp_path / "small.sdf"
    boonza.save(lib, path)
    assert AMBERHOME is not None
    args = parse_arguments([str(protein), "--workdir", str(tmp_path / "swim")])
    (sim,) = swim.prepare(args, path, types=3, copies=1, jobs=2, log=quiet)
    for k in range(3):
        tpl = viparr.load_forcefield(tmp_path / "swim" / "ligands" / f"L00{k}" / "patch",
                                     require_rules=False).templates  # fmt: skip
        assert all(t.name.startswith(f"L00{k}_") for t in tpl)
        assert all(b.endswith(f"~L00{k}") for t in tpl for b in t.btype if b)
    from boonza.md.prepare import load_input

    inp = load_input(sim / "input.dms")
    ffs = swim._load_forcefields(parse_arguments(["--config", str(sim / "md.toml")]).forcefields)
    assert gaff.find_unmatched(inp, ffs) == []  # the simulation needs no GAFF2 of its own


@pytest.mark.slow
def test_the_probe_libraries_are_ligand_libraries_too():
    """The same chemistry a coarse-grained swim swims, for an all-atom one: the
    probes are peptides, so they are built here rather than read from a file, and
    an all-atom run of them reads against a Martini or SIRAH run of the same."""
    assert "SingleAminoAcid18" in swim.bundled_libraries()
    assert "Dipeptide105" in swim.bundled_libraries()

    assert swim.find_library("SingleAminoAcid18") == "SingleAminoAcid18"
    assert swim.find_library("dipeptide105") == "dipeptide105"  # the name as given
    with pytest.raises(FileNotFoundError, match="SingleAminoAcid18"):
        swim.find_library("NoSuchLibrary")  # and the message lists what there is

    one = swim.peptide_library("SingleAminoAcid18")
    assert len(one) == 18
    assert [title for title, _ in one] == list(
        __import__("boonza.martini.probes", fromlist=["x"]).single_sequences()
    )
    for title, mol in one:
        assert len(title) == 1
        assert (np.asarray(mol.atoms["anum"]) == 1).any()  # all-atom, hydrogens and all
        names = [str(n) for n in mol.residues["name"]]
        assert names[0] == "ACE" and names[-1] == "NME" and len(names) == 3  # capped
        assert "OXT" not in [str(n) for n in mol.atoms["name"]]
        # the side chains charged as the coarse-grained probes' are, the ends not at all
        assert int(np.asarray(mol.atoms["formal_charge"]).sum()) == PROBE_CHARGE.get(title, 0)
        assert (np.diff(mol.atoms["residue"]) >= 0).all()  # each residue's atoms together

    two = swim.peptide_library("Dipeptide105")
    assert len(two) == 105 and all(len(t) == 2 for t, _ in two)
    for title, mol in two:
        assert [str(n) for n in mol.residues["name"]][::3] == ["ACE", "NME"]  # ACE X Y NME
        assert int(np.asarray(mol.atoms["formal_charge"]).sum()) == sum(
            PROBE_CHARGE.get(x, 0) for x in title
        )


#: A probe's charge at pH 7, as Martini and SIRAH give it: its side chains'.
PROBE_CHARGE = {"R": 1, "K": 1, "D": -1, "E": -1}


@pytest.mark.slow
def test_an_all_atom_probe_takes_the_protein_force_field(tmp_path, protein, monkeypatch):
    """Capped, every residue of a probe is one the protein force field has a
    template for: no GAFF2 job, and each probe carries its side chains' charge."""

    def job(work):
        raise AssertionError(f"GAFF2 asked for {work[1]}")

    monkeypatch.setattr(swim, "_gaff2_job", job)
    work = tmp_path / "swim"
    args = parse_arguments([str(protein), "--workdir", str(work)])
    (sim,) = swim.prepare(args, "SingleAminoAcid18", types=18, copies=1, log=quiet)
    assert all((work / "ligands" / swim.code(k) / "standard").is_file() for k in range(18))
    from boonza.md.prepare import build_system

    built, _ = build_system(parse_arguments(["--config", str(sim / "md.toml")]), sim, log=quiet)
    assert not (sim / "gaff2_patch").exists()
    lig = np.flatnonzero(built.chains["name"] == "LIG")  # a chain a probe
    q = np.asarray(built.atoms["charge"], float)
    res = np.asarray(built.atoms["residue"])
    mine = np.flatnonzero(np.isin(np.asarray(built.residues["chain"]), lig))
    assert len(mine) == 3 * 18  # ACE X NME, each probe once
    from boonza.martini.probes import ALL_LETTERS

    for ace, x, nme in mine.reshape(-1, 3):
        name = str(built.residues["name"][x])
        assert (str(built.residues["name"][ace]), str(built.residues["name"][nme])) == (
            "ACE", "NME")  # fmt: skip
        letter = ALL_LETTERS[{"HIE": "HIS"}.get(name, name)]
        charge = q[np.isin(res, [ace, x, nme])].sum()
        assert abs(charge - PROBE_CHARGE.get(letter, 0)) < 1e-4, (name, charge)


@pytest.mark.slow
def test_a_built_library_loads_as_ligands():
    """Each one a Ligand with its own code and SMILES, as a file's entries are."""
    ligands = swim.load_library("SingleAminoAcid18", [])
    assert len(ligands) == 18
    assert [lig.code for lig in ligands[:3]] == ["L000", "L001", "L002"]
    assert [lig.name for lig in ligands[:3]] == ["R", "N", "D"]  # the sequence is the title
    assert len({lig.smiles for lig in ligands}) == 18  # eighteen different molecules
    assert all(lig.source is None for lig in ligands)  # none brings a force field of its own


def test_a_library_ignores_components_left_empty(tmp_path):
    """A file written by an editor can carry cts whose atoms are gone (boonza no longer
    writes one, but files saved before do).  They are not ligands: counting them gave a
    simulation each and a molecule with no atoms to place."""
    lib = boonza.from_smiles("Cc1c[nH]c2ccccc12", name="skatole")
    for _ in range(3):
        lib.add_ct("LIG")  # as a molecule added in the viewer and deleted again leaves
    path = tmp_path / "library.dms"
    boonza.save(lib, path)
    assert boonza.load(path).ncts == 4
    ligands = swim.load_library(path, [])
    assert [lig.name for lig in ligands] == ["skatole"]
    assert [lig.system.natoms for lig in ligands] == [lib.natoms]


def test_swim_charges_ligands_at_the_geometry_asked_for(tmp_path, protein, monkeypatch):
    """--charge-geometry reaches each ligand's GAFF2 job; a patch kept from a swim
    charged at the other geometry is made again, one at the same is kept."""
    lib = boonza.from_smiles("CCO")
    path = tmp_path / "small.sdf"
    boonza.save(lib, path)
    given = []

    def job(work):
        d, _, _, opts = work
        given.append(opts["charge_geometry"])
        (Path(d) / "patch").mkdir(exist_ok=True)
        (Path(d) / "patch" / "templates").write_text("", encoding="utf-8")
        return str(Path(d) / "patch")

    monkeypatch.setattr(swim, "_gaff2_job", job)
    args = parse_arguments([str(protein), "--charge-geometry", "reference"])
    ffs = swim._load_forcefields(args.forcefields)
    ligands = swim.load_library(path, ffs)
    root = tmp_path / "ligands"
    for geometry in ("reference", "reference", "optimized"):
        args.charge_geometry = geometry
        swim.ligand_patches(ligands, args, ffs, root, log=quiet)
    assert given == ["reference", "optimized"]
    assert (root / ligands[0].code / "charge_geometry").read_text(
        encoding="utf-8"
    ).strip() == "optimized"


def test_swim_gives_each_ligand_the_pseudopeptide_mode(tmp_path, protein, monkeypatch):
    """--pseudopeptide reaches each ligand's GAFF2 job, as it reaches boonza md's; a
    patch kept from a swim made without it (or in the other mode) is made again."""
    # part peptide: a benzylamide is no residue, so the swim does not take it as one
    lib = boonza.from_smiles("CC(=O)N[C@@H](C)C(=O)NCc1ccccc1")
    path = tmp_path / "small.sdf"
    boonza.save(lib, path)
    given = []

    def job(work):
        d, _, _, opts = work
        given.append(opts["pseudopeptide"])
        (Path(d) / "patch").mkdir(exist_ok=True)
        (Path(d) / "patch" / "templates").write_text("", encoding="utf-8")
        return str(Path(d) / "patch")

    monkeypatch.setattr(swim, "_gaff2_job", job)
    args = parse_arguments([str(protein), "--pseudopeptide"])
    assert args.pseudopeptide == "protein"
    ffs = swim._load_forcefields(args.forcefields)
    ligands = swim.load_library(path, ffs)
    root = tmp_path / "ligands"
    for mode in ("off", "off", "protein", "protein", "types"):
        args.pseudopeptide = mode
        swim.ligand_patches(ligands, args, ffs, root, log=quiet)
    assert given == ["off", "protein", "types"]


def test_an_all_atom_side_chain_probe_is_a_small_molecule_for_gaff2(tmp_path, protein,
                                                                   monkeypatch):  # fmt: skip
    """SingleAminoAcidSideChain18, all-atom: each side chain as a molecule of its own,
    from CB (benzene, phenol, indole and imidazole without it; proline a neutral
    pyrrolidine), charged as at pH 7.  No protein template matches one, so every
    probe goes to the ligand force field."""
    from boonza.martini.probes import single_sequences

    mols = dict(swim.side_chain_library())
    assert list(mols) == single_sequences()
    for q, mol in mols.items():
        assert int(np.asarray(mol.atoms["formal_charge"]).sum()) == PROBE_CHARGE.get(q, 0)
        assert {str(n) for n in mol.residues["name"]} == {q}
    smiles = {q: Chem.CanonSmiles(Chem.MolToSmiles(swim._rdkit(m))) for q, m in mols.items()}
    assert smiles["F"] == "c1ccccc1" and smiles["H"] == "c1c[nH]cn1"  # no CB on the rings
    assert smiles["P"] == "C1CCNC1"  # pyrrolidine, not pyrrolidinium
    assert smiles["K"] == "CCCC[NH3+]" and smiles["D"] == "CC(=O)[O-]"  # from CB
    assert smiles["V"] == "CCC" and smiles["T"] == "CCO"
    given = []

    def job(work):
        given.append(work[1])
        (Path(work[0]) / "patch").mkdir(exist_ok=True)
        (Path(work[0]) / "patch" / "templates").write_text("", encoding="utf-8")
        return str(Path(work[0]) / "patch")

    monkeypatch.setattr(swim, "_gaff2_job", job)
    args = parse_arguments([str(protein)])
    ffs = swim._load_forcefields(args.forcefields)
    ligands = swim.load_library("SingleAminoAcidSideChain18", ffs)
    assert [lig.name for lig in ligands] == single_sequences()
    swim.ligand_patches(ligands, args, ffs, tmp_path / "ligands", log=quiet)
    assert given == [lig.code for lig in ligands]  # every one to GAFF2
