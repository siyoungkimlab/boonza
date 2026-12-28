"""Dipeptide probes and the Martini side of ``boonza swim``."""

import tomllib
from pathlib import Path

import numpy as np
import pytest

import boonza
from boonza.martini.probes import (
    LETTERS,
    PROBE_PREFIX,
    PROBE_RESIDUES,
    probe,
    probe_charge,
    probe_sequences,
)
from boonza.md.cgswim import build, groups_of, place, prepare
from boonza.md.config import DEFAULTS, parse_arguments

DATA = Path(__file__).parent / "data"


def test_the_probe_library():
    """Every pair of the 14 residues, once; the small and the doubled-up ones
    (Ala, Gly, Val, Asp, Asn) and the reactive ones (Cys) are left out."""
    seqs = probe_sequences()
    assert len(seqs) == 105 == 14 * 15 // 2
    assert len(set(seqs)) == len(seqs)
    assert not {"A", "G", "V", "D", "N", "C", "U"} & set("".join(seqs))
    assert set("".join(seqs)) == {LETTERS[r] for r in PROBE_RESIDUES}
    assert "RE" in seqs and "ER" not in seqs  # XY and YX are one probe


@pytest.mark.slow
@pytest.mark.parametrize(("sequence", "charge"), [
    ("EK", 0.0), ("RR", 2.0), ("EE", -2.0), ("HH", 0.0), ("WY", 0.0), ("RE", 0.0),
])  # fmt: skip
def test_probes_carry_the_charges_of_ph_7(sequence, charge):
    """Arg and Lys +1, Glu -1, His neutral: the ends are capped, so only the
    side chains count (boonza's own peptides are built neutral, which is why
    the probe is mapped from the heavy atoms)."""
    assert probe_charge(sequence) == charge
    ends = [n for n in probe(sequence).molecules[0].nodes if n["atomname"] == "BB"]
    assert [(n["atype"], n["charge"]) for n in ends] == [("P6", 0.0)] * 2


def test_probes_are_free_to_bend():
    """No secondary structure, no side-chain corrections, no elastic network:
    a probe is a small molecule, not a piece of folded protein."""
    m = probe("WY")
    mol = m.molecules[0]
    assert not any("cgsecstruct" in n for n in mol.nodes)
    assert not [t for t in mol.interactions["dihedrals"]
                if t.meta.get("group", "").startswith("SC-BB-BB-SC")]  # fmt: skip
    assert not [t for t in mol.interactions["bonds"] if t.meta.get("group") == "Rubber band"]
    assert {n["resname"] for n in mol.nodes} == {"WY"}  # its own name, not TRP/TYR
    # the molecule is prefixed: a probe named W would lose to Martini's water
    assert m.names == ["probe_WY"]


def test_probes_are_built_once():
    assert probe("EK") is not probe("EK")  # a copy the caller may move
    assert probe("EK").positions == pytest.approx(probe("EK").positions)


def test_probes_are_dealt_round_robin():
    groups = groups_of(probe_sequences(), 10)
    assert len(groups) == 10  # 105 probes, about 10 a simulation
    assert sorted(s for g in groups for s in g) == sorted(probe_sequences())
    assert {len(g) for g in groups} <= {10, 11}
    # every simulation holds a spread of side chains, not RR RQ RE ... together
    assert min(len(set("".join(g))) for g in groups) >= 8


def test_probes_are_placed_clear_of_everything():
    from boonza.spatial import min_dist2

    box = np.full(3, 60.0)
    protein = np.array([[30.0, 30.0, 30.0]])
    probes = [probe("EK"), probe("LL")]
    rng = np.random.default_rng(0)
    placed = place(protein, probes, 3, box, rng, clearance=5.0)
    assert [len(p) for p in placed] == [3 * probes[0].nbeads, 3 * probes[1].nbeads]
    molecules = [chunk for p, m in zip(placed, probes, strict=True)
                 for chunk in np.split(p, 3)]  # every copy of every probe  # fmt: skip
    for k, mine in enumerate(molecules):
        others = np.vstack([protein, *molecules[:k], *molecules[k + 1 :]])
        assert (min_dist2(mine, others, 5.0, cell=np.diag(box)) >= 25.0 - 1e-6).all()


@pytest.mark.slow
def test_a_prepared_simulation(tmp_path):
    """One directory per group: the built topology, settings `boonza md` accepts,
    and the probes written down for the analysis."""
    args = parse_arguments([str(DATA / "1TEN.pdb"), "--model", "martini3", "--gromacs",
                            "--workdir", str(tmp_path / "swim"), "--production-ns", "10",
                            "--seed", "1", "--distance-restraint", "resid 10 and name BB",
                            "resid 20 and name BB", "--distance-restraint-nm", "0.6",
                            "--position-restraint", "name BB",
                            "--position-restraint-scaling", "none"])  # fmt: skip
    sims = prepare(args, ["EK", "LL", "RR"], types=2, copies=2, log=lambda *_: None)
    assert len(sims) == 2  # 3 probes, about 2 a simulation
    d = sims[0]
    assert (d / "probes.json").is_file() and (d / "martini" / "topol.top").is_file()
    import json

    written = json.loads((d / "probes.json").read_text(encoding="utf-8"))
    assert written["copies"] == 2 and written["align"] == "name BB"
    top = (d / "martini" / "topol.top").read_text(encoding="utf-8")
    for name in written["probes"]:
        # the molecule is prefixed, the residue is not: one would clash with
        # Martini's own water, the other is what selects the probe
        assert f"{PROBE_PREFIX}{name} 2" in top  # two copies of each probe
        assert f'#include "topol/{PROBE_PREFIX}{name}.itp"' in top
    settings = parse_arguments(["--config", str(d / "md.toml")])
    assert settings.model == "martini3" and settings.solvate == "none"
    # the probes have a chain of their own, as an all-atom swim's ligands do
    assert settings.repulsion_selection == "chain LIG" == f"chain {written['chain']}"
    assert settings.production_ns == 10.0
    # restraints are run-time: carried to boonza md, which applies them to cg.dms
    assert settings.distance_restraints == [["resid 10 and name BB", "resid 20 and name BB"]]
    assert settings.distance_restraint_nm == 0.6
    assert settings.position_restraints == ["name BB"]
    assert settings.position_restraint_scaling == "none"
    assert not settings.forcefields  # nothing all-atom came along
    # the run reads the built system, which carries its parameters; the topology
    # beside it is what GROMACS would read
    assert Path(settings.input_structure) == (d / "martini" / "cg.dms").resolve()
    assert (tmp_path / "swim" / "assignment.csv").is_file()
    assert (tmp_path / "swim" / "simulations.txt").read_text(encoding="utf-8").count(
        "boonza md"
    ) == 2


@pytest.mark.slow
def test_the_built_system_is_neutral_and_runs(tmp_path):
    """The protein, its probes and water in one box, with the ions the charges ask for."""
    from boonza.martini import OPENMM_OPTIONS, martinize

    pytest.importorskip("openmm")
    protein = martinize(boonza.load(DATA / "1TEN.pdb"), elastic=True)
    probes = [probe("RR"), probe("EE")]
    box = np.full(3, float(np.ptp(protein.positions, axis=0).max()) + 20.0)
    m = build(protein, probes, 2, box, np.random.default_rng(0), salt=0.15)
    counts = dict(zip(m.names, m.molecule_copies, strict=True))
    assert counts["probe_RR"] == counts["probe_EE"] == 2
    charge = sum(c * sum(float(n["charge"]) for n in mol.nodes)
                 for mol, c in zip(m.molecules, m.molecule_copies, strict=True))  # fmt: skip
    (_, _), (_, na), (_, cl) = m.solvent
    assert charge + na - cl == pytest.approx(0)
    s = m.system()
    assert s.natoms == m.nbeads
    assert {"RR", "EE"} <= {str(n) for n in s.residues["name"]}
    assert np.isfinite(boonza.openmm_energies(s, **OPENMM_OPTIONS)["total"])


@pytest.mark.slow
def test_the_analysis_knows_a_coarse_grained_run(tmp_path):
    """`boonza sites` aligns on BB beads and takes the probes from the run."""
    from boonza.cli import DEFAULT_ALIGN, _cg_selections, _coarse_grained
    from boonza.symmetry import DEFAULT_LIGAND

    aa = boonza.load(DATA / "1TEN.pdb")
    assert not _coarse_grained(aa)
    from boonza.martini import martinize

    cg = martinize(aa).system()
    assert _coarse_grained(cg)
    (tmp_path / "probes.json").write_text('{"probes": ["EK", "LL"]}', encoding="utf-8")
    run = tmp_path / "md"
    run.mkdir()

    class Args:
        alignsel = DEFAULT_ALIGN
        ligandsel = DEFAULT_LIGAND

    args = Args()
    _cg_selections(args, cg, [str(run)])  # probes.json sits beside the run
    # the probes are left out of the fit: a fit on them is a fit on what moves
    assert args.alignsel == "(name BB) and not resname EK LL"
    # named out of the solvent, since a probe's name can be a solvent's: this run
    # has no chain of its own for them (see the test below)
    assert args.ligandsel.startswith("(resname EK LL) and not resname ")
    unchanged = Args()
    _cg_selections(unchanged, aa, [str(run)])  # all-atom: left alone
    assert unchanged.alignsel == DEFAULT_ALIGN and unchanged.ligandsel == DEFAULT_LIGAND


@pytest.mark.slow
def test_a_calcium_ion_leaves_a_coarse_grained_run_coarse_grained():
    """A calcium kept as a cofactor is an atom named CA, but no alpha carbon:
    read as one, the run was all-atom and aligned on protein CAs it has none of."""
    from boonza.cli import _coarse_grained
    from boonza.martini import martinize
    from boonza.md.restraints import coarse_grained
    from boonza.pharmacophore import _unnamed_beads

    cg = martinize(boonza.load(DATA / "1TEN.pdb")).system()
    ion = cg.add_residue(cg.add_chain(name="CA"), name="CA", resid=1)
    cg.add_atom(ion, name="CA", anum=20)
    assert _coarse_grained(cg) and coarse_grained(cg) == "martini"
    assert _unnamed_beads(cg, cg.select("all").ids)


def test_swim_refuses_a_ligand_library_in_martini(tmp_path):
    from boonza.md.swim import main

    code = main([str(DATA / "1TEN.pdb"), "--model", "martini3", "--ligands", "library.sdf",
                 "--workdir", str(tmp_path / "swim")])  # fmt: skip
    assert code == 1


def _martinized(name="1MBN.pdb", **kw):
    from boonza.martini import martinize

    m = martinize(boonza.load(DATA / name), **kw)
    return m, m.system()


@pytest.mark.slow
def test_coarse_grained_backbone_torsions():
    """BB-BB-BB-BB over four residues in a row, the torsion Martini's own
    helix term acts on; the chain's last three residues start no torsion."""
    from boonza.md.restraints import bead_torsions, coarse_grained

    m, s = _martinized()
    assert coarse_grained(s) and not coarse_grained(boonza.load(DATA / "1MBN.pdb"))
    torsions = bead_torsions(s)
    assert len(torsions) == len(m.ss) - 3
    residue, kind, beads = torsions[0]
    names = [str(s.atoms["name"][b]) for b in beads]
    assert kind == "bb" and names == ["BB"] * 4
    of = [int(s.atoms["residue"][b]) for b in beads]
    assert of == [residue, residue + 1, residue + 2, residue + 3]


@pytest.mark.slow
def test_restraining_a_coarse_grained_backbone():
    """`bb` holds every torsion, `ss` only the helices and sheets, which needs
    the secondary structure boonza writes when it builds the system."""
    pytest.importorskip("openmm")
    from boonza.martini import OPENMM_OPTIONS
    from boonza.md.restraints import add_dihedral_restraints

    m, s = _martinized(elastic=False)
    _top, system, _pos = boonza.to_openmm(s, **OPENMM_OPTIONS)
    records, what = add_dihedral_restraints(system, s, "bb", 20.0)
    assert len(records) == len(m.ss) - 3 and "protein residues" in what
    assert {r["angle"] for r in records} == {"bb"}
    assert [f.getName() for f in system.getForces()].count("DihedralRestraint") == 1

    _top, system, _pos = boonza.to_openmm(s, **OPENMM_OPTIONS)
    ss_records, what = add_dihedral_restraints(system, s, "ss", 20.0, secondary=m.ss)
    assert 0 < len(ss_records) < len(records) and "helices and sheets" in what
    # myoglobin is helical, and Martini's helix dihedral has its minimum at +60
    angles = np.array([r["reference_degrees"] for r in ss_records])
    assert abs(np.median(angles) - 60) < 15

    _top, system, _pos = boonza.to_openmm(s, **OPENMM_OPTIONS)
    with pytest.raises(ValueError, match="secondary.txt"):
        add_dihedral_restraints(system, s, "ss", 20.0)


@pytest.mark.slow
def test_the_secondary_structure_is_written_beside_the_topology(tmp_path):
    from boonza.md.prepare import build_martini_system, secondary_beside

    args = parse_arguments([str(DATA / "1TEN.pdb"), "--model", "martini3",
                            "--workdir", str(tmp_path / "run")])  # fmt: skip
    build_martini_system(args, tmp_path, log=lambda *_: None)
    written = (tmp_path / "martini" / "secondary.txt").read_text(encoding="utf-8").strip()
    assert set(written) <= set("HBEGITSC ")
    assert secondary_beside(tmp_path / "martini" / "topol.top") == written
    assert secondary_beside(tmp_path / "topol.top") is None


@pytest.mark.slow
def test_probes_swim_free_of_the_backbone_restraints(tmp_path):
    args = parse_arguments([str(DATA / "1TEN.pdb"), "--model", "martini3",
                            "--dihedral-restraint", "bb",
                            "--workdir", str(tmp_path / "swim")])  # fmt: skip
    sims = prepare(args, ["EK", "LL"], types=2, copies=1, log=lambda *_: None)
    settings = parse_arguments(["--config", str(sims[0] / "md.toml")])
    assert settings.dihedral_restraint == "bb"
    assert settings.dihedral_restraint_selection == "not chain LIG"  # the probes' chain


def _probe_run(tmp_path, frames=6):
    """A tiny coarse-grained run: a martinized protein, two probes, and frames
    in which one probe sits on a chosen residue while the other stays away."""
    from boonza.martini import martinize

    protein = martinize(boonza.load(DATA / "1TEN.pdb"), elastic=True)
    probes = [probe("EK"), probe("LL")]
    box = np.full(3, float(np.ptp(protein.positions, axis=0).max()) + 30.0)
    m = build(protein, probes, 1, box, np.random.default_rng(0), salt=0.0)
    s = m.system()
    res = np.asarray(s.atoms["residue"])
    names = np.array([str(x) for x in np.asarray(s.residues["name"])])
    ek = np.flatnonzero(names[res] == "EK")
    target = int(res[np.flatnonzero(names[res] == "LEU")[0]])  # a residue of the protein
    on_target = np.flatnonzero(res == target)
    xyz = np.asarray(s.positions)
    positions = []
    for _ in range(frames):
        frame = xyz.copy()
        frame[ek] = xyz[on_target].mean(0) + np.linspace(0, 2, len(ek))[:, None]  # EK sits on it
        positions.append(frame)
    return s, np.array(positions), int(np.asarray(s.residues["resid"])[target])


@pytest.mark.slow
def test_probe_contacts(tmp_path):
    """Each residue's share of frames touching each probe."""
    from boonza.probemap import probe_contacts

    s, frames, resid = _probe_run(tmp_path)
    m = probe_contacts(s, [(s, frames)], ["EK", "LL"], cutoff=6.0)
    assert m.frames == len(frames)
    assert m.probes == ["EK", "LL"]
    assert len(m.residues) == len([r for r in np.unique(np.asarray(s.atoms["residue"]))
                                   if str(np.asarray(s.residues["name"])[r]) not in
                                   ("W", "ION", "EK", "LL")])  # fmt: skip
    row = [k for k, (_, r, _) in enumerate(m.residues) if r == resid][0]
    assert m.contacts[row, 0] == 1.0  # EK touches it in every frame
    assert m.contacts[:, 1].max() < 1.0  # LL was left where it was placed
    letters, pooled = m.side_chains()
    assert letters == ["E", "K", "L"]
    assert pooled[row, letters.index("E")] == pooled[row, letters.index("K")] == 1.0
    top = m.top(n=1, by="side-chain")
    assert ("E", m.residues[row], 1.0) in top
    m.to_csv(tmp_path / "probes.csv")
    text = (tmp_path / "probes.csv").read_text(encoding="utf-8").splitlines()
    assert text[0] == "chain,resid,residue,EK,LL"
    assert len(text) == len(m.residues) + 1


@pytest.mark.slow
def test_the_probes_command(tmp_path, capsys):
    """It reads the probes of each run and writes the table."""
    from boonza.cli import main as cli_main

    s, frames, resid = _probe_run(tmp_path)
    run = tmp_path / "md"
    run.mkdir()
    boonza.save(s, run / "solvated.dms")
    with boonza.open_writer(run / "trajectory.dcd", s.natoms) as w:
        for frame in frames:
            w.write(frame, s.cell)
    (tmp_path / "probes.json").write_text('{"probes": ["EK", "LL"]}', encoding="utf-8")
    assert cli_main(["probes", "--workdir", str(run), "-o", str(tmp_path / "out.csv")]) == 0
    printed = capsys.readouterr().out
    assert "2 probes" in printed and f"LEU{resid}" in printed
    assert (tmp_path / "out.csv").is_file()


@pytest.mark.slow
def test_feature_maps_run_on_beads(tmp_path, capsys):
    """`--features` types beads by what they stand for, so it works on a
    coarse-grained run rather than quietly finding nothing."""
    from boonza.cli import main as cli_main

    s, frames, _ = _probe_run(tmp_path, frames=4)
    run = tmp_path / "md"
    run.mkdir()
    boonza.save(s, run / "solvated.dms")
    with boonza.open_writer(run / "trajectory.dcd", s.natoms) as w:
        for frame in frames:
            w.write(frame, s.cell)
    (tmp_path / "probes.json").write_text('{"probes": ["EK", "LL"]}', encoding="utf-8")
    assert cli_main(["sites", "--workdir", str(run), "--features"]) == 0
    assert "hotspots" in capsys.readouterr().out


@pytest.mark.slow
def test_poses_ask_which_probe(tmp_path, capsys):
    """A coarse-grained pocket is BB beads, and the probe has to be named."""
    from boonza.cli import main as cli_main

    s, frames, _ = _probe_run(tmp_path, frames=3)
    boonza.save(s, tmp_path / "system.dms")
    with boonza.open_writer(tmp_path / "traj.dcd", s.natoms) as w:
        for frame in frames:
            w.write(frame, s.cell)
    assert (
        cli_main(["poses", str(tmp_path / "system.dms"), "--traj", str(tmp_path / "traj.dcd")]) == 1
    )
    assert cli_main(["poses", str(tmp_path / "system.dms"), "--traj", str(tmp_path / "traj.dcd"),
                     "--ligandsel", "resname EK"]) == 0  # fmt: skip
    assert "name BB" in capsys.readouterr().out


def _named(system, atoms):
    return [str(np.asarray(system.atoms["name"])[a]) for a in atoms]


@pytest.mark.slow
def test_beads_are_typed_by_what_they_stand_for():
    """No element to read, but the bead is a known piece of a known residue."""
    from boonza.pharmacophore import ligand_features

    s = probe("FK").system()
    found = {(f, tuple(_named(s, at))) for f, at in ligand_features(s, "all")[0]}
    assert ("Aromatic", ("SC1", "SC2", "SC3")) in found  # the Phe ring, once, at its centre
    assert ("Hydrophobe", ("SC1", "SC2", "SC3")) in found
    assert ("PosIonizable", ("SC2",)) in found and ("Donor", ("SC2",)) in found  # Lys
    assert not [f for f, _ in found if f == "NegIonizable"]

    s = probe("EQ").system()
    found = {(f, tuple(_named(s, at))) for f, at in ligand_features(s, "all")[0]}
    assert ("NegIonizable", ("SC1",)) in found and ("Acceptor", ("SC1",)) in found  # Glu
    assert ("Donor", ("SC1",)) in found  # Gln's amide both donates and accepts


@pytest.mark.slow
def test_histidine_tells_its_nitrogens_apart():
    """Martini gives ND1-H and NE2 their own beads, so the donor and the
    acceptor are separate features, not one bead that is both."""
    from boonza.pharmacophore import ligand_features

    s = probe("HH").system()
    found = {(f, tuple(_named(s, at))) for f, at in ligand_features(s, "all")[0]}
    assert ("Donor", ("SC2",)) in found
    assert ("Acceptor", ("SC3",)) in found
    assert ("Aromatic", ("SC1", "SC2", "SC3")) in found


@pytest.mark.slow
@pytest.mark.parametrize(("sequence", "bead", "families"), [
    ("SS", "SC1", {"Donor", "Acceptor"}),   # hydroxyls donate and accept
    ("TT", "SC1", {"Donor", "Acceptor"}),
    ("YY", "SC4", {"Donor", "Acceptor"}),   # the phenol
    ("WW", "SC2", {"Donor"}),               # the indole NH only
    ("RR", "SC2", {"PosIonizable", "Donor"}),
    ("LL", "SC1", {"Hydrophobe"}),
])  # fmt: skip
def test_which_families_a_side_chain_bead_carries(sequence, bead, families):
    from boonza.pharmacophore import ligand_features

    s = probe(sequence).system()
    found = {f for f, at in ligand_features(s, "all")[0] if _named(s, at) == [bead]}
    assert found == families


@pytest.mark.slow
def test_the_backbone_is_left_out_unless_asked():
    """Every probe carries the same backbone; typing it would mark everywhere a
    probe went."""
    from boonza.pharmacophore import ligand_features

    s = probe("LL").system()
    plain = ligand_features(s, "all")[0]
    assert not [f for f, at in plain if _named(s, at) == ["BB"]]
    with_bb = ligand_features(s, "all", backbone=True)[0]
    bb = {f for f, at in with_bb if _named(s, at) == ["BB"]}
    assert bb == {"Donor", "Acceptor"}


def test_all_atom_ligands_still_go_to_rdkit():
    from boonza.pharmacophore import ligand_features

    s = boonza.from_smiles("c1ccccc1O", name="PHN")
    families = {f for f, _ in ligand_features(s, "all")[0]}
    assert {"Aromatic", "Donor", "Acceptor"} <= families


@pytest.mark.slow
def test_feature_maps_of_a_coarse_grained_run(tmp_path):
    from boonza.pharmacophore import feature_maps

    s, frames, _ = _probe_run(tmp_path, frames=4)
    maps = feature_maps(s, [(s, frames)], ligand="resname EK LL", align="name BB", spacing=2.0)
    assert {"Donor", "Acceptor", "PosIonizable", "NegIonizable", "Hydrophobe"} <= set(maps)
    assert len(maps["PosIonizable"].places) > 0  # EK carries Lys
    assert len(maps["NegIonizable"].places) > 0  # and Glu
    assert len(maps["Aromatic"].places) == 0  # neither probe has a ring


def test_a_coarse_grained_run_holds_the_fold_by_default():
    """Neither model keeps a fold without an elastic network, so every
    coarse-grained run turns one on; all-atom runs never have one."""
    for model in ("martini3", "martini2", "sirah"):
        assert parse_arguments([str(DATA / "1TEN.pdb"), "--model", model]).elastic is True
        off = parse_arguments([str(DATA / "1TEN.pdb"), "--model", model, "--no-elastic"])
        assert off.elastic is False
        on = parse_arguments([str(DATA / "1TEN.pdb"), "--model", model, "--elastic"])
        assert on.elastic is True  # asking for what you already have is no error
    assert parse_arguments([str(DATA / "1TEN.pdb")]).elastic is False


def test_the_elastic_numbers_hold_a_fold_under_either_model():
    """One fold, one set of numbers.

    Both models hold a protein's shape and both are asked the same three
    questions about it -- how stiff, how far, how close -- so --elastic-kJ,
    --elastic-nm and --elastic-lower-nm answer for Martini's rubber bands and
    SIRAH's springs alike.  What differs is what reads them: martinize writes
    bands into the topology, and the run puts springs on the beads
    --elastic-network picks, from elastic_network_* -- which SIRAH's are
    answered into here.
    """
    sirah = parse_arguments([str(DATA / "1TEN.pdb"), "--model", "sirah",
                             "--elastic-kJ", "500", "--elastic-nm", "1.1"])  # fmt: skip
    assert (sirah.elastic_kJ, sirah.elastic_nm) == (500.0, 1.1)
    assert (sirah.elastic_network_kJ, sirah.elastic_network_nm) == (500.0, 1.1)

    # under Martini the two are not one setting: the bands are the topology's
    # and the springs are a run's, and asking for one must not answer the other
    martini = parse_arguments([str(DATA / "1TEN.pdb"), "--model", "martini3",
                               "--elastic-kJ", "500"])  # fmt: skip
    assert martini.elastic_kJ == 500.0
    assert martini.elastic_network_kJ == DEFAULTS["elastic_network_kJ"]


def test_the_models_keep_their_own_lower_bound():
    """The one of the three they answer differently: Martini bands anything,
    SIRAH's springs skip a pair closer than 0.05 nm."""
    lower = {m: parse_arguments([str(DATA / "1TEN.pdb"), "--model", m]).elastic_lower_nm
             for m in ("martini2", "martini3", "sirah")}  # fmt: skip
    assert lower == {"martini2": 0.0, "martini3": 0.0, "sirah": 0.05}
    mine = parse_arguments([str(DATA / "1TEN.pdb"), "--model", "sirah",
                            "--elastic-lower-nm", "0.1"])  # fmt: skip
    assert mine.elastic_lower_nm == mine.elastic_network_lower_nm == 0.1


def test_the_old_elastic_network_numbers_still_load(tmp_path):
    """A settings file written before the two models shared one name has to run
    as it was written, and say that the name has moved."""
    old = tmp_path / "md.toml"
    old.write_text('model = "sirah"\n'
                   f'input_structure = "{DATA / "1TEN.pdb"}"\n'
                   "elastic_network_kJ = 500.0\n"
                   "elastic_network_nm = 1.1\n"
                   "elastic_network_lower_nm = 0.07\n", encoding="utf-8")  # fmt: skip
    with pytest.warns(DeprecationWarning, match="old name for"):
        args = parse_arguments(["--config", str(old)])
    assert (args.elastic_kJ, args.elastic_nm, args.elastic_lower_nm) == (500.0, 1.1, 0.07)
    assert args.elastic_network_kJ == 500.0  # and the run still reads these


def test_the_two_names_for_one_setting_may_not_disagree(capsys):
    """Picking one silently would mean running something nobody asked for."""
    with pytest.raises(SystemExit):
        parse_arguments([str(DATA / "1TEN.pdb"), "--model", "sirah",
                         "--elastic-kJ", "500", "--elastic-network-kJ", "300"])  # fmt: skip
    assert "are the same setting under SIRAH and disagree" in capsys.readouterr().err
    # agreeing is no error, and still says the name has moved
    with pytest.warns(DeprecationWarning):
        both = parse_arguments([str(DATA / "1TEN.pdb"), "--model", "sirah",
                                "--elastic-kJ", "500", "--elastic-network-kJ", "500"])  # fmt: skip
    assert both.elastic_kJ == 500.0


def test_an_all_atom_run_refuses_the_elastic_numbers(capsys):
    """They belong to a fold held by beads, whichever model holds it."""
    for flag in ("--elastic-kJ", "--elastic-nm", "--elastic-lower-nm"):
        with pytest.raises(SystemExit):
            parse_arguments([str(DATA / "1TEN.pdb"), flag, "0.5"])
        assert "belongs to a coarse-grained run" in capsys.readouterr().err


def test_an_all_atom_run_still_refuses_an_elastic_network(capsys):
    with pytest.raises(SystemExit):
        parse_arguments([str(DATA / "1TEN.pdb"), "--elastic"])
    assert "belongs to a coarse-grained run" in capsys.readouterr().err


def _bonds_of(directory):
    itp = next((directory / "martini" / "topol").glob("molecule_*.itp")).read_text(encoding="utf-8")
    section = itp.split("[ bonds ]")[1].split("[", 1)[0]
    return [ln for ln in section.splitlines() if ln.strip()]


@pytest.mark.slow
def test_the_network_reaches_the_built_topology(tmp_path):
    """Not only the setting: the rubber bands are in the topology that runs."""
    from boonza.md.prepare import build_martini_system

    counts = {}
    for label, extra in (("on", []), ("off", ["--no-elastic"])):
        where = tmp_path / label
        args = parse_arguments([str(DATA / "1TEN.pdb"), "--model", "martini3", *extra,
                                "--gromacs", "--workdir", str(where / "run")])  # fmt: skip
        build_martini_system(args, where, log=lambda *_: None)
        counts[label] = len(_bonds_of(where))
    assert counts["on"] > counts["off"] + 300  # 1TEN gets 354 rubber bands


@pytest.mark.slow
def test_a_coarse_grained_swim_follows_the_same_setting(tmp_path):
    """swim used to carry its own --no-elastic; boonza md's now serves both."""
    from boonza.md.swim import main

    for label, extra in (("on", []), ("off", ["--no-elastic"])):
        root = tmp_path / label
        assert main([str(DATA / "1TEN.pdb"), "--model", "martini3", "--probes", "EK",
                     "--types", "1", "--copies", "1", "--gromacs", *extra,
                     "--workdir", str(root)]) == 0  # fmt: skip
    assert len(_bonds_of(tmp_path / "on" / "sim_000")) > len(
        _bonds_of(tmp_path / "off" / "sim_000")
    ) + 300  # fmt: skip


@pytest.mark.slow
def test_a_sirah_swim_springs_the_protein_and_leaves_the_probes_free(tmp_path):
    """SIRAH has no rubber bands to build, so the swim asks the run for springs
    between the protein's alpha carbons.  The probes carry GC beads of their
    own: sprung to each other they would stop swimming."""
    from boonza.md.swim import main

    def network_of(*extra):
        root = tmp_path / ("on" if not extra else "off")
        assert main([str(DATA / "1TEN.pdb"), "--model", "sirah", "--probes", "EK",
                     "--types", "1", "--copies", "1", *extra,
                     "--workdir", str(root)]) == 0  # fmt: skip
        return tomllib.loads((root / "sim_000" / "md.toml").read_text(encoding="utf-8"))

    on = network_of()
    assert on["elastic_network_selection"] == "name GC and not chain LIG"
    assert "elastic" not in on  # answered here, not by the run
    # the springs are asked for by name now, and the file carries the one name:
    # carrying the old elastic_network_* as well would have it warn about itself
    # on every run it starts
    assert on["elastic_nm"] == 0.9
    assert "elastic_network_nm" not in on
    # and what matters is that the run still gets its springs from that file
    args = parse_arguments(["--config", str(tmp_path / "on" / "sim_000" / "md.toml")])
    assert args.elastic_network_nm == 0.9
    assert args.elastic_network_kJ == args.elastic_kJ
    assert args.elastic_network_selection == "name GC and not chain LIG"
    assert "elastic_network_selection" not in network_of("--no-elastic")


def test_a_sirah_run_of_its_own_holds_every_alpha_carbon(tmp_path):
    """Without a swim there are no probes to leave out, so the default selection
    is every GC bead.  A run started from a settings file is left alone: an
    md.toml written before the network existed keeps running without one."""
    args = parse_arguments([str(DATA / "1TEN.pdb"), "--model", "sirah"])
    assert args.elastic_network_selection == "name GC"
    off = parse_arguments([str(DATA / "1TEN.pdb"), "--model", "sirah", "--no-elastic"])
    assert off.elastic_network_selection is None
    mine = parse_arguments([str(DATA / "1TEN.pdb"), "--model", "sirah",
                            "--elastic-network", "name GC and chain A"])  # fmt: skip
    assert mine.elastic_network_selection == "name GC and chain A"
    assert parse_arguments([str(DATA / "1TEN.pdb")]).elastic_network_selection is None

    older = tmp_path / "md.toml"
    older.write_text('model = "sirah"\ninput_structure = "x.pdb"\n', encoding="utf-8")
    from_file = parse_arguments(["--config", str(older)])
    assert from_file.elastic is True  # the model's default, as every setting is
    assert from_file.elastic_network_selection is None  # but the file is the record


@pytest.mark.slow
def test_the_built_system_keeps_its_chains_and_positions():
    """`Martinized.system()` reads the topology back for its parameters, but a
    .gro has no chain column and rounds to 0.01 A, so the positions and chains
    come from the beads themselves."""
    from boonza.martini import martinize, solvate

    aa = boonza.load(DATA / "1TEN.pdb").clone("protein")
    peptide = boonza.peptide("KLVFF", conformation="extended")
    peptide.positions = peptide.positions + (aa.positions.max(0) - aa.positions.min(0)) + 20.0
    peptide.chains["name"][:] = "B"
    both = aa.clone()
    both.append(peptide)
    m = martinize(both, "protein")
    s = m.system()
    assert sorted({str(c) for c in s.chains["name"]}) == ["A", "B"]
    beads_of_peptide = len(s.select("chain B").ids)
    assert beads_of_peptide == 15  # 5 residues: a BB each, plus their side chains
    assert beads_of_peptide < len(s.select("chain A").ids)
    assert np.array_equal(np.asarray(s.positions), np.asarray(m.positions))

    wet = solvate(m, padding=12.0, salt=0.15).system()
    # water and ions in chains of their own, named for what they are
    assert sorted({str(c) for c in wet.chains["name"]}) == ["A", "B", "ION", "SOL"]
    assert len(wet.select("chain A").ids) == len(s.select("chain A").ids)
    assert len(wet.select("resname W ION").ids) > 100


@pytest.mark.slow
def test_the_written_system_is_what_the_run_reads(tmp_path):
    """cg.dms is what a run started from a built simulation reads, so it has to
    carry the chains an early-stop target is named by, and the positions."""
    from boonza.martini import martinize, solvate

    aa = boonza.load(DATA / "1TEN.pdb").clone("protein")
    peptide = boonza.peptide("KLVFF", conformation="extended")
    peptide.positions = peptide.positions + (aa.positions.max(0) - aa.positions.min(0)) + 20.0
    peptide.chains["name"][:] = "L"
    both = aa.clone()
    both.append(peptide)
    m = solvate(martinize(both, "protein", elastic=True), padding=12.0, salt=0.15, seed=0)
    s = m.system()
    m.save(tmp_path / "martini", system=s)
    back = boonza.load(tmp_path / "martini" / "cg.dms")
    assert len(back.select("chain L").ids) == len(s.select("chain L").ids) == 15
    assert back.nbonds == s.nbonds  # the elastic network among them
    assert np.allclose(np.asarray(back.positions), np.asarray(s.positions))


def test_a_martini_run_stretches_its_intervals():
    """0.01 ns is 500 steps at 20 fs against 5000 at 2 fs, so the checkpoint
    and the monitor move out with the step; anything asked for still wins."""
    cg = parse_arguments([str(DATA / "1TEN.pdb"), "--model", "martini3"])
    assert (cg.checkpoint_interval_ns, cg.monitor_interval_ns, cg.confirmation_checks) == (
        0.1,
        0.2,
        3,
    )
    aa = parse_arguments([str(DATA / "1TEN.pdb")])
    assert (aa.checkpoint_interval_ns, aa.monitor_interval_ns, aa.confirmation_checks) == (
        0.01,
        0.1,
        2,
    )
    asked = parse_arguments(
        [
            str(DATA / "1TEN.pdb"),
            "--model",
            "martini3",
            "--checkpoint-interval-ns",
            "0.01",
            "--confirmation-checks",
            "5",
        ]  # fmt: skip
    )
    assert asked.checkpoint_interval_ns == 0.01 and asked.confirmation_checks == 5
    assert asked.monitor_interval_ns == 0.2


def _bands(m):
    return [
        sum(1 for b in mol.interactions["bonds"] if b.meta.get("group") == "Rubber band")
        for mol in m.molecules
    ]


def _receptor_and_peptide(conformation="helix", touching: float = 3.2):
    """A receptor with a peptide laid against it as chain B, its closest heavy
    atom ``touching`` Å away: near enough to be bound, far enough that nothing
    looks covalently bonded."""
    from boonza.spatial import min_dist2

    receptor = boonza.load(DATA / "1TEN.pdb").clone("protein")
    peptide = boonza.peptide("KLVFFAEDVG", conformation=conformation)
    middle = receptor.positions.mean(0)
    edge = receptor.positions[np.argmax(np.linalg.norm(receptor.positions - middle, axis=1))]
    out = (edge - middle) / np.linalg.norm(edge - middle)
    peptide.positions = peptide.positions - peptide.positions.mean(0) + edge
    for _ in range(200):  # push it out until it only touches
        gap = np.sqrt(min_dist2(peptide.positions, receptor.positions, 20.0).min())
        if gap >= touching:
            break
        peptide.positions = peptide.positions + out * (touching - gap + 0.2)
    peptide.chains["name"][:] = "B"
    both = receptor.clone()
    both.append(peptide)
    return both


@pytest.mark.slow
def test_the_network_never_joins_two_molecules():
    """A band lives in a molecule's own topology, so a peptide bound to a
    receptor is never tethered to it and can always leave."""
    from boonza.martini import martinize

    both = _receptor_and_peptide()
    m = martinize(both, "protein", elastic=True)
    assert len(m.molecules) == 2
    s = m.system()
    of_atom = np.asarray(s.residues["chain"])[np.asarray(s.atoms["residue"])]
    names = [str(c) for c in s.chains["name"]]
    pairs = np.asarray(s.table("stretch_harm").atoms)[:, :2]
    assert not [1 for i, j in pairs if names[of_atom[i]] != names[of_atom[j]]]


@pytest.mark.slow
def test_holding_the_receptor_and_leaving_the_peptide_free():
    """A folded peptide picks up a network of its own, which freezes its shape;
    elastic_selection keeps the receptor rigid and leaves it out."""
    from boonza.martini import martinize

    both = _receptor_and_peptide("helix")
    everywhere = _bands(martinize(both, "protein", elastic=True))
    assert everywhere[0] > 300 and everywhere[1] > 0  # the peptide is held too
    receptor_only = _bands(martinize(both, "protein", elastic=True, elastic_selection="chain A"))
    assert receptor_only[0] == everywhere[0]
    assert receptor_only[1] == 0  # and now it is free to change shape

    extended = _bands(martinize(_receptor_and_peptide("extended"), "protein", elastic=True))
    assert extended[1] == 0  # an extended peptide has no pair close enough anyway


@pytest.mark.slow
def test_elastic_selection_says_when_it_cannot_work():
    from boonza.martini import martinize

    both = _receptor_and_peptide()
    with pytest.raises(ValueError, match="no network to trim"):
        martinize(both, "protein", elastic=False, elastic_selection="chain A")
    with pytest.raises(ValueError, match="selects no residues"):
        martinize(both, "protein", elastic=True, elastic_selection="chain Z")


@pytest.mark.slow
def test_a_run_holds_only_what_it_is_told_to(tmp_path):
    """The same through `boonza md`'s settings, into the topology it writes."""
    from boonza.md.prepare import build_martini_system

    both = _receptor_and_peptide("helix")
    boonza.save(both, tmp_path / "complex.pdb")
    counts = {}
    for label, extra in (("all", []), ("receptor", ["--elastic-selection", "chain A"])):
        where = tmp_path / label
        args = parse_arguments([str(tmp_path / "complex.pdb"), "--model", "martini3", *extra,
                                "--gromacs", "--workdir", str(where / "run")])  # fmt: skip
        build_martini_system(args, where, log=lambda *_: None)
        counts[label] = [
            len(_bonds_of_itp(where / "martini" / "topol" / f"molecule_{k}.itp")) for k in (0, 1)
        ]
    assert counts["all"][0] == counts["receptor"][0] > 300  # receptor held either way
    assert counts["all"][1] > counts["receptor"][1]  # the peptide only in the first


def _bonds_of_itp(path):
    section = path.read_text(encoding="utf-8").split("[ bonds ]")[1].split("[", 1)[0]
    return [ln for ln in section.splitlines() if ln.strip()]


@pytest.mark.slow
def test_a_clash_between_chains_is_not_taken_for_a_bond():
    """Heavy atoms too close to be unbonded are taken as bonded, as martinize2
    does.  Between a receptor and its ligand that is a clash, and letting it
    pass would make them one molecule under one elastic network, with the
    ligand unable to leave."""
    from boonza.martini import martinize
    from boonza.martini.build import _check_links_across_chains, _Residue

    clashing = _receptor_and_peptide("extended", touching=0.9)
    with pytest.raises(ValueError, match="come close enough to look bonded"):
        martinize(clashing, "protein", elastic=True)

    def residue(chain, atoms, xyz):
        return _Residue("CYS", 1, "", chain, list(atoms), ["C"] * len(atoms), np.asarray(xyz))

    two = [residue("A", ["CA", "SG"], [[0, 0, 0], [0.2, 0, 0]]),
           residue("B", ["CA", "SG"], [[0.6, 0, 0], [0.4, 0, 0]])]  # fmt: skip
    _check_links_across_chains(two, [(0, 1, 1, 1)], known=frozenset())  # a disulfide: ordinary
    with pytest.raises(ValueError):
        _check_links_across_chains(two, [(0, 0, 1, 0)], known=frozenset())
    _check_links_across_chains(two, [(0, 0, 1, 0)], known={(0, 0, 1, 0)})  # the file says so


@pytest.mark.slow
def test_authored_connectivity_keeps_a_clash_a_contact():
    """A predictor writes its own bonds, so a close contact it does not list as
    a bond is not one.

    Boltz packs an interface tight -- a receptor and its peptide can come 1.3 A
    apart -- while writing complete connectivity (1.03 bonds a heavy atom) with
    no bond between the chains.  The distance rule would invent one and the
    build would refuse, though at Martini resolution a contact that close is
    still a contact: side chains become beads and equilibration relieves the
    rest.  Asked to trust the file, the build keeps the chains apart.
    """
    from boonza.martini import martinize

    clashing = _receptor_and_peptide("extended", touching=0.9)
    with pytest.raises(ValueError, match="come close enough to look bonded"):
        martinize(clashing, "protein", elastic=True)  # the default: refuse

    with pytest.warns(UserWarning, match="kept as contacts"):
        m = martinize(clashing, "protein", elastic=True, trust_connectivity=True)
    assert len(m.molecules) == 2  # and nothing bonds them


def test_a_disulfide_between_chains_survives_trusted_connectivity():
    """Trusting the file is not trusting it about disulfides: an S-S between
    two chains is ordinary -- insulin, an antibody -- and is still found by
    distance, so the two chains are one molecule as they should be."""
    from boonza.martini.build import _inter_residue_bonds, _Residue

    def residue(chain, atoms, xyz):
        return _Residue("CYS", 1, "", chain, list(atoms), ["C", "S"], np.asarray(xyz))

    # the two SG 2.05 A apart, each CA well away from the other chain
    two = [residue("A", ["CA", "SG"], [[0, 0, 0], [0.15, 0, 0]]),
           residue("B", ["CA", "SG"], [[0.5, 0, 0], [0.355, 0, 0]])]  # fmt: skip
    for trust in (False, True):
        bonds = _inter_residue_bonds(two, 2.5, trust_connectivity=trust)
        assert (0, 1, 1, 1) in bonds, trust  # SG-SG, whether or not the file is trusted


def test_trusted_connectivity_is_asked_for_not_detected():
    """A guessed connectivity cannot vouch for itself.

    boonza guesses a PDB's bonds from geometry, so "the file lists no bond
    between these chains" says nothing there -- it is the same distance rule
    speaking.  The flag is therefore off by default, and a clash in a structure
    read from a PDB is still refused.
    """
    from boonza.martini.build import _inter_residue_bonds, _Residue

    def residue(chain, atoms, xyz):
        return _Residue("ALA", 1, "", chain, list(atoms), ["C"] * len(atoms), np.asarray(xyz))

    two = [residue("A", ["CA"], [[0, 0, 0]]), residue("B", ["CA"], [[0.14, 0, 0]])]
    assert (0, 0, 1, 0) in _inter_residue_bonds(two, "none")  # invented, as before
    assert not _inter_residue_bonds(two, "none", trust_connectivity=True)  # only when asked


@pytest.mark.slow
def test_a_ligand_is_not_quietly_left_behind(tmp_path):
    """Martini maps proteins and has nothing for a ligand beside one, so a
    complex would come out as the protein alone: a run of something other than
    what was given.  It is refused unless the selection says it is meant."""
    from boonza.md.prepare import build_martini_system

    protein = boonza.load(DATA / "1TEN.pdb").clone("protein")
    ligand = boonza.from_smiles("c1ccccc1O", name="LIG")
    ligand.positions = ligand.positions + protein.positions.max(0) + 6.0
    ligand.chains["name"][:] = "L"
    both = protein.clone()
    both.append(ligand)
    boonza.save(both, tmp_path / "complex.mae")

    args = parse_arguments([str(tmp_path / "complex.mae"), "--model", "martini3",
                            "--workdir", str(tmp_path / "run")])  # fmt: skip
    with pytest.raises(ValueError, match="chain L: LIG"):
        build_martini_system(args, tmp_path, log=lambda *_: None)

    said = []
    chosen = parse_arguments([str(tmp_path / "complex.mae"), "--model", "martini3",
                              "--cg-selection", "protein",
                              "--workdir", str(tmp_path / "run2")])  # fmt: skip
    s, _ = build_martini_system(chosen, tmp_path / "b", log=said.append)
    assert any("left out" in line and "LIG" in line for line in said)
    assert "LIG" not in {str(n) for n in s.residues["name"]}


@pytest.mark.slow
def test_a_residue_too_small_to_map_is_only_a_note(tmp_path):
    """1TEN opens with an arginine of two atoms, which is a fragment of the
    structure rather than a molecule of its own: it is said, not refused."""
    from boonza.md.prepare import build_martini_system

    said = []
    args = parse_arguments([str(DATA / "1TEN.pdb"), "--model", "martini3",
                            "--workdir", str(tmp_path / "run")])  # fmt: skip
    build_martini_system(args, tmp_path, log=said.append)
    assert any("too little of a residue to map" in line and "ARG1" in line for line in said)


@pytest.mark.slow
def test_a_view_of_the_system_without_its_rubber_bands(tmp_path):
    """The elastic network is bonds like any other, so a viewer draws it and a
    protein comes out a hairball.  view.dms and view.mae leave it out, keeping
    every atom in its place so a trajectory still lines up with them."""
    from boonza.martini import martinize

    m = martinize(boonza.load(DATA / "1TEN.pdb").clone("protein"), elastic=True)
    whole = m.system()
    rubber = m.elastic_bonds()
    bands = set(m.restraint_bonds())
    assert len(rubber) > 300
    # the rubber bands are not all of it: Martini also writes "short" and
    # "long elastic bonds for extended regions", which hold a beta sheet at
    # 0.64 and 0.97 nm, and 1TEN is a fibronectin domain -- all sheet.  Those
    # are real bonds of the topology, so a viewer draws every one as a bar
    # across the protein
    assert len(bands) > len(rubber)
    assert set(rubber) < bands
    viewing = m.for_viewing(whole)
    assert viewing.natoms == whole.natoms
    assert viewing.nbonds == whole.nbonds - len(bands)
    # the beads keep their names: a viewer that knows amino acids reads a
    # renamed "GLU: CA SC1" as a broken residue and draws its own bonds over it
    assert [str(n) for n in viewing.atoms["name"]] == [str(n) for n in whole.atoms["name"]]
    assert len(viewing.select("name BB").ids) > 50 and not len(viewing.select("name CA").ids)
    for i, j in sorted(bands):
        assert viewing.find_bond(viewing.atom(i), viewing.atom(j)) is None
    # what is left is chemistry, and chemistry is short: the longest bond of
    # the view is a side chain's, where the full system has one over 10 A
    xyz = np.asarray(viewing.positions)

    def longest(s):
        return max(float(np.linalg.norm(xyz[b.first.id] - xyz[b.second.id])) for b in s.bonds)

    assert longest(viewing) < 5.0 < longest(whole)
    # which is what the cts say, so the file cannot be run by mistake
    from boonza.martini.build import VIEWING_MARK

    assert {str(viewing.ct(c).name) for c in range(viewing.ncts)} == {VIEWING_MARK}
    assert all(str(whole.ct(c).name) != VIEWING_MARK for c in range(whole.ncts))
    # a viewer that wants a CA trace and perceives no bonds of its own can ask
    traced = m.for_viewing(whole, backbone_as_ca=True)
    assert len(traced.select("name CA").ids) == len(whole.select("name BB").ids)

    # and the same bonds are left whether the network was ever switched on
    without = martinize(boonza.load(DATA / "1TEN.pdb").clone("protein"), elastic=False)
    assert without.elastic_bonds() == []
    assert without.restraint_bonds()  # the sheet's bands are not the network
    bare = without.for_viewing()
    assert bare.nbonds == viewing.nbonds


@pytest.mark.slow
@pytest.mark.parametrize("elastic", [[], ["--no-elastic"]])
def test_a_martini_run_writes_what_a_viewer_wants(tmp_path, elastic):
    """Written whether or not there is a network to leave out, and with the beads
    named as the model names them."""
    from boonza.martini.build import VIEWING_MARK
    from boonza.md.prepare import build_martini_system

    args = parse_arguments([str(DATA / "1TEN.pdb"), "--model", "martini3", *elastic,
                            "--workdir", str(tmp_path / "run")])  # fmt: skip
    s, _ = build_martini_system(args, tmp_path, log=lambda *_: None)
    view = boonza.load(tmp_path / "view.dms")
    assert (tmp_path / "view.mae").is_file()
    assert view.natoms == s.natoms
    assert [str(n) for n in view.atoms["name"]] == [str(n) for n in s.atoms["name"]]
    assert {str(view.ct(c).name) for c in range(view.ncts)} == {VIEWING_MARK}
    assert [str(r) for r in view.residues["name"]] == [str(r) for r in s.residues["name"]]
    # every band is left out -- the rubber bands, and the ones holding the
    # sheet, which are there whether or not the network is ("elastic" here is
    # the flag that switches it off, so an empty one means it is on) -- and the
    # same chemistry is left either way
    assert view.nbonds < s.nbonds
    assert view.nbonds == 206
    xyz = np.asarray(view.positions)
    assert max(float(np.linalg.norm(xyz[b.first.id] - xyz[b.second.id]))
               for b in view.bonds) < 5.0  # fmt: skip
    # the coordinates it carries are the built ones, not a .gro's
    assert np.allclose(np.asarray(view.positions), np.asarray(s.positions))
    # and the writer every model shares leaves this one alone: Martini's is the
    # one with the rubber bands taken out, and a copy of the run would put them back
    from boonza.md.run import RunPaths, _write_view

    _write_view(s, RunPaths(tmp_path), log=lambda *_: None)
    assert boonza.load(tmp_path / "view.dms").nbonds == view.nbonds


def test_what_a_probe_called_W_touches_is_not_what_the_water_touches():
    """The same collision in `boonza probes`: counted by name, every water bead
    near a residue would count as a tryptophan probe touching it."""
    from boonza.md.cgswim import PROBE_CHAIN
    from boonza.probemap import probe_contacts

    # three residues 20 A apart, the probe beside the last, water beside the first
    xyz = np.array([[0.0, 1, 0], [20.0, 0, 1], [40.0, 1, 1], [43.0, 0, 0], [2.0, 1, 1]])
    s = boonza.System.from_arrays(xyz, names=["BB", "BB", "BB", "BB", "W"],
                                  anum=[32] * 5, resnames=["ALA", "ALA", "ALA", "W", "W"],
                                  resids=[1, 2, 3, 1, 2],
                                  chains=["A", "A", "A", PROBE_CHAIN, ""],
                                  cell=np.diag([80.0, 80.0, 80.0]))  # fmt: skip
    m = probe_contacts(s, [(s, np.asarray(s.positions)[None])], ["W"], cutoff=6.0)
    counts = dict(zip([r[1] for r in m.residues], m.contacts[:, 0], strict=True))
    assert counts[3] > 0  # the residue the probe sits beside
    assert counts[1] == 0  # the one only water sits beside, which is not a probe


def test_a_probe_called_W_is_not_the_water_called_W(tmp_path):
    """The probes come from the chain they were put in, not from their names alone.

    A probe is named after its sequence, so a one-residue probe of a tryptophan is
    called W -- and so is Martini's water.  Asked for the probes by name, a run of
    the single-residue library hands back every water bead in the box, and then
    nothing is a site because the whole box is one.
    """
    from boonza.cli import DEFAULT_ALIGN, _cg_selections
    from boonza.md.cgswim import PROBE_CHAIN
    from boonza.symmetry import DEFAULT_LIGAND

    # a backbone of three beads, a tryptophan probe in its own chain, and water
    xyz = np.array([[float(3 * k), 0.0, 0.0] for k in range(9)])
    s = boonza.System.from_arrays(
        xyz,
        names=["BB", "BB", "BB", "BB", "SC1", "W", "W", "W", "W"],
        anum=[32] * 9,
        resnames=["ALA", "ALA", "ALA", "W", "W", "W", "W", "W", "W"],
        resids=[1, 2, 3, 1, 1, 2, 3, 4, 5],
        chains=["A", "A", "A", PROBE_CHAIN, PROBE_CHAIN, "", "", "", ""],
    )
    (tmp_path / "probes.json").write_text('{"probes": ["W"]}', encoding="utf-8")
    run = tmp_path / "md"
    run.mkdir()

    class Args:
        alignsel = DEFAULT_ALIGN
        ligandsel = DEFAULT_LIGAND

    args = Args()
    _cg_selections(args, s, [str(run)])
    assert args.ligandsel == f"(resname W) and chain {PROBE_CHAIN}"
    assert len(s.select(args.ligandsel).ids) == 2  # the probe, not the water
    assert len(s.select("resname W").ids) == 6  # which naming alone would have given


def test_the_default_work_directories():
    assert parse_arguments(["x.pdb"]).workdir == "boonza_md"
    from boonza.md import swim

    source = swim.main.__code__.co_consts
    assert any(c == "boonza_swim" for c in source if isinstance(c, str))


def test_a_coarse_grained_swim_maps_the_martini_it_is_asked_for(tmp_path):
    """--model martini2 builds a Martini 2 system rather than labelling a Martini 3
    one: its beads are typed by martini22's blocks, placed by martini22's own
    mappings, and sized by Martini 2's parameter file."""
    from boonza.md.swim import main

    out = tmp_path / "swim"
    assert main([str(DATA / "1TEN.pdb"), "--model", "martini2", "--probes", "EK",
                 "--workdir", str(out)]) == 0  # fmt: skip
    beads = sorted(out.glob("sim_*/martini/cg.dms"))
    assert beads
    cg = boonza.load(beads[0])
    types = {str(t) for t in np.unique(np.asarray(cg.atoms["type"]))}
    assert {"P4", "Qd", "Qa"} <= types  # Martini 2's water and ions, not Martini 3's W/TQ5
    assert not types & {"W", "TQ5", "SQ4p"}
    # and the beads are as wide as Martini 2 makes them, read from C6 and C12
    from boonza.sites import particle_radii

    radii = particle_radii(cg, np.arange(cg.natoms), "sigma")
    assert sorted(np.unique(np.round(radii, 4)).tolist()) == [2.15, 2.35]


@pytest.mark.slow
@pytest.mark.parametrize("model", ["martini3", "sirah"])
def test_an_all_atom_structure_is_still_mapped(model, tmp_path):
    """A structure has no force field on it, so it is coarse-grained as before;
    only a file that already carries beads and their parameters runs as it is."""
    from boonza.md.prepare import build_martini_system, build_sirah_system

    name = "1CRN_ph7.pdb" if model == "sirah" else "1TEN.pdb"
    where = DATA / "sirah" / name if model == "sirah" else DATA / name
    args = parse_arguments([str(where), "--model", model, "--no-solvate",
                            "--workdir", str(tmp_path / "run")])  # fmt: skip
    build = build_sirah_system if model == "sirah" else build_martini_system
    s, _ = build(args, tmp_path, log=lambda *_: None)
    beads = "GN GC GO" if model == "sirah" else "BB"
    assert len(s.select(f"name {beads}").ids) > 40  # mapped, not run as it is
    assert not len(s.select("hydrogen").ids)


@pytest.mark.slow
def test_a_parameterized_structure_is_mapped_too(tmp_path):
    """Heavy atoms with a force field on them are still a structure to map: it is
    the model's own beads that say a file is one boonza built."""
    from boonza.md.prepare import build_martini_system

    aa = boonza.load(DATA / "1TEN.pdb")
    heavy = aa.clone(aa.select("not hydrogen").ids)
    table = heavy.add_nonbonded_from_schema()  # a force field, of a kind, and no beads
    param = table.params.add_param(sigma=3.0, epsilon=0.1)
    for atom in range(heavy.natoms):
        table.add_term([atom], param)
    boonza.save(heavy, tmp_path / "heavy.dms")
    args = parse_arguments([str(tmp_path / "heavy.dms"), "--model", "martini3", "--no-solvate",
                            "--workdir", str(tmp_path / "run")])  # fmt: skip
    s, _ = build_martini_system(args, tmp_path, log=lambda *_: None)
    assert len(s.select("name BB").ids) > 40


@pytest.mark.slow
@pytest.mark.parametrize("model", ["martini3", "sirah"])
def test_the_gromacs_form_is_written_only_when_it_is_asked_for(model, tmp_path):
    """A run reads cg.dms, which carries the parameters; --gromacs adds the same
    system in GROMACS's form beside it, for running or checking it there."""
    from boonza.md.cgswim import prepare

    name = "sirah/1CRN_ph7.pdb" if model == "sirah" else "1TEN.pdb"
    built = "sirah" if model == "sirah" else "martini"
    for flag, wanted in ((None, False), ("--gromacs", True)):
        where = tmp_path / (flag or "default")
        args = parse_arguments([str(DATA / name), "--model", model, *([flag] if flag else []),
                                "--padding-nm", "1.0", "--workdir", str(where)])  # fmt: skip
        (d,) = prepare(args, ["EK"], types=1, copies=1, log=lambda *_: None)
        assert (d / built / "cg.dms").is_file()  # what the run reads, either way
        assert (d / built / "topol.top").is_file() is wanted
        assert (d / built / "cg.gro").is_file() is wanted
        if model == "sirah":
            assert (d / built / "sirah.ff").is_dir() is wanted
        settings = parse_arguments(["--config", str(d / "md.toml")])
        assert Path(settings.input_structure).name == "cg.dms"


@pytest.mark.slow
def test_a_snapshot_is_not_a_system_to_run(tmp_path):
    """final.dms holds a run's coordinates and bonds, not its parameters, so it
    says so rather than being coarse-grained a second time."""
    from boonza.martini import martinize
    from boonza.md.prepare import build_martini_system, save_structure

    m = martinize(boonza.load(DATA / "1TEN.pdb").clone("protein"), elastic=True)
    save_structure(m.system(), tmp_path / "final.dms")  # as a run writes its snapshots
    args = parse_arguments([str(tmp_path / "final.dms"), "--model", "martini3", "--no-solvate",
                            "--workdir", str(tmp_path / "run")])  # fmt: skip
    with pytest.raises(ValueError, match="carries no parameters"):
        build_martini_system(args, tmp_path, log=lambda *_: None)


@pytest.mark.slow
@pytest.mark.parametrize("model", ["martini3", "sirah"])
def test_the_probes_have_a_chain_of_their_own(model, tmp_path):
    """Chain LIG, free of the protein's, as an all-atom swim names its ligand
    library's: theirs was the protein's chain once, which left every chain-based
    selection ambiguous."""
    import json

    from boonza.md.cgswim import prepare

    name = "sirah/1CRN_ph7.pdb" if model == "sirah" else "1TEN.pdb"
    built = "sirah" if model == "sirah" else "martini"
    args = parse_arguments([str(DATA / name), "--model", model, "--padding-nm", "1.5",
                            "--workdir", str(tmp_path / "swim")])  # fmt: skip
    (d,) = prepare(args, ["EK", "WY"], types=2, copies=2, log=lambda *_: None)
    s = boonza.load(d / built / "cg.dms")
    probes = json.loads((d / "probes.json").read_text(encoding="utf-8"))
    assert probes["chain"] == "LIG"
    res = np.asarray(s.atoms["residue"])
    rn = np.asarray(s.residues["name"])
    lig = s.select("chain LIG").ids
    assert len(lig) and set(rn[res[lig]].tolist()) == set(probes["probes"])
    # and the protein keeps its own, so neither selection catches the other
    protein = s.select("not chain LIG and not resname W ION WT4 NaW ClW").ids
    assert len(protein) and not set(protein.tolist()) & set(lig.tolist())


def test_a_probe_chain_steps_aside_for_a_protein_that_uses_it():
    from boonza.martini import martinize
    from boonza.md.cgswim import probe_chain

    aa = boonza.load(DATA / "1TEN.pdb").clone("protein")
    aa.chains["name"][:] = "LIG"  # a protein whose own chain is called LIG
    assert probe_chain(martinize(aa, "protein")) == "LIG2"


def test_both_coarse_grained_models_write_frames_as_often():
    """How often a frame is written is a trade of disk against time resolution,
    not a force field's business: a bead arrives and leaves faster than an atom,
    and every rate `boonza sites` reports is dwell times counted in frames.  The
    same interval for both also lets runs of each pool into one analysis."""
    from boonza.md.config import DEFAULTS, parse_arguments

    for model in ("martini2", "martini3", "sirah"):
        args = parse_arguments(["x.top", "--model", model])
        assert args.production_report_interval_ns == 0.1
        assert args.checkpoint_interval_ns == 0.1  # and it still divides the interval
    assert DEFAULTS["production_report_interval_ns"] == 1.0  # all-atom boxes are bigger
    assert parse_arguments(["x.pdb"]).production_report_interval_ns == 1.0
    # and it is still a setting, not a rule
    assert parse_arguments(["x.top", "--model", "martini3",
                            "--production-report-interval-ns", "1"]
                           ).production_report_interval_ns == 1.0  # fmt: skip


@pytest.mark.slow
def test_a_martini_run_needs_no_tables_to_be_typed(tmp_path):
    """Its bead names say what each one stands for, so an analysis reads the
    structure alone however many features it is asked for."""
    from boonza.cli import _run_system
    from boonza.martini import martinize
    from boonza.martini.features import martini_beads

    built = martinize(boonza.load(DATA / "1TEN.pdb").clone("protein")).system()
    path = tmp_path / "solvated.dms"
    boonza.save(built, path)
    for typed in (False, True):
        s = _run_system(path, typed=typed)
        assert "nonbonded" not in s.tables
        assert martini_beads(s, s.select("name BB").ids)


def test_copies_from_a_concentration():
    """Every probe type gets the same number of copies, so only some
    concentrations can be asked for and the answer is the nearest of them."""
    from boonza.md.cgswim import concentration_of, copies_for

    edge = 91.0  # a 9.1 nm box
    assert copies_for(450, edge, 105) == 2
    assert concentration_of(2, edge, 105) == pytest.approx(462.7, abs=0.5)
    assert copies_for(100, edge, 10) == 5  # fewer types a box, so more of each
    assert concentration_of(5, edge, 10) == pytest.approx(110.2, abs=0.5)
    for want in (50, 120, 300, 480, 900):
        got = copies_for(want, edge, 20)
        assert abs(concentration_of(got, edge, 20) - want) <= concentration_of(1, edge, 20) / 2
    assert copies_for(1e-6, edge, 105) == 1  # never none at all
    with pytest.raises(ValueError, match="positive"):
        copies_for(0, edge, 105)
    # twice the box edge is eight times the volume, so an eighth of the copies
    assert copies_for(450, 2 * edge, 105) == 8 * copies_for(450, edge, 105)


@pytest.mark.slow
def test_a_swim_takes_a_concentration_instead_of_copies(tmp_path):
    """--conc-mM says what the box should hold; the copies follow, the same for
    every type, and each simulation writes down what it came to."""
    import json

    from boonza.md.cgswim import concentration_of, prepare

    said = []
    args = parse_arguments([str(DATA / "1TEN.pdb"), "--model", "martini3", "--padding-nm", "1.0",
                            "--workdir", str(tmp_path / "swim"), "--seed", "1"])  # fmt: skip
    sims = prepare(args, ["EK", "LL", "RR", "WW"], types=2, conc_mM=200.0, log=said.append)
    line = next(x for x in said if "copies of each type" in x)
    assert "200 mM asked" in line
    docs = [json.loads((d / "probes.json").read_text(encoding="utf-8")) for d in sims]
    copies = docs[0]["copies"]
    assert copies >= 1 and line.startswith(f"{copies} copies of each type")
    assert 100.0 < docs[0]["concentration_mM"] < 400.0  # the nearest whole copies can get
    for doc in docs:  # the same copies everywhere, however many types a simulation holds
        assert doc["copies"] == copies
        assert doc["concentration_mM"] > 0
    # a simulation holding more types holds more probe, in the same box
    by_types = {len(doc["probes"]): doc["concentration_mM"] for doc in docs}
    if len(by_types) > 1:
        assert sorted(by_types) == sorted(by_types, key=by_types.get)
    assert concentration_of(copies, 100.0, 2) < concentration_of(copies, 100.0, 4)


def test_a_swim_refuses_a_concentration_and_copies_at_once(tmp_path):
    from boonza.md.swim import main

    code = main([str(DATA / "1TEN.pdb"), "--model", "martini3", "--conc-mM", "200",
                 "--copies", "3", "--workdir", str(tmp_path / "swim")])  # fmt: skip
    assert code == 1
    # and it is not only for probes: a concentration is a count over a volume,
    # so a library of ligands of every size takes it just the same
    from boonza.md.swim import concentration_of, copies_for

    assert copies_for(200, 60.0, 5) == copies_for(200, 60.0, 5)
    assert concentration_of(copies_for(200, 60.0, 5), 60.0, 5) == pytest.approx(200, rel=0.15)


def test_the_single_amino_acid_library():
    """Eighteen probes, one residue each: every amino acid but alanine and glycine,
    which are too small to report anything -- Martini maps both onto a single bead,
    and in SIRAH alanine's side chain is part of its alpha carbon while glycine has
    none at all.  A whole residue, not a side chain cut off its backbone: the beads
    were parameterized with the backbone attached."""
    from boonza.martini.probes import PROBE_RESIDUES, SINGLE_RESIDUES, single_sequences

    assert len(SINGLE_RESIDUES) == 18
    assert not {"ALA", "GLY"} & set(SINGLE_RESIDUES)
    assert set(PROBE_RESIDUES) < set(SINGLE_RESIDUES)  # the dipeptides' residues and more
    letters = single_sequences()
    assert len(letters) == 18 and all(len(x) == 1 for x in letters)
    assert len(set(letters)) == 18


@pytest.mark.slow
@pytest.mark.parametrize("model", ["martini3", "sirah"])
def test_a_single_amino_acid_probe_carries_a_whole_charge(model):
    """Its charge is its side chain's, and nothing is left dangling: +1 for arginine
    and lysine, -1 for aspartate and glutamate, zero for the rest."""
    import importlib

    probes = importlib.import_module(
        "boonza.sirah.probes" if model == "sirah" else "boonza.martini.probes"
    )
    want = {"R": 1.0, "K": 1.0, "D": -1.0, "E": -1.0}
    for letter in probes.single_sequences():
        s = probes.probe(letter).system()
        q = float(np.asarray(s.atoms["charge"], float).sum())
        assert q == pytest.approx(want.get(letter, 0.0), abs=1e-6)
        assert {str(n) for n in s.residues["name"]} == {letter}  # its own name, to select by


@pytest.mark.slow
def test_a_single_residue_probe_carries_less_dipole_than_a_dipeptide():
    """Which is the reason for the library: in SIRAH a dipeptide's two neutral
    termini sit a residue apart and make 11 to 12 Debye of it, where one residue's
    are the same bead pair and make half that."""
    from boonza.sirah.probes import probe

    def dipole(seq):
        s = probe(seq).system()
        q = np.asarray(s.atoms["charge"], float)
        x = np.asarray(s.positions)
        assert abs(q.sum()) < 1e-6  # only meaningful for a neutral probe
        return 4.803 * float(np.linalg.norm((q[:, None] * x).sum(0)))

    for one, two in (("L", "LL"), ("F", "FF"), ("S", "SS")):
        assert dipole(one) < 0.65 * dipole(two)


@pytest.mark.slow
def test_a_swim_swims_the_library_it_is_asked_for(tmp_path):
    """The eighteen single residues dealt out instead of the 105 dipeptides."""
    import json

    from boonza.martini.probes import single_sequences
    from boonza.md.cgswim import prepare

    said = []
    args = parse_arguments([str(DATA / "1TEN.pdb"), "--model", "martini3", "--padding-nm", "1.0",
                            "--workdir", str(tmp_path / "swim"), "--seed", "1"])  # fmt: skip
    sims = prepare(args, single_sequences(), types=9, copies=2, log=said.append)
    assert any("18 amino acid probes" in line for line in said)  # not "dipeptide"
    names = []
    for d in sims:
        doc = json.loads((d / "probes.json").read_text(encoding="utf-8"))
        names += doc["probes"]
        assert all(len(q) == 1 for q in doc["probes"])
    assert sorted(names) == sorted(single_sequences())


def test_a_coarse_grained_swim_takes_a_library_by_name(tmp_path):
    """--ligands names the library for every model, so the same eighteen residues
    or the same 105 dipeptides run as beads or as all-atom ligands and the runs
    read against each other.  What a coarse-grained swim cannot take is a file of
    arbitrary ligands, which neither model can map."""
    from boonza.md.swim import library_sequences, main

    assert len(library_sequences("SingleAminoAcid18")) == 18
    assert len(library_sequences("Dipeptide105")) == 105
    assert library_sequences("dipeptide105")[:2] == ["RR", "RQ"]  # whatever its case

    frags = tmp_path / "frags.sdf"
    boonza.save(boonza.from_smiles("c1ccccc1", name="FRAG000101"), frags)
    code = main([str(DATA / "1TEN.pdb"), "--model", "martini3", "--ligands", str(frags),
                 "--workdir", str(tmp_path / "sdf")])  # fmt: skip
    assert code == 1  # a library of fragments is not something Martini can map
    code = main([str(DATA / "1TEN.pdb"), "--model", "sirah", "--ligands", "Dipeptide105",
                 "--probes", "EK", "--workdir", str(tmp_path / "both")])  # fmt: skip
    assert code == 1  # a library names its own probes


@pytest.mark.slow
def test_a_probe_cannot_take_a_name_the_force_field_already_uses():
    """Martini's water is a molecule called W, and the second definition of a name
    silently loses to the first: a tryptophan probe named W would be built as one
    water bead.  The probes' molecules are prefixed, and their beads keep the
    sequence as the residue name, which is what selects them."""
    from boonza.martini import martinize
    from boonza.martini.probes import PROBE_PREFIX, probe

    m = probe("W")
    assert m.names == [PROBE_PREFIX + "W"]
    s = m.system()
    assert s.natoms == len(m.positions) == 6  # not the one bead water would give
    assert {str(n) for n in s.residues["name"]} == {"W"}

    # and where the water is, a clash says so rather than failing on a reshape
    # somewhere else: the topology would build the probe as one water bead
    protein = martinize(boonza.load(DATA / "1TEN.pdb").clone("protein"))
    box = np.full(3, float(np.ptp(protein.positions, axis=0).max()) + 20.0)
    system = build(protein, [m], 2, box, np.random.default_rng(0), salt=0.15)
    assert system.system(None).natoms == len(system.positions)  # prefixed: it builds
    system.names = [n if n != PROBE_PREFIX + "W" else "W" for n in system.names]
    with pytest.raises(ValueError, match="a name Martini already uses"):
        system.system(None)


@pytest.mark.slow
def test_both_ways_round_is_a_library_of_its_own():
    """SIRAH can tell a probe from its reverse: its chain ends are bead types of
    their own, so EK carries the glutamate at the positive end of the backbone's
    dipole and KE at the negative end.  Martini cannot -- both its backbone beads
    are the same type with no charge -- so there the two are one molecule."""
    from boonza.martini.probes import ordered_sequences, probe_sequences
    from boonza.md.swim import library_sequences

    both = ordered_sequences()
    assert len(both) == 196 == len(set(both)) == 14**2
    assert {"EK", "KE"} <= set(both)
    assert set(probe_sequences()) < set(both)  # the folded library is half of it
    assert len(probe_sequences()) == 105 == 14 * 15 // 2
    assert library_sequences("Dipeptide196") == both

    def dipole(build, seq):
        s = build(seq).system()
        q = np.asarray(s.atoms["charge"], float)
        x = np.asarray(s.positions)
        return 4.803 * float(np.linalg.norm((q[:, None] * (x - x.mean(0))).sum(0)))

    from boonza.martini.probes import probe as martini_probe
    from boonza.sirah.probes import probe as sirah_probe

    # the beads themselves: Martini's two residues are interchangeable, SIRAH's not
    def blocks(m):
        s = m.system()
        nb, res = s.table("nonbonded"), np.asarray(s.atoms["residue"])
        out = {}
        for a in range(s.natoms):
            out.setdefault(int(res[a]), []).append(
                (str(nb.values("type")[a]), round(float(s.atoms["charge"][a]), 2))
            )
        return sorted(tuple(v) for v in out.values())

    assert blocks(martini_probe("EK")) == blocks(martini_probe("KE"))
    assert blocks(sirah_probe("EK")) != blocks(sirah_probe("KE"))
    assert dipole(sirah_probe, "EK") < 0.8 * dipole(sirah_probe, "KE")  # 31.7 D against 44.0


@pytest.mark.slow
@pytest.mark.parametrize("model", ["martini2", "martini3"])
def test_a_single_amino_acid_probe_is_typed_for_the_feature_maps(model):
    """A probe named by one letter is still the residue that letter stands for.

    The names are the library's own, one letter per residue, so a dipeptide is
    ``EK`` and a single amino acid is ``E``.  Only the two-letter case was read,
    so every bead of a single amino acid typed as nothing, ``--features`` found no
    point of any family to map, and the analysis raised "carries none of" rather
    than reporting a score -- for 82 cells of a sweep, each of which had already
    paid for its 200 ns.
    """
    from boonza.martini.features import bead_features
    from boonza.martini.probes import single_sequences
    from boonza.pharmacophore import FAMILIES

    want = {
        "K": "PosIonizable",
        "R": "PosIonizable",
        "D": "NegIonizable",
        "E": "NegIonizable",
        "W": "Aromatic",
        "F": "Aromatic",
        "Y": "Aromatic",
    }
    typed = {}
    for letter in single_sequences():
        s = probe(letter).system()
        found = bead_features(s, np.arange(s.natoms), FAMILIES)
        typed[letter] = {fam for fam, _ in found}
        assert typed[letter], f"{letter} types as nothing at all"
    for letter, family in want.items():
        assert family in typed[letter], f"{letter} should carry {family}: {typed[letter]}"


@pytest.mark.slow
def test_the_rubber_bands_take_a_stiffness_and_a_reach(tmp_path):
    """Martini keeps its network in the topology, so --elastic-kJ and
    --elastic-nm have to reach martinize rather than the run: a softer band is a
    different force constant on the same pair, a shorter reach is fewer pairs."""
    from boonza.md.prepare import build_martini_system

    def bands(**extra):
        where = tmp_path / ("".join(f"{k}{v}" for k, v in extra.items()) or "default")
        flags = [x for k, v in extra.items() for x in (f"--{k}", str(v))]
        args = parse_arguments([str(DATA / "1TEN.pdb"), "--model", "martini3", *flags,
                                "--gromacs", "--workdir", str(where / "run")])  # fmt: skip
        build_martini_system(args, where, log=lambda *_: None)
        itp = next((where / "martini" / "topol").glob("molecule_*.itp")).read_text(encoding="utf-8")
        rows = [ln.split() for ln in itp.split("[ bonds ]")[1].split("[", 1)[0].splitlines()
                if ln.strip() and not ln.startswith(";")]  # fmt: skip
        # a rubber band is the force constant martinize was told to use
        return [r for r in rows if len(r) >= 5]

    plain = bands()
    soft = bands(**{"elastic-kJ": 50})
    short = bands(**{"elastic-nm": 0.7})

    def held_at(rows, k):
        return len([r for r in rows if abs(float(r[4]) - k) < 1e-6])

    assert held_at(plain, 700.0) > 300  # 1TEN gets 354 of them
    assert held_at(soft, 50.0) == held_at(plain, 700.0)  # the same pairs, held gently
    assert held_at(soft, 700.0) == 0  # and none left at the old stiffness
    assert held_at(short, 700.0) < held_at(plain, 700.0)  # a shorter reach bands fewer
    # and a lower bound drops the pairs already close enough not to need one
    near = bands(**{"elastic-lower-nm": 0.6})
    assert held_at(near, 700.0) < held_at(plain, 700.0)


@pytest.mark.slow
def test_the_bead_radius_tables_say_what_the_force_fields_do(tmp_path):
    """The tables under data/cg_radii are derived, so they can drift from the
    force fields they came from.  Regenerate them and compare, which also keeps
    the three different ways of writing a size honest: Martini 2.2 gives C6 and
    C12, Martini 3 gives sigma and epsilon, SIRAH gives per-type sigma with
    self-pairs overriding it.
    """
    import csv
    import runpy
    import sys

    here = Path(__file__).resolve().parent.parent
    kept = here / "src/boonza/data/cg_radii"
    argv = sys.argv
    sys.argv = ["bead_radii.py", str(tmp_path)]
    try:
        runpy.run_path(str(here / "scripts/bead_radii.py"), run_name="__main__")
    finally:
        sys.argv = argv

    def rows(path):
        with path.open(newline="", encoding="utf-8") as fh:
            return {r["type"]: r for r in csv.DictReader(fh)}

    for model in ("martini2", "martini3", "sirah"):
        name = f"{model}_bead_radii.csv"
        assert (kept / name).is_file(), f"{name} is not in the package"
        assert rows(kept / name) == rows(tmp_path / name), f"{name} is out of date"


@pytest.mark.slow
def test_a_bead_is_as_wide_as_its_table_says():
    """And the tables agree with what a built system carries, which is where
    the number is actually read from: a bead's own size is the nonbonded pair
    it makes with itself, not a per-type column, since these force fields write
    their terms per pair."""
    import csv

    from boonza.sites import particle_radii

    here = Path(__file__).resolve().parent.parent
    args = parse_arguments([str(DATA / "1TEN.pdb"), "--model", "martini3"])
    built = boonza.martinize(boonza.load(str(DATA / "1TEN.pdb")), args.cg_selection)
    s = built.system()
    with (here / "src/boonza/data/cg_radii/martini3_bead_radii.csv").open(
        newline="", encoding="utf-8"
    ) as fh:
        table = {r["type"]: float(r["radius_sigma_A"]) for r in csv.DictReader(fh)}

    ids = np.arange(s.natoms, dtype=np.int64)
    kinds = np.asarray([str(x) for x in s.table("nonbonded").values("type")])
    for kind, wide in zip(kinds[ids], particle_radii(s, ids, "sigma"), strict=True):
        assert kind in table, f"{kind} is missing from the table"
        assert abs(table[kind] - wide) < 1e-3, f"{kind}: {table[kind]} vs {wide}"


@pytest.mark.slow
@pytest.mark.parametrize("model,bead", [("martini2", "C1"), ("martini3", "TC3")])
def test_a_cofactor_is_held_as_inert_beads_by_both_commands(model, bead, tmp_path):
    """What Martini has no residue for -- a heme, a structural zinc -- is held as
    one uncharged apolar bead per heavy atom, so that a probe cannot swim through
    the room it takes.  `boonza martinize` could do this and neither `boonza md`
    nor `boonza swim` could ask for it.
    """
    from boonza.md.prepare import build_martini_system
    from boonza.md.swim import main

    s = boonza.load(str(DATA / "1HHO.pdb")).select("chain A").clone()
    heavy = len([i for i in s.select("resname HEM").ids if s.atom(int(i)).element != "H"])
    assert heavy == 43  # a haem, and every heavy atom of it becomes a bead
    held = tmp_path / "hemo.pdb"
    boonza.save(s, held)
    picks = ["--cg-selection", "protein or resname HEM", "--cofactors"]

    def beads(cg):
        ids = np.asarray(cg.select("resname HEM").ids, np.int64)
        kinds = np.asarray([str(x) for x in cg.table("nonbonded").values("type")])[ids]
        charge = np.asarray(cg.atoms["charge"], float)[ids]
        return len(ids), sorted(set(kinds.tolist())), sorted(set(charge.round(3).tolist()))

    run = tmp_path / "md"
    args = parse_arguments([str(held), "--model", model, "--solvate", "none", *picks,
                            "--workdir", str(run / "run")])  # fmt: skip
    build_martini_system(args, run, log=lambda *_: None)
    assert beads(boonza.load(str(run / "martini" / "cg.dms"))) == (heavy, [bead], [0.0])

    swim = tmp_path / "swim"
    assert main([str(held), "--model", model, "--probes", "A", "--types", "1", "--copies", "1",
                 *picks, "--workdir", str(swim)]) == 0  # fmt: skip
    assert beads(boonza.load(str(swim / "sim_000" / "martini" / "cg.dms"))) == (
        heavy,
        [bead],
        [0.0],
    )

    # SIRAH holds one as its own inert bead too, and the flag now reaches it;
    # the md path wants a structure with hydrogens, which this one has not, so
    # the mapping is asked directly
    if model == "martini3":
        pytest.importorskip("boonza.sirah")
        from boonza.sirah.build import COFACTOR_BEAD, map_structure

        beads = map_structure(s, "protein or resname HEM", cofactors=True)
        assert len([b for b in beads if b.cofactor]) == heavy
        assert COFACTOR_BEAD == "Y1C"  # leucine's side chain: uncharged, aliphatic

    # and a cofactor is never dropped quietly: without a selection that says so,
    # the build refuses rather than running the protein on its own
    plain = tmp_path / "plain"
    args = parse_arguments([str(held), "--model", model, "--solvate", "none",
                            "--workdir", str(plain / "run")])  # fmt: skip
    with pytest.raises(ValueError, match="HEM"):
        build_martini_system(args, plain, log=lambda *_: None)


def test_a_chain_in_two_pieces_still_builds_a_topology():
    """OpenMM's chain is a run of residues, not a record.

    A cofactor keeps the chain of the protein it belongs to and is mapped as a
    molecule of its own, after whatever chains were written between them, so a
    structure whose chain A holds a ligand builds as A, B, A -- which OpenMM
    refuses ("All residues within a chain must be contiguous").  A run of
    residues now opens a chain of its own, named as it was, and nothing is
    reordered: the atoms stay where the system has them, which is what the
    positions are in.
    """
    s = boonza.load(str(DATA / "1HHO.pdb")).select("protein").clone()
    xyz = np.asarray(s.positions)
    where = s.select("name CA and resid 20 and chain A").ids
    # a ligand of chain A, written after chain B, as a prepared file has it
    s.append(boonza.System.from_arrays(xyz[where] + [2.2, 0.0, 0.0], names=["C1"], anum=[6],
                                       resnames=["LIG"], resids=[900], chains=["A"]))  # fmt: skip
    seen = [str(s.residue(r).chain.name).strip() for r in range(s.nresidues)]
    assert seen[0] == "A" and seen[-1] == "A" and "B" in seen  # A, then B, then A again

    top, _omm, positions = boonza.to_openmm(s)
    assert top.getNumAtoms() == s.natoms
    assert len(positions) == s.natoms
    # every chain of the topology holds one run, and the names are kept
    assert [c.id for c in top.chains()] == ["A", "B", "A"]
    assert sum(len(list(c.residues())) for c in top.chains()) == s.nresidues
    assert top.getNumResidues() == s.nresidues
    # the order the positions are in is the order the topology reads them
    assert [a.index for a in top.atoms()] == list(range(s.natoms))


@pytest.mark.slow
@pytest.mark.parametrize("model", ["martini2", "martini3", "sirah"])
def test_a_view_file_keeps_no_band_of_any_kind(model, tmp_path):
    """Whatever holds a thing, rather than saying what it is, is left out of the
    view file -- every kind of it.

    This has come back twice: `for_viewing` removed the rubber bands, which was
    all there was when it was written, and then cofactors arrived with bands of
    their own and a benzamidine came out as a star of a hundred and fifty lines.
    SIRAH's removed nothing at all, its docstring saying there was nothing to
    remove.  So the test is on the property rather than on a list: no bond of
    the view may be one the builder calls a band.
    """
    held = boonza.load(str(DATA / "1HHO.pdb")).select("protein and chain A").clone()
    xyz = np.asarray(held.positions)
    where = held.select("name CA and resid 20").ids
    # a cofactor of several atoms, which gets shape bands and anchor bands
    for k, step in enumerate(([2.6, 0.0, 0.0], [3.9, 1.1, 0.0], [5.2, 0.0, 0.6])):
        held.append(boonza.System.from_arrays(xyz[where] + step, names=[f"C{k}"], anum=[6],
                                              resnames=["LIG"], resids=[900],
                                              chains=["A"]))  # fmt: skip
    picks = "protein or resname LIG"

    if model == "sirah":
        pytest.importorskip("boonza.sirah")
        from boonza.sirah import sirahize

        out = sirahize(held, picks, log=None, cofactors=True)
        full, view = out.system(), None
        view = out.for_viewing(full, backbone_as_ca=False)
    else:
        from boonza.martini import FORCEFIELD_FOR, martinize

        version = int(model.removeprefix("martini"))
        out = martinize(held, picks, forcefield=FORCEFIELD_FOR[version], cofactors=True,
                        elastic=True)  # fmt: skip
        full = out.system()
        view = out.for_viewing(full)

    bands = out.restraint_bonds()
    assert bands, "the cofactor should be held by something"
    assert view.natoms == full.natoms  # same atoms in the same order, for the trajectory
    # not every band is a bond of the topology -- Martini 2.2 writes its rubber
    # bands as GROMACS type 6, a potential that is no bond at all, so a viewer
    # never drew those.  What matters is that none of them survives as one
    assert view.nbonds <= full.nbonds

    kept = {tuple(sorted((int(b.first.id), int(b.second.id)))) for b in view.bonds}
    assert not kept & {tuple(sorted(p)) for p in bands}
    # and nothing is left tying the cofactor to the protein
    ids = {int(i) for i in view.select("resname LIG").ids}
    assert not [b for b in view.bonds
                if {int(b.first.id), int(b.second.id)} & ids]  # fmt: skip


@pytest.mark.slow
@pytest.mark.parametrize("model", ["martini22", "martini3001", "sirah"])
def test_how_hard_and_how_far_a_cofactor_is_held_can_be_asked_for(model):
    """Three knobs over the bands, and a shape that is not one of them.

    The shape bands are what keep a cofactor from scattering on the first step
    -- a bead per heavy atom, 1.5 A apart, each 3.4 A wide -- so they are there
    whatever is asked for.  The tethers to the protein are a choice:
    --no-cofactor-anchors leaves the cofactor free to move in its pocket, and
    any coordination the structure shows is banded all the same, that being a
    bond rather than a guess at one.
    """
    held = boonza.load(str(DATA / "1HHO.pdb")).select("protein and chain A").clone()
    xyz = np.asarray(held.positions)
    where = held.select("name CA and resid 20").ids
    steps = np.array([[2.6, 0.0, 0.0], [3.9, 1.1, 0.0], [5.2, 0.0, 0.6]])
    held.append(boonza.System.from_arrays(xyz[where] + steps, names=["C1", "C2", "C3"],
                                          anum=[6, 6, 6], resnames=["LIG"] * 3,
                                          resids=[900] * 3, chains=["A"] * 3))  # fmt: skip
    picks = "protein or resname LIG"

    if model == "sirah":
        pytest.importorskip("boonza.sirah")
        from boonza.sirah import sirahize

        def build(**kw):
            return sirahize(held, picks, cofactors=True, log=None, **kw)
    else:
        from boonza.martini import martinize

        def build(**kw):
            return martinize(held, picks, cofactors=True, forcefield=model, **kw)

    on = len(build().restraint_bonds())
    loose = len(build(cofactor_anchors=False).restraint_bonds())
    wide = len(build(cofactor_reach=20.0).restraint_bonds())
    assert 0 < loose < on < wide  # the shape survives; the tethers do not
    assert loose < 10  # three beads' worth of shape, and nothing else
    # the force constant is what a band is written with, not how many there are
    assert len(build(cofactor_fc=200.0).restraint_bonds()) == on


@pytest.mark.parametrize("model", ["martini2", "martini3", "sirah"])
def test_both_commands_ask_for_the_cofactor_bands_the_same_way(model, monkeypatch, tmp_path):
    """Every one of the cofactor-band settings reaches the builder from `boonza
    md` and from `boonza swim` alike, in nanometres on the command line and
    angstroms at the mapping."""
    import boonza.martini
    import boonza.md.cgswim as cgswim
    import boonza.md.prepare as prepare

    sirah = model == "sirah"
    if sirah:
        pytest.importorskip("boonza.sirah")
    import boonza.sirah

    class Reached(Exception):
        pass

    seen: dict = {}

    def spy(*_a, **kw):
        seen.update(kw)
        raise Reached

    monkeypatch.setattr(boonza.sirah, "sirahize", spy)
    monkeypatch.setattr(boonza.martini, "martinize", spy)

    # SIRAH puts beads on named hydrogens, so it is given a structure with them
    source = DATA / "sirah" / "1CRN_ph7.pdb" if sirah else DATA / "1HHO.pdb"
    args = parse_arguments([str(source), "--model", model, "--solvate", "none",
                            "--cg-selection", "protein", "--cofactors",
                            "--cofactor-kJ", "350", "--cofactor-nm", "1.5",
                            "--no-cofactor-anchors", "--cofactor-side-chains",
                            "--workdir", str(tmp_path / "run")])  # fmt: skip
    assert (args.cofactor_kJ, args.cofactor_nm, args.cofactor_anchors) == (350.0, 1.5, False)
    assert args.cofactor_side_chains is True
    want = {"cofactors": True, "cofactor_fc": 350.0, "cofactor_reach": 15.0,
            "cofactor_anchors": False, "cofactor_side_chains": True}  # fmt: skip

    build = prepare.build_sirah_system if sirah else prepare.build_martini_system
    for ask in (
        lambda: build(args, tmp_path / "md", log=lambda *_: None),
        lambda: cgswim.prepare(args, log=lambda *_: None),
    ):
        seen.clear()
        with pytest.raises(Reached):
            ask()
        assert {k: seen.get(k) for k in want} == want


@pytest.mark.slow
@pytest.mark.parametrize("model", ["martini22", "martini3001", "sirah"])
def test_a_cofactor_that_bonds_to_nothing_is_still_held(model):
    """A ligand is bound, not bonded, and the bands have to reach it anyway.

    The tethers are written between beads of one molecule, and a cofactor that
    bonds to nothing is a molecule by itself: its protein beads number none, so
    the reach was searched against an empty set and no band came out, however
    near the protein was.  What decided whether a cofactor escaped that was the
    2.6 A coordination test -- a test for a metal, and none at all for whether
    something is bound.  In a thrombin a sulfate made it by 0.04 A and the
    benzamidine missed by 0.8, and the benzamidine then walked 8.8 A out of its
    pocket in half a nanosecond with nothing holding it.

    SIRAH never had this, folding a cofactor into the nearest molecule before
    banding it; Martini does the same now, and the test covers both.
    """
    held = _with_a_ligand()
    picks = "protein or resname LIG"
    if model == "sirah":
        pytest.importorskip("boonza.sirah")
        from boonza.sirah import sirahize

        built = sirahize(held, picks, cofactors=True, log=None).system()
    else:
        from boonza.martini import martinize

        built = martinize(held, picks, cofactors=True, forcefield=model).system()
    assert _bands_to_the_protein(built, "LIG") > 0


@pytest.mark.slow
@pytest.mark.parametrize("model", ["martini22", "martini3001"])
def test_a_free_ion_is_left_the_free_thing_it_is(model):
    """Folding a cofactor in is for one that is bound.  A magnesium out in the
    solvent is not, and banding one pins it where the crystal caught it, so it
    keeps the molecule of its own it came as."""
    from boonza.martini import martinize

    held = _with_a_ligand()
    xyz = np.asarray(held.positions)
    where = held.select("name CA and resid 20").ids
    held.append(boonza.System.from_arrays(xyz[where] + [40.0, 40.0, 40.0], names=["MG"],
                                          anum=[12], resnames=["MG"], resids=[901],
                                          chains=["A"]))  # fmt: skip
    with pytest.warns(UserWarning, match="not buried"):  # and it says so
        m = martinize(held, "protein or resname LIG MG", cofactors=True, forcefield=model)
    built = m.system()
    assert _bands_to_the_protein(built, "LIG") > 0
    assert _bands_to_the_protein(built, "MG") == 0
    assert [len(mol.nodes) for mol in m.molecules][-1] == 1  # still a molecule of its own


@pytest.mark.slow
@pytest.mark.parametrize("model", ["martini22", "martini3001", "sirah"])
def test_an_ion_in_the_chain_does_not_cost_the_ligand_its_bands(model):
    """What makes a molecule a cofactor's is that it holds no protein.

    SIRAH asked instead whether *every* bead was a cofactor, and it has a bead
    for a sodium, a calcium, a magnesium and a zinc -- so one ion sharing a
    chain with a ligand made that molecule look like a host, and a host is
    folded into nothing: the ligand came out held by its own shape and nothing
    else, 75 bands to none, from adding an ion 40 A away.  Martini is immune
    for a reason worth keeping a test on: its ions are not force-field blocks,
    so an ion is a cofactor to it and cannot turn a group into a host.
    """
    held = _with_a_ligand()
    xyz = np.asarray(held.positions)
    where = held.select("name CA and resid 20").ids
    held.append(boonza.System.from_arrays(xyz[where] + [40.0, 40.0, 40.0], names=["MG"],
                                          anum=[12], resnames=["MG"], resids=[901],
                                          chains=["A"]))  # fmt: skip
    picks = "protein or resname LIG MG"

    if model == "sirah":
        pytest.importorskip("boonza.sirah")
        from boonza.sirah import sirahize

        built = sirahize(held, picks, cofactors=True, log=None).system()
    else:
        from boonza.martini import martinize

        with pytest.warns(UserWarning, match="not buried"):
            built = martinize(held, picks, cofactors=True, forcefield=model).system()
    assert _bands_to_the_protein(built, "LIG") > 0


@pytest.mark.slow
@pytest.mark.parametrize("model", ["martini22", "martini3001", "sirah"])
def test_a_cofactor_reaches_the_side_chains_only_when_asked(model):
    """A ligand touches side chains, and banding them holds it better.

    Measured over three replicates of a benzamidine in a thrombin, 2 ns each:
    1.20 A of drift with the side chains banded against 1.96 without, and the
    side chains lining the pocket 40 per cent less mobile -- 0.78 A of RMSF
    against 1.30, in every replicate.  Both halves are the point, which is why
    this is a flag and not a default: a run that is a positive control wants the
    ligand still, and a run that measures what the pocket does does not want its
    walls banded to the thing sitting in it.
    """
    held = _with_a_ligand()
    picks = "protein or resname LIG"

    def build(**kw):
        if model == "sirah":
            pytest.importorskip("boonza.sirah")
            from boonza.sirah import sirahize

            return sirahize(held, picks, cofactors=True, log=None, **kw).system()
        from boonza.martini import martinize

        return martinize(held, picks, cofactors=True, forcefield=model, **kw).system()

    def bands(built):
        """How many bands reach a backbone bead, and how many reach past one."""
        ids = {int(i) for i in built.select("resname LIG").ids}
        table = built.table("stretch_harm")
        out = []
        for k in range(table.nterms):
            a = [int(x) for x in table.term(k).atoms]
            if 0 < sum(1 for x in a if x in ids) < len(a):
                out += [str(built.atoms["name"][x]) for x in a if x not in ids]
        spine = sum(1 for n in out if n in ("BB", "GC", "GN", "GO"))
        return spine, len(out) - spine

    narrow_bb, narrow_sc = bands(build())
    wide_bb, wide_sc = bands(build(cofactor_side_chains=True))
    assert narrow_bb and not narrow_sc  # the default reaches the backbone alone
    assert wide_sc > 0  # and the flag reaches past it
    assert wide_bb + wide_sc > narrow_bb + narrow_sc


def _with_a_ligand():
    """A haemoglobin chain with a three-atom ligand in the pocket, bonded to
    nothing -- which is what a ligand is."""
    held = boonza.load(str(DATA / "1HHO.pdb")).select("protein and chain A").clone()
    xyz = np.asarray(held.positions)
    where = held.select("name CA and resid 20").ids
    steps = np.array([[2.6, 0.0, 0.0], [3.9, 1.1, 0.0], [5.2, 0.0, 0.6]])
    held.append(boonza.System.from_arrays(xyz[where] + steps, names=["C1", "C2", "C3"],
                                          anum=[6, 6, 6], resnames=["LIG"] * 3,
                                          resids=[900] * 3, chains=["A"] * 3))  # fmt: skip
    return held


def _bands_to_the_protein(built, resname):
    """How many bonds run between that residue and anything outside it."""
    ids = {int(i) for i in built.select(f"resname {resname}").ids}
    assert ids, f"{resname} is not in the built system"
    bonds = built.table("stretch_harm")
    return sum(1 for k in range(bonds.nterms)
               for a in [[int(x) for x in bonds.term(k).atoms]]
               if 0 < sum(1 for x in a if x in ids) < len(a))  # fmt: skip


@pytest.mark.slow
def test_a_view_copied_into_a_run_is_gathered_like_its_system(tmp_path):
    """A run reads a built system with each residue's atoms put together (a Go
    model's virtual sites come after the protein), so the view copied beside it is
    put together the same way and lines up with the trajectory atom for atom."""
    from boonza.martini import martinize
    from boonza.md.prepare import _gather_residues, _views_beside

    whole = martinize(boonza.load(DATA / "1TEN.pdb").clone("protein")).system()
    split = whole.clone()
    order = np.r_[np.arange(1, split.natoms), 0]  # residue 0's first bead last
    split.reorder_atoms(order)
    built = tmp_path / "built"
    built.mkdir()
    boonza.save(split, built / "view.dms")
    run = tmp_path / "run"
    run.mkdir()
    assert _views_beside(built / "cg.dms", run, log=lambda *a: None, gather=True) == 1
    view = boonza.load(run / "view.dms")
    ran = split.clone()
    _gather_residues(ran, "cg.dms")  # what the run does to the system it reads
    names = [str(n) for n in ran.atoms["name"]]
    assert [str(n) for n in view.atoms["name"]] == names
    res = np.asarray(view.atoms["residue"])
    assert (np.diff(res) >= 0).all()  # each residue in one piece
    # not gathered: copied as it is (a topology the run reads as the file has it)
    assert _views_beside(built / "cg.dms", run, log=lambda *a: None) == 1
    assert [str(n) for n in boonza.load(run / "view.dms").atoms["name"]] == [
        str(n) for n in split.atoms["name"]
    ]


#: A side chain's charge at pH 7, which is a probe's: its ends carry none.
SIDE_CHAIN_CHARGE = {"R": 1, "K": 1, "D": -1, "E": -1}


@pytest.mark.slow
@pytest.mark.parametrize("forcefield", ["martini3001", "martini22"])
def test_a_side_chain_probe_is_its_side_chain_beads(forcefield):
    """SingleAminoAcidSideChain18: each amino acid's side-chain beads alone, what
    holds them together kept and whatever reached the backbone bead gone, with the
    side chain's own charge, under a molecule name of its own."""
    from boonza.martini.probes import SIDE_CHAIN_SUFFIX, probe_charge, single_sequences

    for q in single_sequences():
        whole, side = probe(q, forcefield), probe(q, forcefield, side_chain=True)
        names = [n["atomname"] for n in side.molecules[0].nodes]
        assert names == [n["atomname"] for n in whole.molecules[0].nodes
                         if n["atomname"] != "BB"]  # fmt: skip
        assert side.names == [f"{PROBE_PREFIX}{q}{SIDE_CHAIN_SUFFIX}"]
        assert len(side.positions) == len(names)
        assert probe_charge(q, forcefield, side_chain=True) == pytest.approx(
            SIDE_CHAIN_CHARGE.get(q, 0))  # fmt: skip
        for rows in side.molecules[0].interactions.values():
            assert all(max(it.atoms) < len(names) for it in rows)
        s = side.system()
        assert s.natoms == len(names) and {str(n) for n in s.residues["name"]} == {q}
    trp = probe("W", forcefield, side_chain=True).molecules[0].interactions
    assert "constraints" in trp  # the ring's own shape stays
    assert all("BB" not in str(it) for rows in trp.values() for it in rows)
    with pytest.raises(ValueError, match="one amino acid"):
        probe("EK", forcefield, side_chain=True)


@pytest.mark.slow
def test_a_coarse_grained_swim_of_side_chains(tmp_path):
    """--ligands SingleAminoAcidSideChain18: the probes are side chains, written
    down as such, and the box is built and holds together."""
    import json

    from boonza.martini import OPENMM_OPTIONS
    from boonza.martini.probes import SIDE_CHAIN_SUFFIX
    from boonza.md.swim import is_side_chain_library, library_sequences

    pytest.importorskip("openmm")
    assert is_side_chain_library("singleaminoacidsidechain18")
    assert not is_side_chain_library("SingleAminoAcid18")
    assert library_sequences("SingleAminoAcidSideChain18") == library_sequences(
        "SingleAminoAcid18")  # fmt: skip
    from boonza.md.swim import main

    code = main([str(DATA / "1TEN.pdb"), "--model", "sirah", "--ligands",
                 "SingleAminoAcidSideChain18", "--types", "18", "--copies", "1",
                 "--padding-nm", "1.0", "--workdir", str(tmp_path / "cli")])  # fmt: skip
    assert code == 0  # the library by name, as for the whole residues
    told = json.loads((tmp_path / "cli" / "sim_000" / "probes.json").read_text(encoding="utf-8"))
    assert told["side_chain"] is True and len(told["probes"]) == 18
    args = parse_arguments([str(DATA / "1TEN.pdb"), "--model", "martini3", "--gromacs",
                            "--workdir", str(tmp_path / "swim")])  # fmt: skip
    (d,) = prepare(args, ["K", "D", "W"], types=3, copies=2, side_chain=True,
                   log=lambda *_: None)  # fmt: skip
    written = json.loads((d / "probes.json").read_text(encoding="utf-8"))
    assert written["side_chain"] is True and written["probes"] == ["K", "D", "W"]
    top = (d / "martini" / "topol.top").read_text(encoding="utf-8")
    for q in written["probes"]:
        assert f"{PROBE_PREFIX}{q}{SIDE_CHAIN_SUFFIX} 2" in top
    built = boonza.load(d / "martini" / "cg.dms")
    probes = built.select("resname K D W and not resname W and chain LIG")
    assert probes is not None
    lig = built.select(f"chain {written['chain']}").ids
    assert "BB" not in {str(n) for n in np.asarray(built.atoms["name"])[lig]}
    assert np.isfinite(boonza.openmm_energies(built, **OPENMM_OPTIONS)["total"])
