"""GAFF2 templates for ligands and covalent adducts (AmberTools tests skip without it)."""

import os
import warnings

import numpy as np
import pytest

import boonza
from boonza import gaff, viparr

try:
    AMBERHOME = gaff.find_amber_tools()
except gaff.AmberToolsError:
    if os.environ.get("BOONZA_REQUIRE_AMBERTOOLS"):  # CI's AmberTools job must not skip
        raise
    AMBERHOME = None
needs_amber = pytest.mark.skipif(AMBERHOME is None, reason="AmberTools is not installed")
METADATA = ("atoms", "residues", "chains", "cts", "bonds")


def _cys_adduct() -> boonza.System:
    """ACE-ALA-CYS-ALA-NME with 3-amino-3-oxopropyl (an acrylamide adduct,
    residue LIG) on the Cys sulfur, all hydrogens, residues contiguous."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    smi = ("[CH3:1][C:2](=[O:3])[NH:4][C@@H:5]([CH3:6])[C:7](=[O:8])[NH:9][C@@H:10]"
           "([CH2:11][S:12][CH2:15][CH2:16][C:17](=[O:18])[NH2:19])[C:13](=[O:14])[NH:20]"
           "[C@@H:21]([CH3:22])[C:23](=[O:24])[NH:25][CH3:26]")  # fmt: skip
    spec = ["ACE 1 CH3", "ACE 1 C", "ACE 1 O", "ALA 2 N", "ALA 2 CA", "ALA 2 CB", "ALA 2 C",
            "ALA 2 O", "CYS 3 N", "CYS 3 CA", "CYS 3 CB", "CYS 3 SG", "CYS 3 C", "CYS 3 O",
            "LIG 4 C1", "LIG 4 C2", "LIG 4 C3", "LIG 4 O1", "LIG 4 N1", "ALA 5 N", "ALA 5 CA",
            "ALA 5 CB", "ALA 5 C", "ALA 5 O", "NME 6 N", "NME 6 CH3"]  # fmt: skip
    spec = [s.split() for s in spec]
    order = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16, 17, 18, 19, 13, 14, 20, 21, 22,
             23, 24, 25, 26]  # fmt: skip
    by_map = {m: spec[k] for k, m in enumerate(sorted(order))}
    mol = Chem.AddHs(Chem.MolFromSmiles(smi))
    params = AllChem.ETKDGv3()
    params.randomSeed = 7
    assert AllChem.EmbedMolecule(mol, params) >= 0
    AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
    maps = [a.GetAtomMapNum() for a in mol.GetAtoms()]
    count: dict = {}
    for a in mol.GetAtoms():
        if a.GetAtomicNum() > 1:
            res, rid, nm = by_map[maps[a.GetIdx()]]
        else:
            res, rid, heavy = by_map[maps[a.GetNeighbors()[0].GetIdx()]]
            k = count[(rid, heavy)] = count.get((rid, heavy), 0) + 1
            nm = "H" if heavy == "N" and res != "LIG" else f"H{heavy}{k}"
        a.SetMonomerInfo(Chem.AtomPDBResidueInfo(nm, residueName=res, residueNumber=int(rid),
                                                 chainId="A"))  # fmt: skip
    for a in mol.GetAtoms():
        a.SetAtomMapNum(0)
    s = boonza.from_rdkit(mol, name="cys-adduct")
    s.reorder_atoms(np.argsort(s.atoms["residue"], kind="stable"))
    return s


@pytest.fixture(scope="module")
def adduct():
    return _cys_adduct()


def _terms(system, name, amap=None) -> dict:
    """{atom tuple (either direction): numeric parameters} of one table."""
    t = system.table(name)
    cols = sorted(c for c in t.params.props if t.params.prop_type(c) != "str")
    out = {}
    for atoms, pid in zip(t.atoms.tolist(), t.param_ids.tolist(), strict=True):
        if amap is not None:
            if any(a >= len(amap) for a in atoms):
                continue  # a hydrogen closing a cap
            atoms = [amap[a] for a in atoms]
        key = min(tuple(atoms), tuple(reversed(atoms)))
        out[key] = tuple(round(float(t.params[c][pid]), 5) for c in cols)
    return out


# ---- without AmberTools -----------------------------------------------------------


def test_pinned_external_elements_pick_the_template(adduct):
    ff = viparr.load_forcefield("aa.amber.ff14SB")
    cyx = ff.template("CYX")
    sg_ext = next(i for i in cyx._nbrs[cyx.names.index("SG")] if cyx.anum[i] == -1)

    def pinned(name, z):
        return viparr.Template(
            name, cyx.names, cyx.anum, cyx.charge, cyx.btype, cyx.nbtype, cyx.pset,
            cyx.bonds, cyx.impropers, external_anum={sg_ext: z}
        )  # fmt: skip

    cys = adduct.residue_atoms(2).tolist()
    for z, want in ((6, "CYC"), (16, "CYX")):  # bound to a carbon: the pinned copy wins
        both = viparr.ViparrForcefield("t", ff.rules, [*ff.templates, pinned("CYC", z)], ff.params)
        P = viparr._Parameterizer(adduct, [both], False, False, True)
        assert P._find(both, 0, cys)[0].name == want


def test_write_forcefield_round_trip(tmp_path):
    ff = viparr.load_forcefield("aa.amber.ff14SB")
    back = viparr.load_forcefield(viparr.write_forcefield(ff, tmp_path / "ff14SB"))
    assert back.rules == ff.rules
    assert [t.name for t in back.templates] == [t.name for t in ff.templates]
    for a, b in zip(ff.templates, back.templates, strict=True):
        assert (a.names, a.btype, a.nbtype, a.charge, a.bonds, a.impropers) == (
            b.names, b.btype, b.nbtype, b.charge, b.bonds, b.impropers)  # fmt: skip
    assert {k: v for k, v in back.params.items() if v} == {k: v for k, v in ff.params.items() if v}


def test_find_unmatched_groups_the_bound_residue(adduct):
    # the Cys matches CYX by graph, but it is bound to the unmatched ligand
    assert gaff.find_unmatched(adduct, ["aa.amber.ff14SB"]) == [[2, 3]]
    assert gaff.find_unmatched(adduct, []) == [list(range(6))]


def test_missing_amber_tools_is_reported(tmp_path):
    with pytest.raises(gaff.AmberToolsError, match="conda install"):
        gaff.find_amber_tools(tmp_path)


def _mapped(smi: str, spec: list[str], chain: str) -> boonza.System:
    """A molecule from a SMILES whose atom map k names atom ``spec[k - 1]``
    ("RES resid NAME"); hydrogens are named after their atom."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    by_map = {k + 1: s.split() for k, s in enumerate(spec)}
    mol = Chem.AddHs(Chem.MolFromSmiles(smi))
    params = AllChem.ETKDGv3()
    params.randomSeed = 7
    assert AllChem.EmbedMolecule(mol, params) >= 0
    maps = [a.GetAtomMapNum() for a in mol.GetAtoms()]
    count: dict = {}
    for a in mol.GetAtoms():
        if a.GetAtomicNum() > 1:
            res, rid, nm = by_map[maps[a.GetIdx()]]
        else:
            res, rid, heavy = by_map[maps[a.GetNeighbors()[0].GetIdx()]]
            k = count[(rid, heavy)] = count.get((rid, heavy), 0) + 1
            nm = "H" if heavy == "N" and res != "LIG" else f"H{heavy}{k}"
        a.SetMonomerInfo(Chem.AtomPDBResidueInfo(nm, residueName=res, residueNumber=int(rid),
                                                 chainId=chain))  # fmt: skip
    for a in mol.GetAtoms():
        a.SetAtomMapNum(0)
    s = boonza.from_rdkit(mol)
    s.reorder_atoms(np.argsort(s.atoms["residue"], kind="stable"))
    return s


@pytest.fixture(scope="module")
def mixed():
    """ACE-ALA-CYS-ALA-NME whose Cys is bound to methanethiol (residue LIG, a
    mixed disulfide), next to two ACE-CYS-NME joined by a real disulfide
    (residues 7 and 8)."""
    adduct = _mapped(
        "[CH3:1][C:2](=[O:3])[NH:4][C@@H:5]([CH3:6])[C:7](=[O:8])[NH:9][C@@H:10]([CH2:11][S:12]"
        "[S:15][CH3:16])[C:13](=[O:14])[NH:17][C@@H:18]([CH3:19])[C:20](=[O:21])[NH:22][CH3:23]",
        ["ACE 1 CH3", "ACE 1 C", "ACE 1 O", "ALA 2 N", "ALA 2 CA", "ALA 2 CB", "ALA 2 C",
         "ALA 2 O", "CYS 3 N", "CYS 3 CA", "CYS 3 CB", "CYS 3 SG", "CYS 3 C", "CYS 3 O",
         "LIG 4 S1", "LIG 4 C1", "ALA 5 N", "ALA 5 CA", "ALA 5 CB", "ALA 5 C", "ALA 5 O",
         "NME 6 N", "NME 6 CH3"], "A")  # fmt: skip
    dimer = _mapped(
        "[CH3:1][C:2](=[O:3])[NH:4][C@@H:5]([CH2:6][S:7][S:18][CH2:17][C@H:16]([NH:15][C:13]"
        "(=[O:14])[CH3:12])[C:19](=[O:20])[NH:21][CH3:22])[C:8](=[O:9])[NH:10][CH3:11]",
        ["ACE 1 CH3", "ACE 1 C", "ACE 1 O", "CYS 2 N", "CYS 2 CA", "CYS 2 CB", "CYS 2 SG",
         "CYS 2 C", "CYS 2 O", "NME 3 N", "NME 3 CH3", "ACE 4 CH3", "ACE 4 C", "ACE 4 O",
         "CYS 5 N", "CYS 5 CA", "CYS 5 CB", "CYS 5 SG", "CYS 5 C", "CYS 5 O", "NME 6 N",
         "NME 6 CH3"], "B")  # fmt: skip
    adduct.append(dimer)
    names = adduct.residues["name"].tolist()
    assert [names[r] for r in (2, 3, 7, 8)] == ["CYS", "LIG", "CYS", "CYS"]
    return adduct


def test_pinned_residue_formula_tells_ligand_sulfur_from_disulfide(mixed):
    ff = viparr.load_forcefield("aa.amber.ff14SB")
    cyx = ff.template("CYX")
    sg_ext = next(i for i in cyx._nbrs[cyx.names.index("SG")] if cyx.anum[i] == -1)
    lig = viparr._formula(mixed.atoms["anum"][mixed.residue_atoms(3)].tolist())

    def found(formulas, residue):
        t = viparr.Template("CYL", cyx.names, cyx.anum, cyx.charge, cyx.btype, cyx.nbtype,
                            cyx.pset, cyx.bonds, cyx.impropers, external_anum={sg_ext: 16},
                            external_formula=formulas)  # fmt: skip
        both = viparr.ViparrForcefield("t", ff.rules, [*ff.templates, t], ff.params)
        P = viparr._Parameterizer(mixed, [both], False, False, True)
        return P._find(both, 0, mixed.residue_atoms(residue).tolist())[0].name

    assert found({sg_ext: lig}, 2) == "CYL"  # the Cys bound to the ligand's sulfur
    assert found({sg_ext: lig}, 7) == "CYX"  # a real disulfide
    assert found({}, 7) == "CYL"  # the element alone cannot tell them apart


MSE_PEPTIDE = (
    "[CH3:1][C:2](=[O:3])[NH:4][C@@H:5]([CH3:6])[C:7](=[O:8])[NH:9][C@@H:10]([CH2:11][CH2:12]"
    "[Se:13][CH3:14])[C:15](=[O:16])[NH:17][C@@H:18]([CH3:19])[C:20](=[O:21])[NH:22][CH3:23]",
    ["ACE 1 CH3", "ACE 1 C", "ACE 1 O", "ALA 2 N", "ALA 2 CA", "ALA 2 CB", "ALA 2 C", "ALA 2 O",
     "{r} 3 N", "{r} 3 CA", "{r} 3 CB", "{r} 3 CG", "{r} 3 SE", "{r} 3 CE", "{r} 3 C", "{r} 3 O",
     "ALA 4 N", "ALA 4 CA", "ALA 4 CB", "ALA 4 C", "ALA 4 O", "NME 5 N", "NME 5 CH3"],
)  # fmt: skip


def _mse(resname="MSE"):
    """ACE-ALA-<selenomethionine>-ALA-NME, the modified residue named ``resname``."""
    smi, spec = MSE_PEPTIDE
    return _mapped(smi, [x.format(r=resname) for x in spec], "A")


def _parent_of(s, parents=None):
    """(parent template, source, heavy atoms keeping protein types) of residue 3."""
    b = gaff._Builder(s, [viparr.load_forcefield("aa.amber.ff19SB")], parents=parents)
    r = int(np.flatnonzero(s.residues["resid"] == 3)[0])
    t, _, ok, source = b._parent(r)
    heavy = sorted(int(a) for a in ok if s.atoms["anum"][a] > 1)
    return (None if t is None else t.name), source, heavy


@pytest.mark.slow
def test_parent_of_a_modified_residue():
    s = _mse()
    names = s.atoms["name"]
    t, source, heavy = _parent_of(s)
    assert (t, source) == ("MET", "known")  # from the PDB's chemical component dictionary
    assert sorted(str(names[a]) for a in heavy) == ["C", "CA", "CB", "N", "O"]  # CG is bonded to Se
    x = _mse("XSE")  # unknown: MET, LEU, GLU, ... all match only the backbone and CB
    with pytest.raises(viparr.ViparrError, match="cannot tell the parent residue of XSE3"):
        _parent_of(x)
    x.residues.add_prop("parent", str)
    x.residues["parent"] = np.array(["", "", "MET", "", ""])
    assert _parent_of(x)[:2] == ("MET", "file")
    t, source, _ = _parent_of(x, parents={"XSE": "CYS"})  # given beats the file
    assert (gaff._family(t), source) == ("CYS", "given")  # the Cys template matching most
    # atom names are not needed: the backbone is found by structure
    ren = _mse("XSE")
    r3 = np.flatnonzero(ren.atoms["residue"] == 2)
    nm = ren.atoms["name"].copy()
    nm[r3] = [f"X{k}" for k in range(len(r3))]
    ren.atoms["name"] = nm
    assert gaff.find_unmatched(ren, ["aa.amber.ff19SB"]) == [[2]]  # the neighbours stay out
    assert _parent_of(ren, parents={"XSE": "MET"}) == ("MET", "given", heavy)


def test_a_residue_named_for_an_amino_acid_names_its_own_parent():
    """A residue called ALA has told us its parent.  Guessing among every template
    instead, and then insisting the guess be unambiguous and cover the backbone and CB,
    refused an edited residue whose own name said what it was: an alanine grown a
    propyl at CB matched ARG, GLN, GLU, ILE, LEU and LYS equally well and stopped
    there.  It now hybridizes as a named parent always did -- the backbone keeping its
    ff19SB types, the new side chain GAFF2."""
    s = _mse("ALA")  # the modified residue named for a standard amino acid
    t, source, heavy = _parent_of(s)
    assert (gaff._family(t), source) == ("ALA", "its name")
    names = sorted(str(s.atoms["name"][a]) for a in heavy)
    # the backbone alone: alanine's CB is a methyl, and this one carries CG
    assert names == ["C", "CA", "N", "O"]
    # an unknown name still has to be guessed, and still refuses to guess blindly
    with pytest.raises(viparr.ViparrError, match="cannot tell the parent residue of XSE3"):
        _parent_of(_mse("XSE"))
    # a parent given by hand still wins over the name
    assert _parent_of(_mse("ALA"), parents={"ALA": "MET"})[:2] == ("MET", "given")


def test_free_molecules_and_their_hydrogens_stay_gaff2():
    free = boonza.from_smiles("NCC(=O)O", name="XGL")  # glycine, not in a chain
    free.atoms["name"] = np.array(["N", "CA", "C", "O", "OXT"]
                                  + [f"H{k}" for k in range(free.natoms - 5)])  # fmt: skip
    b = gaff._Builder(free, [viparr.load_forcefield("aa.amber.ff19SB")])
    assert b._parent(0)[0] is None
    # acetylated Lys: NZ is GAFF2, and so is the hydrogen on it
    s = _mapped(*LYS_ACETYL, "A")
    b = gaff._Builder(s, [viparr.load_forcefield("aa.amber.ff19SB")])
    r = int(np.flatnonzero(s.residues["resid"] == 3)[0])
    t, _, ok, source = b._parent(r)
    nz = next(a for a in s.residue_atoms(r).tolist() if s.atoms["name"][a] == "NZ")
    hz = [a for a in s.bonded_atoms(nz).tolist() if s.atoms["anum"][a] == 1]
    # named LYS, so LYS is its parent by its own name; the same template and the same
    # atoms as guessing among them all used to find
    assert (source, nz in ok, any(h in ok for h in hz)) == ("its name", False, False)
    assert t.name.endswith("LYS") or t.name == "LYN"


#: ACE-ALA-(N-methyl-ALA)-ALA-NME: residue 3's backbone nitrogen carries a methyl and
#: no hydrogen, which no amino-acid template matches
NME_BACKBONE = (
    "[CH3:1][C:2](=[O:3])[NH:4][C@@H:5]([CH3:6])[C:7](=[O:8])[N:9]([CH3:24])[C@@H:10]"
    "([CH3:11])[C:15](=[O:16])[NH:17][C@@H:18]([CH3:19])[C:20](=[O:21])[NH:22][CH3:23]",
    ["ACE 1 CH3", "ACE 1 C", "ACE 1 O", "ALA 2 N", "ALA 2 CA", "ALA 2 CB", "ALA 2 C", "ALA 2 O",
     "ALA 3 N", "ALA 3 CA", "ALA 3 CB", "", "", "", "ALA 3 C", "ALA 3 O",
     "ALA 4 N", "ALA 4 CA", "ALA 4 CB", "ALA 4 C", "ALA 4 O", "NME 5 N", "NME 5 CH3",
     "ALA 3 CN"],
)  # fmt: skip


def _spans_cap(b, residues) -> set[str]:
    """Names of the GAFF2 atoms of ``residues`` that a stretch, angle or dihedral of
    the capped fragment shares with a cap atom: what :meth:`_terms` refuses."""
    atoms = [a for r in residues for a in b.res_atoms[r]]
    inside, protein = set(atoms), set()
    for r in residues:
        protein |= b._keeps_types(r) or set()
    frag, f = b._capped(atoms, residues)
    ncap, n = len(frag), f.natoms
    adj: dict[int, set[int]] = {i: set() for i in range(n)}
    for i, j in zip(f.bonds["i"].tolist(), f.bonds["j"].tolist(), strict=True):
        adj[i].add(j)
        adj[j].add(i)
    gaffs = {i for i in range(ncap) if frag[i] in inside and frag[i] not in protein}
    out: set[str] = set()

    def walk(path):
        if len(path) > 4:
            return
        if len(path) > 1 and any(i >= ncap for i in path):
            out.update(str(b.names[frag[i]]) for i in path if i in gaffs)
        for nb in adj[path[-1]]:
            if nb not in path:
                walk([*path, nb])

    for start in range(n):
        walk([start])
    return out


def test_a_group_grows_so_its_cut_keeps_protein_types():
    s = _mapped(*NME_BACKBONE, "A")
    ff = viparr.load_forcefield("aa.amber.ff19SB")
    b = gaff._Builder(s, [ff])
    names = s.atoms["name"]
    r3 = int(np.flatnonzero(s.residues["resid"] == 3)[0])
    # the alkylated nitrogen gets no protein types; the rest of the backbone does
    keep = b._keeps_types(r3)
    assert sorted(str(names[a]) for a in keep if s.atoms["anum"][a] > 1) == ["C", "CA", "CB", "O"]
    # so the group takes the residue before it in as well, and the cut moves to a
    # peptide bond whose atoms both keep their protein types
    assert b.groups() == [[r3 - 1, r3]]
    assert b.grown == {r3 - 1}
    assert _spans_cap(b, [r3 - 1, r3]) == set()
    # cutting at the alkylated nitrogen is what ``_terms`` refuses
    assert _spans_cap(gaff._Builder(s, [ff]), [r3]) == {"N"}
    # a residue the host force field parameterizes gets no template of its own
    assert gaff.find_unmatched(s, [ff]) == [[r3 - 1, r3]]


@pytest.mark.slow
def test_modified_residue_records(tmp_path):
    s = _mse()
    pdb = tmp_path / "mse.pdb"
    boonza.save(s, pdb)
    pdb.write_text(
        "MODRES 1ABC MSE A    3  MET  SELENOMETHIONINE\n" + pdb.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    assert boonza.load(pdb).residues["parent"].tolist() == ["", "", "MET", "", ""]
    cif = tmp_path / "mse.cif"
    boonza.save(s, cif)
    cif.write_text(cif.read_text(encoding="utf-8").rstrip("\n") + "\nloop_\n"
                   + "".join(f"_pdbx_struct_mod_residue.{k}\n" for k in (
                       "id", "auth_asym_id", "auth_seq_id", "PDB_ins_code", "auth_comp_id",
                       "parent_comp_id"))
                   + "1 A 3 ? MSE MET\n", encoding="utf-8")  # fmt: skip
    assert boonza.load(cif).residues["parent"].tolist() == ["", "", "MET", "", ""]


# ---- with AmberTools --------------------------------------------------------------


LYS_ACETYL = (
    "[CH3:1][C:2](=[O:3])[NH:4][C@@H:5]([CH3:6])[C:7](=[O:8])[NH:9][C@@H:10]([CH2:11][CH2:12]"
    "[CH2:13][CH2:14][NH:15][C:20](=[O:21])[CH3:22])[C:16](=[O:17])[NH:18][CH3:19]",
    ["ACE 1 CH3", "ACE 1 C", "ACE 1 O", "ALA 2 N", "ALA 2 CA", "ALA 2 CB", "ALA 2 C", "ALA 2 O",
     "LYS 3 N", "LYS 3 CA", "LYS 3 CB", "LYS 3 CG", "LYS 3 CD", "LYS 3 CE", "LYS 3 NZ",
     "LYS 3 C", "LYS 3 O", "NME 5 N", "NME 5 CH3", "LIG 4 C1", "LIG 4 O1", "LIG 4 C2"],
)  # fmt: skip


@pytest.mark.slow
@needs_amber
def test_protein_extent_and_drawing(tmp_path):
    # an acetyl on Lys NZ: CG, CD and CE still look like lysine
    s = _mapped(*LYS_ACETYL, "A")
    got = {}
    for extent in ("matched", "cb"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", viparr.ViparrWarning)
            patch = gaff.gaff2_patch(s, ["aa.amber.ff19SB"], amberhome=AMBERHOME,
                                     protein_extent=extent, draw=tmp_path / extent)  # fmt: skip
        lys = next(t for t in patch.templates if t.name.endswith("_LYS"))
        got[extent] = sorted(n for n, b, z in zip(lys.names, lys.btype, lys.anum, strict=True)
                             if z > 1 and "~" in b)  # fmt: skip
        out = boonza.parameterize(s, [viparr.merge_forcefields("aa.amber.ff19SB", patch)])
        q, res = out.atoms["charge"], out.atoms["residue"]
        assert np.allclose([q[res == r].sum() for r in range(out.nresidues)], 0, atol=1e-6)
        png = tmp_path / extent / "covalent_LYS3+LIG4.png"
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert got == {"matched": ["NZ"], "cb": ["CD", "CE", "CG", "NZ"]}
    with pytest.raises(ValueError, match="protein_extent"):
        gaff.gaff2_patch(s, ["aa.amber.ff19SB"], protein_extent="all")


@pytest.mark.slow
@needs_amber
def test_sulfur_bound_ligand_leaves_disulfides_alone(mixed, tmp_path):
    host = viparr.load_forcefield("aa.amber.ff14SB")
    assert gaff.find_unmatched(mixed, [host]) == [[2, 3]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", viparr.ViparrWarning)
        patch = gaff.gaff2_patch(mixed, [host], amberhome=AMBERHOME)
    patch = viparr.load_forcefield(viparr.write_forcefield(patch, tmp_path / "p"),
                                   require_rules=False)  # fmt: skip
    cys = next(t for t in patch.templates if t.name.endswith("_CYS"))
    assert sorted(cys.external_formula.values()) == [viparr._formula([1, 1, 1, 6, 16])]
    out = boonza.parameterize(mixed, [viparr.merge_forcefields(host, patch)])
    nb = out.table("nonbonded")
    nbtype = nb.params["type"][nb.param_ids[np.argsort(nb.atoms[:, 0])]]
    sg = {int(out.atoms["residue"][a]): nbtype[a] for a in range(out.natoms)
          if out.atoms["name"][a] == "SG"}  # fmt: skip
    assert sg[2].endswith("~1")
    assert sg[7] == sg[8] == host.template("CYX").nbtype[host.template("CYX").names.index("SG")]


@pytest.mark.slow
@needs_amber
def test_free_ligand_reproduces_tleap(tmp_path):
    s = boonza.from_smiles("CC(=O)Oc1ccccc1C(=O)O", name="AIN")
    b = gaff._Builder(s, [], run=dict(amberhome=AMBERHOME), draw=tmp_path / "draw")
    patch = b.patch()
    ((frag, prmtop),) = b.runs
    assert frag == list(range(s.natoms))
    assert b.drawings == [] and not (tmp_path / "draw").exists()  # not a covalent adduct
    out = boonza.parameterize(s, [patch], constraints=False)
    assert [d for d in boonza.diff(out, prmtop, canonical=True) if d.kind not in METADATA] == []
    assert np.allclose(out.atoms["charge"], prmtop.atoms["charge"], atol=1e-6)
    assert np.allclose(out.atoms["mass"], prmtop.atoms["mass"])
    # written and read back, the patch gives the same force field
    ff = viparr.load_forcefield(viparr.write_forcefield(patch, tmp_path / "ain"))
    again = boonza.parameterize(s, [ff], constraints=False)
    assert [d for d in boonza.diff(out, again, canonical=True) if d.kind not in METADATA] == []


@pytest.mark.slow
@needs_amber
def test_covalent_cys_keeps_protein_types(adduct):
    host = viparr.load_forcefield("aa.amber.ff14SB")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", viparr.ViparrWarning)  # the Cys SG takes the correction
        b = gaff._Builder(adduct, [host], run=dict(amberhome=AMBERHOME))
        patch = b.patch()
    cys = next(t for t in patch.templates if t.name.endswith("_CYS"))
    types = dict(zip(cys.names, cys.btype, strict=False))
    assert [types[n] for n in ("N", "CA", "CB", "C", "O", "H")] == ["N", "CX", "2C", "C", "O", "H"]
    assert types["SG"] == "ss~1"
    assert sorted(cys.external_anum.values()) == [6, 6, 7]
    # protein atoms keep CYS charges; each residue has its formal charge
    parent = host.template("CYS")
    for n in ("N", "CA", "CB", "C", "O"):
        assert cys.charge[cys.names.index(n)] == parent.charge[parent.names.index(n)]
    out = boonza.parameterize(adduct, [viparr.merge_forcefields(host, patch)])
    q, res = out.atoms["charge"], out.atoms["residue"]
    assert np.allclose([q[res == r].sum() for r in range(out.nresidues)], 0, atol=1e-6)
    # every term that touches a GAFF2 atom has tleap's parameters
    ((frag, prmtop),) = b.runs
    gaff_atoms = {a for a, t in enumerate(out.table("nonbonded").params["type"][
        out.table("nonbonded").param_ids]) if "~" in t}  # fmt: skip
    a, c = boonza.canonical_forcefield(out), boonza.canonical_forcefield(prmtop)
    checked = 0
    for name in ("stretch_harm", "angle_harm", "dihedral_fourier"):
        mine, ref = _terms(a, name), _terms(c, name, frag)
        for key, val in ref.items():
            if gaff_atoms & set(key):
                assert mine[key] == val, (name, key)
                checked += 1
    assert checked > 50


@pytest.mark.slow
@needs_amber
def test_covalent_cys_keeps_cmap_and_runs():
    openmm = pytest.importorskip("openmm")
    from openmm import unit

    s = _cys_adduct()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", viparr.ViparrWarning)
        patch = gaff.gaff2_patch(s, ["aa.amber.ff19SB"], amberhome=AMBERHOME)
    out = boonza.parameterize(s, [viparr.merge_forcefields("aa.amber.ff19SB", patch)])
    cmap = out.table("torsiontorsion_cmap")
    assert sorted(out.atoms["residue"][cmap.atoms[:, 2]].tolist()) == [1, 2, 4]
    top, system, pos = boonza.to_openmm(out)
    integrator = openmm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond,
                                                 0.002 * unit.picoseconds)  # fmt: skip
    ctx = openmm.Context(system, integrator, openmm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(pos)
    openmm.LocalEnergyMinimizer.minimize(ctx, 10, 200)
    integrator.step(100)
    state = ctx.getState(getEnergy=True, getPositions=True)
    assert np.isfinite(state.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole))
    assert np.isfinite(state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)).all()


def test_gaff_parameters_by_version(tmp_path):
    parm = tmp_path / "dat" / "leap" / "parm"
    parm.mkdir(parents=True)
    title = "AMBER General Force Field for organic molecules (Version {}, {})\n"
    (parm / "gaff2.dat").write_text(
        title.format("2.11", "May 2016"), encoding="utf-8"
    )  # older AmberTools
    assert gaff.gaff_parameters(tmp_path, "2.11") == parm / "gaff2.dat"
    with pytest.raises(gaff.AmberToolsError, match="gaff2.dat is version 2.11"):
        gaff.gaff_parameters(tmp_path, "2.2")
    (parm / "gaff2.dat").write_text(
        title.format("2.2.30", "Oct 2025"), encoding="utf-8"
    )  # newer ones
    (parm / "gaff211.dat").write_text(title.format("2.11", "May 2016"), encoding="utf-8")
    assert gaff.gaff_parameters(tmp_path, "2.11") == parm / "gaff211.dat"
    assert gaff.gaff_parameters(tmp_path, "2.2") == parm / "gaff2.dat"
    (parm / "gaff211.dat").unlink()
    with pytest.raises(gaff.AmberToolsError, match="gaff2.dat is version 2.2.30"):
        gaff.gaff_parameters(tmp_path, "2.11")
    if AMBERHOME is not None:  # the installed AmberTools has 2.11 under one name or the other
        assert gaff.gaff_parameters(AMBERHOME, "2.11").name in ("gaff211.dat", "gaff2.dat")


@pytest.mark.slow
@needs_amber
def test_reference_charges_are_the_same_in_every_pose():
    """charge_geometry="reference": AM1-BCC at a conformer made from the bonds, one AM1
    calculation (no sqm optimization), so any pose of a molecule gets the same charges,
    close to AmberTools' own; a molecule is run once."""
    from rdkit.Chem import AllChem

    from boonza.chem import to_rdkit

    s = boonza.from_smiles("CC(=O)Nc1ccc(OCCN(C)C)cc1", name="LIG")
    mol = to_rdkit(s, sanitize=True, implicit_hydrogens=False)
    poses = []
    for seed in (1, 2):
        AllChem.EmbedMolecule(mol, randomSeed=seed)
        pose = s.clone()
        pose.positions = mol.GetConformer().GetPositions()
        poses.append(pose)
    assert np.abs(poses[0].positions - poses[1].positions).max() > 1.0
    gaff._REFERENCE_RUNS.clear()
    a, b = (gaff.run_gaff2(p, 0, charge_geometry="reference", amberhome=AMBERHOME) for p in poses)
    assert len(gaff._REFERENCE_RUNS) == 1  # the second pose was not run again
    np.testing.assert_array_equal(a.atoms["charge"], b.atoms["charge"])
    full = gaff.run_gaff2(poses[0], 0, amberhome=AMBERHOME)
    assert np.abs(np.asarray(a.atoms["charge"]) - np.asarray(full.atoms["charge"])).max() < 0.1
    assert sum(a.atoms["charge"]) == pytest.approx(0, abs=1e-2)  # antechamber's rounding
    with pytest.raises(ValueError, match="charge_geometry"):
        gaff.run_gaff2(s, 0, charge_geometry="crystal", amberhome=AMBERHOME)


@pytest.mark.slow
@needs_amber
def test_a_stripped_swim_probe_side_chain_is_a_gaff2_molecule():
    """``boonza backmap --probe-side-chain-only``: with its backbone gone a probe's
    side chain is no amino acid, so the protein force field has no template for it and
    it goes to GAFF2 -- which is the point, since a minimization needs parameters for
    it.  The springs that follow hold it by its side-chain beads alone, and it stays
    where the beads put it."""
    from pathlib import Path

    from boonza.sirah import backmap, bead_atoms, sirahize
    from boonza.sirah.probes import probe

    data = Path(__file__).parent / "data" / "sirah"
    aa = boonza.load(data / "1CRN_ph7.pdb")
    cg = sirahize(aa).system()
    centre = np.asarray(aa.positions).mean(axis=0)
    radius = np.linalg.norm(np.asarray(aa.positions) - centre, axis=1).max()
    for k, sequence in enumerate(("E", "R", "P", "S")):  # charged, neutral, and a ring
        p = probe(sequence).system()
        angle = 2 * np.pi * k / 4
        where = centre + np.array([np.cos(angle), np.sin(angle), 0.3]) * (radius + 5.0)
        p.positions = np.asarray(p.positions) - np.asarray(p.positions).mean(axis=0) + where
        p.chains["name"] = np.array(["LIG"] * p.nchains)
        p.residues["resid"] = np.asarray(p.residues["resid"]) + 900 + 10 * k
        cg.append(p)

    # the fragments are what the protein force field cannot place
    placed = backmap(cg, aa, minimize=False, probe_side_chains=True)
    from boonza.md.config import DEFAULT_FORCEFIELDS

    ffs = [viparr.load_forcefield(b) for b, *_ in DEFAULT_FORCEFIELDS]
    unmatched = gaff.find_unmatched(placed, ffs)
    chain = np.array([str(x).strip() for x in placed.chains["name"]])
    lig = set(np.flatnonzero(chain[np.asarray(placed.residues["chain"])] == "LIG").tolist())
    assert unmatched and {int(r) for g in unmatched for r in g} == lig

    # and GAFF2 does place them: the minimization runs and leaves them on their beads
    said = []
    out = backmap(cg, aa, minimize=True, probe_side_chains=True, log=said.append)
    assert any("GAFF2 templates" in line for line in said)
    beads, atoms = bead_atoms(cg, out)
    off = np.linalg.norm(np.asarray(out.positions)[atoms] - np.asarray(cg.positions)[beads],
                         axis=1)  # fmt: skip
    assert np.sqrt((off**2).mean()) < 0.3 and off.max() < 1.0
    # a cut probe is held by its side-chain beads, its backbone's having no atoms left
    # -- except proline's, whose N and CA are kept with the ring
    cg_res = np.asarray(cg.atoms["residue"])
    on_probes = {}
    for b in beads:
        name = str(cg.residues["name"][int(cg_res[b])]).strip()
        if name in {"E", "R", "P", "S"}:
            on_probes.setdefault(name, set()).add(str(cg.atoms["name"][b]).strip())
    for name in ("E", "R", "S"):
        assert not {"GN", "GC", "GO"} & on_probes[name], name
    assert {"GN", "GC"} <= on_probes["P"]  # proline keeps them, so they hold it too
    assert on_probes["E"] and on_probes["R"] & {"BCG", "BCZ"}


# ---- pseudopeptides: amino acids inside one ligand residue ---------------------------

#: Ac-Ala-Lys(+)-(4-fluoro-Phe)-Pro-NH-benzyl, drawn as one molecule
PSEUDOPEPTIDE = ("CC(=O)N[C@@H](C)C(=O)N[C@@H](CCCC[NH3+])C(=O)N[C@@H](Cc1ccc(F)cc1)C(=O)"
                 "N1CCC[C@H]1C(=O)NCc1ccccc1")  # fmt: skip


def _units_of(smiles: str, mode: str = "protein"):
    s = boonza.from_smiles(smiles, name="LIG")
    b = gaff._Builder(s, [viparr.load_forcefield("aa.amber.ff19SB")])
    b.pseudopeptide = mode
    return s, b._units(0)


@pytest.mark.slow
def test_amino_acids_inside_a_ligand_are_found():
    """A ligand that is part peptide is one residue, with no peptide bonds to cut at:
    its amino acids are found by their bonds.  A whole template found atom for atom is
    a residue match; under another side chain the backbone alone matches, on alanine's
    types; the acetyl on a matched N is ACE.  The rest is left to GAFF2."""
    s, units = _units_of(PSEUDOPEPTIDE)
    found = [(u["t"].name, u["match"]) for u in units]
    assert found == [("ALA", "residue"), ("LYS", "residue"), ("ALA", "backbone"),
                     ("PRO", "residue"), ("ACE", "cap")]  # fmt: skip
    anum = s.atoms["anum"]
    heavy = [sorted(int(anum[a]) for a in u["ok"] if anum[a] > 1) for u in units]
    assert heavy[0] == [6, 6, 6, 7, 8] and len(heavy[1]) == 9  # all of Ala, all of Lys
    assert heavy[2] == [6, 6, 7, 8]  # fluoro-Phe: N, CA, C, O, and no CB
    # no atom is claimed twice, and neither the fluorophenyl nor the benzylamide is
    claimed = [a for u in units for a in u["ok"]]
    assert len(claimed) == len(set(claimed))
    assert not {9} & {int(anum[a]) for a in claimed}
    assert sum(1 for a in set(range(s.natoms)) - set(claimed) if anum[a] == 7) == 1
    # off is off
    assert _units_of(PSEUDOPEPTIDE, "off")[1] == []


def test_what_is_not_an_amino_acid_stays_gaff2():
    """Bonded as the template is, or not at all: an ester is no carboxylate although
    its carbon has the same elements around it, an amine is no amide, and a ring that
    does not close on N is not proline's."""
    # zwitterionic Ala-Lys: the charged termini are templates of their own
    _, units = _units_of("[NH3+][C@@H](C)C(=O)N[C@@H](CCCC[NH3+])C(=O)[O-]")
    assert [(u["t"].name, u["match"]) for u in units] == [("NALA", "residue"),
                                                          ("CLYS", "residue")]  # fmt: skip
    # a serine methyl ester after an acetyl: N and CA are alanine's, the ester C and O
    # are not a C-terminal carboxylate's
    s, units = _units_of("CC(=O)N[C@@H](CO)C(=O)OC")
    (u,) = [u for u in units if u["match"] == "backbone"]
    assert sorted(int(s.atoms["anum"][a]) for a in u["ok"] if s.atoms["anum"][a] > 1) == [6, 7]
    # a neutral amine on CA: the nitrogen is GAFF2, the rest of the backbone the protein's
    s, units = _units_of("N[C@@H](C)C(=O)NC")
    u, cap = units  # and the N-methyl amide after it is NME
    assert (u["match"], cap["t"].name) == ("backbone", "NME")
    assert not any(s.atoms["anum"][a] == 7 for a in u["ok"])
    # nothing like an amino acid: nothing found
    assert _units_of("CCOC(=O)c1ccccc1")[1] == []
    # a disulfide inside the ligand: both halves are CYX
    _, units = _units_of("CC(=O)N[C@H]1CSSC[C@@H](C(=O)NC)NC(=O)CNC1=O")
    assert sorted(u["t"].name for u in units) == ["ACE", "CYX", "CYX", "GLY", "NME"]


@needs_amber
def test_a_peptide_given_as_one_ligand_is_the_protein_force_field():
    """Where every atom matches, nothing of GAFF2 is left: the peptide as one LIG
    residue has the energies ff19SB gives it as ACE, ALA, LYS, PRO, GLY, ASP and NME,
    term by term, CMAP included."""
    from boonza import omm

    smi = ("[CH3:1][C:2](=[O:3])[NH:4][C@@H:5]([CH3:6])[C:7](=[O:8])[NH:9][C@@H:10]([CH2:11]"
           "[CH2:12][CH2:13][CH2:14][NH3+:15])[C:16](=[O:17])[N:18]1[CH2:19][CH2:20][CH2:21]"
           "[C@H:22]1[C:23](=[O:24])[NH:25][CH2:26][C:27](=[O:28])[NH:29][C@@H:30]([CH2:31]"
           "[C:32](=[O:33])[O-:34])[C:35](=[O:36])[NH:37][CH3:38]")  # fmt: skip
    spec = ["ACE 1 CH3", "ACE 1 C", "ACE 1 O", "ALA 2 N", "ALA 2 CA", "ALA 2 CB", "ALA 2 C",
            "ALA 2 O", "LYS 3 N", "LYS 3 CA", "LYS 3 CB", "LYS 3 CG", "LYS 3 CD", "LYS 3 CE",
            "LYS 3 NZ", "LYS 3 C", "LYS 3 O", "PRO 4 N", "PRO 4 CD", "PRO 4 CG", "PRO 4 CB",
            "PRO 4 CA", "PRO 4 C", "PRO 4 O", "GLY 5 N", "GLY 5 CA", "GLY 5 C", "GLY 5 O",
            "ASP 6 N", "ASP 6 CA", "ASP 6 CB", "ASP 6 CG", "ASP 6 OD1", "ASP 6 OD2", "ASP 6 C",
            "ASP 6 O", "NME 7 N", "NME 7 CH3"]  # fmt: skip
    ff = viparr.load_forcefield("aa.amber.ff19SB")
    as_residues = viparr.parameterize(_mapped(smi, spec, "A"), [ff])
    one = _mapped(smi, [f"LIG 1 X{k}" for k in range(len(spec))], "A")
    patch = gaff.gaff2_patch(one, [ff], pseudopeptide="protein", amberhome=AMBERHOME)
    assert sorted(u["template"] for u in patch.units) == ["ACE", "ALA", "ASP", "GLY", "LYS",
                                                          "NME", "PRO"]  # fmt: skip
    as_ligand = viparr.parameterize(one, [viparr.merge_forcefields(ff, patch)])
    assert len(as_ligand.table("torsiontorsion_cmap")) == 5
    want, got = omm.openmm_energies(as_residues), omm.openmm_energies(as_ligand)
    assert set(want) == set(got)
    for term, e in want.items():
        assert got[term] == pytest.approx(e, abs=1e-4), term


@needs_amber
def test_pseudopeptide_charges_cmap_and_drawing(tmp_path):
    """The matched atoms carry the protein's types and CMAP in both modes.  "protein"
    copies its charges and spreads what is left over the GAFF2 atoms, so the molecule
    still has its formal charge; "types" keeps AM1-BCC on every atom.  The drawing is a
    PDF without a background."""
    s = boonza.from_smiles(PSEUDOPEPTIDE, name="LIG")
    ff = viparr.load_forcefield("aa.amber.ff19SB")
    made = {}
    for mode in gaff.PSEUDOPEPTIDE:
        with warnings.catch_warnings():
            warnings.simplefilter("error", viparr.ViparrWarning)  # no large charge shift
            patch = gaff.gaff2_patch(s, [ff], pseudopeptide=mode, amberhome=AMBERHOME,
                                     charge_geometry="reference", draw=tmp_path / mode)  # fmt: skip
            made[mode] = viparr.parameterize(s, [viparr.merge_forcefields(ff, patch)])
        assert patch.templates[0].total_charge == pytest.approx(1.0, abs=1e-6)
        assert bool(patch.units) == (mode != "off")
    off, protein, types = (made[m] for m in gaff.PSEUDOPEPTIDE)
    assert "torsiontorsion_cmap" not in off.table_names
    for out in (protein, types):  # Ala, Lys, fluoro-Phe (alanine's map) and Pro
        assert len(out.table("torsiontorsion_cmap")) == 4
    # the same atoms and bonds, so the same number of terms whichever force field has them
    for table in ("stretch_harm", "angle_harm"):
        assert len(protein.table(table)) == len(off.table(table))
    alanine_n = int(np.flatnonzero(s.atoms["anum"] == 7)[0])
    assert protein.atoms["charge"][alanine_n] == pytest.approx(-0.4157)  # ff19SB's amide N
    np.testing.assert_allclose(types.atoms["charge"], off.atoms["charge"], atol=1e-6)
    assert not np.allclose(protein.atoms["charge"], off.atoms["charge"], atol=1e-3)
    # the drawing: vector, one page, and no rectangle painted behind the molecule
    assert not list((tmp_path / "off").glob("*.pdf"))
    (pdf,) = (tmp_path / "protein").glob("pseudopeptide_*.pdf")
    data = pdf.read_bytes()
    assert data.startswith(b"%PDF-") and data.rstrip().endswith(b"%%EOF")
    assert any("Pseudopeptide drawn in" in line for line in gaff.describe_units(patch))
    with pytest.raises(ValueError, match="pseudopeptide"):
        gaff.gaff2_patch(s, [ff], pseudopeptide="on")


@needs_amber
def test_gaff2_atoms_split_where_protein_types_are_coarser():
    """GAFF 2.2 tells the amide N of proline (n) from alanine's (ns) and ff19SB calls
    both N, so one acyl carbon type bonded to each would need two parameters under one
    name: that was "conflicting GAFF2 parameters".  One of the two carbons now takes a
    type of its own."""
    try:
        gaff.gaff_parameters(AMBERHOME, "2.2")
    except gaff.AmberToolsError:
        pytest.skip("this AmberTools has no GAFF 2.2")
    s = boonza.from_smiles("CC(C)(C)C(=O)N1CCC[C@H]1C(=O)NCCNC(=O)[C@H](C)NC(=O)C(C)(C)C",
                           name="LIG")  # fmt: skip
    ff = viparr.load_forcefield("aa.amber.ff19SB")
    patch = gaff.gaff2_patch(s, [ff], pseudopeptide="protein", gaff="2.2", amberhome=AMBERHOME)
    own = {t for t in patch.templates[0].btype if ":" in t}
    assert len(own) == 1 and own.pop().startswith("c~1:")
    out = viparr.parameterize(s, [viparr.merge_forcefields(ff, patch)])
    assert len(out.table("torsiontorsion_cmap")) == 2


@pytest.mark.slow
def test_a_peptide_sized_smiles_embeds_with_its_chirality():
    """from_smiles builds a pseudopeptide too large for ETKDG's own start (it used to
    stop at "could not embed"), and each CA has the handedness the SMILES gives it:
    that is what picks the L or the mirrored CMAP."""
    unit = "N[C@@H](Cc1ccc(F)cc1)C(=O)N[C@H](C)C(=O)N[C@@H](CCCC[NH3+])C(=O)N[C@H](CC(=O)[O-])C(=O)"
    s = boonza.from_smiles("CC(=O)" + unit * 4 + "NCc1ccccc1", name="LIG", optimize=False)
    assert s.natoms == 278
    b = gaff._Builder(s, [viparr.load_forcefield("aa.amber.ff19SB")])
    b.pseudopeptide = "protein"
    units = [u for u in b._units(0) if u["bb"] is not None]
    assert [u["t"].name for u in units] == ["ALA", "ALA", "LYS", "ASP"] * 4
    handed = [b.P._is_d(u["bb"]["N"], u["bb"]["CA"], u["bb"]["C"]) for u in units]
    assert handed == [False, True, False, True] * 4  # L, D, L, D as written


@needs_amber
def test_a_pseudopeptide_pair_makes_a_hybrid_exact_at_its_ends():
    """boonza fep between two ligands that carry the protein's CMAP on their own
    backbones: Ala -> fluoro-Phe at one position.  Each end of the hybrid is that
    ligand as parameterized alone, plus the other's dummies."""
    import test_fep_hybrid as H

    from boonza.chem import to_rdkit
    from boonza.fep import hybrid, mapping

    smiles = ("CC(=O)N[C@@H](C)C(=O)N[C@@H](C)C(=O)NCc1ccccc1",
              "CC(=O)N[C@@H](C)C(=O)N[C@@H](Cc1ccc(F)cc1)C(=O)NCc1ccccc1")  # fmt: skip
    ligs = [boonza.from_smiles(s, name=n) for s, n in zip(smiles, ("ALG", "BLG"), strict=True)]
    both = ligs[0].copy()
    far = ligs[1].copy()
    far.positions = far.positions + [40.0, 0.0, 0.0]
    both.append(far)
    ff = viparr.load_forcefield("aa.amber.ff19SB")
    patch = gaff.gaff2_patch(both, [ff], pseudopeptide="protein", charge_geometry="reference",
                             amberhome=AMBERHOME)  # fmt: skip
    ff = viparr.merge_forcefields(ff, patch)
    made = [viparr.parameterize(s, [ff]) for s in ligs]
    assert [len(p.table("torsiontorsion_cmap")) for p in made] == [2, 2]
    sa, sb = (boonza.to_openmm(p, nonbonded_method="NoCutoff", constraints=False,
                               dispersion_correction=False)[1] for p in made)  # fmt: skip
    ra, rb = (to_rdkit(s, implicit_hydrogens=False) for s in ligs)
    core = mapping.map_graph(ra, rb)
    h = hybrid.build(sa, sb, np.asarray(ligs[0].positions) / 10.0,
                     mapping.fit_on_core(ra, rb, core) / 10.0, core, {})  # fmt: skip
    unique_new = [k for k in range(made[1].natoms) if h.new_to_hybrid[k] >= made[0].natoms]
    # at least the fluorophenyl for one hydrogen; how much more of the two is left out
    # of the core follows from how alike the two conformers are, and the ends are exact
    # whatever the mapping
    assert len(unique_new) >= 11 and len(h.unique_old) >= 1 and len(core) >= 10
    x_old, x_new = h.positions[h.old_to_hybrid], h.positions[h.new_to_hybrid]
    e_old = H._energy(sa, x_old)[1] + H._valence(sb, unique_new, x_new)
    e_new = H._energy(sb, x_new)[1] + H._valence(sa, h.unique_old, x_old)
    assert H._hybrid_energy(h, 0.0) == pytest.approx(e_old, rel=1e-6, abs=1e-3)
    assert H._hybrid_energy(h, 1.0) == pytest.approx(e_new, rel=1e-6, abs=1e-3)
