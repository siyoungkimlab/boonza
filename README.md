# boonza

boonza reads, edits and writes molecular systems so that people and AI models
can reason about the spatial relationships between atoms and molecules. For
AI in particular it is a bridge between three views of the same molecule:

- **1-D text**: file formats, sequences, the atom selection language, SMILES
  through RDKit;
- **2-D graph**: atoms and bonds, residues, chains and molecules, rings,
  symmetry-equivalent atoms;
- **3-D positions that obey the rules of physics**: coordinates, periodic
  boxes, force-field parameters and energies.

Moving between these views, and keeping them consistent, is what the library
is for.

*The name: **B**iomolecular **O**bjects & **O**perations, **N**umba-accelerated,
**Z**ero-copy **A**rrays.*

It follows the msys data model (structure plus full force-field tables)
without requiring msys, and adds trajectory analysis, superposition,
sequence alignment and RDKit/OpenMM bridges on top. Everything is NumPy plus
numba.

## Documentation

- [Getting started and guide](docs/index.md)
- [Examples](docs/examples.md): 21 runnable scripts in [`examples/`](examples),
  shown with their real output
- [API reference](docs/reference.md), generated from the code
- [Verification and benchmarks](docs/verification.md)

Regenerate the generated pages with `python docs/gen_reference.py` and
`python docs/gen_examples.py`.

## Status

Implemented:

- Columnar core: atoms, bonds, residues, chains, cts, with user-defined columns
- Force-field tables in the msys model: term tables, shared param tables,
  nonbonded overrides, exclusions, auxiliary tables, `nonbonded_info`
- Editing: add atoms/residues/chains/bonds (singly or vectorized), delete,
  reorder, clone subsets, append systems, copy-on-write param edits
- Fragments (molecules) from the bond graph; atom → residue → chain → ct / fragment
- DMS read/write (plain, `.gz`, `.bz2`), checked against msys
- MAE/CMS read/write with the full `ffio_ff` force field (plain or compressed),
  checked against msys; alchemical files are not supported yet
- msys/VMD atom selection language (`s.select("protein and within 5 of resname LIG")`),
  checked against msys's own selection test suite; residue typing (protein,
  nucleic, water, lipid, backbone, sidechain) as in msys

- PDB read/write (multi-model, TER-aware, hybrid serials), matching msys,
  including its geometric bond guessing (`s.guess_bonds(periodic=...)`), plus
  SSBOND, LINK and CONECT records (with bond orders; mmCIF `_struct_conn` too);
  written as one model, with
  CONECT records where re-guessing would get bonds wrong, so bonds round-trip
- SDF/MOL V2000 read/write with data fields, charges, isotopes and stereo
  flags, matching msys
- GRO read/write (first frame; nm → Å), matching MDAnalysis
- Topologies: Amber prmtop (full force field as msys converts it, with
  inpcrd/rst7 coordinates), CHARMM/NAMD PSF (structure, types, charges,
  bonds) and GROMACS .top (preprocessed, molecules repeated, force field
  for the common function types), checked against msys, MDAnalysis and
  OpenMM
- PDBx/mmCIF read/write (`_atom_site`, models, cell, space group), matching
  gemmi; chain = `auth_asym_id`, segid = `label_asym_id`
- Cell-list neighbor search: `boonza.spatial.pairs_within(pos, r, cell)`
- Trajectories: `boonza.open_trajectory(path, system)` gives lazy, random-access
  frames (`traj[i]`, `traj[::10]`, `traj.chunks(500, atoms="protein")`);
  `boonza.load("system.dms", "run1.xtc", "run2.xtc")` reads several files as
  one, in order, as `system.trajectory`.
  DCD is read natively via memory mapping (CHARMM/NAMD/X-PLOR, fixed atoms,
  both byte orders); XTC and TRR are read and written natively too (a numba
  port of GROMACS's xdrfile compression, byte-identical to GROMACS);
  Amber NetCDF and Desmond DTR/STK are read natively.  Writers (DCD, XTC,
  TRR, Amber NetCDF): `boonza.open_writer(path, natoms)`.  Checked against
  MDAnalysis (DCD, XTC, TRR, NetCDF) and msys (DTR, STK).

- Periodic geometry (`boonza.pbc`): exact minimum image for orthorhombic and
  triclinic cells; parallel distance matrices, condensed self-distances,
  capped (cutoff) pair searches, bond/angle/dihedral values.  Checked against
  MDAnalysis.
- Glue (`boonza.Glue`): make molecules whole, keep glued groups on their
  jointly closest images, wrap around a center, fit onto a reference, per frame
  or over a trajectory.  A triclinic-capable port of msys pfx and viswizard's
  glue, checked against msys.
- Superposition:
  - `boonza.matchmaker(mobile, reference)`: a port of UCSF ChimeraX
    matchmaker. It uses BLOSUM-62 plus secondary structure from a port of
    ChimeraX's DSSP (`boonza.chimerax_ss`), gap penalties that depend on
    secondary structure, ChimeraX's pruning, and best-scoring chain pairing.
    It reproduces ChimeraX's alignments, pairs, RMSDs and transforms on
    close and remote homologs.
  - `boonza.cealign(mobile, reference)`: structure-only CE alignment
    (PyMOL cealign / Biopython), for homologs with little sequence identity.
    It matches Biopython's CEAligner.
  - `boonza.superpose`: plain Kabsch fits pairing atoms by order (or a simple
    identity-based sequence match), with pruning.

- Secondary structure (`boonza.dssp`): a port of mdtraj's DSSP 2.2, matching
  mdtraj code for code (full and simplified alphabets); backbone phi/psi/omega
  (`boonza.backbone_dihedrals`, per residue and frame, NaN at chain breaks),
  matching mdtraj; SDF V3000 read/write.
- viparr force fields (`boonza.parameterize`, `load_forcefield`,
  `merge_forcefields`, `boonza parameterize`): the ~70 force fields of
  viparr-ffpublic, bundled (Amber, CHARMM, DES-Amber, lipids, nucleic acids, ions,
  waters) applied as viparr applies them: templates matched by bond graph,
  the first listed force field wins for each molecule, `-m`/`-a` patches.
  Identical to viparr term by term on 11 systems; D residues get mirrored
  CMAP grids.
- OpenMM XML force fields (`boonza.parameterize_openmm`, `boonza parameterize
  -x`): amber14/amber19/CHARMM36 and water XML files applied natively, identical
  term by term to OpenMM's `createSystem` (patches, disulfides, virtual sites,
  NBFIX, CHARMM script impropers).  `boonza.diff(a, b, canonical=True)`
  compares force fields made by different programs, e.g. viparr vs OpenMM.
- Ligands, non-standard residues and covalent adducts (`boonza.gaff2_patch`,
  `boonza parameterize --gaff2`): GAFF2 types and AM1-BCC charges from
  AmberTools (no OpenFF), as a viparr patch merged onto an Amber protein force
  field. Protein atoms keep the protein's types, charges and CMAP as far as
  they match the parent residue; each residue gets its formal charge. A free
  ligand reproduces tleap's prmtop term for term. Free ligands can take
  OpenFF Sage (`boonza.openff_patch`, `--ligandff openff-2.2.1`) or MMFF94
  with RDKit alone (`boonza.mmff_patch`, `--ligandff mmff94`: every MMFF94
  term inside the ligand, equal to RDKit's energy; how it meets the protein
  and water is boonza's own rule).
- Simulations (`boonza md`, replacing ommflow with its options and files):
  viparr force fields (ff19SB with phosphorylated residues, TIP3P and Amber
  ions by default) plus GAFF2 ligands, solvation and msys-style ions,
  minimization, NVT and NPT equilibration, and production with checkpoints
  that resumes toward an absolute target; hydrogen mass repartitioning,
  backbone restraints, stopping when a binder leaves its pocket, and a
  wall-time breakdown.
- Ligand swimming (`boonza swim`): a ligand library (SDF, or DMS with or
  without a force field) split into many `boonza md` simulations of a few
  ligand types each, similar ligands dealt apart deterministically (Morgan
  fingerprints), copies placed at random around the protein; each ligand
  parameterized once (its own force field, the protein force field for
  peptides, else GAFF2 in parallel).
- RDKit bridge (`boonza.to_rdkit`, `from_rdkit`, `fragments_to_rdkit`,
  `sel.to_rdkit()`): atom indices, names and residue info are carried both ways;
  `assign_bond_orders` perceives bond orders and charges for ligands read
  from PDB/GRO/CIF; `smarts` selections work through RDKit.
- OpenMM bridge (`boonza.to_openmm`, `from_openmm`, `openmm_energies`):
  harmonic bonds/angles, trig dihedrals, impropers, 1-4 pairs, exclusions,
  Lorentz-Berthelot or geometric combining with NBFIX overrides, constraints
  (including rigid water), virtual sites, position restraints and CMAP.  On an
  Amber system converted by msys, energies match OpenMM's own prmtop reader.
  `from_openmm` also reads the custom forces CHARMM and GROMACS setups use
  (impropers, tabulated NBFIX Lennard-Jones, 1-4 Lennard-Jones bonds,
  Ryckaert-Bellemans torsions, geometric Lennard-Jones, restraints) and CHARMM
  lone pairs (as `virtual_fdat3`), identified by evaluating them rather than
  parsing their text; it also accepts a Topology alone.  Checked on OpenMM's
  `charmm36.xml` and on CHARMM-GUI PSF systems (CHARMM36m protein with NBFIX,
  CGenFF ligand with lone pairs).
- Force-field reports (`boonza.describe(s, "resname LIG")`, `sel.describe()`):
  charges and LJ types per atom; per pair the combined sigma/epsilon, NBFIX,
  exclusions and 1-4 scale factors; every bonded term with atom labels.

- Analysis (`boonza.analysis`):
  - `rmsd_trajectory` and `rmsf` match MDAnalysis RMSD and RMSF.
  - `radius_of_gyration` is mass-weighted like MDAnalysis, or unweighted like
    mdtraj with `weights=None`.
  - `rdf` matches MDAnalysis InterRDF, including normalization and exclusion
    blocks.
  - `residue_contacts` matches mdtraj compute_contacts.
  - `sasa` is mdtraj's Shrake-Rupley with the same sphere points and radii.
  - GRO files now get element masses the way MDAnalysis guesses them.
- Hydrogen bonds, per frame and periodic (triclinic too):
  - `boonza.hbonds(s, frames, between=[...])` uses MDAnalysis
    HydrogenBondAnalysis criteria and matches it frame by frame.
  - `boonza.baker_hubbard` and `boonza.wernet_nilsson` use mdtraj's criteria
    and match mdtraj.
- Exclusions (`boonza.update_exclusions(s, separation=3, pair_scales=None)`):
  exclusions regenerated from the bonds, virtual sites excluded like their
  host atom, and optionally scaled 1-4 pair terms; regenerating the Amber
  test system's tables reproduces msys's prmtop conversion.
- Identical molecules (`boonza.distinct_fragments`, `s.distinct_fragments()`):
  groups of isomorphic molecules exactly as msys FindDistinctFragments.
  Grouping is vectorized and exact, with an isomorphism fallback. On 1.05 M
  atoms (333k molecules):

  | step | boonza | msys |
  |------|-------:|-----:|
  | finding molecules (`fragids`) | 0.004 s | 0.84 s |
  | grouping identical molecules | 0.31 s | 1.85 s |

  Reproduce with `python benchmarks/bench_fragments.py`.
- Sequence alignment (`boonza.align_sequences(a, b)`, `boonza.sequence(s, chain)`,
  `boonza.identity_matrix(seqs)`): global, free-end-gap or local alignment
  with BLOSUM-62 and affine gaps. It reports EMBOSS-style identity,
  similarity and gap fractions. Scores match Biopython's PairwiseAligner.
- From 3D back to text: `boonza.summarize(s, focus=...)` states the
  composition, sequences, secondary structure, ligand sites (neighbors,
  bonds, polar contacts, burial), chain interfaces and clashes as text or
  JSON, for people and language models (`boonza summarize`)
- From text to 3D: `boonza.from_smiles` (RDKit embedding, MMFF) and
  `boonza.peptide` (a sequence in a helix, sheet or any phi/psi), also as
  `boonza build`
- Building systems: `boonza.solvate`, `boonza.neutralize` and
  `boonza.repartition_hydrogen_masses` follow msys's dms-solvate,
  dms-neutralize and dms-hmr and give the same systems (TIP3P box included)
- Symmetry-corrected ligand RMSD (`boonza.ligand_rmsd`, `boonza.symmetry_rmsd`,
  `boonza rmsd`): fit the proteins, move the ligand with them, then take the
  smallest RMSD over element- and bond-preserving atom mappings (exact
  branch and bound). Matches networkx enumeration and RDKit CalcRMS/GetBestRMS.
  Works per frame over trajectories (each frame fitted on its own).
  `boonza.drmsd` / `boonza drmsd`: pocket-ligand distance RMSD with the same
  symmetry matching, no fitting; matches the MDAnalysis `distance_array` recipe.
- MM/GBSA binding energies (`boonza.gbsa`, `boonza gbsa`): single-trajectory
  MM/GBSA over the frames of a `boonza md` run, or of one structure, with
  OpenMM's Amber GB models (GBn2 by default) and Amber's radii read off the
  elements and bonds, so a GAFF2 ligand is treated as the protein is; the
  nonpolar term from the buried solvent-accessible surface. For ranking poses
  of one ligand in one protein; the GB force matches OpenMM's own two
  implementations.
- Rings (`boonza.sssr`, `ring_systems`): msys's smallest set of smallest
  rings, or all relevant rings, with ring and atom order matching msys.
- Validation (`boonza.validate(s, strict=True)`, `boonza.find_knots`):
  - msys dms-validate checks: nonbonded coverage, bonds threaded through
    small rings (across periodic boundaries too), cell volume, massless
    atoms, virtual sites.
  - Force-field consistency: every bond has a stretch or constraint term, and
    every molecule has a whole-number net charge (virtual sites count with
    their host atom).
  - Strict checks: constrained hydrogens, sub-1 Å contacts, consistent masses,
    exclusions within three bonds and none beyond, bonded terms connecting
    bonded atoms (Urey-Bradley and Amber-style impropers are allowed), one
    water per residue.

- Diff (`boonza.diff(a, b, atom_map=None)`): atoms, residues, bonds, cell and
  every force-field table compared as sets of terms keyed by canonical atom
  order (as msys dms-diff-ff), so term order and parameter sharing do not
  matter.
- Command line: `boonza info | convert | select | validate | knots | diff |
  describe | dssp | phipsi | kinase | rmsd | drmsd | triage | modes | gbsa` (see
  `boonza --help`).

Planned: alchemical DMS.

## Install

`install.sh` makes a conda environment with everything boonza uses,
AmberTools for GAFF2 ligands included, and installs boonza into it:

```bash
bash install.sh                            # conda environment "boonza"
bash install.sh --cuda 12.6                # OpenMM for GPU nodes whose driver supports CUDA 12.6
bash install.sh --cuda none --openmm 8.2   # OpenMM 8.2 without CUDA: CPU and OpenCL
bash install.sh --dev                      # + pytest, ruff and MDAnalysis, for the tests
bash install.sh --openff                   # + OpenFF ligand force fields and NAGL charges (optional)
conda activate boonza
```

On a cluster, give `--cuda` the CUDA release the GPU nodes' driver supports
(`CUDA Version` in `nvidia-smi` on one of them). Without it, conda picks one
from the machine running the installer, and GPU nodes with an older driver
then fail with `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`. boonza needs NumPy 2,
and conda-forge builds OpenMM for CUDA before 12.6 against NumPy 1 only, so
with an older driver use `--cuda none` and run on the OpenCL platform
(`boonza md ... --platform OpenCL`). `--dry-run` shows what would be
installed, and `bash install.sh --help` lists the options.

By hand, the installer does this:

```bash
conda env create -f environment.yml   # Python 3.12, NumPy, numba, RDKit, OpenMM, AmberTools, ...
conda activate boonza
pip install -e . --no-deps            # boonza itself; conda has the dependencies
```

With pip alone (`pip install -e .`) you get NumPy, numba, RDKit, OpenMM,
pandas and networkx, but not AmberTools: it is not on PyPI. Add it to any
environment with `conda install -c conda-forge ambertools`; boonza finds it
through `$AMBERHOME` or the `antechamber` on your `PATH`.

AmberTools is only needed where something has to be parameterized with
GAFF2 ([Ligands](docs/guide/ligands.md)):

| | AmberTools |
|---|---|
| protein, water, ions, and modified residues the force fields match | not needed |
| `boonza swim` with peptide ligands, or with a library of parameterized DMS files | not needed |
| small-molecule ligands and covalent adducts (`boonza md`, `boonza parameterize --gaff2`, `boonza swim`) | needed |

## Example

```python
import boonza

s = boonza.load("system.dms")
atom = s.atom(0)
atom.residue.chain.name, atom.fragment.ids        # hierarchy and molecule
s.atoms["name"][:10]                               # columns are numpy arrays
s.atoms["buried"] = s.atoms["charge"] < 0          # new column

stretch = s.table("stretch_harm")
term = stretch[0]
term["r0"], term["fc"], term.atoms

amap = s.delete_atoms(s.select(s.atoms["anum"] == 1))   # old -> new indices
ligand = s.clone(s.fragment_atoms(s.fragids[-1]))
boonza.save(ligand, "ligand.dms")
```

```python
print(s.describe("resname LIG and name C1 C2"))      # charges, LJ, pairs, terms
mol = s.select("resname LIG").to_rdkit()
topology, omm_system, positions = boonza.to_openmm(s, nonbonded_method="PME")
```

Indices are always `0..N-1`.  Deleting or reordering atoms renumbers them;
handles created earlier raise `StaleHandleError` rather than pointing at
the wrong atom.

## Tests

```bash
pytest         # the fast tests: under a minute
pytest --slow  # every test, with those that build or run whole systems
```

A test that builds or runs a whole system, or takes more than a second, is marked
`@pytest.mark.slow`, and runs only when `--slow` asks for it.

Tests compare against msys when it is available.  By default they run
`/opt/homebrew/bin/python3.10` with the msys build in `~/msys/build` and read
msys test files from `~/msys/tests/files`; override with
`BOONZA_MSYS_PYTHON`, `BOONZA_MSYS_BUILD` and `BOONZA_MSYS_FILES`.  Without
msys those tests are skipped.

## Benchmarks

```bash
python benchmarks/bench_dms.py --copies 40
```

Tiles a parameterized DMS into a large system and times boonza against msys.
On `3.dms` × 40 (1.05 M atoms, 4.0 M force-field terms, Apple Silicon):

| step | boonza | msys |
|------|-------:|-----:|
| load | 0.96 s | 1.05 s |
| save | 3.8 s  | 2.1 s  |

Large tables are decoded straight from the SQLite file bytes by a numba
scanner (`boonza/io/_sqlite_scan.py`); small tables, and anything the
scanner does not handle, go through Python's `sqlite3`.  Saving still uses
`sqlite3`.

## License

boonza is released under the [MIT License](LICENSE), except three modules
that port LGPL-2.1 code and stay under the [GNU LGPL 2.1](LICENSES/LGPL-2.1.txt):
`secondary.py` (DSSP from MDTraj, Kabsch-Sander from UCSF ChimeraX),
`matchmaker.py` (from ChimeraX) and `shrake_rupley.py` (SASA from MDTraj).
The code boonza ports from other projects, and the data it bundles, are
listed with their notices in [NOTICE](NOTICE).
