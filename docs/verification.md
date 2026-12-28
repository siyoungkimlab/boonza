# Verification and benchmarks

Every feature that reimplements an established tool is tested against that
tool, running the real program where possible. The test suite has 463 tests.

| Feature | Reference | How it is compared |
|---|---|---|
| DMS, MAE read/write; clone, append | msys | full canonical dump of structure and every table |
| OpenMM XML force fields (`parameterize_openmm`) | OpenMM `ForceField.createSystem` (via `from_openmm`) | every table term by term: amber14, amber19 (residue CMAPs, lipid21 1-4 script) and CHARMM36 2024 (patches, disulfides, script impropers, NBFIX, Urey-Bradley) on 1TEN and lysozyme; TIP4P-Ew and OPC water with ions and virtual sites; H-bond constraints and rigid water |
| viparr force fields (`parameterize`, `merge_forcefields`) | viparr (built against msys) | every table term by term on 11 systems: CHARMM36m (solvated), ff14SB, ff19SB, ff99SB-ILDN, DES-Amber, lipid + ion NBFIX, TIP4P-Ew, TIP5P, a `-m` merge, first-match priority; energies of ff19SB and c36m against OpenMM's `amber19-all.xml` and `charmm36_2024.xml` |
| GAFF2 templates (`gaff2_patch`) | AmberTools tleap prmtop; openmmforcefields `GAFFTemplateGenerator` (`gaff-2.11`) | a free ligand term by term against tleap's prmtop, before and after writing the patch; aspirin against openmmforcefields (the same charges and terms, one improper listed in another order); a Cys-acrylamide adduct: ff14SB types and charges kept on the Cys backbone, every GAFF2 term equal to tleap's, integer residue charges, ff19SB CMAP kept, stable MD; a covalent drug on a protein cysteine with ff19SB: the cysteine keeps its ff19SB types and CMAP, integer residue charges, stable MD |
| selection language | msys | msys's own selection test suite plus extra selections |
| PDB, SDF read/write, bond guessing | msys | canonical dump |
| mmCIF | gemmi | atom records, models, cell |
| GRO | MDAnalysis | atoms and coordinates |
| DCD, XTC, TRR, Amber NetCDF | MDAnalysis | frames, boxes, times; XTC and TRR frames decoded bit for bit, and files written byte-identical to GROMACS's xdrfile (as compiled in MDAnalysis); MDAnalysis and SciPy read the files boonza writes |
| Amber prmtop, inpcrd/rst7 | msys `LoadPrmTop`; OpenMM `AmberPrmtopFile` | every table, positions, velocities and cell on msys's test system and five more prmtops (CMAP included); energies |
| PSF | MDAnalysis `PSFParser`; OpenMM `CharmmPsfFile` | atoms, types, charges, masses, residues, segments, bonds on nine PSF variants |
| GROMACS topology | OpenMM `GromacsTopFile`; MDAnalysis `ITPParser` | energies of an Amber-style topology (and against its Amber original); GROMOS structure |
| Martini 3 (GROMACS topology, `to_openmm` reaction field and shifted LJ) | GROMACS 2024.6 `mdrun -rerun` | a martinize2 protein (1TEN, 198 beads, elastic network, restricted bending, `virtual_sitesn`): each energy term within 1e-5 of GROMACS and the potential within 3e-3 kJ/mol of 2781.18; forces to a median relative 5e-6; two charges at four distances with infinite and finite `epsilon_rf` |
| Martini 3 proteins (`martinize`) | martinize2 (vermouth 0.15.1) | every bead (type, charge, mass, position to 0.001 Å) and every term, `#ifdef` blocks included, with and without the elastic network, on 15 proteins: helices, sheets, disulfides within and between chains, multi-chain complexes, chain breaks, polar and full hydrogen sets; three deliberate differences ([Martini](guide/martini.md#where-boonza-differs-from-martinize2)); stored references for 4 of them. A martinized hemoglobin αβ dimer in OpenMM against GROMACS 2024.6 on martinize2's topology: potential 4853.058 against 4853.056 kJ/mol |
| Martini water, ions and other molecules (`martini.solvate`, `virtual_sites3`) | GROMACS 2024.6 | boonza's water box: density 987.3 kg/m³ in OpenMM against 987.7 ± 0.4 in GROMACS (1 bar, 300 K); a martinized hemoglobin αβ dimer in water with ions: potential −43012.50 against −43012.52 kJ/mol; 30 Martini 3 cholesterols in water (out-of-plane virtual sites on constraint triangles): every term, potential −20948.03 against −20948.03 kJ/mol, and NPT density 1007.8 ± 1.4 against 1008.7 ± 0.2 kg/m³; virtual sites of types 2, 3 and 3out as GROMACS builds them; constraints held to 10⁻⁶ in 20 fs MD |
| Martini 2 (the files boonza carries, and what boonza builds with them) | GROMACS 2024.6 `mdrun -rerun` | a DPPC bilayer boonza built and solvated as Martini 2 (128 lipids, 1177 waters, 26 ions, 2739 beads), minimized by GROMACS and made whole: bond 747.725, G96 angle 571.457, LJ −67642.2, Coulomb −960.358, potential −67283.37 against −67283.4 kJ/mol — which is what pins the Martini 2 water and ions (P4, Qd, Qa). And a bilayer of 128 DPPC (1536 beads) read from a `martini_v2.2.itp` + `martini_v2.0_lipids_all_201506.itp` topology: bond 421.644, G96 angle 435.416, LJ −28536.0 and Coulomb (the three reaction-field tables summed) −1081.11, potential −28760.11 against GROMACS's −28760.1 kJ/mol |
| Martini membranes (`martini.bilayer`, semi-isotropic NPT) | GROMACS 2024.6; insane | energies term by term on the Martini 3 tutorial's DPPC/DOPC/cholesterol bilayer (33k beads, insane-built, after GROMACS equilibration: potential −707149.6 against −707148.8 kJ/mol), on a boonza-built POPC/cholesterol bilayer and on the β2 adrenergic receptor (martinize2's topology, term for term) in a boonza-built membrane. Area per lipid and PO4–PO4 thickness, OpenMM (MonteCarloMembraneBarostat) against GROMACS (c-rescale), 10 ns averages: tutorial bilayer 55.54 ± 0.14 against 55.12 ± 0.11 Å² and 40.65 ± 0.10 against 40.80 ± 0.06 Å; POPC/cholesterol 52.94 ± 0.11 against 53.23 ± 0.24 Å² and 40.48 against 40.39 Å; the receptor's membrane 58.71 against 58.08 Å² and 39.41 against 39.57 Å, backbone RMSD 2.7 against 2.4 Å. boonza's build of the tutorial's composition against insane's, both in OpenMM: 55.59 ± 0.07 against 55.54 ± 0.14 Å², 40.57 against 40.65 Å |
| solvate, neutralize, hydrogen mass repartitioning | msys `dms-solvate`, `dms-neutralize`, `dms-hmr` | the whole system, compared with `boonza.diff`; ions with 0 and 0.15 M salt |
| Desmond DTR, STK | msys molfile | frames, boxes, times; DTRs written by msys (single and double precision, several frames per file), later runs replacing earlier ones in an STK |
| PDB SSBOND/LINK and mmCIF `_struct_conn` bonds | gemmi | bond lists on 4 structures; PDB and mmCIF files of each give the same bonds |
| periodic distances | MDAnalysis | distance matrices, capped pairs |
| Glue / wrapping | msys `Wrapper` | wrapped positions |
| DSSP, phi/psi/omega | mdtraj | codes and angles on 10 PDB files |
| rings (SSSR) | msys | rings and atom order |
| knots | msys `dms-find-knot` | knot lists |
| identical molecules | msys `FindDistinctFragments` | groups |
| OpenMM translation | OpenMM | energies per force group (Amber prmtop, CHARMM36, CHARMM-GUI PSF, GROMACS-style forces, CMAP, impropers, restraints) |
| MM/GBSA (`gbsa`, `gb_force`) | OpenMM's two GB implementations: `GBSAOBCForce` (OBC2, in C++, mbondi2 radii by element) and the `implicit/gbn2.xml` force field (GBn2, radii per atom type) | the GB energy of an Amber14 1TEN to 1e-5, with and without 0.15 M salt; Amber's Debye conversion; the pieces' bonded terms cancel to 1e-6, a ligand 80 Å away binds nothing, and a ligand one box over scores as the one beside the protein |
| matchmaker, `chimerax_ss` | UCSF ChimeraX (headless) | alignment, pairs, pruning, RMSDs, transform on 5 structure pairs |
| cealign | Biopython `CEAligner` | RMSD and transform |
| sequence alignment | Biopython `PairwiseAligner` | optimal scores, global, local and free end gaps |
| hydrogen bonds | MDAnalysis `HydrogenBondAnalysis`; mdtraj `baker_hubbard`, `wernet_nilsson` | bonds per frame |
| RMSD, RMSF, Rg, RDF | MDAnalysis | values per frame and bin |
| contacts, SASA, Rg | mdtraj | distances, areas |

Where a reference computes in float32, bonds or points sitting exactly on a
cutoff may differ, and the tests check that each such case is on the cutoff.

One case where boonza and a reference disagree: on a triclinic box,
MDAnalysis's grid search misses a few hydrogen bonds per frame that its own
distance and angle functions confirm. boonza finds them.

## Running the tests

```bash
pytest         # the fast tests: under a minute
pytest --slow  # every test, with those that build or run whole systems
```

A test that builds or runs a whole system, or takes more than a second, is marked
`@pytest.mark.slow`, and runs only when `--slow` asks for it. Continuous
integration runs the fast tests on every push, and every test when it is asked to:
a run of the workflow started by hand with `slow` ticked, or a pull request
labelled `slow`.

Reference programs are optional. Tests that need a missing one are skipped.
Their locations are set with environment variables:

| Variable | Default | Used for |
|---|---|---|
| `BOONZA_MSYS_PYTHON` | `/opt/homebrew/bin/python3.10` | Python that can import msys |
| `BOONZA_MSYS_BUILD`, `BOONZA_MSYS_FILES` | `~/msys/build`, `~/msys/tests/files` | msys build and test files |
| `BOONZA_MDTRAJ_PYTHON` | `~/miniforge3/envs/ommflow/bin/python` | mdtraj |
| `BOONZA_BIOPYTHON` | same | Biopython |
| `BOONZA_CHIMERAX` | `/Applications/ChimeraX-1.11.app/Contents/bin/ChimeraX` | ChimeraX |
| `BOONZA_CHARMM_GUI` | two folders in `~/Downloads` | CHARMM-GUI PSF systems |
| `AMBERHOME` | the `antechamber` on `PATH` | AmberTools, for GAFF2 templates |

## Benchmarks

Apple Silicon, single process (numba kernels use all cores):

| Task | boonza | Reference |
|---|---:|---:|
| DMS load, 1.05 M atoms, 4 M terms | 0.96 s | msys 1.05 s |
| DMS save, same | 3.8 s | msys 2.1 s |
| find molecules, 1.05 M atoms | 0.004 s | msys 0.84 s |
| group identical molecules, 333k molecules | 0.31 s | msys 1.85 s |
| triclinic distance matrix 5000 × 5000 | 0.115 s | MDAnalysis 1.0 s |
| periodic pairs within 6 Å, 26k atoms | 0.049 s | MDAnalysis 0.185 s |
| DCD read | 0.06 s | MDAnalysis 0.08 s |

Text formats, 1.05 M atoms (msys's 3.dms tiled 40 times; every program loads
the same files; boonza and msys guess bonds from PDB, gemmi and MDAnalysis do
not):

| Step | boonza | msys | gemmi | MDAnalysis |
|---|---:|---:|---:|---:|
| load PDB | 2.64 s | 1.52 s | 0.28 s | 6.78 s |
| save PDB | 3.47 s | 1.02 s | 0.57 s | 5.61 s |
| load mmCIF | 4.47 s | - | 1.58 s | - |
| save mmCIF | 3.34 s | - | 0.54 s | - |
| load MAE (with force field) | 12.36 s | 5.86 s | - | - |
| save MAE (with force field) | 11.74 s | 15.55 s | - | - |

The PDB and mmCIF writers format lines one at a time in Python, and MAE
reading spends its time in a regex tokenizer. These are the known places to
speed up.

```bash
python benchmarks/bench_dms.py --copies 40
python benchmarks/bench_fragments.py --copies 40
python benchmarks/bench_io.py --copies 40
```
