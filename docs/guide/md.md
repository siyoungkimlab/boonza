# Running simulations (`boonza md`)

`boonza md` prepares and runs explicit-solvent MD with OpenMM, and resumes it
after a wall-time limit. It replaces ommflow: its options, settings keys and
output files are ommflow's, so configuration files and job scripts carry
over, except for the force fields (`-f` replaces `--proteinff` and
`--waterff`; see below).

```bash
boonza md protein.pdb --workdir protein_md                  # a new 100 ns run
boonza md --workdir protein_md                              # the same run, resumed
boonza md --workdir protein_md --production-ns 200          # a larger target
boonza md --write-default-config md.toml                    # a commented template
boonza md --config md.toml --production-ns 50               # options override the file
boonza md complex.dms --list-components                     # molecules and selectors
```

A new run:

1. reads the structure (PDB, DMS, MAE, mmCIF, SDF, GRO, ...), which must have
   all hydrogens and the protonation states you want (a residue whose atoms
   the file keeps in two pieces, as preparation tools do when they write the
   hydrogens they added at the end, is gathered back together, and
   `md_index` keeps pointing at the input file);
2. applies the force fields, with GAFF2 templates for ligands, non-standard
   residues and covalent adducts ([Ligands](ligands.md));
3. solvates it (`padding_nm` from solute to box edge) and adds counterions
   and NaCl;
4. minimizes, then runs `equilibration_ns` of NVT and `equilibration_ns` of
   NPT (Langevin middle integrator, 1/ps, Monte Carlo barostat every 25
   steps), and NPT production toward `production_ns`.

## Force fields

The default is viparr's force fields, bundled with boonza, in this priority
order (the first one whose templates match a molecule parameterizes it):

1. `aa.amber.ff19SB` with `aa.amber.phosaa19SB` merged in. A phosphorylated
   chain is one molecule and must be matched by one force field, so the
   phosphorylated residues join ff19SB rather than being listed after it.
2. `water.tip3p`
3. `ions.amber1jc.tip3p`: Joung-Cheatham monovalent ions.
4. `ions.amber1234lm_anton.tip3p`: Li/Merz ions for the rest (Mg²⁺, Zn²⁺,
   Ca²⁺, ...). It also has the monovalent ions; listed after 1jc, it does not
   supply them.

Give your own with `-f`, once per force field in priority order, and `-m` to
patch the one before; or in the file:

```bash
boonza md complex.pdb -f aa.amber.ff14SB -m aa.amber.phosaa10 -f water.tip3p -f ions.amber1jc.tip3p
```

```toml
forcefields = [["aa.amber.ff14SB", "aa.amber.phosaa10"], "water.tip3p", "ions.amber1jc.tip3p"]
```

`-f` replaces the whole default list, so give every force field the system
needs. A run prints the force fields it uses, and warns when an ion set was
fitted for another water model than the water's (`ions.amber1jc.tip3p` with
`water.opc`, say).

A protein force field must come with a water model of its own family, since
the same name can mean different water: CHARMM's TIP3P has Lennard-Jones
hydrogens and Amber's does not. A CHARMM protein (`aa.charmm.*`) takes
`water.tip3p_charmm` rather than `water.tip3p`, and an Amber one the reverse;
other water models are left to you.

OpenMM XML force fields are `-f` files too, applied by boonza's own XML
reader. OpenMM 8.6.1's files are bundled with boonza, so a name such as
`amber19/opc.xml` gives the same file whatever OpenMM is installed; a name
the bundle lacks is looked up in the installed OpenMM, and a path reads your
own file. The files of one run are all XML or all viparr, and GAFF2 ligands
need viparr force fields.

```bash
boonza md protein.pdb -f amber19/protein.ff19SB.xml -f amber19/opc.xml
boonza md protein.pdb -f charmm36_2024.xml -f charmm36_2024/water.xml
boonza md protein.pdb -f my_protein.xml -f my_water.xml
```

OpenMM keeps each family's water models beside its protein force field, and
a run takes water only from there: `amber14/` for `amber14-all.xml` and
ff14SB or ff15ipq, `amber19/` for `amber19-all.xml` and ff19SB, `charmm36/`
for `charmm36.xml` (`water.xml` is CHARMM's TIP3P), `charmm36_2024/` for
`charmm36_2024.xml`, and the top-level `tip3p.xml`, `opc.xml`, ... for the
older Amber files such as `amber99sbildn.xml`. `-f charmm36.xml -f
amber14/tip3p.xml` stops with the water models that fit. Files of your own,
given by path, are not checked.

ommflow's `--proteinff`/`--waterff` pairs are these files:

| ommflow | `-f` files |
|---|---|
| `amber14sb`, `amber15ipq`, `amber19sb` | `amber14/protein.ff14SB.xml`, `amber14/protein.ff15ipq.xml`, `amber19/protein.ff19SB.xml` |
| their water: `opc`, `tip3p`, `tip4pew`, ... | `amber14/<water>.xml` (`amber19/<water>.xml` for amber19sb) |
| `charmm36`, `charmm36_2024` | `charmm36.xml`, `charmm36_2024.xml` |
| their water: `tip3p`, others | `charmm36/water.xml`, `charmm36/<water>.xml` (`charmm36_2024/...`) |

The nonbonded cutoff defaults to 0.9 nm for Amber and 1.2 nm for CHARMM, with
PME; bonds to hydrogen and water are rigid.

## Water and ions

Water comes from a TIP3P box; 4- and 5-site models get their extra sites
from their templates. Counterions cancel the solute's charge, and `saltM`
adds NaCl as msys's `dms-neutralize` does: `int(saltM / 55.345 M × waters)`
pairs, the waters counted without those the counterions replace. OpenMM's
Modeller also counts against the waters but rounds to the nearest pair (with
55.4 M), so the two differ by at most about one pair.

A system that has its own box but no water — a membrane built elsewhere, say
— is filled with `solvate = "fill"`, which keeps that box and adds water only
where water belongs:

```bash
boonza md membrane.dms --solvate fill --barostat membrane --workdir run1
```

Water is tiled through the cell and then taken out again wherever it landed
in a hydrophobic void: where fewer than 5 waters are linked within 4.5 Å of
each other, at least 15 apolar heavy atoms lie within 6 Å, and no protein
atom is within 8 Å. The three tests together separate a lipid void from the
water-filled pore of a membrane protein, which looks the same to any one of
them alone: the cluster finds water sitting on its own, the apolar count says
its surroundings are greasy rather than polar, and the protein clause leaves
a protein's own cavities and channels alone. Nothing uses a plane or an axis,
so a vesicle, a tube or a micelle is treated like a flat bilayer. Ions follow
as usual, with `saltM` counted against the water that remains; `padding_nm`
and `box_nm` are unused, and the cell must be rectangular.

On a 38k-atom OmpF bilayer (POPC/POPE/POPS and cholesterol, 94 x 94 x 151 Å),
filling adds 30,405 waters in 2.0 s, and the void test removes 44 of them in
a further 0.4 s: every water in the lipid core, none from the porin's pore,
none from bulk.

A system that is already solvated and ionized runs as it is with
`solvate = "none"` (`--no-solvate`):

```bash
boonza md built.dms --no-solvate --workdir run1
```

Its water, ions and periodic cell are kept, so the file must have a cell (a
DMS, MAE, GRO or mmCIF file of a built system does); `padding_nm`, `box_nm`
and `saltM` are then unused, and a run says so if you give them. Nothing is
added to neutralize the system either: a net charge is reported as a
warning, not fixed. Everything else is unchanged, force fields and GAFF2
ligands included.

## Options

| Setting | Default | |
|---|---|---|
| `model` (`--model`) | `aa` | `martini3`, `martini2` or `sirah` coarse-grain instead; see [Martini runs](#martini-runs) and [SIRAH runs](#sirah-runs). `gm` runs a GrimeMadsen lipid system built by `boonza.grimemadsen`; see [GrimeMadsen runs](#grimemadsen-runs) |
| `forcefields` (`-f`, `-m`) | see above | viparr force fields, or OpenMM XML files (all-atom only) |
| `ligand_mode` | `auto` | GAFF2 for what the force fields cannot match; `disabled` makes it an error |
| `ligandff` | `gaff-2.11` | the ligands' force field: GAFF2, or an OpenFF one such as `openff-2.2.1` (Sage) through openmmforcefields, for free ligands; or `mmff94` / `mmff94s` (RDKit alone: exact inside the ligand, boonza's own rule toward protein and water); see [Ligands](ligands.md#openff-instead-of-gaff2) and [MMFF94](ligands.md#mmff94-instead-of-gaff2) |
| `charge_model` | `auto` | an OpenFF ligand's partial charges: what its force field specifies (NAGL for `openff-2.3.0`, AM1-BCC before it), or `nagl` or `am1bcc` by name; GAFF2 has AM1-BCC alone, MMFF94 its own |
| `ligand_charges` (`--charge LIG=-1`) | none | formal charges of ligands read from files without them |
| `parents` (`--parent MSE=MET`) | none | the standard residue a modified residue comes from, where the file has no `MODRES` and the PDB's dictionary does not know it; an unclear guess stops the run |
| `protein_extent` | `matched` | amino acids with GAFF2 atoms keep protein types as far as they match, or on the backbone and CB only (`cb`); see [Ligands](ligands.md) |
| `pseudopeptide` | `off` | a ligand that is part peptide: the amino acids inside it take the protein force field, with its charges (`protein`) or under AM1-BCC charges (`types`); see [Ligands](ligands.md#pseudopeptides) |
| `solvate` | `box` | `fill` keeps the input's own cell and fills its empty space, leaving hydrophobic voids dry (a membrane); `membrane` builds a coarse-grained bilayer around the solute (Martini, with `upper`); `none` (`--no-solvate`) runs the input as it is |
| `elastic_selection` | every molecule | Martini only: hold only these residues with the elastic network, e.g. `chain A` to leave a bound peptide free |
| `elastic`, `cg_selection`, `neutral_termini` | **on under Martini and SIRAH**, `protein`, off | coarse-grained only: hold the protein's fold with an elastic network, which neither model keeps without one (`--no-elastic` to leave it out). Martini builds its rubber bands into the topology; SIRAH has none to build, so a swim writes `elastic_network_selection` below instead. Also: which atoms to coarse-grain; uncharged chain ends (Martini) |
| `gromacs` | off | coarse-grained only: write the built system in GROMACS's form too (`topol.top`, an `.itp` per molecule, `cg.gro`, and for SIRAH the force field it includes), for running or checking it there; boonza runs from `cg.dms`, which carries the parameters |
| `upper`, `lower`, `size_nm`, `area_per_lipid`, `water_nm` | none, as `upper`, 10, 60, 2.5 | the bilayer of `solvate = "membrane"`: its leaflets, its x (and y), the area per lipid and the water beyond it on each side |
| `opm`, `shift_nm` | off, 0 | put the protein's z = 0 at the midplane, as OPM orients it, then move it along z |
| `lipid_itp`, `martini_itp` | the carried files | parameter files of your own |
| `padding_nm`, `saltM` | 1.0, 0.15 | |
| `cutoff_nm` | 0.9 Amber, 1.2 CHARMM | |
| `temperature`, `pressure` | 298 K, 1 bar | |
| `barostat`, `surface_tension` | `isotropic`, 0 | `membrane` scales x and y together and z on its own (semi-isotropic, for a planar bilayer), held at `surface_tension` (bar nm; 0 is tensionless) -- under `gm`, z stays fixed; `axial` scales z alone with x and y fixed (a tube along z finds its length); `none` keeps the volume fixed |
| `friction_per_ps` | 0.01 under `gm` | `gm` only: the Langevin thermostat's friction (1/ps). Every other model runs at 1/ps, which is not a setting |
| `periodic` (`--no-periodic`) | true under `gm` | `gm` only: false runs the system in vacuum, without periodic boundaries; see [GrimeMadsen runs](#grimemadsen-runs) |
| `equilibration_ns` | 0.1 | NVT, then the same of NPT |
| `production_ns` | 100 | absolute target |
| `*_report_interval_ns`, `checkpoint_interval_ns` | 0.01 / 1.0, 0.01 | checkpoints must divide the production report interval |
| `performance_interval_ns` | 1.0 | rows of `performance.csv` |
| `integration_fs`, `hmr` | 2, off | `hmr` repartitions hydrogens to 4 amu (water untouched) and makes the step 4 fs |
| `rem` | off | minimize first with soft, bounded nonbonded interactions (REM, after mstool's): pair energy min(A cos²(πr/2σ), LJ) + C q_i q_j cos²(πr/2r_c), A = 100 and C = 50 kJ/mol, so atoms on atoms (a placed ligand, a mutation) slip apart instead of blowing up; then the usual minimization. Nothing holds chirality or cis/trans meanwhile (`boonza.rem.relax(..., torsions=...)` holds the ones named). Martini and SIRAH runs take it too. `boonza.rem` does it for any OpenMM system |
| `dihedral_restraint`, `dihedral_restraint_kJ` | `none`, 20 | hold phi/psi at the input (`bb`: all, `ss`: helices and sheets); in Martini, the BB-BB-BB-BB torsions |
| `dihedral_restraint_selection` | every peptide chain | with `dihedral_restraint`, hold only the torsions whose atoms this selects, e.g. `chain A` (`boonza swim` leaves out its ligands); it does nothing on its own |
| `dihedral_restraint_reference` | none, the input itself | with `dihedral_restraint`, hold phi/psi at their values in this structure of the same protein (a crystal structure, say) rather than the input's, and under `ss` pick the residues from its helices and sheets, so a backmapped or predicted model is held to the structure it came from and not to its own backbone. Residues pair by chain, number and name (by number and name alone when the two share no chain name); one the reference lacks is left free. `dihedral_restraints.csv` lists the input's angle beside each target. It does nothing on its own |
| `distance_restraints`, `distance_restraint_kJ`, `distance_restraint_nm` | none, 1000, each pair's own | a restraint between every atom of one selection and every atom of another ([Distance restraints](#distance-restraints)) |
| `distance_restraint_between` | `com` | what the distance is of: the two selections' centres of mass, or with `atoms` every atom of one and every atom of the other |
| `distance_restraint_flat_nm`, `distance_restraint_shape` | 0, `harmonic` | a flat bottom (no force within it of r0), and what is paid past it: `harmonic` or `linear`, a constant pull in kJ/mol/nm |
| `position_restraints`, `position_restraint_kJ` | none, 1000 | hold every atom a selection picks where it starts, on a harmonic spring (kJ/mol/nm²) to its own position in the built system; a list, one selection per set (`--position-restraint` given again); for the whole run. See [Position restraints](#position-restraints) |
| `position_restraint_scaling` | `com` | what those anchors do when a barostat changes the box: `com` moves them with it (each molecule's centre scaled with the box, its shape kept), `none` leaves them at fixed coordinates; GROMACS's `refcoord_scaling = com` and `no` |
| `seed`, `precision`, `platform` | 0, mixed, fastest | `seed` goes to the initial velocities, the integrator and the barostat; 0 means choose one |
| `elastic_network_selection` | `name GC` in a SIRAH run, `name GC and not chain LIG` in a SIRAH swim, none otherwise | hold a fold with springs between the beads this selects, for a model whose topology has no rubber bands: E = k (r - r0)^2 at the starting distance r0, between pairs within `elastic_network_nm` that are more than `elastic_network_res_min_dist` residues apart. The springs are forces, no part of the topology, so a held pair keeps every nonbonded interaction it had. `--no-elastic` leaves them out; a run started from a settings file does only what the file says, so an `md.toml` written without this keeps running without it |
| `elastic_network_res_min_dist` | 2 | how many residues apart a pair must be before a spring holds it; the bonded terms already hold anything nearer |
| `elastic_network_nm`, `elastic_network_lower_nm`, `elastic_network_kJ` | as `elastic_nm`, `elastic_lower_nm`, `elastic_kJ` | the old names, kept so a settings file written before the two models shared one still loads: under SIRAH they are the same setting, giving both disagreeing values is an error, and a run says the name has moved. Under Martini they are **not** the same setting -- there `elastic_*` is the topology's rubber bands and these are the springs a run can add on top of them, which is a different thing to set |
| `structure_bias` (`--structure-bias`) | `elastic` | Martini only: what holds the protein's fold. `elastic` spans every pair of backbone beads in range with a rubber band, which holds the fold at the shape it arrived in; `go` puts a Lennard-Jones well on each pair of residues that touch in the structure, so the fold is a minimum rather than a constraint and a contact can break and come back. `go` works the contacts out from the structure (RCSU/OV) and writes them beside the built system as `go_contacts.out`. A fold is held one way or the other, so `go` turns the elastic network off and asking for both is an error |
| `go_map` (`--go-map`) | none, the structure answers for itself | a contact map to build the wells from instead of working one out: the 18-column file the RCSU program and the Martini contact-map server write ([doi:10.5281/zenodo.3817447](https://doi.org/10.5281/zenodo.3817447)), martinize2's `-go-write-file`, or a `go_contacts.out` from an earlier run. Its residue numbers are read as the structure's own, so it has to be the map computed for this structure; a map whose residues this one does not have is an error rather than an empty model. On its own it does nothing |
| `go_eps`, `go_low`, `go_up`, `go_res_dist` | 9.414, 0.3, 1.1, 3 | how deep a well is (kJ/mol), the window its two backbone beads have to be inside (nm, both bounds strict), and how many residues apart along the chain they have to be -- what the bonded terms already hold is no business of the Go model's. martinize2's `-go-eps`, `-go-low`, `-go-up` and `-go-res-dist` |
| `elastic_kJ`, `elastic_nm`, `elastic_lower_nm` | 700, 0.9, 0.0 under Martini and 0.05 under SIRAH | how stiff the network holding the fold is, how far apart two backbone beads may be and still be held, and how close before holding them is not worth it -- martinize2's `-ef`, `-eu` and `-el`. Both models are asked the same three questions; what answers them differs. Martini writes rubber bands into the topology (2.2 as bond type 6, a potential with no exclusions; 3 as type 1, a bond that excludes the pair's nonbonded interactions), and SIRAH gets springs in the run instead, over the beads `elastic_network_selection` picks. The lower bound is the one of the three the models answer differently |
| `repulsion_selection`, `repulsion_distance_nm`, `repulsion_kJ` | none, 0.5, 500 | keep the molecules a selection picks from sticking together: E = k (d0 - r)^2 between heavy atoms of different ones closer than d0 (k in kJ/mol/nm^2); `boonza swim` sets it for its ligands |
| `early_stop` and `monitor_*`, `*_cutoff_nm`, `confirmation_checks` | off | see below |

## Martini runs

`--model martini3` (or `martini2`) runs the same workflow coarse-grained.
Everything that makes `boonza md` worth using -- checkpoints, restart by
rerunning the command, `status.json`, the reporters, the early-stop monitor --
is shared; what changes is how the system is built and which numbers it starts
from:

| | `aa` | `martini3` / `martini2` | `sirah` |
|---|---|---|---|
| parameters | force fields, applied by viparr or OpenMM | carried by the beads, from the topology | the same |
| `integration_fs` | 2 | 20, reached through 2, 5 and 10 fs | 20, the same way |
| `cutoff_nm` | 0.9 | 1.1, with GROMACS's reaction field and shifted Lennard-Jones | 1.2, with PME and shifted Lennard-Jones |
| `checkpoint_interval_ns` | 0.01 | 0.1 | 0.1 |
| `monitor_interval_ns`, `confirmation_checks` | 0.1, 2 | 0.2, 3 | 0.2, 3 |
| pocket, contact, detach (nm) | 0.5, 0.5, 0.8 | 0.8, 0.7, 1.2 | 0.8, 0.7, 1.2 |

`temperature` is **not** among them: one default (298 K) serves every model.
Each force field's own papers run at their own -- 310 K for Martini membranes,
300 K for SIRAH -- which is a number to give rather than to inherit.

Anything given by hand still wins: the model only fills what you left out.
Settings that belong to the other resolution are refused rather than ignored
--- `--hmr` or `-f` under Martini, `--elastic` in an all-atom run.

A protein is martinized, solvated and run in one command; nothing needs
downloading, since boonza carries the parameters. The elastic network comes
with the model, because Martini does not hold a fold without one -- a run
without it drifts several Å of backbone RMSD in tens of nanoseconds, so
`--no-elastic` is for when that is what you want:

```bash
boonza md protein.pdb --model martini3 --production-ns 5000
```

### Holding a fold with native contacts instead

A rubber band holds a pair at a fixed length, so an elastic network holds a
fold at the shape it arrived in: it cannot unfold, and it cannot open either.
A Go model puts a Lennard-Jones well on each pair of residues that touch in
the structure, so the fold is a minimum rather than a constraint and a contact
can break and come back. `--structure-bias go` asks for one, and nothing else
is needed — the contacts are worked out from the structure itself:

```bash
boonza md protein.pdb --model martini3 --structure-bias go
```

What held the fold is written beside the built system as
`martini/go_contacts.out`, in the 18-column format the RCSU program and the
Martini contact-map server write, so it can be read, kept, or given back with
`--go-map` to run the same model again. `--go-map` is also how to use a map
from somewhere else; its residue numbers are read as the structure's own, so a
map computed for another numbering of the same protein is an error and not a
silent half of a model.

The wells land in `topol/go_nbparams.itp` between one virtual site per backbone
bead, and the numbers are martinize2's: `--go-eps` 9.414 kJ/mol, `--go-low`
0.3 nm, `--go-up` 1.1 nm, `--go-res-dist` 3. A Go model holds a complex's
interface too, which means its chains come out as one moleculetype, and it is
Martini 3's: `--model martini2` is refused, since Martini 2.2 reads a well's
two numbers as C6 and C12 rather than sigma and epsilon. See
[Martini](martini.md#a-fold-held-by-native-contacts) for what is built and
[the contact map](martini.md#the-contact-map) for how the contacts are found.

A fold is held one way or the other: `--structure-bias go` turns the elastic
network off, and asking for both is an error rather than a protein held twice.

`cg_selection` is `protein`, and Martini has parameters for nothing else
here, so **a ligand beside the protein cannot be mapped**. Rather than leave
it out and run the protein alone, boonza refuses and names what it found:

```
complex.mae holds more than cg_selection 'protein' maps -- chain L: LIG1.
Martini has parameters for proteins here and none for a ligand...
```

Give `--cg-selection protein` to say the protein alone is meant, and the run
goes ahead with a note of what was left behind. A residue too small to map --
the two-atom arginine some structures open with -- is a note either way, since
it is a fragment of the structure rather than a molecule of its own.

Early stop works the same way, and its distances move out with the beads:
`pocket_cutoff_nm` 0.8, `contact_cutoff_nm` 0.7 and `detach_cutoff_nm` 1.2
under Martini, against 0.5, 0.5 and 0.8 all-atom, because beads of residues
packed against each other sit 0.35 to 0.7 nm apart (peaking at 0.53) where
heavy atoms touch at about 0.4. The target is named as in an all-atom run,
by chain, component or selection -- the beads keep the chains they were
martinized from:

```bash
boonza md complex.pdb --model martini3 --early-stop --monitor-chain B \
    --production-ns 5000 --workdir run
```

The intervals stretch with the step, too: a checkpoint every 0.1 ns rather
than 0.01 (0.01 ns is 500 steps at 20 fs against 5000 at 2 fs), and the
monitor looks every 0.2 ns and wants `confirmation_checks` 3 in a row, since
a bead diffuses fast and a target that steps away for 0.2 ns has not left.

`--solvate membrane` builds a bilayer instead of a box of water, around the
protein or on its own. The barostat stays something you type, because a
cylinder or a vesicle is not a planar membrane:

```bash
boonza md receptor.pdb --model martini3 \
    --solvate membrane --upper "POPC:7,CHOL:3" --size-nm 12 \
    --barostat membrane --production-ns 5000

boonza md --model martini3 --solvate membrane --upper "POPC:7,CHOL:3" \
    --size-nm 12 8 --barostat membrane   # no protein: just the bilayer
```

A topology that was already built runs as it is --- boonza reads its
parameters and finds `cg.gro` (or `<name>.gro`) beside it:

```bash
boonza md cg/topol.top --model martini2
```

That is the route for Martini 2 proteins: `martinize` builds Martini 3, so a
Martini 2 protein has to come from a topology (martinize2's, say). Martini 2
lipids, water and ions are built and solvated by boonza directly, and match
GROMACS term for term ([Verification](../verification.md)).

The model is recorded in `final.toml` and cannot be changed on a restart:
`system.xml` fixes the physics, so a resumed run would otherwise say one thing
and do another.

## Restarts

A work directory that exists and is not empty is resumed; an empty one (as
batch schedulers make) starts a new run. A restart loads `system.xml`,
`integrator.xml` and the checkpoint, runs only what is left of
`production_ns`, and appends to `trajectory.dcd`, `state.csv` and
`performance.csv`. Settings not given again come from `final.toml`, which is
rewritten only after the restart passes its checks. The time step cannot
change on a restart.

## SIRAH runs

`--model sirah` runs a [SIRAH](https://www.sirahff.com) system. SIRAH keeps
its parameters in its topology as Martini does, but carries explicit charges
and runs with **PME** inside 1.2 nm, at the settings of its own mdp files
(`tutorial/7/md_CGPROT.mdp` of the GROMACS distribution).

boonza carries the force field, maps a structure onto beads and fills the box
with SIRAH's own water, so a PDB or MAE goes straight in:

```bash
boonza md protein.pdb --model sirah --production-ns 1000    # mapped and solvated here
boonza md protein.pdb --model sirah --no-solvate            # beads in a box, no water
boonza md topol.top   --model sirah                         # a topology already built
boonza md sirah/cg.dms --model sirah                        # a system boonza built, as it is
```

The mapping is SIRAH's own: each bead sits on one named atom (`GC` on CA,
`GN` on N, `GO` on the carbonyl O, the side chain on the atoms its map
names), and the beads come out in the order SIRAH's residue library lists
them. **DNA works the same way**, from the same files: a nucleotide at a
strand's end takes its own building block (`DAX` in the middle, `AX5` at the
5' end, `AX3` at the 3'), as SIRAH's `.r2b` table says, and the sugar bead is
renamed `C1X` to `O3'` as its `.arn` file asks. A 20-mer duplex comes out as
two strands of 238 beads, with the 276 bonds, 342 pairs, 430 angles and 580
dihedrals pdb2gmx builds, and every energy term equal. From that library come the bonds, the impropers and the charges; the
angles, the dihedrals and the 1-4 pairs follow from the bonds as pdb2gmx
generates them, and cysteines whose `BSG` beads are within 2 Å are bridged.
`--termini` chooses the chain ends (`Charged`, `Neutral`, or `None` to keep
the residues' own charges).

What it writes is `sirah/cg.dms`, the built system with its parameters on it;
with `--gromacs`, `sirah/topol.top`, a molecule `.itp` each, the force field in
`sirah/sirah.ff` and `cg.gro` go out too, and that directory runs anywhere.
`sirah.ff` holds what the topology includes and what those files
include in turn -- the parameters and the solvent, eight files -- and nothing
else: the residue libraries, the water box, the mapping files and the
release's own documentation are read from the archive boonza carries where
they are needed, not copied into every run. `boonza.sirah.unpack(directory,
everything=True)` writes the release as it ships, for running SIRAH's own
tools beside it (pdb2gmx reads the residue libraries).

**`cg.dms` is the whole system**, parameters included: boonza's own format
holds every table the topology gave it, so a run started from it needs neither
the topology nor the force field beside it (delete both and it still runs).
That is what a run reads, and what a coarse-grained `boonza swim` points its
simulations at. A file that carries beads and a force field runs as it is
under `--model sirah` or `--model martini3`, rather than being mapped again --
except `view.dms`, which is refused: its cts say the elastic network has been
taken out of it, so a run of it would let the fold go.

**`--gromacs`** (off by default) writes the same system in GROMACS's form
beside it as well -- `topol.top`, an `.itp` per molecule, `cg.gro`, and for
SIRAH the eight files the topology includes -- for running it in GROMACS or
checking boonza against it (`gmx grompp -f md.mdp -p topol.top -c cg.gro`).
Without it, only `cg.dms` is written, since that is all a run needs.

**Water and ions.** The box is filled from the force field's own equilibrated
WT4 box, tiled whole -- the box grows to a multiple of its 1.72 nm edge, so
the water meets itself as it was equilibrated and only the solute displaces
any; cut mid-tile, a slab of water goes missing at every face and the fill
comes out a fifth thin. A WT4 molecule with any bead within 3 Å of the solute
is left out, as SIRAH's own tutorial removes them. Then NaW and ClW replace
whole waters at least 5 Å from the solute: enough to cancel its charge, then
pairs until `saltM` is reached, counted as SIRAH counts it (one pair per 34
waters is about 0.15 M).

Worth knowing: the shipped `wt416.gro` is about 7% denser than WT4's own
equilibrium at 300 K and 1 bar. Run that box under NPT and it expands to
0.972 g/mL, in GROMACS and in boonza alike (147.8 against 147.6 nm³ for the
same 432 waters) -- so a fresh box that starts a few per cent thin is at the
right place, and it contracts rather than collapsing.

The coordinates are looked for beside the topology, the least rounded first:
`topol.dms`, `topol.mae`, `topol.gro`, `topol.pdb`, then `cg.*`. A `.gro`
keeps three decimals in nm and a `.pdb` three in Å, so a `.dms` or `.mae` of
the same name is preferred where there is one.

Its energies are GROMACS's. For an 8-residue helix in 224 WT4 waters, term by
term (kJ/mol): bonds 2225.27 against 2225.28, angles 428.59 against 428.59,
dihedrals 314.42 against 314.42, Lennard-Jones 206934.43 against 206934, and
the total within 1 part in 10⁵. The topology boonza builds is the one pdb2gmx
builds: for crambin, the same 205 beads, 219 bonds, 263 pairs, 285 angles,
303 proper and 37 improper dihedrals, and every energy term equal to the last
digit. Two things had to be fixed to get there: a
dihedral of multiplicity above 6, which SIRAH's backbone uses (`dihedral_trig`
holds up to 6, as msys's does, so higher terms go in `dihedral_periodic`), and
1-4 interactions generated by `gen-pairs`, which follow `[ nonbond_params ]`
where it names the pair rather than the combination rule.

Note that SIRAH's own mdp files set `fourierspacing 0.2`, which leaves the
reciprocal sum about 100 kJ/mol short on a system of a few thousand beads;
that is a fine setting for forces, and boonza's PME is tighter.

A SIRAH run writes no view file. There would be nothing in it: SIRAH's topology
carries no rubber bands -- its fold comes from torsion terms of its own, and
from the springs the run adds between its `GC` beads, which are forces and no
part of the topology either (`elastic_network_selection`) -- so a view would be a
copy of `cg.dms` -- and renaming `GC` to `CA` in it, which boonza used to do,
makes a viewer that knows amino acids draw its own bonds over beads it reads as
a broken residue. Open `sirah/cg.dms` (or `solvated.dms`) with the trajectory.
`Sirahized.for_viewing()` still renames on request, for a viewer that wants a CA
trace and perceives no bonds of its own.

Protonation is whatever the topology was built with, since SIRAH's own tools
choose it: 2.2 has the two neutral histidines (`sHe`, `sHd`) and no charged
one, while 2.4 adds `sHp` (+1) as well as neutral Asp and Glu. Martini decides
it from the hydrogens instead — a histidine with both ring nitrogens
protonated comes out +1, one with a single hydrogen neutral, residue by
residue.

`boonza swim --model sirah` swims dipeptide probes around a SIRAH protein, as
`--model martini3` does around a martinized one; see
[Coarse-grained probes](swim.md#coarse-grained-probes---model-martini3---model-sirah).
Dihedral restraints are refused here, since SIRAH's backbone holds its fold
with torsion terms of its own where Martini needs a network or restraints.

Not yet: SIRAH's lipids, whose library and mapping files are carried (for the
atomistic force fields SIRAH maps from) but not yet assembled here. Glycans
are in SIRAH's AMBER release rather than this one.

### Back to atoms

`boonza backmap` turns a coarse-grained frame back into an all-atom structure.
It is the one command for every model: `--model` says which, and by default
the bead names do (`boonza.backmap` and `boonza.detect_model` from Python).
Only SIRAH is turned back so far; Martini's beads are recognized and refused.
A SIRAH
bead sits on one atom, so a frame says where those atoms are; the rest is put
back in one of two ways.

```bash
# with the structure the run was built from: its residues laid on the beads
boonza backmap run/sirah/cg.dms last.mae -c run/trajectory.dcd -r protein.mae
boonza backmap run/sirah/cg.dms f.mae -c run/trajectory.dcd -r protein.mae --frame 0 --frame 500

# without it: amino acids built from the bead names
boonza backmap run/sirah/cg.dms last.mae -c run/trajectory.dcd
```

With `-r`, every residue of the reference is laid on its beads as a rigid body
(matched by chain, residue number and insertion code) and the structure is
then minimized, soft nonbonded terms first, with the mapped atoms held to their
beads by 50 kcal/mol/A^2 springs (`--restraint`). Atom names, protonation
states, ligands that were coarse-grained (`--cofactors`) and ACE/NME caps are
the reference's own; its water, and anything else with no beads, is left out.
The reference needs its hydrogens; a ligand needs AmberTools for GAFF2, and a
nucleic acid is minimized with `na.amber.bsc1`.

Without `-r`, the structure is built from the bead names by SIRAH Tools' own
backmapping table (`sirah_vmdtk.tcl`; boonza carries the table, under its GPL
v2 licence, see NOTICE): the atoms that sit on beads, and each other atom
placed from three already there by a distance, an angle and a dihedral. The
hydrogens and the charged termini are the Amber templates'. That covers amino
acids and DNA. Protonation states are SIRAH's (its histidine is the neutral
epsilon tautomer, so HIE), and atoms no bead says anything about -- the end of
an isoleucine or leucine side chain -- are wherever the rules and the
minimization left them. Lipids, glycans, modified residues and cofactors need
the reference. Solvent beads are never turned back.

A swim's probes are not in the reference, so they are built from their beads
either way: each as the amino acids its name spells, with an ACE and an NME
cap, since a probe's ends are neutral beads.

### A probe's side chain on its own

`--probe-side-chain-only` keeps the side chain of a **single-amino-acid** probe
and drops the rest of it. Such a probe is a vehicle for its side chain: the
backbone is there because SIRAH parameterizes amino acids, not because that
amide belongs in whatever you design against the map. The flag leaves the
chemistry that did the binding and nothing else.

A **dipeptide probe is left exactly as it is**, caps and backbone and all. Its
two side chains are one molecule, and cutting it would make two that no longer
record having been tethered.

The probe is laid on its beads first and only then cut, so a side chain sits
where the whole residue put it. The caps go, the backbone goes atom by atom,
and whatever closed a valence is replaced by a hydrogen on the atom it was
bonded to, where it stood, so no radical is left behind: CA becomes the
hydrogen on CB.

**A ring is kept whole.** Proline's ring runs back through N and CA, so they
are side chain as much as backbone; cutting at CA would leave propane, which
says nothing about proline. N and CA are kept and capped at both ends instead,
which makes the fragment pyrrolidine. Its ring nitrogen is an amine where the
probe had an amide, so it will donate a hydrogen bond the probe could not --
read a proline fragment as the ring, not as its nitrogen.

**Only the cut is neutral.** The side chain keeps the charge it came with, as a
probe's own ends are neutral and its side chains are what carry charge:

| probe | fragment | charge |
|---|---|---|
| glutamate | propanoate | −1 |
| aspartate | acetate | −1 |
| lysine | butylammonium | +1 |
| arginine | guanidinium | +1 |
| serine | methanol | 0 |
| proline | pyrrolidine | 0 |

Each fragment is a closed molecule and no amino acid, so the protein force
field has no template for it and the minimization parameterizes it with
**GAFF2, which needs AmberTools**. The probe residues make at most that many
distinct fragments however many probes a frame holds, and a fragment is run
through antechamber once (charges at a reference conformer, keyed by the bond
graph), so the cost does not grow with the number of probes.

What holds a fragment in place is its side-chain beads, since its backbone
beads no longer have atoms; they are reported as not turned back. (Proline is
the exception again: keeping N and CA keeps GN and GC on atoms, so it is held
by those too.) SIRAH gives every probe residue one to five side-chain beads --
five for tryptophan, four for arginine, one for leucine, methionine,
isoleucine and proline -- which is enough: on crambin with a probe of each,
the fragments ended 0.00-0.53 A from where the placement put them, and the
bead RMSD came out *better* than for whole probes (0.07 A against 0.22 A),
there being no backbone to strain.

A cap residue has no beads of its own, so ACE and NME are not held to anything
and can swing a couple of angstroms during the minimization. That is true of
any backmapped probe, cut or whole, and matters only if you read cap
positions, which are an artifact of the construction in either case.

A coarse-grained frame has no chirality and no cis or trans. Where its beads
sit as a D residue or a cis peptide bond would, following them would make
one, so the alpha carbons' hands and the peptide bonds are held through the
minimization (trans, or cis where the reference has it so), and the mapped
atoms there end up short of their beads; the last line printed says how many
are more than 1 A off.

A trajectory is written wrapped, so the solute's molecules are first made
whole across the box and brought beside each other.

`--frame` counts from 0, negative from the end, and can be repeated: several
frames are written as `NAME_00010.mae`. `--no-minimize` stops after the rigid
placement. From Python: `boonza.sirah.backmap(cg, reference, positions)`, with
`probe_side_chains=True` for the flag above.

## GrimeMadsen runs

`--model gm` runs a system of [GrimeMadsen lipids](grimemadsen.md): solvent-free
four-bead phospholipids, triglyceride and diacylglycerol. Such a system is built in
Python, with its force field, and saved as DMS, which keeps it; `boonza md` runs it
as it is, adding no water or ions and choosing no cutoff -- each pair ends at its
own reach, and the longest of them is the cutoff. What it brings is the rest of
the workflow: checkpoints and restart by rerunning the command, `status.json`,
`performance.csv`, `hardware.csv`, the equilibration before production.

```python
import boonza

common = {"model": "kim2027", "temperature": 298.0}
boonza.save(boonza.bilayer({"PL": 90, "DG": 10}, size=200.0, **common), "bilayer.dms")
boonza.save(boonza.tube({"PL": 1}, radius=150.0, length=200.0, **common), "tube.dms")
boonza.save(boonza.vesicle({"PL": 1}, radius=150.0, **common), "vesicle.dms")
```

```bash
boonza md bilayer.dms --model gm --barostat membrane --production-ns 10000
boonza md tube.dms    --model gm --barostat axial    --production-ns 10000
boonza md vesicle.dms --model gm --barostat none     --production-ns 10000
```

It runs as the model has been run, which is what `--model gm` fills in:

| | `gm` |
|---|---|
| `integration_fs` | 50, reached through a tenth and a third of it (`boonza.md.warm_up` with `boonza.grimemadsen.WARM_UP`) |
| `friction_per_ps` | 0.01, a thermostat time of 100 ps (every other model: 1/ps) |
| `pressure` | 0 bar: nothing in the box presses |
| `barostat = "membrane"` | x and y together, **z fixed**: there is nothing above a membrane to press on it |
| `solvate` | `none` |
| `equilibration_ns`, `checkpoint_interval_ns` | 1, 1 (0.01 ns is only 200 steps of 50 fs) |

**A vesicle needs no periodic boundaries.** There is no water to fill the box, so a
box only puts copies of the vesicle one cell away. `--no-periodic` (with `--barostat
none`) runs it in vacuum instead:

```bash
boonza md vesicle.dms --model gm --barostat none --no-periodic --production-ns 10000
```

Its pairs are cut without images. Two things a box gave it are kept: its centre of
mass is held still, since with no images the thermostat's kicks would walk the whole
vesicle away (tens of nm in microseconds), and a wall on every bead, the sphere about
the system's centre inscribed in the built cell (100 kJ/mol/nm² past it), turns back
a lipid that evaporates, as an image would have sent one back in. So the cell sets
the room: build the vesicle with its padding, as above. A system that reaches past
the wall -- a bilayer or a tube, which span their cell -- is refused. The cell stays
the box of `trajectory.dcd` and the frames, which are not wrapped, so they read as a
periodic run's do; nothing interacts across it. Away from its images, the vesicle's
forces are the periodic run's to the digit. A resume cannot change `periodic`.

**The temperature is the one the system was built for.** The model is set in kT,
which `boonza.grimemadsen` turns into kcal/mol at the temperature it builds at, and
records in the system; the same numbers at another temperature would be another
model, so a run at any other `--temperature` is refused. `boonza md`'s default is
298 K and the builders' is 310 K, so give one of them: build at 298 K, as above, or
run with `--temperature 310`. A DMS written before the temperature was recorded is
read from its bonds and its tail beads (`boonza.grimemadsen.temperature_of`).

Settings that have no meaning here are refused rather than ignored: force fields,
water, salt and padding, a cutoff, Lennard-Jones switches, REM, backbone restraints,
elastic networks and the early-stop monitor. Position and distance restraints work
as for any other model. `boonza swim` does not take `--model gm`: there is no protein
to put probes around.

## Backbone restraints

`dihedral_restraint = "bb"` restrains every backbone phi and psi across an
existing peptide bond to its value in the input, with a six-term Fourier well
of depth set by `dihedral_restraint_kJ`; `"ss"` only those of residues DSSP
puts in helices or sheets (boonza's own DSSP; MDTraj is not needed). The
force is in `system.xml`, so restarts keep it; the torsions and their
reference angles are in `dihedral_restraints.csv`.

A model whose backbone is not to be trusted -- backmapped from a
coarse-grained run, predicted, built -- can be held to the structure it came
from instead: `dihedral_restraint_reference = "9OEL.dms"` takes every target
angle from that structure, and under `"ss"` the residues from its helices
and sheets, pairing residues by chain, number and name. The model starts off
its targets, so the wells pull the backbone over during minimization and
equilibration; `dihedral_restraints.csv` lists the input's angle beside each
target.

A Martini run restrains the coarse-grained backbone instead: the
BB-BB-BB-BB torsion over four residues in a row, which is the torsion
Martini's own helix term acts on (in an α-helix it sits at about +60°,
where that term has its minimum). DSSP cannot read beads, so `"ss"` takes
the secondary structure from `secondary.txt`, which boonza writes beside
the topology it builds; without it, use `"bb"`. Note that Martini already
holds helices with its own dihedral, and sheets with short elastic bonds,
so these restraints matter most for a protein built without an elastic
network, or for the loops that Martini leaves free. A SIRAH run takes no
dihedral restraints at all: its backbone is three beads a residue, held by
torsion terms of the force field's own.

## Distance restraints

`distance_restraints = [["chain L and noh", "chain A and resid 57 102 195 and name CA"]]`
(`--distance-restraint FIRST SECOND`, given again for another set) restrains
the distance between what two selections pick. A selection of several atoms is
held by its centre of mass: one restraint a set, on the distance between the
two centres, the pull shared among a group's atoms by their masses so that the
group is drawn as a body. A selection of one atom is that atom. The selections
are made on the built system and pick beads in a coarse-grained run.

The restraint is a harmonic spring, E = k/2 (r - r0)², unless set otherwise. r0
is `distance_restraint_nm` when given, else the distance in
`distance_restraint_reference` (another structure of the same molecules), else
the distance in the built system; k is `distance_restraint_kJ`, 1000
kJ/mol/nm² unless set.

Two settings change what is paid, both about d = |r - r0| - flat, how far the
distance is past a flat bottom:

- `distance_restraint_flat_nm` is the flat bottom: no force while the distance
  is within it of r0. With `distance_restraint_nm = 1.0` and a flat bottom of
  0.5 it is free from 0.5 to 1.5 nm.
- `distance_restraint_shape = "linear"` makes the cost k d and not k/2 d²: a
  constant pull back of k, now in kJ/mol/nm, however far it has gone. A
  spring's force grows without end with the distance and can tear a structure
  that starts far from r0; a linear one cannot. `distance_restraint_kJ` has to
  be given with it, the default being a spring's stiffness. The pull comes on
  over the first 0.01 nm past the flat bottom, so the force has no step there.

A pull comparable to thermal energy is k = kT / L, with kT 2.58 kJ/mol at 310 K
and L how far past the flat bottom the distance may stray: 10 kJ/mol/nm for
2.5 Å, 25 for 1 Å.

```bash
boonza md complex.mae \
    --distance-restraint "chain L and noh" "chain A and resid 57 102 195 and name CA" \
    --distance-restraint-nm 0.4 --distance-restraint-flat-nm 0.4 \
    --distance-restraint-shape linear --distance-restraint-kJ 20
```

keeps a ligand's centre within 0.8 nm of its pocket's and leaves it free inside.

`distance_restraint_between = "atoms"` is the other reading of two selections:
every atom of the first to every atom of the second, never two of one, a
restraint each at its own distance -- a crystal water held to each heavy atom
around it. Its total pull is the sum over the pairs.

A group's centre is of its atoms where they are, not of their periodic images:
its atoms are to be of one molecule, or of molecules that stay together, as a
pocket's residues do. The restraints last the whole run and are a force in
`system.xml`: a restart keeps them and refuses a change to them. Held atoms
keep their nonbonded interactions, the distance is minimum-image, and
`distance_restraints.csv` lists every restraint with its start, r0, k and
shape. `boonza swim` and `boonza fep` take the same settings.

## Position restraints

`position_restraints = ["protein and name CA"]` (`--position-restraint
'protein and name CA'`, given again for another set) holds every atom a
selection picks where it starts: E = k/2 |r - r0|², with r0 the atom's own
position in the built system (`solvated.dms`, before minimization) and k
`position_restraint_kJ`, 1000 kJ/mol/nm² unless set. The selections are made
on the built system, so name atoms by chain, resid and name rather than by
index; in a coarse-grained run they pick beads (`name BB`, `name GC`). An atom
two selections name is held once, and a virtual site is left to its parents.

The springs last the whole run, equilibration and production alike -- there is
no release after equilibration. They are a force in `system.xml`, so a restart
keeps them and refuses a change to them, and `position_restraints.csv` lists
every held atom with its anchor. Displacements are minimum-image, so an atom
carried across the cell is not pulled back through it.

`position_restraint_scaling` says what the anchors do when the box changes.
With `"com"`, the default, they follow it, as GROMACS's `refcoord_scaling = com`
has them. A
barostat changes the volume by moving every molecule as a body, its centre
scaled with the box; each anchor is carried the same way -- the centre of its
atom's molecule scales with the box, and its offset from that centre does not.
A volume move therefore costs the springs nothing, so they neither resist the
pressure coupling nor are strained by it, and the held shape is the input's
whatever the box does. `position_restraints.csv` gives each anchor as it is at
the start. A membrane run's x-y and z scale each on their own; a triclinic cell
scales by one factor. The force reads the box at every step, which holds while
each box length stays between 0.71 and 1.41 times its starting value.

With `"none"` (`refcoord_scaling = no`) the anchors are fixed coordinates. A
volume move then shifts every held molecule off its anchors by its centre's
displacement, the springs' energy counts against the move, and many held atoms
far from the origin damp the box's fluctuations: in a test with a peptide held
at 1000 kJ/mol/nm² the box moved a tenth as far as with `"com"`. It is the
choice when the coordinates themselves are the point -- an anchor that must
stay where another program put it -- or for a run without a barostat, where
the two are the same.

`boonza swim` carries the setting to each of its runs unchanged, so write the
selection for the protein (`chain A and name CA`, `name BB and not chain LIG`)
unless the ligands or probes are meant to be held too. `boonza fep prep` puts
the springs on the complex leg only, and refuses a selection that picks an atom
one ligand has and the other does not, since a spring there would be counted
in the free energy.

## Stopping when a binder leaves

With `early_stop`, a target is watched every `monitor_interval_ns`. It is the
only GAFF2 ligand, or, when there are several (then one must be chosen), the
one named by one of:

- `monitor_ligand = "ligand-1"`, `monitor_chain = "B"` or
  `monitor_component = "component-2"`: the IDs `--list-components` prints,
  numbered by lowest atom index, so stable for a given input file;
- `monitor_selection = "resname LIG and chain L"`: atoms of the input
  structure in boonza's selection language (msys's), with its atom and
  residue names; the selected atoms are the target.

A missing or wrong choice stops a new run before anything is built, and
leaves the work directory as it was. The pocket is the
receptor's heavy atoms within `pocket_cutoff_nm` at the start of production
(`pocket.json`). Production stops after `confirmation_checks` checks in a row
with no target-pocket pair within `contact_cutoff_nm` and a minimum distance
above `detach_cutoff_nm` (periodic distances). Each check is a line of
`monitor.csv`, and `status.json` says `detached` as well as `running` and
`target_reached`. A detached run stays stopped when resumed unless early stop
is turned off or a larger `production_ns` is given.

Under Martini the receptor is found by its backbone beads, the three
distances default to 0.8, 0.7 and 1.2 nm rather than 0.5, 0.5 and 0.8 since a
bead is wider than an atom, and the monitor looks every 0.2 ns for three
checks in a row ([Martini runs](#martini-runs)).

### status.json

Every run writes it, watched or not, beside each checkpoint — so it is never
newer than the checkpoint it describes, and one file answers "has this
finished, and where is it" for a whole array of runs:

```json
{"outcome": "running", "target_production_ns": 500.0,
 "final_production_time_ns": 128.0, "final_production_step": 64000000,
 "early_stop_enabled": false}
```

`outcome` is `running`, `target_reached` or `detached`. With early stop the
record also carries `ligand_id`, `component_id` and
`consecutive_detached_count`; without it those are left out rather than left
empty, so the file never implies a target that was never watched. A run that
was watched and is resumed without early stop keeps what it found and says
`early_stop_enabled: false`.

### Repeating a run

`seed` is given to the initial velocities, to the integrator and to the
barostat, which draws its volume moves from a generator of its own. With the
same seed and the same input, a run repeats itself exactly — but only when
the forces are summed the same way each time, which on the CPU platform means
one thread (`OPENMM_CPU_THREADS=1`). With several threads the summation order
varies, and a trajectory diverges from its twin within a picosecond however
it is seeded.

## Output files

| File | |
|---|---|
| `input.*` | the input structure |
| `solvated.dms` | the solvated system with its force field (inspect it with `boonza.describe`, compare it with `boonza diff`) |
| `solvated.pdb`, `solvated.mae` | the same structure, with bonds and box |
| `components.json` | the molecules of the input and their atoms in the simulation |
| `gaff2/`, `gaff2_patch/` | AmberTools files and the GAFF2 patch, when ligands were found |
| `covalent_*.png` | a 2D drawing of each covalent adduct: blue atoms keep protein types, orange ones are GAFF2 |
| `equilibration.dcd`, `equilibration.csv` | equilibration |
| `equilibrated.dms`, `.pdb`, `.mae` | the structure production starts from |
| `trajectory.dcd`, `state.csv` | production (step and time start at 0) |
| `final.dms`, `.pdb`, `.mae` | the latest coordinates |
| `checkpoint.chk`, `system.xml`, `integrator.xml`, `final.toml` | for restarts |
| `performance.csv` | where the wall time went |
| `view.dms`, `view.mae` | a Martini run: the system without its elastic network, which a viewer would otherwise draw as a hairball; same atoms, same names, same order, so the trajectory lines up with it. Its cts say so, and `boonza md` refuses to run it. A SIRAH run writes none -- it has no network to leave out |
| `dihedral_restraints.csv`, `.png` | with backbone restraints |
| `position_restraints.csv` | with position restraints: every held atom and its anchor |

A snapshot goes out in three formats because they are not equivalent. The
`.dms` keeps every atom where it sits and every decimal, so it is the one to
measure against: read its coordinates onto the built system by index and they
belong to the atoms you think they do. A `.pdb` rounds to 0.001 Å, and a `.mae`
moves pseudo particles to the end of the system -- Desmond holds them in a
block of their own -- so a Martini system with a tryptophan virtual site comes
back in a different order, and a `.mae` of one also leaves Martini's two angle
forms behind (it does carry the virtual site). None of the three carries the
force field: they are coordinates and bonds, for looking at and for measuring.
`solvated.dms` is the parameterized system, and `checkpoint.chk` is what a
restart reads.
| `status.json` | how far the run got, and how it ended |
| `pocket.json`, `monitor.csv` | with early stop |

Each run prints the system (particles, waters, ions, constraints, forces,
box, nonbonded method) and the platform with its properties before it
integrates.

## Installing

OpenMM is a dependency of boonza. For GAFF2 ligands, AmberTools comes from
conda-forge; `install.sh` makes a conda environment with both
(`environment.yml`) and installs boonza into it:

```bash
bash install.sh --cuda 12.6                # for GPU nodes whose driver supports CUDA 12.6
bash install.sh --cuda none --openmm 8.2   # without CUDA: run with --platform OpenCL
conda activate boonza
```

Give `--cuda` the release the GPU nodes' driver supports (`CUDA Version` in
`nvidia-smi` on one of them). Without it, conda picks one from the machine
running the installer, often a login node, and older GPU nodes then fail
with `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`. conda-forge builds OpenMM for CUDA
before 12.6 against NumPy 1 only, which boonza cannot use, so for an older
driver install with `--cuda none` and run on the OpenCL platform, which the
driver compiles for itself.

numpy stays below 2.4, whose builds need x86-64-v2 CPUs that older HPC nodes
lack. `pip check` still reports that four Python tools bundled with AmberTools
(proprep, ndfes, fetkutils, edgembar) ask for numpy below 2; boonza does not
use them, and antechamber, sqm, parmchk2 and tleap do not use numpy.
