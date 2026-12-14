# Ligands swimming around a protein (`boonza swim`)

`boonza swim` sets up many simulations in which copies of ligands swim in the
water around a protein, from a ligand library too large for one simulation:

```bash
boonza swim protein.pdb --ligands library.sdf --types 5 --copies 3 \
    --workdir swim --dihedral-restraint ss --repulsion --production-ns 100
```

With N ligands and `--types` k, there are N // k simulations of k ligand
types each; the ligands left over join the last simulations, one each (500
ligands and k = 5: 100 simulations of 5; 501: the last has 6; 502: the last
two have 6). Each simulation holds the protein and `--copies` copies of each
of its ligand types.

Every simulation is a [`boonza md`](md.md) run, so all its options apply to
all of them (force fields, HMR, lengths, intervals, platform, ...), and each
one resumes like any `boonza md` run. The defaults are `boonza md`'s too,
so nothing is restrained and nothing repels unless you say so. What swim adds
is the right selection when you do ask: `--dihedral-restraint ss` holds the
protein's helices and sheets but sets
`dihedral_restraint_selection = "not chain LIG"`, so peptide ligands swim
free, and `--repulsion` keeps the ligand copies apart (see below).
`--dihedral-restraint-reference crystal.pdb` holds the protein at that
structure's angles and secondary structure instead of the input's, as in
`boonza md`. `--position-restraint` is carried to every run as written, with
nothing left out for you: `'chain A and name CA'` holds the protein and lets
the ligands swim, `'name CA'` would hold peptide ligands too (in a
coarse-grained swim, `'name BB and not chain LIG'`).

`--ligands` takes a file of your own (SDF or DMS), or the name of a probe
library boonza builds (`SingleAminoAcid18`, `SingleAminoAcidSideChain18`,
`Dipeptide105`, `Dipeptide196`).
`SingleAminoAcidSideChain18` is the same 18 amino acids without their backbone.
In Martini and SIRAH that leaves the side-chain beads (no BB; no GN, GC or GO),
each probe carrying its side chain's charge. All-atom, each is a small molecule
for GAFF2 (or `--ligandff`): the side chain from CB, as at pH 7 (butylammonium,
acetate, methanol, ...). Phe, Tyr, Trp and His are benzene, phenol, indole and
imidazole, without CB, and proline is a neutral pyrrolidine.
In an all-atom swim each probe is capped, ACE to NME, with its side chains
charged as the coarse-grained probes' are (Arg and Lys +1, Asp and Glu -1,
His neutral), so every residue is one the protein force field has a template
for: the probes take the protein's parameters and need no GAFF2.
boonza ships no fragment library:

```bash
boonza swim protein.pdb --ligands ~/my_fragments.sdf --types 5 --copies 3
```

The ligands are chain `LIG`. A ligand of one residue takes its own name as
the residue name — an SDF record's title line, its `_Name`, so a fragment
library keeps its catalogue IDs (`FRAG000101`) — and each copy has its own
residue number; a record without a name falls back to `LIG`, and peptide
ligands keep their residue names (ACE, ALA, ...). `sim_NNN/ligands.csv` says
which residue numbers are which ligand and copy.

Names of any length survive in `input.dms` and in MAE files, but a PDB
written later (`solvated.pdb`, `final.pdb`) cuts a residue name to four
characters and a chain name to one, so `FRAG000101` shows there as `FRAG`
and fragments sharing a prefix become indistinguishable. `ligands.csv` and
the DMS files remain authoritative.
`boonza swim` writes:

| File | |
|---|---|
| `sim_000/`, `sim_001/`, ... | `input.dms` (the protein and the placed ligands), `ligands.csv` (which residues are which ligand) and `md.toml` (the settings); the run itself goes to `md/` |
| `simulations.txt` | one `boonza md --config .../md.toml` command per simulation |
| `assignment.csv` | the ligands of each simulation, with each one's highest similarity to another in the same simulation |
| `ligands/L000/`, ... | each ligand as placed, and its force-field patch |

Run the simulations as a job array, one line of `simulations.txt` each
(`sed -n "${SLURM_ARRAY_TASK_ID}p" boonza_swim/simulations.txt | bash` with
`--array=1-100`), or all here, one after another, with `--run`.

## Which ligands share a simulation

Similar ligands are kept apart, and the split is deterministic (the same
library always gives the same simulations):

1. Morgan fingerprints (radius 2, 2048 bits) of the ligands are clustered
   (Butina, Tanimoto distance 0.65), and the ligands are dealt round-robin in
   cluster order, so the members of a cluster go to different simulations.
2. Ligands are then swapped between simulations while a swap lowers the total
   Tanimoto similarity within simulations (for libraries of up to 5000
   ligands). On four homologous series of four (alcohols, amines, acids,
   alkylbenzenes) into four simulations, each simulation gets one of each.
3. Ligands with the same bond graph (stereoisomers, repeated entries) never
   share a simulation: their templates could not be told apart.

## Force fields of the ligands

Each ligand is parameterized once, and simulations share the result:

- A ligand from a DMS file that has a force field keeps it: its parameters
  become a template with a type per atom. It must use 12-6 Lennard-Jones with
  arithmetic/geometric combining and the 1-4 scaling of the protein force
  field (checked); CMAP, Urey-Bradley terms and virtual sites are refused.
- Otherwise the ligand is first matched against the protein force field. A
  peptide made of standard residues (with ACE/NME caps or charged termini)
  takes it; from an SDF file, which has no residues, the molecule is cut at
  its peptide bonds and taken as a peptide only if every piece is a standard
  residue, so drug-like molecules with amides stay whole.
- What the force fields cannot match gets GAFF2 with AM1-BCC charges
  ([Ligands](ligands.md)), several ligands at once with `--jobs`. Each
  ligand's GAFF2 types and templates carry its code (`c3~L017`), so ligand
  patches never collide.
- A ligand that is only part peptide stays whole and GAFF2, unless
  `--pseudopeptide` is given: then the amino acids inside it take the protein
  force field, CMAP included, and `ligands/<code>/pseudopeptide_*.pdf` shows
  which atoms did ([Ligands](ligands.md#pseudopeptides)).

Results are kept in `ligands/`; running `boonza swim` again reuses them and
leaves simulations that have started alone.

## Keeping the ligands apart

Ligand copies at these concentrations tend to stick together. `--repulsion`
keeps the ligands of each simulation apart: they get their own chain, `LIG`
(`LIG2`, ... if the protein uses `LIG`; PDB files, with one-letter chains,
shorten it), and each simulation's settings then say
`repulsion_selection = "chain LIG"`, a `boonza md` setting. Heavy atoms of
different ligand molecules (copies of one ligand included) then feel a
flat-bottom wall, E = k (d0 - r)^2 for r < d0, with d0 =
`repulsion_distance_nm` (0.5 nm; touching carbons sit at about 0.37 nm) and
k = `repulsion_kJ` (500 kJ/mol/nm^2, about 8 kJ/mol per heavy-atom pair at
contact). Nothing changes within a molecule or between ligands and the
protein or water. It is a force of the OpenMM system, so restarts keep it.
Without `--repulsion` nothing repels, as in `boonza md`.

## Placing the ligands

The box is a cube of the protein's largest extent plus twice `padding_nm`.
Each copy gets a random orientation and a random position in the box, at
least `--clearance` Å (3) from the protein's and the other ligands' heavy
atoms. Placement is seeded by `seed` and the simulation's number, so it is
reproducible. The box is then filled with water and ions as `boonza md` does.

## Coarse-grained probes (`--model martini3`, `--model sirah`)

Neither Martini nor SIRAH has a general way to parameterize a small molecule,
so a coarse-grained swim uses **dipeptides** as probes instead of a ligand
library: every amino acid is already parameterized, so a probe needs nothing
new.

```bash
boonza swim protein.pdb --model martini3 --production-ns 500
boonza swim protein.pdb --model martini3 --probes RR EK FF --types 3 --copies 6
boonza swim protein.pdb --model sirah --production-ns 500
```

The probes are the same 105 in either model, so a surface mapped in one reads
against the other; what differs is the resolution and how the protein is held.

- **The probes** are the 105 dipeptides of 14 residues: Arg, Gln, Glu, His,
  Ile, Leu, Lys, Met, Phe, Pro, Ser, Thr, Trp and Tyr. Ala, Gly and Val are
  too small to say much, Asp and Asn are left to Glu and Gln, and Cys is
  left out. XY and YX are one probe: they differ only in which backbone bead
  carries which side chain. `--probes` takes a list instead.
- **Each probe is free**: no secondary structure, no side-chain corrections
  and no elastic network. Both ends are neutral (SIRAH's `Neutral` termini),
  so only the side chains carry charge — Arg and Lys +1, Glu −1, His neutral,
  as at pH 7, and the two models agree probe for probe. Its residues take the
  probe's own name (`EK`), so the analysis can tell probes from protein, and
  they share chain `LIG` (`LIG2`, ... if the protein uses it), as an all-atom
  swim's ligand library does. In the topology the molecule is `probe_EK`, since
  a probe named `KW` would otherwise be SIRAH's potassium.
- **The protein** is held with an elastic network in either model, which keeps
  its fold while its side chains move (`--no-elastic` leaves it out). Martini
  builds its rubber bands into the topology as it martinizes; SIRAH, sirahized,
  has none to build, so the swim writes `elastic_network_selection = "name GC
  and not chain LIG"` into `md.toml` and the run springs those alpha carbons
  itself -- the probes carry `GC` beads of their own and are left out of it.
  (A SIRAH run of its own holds every `GC` bead; only a swim has probes to
  leave out. An `md.toml` written before this keeps running without a network:
  a run started from a settings file does only what the file says.)
  SIRAH also holds its backbone with torsion terms of its own, so it needs no
  dihedral restraints (`--termini` chooses its chain ends). The protein is free
  to tumble; the analysis superposes the frames.
- **Simulations** hold `--types` probes (10) with `--copies` each (5), so
  the 105 probes are spread over 10 runs of about 50 probe molecules, near
  0.1 M. Probes are dealt round robin, so each run holds a spread of
  chemistry rather than all the Arg probes together.
- **Repulsion is on by default** here, unlike an all-atom swim: probe
  clusters would otherwise read as hotspots. It is `repulsion_selection =
  "chain LIG"`, the same setting the all-atom swim writes. `--no-repulsion`
  turns it off.
- **`--dihedral-restraint bb` or `ss`** (Martini) holds the protein's
  BB-BB-BB-BB torsions, as in an all-atom swim it holds phi and psi; the
  probes are left free. It is worth adding when the protein is built without
  an elastic network (`--no-elastic`), since Martini leaves loops free. A
  SIRAH run takes no dihedral restraints, having its own.
- **A cryptic pocket** is a reason to pass `--no-elastic`: a held fold cannot
  open one. SIRAH's backbone wanders 4-6.5 A without the springs, which is what
  found the cryptic sites in the apo set.
- **The water** is Martini's W beads, or SIRAH's WT4 with NaW and ClW ions;
  the box is filled as `boonza md` fills it for that model.

Each simulation directory holds the built system as `martini/cg.dms` or
`sirah/cg.dms` -- beads with every parameter on them, which is what the run
reads. With it go `md.toml`, and under Martini `view.dms` and `view.mae` (the
beads to look at: no rubber bands, names as the model has them, copied into the
run directory; a SIRAH swim writes none, having no network to leave out), and
`probes.json`, which records the probes so that the analysis needs no
selections of its own. `--gromacs` adds the GROMACS form of the same system
(`topol.top`, a molecule `.itp` each, `cg.gro`, and for SIRAH the force field
it includes), for running or checking a simulation there:

```bash
boonza sites --workdir boonza_swim/sim_*/md   # aligns on the backbone beads, probes as ligands
```

Martini's resolution is a bead (about 0.47 nm), so the maps say which
chemistry a pocket likes and where, not how a ligand poses in it. SIRAH is
finer — two to five beads a side chain, and its hydroxyl hydrogens are beads
of their own — so the same run says more about direction, for about twice the
beads (crambin in the same 5.2 nm box of water: 1016 beads in Martini, 1713 in
SIRAH) and PME rather than a reaction field.

### Reading a coarse-grained swim

```bash
boonza probes --workdir boonza_swim/sim_*/md -o probes.csv   # what each probe touches
boonza sites --workdir boonza_swim/sim_*/md                  # where probes gather, if they settle
boonza poses run/solvated.dms --traj run/trajectory.dcd --ligand "resname EK"
```

`boonza probes` is the one written for this. For every residue and every
probe it counts the frames in which they touch (any beads within `--cutoff`,
6 Å), pools runs, and prints the residues each **side chain** visits most,
with `--by probe` for the probes themselves and `-o` for the whole table as
CSV. `boonza.probe_contacts` is the same thing in Python.

`boonza sites` and `boonza poses` work too, and fill in what a
coarse-grained run needs: they align on, and build their pocket from, whichever
backbone beads the model has — `name BB` under Martini, `name GN GC GO` under
SIRAH — and `sites --workdir` takes the probes from `probes.json`, while
`poses` asks which probe to pose. But they answer a different question — where
a ligand *settles* — and Martini probes mostly touch and leave, so they often
find nothing where `boonza probes` still shows a clear preference.

`boonza probes` is not tied to a swim: `--probes RESNAME ...` names them, so it
reads any coarse-grained run, SIRAH's included, or molecules of your own.

### Looking at the sites

Besides `sites.pml` and `sites.tcl` (for a vizard or pizard session), the folder
holds what ChimeraX and boonza view need to draw it alone: `structure.mae` (the
structure the sites are measured in, without water, ions or probes, in the frame
of the maps), `sites.pdb` (an atom per site at its pocket's centre, residue number
its rank), `sites.cxc` (`open sites.cxc` in ChimeraX: the structure, the markers,
each pocket solid, the enrichment maps as hidden meshes, and the residues within
6 Å of site 1) and `sites.py`, a boonza view script:

```bash
cd sites/
boonza view structure.mae sites.pdb pocket1.dx pocket2.dx density.dx --script sites.py
```

which shows the residues within 6 Å of the best three sites as sticks in each
site's colour and centres site 1. `boonza sites` prints both commands for the
folder it wrote.

## Checking a run against a structure that has something bound

```bash
boonza sites --workdir run/md --holo 4qoc.mae       # score each pocket against its ligand
```

`--holo` takes a crystal structure of the same protein with a ligand in it. Its
backbone is superposed on the run's by sequence — residue names the models
invent are understood, so SIRAH's `sC` and Martini 2's `HSD` pair with a
`CYS` and a `HIS` — the ligand is carried along by the same transform, and every
site is then scored against it:

| column | what it is |
|---|---|
| `DCA` | the pocket's centre to the nearest ligand heavy atom, in Å; pocket benchmarks count a hit within 4 |
| `DCC` | the pocket's centre to the ligand's centroid, in Å |
| `LVC` | the share of the ligand's volume inside the pocket — whether it holds the binding mode rather than merely abutting it |
| `PVN` | the share of the pocket within 2 Å of the ligand |
| `fill` | √(LVC × PVN) |
| `DPA` | DCA from where the ligand sat *most* rather than the middle of where it sat: the mean of the busiest cell of the site's own density. The two agree on a round pocket; on a long one, or one merged with a neighbour, the centre sits between the lobes and DPA does not |

These are boonza cavity's columns, with its names, order and meaning
(`pockets.csv`): `sites.csv` starts with `rank` (from 1, as the
`pocket<rank>.dx` maps and the viewer scripts number them), `V` (the pocket's
volume, Å³), then `DCA`, `DCC`, `LVC`, `PVN`, `fill`, the pocket's centre
(`centre_x/y/z`, the point DCA and DCC are measured from) and `occupied` (the
share of frames a probe sits in it, where cavity's `occupancy` is the share a
pocket is open in); the site's own columns follow. LVC and PVN are measured as
cavity measures a pocket, the pocket's cells as cubes
(`boonza.pockets.overlap.volume_overlap`).

The ligand is found by itself (the largest residue that is neither protein nor
nucleic nor solvent nor a buffer salt); `--holo-ligand` names it instead.
`boonza.dca`, `boonza.dpa` and `boonza.dcc` measure from a `Site` or any set of
points in Python, and `boonza.known_ligand` does the superposing. DPA is reported beside DCA and never in place of it: the published
benchmarks are quoted on DCA, so that is the number to compare with.

A structure with several copies of the protein is fitted on the one its ligand
sits in, by the lowest RMSD of those that hold it. Where the ligand is written
as a chain of its own, as Maestro writes one, no chain holds both, so the fit
goes to the protein chain the ligand is nearest -- which is the copy it binds,
and not necessarily the one that fits best. `sites.json` then names the chain
it came from (`ligand_chain`) and how far it sat from the chain it was paired
with (`ligand_apart_A`), so a structure that pairs oddly says so.

`sites.json` also carries a `settings` block: every option the numbers depend
on, resolved rather than as typed, since the gates fill in from their defaults
and the temperature and the frame interval are read from the run itself. Two
`sites.csv` written with different `--buried` are otherwise the same columns
with different numbers in them, and nothing in the file says which is which.

```python
json.load(open("sites.json"))["settings"]["buried"]  # 0.6, not None
```


`sites --features` works on beads too. RDKit types a ligand's atoms, and a
bead has no element or valence to read, so a Martini probe is typed by what
its beads stand for instead:

| residue | bead | families |
|---|---|---|
| Arg, Lys | the charged bead | cation, donor |
| Glu (Asp) | the charged bead | anion, acceptor |
| Ser, Thr | the hydroxyl bead | donor, acceptor |
| Gln (Asn) | the amide bead | donor, acceptor |
| Tyr | the phenol bead | donor, acceptor |
| Trp | the indole NH bead | donor |
| His | one ring nitrogen each | donor (ND1-H), acceptor (NE2) |
| Phe, Trp | the ring | aromatic, hydrophobe |
| Tyr, His | the ring | aromatic |
| Ile, Leu, Val, Met, Pro, Cys, Ala | the side-chain bead | hydrophobe |

A group that both donates and accepts carries both families, as RDKit's
definitions give a hydroxyl both. Histidine is the one place Martini is more
precise than "both": its two ring nitrogens are separate beads, so the donor
and the acceptor are told apart.

The backbone is left out: every probe carries the same amide backbone, and
typing it would mark everywhere any probe went. `--feature-backbone` puts it
back in (donor and acceptor).

**SIRAH is finer here**, and its own type names say what each bead is, so its
table (`boonza.sirah.features`) needs no guessing either:

| group | beads | families |
|---|---|---|
| Ser, Thr hydroxyl | `BOG` the oxygen, `BPG` its hydrogen | acceptor **and** donor, separately |
| Tyr phenol | `BCE2` the oxygen, `BCE1` its hydrogen | acceptor, donor |
| Trp indole | `BNE` the nitrogen, `BPE` its hydrogen | acceptor, donor |
| His ring nitrogens | the protonated one is the positive one | donor, acceptor, by charge |
| Lys, Arg | the charged nitrogen beads | donor, cation |
| Asp, Glu | the carboxyl oxygen beads | acceptor, anion |
| Phe, Tyr, Trp, His | the ring beads | aromatic, at their centre |

Where Martini has one bead that must be called both donor and acceptor, SIRAH
gives the hydroxyl's oxygen and its hydrogen a bead each, so the two features
sit a bond apart. On crambin the table finds 17 donors, 17 acceptors, 29
hydrophobes, 6 cations, 6 anions and 3 aromatics — its Phe13, Tyr29 and Tyr44.

The names are SIRAH 2.2's, plus the protonated histidine of 2.4 (`sHp`). A
topology built by tleap carries that release's own names throughout; rather
than quietly find nothing, `--features` refuses and says so.
