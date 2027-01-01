# Martini coarse-grained proteins

`boonza.martinize` turns an all-atom protein into Martini beads and their
topology — Martini 3 by default, Martini 2.2 with `forcefield="martini22"` — as
martinize2 does, and the result runs in OpenMM with the energies GROMACS gives
it. GROMACS isn't needed at any step.

```python
import boonza
from boonza.martini import OPENMM_OPTIONS, solvate

s = boonza.load("protein.pdb")
m = boonza.martinize(s, elastic=True)  # beads, topology, bead positions (Å)
m = solvate(m, salt=0.15)  # Martini water and NaCl around it
m.save("cg")  # topol.top, cg.gro, cg.dms, and topol/: every file the topology includes
cg = m.system()  # a boonza System with Martini parameters
topology, system, positions = boonza.to_openmm(cg, **OPENMM_OPTIONS)
```

```bash
boonza martinize protein.pdb cg --elastic --solvate   # the same, from the command line
boonza martinize protein.pdb cg --go-map contacts.out # a fold held by native contacts
```

The bead types' nonbonded parameters come from the Martini release file
`martini_v3.0.0.itp`, and the lipids and sterols from theirs. boonza carries
the Martini 3.0.0 release (cgmartini.nl, 2021-03-29) in
`boonza/data/martini/params`, so nothing needs downloading. A saved folder
is whole: beside `topol.top` it has `topol/`, with the molecules' `.itp`
files, `solvent.itp` and a copy of each parameter file the topology includes
(Martini's own, 16 MB for Martini 3, and the lipids'), all named as
`topol/NAME`. Set up on a laptop and copied to a cluster, it runs there with
boonza or GROMACS, whatever boonza the cluster has. (A topology from before
this, which names boonza's files by where the laptop had them, still loads
elsewhere: boonza reads a `…/boonza/data/…` file it cannot find from its own
copy.) The files themselves:

```python
from boonza.martini import parameters, NONBONDED, LIPIDS

parameters()  # every file carried
parameters(NONBONDED)  # martini_v3.0.0.itp
parameters(*LIPIDS)  # the lipids of the 2021 release
```

Martini 3's lipids (`LIPIDS`) are the 113 of the 2021 release. The **Martini 3
lipidome** (Pedersen et al., ACS Central Science 2025,
doi:10.1021/acscentsci.5c00755; `params/lipidome`, from
github.com/Martini-Force-Field-Initiative/M3-Lipid-Parameters, unchanged) is
a second set for the same beads, `martini3.lipidome` (`LIPIDOME_LIPIDS`): some
690 lipids — sphingomyelins, ceramides, PI, cardiolipin, ether lipids,
plasmalogens and glycerides beside the PC, PE, PS, PG and PA of every tail —
with refined bonded parameters. Ask for it by that name: `--lipid-itp
martini3.lipidome` with `boonza md --solvate membrane`, "Martini 3, lipidome"
in the viewer's Membrane Builder, `lipid_files("martini3.lipidome")` in
Python. The protein, water and ions are Martini 3's either way.

The two are kept apart because they are not the same lipids. 86 names are in
both with other parameters — a lipidome POPC bilayer built here settles at
61 Å² a lipid in GROMACS (310 K, 100 ns), where the 2021 one is 64 or more —
and a name is not always the same molecule: DLPC is dilauroyl PC in 2021 and
dilinoleoyl PC (2021's DIPC) in the lipidome, and 42 other names moved
likewise, so check a lipid's tails (the Membrane Builder draws them) before
carrying a composition over. 27 of the 2021 names are in the lipidome under
no name at all.

The lipidome has no lysolipid. boonza adds two of its own, in
`boonza_martini3_lysolipids.itp`: `OPS`, 18:1 lysoPS, made of the PS head of
the lipidome's DOPS and one arm of its 3,3'-BMP (a glycerol with a free
hydroxyl and one oleoyl ester), with the lipidome's parameters for both; and
`PPS`, 16:0 lysoPS, the same with the palmitoyl tail of the lipidome's DPPS (a
small bead and three regular ones, all saturated). `OPS`
runs and stays in a bilayer as a minor component; both are **not validated**
against all-atom simulation or experiment: use them for a qualitative picture,
a few percent in a bilayer, not as a leaflet of its own (lysolipids form
micelles).

Give a path of your own wherever one is taken — `m.system("…/martini_v3.0.0.itp")`,
`--martini-itp`, `--lipid-itp` — to use another version, or a lipid boonza does
not carry. **Please cite** the parameters: PCT Souza et al., *Nature Methods*
18, 382-388 (2021), DOI 10.1038/s41592-021-01098-3.

## Martini 2

Martini 2 comes too — `martini_v2.2.itp`, `martini_v2.0_ions.itp` and the
2015-06 lipid collection `martini_v2.0_lipids_all_201506.itp` — for the lipids
and systems that were never ported to Martini 3. `bilayer` and `solvate` build
either version; `martini=2` picks the water and ions written beside the lipids,
and the parameter file the topology includes:

```python
from boonza.martini import LIPIDS_FOR, bilayer, parameters

itps = [str(p) for p in parameters(*LIPIDS_FOR[2])]
m = bilayer(itps, {"DPPC": 1}, size=60.0, martini=2, salt=0.15)
m.save("cg")  # topol.top, cg.gro: GROMACS can run them
```

```bash
boonza md --model martini2 --solvate membrane --upper "DPPC:1" --size-nm 6 \
    --barostat membrane --workdir run
boonza md --model martini2 --solvate membrane --upper "DPPC:1" --box-nm 6 \
    --barostat membrane           # built and run in one command
```

Martini 2 defines its water and ions upstream, so boonza includes them instead
of writing a `solvent.itp` whose moleculetypes would clash — Martini 3's
parameter file holds no moleculetype at all, so there boonza writes one. Such a
bilayer matches GROMACS 2024.6 term by term, to a potential of -67283.37
against -67283.4 kJ/mol, and a plain 128-DPPC topology read from disk to
-28760.11 against -28760.1.

`martinize` builds either version — `boonza martinize in.pdb cg --model
martini2`, or `martinize(s, forcefield="martini22")` — from vermouth's files for
that version, and `--model martini2` on `boonza md` or `boonza swim` maps a
protein the same way before running it. A topology you already have
(martinize2's, say) still runs as it did: `boonza md cg/topol.top --model
martini2`.

Martini 2.2 is not Martini 3 with other numbers. It leans on secondary
structure, where Martini 3 does not: its backbone bead changes type and its
terms change with the fold, so the DSSP string is part of the topology. Its
residues are CHARMM's — `HSD`, `HSE`, `HSP`, and no `HIS` — and boonza renames
them, because martinize2 given a residue called `HIS` builds the `HSD` block but
leaves the name, which `martini22`'s `protein_resnames` macro does not list, so
every link skips that residue and the backbone comes out severed there. It also
cuts the residues differently: a tryptophan's two rings are split along another
line and a phenylalanine's is read in another order, so each version has its own
mappings (`boonza/data/martini/mappings/<version>`). Nothing holds a bead placed
by the wrong version's rules in a ring its constraints can satisfy, and a run
started from one dies with a NaN a few steps in. Martini 2 has no mapping for a
protonated aspartate or glutamate or a neutral lysine, and boonza says so and
leaves the residue charged.

The two versions must never be mixed in one system: their bead types share names
and mean different things, and boonza refuses a Martini 3 protein in a Martini 2
membrane rather than building it.

**Please cite** Martini 2: SJ Marrink et al., *J. Phys. Chem. B* 111,
7812-7824 (2007), and L Monticelli et al., *J. Chem. Theory Comput.* 4,
819-834 (2008).

## Cofactors it has no residue for

A structural zinc, an ADP, a heme: Martini has no block for any of them, so
`martinize` refuses the structure rather than quietly dropping them.

```bash
boonza martinize protein.pdb cg --cofactors        # hold them as inert beads
```

`--cofactors` (or `cofactors=True`) maps each one as **one uncharged apolar bead
per heavy atom** — an alanine's side chain in Martini 3, the apolar bead Martini
2 builds one from, since Martini 2's alanine is a single backbone bead with no
side chain at all. Each bead carries its atom's own mass, every pair inside the
cofactor is excluded, its shape is held by bands between the beads, and each bead
is tethered to the backbone beads within `cofactor_reach` of it. Any coordination
the structure shows — anything within 2.6 Å, which a metal is well inside and a
passing contact is not — is bonded too, and that bond is made before the
molecules are split, so a zinc holding two loops together becomes a crosslink
rather than landing in a moleculetype of its own where nothing could bond it.

How hard and how far can be asked for:

```bash
boonza md protein.pdb --model martini3 --cofactors \
    --cofactor-kJ 700 --cofactor-nm 1.2      # the defaults
boonza md protein.pdb --model martini3 --cofactors --no-cofactor-anchors
```

`--cofactor-kJ` is the force constant every one of those bands is written with,
in kJ/mol/nm², and it is the rubber bands' own default: the two hold the same
kind of thing. `--cofactor-nm` is how far a bead may reach for a backbone bead
to tie itself to. It is wider than `--elastic-nm` on purpose — a rubber band
joins two beads of one chain, a tether crosses a pocket, whose walls are
further off than the next residue. `--no-cofactor-anchors` drops the tethers
and leaves the cofactor free to move where it sits: its own shape is still
held, since without that it scatters on the first step, and so is any
coordination the structure shows, that being a bond rather than a guess at one.

`--cofactor-side-chains` lets the tethers reach side-chain beads too, which is
what a ligand is actually in contact with. It holds the cofactor better and
holds the pocket with it. Over three replicates of a benzamidine in a thrombin,
2 ns each, aligned on the pocket's own backbone:

| | ligand drift (Å) | pocket side-chain RMSF (Å) |
|---|---|---|
| no tethers at all | 4.20 ± 0.84 | 1.43 ± 0.13 |
| backbone only (default) | 1.96 ± 0.19 | 1.30 ± 0.20 |
| **with side chains** | **1.20 ± 0.84** | **0.78 ± 0.03** |

Both halves of that are the point, which is why it is a flag rather than the
default: banding the pocket wall to the thing sitting in it cut the lining side
chains' mobility by 40 per cent, in every replicate. Ask for it when the run is
a positive control and the ligand has to stay put; leave it off when what the
pocket does is the measurement. One ligand on one target, so take the ordering
rather than the numbers.

All four reach `boonza swim`, and SIRAH, which holds a cofactor the same way.

**An ion Martini has, it uses.** A cofactor of one atom whose residue name
matches an ion in the bundled parameters takes that ion instead of the inert
bead — a calcium is `SD` and +2 under Martini 3, `Qd` and +2 under Martini 2,
with the ion's own mass — and the coordination is bonded on top: the charge the
model knows, plus the crosslink it does not. Martini has no zinc and no
magnesium, so those keep the inert bead and the bonds both. Only a single-atom
residue is eligible, so nothing polyatomic can pick up a charge by a name
collision, and a single bead gets no tether cage: a point cannot deform, so the
coordination alone fixes it.

**The bands are dense, and that was measured rather than reasoned.** Three points
fix a rigid body, so a few bands ought to do — and they do not, because the bands
are soft. On a heme over 5 ps, banded to two neighbours each and tethered twice,
it strays 12 Å; and its own shape drifts just as far, which is the tell. A body
of *n* beads wants about 3*n*−6 independent bands to be rigid — 123 for a heme's
43 — where two per bead gives 56, many of them redundant around a ring. Tethers
cannot hold a shape that will not hold itself.

How far the tethers reach is then the lever:

| `cofactor_reach` | bands | the heme strays | its shape drifts | backbone rmsf near it |
|---|---|---|---|---|
| 9 Å | 688 | 2.27 Å | 2.12 Å | 0.30 Å |
| **12 Å** (default) | 1718 | **1.20 Å** | **0.97 Å** | 0.24 Å |
| 15 Å | 3028 | 0.88 Å | 0.57 Å | 0.22 Å |
| 20 Å | 4751 | 0.59 Å | 0.47 Å | 0.20 Å |

Twelve is where the returns fall off: the cofactor is held inside a bead's own
radius and the protein around it is stiffened least. Stiffening it *is* the cost —
you are trading some local flexibility for a cofactor that stays where it was
put. And the bands have to stay soft: at 700 kJ/mol/nm² (`cofactor_fc`, the
elastic network's own) this is stable, while dense *and* stiff blew up on the
first step.

This is deliberately a statement about **volume and nothing else**: probes cannot
enter the room the cofactor takes, and no charge or chemistry is invented for it.
It also cannot distort the fold, which the bands and the elastic network hold.
Measured on a phospholipase with two structural calciums, through the ramp to
20 fs and 5 ps of production, the cofactor holds to 1.7–2.1 Å of where the
structure put it while the protein moves 1.1 Å rms — less than a bead's radius.

Under SIRAH the metals need none of this: it maps a zinc, a calcium and a
magnesium to ions of its own, with real parameters. What it does not give them is
any bonded term, an ion being one bead of its own moleculetype — so a structural
zinc came out as a bead that simply diffuses away, and a zinc finger had nothing
holding its loops together. boonza now bonds a *coordinated* ion to whatever holds
it, keeping SIRAH's own type and charge; an ion in solvent has nothing within
2.6 Å and stays the free ion it is.

Two things it will not do:

- **It will not treat a residue of the chain as a cofactor.** A D-amino acid or a
  modified residue has a backbone, and mapping it inert would throw away a side
  chain in the middle of a protein, so it is refused by name instead.
- **It warns when the cofactor is not buried.** Buried is the case this is honest
  for: nothing can reach the cofactor, so nothing reads its missing chemistry. One
  sitting in solvent can be reached, and a probe will settle on an apolar bead
  where a phosphate or a charge belongs. Fewer than eight protein heavy atoms
  within 5 Å is the test; a coordinated metal has twenty or more.

A cofactor with parameters of its own deserves them instead: include its `.itp`
and leave it out of the selection. boonza carries Martini 3's nucleobases and a
library of rings and heterocycles to build one from, and both versions have a
divalent cation (`CA`) for a calcium that really is a free ion in a site.

## A fold held by native contacts

An elastic network spans every pair of backbone beads in range with a rubber
band at a fixed length, so the fold it holds is the one that arrived: it
cannot unfold, and it cannot open. A **Go model** puts a Lennard-Jones well
on each pair of residues that touch in the structure instead, so the fold is a
minimum rather than a constraint — a contact can break and come back, and a
pocket can breathe.

```python
m = boonza.martinize(s, go=True)  # instead of elastic=True
m = boonza.martinize(s, go="contacts.out")  # or from a map of your own
```

```bash
boonza martinize protein.pdb cg --go
boonza md protein.pdb --model martini3 --structure-bias go
```

The contacts come from a **contact map**, not from a distance rule, and boonza
computes one from the structure. A residue pair is in it when the two overlap
(OV) or when the RCSU surface rules call them a contact and the touching is
stabilising on balance (rCSU) — see
[the map itself](#the-contact-map) below. The map goes out as
`go_contacts.out` beside the topology, in the 18-column format the RCSU
program and the Martini contact-map server write
([doi:10.5281/zenodo.3817447](https://doi.org/10.5281/zenodo.3817447)), so it
can be read, kept, or handed back with `--go-map`.

A residue is named by its chain, its number **and its insertion code**, since
a number alone does not pick one out — an antibody's loop or a chymotrypsin
numbers several residues 100A, 100B, 100C. A map boonza keeps in hand carries
the code; the 18-column format has no column for one, so a map written for
such a structure is a record of it and not a map to give back to `--go-map`,
which says so when it is written and refuses the ambiguity when it is read.

`go=` also takes a map from somewhere else — that server, the RCSU program,
martinize2's `-go-write-file`, or one boonza wrote earlier. The residue
numbers in it are the structure's own, so it has to be the map computed for
this structure: matching contacts up by position would quietly pair the wrong
residues on anything numbered its own way, a chymotrypsin or a chain that
starts at 803.

Which pairs of a map become wells follows martinize2:

- the pair must be in the map,
- the two residues must be more than `go_res_dist` residues apart along the
  chain (3 by default) — what the bonded terms already hold is not the Go
  model's business,
- their backbone beads must be between `go_low` and `go_up` apart (0.3 and
  1.1 nm, both bounds strict),
- and the map must name the pair **both ways**. A contact is a statement about
  a pair, so one written only one way is one the map is unsure of, and the
  RCSU rules are not symmetric: whether A reaches B is asked of A's surface and
  of B's separately, and the two can disagree. On a fibronectin domain (1TEN)
  seven of 354 pairs are one-way, and dropping them is the difference between
  185 wells and 189.

A well sits where the pair is — sigma = d / 2^(1/6), so d is the minimum —
and is `go_eps` deep (9.414 kJ/mol). The wells are nonbonded terms between
**virtual sites**, one on each backbone bead, so they cannot be confused with
Martini's own interactions: the site carries the Go interaction and the bead
carries Martini's. Every residue gets a site whether a well reaches it or not,
as martinize2 does; a type with no pair simply never interacts. The topology
is written as martinize2 writes it, with the files it includes in `topol/`:

```
#define GO_VIRT                  ; as martinize2 writes it
#include "topol/martini_v3.0.0.itp"
#include "topol/go_atomtypes.itp"      ; one zero-interaction type per site
#include "topol/go_nbparams.itp"       ; [ nonbond_params ]: one line per well
#include "topol/molecule_0.itp"
```

**A Go model is Martini 3's.** `martinize(..., forcefield="martini22", go=...)`
and `--model martini2 --structure-bias go` are refused, for three reasons any
one of which would be enough. Martini 2.2's parameter file declares
combination rule 1, where the two numbers of a `[ nonbond_params ]` line are
C6 and C12 and not sigma and epsilon — a 9.414 kJ/mol well at 0.75 nm read
that way is a 0.012 kJ/mol well at 1.75 nm, eight hundred times too shallow
and past the cutoff. The same file carries moleculetypes of its own, after
which GROMACS will read no further `[ atomtypes ]`, so the topology does not
assemble at all. And martinize2 refuses the pair too: `-go -ff martini22`
raises `KeyError: 'M3_GO'`, its Go bead type being a Martini 3 one. Martini 2
holds a fold with an elastic network.

The beads a well joins are excluded from each other, so the well is the whole
of what acts between them. A Go model is what the elastic network would
otherwise be, not something to add to it: `--structure-bias go` turns the
network off, and `boonza md` refuses to be asked for both.

**A Go model makes the molecules one.** A residue pair that touches across two
chains is as native a contact as one inside a chain, and an interface deserves
to be held like any other part of the fold. The well itself would act whatever
molecule each of its sites is in, being a nonbonded term between atom types;
the exclusion that keeps it from doubling Martini's own attraction would not,
since `[ exclusions ]` is a section of one moleculetype. So the chains become
one moleculetype, which is what martinize2 does before it reads a contact map
at all, and the residues are renumbered through — each bead keeping the chain
and the number the structure gave it. Held per molecule instead, haemoglobin
would quietly lose 48 of its 545 wells.

This is the one place a Go model and an elastic network part company on
principle. A rubber band is a bond of one molecule and never joins two, so a
bound peptide keeps its own topology and can leave; a well is a minimum, so a
peptide held by one can still leave, and holding the interface costs nothing
that matters.

### The contact map

`boonza.martini.contact_map(system)` is the map on its own, and says more than
a distance would: two residues can be close and not touch, because something
else is in the way, and can touch without being close, across a gap a water
could not enter.

**Overlap (OV)** is the distance question: two atoms overlap when they come
within 1.24 times the sum of their van der Waals radii, the 24% standing for
the attraction between them.

**CSU** is the surface question — what each atom can still see. Every atom is
given a sphere of its own radius plus a water's (2.80 Å), sampled at 610
points (the 14th Fibonacci number, spread on a spiral), and each point is
awarded to the nearest atom whose own sphere covers it. A point an atom wins
is surface the two share, so the number of points one atom wins from another
is how much of it that atom touches. What the touching is worth comes from the
two atoms' chemical characters: a hydrogen bond, a hydrophobic or aromatic
contact, or an ionic bridge stabilises, and a pair whose characters disagree
destabilises. A residue pair whose stabilising points outnumber its
destabilising ones is an **rCSU** contact.

Both are atom-level questions summed over each residue pair, which is how the
RCSU program does it. The radii, the atom characters and the table that reads
a pair of them as a bond type are its own numbers, carried in
`boonza/data/martini/rcsu/protein_map.json`.

Two things worth deciding on purpose:

- **Which atoms the map is read over** (`atoms`, `--cg-selection`). Every chain
  is read together, so a contact across two of them counts as the structure
  shows it.
- **Whether a cofactor is in it.** An atom of a residue the tables do not hold
  — a haem, a nucleotide, a water — has no radius and no character, so it
  shares no surface with anything; but it is still in the way, and a point of
  a residue's surface it wins is surface that residue no longer shares across
  the pocket. On haemoglobin (1HHO), reading the map over the protein and its
  haem together takes a share of the surface of 161 residue pairs and ends
  nine contacts between residues altogether.

It is quick: about 20 ms for haemoglobin's 2192 atoms, some 55 times faster
than vermouth's own implementation of the same method, which is what makes
computing a map the ordinary way in rather than something to prepare.

## What martinize does

This is martinize2's method, run on vermouth's own data files: the residue
blocks, links, modifications and mappings of the version asked for (Apache-2.0,
in `boonza/data/martini`).

1. **Molecules.** Residues are joined by the structure's bonds between
   residues (CONECT and SSBOND records, for instance) and by vermouth's
   distance rule. Chains connected by a disulfide become one molecule, and a
   chain break splits a chain into two.
2. **Beads.** Each bead is the mass-weighted centre of the atoms its
   residue's mapping file lists. Hydrogens are identified by the atom they
   are bonded to, not by their names.
3. **Protonation and termini.** The hydrogens in the structure decide
   protonation, with the same modifications martinize2 uses:
   - Asp and Glu with a carboxyl hydrogen are neutral.
   - Lys with two amine hydrogens is neutral; with three, or none, it is charged.
   - His with hydrogens on both ring nitrogens is charged (`HIS-HP`), and
     with one on ND1 only it is the neutral δ tautomer (`HIS-HD`).

   Residue names such as HSD, HIE, ASH or LYN choose their own blocks.
   Termini are charged unless you pass `neutral_termini=True`. A terminus is
   a residue bonded to exactly one other residue.
4. **Secondary structure.** By default boonza's DSSP assigns it; pass `ss=`
   to set it yourself, one DSSP code per residue. The codes are converted to
   Martini's, where helices get start, end and short-helix codes. The
   backbone bonds, angles and dihedrals follow from them.
5. **Links.** Each link from the force field is applied wherever its pattern
   of beads matches, in file order: backbone terms by secondary structure,
   side-chain corrections (`scfix`), disulfides, and dihedrals for extended
   regions if you ask for them (`extdih`). Some parameters are measured from
   the structure, such as the phases of the side-chain dihedrals.
6. **Elastic network** (`elastic=True`). Backbone beads `elastic_lower` to
   `elastic_upper` Å apart get harmonic bonds, except those within
   `res_min_dist` residues of each other along the bonds (2 by default, as in
   martinize2). The force constant is `elastic_fc` kJ/mol/nm², optionally
   with martinize2's distance decay. A band is a bond of one molecule, so it
   never joins two of them: a peptide bound to a receptor keeps its own
   topology and can leave. `elastic_selection` narrows the network to some of
   the residues -- `"chain A"` holds the receptor and leaves that peptide free,
   which matters when the peptide is folded enough to pick up bands of its
   own and would otherwise be frozen in the shape it arrived in.

   Residues whose heavy atoms are too close to be unbonded are taken as
   bonded, as martinize2 does, which is how a peptide bond or a disulfide is
   found. Across two chains a disulfide is ordinary (insulin, an antibody),
   but anything else is almost always a clash, and it would quietly make the
   two one molecule under one network; boonza refuses that and names the
   atoms. A link that is real belongs in the structure's own connectivity,
   which is taken as given.

Options map to martinize2's flags. Distances are in Å here and in nm there:

| boonza | martinize2 |
|---|---|
| `ss="..."` / default | `-ss` / `-dssp` |
| `elastic`, `elastic_fc`, `elastic_lower`, `elastic_upper` | `-elastic`, `-ef`, `-el`, `-eu` |
| `go=True` or a contact map, `go_eps`, `go_low`, `go_up`, `go_res_dist` | `-go`, `-go-eps`, `-go-low`, `-go-up`, `-go-res-dist` |
| `elastic_selection` | none: martinize2 holds every molecule |
| `elastic_decay`, `elastic_power`, `elastic_min_fc`, `res_min_dist` | `-ea`, `-ep`, `-em`, `-ermd` |
| `cys="auto"`, `"none"`, or a distance | `-cys` |
| `neutral_termini` | `-nt` |
| `scfix=False`, `extdih=True` | `-noscfix`, `-ed` |

## Where boonza differs from martinize2

These cases are rare, and each difference is deliberate:

- **A residue with missing side-chain atoms.** A bead with no atoms has no
  position, so boonza raises an error listing every such residue.
  martinize2 writes NaN coordinates. Rebuild the missing atoms first (with
  PDBFixer or Modeller, for instance).
- **A histidine with a hydrogen on ND1 only.** boonza makes it the neutral
  δ tautomer. martinize2 first adds the HE2 of its reference histidine,
  which makes every HD1-carrying histidine charged.
- **Hydrogen names.** Any names work in boonza, because it reads hydrogens
  by their bonds. martinize2 needs names its reference residues know, and
  fails on others (boonza's own peptides name them H1, H2, ...).
- **A protonated acid's two carboxyl oxygens.** The contact tables give an
  aspartate's OD1 and a glutamate's OE1 a radius 0.04 Å larger than their
  OD2/OE2, which is the reference residue's hydroxyl oxygen. Which of the two
  a structure calls OE1 is the structure's business: martinize2 relabels them
  to match its reference while reading, and boonza takes the names as given.
  On a protein with a protonated glutamate labelled the other way round (1TEN)
  that moves five of 777 surface-point counts by at most five of some hundreds,
  and **no contact flag** — so not one contact, and not one well.
- **A residue the contact tables do not name.** boonza reads CYX, CYM, HIE,
  HIP, HID, the CHARMM spellings and the neutral acids as the residues they
  are, since a protonation or a disulfide changes neither which atoms a
  residue has nor how big they are. vermouth's table lists CYM, CYX, HIE and
  HIP but leaves them empty, so looking an atom of one up raises `KeyError`
  there, and it does not list the others at all, which reads every radius as
  zero. It does not meet the difference itself, because it reads the map after
  repairing the graph, which renames every atom and residue to its force
  field's own.
- **An isoleucine's delta carbon.** The tables name it CD, as CHARMM does;
  a PDB calls it CD1. boonza reads either.
- **A residue with no alpha carbon.** boonza maps no bead onto it and says so;
  martinize2 maps its beads and leaves their coordinates NaN. Its
  `-go-write-file` also raises `IndexError` on such a structure in vermouth
  0.15.1.dev — it indexes the alpha-carbon positions by residue while
  collecting only the ones with coordinates — which is a reason not to depend
  on it for a map.
- **Proteins only.** `martinize` maps proteins; water and ions come from
  `solvate`, and other Martini molecules from their own topologies (see
  below). Leave everything else out of `atoms` (the default is
  `"protein"`); boonza names any residue it can't map.

## Water and ions

`solvate` puts the proteins at the centre of a box and tiles Martini 3 water
around them: W beads, each standing for four waters, from a box boonza
equilibrated at 300 K and 1 bar (density 987 kg/m³, as GROMACS gives it).

- **Box.** By default a cube of the proteins' largest extent plus `padding`
  (10 Å) on each side; `box=` sets the edges.
- **Clashes.** Water beads within 4.2 Å of a protein bead are removed. This
  is twice the 0.21 nm radius Martini users give `gmx solvate`. Where tiles
  meet the box's faces, one of each pair closer than 3.5 Å is removed.
- **Ions.** Na⁺ and Cl⁻ (Martini 3's `TQ5` beads) first cancel the proteins'
  charge, then ion pairs bring NaCl to `salt` mol/L. They replace water beads
  at least 5 Å from the proteins.

`save` writes the water and ion molecule types to `solvent.itp`, as
`martini_v3.0.0_solvents_v1.itp` and `martini_v3.0.0_ions_v1.itp` define
them, so only `martini_v3.0.0.itp` is needed. The box shrinks by about 10%
in volume in the first 100 ps of NPT, as the gaps left around the protein
close.

## Membranes

`boonza.bilayer` builds a lipid bilayer in water, optionally around proteins, as
insane does, with `model` the Martini lipid set (`martini3`, `martini3.lipidome` or
`martini2`); `boonza.vesicle`, `boonza.tube` and `boonza.membrane` by shape are the
same functions that build GrimeMadsen membranes ([GrimeMadsen](grimemadsen.md)):

```python
m = boonza.bilayer({"POPC": 7, "CHOL": 3}, model="martini3", size=100.0)  # 100 Å square
m = boonza.bilayer({"POPC": 7, "CHOL": 3}, {"POPC": 5, "POPS": 2, "CHOL": 3}, model="martini3")
m = boonza.bilayer({"POPC": 180, "CHOL": 20}, model="martini3", numbers=True)  # square, counted
m = boonza.bilayer({"POPC": 1}, model="martini3", lipid_itps=["my_lipids.itp"])  # your own
protein = boonza.martinize(boonza.load("receptor_opm.pdb"), elastic=True)
m = boonza.bilayer({"POPC": 7, "CHOL": 3}, model="martini3", protein=protein, protein_origin=True)
m.save("membrane")  # topol.top, cg.gro, cg.dms, and topol/ with the lipid files it includes
```

From the command line the same membrane is built and run by `boonza md`
([MD](md.md#martini-runs)); there is no separate build command:

```bash
boonza md receptor.pdb --model martini3 --solvate membrane \
    --upper POPC:7,CHOL:3 --barostat membrane --workdir run
```

The command and the viewer's Membrane Builder build with one function,
`boonza.membrane`, so each takes what the other does:

| | `boonza md` | Membrane Builder |
|---|---|---|
| shape | `--membrane-shape bilayer\|trilayer\|vesicle\|tube` | Shape |
| lipids as shares | `--upper POPC:7,CHOL:3 --lower ...` | "shares of each" |
| lipids as numbers | the same with `--lipid-numbers` | "the number of each" |
| lipid set | `--lipid-itp martini3.lipidome` | Resolution |
| size | `--size-nm X [Y]` | Size |
| trilayer | `--between TO:1 --between-nm 6` | Between them, Between (nm) |
| vesicle, tube | `--radius-nm 8 --length-nm 10` | Radius, length |
| copies of the protein | `--protein-copies 4 --protein-distance-nm 3` | Copies |
| elastic network | `--elastic-kJ 700 --elastic-nm 0.9` | elastic network |
| area, water, salt | `--area-per-lipid --water-nm --saltM` | the same fields |

They differ in one thing, where the protein goes: the builder leaves it where
it was put against the guides, and the command puts its centre at the
midplane, moved along z by `--shift-nm`. A vesicle or a tube runs with the
default barostat, not `--barostat membrane`; `--barostat axial` lets a tube's
length alone change.

- **Lipids.** Any molecule type in the lipid files works: phospholipids,
  sterols, or your own. boonza builds a straight template from the
  topology. Bead levels are 3.3 Å apart down from the head, as insane stacks
  them, and chains zig-zag so that bonded beads stay a bond apart.
  Constraints are set to their lengths and virtual sites placed from their
  parents (cholesterol's rigid core, for instance).
- **Leaflets.** Each leaflet is a lattice at `area_per_lipid` (60 Å²),
  filled in the ratios given in a random order, with each lipid turned about
  the membrane normal the way that best clears its neighbours. Water fills `water` Å
  beyond the lipids on each side and reaches in among their heads, to about
  the phosphates, with the holes that cutting it out of a box of water leaves
  filled in; then Na⁺ and Cl⁻ neutralize the system and
  add `salt`.
- **Proteins** come from `martinize`, with the membrane normal along z.
  Its centre goes to the midplane, and `protein_shift` (`--shift-nm`) moves
  it along z from there; with `protein_origin` in Python its own z = 0 is the
  midplane, which is how the Membrane Builder keeps a protein where it was
  put against the guides. No lipid is placed within 3 Å of a
  protein bead (see below for where it goes instead), and the box is tall
  enough for the whole protein.

**Residue numbers and chains.** The protein keeps its own: the chains and
residue numbers (insertion codes included) of the structure it was mapped
from. Everything else is numbered on from the protein's highest number, one
number to a molecule, so no number is two residues': a protein numbered 13 to
473 has lipids from 474. The lipids are in a chain named for where they are --
`UPPER` and `LOWER` (a trilayer's middle `BETWEEN`, a vesicle's or a tube's
`OUTER` and `INNER`, lipids passed as `bound` `BOUND`) -- water in `SOL` and
ions in `ION`. `cg.dms`, `view.dms` and `cg.gro` all number them so, and
`boonza md` reading `topol.top` keeps the numbers of the `cg.dms` beside it,
so a lipid picked in `view.dms` (`chain LOWER and resname POPS and resid 712`)
is the one a restraint holds.

Run membranes with semi-isotropic pressure: OpenMM's
`MonteCarloMembraneBarostat` with `XYIsotropic` and `ZFree`, as
`Pcoupltype = semiisotropic` in GROMACS.

### Copies of a protein, and what it takes of each leaflet

`copies` puts several of the protein in one membrane, on a grid, with
`protein_distance` Å (30 by default) at least between one and the next.
The distance is between the circles around the copies, so it holds however
they turn, and it counts periodic images: for a single protein it is the
distance to its own image. Leave `size` out and the membrane is as large
as the copies need.

```python
m = bilayer(
    lipids, {"POPC": 7, "CHOL": 3}, {"POPC": 5, "POPS": 2, "CHOL": 3}, protein=helix, copies=4
)  # a 24-residue helix across the membrane
m.membrane["leaflets"]
# [{'leaflet': 'upper', 'lipids': {'POPC': 113, 'CHOL': 48}, 'sites': 169, 'protein_area': 472.0, ...},
#  {'leaflet': 'lower', 'lipids': {'POPC': 79, 'CHOL': 47, 'POPS': 32}, 'sites': 169, 'protein_area': 504.0, ...}]
```

`protein_area` is the area (Å²) the protein covers in that leaflet's slab,
seen along the normal, pores included, and it is what decides how many lipids
the leaflet holds: its lattice's sites, less the protein's share of the box.
Here that is 169 × (1 − 472 / 10000) = 161 above and 158 below, so a protein
that is wider on one side leaves that leaflet fewer lipids, by its area. Each
leaflet also says its own area (`total_area`, the box's), what of it is the
lipids' (`lipid_area`) and that for each lipid (`area_per_lipid`); the
Membrane Builder's table shows them.

A lipid that would touch the protein is moved aside, not left out
(`overlap="shift"`, as mstool's builder does). The lipids on sites clear of
the protein stay where they are; the ones the protein left no site go, one at
a time, where there is most room, which is the ring around the protein that
sites a lipid apart could not use. They stand as near the protein as 3 Å
(`lipid_clash`), which beads allow and the first minimization parts. Each
leaflet keeps the shares asked for among its lipids.

`overlap="remove"` leaves out the lipids of the sites the protein touches
and moves nothing, as insane does: the leaflet then lacks the lipids of that
ring too (150 and 149 here), and starts with a gap around each protein. A
vesicle and a tube always do this.

### Vesicles and tubes

`vesicle` closes the bilayer into a sphere and `tube` rolls it into a
cylinder along z, endless through the periodic boundary. `radius` is that of
the midsurface. The leaflets are `outer` and `inner`; each holds as many
lipids as `area_per_lipid` allows on the surface through its own middle, so
the outer one holds more.

```python
from boonza.martini import tube, vesicle

m = vesicle(lipids, {"POPC": 7, "CHOL": 3}, {"POPC": 5, "POPS": 2, "CHOL": 3}, radius=80.0)
m = tube(
    lipids, {"POPC": 1}, radius=50.0, length=120.0, protein=protein, protein_origin=True, copies=3
)
```

A protein keeps the convention it has in a bilayer: its z is the membrane
normal and its z = 0 the midsurface, with +z the outside. One copy sits at
the vesicle's +z pole; several are spread evenly over the sphere, or wind
around the tube, each turned so that its own z points outward.

Neither water nor lipids cross a closed membrane in a simulation of ordinary
length, so a vesicle keeps the lipids of each leaflet and the water inside
it as built. Run a vesicle with isotropic pressure.

### In the viewer

`boonza view` builds all three under **Build | Membrane Builder**: the shape,
the resolution (Martini 2 or Martini 3; all-atom is not built yet), the
protein model and its copies, and each leaflet's lipids. The lipid list is
read from the lipid files of the force field chosen, and typing in it finds
a lipid by name and draws it as that force field has it, bead by bead. The
guides (two surfaces a hydrophobic thickness apart about z = 0) show where
the membrane will be, so the protein is turned and slid against them first.
The result is a new model, with a table of each leaflet's lipids and the
protein's area in it; give a folder and the topology is written there, which
`boonza md FOLDER/topol.top --model martini3 --barostat membrane` runs as it
is (leave `--barostat membrane` out for a vesicle or a tube).

To give the lipids by number, not by share, pass `numbers=True` and leave
`size` out: `bilayer(lipids, {"POPC": 123, "OPS": 12}, {"POPC": 111, "OPS":
11}, numbers=True)` has exactly those in each leaflet, in the square box that
the larger leaflet covers at `area_per_lipid` with the protein's footprint
beside it. In the Membrane Builder it is the choice above the lipid lists,
"shares of each" or "the number of each"; a vesicle and a tube take shares
only, their size being their radius.

**Before building.** Under the fields the panel says what Build would make of
them as they stand: the size, and for each leaflet the area the protein covers
in it, the area left to the lipids, how many lipids that holds and of which
kinds, and the area each has. It is asked again at every change of a field and
whenever the protein is moved or turned against the guides, so a tilt that
puts more of the protein in one leaflet shows at once as fewer lipids there.
The numbers are the builder's own (`boonza.martini.plan`), so for a flat
membrane they are what the build then reports; for a vesicle or a tube they
are near, and marked ≈, since a lipid that would touch the protein there is
left out, which only placing them tells.

A **trilayer** is the model of a lipid droplet's surface: two monolayers with
neutral lipids between them. `bilayer(lipids, {"POPC": 1}, between={"TO": 1},
separation=60.0)` puts the leaflets 60 Å apart and fills that with triolein
(`TO`, of the lipidome, which is where the neutral lipids are: build with
`lipid_files("martini3.lipidome")`; it also has `TL`, `TLN`, `TS`, `TP`, `TM`, `TLA` and the
diglyceride `DODG`, and `between` takes shares of several). As many molecules
go in as the volume holds, counted from their beads, so the thickness settles
by a few percent once the pressure is coupled. They are laid in straight
layers, which a run melts. In the Membrane Builder it is the shape "Trilayer
(lipid droplet)", with a thickness and a third list of what goes between; the
guides then show each monolayer between its own pair of planes, about z = 0
in the middle of the neutral lipids, so a protein that belongs on one
monolayer is moved up or down to it before building.

A bilayer's guides are the size typed for it, and follow it as it changes.
View | Membrane Guides shows the bilayer's alone, two planes about z = 0 and
a sphere at the origin, for seeing where a structure lies without building
anything.

The model is built where the guides were, not in the corner of its box: a
bilayer's midplane at z = 0, a vesicle's or a tube's wall through the origin
with its center below, and the protein exactly where it was placed (the files
in the folder are in the box, as `boonza md` runs them). **Run** then runs
it there and then: coarse-grained dynamics from where the beads are, minimized
and stepped up to 20 fs, at 1 bar unless that is turned off (a bilayer's x and
y together and its z free, the box tried every 5 steps so that it settles in
half the time the usual 25 take), and played back when it ends, each molecule drawn
whole in the box however far it wandered through its faces. A membrane that was written to a
folder is written there again as the run leaves it, so `boonza md
FOLDER/topol.top` goes on from the settled membrane. It is for seeing
that a membrane holds together and letting it settle for a nanosecond or so;
a real run is `boonza md`'s.

## Probes

`boonza swim --model martini3` maps a protein's surface with dipeptide
probes, which need no parameterization of their own; see
[swim](swim.md#coarse-grained-probes---model-martini3---model-sirah).
`boonza.martini.probes` builds them:

```python
from boonza.martini.probes import probe, probe_sequences

probe_sequences()  # 105 dipeptides of the 14 probe residues
probe("EK")  # a martinized Glu-Lys probe, ends neutral, free to bend
```

`Martinized.for_viewing()` gives the same system without its elastic network,
which `boonza md` writes as `view.dms` and `view.mae` for every run, network
or not: the bands are bonds like any other, and a viewer draws every one of
them. Everything else is kept,
atom for atom and in order, so a trajectory still lines up.

The beads keep their names. `backbone_as_ca=True` renames the backbone bead
`CA`, which is what a viewer traces a chain through, but it is **off by
default** and was on once: a viewer that knows amino acids reads a residue of
`GLU: CA SC1` as a broken one and draws its own bonds over it, which is a worse
hairball than the rubber bands were (`solvated.dms`, with `BB`, opens fine in
the same viewer). Turn it on for a viewer that wants a CA trace and perceives
no bonds of its own, and remember the bead is not an alpha carbon: it stands for
the whole backbone, and consecutive ones sit about 0.35 nm apart where alpha
carbons sit 0.38 apart.

The view's cts are named `boonza view: no elastic network`, which is how the
file says what has been taken out of it -- a `.dms` and a `.mae` both keep a ct
name -- and how `boonza md` knows to refuse to run it.

`Martinized.system()` reads the topology back for its parameters but keeps
the bead positions it holds, so nothing is rounded to a `.gro`'s three
decimals, and it gives the residues the chains their beads came from, which
no GROMACS coordinate file has a column for. `boonza md` therefore keeps
`chain A` and `chain B` through a coarse-grained run, for selections and for
`--monitor-chain`.

Pharmacophore features of beads come from what each bead stands for, in
`boonza.martini.features`, which is what `boonza sites --features` uses on a
coarse-grained run.

## Other Martini molecules

Molecules from Martini's own topology files load with `boonza.load` (or
`boonza.io.load_top`), the same way. That includes lipids, sterols and small
molecules, with their constraints and virtual sites. Martini 3's cholesterol
(`CHOL`, in `martini_v3.0_sterols_v1.0.itp`) builds five of its nine beads
as out-of-plane virtual sites on a triangle of constraints, and runs in
OpenMM as in GROMACS (see [Verification](../verification.md)).

## Running it

`to_openmm` needs Martini's nonbonded settings: a reaction field with
ε_r = 15 and ε_rf = ∞ (0), Lennard-Jones shifted to zero at the cutoff,
an 11 Å cutoff and no dispersion correction. `boonza.martini.OPENMM_OPTIONS`
holds all of these (see [RDKit and OpenMM](bridges.md#martini)). Martini
runs with a 20 fs time step, but a 20 fs step straight from an energy
minimum can blow up. OpenMM's minimizer stops higher than GROMACS's, and the
first large steps meet the strain it leaves. `boonza.md.warm_up` minimizes,
then steps up through `boonza.martini.WARM_UP` -- 2, 5 and 10 fs -- before 20:

```python
import openmm as mm
import openmm.unit as u
from openmm import app
from boonza.martini import WARM_UP
from boonza.md import warm_up

system.addForce(mm.MonteCarloBarostat(1 * u.bar, 310 * u.kelvin))
integrator = mm.LangevinMiddleIntegrator(310 * u.kelvin, 1 / u.picosecond, 0.020 * u.picosecond)
simulation = app.Simulation(topology, system, integrator)
simulation.context.setPositions(positions)
warm_up(simulation, 310, WARM_UP)  # minimize, then 2, 5 and 10 fs before 20
simulation.step(50_000)  # 1 ns
```

OpenMM holds Martini's constraints, the rigid rings of Trp, Tyr, Phe and
His and cholesterol's core included, to about 10⁻⁶ of their lengths at
20 fs. It solves coupled constraints with CCMA, and its default tolerance is
10⁻⁵.

Gō models are not yet in boonza.
