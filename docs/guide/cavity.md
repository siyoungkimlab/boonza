# Cavities of proteins as beads, SiteMap-style (`boonza cavity`)

`boonza cavity` was called `boonza sitemap` until it was renamed, since it is not
Schrödinger's SiteMap but finds sites the way it does; the old name still runs.

`boonza cavity` finds binding sites the way Schrödinger's SiteMap does
(Halgren 2007, 2009), on proteins as Martini 2, Martini 3 or SIRAH beads: on
one structure, or on every frame of a run, where the sites are
grouped into pockets that move and change shape with the protein. Like
[`boonza pockets`](pockets.md) it needs no ligand to find a site; a ligand,
when given, is only measured against.

A run can be coarse-grained or all-atom. An all-atom run is fitted on its alpha
carbons. Every frame of its protein is mapped onto `--model`'s beads, as `cavity
structure` maps a structure: martinize's beads, or SIRAH's on the atoms its map
names. Its sites are then found under that model's preset. The beads are typed once,
on the first frame, as a coarse-grained run is typed on its input (Martini's
backbone types follow DSSP there). Mapping a frame takes 0.01-0.04 s for
Martini and 0.06-0.2 s for SIRAH on a protein of 150 residues, small beside finding
its sites. The run's probes (chain `LIG`) are kept as atoms, for the view and the
pharmacophore hotspots.

## The receptor, and cofactors

The pockets are made of the protein: the `protein` keyword, or in a
coarse-grained system its amino-acid residues, and never the probe chain `LIG`.
Anything else is not there to them. A heme, NAD or metal leaves its room empty,
so it shows up as a pocket. `--receptor SEL`, on both `traj` and `structure`, says what
the pockets are made of instead:

```bash
boonza cavity traj --workdir aa_run/md --model martini3 -o cavity/     --receptor "protein or resname HEM"          # all-atom
boonza cavity traj --workdir cg_run/md --model martini3 -o cavity/ --receptor "chain A"
boonza cavity structure holo.pdb --model sirah -o cavity/ --receptor "protein or resname HEM"
```

An all-atom cofactor is mapped as Martini and SIRAH hold one: one inert bead on
each heavy atom, with no hydrogens. That is Martini 3's TC3 (radius 1.7 Å), Martini
2's C1 (2.35 Å) and SIRAH's Y1C (2.1 Å), or the ion's own bead for a lone ion
Martini has one for. A coarse-grained run built with cofactors already has those
beads. Select them by chain or residue name there, since the `protein` keyword
finds no beads. Myoglobin's heme becomes 43 beads, and the pocket that held 65-70%
of its atoms in a site is then gone.

```bash
boonza cavity structure apo.pdb --model martini3 -o cavity/ --holo holo.pdb
boonza cavity traj --workdir swim/sim_000/md_solute --model martini3 -o cavity/ \
    --apo apo.mae --every 5
```

## How a site is found

SiteMap puts a grid around the protein and keeps the points that are outside
it, enclosed by it and in good contact with a probe; neighbouring points are
grouped, and groups merged across short exposed gaps. Here the same on beads,
without the contact test, and sites ranked by their volume:

- **outside**: at least `outside` bead radii (squared) from every bead centre,
  each bead with its force field's own size (half the Lennard-Jones sigma of its
  type with itself);
- **enclosed**: at least `enclosure` of 110 rays enter a bead within
  `ray_length`;
- grouping and merging as SiteMap's, with sizes in A^3 so that they do not
  depend on the grid spacing.

Each point's numbers are computed once per frame; a set of thresholds is then
only compared and grouped, which is what makes tuning them affordable.

## Presets

Each model has a preset, `volume200` (`boonza/data/cavity/presets/volume200.json`),
the default of both commands: SiteMap's thresholds with only `outside` and
`enclosure` tuned on MD frames, and sites ranked by volume alone
([what it is and how it compares](cavity_volume200.md)). `--preset` (in `traj`
and `structure`) takes a presets file of one's own instead.

## One structure

```bash
boonza cavity structure protein.pdb --model sirah -o out/
boonza cavity structure apo.pdb --model martini3 -o out/ --holo holo.pdb --holo-ligand "resname THA"
boonza cavity structure holo.pdb --model martini2 -o out/ --ligand "resname I4B"
```

An all-atom structure is mapped to beads as `boonza pockets` maps it; a
coarse-grained one that carries its bead types (a run's `.dms`) is used as it
is. `--holo` carries a holo structure's ligand onto the structure exactly as
`boonza pockets` does (`--holo-ligand`, `--holo-top`, `--holo-fit`);
`--ligand` takes a ligand from the structure itself, leaving it out of the
protein. Either way each site is measured against it: PPc, MOc, the share of
the ligand's volume in the site (LVC) and the share of the site at it (PVN).

`out/pockets.csv` has a row per site, best first: rank, score and p
(1 / (1 + exp(-score))), volume, enclosure (the share of its points' rays that meet
the protein within 10 A) and the residues lining it. `out/view.pml` shows
the structure, the beads (off) and each site as `pocket_<rank>`.

## A trajectory

```bash
boonza cavity traj --workdir run/md_solute --model martini3 -o cavity/ --apo apo.mae --every 5
boonza cavity traj --workdir run/md_solute --model martini3 -o cavity/ --every 5 \
    --holo holo.mae --holo-ligand "resname LIG"
```

With `--holo` (and `--holo-ligand`, `--holo-top`, `--holo-fit`, as in
`boonza pockets traj`) a holo structure's ligand is carried onto the run's
first fitted frame, which every frame is fitted on, and each pocket is scored
against it: DCA and DCC from the pocket's centre, and LVC, PVN and fill of its
medoid site. The view shows the holo structure (off at the start) and the ligand.

Every analysed frame is made whole and fitted on the backbone (the probe chain
`LIG` is never part of the protein), and its sites are found under the preset,
each with the residues lining it. The sites of every frame are then grouped
into pockets by place, as `boonza pockets` groups fpocket's (`--grouping
centroid`, the default): largest first, each site joins the pocket whose
mean centre is within `--cutoff` (8 A) of its own, or starts one, and sites are
reassigned to the nearest centre until none moves.

A pocket is located by its **centre**, the mean centre of all its sites (a
frame can give it two, and both count), and drawn and measured by one
**representative site**, chosen with `--representative`. Its median volume is of
all its sites too.

| `--representative` | the site it picks |
| --- | --- |
| `overlap` (default) | the one sharing the most volume with the pocket's other sites |
| `shape` | the same, size-normalised: the one most alike the others in form |
| `center` | the one nearest the pocket's centre (the default before 2026-12) |
| `largest` | its best-scoring site |

Sites of different frames are compared directly, because every frame's sites lie
on one grid in the fitted frame. On the Schrodinger 43 set (2,284 pockets that
hit, every frame, 2026-12-17) mean fill is `overlap` 0.356, `shape` 0.343,
`center` 0.333, `largest` 0.331. `overlap` wins by taking a larger site (362 A^3
against `center`'s 218, and fill peaks near 300): LVC rises 0.218 to 0.284 while
PVN falls 0.612 to 0.518, so `shape` is the one that lifts all three, by less.

**The representative does not locate the pocket**, and should not: Top-10 measured
from a site's own centre is 81.2 (`overlap`), 81.2 (`shape`), 83.9 (`center`) and
79.7 (`largest`), against 84.3 from the pocket's centre, which averages up to a
hundred site centroids. Describing and locating are different jobs. The rank is
a third thing again (`--rank`, `p_max`), and `--representative` leaves both alone. On the three CRUMB benchmark
sets (1180 runs), taking all sites rather than each frame's best left
Top-1/3/5/10 unchanged in every run and model, and fill within 0.01.

`--grouping consensus` groups the sites instead by the residues lining them:
each site joins the pocket whose core (the residues lining at least half its
sites) it resembles most, by Jaccard similarity of at least `--similarity`;
sites are reassigned until none moves; two pockets that are rarely open
together (`--cooccur`) are merged; and a pocket open in few frames or very
small joins its nearest neighbour (`--no-absorb` keeps them apart). On cryptic
sites it let the ligand's site merge with a persistent neighbouring pocket
([how the grouping was chosen](cavity_grouping.md)).

Pockets are ordered by `--rank`: the best frame's p (`p_max`, the default; with
volume200, the pocket's largest site), the 90th percentile of p over the frames a
pocket is open in (`p_q90_open`, as `boonza pockets` ranks), its mean while open, its mean over every frame
(occupancy x the mean while open), occupancy x the best, the 90th percentile
over every frame (closed frames as 0), or occupancy. The run prints the first
five pockets under each.

`pockets.csv` has a row per pocket, in that order:

| column | what it is |
|---|---|
| `rank` | its place under `--rank`, from 1 |
| `Vmax` | its largest site over the frames, Å³; with volume200, p_max = 1 / (1 + exp(−0.1 √Vmax)), so the default order is Vmax's |
| `Vmedian` | the median volume of its sites, Å³; over `--max-median-volume` (1000) a pocket goes after every other |
| `p_max` | its best frame's SiteScore as a probability |
| (the `--rank` value) | when `--rank` is not `p_max`, the value it is ranked by |
| `md_frame` | the MD frame to view it in: its medoid's, which `frame_<rank>_md<md_frame>` and `sites_<rank>.pdb` are written in (the top `--top`), and in which LVC and PVN are measured |
| `DCA`, `DCC` | with `--holo`: its centre to the ligand's nearest heavy atom and to the ligand's centroid, Å (PPc is DCA < 4 Å) |
| `LVC`, `PVN`, `fill` | with `--holo`: the share of the ligand's volume in its medoid site, the share of that site within 2 Å of the ligand, and √(LVC × PVN) |
| `centre_x/y/z` | its centre, the mean centre of all its sites, in the run's fitted frame (that of the frame files, the apo and the holo) |
| `occupancy` | the share of the analysed frames it is open in |
| `core_residues` | the residues lining at least half its sites |

`boonza sites` writes the same columns first in `sites.csv`, with the same names
and meaning.

The hotspots are `boonza.pharmacophore`'s: the probe beads typed into
families, each family's density over every frame against bulk, the regions at
least 20 times bulk kept when at least `--min-probes` distinct probe molecules
make them, each given to the pocket at it most often. They are shown only: no
site is found or ranked with the probes.

`view.pml` has a group per pocket: its medoid site, the sites of
every frame (`sites_<rank>`), the protein in the medoid's frame with its bonds but
no elastic network (`frame_<rank>`), the probes there (`probes_<rank>`) and the
hotspots (`pharm_<rank>`), each sized by its extent and labelled with its
family, enrichment and probe count (`show labels, pharm_<rank>`). Scene buttons
return to the opening view (`overview`) or show one pocket alone; the commands
`overview` and `only <rank>` do the same.

`view.cxc` draws the same in ChimeraX (`open cavity/view.cxc`, from anywhere: it
opens its files beside itself): the apo as a cartoon, the holo's ligand as sticks,
each drawn pocket's medoid site in view.pml's colour and labelled, and each
pocket's site points, frame, probes and hotspots as models of their own, hidden,
listed with their model numbers at the head of the file (`show #N models`).

`view.py` is a boonza view script:

```bash
boonza view cavity/ --script cavity/view.py
```

boonza view draws the folder as it is (the protein, the ligand, every pocket, the
frames and hotspots); the script adds the core residues of the best three pockets
(`core_residues`, as the run numbers them) as sticks in each pocket's colour, and
centres pocket 1. Edit it like any console line: `view.show`, `view.color`,
`view.center`.

Every frame's sites are kept in `cavity/sites.pkl`, so regrouping or
reranking (`--grouping`, `--cutoff`, `--similarity`, `--cooccur`, `--rank`,
`--top`) takes seconds; they
are found again when the frames or the presets change. A frame takes about half a
second for a few hundred beads and a few seconds for several thousand; `--every` analyses fewer frames, and
`-j` sets the workers (every core but two by default). `cavity/timing.txt` (and `timing.json`)
says where a run's time went: loading and fitting, site finding (split into building
each frame's grid and finding its sites), grouping, ranking, measuring against a holo
ligand and writing the report.

`cavity/settings.json` says what the pockets were made under, so a folder can be read
without the command that made it: the boonza version and the command line, then the
settings in the two halves they fall into. `sites` is what decides each frame's sites
-- the run, the frames, and the preset's spacing, ray step, `outside`, `enclosure`
(the two thresholds tuned per model, named rather than left among the rest), the other
thresholds and the score -- and is the `sites.pkl` key itself, so a cache made under
anything else is not reused. `pockets` is what turns those sites into pockets and
orders them: the grouping and the knobs that grouping reads, the volume caps, `--rank`
and `--representative`. It is written before the frames are searched, so a run that
dies still says what it was trying to do.
