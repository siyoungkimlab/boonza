# Analysis

Analysis functions take a System plus, optionally, frames. By default they
use the system's own positions and cell. You can also pass one `(natoms, 3)`
array, an `(nframes, natoms, 3)` array, or a `Frames` block from
`traj.read()` or `traj.chunks()`. Each follows a reference tool exactly.

```python
traj = boonza.open_trajectory("run.xtc", s)
frames = traj.read()
```

## RMSD, RMSF, radius of gyration

```python
boonza.rmsd_trajectory(s, frames, "protein and name CA")  # per frame, fitted
boonza.rmsd_trajectory(s, frames, "backbone", reference=ref_xyz, weights="mass")
boonza.rmsf(s, frames, "protein and name CA")  # per atom
boonza.radius_of_gyration(s, frames, "protein")  # mass weighted
boonza.radius_of_gyration(s, frames, "protein", weights=None)  # mdtraj's default
```

These match MDAnalysis's `RMSD` and `RMSF` and its `radius_of_gyration`
(mdtraj's `compute_rg` with `weights=None`). As in MDAnalysis, `rmsf` uses
frames as given. Superpose them first, for example with
`boonza.Glue(s, fit=...)`.

## Radial distribution function

```python
r, g, edges, counts = boonza.rdf(
    s, "name OW", "name OW", frames, nbins=75, range=(0.0, 15.0), exclusion_block=(1, 1)
)
```

This matches MDAnalysis's `InterRDF`:

- `norm`: `"rdf"`, `"density"` or `"none"`;
- `exclusion_block`: skip pairs within blocks of consecutive atoms;
- `exclude_same`: skip pairs in the same `"residue"`, `"chain"` or
  `"fragment"`.

## Residue contacts

```python
dist, pairs = boonza.residue_contacts(s, frames, scheme="closest-heavy")  # Å, (nframes, npairs)
dist, pairs = boonza.residue_contacts(s, contacts=[[0, 10], [5, 20]], scheme="ca")
```

This matches mdtraj's `compute_contacts`: pairs of residues in the same chain
at least three apart, periodic distances.

## Solvent accessible surface area

```python
area = boonza.sasa(s)  # (nframes, natoms), Å²
res_area = boonza.sasa(s, mode="residue")
boonza.sasa(s, probe_radius=1.4, n_sphere_points=960, radii={"Fe": 2.0})
```

This is mdtraj's Shrake-Rupley, with the same float32 sphere points and
radii. Totals agree with mdtraj to 0.01%.

## Hydrogen bonds

```python
hb = boonza.hbonds(s, frames)  # MDAnalysis criteria
hb = boonza.hbonds(s, frames, between=["protein", "water"])
hb.donor, hb.hydrogen, hb.acceptor, hb.distance, hb.angle, hb.frame
hb.per_frame()  # count per frame
hb.frequency()  # {(donor, hydrogen, acceptor): fraction of frames}

boonza.baker_hubbard(s, frames)  # mdtraj: H···A < 2.5 Å, D-H···A > 120°, present > 10% of frames
boonza.wernet_nilsson(s, frames)  # mdtraj's distance-angle cone, per frame
```

`hbonds` follows MDAnalysis's `HydrogenBondAnalysis`:

- donor–hydrogen pairs come from bonds;
- the D–A distance must be in (1, 3.0] Å;
- the D–H···A angle must be over 150°.

Distances use the true minimum image in any cell. Defaults are N and O donors
and acceptors, and `donors`, `hydrogens` and `acceptors` take selections to
change them. There is no msys-based H-bond finder.

## Secondary structure and backbone angles

```python
codes = boonza.dssp(s, frames)  # (nframes, nresidues): H B E G I T S ' ' / NA
codes = boonza.dssp(s, simplified=True)  # H, E, C
phi, psi, omega = boonza.backbone_dihedrals(s, frames)  # degrees, NaN at chain ends and breaks
donor, acceptor, energy = boonza.backbone_hbonds(s)  # Kabsch-Sander backbone H-bonds
ss = boonza.chimerax_ss(s)  # 'H', 'S', 'O' as ChimeraX assigns (used by matchmaker)
```

- `dssp` is mdtraj's DSSP 2.2, with the same float32 arithmetic.
- `backbone_dihedrals` matches mdtraj's `compute_phi/psi/omega`.
- `chimerax_ss` reproduces ChimeraX's own assignment, which differs slightly
  from DSSP 2.2.

Chains are also cut where the C-N distance between consecutive residues is
over 2.5 Å, or where a residue lacks backbone atoms, as the DSSP program
does. mdtraj uses the topology's chains only; `breaks=False` reproduces it
exactly. With `box=`, or with Frames and trajectories that carry boxes,
distances use the minimum image, so a protein split across the box needs no
glueing. A PDB file's CRYST1 cell is not used unless you pass it, because it
would add contacts to symmetry mates.

```python
codes = boonza.dssp(s, traj)  # boxes from the trajectory
codes = boonza.dssp(s, frames, box=cell, breaks=True)
```

## Native contacts

```python
q = boonza.native_contacts(s, "segid A", "segid B", positions=frames)  # hard_cut
q = boonza.native_contacts(
    s, sel1, sel2, positions=frames, reference=crystal, method="soft_cut", radius=4.5
)
```

This is the fraction of native contacts Q per frame, as MDAnalysis
`Contacts` computes it. Native contacts are the pairs within `radius` in the
reference: the system's own coordinates, or another System. `method`:

- `"hard_cut"`: counts r ≤ r0;
- `"radius_cut"`: counts r ≤ radius;
- `"soft_cut"`: Best-Hummer-Eaton's 1 / (1 + exp(β (r − λ r0))).

Distances use each frame's box.

## Contact frequencies

```python
rows, cols, freq = boonza.contact_frequency(s, "protein", "resname LIG", positions=frames)
rows, cols, freq = boonza.contact_frequency(s, "protein", positions=frames, level="atom")
```

This gives the fraction of frames in which each pair is in contact. A
residue pair counts when any of its atoms are within `cutoff`. `rows` and
`cols` are residue (or atom) indices. Without a second selection, pairs are
within the first one, excluding a residue with itself.

## Principal components

```python
p = boonza.pca(s, frames, sel="name CA")  # every frame fitted on the first, as MDAnalysis
p.variance, p.cumulated_variance  # Å², largest first
p.components  # (ncomponents, 3 natoms), unit vectors
p.projections  # the frames along each component
p.transform(s, other_frames)  # project other frames the same way
```

The variances and components match MDAnalysis `PCA`. They come from a
singular value decomposition of the centered frames, so large selections do
not build a 3N x 3N matrix.

## Block averaging

```python
b = boonza.block_average(rmsd_per_frame)
b.mean, b.block_sizes, b.sem, b.sem_error
b.estimate  # the plateau: the standard error of the mean
b.statistical_inefficiency  # frames per independent sample
```

This is Flyvbjerg-Petersen blocking. The standard error estimated from
blocks grows with the block size until blocks are longer than the
correlation time, then levels off at the true error.

```python
start = boonza.settled(rmsd_per_frame)  # where to start: the drift before it is noise
```

`settled` scores every start by how many independent samples it leaves --
remaining frames over the statistical inefficiency -- and returns the best,
rather than discarding a guessed percentage. It assumes the series relaxes
to one stationary distribution.

## Surface tension

```python
from boonza.analysis import MN_PER_M, area_derivative

values = []
for f in boonza.open_trajectory("trajectory.dcd", s):  # a run at fixed area
    sim.context.setPeriodicBoxVectors(*f.box / 10)
    sim.context.setPositions(f.positions / 10)
    values.append(area_derivative(sim) * MN_PER_M)  # dU/dA in mN/m
gamma = np.mean(values) / 2  # a slab has two faces
```

`area_derivative` stretches x and y by sqrt(1 + epsilon) and shrinks z by
1 / (1 + epsilon) on the state a simulation (or context) holds, so the volume is
kept, and returns the change in potential energy over the change in area. Nothing
is run, and the state is put back. Averaged over frames it is the tension across
the xy plane -- a membrane's, or twice a liquid slab's -- whatever the force
field: it is Lz [Pzz - (Pxx + Pyy) / 2] from the virial, since the kinetic part of
the pressure tensor is the same along x, y and z and drops out. OpenMM reports no
pressure tensor, so it comes from saved frames. One frame's value swings by tens
of mN/m, so the error goes as one over the square root of the frames; on a 10 nm
Martini slab, frames 10 ps apart are already uncorrelated.

Every particle is scaled (the atomic virial) unless the system has constraints,
which pay no energy for being stretched; then each molecule's centre of mass moves
with the box and its shape is kept (`molecules=True`, as OpenMM's barostats
scale), which gives the same average. Scaling particles moves virtual sites off
their parents, so they are put back; a molecule moved whole keeps them in place.
`epsilon` is 1e-3: in single precision 1e-4 leaves 0.3 mN/m of rounding in a
frame of that slab, and from 3e-3 the energy is no longer linear in it.

## Clusters

```python
s = boonza.load("solvated.dms", "trajectory.dcd")
each = boonza.clusters(s, "resname TO and name GL1 GL2 GL3", cutoff=12.0)  # every frame
[c.share() for c in each]  # the largest cluster's share of all the TO, frame by frame
found = each[-1]
found[0].size, found[0].anisotropy, found.sizes, len(found.unclustered)
found[0].wraps  # along which box vectors it reaches round to its own image
lenses = boonza.clusters(s, glycerols_between, frame, cutoff=12.0, minimum=10)  # one frame
lenses.clustered / n_to  # the share of all the TO that is in lenses
```

Each molecule the selection picks stands at the centre of its atoms in it, made
whole across the box, and two molecules are together when those centres are within
`cutoff` Å, through the box's edges too; a cluster is everything joined that way
with `minimum` molecules at least (2). The centre weighs the atoms alike unless
`weights="mass"` (or an array) asks for a centre of mass, as `radius_of_gyration`
does: `boonza.clusters(s, "resname TO", cutoff=15.0, weights="mass")` clusters whole
triolein by their centres of mass. The clusters come largest first, made whole,
with their sizes, shares and shapes ([GrimeMadsen lipids](grimemadsen.md#clusters)
lists them), and shares are out of the molecules picked. A cluster that reaches
round the box to its own image, as a layer spanning the box does, says along which
of the box's three vectors in `wraps`. `cutoff` has no default, since it depends on
the model.

Frames come as for the functions above: the system's trajectory when it was loaded
with one (read a block at a time), else its own positions; or a trajectory, a
`Frames` block or an array, each frame with its box. One frame gives its
`Clusters`, frames a list. The selection can be atom indices as well as a string,
so a frame's own choice works: the glycerols of the molecules between a membrane's
leaflets, when the leaflets hold enough of them to join into one.

## Leaflet depth

```python
up, lo = "chain UPPER and name PO4", "chain LOWER and name PO4"
depth = boonza.leaflet_depth(s, "resname TO and name GL1 GL2 GL3", upper=up, lower=lo)
inside = (depth > 0.3) & (depth < 0.7)  # (frames, molecules): between the leaflets
```

`leaflet_depth` says where each molecule a selection picks sits in a membrane: 0
at the lower leaflet's surface, 1 at the upper one's, 0.5 halfway, below 0 or
above 1 out in the water. The molecule stands at the centre of its atoms in the
selection, as in `clusters`, and `upper` and `lower` pick the atoms marking the
two surfaces -- each leaflet's phosphates. A surface's height at a molecule is the
mean of its atoms within `reach` (20 Å) in the plane of the membrane, through the
box's edges, so a membrane that bends or swells around a lens is followed; where a
surface has none within reach the depth is NaN. Frames are read as for `clusters`:
a depth per molecule for one frame, a (frames, molecules) array for frames.

With `clusters` it finds a lipid droplet nucleating in a membrane: the oil between
the leaflets, and the lenses it gathers into.

```python
glycerol = s.select("resname TO and name GL1 GL2 GL3").ids
molecule = np.unique(s.atoms["residue"][glycerol], return_inverse=True)[1]
for frame in s.trajectory:
    depth = boonza.leaflet_depth(s, glycerol, frame, upper=up, lower=lo)
    inside = (depth > 0.3) & (depth < 0.7)
    lenses = boonza.clusters(s, glycerol[inside[molecule]], frame, cutoff=12.0, minimum=10)
    print(frame.time, inside.mean(), lenses.clustered / len(depth))
```

When the largest wraps x or y (`lenses[0].wraps[:2].any()`), the oil is no longer a
lens but one layer across the box, and the box, not the membrane, sets its size.

## Representative poses

```python
p = boonza.poses(s, frames, ligand="chain L")  # most populated first
p[0].center  # the medoid: a frame that was simulated, never an average
p[0].population  # its share of the frames
p[0].spread  # how tightly its members sit around it (Å)
p[0].frames  # the members, in time order
p.labels  # the pose of every frame, -1 below min_population
print(p.summary())
```

Frames are compared by the distances between pocket atoms and ligand atoms —
the measure `boonza.drmsd` uses — so nothing is superposed and a protein
that breathes or tumbles does not look like a ligand that moved. Ligand
symmetry is taken out once per frame, so a rotated ring is not a second
pose.

The frames are grouped by average linkage, which builds the whole merge tree
in one pass. `cutoff` only says where to cut it, and the other cutoffs come
off the same tree for nothing:

```python
cutoffs, share, count = p.sweep()  # the largest pose's share, and how many poses
```

A pose whose share holds while the cutoff doubles is a real one, so the
choice of cutoff can be shown rather than trusted.

From the command line, with the structures written out:

```
boonza poses solvated.dms --traj trajectory.dcd -o poses/
```

```
pocket taken from frame 15, where 34 atoms are within 5 A of the ligand
2 poses of 500 frames, cut at 1.5 A dRMSD
pose   frame   share  spread  frames
   0     109   60.8%   0.25 A     304
   1     388   32.0%   0.17 A     160
```

The pocket comes from a *typical* bound frame, not from frame 0 and not
from the most contacting one: one pass counts how often the ligand touches
the protein, and the median of the frames that do is used. The most
contacting frame is an outlier by construction, and frame 0 may have the
ligand somewhere else entirely. `--reference crystal.pdb` fixes the choice,
and `--pocketsel` skips it — the atoms you name are then the pocket, whatever
any frame says. Each pose is written out as a
structure, next to a `poses.json` of the populations, the members and the
sweep.

If the ligand visits several separate patches of the protein, it says so
rather than grouping everything against one of them — `boonza sites` is what
separates them.

```python
counts, share = boonza.pocket_contacts(s, traj)  # per frame, and per protein atom
boonza.bound_frame(counts)  # a median bound frame
```

### From a folder of structures

Docking and structure prediction hand back a folder rather than a
trajectory, and those files rarely agree on how many hydrogens they carry or
what order their atoms come in. Neither makes them a different complex, so
`--structures` takes them as they are:

```
boonza poses --structures models/*.mae --ligand "chain L" --min-population 0 -o poses/
```

The heavy atoms of every file are paired with the first file's by chain,
residue and atom name, so a different protonation state or two atoms written
the other way round changes nothing. A file whose heavy atoms are not the same
set is a different molecule, and is left out with its name printed.

Each representative written to `-o` is **a copy of that input file**,
hydrogens and all: the comparison needs the heavy atoms, the answer is the
structure you gave. `poses.json` lists the member *files* of every pose, so
`--min-population 0` turns a folder of a thousand models into the handful
worth opening. Settling is off, since a folder is not a time series.

Settling drops the frames before the ligand arrived, and is on; `--no-settle`
keeps them. It asks where the series of *contacts* becomes stationary
(`boonza.settled` over `pocket_contacts`), because a run is not stationary
while a ligand arrives -- and it is not stationary when a ligand moves from
one place to another either. What tells those apart is that during an
approach the ligand is not yet touching much, so a cut is only taken when the
frames before it touch less than half as much protein as the frames after.
Otherwise it says so and keeps everything:

```
not settling: the 82 frames before frame 82 touch as much protein as the
rest, so they are another state and not an approach
```

## Binding sites across runs

```python
runs = [boonza.open_trajectory(p, s) for p in paths]
found = boonza.sites(s, runs, ligand="resname LIG")

# or, when the runs hold different ligands: each brings its own system
runs = [(boonza.load(f"{d}/solvated.dms"), boonza.open_trajectory(f"{d}/trajectory.dcd"))
        for d in workdirs]  # fmt: skip
found = boonza.sites(runs[0][0], runs, ligand="chain LIG")
found[0].occupancy  # share of all pooled frames
found[0].runs  # how many independent runs visited it
found[0].arrivals  # separate visits, not frames
found.labels  # site of every pooled frame, -1 for bulk
print(found.summary())
```

Where `boonza.poses` asks *how* a ligand sits in one pocket, `sites` asks
*where* it goes at all. Every frame of every ligand copy of every run
contributes one point — the ligand's heavy-atom centroid, with the protein
superposed on a common reference so runs can be compared. The points are
counted onto a grid, and a site is a connected region visited at least
`enrichment` times more often than bulk solvent would explain. Everything
else is labelled -1 rather than forced into a site.

The threshold is an enrichment over bulk, not a number of frames, so it
means the same thing whatever the box size, run length or copy count. Bulk
is worked out from the box the frames actually had, averaged over them, not
from the cell the structure file carries — under a barostat those differ,
and `found.volume` is the one that was used.

The two levels compose: a site says which frames to look at, and those go to
`poses` for the pose within it. Alignment is used only here, where pockets
are many ångströms apart; the pose measure needs none.

```python
rows = found.frames(0, run=0)  # (run, copy, frame) of site 0 in run 0
copy = rows[0, 1]
frames = rows[rows[:, 1] == copy][:, 2]
p = boonza.poses(s, runs[0][frames], ligand=f"fragid {copy} and noh")
```

Ligand copies usually share a residue name and number, so `fragid` is what
tells them apart.

A site's pocket is worth taking from the site rather than from any one
frame:

```python
pocket = boonza.site_pocket(s, runs, found, 0, protein="protein and noh")
p = boonza.poses(s, runs[0][frames], ligand=f"fragid {copy} and noh", pocket=pocket)
```

`site_pocket` keeps the atoms the ligand touches in at least `share` of that
site's frames, counted across runs and copies. Given `pocket=`, the pose
level uses those atoms and nothing else — no protein selection, no cutoff,
no reference frame.

A site is made of ligand *centres*, so only the protein has to be shared:
the ligands themselves may be different molecules, in different numbers and
of different sizes, from one run to the next. That is what lets a screen of
several fragment sets be pooled into one answer — and a site occupied by two
molecules out of a hundred is a different finding from one that fifty visit.

`boonza view` runs it on the trajectory that is open, with nothing written
first: Analyze | Binding Sites adds the result to the models' list — a sphere
at each site, numbered, with the density they were found in. Its box shows
and hides it, a click on it lists its sites, and running again with other
settings adds another beside it. A click on a site goes to a frame where a
copy sits in it and selects the pocket's atoms. What is measured is the
frames as they are drawn (molecules whole, the receptor's chains kept
together, superposed), so a site is where it is shown. The panel opens
with every setting filled in — the ligand, the atoms to align on and the
receptor as selections worked out for the system (a swim's probes by their
chain), the command's own numbers, and the frame interval and temperature of
the run the file came from when its folder says — so each can be edited rather
than guessed. That is one trajectory, so one run: for what several runs agree
on, pool them here.

Sites come most occupied first (`rank="occupied"`, `--rank occupied`): the
share of the frames something is there. `pocket` orders them by the pocket
instead (its room times how enclosed it is), `agreement` by how many copies
chose them, `burial` by enclosure alone. Dwell is what the run measured, and
it can mislead: a sticky patch of surface holds something all run without
being anywhere a ligand fits.

Each frame is read with the receptor put together first. A trajectory keeps
every molecule in the box, so a receptor of several chains is written with
its chains in different periodic images, and superposing that on its alpha
carbons fits a scattered protein onto a whole one. The molecules the align
atoms are in are made whole and moved to the images that bring them jointly
closest before the fit (`glue=`, `--glue` to name others); `--no-pbc`
reads the frames as written, which is right only for a run without a box.
What a pocket is measured against is everything but the ligand, water and
ions (`pocket_protein=`, `--receptor`).

From the command line, either one system with several trajectories, or a
work directory per run:

```
boonza sites solvated.dms --traj run*.dcd -o sites/
boonza sites --workdir boonza_swim/sim_*/md -o sites/      # each with its own solvated.dms
```

```
3 runs, 1350 pooled frames; 47.3% in bulk
site  occupied  runs  copies  arrivals  spread  centre
   0     26.4%     3       2         6    0.7 A     -2.0     7.0     1.0
   1     26.3%     3       2         7    0.7 A      6.0    -0.0     0.0
```

### The density map

`sites` counts the centroids onto a grid on its way to finding sites, and
keeps it:

```python
grid = found.density
grid.enrichment  # (nx, ny, nz), 1 = as often as bulk explains
grid.write_dx("density.dx")  # ChimeraX, VMD and PyMOL read this
```

It is worth having because it finds the sites *without clustering*: the
peaks of the map and the centres of the clusters are two different
calculations, so when they agree you can believe both. `boonza sites -o`
writes it beside `sites.json`.

`boonza view` draws it over the structure, as the surface where the map
crosses a level:

```
boonza view solvated.dms sites/density.dx
```

The level starts three standard deviations over the map's mean and follows a
slider (Window | Density Maps), where the surface can also be turned into a
mesh or made more see-through. It is coloured by density: blue at the level,
through to red where the map gets highest inside what is drawn, so the hot
spots stand out from the shoulders. One colour of your choosing is the other
way, and the density of a Binding Sites result can take a colour for each
site. Any `.dx` map opens the same way,
from the command line or File | Open, as do MRC and CCP4 maps (`.mrc`, `.map`,
`.ccp4`, gzipped or not: a cryo-EM reconstruction, a crystallographic map)
and Gaussian cube files (`.cube`). A map of more than 17 million points is
averaged in blocks to a coarser grid before it is drawn. A reconstruction is
first drawn in one colour at the level its highest hundredth of points lie
over, and a crystallographic map as a mesh one σ up; neither is the depositor's
recommended level, which the file does not carry.

Over the level's slider is the map's histogram, on the slider's own scale (the
heights are logarithmic): the tall heap is solvent or bulk, and the level
belongs where it has ended. The line in it is the level, and can be dragged.
While the level moves, a large map is drawn from every second or fourth point
so that the surface follows the hand; it is drawn whole when the slider is let
go.

An MTZ file (`.mtz`) holds reflections, not a map, and the view makes the maps
from it: `boonza view model.pdb refined.mtz` draws the 2mFo-DFc map as a blue
mesh at 1 σ and the difference map as a green mesh at 3 σ (red at −3 σ),
from the columns a refinement writes (`FWT`/`PHWT` and `DELFWT`/`PHDELWT`, or
Phenix's `2FOFCWT`/`PH2FOFCWT` and `FOFCWT`/`PHFOFCWT`). A crystal's map has no
edge, so it is kept within 5 Å of the atoms of the structure opened with it
(one unit cell where there is none); its levels are in σ of the whole cell's density. An MTZ
of measured intensities alone, with no phases, has no map to draw.

A map with both signs (an electrostatic
potential) can be drawn at minus the level too, in red. A saved session
(File | Save Session) keeps its maps, with their levels.

## Comparing different molecules

`poses` compares a molecule with itself, frame by frame. It cannot say
whether *two different* molecules sit the same way, because no atom of one
answers to an atom of the other. A fingerprint describes a frame by what the
ligand is near rather than where its atoms are, so it has the same length and
the same meaning for every ligand:

```python
a = boonza.interaction_fingerprints(s, frames, ligand="fragid 3 and noh")
b = boonza.interaction_fingerprints(s, frames, ligand="fragid 7 and noh")
boonza.similarity(a.mean(), b.mean())  # 1 the same residues, 0 none in common
a.touched(s)  # ['TYR34', 'LEU58', 'ASP61']
```

Each residue contributes how close the ligand comes to it, softened through
`1 / (1 + exp((d - center) / width))`, so a residue at `center` counts a half.
A hard cutoff would make a residue flicker in and out as the ligand breathes;
this does not, and the test suite checks that it varies less frame to frame
than a threshold does.

Pass `residues=` to fix the columns, which is what lets fingerprints from
different ligands — or from different systems sharing a protein — be compared.

For a whole site at once, one row per ligand that visited it:

```python
f = boonza.site_interactions(s, runs, found, 0)
f.where  # (run, copy) of each row
boonza.similarity_matrix(f.values)  # every occupant against every other
```

On a real screen this separates what geometry cannot: within a site, unlike
molecules agree at 0.8–0.9, while the average fingerprints of different sites
score 0.0–0.3 against each other. Two sites that score higher than the rest
turn out to be the two that are adjacent and share a residue.

Three ways to look at one:

```python
f.table(s)  # a DataFrame: rows x named residues
f.write_structure(s, "touched.pdb")  # the fingerprint in the B-factor column
boonza.plot_interactions(f, s, "fingerprints.png", labels=names)
```

`write_structure` is the one to reach for first: open the file and colour by
B-factor, and what the ligand touches is on the structure rather than in a
table. The heatmap draws the fingerprints as rows and the residues as
columns, in one hue from light to dark because the value is a magnitude, and
orders the rows so that ligands which agree sit together — which is what
makes two ways of binding one site visible as two blocks. It needs
matplotlib, and returns `False` without it, as the restraint plot does.

## What a pocket asks for

`sites` says where a ligand goes and fingerprints say what it touches.
Neither says what to *put* there, which is the question a designer asks. The
feature maps answer it by counting not atoms but the kind of thing each atom
is — donor, acceptor, aromatic, greasy, charged — so that where donors
gather, a donor is wanted:

```python
maps = boonza.feature_maps(s, runs, ligand="chain LIG")
spots = boonza.hotspots(maps, enrichment=40.0)
boonza.write_hotspots("hotspots.pdb", spots)  # pseudo-atoms: DON, ACC, ARO, HYD, CAT, ANI
maps["Acceptor"].write_dx("acceptor.dx")  # or the map itself
boonza.wanted(spots, site.center)  # what one pocket asks for
```

A feature sits at the centre of its atoms, so an aromatic ring counts once in
the middle rather than six times around the edge. Every family shares one
grid, so the maps can be read against each other — a place that wants an
acceptor and not a donor is the interesting kind — and bulk is worked out per
family, so a library rich in one kind does not make its map look hot
everywhere.

`hotspots` ranks by **how many distinct molecules** put a feature there,
before how enriched it is. A place five unlike molecules choose is a better
bet than one a single molecule sat in for a long time. Each carries a
tolerance radius from the volume of the region, which is what a pharmacophore
query needs.

From the command line, `--features` prints what each site asks for and writes
the maps beside the structures:

```
boonza sites --workdir boonza_swim/sim_*/md --features -o design/
```

```
  site 3:
    Hydrophobe    33 ligands,    161x bulk, radius 1.9 A
    Aromatic      21 ligands,    209x bulk, radius 2.7 A
    Acceptor      20 ligands,     90x bulk, radius 1.1 A
```
## Kinetics of a site

```python
found = boonza.sites(s, runs)
rate = boonza.kinetics(s, found, 0, interval_ns=0.1)
rate.residence_ns, rate.dG, rate.dG_interval, rate.events
print(rate.summary())
```

```
site 0: dG -2.48 kcal/mol [-2.93, -2.33] from the site occupied 40 of 45 ns
  KD 15.1 mM at [L] 127 mM; residence 3.08 ns, from 20 departures and 24 arrivals
  occupied 0.893 of the time, and 0.939 from the rates
```

The affinity is the site's occupancy, not a ratio of rates:

    KD = [L] × (time the site is empty) / (time the site is occupied)

and `dG` is `RT ln(KD)`. `[L]` is the free ligand, every copy of it, counted
per frame so it falls as copies bind. It is the site that is counted, not the
copies: of twenty copies, the one that sits in a site all run makes a site
occupied all run, not a ligand that is unbound 95% of the time. A site that
is never empty has no `KD` to report.

A site's frames are also a two-state series per copy, and the dwells between
transitions give the rates: `k_off` from completed departures over the time
copies spent in the site, `k_on` from completed arrivals over the time the
site was empty, weighted by that concentration — an arrival needs an empty
site. `k_off / k_on` says what the occupancy says, times departures over
arrivals, which is noise; the two are printed side by side as a check on the
boundaries. The concentration uses the mean box of the frames, because
`K_D` goes as 1/V: a box 10% away from the one assumed shifts `dG` by
`RT ln(1.1)`, about 0.06 kcal/mol — small, but a bias rather than noise.
Pass `volume_A3` to override it.

Three things decide whether those numbers mean anything.

**Hysteresis.** A copy arrives within `r_in` of the site and leaves only past
`hysteresis` times that. With a single boundary the ligand recrosses it
constantly and every crossing is counted as a departure. On a test process
that really departs 138 times, one boundary finds 2949 and reports a
residence time of 0.97 ns instead of 20 ns; two boundaries find 132.

Worth knowing which way this bites: `dG` moved by 0.06 kcal/mol across that
whole range, because it is the occupancy, and a recrossing moves almost no
time from one side to the other. **The boundary hardly matters for thermodynamics and decides
everything for kinetics.**

**Censoring.** A run ends because the wall clock ran out or because
`boonza md --early-stop` saw the ligand leave — not because the dwell ended.
Such a stretch counts its time but not an ending, which is the
maximum-likelihood treatment and the reason an early-stopped run biases
nothing.

**Evidence.** Every number carries the count it rests on. `dG_interval` comes
from resampling whole runs with replacement, so it carries run-to-run
disagreement that a Poisson count cannot see, and `consistent` checks the
occupancy the rates imply against the occupancy the frames show — two routes
to one number, so disagreement means the states are wrong.

From the command line, add `--interval-ns` to `boonza sites`:

```
boonza sites solvated.dms --traj run*.dcd --interval-ns 0.1 -o sites/
```

## Kinase conformational state

```python
st = boonza.kinase_state(s)  # one kinase domain; chain="A" to pick one
st.label  # "DFGin-BLAminus", "DFGout-BBAminus", "DFGout-None"
st.spatial, st.cluster, st.cluster_distance
st.d1, st.d2, st.dihedrals, st.chi1  # what the two labels were decided from
st.chelix, st.cb_distance, st.salt_bridge  # "in" or "out", and the Lys-Glu distances
st.spine, st.loop, st.active  # spine contacts, "extended" or "folded", BLAminus and C-helix in
boonza.kinase_states(s)  # every domain of every chain, as a list
```

The two labels are those of Modi and Dunbrack (PNAS 2019), assigned as Kincore
assigns them (Nucleic Acids Res 2022).

**Where the DFG-Phe ring is.** D1 is the distance from its Cζ to the Cα of the
fourth residue after the conserved αC Glu, D2 to the Cα of the conserved β3 Lys.

| Spatial group | D1 | D2 | Phe is |
| --- | --- | --- | --- |
| DFGin | ≤ 11 Å | ≥ 11 Å | under the C-helix |
| DFGout | > 11 Å | ≤ 14 Å | in the ATP site |
| DFGinter | ≤ 11 Å | < 11 Å | in between, pointing up at the β sheet |

**How the backbone puts it there.** φ and ψ of the residue before the DFG (X), of
the Asp and of the Phe are compared with the centroids of the published clusters
(`boonza.kinase.CENTROIDS`, Table S2 of the 2019 paper) that belong to the
structure's spatial group and have its Phe χ1 rotamer. The distance is the mean
over the six angles of 2(1 − cos Δθ), and the nearest centroid closer than 0.45
(about 40° an angle) names the cluster. Farther than that, the cluster is `None`
and the structure keeps its spatial group.

| Spatial group | Clusters |
| --- | --- |
| DFGin | BLAminus (the active one), BLAplus, ABAminus, BLBminus, BLBplus, BLBtrans |
| DFGout | BBAminus (what type II inhibitors bind) |
| DFGinter | BABtrans |

The letters are the Ramachandran regions of X, Asp and Phe (A alpha, B beta, L
left) and the word is the rotamer. The DFG Gly is not part of the definition, but
its nitrogen closes the Phe ψ: in a structure whose loop after the DFG was
modelled, the third letter rests on a modelled atom.

The rest is as the 2019 paper defines it: the C-helix is in when the Cβ atoms of
the αC Glu and the β3 Lys are within 10 Å; a regulatory-spine contact is two side
chains within 4.5 Å (HRD-His to DFG-Phe, and DFG-Phe to the residue four after the
αC Glu; the β4 residue is not looked for); the activation loop is extended when the
N of its sixth residue is within 3.5 Å of the O of the residue before the HRD.

The conserved residues are found without a sequence alignment. The sequence
gives the candidates: a catalytic loop H/Y-x-D-x4-N, the D-F/L/M/W/Y-G that
follows its Asp by 14 to 40 residues, a Lys in A/C-x-K 95 to 260 residues before
that, and the Glu 8 to 30 residues after the Lys (spacings in residue numbers, so
a gap in the structure does not shorten them). The structure then chooses, from
the C-terminal lobe, which does not move with the C-helix: the Lys whose Cα is
nearest the DFG-Asp Cα, and of its Glu the one whose Cα is nearest the HRD-His
Cα. No salt bridge is asked for, since an inactive kinase has none. A Lys more
than 17 Å from the DFG Asp is not β3 (it is 9 to 14 Å away in every kinase
checked), and the domain is then left out, not guessed.

For a kinase this misses, or one with another residue there (a kinase-dead
Lys-to-Met, the His that ERBB3 has for the Glu), give the residue numbers:
`kinase_state(s, lys=271, glu=286, dfg=381)`.

`benchmarks/kinase_table_s7.py` runs this on the 130 chains of Table S7 of the
2019 paper (26 approved inhibitors, 42 kinases): 126 get the paper's spatial
group and cluster with nothing given, 128 with the residues of the two kinases
above given. The other two are both chains of 3UE4, which the paper's clustering
put in DFGinter and the thresholds here put in DFGout (D1 11.2 and 11.5 Å).

```
boonza kinase 2GQG.pdb 2HYY.pdb          # one row per kinase domain
boonza kinase prepared/*.mae --json      # every measured value
```

### The segments of a kinase

`boonza.kinase_regions` finds the segments people name when they talk about a
kinase, and `boonza view` colors them: View | Protein Family | Kinase.

| key | segment | color in the viewer |
|---|---|---|
| `gly` | the glycine-rich loop (P-loop), GxGxxG | green |
| `lys` | the β3 lysine (VAIK) | blue |
| `alphac` | helix C | orange |
| `gatekeeper` | the gatekeeper, at the back of the ATP pocket | magenta |
| `hinge` | the three residues after it, which bind the adenine | cyan |
| `catalytic` | the catalytic loop, HRDxxxxN | yellow |
| `dfg` | the DFG motif | purple |
| `aloop` | the activation loop, from after DFG to APE | red |

```python
from boonza.kinase_regions import find_kinases, kinase_regions

find_kinases(sequence)  # per domain: like, score, regions {key: (start, stop)}
kinase_regions(s)  # the same for a System: chain, regions {key: residue indices}
```

In the viewer each segment's ribbon and carbons take its color over whatever the
model was colored by, and the rest of the protein keeps its colors. A panel lists the
segments with their residues: a segment's colored square turns its color off and on,
its name selects its residues. The menu item again takes all the colors off.

The catalytic loop and DFG are the motifs above, and the activation loop ends at the
first A/P/S/G-P/L/W/I-E 15 to 40 residues after DFG (none, as in WEE1: no loop is
marked). The N-lobe cannot be read that way: the gatekeeper stands 43 to 70 residues
before the catalytic Asp, depending on the kinase insert. So the 280 residues before
the catalytic loop are aligned (locally, BLOSUM-62) to the N-lobes of 49 human kinases
whose Lys, Glu and gatekeeper are known, and the best match's are carried over. Found
from the other 48, 48 of the 49 have their gatekeeper right (MAPKAPK2 is one residue
off). Helix C is the helix
around its Glu when there is a structure, else six residues either side of it. This
is a second way to the Lys and Glu, from the sequence alone; `kinase_state` chooses
its own from the structure, and for an unusual kinase the two can differ. Atypical
kinases (PI3K-like, alpha kinases) have none of the motifs and are not found.

## Rings

```python
rings = boonza.sssr(s)  # msys GetSSSR: rings in ring order
rings = boonza.sssr(s, all_relevant=True)
boonza.ring_systems(s, rings)  # fused ring systems
```
