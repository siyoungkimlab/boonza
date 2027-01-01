# GrimeMadsen lipids: solvent-free membranes and triglyceride

`boonza.grimemadsen` is the GrimeMadsen lipid model (Grime & Madsen 2019,
[arXiv:1910.05362](https://arxiv.org/abs/1910.05362)): a phospholipid or a
triglyceride is a straight chain of four beads, there is no water and no charge,
and a 50 fs step is stable. It is for what is too large and too slow for
Martini: membranes of tens of thousands of lipids, vesicles, and triglyceride
gathering into a lens. It runs in OpenMM, and needs nothing else.

```python
import boonza
from boonza import grimemadsen as gm
from boonza.md import warm_up

s = boonza.bilayer({"PL": 98, "TG": 2}, model="kim2027", size=400.0)  # 40 nm square, 2% TG
sim = gm.simulation(s, coupling="membrane")  # x and y free of tension, z fixed
warm_up(sim, gm.TEMPERATURE, gm.WARM_UP)  # minimize, velocities, and up to 50 fs
sim.step(1_000_000)
boonza.omm.state(sim, s)  # the positions and the box back into s
boonza.save(s, "membrane.dms")  # with its force field
```

## The model

Beads meet through one pair, boonza's `soft_cosine` nonbonded form. It is given
as a force: a cos(π r / 2 r0) pushing up to r0, then −b sin(π (r − r0) / (rc − r0))
pulling from there to rc, where force and energy are both zero. The well is at
r0 and is 2 b (rc − r0) / π deep. A pair of types has its own a, b, r0 and rc and
there is no combining rule, so a type's row in the nonbonded table is its pair
with its own kind and every other pair is an override.

Bonds are fc (r − 7.5 Å)² with fc = 25 kT/Å², and a phospholipid's two angles are
fc (θ − 180°)². Everything is set in kT, so `temperature` (310 K by default) is
both what the parameters are turned into kcal/mol at and the temperature to run at.

Only four pairs pull, all with b = 7/3/7.5 kT/Å (1.1 times that between
glycerols in `kim2022`): interface with interface, tail with tail, glycerol with glycerol, and
glycerol with tail. Every other pair only pushes.

## Three sets

A system is built from one set, named as the builders' `model`. The sets do not
mix: their beads were not made to meet, and boonza refuses a system holding two.

| | `wen2025` | `kim2022` | `kim2027` |
|---|---|---|---|
| Phospholipids | `PL` (angle 1.0 kT) | `PLS` soft (0.5 kT), `PLT` stiff (2.0 kT) | `PL`, `wen2025`'s |
| Triglyceride | `TG`, one pull for all its pairs | `TG`, as published | `TG`, fitted to it |
| Diacylglycerol | `DG`: a glycerol and two `PL` tails | none | `DG`: `TG`'s glycerol and two `PL` tails |
| Bead types | `H I T`, `TGI TGT`, `DGI T` | `H I T`, `TGI TGT` | `PLH PLI PLT`, `TGI TGT`, `DGI DGT` |
| a | 50 kT/Å, 30 between heads; 25 between `TG` beads, 35 between `TG` and `PL` | 25 kT/Å | 50 kT/Å, 30 between heads |
| Head r0 | 7.5 Å | 4.5 Å | 7.5 Å |
| Interface r0, rc | 6.3 Å, 16.5 Å | 7.5 Å, 15 Å | 6.3 Å, 16.5 Å |
| Tail r0, rc | 7.5 Å, 15 Å | 7.5 Å, 15 Å | 7.5 Å, 15 Å (`TG`'s 8 Å, 16.5 Å) |
| A phospholipid's own beads | do not meet | meet, but for bonded ones | do not meet |
| Bead mass | 190 (`TG`: 200) | 200 | 200 |

`wen2025` is the set optimized for large membranes (Wen, Luo & Madsen, Biophys.
Rep. 2025, [doi:10.1016/j.bpr.2025.100238](https://doi.org/10.1016/j.bpr.2025.100238)).
With the older parameters a membrane of 45,000 lipids or more opens pores, and a
larger one buckles and never reaches zero lateral stress; these do neither.
`kim2022` is the set of Kim, Li, Farese, Walther & Voth (J. Phys. Chem. B 2022,
[doi:10.1021/acs.jpcb.1c09683](https://doi.org/10.1021/acs.jpcb.1c09683)) and of
the seipin simulations that followed (eLife 2022,
[doi:10.7554/eLife.75808](https://doi.org/10.7554/eLife.75808)), kept so that
those can be reproduced. That paper's table gives the pull as 1.0 and 1.1 kT/Å;
the potentials its simulations ran with have 7/3/7.5 times that, which is what
boonza uses.

`TG` is in both sets and goes with the phospholipids it is built with. It is
nearly the same molecule in both: in `wen2025` every pair of triglyceride beads
keeps `kim2022`'s numbers (a = 25 kT/Å) but for the pull between two glycerols,
which is 1.1 times the others in `kim2022` and the same as the others here, so
that the set has one pull. The liquid does not tell the two apart (below). Its tail is a type of its own there (`TGT`)
beside the phospholipid's (`T`). Where a triglyceride bead meets a bead of the
optimized phospholipid, a is 35 kT/Å, between the two, with the same pulls and
reach (7.5 Å, 15 Å): at 25 the triglyceride stays dissolved at 6%, and at 50 it
gathers at 2% in a soft membrane. In both sets a triglyceride's own beads meet each other
but for the bonded ones: it has no angles, and that is what keeps it from
folding into a point. Triglyceride beside the optimized phospholipid is new
here, and its checks are below.

`DG` is a diacylglycerol, in `wen2025` only and new here: three beads (`G`, `T1`,
`T2`), a glycerol and two of `PL`'s tail beads, without angles and with only its
bonded beads kept apart, as `TG` is. Its glycerol is a tail bead to another
glycerol and to tails (a = 50 kT/Å, the same b, 7.5 Å and 15 Å), which makes the
liquid an oil, and `PL`'s interface bead pulls it as it pulls another interface
bead but over a shorter reach (6.3 Å, 15 Å and not 16.5 Å), which keeps it under
the interface of a membrane up to about 20%. That reach is the one number it adds
to the set. Its checks are below too.

`kim2027` is `wen2025`'s phospholipid with a triglyceride and a diacylglycerol
fitted to it, every bead type named for its molecule (`PLI`, `TGI`, `DGI`, ...) and
every bead's name its type, numbered where one repeats (`PLT1`, `PLT2`). The
triglyceride's glycerols push each other from 7 Å and do not pull, and its glycerol
and tails pull from 8 Å to 16.5 Å: 1.58 nm³ a molecule (triolein's 1.61), 28 mN/m,
and nearly half its glycerols outermost at the liquid's surface. The diacylglycerol
is the same glycerol on two phospholipid tails (`DGT` is `PLT` in every pair): 1.13
nm³ and 16.5 mN/m, where diolein has 1.12 and 17.2. The phospholipid's interface
bead pulls either glycerol at 0.75 of its pull on another interface bead, so that
triglyceride gathers between a membrane's leaflets from 4% but not at 3%, and the
leaflets hold 9.5, 18, 23 and 27 mol% diacylglycerol at 10 to 40% (Campomanes, Zoni
& Vanni 2019: 9.3, 18.5, 22.5 and 24). Where two molecules meet, a glycerol or an
interface bead takes any tail for its own molecule's, and two tails meet as the
phospholipid's do; diacylglycerol and triglyceride have not been run together yet.

The angle is the model's one knob: `angle=1.5` (kT/rad²) stiffens every lipid of
a system that has angles (`TG` has none), `angle={"PL": 1.5}` one kind.

## Your own parameters and lipids

`gm.forcefield("wen2025")` (or `"kim2022"`, `"kim2027"`) is a copy of a set that can be changed
and handed to any builder as `model`; the sets boonza comes with stay as they are.

```python
ff = gm.forcefield("wen2025")
ff.pair("TGI", "TGT")  # (a, b, r0, rc), in kT/Å and Å
ff.pair("TGI", "TGT", r0=7.5, rc=16.5)  # set what is named, keep the rest
ff.A, ff.mass, ff.bond  # a of a pair that is not named; bead mass; bond strength

ff.add_lipid("LPL", ["H", "I", "T"], angle=1.0)  # bead types, head first
ff.add_lipid(
    "XL",
    ["H", "X", "T", "T"],
    names=["H", "X", "T1", "T2"],
    mass=[190, 150, 190, 190],  # one for each bead, or one number
    bonds=[(5.0, 30.0), (7.5, 25.0), (7.5, 25.0)],  # (r0 Å, kT/Å²) of each bond down the chain
    angle=[(120.0, 2.0), (180.0, 1.0)],  # (degrees, kT/rad²) of each three beads in a row
    exclude=1,  # beads this many bonds apart or fewer do not meet (3: none of four do)
)
ff.pair("X", "X", b=gm.B)  # a new type only pushes, until a pair says otherwise
s = boonza.bilayer({"PL": 90, "XL": 10}, model=ff, size=400.0)
```

`gm.B` is the model's attraction, 7/3/7.5 kT/Å (`1.1 * gm.B` for 1.1 times it). In
the two lists a bond left as `None` is the set's (7.5 Å, `ff.bond`), and an angle
given as one number is that strength at 180°; `angle=1.0` alone is every angle.

A molecule is a chain, each bead bonded to the next: there are no branches and no
torsions. A lipid made this way is as untested as its numbers.

## Building

```python
boonza.bilayer({"PL": 1}, model="kim2027", size=(300.0, 200.0), area_per_lipid=64.0)
boonza.bilayer({"PLS": 1, "PLT": 1}, model="kim2022")  # soft and stiff lipids, 1:1
boonza.bilayer({"PL": 94, "TG": 6}, {"PL": 1}, model="kim2027")  # TG in one leaflet only
boonza.vesicle({"PLS": 98, "TG": 2}, model="kim2022", radius=200.0)  # 40 nm across
boonza.tube({"PL": 1}, model="kim2027", radius=150.0, length=200.0)  # along z, 30 nm across
boonza.bilayer({"PL": 90, "DG": 10}, model="kim2027")  # 10% diacylglycerol
boonza.bilayer({"PL": 980, "TG": 20}, model="kim2027", numbers=True)  # a thousand a leaflet
boonza.bilayer({"PL": 200}, model="kim2027", numbers=True, between={"TG": 1}, separation=80.0)
boonza.membrane("vesicle", {"PL": 1}, model="kim2027", radius=200.0, spacing=40.0)  # by shape
gm.bulk({"TG": 512})  # a periodic box of liquid
gm.build([("PL", xyz4), ("TG", other4)], cell=cell)  # your own coordinates
```

The membranes are boonza's, the same functions for Martini and GrimeMadsen:
`boonza.bilayer`, `boonza.vesicle`, `boonza.tube`, and `boonza.membrane` by shape,
with `model` a set's name or a `gm.forcefield` of one's own. A membrane of counted
lipids, or of one `size`, is square; only `size=(x, y)` makes it otherwise.

Lipids go on a lattice, heads out, as many as `area_per_lipid` allows; a
vesicle's or a tube's leaflets are counted on the surface through the middle of
each, `spacing` Å apart (`gm.SPACING`, 30, by default), so the outer one holds
more, and more of it moves lipids from the inner leaflet to the outer. The box
has nothing else in it.

`between` and `separation` make a trilayer, the model of a lipid droplet's
surface: the two leaflets `separation` Å apart and the space between them filled
with the molecules named, as many as it holds at `gm.BEAD_VOLUME` (400 Å³) a bead,
so 8 nm of triolein under 200 lipids a leaflet is about 630 TG. The box grows by
`separation`. `boonza.membrane(shape, upper, lower, model=...)` builds any of the
four shapes (`bilayer`, `trilayer`, `vesicle`, `tube`), checked the same way in
every model.

## Running

`gm.simulation` makes an OpenMM `Simulation` with Langevin dynamics, a 50 fs
step and a thermostat time of 100 ps, which is how the model has been run.
`coupling=None` keeps the box (a vesicle, or a flat membrane at an area you
choose), `"membrane"` lets x and y change together against `tension` with z
fixed, `"isotropic"` scales the whole box (a bulk liquid), and `"axial"` lets z
alone change (a tube along z). For membranes of
tens of thousands of lipids Wen et al. advise a fixed box, set to the area where
the lateral stress vanishes, over a barostat.

`gm.area_derivative(sim)` is dU/dA at constant volume for the state now; its
average is a membrane's tension, or twice a liquid slab's. It is
`boonza.area_derivative`, which works for any OpenMM system
([Analysis](analysis.md#surface-tension)).

### Running with `boonza md`

A system saved as DMS keeps its force field, and `boonza md --model gm` runs it
with the same forces, step, thermostat and couplings as `gm.simulation`, and with
`boonza md`'s checkpoints, restarts, `status.json` and reporters besides:

```python
boonza.save(
    boonza.bilayer({"PL": 90, "DG": 10}, model="kim2027", size=200.0, temperature=298.0),
    "bilayer.dms",
)
```

```bash
boonza md bilayer.dms --model gm --barostat membrane --production-ns 10000
```

`--barostat membrane` is `coupling="membrane"` (z fixed), `axial` is `"axial"`,
`isotropic` is `"isotropic"` and `none` is `None`, all at 0 bar. The system records
the temperature it was built at (`gm.temperature_of(s)`), and `boonza md` runs it
at that one only: its default is 298 K where the builders' is 310 K, so build at
298 K or pass `--temperature 310`. See [GrimeMadsen runs](md.md#grimemadsen-runs).

## Clusters

`boonza.clusters` ([Analysis](analysis.md#clusters)) finds every cluster of the
molecules a selection picks -- here the triglyceride, by its glycerol bead `G` --
largest first, and what is in none of them:

```python
found = boonza.clusters(s, "resname TG and name G", cutoff=20.0)  # s's own positions
each = boonza.clusters(s, "resname TG and name G", frames, cutoff=20.0)  # one per frame
found[0].size, found[0].share  # the largest: molecules, and out of all TG
found[1].size  # the second largest
found.sizes  # every cluster's size, largest first
found.size(2)  # the third's, 0 in a frame with fewer
len(found.unclustered), found.unclustered_share  # the TG in no cluster
found[0].anisotropy, found[0].radii  # its shape
found[0].wraps  # whether it reaches round the box to itself, along x, y and z
```

Two molecules are together when their glycerols are within `cutoff` (20 Å, two
and a half beads), through the box's edges too, and a cluster is everything joined
that way with `minimum` molecules at least (2); the rest is `unclustered`.
The largest cluster's `share` is how far nucleation has gone, and `found.share(k)`
gives it for the k-th largest without failing where there is none, which is what a
plot against time wants.

A cluster carries its molecules (`residues`), their beads (`atoms`) and the beads'
positions made whole across the box (`xyz`), so its shape can be measured: `center`,
`radius_of_gyration`, `radii` (the root mean square extent along its three principal
axes, longest first) and `anisotropy`, the relative shape anisotropy of the
gyration tensor's eigenvalues,

    kappa² = 1 - 3 (l1 l2 + l2 l3 + l3 l1) / (l1 + l2 + l3)²,

which is 0 for a ball, 1/4 for a flat disc and 1 for a line. `wraps` says along
which of the box's three vectors the cluster reaches round to its own image, as a
layer spanning the box does: it has no edge there, and its shape is one turn's.

## A protein in the membrane: seipin

`gm.seipin()` is human seipin's ring of eleven as it was simulated with the
`kim2022` lipids (Kim et al., eLife 2022): 660 beads, four residues to one, and the
24 phospholipids the ring holds in its middle. A builder puts it in the membrane in
place of the lipids it overlaps:

```python
p = gm.seipin()
s = boonza.bilayer({"PLS": 94, "TG": 6}, model="kim2022", size=600.0, protein=p)  # middle
v = boonza.vesicle({"PLS": 94, "TG": 6}, model="kim2022", radius=300.0, protein=p)  # top
sim = gm.simulation(s)
```

A lipid goes when one of its beads is within `clearance` (6 Å) of one of the
protein's. On a vesicle the protein's axis runs through the centre and the ring
where it crosses the membrane (`p.radius`, 60 Å from the axis) is on the
midsurface, so in one of 300 Å its lumenal domain is 45 Å inside, as it was run.

What is taken from the LAMMPS input, and checked against it:

| | |
|---|---|
| Each chain's shape | the heterogeneous elastic network matched to its all-atom fluctuations, 136 springs a chain |
| Chain to chain, chain to held lipid | 0.1 kcal/mol/Å² between beads within 11 Å (480 springs) |
| Held lipids | the phospholipid's bonds, 25 kT/Å² at 7.5 Å, and no angles |
| Protein bead and protein bead | LAMMPS's `soft`, 25 kT (1 + cos(pi r / rc)), rc = 7.5 Å; the distance they were built at where that is less (75 pairs); nothing between two a spring joins |
| `P0`, 506 beads | every lipid bead: `soft`, 25 kT inside 4 Å |
| `PI`, residues 25, 45, 237, 257 | pulls heads and interfaces at 1.5 b; pushes tails and triglyceride |
| `PT`, residues 29 to 41 and 241 to 253 | pulls phospholipid tails at b and triglyceride at 1.5 b; pushes heads and interfaces |
| `PG`, residues 161, 165 | pulls triglyceride at 1.5 b; `soft` inside 4 Å for the phospholipid |
| `BT`, the held lipids' tails | a tail to tails and triglyceride; pushes heads and interfaces |
| `BH`, the held lipids' heads | pushes every lipid bead |

Built at rest, the 2,048 springs are the LAMMPS data file's to the last digit it
prints, and with every bead moved at random by 1 Å and by 3 Å the springs' and the
pairs' energies are those of the LAMMPS coefficients to 1 part in 10⁵ (25 kT is
15.401 kcal/mol, where the input has 15.4). All 3,780 pairs of a protein bead and a
lipid type are the input's, and so are the 15 pairs of lipid types. The tabulated
pairs of the input are this model's pair exactly: `L_PA`, the one the papers' lipid
tables do not have, is a pull of 1.5 b.

Only the pairs built closer than 7.5 Å get a term of their own (`pair_soft`). The
input gives all 285,390 pairs one, but for the others its rc is the 7.5 Å every two
protein beads have here already, so the energy is the same and two rings in one
system push each other without anything more.

For `kim2022` to tell a triglyceride's tail from a phospholipid's, as `PT` and `PG`
do, the triglyceride's tail is a type of its own there (`TGT`, as in `wen2025`)
with the parameters it had as `T`.

A protein of your own is a `gm.Protein`: bead names, residue numbers, chains,
kinds and positions (z = 0 at the membrane's middle, -z the side that goes inside
a vesicle), the network, and how each kind meets each lipid type. `gm.henm` reads
a fluctuation-matching table for one chain and lays it over as many copies as the
protein has, and `gm.links` ties what that leaves apart:

```python
net = gm.henm("result.txt", copies=11)  # atom i, atom j, r0, K
net += gm.links(xyz, names, [("CBE", "CBE")], cutoff=11.0, k=0.1, skip=net)
p = gm.Protein(
    "ABC",
    names,
    resids,
    chains,
    kinds,
    xyz,
    tuple(net),
    {
        ("PT", "T"): (25.0, gm.B, 7.5, 15.0),  # a, b, r0, rc: a pull
        ("P0", "T"): gm.soft(25.0, 4.0),
    },  # LAMMPS's soft
    radius=60.0,
)
s = boonza.bilayer({"PLS": 1}, model="kim2022", size=400.0, protein=p)
```

A kind and a lipid type that `meets` does not name push each other as two lipid
beads that have nothing to do with each other do. `gm.build(..., proteins=[(p,
xyz), ...])` takes any number, each with its own positions.

The force field is ordinary boonza tables, so `boonza.describe`,
`boonza.openmm_energies` and DMS files work as for any other system. MAE has no
form for this pair and refuses it.

## Checks of triglyceride beside the optimized phospholipid

The triglyceride liquid does not depend on the phospholipid: 512 `TG` at 310 K
give 1.31 nm³ a molecule and a surface tension of 26.8 ± 0.3 mN/m, which are
`kim2022`'s (1.30 nm³, 26.8 ± 0.3 mN/m).

What the one new number (a = 35 kT/Å between `TG` and `PL` beads) was chosen for
is where triglyceride leaves the membrane: it stays dissolved at 2% and gathers
into a lens at 6%, in a soft membrane (angle 0.5 kT) and in a stiff one (2.0 kT).
Each run below is 4,096 `PL` at zero tension and 6 million steps; the number is
the share of the triglyceride in its largest cluster, averaged over the last
fifth.

| `TG` | angle 0.5 kT | angle 2.0 kT |
|---|---|---|
| 2% (84) | 0.08: dissolved | 0.07: dissolved |
| 6% (250) | 0.63: two lenses | 0.79: one lens |

At 6% in the soft membrane the two lenses had not merged by the end, and 205 of
the 250 molecules were in them. Two more runs of each, with `kim2022`'s pull
between glycerols, gave the same (2%: 0.06 to 0.10; 6%: 0.41 to 0.83). With a = 25 kT/Å the triglyceride stayed
dissolved at 6% (0.14 after 20 million steps), and with 50 it gathered at 2% in
the soft membrane.

## Checks of diacylglycerol

`DG` was made for its liquid, and the rest is what the model then gives. Diolein
is 621 g/mol at 0.92 g/cm³, so 1.12 nm³ a molecule, with a tension against water
of 17.2 mN/m (Nakajima, J. Am. Oil Chem. Soc. 2004, as Campomanes et al., Biophys.
Rep. 2021, give it; their all-atom model has 19.1); 512 `DG` at 310 K give 1.13 nm³
and 17.7 ± 0.7 mN/m, and at the liquid's surface the glycerol is the outermost bead
of half the molecules (a third would be chance).

That is the work of one pair, the glycerol and a tail: (7.5 Å, 15 Å, 35 kT/Å,
0.8 b). As a tail to tails, (7.5, 15, 50, b), the liquid has 1.12 nm³ but 21 mN/m
and no glycerol turned outward (40%). The weaker pull lowers the tension, and the
softer push takes back most of the volume it adds:

| glycerol and tail | nm³ a molecule | mN/m | glycerol outermost |
|---|---|---|---|
| (7.5, 15, 50, b) | 1.120 | 21.5 | 40% |
| (7.5, 15, 35, 0.9 b) | 1.109 | 19.2 | 43% |
| **(7.5, 15, 35, 0.8 b)** | **1.133** | **17.7** | **50%** |
| (7.5, 15, 25, 0.7 b) | 1.122 | 17.5 | 55% |
| (7.5, 15, 50, 0.8 b) | 1.159 | 16.4 | 52% |

In a `PL` membrane (1,568 lipids at zero tension, 300,000 steps, the last third
measured, one run each), against the diolein in DOPC of Campomanes, Zoni and Vanni
(Commun. Chem. 2019, their Figure 4b): nearly all of it in the leaflets up to 20%,
the leaflets holding about 25 mol% at most, and a lens at 40%. A glycerol is
between the leaflets when it is nearer the membrane's middle than halfway from
where the leaflets' glycerols sit, and in a lens when ten or more of those are
joined within 12 Å.

| `DG` | in the leaflets, mol% of the membrane | theirs | between the leaflets, apart | in a lens |
|---|---|---|---|---|
| 10% | 9.8 | 9.3 | 2% | 0 |
| 20% | 19.4 | 18.5 | 3% | 0 |
| 30% | 27.0 | 22.5 | 9% | 1% |
| 40% | 23.4 | 24 | 8% | 33% |

With the glycerol a tail to tails, too much leaves (17.8 and 14.5 mol% in the
leaflets at 30% and 40%) and a lens begins at 30%; with (7.5, 15, 25, 0.7 b), the
other pair that gives the liquid, too little does (28.7 and 28.2). With the
interface bead's reach at 16.5 Å, as between two interface beads, 38 of 40 mol%
are still in the leaflets at 40%.

The rest of this section was measured with the glycerol a tail to tails and
has not been repeated.

Its glycerol sits 5 Å deeper than the phospholipid's interface bead, and no `DG`
is more likely beside another than chance would have it up to 30%. It crosses
the membrane within the run, which a phospholipid does not, and so it finds the
leaflet it prefers: in a vesicle 20 nm across that began with 10% in both
leaflets, the inner one held 19% and the outer 4% after 300,000 steps (16% and 6%
at 30 nm; 14% and 7%, still changing, in a tube 20 nm across). That is what a
cone does, and it is not the leaflet having room: with a tenth of the outer
leaflet's phospholipids taken out first, the 20 nm vesicle still ends with 18%
inside and 6% outside (22% and 3% with the tenth taken from the inner one).

With triglyceride (about 2,050 lipids, 3,000,000 steps, the last fifth measured,
one run each), `DG` does not stop the oil from gathering and, if anything, helps:

| `TG` | `DG` | largest `TG` cluster | `DG` beside a `TG` | `PL` beside a `TG` |
|---|---|---|---|---|
| 2% | 0 | 11% | | 5% |
| 2% | 10% | 20% | 10% | 3% |
| 2% | 20% | 22% | 10% | 2% |
| 6% | 0 | 82% | | 6% |
| 6% | 10% | 92% | 14% | 3% |
| 6% | 20% | 90% | 14% | 2% |

A `DG` is three to seven times as likely as a `PL` to be beside a triglyceride,
so it lines the lens; with about 40 `TG` at 2%, the clusters there are a few
molecules and one run does not settle whether `DG` lowers the threshold.

A `DG` made as `PL` without its head bead (the interface bead, an angle, none of
its own beads meeting) was tried first and is not this one: its liquid orders
into stacked layers (order 0.6 to 0.9), so it has no surface tension to speak of.

## Checks of vesicles and tubes

`PL` alone, built with the defaults (each leaflet counted at 64 Å² a lipid on the
surface through its own middle, 15 Å from the bilayer's), a vesicle in a fixed box
and a tube 200 Å long with `coupling="axial"`. 200,000 steps, 100,000 for the two
largest; the radius is that of the tail ends.

| Across | Vesicle: lipids | radius, Å | Tube: lipids | radius, Å | length, Å |
|---|---|---|---|---|---|
| 10 nm | 1,071 | 52 to 56 | 1,950 | opens into a flat sheet | |
| 15 nm | | | 2,950 | 76 to 87 | 180 |
| 20 nm | 4,016 | 101 to 104 | 3,925 | 100 to 115 | 180 |
| 30 nm | 8,924 | 151 to 154 | 5,900 | 150 to 165 | 186 |
| 50 nm | 24,632 | 250 to 253 | 9,825 | 250 to 265 | 191 |
| 70 nm | 48,194 | 350 to 354 | 13,750 | 350 to 362 | 197 |
| 100 nm | 98,263 | 500 to 504 | 19,625 | 500 to 502 | 202 |

Every vesicle stays closed and round (the smallest wobbles), with no hole and at
most five lipids crossing between its leaflets. A tube 15 nm across or more holds,
shortening by up to a tenth and widening as it does; one 10 nm across does not,
with the barostat or at a fixed length: lipids leave its inner leaflet within
40,000 steps and it opens into a flat sheet.

