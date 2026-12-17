# The volume200 presets

`volume200` (`boonza/data/cavity/presets/volume200.json`) is `boonza cavity`'s preset:
SiteMap's own thresholds, with only the two that depend on the beads tuned, and sites ranked
by their volume. It replaced two presets tuned with a contact filter and fitted SiteScore
weights (static200 and dynamic200, since removed), which it matched with two thresholds.

```bash
boonza cavity traj --workdir run/md_solute --model martini3 -o cavity/ --preset volume200
```

## What it is

- **A point is a site point** if it is outside the protein (d^2/R^2 >= `outside` for every
  bead) and enclosed: at least `enclosure` of 110 rays enter a bead within 10 A, the rays
  sampled every 2 A (the grid spacing). No contact filter: boonza computes no probe
  energies.
- **Everything else is SiteMap's:** 3 neighbours within 1.76 grid steps, groups of at least 3
  points, merging across gaps of up to 6.5 A while one group is at most 100 A^3, sites after
  the first of at least 15 A^3, ten sites at most.
- **Sites are ranked by volume.** The score is 0.1 sqrt(V): only its order matters, the 0.1
  keeping p = 1 / (1 + exp(-score)) away from 1. Pockets in a run are ranked by its 90th
  percentile over their open frames, so by the 90th percentile of their volume.

| | outside | enclosure (of 110 rays, within 10 A) |
|---|---|---|
| Martini 2 | 2.00 | 0.675 |
| Martini 3 | 2.75 | 0.60 |
| SIRAH | 3.00 | 0.60 |

Martini 2 went 1.75 / 0.70 -> 2.25 / 0.60 -> 2.00 / 0.65 -> 2.00 / 0.675 on 2026-12-16; see "Martini 2 has
to serve two paths" below.  Martini 3 and SIRAH were **retuned under the present site finding** on the 200
fpocketSet200 training runs and came **first of 110** each, so the pairs they have had all
along are still the right ones.

## How the two thresholds were chosen

On MD frames of the 200 training complexes' runs (5 frames of each 100-ns run, 1000 per
model, the ligand left out and placed on each frame by superposition), with sites ranked
by volume, `outside` 1.75-3.5 and `enclosure` 0.55-0.70 were scanned per model and the pair
with the best 1/2 (1/2 (Top-3 + Top-7) + fill) kept. Top-1 is not tuned for: a protein has
several real pockets. Nothing else is fitted.

On those frames (Top-1 / 3 / 5 / 10, fill):

| model | volume200 |
|---|---|
| Martini 2 | 0.49 / 0.64 / 0.68 / 0.71, 0.21 (at the old 1.75 / 0.70) |
| Martini 3 | 0.63 / 0.77 / 0.80 / 0.82, 0.30 |
| SIRAH | 0.51 / 0.67 / 0.72 / 0.74, 0.22 |

## Martini 2 has to serve two paths (2026-12-16)

Martini 2 is the one model whose thresholds answer two questions at once: what suits
coarse-grained frames, which they were tuned on, and what suits all-atom frames mapped onto
beads, which pack more tightly and want a looser `outside`.  Measured on the Schrödinger
set's 43 pairs x 3 replicates, under the site finding of this page, PPc Top-10:

| | coarse-grained Martini 2 | AA mapped to Martini 2 |
|---|---|---|
| | no probes / whole aa / side chain | no probes / whole aa / side chain |
| 1.75 / 0.725 | 82 / 84 / 82 | 78 / 78 / 74 |
| 1.75 / 0.70 | 81 / **88** / 78 | 80 / 72 / 70 |
| 1.75 / 0.675 | **85** / 86 / 82 | 75 / 68 / 66 |
| 1.75 / 0.65 | 84 / 83 / 82 | 72 / 69 / 63 |
| **2.00 / 0.675** | 85 / 85 / **85** | **85** / 80 / **83** |
| 2.00 / 0.65 | 81 / 81 / 77 | 84 / **84** / 81 |
| 2.00 / 0.625 | 81 / 82 / 74 | 80 / **84** / **83** |
| 2.00 / 0.60 | 81 / 77 / 79 | 78 / 81 / 81 |
| 2.25 / 0.60 | 76 / 75 / 75 | 84 / **87 / 86** |

`outside` 1.75 is strong on coarse-grained frames and weak on mapped ones; dropping
`enclosure` at 2.00 is the reverse.  **2.00 / 0.675 is best of all nine coarse-grained and
within a point of best mapped**, so the trade-off the other pairs face mostly does not apply
to it.  It is also fourth of 110, and the best of its `outside` column, on the fpocketSet200
retune under this site finding.

Why 0.675 and not 0.65 or 0.625: once `outside` is 2.00 the mapped arm barely feels
`enclosure` -- 7, 2 and 2 points across the four values -- while the coarse-grained arm
feels it a great deal, 4, 9 and 10.  So `enclosure` is chosen by the coarse-grained side at
little cost to the other.

Replicate SDs here are 1 to 15 points, so read the differences of 7 points and more and
treat a point or two as noise.

### What was measured when Martini 2 first moved, and why it was undone

**This retune was undone the same day, and the reason is worth keeping.** It was
measured against the grouping of the time -- the neighbour test and the merge step -- and
both were removed hours later (see the site-finding section above). The cliff that made
1.75 fail on mapped all-atom coordinates was a property of that grouping: a site could be
several blobs bridged across empty space, and at a tight `outside` the bridges carried it.
Under the grouping that replaced them a site is a solid lump of touching points, and with
the two changes shipped together native Martini 2 lost 10 points of Top-10 with
whole-amino-acid probes while the all-atom path kept its gain from the new grouping alone.
So Martini 2 is back at the pair tuned on coarse-grained frames, and the real conclusion
is that the thresholds should be retuned under the new grouping rather than inherit a fix
aimed at the old one.

What was measured at the time:

`cavity traj` reads an all-atom run by mapping each frame onto the model's beads. Mapped
beads sit on idealised all-atom geometry and pack more tightly than thermalised ones, and
Martini 2's `outside` 1.75 sat on a cliff: at 1.50 the whole surface merges into one site.
Rescanning 99 pairs on mapped all-atom frames put 1.75 / 0.70 **43rd**, 0.093 of the
objective behind 2.25 / 0.60 (bootstrap over systems: every resample). Martini 3 (2.75) and
SIRAH (3.00) sit on flat ground and were unaffected.

Confirmed through the whole pipeline on the Schrödinger set's 43 pairs, 3 replicates
(PPc Top-1 / 3 / 5 / 10, %, all-atom runs mapped onto each model):

| model | no probes | whole-amino-acid probes | side-chain probes |
|---|---|---|---|
| Martini 2, 1.75 / 0.70 | 40 / 59 / 70 / 80 | 38 / 57 / 66 / 72 | 33 / 54 / 62 / 68 |
| **Martini 2, 2.25 / 0.60** | **50 / 68 / 73 / 84** | **51 / 70 / 75 / 81** | **48 / 66 / 78 / 85** |
| Martini 3 | 50 / 71 / 78 / 83 | 42 / 68 / 76 / 81 | 47 / 66 / 76 / 81 |
| SIRAH | 49 / 71 / 78 / 88 | 52 / 71 / 75 / 83 | 48 / 67 / 80 / 86 |

Replicate by replicate, 2.25 / 0.60 is ahead of 1.75 / 0.70 in 31 of 36 cells
(3 probe sets x 4 k x 3 replicates), and level with Martini 3 and SIRAH.

**The cost on native Martini 2 MD, and why it is smaller than it first looked.** Rescanning
the 200 training runs' own coarse-grained frames puts 2.25 / 0.60 12th of 110, behind
1.75 / 0.70 by 0.029 of the objective (Top-3 0.604 vs 0.639, Top-10 0.664 vs 0.713;
bootstrap over the 200 systems [+0.007, +0.054], the old pair better in every resample).
That loss does not reproduce on the Schrödinger set's own coarse-grained runs (129 runs,
every 10th frame), where the two pairs are indistinguishable and 2.25 / 0.60 is ahead at
the shallow ranks:

| coarse-grained Martini 2, Schrödinger set | Top-1 | Top-3 | Top-5 | Top-7 | Top-10 | fill | objective | rank |
|---|---|---|---|---|---|---|---|---|
| 1.75 / 0.70 | 0.416 | 0.530 | 0.582 | 0.609 | 0.626 | 0.218 | 0.3934 | 6 / 99 |
| 2.25 / 0.60 | 0.429 | 0.543 | 0.576 | 0.591 | 0.599 | 0.213 | 0.3897 | 9 / 99 |

0.004 apart, the old pair ahead in 59% of resamples: a coin toss. So the coarse-grained
penalty is specific to the set the thresholds were first tuned on. For a coarse-grained run
that needs the old behaviour, pass a presets file with 1.75 / 0.70 back
(`--preset mine.json`); on that set the best pair is 2.00 / 0.625 (0.4093), which neither
default uses.

A scan winner does not always carry: Martini 3's best mapped-all-atom pair, 2.50 / 0.55,
gained Top-1 but lost Top-3, 5 and 10 in all three probe sets on the full pipeline, so
Martini 3 kept 2.75 / 0.60 — though both scans agree that its `outside` wants to be 2.50
rather than 2.75, and they disagree only on the enclosure (0.55 mapped-AA, 0.575
coarse-grained). 2.50 / 0.575 has not been through the pipeline.

## Validation: the Schrodinger set's apo runs

40 pairs, 18 probes, EN 500 kJ/mol/nm^2 at 0.9 nm, every frame, as `traj` groups and ranks
(PPc Top-1 / 3 / 5 / 10):

| model | volume200 |
|---|---|
| Martini 2 | 0.43 / 0.63 / 0.75 / 0.85 |
| Martini 3 | 0.55 / 0.68 / 0.80 / 0.90 |
| SIRAH | 0.55 / 0.60 / 0.63 / 0.75 |

These are coarse-grained runs, Martini 2 at the old 1.75 / 0.70.

MxMD + SiteMap on the same pairs, scored the same way: 0.50 / 0.68 / 0.75 / 0.93.

Martini 3 matched or beat the presets it replaced with two thresholds; Martini 2 and SIRAH
lost a pair or two at Top-10.

## The default: volume200, pockets ranked by p_max

`boonza cavity traj` uses volume200 and ranks pockets by `p_max` unless told otherwise
(`--preset`, `--rank`). With volume200, `p_max` is the pocket's largest site over the
frames it is open in. On the Schrödinger set's 43 final apo runs (EN 700 kJ/mol/nm^2 at
0.9 nm, every frame; both 5UXA ligands included), PPc Top-1 / 3 / 5 / 10:

| model | with probes | without probes |
|---|---|---|
| Martini 2 | 0.44 / 0.63 / 0.72 / 0.86 | 0.42 / 0.70 / 0.77 / 0.86 |
| Martini 3 | 0.51 / 0.77 / 0.81 / 0.91 | 0.58 / 0.79 / 0.81 / 0.86 |
| SIRAH | 0.47 / 0.60 / 0.67 / 0.74 | 0.51 / 0.65 / 0.74 / 0.84 |

Coarse-grained runs again, Martini 2 at the old 1.75 / 0.70.

MxMD + SiteMap on the same 43 pairs, scored the same way: 0.47 / 0.65 / 0.74 / 0.93. Ranked
by `p_q90_open` the same pockets reach Top-10 0.77 / 0.88 / 0.72 with probes: `p_max` gains
a pair or two at Top-10 and `p_q90_open` a pair at Top-1.
