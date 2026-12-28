---
name: general-code
description: Put general code at the general level, once, with the API the rest of boonza.analysis has. Use this whenever adding, moving or changing an analysis, a measurement or a helper in boonza -- src/boonza/analysis.py, a force-field or model module (grimemadsen, martini, sirah, gaff, openff, mmff, viparr, ffxml), pbc.py, omm.py or md/ -- or about to write something boonza may already do (a warm-up, a cluster or contact count, a disulfide finder, a periodic wrap, a membrane or leaflet measure), or keeping an old name as an alias after a move.
---

# One implementation, at the level it belongs to

A measurement written for one model -- a GrimeMadsen membrane, a Martini slab --
is usually not about that model at all, and once it lives in the model's module
the next model writes its own. boonza has paid for that:

* `area_derivative` (dU/dA at constant volume, a surface tension) was in
  `grimemadsen`, though it works for any OpenMM system; a Martini triolein slab
  needed it next. It is `boonza.analysis` now (#314).
* `clusters` was in `grimemadsen` and joined molecules by their **first bead**:
  a GrimeMadsen triglyceride's glycerol, but a Martini triolein's GL1, a
  diolein's hydroxyl, a POPC's choline. It is `boonza.clusters` by a selection
  now, and `gm.clusters` is gone (#315).
* A membrane-depth measure (where a molecule sits between the leaflets) was
  written by hand in a run's own analysis script, and again for the GrimeMadsen
  diacylglycerol checks. It is `boonza.leaflet_depth`.
* The warm-up after minimizing was written twice (`martini.equilibrate`, 2, 5
  and 10 fs before 20; `grimemadsen.start`, a tenth and a third of the step); it
  is `boonza.md.warm_up` now, each model keeping only its `WARM_UP` steps.
  `martini.in_the_box` wrapped molecules into the box as `boonza.Glue` already
  did, and is gone; `grimemadsen.state` is `boonza.omm.state`.
* Still twice: the disulfide finder (`sirah.build.disulfide_pairs`; a distance
  rule inside `martini/build.py`, which must keep martinize2's rules).

## Where things go

| what | where |
|---|---|
| a measurement on a system or its frames | `boonza.analysis`, exported as `boonza.<name>` |
| periodic boundaries | `boonza.pbc` |
| OpenMM objects to and from a System | `boonza.omm` |
| starting and running simulations | `boonza.md` |
| a model's own parameters, builders and units | its module (`grimemadsen`, `martini`, `sirah`, ...) |

A model module keeps only what is the model's: `grimemadsen.temperature_of`
(its parameters are in kT), a builder, a bead table. If a function would work on
another model's system unchanged, it is not the model's.

## Before writing, look

`grep -rn` for the job, not the name: `def .*cluster`, `computeVirtualSites`,
`minimizeEnergy`, `"SG"`, `% box`. If boonza already does it somewhere
narrower, move that and use it rather than writing a second. If two versions
exist, make them one, and say in the PR which behaviour each caller keeps.

## When something moves

* **The old name goes.** No alias, no re-export for compatibility: two names for
  one thing is the confusion this skill is for. Update every caller, test and
  page in the same PR (`grep -rn` the old name over `src tests docs examples
  benchmarks`), and say in the PR that scripts elsewhere using the old name need
  the new one.
* Regenerate `docs/reference.md` (`python docs/gen_reference.py`), moving the
  entry in `docs/gen_reference.py` to the group it now belongs to.
* A guide section where users will look for it (`docs/guide/analysis.md` for an
  analysis), and a pointer from the page that used to describe it.

## The analysis API

Every function in `boonza.analysis` reads the same way, so a new one should too:

```python
def name(system, sel, positions=None, *, model_specific_number, weights=None): ...
```

* **`sel`**: what to measure, as a selection string, an AtomSel or atom indices
  (`_ids`). Not `name=`, `beads=`, `residues=` arguments: a selection says all
  three, and indices let a caller choose per frame. Where a molecule needs one
  point, use the centre of its selected atoms, made whole across the box
  (`_centres`): one bead selected is that bead, several are their centre.
* **`positions`**: frames as `_frames` / `_each_frame` read them -- the
  system's trajectory when it was loaded with one, else its own positions; or a
  trajectory, a `Frames` block, an array or one `Frame`. Boxes come with the
  frames: no separate `cell` argument. One frame gives one result, frames a list
  (or an array with a frame axis).
* **`weights`**: `None` (alike) or `"mass"` or an array (`_weights`), as
  `radius_of_gyration` has them, wherever atoms are averaged.
* **A number that depends on the model** (a cutoff, a reach in Å) has no default,
  or a default that suits any model; it never silently carries one model's value.
  Keyword-only.
* **No hidden conventions.** "The first bead", "the first residue", a bead
  name assumed for every model: make the caller say it.

## Checking a change

* Tests beside the function's (`tests/test_analysis.py`), on a small system
  boonza builds itself; for a periodic quantity, check it is unchanged when
  everything is shifted across the box.
* In a worktree, test the worktree's code: `PYTHONPATH=$PWD/src pytest ...`
  (the env's editable install points at the main checkout).
* `ruff check` and `ruff format --check` over `src tests benchmarks docs
  examples`, as CI runs them; the guides' Python is formatted too.
* One topic per PR.
