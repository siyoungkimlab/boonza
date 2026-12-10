# The Martini 3 lipidome

These files are from https://github.com/Martini-Force-Field-Initiative/M3-Lipid-Parameters
(commit 2121527, Apache License 2.0, see `LICENSE`), unchanged: the `ITPs`
directory without the files boonza already carries one level up
(`martini_v3.0.0.itp`, which is identical, and the ions and solvents).

K. B. Pedersen et al., The Martini 3 Lipidome: Expanded and Refined Parameters
Improve Lipid Phase Behavior, ACS Central Science (2025),
doi:10.1021/acscentsci.5c00755.

`martini_v3.0.0_ffbonded_v2.itp` names the bonded parameters the lipid files
use, so it is included before them (`boonza.martini.LIPIDOME_LIPIDS` lists them
in that order).  They are a set of their own, `martini3.lipidome`.  Many of them
have the names of those in `../martini_v3.0.0_phospholipids_v1.itp` (the 2021
release, `boonza.martini.LIPIDS`, which is what `martini3` means) with refined
parameters, so the two sets are not mixed in one system.
