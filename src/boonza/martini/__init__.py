"""Martini 3 coarse-graining, after martinize2 (vermouth), with its data files."""

from pathlib import Path

from .build import Martinized, convert_dssp_to_martini, force_field, martinize
from .md import equilibrate, in_the_box, settle
from .membrane import bilayer, lipid_templates, membrane, plan, tube, vesicle
from .rcsu import contact_map
from .solvate import solvate

PARAMETERS = Path(__file__).resolve().parent.parent / "data" / "martini" / "params"
NONBONDED = "martini_v3.0.0.itp"  # particle definitions and Lennard-Jones interactions
#: Martini 3's lipids: the 2021 release, 113 of them.
LIPIDS = ("martini_v3.0.0_phospholipids_v1.itp", "martini_v3.0_sterols_v1.0.itp")
#: The Martini 3 lipidome (Pedersen et al., ACS Cent. Sci. 2025,
#: doi:10.1021/acscentsci.5c00755), some 690 lipids for the same beads: a set of its
#: own, ``martini3.lipidome``, and never given with ``LIPIDS``.  86 names are in both
#: with other parameters (a POPC of 61 A^2 a lipid where the 2021 one has 64 or more),
#: and 43 of those name another molecule: DLPC is dilauroyl there and dilinoleoyl
#: here.  The file naming the bonded parameters comes first, since the others use its
#: names; boonza's own additions come last for the same reason -- lysoPS (OPS 18:1,
#: PPS 16:0), built from the lipidome's blocks and not validated.
LIPIDOME = PARAMETERS / "lipidome"
_NAMED = "martini_v3.0.0_ffbonded_v2.itp"
LYSOLIPIDS = "boonza_martini3_lysolipids.itp"
LIPIDOME_LIPIDS = (_NAMED, *sorted(p.name for p in LIPIDOME.glob("*.itp") if p.name != _NAMED),
                   LYSOLIPIDS)  # fmt: skip
#: The versions that can be built, and the files each one is built from.
VERSIONS = (2, 3)
NONBONDED_FOR = {3: NONBONDED, 2: "martini_v2.2.itp"}
#: The force field each version maps a protein with: vermouth's own files, which
#: is what martinize2 reads.  Martini 2.2 leans on secondary structure where
#: Martini 3 does not -- its backbone bead changes type with the fold.
FORCEFIELD_FOR = {3: "martini3001", 2: "martini22"}
LIPIDS_FOR = {3: LIPIDS, 2: ("martini_v2.0_lipids_all_201506.itp",)}
#: The sets of lipids by name, as ``--lipid-itp`` and the Membrane Builder take them.
LIPID_SETS = {"martini3": LIPIDS, "martini3.lipidome": LIPIDOME_LIPIDS, "martini2": LIPIDS_FOR[2]}
#: Martini 2 defines its water and ions upstream, so boonza includes them
#: rather than writing moleculetypes that would clash: water comes with
#: ``martini_v2.2.itp``, the ions from their own file.  Martini 3's nonbonded
#: file holds no moleculetype at all, so there boonza writes ``solvent.itp``.
IONS_FOR = {2: "martini_v2.0_ions.itp"}


def lipid_files(model, given=None) -> list[str]:
    """The lipid files to build with: those ``given``, where the name of a set
    (``martini3.lipidome``) stands for its files, else the set of ``model`` -- a
    version (2, 3) or a set's name."""
    if given:
        out = []
        for name in given:
            if str(name) in LIPID_SETS:
                out += [str(p) for p in parameters(*LIPID_SETS[str(name)])]
            else:
                out.append(str(name))
        return out
    names = LIPIDS_FOR[model] if model in LIPIDS_FOR else LIPID_SETS[str(model)]
    return [str(p) for p in parameters(*names)]


def version(name) -> int:
    """Which Martini a parameter file is, by its name: 2 or 3."""
    stem = Path(name).name
    for v, f in NONBONDED_FOR.items():
        if stem == f:
            return v
    return 2 if stem.startswith("martini_v2") else 3


def parameters(*names) -> list[Path]:
    """Parameter files that came with boonza, by name; all of them with none.

    The Martini 3.0.0 release from cgmartini.nl and the Martini 3 lipidome
    (``LIPIDS``), unchanged, so that martinizing and building a membrane need
    no separate download, and the Martini 2 files
    for what has not been ported to Martini 3.  The two must not be mixed in
    one system.  Give a path of your own instead wherever one of these is
    taken, to use another version or a lipid boonza does not carry.
    """
    carried = sorted([*PARAMETERS.glob("*.itp"), *LIPIDOME.glob("*.itp")])
    if not names:
        return carried
    out = []
    for name in names:
        here = PARAMETERS / Path(name).name
        if not here.is_file():
            here = LIPIDOME / Path(name).name
        if not here.is_file():
            have = ", ".join(p.name for p in carried)
            raise FileNotFoundError(f"boonza does not carry {name}; it has {have}")
        out.append(here)
    return out


# to_openmm settings for Martini 3: GROMACS's reaction field (epsilon_r 15,
# epsilon_rf infinite) and potential-shifted Lennard-Jones, both cut at 11 Å
OPENMM_OPTIONS = {
    "nonbonded_method": "CutoffPeriodic",
    "cutoff": 11.0,
    "dispersion_correction": False,
    "epsilon_r": 15.0,
    "epsilon_rf": 0.0,
    "lj_shift": True,
}

__all__ = ["FORCEFIELD_FOR", "IONS_FOR", "LIPIDOME_LIPIDS", "LIPIDS", "LIPIDS_FOR",
           "LIPID_SETS", "LYSOLIPIDS",
           "NONBONDED",
           "contact_map",
           "NONBONDED_FOR", "OPENMM_OPTIONS",
           "PARAMETERS", "VERSIONS", "Martinized", "bilayer", "convert_dssp_to_martini",
           "equilibrate", "force_field", "in_the_box", "lipid_files", "lipid_templates",
           "martinize", "membrane", "plan", "parameters",
           "settle", "solvate", "tube", "version", "vesicle"]  # fmt: skip
