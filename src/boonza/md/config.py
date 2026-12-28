"""Settings for ``boonza md``: defaults, TOML files, the command line, and
what a restart restores.

Precedence: built-in defaults < the TOML file (``--config``) < options on
the command line. Keys and options are ommflow's, except that force fields
are ``forcefields`` (``-f``/``-m``: viparr force fields, or OpenMM XML files),
plus ``ligand_charges`` (``--charge``).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import tomllib
import warnings
from pathlib import Path

PLATFORMS = ("CUDA", "OpenCL", "Metal", "CPU", "Reference")
PRECISIONS = ("mixed", "single", "double")
DIHEDRAL_RESTRAINTS = ("none", "bb", "ss")
#: What holds a coarse-grained protein's fold.  An elastic network holds every
#: pair of beads it spans at a fixed length, so the fold can neither unfold nor
#: open; a Go model puts a Lennard-Jones well on each pair of residues that
#: touch in the structure, so a contact can break and come back.  They are
#: alternatives rather than things to add together, which is why this is one
#: setting and not two switches.
STRUCTURE_BIAS = ("elastic", "go")
#: The settings a Go model is asked for.  Like Martini's rubber bands they are
#: answered when the topology is written, so a run reading a topology that is
#: already built -- a swim's, a restart's -- has nothing left to do with them.
GO_SETTINGS = ("structure_bias", "go_map", "go_eps", "go_low", "go_up", "go_res_dist")
#: Pressure coupling: one scale factor for the box, x and y together with z
#: free (a planar membrane), z alone (a tube along z), or constant volume.
BAROSTATS = ("isotropic", "membrane", "axial", "none")
#: What a position restraint's anchors do when the box changes: follow it, each
#: molecule's centre scaled with the box (GROMACS's refcoord_scaling = com), or
#: stay at fixed coordinates (its refcoord_scaling = no).
POSITION_RESTRAINT_SCALINGS = ("com", "none")
#: What a distance restraint costs past its flat bottom, d = |r - r0| - flat:
#: k/2 d^2, or k d (a constant pull back, k in kJ/mol/nm).
DISTANCE_RESTRAINT_SHAPES = ("harmonic", "linear")
#: What a distance restraint's distance is of: the centres of mass of its two
#: selections (one restraint a set), or every atom of one and every atom of the other.
DISTANCE_RESTRAINT_BETWEEN = ("com", "atoms")
#: What to do about water: pad the solute and make a box, fill the empty space
#: of the input's own cell (a system built elsewhere, a membrane), build a
#: lipid bilayer around the solute (Martini only), or nothing.
SOLVATE_MODES = ("box", "fill", "membrane", "none")
LIGAND_MODES = ("disabled", "auto")
#: GAFF2 from AmberTools (boonza.gaff), or an OpenFF force field through
#: openmmforcefields (boonza.openff): Sage's releases
LIGAND_FORCE_FIELDS = ("gaff-2.11", "openff-2.0.0", "openff-2.1.0", "openff-2.1.1", "openff-2.2.0",
                       "openff-2.2.1", "openff-2.3.0", "mmff94", "mmff94s")  # fmt: skip
#: where a ligand's partial charges come from (boonza.openff.CHARGE_MODELS)
CHARGE_MODELS = ("auto", "am1bcc", "nagl")
#: where a ligand's AM1-BCC charges are computed (boonza.gaff.CHARGE_GEOMETRIES)
CHARGE_GEOMETRIES = ("optimized", "reference")
PROTEIN_EXTENTS = ("matched", "cb")
#: amino acids inside a ligand residue and the protein force field (boonza.gaff.PSEUDOPEPTIDE)
PSEUDOPEPTIDE = ("off", "protein", "types")
#: How Lennard-Jones ends at the cutoff: cut (none), CHARMM's force switch, the
#: potential switch OpenMM builds in (OpenFF's), or GROMACS's potential shift
#: (Martini, SIRAH).  The first three are all-atom choices; the shift is what a
#: coarse-grained topology fixes, and is recorded as such.
LJ_SWITCHES = ("none", "force", "potential", "shift")
#: Lennard-Jones as each all-atom family was parameterized: Amber's (and GAFF2's
#: and OPLS's) cut at 0.9 nm with a long-range dispersion correction, as pmemd
#: runs by default; CHARMM36's force-switched from 1.0 to 1.2 nm with none, as
#: CHARMM-GUI writes it for OpenMM -- its lipids' area per lipid was fitted so.
LJ_CONVENTIONS = {
    "amber": {"dispersion_correction": True, "lj_switch": "none", "lj_switch_nm": None,
              "cutoff_nm": 0.9},
    "charmm": {"dispersion_correction": False, "lj_switch": "force", "lj_switch_nm": 1.0,
               "cutoff_nm": 1.2},
}  # fmt: skip
#: and the coarse-grained models', fixed by their topologies (GROMACS's
#: potential-shifted Lennard-Jones, no correction: boonza.martini, boonza.sirah)
CG_LJ = {"dispersion_correction": False, "lj_switch": "shift", "lj_switch_nm": None}
HYDROGEN_MASS_AMU = 4.0
HMR_INTEGRATION_FS = 4.0

#: viparr force fields used when none are given. Each entry is a force field
#: and the patches merged onto it: phosphorylated residues join ff19SB, since a
#: phosphorylated chain must be matched by one force field. The first force
#: field matching a molecule wins, so Joung-Cheatham monovalent ions come
#: before the Li/Merz set that supplies the multivalent ones.
DEFAULT_FORCEFIELDS = (
    ("aa.amber.ff19SB", "aa.amber.phosaa19SB"),
    ("water.tip3p",),
    ("ions.amber1jc.tip3p",),
    ("ions.amber1234lm_anton.tip3p",),
)

#: The resolutions a run can use.  ``aa`` is all-atom, with force fields
#: applied by viparr or OpenMM; the others are coarse-grained and take their
#: parameters from the topology instead -- boonza coarse-grains the input
#: itself for Martini, while a SIRAH topology comes built by SIRAH's tools.
MODELS = ("aa", "martini2", "martini3", "sirah", "gm")
#: The temperature everything runs and is measured at, in kelvin.  One number
#: for every model and for the analysis too: a dG is in kT, so a site scored at
#: a temperature the probes did not swim at is wrong by the ratio -- twelve
#: degrees is four percent of every dG and every KD reported.
TEMPERATURE = 298.0
#: What a model changes when the setting was not given, on top of DEFAULTS.
#: The temperature is not among them: one default serves every model, and each
#: force field's own papers run at their own (310 K for Martini membranes,
#: 300 K for SIRAH), which is a number to give rather than to inherit.
#:
#: A long step stretches the intervals: 0.01 ns is 500 steps at 20 fs against
#: 5000 at 2 fs, so a checkpoint every 0.1 ns writes as often for the same
#: work.  The monitor's distances move out with the beads, which are wider
#: than atoms -- beads of residues packed against each other sit 0.35 to
#: 0.7 nm apart where heavy atoms touch at about 0.4 -- and it looks every
#: 0.2 ns for three checks in a row, since a bead diffuses fast and a target
#: that steps away for 0.2 ns has not left.
#:
#: Frames come ten times as often as an all-atom run's, for the same reason and
#: one more: how often a frame is written is not a force field's business but a
#: trade of disk against time resolution, and a bead arrives and leaves faster
#: than an atom.  Every rate `boonza sites` reports is dwell times counted in
#: frames, so a visit shorter than the interval is a visit it cannot see; a
#: coarse-grained box is small enough that the frames cost little.  The same
#: number for both models also lets runs of each pool into one analysis, which
#: differing intervals refuse to do.
_CG = {
    "integration_fs": 20.0,
    "pocket_cutoff_nm": 0.8,
    "contact_cutoff_nm": 0.7,
    "detach_cutoff_nm": 1.2,
    "checkpoint_interval_ns": 0.1,
    "production_report_interval_ns": 0.1,
    "monitor_interval_ns": 0.2,
    "confirmation_checks": 3,
}
#: Martini holds a protein's fold with an elastic network, which it needs to
#: keep one (--no-elastic to let the protein find its own shape), and runs
#: with GROMACS's reaction field inside 1.1 nm.
_MARTINI = {**_CG, "cutoff_nm": 1.1, "elastic": True}
#: SIRAH keeps its own backbone terms, and runs with PME inside 1.2 nm, as its
#: own mdp files do (tutorial 7, md_CGPROT.mdp).  It holds its fold as well,
#: with springs between its alpha carbons that a swim adds to the run itself
#: (elastic_network_selection) rather than to the topology, as Martini's are.
#: Its springs skip a pair closer than 0.05 nm, where Martini's rubber bands
#: have no lower bound at all -- the one elastic number the two models do not
#: share, so it is a default of the model rather than of the setting.
_SIRAH = {**_CG, "cutoff_nm": 1.2, "elastic": True, "elastic_lower_nm": 0.05}
#: GrimeMadsen (boonza.grimemadsen): solvent-free four-bead lipids whose system comes
#: built, force field and all, so there is no water to add and no cutoff to choose --
#: each pair ends at its own reach.  It runs as the model has been run: a 50 fs step,
#: a Langevin thermostat of 100 ps (0.01/ps, where every other model has 1/ps), and
#: 0 bar, since nothing in the box presses.  A 50 fs step makes 0.01 ns only 200
#: steps, so a checkpoint every 1 ns, and an equilibration of 1 ns each way after the
#: model's own warm-up (boonza.md.warm_up, grimemadsen.WARM_UP).  It is periodic unless
#: asked not to be: a vesicle has no images to need, and periodic = false runs it in
#: vacuum (run._isolate).
_GM = {"integration_fs": 50.0, "friction_per_ps": 0.01, "periodic": True, "pressure": 0.0,
       "solvate": "none",
       "equilibration_ns": 1.0, "equilibration_report_interval_ns": 0.1,
       "checkpoint_interval_ns": 1.0}  # fmt: skip
MODEL_DEFAULTS: dict = {"martini2": dict(_MARTINI), "martini3": dict(_MARTINI),
                        "sirah": dict(_SIRAH), "gm": dict(_GM)}  # fmt: skip
#: Settings that only an all-atom run has; giving one to a Martini run is an error.
ALL_ATOM_ONLY = ("forcefields", "ligand_mode", "ligandff", "charge_model", "charge_geometry",
                 "ligand_charges",
                 "parents", "protein_extent", "pseudopeptide", "hmr")  # fmt: skip
#: Settings that only a SIRAH run has.
SIRAH_ONLY = ("termini", "strict_mapping")
#: Settings that only a GrimeMadsen run has.
GM_ONLY = ("friction_per_ps", "periodic")
#: Settings a GrimeMadsen run has no use for, beyond the all-atom and coarse-grained
#: ones: it adds no water, holds no fold and watches no ligand, and its pair is
#: neither Lennard-Jones nor cut where one chooses.
GM_REFUSED = ("padding_nm", "box_nm", "saltM", "cutoff_nm", "dispersion_correction",
              "lj_switch", "lj_switch_nm", "rem", "dihedral_restraint",
              "dihedral_restraint_selection", "dihedral_restraint_reference",
              "elastic_network_selection", "repulsion_selection", "early_stop",
              "monitor_ligand", "monitor_chain", "monitor_component",
              "monitor_selection")  # fmt: skip
#: Settings that only a Martini run has.
#: Settings boonza md had and has not: --opm put the protein's own z = 0 at the
#: midplane, which --shift-nm does for any depth.  A configuration that names one is
#: read without it.
RETIRED = ("opm",)
#: What a membrane is beyond a flat bilayer of shares: the same things the viewer's
#: Membrane Builder asks for, built by the same function (boonza.martini.membrane).
MEMBRANE_SHAPES = ("bilayer", "trilayer", "vesicle", "tube")
MEMBRANE_SETTINGS = ("membrane_shape", "lipid_numbers", "between", "between_nm", "radius_nm",
                     "length_nm", "protein_copies", "protein_distance_nm")  # fmt: skip
MARTINI_ONLY = ("elastic_selection", "trust_connectivity",
                "structure_bias", "go_map", "go_eps", "go_low", "go_up", "go_res_dist",
                "upper", "lower", "area_per_lipid",
                "size_nm", "water_nm", *MEMBRANE_SETTINGS,
                "shift_nm", "neutral_termini", "lipid_itp",
                "martini_itp")  # fmt: skip
#: Settings that any coarse-grained run has, Martini's and SIRAH's alike.
#: ``elastic_kJ``, ``elastic_nm`` and ``elastic_lower_nm`` are here rather than
#: with Martini's because both models hold a fold and both are asked the same
#: three questions about it -- how stiff, how far, how close.  What answers them
#: differs: Martini writes rubber bands into the topology, SIRAH springs into
#: the run.
CG_ONLY = ("cg_selection", "gromacs", "elastic", "cofactors", "cofactor_kJ",
           "cofactor_nm", "cofactor_anchors", "cofactor_side_chains",
           "elastic_kJ", "elastic_nm", "elastic_lower_nm")  # fmt: skip

#: The old names for those three, kept so a settings file written before they
#: were shared still loads.  Under SIRAH they are the same setting and the old
#: name is answered by the new one; under Martini they are not -- there
#: ``elastic_*`` is the topology's rubber bands and ``elastic_network_*`` the
#: springs a run can add on top of them, which is a different thing to set.
OLD_ELASTIC_NAMES = (("elastic_kJ", "elastic_network_kJ"),
                     ("elastic_nm", "elastic_network_nm"),
                     ("elastic_lower_nm", "elastic_network_lower_nm"))  # fmt: skip

DEFAULTS: dict = {
    "input_structure": None,
    "model": "aa",
    "workdir": "boonza_md",
    "forcefields": None,
    "ligand_mode": "auto",
    "ligandff": "gaff-2.11",
    "charge_model": "auto",
    "charge_geometry": "optimized",
    "ligand_charges": None,
    "parents": None,
    "protein_extent": "matched",
    "pseudopeptide": "off",
    "solvate": "box",
    "padding_nm": 1.0,
    "box_nm": None,
    "cutoff_nm": None,
    "dispersion_correction": None,
    "lj_switch": None,
    "lj_switch_nm": None,
    "saltM": 0.15,
    "temperature": TEMPERATURE,
    "pressure": 1.0,
    "barostat": "isotropic",
    "surface_tension": 0.0,
    "equilibration_ns": 0.1,
    "equilibration_report_interval_ns": 0.01,
    "production_ns": 100.0,
    "production_report_interval_ns": 1.0,
    "checkpoint_interval_ns": 0.01,
    "performance_interval_ns": 1.0,
    "integration_fs": 2.0,
    # None is the 1/ps every model but gm runs with, and is written nowhere
    "friction_per_ps": None,
    # None for every model but gm, which is periodic unless periodic = false
    "periodic": None,
    "hmr": False,
    "rem": False,
    "strict_mapping": False,
    "dihedral_restraint": "none",
    "dihedral_restraint_kJ": 20.0,
    "dihedral_restraint_selection": None,
    "dihedral_restraint_reference": None,
    "cofactors": False,
    "cofactor_kJ": 700.0,
    "cofactor_nm": 1.2,
    "cofactor_anchors": True,
    "cofactor_side_chains": False,
    "elastic_kJ": 700.0,
    "elastic_nm": 0.9,
    "elastic_lower_nm": 0.0,
    "structure_bias": "elastic",
    "go_map": None,
    # martinize2's -go-eps, -go-low, -go-up and -go-res-dist, which is where
    # these numbers come from; boonza.martini.go holds them as GO_* constants
    "go_eps": 9.414,
    "go_low": 0.3,
    "go_up": 1.1,
    "go_res_dist": 3,
    "elastic_network_selection": None,
    "elastic_network_nm": 0.9,
    "elastic_network_kJ": 700.0,
    "elastic_network_res_min_dist": 2,
    "elastic_network_lower_nm": 0.05,
    "repulsion_selection": None,
    "repulsion_distance_nm": 0.5,
    "repulsion_kJ": 500.0,
    "distance_restraints": None,
    "distance_restraint_reference": None,
    "distance_restraint_kJ": 1000.0,
    "distance_restraint_nm": None,
    "distance_restraint_shape": "harmonic",
    "distance_restraint_between": "com",
    "distance_restraint_flat_nm": 0.0,
    "position_restraints": None,
    "position_restraint_kJ": 1000.0,
    "position_restraint_scaling": "com",
    "seed": 0,
    "precision": "mixed",
    "platform": None,
    "early_stop": False,
    "monitor_ligand": None,
    "monitor_chain": None,
    "monitor_component": None,
    "monitor_selection": None,
    "monitor_interval_ns": 0.1,
    "pocket_cutoff_nm": 0.5,
    "contact_cutoff_nm": 0.5,
    "detach_cutoff_nm": 0.8,
    "confirmation_checks": 2,
    "elastic": False,
    "elastic_selection": None,
    "trust_connectivity": False,
    "upper": None,
    "lower": None,
    "area_per_lipid": 60.0,
    "size_nm": None,
    "membrane_shape": "bilayer",
    "lipid_numbers": False,
    "between": None,
    "between_nm": 6.0,
    "radius_nm": 8.0,
    "length_nm": 10.0,
    "protein_copies": 1,
    "protein_distance_nm": 3.0,
    "water_nm": 2.5,
    "shift_nm": 0.0,
    "cg_selection": "protein",
    "gromacs": False,
    "termini": "Charged",
    "neutral_termini": False,
    "lipid_itp": None,
    "martini_itp": None,
}
_NUMBERS = {
    "padding_nm",
    "box_nm",
    "cutoff_nm",
    "lj_switch_nm",
    "saltM",
    "temperature",
    "pressure",
    "surface_tension",
    "equilibration_ns",
    "equilibration_report_interval_ns",
    "production_ns",
    "production_report_interval_ns",
    "checkpoint_interval_ns",
    "performance_interval_ns",
    "integration_fs",
    "friction_per_ps",
    "dihedral_restraint_kJ",
    "cofactor_kJ",
    "cofactor_nm",
    "elastic_kJ",
    "elastic_nm",
    "elastic_lower_nm",
    "go_eps",
    "go_low",
    "go_up",
    # a residue count, kept a number rather than an integer so the float the
    # command line parses round-trips through a settings file, as
    # elastic_network_res_min_dist does
    "go_res_dist",
    "elastic_network_lower_nm",
    "elastic_network_nm",
    "elastic_network_kJ",
    "elastic_network_res_min_dist",
    "monitor_interval_ns",
    "pocket_cutoff_nm",
    "contact_cutoff_nm",
    "detach_cutoff_nm",
    "repulsion_distance_nm",
    "repulsion_kJ",
    "distance_restraint_kJ",
    "distance_restraint_nm",
    "distance_restraint_flat_nm",
    "position_restraint_kJ",
    "area_per_lipid",
    "water_nm",
    "shift_nm",
    "between_nm",
    "radius_nm",
    "length_nm",
    "protein_distance_nm",
}
_INTEGERS = {"seed", "confirmation_checks", "protein_copies"}
_BOOLEANS = {"hmr", "rem", "early_stop", "elastic", "neutral_termini", "gromacs", "periodic",
             "lipid_numbers",
             "dispersion_correction",
             "cofactors", "cofactor_anchors", "cofactor_side_chains", "strict_mapping",
             "trust_connectivity"}  # fmt: skip
_CHOICES = {
    "model": MODELS,
    "termini": ("Charged", "Neutral", "None"),
    "ligand_mode": LIGAND_MODES,
    "ligandff": LIGAND_FORCE_FIELDS,
    "charge_model": CHARGE_MODELS,
    "charge_geometry": CHARGE_GEOMETRIES,
    "protein_extent": PROTEIN_EXTENTS,
    "pseudopeptide": PSEUDOPEPTIDE,
    "dihedral_restraint": DIHEDRAL_RESTRAINTS,
    "structure_bias": STRUCTURE_BIAS,
    "precision": PRECISIONS,
    "platform": PLATFORMS,
    "barostat": BAROSTATS,
    "membrane_shape": MEMBRANE_SHAPES,
    "position_restraint_scaling": POSITION_RESTRAINT_SCALINGS,
    "distance_restraint_shape": DISTANCE_RESTRAINT_SHAPES,
    "distance_restraint_between": DISTANCE_RESTRAINT_BETWEEN,
    "solvate": SOLVATE_MODES,
    "lj_switch": LJ_SWITCHES,
}
MONITOR_SELECTORS = ("monitor_ligand", "monitor_chain", "monitor_component", "monitor_selection")
#: Settings a restart takes from ``final.toml`` unless they are given again.
RESTARTABLE = (
    "production_ns",
    "integration_fs",
    "periodic",
    "hmr",
    "dihedral_restraint",
    "dihedral_restraint_kJ",
    "dihedral_restraint_reference",
    "equilibration_ns",
    "equilibration_report_interval_ns",
    "production_report_interval_ns",
    "checkpoint_interval_ns",
    "performance_interval_ns",
    "platform",
    "precision",
    "early_stop",
    *MONITOR_SELECTORS,
    "monitor_interval_ns",
    "pocket_cutoff_nm",
    "contact_cutoff_nm",
    "detach_cutoff_nm",
    "confirmation_checks",
)


def forcefield_spec(value) -> tuple[tuple[str, ...], ...]:
    """Force fields as ((name, patch, ...), ...): each entry is a name, or a
    list of a name and the patches merged onto it (viparr's ``-m``)."""
    if not isinstance(value, list | tuple) or not value:
        raise ValueError("'forcefields' must be a non-empty list")
    out = []
    for entry in value:
        names = [entry] if isinstance(entry, str) else entry
        if (
            not isinstance(names, list | tuple)
            or not names
            or not all(isinstance(n, str) and n for n in names)
        ):
            raise ValueError(f"'forcefields' entry {entry!r} must be a name or a list of names")
        out.append(tuple(names))
    return tuple(out)


def is_xml(name: str) -> bool:
    """An OpenMM XML force field file, rather than a viparr force field."""
    return name.lower().endswith(".xml")


def forcefield_kind(spec) -> str:
    """The route: "xml" when every force field is an OpenMM XML file, "viparr" when none is."""
    xml = [is_xml(n) for entry in spec for n in entry]
    if not any(xml):
        return "viparr"
    if not all(xml):
        raise ValueError("give viparr force fields or OpenMM XML files, not both")
    if any(len(entry) > 1 for entry in spec):
        raise ValueError("OpenMM XML force fields take no patches (-m): list each file with -f")
    return "xml"


def describe_forcefields(spec) -> str:
    """``a + patch, b, c``: the force fields in priority order."""
    return ", ".join(" + ".join(entry) for entry in spec)


def ion_water_mismatch(spec) -> str | None:
    """A note when an ion set was fitted for another water model than the
    water force field's, by viparr's names: ``ions.<set>.<water>`` and
    ``water.<model>`` (``tip3p_charmm`` and ``tip3p-fb`` count as TIP3P)."""
    names = [Path(n).name for entry in spec for n in entry]
    waters = [n.split(".", 1)[1] for n in names if n.startswith("water.")]
    if len(waters) != 1:
        return None
    model = re.split(r"[_-]", waters[0])[0]
    odd = [n for n in names if n.startswith("ions.") and n.count(".") == 2
           and n.rsplit(".", 1)[1] not in ("all", model)]  # fmt: skip
    if not odd:
        return None
    return f"{', '.join(odd)}: fitted for another water model than water.{waters[0]}"


def water_model_mismatch(spec) -> str | None:
    """Why the force fields do not pair the protein force field with one of
    its own water models, or None. OpenMM XML files: by
    :func:`boonza.ffxml.water_mismatch`. viparr: TIP3P, which CHARMM
    (``water.tip3p_charmm``, with Lennard-Jones hydrogens) and Amber
    (``water.tip3p``) define differently; other water models are not checked."""
    if forcefield_kind(spec) == "xml":
        from ..ffxml import water_mismatch

        return water_mismatch(entry[0] for entry in spec)
    names = [Path(n).name for entry in spec for n in entry]
    charmm = [n for n in names if n.startswith("aa.charmm.")]
    amber = [n for n in names if n.startswith(("aa.amber.", "aa.DES-Amber"))]
    if charmm and "water.tip3p" in names:
        return f"{charmm[0]} takes CHARMM's TIP3P, water.tip3p_charmm, not water.tip3p"
    if amber and "water.tip3p_charmm" in names:
        return f"{amber[0]} takes water.tip3p, not CHARMM's water.tip3p_charmm"
    return None


def check_settings(values: dict, where: str) -> dict:
    """Validate the types and choices of settings read from a file."""
    legacy = sorted({"proteinff", "waterff"} & set(values))
    if legacy:
        raise ValueError(
            f"{where}: {' and '.join(legacy)} are gone; list OpenMM XML files in "
            'forcefields instead, e.g. forcefields = ["amber19/protein.ff19SB.xml", '
            '"amber19/opc.xml"]'
        )
    # settings there once were: a run written with one of them still reads
    values = {k: v for k, v in values.items() if k not in RETIRED}
    unknown = set(values) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"{where}: unknown setting(s): {', '.join(sorted(unknown))}")
    out = dict(values)
    if isinstance(out.get("solvate"), bool):  # true/false, before fill was a mode
        out["solvate"] = "box" if out["solvate"] else "none"
    for key, v in out.items():
        if key in _BOOLEANS:
            ok = isinstance(v, bool)
        elif key in _INTEGERS:
            ok = isinstance(v, int) and not isinstance(v, bool)
        elif key in _NUMBERS:
            ok = isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)
        elif key == "forcefields":
            out[key] = forcefield_spec(v)
            ok = True
        elif key == "ligand_charges":
            ok = isinstance(v, dict) and all(
                isinstance(q, int) and not isinstance(q, bool) for q in v.values()
            )
        elif key == "distance_restraints":
            # one [first, second] per set of springs, as --distance-restraint gives them
            ok = isinstance(v, list | tuple) and all(
                isinstance(p, list | tuple)
                and len(p) == 2
                and all(isinstance(x, str) and x.strip() for x in p)
                for p in v
            )
            if ok:
                out[key] = [list(p) for p in v]
        elif key == "position_restraints":
            # one selection per set of held atoms, as --position-restraint gives them
            ok = isinstance(v, list | tuple) and all(isinstance(x, str) and x.strip() for x in v)
            if ok:
                out[key] = list(v)
        elif key == "parents":
            ok = isinstance(v, dict) and all(isinstance(p, str) and p for p in v.values())
        else:
            ok = isinstance(v, str) and v != ""
        if not ok:
            raise ValueError(f"{where}: '{key}' has the wrong type: {v!r}")
        if key in _CHOICES and v not in _CHOICES[key]:
            raise ValueError(f"{where}: '{key}' must be one of: {', '.join(_CHOICES[key])}")
    return out


def load_configuration(path) -> dict:
    """Settings from a TOML file, validated."""
    with Path(path).open("rb") as fh:
        return check_settings(tomllib.load(fh), str(path))


def build_parser(prog: str = "boonza md") -> argparse.ArgumentParser:
    """The ``boonza md`` parser; an option left out is left out of the result."""
    d = DEFAULTS
    p = argparse.ArgumentParser(
        prog=prog,
        argument_default=argparse.SUPPRESS,
        description="Prepare and run explicit-solvent MD with OpenMM. Running the same "
        "command on a used work directory resumes it.",
    )
    p.add_argument(
        "input_structure",
        nargs="?",
        metavar="INPUT_STRUCTURE",
        help="structure with hydrogens (PDB, DMS, MAE, mmCIF, SDF, GRO, ...)",
    )

    def numbers(group, items) -> None:
        """Float settings, each with its default, in the group they belong to."""
        for opt, dest, text in items:
            default = f"; default: {d[dest]}" if d[dest] is not None else ""
            group.add_argument(opt, dest=dest, type=float, help=text + default)

    files = p.add_argument_group("files and settings")
    files.add_argument("--config", help="TOML settings; options given here override it")
    files.add_argument("--workdir", help=f"output directory (default: {d['workdir']})")
    files.add_argument(
        "--write-default-config",
        metavar="FILE",
        help="write a commented settings template and exit",
    )
    files.add_argument(
        "--list-components",
        action="store_true",
        help="list the molecules of INPUT_STRUCTURE with their selectors and exit",
    )

    files.add_argument(
        "--model",
        choices=MODELS,
        help="aa (default): all-atom, with the force fields below; martini3 or "
        "martini2: coarse-grained, taking parameters from the topology instead, at "
        "310 K with a 20 fs step and 1.1 nm cut-offs; gm: a GrimeMadsen lipid system "
        "built by boonza.grimemadsen (a DMS carrying its force field), run as it is, "
        "with a 50 fs step, a 0.01/ps thermostat and 0 bar, at the temperature it was "
        "built for",
    )

    cg = p.add_argument_group("Martini (--model martini3 / martini2)")
    cg.add_argument("--upper", metavar="LIPIDS",
                    help="upper leaflet of the bilayer, e.g. POPC:7,CHOL:3 "
                         "(with --solvate membrane)")  # fmt: skip
    cg.add_argument("--lower", metavar="LIPIDS",
                    help="lower leaflet (default: as the upper)")  # fmt: skip
    cg.add_argument("--size-nm", dest="size_nm", type=float, nargs="+", metavar="NM",
                    help="the bilayer's x [y] (nm; default: 10)")  # fmt: skip
    cg.add_argument("--membrane-shape", dest="membrane_shape", choices=MEMBRANE_SHAPES,
                    help="bilayer (default); trilayer: two monolayers with the neutral lipids "
                         "of --between between them (a lipid droplet's surface); vesicle or "
                         "tube: a closed bilayer of --radius-nm, --upper its outer leaflet "
                         "and --lower its inner one")  # fmt: skip
    cg.add_argument("--lipid-numbers", dest="lipid_numbers", action="store_true",
                    help="--upper and --lower are how many of each lipid a leaflet has "
                         "(POPC:123,CHOL:12), not shares: the size then follows from them, so "
                         "leave --size-nm out (a flat membrane only)")  # fmt: skip
    cg.add_argument("--between", metavar="LIPIDS",
                    help="what is between a trilayer's leaflets, in shares, e.g. TO:1 "
                         "(triolein; with --lipid-itp martini3.lipidome)")  # fmt: skip
    cg.add_argument(
        "--protein-copies",  # not --copies: that is a swim's, how many of each probe
        dest="protein_copies",
        type=int,
        help="how many of the protein go in the membrane (default: 1)",
    )
    cg.add_argument("--elastic-selection", dest="elastic_selection", metavar="SEL",
                    help="hold only these residues with the network, e.g. 'chain A' to leave a "
                         "bound peptide free (default: every molecule)")  # fmt: skip
    cg.add_argument("--trust-connectivity", dest="trust_connectivity", action="store_true",
                    help="the structure's bonds are authored and complete, as a .mae or .dms "
                         "from a predictor or a builder is: do not read a close contact between "
                         "two chains as a bond (a disulfide is still found).  Not for a file "
                         "whose bonds were guessed, a PDB among them")  # fmt: skip
    cg.add_argument("--termini", choices=("Charged", "Neutral", "None"),
                    help="SIRAH: the chain ends (default: Charged)")  # fmt: skip
    cg.add_argument("--strict-mapping", dest="strict_mapping", action="store_true",
                    help="SIRAH: refuse a structure missing an atom a bead sits on, instead "
                         "of placing that bead against the bead it bonds to")  # fmt: skip
    cg.add_argument("--cg-selection", dest="cg_selection", metavar="SEL",
                    help="the atoms to coarse-grain (default: protein)")  # fmt: skip
    cg.add_argument("--gromacs", action=argparse.BooleanOptionalAction,
                    help="write the built system in GROMACS's form too (topol.top, an .itp per "
                         "molecule, cg.gro, and the force field it includes), for running or "
                         "checking it there; boonza runs from cg.dms, which carries the "
                         "parameters (default: off)")  # fmt: skip
    cg.add_argument("--neutral-termini", dest="neutral_termini", action="store_true",
                    help="uncharged chain ends")  # fmt: skip
    cg.add_argument("--cofactors", action="store_true",
                    help="hold what Martini has no residue for -- a structural zinc, an ADP, a "
                         "heme -- as inert beads: one uncharged apolar bead per heavy atom, "
                         "banded in place and to whatever coordinates it, there to stop probes "
                         "entering the room it takes and to claim nothing else.  An ion Martini "
                         "does have keeps its own bead and charge instead -- Na, Cl and Ca under "
                         "Martini, and Na, K, Cl, Ca, Mg and Zn under SIRAH, which has more of "
                         "them.  It only "
                         "reaches what --cg-selection picks, so widen that too: "
                         "--cg-selection 'protein or resname ZN HEM'.  Honest while the cofactor "
                         "is buried; one that is not is warned about")  # fmt: skip
    numbers(cg, [("--cofactor-kJ", "cofactor_kJ",
                  "how stiff the bands holding a cofactor are (kJ/mol/nm^2), both the ones "
                  "inside it and the ones tying it to the protein; as stiff as a rubber band "
                  "by default, the two holding the same kind of thing"),
                 ("--cofactor-nm", "cofactor_nm",
                  "how far a cofactor's bead may reach for a backbone bead to tie itself to "
                  "(nm).  Wider than --elastic-nm on purpose: a rubber band joins two beads of "
                  "one chain, and a cofactor sits in a pocket whose walls are further off than "
                  "the next residue")])  # fmt: skip
    cg.add_argument("--cofactor-anchors", dest="cofactor_anchors",
                    action=argparse.BooleanOptionalAction,
                    help="tie the cofactor to the protein around it (default: on).  "
                         "--no-cofactor-anchors leaves it free to move: its own shape is still "
                         "held, and so is any coordination the structure shows, which is a bond "
                         "rather than a guess")  # fmt: skip
    cg.add_argument("--cofactor-side-chains", dest="cofactor_side_chains",
                    action=argparse.BooleanOptionalAction,
                    help="tie it to side-chain beads as well as backbone ones (default: off).  "
                         "It holds the cofactor better -- a benzamidine drifted 1.2 A over 2 ns "
                         "rather than 2.0 -- and it holds the pocket too: the side chains lining "
                         "one came out 40%% less mobile, in every replicate.  Worth asking for "
                         "when the ligand has to stay put, and worth leaving off when "
                         "the pocket is the measurement")  # fmt: skip
    cg.add_argument("--lipid-itp", dest="lipid_itp", nargs="+", metavar="ITP",
                    help="lipid and sterol topologies (default: the carried ones); "
                    "martini3.lipidome stands for the Martini 3 lipidome's")  # fmt: skip
    cg.add_argument("--martini-itp", dest="martini_itp", metavar="ITP",
                    help="the Martini parameter file (default: the carried one)")  # fmt: skip
    numbers(cg, [
        ("--area-per-lipid", "area_per_lipid", "area per lipid (A^2)"),
        ("--water-nm", "water_nm", "water beyond the lipids on each side (nm)"),
        ("--shift-nm", "shift_nm", "move the protein along z (nm)"),
        ("--between-nm", "between_nm", "how far apart a trilayer's leaflets are (nm)"),
        ("--radius-nm", "radius_nm", "a vesicle's or a tube's radius, at its midsurface (nm)"),
        ("--length-nm", "length_nm", "a tube's length (nm)"),
        ("--protein-distance-nm", "protein_distance_nm",
         "the least distance between copies of the protein (nm)"),
    ])  # fmt: skip

    ff = p.add_argument_group("force fields and ligands")
    ff.add_argument(
        "-f",
        "--ff",
        dest="ff_options",
        action="append",
        type=lambda v: ("f", v),
        metavar="FF",
        help="force field, in priority order: a viparr force field, or OpenMM XML "
        "files (e.g. -f amber19/protein.ff19SB.xml -f amber19/opc.xml), not both "
        "(default: ff19SB + phosaa19SB, TIP3P, Joung-Cheatham and Li/Merz ions)",
    )
    ff.add_argument(
        "-m",
        "--merge",
        dest="ff_options",
        action="append",
        type=lambda v: ("m", v),
        metavar="PATCH",
        help="patch the previous -f viparr force field",
    )
    for old in ("--proteinff", "--waterff"):  # ommflow's, replaced by -f XML files
        ff.add_argument(old, help=argparse.SUPPRESS)
    ff.add_argument(
        "--ligand-mode",
        dest="ligand_mode",
        choices=LIGAND_MODES,
        help="auto (default): GAFF2 templates for what the force fields cannot "
        "match; disabled: that is an error",
    )
    ff.add_argument("--ligandff", choices=LIGAND_FORCE_FIELDS,
                    help="the ligands' force field: gaff-2.11 (default, AmberTools), or an "
                    "OpenFF one such as openff-2.2.1 (Sage, through openmmforcefields; "
                    "for free ligands -- what is bonded to the protein stays GAFF2), or "
                    "mmff94 / mmff94s (RDKit alone, instant: the ligand's own energy is "
                    "MMFF94's exactly, its meeting with protein and water is boonza's own "
                    "rule and nobody's validated model; not for boonza fep)")  # fmt: skip
    ff.add_argument(
        "--charge-model",
        dest="charge_model",
        choices=CHARGE_MODELS,
        help="where an OpenFF ligand's partial charges come from: auto (default), what "
        "its force field specifies -- NAGL for openff-2.3.0, AM1-BCC before it; nagl, "
        "openff-nagl's graph network (no quantum calculation: half a second for 500 "
        "atoms, the same in every pose); am1bcc, AmberTools' sqm.  GAFF2 has am1bcc alone, "
        "and MMFF94 its own charges (auto)",
    )
    ff.add_argument(
        "--charge-geometry",
        dest="charge_geometry",
        choices=CHARGE_GEOMETRIES,
        help="where GAFF2 ligands' AM1-BCC charges are computed: optimized (default; "
        "the pose as given, optimized by sqm: minutes for a drug-sized molecule) or "
        "reference (one AM1 calculation at a conformer built from the bonds: under a "
        "second, and the same charges in every pose)",
    )
    ff.add_argument(
        "--protein-extent",
        dest="protein_extent",
        choices=PROTEIN_EXTENTS,
        help="amino acids with GAFF2 atoms keep protein types as far as they match "
        "(matched, the default) or on the backbone and CB only (cb)",
    )
    ff.add_argument(
        "--pseudopeptide",
        nargs="?",
        const="protein",
        choices=PSEUDOPEPTIDE,
        help="a ligand that is part peptide: the amino acids inside it take the protein "
        "force field (types, bonded terms, CMAP), the rest GAFF2.  protein (what the "
        "bare flag means): the protein's charges too, the remainder spread over the "
        "GAFF2 atoms; types: AM1-BCC charges on every atom; off (default)",
    )
    ff.add_argument(
        "--charge",
        dest="charge_options",
        action="append",
        metavar="RES=Q",
        help="formal charge of a ligand residue whose file has none",
    )
    ff.add_argument(
        "--parent",
        dest="parent_options",
        action="append",
        metavar="RES=PARENT",
        help="the standard residue a modified residue comes from, e.g. MSE=MET",
    )

    box = p.add_argument_group("the box: water and ions")
    box.add_argument(
        "--solvate",
        choices=SOLVATE_MODES,
        help="box (default): water and ions around the solute, in a new box; fill: "
        "keep INPUT_STRUCTURE's own cell and fill its empty space, keeping water out "
        "of hydrophobic voids (a membrane); membrane: build a coarse-grained bilayer "
        "around the solute (Martini, with --upper); none: run it as it is",
    )
    box.add_argument(
        "--no-solvate",
        dest="solvate",
        action="store_const",
        const="none",
        help="the same as --solvate none",
    )
    numbers(box, [
        ("--padding-nm", "padding_nm", "solute to box edge (nm)"),
        ("--box-nm", "box_nm", "a fixed box edge instead of padding (nm); "
                               "with solvate = 'membrane', the bilayer's x and y"),
        ("--saltM", "saltM", "NaCl added beyond neutralizing (mol/L, counted against waters)"),
        ("--cutoff-nm", "cutoff_nm", "nonbonded cutoff (nm; 0.9 Amber, 1.2 CHARMM)"),
    ])  # fmt: skip
    box.add_argument("--dispersion-correction", dest="dispersion_correction",
                     action=argparse.BooleanOptionalAction,
                     help="the long-range dispersion correction to energy and pressure "
                          "(default: as the force field was parameterized: on for Amber, "
                          "GAFF2 and OPLS, off for CHARMM36; off under Martini and "
                          "SIRAH)")  # fmt: skip
    box.add_argument("--lj-switch", dest="lj_switch", choices=LJ_SWITCHES[:3],
                     help="how Lennard-Jones ends at the cutoff: none (cut), force (CHARMM's "
                          "force switch) or potential (OpenMM's potential switch); default: "
                          "the force field's, none for Amber and force for CHARMM36")  # fmt: skip
    numbers(box, [
        ("--lj-switch-nm", "lj_switch_nm", "where the switch starts (nm; default: 1.0 for "
                                           "CHARMM36, else 0.2 inside the cutoff)"),
    ])  # fmt: skip

    run = p.add_argument_group("the simulation")
    numbers(run, [
        ("--temperature", "temperature", "K"),
        ("--pressure", "pressure", "bar"),
    ])  # fmt: skip
    run.add_argument(
        "--barostat",
        choices=BAROSTATS,
        help="pressure coupling: isotropic (default), membrane (x and y together, z "
        "free: planar bilayers), axial (z alone, x and y fixed: a tube along z finds "
        "its length), or none (constant volume)",
    )
    numbers(run, [("--surface-tension", "surface_tension", "membrane barostat only (bar nm)")])
    numbers(run, [("--friction-per-ps", "friction_per_ps",
                   "--model gm only: the Langevin thermostat's friction (1/ps); default 0.01 "
                   "for gm, a thermostat time of 100 ps, as the model is run (every other "
                   "model runs at 1/ps)")])  # fmt: skip
    run.add_argument("--periodic", action=argparse.BooleanOptionalAction,
                     help="--model gm only: periodic boundaries (default) or none "
                          "(--no-periodic, with --barostat none): a vesicle in vacuum, its "
                          "pairs cut without images, its centre of mass held still, and a "
                          "wall inscribed in the built cell turning back evaporating "
                          "lipids")  # fmt: skip
    numbers(run, [
        ("--equilibration-ns", "equilibration_ns", "NVT and NPT equilibration, each (ns)"),
        ("--production-ns", "production_ns", "absolute production target (ns)"),
        ("--integration-fs", "integration_fs", "time step (fs; 4 with --hmr)"),
    ])  # fmt: skip
    run.add_argument(
        "--hmr",
        action=argparse.BooleanOptionalAction,
        help="hydrogen mass repartitioning to 4 amu, water untouched (default: off)",
    )
    run.add_argument(
        "--rem",
        action=argparse.BooleanOptionalAction,
        help="minimize first with soft, bounded Lennard-Jones and Coulomb (REM, as "
        "mstool's), then as usual: for a start that clashes (a placed ligand, a "
        "mutation); nothing holds chirality or cis/trans while it is soft "
        "(default: off)",
    )
    numbers(run, [
        ("--equilibration-report-interval-ns", "equilibration_report_interval_ns", "ns"),
        ("--production-report-interval-ns", "production_report_interval_ns", "ns"),
        ("--checkpoint-interval-ns", "checkpoint_interval_ns", "ns"),
        ("--performance-interval-ns", "performance_interval_ns", "rows of performance.csv"),
    ])  # fmt: skip
    run.add_argument("--seed", type=int, help="random seed (default: 0)")

    hold = p.add_argument_group("restraints and repulsion")
    hold.add_argument(
        "--dihedral-restraint",
        dest="dihedral_restraint",
        choices=DIHEDRAL_RESTRAINTS,
        help="hold phi/psi at the input: none (default, nothing is restrained), "
        "bb (every backbone torsion across a peptide bond), ss (only residues in "
        "helices and sheets)",
    )
    hold.add_argument(
        "--dihedral-restraint-selection",
        dest="dihedral_restraint_selection",
        metavar="SELECTION",
        help="with --dihedral-restraint, hold only the torsions whose atoms this "
        "selects, e.g. 'chain A' or 'not chain LIG' (default: every peptide chain in "
        "the system, a bound peptide included); on its own it does nothing",
    )
    hold.add_argument(
        "--dihedral-restraint-reference",
        dest="dihedral_restraint_reference",
        metavar="STRUCTURE",
        help="with --dihedral-restraint, hold phi/psi at their values in this structure "
        "of the same protein (a crystal structure, say) instead of the input's, and "
        "with ss pick the residues from its helices and sheets: a backmapped or "
        "predicted model is held to the structure it came from, not to its own "
        "backbone; residues pair by chain, number and name, and one the reference "
        "lacks is left free; on its own it does nothing",
    )
    numbers(hold, [("--dihedral-restraint-kJ", "dihedral_restraint_kJ",
                    "restraint strength (kJ/mol)")])  # fmt: skip
    hold.add_argument(
        "--structure-bias",
        dest="structure_bias",
        choices=STRUCTURE_BIAS,
        help="what holds a Martini protein's fold: 'elastic' (default) spans every "
        "pair of backbone beads in range with a rubber band, which holds the fold at "
        "its input shape; 'go' puts a Lennard-Jones well on each pair of residues that "
        "touch in the structure, so the fold is a minimum rather than a constraint and "
        "a contact can break and come back.  'go' works out the contacts from the "
        "structure itself (RCSU/OV, written to go_contacts.out beside the topology), or "
        "reads a map of them from --go-map, and turns the elastic network off -- a fold "
        "is held one way or the other",
    )
    hold.add_argument(
        "--elastic",
        action=argparse.BooleanOptionalAction,
        help="hold the protein's fold with an elastic network, which a coarse-grained "
        "model needs to keep one (default: on).  Martini builds its rubber bands into "
        "the topology; SIRAH gets springs between its alpha carbons instead, over the "
        "beads --elastic-network picks.  How stiff, how far and how close are "
        "--elastic-kJ, --elastic-nm and --elastic-lower-nm either way.  "
        "--no-elastic lets the protein find "
        "its own shape -- and SIRAH's wandering backbone is what opens a cryptic "
        "pocket, so a search for one is a reason to turn this off",
    )
    numbers(hold, [("--elastic-kJ", "elastic_kJ",
                    "how stiff the network holding the fold is (kJ/mol/nm^2): Martini's "
                    "rubber bands, martinize2's -ef, or SIRAH's springs"),
                   ("--elastic-nm", "elastic_nm",
                    "how far apart two backbone beads may be and still be held (nm); "
                    "martinize2's -eu"),
                   ("--elastic-lower-nm", "elastic_lower_nm",
                    "and how close two of them have to be before holding them is not worth "
                    "it (nm); martinize2's -el.  The one of the three the models answer "
                    "differently: 0 under Martini, 0.05 under SIRAH")])  # fmt: skip
    hold.add_argument(
        "--elastic-network",
        dest="elastic_network_selection",
        metavar="SELECTION",
        help="which beads the springs hold, for a model whose topology has no rubber "
        "bands: 'name GC and not chain LIG' is SIRAH's alpha carbon, one per residue, "
        "with a swim's probes left free -- they carry GC beads of their own and would "
        "otherwise be sprung to each other.  A SIRAH swim writes exactly that unless "
        "given --no-elastic or a selection here.  The springs are forces and no part "
        "of the topology, so a held pair keeps every nonbonded interaction it had",
    )
    numbers(hold, [("--elastic-network-nm", "elastic_network_nm",
                    "the old name for --elastic-nm under SIRAH, kept so a settings file "
                    "written before the two models shared one name still loads.  Under "
                    "Martini it is not that: there it is the springs a run can add on "
                    "top of the topology's rubber bands, which --elastic-nm does not set"),
                   ("--elastic-network-lower-nm", "elastic_network_lower_nm",
                    "the old name for --elastic-lower-nm, as above"),
                   ("--elastic-network-kJ", "elastic_network_kJ",
                    "the old name for --elastic-kJ, as above")])  # fmt: skip
    hold.add_argument(
        "--go-map",
        dest="go_map",
        metavar="FILE",
        help="a contact map to build the Go model from instead of working one out: "
        "the 18-column file the RCSU program and the Martini contact-map server write "
        "(doi:10.5281/zenodo.3817447), or one boonza wrote earlier.  The residue "
        "numbers in it are read as the structure's own, so the map has to be the one "
        "computed for this structure.  Without this --structure-bias go computes the "
        "map itself; on its own this does nothing",
    )
    numbers(hold, [("--go-eps", "go_eps",
                    "how deep a Go well is (kJ/mol); martinize2's -go-eps"),
                   ("--go-low", "go_low",
                    "how close two backbone beads have to be before a well between them "
                    "is not worth it (nm); martinize2's -go-low"),
                   ("--go-up", "go_up",
                    "and how far apart they may be and still touch (nm); martinize2's "
                    "-go-up"),
                   ("--go-res-dist", "go_res_dist",
                    "how many residues apart along the chain two residues must be to get "
                    "a well, what the bonded terms already hold being no business of the "
                    "Go model's; martinize2's -go-res-dist")])  # fmt: skip
    hold.add_argument(
        "--repulsion-selection",
        dest="repulsion_selection",
        help="molecules kept from sticking together, heavy atoms of different ones "
        "repelling, e.g. 'chain L' or 'resname LIG' (default: none, nothing repels); "
        "naming a selection is what turns the wall on",
    )
    numbers(hold, [
        ("--repulsion-distance-nm", "repulsion_distance_nm", "repulsion wall distance (nm)"),
        ("--repulsion-kJ", "repulsion_kJ", "repulsion strength (kJ/mol/nm^2)"),
    ])  # fmt: skip
    hold.add_argument(
        "--distance-restraint",
        dest="distance_restraints",
        nargs=2,
        action="append",
        metavar=("FIRST", "SECOND"),
        help="a restraint on the distance between what FIRST selects and what SECOND "
        "selects: between their centres of mass when a selection picks several atoms, "
        "e.g. a ligand and its pocket, 'chain L and noh' 'chain A and resid 57 102 195 "
        "and name CA' (--distance-restraint-between atoms: between every atom of one and "
        "every atom of the other, e.g. a crystal water and each heavy atom around it).  "
        "A harmonic spring unless --distance-restraint-shape says otherwise.  Give it "
        "again for another set.  "
        "The selections are made on the built system (solvated.dms), so name atoms by "
        "chain, resid and name rather than by index, which the build renumbers.  The "
        "springs are forces and no part of the topology: a held pair keeps its "
        "nonbonded interactions.  Every spring is listed in distance_restraints.csv",
    )
    hold.add_argument(
        "--distance-restraint-reference",
        dest="distance_restraint_reference",
        metavar="STRUCTURE",
        help="with --distance-restraint, hold each pair at its distance in this structure "
        "of the same molecules (a crystal structure, say) rather than in the input: "
        "atoms pair by residue number, name and atom name, and one the reference lacks "
        "is an error; --distance-restraint-nm overrides it; on its own it does nothing",
    )
    numbers(hold, [
        ("--distance-restraint-kJ", "distance_restraint_kJ",
         "how stiff each spring is (kJ/mol/nm^2), E = k/2 (r - r0)^2"),
        ("--distance-restraint-nm", "distance_restraint_nm",
         "the length every spring holds, r0 (nm), e.g. 0.28 for a hydrogen bond "
         "(default: each pair's own distance in the built system)"),
        ("--distance-restraint-flat-nm", "distance_restraint_flat_nm",
         "a flat bottom: no force while a pair is within this of r0 (nm), and past it "
         "the restraint acts on how far past (default: 0, none)"),
    ])  # fmt: skip
    hold.add_argument(
        "--distance-restraint-between",
        dest="distance_restraint_between",
        choices=DISTANCE_RESTRAINT_BETWEEN,
        help="what the distance is of.  com (default): the centres of mass of FIRST and "
        "of SECOND, one restraint a set, the pull shared among a group's atoms by their "
        "masses; a selection of one atom is that atom.  atoms: every atom of FIRST to "
        "every atom of SECOND, a restraint each at its own distance -- a crystal water "
        "to each heavy atom around it",
    )
    hold.add_argument(
        "--distance-restraint-shape",
        dest="distance_restraint_shape",
        choices=DISTANCE_RESTRAINT_SHAPES,
        help="what a pair pays past the flat bottom, d = |r - r0| - flat: harmonic "
        "(default), k/2 d^2; linear, k d -- a constant pull back of k kJ/mol/nm however "
        "far the pair has gone, soft where a spring grows without end.  With linear, "
        "--distance-restraint-kJ is in kJ/mol/nm and has to be given",
    )
    hold.add_argument(
        "--position-restraint",
        dest="position_restraints",
        action="append",
        metavar="SELECTION",
        help="hold every atom SELECTION picks where it starts, each on a harmonic spring "
        "to its own position in the built system (solvated.dms, before minimization), "
        "e.g. 'protein and name CA' or 'backbone', or 'name BB' for Martini beads.  Give "
        "it again for another set.  The selections are made on the built system, so "
        "name atoms by chain, resid and name rather than by index.  The springs last "
        "the whole run, equilibration and production alike.  Every held atom is listed "
        "in position_restraints.csv (default: none, nothing is held)",
    )
    hold.add_argument(
        "--position-restraint-scaling",
        dest="position_restraint_scaling",
        choices=POSITION_RESTRAINT_SCALINGS,
        help="what the anchors of --position-restraint do when a barostat changes the "
        "box: com (default) moves them as the barostat moves each molecule, its centre "
        "scaled with the box and its shape kept, so the springs do not weigh on the "
        "pressure (GROMACS's refcoord_scaling = com); none leaves them at fixed "
        "coordinates, so held atoms resist every volume move (refcoord_scaling = no).  "
        "Without a barostat the two are the same; on its own it does nothing",
    )
    numbers(hold, [
        ("--position-restraint-kJ", "position_restraint_kJ",
         "how stiff each of those springs is (kJ/mol/nm^2), E = k/2 |r - r0|^2"),
    ])  # fmt: skip

    stop = p.add_argument_group("stopping when a binder leaves")
    stop.add_argument(
        "--early-stop",
        dest="early_stop",
        action=argparse.BooleanOptionalAction,
        help="stop production once the target has detached (default: off)",
    )
    for sel, text in (
        ("--monitor-ligand", "a ligand-N ID"),
        ("--monitor-chain", "an input chain ID"),
        ("--monitor-component", "a component-N ID"),
        ("--monitor-selection", "atoms of the input, e.g. 'resname LIG and chain L'"),
    ):
        stop.add_argument(sel, dest=sel[2:].replace("-", "_"), help=f"early-stop target: {text}")
    numbers(stop, [
        ("--monitor-interval-ns", "monitor_interval_ns", "ns between detachment checks"),
        ("--pocket-cutoff-nm", "pocket_cutoff_nm", "target-to-pocket cutoff (nm)"),
        ("--contact-cutoff-nm", "contact_cutoff_nm", "contact distance (nm)"),
        ("--detach-cutoff-nm", "detach_cutoff_nm", "detachment distance (nm)"),
    ])  # fmt: skip
    stop.add_argument(
        "--confirmation-checks",
        dest="confirmation_checks",
        type=int,
        help="detached checks in a row that stop production (default: 2)",
    )

    where = p.add_argument_group("where it runs")
    where.add_argument("--platform", choices=PLATFORMS,
                       help="CUDA, OpenCL, Metal, CPU or Reference "
                            "(default: the fastest that works here)")  # fmt: skip
    where.add_argument("--precision", choices=PRECISIONS,
                       help="GPU precision: mixed (default), single, double")  # fmt: skip
    return p


def parse_arguments(argv=None, parser=None) -> argparse.Namespace:
    """The resolved settings; ``args.specified`` names those given in the
    TOML file or on the command line, and ``args.extra`` the options of a
    ``parser`` built on :func:`build_parser` that are not settings."""
    parser = build_parser() if parser is None else parser
    given = vars(parser.parse_args(argv))
    legacy = [f"--{k}" for k in ("proteinff", "waterff") if k in given]
    if legacy:
        parser.error(f"{' and '.join(legacy)} are gone: give OpenMM XML files with -f, e.g. "
                     "-f amber19/protein.ff19SB.xml -f amber19/opc.xml")  # fmt: skip
    from_file: dict = {}
    if "config" in given:
        try:
            from_file = load_configuration(given["config"])
        except (OSError, tomllib.TOMLDecodeError, ValueError) as e:
            parser.error(f"cannot use {given['config']}: {e}")
    cli = {k: v for k, v in given.items() if k in DEFAULTS}
    if "ff_options" in given:
        cli["forcefields"] = _cli_forcefields(given["ff_options"], parser)
    if "charge_options" in given:
        cli["ligand_charges"] = {
            **(from_file.get("ligand_charges") or {}),
            **_cli_charges(given["charge_options"], parser),
        }
    if "parent_options" in given:
        cli["parents"] = {**(from_file.get("parents") or {}),
                          **_cli_parents(given["parent_options"], parser)}  # fmt: skip
    model = cli.get("model") or from_file.get("model") or DEFAULTS["model"]
    if model not in MODELS:
        parser.error(f"model must be one of {', '.join(MODELS)}, not {model!r}")
    # defaults < the model's defaults < the TOML file < the command line
    args = argparse.Namespace(**{**DEFAULTS, **MODEL_DEFAULTS.get(model, {}), **from_file, **cli})
    args.config = given.get("config")
    args.write_default_config = given.get("write_default_config")
    args.list_components = given.get("list_components", False)
    args.specified = set(from_file) | set(cli)
    own = {"config", "write_default_config", "list_components", "ff_options", "charge_options",
           "parent_options"}  # fmt: skip
    args.extra = {k: v for k, v in given.items() if k not in DEFAULTS and k not in own}
    try:
        finish(args)
    except ValueError as e:
        parser.error(str(e))
    return args


def _cli_forcefields(options, parser) -> tuple[tuple[str, ...], ...]:
    out: list[list[str]] = []
    for kind, name in options:
        if kind == "f":
            out.append([name])
        elif not out:
            parser.error(f"-m {name}: give a force field with -f before patching it")
        else:
            out[-1].append(name)
    return tuple(tuple(x) for x in out)


def _cli_parents(options, parser) -> dict[str, str]:
    out = {}
    for item in options:
        res, _, parent = item.partition("=")
        if not res or not parent:
            parser.error(f"--parent {item}: give RESNAME=PARENT, e.g. MSE=MET")
        out[res] = parent
    return out


def _cli_charges(options, parser) -> dict[str, int]:
    out = {}
    for item in options:
        res, _, q = item.partition("=")
        if not res or not q.lstrip("+-").isdigit():
            parser.error(f"--charge {item}: give RESNAME=CHARGE, e.g. LIG=-1")
        out[res] = int(q)
    return out


def finish(args) -> None:
    """Fill settings that depend on others and reject inconsistent ones."""
    positive = [
        "padding_nm",
        "temperature",
        "pressure",
        "equilibration_ns",
        "equilibration_report_interval_ns",
        "production_ns",
        "production_report_interval_ns",
        "checkpoint_interval_ns",
        "performance_interval_ns",
        "integration_fs",
        "monitor_interval_ns",
        "water_nm",
        "pocket_cutoff_nm",
        "contact_cutoff_nm",
        "detach_cutoff_nm",
    ]
    if args.model == "gm":  # solvent-free: it runs at 0 bar, as it was made to
        positive.remove("pressure")
        if not math.isfinite(args.pressure) or args.pressure < 0:
            raise ValueError("'pressure' cannot be negative")
    for key in positive + [
        "friction_per_ps",
        "cutoff_nm",
        "box_nm",
        "repulsion_distance_nm",
        "repulsion_kJ",
        "distance_restraint_kJ",
        "distance_restraint_nm",
        "position_restraint_kJ",
    ]:
        v = getattr(args, key)
        if v is not None and (not math.isfinite(v) or v <= 0):
            raise ValueError(f"'{key}' must be positive")
    if not math.isfinite(args.distance_restraint_flat_nm) or args.distance_restraint_flat_nm < 0:
        raise ValueError("'distance_restraint_flat_nm' cannot be negative")
    if (args.distance_restraints and args.distance_restraint_shape == "linear"
            and "distance_restraint_kJ" not in getattr(args, "specified", ())):  # fmt: skip
        # the default is a spring's, kJ/mol/nm^2: as a constant force it is 1000 kJ/mol/nm
        raise ValueError("distance_restraint_shape = 'linear' needs distance_restraint_kJ, the "
                         "constant pull in kJ/mol/nm (the default is a spring's)")  # fmt: skip
    if args.saltM < 0:
        raise ValueError("'saltM' cannot be negative")
    if not math.isfinite(args.dihedral_restraint_kJ) or args.dihedral_restraint_kJ == 0:
        raise ValueError("'dihedral_restraint_kJ' must be a nonzero number")
    if args.confirmation_checks < 1:
        raise ValueError("'confirmation_checks' must be at least 1")
    if args.surface_tension and args.barostat != "membrane":
        raise ValueError("'surface_tension' needs barostat = 'membrane' (x and y coupled, z free)")
    # a settings file written by boonza (swim's, a restart's) carries every key,
    # so only a value that differs from the default counts as one asked for
    given = {k for k in getattr(args, "specified", ())
             if k not in DEFAULTS or getattr(args, k, None) != DEFAULTS[k]}  # fmt: skip
    if args.model != "sirah":
        wrong = [k for k in SIRAH_ONLY if k in given]
        if wrong:
            raise ValueError(f"{', '.join(sorted(wrong))} needs model = 'sirah'")
    if args.model != "gm":
        wrong = [k for k in GM_ONLY if k in given]
        if wrong:
            raise ValueError(f"{', '.join(sorted(wrong))} needs model = 'gm'")
    if not args.model.startswith("martini"):
        wrong = [k for k in MARTINI_ONLY if k in given]
        if wrong:
            raise ValueError(f"{', '.join(sorted(wrong))} needs a Martini model; "
                             f"give model = 'martini3' or 'martini2'")  # fmt: skip
    if args.model == "aa":
        wrong = [k for k in CG_ONLY if k in given]
        if wrong:
            raise ValueError(f"{', '.join(sorted(wrong))} belongs to a coarse-grained run, "
                             "which maps a structure onto beads: give model = 'martini3', "
                             "'martini2' or 'sirah'")  # fmt: skip
        if args.solvate == "membrane":
            raise ValueError("solvate = 'membrane' builds a coarse-grained bilayer, so it "
                             "needs model = 'martini3' or 'martini2'")  # fmt: skip
        if args.forcefields is None:
            args.forcefields = DEFAULT_FORCEFIELDS
        args.forcefields = forcefield_spec(args.forcefields)
        forcefield_kind(args.forcefields)  # viparr or XML, not a mixture
        problem = water_model_mismatch(args.forcefields)
        if problem:
            raise ValueError(problem)
    elif args.model == "gm":
        wrong = [k for k in (*ALL_ATOM_ONLY, *CG_ONLY, *GM_REFUSED) if k in given]
        if wrong:
            raise ValueError(f"{', '.join(sorted(wrong))} has no use in a GrimeMadsen run, "
                             "whose system comes built, force field and all, by "
                             "boonza.grimemadsen: no water, no cutoff to choose (each pair "
                             "ends at its own reach), no fold to hold")  # fmt: skip
        if args.solvate != "none":
            raise ValueError("a GrimeMadsen system has no water to add: solvate = 'none'")
        if args.periodic is False and args.barostat != "none":
            raise ValueError("periodic = false has no box for a barostat to scale: give "
                             "barostat = 'none'")  # fmt: skip
        args.forcefields = ()  # they come with the system
    else:
        wrong = [k for k in ALL_ATOM_ONLY if k in given]
        if wrong:
            raise ValueError(f"{', '.join(sorted(wrong))} belongs to an all-atom run; Martini "
                             "takes its parameters from the topology")  # fmt: skip
        args.forcefields = ()  # they come with the beads, not from a force field
        if args.solvate == "membrane" and not args.upper:
            raise ValueError("solvate = 'membrane' needs the lipids: upper = 'POPC:7,CHOL:3'")
        if args.upper and args.solvate != "membrane":
            raise ValueError("'upper' builds a bilayer, which needs solvate = 'membrane'")
        if args.size_nm is not None:
            size = [args.size_nm] if isinstance(args.size_nm, int | float) else list(args.size_nm)
            if len(size) not in (1, 2) or not all(
                isinstance(v, int | float) and math.isfinite(v) and v > 0 for v in size
            ):
                raise ValueError("'size_nm' is the bilayer's x, or its x and y, both positive")
            args.size_nm = [float(v) for v in size]
        flat = args.membrane_shape in ("bilayer", "trilayer")
        if args.solvate == "membrane":
            if args.lipid_numbers and not flat:
                raise ValueError(f"a {args.membrane_shape} is the size of its radius: its "
                                 "lipids are shares, not lipid_numbers")  # fmt: skip
            if args.lipid_numbers and args.size_nm is not None:
                raise ValueError("with lipid_numbers the size follows from the lipids: "
                                 "leave size_nm out")  # fmt: skip
            if (args.membrane_shape == "trilayer") != bool(args.between):
                raise ValueError("membrane_shape = 'trilayer' and between = 'TO:1' go together: "
                                 "the neutral lipids between two monolayers")  # fmt: skip
            if args.protein_copies < 1:
                raise ValueError("'protein_copies' is one protein at least")
            if not flat and args.barostat == "membrane":
                raise ValueError(f"barostat = 'membrane' couples x and y apart from z, which "
                                 f"is a flat membrane's: a {args.membrane_shape} takes "
                                 "'isotropic'")  # fmt: skip
    if args.cutoff_nm is None and args.model != "gm":
        args.cutoff_nm = default_cutoff_nm(args)
    resolve_lennard_jones(args, given)
    if args.hmr and "integration_fs" not in args.specified:
        args.integration_fs = HMR_INTEGRATION_FS
    if args.model == "sirah":
        # one fold, one set of numbers: under SIRAH the springs are what holds
        # it, so --elastic-kJ, --elastic-nm and --elastic-lower-nm are what
        # answer for them.  The old elastic_network_* names still work, so a
        # settings file written before they were shared loads and runs as it
        # was written; where both are given they have to agree, since they are
        # one setting under two spellings and silently picking one would mean
        # running something nobody asked for.
        for new_name, old_name in OLD_ELASTIC_NAMES:
            if old_name in given:
                if new_name in given and getattr(args, new_name) != getattr(args, old_name):
                    raise ValueError(
                        f"'{new_name}' and '{old_name}' are the same setting under SIRAH and "
                        f"disagree ({getattr(args, new_name)!r} and {getattr(args, old_name)!r}); "
                        f"give one of them"
                    )
                warnings.warn(f"'{old_name}' is the old name for '{new_name}', which now holds a "
                              f"fold under SIRAH and under Martini alike; it still works",
                              DeprecationWarning, stacklevel=2)  # fmt: skip
                setattr(args, new_name, getattr(args, old_name))
            # what the run reads is still elastic_network_*, so answer it
            setattr(args, old_name, getattr(args, new_name))
    if args.structure_bias == "go" and args.model == "martini2":
        raise ValueError("structure_bias = 'go' is Martini 3's: Martini 2.2 reads a well's "
                         "two numbers as C6 and C12 rather than sigma and epsilon, so they "
                         "would be neither the right depth nor in the right place (martinize2 "
                         "refuses the pair as well).  Give model = 'martini3', or hold the "
                         "fold with an elastic network")  # fmt: skip
    if args.structure_bias == "go":
        # a fold is held one way or the other: a Go model is what the network
        # would otherwise be, not something to put on top of it, so asking for
        # both is a contradiction rather than a stiffer protein
        if "elastic" in given and args.elastic:
            raise ValueError("structure_bias = 'go' holds the fold with native contacts "
                             "instead of an elastic network; drop 'elastic' or ask for "
                             "structure_bias = 'elastic'")  # fmt: skip
        args.elastic = False
        if not args.go_low < args.go_up:
            raise ValueError(f"'go_low' has to be under 'go_up' for a well to fit between "
                             f"them ({args.go_low!r} and {args.go_up!r})")  # fmt: skip
        for key in ("go_eps", "go_up"):
            if getattr(args, key) <= 0:
                raise ValueError(f"'{key}' must be positive")
        if args.go_low < 0 or args.go_res_dist < 0:
            raise ValueError("'go_low' and 'go_res_dist' cannot be negative")
    elif args.go_map and "go_map" in given:
        raise ValueError("'go_map' holds a fold with native contacts, which is "
                         "structure_bias = 'go'; on its own it does nothing")  # fmt: skip
    if (args.model == "sirah" and args.elastic
            and "elastic_network_selection" not in args.specified
            and getattr(args, "config", None) is None):  # fmt: skip
        # Martini builds its rubber bands into the topology; SIRAH's has none,
        # so the run holds the fold itself, between the alpha carbons.  A run
        # started from a settings file does only what the file says, so a swim's
        # md.toml -- which carries its own selection, the probes left out -- and
        # a restart of one written before this both run as they were written.
        args.elastic_network_selection = "name GC"
    args.ligand_charges = dict(args.ligand_charges or {})
    args.parents = dict(args.parents or {})
    chosen = [k for k in MONITOR_SELECTORS if getattr(args, k) is not None]
    if len(chosen) > 1:
        raise ValueError("choose at most one early-stop target: " + ", ".join(chosen))


def go_options(args) -> dict:
    """The Go-model arguments for :func:`boonza.martini.martinize`, or none.

    ``structure_bias = 'go'`` is what turns a Go model on, so without it there
    is nothing to pass and the elastic network answers for the fold instead.
    ``go_map`` is a map to read; without one the structure answers for itself.
    """
    if getattr(args, "structure_bias", "elastic") != "go":
        return {}
    # a map to read, or True to work one out from the structure
    return {"go": args.go_map or True, "go_eps": float(args.go_eps),
            "go_low": float(args.go_low), "go_up": float(args.go_up),
            "go_res_dist": int(args.go_res_dist)}  # fmt: skip


def forcefield_family(args) -> str:
    """The Lennard-Jones convention of an all-atom run's force fields
    (LJ_CONVENTIONS): CHARMM's when any of them is CHARMM, else Amber's.

    A system has one Lennard-Jones treatment, so it is the bulk's -- protein,
    water, lipids -- and a ligand's force field (GAFF2) follows it: a few dozen
    ligand atoms bear another convention far better than a bilayer does."""
    names = [n.lower() for entry in args.forcefields for n in entry]
    return "charmm" if any("charmm" in n for n in names) else "amber"


def default_cutoff_nm(args) -> float:
    """0.9 nm for Amber force fields and 1.2 nm for CHARMM, as ommflow."""
    return LJ_CONVENTIONS[forcefield_family(args)]["cutoff_nm"]


def resolve_lennard_jones(args, given=()) -> None:
    """Fill the dispersion correction and the switch from the force field's
    convention (LJ_CONVENTIONS) where they are not given, and warn where a run
    departs from it.  A coarse-grained model's are fixed by its topology, and a
    GrimeMadsen system has no Lennard-Jones at all."""
    if args.model == "gm":
        return
    if args.model != "aa":
        for key, value in CG_LJ.items():
            if key in given and getattr(args, key) != value:
                shown = toml_value(value) if value is not None else "unset"
                raise ValueError(f"{args.model} runs Lennard-Jones as its topology does "
                                 f"({key} = {shown})")  # fmt: skip
            setattr(args, key, value)
        return
    family = forcefield_family(args)
    conv = LJ_CONVENTIONS[family]
    if args.lj_switch == "shift":
        raise ValueError("lj_switch = 'shift' is the coarse-grained models'; an all-atom run "
                         "takes 'none', 'force' or 'potential'")  # fmt: skip
    if args.lj_switch is None:
        args.lj_switch = conv["lj_switch"]
    if args.dispersion_correction is None:  # a force switch leaves no tail to correct for
        args.dispersion_correction = conv["dispersion_correction"] and args.lj_switch != "force"
    if args.lj_switch == "none":
        if args.lj_switch_nm is not None:
            raise ValueError("'lj_switch_nm' is where a switch starts: give lj_switch = "
                             "'force' or 'potential' with it")  # fmt: skip
    else:
        if args.lj_switch_nm is None:
            start = conv["lj_switch_nm"] if args.lj_switch == conv["lj_switch"] else None
            if start is None or start >= args.cutoff_nm:
                start = round(args.cutoff_nm - 0.2, 6)
            args.lj_switch_nm = start
        if not 0 < args.lj_switch_nm < args.cutoff_nm:
            raise ValueError(f"the switch has to start inside the cutoff: lj_switch_nm = "
                             f"{args.lj_switch_nm!r}, cutoff_nm = {args.cutoff_nm!r}")  # fmt: skip
    if args.lj_switch == "force" and args.dispersion_correction:
        raise ValueError("a force switch takes no dispersion correction (CHARMM runs it "
                         "without one): give --no-dispersion-correction, or another "
                         "switch")  # fmt: skip
    name = {"amber": "Amber, GAFF2 and OPLS were", "charmm": "CHARMM36 was"}[family]
    departs = []
    if args.dispersion_correction != conv["dispersion_correction"]:
        departs.append(f"dispersion_correction = {toml_value(args.dispersion_correction)}")
    if args.lj_switch != conv["lj_switch"]:
        departs.append(f"lj_switch = {toml_value(args.lj_switch)}")
    elif conv["lj_switch_nm"] is not None and args.lj_switch_nm != conv["lj_switch_nm"]:
        departs.append(f"lj_switch_nm = {args.lj_switch_nm!r}")
    if family == "charmm" and args.cutoff_nm != conv["cutoff_nm"]:
        departs.append(f"cutoff_nm = {args.cutoff_nm!r}")
    if family == "amber" and args.cutoff_nm < 0.8:
        departs.append(f"cutoff_nm = {args.cutoff_nm!r} (under 0.8)")
    if departs:
        how = (f"{'with' if conv['dispersion_correction'] else 'without'} a dispersion "
               f"correction, " + ("cut at the cutoff" if conv["lj_switch"] == "none" else
                                 f"{conv['lj_switch']}-switched from {conv['lj_switch_nm']} nm")
               + f", cutoff {conv['cutoff_nm']} nm")  # fmt: skip
        warnings.warn(f"{', '.join(departs)}: {name} parameterized {how}", UserWarning,
                      stacklevel=2)  # fmt: skip


def toml_value(v) -> str:
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, int | float):
        return repr(v)
    if isinstance(v, dict):
        return (
            "{" + ", ".join(f"{json.dumps(str(k))} = {toml_value(x)}" for k, x in v.items()) + "}"
        )
    if isinstance(v, list | tuple):
        return "[" + ", ".join(toml_value(x) for x in v) + "]"
    return json.dumps(str(v))


def settings_of(args) -> dict:
    """The resolved settings of ``args`` (those that are set)."""
    return {k: getattr(args, k) for k in DEFAULTS if getattr(args, k, None) is not None}


def write_settings(path, settings: dict) -> None:
    """Write resolved settings as ``final.toml``, in a stable order."""
    lines = [
        "# Resolved boonza md settings of this run.",
        "# A restart reads them back; options given again override them.",
    ]

    # an empty list is no setting at all: a Martini run has no force fields,
    # and writing 'forcefields = []' would fail the file's own validation
    def worth(v) -> bool:
        return v is not None and not (isinstance(v, list | tuple) and not v)

    for k in DEFAULTS:
        if not worth(settings.get(k)):
            continue
        if k == "dispersion_correction":
            lines.append(f"# Lennard-Jones as run: {lennard_jones_summary(settings)}")
        lines.append(f"{k} = {toml_value(settings[k])}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def lennard_jones_summary(settings: dict) -> str:
    """One line on how a run treats Lennard-Jones beyond and at the cutoff."""
    switch = settings.get("lj_switch")
    rc = settings.get("cutoff_nm")
    start = settings.get("lj_switch_nm")
    ways = {"none": f"cut at {rc} nm",
            "force": f"force-switched from {start} to {rc} nm",
            "potential": f"potential-switched from {start} to {rc} nm",
            "shift": f"potential-shifted to zero at {rc} nm"}  # fmt: skip
    how = ways.get(switch, f"cutoff {rc} nm")
    tail = "with" if settings.get("dispersion_correction") else "without"
    return f"{how}, {tail} a long-range dispersion correction"


def restore_settings(args, path) -> None:
    """Take restartable settings not given again from ``final.toml``."""
    saved = load_configuration(path)
    if "production_ns" not in args.specified and "production_ns" not in saved:
        raise ValueError(f"cannot resume: {path} has no production_ns")
    # the model built the system: system.xml fixes the physics, so changing it
    # now would say one thing and run another
    if "model" in saved:
        if "model" in args.specified and args.model != saved["model"]:
            raise ValueError(f"cannot resume a {saved['model']} run as {args.model}: the "
                             "system was built for it, and system.xml fixes it")  # fmt: skip
        args.model = saved["model"]
    # the springs are forces of system.xml too: a resumed run keeps the ones it has
    for key in ("distance_restraints", "distance_restraint_kJ", "distance_restraint_nm",
                "distance_restraint_shape", "distance_restraint_flat_nm",
                "distance_restraint_between",
                "distance_restraint_reference", "position_restraints",
                "position_restraint_kJ", "position_restraint_scaling"):  # fmt: skip
        if key in args.specified and getattr(args, key) != saved.get(key, DEFAULTS[key]):
            raise ValueError(f"cannot change {key} when resuming: system.xml fixes the "
                             "springs the run was built with")  # fmt: skip
    for key in RESTARTABLE:
        if key not in args.specified and key in saved:
            setattr(args, key, saved[key])
    for key in MONITOR_SELECTORS:  # a selector given now replaces a saved one
        if key not in args.specified and any(k in args.specified for k in MONITOR_SELECTORS):
            setattr(args, key, None)


def commit_settings(args, path) -> None:
    """Record the restartable settings of a resumed run in ``final.toml``."""
    saved = load_configuration(path)
    for key in RESTARTABLE:
        v = getattr(args, key, None)
        if v is None:
            saved.pop(key, None)
        else:
            saved[key] = v
    write_settings(path, saved)


_TEMPLATE = """\
# boonza md settings. Options given on the command line override this file.
input_structure = "protein.pdb"
workdir = "boonza_md"

# viparr force fields in priority order (the first matching a molecule wins); a
# list is a force field with patches merged onto it. The default:
# forcefields = [["aa.amber.ff19SB", "aa.amber.phosaa19SB"], "water.tip3p",
#                "ions.amber1jc.tip3p", "ions.amber1234lm_anton.tip3p"]
# Or OpenMM XML files, in OpenMM's data directories or by path (no GAFF2 ligands):
# forcefields = ["amber19/protein.ff19SB.xml", "amber19/opc.xml"]

# GAFF2 (AM1-BCC, AmberTools) templates for ligands and covalent adducts.
ligand_mode = "auto"
# "gaff-2.11", or an OpenFF force field through openmmforcefields, e.g. "openff-2.2.1"
# (Sage): for free ligands; a covalent adduct or a non-standard residue needs GAFF2.
# "mmff94" or "mmff94s" (RDKit alone, no AmberTools): the ligand's own energy is
# MMFF94's exactly; how it meets protein and water is boonza's own rule (plain Coulomb,
# 12-6 at MMFF94's sizes, none on donor hydrogens), not a validated model.  Not for fep.
ligandff = "gaff-2.11"
# Where an OpenFF ligand's charges come from: "auto" is what its force field specifies
# (NAGL, openff-nagl's graph network, for openff-2.3.0; AM1-BCC before it); "nagl" or
# "am1bcc" asks for one by name.  GAFF2 has AM1-BCC alone.
charge_model = "auto"
# Where their AM1-BCC charges are computed: "optimized" (the pose as given, optimized
# by sqm: minutes for a drug-sized molecule) or "reference" (one AM1 calculation at a
# conformer built from the bonds alone: under a second, the same in every pose).
charge_geometry = "optimized"
# Formal charges of ligand residues read from files without them (PDB):
# ligand_charges = { LIG = -1 }
# The standard residue each modified residue comes from, where the file has no
# MODRES record and the PDB's dictionary does not know it (an unclear guess stops):
# parents = { XYZ = "LYS" }
# Atoms of an amino acid that has GAFF2 atoms (a covalent adduct, a non-standard
# residue) keep protein types "matched": as far as they and their neighbours
# match the parent residue; or "cb": on the backbone, CB and CB's hydrogens only.
protein_extent = "matched"
# A ligand that is part peptide (a pseudopeptide, one residue): "protein" gives the
# amino acids found inside it the protein force field -- types, bonded terms, CMAP
# and charges, the rest of the molecule GAFF2 with the leftover charge spread over
# it; "types" the same under AM1-BCC charges on every atom; "off" leaves it GAFF2.
# The work directory gets pseudopeptide_<residue>.pdf, a drawing of what matched.
pseudopeptide = "off"

# Water: "box" puts the solute in a new box with padding_nm around it; "fill"
# keeps INPUT_STRUCTURE's own cell and fills its empty space, leaving hydrophobic
# voids dry (a membrane built elsewhere); "none" runs it as it is, water, ions
# and box included. "fill" and "none" need a periodic cell, and do not use
# padding_nm or box_nm ("none" does not use saltM either).
solvate = "box"
padding_nm = 1.0
# cutoff_nm defaults to 0.9 for Amber and 1.2 for CHARMM.
# cutoff_nm = 0.9
# Lennard-Jones at and beyond the cutoff follows the force field unless given:
# Amber, GAFF2 and OPLS are cut with a long-range dispersion correction; CHARMM36
# is force-switched from 1.0 nm with none.  lj_switch is "none", "force" or
# "potential"; final.toml records what a run used.
# dispersion_correction = true
# lj_switch = "none"
# lj_switch_nm = 1.0
# NaCl beyond neutralizing, counted against the number of waters (msys).
saltM = 0.15
temperature = 298.0
pressure = 1.0
# Pressure coupling: isotropic, membrane (x and y together and z free, for a
# planar bilayer), axial (z alone, for a tube along z), or none (constant
# volume). surface_tension (bar nm, 0 for a tensionless membrane) needs the
# membrane barostat.
barostat = "isotropic"
surface_tension = 0.0
equilibration_ns = 0.1
production_ns = 100.0
equilibration_report_interval_ns = 0.01
production_report_interval_ns = 1.0
checkpoint_interval_ns = 0.01
performance_interval_ns = 1.0
integration_fs = 2.0
# Hydrogen mass repartitioning to 4 amu; integration_fs then defaults to 4.
hmr = false
# Minimize with soft, bounded Lennard-Jones and Coulomb first (REM), for a start
# that clashes: atoms slip past each other (nothing holds chirality meanwhile).
rem = false

# Restrain backbone phi/psi to the input: none, bb, or ss (helices and sheets).
dihedral_restraint = "none"
dihedral_restraint_kJ = 20.0
# Hold only the torsions whose atoms this selects (boonza swim: not the ligands):
# dihedral_restraint_selection = "not chain LIG"
# Hold phi/psi at another structure's (a crystal's) and, with ss, its helices and sheets:
# dihedral_restraint_reference = "crystal.pdb"
seed = 0

# Keep the molecules a selection picks (ligand copies) from sticking together:
# E = k (d0 - r)^2 between heavy atoms of different ones closer than d0.
# repulsion_selection = "chain L"
repulsion_distance_nm = 0.5
repulsion_kJ = 500.0

# A restraint on the distance between what two selections pick, one [first, second]
# per set: between their centres of mass when one picks several atoms.  A harmonic
# spring, E = k/2 (r - r0)^2, unless distance_restraint_shape says otherwise.
# Selected on the built system, so by chain/resid/name, not index. r0 is the
# starting distance unless distance_restraint_nm gives one length.
# distance_restraints = [["resname HOH and resid 301 and name O",
#                         "protein and noh and within 3.5 of (resname HOH and resid 301)"]]
distance_restraint_kJ = 1000.0
# distance_restraint_nm = 0.28
# The distance is between the selections' centres of mass ("com"), or with "atoms"
# between every atom of one and every atom of the other.
# distance_restraint_between = "atoms"
# A flat bottom (no force within this of r0) and what is paid past it: "harmonic",
# or "linear", a constant pull of distance_restraint_kJ kJ/mol/nm.
# distance_restraint_flat_nm = 0.5
# distance_restraint_shape = "linear"

# Hold atoms where they start, E = k/2 |r - r0|^2, each on a spring to its own
# position in the built system; one selection per set, for the whole run.
# position_restraints = ["protein and name CA"]
position_restraint_kJ = 1000.0
# When a barostat changes the box, the anchors follow it ("com": a molecule's
# centre scales with the box, its shape does not) or stay where they are ("none").
position_restraint_scaling = "com"

# GPU precision: mixed, single or double. Left out, a platform that cannot
# honour mixed falls back to its own; set, it is an error.
# precision = "mixed"

# Stop production once a target has left its pocket (off by default).
early_stop = false
# monitor_ligand = "ligand-0"
# monitor_chain = "B"
# monitor_component = "component-2"
# Or atoms of the input structure, in boonza's (msys) selection language:
# monitor_selection = "resname LIG and chain L"
monitor_interval_ns = 0.1
pocket_cutoff_nm = 0.5
contact_cutoff_nm = 0.5
detach_cutoff_nm = 0.8
confirmation_checks = 2

# Left out, the fastest platform that works is used.
# platform = "CUDA"
"""


def write_default_configuration(path) -> None:
    """Write the commented settings template."""
    Path(path).write_text(_TEMPLATE, encoding="utf-8")
