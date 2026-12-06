"""One leg of a coarse-grained mutation edge: two end states in one box.

A leg is built with both states' beads in place, so the water avoids both -- the
side chain A has and the side chain B has -- and then each state is built in that
same solvent, bead for bead and in the same order, which is what a hybrid
topology needs.  State A is the box without B's own beads, state B without A's.

The solvent is laid down once, around the union of the two states' beads, and
both states are given it; its ions neutralize the charge the two share.  An edge
that changes the net charge is balanced the way an all-atom one is: a water far
from the solute becomes an ion of the opposite charge in state B, one of its four
beads taking the ion and the other three becoming dummies
(:mod:`boonza.fep.cgion`).  Both legs carry the same change, so the ion's own
free energy cancels in the ddG.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import cgion, cgmut
from .cgtable import pair_table

#: the peptide's own leg is called the solvent leg, as a ligand's is: it is the
#: unbound state in water, and result subtracts it from the complex's the same way
LEGS = ("complex", "solvent")
#: the peptide alone gets openfe's solvent padding; the complex gets boonza md's
SOLVENT_PADDING_NM = 1.5
#: what holds a SIRAH fold in a run (boonza.md.config: springs between alpha
#: carbons).  A spring is only ever between core beads -- an alpha carbon is
#: backbone, and a mutation changes a side chain -- so none of them pulls on the
#: free energy the run measures
ELASTIC_SELECTION = "name GC"

#: An edge that changes the net charge is sampled on more windows, as an all-atom
#: one is: the ion's charge appearing is a sharper change than a side chain's.
#: These are :mod:`boonza.fep.prep`'s own defaults, and ``boonza fep prep``'s
#: ``--charge-windows`` and ``--charge-production-ns`` move both paths together.


@dataclass
class CGLeg:
    """One built leg: its hybrid, both end states, and what the pairing found."""

    hybrid: object
    old: object  # boonza System, state A solvated
    new: object  # state B
    old_system: object  # OpenMM
    new_system: object
    pairing: cgmut.Pairing
    solvent: list  # (name, count) of the shared solvent
    charge_change: int = 0  # state B's net charge less state A's
    ions: list = None  # the beads of state B that became ions, if any
    dummies: list = None  # and the beads their waters left over


def _split(built, n_solute: int):
    """A solvated state's solvent positions and its box, the solute moved as it was."""
    return (np.asarray(built.positions, float)[:n_solute],
            np.asarray(built.positions, float)[n_solute:], built)  # fmt: skip


def solvate_both(old, new, pairing: cgmut.Pairing, padding_nm: float, salt: float,
                 seed: int = 0, log=None):  # fmt: skip
    """Both states in one box of WT4 water: the two solvated Sirahized states.

    The water is cut around the union of the two states' beads -- A's, and the
    beads only B has -- so neither state has a water where the other has a side
    chain, and the same waters and ions go into both.  The ions neutralize state
    A's charge, which is state B's too.
    """
    from ..sirah.build import Sirahized, solvate

    xa = np.asarray(old.positions, float)
    xb = np.asarray(new.positions, float)
    union = np.concatenate([xa, xb[pairing.unique_new]]) if pairing.unique_new else xa
    # the solvent is laid around both states, with A's molecules, so the charge it
    # neutralizes is A's (and B's: an edge that changes it is refused)
    around = Sirahized(old.molecules, union, old.cell, old.nrexcl,
                       copies=list(old.copies), ss=old.ss)  # fmt: skip
    box = solvate(around, padding=10.0 * padding_nm, salt=salt, seed=seed, log=log)
    n = len(union)
    moved, solvent, _ = _split(box, n)
    shift = moved[: len(xa)] - xa
    if np.abs(shift - shift.mean(0)).max() > 1e-6:
        raise RuntimeError("solvating did not move the solute as a whole")
    shift = shift.mean(0)
    state_a = Sirahized(old.molecules, np.concatenate([xa + shift, solvent]), box.cell,
                        old.nrexcl, box.solvent, copies=list(old.copies), ss=old.ss)  # fmt: skip
    state_b = Sirahized(new.molecules, np.concatenate([xb + shift, solvent]), box.cell,
                        new.nrexcl, box.solvent, copies=list(new.copies), ss=new.ss)  # fmt: skip
    return state_a, state_b


def build_leg(aa, variant_a: cgmut.Variant, variant_b: cgmut.Variant, args,
              padding_nm: float, selection: str = "protein", log=print,
              seed: int = 0) -> CGLeg:  # fmt: skip
    """The hybrid of two variants of ``aa`` (all-atom, with hydrogens), coarse-grained.

    ``selection`` is what is mapped onto beads (boonza md's ``cg_selection``);
    ``padding_nm`` the water around them.  Both variants are built all-atom from
    ``aa`` and then sirahized, so their beads, types and charges are SIRAH's own.
    """
    from ..omm import to_openmm
    from ..sirah import OPENMM_OPTIONS, sirahize
    from .hybrid import build

    states = []
    for v in (variant_a, variant_b):
        structure = aa if v.wild_type else cgmut.build_variant(aa, v, log=log)
        states.append(sirahize(structure, selection, termini=args.termini, log=None,
                               strict=getattr(args, "strict_mapping", False)))  # fmt: skip
    old, new = states
    mutated = {(m.chain, m.resid, m.insertion)
               for v in (variant_a, variant_b) for m in v.mutations}  # fmt: skip
    pairing = cgmut.pair_states(old, new, mutated)
    log(f"  {pairing.mapped} beads shared ({len(pairing.core)} of them the mutated "
        f"residues'), {len(pairing.unique_old)} only in {variant_a.name}, "
        f"{len(pairing.unique_new)} only in {variant_b.name}")  # fmt: skip
    dq = cgmut.charge(new) - cgmut.charge(old)
    box_a, box_b = solvate_both(old, new, pairing, padding_nm, args.saltM, seed, log)
    sys_a, sys_b = box_a.system(), box_b.system()
    n_old, n_new = old.nbeads, new.nbeads
    solvent = sys_a.natoms - n_old
    if sys_b.natoms - n_new != solvent:
        raise RuntimeError("the two states were given different solvent")
    core = dict(pairing.core)
    environment = dict(pairing.environment)
    environment.update({n_old + k: n_new + k for k in range(solvent)})
    # a change of net charge is balanced in state B, before it is parameterized:
    # a water far from the solute becomes an ion and leaves three dummies, and all
    # four of its beads move from the environment into the core, their charge and
    # their type being what the edge changes
    ions, dummies = cgion.balance(sys_b, dq, log) if abs(dq) > 1e-6 else ([], [])
    for b in ions + dummies:
        a = int(b) - n_new + n_old
        if environment.pop(a, None) != int(b):
            raise RuntimeError(f"bead {b} of state B is not the solvent bead {a} of state A")
        core[a] = int(b)
    options = {**OPENMM_OPTIONS, "cutoff": 10.0 * args.cutoff_nm}
    _, omm_a, _ = to_openmm(sys_a, **options)
    _, omm_b, _ = to_openmm(sys_b, **options)
    hyb = build(omm_a, omm_b, np.asarray(sys_a.positions, float) / 10.0,
                np.asarray(sys_b.positions, float) / 10.0, core, environment,
                table=pair_table(sys_a, sys_b))  # fmt: skip
    return CGLeg(hyb, sys_a, sys_b, omm_a, omm_b, pairing, list(box_a.solvent),
                 int(round(dq)), ions, dummies)  # fmt: skip


def finish(leg: CGLeg, args, complex_leg: bool, log=print) -> None:
    """What a SIRAH run adds to a system: the barostat, and the springs that hold
    its fold.  A spring that touched a bead one state has and the other does not
    would pull on the very free energy the run measures, so that is refused."""
    import openmm

    if leg.hybrid.system.usesPeriodicBoundaryConditions():
        leg.hybrid.system.addForce(
            openmm.MonteCarloBarostat(args.pressure, args.temperature, 25)
        )
    if not getattr(args, "elastic", True):
        return
    from ..md.restraints import add_elastic_network

    selection = getattr(args, "elastic_network_selection", None) or ELASTIC_SELECTION
    changing = set(leg.hybrid.unique_old) | set(leg.hybrid.unique_new)
    if any(int(a) in changing for a in leg.old.select(selection).ids.tolist()):
        raise ValueError(f"the elastic network {selection!r} holds a bead that one state has "
                         "and the other does not; a spring there biases the free energy this "
                         "run measures.  Hold the backbone (name GC)")  # fmt: skip
    springs = add_elastic_network(
        leg.hybrid.system, leg.old, selection,
        upper_nm=float(getattr(args, "elastic_network_nm", 0.9)),
        k_kj=float(getattr(args, "elastic_network_kJ", 700.0)),
        lower_nm=float(getattr(args, "elastic_network_lower_nm", 0.05)),
        res_min_dist=int(getattr(args, "elastic_network_res_min_dist", 2)),
    )  # fmt: skip
    if complex_leg or springs:
        log(f"  elastic network: {springs} springs between the beads {selection!r} picks")


def prep(args, variants: list[cgmut.Variant], peptide: str, repeats: int = 3,
         windows: int = 11, iteration_ps: float = 2.5, charge_windows: int | None = None,
         charge_production_ns: float | None = None, log=print) -> list[Path]:  # fmt: skip
    """Build every leg of every edge of a mutation scan in ``args.workdir``.

    ``variants``: the wild type first, then one per variant; every other variant
    is joined to the wild type, which is the network a scan wants -- each
    mutation's ddG is its own measurement and no two of them are compared through
    a third.  ``peptide``: what the mutations are in and what the solvent leg
    holds alone (a boonza selection, ``"chain B"``).
    """
    from ..io import save
    from ..md.prepare import load_input
    from .lambdas import windows as schedule_of
    from .prep import CHARGE_WINDOWS, write_leg

    work = Path(args.workdir)
    work.mkdir(parents=True, exist_ok=True)
    aa = load_input(args.input_structure, log, hydrogens=True)
    held = aa.select(peptide)
    if not len(held.ids):
        raise ValueError(f"--peptide {peptide!r} picks no atoms")
    log(f"{aa.natoms} atoms; --peptide {peptide!r} picks {len(held.ids)}")
    alone = aa.clone(held.ids)
    for v in variants:
        for m in v.mutations:  # every mutation must be in the peptide, not the receptor
            cgmut.residue_index(alone, m.chain, m.resid, m.insertion)
    wild, rest = variants[0], variants[1:]
    if not wild.wild_type:
        raise ValueError("the first variant is the wild type, which has no mutations")
    if not rest:
        raise ValueError("give at least one variant to compare with the wild type")
    save(aa, work / f"structure{Path(args.input_structure).suffix or '.pdb'}")
    schedule = schedule_of(windows)
    charged_schedule = schedule_of(max(windows, charge_windows or CHARGE_WINDOWS))
    runs, rows = [], []
    for v in rest:
        edge = work / "edges" / f"{wild.name}~{v.name}"
        log(f"{wild.name} -> {v.name}: {', '.join(str(m) for m in v.mutations)}")
        built = {}
        for name in LEGS:
            structure = aa if name == "complex" else alone
            padding = args.padding_nm if name == "complex" else SOLVENT_PADDING_NM
            log(f"  {name}:")
            one = build_leg(structure, wild, v, args, padding, getattr(args, "cg_selection",
                            "protein"), log, seed=getattr(args, "seed", 0) or 0)  # fmt: skip
            finish(one, args, name == "complex", log)
            charged = bool(one.charge_change)
            meta = {"edge": [wild.name, v.name], "ligands": [0, variants.index(v)],
                    "leg": name, "phase": "vacuum", "model": "sirah",
                    "mutations": [str(m) for m in v.mutations],
                    "lambdas": (charged_schedule if charged else schedule).tolist(),
                    "charge_change": one.charge_change,
                    "alchemical_waters": one.ions or None,
                    "alchemical_dummies": one.dummies or None,
                    "score": float(len(one.pairing.core)),
                    "mapping": "beads",
                    "temperature": args.temperature, "pressure": args.pressure,
                    "timestep_fs": args.integration_fs, "iteration_ps": iteration_ps,
                    "equilibration_ns": args.equilibration_ns,
                    "production_ns": (charge_production_ns if charged and
                                      charge_production_ns else args.production_ns),
                    "repeats": repeats,  # fmt: skip
                    "core": len(one.hybrid.core), "unique_old": len(one.hybrid.unique_old),
                    "unique_new": len(one.hybrid.unique_new),
                    "beads": one.hybrid.system.getNumParticles(),
                    "solvent": one.solvent}  # fmt: skip
            write_leg(edge / name, one.hybrid, one.old, meta)
            built[name] = one
            for r in range(1, repeats + 1):
                runs.append((edge / name, r))
        rows.append([wild.name, v.name, ",".join(str(m) for m in v.mutations),
                     built["complex"].charge_change,
                     len(built["complex"].hybrid.core),
                     len(built["complex"].hybrid.unique_old),
                     len(built["complex"].hybrid.unique_new),
                     built["complex"].hybrid.system.getNumParticles(),
                     built["solvent"].hybrid.system.getNumParticles()])  # fmt: skip
    with (work / "variants.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["index", "name", "mutations"])
        for k, v in enumerate(variants):
            w.writerow([k, v.name, ",".join(str(m) for m in v.mutations)])
    with (work / "edges.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["variant_a", "variant_b", "mutations", "charge_change", "core",
                    "unique_a", "unique_b", "beads_complex", "beads_solvent"])  # fmt: skip
        w.writerows(rows)
    lines = [f"boonza fep run {d.resolve()} --repeat {r}" for d, r in runs]
    (work / "commands.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"{len(runs)} runs listed in {work / 'commands.txt'}")
    return [d for d, _ in runs]
