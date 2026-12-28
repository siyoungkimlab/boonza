"""Running a workflow: a new run (build, minimize, NVT, NPT, production) or
a restart of production toward its absolute target."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import hardware
from . import monitor as mon
from .config import commit_settings, restore_settings, settings_of, write_settings
from .performance import PerformanceReporter, PerformanceTracker, TimedReporter
from .platforms import create_simulation, describe_platform, describe_system
from .prepare import build_system, save_structure, write_components


@dataclass(frozen=True)
class RunPaths:
    """The files of one work directory (ommflow's names, plus ``solvated.dms``,
    the system with its force field)."""

    workdir: Path

    def __getattr__(self, name):
        files = {
            "solvated_dms": "solvated.dms",
            "solvated_pdb": "solvated.pdb",
            "solvated_mae": "solvated.mae",
            "view_dms": "view.dms",
            "view_mae": "view.mae",
            "components_json": "components.json",
            "system_xml": "system.xml",
            "integrator_xml": "integrator.xml",
            "checkpoint": "checkpoint.chk",
            "final_configuration": "final.toml",
            "equilibrated_dms": "equilibrated.dms",
            "equilibrated_pdb": "equilibrated.pdb",
            "equilibrated_mae": "equilibrated.mae",
            "final_dms": "final.dms",
            "final_pdb": "final.pdb",
            "final_mae": "final.mae",
            "equilibration_dcd": "equilibration.dcd",
            "equilibration_csv": "equilibration.csv",
            "trajectory_dcd": "trajectory.dcd",
            "state_csv": "state.csv",
            "pocket_json": "pocket.json",
            "dihedral_restraints_csv": "dihedral_restraints.csv",
            "dihedral_restraints_png": "dihedral_restraints.png",
            "distance_restraints_csv": "distance_restraints.csv",
            "position_restraints_csv": "position_restraints.csv",
            "performance_csv": "performance.csv",
            "hardware_csv": "hardware.csv",
            "monitor_csv": "monitor.csv",
            "status_json": "status.json",
        }
        if name not in files:
            raise AttributeError(name)
        return self.workdir / files[name]


def is_restart(workdir: Path) -> bool:
    """A work directory with anything in it is a restart; an empty one (as
    batch schedulers make) is a new run."""
    return workdir.exists() and (not workdir.is_dir() or any(workdir.iterdir()))


def steps_for(ns: float, dt_ns: float) -> int:
    raw = ns / dt_ns
    steps = round(raw)
    if steps < 1:
        raise ValueError("every duration must be at least one time step")
    if abs(raw - steps) > 1e-6:
        raise ValueError(f"{ns:g} ns is not a whole number of {dt_ns * 1e6:g} fs steps")
    return steps


def intervals(args, dt_ns: float) -> dict[str, int]:
    """Durations in steps; checkpoints must line up with frames and checks."""
    n = {
        k: steps_for(getattr(args, k), dt_ns)
        for k in (
            "equilibration_ns",
            "equilibration_report_interval_ns",
            "production_ns",
            "production_report_interval_ns",
            "checkpoint_interval_ns",
            "performance_interval_ns",
        )
    }
    if n["production_report_interval_ns"] % n["checkpoint_interval_ns"]:
        raise ValueError(
            "checkpoint_interval_ns must divide production_report_interval_ns, so "
            "every frame has a checkpoint to resume from"
        )
    if args.early_stop:
        n["monitor_interval_ns"] = steps_for(args.monitor_interval_ns, dt_ns)
        if n["monitor_interval_ns"] % n["checkpoint_interval_ns"]:
            raise ValueError("monitor_interval_ns must be a multiple of checkpoint_interval_ns")
    return n


def _state_reporter(path, steps, append=False):
    from openmm import app

    return app.StateDataReporter(
        str(path),
        steps,
        append=append,
        step=True,
        time=True,
        potentialEnergy=True,
        kineticEnergy=True,
        temperature=True,
        density=True,
        volume=True,
        separator=",",
    )


def _barostat(args, mm, unit, every: int = 25):
    """The pressure coupling ``args.barostat`` asks for: one scale factor for
    the whole box, x and y together with z free (a planar membrane, held at
    ``surface_tension`` in bar nm; 0 is tensionless), or z alone with x and y
    fixed (``axial``: a tube along z finds its length).

    It carries ``seed`` like the integrator does: its volume moves are drawn
    from their own generator, so without this a seeded run is still not the
    same run twice.  OpenMM reads a seed of 0 as "choose one", which is what
    an unseeded run wants.  ``every`` of 0 leaves it asleep: a barostat added
    to a context that already exists does not keep its seed, so it is put in
    the system before the context is made and woken when NPT starts.
    """
    if getattr(args, "barostat", "isotropic") == "membrane":
        # a GrimeMadsen membrane has nothing above it to press on it, so z stays
        z = (mm.MonteCarloMembraneBarostat.ZFixed if getattr(args, "model", "aa") == "gm"
             else mm.MonteCarloMembraneBarostat.ZFree)  # fmt: skip
        out = mm.MonteCarloMembraneBarostat(
            args.pressure * unit.bar,
            args.surface_tension * unit.bar * unit.nanometer,
            args.temperature * unit.kelvin,
            mm.MonteCarloMembraneBarostat.XYIsotropic,
            z,
            every,
        )
    elif getattr(args, "barostat", "isotropic") == "axial":
        out = mm.MonteCarloAnisotropicBarostat(
            mm.Vec3(args.pressure, args.pressure, args.pressure) * unit.bar,
            args.temperature * unit.kelvin, False, False, True, every)  # fmt: skip
    else:
        out = mm.MonteCarloBarostat(args.pressure * unit.bar, args.temperature * unit.kelvin,
                                    every)  # fmt: skip
    out.setRandomNumberSeed(int(getattr(args, "seed", 0) or 0))
    return out


def _wake_barostat(system, mm, every: int = 25) -> None:
    """Start applying the barostat that has been sitting in the system."""
    for force in system.getForces():
        kinds = (mm.MonteCarloBarostat, mm.MonteCarloMembraneBarostat,
                 mm.MonteCarloAnisotropicBarostat)  # fmt: skip
        if isinstance(force, kinds):
            force.setFrequency(every)
            return
    raise ValueError("no barostat in the system to start")


def _frame_state(simulation):
    """The state to save as a frame: in a periodic system each molecule whole and its
    centre in the box, as OpenMM writes the trajectory's frames, so a saved frame and
    the trajectory agree."""
    periodic = simulation.system.usesPeriodicBoundaryConditions()
    return simulation.context.getState(getPositions=True, enforcePeriodicBox=periodic)


def _save_frame(s, state, stem: Path, title: str) -> None:
    """The state as ``stem``.dms, .pdb and .mae.

    The ``.dms`` is the one to measure against: it keeps every parameter and
    every atom at full precision, each molecule whole and in the box (see
    :func:`_frame_state`).  A ``.pdb`` rounds to 0.001 A,
    and a ``.mae`` moves pseudo particles to the end of the system -- Desmond
    holds them in a block of their own -- so coordinates read from one and
    pasted onto the built system by index would belong to other atoms.
    """
    from openmm import unit

    pos = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
    box = np.array(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom))
    for ext in (".dms", ".pdb", ".mae"):
        save_structure(s, stem.with_suffix(ext), positions=np.asarray(pos), box=box)


def _current_steps(simulation, dt) -> int:
    """The production step a restored checkpoint is at.

    OpenMM's step counter is exact, and boonza zeroes it with the clock when
    production starts, so it is the production step.  A checkpoint written
    before boonza zeroed it counts the equilibration steps too, and there the
    clock decides instead: it accumulates the step size once per step, drifting
    by about 1e-9 of a step per step, which rounding absorbs.  The step size
    itself cannot have changed -- a restart deserializes integrator.xml, and
    run_workflow refuses an integration_fs that contradicts it.
    """
    by_clock = round(simulation.context.getState().getTime() / dt)
    counted = simulation.context.getStepCount()
    return counted if abs(counted - by_clock) <= max(1, by_clock // 1000) else by_clock


def _secondary_for(args, workdir: Path) -> str | None:
    """The DSSP codes a coarse-grained run is restrained by, if there are any.

    They are taken where the atoms still are -- DSSP cannot read beads -- so a
    run that mapped its own input has just written them beside the topology it
    built, and a run of a topology someone else built finds them beside that.
    """
    from .prepare import secondary_beside

    here = [Path(args.input_structure)] if args.input_structure else []
    here += [workdir / model / "topol.top" for model in ("martini", "sirah")]
    for path in here:
        codes = secondary_beside(path)
        if codes:
            return codes
    return None


def _write_view(s, paths: RunPaths, log=print) -> None:
    """``view.dms`` and ``view.mae``: the file to open in a viewer, whatever the
    model, so one command line looks at any run.

    A Martini build writes its own before this, without the elastic network a
    viewer draws as a hairball.  All-atom and SIRAH have nothing to leave out --
    SIRAH holds its fold with torsion terms -- so theirs is the solvated system
    under the name every model shares.  Either way the atoms are the same ones
    in the same order, so a trajectory lines up with it.
    """
    from ..io import save

    if paths.view_dms.is_file():  # Martini's own, minus its rubber bands
        return
    save(s, paths.view_dms)
    save_structure(s, paths.view_mae)
    log("Wrote view.dms and view.mae: what to open in a viewer, with its trajectory")


def all_atom_nonbonded(args) -> dict:
    """:func:`boonza.to_openmm`'s nonbonded options for an all-atom run: PME, and
    Lennard-Jones as the force field was parameterized (config.LJ_CONVENTIONS,
    resolved into ``args`` and recorded in final.toml)."""
    return {"nonbonded_method": "PME", "cutoff": 10.0 * args.cutoff_nm,
            "dispersion_correction": bool(args.dispersion_correction),
            "lj_switch": args.lj_switch or "none",
            "switch_distance": (10.0 * args.lj_switch_nm if args.lj_switch_nm is not None
                                else None)}  # fmt: skip


#: periodic = false: the wall's spring on a bead past its radius (kJ/mol/nm^2).  A bead
#: 1 nm out pays 50 kJ/mol, 20 kT, so a lipid leaving into the vacuum is turned back.
WALL_KJ = 100.0


def _isolate(system, topology, s, mm) -> str:
    """Make a GrimeMadsen system one in vacuum, without periodic boundaries
    (periodic = false), and say what it got.

    A vesicle needs no images: with nothing to fill the box, a box only puts copies
    of it one cell away.  :func:`to_openmm` has already cut its pairs without them
    (CutoffNonPeriodic); this adds what a box gave it besides.  Its centre of mass
    is held still (CMMotionRemover): with no images the thermostat's kicks would walk
    the whole body away, tens of nm in microseconds.  A flat-bottomed wall on every
    bead, the sphere about the system's centre inscribed in its built cell, turns
    back a lipid that evaporates, as an image would have sent one back in from the
    other side.  The cell stays as the trajectory's and the frames' box, so they read
    as a periodic run's do; nothing interacts across it.
    """
    cell = np.asarray(s.cell, float) / 10.0  # nm
    if not cell.any() or np.abs(cell - np.diag(np.diag(cell))).max() > 1e-6:
        raise ValueError("periodic = false puts its wall inside the system's cell, which has "
                         "to be a rectangular box")  # fmt: skip
    xyz = np.asarray(s.positions, float) / 10.0
    centre = xyz.mean(0)
    radius = 0.5 * float(np.diag(cell).min())
    reach = float(np.linalg.norm(xyz - centre, axis=1).max())
    if reach >= radius:
        raise ValueError(f"periodic = false: the system reaches {reach:.1f} nm from its "
                         f"centre, past the wall at {radius:.1f} nm (half the cell's "
                         "shortest edge); build it with more room around it")  # fmt: skip
    wall = mm.CustomExternalForce(
        "0.5*wall_k*step(d)*d^2; d = sqrt((x-wall_x)^2 + (y-wall_y)^2 + (z-wall_z)^2) - wall_r"
    )
    for name, v in (("wall_k", WALL_KJ), ("wall_x", centre[0]), ("wall_y", centre[1]),
                    ("wall_z", centre[2]), ("wall_r", radius)):  # fmt: skip
        wall.addGlobalParameter(name, float(v))
    for i in range(system.getNumParticles()):
        wall.addParticle(i, [])
    wall.setName("wall")
    system.addForce(wall)
    system.addForce(mm.CMMotionRemover(10))
    vectors = [mm.Vec3(*row) for row in cell]
    system.setDefaultPeriodicBoxVectors(*vectors)
    topology.setPeriodicBoxVectors(vectors)
    return (
        f"No periodic boundaries: pairs cut without images, the centre of mass held "
        f"still, and a wall {radius:.1f} nm from the centre, {radius - reach:.1f} nm "
        "beyond the farthest bead"
    )


def _new_run(args, paths: RunPaths, src: Path, log):
    """Build a new run's system, OpenMM system and integrator, and write
    its files up to ``final.toml``."""
    import openmm as mm
    from openmm import unit

    from ..io import save
    from ..omm import to_openmm

    if src is not None:
        shutil.copy2(src, paths.workdir / f"input{''.join(src.suffixes).lower()}")
    # a wrong or missing early-stop target fails before anything is built
    check = (lambda found: mon.select_target(found, args)) if args.early_stop else None
    s, info = build_system(args, paths.workdir, log, check=check)
    write_components(paths.components_json, info, args)
    save(s, paths.solvated_dms)
    for p in (paths.solvated_pdb, paths.solvated_mae):
        save_structure(s, p)
    _write_view(s, paths, log)
    if getattr(args, "model", "aa") == "sirah":
        # SIRAH carries explicit charges and runs with PME, as its own mdp files do
        from ..sirah import OPENMM_OPTIONS as SIRAH_OPTIONS

        options = {**SIRAH_OPTIONS, "cutoff": 10.0 * args.cutoff_nm}
    elif getattr(args, "model", "aa") == "aa":
        options = all_atom_nonbonded(args)
    elif getattr(args, "model", "aa") == "gm":
        # each pair of a GrimeMadsen system ends at its own reach (rc), and the
        # longest of them is the cutoff, as boonza.grimemadsen.simulation runs it;
        # periodic = false cuts it without images (_isolate adds the rest)
        isolated = getattr(args, "periodic", None) is False
        options = {"nonbonded_method": "CutoffNonPeriodic" if isolated else "CutoffPeriodic"}
    else:  # Martini: GROMACS's reaction field and shifted Lennard-Jones
        from ..martini import OPENMM_OPTIONS

        options = {**OPENMM_OPTIONS, "cutoff": 10.0 * args.cutoff_nm}
    topology, system, positions = to_openmm(s, **options)
    if getattr(args, "model", "aa") == "gm" and getattr(args, "periodic", None) is False:
        log(_isolate(system, topology, s, mm))
    if getattr(args, "barostat", "isotropic") != "none":
        system.addForce(_barostat(args, mm, unit, every=0))  # asleep until NPT
    if args.dihedral_restraint != "none":
        from ..io import load
        from .restraints import add_dihedral_restraints, plot_well, write_records

        reference = getattr(args, "dihedral_restraint_reference", None)
        records, what = add_dihedral_restraints(
            system, s, args.dihedral_restraint, args.dihedral_restraint_kJ,
            getattr(args, "dihedral_restraint_selection", None),
            _secondary_for(args, paths.workdir),
            reference=load(reference) if reference else None,
        )  # fmt: skip
        write_records(paths.dihedral_restraints_csv, records)
        plot_well(paths.dihedral_restraints_png, args.dihedral_restraint_kJ)
        log(
            f"Dihedral restraints: {len(records)} backbone torsions over {what}, "
            f"K = {-abs(args.dihedral_restraint_kJ):g} kJ/mol"
            + (f", at their angles in {reference}" if reference else "")
        )
    if getattr(args, "elastic_network_selection", None):
        from .restraints import add_elastic_network

        reach = float(getattr(args, "elastic_network_nm", 0.9))
        strength = float(getattr(args, "elastic_network_kJ", 700.0))
        springs = add_elastic_network(
            system, s, args.elastic_network_selection, upper_nm=reach, k_kj=strength,
            lower_nm=float(getattr(args, "elastic_network_lower_nm", 0.05)),
            res_min_dist=int(getattr(args, "elastic_network_res_min_dist", 2)),
        )  # fmt: skip
        if springs:
            log(f"Elastic network: {springs} springs between the beads "
                f"{args.elastic_network_selection!r} picks, within {reach:g} nm, "
                f"K = {strength:g} kJ/mol/nm^2")  # fmt: skip
        else:  # a selection that picks nothing holds nothing: say so, not silence
            log(f"Elastic network: nothing held -- {args.elastic_network_selection!r} picks "
                f"no pair of beads {reach:g} nm apart or closer")  # fmt: skip
    if args.repulsion_selection:
        from .restraints import add_repulsion

        n = add_repulsion(system, s, args.repulsion_selection, args.repulsion_distance_nm,
                          args.repulsion_kJ)  # fmt: skip
        if n < 2:
            raise ValueError(f"repulsion_selection {args.repulsion_selection!r} picks {n} "
                             "molecules; it needs at least two")  # fmt: skip
        log(f"Repulsion between {n} molecules ({args.repulsion_selection}): heavy atoms of "
            f"different ones closer than {args.repulsion_distance_nm:g} nm, "
            f"k = {args.repulsion_kJ:g} kJ/mol/nm^2")  # fmt: skip
    if getattr(args, "distance_restraints", None):
        from ..io import load
        from .restraints import add_distance_restraints, write_records

        lengths = getattr(args, "distance_restraint_reference", None)
        linear = args.distance_restraint_shape == "linear"
        records = add_distance_restraints(system, s, args.distance_restraints,
                                          args.distance_restraint_kJ,
                                          args.distance_restraint_nm,
                                          reference=load(lengths) if lengths else None,
                                          shape=args.distance_restraint_shape,
                                          flat_nm=args.distance_restraint_flat_nm,
                                          between=args.distance_restraint_between)  # fmt: skip
        write_records(paths.distance_restraints_csv, records)
        held = (f"r0 = {args.distance_restraint_nm:g} nm" if args.distance_restraint_nm is not None
                else f"each pair's distance in {lengths}" if lengths
                else "each pair's starting distance")  # fmt: skip
        log(f"Distance restraints: {len(records)} "
            + ("between centres of mass" if "between" in records[0] else "springs")
            + " over "
            f"{len(args.distance_restraints)} set(s), {held}, "
            f"k = {args.distance_restraint_kJ:g} "
            + ("kJ/mol/nm^2" if linear is False else "kJ/mol/nm, linear")
            + (f", flat within {args.distance_restraint_flat_nm:g} nm of r0"
               if args.distance_restraint_flat_nm else ""))  # fmt: skip
    if getattr(args, "position_restraints", None):
        from .restraints import add_position_restraints, write_records

        scaling = getattr(args, "position_restraint_scaling", "com")
        records = add_position_restraints(system, s, args.position_restraints,
                                          args.position_restraint_kJ, scaling)  # fmt: skip
        write_records(paths.position_restraints_csv, records)
        anchors = ("anchors following the box" if scaling == "com"
                   else "anchors fixed whatever the box does")  # fmt: skip
        log(f"Position restraints: {len(records)} atoms over "
            f"{len(args.position_restraints)} set(s), each held where it starts, "
            f"k = {args.position_restraint_kJ:g} kJ/mol/nm^2, {anchors}")  # fmt: skip
    # 1/ps for every model but gm, whose thermostat time is 100 ps (friction_per_ps)
    friction = 1 if getattr(args, "friction_per_ps", None) is None else args.friction_per_ps
    integrator = mm.LangevinMiddleIntegrator(
        args.temperature * unit.kelvin, friction / unit.picosecond,
        args.integration_fs * unit.femtoseconds,
    )  # fmt: skip
    integrator.setRandomNumberSeed(args.seed)
    write_settings(paths.final_configuration, settings_of(args))
    return s, info, topology, system, positions, integrator


def run_workflow(args, log=print) -> None:
    """A new run in an empty work directory, else a restart of the one there."""
    import openmm as mm
    from openmm import app, unit

    from ..io import load
    from ..omm import _topology

    paths = RunPaths(Path(args.workdir))
    resume = is_restart(paths.workdir)
    if resume and not paths.workdir.is_dir():
        raise NotADirectoryError(f"{paths.workdir} exists and is not a directory")
    info = None
    if not resume:
        # a Martini bilayer is built from its composition, with nothing to read
        on_its_own = getattr(args, "solvate", "box") == "membrane" and args.model != "aa"
        if args.input_structure is None and not on_its_own:
            raise ValueError("a new run needs INPUT_STRUCTURE")
        src = Path(args.input_structure) if args.input_structure else None
        if src is not None and not src.is_file():
            raise FileNotFoundError(f"{src} does not exist")
        if not args.early_stop and any(getattr(args, k) is not None for k in mon.MONITOR_SELECTORS):
            raise ValueError("an early-stop target is chosen but early_stop is off")
        created = not paths.workdir.exists()
        paths.workdir.mkdir(parents=True, exist_ok=True)
        try:
            s, info, topology, system, positions, integrator = _new_run(args, paths, src, log)
        except BaseException:
            # the directory was new or empty: leave it so, and the fixed command starts afresh
            if created:
                shutil.rmtree(paths.workdir, ignore_errors=True)
            else:
                for child in paths.workdir.iterdir():
                    shutil.rmtree(child) if child.is_dir() else child.unlink()
            raise
    else:
        for p in (
            paths.solvated_dms,
            paths.system_xml,
            paths.integrator_xml,
            paths.checkpoint,
            paths.final_configuration,
        ):
            if not p.is_file():
                raise FileNotFoundError(f"cannot resume: {p} is missing")
        restore_settings(args, paths.final_configuration)
        s = load(paths.solvated_dms)
        topology = _topology(s, app, s.atoms["anum"])
        system = mm.XmlSerializer.deserialize(paths.system_xml.read_text(encoding="utf-8"))
        integrator = mm.XmlSerializer.deserialize(paths.integrator_xml.read_text(encoding="utf-8"))
        if not args.early_stop and any(k in args.specified for k in mon.MONITOR_SELECTORS):
            raise ValueError("an early-stop target is chosen but early_stop is off")

    if not resume and getattr(args, "rem", False):
        # soft first, from where the system starts -- and before the run's own
        # context exists: a GPU in exclusive-process mode (what LSF hands out)
        # lets a process hold one context at a time, and REM's is gone when it
        # returns
        from ..rem import relax
        from .platforms import first_platform

        log("REM: minimizing with soft Lennard-Jones and Coulomb first...")
        xyz = np.asarray(positions.value_in_unit(unit.nanometer), float)
        xyz, report = relax(system, xyz, platform=first_platform(args.platform))
        positions = xyz * unit.nanometer
        log(f"REM: soft energy {report['rem_energy_before']:.4g} -> "
            f"{report['rem_energy_after']:.4g} kJ/mol")  # fmt: skip
    simulation, notes = create_simulation(
        topology, system, integrator, args.platform, args.precision, "precision" in args.specified
    )
    log(describe_system(s, system))
    log(describe_platform(simulation.context))
    # one row per execution, so a chained run says which machine and card wrote each part
    hw = hardware.record(paths.hardware_csv, simulation.context)
    log(f"Hardware: {hw['host']}"
        + (f", {hw['device']}" if hw['device'] else "")
        + (f" (device {hw['device_index']})" if hw['device_index'] else "")
        + f", {hw['cpus']} cores -> {paths.hardware_csv.name}")  # fmt: skip
    for note in notes:
        log(f"Note: {note}")
    dt = integrator.getStepSize()
    dt_ns = dt.value_in_unit(unit.nanoseconds)
    if (
        resume
        and "integration_fs" in args.specified
        and abs(dt_ns * 1e6 - args.integration_fs) > 1e-8
    ):
        raise ValueError("integration_fs cannot change when resuming: integrator.xml fixes it")
    if (
        resume
        and "friction_per_ps" in args.specified
        and abs(integrator.getFriction().value_in_unit(unit.picosecond**-1)
                - args.friction_per_ps) > 1e-12
    ):  # fmt: skip
        raise ValueError("friction_per_ps cannot change when resuming: integrator.xml fixes it")
    if (resume and "periodic" in args.specified
            and bool(args.periodic) != system.usesPeriodicBoundaryConditions()):  # fmt: skip
        raise ValueError("periodic cannot change when resuming: system.xml fixes it")
    n = intervals(args, dt_ns)

    monitor = None
    if resume:
        simulation.loadCheckpoint(str(paths.checkpoint))
        log(f"Resuming from {paths.checkpoint}")
        if args.early_stop:
            monitor = mon.load_pocket(paths.pocket_json)
            mon.check_saved(monitor, args, system.getNumParticles())
        commit_settings(args, paths.final_configuration)
    else:
        simulation.context.setPositions(positions)
        if getattr(args, "model", "aa") == "aa":
            simulation.minimizeEnergy()
            simulation.context.setVelocitiesToTemperature(args.temperature * unit.kelvin, args.seed)
        elif getattr(args, "model", "aa") == "gm":  # the model's own: a lattice is not a membrane
            from ..grimemadsen import WARM_UP
            from .warmup import warm_up

            log("Minimizing, then stepping up to "
                f"{args.integration_fs:g} fs (a tenth and a third of it first)...")  # fmt: skip
            warm_up(simulation, args.temperature, WARM_UP, seed=args.seed + 1)
        else:  # a 20 fs step straight from a minimum blows up: walk it up first
            from ..martini import WARM_UP
            from .warmup import warm_up

            log("Minimizing, then stepping up to "
                f"{args.integration_fs:g} fs (2, 5, 10 fs)...")  # fmt: skip
            warm_up(simulation, args.temperature, WARM_UP, steps=2000, tolerance=1.0,
                    iterations=20000, seed=args.seed or 1)  # fmt: skip
        simulation.reporters.append(
            app.DCDReporter(str(paths.equilibration_dcd), n["equilibration_report_interval_ns"])
        )
        simulation.reporters.append(
            _state_reporter(paths.equilibration_csv, n["equilibration_report_interval_ns"])
        )
        log(f"Running {args.equilibration_ns:g} ns NVT equilibration...")
        simulation.step(n["equilibration_ns"])
        kind = getattr(args, "barostat", "isotropic")
        if kind == "none":
            log(f"Running {args.equilibration_ns:g} ns more NVT equilibration (no barostat)...")
        else:
            log(f"Running {args.equilibration_ns:g} ns NPT equilibration ({kind} barostat)...")
            _wake_barostat(system, mm)
            simulation.context.reinitialize(preserveState=True)
        simulation.step(n["equilibration_ns"])
        simulation.reporters.clear()
        state = _frame_state(simulation)
        _save_frame(s, state, paths.equilibrated_pdb, "equilibrated")
        simulation.context.setTime(0 * unit.picoseconds)
        simulation.context.setStepCount(0)  # both clocks count production from here
        simulation.currentStep = 0
        paths.system_xml.write_text(mm.XmlSerializer.serialize(system), encoding="utf-8")
        paths.integrator_xml.write_text(mm.XmlSerializer.serialize(integrator), encoding="utf-8")
        simulation.saveCheckpoint(str(paths.checkpoint))
        if args.early_stop:
            pos = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
            box = np.array(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer))
            monitor = mon.initialize(s, np.asarray(pos), box, info, args)
            mon.write_pocket(paths.pocket_json, monitor)
        mon.write_status(
            paths.status_json, mon.status("running", monitor, args.production_ns, 0.0, 0, 0)
        )
    _production(simulation, s, args, paths, n, dt, resume, monitor, log)
    log(f"Finished. Results are in {paths.workdir}")


def _production(simulation, s, args, paths: RunPaths, n, dt, append, monitor, log) -> None:
    from openmm import app, unit

    dt_ns = dt.value_in_unit(unit.nanoseconds)
    step = _current_steps(simulation, dt)
    target = n["production_ns"]
    prior = mon.load_status(paths.status_json)
    if prior is not None:
        done = prior.get("target_production_ns")
        if prior.get("final_production_step", 0) > step:
            raise ValueError(
                "status.json is newer than the checkpoint; restore the matching "
                "checkpoint before resuming"
            )
        if prior.get("outcome") == "detached" and (
            "production_ns" not in args.specified or done is None or args.production_ns <= done
        ):
            log(
                "Production stays stopped after the confirmed detachment: turn early_stop "
                "off, or give a larger production_ns, to continue."
            )
            return
    tracker = PerformanceTracker()
    for task, reporter in (
        (
            "trajectory",
            app.DCDReporter(
                str(paths.trajectory_dcd), n["production_report_interval_ns"], append=append
            ),
        ),
        ("state", _state_reporter(paths.state_csv, n["production_report_interval_ns"], append)),
        ("checkpoint", _checkpointer(app, unit, paths, args, monitor, n["checkpoint_interval_ns"])),
    ):
        simulation.reporters.append(TimedReporter(reporter, tracker, task))
    simulation.reporters.append(
        PerformanceReporter(
            paths.performance_csv,
            n["performance_interval_ns"],
            tracker,
            dt_ns,
            append=append,
            initial_step=step,
        )
    )
    tracker.start()
    detached, count = False, 0
    if target > step:
        log(
            f"Running {(target - step) * dt_ns:g} ns to reach {args.production_ns:g} ns of "
            "NPT production..."
        )
        if monitor is None:
            simulation.step(target - step)
            step = target
        else:
            count = mon.restore_count(paths.monitor_csv, step) if append else 0
            detached, count, step = _monitored(
                simulation, monitor, args, paths, n, step, target, count, tracker, dt_ns
            )
    else:
        log(f"The production target of {args.production_ns:g} ns is already reached.")
    log(tracker.summary())
    state = _frame_state(simulation)
    _save_frame(s, state, paths.final_pdb, "final")
    time_ns = state.getTime().value_in_unit(unit.nanoseconds)
    if monitor is not None:
        simulation.saveCheckpoint(str(paths.checkpoint))
        mon.write_status(
            paths.status_json,
            mon.status(
                "detached" if detached else "target_reached",
                monitor,
                args.production_ns,
                time_ns,
                step,
                count,
            ),
        )
        if detached:
            log(
                f"Confirmed detachment of {monitor.ligand_id} at {time_ns:g} ns; production "
                "stopped early."
            )
    else:
        simulation.saveCheckpoint(str(paths.checkpoint))
        done = mon.status("target_reached", None, args.production_ns, time_ns, step, 0)
        if prior is not None and prior.get("early_stop_enabled"):
            # it was watched on an earlier run and is not now: keep what was found, say it stopped
            done = {**prior, **done, "consecutive_detached_count": 0}
        mon.write_status(paths.status_json, done)


def _checkpointer(app, unit, paths, args, monitor, every):
    """The checkpoint reporter, and for an unmonitored run the status beside it.

    A monitored run writes its own status in the loop that checks the ligand,
    right after the checkpoint it takes there; this puts an unmonitored run on
    the same footing, so status.json is never newer than the checkpoint it
    describes.
    """
    if monitor is not None:
        return app.CheckpointReporter(str(paths.checkpoint), every)

    class Progress(app.CheckpointReporter):
        def report(self, simulation, state):
            super().report(simulation, state)
            mon.write_status(
                paths.status_json,
                mon.status(
                    "running",
                    None,
                    args.production_ns,
                    state.getTime().value_in_unit(unit.nanoseconds),
                    simulation.currentStep,
                    0,
                ),  # fmt: skip
            )

    return Progress(str(paths.checkpoint), every)


def _monitored(simulation, m, args, paths, n, step, target, count, tracker, dt_ns):
    from openmm import unit

    every = n["monitor_interval_ns"]
    while step < target:
        todo = min((step // every + 1) * every - step, target - step)
        simulation.step(todo)
        step += todo
        if step % every:
            continue
        state = simulation.context.getState(getPositions=True)
        with tracker.measure("checkpoint"):
            simulation.saveCheckpoint(str(paths.checkpoint))
        with tracker.measure("monitor"):
            pos = np.asarray(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
            box = np.array(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer))
            dist, contacts = mon.measure(
                m.ligand_heavy_atom_indices, m.pocket_atom_indices, pos, box, args.contact_cutoff_nm
            )
        count, confirmed = mon.detachment_update(
            dist, contacts, args.detach_cutoff_nm, count, args.confirmation_checks
        )
        time_ns = state.getTime().value_in_unit(unit.nanoseconds)
        mon.append_row(
            paths.monitor_csv,
            {
                "production_time_ns": f"{time_ns:.12g}",
                "step": step,
                "min_ligand_pocket_distance_nm": f"{dist:.12g}",
                "contact_count": contacts,
                "initial_contact_count": m.initial_contact_count,
                "contact_fraction": (
                    f"{contacts / m.initial_contact_count:.12g}" if m.initial_contact_count else ""
                ),
                "consecutive_detached_count": count,
                "detached": str(confirmed).lower(),
            },
        )
        if confirmed and step < target:
            return True, count, step
        mon.write_status(
            paths.status_json, mon.status("running", m, args.production_ns, time_ns, step, count)
        )
    return False, count, step


def load_components(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
