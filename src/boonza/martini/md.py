"""Starting Martini dynamics in OpenMM."""

from __future__ import annotations

from ..md.config import TEMPERATURE

#: The steps (ps) a run is walked up through to its 20 fs (boonza.md.warm_up).
WARM_UP = (0.002, 0.005, 0.010)


#: Steps between the barostat's tries at the box while a membrane just built settles.
#: It has a box to settle -- a sixth of its height to lose -- and with a try every 5
#: steps a POPC bilayer has its area in 5 ns where every 25 takes 9; every step is no
#: sooner there and costs twice the time.
SETTLE_BAROSTAT = 5
#: The pressure couplings a membrane settles under: x and y together with z free (a
#: flat one), the box as one (a vesicle, a tube), or none.
SETTLE_COUPLINGS = ("membrane", "isotropic", None)
#: The minimizer before a settling run: to 10 kJ/mol/nm, in 5000 iterations at most.
#: To 1, as a production run's is, a 10 nm bilayer takes 38 s where this takes 4, and
#: the steps at 2, 5 and 10 fs that follow take up what it leaves: after 0.1 ns the
#: two are at one energy.
SETTLE_MINIMIZE = (10.0, 5000)


def settle(system, nanoseconds: float = 1.0, temperature: float = TEMPERATURE,
           coupling="membrane", corner=None, keep=None, frames: int = 20, seed: int = 0,
           progress=None, stage=None) -> dict:  # fmt: skip
    """A short run of a built Martini ``system`` from where its beads are: minimized,
    stepped up to 20 fs (:func:`boonza.md.warm_up`) and run ``nanoseconds`` at
    ``temperature`` K, at 1 bar under ``coupling`` (:data:`SETTLE_COUPLINGS`), the
    box tried every :data:`SETTLE_BAROSTAT` steps.  It is what lets a membrane off
    its lattice; a real run is ``boonza md``'s.

    Each molecule comes back whole in the box, however far it wandered through its
    faces: the box at ``corner`` (the origin when None), which the barostat scales
    about the origin with everything else.  Returns ``positions`` and ``cell`` at
    the end (Å), ``corner`` as it is then, ``steps``, ``energy_before`` and
    ``energies`` ([(step, kJ/mol)]), and ``shots``: ``frames`` of them through the
    run, [(step, positions of the atoms ``keep``)] (all of them when None), the
    start first.  ``progress`` is called with the fraction of the run done, and
    ``stage`` with what it is at: "minimizing", "warming up", "running".
    """
    import numpy as np
    import openmm
    import openmm.app as app
    import openmm.unit as u

    from ..glue import Glue
    from ..md.warmup import warm_up
    from ..omm import to_openmm
    from . import OPENMM_OPTIONS

    if nanoseconds <= 0:
        raise ValueError("a run needs a length")
    if coupling not in SETTLE_COUPLINGS:
        raise ValueError(f"coupling is 'membrane', 'isotropic' or None, not {coupling!r}")
    start = np.array(system.positions, float)
    top, omm, _ = to_openmm(system, **OPENMM_OPTIONS)
    if coupling == "membrane":
        flat = openmm.MonteCarloMembraneBarostat
        omm.addForce(flat(1.0 * u.bar, 0.0 * u.bar * u.nanometer, temperature * u.kelvin,
                          flat.XYIsotropic, flat.ZFree, SETTLE_BAROSTAT))  # fmt: skip
    elif coupling == "isotropic":
        omm.addForce(openmm.MonteCarloBarostat(1.0 * u.bar, temperature * u.kelvin,
                                               SETTLE_BAROSTAT))  # fmt: skip
    integrator = openmm.LangevinMiddleIntegrator(temperature * u.kelvin, 1.0 / u.picosecond,
                                                 0.020 * u.picosecond)  # fmt: skip
    if seed:
        integrator.setRandomNumberSeed(int(seed))
    sim = app.Simulation(top, omm, integrator)
    sim.context.setPeriodicBoxVectors(*(np.asarray(system.cell, float) / 10.0))
    sim.context.setPositions(start / 10.0)
    before = (sim.context.getState(getEnergy=True).getPotentialEnergy()
              .value_in_unit(u.kilojoule_per_mole))  # fmt: skip
    warm_up(sim, temperature, WARM_UP, steps=500, seed=int(seed) or 1,
            tolerance=SETTLE_MINIMIZE[0], iterations=SETTLE_MINIMIZE[1], stage=stage)  # fmt: skip
    if stage is not None:
        stage("running")
    steps = max(1, int(round(nanoseconds * 1000.0 / 0.020)))
    every = max(1, steps // max(1, int(frames)))
    was = np.diag(np.asarray(system.cell, float))
    corner = np.zeros(3) if corner is None else np.asarray(corner, float)
    keep = np.arange(system.natoms) if keep is None else np.asarray(keep)
    wrap = Glue(system)  # each molecule whole, its centre in the box

    def boxed(xyz, lengths):
        at = corner * lengths / was
        return wrap(xyz - at, np.diag(lengths))[0] + at

    shots, energies, done = [(0, boxed(start, was)[keep])], [], 0
    while done < steps:
        n = min(every, steps - done)
        sim.step(n)
        done += n
        state = sim.context.getState(getEnergy=True, getPositions=True)
        cell = np.asarray(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.angstrom))
        e = state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        if not np.isfinite(e):
            raise ValueError(f"the run blew up after {done * 0.02:g} ps: the energy is "
                             "not a number")  # fmt: skip
        energies.append((done, e))
        if progress is not None:
            progress(done / steps)
        xyz = np.asarray(state.getPositions(asNumpy=True).value_in_unit(u.angstrom))
        xyz = boxed(xyz, np.diag(cell))
        shots.append((done, xyz[keep]))
    return {
        "positions": xyz,
        "cell": cell,
        "corner": corner * np.diag(cell) / was,
        "steps": steps,
        "energy_before": before,
        "energies": energies,
        "shots": shots,
    }
