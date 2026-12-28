"""Bringing a simulation from where its atoms were put up to its own time step."""

from __future__ import annotations


def warm_up(simulation, temperature: float, timesteps, steps: int = 1000, *,
            tolerance: float = 10.0, iterations: int = 5000, seed: int = 1,
            stage=None) -> None:  # fmt: skip
    """Minimize, give velocities at ``temperature`` (K), and step up to the
    integrator's own step through ``timesteps`` (ps), ``steps`` steps at each.

    A large step straight from a minimum can blow up even where it is stable
    afterwards: OpenMM's minimizer stops higher than GROMACS's, and the first steps
    meet the strain it leaves.  So a coarse-grained system is walked up -- Martini
    through 2, 5 and 10 fs to its 20 (``boonza.martini.WARM_UP``), a GrimeMadsen
    system through a tenth and a third of its 50 (``boonza.grimemadsen.WARM_UP``).
    A step in ``timesteps`` not below the integrator's own is skipped, and the
    integrator is left at its own step.  It must have a step size to set (Langevin
    middle, Verlet, ...).  ``tolerance`` (kJ/mol/nm) and ``iterations`` are the
    minimizer's, ``seed`` the velocities'; ``stage`` is told "minimizing", then
    "warming up".
    """
    import openmm.unit as u

    ctx = simulation.context
    ctx.computeVirtualSites()
    if stage is not None:
        stage("minimizing")
    simulation.minimizeEnergy(tolerance=tolerance, maxIterations=iterations)
    if stage is not None:
        stage("warming up")
    ctx.setVelocitiesToTemperature(temperature * u.kelvin, seed)
    integrator = simulation.integrator
    own = integrator.getStepSize()
    for dt in timesteps:
        if dt * u.picosecond < own:
            integrator.setStepSize(dt * u.picosecond)
            simulation.step(steps)
    integrator.setStepSize(own)
