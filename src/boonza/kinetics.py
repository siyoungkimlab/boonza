"""Kinetics of binding: how long a ligand stays, how often it arrives, and what that is worth.

    found = boonza.sites(s, runs)
    rate = boonza.kinetics(s, found, 0, interval_ns=0.1)
    rate.residence_ns, rate.dG, rate.dG_interval, rate.events

A site's frames make a two-state time series per ligand copy -- in it, or
not -- and the dwells between transitions give the rates.  Three things
decide whether the numbers mean anything, and all three are handled here
rather than assumed away:

*Hysteresis.*  With one boundary the ligand flickers across it and invents
events that never happened, which inflates the off rate without bound.  A
copy is taken to arrive within ``r_in`` of the site and to leave only past a
looser ``r_out``, so recrossing the same boundary costs nothing.

*Censoring.*  A run ends because the wall clock ran out, or because
``boonza md --early-stop`` saw the ligand leave -- not because the dwell
ended.  Those intervals count their time but not as completed events, which
is the maximum-likelihood treatment for an exponential and the difference
between a rate and a guess.

*Evidence.*  A rate is worth what its event count is worth.  Every number
comes with the count it rests on, an interval from resampling whole runs,
and a check that the occupancy the rates imply matches the occupancy the
frames show.

The affinity is not made of the rates.  It is the occupancy of the site::

    KD = [L] * (time the site is empty) / (time the site is occupied)

with [L] the free ligand, every copy of it.  The site is what is counted, not
the copies: twenty copies of which one sits in the site all run is a site
occupied all run, not a ligand unbound 95% of the time.  The rates are counted
the same way -- an arrival needs an empty site, so ``k_on`` is arrivals over
the time the site was empty, weighted by [L] -- and ``k_off / k_on`` then says
what the occupancy says, times departures over arrivals, which is noise.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .md.config import TEMPERATURE

GAS = 0.0019872041  # kcal/mol/K
LITRES = 1660.5390  # A^3 of one molecule per litre-mole: 1e27 / 6.02214076e23


@dataclass
class Dwell:
    """One stretch a copy spent in a state, and whether we saw it end."""

    run: int
    copy: int
    first: int  # first frame of the stretch
    frames: int
    bound: bool
    censored: bool  # cut by the trajectory, at its start or its end
    ended: bool = True  # its end was seen: an event, whether or not its start was

    def __len__(self) -> int:
        return self.frames


@dataclass
class Rates:
    """The kinetics of one site, with what they rest on."""

    site: int
    k_off: float  # 1/ns
    k_on: float  # 1/M/ns
    KD: float  # M, from the occupancy: [L] * empty / occupied
    dG: float  # kcal/mol, RT ln(KD)
    residence_ns: float
    events: int  # completed departures: the error bar is made of these
    arrivals: int  # completed entries
    bound_ns: float  # copy-time in the site
    unbound_ns: float  # copy-time out of it
    concentration: float  # mean free-ligand concentration while the site was empty, M
    occupancy: float  # share of the time the site holds a copy
    occupancy_from_rates: float  # k_on [L] / (k_on [L] + k_off)
    dG_interval: tuple[float, float]  # 95% from resampling runs
    censored: int
    occupied_ns: float = 0.0  # time the site held a copy
    empty_ns: float = 0.0  # time it held none
    dwells: list[Dwell] = field(default_factory=list, repr=False)

    @property
    def consistent(self) -> bool:
        """Do the rates and the frame counts tell the same story?

        They are two routes to the same number, so disagreement means the
        states are wrong -- usually a boundary the ligand recrosses.
        """
        a, b = self.occupancy, self.occupancy_from_rates
        if not np.isfinite(b):
            return True  # nothing measured to contradict the frames
        return abs(a - b) <= 0.1 + 0.25 * max(a, b)

    def summary(self, number: int | None = None) -> str:
        """The rates in a few lines, headed "site <number>" (default: the site's index)."""
        lo, hi = self.dG_interval
        total = self.occupied_ns + self.empty_ns
        if np.isfinite(self.dG):
            head = (f"dG {self.dG:+.2f} kcal/mol [{lo:+.2f}, {hi:+.2f}] "
                    f"from the site occupied {self.occupied_ns:.0f} of {total:.0f} ns")  # fmt: skip
        else:
            head = "no dG: the site is never empty in these runs"
        out = [f"site {self.site if number is None else number}: {head}"]
        stay = f"{self.residence_ns:.2f} ns" if np.isfinite(self.residence_ns) else "not measured"
        held = f"{1e3 * self.KD:.3g} mM" if np.isfinite(self.KD) else "not measured"
        out.append(
            f"  KD {held} at [L] {1e3 * self.concentration:.3g} mM; residence {stay}, "
            f"from {self.events} departures and {self.arrivals} arrivals"
        )
        by_rates = (f", and {self.occupancy_from_rates:.3f} from the rates"
                    if np.isfinite(self.occupancy_from_rates) else "")  # fmt: skip
        out.append(
            f"  occupied {self.occupancy:.3f} of the time{by_rates}"
            + ("" if self.consistent else "  <- these disagree: check the boundaries")
        )
        if np.isfinite(self.dG) and self.events < 10:
            out.append(f"  {self.events} departures is too few to rank: treat dG as a bound")
        return "\n".join(out)


def dwells(found, site: int, hysteresis: float = 2.0, quantile: float = 0.9) -> list[Dwell]:
    """The stretches each copy spent in ``site`` and out of it.

    A copy enters when its centroid comes within ``r_in`` -- the distance
    holding ``quantile`` of the site's own frames -- and leaves only past
    ``hysteresis`` times that.  The first and last stretch of every copy are
    censored: they were cut by the trajectory, not by the ligand.  The first
    still ended where it was seen to, and a dwell without memory makes that an
    event like any other -- with twenty copies, the first arrival of each is
    most of the arrivals there are; the last did not end at all.
    """
    s = found.sites[site]
    away = np.sqrt(((found.centroids - s.center) ** 2).sum(1))
    r_in = float(np.quantile(away[s.points], quantile))
    r_out = r_in * float(hysteresis)
    rows = found.where
    out = []
    for run, copy in map(tuple, np.unique(rows[:, :2], axis=0)):
        mine = np.flatnonzero((rows[:, 0] == run) & (rows[:, 1] == copy))
        mine = mine[np.argsort(rows[mine, 2])]
        d, frames = away[mine], rows[mine, 2]
        state = bool(d[0] <= r_in)
        start = 0
        for i in range(1, len(d)):
            leaving = state and d[i] > r_out
            entering = not state and d[i] <= r_in
            if leaving or entering:
                out.append(Dwell(int(run), int(copy), int(frames[start]), i - start, state,
                                 censored=start == 0))  # fmt: skip
                state, start = not state, i
        out.append(Dwell(int(run), int(copy), int(frames[start]), len(d) - start, state,
                         censored=True, ended=False))  # fmt: skip
    return out


def _stretches(occupied: np.ndarray, seen: np.ndarray, conc: np.ndarray, interval_ns: float):
    """One run's frames as the stretches the site spent occupied or empty, each as
    (occupied ns, empty ns weighted by the free concentration, empty ns)."""
    out = []
    frames = np.flatnonzero(seen)
    if not len(frames):
        return out
    state = occupied[frames]
    cuts = np.flatnonzero(state[1:] != state[:-1]) + 1
    for part in np.split(frames, cuts):
        if occupied[part[0]]:
            out.append((len(part) * interval_ns, 0.0, 0.0))
        else:
            out.append((0.0, float(conc[part].sum()) * interval_ns, len(part) * interval_ns))
    return out


def kinetics(system, found, site: int, interval_ns: float, temperature: float = TEMPERATURE,
             hysteresis: float = 2.0, quantile: float = 0.9, bootstrap: int = 400,
             seed: int = 0, volume_A3: float | None = None) -> Rates:  # fmt: skip
    """Affinity, rates and residence time of one site, with an interval from resampling.

    ``interval_ns`` is the time between frames.  ``KD`` is the site's occupancy:
    the free-ligand concentration times the time the site is empty over the
    time it holds a copy, and ``dG`` is RT ln of it.  The concentration is
    counted per frame, from the copies not in the site and the box volume, so
    it falls as copies bind.  The volume is the mean of the boxes the frames
    actually had, which under a barostat is not the box the structure file
    carries; ``volume_A3`` overrides it.  The interval comes from resampling
    whole runs with replacement, which carries run-to-run disagreement that a
    count cannot see; with one run it is the stretches the site spent occupied
    and empty that are resampled instead.

    Rates rest on completed events: ``k_off`` is departures over the time
    copies spent in the site, ``k_on`` arrivals over the time the site was
    empty, weighted by the concentration.  A dwell the trajectory cut short
    counts its time and not its ending, so a run stopped early -- by the wall
    clock or by ``--early-stop`` -- biases nothing.
    """
    if volume_A3 is None:  # what the frames had, not what the structure file says
        volume_A3 = getattr(found, "volume", 0.0) or abs(
            float(np.linalg.det(np.asarray(system.cell, float)))
        )
    if volume_A3 <= 0:
        raise ValueError("the system has no periodic cell: give volume_A3")
    items = dwells(found, site, hysteresis, quantile)
    rows = found.where
    runs = int(rows[:, 0].max()) + 1
    nframes = int(rows[:, 2].max()) + 1
    inside = np.zeros((runs, nframes))  # copies of this site per run and frame
    total = np.zeros((runs, nframes))
    for d in items:
        rows_of = slice(d.first, d.first + d.frames)
        total[d.run, rows_of] += 1
        if d.bound:
            inside[d.run, rows_of] += 1
    conc = np.maximum(total - inside, 0.0) * LITRES / volume_A3  # M, per run and frame
    # the site, not the copies: occupied while any copy is in it
    parts = [_stretches(inside[r] > 0, total[r] > 0, conc[r], interval_ns) for r in range(runs)]
    occupied, exposure, empty = (float(sum(p[k] for run in parts for p in run)) for k in range(3))
    bound = sum(d.frames for d in items if d.bound) * interval_ns
    unbound = sum(d.frames for d in items if not d.bound) * interval_ns
    left = sum(1 for d in items if d.bound and d.ended)
    came = sum(1 for d in items if not d.bound and d.ended)
    if occupied <= 0 or exposure <= 0:
        raise ValueError(f"site {site} is never entered or never left: no rates from it")
    k_off = left / bound
    k_on = came / exposure
    KD = exposure / occupied
    dG = GAS * temperature * np.log(KD)

    rng = np.random.default_rng(seed)
    # whole runs, or with one run the stretches of it
    units = [np.sum(run, axis=0) for run in parts if run] if runs > 1 else \
        [np.asarray(p) for p in parts[0]]  # fmt: skip
    units = np.asarray(units, float).reshape(-1, 3)
    draws = []
    for _ in range(max(bootstrap, 0)):
        o, e, _t = units[rng.integers(0, len(units), len(units))].sum(0)
        if o > 0 and e > 0:
            draws.append(GAS * temperature * np.log(e / o))
    span = (float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))) if draws \
        else (np.nan, np.nan)  # fmt: skip

    mean_conc = exposure / empty
    # both rates have to be measured for this to say anything the frames do not
    by_rates = ((k_on * mean_conc) / (k_on * mean_conc + k_off) if came and left
                else float("nan"))  # fmt: skip
    return Rates(site=site, k_off=k_off, k_on=k_on, KD=KD, dG=dG,
                 residence_ns=(1.0 / k_off) if k_off > 0 else np.inf,
                 events=left, arrivals=came, bound_ns=bound, unbound_ns=unbound,
                 concentration=mean_conc, occupancy=occupied / (occupied + empty),
                 occupancy_from_rates=by_rates,
                 dG_interval=span, censored=sum(1 for d in items if d.censored),
                 occupied_ns=occupied, empty_ns=empty, dwells=items)  # fmt: skip
