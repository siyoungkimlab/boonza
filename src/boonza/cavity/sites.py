"""Sites from a precomputed grid: SiteMap's site finding and site properties (Halgren 2009).

Site finding, each step a threshold on grid.py's numbers or a grouping:

  outside     d^2 / R_i^2 >= outside for every bead                   (SiteMap 2.5)
  enclosed    >= enclosure of the rays enter a bead within ray_length  (0.5 within 8 A)
  groups      candidates that touch, 26-neighbour: every offset of at most one grid
              step; groups below min_points dropped
  sites       the largest max_sites groups; beyond the first, at least
              min_volume A^3                                         (10; 15 points)

A site is therefore a solid lump of enclosed grid points and nothing else.  SiteMap's
other two grouping steps are left out, measured on all 43 Schrodinger pairs x 3 probe
sets x 4 coarse-grained force fields (2026-12-16, analysis/20261216_group_pipeline):

  neighbours  a candidate needed >= 3 other candidates within 1.76 grid steps, and
              groups were connected by SiteMap's step rule (sum |di| <= 3, sum di^2 <= 5),
              which on a 2 A grid reaches 4.47 A, twice SiteMap's reach on its own 1 A
              grid -- so a site could be several blobs with empty space between them.
  merging     two groups merged when their closest points lay within merge_gap A across
              outside space while the smaller was at most merge_cap A^3 (6.5 A; 100 A^3),
              nearest pair first, repeated.  Because the cap tested the smaller group,
              this only ever absorbed crumbs of 3-12 points, and it changed Top-5 and
              Top-10 by at most 0.2 points in all 18 arm x probe cells: a no-op.  Its
              open-path test (merge_open) was not: dropping that alone cost ~1.6 points,
              because it was the only thing keeping the 6.5 A gap from fusing real
              pockets.  Both go together.

Dropping all of it gains Top-5 +3.3 [+1.0, +5.6] and Top-10 +2.7 [+0.8, +4.8] points per
system on coarse-grained runs (100 % of bootstrap resamples over the pairs), and is
neutral on all-atom frames mapped onto beads.  It is weakest with side-chain-only probes,
where the old grouping still wins in 5 of 7 force fields.

Volumes are in A^3 so that a site's size does not depend on the grid: on
SiteMap's 1 A grid a site point is 1 A^3.

SiteMap's third test, a probe's contact energy at the point, is left out: no preset
used it (it was switched off in volume200), and computing it took most of a frame's
time on large proteins.

Site properties, only from numbers site finding computed anyway:

  n               site volume, A^3 (SiteMap's number of site points)
  enclosure_site  share of the site points' rays entering a bead within 10 A

(SiteMap's exposure and its enclosure over the site and its extension points, outside
points around it, are not computed: nothing uses them.)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .grid import NO_HIT, Grid

DEFAULTS = {
    "outside": 2.5,
    "ray_length": 8.0,
    "enclosure": 0.5,
    "min_points": 3,
    "max_sites": 10,
    "min_volume": 15.0,
}
PROPERTY_RAY = 10.0  # A


@dataclass
class Site:
    points: np.ndarray  #: grid-point indices into the Grid
    xyz: np.ndarray  #: (n, 3)
    props: dict = field(default_factory=dict)

    @property
    def centre(self) -> np.ndarray:
        return self.xyz.mean(0)


def _offsets(rule) -> np.ndarray:
    r = np.arange(-2, 3)
    off = np.stack(np.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
    off = off[np.any(off != 0, axis=1)]
    return off[[rule(o) for o in off]]


#: the 26 offsets of at most one grid step: two candidates touch, so they are one site
TOUCH = _offsets(lambda o: np.abs(o).max() <= 1)


def _keys(ijk: np.ndarray, dims: np.ndarray) -> np.ndarray:
    return (ijk[:, 0].astype(np.int64) * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]


def _pairs(ijk: np.ndarray, offsets: np.ndarray):
    """(i, j) of points of ``ijk`` that differ by one of ``offsets``."""
    dims = ijk.max(0) + 5
    base = ijk + 2
    keys = _keys(base, dims)
    order = np.argsort(keys)
    sk = keys[order]
    bi, bj = [], []
    for o in offsets:
        if tuple(o) <= (0, 0, 0):  # each pair once
            continue
        q = _keys(base + o, dims)
        pos = np.searchsorted(sk, q)
        pos[pos >= len(sk)] = 0
        ok = sk[pos] == q
        bi.append(np.flatnonzero(ok))
        bj.append(order[pos[ok]])
    if not bi:
        return np.zeros(0, int), np.zeros(0, int)
    return np.concatenate(bi), np.concatenate(bj)


def _shut(hit: np.ndarray, length: float, step: float) -> np.ndarray:
    """Share of each point's rays that enter a bead within ``length``, sampled every ``step``."""
    return ((hit != NO_HIT) & (hit * step <= length + 1e-6)).mean(1)


def candidates(g: Grid, p: dict) -> np.ndarray:
    """Indices of the grid points that pass the outside and enclosure tests."""
    ok = (g.ratio >= p["outside"]) & (_shut(g.hit, p["ray_length"], g.ray_step) >= p["enclosure"])
    return np.flatnonzero(ok)


def find_sites(g: Grid, params: dict | None = None) -> list[Site]:
    """The sites of one grid, largest first, with their properties."""
    from ..graph import connected_components

    p = {**DEFAULTS, **(params or {})}
    idx = candidates(g, p)
    if not len(idx):
        return []
    bi, bj = _pairs(g.ijk[idx], TOUCH)
    labels, n = connected_components(len(idx), bi, bj)
    groups = [idx[labels == k] for k in range(n)]
    groups = [x for x in groups if len(x) >= p["min_points"]]
    v = g.spacing**3
    groups.sort(key=len, reverse=True)
    kept = [x for k, x in enumerate(groups) if k == 0 or len(x) * v >= p["min_volume"]]
    sites = [Site(x, g.xyz[x]) for x in kept[: int(p["max_sites"])]]
    for s in sites:
        s.props = properties(g, s, p)
    return sites


def properties(g: Grid, site: Site, p: dict) -> dict:
    """A site's properties (see the module docstring)."""
    pts = site.points
    shut = _shut(g.hit[pts], PROPERTY_RAY, g.ray_step)
    return {"n": len(pts) * g.spacing**3, "enclosure_site": float(shut.mean())}
