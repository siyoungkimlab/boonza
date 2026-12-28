"""Trajectory analysis: RMSD, RMSF, radius of gyration, RDF, residue contacts and SASA.

Each function takes a System plus optional frames (one (natoms, 3) array,
an (nframes, natoms, 3) array, or a Frames block; the system's own positions
and cell by default) and follows a reference implementation exactly:

* ``rmsd_trajectory`` and ``rmsf``: MDAnalysis RMSD and RMSF
* ``radius_of_gyration``: MDAnalysis (mass weighted) or mdtraj (``weights=None``)
* ``rdf``: MDAnalysis InterRDF (normalization, exclusion blocks)
* ``residue_contacts``: mdtraj compute_contacts
* ``sasa``: mdtraj shrake_rupley (same float32 sphere points and radii); it lives
  in :mod:`boonza.shrake_rupley`, which is LGPL-2.1 code (see NOTICE)
* ``native_contacts``: MDAnalysis Contacts (hard_cut, soft_cut, radius_cut)
* ``contact_frequency``: fraction of frames each residue (or atom) pair is in contact
* ``pca``: MDAnalysis PCA (alignment to the first frame, same variances and components)
* ``block_average``: Flyvbjerg-Petersen blocking, the standard error of a correlated series
* ``area_derivative``: dU/dA at constant volume, whose average is a surface tension
* ``clusters``: the molecules a selection picks, joined when near, as a droplet nucleates
* ``leaflet_depth``: where molecules sit between a membrane's two surfaces

Lengths are in Å and areas in Å^2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import pbc
from .align import kabsch
from .hbonds import _frames
from .shrake_rupley import sasa  # noqa: F401 - LGPL-2.1, kept in its own module (NOTICE)


def _ids(system, sel):
    if sel is None or (isinstance(sel, str) and sel == "all"):
        return np.arange(system.natoms)
    if isinstance(sel, str):
        return system.select(sel).ids
    return np.asarray(system._ids("atom", sel), dtype=np.int64)


def _weights(system, ids, weights):
    if weights is None:
        return None
    if isinstance(weights, str):
        if weights != "mass":
            raise ValueError("weights must be None, 'mass' or an array")
        w = system.atoms["mass"][ids].astype(np.float64)
        if not w.any():  # e.g. PDB files: guess element masses, as MDAnalysis does
            from .elements import guessed_masses

            w = guessed_masses(system.atoms["anum"][ids])
    else:
        w = np.asarray(weights, dtype=np.float64)
    if not w.sum() > 0:
        raise ValueError("weights sum to zero (does the system have masses?)")
    return w


# ---------------------------------------------------------------------------
# RMSD, RMSF, radius of gyration


def rmsd_trajectory(system, positions=None, sel="all", reference=None, weights=None,
                    fit: bool = True) -> np.ndarray:  # fmt: skip
    """RMSD (Å) of the ``sel`` atoms in each frame to ``reference`` (MDAnalysis RMSD).

    ``reference``: positions of all atoms or of the selected atoms (default:
    the first frame).  With ``fit`` each frame is optimally superposed first.
    ``weights``: None, "mass" or per-atom weights.
    """
    xyz, _ = _frames(system, positions, None)
    ids = _ids(system, sel)
    ref = xyz[0][ids] if reference is None else np.asarray(reference, np.float64).reshape(-1, 3)
    if len(ref) == system.natoms and len(ids) != system.natoms:
        ref = ref[ids]
    w = _weights(system, ids, weights)
    wn = np.ones(len(ids)) if w is None else w
    out = np.empty(len(xyz))
    for f, frame in enumerate(xyz):
        P = frame[ids]
        if fit:
            R, t = kabsch(P, ref, w)
            P = P @ R.T + t
        out[f] = math.sqrt((wn * ((P - ref) ** 2).sum(1)).sum() / wn.sum())
    return out


def rmsf(system, positions=None, sel="all") -> np.ndarray:
    """Root mean square fluctuation (Å) of each ``sel`` atom about its mean position.

    As MDAnalysis RMSF, frames are used as given: superpose them first
    (e.g. with ``boonza.Glue(fit=...)``) to remove overall motion.
    """
    xyz, _ = _frames(system, positions, None)
    p = xyz[:, _ids(system, sel)]
    return np.sqrt(((p - p.mean(axis=0)) ** 2).sum(axis=2).mean(axis=0))


def radius_of_gyration(system, positions=None, sel="all", weights="mass") -> np.ndarray:
    """Radius of gyration (Å) per frame.

    ``weights="mass"``: about the center of mass, as MDAnalysis;
    ``weights=None``: equal weights about the centroid, as mdtraj's default.
    Systems without masses (e.g. from PDB files) use element masses as
    MDAnalysis guesses them.
    """
    xyz, _ = _frames(system, positions, None)
    ids = _ids(system, sel)
    p = xyz[:, ids]
    w = _weights(system, ids, weights)
    if w is None:
        w = np.ones(len(ids))
    w = w / w.sum()
    center = np.einsum("i,fij->fj", w, p)
    return np.sqrt(np.einsum("i,fi->f", w, ((p - center[:, None]) ** 2).sum(2)))


# ---------------------------------------------------------------------------
# radial distribution function


def rdf(system, g1, g2, positions=None, nbins: int = 75, range=(0.0, 15.0), norm: str = "rdf",
        exclusion_block=None, exclude_same=None):  # fmt: skip
    """Radial distribution function between groups ``g1`` and ``g2`` (MDAnalysis InterRDF).

    Returns (bin centers, rdf, edges, counts).  ``norm``: "rdf" (g(r), using
    the average box volume), "density" (single-particle density) or "none"
    (counts).  ``exclusion_block=(nA, nB)`` drops pairs within consecutive
    blocks of nA and nB atoms (e.g. the same molecule); ``exclude_same`` drops
    pairs in the same "residue", "chain" or "fragment".
    """
    if norm not in ("rdf", "density", "none"):
        raise ValueError("norm must be 'rdf', 'density' or 'none'")
    if exclude_same is not None and exclusion_block is not None:
        raise ValueError("use either exclusion_block or exclude_same")
    xyz, boxes = _frames(system, positions, None)
    a, b = _ids(system, g1), _ids(system, g2)
    count, edges = np.histogram([-1], bins=nbins, range=range)
    count = count.astype(np.float64) * 0
    if exclude_same is not None:
        key = {"residue": system.atoms["residue"],
               "chain": system.residues["chain"][system.atoms["residue"]],
               "fragment": system.fragids}[exclude_same]  # fmt: skip
    volume = 0.0
    for frame, cell in zip(xyz, boxes, strict=True):
        i, j, d = pbc.capped_distances(frame[a], frame[b], float(range[1]), cell)
        if exclusion_block is not None:
            keep = (i // exclusion_block[0]) != (j // exclusion_block[1])
            d = d[keep]
        elif exclude_same is not None:
            d = d[key[a[i]] != key[b[j]]]
        count += np.histogram(d, bins=nbins, range=range)[0]
        if norm == "rdf":
            if cell is None:
                raise ValueError("norm='rdf' needs a periodic box")
            volume += abs(np.linalg.det(cell))
    nframes = len(xyz)
    scale = np.full(nbins, float(nframes))
    if norm in ("rdf", "density"):
        scale *= 4 / 3 * np.pi * np.diff(edges**3)
    if norm == "rdf":
        n = len(a) * len(b)
        if exclusion_block is not None:
            xa, xb = exclusion_block
            n -= xa * xb * (len(a) / xa)
        scale *= n / (volume / nframes)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, count / scale, edges, count


# ---------------------------------------------------------------------------
# residue contacts


def residue_contacts(system, positions=None, contacts="all", scheme: str = "closest-heavy",
                     ignore_nonprotein: bool = True, periodic: bool = True):  # fmt: skip
    """Residue-residue distances (Å) per frame, as mdtraj compute_contacts.

    ``contacts="all"``: pairs of residues in the same chain at least three
    apart (only residues with a CA atom when ``ignore_nonprotein``), or an
    (n, 2) array of residue indices.  ``scheme``: "ca" (CA-CA), "closest"
    (closest atoms) or "closest-heavy" (closest non-hydrogen atoms).
    Returns (distances of shape (nframes, npairs), residue pairs).
    """
    xyz, boxes = _frames(system, positions, None)
    s = system
    names = np.strings.lower(s.atoms["name"])
    res_of = s.atoms["residue"]
    nres = s.nresidues
    has_ca = np.zeros(nres, bool)
    has_ca[res_of[names == "ca"]] = True
    if isinstance(contacts, str):
        if contacts.lower() != "all":
            raise ValueError(f"({contacts}) is not a valid contacts specifier")
        chain = s.residues["chain"]
        ok = has_ca if ignore_nonprotein else np.ones(nres, bool)
        pairs = [(i, j) for i in np.flatnonzero(ok).tolist() for j in range(i + 3, nres)
                 if ok[j] and chain[i] == chain[j]]  # fmt: skip
        pairs = np.array(pairs, np.int64).reshape(-1, 2)
        if not len(pairs):
            raise ValueError("No acceptable residue pairs found")
    else:
        pairs = np.asarray(contacts, np.int64).reshape(-1, 2)
    scheme = scheme.lower()
    if scheme == "ca":
        ca = np.full(nres, -1, np.int64)
        count = np.bincount(res_of[names == "ca"], minlength=nres)
        if (count > 1).any():
            raise ValueError("More than 1 alpha carbon detected in a residue")
        ca[res_of[names == "ca"]] = np.flatnonzero(names == "ca")
        pairs = pairs[(ca[pairs[:, 0]] >= 0) & (ca[pairs[:, 1]] >= 0)]
        ai, aj = ca[pairs[:, 0]], ca[pairs[:, 1]]
        starts = np.arange(len(pairs))
    elif scheme in ("closest", "closest-heavy"):
        member = np.ones(s.natoms, bool) if scheme == "closest" else s.atoms["anum"] != 1
        order = np.flatnonzero(member)
        order = order[np.argsort(res_of[order], kind="stable")]
        start = np.searchsorted(res_of[order], np.arange(nres + 1))
        ai_l, aj_l, starts = [], [], np.empty(len(pairs), np.int64)
        total = 0
        for k, (r0, r1) in enumerate(pairs.tolist()):
            m0, m1 = order[start[r0] : start[r0 + 1]], order[start[r1] : start[r1 + 1]]
            starts[k] = total
            ai_l.append(np.repeat(m0, len(m1)))
            aj_l.append(np.tile(m1, len(m0)))
            total += len(m0) * len(m1)
        ai, aj = np.concatenate(ai_l), np.concatenate(aj_l)
    else:
        raise ValueError("scheme must be one of ca, closest, closest-heavy")
    out = np.empty((len(xyz), len(pairs)))
    for f, (frame, cell) in enumerate(zip(xyz, boxes, strict=True)):
        d = pbc.paired_distances(frame[ai], frame[aj], cell if periodic else None)
        out[f] = np.minimum.reduceat(d, starts) if len(starts) else d[:0]
    return out, pairs


# ---------------------------------------------------------------------------
# native contacts, contact frequencies, PCA, block averaging


def native_contacts(system, sel1, sel2, positions=None, reference=None, radius: float = 4.5,
                    method: str = "hard_cut", beta: float = 5.0, lambda_constant: float = 1.8,
                    periodic: bool = True) -> np.ndarray:  # fmt: skip
    """Fraction of native contacts Q in each frame (MDAnalysis Contacts).

    Native contacts are the ``sel1`` x ``sel2`` atom pairs within ``radius``
    Å in ``reference`` (a System with the same selections; default the
    system's own coordinates), with reference distances r0.  ``method``:
    "hard_cut" counts r <= r0, "radius_cut" counts r <= radius, "soft_cut"
    is Best, Hummer and Eaton's 1 / (1 + exp(beta (r - lambda_constant r0)))
    with beta in 1/Å.  With ``periodic``, distances use each frame's box (and
    the reference cell).
    """
    if method not in ("hard_cut", "soft_cut", "radius_cut"):
        raise ValueError("method must be 'hard_cut', 'soft_cut' or 'radius_cut'")
    a, b = _ids(system, sel1), _ids(system, sel2)
    ref = system if reference is None else reference
    ra, rb = (a, b) if reference is None else (_ids(ref, sel1), _ids(ref, sel2))
    if (len(ra), len(rb)) != (len(a), len(b)):
        raise ValueError("the reference selections have different sizes")
    rbox = ref.cell if (periodic and ref.cell.any()) else None
    d0 = pbc.distances(ref.positions[ra], ref.positions[rb], rbox)
    ci, cj = np.nonzero(d0 <= radius)
    if not len(ci):
        raise ValueError(f"no {sel1!r} - {sel2!r} pairs within {radius} A in the reference")
    r0 = d0[ci, cj]
    xyz, boxes = _frames(system, positions, system.cell if periodic else None)
    out = np.empty(len(xyz))
    for f, X in enumerate(xyz):
        r = pbc.paired_distances(X[a[ci]], X[b[cj]], boxes[f] if periodic else None)
        if method == "hard_cut":
            out[f] = (r <= r0).mean()
        elif method == "radius_cut":
            out[f] = (r <= radius).mean()
        else:
            out[f] = (1.0 / (1.0 + np.exp(beta * (r - lambda_constant * r0)))).sum() / len(r0)
    return out


def contact_frequency(system, sel1, sel2=None, positions=None, cutoff: float = 4.5,
                      level: str = "residue", periodic: bool = True):  # fmt: skip
    """How often each pair is in contact: (rows, cols, fraction of frames).

    A residue pair (``level="residue"``) is in contact in a frame when any of
    their atoms are within ``cutoff`` Å; ``level="atom"`` uses atom pairs.
    ``rows`` and ``cols`` are residue (or atom) indices of ``sel1`` and
    ``sel2``, and the matrix has one fraction per (row, col).  Without
    ``sel2`` the pairs are within ``sel1``, excluding a residue (atom) with
    itself.  With ``periodic``, distances use each frame's box.
    """
    if level not in ("residue", "atom"):
        raise ValueError("level must be 'residue' or 'atom'")
    a = _ids(system, sel1)
    b = a if sel2 is None else _ids(system, sel2)
    res = system.atoms["residue"]
    ka, kb = (res[a], res[b]) if level == "residue" else (a, b)
    rows, la = np.unique(ka, return_inverse=True)
    cols, lb = np.unique(kb, return_inverse=True)
    la, lb = la.reshape(-1), lb.reshape(-1)
    counts = np.zeros((len(rows), len(cols)))
    xyz, boxes = _frames(system, positions, system.cell if periodic else None)
    for f, X in enumerate(xyz):
        i, j, d = pbc.capped_distances(X[a], X[b], cutoff, boxes[f] if periodic else None)
        keep = d <= cutoff
        i, j = i[keep], j[keep]
        if sel2 is None:
            other = ka[i] != kb[j]
            i, j = i[other], j[other]
        hit = np.zeros(counts.shape, bool)
        hit[la[i], lb[j]] = True
        counts += hit
    return rows, cols, counts / len(xyz)


@dataclass
class PCA:
    """Principal components of atomic fluctuations (see ``pca``)."""

    atoms: np.ndarray
    mean: np.ndarray  # (natoms, 3), in the reference frame when aligned
    variance: np.ndarray  # (ncomponents,) Å^2, largest first
    components: np.ndarray  # (ncomponents, 3 natoms) unit vectors
    projections: np.ndarray  # (nframes, ncomponents): the frames along each component
    reference: np.ndarray | None  # coordinates every frame was fitted onto (aligned PCA)

    @property
    def cumulated_variance(self) -> np.ndarray:
        """Fraction of the total variance in the first 1, 2, ... components."""
        return np.cumsum(self.variance) / self.variance.sum()

    def transform(self, system, positions=None, n_components=None) -> np.ndarray:
        """Project frames of ``system`` onto the components (fitted like the analysis)."""
        xyz, _ = _frames(system, positions, None)
        X = _fit_frames(xyz[:, self.atoms], self.reference)
        k = len(self.variance) if n_components is None else n_components
        return (X - self.mean).reshape(len(X), -1) @ self.components[:k].T


def _fit_frames(X, reference):
    if reference is None:
        return X
    out = np.empty_like(X)
    for f, x in enumerate(X):
        rot, t = kabsch(x, reference)
        out[f] = x @ rot.T + t
    return out


def pca(system, positions=None, sel="name CA", align: bool = True,
        n_components=None) -> PCA:  # fmt: skip
    """Principal component analysis of the ``sel`` atoms over frames (MDAnalysis PCA).

    With ``align`` every frame is first superposed on the first frame (as
    MDAnalysis does); the covariance of the fitted coordinates is divided by
    nframes - 1.  Components come from a singular value decomposition of the
    centered frames, so at most min(nframes, 3 natoms) are returned (the rest
    have zero variance), each with its largest element positive.
    """
    ids = _ids(system, sel)
    xyz, _ = _frames(system, positions, None)
    if len(xyz) < 2:
        raise ValueError("PCA needs at least two frames")
    X = xyz[:, ids]
    reference = X[0].copy() if align else None
    X = _fit_frames(X, reference)
    mean = X.mean(axis=0)
    D = (X - mean).reshape(len(X), -1)
    _, sv, vt = np.linalg.svd(D, full_matrices=False)
    variance = sv * sv / (len(X) - 1)
    k = len(variance) if n_components is None else min(int(n_components), len(variance))
    comps = vt[:k]
    flip = np.sign(comps[np.arange(k), np.abs(comps).argmax(axis=1)])
    comps = comps * np.where(flip == 0, 1.0, flip)[:, None]
    return PCA(ids, mean, variance[:k], comps, D @ comps.T, reference)


@dataclass
class BlockAverage:
    """Standard error of the mean from blocks of increasing size (see ``block_average``)."""

    mean: float
    block_sizes: np.ndarray  # frames per block: 1, 2, 4, ...
    sem: np.ndarray  # standard error of the mean estimated with each block size
    sem_error: np.ndarray  # uncertainty of each estimate, sem / sqrt(2 (nblocks - 1))

    @property
    def estimate(self) -> float:
        """The plateau: the first block size whose SEM the next size no longer exceeds by
        more than its error bar (the largest block size if it keeps rising)."""
        for k in range(len(self.sem) - 1):
            if self.sem[k + 1] - self.sem[k] <= self.sem_error[k]:
                return float(self.sem[k])
        return float(self.sem[-1])

    @property
    def statistical_inefficiency(self) -> float:
        """(estimate / naive SEM)^2: frames per independent sample.

        A series that does not vary at all has no correlation to speak of,
        and would divide by zero: it counts as one frame per sample.
        """
        if not self.sem[0]:
            return 1.0
        return float((self.estimate / self.sem[0]) ** 2)


def settled(values, min_frames: int = 20) -> int:
    """The frame a time series settles at: where to start to keep the most signal.

    Every start is scored by how many independent samples it leaves --
    remaining frames over :attr:`BlockAverage.statistical_inefficiency` -- and
    the best is returned.  Discarding too little leaves the drift in; too
    much throws away sampling, and this trades the two off rather than
    guessing a percentage (Chodera 2016).  A series shorter than
    ``min_frames``, or one with no drift to speak of, settles at 0.
    """
    v = np.asarray(values, dtype=float).reshape(-1)
    n = len(v)
    if n < min_frames:
        return 0
    best, most = 0, -np.inf
    for start in range(0, n - min_frames + 1, max(1, n // 100)):
        tail = v[start:]
        g = max(block_average(tail).statistical_inefficiency, 1.0)
        independent = len(tail) / g
        if independent > most:
            best, most = start, independent
    return int(best)


def block_average(values, min_blocks: int = 4) -> BlockAverage:
    """Flyvbjerg-Petersen blocking of a time series (for example an RMSD or Q per frame).

    For blocks of 1, 2, 4, ... frames (at least ``min_blocks`` blocks; a
    remainder is dropped), the standard error of the mean is estimated from
    the spread of the block means.  It grows with the block size until blocks
    are longer than the correlation time, then levels off at the true error
    (``estimate``).
    """
    x = np.asarray(values, dtype=np.float64).ravel()
    if len(x) < 2 * min_blocks:
        raise ValueError(f"need at least {2 * min_blocks} values")
    sizes, sem, err = [], [], []
    size = 1
    while len(x) // size >= min_blocks:
        nb = len(x) // size
        means = x[: nb * size].reshape(nb, size).mean(axis=1)
        s = means.std(ddof=1) / math.sqrt(nb)
        sizes.append(size)
        sem.append(s)
        err.append(s / math.sqrt(2.0 * (nb - 1)))
        size *= 2
    return BlockAverage(float(x.mean()), np.array(sizes), np.array(sem), np.array(err))


#: 1 kcal/mol/Å² in mN/m.
MN_PER_M = 4184.0 / 6.02214076e23 * 1e20 * 1e3


def area_derivative(sim, epsilon: float = 1e-3, molecules: bool | None = None) -> float:
    """dU/dA (kcal/mol/Å²) at constant volume, for the state of ``sim`` now (an OpenMM
    Simulation or Context): how the potential energy changes as x and y stretch by
    sqrt(1 + epsilon) and z shrinks by 1 / (1 + epsilon), what is in the box moved
    with it.  Nothing is run; the state is put back as it was.

    Its average over a run is the tension across the xy plane, whatever the force
    field: a membrane's, or twice a liquid slab's, which has two faces, so
    gamma = <dU/dA> / 2 (times :data:`MN_PER_M` for mN/m).  It is the pressure
    tensor's Lz [Pzz - (Pxx + Pyy) / 2] by another road: the kinetic part of the
    tensor is the same along x, y and z and drops out, and what is left is the
    virial, which this is.  It needs saved frames rather than a pressure tensor,
    which OpenMM does not report; one frame's value swings by tens of mN/m, so
    the error of the mean goes as one over the square root of the frames.

    ``molecules``: move each molecule's centre of mass with the box and keep its
    shape (the molecular virial, as OpenMM's barostats scale), rather than every
    particle (the atomic virial).  The two give the same average, but a
    constrained bond pays no energy for being stretched, so with constraints only
    the molecular one is right: None chooses it when the system has constraints,
    and False with constraints is an error.  A molecule moved whole keeps its
    virtual sites on their parents; scaling particles moves them off, and they are
    put back.

    ``epsilon``: at 1e-3 the difference is well above rounding in single and mixed
    precision (about 0.05 mN/m a frame on a 10 nm Martini slab, against 0.3 at
    1e-4), and the energy is still linear in it (0.1 mN/m off at 3e-3, 1.4% at
    1e-2).
    """
    import openmm as mm
    import openmm.unit as u

    ctx = getattr(sim, "context", sim)
    system = ctx.getSystem()
    constrained = system.getNumConstraints()
    if molecules is None:
        molecules = constrained > 0
    elif not molecules and constrained:
        raise ValueError(f"the system has {constrained} constraints, which pay no energy "
                         "for being stretched: scale molecules (molecules=True)")  # fmt: skip
    st = ctx.getState(getPositions=True)
    pos = st.getPositions(asNumpy=True).value_in_unit(u.nanometer)
    box = np.array(st.getPeriodicBoxVectors().value_in_unit(u.nanometer))
    centre = pos
    if molecules:
        mass = np.array([system.getParticleMass(i).value_in_unit(u.dalton)
                         for i in range(system.getNumParticles())])  # fmt: skip
        centre = np.empty_like(pos)
        for group in ctx.getMolecules():
            group = np.asarray(group)
            m = mass[group] if mass[group].sum() > 0 else np.ones(len(group))
            centre[group] = (pos[group] * m[:, None]).sum(0) / m.sum()
    energy = []
    for sign in (1, -1):
        f = 1 + sign * epsilon
        scale = np.array([np.sqrt(f), np.sqrt(f), 1 / f])
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*(row * scale)) for row in box])
        ctx.setPositions(pos + centre * (scale - 1))
        if not molecules:
            ctx.computeVirtualSites()
        e = ctx.getState(getEnergy=True).getPotentialEnergy()
        energy.append(e.value_in_unit(u.kilocalorie_per_mole))
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*row) for row in box])
    ctx.setPositions(pos)
    area = float(np.linalg.norm(np.cross(box[0], box[1]))) * 100.0  # Å²
    return (energy[0] - energy[1]) / (2 * epsilon * area)


@dataclass(frozen=True, eq=False)
class Cluster:
    """Molecules that are together: which, where, and what shape they make.

    ``residues`` are the molecules (residue indices of the system) and ``atoms`` their
    beads, with ``xyz`` (Å) the beads' positions made whole, so that a cluster lying
    across the edge of the box is in one piece.  ``total`` is how many molecules of
    its kind the system has.  ``wraps`` says along which of the box's three vectors
    the cluster reaches round to its own image -- an oil layer that spans a membrane's
    box wraps x and y, a lens wraps nothing -- and so has no edge there; its ``xyz``
    is then one turn of it unrolled, and its shape that turn's."""

    residues: np.ndarray
    atoms: np.ndarray
    xyz: np.ndarray
    total: int
    wraps: np.ndarray = field(default_factory=lambda: np.zeros(3, bool))

    @property
    def size(self) -> int:
        """How many molecules."""
        return len(self.residues)

    @property
    def share(self) -> float:
        """Its molecules out of all of their kind: the largest cluster's is how far
        nucleation has gone."""
        return self.size / self.total

    @property
    def center(self) -> np.ndarray:
        return self.xyz.mean(0)

    @property
    def gyration(self) -> np.ndarray:
        """The gyration tensor's three eigenvalues (Å²), largest first."""
        d = self.xyz - self.center
        return np.linalg.eigvalsh(d.T @ d / len(d))[::-1].clip(min=0.0)

    @property
    def radii(self) -> np.ndarray:
        """Its extent along its three principal axes (Å), longest first: the root mean
        square distance of its beads from the centre, along each."""
        return np.sqrt(self.gyration)

    @property
    def radius_of_gyration(self) -> float:
        return float(np.sqrt(self.gyration.sum()))

    @property
    def anisotropy(self) -> float:
        """The relative shape anisotropy, kappa² = 1 - 3 (l1 l2 + l2 l3 + l3 l1) /
        (l1 + l2 + l3)² of the gyration tensor's eigenvalues: 0 for a ball, 1/4 for a
        flat disc, 1 for a line."""
        a, b, c = self.gyration
        return float(1 - 3 * (a * b + b * c + c * a) / (a + b + c) ** 2) if a > 0 else 0.0


class Clusters:
    """What :func:`clusters` finds: the clusters, largest first, and what is in none.

    It is a sequence -- ``found[0]`` is the largest cluster, ``found[1]`` the second,
    ``len(found)`` how many there are -- of :class:`Cluster`.  ``sizes`` and ``shares``
    are theirs in that order, ``unclustered`` the molecules (residue indices) that are
    in no cluster, and ``total`` all the molecules clustered."""

    def __init__(self, found, unclustered, total: int):
        self._found = tuple(found)
        self.unclustered = np.asarray(unclustered, np.int64)
        self.total = int(total)

    def __len__(self) -> int:
        return len(self._found)

    def __getitem__(self, k):
        return self._found[k]

    def __iter__(self):
        return iter(self._found)

    def __repr__(self) -> str:
        return (f"Clusters(sizes={self.sizes.tolist()}, unclustered={len(self.unclustered)}, "
                f"total={self.total})")  # fmt: skip

    @property
    def sizes(self) -> np.ndarray:
        """Molecules in each cluster, largest first."""
        return np.array([c.size for c in self._found], np.int64)

    @property
    def shares(self) -> np.ndarray:
        """Each cluster's molecules out of all of the kind."""
        return self.sizes / self.total if self.total else np.zeros(0)

    @property
    def clustered(self) -> int:
        """Molecules that are in some cluster."""
        return int(self.sizes.sum())

    @property
    def unclustered_share(self) -> float:
        """The molecules in no cluster out of all of the kind: what is still dissolved."""
        return len(self.unclustered) / self.total if self.total else 0.0

    def size(self, k: int) -> int:
        """Molecules in the k-th largest cluster, 0 where there are fewer clusters: a
        number to plot against time whatever a frame holds."""
        return self._found[k].size if 0 <= k < len(self._found) else 0

    def share(self, k: int = 0) -> float:
        """The k-th largest cluster's share of the kind, 0 where there is none; the
        largest's (k = 0) is how far nucleation has gone."""
        return self.size(k) / self.total if self.total else 0.0


def clusters(system, sel, positions=None, *, cutoff: float, minimum: int = 2, weights=None):
    """Every cluster of the molecules ``sel`` picks, largest first, and those in none:
    a :class:`Clusters` for a frame, a list of them for frames.

    Each molecule stands at the centre of its atoms in ``sel``, made whole across the
    box -- ``"resname TO and name GL1 GL2 GL3"`` is a Martini triolein's glycerol,
    ``"resname TG and name G"`` a GrimeMadsen triglyceride's, ``"resname TO"`` with
    ``weights="mass"`` a triolein's centre of mass -- and two molecules are together
    when those centres are within ``cutoff`` Å, across the box's edges too.
    ``weights``: as :func:`radius_of_gyration` takes them; None, the default, weighs
    the atoms alike.
    A cluster is everything joined that way that has ``minimum`` molecules at least;
    what is left is ``unclustered``.  ``total``, and so every share, counts the
    molecules ``sel`` picks.  ``sel`` is a selection, an AtomSel or atom indices, so
    a frame's own choice (the molecules between a membrane's leaflets, say) is a list
    of indices.  ``cutoff`` has no default: it is the model's.

    ``positions``: every frame of the system's trajectory when it was loaded with
    one, else its own positions; or a trajectory, a Frames block or an (nframes,
    natoms, 3) array, each frame with its box (the system's cell for an array); or
    one Frame, or one (natoms, 3) array.  One frame gives its Clusters, frames a list.

        s = boonza.load("solvated.dms", "trajectory.dcd")
        each = boonza.clusters(s, "resname TO and name GL1 GL2 GL3", cutoff=12.0)
        [c.share() for c in each]         # the largest cluster's share, frame by frame
        found = each[-1]
        found[0].size, found[0].anisotropy, found.sizes, len(found.unclustered)
    """
    ids = _ids(system, sel)
    w = _weights(system, ids, weights) if len(ids) else None

    def one_frame(xyz, cell):
        return _clusters(system, ids, xyz, cell, cutoff, minimum, w)

    return _each_frame(system, positions, one_frame)


def _each_frame(system, positions, one_frame):
    """``one_frame(xyz, cell)`` of every frame ``positions`` gives, as :func:`clusters` and
    :func:`leaflet_depth` read them: the system's trajectory, else its own positions, or a
    trajectory, Frames or an array (a list back), or one Frame or (natoms, 3) array (its
    result alone)."""
    if positions is None:
        positions = system.trajectory if system.trajectory is not None else system.positions
    if hasattr(positions, "chunks"):  # a trajectory, read a block at a time
        return [one_frame(f.positions, f.box) for block in positions.chunks() for f in block]
    one = hasattr(positions, "box") or np.ndim(getattr(positions, "positions", positions)) == 2
    xyz, boxes = _frames(system, positions, system.cell)
    found = [one_frame(x, b) for x, b in zip(xyz, boxes, strict=True)]
    return found[0] if one else found


def _centres(system, ids, xyz, cell, weights=None):
    """The molecules ``ids`` touch (residue indices), which of them each of ``ids`` is in,
    and the centre of each one's atoms in ``ids`` (weighed by ``weights``, alike when
    None) made whole across ``cell``; with the nearest-image displacement for ``cell``."""
    xyz = np.asarray(xyz, float)
    cell = np.zeros((3, 3)) if cell is None else np.asarray(cell, float)
    periodic = bool(cell.any())
    inverse = np.linalg.inv(cell) if periodic else None

    def nearest(d):  # a displacement, to the nearest image
        return d - np.round(d @ inverse) @ cell if periodic else d

    residue = np.asarray(system.atoms["residue"])
    which, index = np.unique(residue[ids], return_inverse=True)
    n = len(which)
    if n == 0:
        return which, index, np.zeros((0, 3)), nearest
    _, first = np.unique(index, return_index=True)
    w = np.ones(len(ids)) if weights is None else np.asarray(weights, float)
    anchor = xyz[ids[first]]
    d = nearest(xyz[ids] - anchor[index]) * w[:, None]
    mass = np.bincount(index, w, n)
    centre = (
        anchor + np.stack([np.bincount(index, d[:, k], n) for k in range(3)], 1) / mass[:, None]
    )
    return which, index, centre, nearest


def _clusters(system, ids, xyz, cell, cutoff: float, minimum: int, weights=None) -> Clusters:
    """:func:`clusters` of one frame: ``ids`` the atoms picked, ``cell`` its box or None,
    ``weights`` theirs (None: alike)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order, connected_components

    from .spatial import pairs_within

    xyz = np.asarray(xyz, float)
    cell = np.zeros((3, 3)) if cell is None else np.asarray(cell, float)
    which, _, centre, nearest = _centres(system, ids, xyz, cell, weights)
    n = len(which)
    if n == 0:
        return Clusters([], [], 0)
    periodic = bool(cell.any())
    inverse = np.linalg.inv(cell) if periodic else None
    residue = np.asarray(system.atoms["residue"])
    every, starts, counts = np.unique(residue, return_index=True, return_counts=True)
    where = np.searchsorted(every, which)
    starts, counts = starts[where], counts[where]  # each picked molecule's atoms

    i, j, _ = pairs_within(centre, cutoff, cell=cell if periodic else None)
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    _, labels = connected_components(graph, directed=False)
    found = []
    for label in np.flatnonzero(np.bincount(labels) >= max(int(minimum), 1)):
        members = np.flatnonzero(labels == label)
        order, before = breadth_first_order(graph, members[0], directed=False)
        whole = centre.copy()
        for k in order[1:].tolist():  # each centre from the one it was reached from
            whole[k] = whole[before[k]] + nearest(centre[k] - centre[before[k]])
        wraps = np.zeros(3, bool)
        if periodic:  # a pair the tree did not join, an image apart once made whole
            a, b = i[labels[i] == label], j[labels[i] == label]
            wraps = np.round((whole[b] - whole[a] - nearest(centre[b] - centre[a])) @ inverse)
            wraps = wraps.any(0)
        atoms = np.concatenate([np.arange(starts[k], starts[k] + counts[k]) for k in members])
        at = np.concatenate([np.repeat(whole[k][None], counts[k], 0) for k in members])
        own = np.concatenate([np.repeat(centre[k][None], counts[k], 0) for k in members])
        found.append(Cluster(which[members], atoms, at + nearest(xyz[atoms] - own), n, wraps))
    found.sort(key=lambda c: -c.size)
    taken = np.concatenate([c.residues for c in found]) if found else np.zeros(0, np.int64)
    return Clusters(found, np.setdiff1d(which, taken), n)


def leaflet_depth(system, sel, positions=None, *, upper, lower, reach: float = 20.0,
                  weights=None):  # fmt: skip
    """How deep each molecule ``sel`` picks sits in a membrane, frame by frame: 0 at
    the lower leaflet's surface, 1 at the upper one's, 0.5 halfway between them.

    Each molecule stands at the centre of its atoms in ``sel``, made whole across the
    box, as in :func:`clusters`.  ``upper`` and ``lower`` pick the atoms that mark
    the two surfaces -- a Martini phospholipid's phosphates, leaflet by leaflet:
    ``"chain UPPER and name PO4"`` -- and a surface's height at a molecule is the
    mean of its atoms within ``reach`` Å of it in the plane of the membrane (xy),
    across the box's edges, so a membrane that bends, or swells around a lens, is
    followed.  Below 0 or above 1 is beyond a surface, in the water; NaN where a
    surface has no atom within reach.

    One frame gives an array, a depth for each molecule in residue order; frames a
    (nframes, molecules) array.  ``positions`` and ``weights`` are as for
    :func:`clusters`.

        glycerol = s.select("resname TO and name GL1 GL2 GL3").ids
        depth = boonza.leaflet_depth(s, glycerol, frame, upper="chain UPPER and name PO4",
                                     lower="chain LOWER and name PO4")
        between = (depth > 0.3) & (depth < 0.7)   # nearer the middle than a surface
    """
    ids = _ids(system, sel)
    up, down = _ids(system, upper), _ids(system, lower)
    w = _weights(system, ids, weights) if len(ids) else None

    def one_frame(xyz, cell):
        return _leaflet_depth(system, ids, up, down, xyz, cell, reach, w)

    found = _each_frame(system, positions, one_frame)
    return np.array(found) if isinstance(found, list) else found


def _leaflet_depth(system, ids, up, down, xyz, cell, reach, weights):
    """:func:`leaflet_depth` of one frame."""
    from scipy.spatial import cKDTree

    xyz = np.asarray(xyz, float)
    cell = np.zeros((3, 3)) if cell is None else np.asarray(cell, float)
    _, _, centre, _ = _centres(system, ids, xyz, cell, weights)
    if not len(centre):
        return np.zeros(0)
    periodic = bool(cell.any())
    if periodic and np.abs(cell - np.diag(np.diag(cell))).max() > 1e-6:
        raise ValueError("leaflet_depth needs a rectangular box")
    side = np.diag(cell) if periodic else None

    def height(surface):  # the surface's mean z near each molecule, relative to it
        flat = xyz[surface, :2] % side[:2] if periodic else xyz[surface, :2]
        tree = cKDTree(flat, boxsize=side[:2] if periodic else None)
        near = tree.query_ball_point(centre[:, :2] % side[:2] if periodic else centre[:, :2],
                                     reach)  # fmt: skip
        i = np.repeat(np.arange(len(near)), [len(k) for k in near])
        dz = xyz[surface[np.concatenate(near).astype(int)], 2] - centre[i, 2]
        if periodic:
            dz -= side[2] * np.round(dz / side[2])
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.bincount(i, dz, len(centre)) / np.bincount(i, minlength=len(centre))

    top, bottom = height(up), height(down)
    with np.errstate(invalid="ignore", divide="ignore"):
        return -bottom / (top - bottom)
