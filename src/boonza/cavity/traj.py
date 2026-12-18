"""Sites through a coarse-grained trajectory, and the pockets they make up.

Per frame: the protein's beads (never the probe chain LIG, which
boonza.pockets.prepare.protein_ids leaves out), made whole and fitted on the
backbone (boonza's Glue; the first frame is the reference), and their sites
under the model's preset (presets.find; volume200 by default), each with the residues
lining it.  An all-atom run is fitted on its alpha carbons and every frame mapped onto
the model's beads (beads.bead_map), so its sites are found as the model's preset
finds them.

The sites of every frame are grouped into pockets in one of two ways.

centroid (the default, GROUPING): fpocket's consensus, as boonza pockets groups its
pockets.  The sites, best SiteScore first, each join the pocket whose mean centre is
within CUTOFF (8 A) of the site's centre, else start one; then each site moves to the
nearest pocket centre within CUTOFF until none moves.  A pocket is then a place.

A pocket is located by its centre -- the mean of the centres of all its sites, a
frame's second site as much as its first -- and shown by its medoid, the site nearest
that centre, rather than by its single best-scoring site, which in a run can sit beside
the pocket's usual place.  On the 40 Schrodinger apo trajectories (every frame, under
an earlier preset, the centre and medoid then of each frame's best site) this grouping
and representation found the ligand's site in the top 10 in 0.80-0.875 of cases,
against 0.70-0.725 by consensus and the best site (PPc; MxMD + SiteMap's sites,
scored the same way, 0.925): the residue consensus let a site merge with a
persistent neighbouring pocket, whose best site then lay off the ligand
(docs/guide/cavity_grouping.md).

consensus: pockets are not places but named by the residues that line them.  A
site's lining residues are those with a bead within that bead's radius + LINING of a
site point.  The sites of every frame, best SiteScore first, are grouped:

  1. each site joins the pocket whose core -- the residues lining at least half
     of that pocket's sites so far -- it is most similar to, by Jaccard
     similarity of residue sets, if that is at least ``similarity``; otherwise
     it starts a pocket
  2. reassign: each site moves to the pocket whose core it is now most similar
     to (if at least ``similarity``), the cores are recomputed, until no site
     moves -- so a site's pocket does not depend on the order of step 1
  3. merge: two pockets whose cores are at least ``similarity`` alike and that
     are present together in at most ``cooccur`` of the smaller one's frames
     are one pocket seen in different states, and become one; then step 2 again
  4. absorb: a fragment -- open in under FRAGMENT_OCC of frames, or of median
     volume under FRAGMENT_VOL -- joins the nearest other pocket whose sites
     come within FRAGMENT_GAP of its own (SiteMap's rule that small pieces may
     merge, across frames).  On the Schrodinger apo trajectories this cut the
     pockets per run by ~40% (Martini 2 26.5 -> 16.6, Martini 3 30.9 -> 18.1)
     with Top-k, MOc and fill unchanged within a case

Comparing with a pocket's core rather than with any one member keeps a chain of
slightly overlapping sites from growing into one pocket, and two pockets that
are open at the same time are never merged.  A pocket may hold two sites of one
frame (a pocket split for a moment); its occupancy counts frames.
"""

from __future__ import annotations

import time
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np

LINING = 3.0  # A beyond a bead's radius

#: A^3: a frame's site larger than this is dropped before grouping.  A site that
#: balloons for a frame (a cleft opening onto a neighbour, the grid filling a
#: groove) would otherwise set its pocket's p_max alone; without it the pocket keeps
#: its ordinary frames.  None or 0 keeps every site.
MAX_VOLUME = 2000.0
#: A^3: a pocket whose median site is larger than this goes after every other pocket,
#: under every ranking.  MAX_VOLUME cannot catch a pocket this large in every frame (a
#: groove or the gap between domains, lined by hundreds of residues), and p_max puts
#: such a pocket first.  It is kept, only ranked last.  None or 0 ranks by value alone.
MAX_MEDIAN_VOLUME = 1000.0
#: ways to rank pockets, each a key of Pocket.summary (higher first):
#: p_q90_open the 90th percentile over the frames it is open in (boonza pockets' quality),
#: p_max the best frame, p_mean_open the mean while open, p_mean_all the mean over every
#: frame (0 where absent: occupancy x p_mean_open), occ_x_pmax occupancy x the best
#: frame, p_q90 the 90th percentile over every frame (0 where absent), occupancy how often
#: it is open
RANKINGS = ("p_q90_open", "p_max", "p_mean_open", "p_mean_all", "occ_x_pmax", "p_q90",
            "occupancy")  # fmt: skip
#: the default, p_max: with volume200 a pocket's largest site.  On the Schrodinger set's 43
#: final apo runs (probes, every frame) it found the ligand's site in the top 10 in 0.86 /
#: 0.91 / 0.74 of cases (Martini 2 / 3 / SIRAH), p_q90_open 0.77 / 0.88 / 0.72; p_q90_open
#: puts it first more often (Martini 3: 0.535 against 0.512) (docs/guide/cavity_volume200.md)
RANK = "p_max"
GROUPINGS = ("centroid", "consensus")
GROUPING = "centroid"
#: how a pocket's one representative site is chosen -- the site fill, LVC and PVN are
#: measured on, written out as frame_<rank>_md<frame> and drawn as sites_<rank>:
#:   center   the site nearest the pocket's mean centre: the pocket as it usually is
#:   overlap  the site sharing the most volume with the pocket's other sites
#:   shape    the same, size-normalised: the site most alike the others in form
#:   largest  its best-scoring site (with volume200, its largest)
#: This is deliberately separate from the two other representatives in play: the rank
#: comes from a whole-pocket summary value (RANK, p_max) and the place from Pocket.centre,
#: which DCA and DCC measure from.  Measured on the Schrodinger 43 set (2,284 pockets that
#: hit, 2026-12-17), the best descriptor and the best locator are not the same site: mean
#: fill is overlap 0.356 > shape 0.343 > center 0.333 > largest 0.331, while Top-10 from a
#: site's own centre is 81.2 / 81.2 / 83.9 / 79.7 against 84.3 from Pocket.centre.  So the
#: representative describes and Pocket.centre locates; swapping either in for the other
#: loses.  overlap wins fill by taking a larger site (362 A^3 against center's 218, where
#: fill peaks near 300): it raises LVC 0.218 -> 0.284 and lowers PVN 0.612 -> 0.518.  Use
#: shape to keep LVC and PVN both rising, center to reproduce results from before 2026-12.
REPRESENTATIVES = ("center", "overlap", "shape", "largest")
REPRESENTATIVE = "overlap"
CUTOFF = 8.0  # A: a site joins a pocket whose centre is this close (centroid grouping)
SIMILARITY = 0.3  # Jaccard of lining residues to join a pocket
CORE = 0.5  # share of a pocket's sites a residue lines to be in its core
COOCCUR = 0.1  # pockets present together in at most this share of frames may merge
ROUNDS = 20  # reassignment rounds at most
#: a fragment -- open in under FRAGMENT_OCC of frames or of median volume under FRAGMENT_VOL
#: A^3 -- may join the nearest pocket whose sites come within FRAGMENT_GAP A of its own
FRAGMENT_OCC, FRAGMENT_VOL, FRAGMENT_GAP = 0.1, 40.0, 8.0


@dataclass
class FrameSite:
    frame: int
    rank: int  #: in its frame, by score
    score: float
    props: dict
    xyz: np.ndarray  #: site points, in the fitted frame
    residues: frozenset  #: residue indices of the system


@dataclass
class Pocket:
    sites: list = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)

    @property
    def core(self) -> frozenset:
        need = CORE * len(self.sites)
        return frozenset(r for r, c in self.counts.items() if c >= need)

    def add(self, s: FrameSite) -> None:
        self.sites.append(s)
        self.counts.update(s.residues)

    @property
    def frames(self) -> np.ndarray:
        return np.unique([s.frame for s in self.sites])

    @property
    def best(self) -> FrameSite:
        return max(self.sites, key=lambda s: s.score)

    @property
    def centre(self) -> np.ndarray:
        """The mean centre of all its sites, whatever frame each is from: where the pocket
        is (the centre the grouping ends on)."""
        return np.mean([s.xyz.mean(0) for s in self.sites], axis=0)

    @property
    def medoid(self) -> FrameSite:
        """Its site nearest its centre, of any frame: the pocket as it usually is."""
        c = self.centre
        return min(self.sites,
                   key=lambda s: (float(((s.xyz.mean(0) - c) ** 2).sum()), -s.score))  # fmt: skip

    def representative(self, kind: str = REPRESENTATIVE,
                       spacing: float | None = None) -> FrameSite:  # fmt: skip
        """Its one site under ``kind`` (REPRESENTATIVES), the site it is measured on.

        ``spacing``: the grid spacing, needed by ``overlap`` and ``shape`` and ignored by
        the others.  A pocket of one site is that site under every kind."""
        if kind not in REPRESENTATIVES:
            raise ValueError(f"representative {kind!r}: one of {', '.join(REPRESENTATIVES)}")
        if kind == "center":
            return self.medoid
        if kind == "largest":
            return self.best
        if len(self.sites) == 1:
            return self.sites[0]
        if not spacing:
            raise ValueError(f"representative {kind!r} needs the grid spacing")
        scores = overlaps(self.sites, float(spacing), normalise=kind == "shape")
        return max(zip(scores, self.sites, strict=True),
                   key=lambda t: (t[0], t[1].score))[1]  # fmt: skip

    def per_frame_best(self) -> dict:
        out = {}
        for s in self.sites:
            if s.frame not in out or s.score > out[s.frame].score:
                out[s.frame] = s
        return out

    def summary(self, n_frames: int) -> dict:
        """Occupancy, scores, volumes, and the RANKINGS values (p: the SiteScore as the
        probability it is a ligand site, 1 / (1 + exp(-score)), as its logistic fit means).
        Occupancy and the per-frame rankings take each frame's best site; the volumes are
        of all its sites."""
        best = self.per_frame_best()
        scores = np.array([s.score for s in best.values()])
        vols = np.array([s.props["n"] for s in self.sites])
        p = 1 / (1 + np.exp(-scores))
        every = np.zeros(n_frames)  # p per frame, 0 where the pocket is absent
        every[: len(p)] = np.sort(p)[::-1]
        occ = len(best) / n_frames
        return {"occupancy": occ, "frames": len(best),
                "best_score": float(scores.max()), "mean_score": float(scores.mean()),
                "p_max": float(p.max()), "p_mean_open": float(p.mean()),
                "p_mean_all": float(every.mean()), "occ_x_pmax": float(occ * p.max()),
                "p_q90": float(np.quantile(every, 0.9)),
                "p_q90_open": float(np.quantile(p, 0.9)),
                "median_volume": float(np.median(vols)), "max_volume": float(vols.max()),
                "best_frame": int(self.best.frame), "core_residues": len(self.core)}  # fmt: skip


def overlaps(sites: list[FrameSite], spacing: float, normalise: bool = False) -> np.ndarray:
    """Each site's mean overlap with the others, in voxels, or size-normalised.

    Every frame's sites lie on one grid in the fitted frame, so a site is a set of voxels
    and two sites from different frames compare directly, with no further fitting.  The
    raw mean |A n B| grows with |A|, so it prefers a larger site; ``normalise`` divides by
    sqrt(|A| |B|), the geometric mean of the two coverages |A n B| / |A| and |A n B| / |B|
    -- the same form as fill = sqrt(LVC x PVN), and blind to size."""
    keys: dict[tuple, int] = {}
    rows = []
    for s in sites:
        v = [tuple(x) for x in np.rint(np.asarray(s.xyz, float) / spacing).astype(np.int64)]
        for k in v:
            keys.setdefault(k, len(keys))
        rows.append(v)
    m = np.zeros((len(rows), len(keys)), bool)
    for i, v in enumerate(rows):
        m[i, [keys[k] for k in v]] = True
    shared = (m.astype(np.int32) @ m.astype(np.int32).T).astype(float)  # |A n B|
    size = np.diag(shared).copy()
    if normalise:
        den = np.sqrt(np.outer(size, size))
        shared = np.where(den > 0, shared / np.maximum(den, 1e-9), 0.0)
    np.fill_diagonal(shared, 0.0)  # a site does not count towards its own score
    return shared.sum(1) / max(len(rows) - 1, 1)


def _jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if a or b else 0.0


def _pockets(groups) -> list[Pocket]:
    out = []
    for g in groups:
        if g:
            p = Pocket()
            for s in g:
                p.add(s)
            out.append(p)
    return out


def _reassign(pockets: list[Pocket], similarity: float) -> list[Pocket]:
    for _ in range(ROUNDS):
        cores = [p.core for p in pockets]
        groups, moved = [[] for _ in pockets], 0
        for k, p in enumerate(pockets):
            for s in p.sites:
                sims = [_jaccard(s.residues, c) for c in cores]
                j = int(np.argmax(sims))
                to = j if sims[j] >= similarity and sims[j] > sims[k] else k
                moved += to != k
                groups[to].append(s)
        pockets = _pockets(groups)
        if not moved:
            break
    return pockets


def _cooccur(a: Pocket, b: Pocket) -> float:
    fa, fb = set(a.frames.tolist()), set(b.frames.tolist())
    return len(fa & fb) / min(len(fa), len(fb))


def _gap(a: Pocket, b: Pocket) -> float:
    """The closest approach of two pockets' sites: within a frame both are open in if
    there is one, else between their sites of any frames."""
    from ..spatial import min_dist2

    fa, fb = a.per_frame_best(), b.per_frame_best()
    both = set(fa) & set(fb)
    pairs = [(fa[f].xyz, fb[f].xyz) for f in both] or [
        (np.vstack([s.xyz for s in a.sites]), np.vstack([s.xyz for s in b.sites]))
    ]
    return float(np.sqrt(min(min_dist2(x, y, FRAGMENT_GAP).min() for x, y in pairs)))


def _absorb(pockets: list[Pocket], n_frames: int) -> list[Pocket]:
    """Fragments join their nearest non-fragment pocket within FRAGMENT_GAP, smallest first."""

    def small(p):
        s = p.summary(n_frames)
        return s["occupancy"] < FRAGMENT_OCC or s["median_volume"] < FRAGMENT_VOL

    keep = [p for p in pockets if not small(p)]
    frags = sorted((p for p in pockets if small(p)), key=lambda p: len(p.sites))
    for f in frags:
        gaps = [_gap(f, k) for k in keep]
        j = int(np.argmin(gaps)) if gaps else -1
        if j >= 0 and gaps[j] <= FRAGMENT_GAP:
            for s in f.sites:
                keep[j].add(s)
        else:
            keep.append(f)
    return keep


def consensus(sites: list[FrameSite], similarity: float = SIMILARITY,
              cooccur: float = COOCCUR, absorb: bool = True) -> list[Pocket]:  # fmt: skip
    """Pockets of the frame sites (module docstring); ``absorb``: then let fragments join
    a neighbouring pocket (_absorb)."""
    if not sites:  # no frame has a site: no pockets
        return []
    pockets: list[Pocket] = []
    for s in sorted(sites, key=lambda s: -s.score):
        sims = [_jaccard(s.residues, p.core) for p in pockets]
        k = int(np.argmax(sims)) if sims else -1
        if k >= 0 and sims[k] >= similarity:
            pockets[k].add(s)
        else:
            pockets.append(Pocket())
            pockets[-1].add(s)
    pockets = _reassign(pockets, similarity)
    while True:
        cores = [p.core for p in pockets]
        best = None
        for a in range(len(pockets)):
            for b in range(a + 1, len(pockets)):
                sim = _jaccard(cores[a], cores[b])
                if (sim >= similarity and (best is None or sim > best[0])
                        and _cooccur(pockets[a], pockets[b]) <= cooccur):  # fmt: skip
                    best = (sim, a, b)
        if best is None:
            if absorb:
                pockets = _absorb(pockets, max(s.frame for s in sites) + 1)
            return pockets
        _, a, b = best
        merged = pockets[a].sites + pockets[b].sites
        pockets = _reassign(_pockets([merged] + [p.sites for k, p in enumerate(pockets)
                                                 if k not in (a, b)]), similarity)  # fmt: skip


def centroid_groups(sites: list[FrameSite], cutoff: float = CUTOFF) -> list[Pocket]:
    """Pockets of the frame sites by their centres (module docstring, centroid)."""
    if not sites:
        return []
    order = sorted(sites, key=lambda s: -s.score)
    xyz = np.array([s.xyz.mean(0) for s in order])
    label = np.empty(len(order), int)
    sums, counts = [], []
    for i, x in enumerate(xyz):
        if sums:
            dist = np.sqrt(((np.array(sums) / np.array(counts)[:, None] - x) ** 2).sum(1))
            j = int(np.argmin(dist))
            if dist[j] <= cutoff:
                label[i] = j
                sums[j] = sums[j] + x
                counts[j] += 1
                continue
        label[i] = len(sums)
        sums.append(x.copy())
        counts.append(1)
    for _ in range(ROUNDS):  # each site to its nearest centre within the cutoff
        centres = np.array([xyz[label == k].mean(0) if (label == k).any() else np.full(3, 1e9)
                            for k in range(len(sums))])  # fmt: skip
        dist = np.sqrt(((xyz[:, None] - centres[None]) ** 2).sum(-1))
        near = dist.argmin(1)
        moved = np.where(dist[np.arange(len(xyz)), near] <= cutoff, near, label)
        if (moved == label).all():
            break
        label = moved
    return _pockets([[order[i] for i in np.flatnonzero(label == k)] for k in np.unique(label)])


def ranked(pockets: list[Pocket], summaries: dict, by: str,
           max_median_volume: float | None = MAX_MEDIAN_VOLUME) -> list[Pocket]:  # fmt: skip
    """``pockets`` by the summary value ``by`` (higher first, ties to the better best
    site), those of median volume over ``max_median_volume`` A^3 after all the rest
    (MAX_MEDIAN_VOLUME).  ``summaries``: Pocket.summary of each, by id."""

    def key(p):
        s = summaries[id(p)]
        return (bool(max_median_volume) and s["median_volume"] > max_median_volume,
                -s[by], -p.best.score)  # fmt: skip

    return sorted(pockets, key=key)


def group(sites: list[FrameSite], grouping: str = GROUPING, cutoff: float = CUTOFF,
          similarity: float = SIMILARITY, cooccur: float = COOCCUR,
          absorb: bool = True, max_volume: float | None = MAX_VOLUME) -> list[Pocket]:  # fmt: skip
    """The pockets of the frame sites under ``grouping`` (module docstring), the sites
    over ``max_volume`` A^3 left out (MAX_VOLUME)."""
    if max_volume:
        sites = [s for s in sites if s.props["n"] <= max_volume]
    if grouping == "centroid":
        return centroid_groups(sites, cutoff)
    if grouping == "consensus":
        return consensus(sites, similarity, cooccur, absorb=absorb)
    raise ValueError(f"grouping {grouping!r}: one of {', '.join(GROUPINGS)}")


def all_atom(system, ids) -> bool:
    """Whether the protein ``ids`` of ``system`` are atoms rather than beads."""
    names = np.asarray(system.atoms["name"])[ids]
    return bool((names == "CA").any()) and not np.isin(names, ["BB", "GC"]).any()


def load_run(workdir=None, system=None, trajectory=None, selection: str | None = None,
             frames: slice = slice(None), probes: bool = False):  # fmt: skip
    """``(system, ids, coords, fit_rmsd)``: the protein beads ``ids`` of a run, every frame
    made whole and fitted on the backbone beads (BB, or SIRAH's GC) onto the first, and
    each frame's backbone RMSD from the first after the fit (A).  An all-atom run's
    ``ids`` are its protein's atoms, fitted on the alpha carbons (:func:`all_atom`;
    the caller maps them onto beads, beads.bead_map).

    ``probes``: also ``(probe_ids, probe_coords)`` at the end -- the probe chain's beads,
    each probe made whole, in the same fitted frames.  Only for showing them: site
    finding never uses probes."""
    from pathlib import Path

    from ..glue import Glue
    from ..io import load
    from ..pockets.prepare import probe_ids, protein_ids
    from ..trajectory import open_trajectory

    if workdir is not None:
        system = load(str(Path(workdir) / "solvated.dms"))
        trajectory = Path(workdir) / "trajectory.dcd"
    traj = open_trajectory(str(trajectory), system)[frames]
    ids = protein_ids(system, selection)
    names = np.asarray(system.atoms["name"])
    fit = ids[np.isin(names[ids], ["BB", "GC"])]
    if not len(fit):  # an all-atom run, fitted on its alpha carbons
        fit = ids[names[ids] == "CA"]
    pids = probe_ids(system) if probes else np.zeros(0, int)
    whole = np.r_[ids, pids] if system.nbonds else None
    glue = Glue(system, glue=[ids], center=ids, fit=fit, whole=whole)
    coords, pcoords = [], []
    for block in glue.frames(traj):
        for k in range(len(block)):
            coords.append(np.asarray(block.positions[k][ids], np.float32))
            pcoords.append(np.asarray(block.positions[k][pids], np.float32))
    coords = np.stack(coords)
    where = np.searchsorted(ids, fit)
    rmsd = np.sqrt(((coords[:, where] - coords[0, where]) ** 2).sum(-1).mean(1))
    if probes:
        return system, ids, coords, rmsd, pids, np.stack(pcoords)
    return system, ids, coords, rmsd


_W: dict = {}


def _init(beads, residue, name=None):
    _W["beads"], _W["residue"], _W["preset"] = beads, residue, name


def _frame(job):
    from dataclasses import replace

    from ..spatial import min_dist2
    from .presets import find

    k, xyz = job
    beads = replace(_W["beads"], xyz=np.asarray(xyz, float))
    out, times = [], {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found, _ = find(beads, name=_W["preset"], times=times)
    t0 = time.perf_counter()
    for rank, (score, s) in enumerate(found, 1):
        reach = beads.radius + LINING
        d2 = min_dist2(beads.xyz, s.xyz, float(reach.max())).astype(float)
        lining = frozenset(np.unique(_W["residue"][d2 <= reach**2]).tolist())
        out.append(FrameSite(k, rank, score, s.props, s.xyz.astype(np.float32), lining))
    times["lining"] = time.perf_counter() - t0
    return out, times


def frame_sites(system, ids, coords, model: str, jobs: int = 4, progress: bool = True,
                preset: str | None = None,
                timing: dict | None = None) -> list[FrameSite]:  # fmt: skip
    """The sites of every frame under ``model``'s preset (of presets ``preset``, by default
    presets.DEFAULT's: see presets.path), with their lining residues; ``progress`` reports
    frames done, the rate and the time left about every 10%.  ``timing``: gets the
    workers' seconds in each part of a frame summed over frames (grid, sites, lining), the
    grid points per frame and the wall time."""
    from .presets import DEFAULT

    preset = preset or DEFAULT
    import sys

    from .beads import from_system

    beads = from_system(system, model, ids)
    residue = np.asarray(system.atoms["residue"])[ids]
    out, t0, step = [], time.time(), max(1, len(coords) // 10)
    with ProcessPoolExecutor(jobs, initializer=_init, initargs=(beads, residue, preset)) as pool:
        summed = dict.fromkeys(("grid", "sites", "lining", "points"), 0.0)
        for k, (found, times) in enumerate(pool.map(_frame, enumerate(coords), chunksize=4), 1):
            out.extend(found)
            for key, v in times.items():
                summed[key] += v
            if progress and (k % step == 0 or k == len(coords)):
                rate = k / (time.time() - t0)
                print(f"  {k}/{len(coords)} frames, {rate:.1f} frames/s, "
                      f"~{(len(coords) - k) / rate / 60:.1f} min left", file=sys.stderr,
                      flush=True)  # fmt: skip
    if timing is not None:
        n = max(len(coords), 1)
        cpu = {f"{key}_cpu": summed[key] for key in ("grid", "sites", "lining")}
        timing.update(workers=jobs, wall=time.time() - t0, frames=len(coords),
                      grid_points_per_frame=summed["points"] / n, **cpu)  # fmt: skip
    return out
