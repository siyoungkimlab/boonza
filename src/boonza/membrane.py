"""Membranes, whatever they are made of: where lipids go, and how much room a protein takes.

Nothing here knows a force field.  A lipid is a template (its particles' names and
coordinates, the end of its tails at z = 0 and its head up); a leaflet is lattice
sites, the normal at each and the shares of its lipids; a protein is its particles'
coordinates.  What a model brings is its own -- the templates, its water and ions,
its topology and the lengths that are a particle's size -- and it is brought by
boonza.martini.membrane and boonza.grimemadsen, so the placement, the areas, the
shapes and what each shape is asked for are written once.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

ROTATIONS = 12  # turns tried for each lipid
CORE = 2.0  # Å from the membrane's midplane to the ends of the lipids
DISTANCE = 30.0  # Å kept between copies of a protein, unless told otherwise
FOOTPRINT = 2.6  # Å, the radius a bead covers when a protein's area is measured
LUMEN = 10.0  # Å of room the inner leaflet's heads must leave at a vesicle's centre
GOLDEN = np.pi * (3 - np.sqrt(5))  # the golden angle: points spread evenly by it
#: The grid (Å) of places tried for a lipid moved aside, and the least there is
#: between it and the lipid nearest it, axis to axis.
ASIDE = 1.5
APART = 4.0
SHAPES = ("bilayer", "trilayer", "vesicle", "tube")


def membrane(builders, shape: str, upper: dict, lower: dict | None, size, numbers: bool,
             between: dict | None, separation: float, radius: float, length: float,
             common: dict):  # fmt: skip
    """A model's membrane of ``shape`` (:data:`SHAPES`), from its ``builders``: its
    ``bilayer``, ``vesicle`` and ``tube`` by name.  What each shape takes is checked
    here, once for every model: ``size`` and ``numbers`` are a flat membrane's,
    ``between``/``separation`` a trilayer's, ``radius`` a vesicle's and a tube's and
    ``length`` a tube's, and so is ``spacing`` in ``common``, the rest of which goes to
    the builder as it is."""
    if shape not in SHAPES:
        raise ValueError(f"a membrane is one of {', '.join(SHAPES)}, not {shape!r}")
    flat = shape in ("bilayer", "trilayer")
    if numbers and not flat:
        raise ValueError(f"a {shape} is the size of its radius: its lipids are given as shares, "
                         "not numbers")  # fmt: skip
    if between and shape != "trilayer":
        raise ValueError("lipids between the leaflets make a trilayer: shape = 'trilayer'")
    if shape == "trilayer":
        if not between:
            raise ValueError("a trilayer has neutral lipids between its leaflets: "
                             "give them, e.g. TO (triolein)")  # fmt: skip
        common = {**common, "between": between, "separation": float(separation)}
    if common.get("spacing") is not None and flat:
        raise ValueError("'spacing' shares a vesicle's or a tube's lipids between its "
                         "leaflets: a flat membrane's are as many as its area holds")  # fmt: skip
    if common.get("bound") and not flat:
        raise ValueError(f"lipids bound to the protein are built into a flat membrane, not a "
                         f"{shape}")  # fmt: skip
    if flat:
        if numbers:  # the lipids are counted out, and the size follows from them
            common, size = {**common, "numbers": True}, None
        return builders["bilayer"](upper, lower or None, size=size, **common)
    if shape == "vesicle":
        return builders["vesicle"](upper, lower or None, radius=float(radius), **common)
    return builders["tube"](upper, lower or None, radius=float(radius), length=float(length),
                            **common)  # fmt: skip


def check_between(between: dict | None, separation: float) -> dict:
    """``between`` as a bilayer takes it, checked against the ``separation`` it fills."""
    between = between or {}
    if not between and separation:
        raise ValueError("'separation' is what 'between' fills: give both, or neither")
    if between and separation <= 0:
        raise ValueError("'between' fills the 'separation' between the leaflets: give it, in Å")
    return between


def between_layers(templates, between: dict, volume, lx, ly, mid, separation, core, gap):
    """Layers of the molecules that fill ``separation`` Å between two leaflets, as
    :func:`lay` takes leaflets: as many molecules as that volume holds, on lattices
    stacked through it, the layers pointing up and down in turn.  The model's: ``volume``
    gives a molecule's Å^3 from its template, ``core`` is :func:`lay`'s and ``gap`` is
    the room left between one layer and the next."""
    share = np.array([float(v) for v in between.values()])
    if (share < 0).any() or share.sum() <= 0:
        raise ValueError("'between' gives each molecule's share, e.g. {'TO': 1}")
    share = share / share.sum()
    each = float(share @ [volume(templates[n]) for n in between])
    tall = max(float(templates[n].xyz[:, 2].max()) for n in between)
    if separation < tall:
        raise ValueError(f"{separation / 10:.1f} nm between the leaflets is less than a "
                         f"molecule there is long ({tall / 10:.1f} nm): the leaflets need "
                         "that much between them at least")  # fmt: skip
    layers = max(1, round(separation / (tall + gap)))
    thick = separation / layers
    per_layer = lx * ly * thick / each
    nx = max(1, round(lx / np.sqrt(lx * ly / per_layer)))
    ny = max(1, round(per_layer / nx))
    gx, gy = lx / nx, ly / ny
    leaves = []
    for k in range(layers):
        up = k % 2 == 0
        low = mid - separation / 2 + k * thick + (thick - tall) / 2  # of the molecules
        z = low - core if up else low + tall + core
        sites = np.array([((i + 0.5 + 0.5 * (k % 2)) * gx, (j + 0.25 + 0.5 * (i % 2)) * gy, z)
                          for i in range(nx) for j in range(ny)])  # fmt: skip
        normal = np.tile([0.0, 0.0, 1.0 if up else -1.0], (len(sites), 1))
        leaves.append((sites, normal, between))
    return leaves


@dataclass
class Lipid:
    """A lipid's particles and a straight template of them, head up, from its topology."""

    name: str
    names: list
    xyz: np.ndarray  # Å, the deepest bead at z = 0, the head up
    charge: float
    bonds: list = field(default_factory=list)  # (i, j): bonds, constraints, site parents
    types: list = field(default_factory=list)  # each bead's type


def turn(n) -> np.ndarray:
    """The rotation taking z to the unit vector ``n`` by the shortest way."""
    z = np.array([0.0, 0.0, 1.0])
    v, cos = np.cross(z, n), float(z @ n)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if cos > 0 else np.diag([1.0, -1.0, -1.0])
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + cos)


def sphere_points(n: int) -> np.ndarray:
    """``n`` unit vectors spread evenly over a sphere, the first of one or two at +z."""
    if n <= 2:
        return np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])[:n]
    i = np.arange(n)
    z = 1 - (2 * i + 1) / n
    r = np.sqrt(1 - z**2)
    return np.column_stack([r * np.cos(i * GOLDEN), r * np.sin(i * GOLDEN), z])


def lay(templates, leaves, prot, cell, spacing, lipid_clash, rng, limits=None,
        aside: bool = False, *, core: float = CORE, rotations: int = ROTATIONS,
        grid: float = ASIDE, room_needed: float = APART) -> list:  # fmt: skip
    """The lipids of each leaflet, as (name, beads) lists.

    A leaflet is its lattice sites on the membrane's midsurface, the unit
    normal at each (toward the heads) and the shares of its lipids.  The
    sites are visited in a random order; each takes the lipid that is
    furthest behind its share, turned about its own axis the way, of 12 tried
    at random, that keeps it farthest from the lipids already around it and
    off the protein.  A site whose lipid would touch the protein however it
    is turned is left empty and counts for
    nothing, so the lipids that are placed keep the shares asked for however
    much of a leaflet the protein takes -- and a protein wider on one side of
    the membrane simply leaves that leaflet fewer lipids.  ``limits``: the most
    lipids each leaflet takes (None: as many as fit), the sites past that left
    empty wherever the random order happens to end.  ``aside`` (flat leaflets
    only): a leaflet short of its limit when its sites are used up gets the
    rest between them, each where there is most room.

    The lengths are a model's: ``core`` from the midsurface to a lipid's end,
    ``grid`` the places tried for a lipid moved aside and ``room_needed`` the least
    it is given, ``rotations`` the turns tried.  The defaults are a Martini bead's.
    """
    from .spatial import min_dist2, pairs_within

    box = np.diag(cell)
    every = np.vstack([sites for sites, _, _ in leaves])
    near = [[] for _ in every]
    i, j, _ = pairs_within(every, 2.1 * spacing, cell=cell)
    for a, b in zip(i.tolist(), j.tolist(), strict=True):
        near[a].append(b)
        near[b].append(a)
    occupied, leaflets, start = {}, [], 0
    for leaf, (sites, normals, fractions) in enumerate(leaves):
        limit = None if limits is None else limits[leaf]
        names = list(fractions)
        share = np.array([float(fractions[k]) for k in names])
        share = share / share.sum()
        count = np.zeros(len(names))
        placed = []

        def stand(k, at, others, share=share, count=count, names=names, normals=normals):
            """The lipid next in turn at ``at``, turned to clear ``others`` the most
            and the protein altogether; None when no turn of it does."""
            pick = int(np.argmax(share * (count.sum() + 1) - count))
            t = templates[names[pick]]
            up = (t.xyz + [0.0, 0.0, core]) @ turn(normals[k]).T
            axis = normals[k]
            best, best_d = None, -1.0
            for a in rng.uniform(0, 2 * np.pi, rotations):
                # Rodrigues: about the lipid's own axis, which is the normal here
                xyz = (up * np.cos(a) + np.cross(axis, up) * np.sin(a)
                       + np.outer(up @ axis, axis) * (1 - np.cos(a))) + at  # fmt: skip
                if prot is not None and (min_dist2(xyz, prot, lipid_clash, cell=cell)
                                         < lipid_clash**2).any():  # fmt: skip
                    continue  # a turn that touches the protein is not one to take
                if not len(others):
                    best = xyz
                    break
                d = xyz[:, None] - others[None]
                d -= np.round(d / box) * box
                closest = float(np.sqrt((d**2).sum(-1).min()))
                if closest > best_d:
                    best, best_d = xyz, closest
            if best is None:  # on the protein however it is turned
                return None
            count[pick] += 1
            return names[pick], best

        taken = []  # where the lipids stand, for the ones moved aside to keep off
        for k in rng.permutation(len(sites)).tolist():
            if limit is not None and len(placed) >= limit:
                break
            others = [occupied[q] for q in near[start + k] if q in occupied]
            others = np.vstack(others) if others else np.zeros((0, 3))
            lipid = stand(k, sites[k], others)
            if lipid is None:
                continue
            occupied[start + k] = lipid[1]
            placed.append(lipid)
            taken.append(sites[k])
        if aside and limit is not None and len(placed) < limit and len(sites):
            # The lipids the protein left no site: each goes where there is most room,
            # which is the ring around the protein that the lattice's sites, a lipid
            # apart, could not use.  Nothing that was placed is moved for them.
            gx, gy = (np.arange(0.5 * grid, box[d], grid) for d in (0, 1))
            spots = np.array([(x, y, sites[0][2]) for x in gx for y in gy])

            def reach(a, b):  # in the plane, through the box's edges
                d = a[:, None, :2] - b[None, :, :2]
                d -= np.round(d / box[:2]) * box[:2]
                return np.sqrt((d**2).sum(-1))

            room = reach(spots, np.array(taken)).min(1) if taken else np.full(len(spots), np.inf)
            while len(placed) < limit:
                k = int(np.argmax(room))
                if room[k] < room_needed:
                    break  # nowhere left that is not on another lipid
                around = [xyz for (_, xyz), at in zip(placed, taken, strict=True)
                          if reach(spots[k : k + 1], at[None])[0, 0] < 2.1 * spacing]  # fmt: skip
                lipid = stand(0, spots[k], np.vstack(around) if around else np.zeros((0, 3)))
                if lipid is None:
                    room[k] = -1.0  # on the protein: not a place
                    continue
                placed.append(lipid)
                taken.append(spots[k])
                room = np.minimum(room, reach(spots, spots[k : k + 1])[:, 0])
        leaflets.append(placed)
        start += len(sites)
    return leaflets


def footprint(local, lo: float, hi: float) -> float:
    """Å² a protein covers in the slab ``lo < z < hi`` of the membrane, seen along
    the normal: its beads there as discs, and what they enclose (a pore is the
    protein's, not room for a lipid).  ``local`` has z along the normal."""
    from collections import deque

    xy = local[(local[:, 2] > lo) & (local[:, 2] < hi)][:, :2]
    if not len(xy):
        return 0.0
    pad = int(np.ceil(FOOTPRINT)) + 2
    origin = np.floor(xy.min(0)) - pad
    shape = (np.ceil(xy.max(0)) - origin).astype(int) + pad + 1
    gx, gy = np.meshgrid(np.arange(shape[0]) + origin[0], np.arange(shape[1]) + origin[1],
                         indexing="ij")  # fmt: skip
    covered = np.zeros(shape, bool)
    for x, y in xy:
        covered |= (gx - x) ** 2 + (gy - y) ** 2 < FOOTPRINT**2
    outside = np.zeros(shape, bool)  # what the border reaches without crossing the protein
    outside[0, 0] = True
    todo = deque([(0, 0)])
    while todo:
        a, b = todo.popleft()
        for c, d in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
            if 0 <= c < shape[0] and 0 <= d < shape[1] and not covered[c, d] and not outside[c, d]:
                outside[c, d] = True
                todo.append((c, d))
    return float((~outside).sum())  # a 1 Å grid: cells are Å²


def apart(points, periods, need: float, copies: int, grow: str) -> None:
    """Refuse copies whose centers are closer than ``need``.  ``periods`` is the
    box's edge along each axis the membrane is continuous through, else 0: a
    copy meets the others' images there, and its own."""
    from .spatial import pairs_within

    shifts = np.array(list(np.ndindex(3, 3, 3)), float) - 1
    shifts = np.unique(shifts * np.asarray(periods, float), axis=0)
    images = np.vstack([np.asarray(points, float) + s for s in shifts])
    _, _, d2 = pairs_within(images, need - 1e-6)
    if len(d2):
        raise ValueError(f"{copies} cop{'y' if copies == 1 else 'ies'} of the protein would sit "
                         f"{np.sqrt(d2.min()) / 10:.1f} nm apart, center to center, where "
                         f"{need / 10:.1f} nm are needed (its width and the distance to keep): "
                         f"{grow}, or ask for fewer")  # fmt: skip


def areas(local, reach: float, lift: float = 0.0) -> list[float]:
    """The protein's footprint in each leaflet; ``lift``: how far each one's
    midsurface is from z = 0 (half of what lies between them)."""
    if local is None:
        return [0.0, 0.0]
    return [footprint(local, lift, lift + reach), footprint(local, -lift - reach, -lift)]
