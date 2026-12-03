"""Density maps for the view: a grid of numbers, drawn as the surface where it crosses a level.

``boonza sites`` writes one (``density.dx``: how often a ligand's centre is at each
point, against what bulk explains), as do mdpocket, APBS and VMD's volmap; cryo-EM
and crystallography keep theirs as MRC/CCP4, quantum chemistry as a Gaussian cube.
The page is sent the grid itself and finds the surface there, so the level follows a slider
without a round trip.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: the files read as a map rather than a structure
MAP_SUFFIXES = (".dx", ".mrc", ".map", ".ccp4", ".cube", ".cub", ".mtz")

#: what an MRC/CCP4 file is called
MRC_SUFFIXES = (".mrc", ".map", ".ccp4")

#: grid points above which a binary map is averaged in blocks before it is drawn:
#: the page finds the surface over the whole grid each time the level moves
DRAWN_POINTS = 17_000_000  # a box of 256 a side is drawn whole

#: the part of a reconstruction's points its first level leaves above it
TOP = 0.01

BOHR = 0.529177210903  # A

#: grid points above which a map is refused: the page holds it whole, as float32
MAX_POINTS = 64_000_000


def _suffix(path) -> str:
    """The suffix that says what a file is: the one before ``.gz`` on a gzipped file."""
    path = Path(path)
    if path.suffix.lower() == ".gz":
        path = path.with_suffix("")
    return path.suffix.lower()


def is_map(path) -> bool:
    return _suffix(path) in MAP_SUFFIXES


def _read(path) -> bytes:
    if Path(path).suffix.lower() == ".gz":
        import gzip

        with gzip.open(path, "rb") as f:
            return f.read()
    return Path(path).read_bytes()


@dataclass
class Map:
    """A grid: ``values[i, j, k]`` at ``origin + i delta[0] + j delta[1] + k delta[2]`` (A)."""

    name: str
    values: np.ndarray  # (nx, ny, nz) float32
    origin: np.ndarray  # (3,)
    delta: np.ndarray  # (3, 3): the step along each grid axis
    path: str = ""
    closed: bool = False
    start: float | None = None  # the level to draw it at first, where its maker knows one
    of: int | None = None  # the model it belongs to (a Binding Sites result): shown with it
    unit: str = ""  # what its values are in, where that is known ("σ": an MTZ's maps)
    look: dict | None = None  # how the page draws it first (style, colour), where that is known

    def level(self) -> float:
        """A level worth starting at: three standard deviations over the mean, which
        on a map that is mostly bulk leaves the few places that stand out.  Kept
        inside the map's range, so there is always something to see."""
        v = self.values[np.isfinite(self.values)]
        if not v.size:
            return 0.0
        lo, hi = float(v.min()), float(v.max())
        level = float(v.mean() + 3 * v.std()) if self.start is None else float(self.start)
        if not lo < level < hi:
            level = lo + 0.5 * (hi - lo)
        return level

    def info(self) -> dict:
        v = self.values[np.isfinite(self.values)]
        lo, hi = (float(v.min()), float(v.max())) if v.size else (0.0, 0.0)
        return {"name": self.name, "path": self.path, "closed": self.closed, "of": self.of,
                "unit": self.unit, "look": self.look,
                "counts": list(self.values.shape), "origin": self.origin.tolist(),
                "delta": self.delta.tolist(), "min": lo, "max": hi,
                "mean": float(v.mean()) if v.size else 0.0,
                "sigma": float(v.std()) if v.size else 0.0, "level": self.level()}  # fmt: skip

    def close(self) -> None:
        """Closed: its place in the list stays (the page keys maps by it), its grid goes."""
        self.closed = True
        self.values = self.values[:0, :0, :0]

    def data(self) -> bytes:
        """The values as little-endian float32, the last grid axis fastest (as in the file)."""
        return np.ascontiguousarray(self.values, dtype="<f4").tobytes()


def load_dx(path) -> Map:
    """An OpenDX scalar field on a regular grid, as APBS, VMD, mdpocket and
    ``boonza sites`` write it (text; the last axis runs fastest)."""
    path = Path(path)
    counts, origin, delta, expected = None, None, [], None
    numbers: list[str] = []
    for line in _read(path).decode("utf-8", errors="replace").splitlines():
        w = line.split()
        if not w or w[0].startswith("#"):
            continue
        if expected is not None:  # the data, until what follows it
            if w[0] in ("attribute", "object", "component"):
                break
            numbers += w
        elif w[0] == "object" and "gridpositions" in w and "counts" in w:
            counts = tuple(int(x) for x in w[w.index("counts") + 1 :][:3])
        elif w[0] == "origin":
            origin = np.array(w[1:4], float)
        elif w[0] == "delta":
            delta.append(np.array(w[1:4], float))
        elif w[0] == "object" and "array" in w and "data" in w and "follows" in w:
            if "binary" in w:
                raise ValueError(f"{path.name}: a binary .dx; write it as text")
            expected = int(w[w.index("items") + 1]) if "items" in w else -1
    if counts is None or len(counts) != 3 or origin is None or len(delta) != 3:
        raise ValueError(f"{path.name}: not a .dx map (no grid of three axes with an origin)")
    n = int(np.prod(counts))
    if n > MAX_POINTS:
        raise ValueError(f"{path.name}: {n} grid points; the view takes up to {MAX_POINTS}")
    if len(numbers) < n:
        raise ValueError(f"{path.name}: {len(numbers)} values for a grid of "
                         f"{counts[0]} x {counts[1]} x {counts[2]}")  # fmt: skip
    values = np.array(numbers[:n], dtype=np.float32).reshape(counts)
    return Map(path.name, values, origin, np.array(delta), path=str(path.resolve()))


#: MRC modes: the number each value is kept as
_MRC_MODES = {0: "i1", 1: "i2", 2: "f4", 6: "u2", 12: "f2"}


def _cell_vectors(lengths, angles) -> np.ndarray:
    """The three cell vectors (rows) of a cell given as lengths and angles in degrees:
    a along x, b in the xy plane."""
    a, b, c = lengths
    al, be, ga = np.radians(angles)
    cx = c * np.cos(be)
    cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    cz = np.sqrt(max(c * c - cx * cx - cy * cy, 0.0))
    return np.array([[a, 0, 0], [b * np.cos(ga), b * np.sin(ga), 0], [cx, cy, cz]])


def _binned(values, origin, delta, limit=DRAWN_POINTS):
    """A grid of more than ``limit`` points averaged in blocks of f x f x f, for the
    smallest f that brings it under: the same map at a coarser step, its first point
    moved to the middle of the first block."""
    f = 1
    while np.prod([n // f for n in values.shape]) > limit:
        f += 1
    if f == 1:
        return values, origin, delta
    n = [m // f for m in values.shape]
    v = values[: n[0] * f, : n[1] * f, : n[2] * f]
    v = v.reshape(n[0], f, n[1], f, n[2], f).mean(axis=(1, 3, 5), dtype=np.float32)
    return v, origin + 0.5 * (f - 1) * delta.sum(axis=0), delta * f


def load_mrc(path) -> Map:
    """An MRC or CCP4 map (MRC2014; ``.mrc``, ``.map``, ``.ccp4``, gzipped or not):
    cryo-EM reconstructions and crystallographic maps.  The grid is put in the order
    of the cell's axes whatever order the file keeps it in, and stands where the
    file's origin says (else where its start indices do)."""
    path = Path(path)
    raw = _read(path)
    if len(raw) < 1024:
        raise ValueError(f"{path.name}: too short for an MRC map")
    # the byte order is the machine stamp's, else whichever makes the header sane
    orders = [">", "<"] if raw[212] == 0x11 else ["<", ">"]
    for order in orders:
        head = np.frombuffer(raw, f"{order}i4", 56)
        mode, shape = int(head[3]), [int(x) for x in head[:3]]
        if mode in (3, 4) or (mode in _MRC_MODES and all(0 < x < 100_000 for x in shape)):
            break
    else:
        raise ValueError(f"{path.name}: not an MRC map")
    if mode not in _MRC_MODES:
        raise ValueError(f"{path.name}: an MRC map of complex numbers (mode {mode}), not a density")
    reals = np.frombuffer(raw, f"{order}f4", 56)
    nc, nr, ns = shape
    n = nc * nr * ns
    if n > 8 * MAX_POINTS:
        raise ValueError(f"{path.name}: {n} grid points; the view takes up to {8 * MAX_POINTS}")
    # which cell axis the columns, the rows and the sections run along
    order_of = [int(x) for x in head[16:19]]
    if sorted(order_of) != [1, 2, 3]:
        order_of = [1, 2, 3]
    kind = np.dtype(order + _MRC_MODES[mode])
    start = 1024 + max(int(head[23]), 0)
    if len(raw) < start + n * kind.itemsize:
        raise ValueError(f"{path.name}: {(len(raw) - start) // kind.itemsize} values for a grid of "
                         f"{nc} x {nr} x {ns}")  # fmt: skip
    values = np.frombuffer(raw, kind, n, start).reshape(ns, nr, nc)
    # the file's axes are (sections, rows, columns): x, y, z are found among them
    held = [order_of[2], order_of[1], order_of[0]]
    values = values.transpose([held.index(1), held.index(2), held.index(3)]).astype(np.float32)
    sampling = [int(x) for x in head[7:10]]
    lengths, angles = reals[10:13].astype(float), reals[13:16].astype(float)
    if min(sampling) > 0 and min(lengths) > 0:
        if not all(0 < x < 180 for x in angles):
            angles = np.array([90.0, 90.0, 90.0])
        delta = _cell_vectors(lengths, angles) / np.array(sampling, float)[:, None]
    else:
        delta = np.eye(3)  # no cell written: a step of 1 A
    origin = reals[49:52].astype(float)
    if not np.isfinite(origin).all() or not origin.any():
        first = np.zeros(3)
        first[[x - 1 for x in order_of]] = head[4:7]  # the start index along x, y, z
        origin = first @ delta
    values, origin, delta = _binned(values, origin, delta)
    # where to draw it first.  A crystal's map (it has a space group) is looked at as a
    # mesh one standard deviation up.  A reconstruction is mostly the noise around the
    # particle, which a deviation counts and the particle does not stand out of by a
    # fixed number of; what does is that the particle is a small part of the box: the
    # level the highest hundredth of the points are over
    finite = values[np.isfinite(values)]
    if int(head[22]) > 1 and finite.size:
        start = float(finite.mean() + finite.std())
        look = {"style": "mesh", "colorBy": "one", "color": "#4f9dff"}
    else:
        start = float(np.quantile(finite, 1 - TOP)) if finite.size else None
        look = {"colorBy": "one"}
    return Map(path.name, values, origin, delta, path=str(path.resolve()), start=start, look=look)


def load_cube(path) -> Map:
    """A Gaussian cube file (``.cube``, ``.cub``): an electron density, an
    electrostatic potential or an orbital on a grid (the first, where it holds
    several).  Its lengths are in bohr unless the counts are negative."""
    path = Path(path)
    lines = _read(path).decode("utf-8", errors="replace").splitlines()
    try:
        w = lines[2].split()
        natoms, origin = int(w[0]), np.array(w[1:4], float)
        per = int(w[4]) if len(w) > 4 else 1
        counts, delta = [], []
        for line in lines[3:6]:
            w = line.split()
            counts.append(int(w[0]))
            delta.append(np.array(w[1:4], float))
    except (IndexError, ValueError):
        raise ValueError(f"{path.name}: not a cube file") from None
    scale = np.array([BOHR if c > 0 else 1.0 for c in counts])
    counts = [abs(c) for c in counts]
    n = int(np.prod(counts))
    if n > MAX_POINTS:
        raise ValueError(f"{path.name}: {n} grid points; the view takes up to {MAX_POINTS}")
    numbers = " ".join(lines[6 + abs(natoms) :]).split()
    if natoms < 0:  # orbitals: how many, and which, come first
        per = int(numbers[0])
        numbers = numbers[1 + per :]
    per = max(per, 1)
    if len(numbers) < n * per:
        raise ValueError(f"{path.name}: {len(numbers) // per} values for a grid of "
                         f"{counts[0]} x {counts[1]} x {counts[2]}")  # fmt: skip
    values = np.array(numbers[: n * per], dtype=np.float32).reshape(*counts, per)[..., 0]
    delta = np.array(delta) * scale[:, None]
    return Map(path.name, values, origin * (BOHR if scale[0] != 1.0 else 1.0), delta,
               path=str(path.resolve()))  # fmt: skip


def load_map(path) -> Map:
    path = Path(path)
    kind = _suffix(path)
    if kind == ".dx":
        return load_dx(path)
    if kind in MRC_SUFFIXES:
        return load_mrc(path)
    if kind in (".cube", ".cub"):
        return load_cube(path)
    if kind == ".mtz":
        return load_maps(path)[0]
    raise ValueError(f"{path.name}: not a map the view reads ({', '.join(MAP_SUFFIXES)})")


def load_maps(path, around=None) -> list[Map]:
    """The maps of a file: one, but for an MTZ, which makes its own from reflections
    (the 2mFo-DFc and the difference map) and keeps them around the points ``around``
    -- the atoms looked at -- since a crystal's map has no edge."""
    if _suffix(path) == ".mtz":
        from .mtz import load_mtz

        return load_mtz(path, around)
    return [load_map(path)]


def extent(positions):
    """Some positions as what an MTZ's maps are kept around: those that are numbers,
    or None where there are none."""
    xyz = np.asarray(positions, float).reshape(-1, 3)
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    return xyz if len(xyz) else None


def extent_of_files(paths):
    """:func:`extent` of the first of ``paths`` that is a structure, else None."""
    import boonza

    for p in paths:
        if Path(p).is_file() and not is_map(p):
            try:
                return extent(boonza.load(str(p)).positions)
            except Exception:  # not a structure boonza.load reads alone: no box
                continue
    return None
