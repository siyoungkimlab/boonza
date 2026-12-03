"""Electron density from an MTZ file: the map coefficients a refinement writes,
Fourier-transformed here.

An MTZ holds reflections, not a map: for each (h, k, l) of one asymmetric unit an
amplitude and a phase.  The density is their Fourier sum over every reflection, so
the rest are made from those given (the space group's operators, and Friedel's
law), laid on a grid over the unit cell and transformed.  The crystal repeats, so
the map is cut to what is being looked at: around the model beside it, or one cell.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

#: the columns of the two maps a refinement writes, as the programs name them
#: (CCP4/Refmac/PDB-REDO and Buster, then Phenix): amplitude and phase
MAP_COLUMNS = (("FWT", "PHWT"), ("2FOFCWT", "PH2FOFCWT"), ("2FOFCWT_no_fill", "PH2FOFCWT_no_fill"))
DIFFERENCE_COLUMNS = (("DELFWT", "PHDELWT"), ("FOFCWT", "PHFOFCWT"))

#: grid steps to the resolution's wavelength: three, as the map programs draw it
SAMPLING = 3.0
#: grid points of the cell above which the map is made coarser (never under 2 a wavelength)
CELL_POINTS = 100_000_000
#: how far from the model's atoms the map is kept (A)
MARGIN = 5.0


def _operator(text: str):
    """A symmetry operator as written ("-X+1/2, Y, -Z"): its rotation and translation."""
    rot, shift = np.zeros((3, 3)), np.zeros(3)
    parts = text.upper().replace(" ", "").split(",")
    if len(parts) != 3:
        raise ValueError(f"not a symmetry operator: {text.strip()}")
    for i, part in enumerate(parts):
        for sign, number, axis in re.findall(r"([+-]?)(\d*\.?\d*(?:/\d+)?)\*?([XYZ]?)", part):
            if not number and not axis:
                continue
            value = 1.0
            if number:
                top, _, under = number.partition("/")
                value = float(top) / float(under or 1)
            value = -value if sign == "-" else value
            if axis:
                rot[i, "XYZ".index(axis)] += value
            else:
                shift[i] += value
    return rot, shift


def read_mtz(path) -> dict:
    """What an MTZ file says: its ``cell`` (a, b, c, angles), symmetry ``operators``,
    ``columns`` (label, type) and the reflections (``data``: a row each)."""
    path = Path(path)
    raw = path.read_bytes()
    if raw[:4] != b"MTZ " or len(raw) < 100:
        raise ValueError(f"{path.name}: not an MTZ file")
    order = ">" if raw[8] >> 4 == 1 else "<"
    at = int(np.frombuffer(raw, f"{order}i4", 1, 4)[0])
    if at == -1:  # a file too long for that: the place is kept in 64 bits
        at = int(np.frombuffer(raw, f"{order}i8", 1, 12)[0])
    start = 4 * (at - 1)
    if not 80 <= start < len(raw):
        raise ValueError(f"{path.name}: not an MTZ file (no header)")
    cell, operators, columns, ncol, nref = None, [], [], 0, 0
    for k in range(start, len(raw) - 3, 80):
        record = raw[k : k + 80].decode("latin-1")
        key, rest = record[:4].upper(), record[4:]
        if key == "END ":
            break
        if key == "NCOL":
            ncol, nref = (int(x) for x in rest.split()[:2])
        elif key == "CELL":
            cell = np.array(rest.split()[:6], float)
        elif key == "SYMM":
            operators.append(_operator(rest))
        elif key == "COLU":  # COLUMN label type min max dataset
            w = record.split()
            columns.append((w[1], w[2]))
    if cell is None or not ncol or len(columns) != ncol or len(raw) < 80 + 4 * ncol * nref:
        raise ValueError(f"{path.name}: not an MTZ file this reads (its header and columns differ)")
    data = np.frombuffer(raw, f"{order}f4", ncol * nref, 80).reshape(nref, ncol)
    return {"cell": cell, "operators": operators or [(np.eye(3), np.zeros(3))],
            "columns": columns, "data": data}  # fmt: skip


def _pairs(columns) -> list:
    """The maps a file's columns make: (what it is, amplitude column, phase column,
    a difference map or not)."""
    labels = [label for label, _ in columns]
    found = []
    for names, title, difference in ((MAP_COLUMNS, "2mFo-DFc", False),
                                     (DIFFERENCE_COLUMNS, "mFo-DFc", True)):  # fmt: skip
        for f, p in names:
            if f in labels and p in labels:
                found.append((title, labels.index(f), labels.index(p), difference))
                break
    return found


def _fast(n: int) -> int:
    """The next even size a Fourier transform is quick at."""
    from scipy.fft import next_fast_len

    n = next_fast_len(max(int(n), 2), real=True)
    while n % 2:
        n = next_fast_len(n + 1, real=True)
    return n


def density(cell, operators, hkl, amplitude, phase):
    """The density of one unit cell, in standard deviations of itself, on a grid:
    ``(values, vectors)`` with ``values[i, j, k]`` at ``i a/n0 + j b/n1 + k c/n2`` and
    ``vectors`` the cell's a, b, c.  ``hkl`` are the reflections of an asymmetric
    unit with their ``amplitude`` and ``phase`` (degrees); those without are left out."""
    from scipy.fft import irfftn

    from .maps import _cell_vectors

    vectors = _cell_vectors(cell[:3], cell[3:])
    have = np.isfinite(amplitude) & np.isfinite(phase)
    hkl = np.asarray(hkl)[have].astype(int)
    if not len(hkl):
        raise ValueError("no reflection has both an amplitude and a phase")
    f = (amplitude[have] * np.exp(1j * np.radians(phase[have]))).astype(np.complex64)
    # every reflection the given ones stand for: F(hR) = F(h) exp(-2 pi i h.t) for an
    # operator x -> Rx + t, and F(-h) its conjugate
    every, values = [], []
    for rot, shift in operators:
        turned = np.rint(hkl @ rot).astype(int)
        moved = f * np.exp(-2j * np.pi * (hkl @ shift)).astype(np.complex64)
        every += [turned, -turned]
        values += [moved, moved.conj()]
    every, values = np.concatenate(every), np.concatenate(values)
    # the grid: SAMPLING steps to the finest spacing measured, coarser if the cell is vast
    finest = 1.0 / np.sqrt(((hkl @ np.linalg.inv(vectors).T) ** 2).sum(axis=1).max())
    reach = np.abs(every).max(axis=0)
    for rate in (SAMPLING, 2.5, 2.0):
        n = [_fast(max(2 * reach[i] + 2, np.ceil(cell[i] * rate / finest))) for i in range(3)]
        if np.prod(n) <= CELL_POINTS:
            break
    else:
        raise ValueError(f"a cell of {n[0]} x {n[1]} x {n[2]} grid points: too large to map")
    # rho(x) = sum F(h) exp(-2 pi i h.x) / V: the transform takes half of them (l >= 0),
    # conjugated for its sign
    half = every[:, 2] >= 0
    grid = np.zeros((n[0], n[1], n[2] // 2 + 1), np.complex64)
    h, k, l = every[half].T  # noqa: E741
    grid[h % n[0], k % n[1], l] = values[half].conj()
    rho = irfftn(grid, s=n, workers=-1).astype(np.float32)
    rho -= rho.mean()
    sigma = float(rho.std())
    return (rho / sigma if sigma > 0 else rho), vectors


def cover(values, vectors, around=None, margin=MARGIN):
    """The part of a cell's repeating map over the box that holds the points
    ``around`` (A) and ``margin`` past it; one whole cell where there are none.
    Returns the grid with its origin and steps."""
    n = np.array(values.shape)
    delta = vectors / n[:, None]
    if around is None:
        first, last = np.zeros(3, int), n
    else:
        around = np.asarray(around, float).reshape(-1, 3)
        lo, hi = around.min(axis=0) - margin, around.max(axis=0) + margin
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                            for z in (lo[2], hi[2])])  # fmt: skip
        index = corners @ np.linalg.inv(delta)
        first, last = (
            np.floor(index.min(axis=0)).astype(int),
            np.ceil(index.max(axis=0)).astype(int),
        )
    out = values
    for axis in range(3):
        out = np.take(out, np.arange(first[axis], last[axis] + 1), axis=axis, mode="wrap")
    return np.ascontiguousarray(out), first @ delta, delta


def carve(values, origin, delta, around, margin=MARGIN):
    """The grid with everything farther than ``margin`` from the points ``around``
    put to zero: the box a model sits in also holds its neighbours in the crystal,
    whose density would bury it."""
    from scipy.spatial import cKDTree

    index = np.stack(np.meshgrid(*[np.arange(m) for m in values.shape], indexing="ij"), axis=-1)
    points = origin + index.reshape(-1, 3) @ delta
    far, _ = cKDTree(np.asarray(around, float).reshape(-1, 3)).query(
        points, distance_upper_bound=margin, workers=-1)  # fmt: skip
    return np.where((far <= margin).reshape(values.shape), values, np.float32(0))


def load_mtz(path, around=None) -> list:
    """The maps of an MTZ file (:class:`~boonza.viewer.maps.Map`): the 2mFo-DFc map
    and the difference map where it has both, each within 5 A of the points ``around``
    (see :func:`cover` and :func:`carve`) and in standard deviations of the cell's density."""
    from .maps import Map, _binned

    path = Path(path)
    mtz = read_mtz(path)
    pairs = _pairs(mtz["columns"])
    if not pairs:
        labels = ", ".join(label for label, _ in mtz["columns"])
        raise ValueError(f"{path.name}: no map coefficients among its columns ({labels}); "
                         "FWT/PHWT, DELFWT/PHDELWT, 2FOFCWT/PH2FOFCWT or FOFCWT/PHFOFCWT is "
                         "what a refinement writes them as")  # fmt: skip
    hkl, maps = mtz["data"][:, :3], []
    for title, f, p, difference in pairs:
        rho, vectors = density(mtz["cell"], mtz["operators"], hkl,
                               mtz["data"][:, f], mtz["data"][:, p])  # fmt: skip
        values, origin, delta = cover(rho, vectors, around)
        if around is not None:
            values = carve(values, origin, delta, around)
        values, origin, delta = _binned(values, origin, delta)
        look = {"style": "mesh", "colorBy": "one", "color": "#57c26f" if difference else "#4f9dff",
                "both": difference}  # fmt: skip
        maps.append(Map(f"{path.name} {title}", values, origin, delta, path=str(path.resolve()),
                        start=3.0 if difference else 1.0, unit="σ", look=look))  # fmt: skip
    return maps
