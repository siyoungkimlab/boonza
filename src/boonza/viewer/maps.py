"""Density maps for the view: a grid of numbers, drawn as the surface where it crosses a level.

``boonza sites`` writes one (``density.dx``: how often a ligand's centre is at each
point, against what bulk explains), as do mdpocket, APBS and VMD's volmap.  The page
is sent the grid itself and finds the surface there, so the level follows a slider
without a round trip.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: the files read as a map rather than a structure
MAP_SUFFIXES = (".dx",)

#: grid points above which a map is refused: the page holds it whole, as float32
MAX_POINTS = 64_000_000


def is_map(path) -> bool:
    return Path(path).suffix.lower() in MAP_SUFFIXES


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
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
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


def load_map(path) -> Map:
    path = Path(path)
    if path.suffix.lower() == ".dx":
        return load_dx(path)
    raise ValueError(f"{path.name}: not a map the view reads ({', '.join(MAP_SUFFIXES)})")
