"""Trajectories: lazy, random-access frames of positions and unit cell.

    traj = boonza.open_trajectory("run.xtc", system)
    traj = boonza.open_trajectory(["run1.xtc", "run2.xtc"], system)  # read as one
    s = boonza.load("system.dms", "run1.xtc", "run2.xtc")  # the same, as s.trajectory
    len(traj), traj[10].positions, traj[::10]         # frames, views
    for block in traj.chunks(500, atoms="protein"):   # (nframes, natoms, 3) blocks
        ...

Positions are float32 in Å, boxes are (3, 3) float64 with the cell vectors
as rows (zeros when the file has no cell), times in ps.
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Frame:
    """One frame: positions (natoms, 3), box (3, 3), time (ps) and MD step."""

    index: int
    positions: np.ndarray
    box: np.ndarray
    time: float
    step: int


@dataclass
class Frames:
    """A block of frames: positions (nframes, natoms, 3), boxes (nframes, 3, 3), ..."""

    indices: np.ndarray
    positions: np.ndarray
    boxes: np.ndarray
    times: np.ndarray
    steps: np.ndarray

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, k: int) -> Frame:
        return Frame(
            int(self.indices[k]), self.positions[k], self.boxes[k],
            float(self.times[k]), int(self.steps[k]),
        )  # fmt: skip

    def __iter__(self):
        return (self[k] for k in range(len(self)))


class Trajectory:
    """Base class; formats implement ``_read(indices) -> Frames`` for all atoms."""

    format = ""

    def __init__(self, path, system=None):
        self.path = os.fspath(path)
        self.system = system
        self._natoms = 0
        self._index = np.empty(0, np.int64)

    def _setup(self, natoms: int, n_frames: int) -> None:
        self._natoms = int(natoms)
        self._index = np.arange(n_frames, dtype=np.int64)
        if self.system is not None and self.system.natoms != self._natoms:
            raise ValueError(
                f"{self.path} has {self._natoms} atoms but the system has {self.system.natoms}"
            )

    # ---- sizes and access ------------------------------------------------
    @property
    def natoms(self) -> int:
        return self._natoms

    @property
    def n_frames(self) -> int:
        return len(self._index)

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, key):
        """``traj[i]`` is a Frame; slices, index arrays and masks give a lazy view."""
        if isinstance(key, int | np.integer):
            i = int(key) + (len(self) if key < 0 else 0)
            if not 0 <= i < len(self):
                raise IndexError(f"frame {key} out of range ({len(self)} frames)")
            return self.read([i])[0]
        view = copy.copy(self)
        view._index = self._index[key]
        return view

    def _atom_ids(self, atoms):
        if atoms is None:
            return None
        if isinstance(atoms, str):
            if self.system is None:
                raise ValueError("selection strings need a trajectory opened with a system")
            return self.system.select(atoms).ids
        if hasattr(atoms, "ids"):
            return atoms.ids
        return np.asarray(atoms, dtype=np.int64)

    def read(self, frames=None, atoms=None) -> Frames:
        """Read frames (indices, slice or mask into this view; all by default).

        ``atoms`` restricts positions to a subset: indices, an AtomSel, or a
        selection string when the trajectory has a system.
        """
        if frames is None:
            idx = self._index
        else:
            idx = np.atleast_1d(self._index[frames])
        block = self._read(np.asarray(idx, dtype=np.int64))
        ids = self._atom_ids(atoms)
        if ids is not None:
            block.positions = block.positions[:, ids]
        return block

    def chunks(self, size: int = 256, atoms=None):
        """Iterate over blocks of up to ``size`` frames."""
        ids = self._atom_ids(atoms)
        for start in range(0, len(self), size):
            yield self.read(slice(start, start + size), ids)

    def __iter__(self):
        for block in self.chunks():
            yield from block

    def _read(self, indices: np.ndarray) -> Frames:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.path!r}: {len(self)} frames, {self.natoms} atoms>"


class ChainedTrajectory(Trajectory):
    """Several trajectory files of one system read as one, in the order given: the
    frames of the first, then those of the second, and so on.  Every file must have
    the same atoms; each frame keeps the time and step its own file gave it, so the
    times start again where a file does.  ``parts`` are the files, opened."""

    format = "chained"

    def __init__(self, paths, system=None, format: str | None = None):
        paths = [os.fspath(p) for p in paths]
        if not paths:
            raise ValueError("no trajectory files to read")
        super().__init__(paths[0], system)
        self.paths = paths
        self.parts = [open_trajectory(p, system, format) for p in paths]
        if len({part.natoms for part in self.parts}) != 1:
            held = ", ".join(f"{p.path} has {p.natoms}" for p in self.parts)
            raise ValueError(f"the trajectories hold different atoms: {held}")
        self._starts = np.cumsum([0, *[len(part) for part in self.parts]])
        self._setup(self.parts[0].natoms, int(self._starts[-1]))

    def _read(self, indices: np.ndarray) -> Frames:
        k = len(indices)
        out = Frames(indices.copy(), np.empty((k, self._natoms, 3), np.float32),
                     np.empty((k, 3, 3)), np.empty(k), np.empty(k, np.int64))  # fmt: skip
        part = np.searchsorted(self._starts, indices, side="right") - 1
        for p in np.unique(part).tolist():
            here = np.flatnonzero(part == p)
            block = self.parts[p]._read(np.asarray(indices[here] - self._starts[p], np.int64))
            out.positions[here] = block.positions
            out.boxes[here] = block.boxes
            out.times[here] = block.times
            out.steps[here] = block.steps
        return out

    def close(self) -> None:
        for part in self.parts:
            part.close()

    def __repr__(self) -> str:
        return (f"<ChainedTrajectory of {len(self.paths)} files: {len(self)} frames, "
                f"{self.natoms} atoms>")  # fmt: skip


def _format(path, format: str | None) -> str:
    return (format or Path(path).suffix).lower().lstrip(".")


_READERS = {"dcd": ("dcd", "DCDTrajectory"), "xtc": ("xtc", "XTCTrajectory"),
            "trr": ("trr", "TRRTrajectory"), "nc": ("ncdf", "NCDFTrajectory"),
            "ncdf": ("ncdf", "NCDFTrajectory"), "ncrst": ("ncdf", "NCDFTrajectory"),
            "dtr": ("dtr", "DTRTrajectory"), "stk": ("dtr", "DTRTrajectory")}  # fmt: skip
_WRITERS = {"dcd": ("dcd", "DCDWriter"), "xtc": ("xtc", "XTCWriter"),
            "trr": ("trr", "TRRWriter"), "nc": ("ncdf", "NCDFWriter"),
            "ncdf": ("ncdf", "NCDFWriter")}  # fmt: skip


def _class(table: dict, fmt: str, what: str):
    import importlib

    if fmt not in table:
        raise ValueError(f"cannot {what} {fmt!r} trajectories; supported: {', '.join(table)}")
    module, name = table[fmt]
    return getattr(importlib.import_module(f".io.{module}", __package__), name)


def is_trajectory(path, format: str | None = None) -> bool:
    """Whether boonza reads this path as a trajectory rather than a structure."""
    return _format(path, format) in _READERS


def open_trajectory(path, system=None, format: str | None = None) -> Trajectory:
    """Open a trajectory: DCD, XTC, TRR, Amber NetCDF, or Desmond DTR/STK.

    ``path`` may be a list of files, read as one in that order
    (:class:`ChainedTrajectory`).  With ``system`` the atom counts must agree.
    """
    if isinstance(path, list | tuple):
        if len(path) == 1:
            return open_trajectory(path[0], system, format)
        return ChainedTrajectory(path, system, format)
    return _class(_READERS, _format(path, format), "read")(path, system)


def open_writer(path, natoms: int, format: str | None = None, **kwargs):
    """A DCD, XTC, TRR or Amber NetCDF writer:
    ``with open_writer(p, n) as w: w.write(positions, box)``."""
    return _class(_WRITERS, _format(path, format), "write")(path, natoms, **kwargs)
