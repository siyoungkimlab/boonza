"""File readers and writers, dispatched by extension."""

from __future__ import annotations

from pathlib import Path

from ._maeparse import MaeError
from .amber import load_prmtop, read_amber_coordinates
from .cif import CifError, load_cif, save_cif
from .dms import DMSError, load_dms, save_dms
from .gro import load_gro, save_gro
from .gromacs import GromacsError, load_top
from .mae import iter_mae, load_mae
from .mae_writer import save_mae
from .pdb import load_pdb, save_pdb
from .psf import load_psf
from .sdf import load_sdf, save_sdf


def _load_top(path, **kwargs):
    """``.top`` is a GROMACS topology, or an Amber prmtop under an old name."""
    import os

    with open(os.fspath(path), errors="replace", encoding="utf-8") as fh:
        head = fh.read(4096)
    if head.startswith("%VERSION") or "%FLAG" in head:
        return load_prmtop(path, **kwargs)
    return load_top(path, **kwargs)


_READERS = {
    ".dms": load_dms,
    ".mae": load_mae,
    ".cms": load_mae,
    ".pdb": load_pdb,
    ".prmtop": load_prmtop,
    ".parm7": load_prmtop,
    ".psf": load_psf,
    ".top": _load_top,
    ".sdf": load_sdf,
    ".mol": load_sdf,
    ".gro": load_gro,
    ".cif": load_cif,
    ".mmcif": load_cif,
    ".pdbx": load_cif,
}
_WRITERS = {
    ".dms": save_dms,
    ".mae": save_mae,
    ".cms": save_mae,
    ".pdb": save_pdb,
    ".sdf": save_sdf,
    ".mol": save_sdf,
    ".gro": save_gro,
    ".cif": save_cif,
    ".mmcif": save_cif,
}
_COMPRESSION = (".gz", ".bz2")
_ALIASES = {".maegz": ".mae", ".cmsgz": ".cms"}


def _format(path, fmt: str | None) -> str:
    if fmt:
        fmt = fmt.lower() if fmt.startswith(".") else "." + fmt.lower()
        return _ALIASES.get(fmt, fmt)
    name = Path(path).name.lower()
    for ext in _COMPRESSION:
        name = name.removesuffix(ext)
    suffix = Path(name).suffix
    return _ALIASES.get(suffix, suffix)


def load(path, *trajectories, format: str | None = None, **kwargs):
    """Read a system from ``path``; the format comes from the extension unless given.

    Trajectory files after ``path`` are read as one, in the order given, and kept as
    ``system.trajectory``: ``boonza.load("system.dms", "run1.xtc", "run2.xtc")``.
    Their atoms must be the system's.  The system's own positions stay those of
    ``path``; frame 0 is ``system.trajectory[0]``.
    """
    fmt = _format(path, format)
    try:
        reader = _READERS[fmt]
    except KeyError:
        raise ValueError(f"cannot read {fmt!r} files yet; supported: {sorted(_READERS)}") from None
    if trajectories:
        from ..trajectory import _READERS as TRAJECTORIES
        from ..trajectory import is_trajectory

        if not_traj := [str(t) for t in trajectories if not is_trajectory(t)]:
            raise ValueError(
                f"{', '.join(not_traj)}: after the structure come trajectories, which boonza "
                f"reads as {', '.join(TRAJECTORIES)}; a format is given as format="
            )
    system = reader(path, **kwargs)
    if trajectories:
        from ..trajectory import open_trajectory

        system.trajectory = open_trajectory(list(trajectories), system)
    return system


def save(system, path, format: str | None = None, **kwargs) -> None:
    """Write ``system`` to ``path``; the format comes from the extension unless given."""
    fmt = _format(path, format)
    try:
        writer = _WRITERS[fmt]
    except KeyError:
        raise ValueError(f"cannot write {fmt!r} files yet; supported: {sorted(_WRITERS)}") from None
    writer(system, path, **kwargs)


__all__ = [
    "CifError",
    "DMSError",
    "MaeError",
    "iter_mae",
    "load",
    "load_cif",
    "load_dms",
    "load_gro",
    "load_mae",
    "load_pdb",
    "load_prmtop",
    "load_psf",
    "load_top",
    "GromacsError",
    "read_amber_coordinates",
    "load_sdf",
    "save",
    "save_cif",
    "save_dms",
    "save_gro",
    "save_mae",
    "save_pdb",
    "save_sdf",
]
