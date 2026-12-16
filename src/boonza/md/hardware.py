"""What a run was executed on, recorded once per execution.

``boonza md`` resumes from its checkpoint, so one run is executed many times, and a
scheduler can put each execution on a different machine.  Nothing in the run itself used
to say which: ``status.json`` holds the outcome, ``performance.csv`` the throughput, and
the platform was only ever written to the log.  That matters, because an OpenMM
checkpoint does not always cross between card models -- a run of ours segfaulted within
~20 s of resuming an A100 checkpoint on an A40, on every remaining link -- and afterwards
there was no way to tell from the run which card had written what.

``hardware.csv`` is appended once as each execution starts, so a chained run ends with
one row per resume, in order.  Throughput belongs to ``performance.csv``: ns_per_day
there is the measure that matters, and reading it beside the device here says what the
device was worth.  True device utilisation is not recorded -- it needs sampling a counter
over the whole run rather than one row at the start.
"""

from __future__ import annotations

import csv
import os
import platform
import socket
from datetime import UTC, datetime
from pathlib import Path

FIELDS = (
    "started",  # UTC, ISO 8601
    "host",
    "platform",  # the OpenMM platform: CUDA, OpenCL, CPU, Reference
    "device",  # the GPU's name, where the platform exposes one
    "device_index",
    "precision",
    "cpus",  # the cores this process may use, not the machine's
    "gpus",  # how many the scheduler gave us, from CUDA_VISIBLE_DEVICES
    "visible_devices",
    "job",  # the scheduler's id for this execution, so a log can be found again
    "openmm",
    "python",
    "os",
)
#: platform properties that name the device, in the order they are tried
_DEVICE = ("DeviceName", "DeviceDescription")
_INDEX = ("DeviceIndex", "CudaDeviceIndex", "OpenCLDeviceIndex")
_PRECISION = ("Precision", "CudaPrecision", "OpenCLPrecision")


def _property(context, names):
    p = context.getPlatform()
    available = set(p.getPropertyNames())
    for name in names:
        if name in available:
            try:
                value = p.getPropertyValue(context, name)
            except Exception:  # noqa: BLE001 - a property may be set but unreadable
                continue
            if value:
                return str(value)
    return ""


def _cpus() -> int:
    """The cores this process may use: a scheduler gives a slice of the machine."""
    try:
        return len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
    except AttributeError:  # macOS has no affinity mask
        return os.cpu_count() or 0


def _job() -> str:
    for var in ("LSB_JOBID", "SLURM_JOB_ID", "PBS_JOBID"):
        if os.environ.get(var):
            index = os.environ.get("LSB_JOBINDEX") or os.environ.get("SLURM_ARRAY_TASK_ID")
            return f"{os.environ[var]}[{index}]" if index and index != "0" else os.environ[var]
    return ""


def describe(context=None) -> dict:
    """One row: the machine, the platform and the device this execution runs on.

    ``context``: an OpenMM context, for the platform and device; without one only the
    machine is described (a run that stops before it builds a simulation still says
    where it was).
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    import openmm as mm

    row = {
        "started": datetime.now(UTC).isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "platform": context.getPlatform().getName() if context is not None else "",
        "device": _property(context, _DEVICE) if context is not None else "",
        "device_index": _property(context, _INDEX) if context is not None else "",
        "precision": _property(context, _PRECISION) if context is not None else "",
        "cpus": _cpus(),
        "gpus": len([x for x in visible.split(",") if x.strip()]) if visible else "",
        "visible_devices": visible,
        "job": _job(),
        "openmm": mm.version.version,
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
    }
    return row


def record(path: Path, context=None) -> dict:
    """Append this execution to ``path`` (hardware.csv), writing the header if new."""
    row = describe(context)
    path = Path(path)
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    return row
