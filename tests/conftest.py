import functools
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

MSYS_PYTHON = os.environ.get("BOONZA_MSYS_PYTHON", "/opt/homebrew/bin/python3.10")
MSYS_BUILD = Path(os.environ.get("BOONZA_MSYS_BUILD", "~/msys/build")).expanduser()
MSYS_FILES = Path(os.environ.get("BOONZA_MSYS_FILES", "~/msys/tests/files")).expanduser()


def _msys_env() -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(MSYS_BUILD / "lib" / "python")
    env["DYLD_LIBRARY_PATH"] = str(MSYS_BUILD / "lib")
    return env


@functools.cache
def msys_available() -> bool:
    try:
        r = subprocess.run(
            [MSYS_PYTHON, "-c", "import msys"],
            env=_msys_env(), cwd=HERE, capture_output=True, timeout=120,
        )  # fmt: skip
    except (OSError, subprocess.TimeoutExpired):
        return False
    return r.returncode == 0


def run_msys(*args):
    """Run tests/msys_oracle.py under the msys Python and return its JSON output."""
    if not msys_available():
        pytest.skip("msys not available; set BOONZA_MSYS_PYTHON and BOONZA_MSYS_BUILD")
    r = subprocess.run(
        [MSYS_PYTHON, str(HERE / "msys_oracle.py"), *map(str, args)],
        env=_msys_env(), cwd=HERE, capture_output=True, text=True,
            encoding="utf-8",
    )  # fmt: skip
    if r.returncode:
        raise RuntimeError(f"msys oracle failed:\n{r.stderr}")
    return json.loads(r.stdout)


def msys_file(name: str) -> Path:
    path = MSYS_FILES / name
    if not path.exists():
        pytest.skip(f"msys test file {name} not found in {MSYS_FILES}")
    return path


#: where the alpha carbons of two test peptides are (A, about the peptide's centre).
#: RDKit embeds a molecule in whatever frame its build on that platform arrives at, so
#: boonza.peptide hands back the same helix turned differently on Linux and on macOS;
#: a test that plants a ligand at fixed coordinates beside it needs it one way round
_PEPTIDE_FRAMES = {
    "AAAAAAAAAA": [[0.925, 1.83, 6.789], [-2.12, -0.17, 5.609], [-2.947, 2.18, 2.614],
                   [0.807, 2.118, 1.645], [1.063, -1.727, 1.615], [-1.79, -1.74, -0.948],
                   [-0.271, 1.255, -2.816], [3.234, -0.191, -3.251], [2.021, -3.346, -5.076],
                   [-0.217, -1.266, -7.414]],
    "GGGGGG": [[-4.418, -0.912, -0.952], [-2.371, -0.017, 2.146], [0.404, -2.453, 1.192],
               [0.586, -0.939, -2.312], [0.758, 2.628, -0.937], [3.631, 1.865, 1.449]],
}  # fmt: skip


def settled_peptide(sequence: str):
    """``boonza.peptide(sequence)`` centred and turned the one way on every platform:
    its alpha carbons fitted onto where they are kept above."""
    import numpy as np

    import boonza

    s = boonza.peptide(sequence)
    ca = s.select("name CA").ids
    rot, shift = boonza.align.kabsch(s.positions[ca], np.array(_PEPTIDE_FRAMES[sequence]))
    s.positions = s.positions @ rot.T + shift
    return s


def pytest_addoption(parser):
    parser.addoption("--slow", action="store_true",
                     help="run the slow tests too, which build or run whole systems")  # fmt: skip


def pytest_collection_modifyitems(config, items):
    if config.getoption("--slow"):
        return
    slow = [item for item in items if "slow" in item.keywords]
    if slow:
        config.hook.pytest_deselected(items=slow)
        items[:] = [item for item in items if "slow" not in item.keywords]
