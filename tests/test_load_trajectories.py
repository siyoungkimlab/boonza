"""boonza.load(structure, *trajectories): several files read as one trajectory."""

import numpy as np
import pytest

import boonza
from boonza.trajectory import ChainedTrajectory, open_trajectory, open_writer


@pytest.fixture
def run(tmp_path):
    """A peptide and two XTC files of it: 3 frames, then 2, each file's times from 0."""
    s = boonza.peptide("AAA")
    boonza.save(s, tmp_path / "system.dms")
    rng = np.random.default_rng(0)
    frames = []
    for name, n in (("run1.xtc", 3), ("run2.xtc", 2)):
        with open_writer(tmp_path / name, s.natoms) as w:
            for k in range(n):
                xyz = np.asarray(s.positions, float) + rng.normal(0, 1, (s.natoms, 3))
                xyz = np.round(xyz, 2)  # what an XTC keeps
                w.write(xyz, np.diag([30.0 + k, 30.0, 30.0]), time=10.0 * k, step=100 * k)
                frames.append(xyz)
    return tmp_path, s, np.array(frames)


def test_load_reads_the_trajectories_as_one_in_order(run):
    d, s, frames = run
    sys = boonza.load(d / "system.dms", d / "run1.xtc", str(d / "run2.xtc"))
    traj = sys.trajectory
    assert isinstance(traj, ChainedTrajectory)
    assert len(traj) == 5 and traj.natoms == sys.natoms
    np.testing.assert_allclose(traj.read().positions, frames, atol=0.01)
    np.testing.assert_allclose(sys.positions, s.positions, atol=1e-3)  # the structure's own
    # each frame keeps its own file's time and step
    assert [f.time for f in traj] == [0.0, 10.0, 20.0, 0.0, 10.0]
    assert [f.step for f in traj] == [0, 100, 200, 0, 100]
    assert traj[3].box[0, 0] == pytest.approx(30.0, abs=1e-3)  # run2's first frame
    # views, chunks and selections across the join, as for one file
    np.testing.assert_allclose(traj[::2].read().positions, frames[::2], atol=0.01)
    np.testing.assert_allclose(traj[[4, 0, 3]].read().positions, frames[[4, 0, 3]], atol=0.01)
    blocks = [b.positions for b in traj.chunks(2, atoms="name CA")]
    ca = sys.select("name CA").ids
    np.testing.assert_allclose(np.concatenate(blocks), frames[:, ca], atol=0.01)


def test_a_list_opens_as_one_and_a_single_file_as_itself(run):
    d, s, _ = run
    assert len(open_trajectory([d / "run1.xtc", d / "run2.xtc"], s)) == 5
    assert not isinstance(open_trajectory([d / "run1.xtc"], s), ChainedTrajectory)
    assert boonza.load(d / "system.dms").trajectory is None


def test_what_load_refuses(run, tmp_path):
    d, s, _ = run
    with pytest.raises(ValueError, match="not.pdb: after the structure come trajectories"):
        boonza.load(d / "system.dms", d / "run1.xtc", "not.pdb")
    with open_writer(tmp_path / "other.xtc", s.natoms + 1) as w:
        w.write(np.zeros((s.natoms + 1, 3)), np.eye(3) * 30.0)
    with pytest.raises(ValueError, match="atoms"):
        boonza.load(d / "system.dms", d / "run1.xtc", tmp_path / "other.xtc")
    assert boonza.load(d / "system.dms", format="dms").natoms == s.natoms  # format by keyword
