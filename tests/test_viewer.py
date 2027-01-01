import json
import re
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from conftest import settled_peptide

import boonza
from boonza import viewer
from boonza.cli import _parser

DATA = Path(__file__).parent / "data"


@pytest.fixture
def served():
    """A function serving a Session on a free port; returns (session, get, post)."""
    servers = []

    def serve(session):
        server = viewer.make_server(session, port=0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        base = f"http://127.0.0.1:{server.server_address[1]}/"

        def get(path):
            try:
                with urllib.request.urlopen(base + path) as r:
                    return r.status, r.headers, r.read()
            except urllib.error.HTTPError as e:
                return e.code, e.headers, e.read()

        def post(path, body, token=server.RequestHandlerClass.token):
            req = urllib.request.Request(base + path, json.dumps(body).encode(), method="POST",
                                         headers={"X-Boonza-Token": token})  # fmt: skip
            try:
                with urllib.request.urlopen(req) as r:
                    return r.status, json.loads(r.read())
            except urllib.error.HTTPError as e:
                return e.code, json.loads(e.read())

        # where it is, for a route that answers something other than JSON
        post.base, post.token = base, server.RequestHandlerClass.token
        return get, post

    yield serve
    for server in servers:
        server.shutdown()
        server.server_close()


def test_topology_matches_the_system():
    s = boonza.load(DATA / "1LYZ.cif")
    topo = viewer.Session(s).topology()
    assert not topo["cg"] and topo["natoms"] == s.natoms and topo["nframes"] == 1
    assert topo["bonds"]["i"] == s.bonds["i"].tolist()
    assert topo["bonds"]["j"] == s.bonds["j"].tolist()
    assert topo["bonds"]["order"] == s.bonds["order"].tolist()
    assert len(topo["ss"]) == s.nresidues and "H" in topo["ss"] and "E" in topo["ss"]
    ca = s.select("protein and name CA").ids
    assert sorted(t for t in topo["residues"]["trace"] if t >= 0) == ca.tolist()
    assert [r["style"] for r in topo["reps"]][0] == "cartoon"
    json.dumps(topo)  # plain Python types only


@pytest.mark.parametrize("path, cg", [
    ("1HHO.pdb", False),
    ("1LYZ.cif", False),
    ("martini/2TRX/cg.pdb.gz", True),
    ("martini/DPPC_bilayer/min.gro.gz", True),  # no bonds at all
    ("sirah/crambin_cg.dms.gz", True),  # N-CA-O spacing on the backbone
    ("sirah/dna_cg.dms.gz", True),
])  # fmt: skip
def test_coarse_grained_by_spacing(path, cg):
    assert viewer.is_coarse_grained(boonza.load(DATA / path)) is cg


def test_coarse_grained_topology():
    s = boonza.load(DATA / "sirah/crambin_cg.dms.gz")
    topo = viewer.Session(s).topology()
    assert topo["cg"] and {"H", "E"} <= set(topo["ss"])  # from the trace (P-SEA)
    # bead sizes from the force field: sigma / 2, not element radii
    from boonza.sites import particle_radii

    expected = particle_radii(s, np.arange(s.natoms))
    assert np.allclose(topo["atoms"]["radius"], expected, atol=1e-3)
    gc = [a for a, n in enumerate(topo["atoms"]["name"]) if n == "GC"]
    assert sorted(t for t in topo["residues"]["trace"] if t >= 0) == gc
    assert topo["reps"][0]["style"] == "cartoon"

    martini = viewer.Session(boonza.load(DATA / "martini/2TRX/cg.pdb.gz")).topology()
    assert set(martini["atoms"]["radius"]) == {viewer.CG_RADIUS}  # no types to size by
    bb = [a for a, n in enumerate(martini["atoms"]["name"]) if n == "BB"]
    assert sorted(t for t in martini["residues"]["trace"] if t >= 0) == bb


def test_server_frames_selections_and_files(served):
    s = boonza.load(DATA / "1LYZ.cif")
    get, post = served(viewer.Session(s, whole=False))

    status, _, body = get("api/topology")
    assert status == 200 and json.loads(body)["natoms"] == s.natoms
    status, headers, body = get("api/frame?i=0")
    assert status == 200
    assert np.allclose(np.frombuffer(body, "<f4").reshape(-1, 3), s.positions, atol=1e-4)
    assert np.allclose(json.loads(headers["X-Box"]), s.cell)
    assert get("api/frame?i=1")[0] == 400

    sel = "same residue as within 5 of resname NAG"
    status, out = post("api/select", {"sel": sel})
    assert status == 200 and out["ids"] == s.select(sel).ids.tolist()
    status, out = post("api/select", {"sel": "resname ("})
    assert status == 400 and "error" in out

    assert get("")[0] == 200 and get("main.js")[0] == 200
    for path in ("../viewer.py", "..%2Fviewer.py", "nope.js", "data/viewer/main.js"):
        assert get(path)[0] == 404


def test_trajectory_glue(served, tmp_path):
    s = boonza.load(DATA / "1LYZ.cif")
    path = tmp_path / "moved.dcd"
    shifts = np.array([[0, 0, 0], [5, 0, 0], [0, -3, 2]], float)
    with boonza.open_writer(path, s.natoms) as w:
        for shift in shifts:
            w.write(s.positions + shift)
    traj = boonza.open_trajectory(path, s)

    session = viewer.Session(s, traj, whole=False)
    get, post = served(session)
    topo = json.loads(get("api/topology")[2])
    assert topo["nframes"] == 3
    frame = np.frombuffer(get("api/frame?i=1")[2], "<f4").reshape(-1, 3)
    assert np.allclose(frame, s.positions + shifts[1], atol=1e-3)
    # within: evaluated on the frame asked for
    out = post("api/select", {"sel": "x > 20", "frame": 1})[1]
    assert out["ids"] == np.flatnonzero(s.positions[:, 0] + 5 > 20).tolist()

    # fit every frame onto the first: rigid shifts disappear
    assert post("api/glue", {"whole": False, "fit": "name CA"}) == (200, {"ok": True})
    frame = np.frombuffer(get("api/frame?i=2")[2], "<f4").reshape(-1, 3)
    assert np.allclose(frame, s.positions, atol=1e-3)
    assert post("api/glue", {"fit": "resname XXX"})[0] == 400

    # the page changes it on the trajectory that is open (Analyze | Align Trajectory):
    # the fit it offers, and the frames in hand fetched again once it is applied
    assert json.loads(get("api/topology")[2])["glue"]["backbone"] == "protein and name CA"
    assert post("api/glue", {"whole": False}) == (200, {"ok": True})  # as written again
    frame = np.frombuffer(get("api/frame?i=2")[2], "<f4").reshape(-1, 3)
    assert np.allclose(frame, s.positions + shifts[2], atol=1e-3)
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    assert '{ label: "Align Trajectory (Fit, Center)…", run: () => fitPanel(),' in ui
    body = ui[ui.index("function fitPanel()") :]
    body = body[: body.index("\n  }\n")]
    assert 'app.post("api/glue", { m: m.index, ...to })' in body
    assert "m.frames.clear(); await app.setFrame(state.frame);" in body


def test_viewed_subset():
    s = boonza.load(DATA / "1HHO.pdb")
    session = viewer.Session(s, atoms="not water")
    assert session.system.natoms == len(s.select("not water"))
    pos, _ = session.frame(0)
    assert np.allclose(pos, s.positions[s.select("not water").ids], atol=1e-4)
    with pytest.raises(ValueError, match="no atoms"):
        viewer.Session(s, atoms="resname XXX")


def test_cli_arguments():
    args = _parser().parse_args(["view", "top.top", "run.xtc", "-c", "conf.gro", "-s",
                                 "not water", "--fit", "name CA", "--port", "0",
                                 "--no-browser"])  # fmt: skip
    assert (args.paths, args.coordinates) == (["top.top", "run.xtc"], "conf.gro")
    assert args.selection == "not water" and args.fit == "name CA" and args.no_browser


# --- folders boonza's commands write ---------------------------------------------


def _rotated(s, angle: float, shift):
    c, d = np.cos(angle), np.sin(angle)
    out = s.copy()
    out.positions = s.positions @ np.array([[c, -d, 0], [d, c, 0], [0, 0, 1]]).T + shift
    return out


def make_modes(d: Path) -> Path:
    """A boonza modes folder: three medoid poses, their rows, the ligand drawn."""
    s = boonza.load(DATA / "1HHO.pdb")
    (d / "structures").mkdir(parents=True)
    rows = ["run,mode,mode_runs,mode_spread,medoid,is_medoid,drifted,population"]
    for n, (count, run) in enumerate([(5, "r07"), (3, "r02"), (1, "r11")]):
        boonza.save(s, d / "structures" / f"mode{n:02d}_n{count}_{run}_pose.pdb")
        for k in range(count):
            name = run if k == 0 else f"{run}x{k}"
            rows.append(f"{name},{n},{count},0.1,{run},{int(k == 0)},{0.5 * n},0.9")
    (d / "modes.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (d / "modes.json").write_text(
        json.dumps({"ligandsel": "resname HEM and chain A"}), encoding="utf-8"
    )
    return d


def make_triage(d: Path) -> Path:
    """A boonza triage folder: each run's pose where its own MD box left it."""
    s = boonza.load(DATA / "1HHO.pdb")
    (d / "structures").mkdir(parents=True)
    summary = ["run,outcome,frames,drifted,population,settled"]
    for k, run in enumerate(["run_a", "run_b", "run_c"]):
        boonza.save(
            _rotated(s, 0.4 * k, [20.0 * k, -5.0 * k, 3.0]), d / "structures" / f"{run}_pose.pdb"
        )
        summary.append(f"{run},finished,100,{k}.5,0.{9 - k},{k % 2}")
    (d / "summary.csv").write_text("\n".join(summary) + "\n", encoding="utf-8")
    (d / "triage.json").write_text(json.dumps({"ligandsel": "resname HEM"}), encoding="utf-8")
    return d


def make_cavity(d: Path, holo: bool = False, old: bool = False) -> Path:
    """A boonza cavity folder: the structure and its ligand (or apo, and holo with
    the ligand), two pockets, hotspots; ``old``: the ligand in a file of its own, as
    written before ligand.json."""
    s = boonza.load(DATA / "1HHO.pdb")
    d.mkdir(parents=True)
    lig = "chain A and resid 143 and resname HEM"
    if old:
        boonza.save(s.select("protein").clone(), d / "structure.pdb")
        boonza.save(s.select(lig).clone(), d / "ligand.pdb")
    elif holo:
        boonza.save(s.select("protein").clone(), d / "apo.pdb")
        boonza.save(s, d / "holo.pdb")
        (d / "ligand.json").write_text(
            json.dumps({"file": "holo.pdb", "selection": lig}), encoding="utf-8"
        )
    else:
        boonza.save(s, d / "structure.pdb")
        (d / "ligand.json").write_text(
            json.dumps({"file": "structure.pdb", "selection": lig}), encoding="utf-8"
        )
    heme = s.select("resname HEM and chain A").ids
    lines = []
    for k, centre in ((1, s.positions[heme].mean(0)), (2, s.positions[:50].mean(0))):
        for j in range(4):
            x, y, z = centre + [j, 0, 0]
            lines.append(f"ATOM  {len(lines) + 1:5d}    C STP  {k:4d}    {x:8.3f}{y:8.3f}{z:8.3f}"
                         f"  0.00   0.50")  # fmt: skip
    (d / "sites.pqr").write_text("\n".join(lines + ["END"]) + "\n", encoding="utf-8")
    (d / "pockets.csv").write_text(
        "rank,p,volume,lining\n1,0.91,320,A:HIS87\n2,0.40,150,\n", encoding="utf-8"
    )
    x, y, z = s.positions[heme].mean(0)
    (d / "pharm_1.pdb").write_text(f"HETATM    1  X   ACC H   1    {x:8.3f}{y:8.3f}{z:8.3f}"
                                   "  3.00  4.20           X\nEND\n", encoding="utf-8")  # fmt: skip
    (d / "view.pml").write_text("alter pharm_1 and id 1, vdw=1.75\n", encoding="utf-8")
    return d


def test_modes_folder(tmp_path, served):
    v = viewer.from_paths([make_modes(tmp_path / "modes")])
    assert [m.name for m in v.models] == ["mode 0", "mode 1", "mode 2"]
    assert [m.shown for m in v.models] == [True, False, False]
    assert v.models[0].row["runs"] == 5 and v.models[0].row["share"] == round(5 / 9, 3)
    assert v.columns[:4] == ["mode", "runs", "share", "run"] and "drifted" in v.columns
    get, post = served(v)
    listing = json.loads(get("api/models")[2])
    assert len(listing["models"]) == 3 and listing["columns"] == v.columns
    topo = json.loads(get("api/topology?m=1")[2])
    assert topo["ligand"] == "resname HEM and chain A"
    styles = [(r["style"], r["color"]) for r in topo["reps"]]
    # cartoon (its own chains), pocket, ligand (in the mode's colour)
    assert styles[:3] == [
        ("cartoon", "chain"),
        ("sticks", "element"),
        ("sticks", "element/magenta"),
    ]
    s = v.session(1).system
    pocket = s.select(topo["reps"][1]["sel"])
    assert len(pocket) and not set(pocket.ids) & set(s.select("resname HEM and chain A").ids)
    assert get("api/topology?m=3")[0] == 400


def test_triage_folder_is_fitted(tmp_path):
    v = viewer.from_paths([make_triage(tmp_path / "triage")])
    assert v.align and [m.row.get("drifted") for m in v.models] == [0.5, 1.5, 2.5]
    first, last = v.session(0).system, v.session(2).system
    ca = first.select("name CA").ids
    assert np.sqrt(((first.positions[ca] - last.positions[ca]) ** 2).sum(1).mean()) < 1e-3


def test_triage_folder_merged(tmp_path):
    d = make_triage(tmp_path / "triage")
    # a fourth run with no row in summary.csv: measured as nothing, it fails every cutoff
    s = boonza.load(DATA / "1HHO.pdb")
    boonza.save(_rotated(s, 1.3, [-8.0, 12.0, 1.0]), d / "structures" / "run_d_pose.pdb")
    v = viewer.from_paths([d], merge=True)
    assert [m.name for m in v.models] == ["all 4 poses"] and v.models[0].group == "poses"
    m = v.session(0).system
    heme = len(s.select("resname HEM").ids)
    assert len(m.select("protein").ids) == len(s.select("protein").ids)  # one protein
    lig = m.select("chain L")
    assert len(lig.ids) == 4 * heme and set(m.residues["name"][m.atoms["residue"][lig.ids]]) == {
        "POS"
    }
    pose = np.asarray(m.atoms["pose"])
    parts = [np.flatnonzero(pose == k) for k in (1, 2, 3, 4)]
    assert [len(p) for p in parts] == [heme] * 4
    # each run is the same structure moved rigidly: fitted, every ligand lands on the first
    for p in parts[1:]:
        assert np.abs(m.positions[p] - m.positions[parts[0]]).max() < 1e-3
    # summary.csv's columns on each part's atoms, as numbers the selection language reads
    drifted = np.asarray(m.atoms["drifted"])
    assert [drifted[p[0]] for p in parts[:3]] == [0.5, 1.5, 2.5] and np.isnan(drifted[parts[3][0]])
    assert len(m.select("chain L and drifted < 2").ids) == 2 * heme
    assert len(m.select("chain L and drifted < 100").ids) == 3 * heme  # not the unmeasured one
    assert str(m.atoms["source"][parts[3][0]]).endswith("run_d_pose.pdb")
    # the poses are drawn: the run's own ligand selection names nothing in the merged model
    drawn = [r["sel"] for r in v.session(0).topology()["reps"]]
    assert (
        len(drawn) == 2
        and len(m.select(drawn[1]).ids)
        and set(m.select(drawn[1]).ids) <= set(lig.ids)
    )
    assert v.session(0).topology()["sources"]
    # the first and last frame of a run are offered where triage --all-frames wrote them
    assert v.session(0).topology()["source_frames"] == []
    for run in "abcd":
        boonza.save(s, d / "structures" / f"run_{run}_last.pdb")
    assert viewer.from_paths([d], merge=True).session(0).topology()["source_frames"] == ["last"]
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    assert (
        "openSource(c.m, t.a, k)" in ui
        and "`${path.slice(0, at)}_${frame}.${path.slice(at + 6)}`" in ui
    )
    # what other tools read: drifted as the B-factor, settled as the occupancy (0 when unmeasured)
    assert np.asarray(m.atoms["bfactor"])[parts[1][0]] == 1.5
    assert np.asarray(m.atoms["occupancy"])[parts[3][0]] == 0.0


def test_triage_merged_on_a_scaffold(tmp_path):
    d = make_triage(tmp_path / "triage")
    s = boonza.load(DATA / "1HHO.pdb")
    scaffold = tmp_path / "apo.pdb"
    moved = _rotated(s, -0.7, [5.0, 5.0, -10.0])
    boonza.save(moved, scaffold)
    v = viewer.from_paths([d], merge=True, fit="protein and chain A and name CA",
                          scaffold=scaffold)  # fmt: skip
    m = v.session(0).system
    # the protein shown is the scaffold's, and every ligand is fitted onto it
    ca = m.select("protein and name CA").ids
    on = moved.select("protein and name CA").ids
    assert np.abs(m.positions[ca] - moved.positions[on]).max() < 1e-3
    first = np.flatnonzero(np.asarray(m.atoms["pose"]) == 1)
    heme = moved.select("resname HEM").ids
    assert np.abs(m.positions[first] - moved.positions[heme]).max() < 1e-3


def test_cli_merge_arguments():
    args = _parser().parse_args(["view", "triage", "--merge", "--merge-fit", "chain A and name CA",
                                 "--merge-scaffold", "apo.pdb", "--no-browser"])  # fmt: skip
    assert (args.merge, args.merge_fit, args.merge_scaffold) == (True, "chain A and name CA",
                                                                 "apo.pdb")  # fmt: skip
    assert not _parser().parse_args(["view", "triage"]).merge


@pytest.mark.parametrize("old", [False, True])
def test_cavity_folder(tmp_path, old):
    v = viewer.from_paths([make_cavity(tmp_path / "cavity", old=old)])
    names = [m.name for m in v.models]
    assert names == ["structure", "pocket 1", "pocket 2", "pharmacophore 1"]
    # the ligand is the structure's, so its pocket is drawn
    reps = v.session(0).topology()["reps"]
    assert [r["style"] for r in reps[:3]] == ["cartoon", "sticks", "sticks"]
    if old:
        return
    pocket = v.models[1]
    assert pocket.label == "1" and pocket.row["p"] == 0.91 and pocket.group == "pockets"
    s = v.session(1)
    topo = s.topology()
    assert topo["natoms"] == 4 and topo["atoms"]["radius"] == [0.5] * 4
    assert topo["reps"] == [{"sel": "all", "style": "spheres", "color": "#00ffff"}]
    hot = v.session(3).topology()
    assert hot["atoms"]["radius"] == [1.75] and hot["reps"][0]["sel"] == "resname ACC"
    assert not v.models[3].shown


def test_cavity_folder_with_holo(tmp_path):
    """apo is the protein alone; the ligand is holo's, a model of its own; holo is off."""
    v = viewer.from_paths([make_cavity(tmp_path / "cavity", holo=True)])
    assert [m.name for m in v.models][:3] == ["apo", "ligand", "holo"]
    assert [m.shown for m in v.models][:3] == [True, True, False]
    apo, lig, holo = (v.session(k).topology() for k in range(3))
    assert "HEM" not in apo["residues"]["name"]
    assert lig["natoms"] == 43 and set(lig["residues"]["name"]) == {"HEM"}
    assert holo["natoms"] > apo["natoms"] and "HEM" in holo["residues"]["name"]


def test_default_reps_and_contacts():
    s = boonza.load(DATA / "1HHO.pdb")
    session = viewer.Session(s, ligand="resname HEM and chain A")
    reps = session.topology()["reps"]
    assert [r["style"] for r in reps[:3]] == ["cartoon", "sticks", "sticks"]
    contacts = session.contacts()
    heme = set(s.select("resname HEM and chain A").ids)
    assert contacts and all(i in heme and j not in heme and d <= 3.5 for i, j, d in contacts)
    # the ligand holds every hydrogen, nonpolar ones included: what is drawn of them is
    # the view's own H setting, and one left out of the representation could not be
    # shown by it, picked, or grown from in the Builder (1HHO carries none, so the
    # heme is given them here)
    from boonza.viewer import edit

    with_h = boonza.load(DATA / "1HHO.pdb")
    edit.adjust_hydrogens(with_h, with_h.select("resname HEM and chain A").ids.tolist())
    nonpolar = set(with_h.select("hydrogen and withinbonds 1 of carbon "
                                 "and resname HEM and chain A").ids.tolist())  # fmt: skip
    lig = viewer.Session(with_h, ligand="resname HEM and chain A").topology()["reps"][2]
    assert lig["label"] == "ligand" and nonpolar <= set(with_h.select(lig["sel"]).ids.tolist())
    # coarse-grained: no ligand in a lone protein, so cartoon alone
    cg = viewer.Session(boonza.load(DATA / "martini/2TRX/cg.pdb.gz")).topology()
    assert [r["style"] for r in cg["reps"]] == ["cartoon"]


def test_several_files_and_a_manifest(tmp_path):
    a = tmp_path / "a.pdb"
    boonza.save(boonza.load(DATA / "1LYZ.cif"), a)
    v = viewer.from_paths([a, DATA / "1HHO.pdb"])
    assert [m.name for m in v.models] == ["a.pdb", "1HHO.pdb"] and len(v.listing()["models"]) == 2

    # a trajectory among several files is the frames of the structure before it, not a model
    system = boonza.load(a)
    with boonza.open_writer(tmp_path / "run.dcd", system.natoms) as w:
        for shift in (0.0, 1.0, 2.0):
            w.write(system.positions + shift)
    v = viewer.from_paths([a, tmp_path / "run.dcd", DATA / "1HHO.pdb"])
    assert [m.name for m in v.models] == ["a.pdb", "1HHO.pdb"]
    assert v.session(0).topology()["nframes"] == 3 and v.session(1).topology()["nframes"] == 1
    with pytest.raises(ValueError, match="right after"):
        viewer.from_paths([tmp_path / "run.dcd", a, DATA / "1HHO.pdb"])
    # its frames are read as asked (boonza view --fit, --glue, --center), and the other
    # models go onto its first frame as drawn
    moved = tmp_path / "moved.pdb"
    other = boonza.load(a)
    other.positions = other.positions + 30.0
    boonza.save(other, moved)
    v = viewer.from_paths([a, tmp_path / "run.dcd", moved], frames={"fit": "name CA"})
    v.fit_models("name CA")
    first = v.session(0).frame(0)[0]
    assert np.allclose(v.session(0).frame(2)[0], first, atol=1e-3)
    assert np.allclose(v.session(1).system.positions, first, atol=1e-2)

    (tmp_path / "view.json").write_text(json.dumps({
        "title": "mine", "columns": ["score"],
        "models": [{"name": "lyso", "file": "a.pdb", "row": {"score": "1.5"},
                    "reps": [{"sel": "all", "style": "lines", "color": "white"}]}]}),
        encoding="utf-8")  # fmt: skip
    v = viewer.from_paths([tmp_path])
    assert v.title == "mine" and v.models[0].row == {"score": 1.5}
    assert v.session(0).topology()["reps"][0]["style"] == "lines"
    with pytest.raises(ValueError, match="not a folder"):
        viewer.from_folder(DATA / "martini")


def test_fit_with_several_models_superposes_each_onto_the_first(tmp_path, monkeypatch, capsys):
    from boonza import cli

    s = boonza.load(DATA / "1LYZ.cif")
    a, b = tmp_path / "a.pdb", tmp_path / "b.pdb"
    boonza.save(s, a)
    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    s.positions = s.positions @ turn.T + [30.0, -12.0, 7.0]
    boonza.save(s, b)
    seen = []
    monkeypatch.setattr(viewer, "serve", lambda what, **_: seen.append(what))

    def apart(v):
        ca = [v.session(m).system.select("name CA") for m in (0, 1)]
        return float(np.abs(ca[0].positions - ca[1].positions).max())

    assert cli.main(["view", str(a), str(b), "--no-browser"]) == 0
    assert apart(seen[-1]) > 10
    assert cli.main(["view", str(a), str(b), "--fit", "name CA", "--no-browser"]) == 0
    assert apart(seen[-1]) < 0.01
    assert cli.main(["view", str(a), str(b), "--fit", "resname XXX", "--no-browser"]) != 0
    assert "fewer than 3 atoms" in capsys.readouterr().err
    assert cli.main(["view", str(a), str(b), "--fit", "name CA", "--center", "protein"]) != 0
    assert "one structure" in capsys.readouterr().err


# --- editing, dihedrals and minimization ---------------------------------------------


def _hydrogens(s, a):
    from boonza.viewer.edit import neighbors

    return sum(1 for b, _ in neighbors(s, a) if s.atoms["anum"][b] == 1)


def test_edits_follow_valence():
    from boonza.viewer import edit

    s = boonza.from_smiles("CCO")
    o = int(np.flatnonzero(s.atoms["anum"] == 8)[0])
    edit.set_element(s, [o], "N")
    edit.adjust_hydrogens(s, [o])
    assert str(s.atoms["name"][o]).startswith("N") and _hydrogens(s, o) == 2
    edit.set_charge(s, [o], 1)
    edit.adjust_hydrogens(s, [o])
    assert _hydrogens(s, o) == 3
    c = [b for b, _ in edit.neighbors(s, o) if s.atoms["anum"][b] == 6][0]
    for h in (b for b, _ in edit.neighbors(s, o) if s.atoms["anum"][b] == 1):
        u, v = s.positions[h] - s.positions[o], s.positions[c] - s.positions[o]
        angle = np.degrees(np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v)))
        assert 0.9 < np.linalg.norm(u) < 1.1 and 100 < angle < 120
    edit.set_charge(s, [o], -1)  # an amide anion: one hydrogen
    edit.adjust_hydrogens(s, [o])
    assert _hydrogens(s, o) == 1

    c1, c2 = (int(x) for x in np.flatnonzero(s.atoms["anum"] == 6))
    edit.set_bond(s, c1, c2, 2)
    edit.adjust_hydrogens(s, [c1, c2])
    assert s.find_bond(c1, c2).order == 2 and _hydrogens(s, c1) == 2
    edit.set_bond(s, c1, c2, 0)
    assert s.find_bond(c1, c2) is None
    n = s.natoms
    edit.delete(s, [c1])  # with its hydrogens
    assert s.natoms == n - 3


def test_dihedrals():
    from boonza.viewer.edit import dihedral_angle, rotating_side, set_dihedral

    s = boonza.from_smiles("CCCCO")
    c = [int(x) for x in np.flatnonzero(s.atoms["anum"] == 6)]
    before = s.positions.copy()
    assert abs(set_dihedral(s, *c, 75.0) - 75.0) < 1e-6
    assert abs(dihedral_angle(s.positions, *c) - 75.0) < 1e-6
    # bond lengths are kept, and the side that did not turn stayed put
    moving, _ = rotating_side(s, c[1], c[2])
    still = np.setdiff1d(np.arange(s.natoms), moving)
    assert np.allclose(s.positions[still], before[still])
    for i, j in zip(s.bonds["i"], s.bonds["j"], strict=True):
        d0, d1 = (
            np.linalg.norm(before[i] - before[j]),
            np.linalg.norm(s.positions[i] - s.positions[j]),
        )
        assert abs(d0 - d1) < 1e-6
    ring = boonza.from_smiles("c1ccccc1C")
    with pytest.raises(ValueError, match="ring"):
        rotating_side(ring, 0, 1)
    with pytest.raises(ValueError, match="bonded"):
        rotating_side(ring, 0, 3)


def test_a_dihedral_can_turn_either_side_of_its_bond():
    """The smaller side turns by default, so a protein stays put and its side chain
    moves.  `side` turns the other one instead: the angle comes out the same, and what
    moves is the other half of the molecule."""
    from boonza.viewer.edit import rotating_side, set_dihedral

    s = boonza.from_smiles("CCCCCCO")  # a long tail one side of the middle bond
    c = [int(x) for x in np.flatnonzero(s.atoms["anum"] == 6)]
    a, b, cc, d = c[0], c[1], c[2], c[3]
    small, small_sign = rotating_side(s, b, cc)
    big, big_sign = rotating_side(s, b, cc, "larger")
    assert len(small) < len(big) and small_sign == -big_sign
    assert not set(small.tolist()) & set(big.tolist())
    # naming an end picks it outright, whichever is the smaller
    assert rotating_side(s, b, cc, "b")[1] == -1
    assert rotating_side(s, b, cc, "c")[1] == 1
    assert sorted(rotating_side(s, b, cc, "b" if small_sign < 0 else "c")[0]) == sorted(small)
    with pytest.raises(ValueError, match="side is one of"):
        rotating_side(s, b, cc, "left")

    # the angle is the angle whichever side turns
    was = s.positions.copy()
    assert abs(set_dihedral(s, a, b, cc, d, 60.0) - 60.0) < 1e-6
    moved_small = np.flatnonzero(np.abs(s.positions - was).max(axis=1) > 1e-6)
    s.positions = was.copy()
    assert abs(set_dihedral(s, a, b, cc, d, 60.0, side="larger") - 60.0) < 1e-6
    moved_big = np.flatnonzero(np.abs(s.positions - was).max(axis=1) > 1e-6)
    assert set(moved_small.tolist()) <= set(small.tolist())
    assert set(moved_big.tolist()) <= set(big.tolist())
    assert len(moved_big) > len(moved_small)
    for i, j in zip(s.bonds["i"], s.bonds["j"], strict=True):  # still rigid
        assert (
            abs(np.linalg.norm(was[i] - was[j]) - np.linalg.norm(s.positions[i] - s.positions[j]))
            < 1e-6
        )


def test_the_dihedral_endpoint_offers_both_sides_of_the_bond(served):
    """The viewer gets the side that turns and the one that does not, so it can swap
    without asking again."""
    s = boonza.from_smiles("CCCCCCO")
    session = viewer.Session(s)
    c = [int(x) for x in np.flatnonzero(s.atoms["anum"] == 6)][:4]
    d = session.dihedral(c)
    assert d["side"] in ("b", "c") and d["other"]["side"] != d["side"]
    assert d["sign"] == -d["other"]["sign"]
    assert len(d["moving"]) <= len(d["other"]["moving"])  # the smaller one by default
    assert not set(d["moving"]) & set(d["other"]["moving"])
    named = session.dihedral(c, side=d["other"]["side"])
    assert named["moving"] == d["other"]["moving"] and named["side"] == d["other"]["side"]
    assert named["other"]["moving"] == d["moving"]
    out = session.set_dihedral(c, -75.0, side="larger")
    assert abs(out["angle"] + 75.0) < 0.01


def test_session_edits_undo_and_save(tmp_path, served):
    s = boonza.from_smiles("CCO")
    session = viewer.Session(s)
    get, post = served(session)
    o = int(np.flatnonzero(s.atoms["anum"] == 8)[0])
    status, out = post("api/edit", {"op": "element", "atoms": [o], "value": "N"})
    assert status == 200 and out["topology"] and out["picked"] == [o]
    topo = json.loads(get("api/topology")[2])
    assert topo["natoms"] == 10 and topo["version"] == 1 and topo["editable"]
    status, out = post("api/edit", {"op": "charge", "atoms": [o], "value": 1})
    assert out["natoms"] == 11 and out["picked"] == [o]
    # deleting renumbers: the picks say where atoms went
    from boonza.viewer.edit import neighbors

    hs = [b for b, _ in neighbors(session.system, o) if session.system.atoms["anum"][b] == 1]
    h = hs[0]
    status, out = post("api/edit", {"op": "delete", "atoms": [h], "hydrogens": False})
    assert out["natoms"] == 10 and out["picked"] == [-1]
    assert post("api/edit", {"op": "charge", "atoms": []})[0] == 400
    assert post("api/undo", {})[1]["natoms"] == 11
    assert post("api/save", {"path": str(tmp_path / "out.sdf")})[0] == 200
    assert boonza.load(tmp_path / "out.sdf").natoms == 11

    traj = viewer.Session(s, boonza.open_trajectory(*_one_frame(tmp_path, s)))
    with pytest.raises(ValueError, match="trajectory"):
        traj.edit("charge", [0], 1)


def test_dihedral_endpoints(served):
    s = boonza.from_smiles("CCCCO")
    get, post = served(viewer.Session(s))
    c = [int(x) for x in np.flatnonzero(s.atoms["anum"] == 6)]
    status, out = post("api/dihedral", {"atoms": c})
    assert status == 200 and len(out["moving"]) and out["sign"] in (1, -1)
    status, out = post("api/set_dihedral", {"atoms": c, "angle": -120})
    assert status == 200 and out["angle"] == pytest.approx(-120, abs=1e-3) and not out["topology"]
    pos = np.frombuffer(get("api/frame?i=0")[2], "<f4").reshape(-1, 3).astype(float)
    from boonza.viewer.edit import dihedral_angle

    assert dihedral_angle(pos, *c) == pytest.approx(-120, abs=1e-2)
    ring = viewer.Session(boonza.from_smiles("c1ccccc1"))
    with pytest.raises(ValueError, match="ring"):
        ring.dihedral([0, 1, 2, 3])


def _one_frame(tmp_path, s):
    path = tmp_path / "one.dcd"
    with boonza.open_writer(path, s.natoms) as w:
        w.write(s.positions)
    return path, s


def _amber_tools() -> bool:
    from boonza.gaff import AmberToolsError, find_amber_tools

    try:
        find_amber_tools()
    except AmberToolsError:
        return False
    return True


@pytest.mark.slow
def test_minimize_holds_the_rest():
    # a protonated peptide the force fields match whole (no AmberTools needed)
    g = DATA / "gmx_amber"
    s = boonza.load(g / "topol.top", coordinates=g / "conf.gro")
    session = viewer.Session(s, atoms="protein", cg=False)
    mobile = "resid 2"
    before = session.system.positions.copy()
    out = session.minimize(mobile, restraint=10.0)
    assert out["energy_after"] < out["energy_before"]
    assert out["mobile_atoms"] == len(session.system.select(mobile)) > 0
    after = session.system.positions
    free = session.system.select(mobile).ids
    held = session.system.select(f"not ({mobile}) and not hydrogen").ids
    assert out["held_atoms"] == len(held)
    shift = np.linalg.norm(after[held] - before[held], axis=1)
    assert shift.max() == pytest.approx(out["held_max"], abs=1e-3)
    # hydrogens are never held: those outside the mobile part still relax
    hs = session.system.select(f"not ({mobile}) and hydrogen").ids
    assert np.linalg.norm(after[hs] - before[hs], axis=1).max() > out["held_max"]
    assert out["mobile_max"] > 0 and out["version"] == 1 and not out["topology"]
    assert np.linalg.norm(after[free] - before[free], axis=1).max() == pytest.approx(
        out["mobile_max"], abs=1e-3
    )
    assert session.undo()["version"] == 2 and np.allclose(session.system.positions, before)


@pytest.mark.slow
def test_minimizing_a_file_whose_residues_are_in_pieces():
    """Preparation tools write the hydrogens they add at the end of the file, which
    leaves a residue's atoms in two pieces; OpenMM refuses such a topology.  boonza md
    gathers them on load and the viewer now does the same, in the parameterized copy,
    so the page's own atom indices do not move."""
    from boonza.viewer.edit import minimize, protonate

    s = boonza.peptide("GAG")
    s = s.clone(np.flatnonzero(s.atoms["anum"] > 1))
    protonate(s)
    anum = np.asarray(s.atoms["anum"])
    perm = np.concatenate([np.flatnonzero(anum > 1), np.flatnonzero(anum == 1)])
    split = s.clone(perm)  # every hydrogen after every heavy atom
    res = np.asarray(split.atoms["residue"])
    starts = np.concatenate([[0], np.flatnonzero(np.diff(res) != 0) + 1])
    _, pieces = np.unique(res[starts], return_counts=True)
    assert (pieces > 1).all()  # every residue is in two pieces
    before = np.asarray(split.positions).copy()
    out = minimize(split, mobile="all", max_iterations=30, log=lambda *_: None)
    assert out["energy_after"] < out["energy_before"]
    # the atoms kept their places in the viewer's order, and reached the same structure
    # as the same system in residue order does
    tidy = s.clone()
    plain = minimize(tidy, mobile="all", max_iterations=30, log=lambda *_: None)
    assert plain["energy_before"] == pytest.approx(out["energy_before"], abs=0.2)
    moved = np.asarray(split.positions)
    assert np.abs(moved - np.asarray(tidy.positions)[perm]).max() < 1e-3
    assert not np.allclose(moved, before)  # it really did move


def test_turning_a_stereocentre_over():
    """R/S for any centre, D/L on an amino acid's alpha carbon.  The two smallest
    branches are swapped rigidly, so bond lengths inside them are kept, and the result
    is read back: a centre that quietly fails to invert would be worse than one that
    refuses."""
    from boonza.viewer.edit import protonate, set_chirality, stereocentre

    s = boonza.peptide("AAA")
    s = s.clone(np.flatnonzero(s.atoms["anum"] > 1))
    protonate(s)
    res, names = np.asarray(s.atoms["residue"]), np.asarray(s.atoms["name"])
    ca = int(np.flatnonzero((res == 1) & (names == "CA"))[0])
    info = stereocentre(s, ca)
    assert (info["cip"], info["alpha"], info["dl"]) == ("S", True, "L")
    # HA and the side chain are the two smallest, which is the textbook D/L swap
    assert [len(b) for b in info["branches"]][:2] == [1, 4]
    before = np.asarray(s.positions).copy()
    out = set_chirality(s, ca, "D", log=lambda *_: None)
    assert (out["was"], out["is"], out["changed"]) == ("L", "D", True)
    assert stereocentre(s, ca)["dl"] == "D"
    # the backbone bonds it did not move are untouched
    for nm in ("N", "C"):
        k = int(np.flatnonzero((res == 1) & (names == nm))[0])
        d0 = np.linalg.norm(before[k] - before[ca])
        d1 = np.linalg.norm(np.asarray(s.positions)[k] - np.asarray(s.positions)[ca])
        assert d1 == pytest.approx(d0, abs=1e-6)
    assert set_chirality(s, ca, "L", log=lambda *_: None)["is"] == "L"  # and back
    assert set_chirality(s, ca, "L", log=lambda *_: None)["changed"] is False  # already

    # a ligand centre takes R and S, and refuses D/L
    lig = boonza.from_smiles("C[C@H](O)CC", name="LIG")
    centre = next(int(a) for a in np.flatnonzero(np.asarray(lig.atoms["anum"]) == 6)
                  if _cip(lig, int(a)))  # fmt: skip
    was = stereocentre(lig, centre)["cip"]
    assert set_chirality(lig, centre, "R" if was == "S" else "S",
                         log=lambda *_: None)["changed"]  # fmt: skip
    with pytest.raises(ValueError, match="not an amino acid's alpha carbon"):
        set_chirality(lig, centre, "L")
    with pytest.raises(ValueError, match="chirality is one of"):
        set_chirality(lig, centre, "meso")


def _cip(s, a):
    from boonza.viewer.edit import stereocentre

    try:
        return stereocentre(s, a)["cip"]
    except ValueError:
        return None


@pytest.mark.slow
def test_choosing_another_ligand_redraws_for_it():
    """The default representations name the ligand and its pocket in their selections,
    so choosing a different one left them drawing the ligand before it: the page keeps
    the representations it has, and only a reload rebuilt them.  set_ligand now hands
    back the new defaults -- and nothing, where the representations are your own."""
    from boonza.viewer.edit import protonate

    s = boonza.peptide("GAGAGA")
    s = s.clone(np.flatnonzero(s.atoms["anum"] > 1))
    protonate(s)
    session = viewer.Session(s, atoms="all", cg=False)
    seen = []
    for resid in (2, 4):
        ids = [int(a) for a in session.system.select(f"resid {resid}").ids]
        out = session.set_ligand(ids)
        assert out["reps"] is not None
        assert [r["label"] for r in out["reps"]] == ["protein or nucleic", "binding site",
                                                     "ligand"]  # fmt: skip
        ligand = next(r["sel"] for r in out["reps"] if r["label"] == "ligand")
        assert all(str(a) in ligand for a in ids)  # it draws the ligand just chosen
        seen.append(ligand)
    assert seen[0] != seen[1]
    # representations of your own are not thrown away
    session.reps = [{"sel": "all", "style": "lines", "color": "element", "label": "mine"}]
    assert session.set_ligand([int(a) for a in session.system.select("resid 1").ids])[
        "reps"
    ] is None  # fmt: skip
    # and the page applies them where it is given them
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    choose = ui[ui.index("async function chooseLigand()") :]
    choose = choose[: choose.index("\n  }\n")]
    assert "if (out.reps)" in choose and "app.applyReps" in choose


@pytest.mark.slow
def test_an_edited_residue_stays_part_of_its_chain():
    """The protein class goes by atom names, so renaming or deleting a backbone atom
    dropped a residue out of its chain: it became class 1, and double-click (same
    fragment and class) then selected that residue alone instead of the peptide.  A
    residue bonded to chain links on both sides is part of the chain whatever its atoms
    are called, while a one-residue peptide-like ligand still is not."""
    from boonza.analyze import chain_residues
    from boonza.viewer.edit import protonate

    s = boonza.peptide("GAGAGA")
    s = s.clone(np.flatnonzero(s.atoms["anum"] > 1))
    protonate(s)
    names = np.asarray(s.atoms["name"]).copy()
    res = np.asarray(s.atoms["residue"])
    names[res == 2] = [f"X{k}" for k in range(int((res == 2).sum()))]
    s.atoms["name"] = names
    # the force fields and the coarse-grained builders see what they always saw
    assert 2 not in chain_residues(s).tolist()
    assert 2 in chain_residues(s, bridge=True).tolist()
    topo = viewer.Session(s, atoms="all", cg=False).topology()
    klass = np.array(topo["atoms"]["class"])
    fragment = np.array(topo["atoms"]["fragment"])
    at = np.array(topo["atoms"]["residue"])
    a = int(np.flatnonzero(at == 2)[0])
    assert klass[a] == 0  # part of the protein, not a ligand of its own
    molecule = np.flatnonzero((fragment == fragment[a]) & (klass == klass[a]))
    assert len(molecule) == len(klass)  # double-click gets the whole chain
    # a free one-residue peptide is still a ligand: that is what the rule is for
    lig = boonza.peptide("G")
    lig = lig.clone(np.flatnonzero(lig.atoms["anum"] > 1))
    protonate(lig)
    pos = np.asarray(lig.positions)
    lig.positions = pos - pos.mean(0) + np.array([30.0, 0.0, 0.0])
    both = s.clone()
    both.append(lig)
    topo = viewer.Session(both, atoms="all", cg=False).topology()
    klass = np.array(topo["atoms"]["class"])
    at = np.array(topo["atoms"]["residue"])
    assert klass[int(np.flatnonzero(at == both.nresidues - 1)[0])] == 1


def test_a_bond_out_of_a_selection_reaches_the_ribbon():
    """A residue of a chain drawn as sticks over the cartoon had its peptide bonds drawn
    by nobody -- the neighbour shows no atoms -- so it looked detached.  Such a bond is
    now a stub, and only into a ribbon."""
    geometry = (Path(boonza.__file__).parent / "data/viewer/geometry.js").read_text(
        encoding="utf-8"
    )
    loop = geometry[geometry.index("// bonds: a line where either end") :]
    loop = loop[: loop.index("// the traced atom of each residue")]
    assert "if (!show[i] && !show[j]) continue;" in loop  # both hidden: nothing to draw
    assert "if (!reach?.[hid]" in loop  # half of it, only where something draws the other end
    assert "if (!show[i] || !show[j]) continue;" not in loop  # the old, unconditional skip


def test_a_bond_between_two_representations_is_drawn():
    """A cysteine bonded to a warhead has one end in the binding site's representation
    and the other in the ligand's.  Each draws only bonds with both ends its own, so the
    bond was made and drawn by nobody, and the click looked like it had done nothing."""
    here = Path(boonza.__file__).parent / "data/viewer"
    main = (here / "main.js").read_text(encoding="utf-8")
    body = main[main.index("function modelItems(m)") :]
    body = body[: body.index("\n}\n")]
    assert "ribbon: noRibbon, reach, size: rep.size }" in body  # each knows what the rest draw
    assert "visibleAtom(m, a)) reach[a] = 1" in body  # a hidden hydrogen is no end of a bond
    # under a ribbon, only the atom it is traced through: "backbone or name H" over the
    # cartoon grew a short open cylinder from each CA toward the CB it left out (and a
    # "noh" selection one toward each hydrogen), ending in mid-air
    assert "if (R.trace[r] >= 0) reach[R.trace[r]] = 1" in body
    assert "for (const a of topo.residueAtoms[r]) if (!topo.flags.h[a]) reach[a] = 1" not in body
    ui = (here / "ui.js").read_text(encoding="utf-8")
    apply = ui[ui.index("async function applyToAtoms(") :]
    apply = apply[: apply.index("\n  }\n")]
    assert "are in two models" in apply and "long for a bond" in apply


def test_a_ticked_box_is_drawn_however_far_it_reaches():
    """The clipping planes and the fog reach as far as the scene's radius, which the
    atoms set.  A slab's box is mostly vacuum and reached past them, so a ticked Box drew
    nothing: while it is drawn the radius takes in its corners, and framing the view
    (Fit, Reset) takes them in too."""
    main = (Path(boonza.__file__).parent / "data/viewer/main.js").read_text(encoding="utf-8")

    def body(start):
        text = main[main.index(start) :]
        return text[: text.index("\n}\n")]

    assert "takeIn(extra)" in body("function rebuild()")
    assert "if (!only && state.cell)" in body("function drawnXYZ(")
    assert "cellLines(m.box, m.topo?.box_origin)" in body("function drawnXYZ(")
    assert "camera.radius = Math.max(camera.radius," in body("function takeIn(")
    # and drawn as sticks that stand out from the background, not one-pixel grey lines
    assert "boxSticks(scene.layers[0], extra)" in body("function rebuild()")
    sticks = body("function boxSticks(")
    assert "layer.cylinders = " in sticks and "renderer.background" in sticks
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    assert "if (state.cell) app.rebuild(); else app.draw();" in ui


def test_a_new_style_keeps_colors_given_atom_by_atom():
    """Switching a representation from lines to spheres (or between any two atom styles)
    keeps the colors a script's view.color or the color tool gave its atoms one by one; it
    recolored them from the representation's one scheme, so a Martini or GrimeMadsen
    model colored bead by bead turned a single color.  To or from a surface or a ribbon,
    whose colors are kept differently, the scheme still colors it afresh."""
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    body = ui[ui.index("function setRepStyle(") :]
    body = body[: body.index("\n  }\n")]
    assert 'const atoms = s => s !== "surface" && !app.isRibbon({ style: s });' in body
    keep = "if (!(rep.custom && rep.rgb && atoms(was) && atoms(style))) app.colorRep(m, rep);"
    assert keep in body


def test_the_command_line_takes_a_whole_selection_in_quotes():
    """hide "resname PL" hid nothing: the command line handed the quotes to the selection
    language, where quotes mark a value (resname "PL", a regex), and "resname PL" alone
    does not parse.  Quotes around a whole argument now go, as a shell takes them (the
    selection of hide, show/rep, style, color, label, select and center, or a path); a
    quoted value inside a selection stays."""
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    body = ui[ui.index("async function command(text)") :]
    body = body[: body.index("\n  }\n")]
    pattern = re.search(r"s\.match\(/(.+?)/\)", body).group(1)
    assert "const arg = unquote(rest.join(" in body
    assert "sel = sel && unquote(sel);" in body  # every selection through pairsOf
    assert "const sel = unquote(words.join(" in body and "const what = unquote(sel.join(" in body

    def unquote(s):  # the same rule, with the page's own pattern
        q = re.match(pattern, s)
        return q.group(2) if q and q.group(1) not in q.group(2) else s

    assert unquote('"resname PL"') == "resname PL"
    assert unquote("'resname PL'") == "resname PL"
    assert unquote('resname "PL"') == 'resname "PL"'
    assert unquote("'resname \"PL\"'") == 'resname "PL"'
    assert unquote('"PL" or "TG"') == '"PL" or "TG"'


def test_the_xyz_button_draws_the_axes_turning_with_the_view():
    """xyz, beside Box, draws the x, y and z directions in a corner as VMD does: red, green
    and blue, from the camera's columns, again with every frame drawn; kept in a saved
    page, and in the View menu."""
    here = Path(boonza.__file__).parent / "data/viewer"
    page = (here / "index.html").read_text(encoding="utf-8")
    assert 'id="f-axes"' in page and '<svg id="axes"' in page
    assert page.index('id="f-cell"') < page.index('id="f-axes"')  # beside Box
    main = (here / "main.js").read_text(encoding="utf-8")
    assert "placeLabels(); drawAxes(); }" in main
    axes = main[main.index("function drawAxes()") :]
    axes = axes[: axes.index("\n}\n")]
    assert "x: 30 * r[i], y: -30 * r[3 + i], z: r[6 + i]" in axes  # screen right, up, eye
    assert "axes: !!state.axes" in main and "axes: !!page.axes" in main
    ui = (here / "ui.js").read_text(encoding="utf-8")
    assert '$("f-axes").onclick = toggleAxes;' in ui and '"Axes (xyz)"' in ui


def test_clipping_keeps_or_cuts_a_residue_whole_by_default():
    """The clipping planes cut a residue whole, by where its centre is, unless the
    Clipping panel's "clip whole residues" is unticked: then each atom where a plane
    crosses it, as before.  Every piece an atom draws carries its residue's centre; a
    layer that gives none (surfaces, guides, maps) is clipped by its own positions."""
    here = Path(boonza.__file__).parent / "data/viewer"
    gl = (here / "gl.js").read_text(encoding="utf-8")
    assert "uByResidue > 0.5 ? residueZ : p.z" in gl and "this.byResidue = true;" in gl
    for program in ("SPHERE_VS", "CYLINDER_VS", "MESH_VS", "LINE_VS"):
        body = gl[gl.index(f"const {program}") :]
        assert "in vec3 aClip;" in body[: body.index("}`;")]
    assert "own(spheres.clip, spheres.center)" in gl and "own(lines.clip, lines.position)" in gl
    geometry = (here / "geometry.js").read_text(encoding="utf-8")
    assert "const K = a =>" in geometry and "s.clip.push(...K(a))" in geometry
    assert geometry.count("c.clip.push") >= 4
    main = (here / "main.js").read_text(encoding="utf-8")
    assert "clipAtoms: !renderer.byResidue" in main  # kept in a saved page
    assert "renderer.byResidue = !page.clipAtoms;" in main
    ui = (here / "ui.js").read_text(encoding="utf-8")
    assert '" clip whole residues"' in ui


def test_the_selection_can_be_given_a_radius():
    """(sel) takes a radius (Å) beside its color: the selected atoms are drawn at it as
    sticks (their bond halves too), balls or spheres, in every representation holding
    them; 0 is their own size again.  Clicking finds them at it, a saved page keeps it,
    and an edit that renumbers the atoms carries it to where they went."""
    here = Path(boonza.__file__).parent / "data/viewer"
    geometry = (here / "geometry.js").read_text(encoding="utf-8")
    assert "const own = state.size, sized = (a, r) =>" in geometry
    assert "r = sized(a, size.stick)" in geometry and "r = sized(a, A.radius[a])" in geometry
    main = (here / "main.js").read_text(encoding="utf-8")
    assert "reach, size: rep.size }" in main  # each representation draws its own sizes
    assert "m.state.size?.[a] > 0) return m.state.size[a]" in main  # and is picked at them
    assert "size: toB64(r.size)" in main and "rep.size = fromB64(r.size, Float32Array)" in main
    assert "out.size[a] = rep.size[found[a]]" in main
    ui = (here / "ui.js").read_text(encoding="utf-8")
    assert "function sizeIn(pairs, radius)" in ui and 'placeholder: "size Å"' in ui


def test_set_as_ligand_takes_the_selection_not_the_whole_molecule():
    """A protein chain is one fragment, so selecting the molecule of a residue is its
    whole chain: choosing one residue as the ligand turned the chain into the ligand,
    and selected it.  The menu item now leaves a selection alone, and only stands in
    the molecule under the cursor when nothing is selected."""
    import re

    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    item = re.search(r"\(p => \(\{ label: p\.label.*?\}\)\)\(ligandPick\(c\)\),", ui)
    assert item, "Set as Ligand no longer goes through ligandPick"
    assert "app.select(c.m, c.molecule); chooseLigand()" not in ui
    pick = ui[ui.index("function ligandPick(c) {") :]
    pick = pick[: pick.index("\n  }\n")]
    # with a selection in this model, nothing is re-selected; without one, the molecule
    assert "ligandItem(c.m)" in pick
    assert "pick: () => app.select(c.m, c.molecule)" in pick  # only on the no-selection path
    assert pick.count("app.select(") == 1
    # the selection's item is one function, which selects nothing; the sequence, the
    # selection's row and a model's row offer the same item as the view does
    shared = ui[ui.index("function ligandItem(m) {") :]
    shared = shared[: shared.index("\n  }\n")]
    assert "app.selection().find(" in shared and "app.select(" not in shared
    assert "run: chooseLigand" in shared
    assert ui.count("...ligandItems(m),") == 2  # the sequence's menu, a model's row
    assert "ligandItems(sel[0][0])" in ui  # the selection's row
    # the server side takes whatever atoms it is given, a protein residue included
    g = DATA / "gmx_amber"
    s = boonza.load(g / "topol.top", coordinates=g / "conf.gro")
    session = viewer.Session(s, atoms="protein", cg=False)
    residue = [int(a) for a in session.system.select("resid 2").ids]
    out = session.set_ligand(residue)
    assert len(session.system.select(out["ligand"]).ids) == len(residue)


@pytest.mark.slow
def test_each_solvent_is_a_different_field():
    """Reaction field (what it has always been), vacuum and Generalized Born: each one
    reaches a different energy, and only GB adds a solvation term."""
    g = DATA / "gmx_amber"
    s = boonza.load(g / "topol.top", coordinates=g / "conf.gro")
    start = boonza.load(g / "topol.top", coordinates=g / "conf.gro").positions.copy()
    energies, how = {}, {}
    for solvent in ("rf", "vacuum", "gb"):
        session = viewer.Session(s.clone(), atoms="protein", cg=False)
        session.system.positions = start[session.system.select("protein").ids]
        out = session.minimize("resid 2", restraint=10.0, solvent=solvent)
        energies[solvent] = out["energy_after"]
        how[solvent] = out["solvent_how"]
        assert out["solvent"] == solvent
    assert "78.3" in how["rf"] and "reaction field" in how["rf"]
    assert "unscreened" in how["vacuum"]
    assert "Generalized Born" in how["gb"]
    # GB adds the solvation free energy, which is large and negative: it is not a
    # reaction field by another name
    assert energies["gb"] < energies["rf"] - 100.0
    assert len({round(e, 1) for e in energies.values()}) == 3
    with pytest.raises(ValueError, match="solvent is one of"):
        viewer.Session(s.clone(), atoms="protein", cg=False).minimize("resid 2", solvent="tip3p")


@pytest.mark.slow
def test_dynamics_moves_further_than_minimizing_and_plays_back():
    g = DATA / "gmx_amber"
    s = boonza.load(g / "topol.top", coordinates=g / "conf.gro")
    session = viewer.Session(s, atoms="protein", cg=False)
    before = session.system.positions.copy()
    # seeded, so a run repeats on one machine (threads and platforms still differ)
    out = session.dynamics("resid 2", restraint=10.0, picoseconds=2.0, temperature=300.0,
                           path=True, seed=5)  # fmt: skip
    assert out["steps"] == 2000 and out["picoseconds"] == 2.0
    assert 50.0 < out["temperature"] < 450.0  # a mean over a run that starts cold
    assert out["mobile_atoms"] == len(session.system.select("resid 2")) > 0
    held = session.system.select("not (resid 2) and not hydrogen").ids
    after = session.system.positions
    assert np.linalg.norm(after[held] - before[held], axis=1).max() == pytest.approx(
        out["held_max"], abs=1e-3
    )
    # the springs still hold the rest, while the free part has moved.  Each against a
    # bound of its own, not against the other: over twelve seeds the held atoms'
    # RMSD was 0.27-0.36 A (10 kcal/mol/A^2 springs at 300 K allow about 0.42) and the
    # free residue's 0.28-1.67 A, so "free further than held" fails one run in twelve
    # (0.319 against 0.319 A on CI, 0.284 against 0.271 with seed 7)
    assert out["held_rmsd"] < 0.6
    assert out["mobile_rmsd"] > 0.1
    path = out["path"]
    assert 1 < len(path["frames"]) <= 61
    assert len(path["frames"]) == len(path["iterations"]) == len(set(path["iterations"]))
    assert path["iterations"][-1] == out["steps"] and path["stages"] == [["dynamics", 0]]
    assert all(len(f) == 3 * len(path["atoms"]) for f in path["frames"])
    assert session.undo()["version"] == 2 and np.allclose(session.system.positions, before)
    with pytest.raises(ValueError, match="picoseconds must be positive"):
        session.dynamics("resid 2", picoseconds=0.0)


@pytest.mark.skipif(not _amber_tools(), reason="AmberTools (GAFF2) not installed")
def test_dihedral_scan_with_a_ligand():
    s = boonza.from_smiles("CCCC")
    session = viewer.Session(s, ligand="all")
    c = [int(x) for x in np.flatnonzero(s.atoms["anum"] == 6)]
    scan = session.dihedral_scan(c, step=30)
    angles, torsion = np.array(scan["angles"]), np.array(scan["torsion"])
    assert len(angles) == 13 and min(torsion) == 0
    # butane: lowest anti (180), highest eclipsed (0)
    assert abs(abs(angles[np.argmin(scan["total"])]) - 180) <= 30
    assert abs(angles[np.argmax(scan["total"])]) <= 30


def test_dihedral_from_a_bond():
    from boonza.viewer.edit import dihedral_from_bond, dihedral_name

    g = DATA / "gmx_amber"
    s = boonza.load(g / "topol.top", coordinates=g / "conf.gro").select("protein").clone()

    def at(resid, name):
        return int(s.select(f"resid {resid} and name {name}").ids[0])

    def named(q):
        return [f"{s.atoms['name'][a]}{s.residues['resid'][s.atoms['residue'][a]]}" for a in q]

    cases = {  # bond -> the IUPAC dihedral
        (1, "CA", 1, "CB"): (["N1", "CA1", "CB1", "CG1"], "chi1"),
        (1, "CB", 1, "CA"): (["CG1", "CB1", "CA1", "N1"], "chi1"),  # either way round
        (1, "CD", 1, "NE"): (["CG1", "CD1", "NE1", "CZ1"], "chi4"),
        (1, "NE", 1, "CZ"): (["CD1", "NE1", "CZ1", "NH11"], "chi5"),
        (3, "CB", 3, "CG"): (["CA3", "CB3", "CG3", "OD13"], "chi2"),
        (3, "N", 3, "CA"): (["C2", "N3", "CA3", "C3"], "phi"),
        (1, "CA", 1, "C"): (["N1", "CA1", "C1", "N2"], "psi"),
        (2, "C", 3, "N"): (["CA2", "C2", "N3", "CA3"], "omega"),
    }
    for (r1, n1, r2, n2), (atoms, name) in cases.items():
        q = dihedral_from_bond(s, at(r1, n1), at(r2, n2))
        assert named(q) == atoms and dihedral_name(s, q) == name

    # an alkane: the only heavy neighbours; a branch: the chain that goes on
    butane = boonza.from_smiles("CCCC")
    c = [int(x) for x in np.flatnonzero(butane.atoms["anum"] == 6)]
    assert dihedral_from_bond(butane, c[1], c[2]) == c
    assert butane.atoms["anum"][dihedral_from_bond(butane, c[0], c[1])[0]] == 1  # methyl: an H
    branched = boonza.from_smiles("CC(C)CCC")
    q = dihedral_from_bond(branched, 1, 3)
    assert q[1:3] == [1, 3] and branched.atoms["anum"][q[0]] == 6 and q[3] == 4
    with pytest.raises(ValueError, match="not bonded"):
        dihedral_from_bond(butane, c[0], c[2])


def test_dihedral_endpoint_takes_a_bond(served):
    s = boonza.from_smiles("CCCCO")
    get, post = served(viewer.Session(s))
    c = [int(x) for x in np.flatnonzero(s.atoms["anum"] == 6)]
    status, out = post("api/dihedral", {"atoms": [c[1], c[2]]})
    assert status == 200 and out["atoms"] == c and out["name"] == ""
    assert post("api/dihedral", {"atoms": [c[0], c[2]]})[0] == 400


# --- building, geometry edits, superposition, 2D ---------------------------------------


def _peptide():
    g = DATA / "gmx_amber"
    return boonza.load(g / "topol.top", coordinates=g / "conf.gro").select("protein").clone()


def _secondary_amides(s):
    """(C, N, omega) of every secondary amide: the one amide with a rotamer to get wrong."""
    from boonza.viewer.edit import neighbors

    anum = np.asarray(s.atoms["anum"])
    out = []
    for i, j in zip(s.bonds["i"].tolist(), s.bonds["j"].tolist(), strict=True):
        for c, n in ((i, j), (j, i)):
            if anum[c] != 6 or anum[n] != 7:
                continue
            nb = neighbors(s, c)
            dbl = [b for b, o in nb if anum[b] == 8 and o == 2]
            if not dbl:
                continue
            r1 = sorted((b for b, _ in nb if b != n and b not in dbl), key=lambda b: -anum[b])
            r2 = sorted((b for b, _ in neighbors(s, n) if b != c), key=lambda b: -anum[b])
            if not r1 or not r2 or anum[r2[0]] == 1 or (len(r2) > 1 and anum[r2[1]] > 1):
                continue
            out.append((c, n, _omega(s, c, n)))
    return out


def _omega(s, c, n) -> float:
    """The amide's R1-C-N-R2, 180 trans and 0 cis."""
    from boonza.viewer.edit import dihedral_angle, neighbors

    anum = np.asarray(s.atoms["anum"])
    nb = neighbors(s, c)
    dbl = [b for b, o in nb if anum[b] == 8 and o == 2]
    r1 = sorted((b for b, _ in nb if b != n and b not in dbl), key=lambda b: -anum[b])
    r2 = sorted((b for b, _ in neighbors(s, n) if b != c), key=lambda b: -anum[b])
    return dihedral_angle(s.positions, r1[0], c, n, r2[0])


def test_functional_groups_and_molecules(served):
    from boonza.viewer import edit
    from boonza.viewer.edit import GROUPS, neighbors

    s = boonza.from_smiles("CCO")
    get, post = served(viewer.Session(s))
    h = [b for b, _ in neighbors(s, 0) if s.atoms["anum"][b] == 1][0]
    status, out = post("api/edit", {"op": "attach", "atoms": [h], "value": "Phenyl"})
    assert status == 200 and out["natoms"] == 9 - 1 + 11  # an H out, C6H5 in
    topo = json.loads(get("api/topology")[2])
    assert (
        topo["atoms"]["element"].count("C") == 8
        and len(set(topo["atoms"]["name"])) == topo["natoms"]
    )
    pos = np.frombuffer(get("api/frame?i=0")[2], "<f4").reshape(-1, 3)
    heavy = [k for k, e in enumerate(topo["atoms"]["element"]) if e != "H"]
    d = np.linalg.norm(pos[heavy][:, None] - pos[heavy][None], axis=2) + 9 * np.eye(len(heavy))
    assert d.min() > 1.2  # bonded, not overlapping
    assert {"Phenyl", "Morpholino", "Trifluoromethyl"} <= set(GROUPS)
    # an amide either way round, and the four-membered rings
    assert {"Carboxamide", "N-Methylamide", "Formamido", "Cyclobutyl", "Azetidinyl",
            "Azetidin-3-yl", "Oxetan-3-yl"} <= set(GROUPS)  # fmt: skip
    for name in ("N-Methylamide", "Formamido", "Cyclobutyl", "Azetidin-3-yl", "Oxetan-3-yl"):
        one = boonza.from_smiles("CCO")
        hx = [b for b, _ in neighbors(one, 0) if one.atoms["anum"][b] == 1][0]
        edit.attach(one, 0, hx, GROUPS[name])
        xyz = one.positions
        hv = [a for a in range(one.natoms) if one.atoms["anum"][a] > 1]
        gap = np.linalg.norm(xyz[hv][:, None] - xyz[hv][None], axis=2) + 9 * np.eye(len(hv))
        assert gap.min() > 1.2, name
        # a secondary amide comes out trans, whichever end of it bonded
        for c, n, _ in _secondary_amides(one):
            assert abs(_omega(one, c, n)) > 170, (name, _omega(one, c, n))
    out = post(
        "api/edit", {"op": "molecule", "value": {"smiles": "c1ccccc1", "centre": [10, 0, 0]}}
    )[1]
    assert out["natoms"] == 19 + 12
    assert post("api/edit", {"op": "attach", "atoms": [0], "value": "C"})[0] in (200, 400)


def test_hydrogens_and_groups_on_a_structure_without_hydrogens(served):
    """A PDB entry has no hydrogens: Add Hydrogens adds them all the same, and a group
    goes on a heavy atom in place of the hydrogen it would have."""
    bare = boonza.from_smiles("CC[NH3+]")
    session = viewer.Session(bare.clone(np.flatnonzero(bare.atoms["anum"] > 1)))
    # a changed atom gets its hydrogens, neutral: N+ made C is a methyl
    out = session.edit("element", [2], "C")
    s = session.system
    assert s.atoms["formal_charge"][out["picked"][0]] == 0 and s.natoms == 3 + 3
    s = boonza.from_smiles("c1ccccc1O")
    s = s.clone(np.flatnonzero(s.atoms["anum"] > 1))
    get, post = served(viewer.Session(s))
    status, out = post("api/edit", {"op": "attach", "atoms": [0], "value": "Methyl"})
    assert status == 200 and out["natoms"] == 7 + 4  # CH3, no other hydrogens
    status, out = post("api/edit", {"op": "hydrogens", "atoms": list(range(8))})
    assert status == 200 and out["natoms"] == 8 + 8  # C7H8O
    topo = json.loads(get("api/topology")[2])
    assert topo["atoms"]["element"].count("H") == 8
    # a hydrogen made carbon grows a methyl at a C-C bond's length, with or
    # without hydrogens adjusted after the edit
    h = topo["atoms"]["element"].index("H")
    status, out = post("api/edit", {"op": "element", "atoms": [h], "value": "C",
                                    "hydrogens": False})  # fmt: skip
    assert status == 200 and out["natoms"] == 16 + 3
    c = out["picked"][0]
    topo = json.loads(get("api/topology")[2])
    pos = np.frombuffer(get("api/frame?i=0")[2], "<f4").reshape(-1, 3)
    B = topo["bonds"]
    bonded = [j if i == c else i for i, j in zip(B["i"], B["j"], strict=True) if c in (i, j)]
    assert sorted(topo["atoms"]["element"][b] for b in bonded) == ["C", "H", "H", "H"]
    heavy = next(b for b in bonded if topo["atoms"]["element"][b] == "C")
    assert abs(np.linalg.norm(pos[c] - pos[heavy]) - 1.52) < 0.05


@pytest.mark.slow
def test_mutations_and_caps_stay_ff19sb():
    from boonza import gaff, viparr
    from boonza.md.config import DEFAULT_FORCEFIELDS
    from boonza.viewer.edit import _residue_atom, cap, mutate, neighbors

    p = _peptide()
    for new in ("GLY", "PHE", "PRO", "LYS", "ASP", "TRP"):
        mutate(p, 1, new)
        assert str(p.residues["name"][1]) == new
        n = _residue_atom(p, 1, "N")
        hs = [b for b, _ in neighbors(p, n) if p.atoms["anum"][b] == 1]
        assert len(hs) == (0 if new == "PRO" else 1)
    assert int(p.atoms["formal_charge"][p.residue_atoms(1)].sum()) == 0  # TRP
    cap(p, 0, "N")
    cap(p, 0, "C")
    # files list the residues in order: ACE first, NME last
    listed = [str(p.residues["name"][r]) for r in dict.fromkeys(p.atoms["residue"].tolist())]
    assert listed == ["ACE", "ARG", "TRP", "ASP", "NME"]
    ffs = [viparr.load_forcefield(b) for b, *_ in DEFAULT_FORCEFIELDS]
    assert not gaff.find_unmatched(p, ffs)  # ff19SB has a template for every residue
    with pytest.raises(ValueError, match="capped"):
        cap(p, 0, "C")


def test_a_cap_needs_room_not_a_particular_atom():
    """A terminus written without OXT, or without hydrogens, caps like any other: what
    the cap replaces is grown where the cap belongs.  It was refused before."""
    from boonza.viewer.edit import _residue_atom, cap, neighbors

    p = _peptide()
    last = p.nresidues - 1
    oxt = _residue_atom(p, last, "OXT")
    p.delete_atoms([oxt] + [b for b, _ in neighbors(p, oxt) if p.atoms["anum"][b] == 1])
    r = cap(p, 0, "C")
    assert str(p.residues["name"][r]) == "NME"
    c = _residue_atom(p, p.nresidues - 2, "C")
    assert any(str(p.atoms["name"][b]) == "N" and int(p.atoms["residue"][b]) == r
               for b, _ in neighbors(p, c))  # fmt: skip
    with pytest.raises(ValueError, match="capped"):
        cap(p, 0, "C")

    bare = _peptide()
    bare.delete_atoms(np.flatnonzero(np.asarray(bare.atoms["anum"]) == 1).tolist())
    r = cap(bare, 0, "N")
    assert str(bare.residues["name"][r]) == "ACE"
    n = _residue_atom(bare, 1, "N")  # ACE first: the old first residue is 1 now
    assert any(int(bare.atoms["residue"][b]) == r for b, _ in neighbors(bare, n))


def test_capping_through_the_session_shows_the_caps_and_skips_what_has_no_terminus():
    """Nothing picked caps every chain, and the water alongside the peptide is no
    reason to fail: the caps come back as atoms for the page to draw (a cartoon draws
    none of a cap), with a note saying what was capped."""
    p = _peptide()
    water = boonza.load(DATA / "gmx_amber" / "conf.gro").select("water").clone()
    both = p.copy()
    both.append(water)
    session = viewer.Session(both, whole=False)
    out = session.edit("cap", [], "N")  # every chain: the peptide's end, not the water
    s = session.system
    names = {str(s.residues["name"][int(s.atoms["residue"][a])]) for a in out["made"]}
    assert names == {"ACE"} and "ACE" in out["note"]
    out = session.edit("cap", [], "both")  # that end is capped now; the other still caps
    assert "NME" in out["note"] and "not " in out["note"]
    with pytest.raises(ValueError, match="capped"):
        session.edit("cap", [], "both")


def test_a_cap_stands_where_the_terminus_puts_it():
    """ACE and NME were built along the hydrogen or the OXT they replace, which points
    an sp3 way of its own: the junction came out at 109.5 degrees, where an amide's is
    121, and the cap pointed wherever that atom happened to.  The backbone fixes it --
    at a carbonyl, CA and O leave one slot between them."""
    from boonza.pbc import angles, dihedrals
    from boonza.viewer.edit import _residue_atom, cap, neighbors

    p = _peptide()
    ace, nme = cap(p, 0, "N"), cap(p, 0, "C")
    x = np.asarray(p.positions, float)
    at = lambda r, n: x[_residue_atom(p, r, n)]  # noqa: E731
    for r, cap_res in ((1, ace), (p.nresidues - 2, nme)):
        if str(p.residues["name"][cap_res]) == "ACE":
            c, ch3, o = at(cap_res, "C"), at(cap_res, "CH3"), at(cap_res, "O")
            n, ca = at(r, "N"), at(r, "CA")
            junction, omega, flat = (c, n, ca), (ch3, c, n, ca), (o, c, n, ca)
        else:
            n, ch3 = at(cap_res, "N"), at(cap_res, "CH3")
            c, ca, o = at(r, "C"), at(r, "CA"), at(r, "O")
            junction, omega, flat = (c, n, ch3), (ca, c, n, ch3), (o, c, n, ch3)
        deg = lambda f, v: np.degrees(float(f(*[y[None] for y in v])[0]))  # noqa: E731
        assert abs(deg(angles, junction) - 121.0) < 2.0
        assert abs(abs(deg(dihedrals, omega)) - 180.0) < 2.0
        assert abs(deg(dihedrals, flat)) < 2.0  # a planar amide
    # and it is turned clear of the protein, not into it
    for cap_res in (ace, nme):
        mine = [a for a in p.residue_atoms(cap_res) if int(p.atoms["anum"][a]) > 1]
        joined = {int(p.atoms["residue"][y]) for a in mine for y, _ in neighbors(p, a)}
        others = [a for a in range(p.natoms) if int(p.atoms["anum"][a]) > 1
                  and int(p.atoms["residue"][a]) not in joined]  # fmt: skip
        d = np.linalg.norm(x[mine][:, None, :] - x[others][None, :, :], axis=2)
        assert d.min() > 2.2


def test_a_chain_cut_in_the_middle_caps_the_termini_the_cut_made():
    """Capping worked on the chain's first and last residue, so a cut in the middle --
    which makes two termini of its own -- was capped at the far end of the chain
    instead (on a 435-residue chain, 400 residues from the cut)."""
    from boonza.viewer.edit import _residue_atom, neighbors, pieces

    p = _peptide()
    session = viewer.Session(p, whole=False)
    s = session.system
    aa = [r for r in range(s.nresidues) if _residue_atom(s, r, "CA") >= 0]
    session.edit("bond", [_residue_atom(s, aa[0], "C"), _residue_atom(s, aa[1], "N")], 0)
    s = session.system
    assert [len(x) for x in pieces(s, 0)] == [1, len(aa) - 1]
    out = session.edit("cap", [], "both")
    s = session.system
    caps = sorted({int(s.atoms["residue"][a]) for a in out["made"]})
    assert sorted(str(s.residues["name"][r]) for r in caps) == ["ACE", "ACE", "NME", "NME"]
    # each cap is bonded to one amino acid, and no two residues share a number
    for r in caps:
        joined = {int(s.atoms["residue"][y]) for x in s.residue_atoms(r)
                  for y, _ in neighbors(s, x)} - {r}  # fmt: skip
        assert len(joined) == 1
    resids = [int(s.residues["resid"][r]) for r in range(s.nresidues)]
    assert len(set(resids)) == len(resids)


def test_capping_what_is_picked_caps_that_piece_alone():
    """A pick says which piece to cap: the one its atoms are in, not the chain's end."""
    from boonza.viewer.edit import _residue_atom, pieces

    p = _peptide()
    session = viewer.Session(p, whole=False)
    s = session.system
    aa = [r for r in range(s.nresidues) if _residue_atom(s, r, "CA") >= 0]
    session.edit("bond", [_residue_atom(s, aa[0], "C"), _residue_atom(s, aa[1], "N")], 0)
    s = session.system
    second = pieces(s, 0)[1]
    out = session.edit("cap", [_residue_atom(s, second[0], "CA")], "N")
    s = session.system
    made = {int(s.atoms["residue"][a]) for a in out["made"]}
    assert len(made) == 1
    cap_res = made.pop()
    assert str(s.residues["name"][cap_res]) == "ACE"
    # the piece that was picked, not the one the chain starts with
    assert cap_res > min(r for r in range(s.nresidues) if _residue_atom(s, r, "CA") >= 0)


@pytest.mark.slow
def test_two_residues_become_a_sulfono_gamma_aa_unit():
    """ALA-LEU-PHE-ALA: LEU and PHE become one SGA unit.  LEU's side chain stays
    where it was on the chiral carbon, PHE's rides the sulfonyl, the chain and the
    charge hold, and GAFF2 knows the unit's parent."""
    from scipy.spatial.distance import pdist

    from boonza import gaff, viparr
    from boonza.md.config import DEFAULT_FORCEFIELDS
    from boonza.viewer.edit import _residue_atom, convert_sulfono, neighbors

    p = boonza.peptide("ALFA")
    leu = {
        str(p.atoms["name"][a]): np.array(p.positions[a], float)
        for a in p.residue_atoms(1)
        if str(p.atoms["name"][a]) in ("CB", "CG", "CD1", "CD2")
    }
    r, note = convert_sulfono(p, [2, 1], "inherit")  # order does not matter
    assert note == ""
    assert [str(n) for n in p.residues["name"]] == ["ALA", "SGA", "ALA"]
    names = {str(p.atoms["name"][a]): int(a) for a in p.residue_atoms(r)}
    nb = lambda a: sorted(str(p.atoms["name"][b]) for b, _ in neighbors(p, a))  # noqa: E731
    hs = lambda a: sum(p.atoms["anum"][b] == 1 for b, _ in neighbors(p, a))  # noqa: E731
    assert nb(names["NS"]) == ["CM", "CT", "S1"]  # sulfonylated, tertiary, no H
    assert hs(names["CM"]) == 2 and hs(names["CT"]) == 2  # the carbonyl and CA now CH2
    assert sorted(x for x in nb(names["S1"]) if not x.startswith("H")) == ["C1", "NS", "O1", "O2"]
    # LEU's side chain never moved; PHE's benzyl is on the sulfonyl (7 new carbons)
    for name, xyz in leu.items():
        assert np.allclose(np.array(p.positions[names[name]], float), xyz)
    ring = [
        a
        for a in p.residue_atoms(r)
        if p.atoms["anum"][a] == 6
        and str(p.atoms["name"][a]) not in ("CA", "CM", "CT", "C", "CB", "CG", "CD1", "CD2")
    ]
    assert len(ring) == 7
    # the chain holds together, the charge stays, nothing overlaps
    assert p.find_bond(_residue_atom(p, 0, "C"), names["N"]) is not None
    assert p.find_bond(names["C"], _residue_atom(p, 2, "N")) is not None
    assert int(np.asarray(p.atoms["formal_charge"]).sum()) == 0
    assert pdist(np.asarray(p.positions, float)).min() > 0.8
    # GAFF2: capped, the unit is the one unmatched residue, and its parent is known
    from boonza.viewer.edit import cap

    cap(p, 0, "N")
    cap(p, 0, "C")
    ffs = [viparr.load_forcefield(b) for b, *_ in DEFAULT_FORCEFIELDS]
    (sga,) = [r for r in range(p.nresidues) if str(p.residues["name"][r]) == "SGA"]
    # on glycine's backbone the unit's C side keeps protein types (NS-CT(H2)-C=O is
    # glycine's own backbone), and the N side carries R1, so the group grows one
    # residue N-ward for its cut to keep protein types too (the #164 mechanism)
    assert gaff.find_unmatched(p, ffs) == [[sga - 1, sga]]
    assert gaff.KNOWN_PARENTS["SGA"] == "GLY"
    # the CH2 hydrogens are named for their carbon, and the unit remembers its pair
    # (the caps above moved atoms: the names map is rebuilt)
    names = {str(p.atoms["name"][a]): int(a) for a in p.residue_atoms(sga)}
    h_of = lambda nm: sorted(  # noqa: E731
        str(p.atoms["name"][b]) for b, _ in neighbors(p, names[nm]) if p.atoms["anum"][b] == 1
    )
    assert h_of("CM") == ["HM1", "HM2"] and h_of("CT") == ["HT1", "HT2"]
    marked = np.asarray(p.atoms["sga_pair"])
    assert set(marked[p.residue_atoms(sga)].tolist()) == {"LF"}
    assert set(marked.tolist()) == {"", "LF"}  # nothing else is marked
    # the unit takes the crystals' geometry: its backbone and sulfonyl lie on
    # CRYSTAL_UNIT, which is what puts the sulfur out of the helix rather than
    # down among the hydrogen bonds the alpha backbone keeps there
    from boonza.align import kabsch
    from boonza.viewer.edit import CRYSTAL_UNIT

    q = boonza.peptide("ALFA")
    r2u, _ = convert_sulfono(q, [1, 2], "inherit")
    qn = {str(q.atoms["name"][a]): a for a in q.residue_atoms(r2u)}
    keys = ("N", "CA", "CM", "NS", "CT", "C", "S1")
    T = np.array([CRYSTAL_UNIT[k] for k in keys])
    X = np.array([np.asarray(q.positions[qn[k]], float) for k in keys])
    rot, shift = kabsch(T, X)
    # within the crystals' own unit-to-unit spread (0.26 A); N, CA and C anchor
    # the fit and keep the alpha positions the chain's neighbours expect
    assert float(np.sqrt((((T @ rot.T + shift) - X) ** 2).sum(1).mean())) < 0.3
    crowded = boonza.peptide("APGA")
    convert_sulfono(crowded, [1, 2], "inherit")
    assert pdist(np.asarray(crowded.positions, float)).min() > 0.9

    # a residue carrying an amino acid's name over other atoms (a modified residue,
    # a builder's naming) loses ALL of it: what stays is found by bonds, so no
    # hydrogen named H1 on a side chain survives its carbon (it floated before)
    odd = boonza.peptide("ALFA")
    onames = np.asarray(odd.atoms["name"]).astype(object)
    side = [
        a for a in odd.residue_atoms(2) if str(onames[a]) not in ("N", "CA", "C", "O", "H", "HA")
    ]
    for k, a in enumerate(side, start=1):
        onames[a] = f"C{k}" if odd.atoms["anum"][a] > 1 else f"H{k % 4}"
    odd.atoms["name"] = onames.astype(str)
    ro, _ = convert_sulfono(odd, [1, 2], "Methyl")
    oanum = np.asarray(odd.atoms["anum"])
    assert not [a for a in range(odd.natoms) if oanum[a] == 1 and not neighbors(odd, a)]
    assert len(odd.residue_atoms(ro)) == 33  # Leu + methyl sulfonyl, nothing stranded

    # a second residue without a side chain falls back to methyl, and says so
    g = boonza.peptide("AGGA")
    _, said = convert_sulfono(g, [1, 2], "inherit")
    assert "methyl instead" in said
    # every named sulfonyl builds
    from boonza.viewer.edit import SULFONYL_R2

    for r2 in SULFONYL_R2:
        q = boonza.peptide("AAAA")
        convert_sulfono(q, [1, 2], r2)
        assert str(q.residues["name"][1]) == "SGA"
        assert pdist(np.asarray(q.positions, float)).min() > 0.8, r2
    with pytest.raises(ValueError, match="exactly two"):
        convert_sulfono(boonza.peptide("ALFA"), [1])
    with pytest.raises(ValueError, match="follow each other"):
        convert_sulfono(boonza.peptide("ALFA"), [0, 3])


@pytest.mark.slow
def test_a_run_becomes_sulfono_units_in_a_pattern():
    """Homogeneous: every pair; 1:1: an alpha kept before each unit; 2:1: two kept
    and the unit's carbon turned D.  The terminal OXT keeps its hydrogen, glycine
    quietly keeps its missing configuration, and errors say what to select."""

    from boonza.viewer.edit import convert_sulfono_run, neighbors, stereocentre

    s = boonza.peptide("LFKDEY")
    made, notes = convert_sulfono_run(s, range(6), "inherit", "homogeneous")
    assert [str(x) for x in s.residues["name"]] == ["SGA", "SGA", "SGA"] and made == [0, 1, 2]
    oxt = next(a for a in range(s.natoms) if str(s.atoms["name"][a]) == "OXT")
    assert sum(1 for b, _ in neighbors(s, oxt) if s.atoms["anum"][b] == 1) == 1
    # every unit's sulfonyl stands out of the chain, as the crystals have it:
    # the sulfur sits off the CM-NS-CT plane on the side away from the backbone.
    # Converting every pair on an alpha trace is strained (these need relaxing),
    # so the contacts are not the test -- the geometry at the nitrogen is.
    for u in made:
        nm = {str(s.atoms["name"][a]): int(a) for a in s.residue_atoms(u)}
        p = np.asarray(s.positions, float)
        ns, cm, ct, s1 = p[nm["NS"]], p[nm["CM"]], p[nm["CT"]], p[nm["S1"]]
        assert abs(np.linalg.norm(s1 - ns) - 1.636) < 0.01  # the crystals' N-S
        normal = np.cross(cm - ns, ct - ns)
        normal /= np.linalg.norm(normal)
        tilt = np.degrees(np.arcsin(abs((s1 - ns) @ normal / np.linalg.norm(s1 - ns))))
        assert abs(tilt - 36.7) < 5.0  # and their pyramid, within its sd of 4.3

    s = boonza.peptide("ALFKDEY")
    made, _ = convert_sulfono_run(s, range(7), "inherit", "1:1")
    assert [str(x) for x in s.residues["name"]] == ["ALA", "SGA", "LYS", "SGA", "TYR"]
    assert made == [1, 3]

    s = boonza.peptide("AVLFKDEYW")
    made, _ = convert_sulfono_run(s, range(9), "inherit", "2:1")
    assert [str(x) for x in s.residues["name"]] == ["ALA", "VAL", "SGA", "LYS", "ASP", "SGA",
                                                    "TRP"]  # fmt: skip
    for r in made:  # the chiral carbon turned over: an L amino acid's S became R
        ca = next(a for a in s.residue_atoms(r) if str(s.atoms["name"][a]) == "CA")
        assert stereocentre(s, ca)["cip"] == "R"

    # homogeneous D is homogeneous L's mirror: every unit's carbon turns over, which
    # is what makes an all-foldamer mimetic right-handed where L folds left-handed
    cips = {}
    for pattern in ("homogeneous", "homogeneous-D"):
        q = boonza.peptide("LFKDEY")
        units, _ = convert_sulfono_run(q, range(6), "inherit", pattern)
        ca_of = [next(a for a in q.residue_atoms(u) if str(q.atoms["name"][a]) == "CA")
                 for u in units]  # fmt: skip
        cips[pattern] = [stereocentre(q, a)["cip"] for a in ca_of]
    assert cips["homogeneous"] == ["S", "S", "S"]
    assert cips["homogeneous-D"] == ["R", "R", "R"]

    with pytest.raises(ValueError, match="consecutive run"):
        convert_sulfono_run(boonza.peptide("AAA"), [0, 2], "inherit", "homogeneous")
    with pytest.raises(ValueError, match="keeps 2 alpha residues"):
        convert_sulfono_run(boonza.peptide("AAA"), [0, 1, 2], "inherit", "2:1")
    # the message says what to do instead, since a pair is what a user selects first
    with pytest.raises(ValueError, match="convert this pair on its own"):
        convert_sulfono_run(boonza.peptide("AA"), [0, 1], "inherit", "1:1")


@pytest.mark.slow
def test_a_chain_grows_at_either_end_and_atoms_become_a_residue():
    from boonza import gaff, viparr
    from boonza.md.config import DEFAULT_FORCEFIELDS
    from boonza.viewer import edit
    from boonza.viewer.edit import _residue_atom, dihedral_angle, extend, neighbors

    p = _peptide()
    q = np.asarray(p.atoms["formal_charge"]).copy()  # a topology's: none; as a PDB's would be
    q[_residue_atom(p, 0, "N")] = 1
    q[_residue_atom(p, p.nresidues - 1, "OXT")] = -1
    p.atoms["formal_charge"] = q
    edit.adjust_hydrogens(p, [_residue_atom(p, 0, "N"), _residue_atom(p, p.nresidues - 1, "OXT")])
    before = [str(p.residues["name"][r]) for r in range(p.nresidues)]
    charge = int(p.atoms["formal_charge"].sum())
    extend(p, 0, "C", "TRP")
    extend(p, 0, "N", "GLU")
    extend(p, 0, "N", "PRO")
    names = [str(p.residues["name"][r]) for r in range(p.nresidues)]
    assert names == ["PRO", "GLU", *before, "TRP"]  # the residue table in chain order
    listed = [str(p.residues["name"][r]) for r in dict.fromkeys(p.atoms["residue"].tolist())]
    assert listed == names  # and the file's
    # the termini moved on, charged as they were; GLU's side chain charged
    assert int(p.atoms["formal_charge"].sum()) == charge - 1
    n0 = _residue_atom(p, 0, "N")
    assert int(p.atoms["formal_charge"][n0]) == 1
    assert sum(p.atoms["anum"][b] == 1 for b, _ in neighbors(p, n0)) == 2  # proline's NH2+
    last = p.nresidues - 1
    assert int(p.atoms["formal_charge"][_residue_atom(p, last, "OXT")]) == -1
    assert _residue_atom(p, last - 1, "OXT") < 0
    n1 = _residue_atom(p, 1, "N")
    amide = [str(p.atoms["name"][b]) for b, _ in neighbors(p, n1) if p.atoms["anum"][b] == 1]
    assert amide == ["H"]
    pos = p.positions
    for r in range(p.nresidues - 1):
        c, n = _residue_atom(p, r, "C"), _residue_atom(p, r + 1, "N")
        assert p.find_bond(c, n) is not None
        assert 1.25 < np.linalg.norm(pos[c] - pos[n]) < 1.45
        omega = dihedral_angle(pos, _residue_atom(p, r, "CA"), c, n, _residue_atom(p, r + 1, "CA"))
        assert abs(abs(omega) - 180) < 20
    ffs = [viparr.load_forcefield(b) for b, *_ in DEFAULT_FORCEFIELDS]
    assert not gaff.find_unmatched(p, ffs)
    # a group of a side chain as a residue of its own: at the chain's end, still bonded
    trp = last
    ring = [a for a in p.residue_atoms(trp) if str(p.atoms["name"][a]) in ("CZ2", "HZ2")]
    ce2 = _residue_atom(p, trp, "CE2")
    r = edit.split_residue(p, ring, "x1")
    assert str(p.residues["name"][r]) == "X1" and r == p.nresidues - 1
    assert int(p.residues["chain"][r]) == 0
    assert p.find_bond(ce2, _residue_atom(p, r, "CZ2")) is not None
    # the chain grows on past it, numbered after it
    r = extend(p, 0, "C", "ALA")
    resids = [int(p.residues["resid"][x]) for x in range(p.nresidues)]
    assert len(set(resids)) == len(resids)
    with pytest.raises(ValueError, match="one residue"):
        edit.split_residue(p, [_residue_atom(p, 0, "CA"), _residue_atom(p, 1, "CA")])


def test_extend_and_split_through_the_session():
    p = _peptide()
    session = viewer.Session(p, whole=False)
    n = session.system.nresidues
    ca = _ca(session.system, 0)
    out = session.edit("extend", [ca], {"end": "C", "residue": "ALA"})
    s = session.system
    assert s.nresidues == n + 1
    assert {int(s.atoms["residue"][a]) for a in out["made"]} == {n}
    assert str(s.residues["name"][n]) == "ALA"
    cb = [a for a in out["made"] if str(s.atoms["name"][a]) in ("CB", "HB1")]
    out = session.edit("split", cb, "me")
    assert {str(session.system.atoms["name"][a]) for a in out["made"]} == {"CB", "HB1"}


def test_extending_grows_the_piece_that_was_picked_the_way_it_is_open():
    """Extending worked on the chain's first and last residue, as capping once did: a
    residue picked at a cut grew the far end of the chain.  And the direction had to
    be said, where the pick says it: the residue that starts its piece has the piece
    on its C side, so it grows at N, and the one that ends it at C."""
    from boonza.viewer.edit import _residue_atom, neighbors, open_end, pieces

    def cut(k=1):  # ARG | PRO-ASP, or ARG-PRO | ASP
        session = viewer.Session(_peptide(), whole=False)
        s = session.system
        aa = [r for r in range(s.nresidues) if _residue_atom(s, r, "CA") >= 0]
        session.edit("bond", [_residue_atom(s, aa[k - 1], "C"), _residue_atom(s, aa[k], "N")], 0)
        return session

    def joined(s, r, name):
        a = _residue_atom(s, r, name)
        return {int(s.atoms["residue"][b]) for b, _ in neighbors(s, a)} - {r}

    # the residue after the cut: the new one goes on its N, not on the chain's start
    session = cut()
    s = session.system
    first, second = pieces(s, 0)
    key = (str(s.residues["name"][second[0]]), int(s.residues["resid"][second[0]]))
    n = s.nresidues
    out = session.edit("extend", [_residue_atom(s, second[0], "CA")], {"residue": "ALA"})
    s = session.system
    assert s.nresidues == n + 1 and out["note"] == "N terminus"
    new = {int(s.atoms["residue"][a]) for a in out["made"]}.pop()
    old = next(
        r
        for r in range(s.nresidues)
        if (str(s.residues["name"][r]), int(s.residues["resid"][r])) == key
    )
    assert joined(s, new, "C") == {old}
    assert [len(x) for x in pieces(s, 0)] == [len(first), len(second) + 1]
    # what was made is the piece's new start: the next one carries on the same way
    out = session.edit("extend", out["made"], {"residue": "GLY"})
    assert out["note"] == "N terminus"
    assert [len(x) for x in pieces(session.system, 0)] == [len(first), len(second) + 2]

    # the residue before the cut grows at C
    session = cut(2)
    s = session.system
    first, second = pieces(s, 0)
    out = session.edit("extend", [_residue_atom(s, first[-1], "CA")], {"residue": "SER"})
    assert out["note"] == "C terminus"
    assert [len(x) for x in pieces(session.system, 0)] == [len(first) + 1, len(second)]
    resids = [int(session.system.residues["resid"][r]) for r in range(session.system.nresidues)]
    assert len(set(resids)) == len(resids)
    # a piece of one residue is open both ways, and nothing in it says which
    with pytest.raises(ValueError, match="both ends are open"):
        lone = pieces(session.system, 0)[1][0]
        session.edit("extend", [_residue_atom(session.system, lone, "CA")], {"residue": "ALA"})

    # an end said outright is the picked piece's, not the chain's
    session = cut()
    s = session.system
    first, second = pieces(s, 0)
    session.edit("extend", [_residue_atom(s, second[-1], "CA")], {"end": "N", "residue": "ALA"})
    assert [len(x) for x in pieces(session.system, 0)] == [len(first), len(second) + 1]

    # two open ends and a pick at neither: a question, not a guess
    session = viewer.Session(_peptide(), whole=False)
    s = session.system
    run = pieces(s, 0)[0]
    with pytest.raises(ValueError, match="both ends are open"):
        session.edit("extend", [_residue_atom(s, run[1], "CA")], {"residue": "ALA"})
    # capped at one end, there is one way left, whatever is picked
    session.edit("cap", [_residue_atom(s, run[0], "CA")], "N")
    s = session.system
    run = pieces(s, 0)[0]
    assert open_end(s, run, {run[1]}) == "C" and open_end(s, run) == "C"
    with pytest.raises(ValueError, match="bonded on already"):
        open_end(s, run, {run[0]})


def test_an_edit_drops_the_force_field_the_file_came_with(tmp_path):
    """Atoms added to a parameterized structure have no parameters: saved with the old
    force field, the MAE read back failed ("Missing vdw parameter with name ''")."""
    import warnings

    p = _peptide()
    assert "nonbonded" in p.table_names
    session = viewer.Session(p, whole=False)
    session.edit("residue", [_ca(session.system, 0)], {"name": "ARN"})
    assert "nonbonded" in session.system.table_names  # a relabeling keeps it
    session.edit("extend", [_ca(session.system, 0)], {"end": "C", "residue": "ALA"})
    assert not session.system.table_names
    boonza.save(session.system, tmp_path / "edited.mae")
    assert boonza.load(tmp_path / "edited.mae").natoms == session.system.natoms
    session.undo()
    assert "nonbonded" in session.system.table_names  # the version undone to has its own

    # the writer refuses a force field that misses atoms; the reader takes a file
    # written that way (by the viewer before) without its force field
    from boonza.viewer.edit import extend

    bad = _peptide()
    extend(bad, 0, "C", "ALA")
    with pytest.raises(ValueError, match="no vdW parameters"):
        boonza.save(bad, tmp_path / "bad.mae")
    boonza.save(_peptide(), tmp_path / "ok.mae")
    text = (tmp_path / "ok.mae").read_text(encoding="utf-8")
    head, sites = text.split("ffio_sites[", 1)
    lines = sites.split("\n")
    k = next(i for i, line in enumerate(lines) if line.strip().startswith("1 atom"))
    lines[k] = " ".join(lines[k].split()[:-1]) + ' ""'
    (tmp_path / "old.mae").write_text(head + "ffio_sites[" + "\n".join(lines), encoding="utf-8")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        old = boonza.load(tmp_path / "old.mae")
    assert old.natoms == _peptide().natoms and not old.table_names
    assert any("no vdW type" in str(w.message) for w in caught)


def _ca(s, r):
    from boonza.viewer.edit import _residue_atom

    return _residue_atom(s, r, "CA")


@pytest.mark.slow
def test_geometry_edits_redo_and_constraints(served):
    from boonza.viewer.edit import bond_angle

    s = boonza.from_smiles("CCCO")
    session = viewer.Session(s)
    get, post = served(session)
    c = [int(x) for x in np.flatnonzero(s.atoms["anum"] > 1)]
    out = post("api/set_distance", {"atoms": c[1:3], "value": 1.7})[1]
    assert out["value"] == pytest.approx(1.7, abs=1e-3) and not out["topology"]
    out = post("api/set_angle", {"atoms": c[:3], "value": 125})[1]
    assert out["value"] == pytest.approx(125, abs=1e-2)
    assert bond_angle(session.system.positions, *c[:3]) == pytest.approx(125, abs=1e-2)
    xyz = session.system.positions[[0]] + 1.0
    post("api/set_positions", {"atoms": [0], "xyz": xyz.ravel().tolist()})
    assert np.allclose(session.system.positions[0], xyz[0])
    post("api/undo", {})
    assert not np.allclose(session.system.positions[0], xyz[0])
    post("api/redo", {})
    assert np.allclose(session.system.positions[0], xyz[0])
    assert post("api/redo", {})[0] == 400  # nothing left to redo

    # constraints: fixed heavy atoms stay exactly, tethered ones barely move; their
    # hydrogens are never held
    p = viewer.Session(_peptide(), cg=False)
    before = p.system.positions.copy()
    fixed = p.system.select("resid 1").ids.tolist()
    heavy = p.system.select("resid 1 and not hydrogen").ids.tolist()
    tethered = p.system.select("resid 3 and not hydrogen").ids.tolist()
    out = p.minimize(fixed=fixed, tethered=tethered)
    assert out["mobile"] == "constraints" and out["fixed_atoms"] == len(heavy) < len(fixed)
    assert np.allclose(p.system.positions[heavy], before[heavy])
    hs = sorted(set(fixed) - set(heavy))
    assert not np.allclose(p.system.positions[hs], before[hs])
    assert out["energy_after"] < out["energy_before"]


def test_align_models(served, tmp_path):
    s = boonza.load(DATA / "1LYZ.cif")
    moved = _rotated(s, 1.1, [30.0, -12.0, 4.0])
    boonza.save(moved, tmp_path / "moved.pdb")
    v = viewer.from_paths([DATA / "1LYZ.cif", tmp_path / "moved.pdb"])
    get, post = served(v)
    for method in ("matchmaker", "superpose", "cealign"):
        status, out = post("api/align", {"m": 1, "ref": 0, "method": method})
        assert status == 200 and out["rmsd"] < 0.05 and out["pairs"] > 100, (method, out)
    ca = s.select("name CA").ids
    assert np.allclose(v.session(1).system.positions[ca], s.positions[ca], atol=0.05)
    assert post("api/align", {"m": 1, "ref": 0, "method": "nope"})[0] == 400
    # part of each, chosen: a residue range, or atom for atom in order
    boonza.save(_rotated(s, 0.7, [5.0, 9.0, -3.0]), tmp_path / "moved.pdb")
    v = viewer.from_paths([DATA / "1LYZ.cif", tmp_path / "moved.pdb"])
    get, post = served(v)
    part = {"sel": "resid 10 to 60 and name CA", "ref_sel": "resid 10 to 60 and name CA"}
    for method in ("superpose", "cealign", "pair"):
        status, out = post("api/align", {"m": 1, "ref": 0, "method": method, **part})
        assert status == 200 and out["rmsd"] < 0.05 and 40 <= out["pairs"] <= 51, (method, out)
    assert np.allclose(v.session(1).system.positions[ca], s.positions[ca], atol=0.05)
    short = {**part, "ref_sel": "resid 10 to 59 and name CA"}
    status, out = post("api/align", {"m": 1, "ref": 0, "method": "pair", **short})
    assert status == 400 and "as many atoms" in out["error"]
    nothing = {"m": 1, "ref": 0, "method": "superpose", "sel": "resid 9999"}
    assert post("api/align", nothing)[0] == 400


def test_ligand_2d_and_isolated_profile(served):
    s = boonza.load(DATA / "1HHO.pdb")
    session = viewer.Session(s, ligand="resname HEM and chain A")
    get, post = served(session)
    status, _, body = get("api/ligand2d?dark=1")
    out = json.loads(body)
    assert (
        status == 200 and out["svg"].startswith("<?xml") and len(out["atoms"]) == len(out["coords"])
    )
    assert out["name"].startswith("HEM")
    # a molecule alone: the "isolated" curve is its own energy (here, the whole molecule)
    from boonza.viewer.edit import dihedral_scan

    b = boonza.from_smiles("CCCC")
    c = [int(x) for x in np.flatnonzero(b.atoms["anum"] == 6)]
    alone = viewer.Session(b)
    if not _amber_tools():
        pytest.skip("AmberTools (GAFF2) not installed")
    scan = dihedral_scan(b, *c, alone._parameterized(), step=30, alone=list(range(b.natoms)))
    assert np.allclose(scan["isolated"], scan["total"], atol=1e-3)


# --- the Python console and sessions ------------------------------------------------------


def test_python_console(served, tmp_path):
    a = tmp_path / "a.pdb"
    boonza.save(boonza.load(DATA / "1LYZ.cif"), a)
    v = viewer.from_paths([a, DATA / "1HHO.pdb"])
    get, post = served(v)
    status, out = post("api/python", {"code": "model0.natoms"})
    assert status == 200 and out["output"].strip() == str(boonza.load(a).natoms)
    # a line that moves a model: the page hears of it, and Undo puts it back
    before = v.session(0).system.positions.copy()
    out = post("api/python", {"code": "m.positions = m.positions + 1.0", "m": 0})[1]
    assert out["changed"] == [{"m": 0, "topology": False}]
    assert np.allclose(v.session(0).system.positions, before + 1)
    post("api/undo", {"m": 0})
    assert np.allclose(v.session(0).system.positions, before)
    # names stay from line to line; view asks the page for things; errors come back as text
    post("api/python", {"code": "x = m.select('name CA')"})
    out = post(
        "api/python", {"code": "view.select(x); view.color('resname HEM', 'cyan', model=1)"}
    )[1]
    assert [a["do"] for a in out["actions"]] == ["select", "color"]
    assert len(out["actions"][0]["ids"]) == len(v.session(0).system.select("name CA"))
    assert out["actions"][1]["m"] == 1
    out = post("api/python", {"code": "sel", "m": 0, "sel": [0, 1, 2]})[1]
    assert "AtomSel" in out["output"]
    assert "ZeroDivisionError" in post("api/python", {"code": "1/0"})[1]["output"]
    assert post("api/python", {"code": "models['1HHO.pdb'].natoms"})[1]["output"].strip() == "2396"
    # only the page the server wrote may change things
    assert post("api/python", {"code": "1"}, token="nope")[0] == 403
    assert post("api/undo", {"m": 0}, token="")[0] == 403


def test_script_runs_through_the_console(tmp_path):
    """boonza view --script: the server holds the file and runs it when the page asks,
    and tells the page its name; it needs the console, so this machine alone."""
    import json
    import threading
    import urllib.request

    look = tmp_path / "look.py"
    look.write_text("ca = m.select('name CA')\nview.show(ca, style='spheres')\n"
                    "view.color(ca, 'cyan')\nprint(len(ca))\n")  # fmt: skip
    system = boonza.load(DATA / "1LYZ.cif")
    server = viewer.make_server(viewer.Session(system), port=0, script=look)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}/"
        page = urllib.request.urlopen(base).read().decode()
        assert '<meta name="boonza-script" content="look.py">' in page
        token = page.split('name="boonza-token" content="')[1].split('"')[0]
        req = urllib.request.Request(
            base + "api/python", json.dumps({"script": True, "code": "1/0"}).encode(),
            {"Content-Type": "application/json", "X-Boonza-Token": token})  # fmt: skip
        out = json.load(urllib.request.urlopen(req))
        assert out["output"].strip() == str(len(system.select("name CA")))  # not the page's code
        assert [a["do"] for a in out["actions"]] == ["show", "color"]
        assert out["actions"][0]["style"] == "spheres"
    finally:
        server.shutdown()
        server.server_close()
    with pytest.raises(ValueError, match="this machine alone"):
        viewer.make_server(viewer.Session(system), host="0.0.0.0", port=0, script=look)
    plain = viewer.make_server(viewer.Session(system), port=0)
    try:
        assert plain.RequestHandlerClass.script is None
    finally:
        plain.server_close()


def test_python_needs_localhost():
    server = viewer.make_server(
        viewer.Session(boonza.load(DATA / "1LYZ.cif")), port=0, python=False
    )
    try:
        assert server.RequestHandlerClass.console is None
    finally:
        server.server_close()
    server = viewer.make_server(viewer.Session(boonza.load(DATA / "1LYZ.cif")), port=0)
    try:
        assert server.RequestHandlerClass.console is not None  # 127.0.0.1 by default
    finally:
        server.server_close()


def test_session_round_trip(served, tmp_path):
    a = tmp_path / "a.pdb"
    boonza.save(boonza.load(DATA / "1HHO.pdb"), a)
    v = viewer.from_paths([a, make_cavity(tmp_path / "cavity")])
    get, post = served(v)
    post("api/set_positions", {"m": 0, "atoms": [0], "xyz": [1.0, 2.0, 3.0]})  # an edit, unsaved
    page = {"camera": {"distance": 42}, "models": {"0": {"shown": True}}}
    status, out = post("api/save_session", {"path": str(tmp_path / "work"), "page": page})
    assert status == 200 and out["path"].endswith("work.bview")
    w = viewer.from_paths([tmp_path / "work.bview"])
    assert [m.name for m in w.models] == [m.name for m in v.models]
    assert np.allclose(w.session(0).system.positions[0], [1, 2, 3])  # the edit came along
    assert w.page["camera"]["distance"] == 42 and w.page["indices"] == list(range(len(v.models)))
    pocket = next(k for k, m in enumerate(w.models) if m.name == "pocket 1")
    assert w.session(pocket).radii is not None  # spheres stay spheres
    assert get("api/models")[0] == 200


# --- bond orders, atom information, the coarse-grained cartoon --------------------------


@pytest.mark.parametrize("smiles", [
    "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",
    "CC(=O)Oc1ccccc1C(=O)O", "N#Cc1ccccc1", "C#CCO", "CS(=O)(=O)Nc1ccccc1",
    "O=[N+]([O-])c1ccccc1", "C=CC(=O)N", "c1ccncc1C(=O)[O-]",
])  # fmt: skip
def test_guess_bond_orders(smiles):
    def per_atom(s):
        t = np.zeros(s.natoms)
        for i, j, o in zip(s.bonds["i"], s.bonds["j"], s.bonds["order"], strict=True):
            t[i] += o
            t[j] += o
        return t

    def same(mol, got, want, which):
        # per element: a nitro group's two oxygens are one N=O and one N-O either way
        # round, and which is which follows the conformer
        z = np.asarray(mol.atoms["anum"])[which]
        return sorted(zip(z, got[which], strict=True)) == sorted(zip(z, want[which], strict=True))

    # with hydrogens, and without (as a crystal structure has them): every heavy atom
    # gets back its total bond order, whichever Kekule structure the rings take
    s = boonza.from_smiles(smiles)
    want, heavy = per_atom(s), np.asarray(s.atoms["anum"]) > 1
    s.bonds["order"] = np.ones(s.nbonds, np.int64)
    assert boonza.guess_bond_orders(s) > 0
    assert same(s, per_atom(s), want, heavy)
    t = boonza.from_smiles(smiles)
    keep = np.flatnonzero(np.asarray(t.atoms["anum"]) > 1)
    nh = np.zeros(t.natoms)
    for i, j in zip(t.bonds["i"], t.bonds["j"], strict=True):
        nh[j] += t.atoms["anum"][i] == 1
        nh[i] += t.atoms["anum"][j] == 1
    u = t.clone(keep)
    u.bonds["order"] = np.ones(u.nbonds, np.int64)
    boonza.guess_bond_orders(u)
    assert same(u, per_atom(u), (per_atom(t) - nh)[keep], slice(None))
    assert boonza.guess_bond_orders(u) == 0  # orders there already: left alone


def test_bond_orders_of_one_molecule_beside_another_that_has_them():
    # a ligand parametrized without orders, in a run whose protein carries its own:
    # the ligand is guessed, what has orders is not touched, and water has none to guess
    s = boonza.from_smiles("CC(=O)Nc1ccccc1")
    kept = np.asarray(s.bonds["order"]).copy()
    skatole = boonza.from_smiles("Cc1c[nH]c2ccccc12")
    skatole.bonds["order"] = np.ones(skatole.nbonds, np.int64)
    s.append(skatole)
    s.append(boonza.from_smiles("O"))
    assert boonza.guess_bond_orders(s) == 4  # the indole's double bonds
    assert (np.asarray(s.bonds["order"])[: len(kept)] == kept).all()
    assert boonza.guess_bond_orders(s) == 0


def test_bond_orders_of_a_crystal_structure():
    s = boonza.load(DATA / "1HHO.pdb")
    session = viewer.Session(s)
    assert session.guessed_orders > 400  # backbone carbonyls, rings, heme

    def order(sel_i, sel_j):
        a, b = s.select(sel_i).ids[0], s.select(sel_j).ids[0]
        return s.find_bond(int(a), int(b)).order

    assert order("resid 1 and chain A and name C", "resid 1 and chain A and name O") == 2
    phe = int(s.select("resname PHE and name CG").ids[0])
    r = int(s.atoms["residue"][phe])
    ring = [f"residue {r} and name {n}" for n in ("CG", "CD1", "CE1", "CZ", "CE2", "CD2")]
    orders = [order(ring[k], ring[(k + 1) % 6]) for k in range(6)]
    assert sorted(orders) == [1, 1, 1, 2, 2, 2]  # a Kekule ring


def test_atom_information(served):
    g = DATA / "gmx_amber"
    s = boonza.load(g / "topol.top", coordinates=g / "conf.gro")
    get, post = served(viewer.Session(s))
    info = json.loads(get("api/atom?a=4")[2])
    assert info["index"] == 4 and info["force_field"] == "file"
    assert info["charge"] == pytest.approx(float(s.atoms["charge"][4]), abs=1e-4)
    assert info["sigma"] > 1 and info["epsilon"] > 0 and info["type"]
    bare = viewer.Session(boonza.load(DATA / "1LYZ.cif"))
    assert "charge" not in bare.atom_info(0)  # no force field until one is assigned


def test_coarse_grained_secondary_structure():
    sirah = viewer.Session(boonza.load(DATA / "sirah/crambin_cg.dms.gz"))
    ss = "".join(x or "-" for x in sirah.ss(0))
    assert "HHHHHHHHH" in ss and "EEE" in ss  # crambin: two helices, a small sheet
    cg = viewer.Session(boonza.load(DATA / "martini/2TRX/cg.pdb.gz"))
    aa = viewer.Session(boonza.load(DATA / "2TRX.pdb"))
    a, c = [x for x in aa.ss(0) if x], [x for x in cg.ss(0) if x]
    n = min(len(a), len(c))
    assert sum(x == y for x, y in zip(a[:n], c[:n], strict=True)) / n > 0.7  # DSSP on the atoms


def test_export_writes_what_the_server_answers(tmp_path):
    from boonza.viewer.export import export

    s = boonza.load(DATA / "1FNA.pdb")
    v = viewer.Viewer([viewer.Model("1FNA", lambda: viewer.Session(s, title="1FNA"))], title="1FNA")
    got = export(v, tmp_path)
    assert got["models"] == 1 and got["frames"] == 1
    assert 'name="boonza-static"' in (tmp_path / "index.html").read_text(encoding="utf-8")
    assert (tmp_path / "main.js").is_file()
    listing = json.loads((tmp_path / "data/models.json").read_text(encoding="utf-8"))
    assert listing["static"] and listing["models"][0]["name"] == "1FNA"
    topo = json.loads((tmp_path / "data/topology-m0.json").read_text(encoding="utf-8"))
    assert topo["natoms"] == s.natoms
    assert all("ids" in rep for rep in topo["reps"])
    blob = np.fromfile(tmp_path / "data/frame-m0-i0.bin", "<f4")
    assert blob.size == 3 * s.natoms + 9  # positions, then the box
    np.testing.assert_allclose(blob[:-9].reshape(-1, 3), s.positions, atol=1e-3)


def test_sizes_set_radii_by_selection():
    s = boonza.load(DATA / "1FNA.pdb")
    topo = viewer.Session(s, sizes={"name CA": 0.25}).topology()
    ca = s.select("name CA").ids
    assert np.allclose(np.asarray(topo["atoms"]["radius"])[ca], 0.25)


def test_surface_charges_and_hydrophobicity():
    from boonza.viewer.properties import charges, hydrophobicity

    s = boonza.load(DATA / "1FNA.pdb")  # no partial or formal charges: the pH-7 template
    q = charges(s)
    names = [str(x) for x in s.atoms["name"]]
    rnames = [str(s.residues["name"][r]) for r in s.atoms["residue"]]
    asp = [a for a in range(s.natoms) if rnames[a] == "ASP" and names[a] in ("OD1", "OD2")]
    assert asp and np.allclose(q[asp], -0.5)
    lys = [a for a in range(s.natoms) if rnames[a] == "LYS" and names[a] == "NZ"]
    assert lys and np.allclose(q[lys], 1)
    h = hydrophobicity(s, q)
    leu = [a for a in range(s.natoms) if rnames[a] == "LEU" and names[a] in ("CD1", "CD2")]
    assert leu and np.all(h[leu] == 1)
    assert np.all(h[asp] == -1)
    # beads without a topology: the charged side-chain bead (Martini 2 and 3 alike)
    s = boonza.load(DATA / "martini" / "2TRX" / "cg.pdb.gz")
    q = charges(s, cg=True)
    names = [str(x) for x in s.atoms["name"]]
    rnames = [str(s.residues["name"][r]) for r in s.atoms["residue"]]
    for res, bead, charge in (("ASP", "SC1", -1), ("GLU", "SC1", -1), ("LYS", "SC2", 1)):
        here = [a for a in range(s.natoms) if rnames[a] == res and names[a] == bead]
        assert here and np.all(q[here] == charge)
    assert np.count_nonzero(q) == sum(r in ("ASP", "GLU", "LYS", "ARG") for r in s.residues["name"])


def test_memory_trajectory_and_frame_links():
    s = boonza.load(DATA / "1FNA.pdb")
    pos = np.asarray(s.positions, float)
    traj = viewer.MemoryTrajectory(np.array([pos, pos + 1.0]))
    session = viewer.Session(s, traj, whole=False)
    assert session.nframes == 2
    np.testing.assert_allclose(session.frame(1)[0], pos + 1.0, atol=1e-4)
    m = viewer.Model("site", lambda: session, frame={"model": "frames", "i": 1})
    assert m.info()["frame"] == {"model": "frames", "i": 1}


def test_a_model_swatch_apart_from_its_protein():
    s = boonza.load(DATA / "1FNA.pdb")
    m = viewer.Model("pocket 1", lambda: viewer.Session(s), color="gray", swatch="cyan")
    assert (m.info()["color"], m.info()["swatch"]) == ("gray", "cyan")
    assert "swatch" not in viewer.Model("apo", lambda: viewer.Session(s)).info()


def _bonded(topo, a: int) -> set[int]:
    """The atoms bonded to ``a`` in a topology the page was sent."""
    b = topo["bonds"]
    pairs = zip(b["i"], b["j"], strict=True) if isinstance(b, dict) else [x[:2] for x in b]
    return {j if i == a else i for i, j in pairs if a in (i, j)}


@pytest.mark.slow
def test_caps_and_new_residues_make_flat_trans_amides():
    """ACE, NME and an added residue each make a peptide bond: trans, and flat with its
    N-H and C=O -- the hydrogen included, which was grown tetrahedrally and stood up
    to 0.65 A out of the plane, its O=C-N-H anywhere between 40 and 140 degrees off.
    A peptide of one residue is capped like any other (it used to stop: nothing
    outside the residue to turn the cap away from)."""
    from boonza import pbc
    from boonza.viewer import edit

    def off(s, *atoms):  # degrees from 180
        x = np.asarray(s.positions, float)
        got = np.degrees(pbc.dihedrals(*(x[a][None] for a in atoms))[0])
        return abs(got % 360.0 - 180.0)

    def height(s, n):  # of a nitrogen above the plane of its three neighbours
        x = np.asarray(s.positions, float)
        a, b, c = (x[k] for k in s.bonded_atoms(n).tolist())
        normal = np.cross(b - a, c - a)
        return abs((x[n] - a) @ normal) / np.linalg.norm(normal)

    def amide(s, r):  # the bond from residue r to r + 1: CA, C, O and N, CA or CH3, H
        at = lambda k, *names: next(  # noqa: E731
            (int(a) for a in s.residue_atoms(k) for n in names if s.atoms["name"][a] == n), None
        )
        return (at(r, "CA", "CH3"), at(r, "C"), at(r, "O"),
                at(r + 1, "N"), at(r + 1, "CA", "CH3"), at(r + 1, "H"))  # fmt: skip

    def flat(s, r, within=1.5):
        ca, c, o, n, ca2, h = amide(s, r)
        assert off(s, ca, c, n, ca2) < 1.5, "omega"
        if h is not None:  # proline has none
            assert off(s, o, c, n, h) < within, "O=C-N-H"
            assert height(s, n) < 0.02, "N out of its plane"

    for seq in ("A", "G", "P", "WGK", "PAP"):
        for conformation in ("helix", "extended"):
            v = viewer.Viewer([])
            v.build_peptide(seq, conformation)
            s = v.models[0].load().system
            edit.cap(s, 0, "N")
            edit.cap(s, 0, "C")
            names = [str(x) for x in s.residues["name"]]
            assert names[0] == "ACE" and names[-1] == "NME"
            flat(s, 0)
            flat(s, s.nresidues - 2)
    for end in ("N", "C"):
        for new in ("ALA", "TRP", "GLY"):
            v = viewer.Viewer([])
            v.build_peptide("AKD", "helix")
            s = v.models[0].load().system
            edit.extend(s, 0, end, new)
            # the hydrogen is in its nitrogen's plane; the carbonyl it faces is a
            # fitted residue's, a few degrees off that plane (it was 64 off before)
            flat(s, 0 if end == "N" else s.nresidues - 2, within=8.0)


def test_an_empty_view_builds_a_peptide(served):
    """The Protein Builder had nothing to start from: Mutate, Extend and Caps all need a
    residue.  A sequence is one now, in the backbone asked for, protonated as a file's
    structure is, so the force field matches it and the builder's edits apply to it."""
    from boonza import pbc
    from boonza.build import CONFORMATIONS

    get, post = served(viewer.Viewer([]))
    status, out = post("api/build", {"sequence": "a kd", "conformation": "extended",
                                     "centre": [5, 6, 7]})  # fmt: skip
    assert status == 200 and out["added"] == [0] and out["models"][0]["group"] == "built"
    assert out["models"][0]["name"] == "peptide AKD"
    topo = json.loads(get("api/topology?m=0")[2])
    assert topo["residues"]["name"] == ["ALA", "LYS", "ASP"]
    assert topo["reps"] == [{"sel": "all", "style": "ballstick", "color": "element"}]
    pos = np.frombuffer(get("api/frame?m=0&i=0")[2], "<f4").reshape(-1, 3)
    assert np.allclose(pos.mean(0), [5, 6, 7], atol=1e-3)
    names = topo["atoms"]["name"]
    assert {"H1", "H2", "H3", "OXT", "HZ3"} <= set(names)  # NH3+, COO-, Lys charged
    # the backbone asked for: phi and psi of the middle residue
    by = {(r, n): k for k, (r, n) in enumerate(zip(topo["atoms"]["residue"], names, strict=True))}

    def off(want, *keys):  # degrees between a dihedral and what it should be
        got = np.degrees(pbc.dihedrals(*(pos[by[k]].astype(float)[None] for k in keys))[0])
        return abs((got - want + 180.0) % 360.0 - 180.0)

    phi, psi = CONFORMATIONS["extended"]
    assert off(phi, (0, "C"), (1, "N"), (1, "CA"), (1, "C")) < 15
    assert off(psi, (1, "N"), (1, "CA"), (1, "C"), (2, "N")) < 15
    # and the builder goes on from it: one more residue at the C terminus
    last = [k for k, r in enumerate(topo["atoms"]["residue"]) if r == 2]
    status, out = post("api/edit", {"m": 0, "op": "extend", "atoms": last[:1],
                                    "value": {"end": "C", "residue": "GLY"}})  # fmt: skip
    assert status == 200
    assert json.loads(get("api/topology?m=0")[2])["residues"]["name"] == ["ALA", "LYS", "ASP",
                                                                           "GLY"]  # fmt: skip
    # one letter is a peptide too, and both ends at once: the N-terminal template it is
    # protonated by has no OXT, and the bond from C to it was dropped as one too many
    for letter, name in (("A", "ALA"), ("G", "GLY"), ("P", "PRO")):
        k = post("api/build", {"sequence": letter})[1]["added"][0]
        one = json.loads(get(f"api/topology?m={k}")[2])
        at = {n: i for i, n in enumerate(one["atoms"]["name"])}
        assert one["residues"]["name"] == [name]
        assert _bonded(one, at["C"]) == {at["CA"], at["O"], at["OXT"]}
        assert one["atoms"]["charge"][at["OXT"]] == -1
    # and it grows from there
    status, out = post("api/edit", {"m": k, "op": "extend", "atoms": [0],
                                    "value": {"end": "C", "residue": "ALA"}})  # fmt: skip
    assert status == 200, out
    assert json.loads(get(f"api/topology?m={k}")[2])["residues"]["name"] == ["PRO", "ALA"]
    # what cannot be built says why
    for body, why in (
        ({"sequence": "AXB"}, "not one of the twenty amino acids: B X"),
        ({"sequence": "  "}, "give a sequence"),
        ({"sequence": "AK", "conformation": "coil"}, "conformation must be"),
    ):
        status, out = post("api/build", body)
        assert status == 400 and why in out["error"], out


def test_an_empty_view_builds_molecules(served):
    get, post = served(viewer.Viewer([]))
    assert json.loads(get("api/models")[2])["models"] == []
    assert _parser().parse_args(["view"]).paths == []
    status, out = post("api/build", {"smiles": "c1ccccc1O", "centre": [1, 2, 3]})
    assert status == 200 and out["added"] == [0] and out["models"][0]["group"] == "built"
    pos = np.frombuffer(get("api/frame?m=0&i=0")[2], "<f4").reshape(-1, 3)
    assert np.allclose(pos.mean(0), [1, 2, 3], atol=1e-3)
    mols = json.loads(get("api/smiles?m=0")[2])["molecules"]
    assert [x["smiles"] for x in mols] == ["Oc1ccccc1"]
    # a second molecule into the same model: a residue number of its own, its own SMILES
    acid = {"smiles": "CC(=O)O", "centre": [9, 0, 0]}
    out = post("api/edit", {"m": 0, "op": "molecule", "value": acid})[1]
    topo = json.loads(get("api/topology?m=0")[2])
    assert len(set(topo["residues"]["resid"])) == 2
    mols = json.loads(get(f"api/smiles?m=0&sel={out['natoms'] - 1}")[2])["molecules"]
    assert [x["smiles"] for x in mols] == ["CC(=O)O"]
    assert len(json.loads(get("api/smiles?m=0")[2])["molecules"]) == 2
    # built: every atom drawn, hydrogens too
    assert topo["reps"] == [{"sel": "all", "style": "ballstick", "color": "element"}]


def test_building_edits_make_no_component_of_their_own(tmp_path):
    """Every edit that builds appends a fragment and folds its atoms into the structure.
    The fragment goes into the ct that is already there, so nothing is created to be
    left behind: a file saved with such shells reads as several molecules, and
    `boonza swim` counted them as ligands."""
    from boonza.viewer import edit

    s = boonza.from_smiles("CCO")
    assert s.ncts == 1
    h = [b for b, _ in edit.neighbors(s, 0) if s.atoms["anum"][b] == 1][0]
    edit.attach(s, 0, h, "C")  # grow a methyl: no ct made, so none to prune
    assert s.ncts == 1
    edit.add_molecule(s, "c1ccccc1", np.array([9.0, 0.0, 0.0]))
    assert s.ncts == 1  # a molecule built beside it joins the same entry
    added = edit.add_molecule(s, "CCN", np.array([0.0, 9.0, 0.0]))
    s.delete_atoms(added)  # added, then deleted again
    assert (s.ncts, [len(c.atoms) for c in s.cts]) == (1, [s.natoms])

    protein = boonza.load(DATA / "1LYZ.cif")
    for op, args in ((edit.mutate, (5, "ALA")), (edit.extend, (0, "C", "GLY"))):
        one = protein.clone()
        op(one, *args)
        assert one.ncts == 1, op.__name__

    session = viewer.Session(boonza.from_smiles("CCO"))
    before = session.system.natoms
    session.edit("molecule", value={"smiles": "CC(=O)O", "centre": [9, 0, 0]})
    session.edit("delete", list(range(before, session.system.natoms)))
    assert session.system.ncts == 1
    path = tmp_path / "edited.dms"
    boonza.save(session.system, path)
    assert boonza.load(path).ncts == 1  # and the file says so too


def test_delete_from_a_trajectory_and_from_points(tmp_path):
    s = boonza.load(DATA / "1LYZ.cif")
    path = tmp_path / "moved.dcd"
    with boonza.open_writer(path, s.natoms) as w:
        for shift in ([0, 0, 0], [3, 0, 0]):
            w.write(s.positions + shift)
    session = viewer.Session(s, boonza.open_trajectory(path, s), whole=False)
    gone = s.select("resid 20").ids
    out = session.edit("delete", gone.tolist())
    keep = np.setdiff1d(np.arange(s.natoms), gone)
    assert out["natoms"] == len(keep) and set(out["picked"]) == {-1}
    pos, _ = session.frame(1)
    assert np.allclose(pos, s.positions[keep] + [3, 0, 0], atol=1e-3)  # the file is untouched
    session.undo()
    assert session.system.natoms == s.natoms and session.frame(1)[0].shape == (s.natoms, 3)
    with pytest.raises(ValueError, match="every atom"):
        session.edit("delete", list(range(s.natoms)))

    points = viewer.outputs.sphere_session(np.eye(3) * 4, np.array([1.0, 2.0, 3.0]), [], "red")
    points.edit("delete", [1])
    assert points.system.natoms == 2 and points.radii.tolist() == [1.0, 3.0]


def test_hydrogens_get_names_of_their_own():
    from boonza.viewer import edit

    assert edit._free_h_name({"H1"}, "") == "H2"
    assert edit._free_h_name({"HD11", "HD12"}, "D11") not in {"HD11", "HD12"}
    # a backbone N left without its peptide bond wants two hydrogens: both named apart
    s = boonza.load(DATA / "1LYZ.cif")
    n = int(s.select("resid 21 and name N").ids[0])
    index = edit.delete(s, s.select("resid 20").ids)
    n = int(index[n])
    edit.adjust_hydrogens(s, [n])
    hs = [b for b, _ in edit.neighbors(s, n) if s.atoms["anum"][b] == 1]
    names = [str(x) for x in s.atoms["name"][s.residue_atoms(int(s.atoms["residue"][n]))]]
    assert len(hs) == 2 and len(names) == len(set(names))
    # a structure without hydrogens gets none from an edit
    s = boonza.load(DATA / "1LYZ.cif")
    session = viewer.Session(s)
    session.edit("delete", s.select("resid 20").ids.tolist(), hydrogens=True)
    assert not (np.asarray(session.system.atoms["anum"]) == 1).any()


def test_clean_up_relaxes_a_molecule():
    s = boonza.from_smiles("CCO")
    pos = np.array(s.positions)
    pos[1] += [0.8, 0, 0]  # a C-C bond stretched
    s.positions = pos
    session = viewer.Session(s)
    out = session.edit("cleanup", [])
    assert out["molecules"] == 1 and out["forcefield"] == "MMFF94"
    p = session.system.positions
    assert abs(np.linalg.norm(p[0] - p[1]) - 1.51) < 0.05


@pytest.mark.slow
@pytest.mark.parametrize("path", ["1LYZ.pdb", "2TRX.pdb", "1FNA.pdb"])
def test_hydrogens_from_the_templates_parameterize(path):
    """A crystal structure (no hydrogens, alternate locations, distorted geometry,
    unresolved side chains) takes ff19SB after Add Hydrogens."""
    from boonza.viewer import edit

    s = boonza.load(DATA / path)
    out = edit.protonate(s)
    assert out["hydrogens"] > 600 and not out["incomplete"]
    names = [str(x) for x in s.atoms["name"]]
    first = s.residue_atoms(0)
    assert {"H1", "H2", "H3"} <= {names[a] for a in first}  # NH3+
    assert int(np.asarray(s.atoms["formal_charge"]).sum()) == round(
        float(
            np.sum(
                edit.parameterize(
                    s.clone(s.select("protein or water").ids), log=lambda *a: None
                ).atoms["charge"]
            )
        )  # fmt: skip
    )
    res = np.asarray(s.atoms["residue"])
    assert (np.diff(res) >= 0).all()  # each residue in one piece
    if path == "1FNA.pdb":
        assert out["rebuilt"] == ["ARG6", "ASP7"]
    if path == "2TRX.pdb":
        assert out["alternates"] == 44


@pytest.mark.slow
def test_add_hydrogens_then_minimize_a_crystal_structure():
    session = viewer.Session(boonza.load(DATA / "1LYZ.pdb"))
    out = session.edit("protonate")
    assert out["hydrogens"] == 1161 and out["topology"]
    heavy = session.system.select("not hydrogen").ids.tolist()
    report = session.minimize(fixed=[], tethered=heavy, restraint=10)
    assert report["energy_after"] < 0 < report["energy_before"]
    assert session.atom_info(0, assign=True)["type"] == "N3"
    session.undo()
    session.undo()
    assert session.system.natoms == 1102


def test_a_placeholder_cell_is_no_cell(tmp_path):
    """Cryo-EM and NMR entries carry a 1 x 1 x 1 A cell: no box, so secondary
    structure and distances are those of the structure itself."""
    s = boonza.load(DATA / "1LYZ.pdb")
    ss = viewer.Session(s).topology()["ss"]
    text = (DATA / "1LYZ.pdb").read_text(encoding="utf-8").splitlines()
    text = [ln for ln in text if not ln.startswith("CRYST1")]
    text.insert(0, "CRYST1    1.000    1.000    1.000  90.00  90.00  90.00 P 1           1")
    path = tmp_path / "em.pdb"
    path.write_text("\n".join(text) + "\n", encoding="utf-8")
    em = boonza.load(path)  # the cell is read as msys reads it: 1 A
    assert viewer.Session(em).topology()["ss"] == ss and "H" in ss
    # a crystal's cell is kept, but distances do not wrap in it for one structure
    assert s.cell.any()
    near = viewer.Session(s).select("within 3 of resid 1")
    assert len(near) == len(s.select("within 3 of resid 1"))


@pytest.mark.slow
def test_download_upload_copy_into_and_hbonds(served):
    v = viewer.Viewer([])
    get, post = served(v)
    post("api/build", {"smiles": "CC(=O)Nc1ccc(O)cc1", "centre": [0, 0, 0]})
    post("api/edit", {"m": 0, "op": "molecule", "value": {"smiles": "CCO", "centre": [8, 0, 0]}})
    # SDF: one entry per molecule, and a file name to keep
    status, _ = post("api/download", {"m": 0, "fmt": "xyz"})
    assert status == 400
    session = v.session(0)
    data, name = session.export("sdf")
    assert data.decode().count("$$$$") == 2 and name.endswith("_molecules.sdf")
    data, name = session.export("pdb", [0, 1, 2])
    lines = data.decode().splitlines()
    assert (
        name.endswith("_selection.pdb") and sum(ln[:6] in ("ATOM  ", "HETATM") for ln in lines) == 3
    )
    with pytest.raises(ValueError, match="download as"):
        session.export("xyz")
    # a file from the browser: opened, saved by default where boonza view runs
    added = v.upload("lyz.pdb", (DATA / "1LYZ.pdb").read_bytes())
    lyz = v.session(added[0])
    assert lyz.system.natoms == 1102 and lyz.path.name == "lyz.pdb"
    # the ligand into the protein, and back out with Undo
    out = v.copy_into(0, added[0])
    assert out["added"] == session.system.natoms and lyz.system.natoms == 1102 + out["added"]
    lyz.undo()
    assert lyz.system.natoms == 1102
    # hydrogen bonds: without hydrogens by N and O distance; with them by geometry
    plain = lyz.hbonds("resid 1 to 20", "resid 21 to 129")
    assert plain["method"].startswith("no hydrogens") and len(plain["pairs"]) > 10
    lyz.edit("protonate")
    placed = lyz.hbonds("resid 1 to 20", "resid 21 to 129")
    assert placed["method"].startswith("D-A") and placed["pairs"]
    hho = viewer.Session(boonza.load(DATA / "1HHO.pdb"))
    chains = np.asarray(hho.system.residues["chain"])[np.asarray(hho.system.atoms["residue"])]
    pairs = hho.hbonds("@chains")["pairs"]
    assert pairs and all(chains[i] != chains[j] for i, j, _ in pairs)


def test_series_of_designs(served, tmp_path):
    """A ligand starts a series (its copy, with hydrogens when it had none); a member
    makes the next design; the series saves as one SDF and opens as a series again."""
    s = boonza.from_smiles("c1ccccc1O")
    bare = s.clone(np.flatnonzero(s.atoms["anum"] > 1))  # a PDB entry's ligand
    v = viewer.Viewer([viewer.Model("complex", lambda: viewer.Session(bare))], title="t")
    get, post = served(v)
    status, out = post("api/series", {"m": 0, "atoms": list(range(7))})
    first = out["added"][0]
    assert status == 200 and out["models"][first]["group"] == "series 1"
    lig = v.session(first).system
    assert lig.natoms == 7 + 6
    np.testing.assert_allclose(lig.positions[:7], bare.positions, atol=1e-6)  # where it sat
    status, out = post("api/series_add", {"m": first})
    second = out["added"][0]
    assert status == 200 and [m["name"] for m in out["models"][1:]] == ["LIG1", "LIG2"]
    post("api/edit", {"m": second, "op": "element", "atoms": [6], "value": "N"})  # aniline
    assert post("api/series", {"m": 0, "atoms": []})[0] == 400
    # one SDF: a record per design, its name, series and SMILES
    path = tmp_path / "designs.sdf"
    status, out = post("api/series_save", {"group": "series 1", "path": str(path)})
    assert status == 200
    back = boonza.load(path)
    assert back.ncts == 2 and [back.ct(c)["SMILES"] for c in range(2)] == ["Oc1ccccc1", "Nc1ccccc1"]
    assert post("api/series_save", {"group": "series 1", "path": str(tmp_path / "x.pdb")})[0] == 400
    # opened again: a series of its own, named so as not to merge into the open one
    added = v.open(path)
    assert [(v.models[k].name, v.models[k].group) for k in added] == [
        ("LIG1", "series 2"), ("LIG2", "series 2")]  # fmt: skip
    assert v.session(added[1]).system.natoms == 14
    # an SDF of one molecule is a model as before
    boonza.save(boonza.from_smiles("CCO"), tmp_path / "plain.sdf")
    assert [v.models[k].group for k in v.open(tmp_path / "plain.sdf")] == ["files"]
    # any other SDF of several is a series: a member per record, by its title
    added = v.open(Path(__file__).parent / "data" / "fep" / "benzene_modifications.sdf")
    assert len(added) == 7 and {v.models[k].group for k in added} == {"series 3"}
    assert [v.models[k].name for k in added[:3]] == ["benzene", "toluene", "phenol"]
    assert v.session(added[1]).system.natoms == 15  # toluene alone
    v.add_to_series(added[0])  # and grows like any other
    assert v.models[-1].group == "series 3"
    # its data fields are each member's row (the series' table), and saved again
    scored = tmp_path / "scored.sdf"
    for k, (smi, score) in enumerate([("CCO", -6.5), ("CCN", -7.25)]):
        m = boonza.from_smiles(smi)
        m._ct_props[0] = {"score": score, "ID": f"d{k}"}
        boonza.save(m, scored, append=k > 0)
    added = v.open(scored)
    assert [v.models[k].row for k in added] == [
        {"score": -6.5, "ID": "d0"}, {"score": -7.25, "ID": "d1"}]  # fmt: skip
    group = v.models[added[0]].group
    # what RDKit computes from each structure: by member, not saved with the series
    props = v.series_properties(group)
    assert props[added[0]] == {"MW": 46.07, "heavy atoms": 3, "cLogP": -0.0, "logD": -0.0,
                               "TPSA": 20.2, "HBD": 1, "HBA": 1, "rotatable bonds": 0,
                               "QED": 0.41, "synthetic accessibility": 1.98,
                               "GI absorption": "high", "BBB permeant": "no",
                               "Lipinski violations": 0, "PAINS": 0,
                               "triage": "pass"}  # fmt: skip
    assert props[added[1]]["MW"] == 45.08 and props[added[1]]["HBD"] == 1
    status, out = post("api/series_properties", {"group": group})
    assert status == 200 and out["properties"][str(added[0])]["MW"] == 46.07
    back = boonza.load(Path(v.save_series(group, tmp_path / "again.sdf")))
    assert [(back.ct(c)["score"], back.ct(c)["ID"]) for c in range(2)] == [
        (-6.5, "d0"), (-7.25, "d1")]  # fmt: skip


def test_a_ligand_joins_an_open_series(served):
    """A ligand picked out of another model joins an open series as a copy, named as
    the series' next design and against its receptor; a whole, free model (a clone)
    is moved into the series as it is.  Either way it gets hydrogens when it had none."""
    s = boonza.from_smiles("c1ccccc1O")
    other = boonza.from_smiles("CCO")
    bare = other.clone(np.flatnonzero(other.atoms["anum"] > 1))  # no hydrogens
    v = viewer.Viewer(
        [
            viewer.Model("complex", lambda: viewer.Session(s)),
            viewer.Model("ethanol", lambda: viewer.Session(bare, title="ethanol")),
        ]
    )
    get, post = served(v)
    post("api/series", {"m": 0, "atoms": list(range(s.natoms))})
    # another model's picked atoms: a copy joins, the model stays as it was
    status, out = post("api/series_join", {"m": 1, "group": "series 1", "atoms": [0, 1, 2]})
    k = out["added"][0]
    assert status == 200 and k == len(v.models) - 1
    assert (out["models"][k]["name"], out["models"][k]["group"]) == ("LIG2", "series 1")
    assert v.receptor(k) == 0 and v.models[1].group == ""
    assert (np.asarray(v.session(k).system.atoms["anum"]) == 1).sum() == 6  # given hydrogens
    # a whole, free model: moved in as it is, as the next design
    status, out = post("api/series_join", {"m": 1, "group": "series 1"})
    assert status == 200 and out["added"] == [1]
    assert (v.models[1].name, v.models[1].group) == ("LIG3", "series 1")
    assert v.receptor(1) == 0 and v.session(1).title == "LIG3"
    assert (np.asarray(v.session(1).system.atoms["anum"]) == 1).sum() == 6
    assert v.series("series 1") == [1, 2, 3]
    # a receptor cannot become a design, and only an open series can be joined
    assert post("api/series_join", {"m": 0, "group": "series 1"})[0] == 400
    assert post("api/series_join", {"m": 1, "group": "series 9"})[0] == 400


@pytest.mark.skipif(not _amber_tools(), reason="AmberTools (GAFF2) not installed")
def test_a_design_in_its_receptor(served, tmp_path):
    """A design's contacts and Minimize use its receptor (the model it came from, less
    the ligand it was made from); only the design keeps its new positions.  Notes go
    in the SDF.  Every minimization comes with its path, model by model."""
    g = DATA / "gmx_amber"
    pep = boonza.load(g / "topol.top", coordinates=g / "conf.gro")
    pep = pep.clone(pep.select("protein").ids)
    lig = boonza.from_smiles("c1ccccc1O")
    centre = pep.positions[pep.select("resid 2 and not hydrogen").ids].mean(0)
    lig.positions = lig.positions - lig.positions.mean(0) + centre + [0, 0, 5]
    n = pep.natoms
    pep.append(lig)
    v = viewer.Viewer([viewer.Model("complex", lambda: viewer.Session(pep, title="complex"))])
    get, post = served(v)
    status, out = post("api/series", {"m": 0, "atoms": list(range(n, pep.natoms))})
    k = out["added"][0]
    assert out["models"][k]["receptor"] == 0
    r, keep, _ = v._receptor_atoms(k)
    assert r == 0 and keep.tolist() == list(range(n))  # the phenol it came from is left out
    contacts = json.loads(get(f"api/contacts?m={k}&i=0")[2])["contacts"]
    assert contacts and all(c[3] == 0 and c[1] < n for c in contacts)
    receptor = v.session(0).system.positions.copy()
    for mode, moves in (("both", {k, 0}), ("ligand", {k}), ("pocket", {0})):
        before = v.session(k).system.positions.copy()
        status, out = post("api/minimize", {"m": k, "mode": mode, "path": True})
        assert status == 200 and out["energy_after"] < out["energy_before"], out
        path = out["path"]
        assert moves <= {x["m"] for x in path["models"]}
        assert all(len(x["frames"]) == len(path["iterations"]) for x in path["models"])
        assert path["energy"][0][1] == out["energy_before"]
        heavy = np.asarray(v.session(k).system.atoms["anum"]) > 1
        moved = np.linalg.norm(v.session(k).system.positions - before, axis=1)[heavy].max()
        assert (moved > 0.3) == (k in moves), (mode, moved)
        # the last frame is where the design ended
        for x in path["models"]:
            if x["m"] == k:
                last = np.reshape(x["frames"][-1], (-1, 3))
                now = v.session(k).system.positions[x["atoms"]]
                np.testing.assert_allclose(last, now, atol=2e-3)
    np.testing.assert_array_equal(v.session(0).system.positions, receptor)
    # a mode there is none of is refused ("all" was, until it became the fifth mode)
    assert post("api/minimize", {"m": k, "mode": "everything"})[0] == 400
    # without a receptor a design is minimized alone; a receptor is not a design
    assert post("api/series_receptor", {"group": "series 1", "receptor": k})[0] == 400
    post("api/series_receptor", {"group": "series 1", "receptor": None})
    assert "receptor" not in v.listing()["models"][k]
    assert v.contacts(k) == []
    post("api/series_receptor", {"group": "series 1", "receptor": 0})
    # the next design: LIG2, the same receptor, a note kept in the SDF
    second = post("api/series_add", {"m": k})[1]["added"][0]
    assert v.models[second].name == "LIG2" and v.receptor(second) == 0
    status, out = post("api/series_note", {"m": second, "note": "  O to  F "})
    assert out["models"][second]["row"] == {"note": "O to F"}
    path = tmp_path / "designs.sdf"
    v.save_series("series 1", path)
    back = boonza.load(path)
    assert "note" not in back.ct(0).keys() and back.ct(1)["note"] == "O to F"
    # every field of the SDF is the member's row, the SMILES it was saved with too
    assert v.models[v.open(path)[1]].row == {"SMILES": "Oc1ccccc1", "note": "O to F"}
    # a plain model by mode: the ligand moves, the rest's heavy atoms barely do (springs)
    before = v.session(0).system.positions.copy()
    out = v.minimize(0, "ligand", path=True)
    s = v.session(0).system
    shift = np.linalg.norm(s.positions - before, axis=1)
    rest = np.flatnonzero(np.asarray(s.atoms["anum"])[:n] > 1)
    assert out["mobile"] == "ligand" and shift[n:].mean() > 3 * shift[rest].mean()


def test_view_takes_a_pdb_id(monkeypatch, tmp_path):
    """boonza view 1HHO: an ID that is not a file here is fetched; a file wins."""
    assert viewer.is_pdb_id("1hho")
    assert not viewer.is_pdb_id("hho1") and not viewer.is_pdb_id("1HHO.pdb")
    fetched, served = [], []

    def fetch(code, folder=None):
        fetched.append(code)
        return DATA / "1HHO.cif"

    monkeypatch.setattr(viewer, "fetch_pdb", fetch)
    monkeypatch.setattr(viewer, "serve", lambda what, **kw: served.append(what))
    monkeypatch.chdir(tmp_path)
    args = _parser().parse_args(["view", "1hho", "--no-browser"])
    assert args.run(args) == 0
    assert fetched == ["1hho"] and served[0].system.natoms > 0
    (tmp_path / "2TRX").write_text(
        "", encoding="utf-8"
    )  # a file named like an ID is read as a file
    args = _parser().parse_args(["view", "2TRX", "--no-browser"])
    with pytest.raises(ValueError):
        args.run(args)
    assert fetched == ["1hho"]


@pytest.mark.slow
def test_amber_charges_for_a_structure_without_them():
    """A PDB entry: hydrogens on a copy, ff19SB charges folded onto the heavy atoms."""
    from boonza.viewer.edit import amber_charges

    s = boonza.load(DATA / "1FNA.pdb")
    q, has = amber_charges(s)
    assert has.all()  # its own hydrogens too, and the side chains rebuilt
    assert abs(q[has].sum() - round(q[has].sum())) < 1e-3  # whole charges
    names = [str(x) for x in s.atoms["name"]]
    nh3 = [a for a in s.residue_atoms(0) if names[a] in ("N", "H1", "H2", "H3")]
    assert abs(q[nh3].sum() - 0.8) < 0.15  # NH3+ (with CA and HA: +1)
    session = viewer.Session(s)
    assert session.topology()["q_source"] == "template"
    out = session.surface_charges()
    assert out["assigned"] == int(has.sum())
    assert np.allclose(np.array(out["q"])[has], q[has], atol=1e-4)


def test_open_takes_a_pdb_id(monkeypatch, tmp_path):
    """File | Open, the command line's open: a PDB ID that is no file here is fetched."""
    from boonza.viewer import outputs

    fetched = []

    def fetch(code, folder=None):
        fetched.append(code)
        return DATA / "1HHO.cif"

    monkeypatch.setattr(outputs, "fetch_pdb", fetch)
    monkeypatch.chdir(tmp_path)
    v = viewer.Viewer([])
    assert v.open("1hho") == [0] and fetched == ["1hho"]
    with pytest.raises(FileNotFoundError):
        v.open("no_such_file.pdb")


def test_residue_names_numbers_and_chains(served):
    p = _peptide()
    session = viewer.Session(p)
    get, post = served(session)
    one = [int(a) for a in p.residue_atoms(1)]
    value = {"name": "LIG", "resid": "52a", "chain": ""}
    status, out = post("api/edit", {"op": "residue", "atoms": one, "value": value})
    s = session.system
    assert status == 200 and out["topology"] and out["picked"] == one
    assert (str(s.residues["name"][1]), int(s.residues["resid"][1])) == ("LIG", 52)
    assert str(s.residues["insertion"][1]) == "A"
    every = list(range(s.natoms))
    post("api/edit", {"op": "residue", "atoms": every, "value": {"resid": "10", "chain": "B"}})
    s = session.system
    assert s.residues["resid"].tolist() == [10, 11, 12] and s.chains["name"].tolist() == ["B"]
    # part of a chain, to a new one; then back, and the empty chain goes
    post("api/edit", {"op": "residue", "atoms": [int(a) for a in s.residue_atoms(2)],
                      "value": {"chain": "C"}})  # fmt: skip
    s = session.system
    assert s.chains["name"].tolist() == ["B", "C"] and s.residues["chain"].tolist() == [0, 0, 1]
    post("api/edit", {"op": "residue", "atoms": [int(a) for a in s.residue_atoms(2)],
                      "value": {"chain": "B"}})  # fmt: skip
    assert session.system.chains["name"].tolist() == ["B"]
    status, out = post("api/edit", {"op": "residue", "atoms": one, "value": {"name": "TOO LONG"}})
    assert status == 400
    assert post("api/undo", {})[0] == 200


def test_a_port_in_use_moves_on():
    import socket

    from boonza.viewer.server import PORTS, _free_server

    v = viewer.Viewer([])
    first = _free_server(v, "127.0.0.1", None)
    try:
        second = _free_server(v, "127.0.0.1", None)  # the first one's port is taken
        port = first.server_address[1]
        assert second.server_address[1] != port
        assert port in PORTS or port not in range(1024)
        with pytest.raises(OSError, match="in use"):
            _free_server(v, "127.0.0.1", port)  # asked for: no moving on
        second.server_close()
    finally:
        first.server_close()
    with socket.socket() as s:  # and it was let go
        s.bind(("127.0.0.1", port))


def test_the_ligand_alone_is_a_representation():
    """Besides the ribbon with its ligand, a model can show its ligand alone, in sticks or
    spheres, with no ribbon: a pocket's points, or a holo ligand over another model; and
    keep the colour its points have."""
    import re

    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    table = ui[ui.index("const PRESETS") : ui.index("const MODEL_COLORS")]
    rows = re.findall(r'\["(\w+)", "([^"]+)", (\[.*?\]\]|null)\]', table)
    rep = re.compile(r'\["(\w+)", "(\w+)", "([\w/]+)"\]')  # [atoms, style, colour]
    presets = {k: (label, rep.findall(reps)) for k, label, reps in rows}
    assert presets["lig"] == ("Ligand", [("ligand", "sticks", "keep")])
    assert presets["ligspace"] == ("Ligand spheres", [("ligand", "spheres", "keep")])
    assert presets["default"] == ("Default", [])  # the model's own representations
    styles = {s for _, reps in presets.values() for _, s, _ in reps}
    assert styles <= {"lines", "sticks", "ballstick", "spheres", "cartoon", "tube", "surface"}


def test_a_cell_that_is_not_a_number_is_null():
    """boonza triage leaves a metric it could not measure as the text `nan` -- a
    run whose ligand detached has no dRMSD against its own first frame -- and
    those cells reach the table."""
    from boonza.viewer.outputs import _number

    assert _number("nan") is None
    assert _number("-inf") is None
    assert _number("1.5") == 1.5
    assert _number("3") == 3
    assert _number("target_reached") == "target_reached"


def test_no_bare_nan_reaches_the_page():
    """JSON has no NaN: json.dumps writes a bare NaN token, and JSON.parse
    rejects the whole body over one of them, so a single unmeasured cell used to
    mean not one model in the response loaded."""
    from boonza.viewer.server import _dumps

    raw = _dumps({"models": [{"row": {"drifted": float("nan"), "spread": float("inf"),
                                      "ok": 1.5, "name": "md_x"}}]})  # fmt: skip
    assert "NaN" not in raw and "Infinity" not in raw

    def bare(token):  # what a browser does with NaN, Infinity or -Infinity
        raise AssertionError(f"bare {token} in the response")

    row = json.loads(raw, parse_constant=bare)["models"][0]["row"]
    assert row == {"drifted": None, "spread": None, "ok": 1.5, "name": "md_x"}


def test_a_nan_property_still_serves_a_topology(served):
    """Any response, not only the table: a structure carrying an unmeasured
    per-atom value must still reach the page whole."""
    s = boonza.load(DATA / "1LYZ.pdb")
    bfactor = np.asarray(s.atoms["bfactor"], float).copy()
    bfactor[:4] = np.nan
    s.atoms["bfactor"] = bfactor
    get, _ = served(viewer.Session(s))

    status, _, body = get("api/topology?m=0")
    assert status == 200

    def bare(token):
        raise AssertionError(f"bare {token} in the response")

    topo = json.loads(body, parse_constant=bare)
    assert topo["natoms"] == s.natoms
    assert topo["atoms"]["bfactor"][:4] == [None] * 4


def test_the_topology_carries_only_the_numbers_asked_for():
    """Each one is an array as long as the atoms, so they are named rather than
    sent wholesale; a string property is not a number to put a slider on."""
    s = boonza.load(DATA / "1LYZ.pdb")
    s.atoms["drifted"] = np.arange(s.natoms, dtype=float)
    s.atoms["n_poses"] = np.arange(s.natoms) % 5
    s.atoms["source"] = np.array(["/runs/a.mae"] * s.natoms)

    assert viewer.Session(s).topology()["numbers"] == {}

    nums = viewer.Session(s, numbers=["drifted", "n_poses", "source", "nope"]).topology()["numbers"]
    assert set(nums) == {"drifted", "n_poses"}  # the string and the missing one are out
    assert nums["drifted"][:3] == [0.0, 1.0, 2.0]
    assert nums["n_poses"][:6] == [0, 1, 2, 3, 4, 0]


def test_an_unmeasured_number_is_null_not_hidden():
    """A filter has nothing to say about an atom whose number was never measured,
    so it goes out as null and the page leaves that atom alone -- otherwise
    filtering a merged set of ligands would hide the protein with them."""
    s = boonza.load(DATA / "1LYZ.pdb")
    drifted = np.full(s.natoms, np.nan)
    drifted[s.select("name CA").ids] = 1.25
    s.atoms["drifted"] = drifted

    nums = viewer.Session(s, numbers=["drifted"]).topology()["numbers"]["drifted"]
    assert nums.count(None) == s.natoms - len(s.select("name CA"))
    assert {v for v in nums if v is not None} == {1.25}


def test_atom_info_carries_the_atoms_own_properties():
    """Clicking an atom should say what the file put on it, not only its element
    and charge: which pose of a merged set it belongs to, what its run did."""
    s = boonza.load(DATA / "1LYZ.pdb")
    s.atoms["pose"] = np.arange(s.natoms, dtype=float)
    s.atoms["drifted"] = np.full(s.natoms, np.nan)
    s.atoms["source"] = np.array(["/runs/md_a/pose.mae"] * s.natoms)

    props = viewer.Session(s).atom_info(5)["properties"]
    assert props["pose"] == 5.0
    assert props["source"] == "/runs/md_a/pose.mae"
    assert props["drifted"] is None  # unmeasured, and never a bare NaN
    assert "bfactor" in props  # the PDB's own, carried the same way


def test_a_model_says_whether_its_parts_name_a_source():
    """The topology carries one flag, not a path per atom, so the page can offer
    Open Its Source Structure only where there is one to open."""
    s = boonza.load(DATA / "1LYZ.pdb")
    assert viewer.Session(s).topology()["sources"] is False

    s.atoms["source"] = np.array(["/runs/md_a/pose.mae"] * s.natoms)
    assert viewer.Session(s).topology()["sources"] is True


def test_deleting_a_chain_is_quick_and_says_which_atom_was_which():
    import time

    from boonza.viewer.session import Session

    v = Session(boonza.load(DATA / "1HHO.pdb"))
    names = list(np.asarray(v.system.atoms["name"]))
    chain = np.asarray(v.system.residues["chain"])[np.asarray(v.system.atoms["residue"])]
    ids = np.flatnonzero(chain == chain[0]).tolist()
    start = time.time()
    out = v.edit("delete", ids, hydrogens=True)
    assert time.time() - start < 2.0  # the bonds were walked once per atom: 5 s here
    was = out["was"]
    assert len(was) == v.system.natoms and sorted(was) == sorted(set(range(len(names))) - set(ids))
    assert [names[w] for w in was] == list(np.asarray(v.system.atoms["name"]))


def test_a_long_residue_name_is_kept_and_a_pdb_says_it_cuts_it(tmp_path):
    from boonza.viewer import edit
    from boonza.viewer.session import Session

    v = Session(boonza.load(DATA / "1HHO.pdb"))
    edit.relabel(v.system, [0], name="LIGAND")
    assert str(v.system.residues["name"][v.system.atoms["residue"][0]]) == "LIGAND"
    with pytest.raises(ValueError, match="no spaces"):
        edit.relabel(v.system, [0], name="LIG AND")
    assert "warning" not in v.save(tmp_path / "x.mae")
    assert "LIGAND" in v.save(tmp_path / "x.pdb")["warning"]


def test_any_selection_has_a_smiles():
    from boonza.viewer.session import Session

    v = Session(boonza.load(DATA / "1HHO.pdb"))
    s = v.system
    res = np.asarray(s.atoms["residue"])
    names = [str(n) for n in s.residues["name"]]
    ala = names.index("ALA")
    got = v.smiles(np.flatnonzero(res == ala).tolist(), exact=True)
    assert len(got) == 1 and got[0]["smiles"]  # a residue of the chain, cut out
    water = names.index("HOH")
    assert v.smiles(np.flatnonzero(res == water).tolist(), exact=True)[0]["smiles"] == "O"


def test_cavity_folder_lists_each_pockets_coarse_grained_frame(tmp_path):
    d = make_cavity(tmp_path / "cavity")
    boonza.save(boonza.load(DATA / "1HHO.pdb"), d / "frame_1_md40.pdb")  # a stand-in protein
    boonza.save(boonza.from_smiles("c1ccccc1"), d / "probes_1_md40.pdb")  # stand-in probes
    v = viewer.from_paths([d])  # listed without any flag, off until ticked
    frame = next(m for m in v.models if m.group == "frame 1")  # one group per pocket
    assert frame.name == "frame 1 (md frame 40)" and not frame.shown and frame.row["rank"] == 1
    assert frame.load().system.natoms > 0
    probes = next(m for m in v.models if m.name.startswith("probes"))
    assert probes.group == "frame 1"  # beside its pocket's frame
    assert probes.load().reps == [{"sel": "all", "style": "sticks", "color": "resname"}]
    # --cg-frames shows them from the start
    v = viewer.from_paths([d], cg_frames=True)
    assert next(m for m in v.models if m.group == "frame 1").shown


def test_a_peptide_in_the_next_image_comes_back(tmp_path, served):
    """A receptor and the chain bound to it, wrapped into different images by the
    run: --glue brings them back, and so does --center on both of them, which is
    what "protein" is when the ligand is a peptide."""
    s = boonza.load(DATA / "1HHO.pdb").clone(boonza.load(DATA / "1HHO.pdb").select("protein").ids)
    cell = np.diag([120.0, 120.0, 120.0])
    s.cell = cell
    b = s.select("chain B").ids
    pos = s.positions.copy()
    pos[b] += cell[0]  # the next image along x
    path = tmp_path / "split.dcd"
    with boonza.open_writer(path, s.natoms) as w:
        w.write(pos, cell)
    traj = boonza.open_trajectory(path, s)

    def gap(session):
        got, _ = session.frame(0)
        a = got[s.select("chain A").ids].mean(0)
        return float(np.linalg.norm(a - got[b].mean(0)))

    assert gap(viewer.Session(s, traj, whole=True)) > 60
    assert gap(viewer.Session(s, traj, glue="protein")) < 60
    assert gap(viewer.Session(s, traj, center="protein")) < 60
    # the fit is onto the first frame as it is drawn, not as the run wrote it
    session = viewer.Session(s, traj, glue="protein", fit="protein and name CA")
    assert gap(session) < 60 and session.glue.rmsd < 1e-3
    # the page can ask for it too
    session = viewer.Session(s, traj, whole=True)
    _, post = served(session)
    assert post("api/glue", {"whole": True, "glue": "protein"}) == (200, {"ok": True})
    assert gap(session) < 60
    assert post("api/glue", {"glue": "resname XXX"})[0] == 400


def test_the_ligand_can_be_named():
    """A modified residue is protein to nobody and becomes the ligand on its own;
    --ligand names the real one, and the pocket follows it."""
    s = boonza.load(DATA / "1HHO.pdb")
    reps = viewer.Session(s, ligand="chain A").topology()["reps"]
    sel = {r["label"]: r["sel"] for r in reps}
    assert "chain A" in sel["ligand"]
    pocket = s.select(sel["binding site"]).ids
    assert len(pocket) and not set(pocket) & set(s.select("chain A").ids)


def test_the_builder_only_draws_the_hydrogens_it_marks():
    """Opening the Builder put every hydrogen a ribbon covers into a representation
    of its own, with its heavy atom -- so a receptor came up strewn with N-H and C-H
    over the cartoon, in pieces, since an atom between two of them that carries no
    hydrogen was in no representation and its bonds were drawn by nobody.  The
    representation belongs with the marks: the ligand's hydrogens and the
    selection's, rebuilt whenever they change."""
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    body = ui[ui.index("function markBuilderH()") :]
    body = body[: body.index("\n  }\n")]
    assert 'label: "hydrogens"' in body and "rep.builderH = true" in body
    assert "if (!mark[a]" in body  # only a marked hydrogen is drawn
    assert "m.reps.filter(r => !r.builderH)" in body  # and the last one always goes
    opened = ui[ui.index("function openDock(") :]
    opened = opened[: opened.index("\n  }\n")]
    assert 'label: "hydrogens"' not in opened


def test_aligning_onto_a_trajectory_uses_the_frame_on_screen(tmp_path):
    """Align On superposed onto the reference's own structure -- the coordinates it
    was opened with.  A run has since wrapped the protein by whole lattice vectors,
    so the two came out parallel and a box apart.  The frame on screen is what the
    reference looks like, so that is what it superposes onto."""
    s = boonza.load(DATA / "1HHO.pdb")
    s = s.clone(s.select("protein").ids)
    cell = np.diag([120.0, 120.0, 120.0])
    s.cell = cell
    path = tmp_path / "shifted.dcd"
    with boonza.open_writer(path, s.natoms) as w:
        w.write(s.positions + cell[0], cell)  # the run wrapped it one box along x
    run = viewer.Session(s, boonza.open_trajectory(path, s), whole=True)
    still = viewer.Session(boonza.load(DATA / "1HHO.pdb"))

    out = still.align(run, "matchmaker", ref_frame=0)
    assert out["rmsd"] < 1.0
    shown, _ = run.frame(0)
    gap = np.linalg.norm(still.system.positions[still.system.select("name CA").ids].mean(0)
                         - shown[run.system.select("name CA").ids].mean(0))  # fmt: skip
    assert gap < 5  # on top of what is drawn, not a box away


def test_a_chain_is_cloned_where_it_is_and_named_for_it():
    v = viewer.Viewer([])
    v.upload("hho.pdb", (DATA / "1HHO.pdb").read_bytes())
    s = v.session(0).system
    ids = s.select("protein and chain A").ids
    [k] = v.clone(0, ids.tolist())
    copy = v.session(k).system
    assert v.models[k].name == "hho.pdb chain A" and v.models[k].group == "copies"
    assert copy.natoms == len(ids)
    assert np.allclose(copy.positions, s.positions[ids])
    assert s.natoms == 2396  # the original is untouched
    # its cartoon, not a stick figure, and it can be edited on its own
    assert v.session(k).topology()["reps"][0]["style"] == "cartoon"
    assert v.session(k).topology()["editable"]
    # again: a name of its own
    [again] = v.clone(0, ids.tolist())
    assert v.models[again].name == "hho.pdb chain A 2"


def test_a_clone_of_a_few_residues_is_drawn_as_its_atoms():
    """Two residues have no ribbon to speak of, so the default cartoon would draw a
    clone of them as nothing at all."""
    v = viewer.Viewer([])
    v.upload("hho.pdb", (DATA / "1HHO.pdb").read_bytes())
    s = v.session(0).system
    one = s.select("chain A and resid 10").ids
    [k] = v.clone(0, one.tolist())
    assert v.models[k].name.startswith("hho.pdb ") and v.models[k].name.endswith("10")
    reps = v.session(k).topology()["reps"]
    assert [r["style"] for r in reps] == ["sticks"]
    assert len(v.session(k).system.select(reps[0]["sel"])) == len(one)
    # all of a model, and nothing is not all of it
    [whole] = v.clone(0)
    assert v.session(whole).system.natoms == s.natoms and v.models[whole].name == "hho.pdb copy"
    with pytest.raises(ValueError, match="select the atoms"):
        v.clone(0, [])


def test_a_clone_takes_the_frame_on_screen(tmp_path):
    s = boonza.load(DATA / "1LYZ.pdb")
    s = s.clone(s.select("protein").ids)
    path = tmp_path / "moved.dcd"
    with boonza.open_writer(path, s.natoms) as w:
        w.write(s.positions, None)
        w.write(s.positions + 7.0, None)
    v = viewer.Viewer([])
    session = viewer.Session(s, boonza.open_trajectory(path, s), whole=False)
    v.models.append(viewer.outputs.Model("run", lambda: session, _session=session))
    [k] = v.clone(0, [0, 1, 2], frame=1)
    assert np.allclose(v.session(k).system.positions, np.asarray(session.frame(1)[0])[[0, 1, 2]])
    assert v.session(k).trajectory is None  # a structure, to edit


def test_a_split_homodimer_aligns_chain_onto_chain():
    """One file holding a homodimer: its chains apart, so that one can be superposed on
    the other.  The water filed under each chain goes with neither."""
    v = viewer.Viewer([])
    v.upload("hho.pdb", (DATA / "1HHO.pdb").read_bytes())
    added = v.split(0, "chain")
    names = [v.models[k].name for k in added]
    assert names == ["hho.pdb chain A", "hho.pdb chain B", "hho.pdb solvent"]
    assert {v.models[k].group for k in added} == {"hho.pdb by chain"}
    assert all(not len(v.session(k).system.select("water")) for k in added[:2])
    assert len(v.session(added[2]).system.select("water")) == 109
    assert sum(v.session(k).system.natoms for k in added) == v.session(0).system.natoms
    assert v.session(0).system.natoms == 2396  # the original stays
    a, b = v.session(added[0]), v.session(added[1])
    before = a.system.positions.copy()
    out = a.align(b, "cealign")
    assert not np.allclose(before, a.system.positions)  # it moved
    assert out["rmsd"] < 5


def test_a_split_by_molecule_and_its_limits():
    v = viewer.Viewer([])
    v.upload("hho.pdb", (DATA / "1HHO.pdb").read_bytes())
    added = v.split(0, "molecule")
    names = [v.models[k].name for k in added]
    # a heme bonded to its histidine is of that molecule; the phosphate is bonded to nothing
    assert names == [
        "hho.pdb molecule 1",
        "hho.pdb molecule 2",
        "hho.pdb PO4142",
        "hho.pdb solvent",
    ]
    assert sum(v.session(k).system.natoms for k in added) == 2396
    with pytest.raises(ValueError, match="chain or molecule"):
        v.split(0, "residue")
    lone = v.build("CCO")[0]
    with pytest.raises(ValueError, match="nothing to split"):
        v.split(lone, "molecule")


def test_clone_and_split_are_served(served):
    v = viewer.Viewer([])
    get, post = served(v)
    v.upload("hho.pdb", (DATA / "1HHO.pdb").read_bytes())
    status, out = post("api/clone", {"m": 0, "atoms": [0, 1, 2], "frame": 0})
    assert status == 200 and len(out["models"]) == 2
    status, out = post("api/split", {"m": 0, "by": "chain"})
    assert status == 200 and len(out["added"]) == 3


def _with_a_ligand_residue():
    # a stretch of protein whose ligand is one of its residues: no AmberTools needed
    pytest.importorskip("openmm")
    s = boonza.load(DATA / "1LYZ.pdb")
    s = s.clone(s.select("protein and resid 1 to 12").ids)
    session = viewer.Session(s, ligand="resid 6")
    session.edit("protonate")
    return session


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["both", "all", "ligand", "pocket", "protein"])
def test_each_minimize_mode_moves_what_it_says(mode):
    """Measured: what a mode frees moves further than what it holds.  On springs the
    held atoms give a little on a structure this strained; 1.5 times is far under what
    is seen (at least 2.1 times, and 7 for the ligand alone).  (Frozen, the default,
    they do not move at all: the test after this one.)"""
    session = _with_a_ligand_residue()
    start = session.system.positions.copy()
    heavy = np.asarray(session.system.atoms["anum"]) > 1
    site_sel = "(same residue as (within 5 of resid 6)) and not resid 6"
    group = {"ligand": session.select("resid 6"),
             "site": session.select(site_sel)}  # fmt: skip
    outer = np.setdiff1d(np.flatnonzero(heavy), np.union1d(group["ligand"], group["site"]))
    out = session.minimize(mode=mode, rest="springs")
    moved = np.linalg.norm(session.system.positions - start, axis=1)

    def rms(ids):
        ids = ids[heavy[ids]]
        return float(np.sqrt((moved[ids] ** 2).mean()))

    lig, site, rest = rms(group["ligand"]), rms(group["site"]), rms(outer)
    assert out["mobile"] == mode and out["energy_after"] < out["energy_before"]
    if mode == "all":
        assert out["held_atoms"] == 0 and rest > 0.5  # the far end relaxes too
    elif mode == "both":
        assert min(lig, site) > 1.5 * rest
    elif mode == "ligand":
        assert lig > 1.5 * max(site, rest)
    elif mode == "pocket":
        assert site > 1.5 * max(lig, rest)
    else:
        assert min(site, rest) > 1.5 * lig


@pytest.mark.slow
@pytest.mark.parametrize("what", ["minimize", "dynamics"])
@pytest.mark.parametrize("mode", ["both", "ligand", "pocket"])
def test_what_a_mode_does_not_free_is_frozen(what, mode):
    """The rest of the protein is where it was to the last digit, hydrogens included:
    on springs it was not (heavy atoms up to 1 A off after minimizing 2HYY around its
    ligand, 2.4 A after 10 ps), which is not what "pocket + ligand" says."""
    session = _with_a_ligand_residue()
    start = session.system.positions.copy()
    free = {"both": "same residue as (within 5 of resid 6)", "ligand": "resid 6",
            "pocket": "(same residue as (within 5 of resid 6)) and not resid 6"}[mode]  # fmt: skip
    free = session.select(free)
    rest = np.setdiff1d(np.arange(session.system.natoms), free)
    kw = {"picoseconds": 0.2, "seed": 3} if what == "dynamics" else {}
    out = getattr(session, what)(mode=mode, **kw)
    moved = np.linalg.norm(session.system.positions - start, axis=1)
    assert len(rest) and (np.asarray(session.system.atoms["anum"])[rest] == 1).any()
    assert moved[rest].max() == 0.0
    assert moved[free].max() > 0.01
    assert out["fixed_atoms"] == len(rest) and out["held_atoms"] == 0
    assert out["mobile_atoms"] == len(free)
    with pytest.raises(ValueError, match="frozen or springs"):
        getattr(session, what)(mode=mode, rest="loose")


def test_the_pocket_distance_decides_what_minimize_frees():
    session = _with_a_ligand_residue()
    heavy = np.flatnonzero(np.asarray(session.system.atoms["anum"]) > 1)
    held = {d: len(session._what_moves("both", None, None, None, d, "springs")[1])
            for d in (2.0, 5.0, 12.0)}  # fmt: skip
    assert held[2.0] > held[5.0] > held[12.0] and held[2.0] < len(heavy)
    assert not len(session._what_moves("all", None, None, None, rest="springs")[1])
    # frozen, the default: every atom of the rest, hydrogens too, and none on springs
    frozen = {d: session._what_moves("both", None, None, None, d) for d in (2.0, 5.0, 12.0)}
    assert all(not len(f[1]) for f in frozen.values())
    assert len(frozen[2.0][3]) > len(frozen[5.0][3]) > len(frozen[12.0][3])
    assert len(frozen[5.0][3]) > held[5.0]
    assert not len(session._what_moves("all", None, None, None)[3])
    with pytest.raises(ValueError, match="both, all, ligand, pocket or protein"):
        session._what_moves("everything", None, None, None)


def test_the_pocket_slider_is_the_one_definition():
    here = Path(boonza.__file__).parent / "data/viewer"
    ui, main = (
        (here / "ui.js").read_text(encoding="utf-8"),
        (here / "main.js").read_text(encoding="utf-8"),
    )
    assert "within 4.5 of (${" not in ui and "within 4.5" not in (
        Path(boonza.__file__).parent / "viewer/export.py"
    ).read_text(encoding="utf-8")
    assert "within ${state.pocket} of" in main and 'localStorage.getItem("boonza.pocket")' in main
    assert ui.count("pocketRow()") >= 3  # under the representations, in Minimize and in Dynamics
    assert ui.count("pocket: state.pocket") >= 2  # what is minimized and what is run
    # a choice in a panel shows it is chosen: the style was the left dock's alone
    assert ".panel button.armed" in (here / "style.css").read_text(encoding="utf-8")


def test_the_builder_draws_a_selected_residue_whole():
    """A hydrogen with its heavy atom alone drew a residue in pieces: ARG31 at a gap in
    the chain came up 23 of its 26 atoms with nothing selected (bonded to no residue it
    is classed with the ligands, though it is no ligand), and a PHE of the chain 17 of 20
    when selected, without its backbone C and O."""
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    body = ui[ui.index("function markBuilderH()") :]
    body = body[: body.index("\n  }\n")]
    assert "for (const b of m.topo.residueAtoms[A.residue[heavy]]) left.add(b)" in body
    assert "left.add(a).add(heavy)" not in body
    assert "!(m.state.sel[heavy] || m.state.sel[a])) continue" in body  # the selection's only


def test_water_and_ions_can_be_selected():
    s = boonza.load(DATA / "1HHO.pdb")
    session = viewer.Session(s)
    top = session.topology()
    assert len(session.select("water")) == 109
    assert sum(k == 2 for k in top["atoms"]["class"]) == 109
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    menu = ui[ui.index("const selectItems") :]
    assert 'label: "Water"' in menu and 'label: "Ions"' in menu and 'label: "Chain"' in menu
    # the keyword "solvent" is not what the class means: it takes the ligands in too, so
    # the preset's representation, once re-applied, lost them
    assert 'nosolvent: "not (water or ions)"' in ui


def _water_rep(session):
    return [r for r in session.topology()["reps"] if r["label"] == "water"]


@pytest.mark.parametrize(
    "name, waters", [("1HHO", 109), ("1LYZ", 101), ("2TRX", 140), ("1TEN", 216)]
)
def test_a_crystal_structures_waters_are_drawn(name, waters):
    s = boonza.load(DATA / f"{name}.pdb")
    [rep] = _water_rep(viewer.Session(s))
    assert rep["style"] == "ballstick" and len(s.select(rep["sel"])) == waters


def test_a_water_box_is_not_drawn_though_it_is_called_hoh():
    s = boonza.load(DATA / "1HHO.pdb")
    pos = s.positions.copy()
    far = s.select("water").ids
    pos[far[: int(len(far) * 0.3)]] += 100.0  # 30% off the molecule: no crystal's
    s.positions = pos
    assert not _water_rep(viewer.Session(s))
    # 10% is still a crystal's, loose ones and all
    s = boonza.load(DATA / "1HHO.pdb")
    pos = s.positions.copy()
    pos[far[: int(len(far) * 0.1)]] += 100.0
    s.positions = pos
    assert _water_rep(viewer.Session(s))


def test_a_runs_waters_are_not_drawn(tmp_path):
    s = boonza.load(DATA / "1HHO.pdb")
    path = tmp_path / "run.dcd"
    with boonza.open_writer(path, s.natoms) as w:
        w.write(s.positions, None)
    assert not _water_rep(viewer.Session(s, boonza.open_trajectory(path, s), whole=False))


def test_other_names_for_water_are_not_drawn():
    s = boonza.load(DATA / "1HHO.pdb")
    res = np.asarray(s.atoms["residue"])[s.select("water").ids]
    names = s.residues["name"]
    for r in np.unique(res).tolist():
        names[r] = "SOL"
    assert not _water_rep(viewer.Session(s))


def test_the_selection_is_an_entry_with_a_color_of_its_own():
    here = Path(boonza.__file__).parent / "data/viewer"
    ui, main, geo = (
        (here / f).read_text(encoding="utf-8") for f in ("ui.js", "main.js", "geometry.js")
    )
    assert 'id="rdock-sel"' in (here / "index.html").read_text(encoding="utf-8")
    assert "function refreshSelRow()" in ui and "(sel)" in ui
    assert "state.selHidden" in main and "state.selHidden = false" in ui
    assert "export function setHighlight" in geo
    assert "sel[a] ? PINK" not in geo  # every use goes through the choice
    assert "function setSelectionColor" in main and "boonza.selColor" in main


def test_a_series_downloads_from_the_model_list():
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    header = ui[ui.index('const header = el("label", { className: "mgroup" }') :]
    header = header[: header.index("return header")]
    assert "downloadSeries(group)" in header and '"sdf")' in header


def test_the_builder_reads_a_stereocentre_without_being_asked():
    """The Chirality section hid behind a "Turn It Over..." button, so an atom had to
    be sent to a panel before it would say whether it was a stereocentre at all.  The
    reading needs only the selection, so it is in the section, refreshed with every
    other selection-driven box.  And amber was the hand the centre is *not*: the
    accent means "this is the one" everywhere else in the dock, so it now marks what
    the atom is, and the plain button beside it is the other hand."""
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    body = ui[ui.index("async function refreshChiralityBox()") :]
    body = body[: body.index("\n  }\n")]
    assert "api/stereocentre" in body and "api/set_chirality" in body
    assert 'w === cur ? "armed" : ""' in body  # what it is now is the marked one
    assert "ticket !== chiralTicket" in body  # a later selection wins the race
    selection = ui[ui.index("app.onSelection = () =>") :]
    selection = selection[: selection.index("\n  }\n")]
    assert "refreshChiralityBox()" in selection
    builder = ui[ui.index("function atomBuilder(body)") :]
    builder = builder[: builder.index("\n  }\n")]
    assert 'className: "chirality-box"' in builder
    assert "Turn It Over" not in ui  # no button in the way any more
    panel = ui[ui.index("async function chiralityPanel(") :]
    panel = panel[: panel.index("\n  }\n")]
    for cur in ('w === now ? "blue" : ""', 'w === dl ? "blue" : ""'):
        assert cur in panel  # the panel marks the same hand as the section


def _with_metals(tmp_path):
    """1LYZ with a zinc on Asp52, bonded to it by CONECT as a crystal's file has it, and
    a sodium beside Asp101 without a bond."""
    lines = (DATA / "1LYZ.pdb").read_text(encoding="utf-8").splitlines()
    atoms = [ln for ln in lines if ln.startswith("ATOM")]

    def at(resid, name):
        ln = next(x for x in atoms if int(x[22:26]) == resid and x[12:16].strip() == name)
        return int(ln[6:11]), np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])

    def out_of(resid, d):
        serial, o = at(resid, "OD1")
        _, c = at(resid, "CG")
        u = (o - c) / np.linalg.norm(o - c)
        return serial, o + d * u

    od1, zn = out_of(52, 2.1)
    _, na = out_of(101, 2.4)
    het = [f"HETATM{9001 + k:5d} {name:<4} {name:>3} A{900 + k:4d}    "
           f"{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}  1.00 20.00          {el:>2}"
           for k, (name, el, p) in enumerate([("ZN", "ZN", zn), ("NA", "NA", na)])]  # fmt: skip
    end = next(k for k, x in enumerate(lines) if x.startswith(("CONECT", "MASTER", "END")))
    body = lines[:end] + het + [f"CONECT{9001:5d}{od1:5d}", f"CONECT{od1:5d}{9001:5d}", "END"]
    path = tmp_path / "metals.pdb"
    path.write_text("\n".join(body) + "\n", encoding="utf-8")
    return boonza.load(path)


def _ion_rep(session):
    return [r for r in session.topology()["reps"] if r["label"] == "ions"]


def test_a_metal_bonded_to_its_residues_is_an_ion_not_the_ligand(tmp_path):
    """The keyword ``ions`` takes atoms with no bonds, so a zinc that the file bonds
    to its residues was the ligand, drawn in sticks with its coordination bonds."""
    s = _with_metals(tmp_path)
    zn = s.select("element Zn").ids
    assert len(s.select(f"withinbonds 1 of index {zn[0]}")) > 1  # bonded, as filed
    session = viewer.Session(s)
    metals = set(s.select("element Zn Na").ids)
    assert not metals & set(s.select(viewer.LIGAND).ids)
    [rep] = _ion_rep(session)
    assert rep["style"] == "spheres" and len(s.select(rep["sel"])) == 2  # a crystal's: both
    # a heme's iron stays the heme's
    heme = boonza.load(DATA / "1HHO.pdb")
    fe = heme.select("element Fe").ids
    assert set(fe) <= set(heme.select(viewer.LIGAND).ids) and not _ion_rep(viewer.Session(heme))
    # the coordination bond is not drawn
    geometry = (Path(boonza.__file__).parent / "data/viewer/geometry.js").read_text(
        encoding="utf-8"
    )
    skip = "(A.class[i] === 2 || A.class[j] === 2) && A.residue[i] !== A.residue[j]) continue"
    assert skip in geometry


@pytest.mark.slow
def test_a_boxs_ions_are_not_drawn_and_a_bound_one_is(tmp_path):
    s = _with_metals(tmp_path)
    box = boonza.neutralize(boonza.solvate(s.clone("not water")), concentration=0.15, random_seed=3)
    assert len(box.select("ions")) > 10
    [rep] = _ion_rep(viewer.Session(box))
    shown = box.select(rep["sel"]).ids
    assert [box.atoms["name"][a] for a in shown] == ["ZN", "NA"]  # on the molecule, the salt not
    path = tmp_path / "run.dcd"
    with boonza.open_writer(path, box.natoms) as w:
        w.write(box.positions, box.cell)
    [rep] = _ion_rep(viewer.Session(box, boonza.open_trajectory(path, box), whole=False))
    assert len(box.select(rep["sel"])) == 2


def test_a_bond_can_be_broken_from_the_bond_buttons():
    """Single, Double and Triple had no way back: breaking a bond was Erase on its
    middle, which took no selection.  No bond (order 0) does both."""
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    assert 'toolButton("No bond", { kind: "bond", value: 0, label: "No bond" })' in ui
    apply = ui[ui.index("async function applyToAtoms(") :]
    apply = apply[: apply.index("\n  }\n")]
    assert "are not bonded" in apply and "bond broken:" in apply
    s = boonza.load(DATA / "1LYZ.pdb")
    session = viewer.Session(s)
    i, j = (int(a) for a in s.select("resid 1 and name N CA").ids)
    assert s.find_bond(i, j) is not None
    session.edit("bond", [i, j], 0, hydrogens=False)
    assert session.system.find_bond(i, j) is None


def test_a_key_turns_the_selected_atom_into_that_element():
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    assert 'const ELEMENT_KEYS = { n: "N", c: "C", o: "O", f: "F", h: "H" };' in ui
    keys = ui[ui.index("function elementKey(element)") :]
    keys = keys[: keys.index("\n  }\n")]
    assert "n > ELEMENT_KEY_MAX" in keys  # a key never rewrites a whole residue
    assert 'applyToAtoms({ kind: "element", value: element }, sel)' in keys


def test_a_ring_is_built_through_an_atom_and_fused_on_a_bond():
    """A ring on a selected atom used to bond to it, and on a bond to the nearer atom:
    two benzenes made biphenyl, not naphthalene.  Now the atom is the ring's first
    atom, and the bond its first edge."""
    from rdkit import Chem

    from boonza.build import from_smiles
    from boonza.chem import to_rdkit
    from boonza.viewer import edit

    def smiles(s):
        return Chem.MolToSmiles(Chem.RemoveHs(to_rdkit(s, sanitize=True, implicit_hydrogens=False)))

    for edge in ([0, 1], [1, 2]):  # either Kekule bond of the first ring
        s = from_smiles("c1ccccc1")
        edit.fuse(s, edge, "c1ccccc1")
        assert smiles(s) == "c1ccc2ccccc2c1" and s.natoms == 18
        heavy = s.select("not hydrogen").ids
        p, bonds = s.positions, zip(s.bonds["i"], s.bonds["j"], strict=True)
        lengths = [np.linalg.norm(p[i] - p[j]) for i, j in bonds if i in heavy and j in heavy]
        assert max(abs(x - 1.39) for x in lengths) < 0.05  # one flat, fused pair of rings
    s = from_smiles("Cc1ccccc1")
    edit.fuse(s, [0], "c1ccccc1")  # the methyl becomes the ring's first atom
    assert smiles(s) == "c1ccc(-c2ccccc2)cc1"
    s = from_smiles("C1CCCCC1")
    edit.fuse(s, [0], "C1CCCC1")
    assert smiles(s) == "C1CCC2(CC1)CCCC2"  # spiro
    with pytest.raises(ValueError, match="select a bond"):
        edit.fuse(from_smiles("c1ccccc1"), [0], "c1ccccc1")  # no room on an aromatic atom
    session = viewer.Session(from_smiles("c1ccccc1"))
    session.edit("fuse", [0, 1], "c1ccncc1", hydrogens=False)
    assert smiles(session.system) == "c1ccc2cnccc2c1"


@pytest.mark.slow
def test_a_ring_on_a_peptide_is_not_a_search_without_end(monkeypatch):
    """A ring fused on finds the molecule's bond orders again, by a search (RDKit's
    xyz2mol) that on a peptide of a few hundred atoms has more arrangements of double
    bonds to try than it ever gets through: the server never answered, and the page
    took no edit after it ("an edit is still running").  The search is given up after
    a count of them, and the rings at the new one are arranged on their own."""
    from rdkit import Chem

    from boonza import chem
    from boonza.build import from_smiles, peptide
    from boonza.viewer import edit

    def smiles(s):
        mol = chem.to_rdkit(s, sanitize=True, implicit_hydrogens=False)
        return Chem.MolToSmiles(Chem.RemoveHs(mol))

    # given up, and said: the system is as it was
    s = peptide("RKQFRKEF", optimize=False)
    before = np.asarray(s.bonds["order"]).copy()
    with pytest.raises(chem.BondOrderSearchError, match="too many"):
        chem.assign_bond_orders(s, max_iterations=1)
    assert (np.asarray(s.bonds["order"]) == before).all()

    # with the search given up, a ring fused on either Kekule bond is still naphthalene
    def give_up(*args, **kwargs):
        raise chem.BondOrderSearchError("given up")

    monkeypatch.setattr(chem, "assign_bond_orders", give_up)
    for edge in ([0, 1], [1, 2]):
        s = from_smiles("c1ccccc1")
        edit.fuse(s, edge, "c1ccccc1")
        assert smiles(s) == "c1ccc2ccccc2c1"
    s = from_smiles("c1ccc2[nH]ccc2c1")  # the rings joined to the one fused on, too
    edit.fuse(s, [1, 2], "c1ccccc1")
    assert smiles(s) == "c1ccc2c(c1)ccc1cc[nH]c12"
    # and on a molecule past the size the search is tried on at all
    s = peptide("RKQFRKEFRKQDRKE", optimize=False)
    names, res = np.asarray(s.atoms["name"]), np.asarray(s.atoms["residue"])
    phe = int(np.flatnonzero(np.asarray(s.residues["name"]) == "PHE")[0])
    edit.fuse(s, [int(np.flatnonzero((res == phe) & (names == n))[0]) for n in ("CD1", "CE1")],
              "c1ccccc1")  # fmt: skip
    mol = chem.to_rdkit(s, sanitize=True, implicit_hydrogens=False)
    assert mol.HasSubstructMatch(Chem.MolFromSmarts("c1ccc2ccccc2c1"))
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    assert "label: n, ring: true }" in ui and 'op: "fuse", atoms: hit.atoms' in ui
    assert "formal charge ${fc > 0" in ui  # a clicked atom says its formal charge


def _bare(tmp_path, ligands=(), cut=False):
    """1LYZ's protein as a crystal's file has it (no hydrogens), cut inside the backbone
    when asked (Ser60 ends at CA, Trp63 starts at it: 61 and 62 unresolved), and
    ``ligands`` (SMILES) beside it as HETATM records without CONECT: every bond single."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    lines = [
        ln
        for ln in (DATA / "1LYZ.pdb").read_text(encoding="utf-8").splitlines()
        if ln.startswith("ATOM")
    ]

    def gone(ln):
        resid, name = int(ln[22:26]), ln[12:16].strip()
        return cut and (resid in (61, 62) or (resid, name) in ((60, "C"), (60, "O"), (63, "N")))

    lines = [ln for ln in lines if not gone(ln)]
    for k, smi in enumerate(ligands):
        m = Chem.AddHs(Chem.MolFromSmiles(smi))
        AllChem.EmbedMolecule(m, randomSeed=7)
        m = Chem.RemoveHs(m)
        xyz = m.GetConformer().GetPositions() + [60.0 + 12 * k, 0, 0]
        for n, (a, p) in enumerate(zip(m.GetAtoms(), xyz, strict=True)):
            el = a.GetSymbol()
            xyz_ = f"{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}"
            lines.append(f"HETATM{9000 + 20 * k + n:5d} {el + str(n + 1):<4} L{k:02d} "
                         f"L{k + 1:4d}    {xyz_}  1.00  0.00          {el:>2}")  # fmt: skip
    path = tmp_path / "bare.pdb"
    path.write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")
    return boonza.load(path)


@pytest.mark.slow
def test_a_ligand_without_hydrogens_is_charged_as_at_ph7(tmp_path):
    """Acids lose a proton, aliphatic amines, amidines and guanidines gain one; anilines,
    amides, pyridines and phenols stay neutral; a free phosphate is HPO4 2-."""
    from rdkit import Chem

    from boonza.chem import to_rdkit
    from boonza.viewer import edit

    smiles = ["NCc1ccc(cc1)C(=O)O", "NC(=N)c1ccccc1", "CN(C)C", "CC(=O)Nc1ccccc1",
              "Oc1ccncc1", "OP(=O)(O)O", "NC(=N)NCCC(=O)O", "CS(=O)(=O)O", "Nc1ccccc1"]  # fmt: skip
    want = ["[NH3+]Cc1ccc(C(=O)[O-])cc1", "NC(=[NH2+])c1ccccc1", "C[NH+](C)C", "CC(=O)Nc1ccccc1",
            "Oc1ccncc1", "O=P([O-])([O-])O", "NC(=[NH2+])NCCC(=O)[O-]", "CS(=O)(=O)[O-]",
            "Nc1ccccc1"]  # fmt: skip
    s = _bare(tmp_path, smiles)
    out = edit.prepare(s)
    assert "L00: carboxylate, ammonium" in out["ligand_charges"]
    for k, smi in enumerate(want):
        mol = Chem.RemoveHs(to_rdkit(s, s.select(f"resname L{k:02d}").ids))
        assert Chem.MolToSmiles(mol) == Chem.MolToSmiles(Chem.MolFromSmiles(smi)), smiles[k]
    # Lys and Arg plus, Asp and Glu minus, the termini charged: lysozyme's +8
    protein = s.select("protein").ids
    assert int(np.asarray(s.atoms["formal_charge"])[protein].sum()) == 8


@pytest.mark.slow
def test_minimize_prepares_a_structure_straight_from_the_pdb(tmp_path):
    """No hydrogens and a backbone cut at CA: Minimize builds the missing N, C and O
    (each cut end a charged terminus), adds the hydrogens and minimizes; Undo takes
    all of it back."""
    pytest.importorskip("openmm")
    session = viewer.Session(_bare(tmp_path, cut=True))
    n = session.system.natoms
    out = session.minimize(mode="all")
    assert out["topology"] and out["energy_after"] < 0
    assert out["prepared"]["backbone"] == ["SER60", "TRP63"]
    s = session.system
    fc = np.asarray(s.atoms["formal_charge"])
    resid = np.asarray(s.residues["resid"])[np.asarray(s.atoms["residue"])]
    q = {(int(resid[a]), str(s.atoms["name"][a])): int(fc[a]) for a in np.flatnonzero(fc)}
    assert q[(60, "OXT")] == -1 and q[(63, "N")] == 1 and q[(13, "NZ")] == 1
    c, o = (s.select(f"resid 60 and name {x}").ids[0] for x in ("C", "O"))
    assert 1.1 < np.linalg.norm(s.positions[c] - s.positions[o]) < 1.4
    session.undo()
    assert session.system.natoms == n


@pytest.mark.skipif(not _amber_tools(), reason="AmberTools (GAFF2) not installed")
def test_minimize_prepares_a_bare_ligand_in_a_prepared_protein(tmp_path):
    """A protein with its hydrogens and a ligand without: only the ligand is prepared
    (charged as at pH 7); the protein's hydrogens stay where they were."""
    from boonza.viewer import edit

    s = _bare(tmp_path, ["NCc1ccc(cc1)C(=O)O"])
    protein = s.select("protein").ids
    edit.protonate(s)
    lig = s.select("resname L00").ids
    names = [str(x) for x in s.atoms["name"][s.select("protein and hydrogen").ids]]
    session = viewer.Session(s)
    out = session.minimize(mode="ligand")
    assert out["prepared"]["ligand_charges"] == ["L00: carboxylate, ammonium"]
    assert out["prepared"]["residues"] == 0
    after = session.system
    assert [str(x) for x in after.atoms["name"][after.select("protein and hydrogen").ids]] == names
    assert len(after.select("resname L00").ids) == len(lig) + 9 and len(protein)


def test_a_lone_ion_is_charged_as_the_force_field_charges_it(tmp_path):
    """A PDB file leaves an ion's formal charge 0; opened, the zinc bonded to Asp52 by
    CONECT and the free sodium carry the force field's +2 and +1, and a heme's iron
    (inside its molecule) keeps its own."""
    from boonza.viewer.session import charge_ions

    session = viewer.Session(_with_metals(tmp_path))
    s = session.system
    q = np.asarray(s.atoms["formal_charge"])
    assert q[s.select("element Zn").ids].tolist() == [2]
    assert q[s.select("element Na").ids].tolist() == [1]
    heme = boonza.load(DATA / "1HHO.pdb")
    fe = heme.select("element Fe").ids
    assert len(fe) and charge_ions(heme) == 0
    assert not np.asarray(heme.atoms["formal_charge"])[fe].any()


def test_the_mouse_of_chimerax_and_pymol():
    """Help | Mouse (and the button at the bottom) offers ChimeraX's and PyMOL's buttons
    beside boonza's own, which stays the default.  One table says what a button does."""
    import shutil
    import subprocess

    here = Path(boonza.__file__).parent / "data/viewer"
    mouse, ui = (
        (here / "mouse.js").read_text(encoding="utf-8"),
        (here / "ui.js").read_text(encoding="utf-8"),
    )
    assert 'MOUSE_MODES = ["boonza", "chimerax", "pymol"]' in mouse
    assert 'MOUSE_MODES.includes(saved) ? saved : "boonza"' in mouse  # the default
    assert 'id="f-mouse"' in (here / "index.html").read_text(encoding="utf-8")
    assert "f-mouse" in ui and "MOUSE_ROWS[state.mouseMode]" in ui
    node = shutil.which("node")
    if node is None:
        pytest.skip("node runs the table")
    cases = {
        "boonza": [["left"], ["middle"], ["middle", True], ["right"], ["left", False, False, True]],
        "chimerax": [["left"], ["left", False, True], ["left", True, True], ["middle"], ["right"]],
        "pymol": [
            ["left"],
            ["middle"],
            ["right"],
            ["left", True],
            ["middle", True],
            ["right", True],
            ["left", False, True],
        ],
    }  # the button, then Shift, Ctrl, Alt
    script = f"""
      import {{ binding }} from {json.dumps((here / "mouse.js").as_uri())};
      const out = {{}};
      for (const [mode, list] of Object.entries({json.dumps(cases)}))
        out[mode] = list.map(a => binding(mode, ...a));
      console.log(JSON.stringify(out));
    """
    run = [node, "--input-type=module", "-e", script]
    got = json.loads(
        subprocess.run(run, capture_output=True, text=True, check=True, encoding="utf-8").stdout
    )
    acts = {mode: [b.get("act") for b in got[mode]] for mode in got}
    assert acts["boonza"] == ["box", "rotate", "pan", "zoom", "dihedral"]  # as it was
    assert acts["chimerax"] == ["rotate", "box", "box", "pan", "pan"]
    assert got["chimerax"][2]["box"] == "toggle"
    assert acts["pymol"] == ["rotate", "pan", "zoom", "box", "box", "clip", "pan"]
    # a click selects the atom under it in every mode, as in boonza's: ChimeraX's did
    # nothing without Ctrl and PyMOL's took the residue, and neither read as selecting
    for mode in got:
        assert got[mode][0]["tap"] == "select" and got[mode][0]["pick"]["mode"] == "set", mode
        assert not got[mode][0]["pick"].get("residues"), mode
    assert [got["pymol"][k]["box"] for k in (3, 4)] == ["add", "remove"]


def test_several_models_are_picked_and_superposed():
    """Shift (a run) or Ctrl (one) + click in the Models list picks several models; a
    right-click on one of them superposes the others on it."""
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    pick = ui[ui.index("function pickModel(e, m)") :]
    pick = pick[: pick.index("\n  }\n")]
    assert "e.shiftKey" in pick and "e.ctrlKey || e.metaKey" in pick
    align = ui[ui.index("async function alignPicked(ref, method, atoms = null)") :]
    align = align[: align.index("\n  }\n")]
    assert "m !== ref" in align and '"api/align"' in align
    assert "failed.push" in align  # one that cannot be aligned leaves the rest to be
    # models of one system, fitted with no alignment: alpha carbons or backbone in order
    assert 'alignPicked(ref, "pair", "ca")' in ui and 'alignPicked(ref, "pair", "backbone")' in ui
    assert '"protein and name CA"' in ui and "sel: PAIRED[atoms](m.topo.cg)" in align
    # the scene is built once, after the last model, not once a model
    assert "await app.reloadModel(m, false, null, true)" in align and "await app.redraw()" in align
    assert "if (pickedModels.has(m.index) && pickedModels.size > 1) { menu(pickedMenu(m)" in ui
    # and a representation is drawn or hidden in them all at once, as one step to undo
    assert '{ label: "Representations", sub: () => pickedReps(these()) }' in ui
    reps = ui[ui.index("function pickedReps(models)") :]
    reps = reps[: reps.index("\n  }\n")]
    assert "repKind(rep) === k" in reps and reps.count("app.rebuild()") == 1


def test_a_hydrophobic_surface_is_a_lipophilicity_potential():
    """Hydrophobic colored a surface by each atom's sign, three values and no more.  It
    is the molecular lipophilicity potential now, as ChimeraX's mlp draws it: each atom's
    share of log P (Wildman-Crippen, typed from the bonds), summed with exp(-d)."""
    from boonza.viewer.properties import lipophilicity

    session = viewer.Session(boonza.load(DATA / "2TRX.pdb"))
    s = session.system
    fi = lipophilicity(s)
    names = [str(x) for x in s.atoms["name"]]
    rnames = [str(s.residues["name"][r]) for r in s.atoms["residue"]]

    def of(res, name):
        got = [fi[a] for a in range(s.natoms) if rnames[a] == res and names[a] == name]
        assert got
        return float(np.median(got))

    assert of("LEU", "CD1") > 0.4 and of("PHE", "CZ") > 0.2  # a methyl, an aromatic CH
    assert of("ALA", "N") < -0.3 and of("SER", "OG") < -0.3  # an amide N, a hydroxyl
    # a structure does not say what is charged: typed as written, an aspartate is the acid
    assert of("ASP", "OD1") <= -0.55 and of("ASP", "OD2") <= -0.55 and of("LYS", "NZ") <= -0.8
    assert of("MPD", "C1") > 0.4 and of("MPD", "O2") < -0.3  # not an amino acid: typed all the same
    assert np.all(fi[np.asarray(s.atoms["anum"]) == 1] == 0)  # hydrogens': on their atoms
    atoms = session.topology()["atoms"]
    assert len(atoms["fi"]) == s.natoms
    cg = viewer.Session(boonza.load(DATA / "martini" / "2TRX" / "cg.pdb.gz")).topology()
    assert "fi" not in cg["atoms"] and "lipo" in cg["atoms"]  # beads keep their signs
    surface = (Path(boonza.__file__).parent / "data/viewer/surface.js").read_text(encoding="utf-8")
    assert "sum += fi[a] * Math.exp(-Math.sqrt(r2))" in surface  # Fauchere's function
    assert "const MLP_REACH = 5;" in surface and "const MLP_SCALE = 20;" in surface
    assert "CYAN = [0, 139 / 255, 139 / 255], GOLD = [184 / 255, 134 / 255, 11 / 255]" in surface


def test_a_click_on_a_model_leaves_the_view_and_views_are_kept():
    """A click on a model's name showed it alone and moved the view, with no way back.
    That takes a double-click now, and + View at the bottom left keeps where the camera
    is as v1, v2 ..., to come back to."""
    here = Path(boonza.__file__).parent / "data/viewer"
    ui, main = (
        (here / "ui.js").read_text(encoding="utf-8"),
        (here / "main.js").read_text(encoding="utf-8"),
    )
    assert (
        "name.onclick"
        not in ui[ui.index("function modelsDock()") :].split("function seriesDrop")[0]
    )
    assert '$("rdock-list").ondblclick' in ui and "if (m && !m.closed) app.solo(m);" in ui
    assert 'id="views-save"' in (here / "index.html").read_text(encoding="utf-8")
    save = ui[ui.index("function saveView()") :]
    save = save[: save.index("\n  }\n")]
    assert "camera: app.cameraView()" in save and "`v${k}`" in save
    view = main[main.index("const cameraView = () =>") :]
    view = view[: view.index(";\n")]
    for key in ("rot", "center", "distance", "ortho", "zclip", "pivot"):
        assert f"{key}:" in view, key  # the camera, and nothing of what is drawn
    assert "views: state.views" in main and "views: page.views || []" in main  # in a session


def test_a_charge_edit_says_what_it_did_and_reloads_only_when_atoms_changed(served):
    s = boonza.from_smiles("CCO")
    session = viewer.Session(s)
    get, post = served(session)
    o = int(np.flatnonzero(s.atoms["anum"] == 8)[0])
    # no hydrogen added or removed: the page keeps its topology and sets the charge
    status, out = post("api/edit", {"op": "charge", "atoms": [o], "value": -1, "hydrogens": False})
    assert status == 200 and out["topology"] is False and "was" not in out
    assert out["charges"] == [[o, -1]] and out["hydrogens"] == 0 and out["natoms"] == 9
    assert json.loads(get("api/topology")[2])["atoms"]["charge"][o] == -1
    # hydrogens follow the charge: atoms changed, so the topology is fetched again
    status, out = post("api/edit", {"op": "charge", "atoms": [o], "value": 1})
    assert out["topology"] is True and out["hydrogens"] == 1 and out["natoms"] == 10
    assert out["charges"] == [[o, 1]] and len(out["was"]) == 10


def test_adjusting_hydrogens_of_many_atoms_walks_the_bonds_once(monkeypatch):
    from boonza.viewer import edit

    # every atom has its hydrogens already: checking them is one walk over the bonds,
    # not two per atom (0.05 s an atom on a 36,000-atom model, minutes for a chain)
    s = boonza.from_smiles("CCCCCCCCCC")
    n = s.natoms
    calls = []
    walk = edit._bonded
    monkeypatch.setattr(edit, "_bonded", lambda s: calls.append(1) or walk(s))
    index = edit.adjust_hydrogens(s, list(range(n)))
    assert len(calls) == 1 and s.natoms == n and index.tolist() == list(range(n))


def test_an_error_about_atoms_names_them_and_their_model(served, monkeypatch):
    from boonza.viewer import edit

    session = viewer.Session(boonza.from_smiles("CCO"))
    get, post = served(session)

    def fail(s, *a, **k):
        raise edit.AtomsError("no GAFF2 parameters for MOL1: nope", [0, 2])

    monkeypatch.setattr(edit, "parameterize", fail)
    status, out = post("api/minimize", {"m": 0, "mode": "all"})
    assert status == 400 and out["error"].startswith("no GAFF2 parameters for MOL1")
    assert out["atoms"] == [0, 2] and out["m"] == 0
    # an error that names no atoms carries none
    status, out = post("api/select", {"m": 0, "sel": "not a selection ("})
    assert status == 400 and "atoms" not in out


@pytest.mark.slow
def test_arginine_is_a_guanidinium_wherever_it_is_built():
    """mutate and extend charge the nitrogen that has the double bond: the charge on the
    singly bonded one gave it three hydrogens and left the other one."""
    from boonza.viewer.edit import dihedral_angle, extend, mutate, neighbors

    def check(s, r):
        a = {str(s.atoms["name"][x]): int(x) for x in s.residue_atoms(r)}
        hs = {
            n: sorted(str(s.atoms["name"][b]) for b, _ in neighbors(s, a[n])
                      if s.atoms["anum"][b] == 1)
            for n in ("NE", "NH1", "NH2")
        }  # fmt: skip
        assert hs == {"NE": ["HE"], "NH1": ["HH11", "HH12"], "NH2": ["HH21", "HH22"]}
        orders = {str(s.atoms["name"][b]): o for b, o in neighbors(s, a["CZ"])}
        assert orders == {"NE": 1, "NH1": 1, "NH2": 2}
        q = {n: int(s.atoms["formal_charge"][x]) for n, x in a.items()}
        assert q["NH2"] == 1 and sum(q.values()) == 1
        assert len(a) == len(s.residue_atoms(r))  # no name twice
        pos = np.asarray(s.positions, float)
        for h, n, far in (("HH11", "NH1", "NE"), ("HH12", "NH1", "NE"),
                          ("HH21", "NH2", "NE"), ("HH22", "NH2", "NE")):  # fmt: skip
            turn = abs(dihedral_angle(pos, a[h], a[n], a["CZ"], a[far]))
            assert min(turn, 180 - turn) < 5  # in the guanidinium's plane

    s = boonza.peptide("AAAAA")
    check(s, mutate(s, 2, "ARG"))
    for end in ("C", "N"):
        s = boonza.peptide("AAA")
        check(s, extend(s, 0, end, "ARG"))


@pytest.mark.parametrize("smiles", ["C1CCCCC1", "C1COCCN1", "N1CCOCC1", "N1CCNCC1", "N1CCCCC1"])
def test_a_six_membered_ring_is_built_as_a_chair(smiles):
    """One embedding minimized into the twist-boat; the lowest of several is the chair,
    whose ring torsions alternate in sign near 55 degrees."""
    from boonza.viewer.edit import _fragment, dihedral_angle

    s = _fragment(smiles)
    pos = np.asarray(s.positions, float)
    turns = [dihedral_angle(pos, *[(k + j) % 6 for j in range(4)]) for k in range(6)]
    assert all(45 < abs(t) < 70 for t in turns)
    assert all(a * b < 0 for a, b in zip(turns, turns[1:] + turns[:1], strict=True))


def test_designs_move_between_series_which_merge_and_split(served):
    """A design leaves its series for another (keeping its name unless one there has
    it), a series merges into another, and some of a series split off as a new one,
    against the same receptor.  A series started from a design is made against the
    design's receptor, not against the design."""
    s = boonza.from_smiles("c1ccccc1O")
    v = viewer.Viewer([viewer.Model("complex", lambda: viewer.Session(s))])
    get, post = served(v)
    a1 = post("api/series", {"m": 0, "atoms": list(range(s.natoms))})[1]["added"][0]
    a2 = post("api/series_add", {"m": a1})[1]["added"][0]
    a3 = post("api/series_add", {"m": a1})[1]["added"][0]
    # from a design: a new series, against what the design is made against
    status, out = post("api/series", {"m": a2, "atoms": list(range(s.natoms))})
    b1 = out["added"][0]
    assert status == 200 and out["models"][b1]["group"] == "series 2" and v.receptor(b1) == 0
    # moved, not copied: LIG3 keeps its name; LIG1 is taken there and is numbered on
    status, out = post("api/series_join", {"m": a3, "group": "series 2", "move": True})
    assert status == 200 and out["added"] == [a3] and len(out["models"]) == len(v.models)
    assert (v.models[a3].name, v.models[a3].group) == ("LIG3", "series 2")
    post("api/series_join", {"m": a1, "group": "series 2", "move": True})
    assert (v.models[a1].name, v.models[a1].group) == ("LIG4", "series 2")
    assert v.series("series 1") == [a2] and v.session(a1).title == "LIG4"
    assert post("api/series_join", {"m": a1, "group": "series 2", "move": True})[0] == 400
    # without "move" a design is copied, as before
    n = len(v.models)
    status, out = post("api/series_join", {"m": a1, "group": "series 1"})
    assert out["added"] == [n] and v.models[a1].group == "series 2"
    # split: two of series 2 as a series of their own, same receptor
    status, out = post("api/series_split", {"members": [a1, a3]})
    assert status == 200 and out["moved"] == [a1, a3]
    assert {v.models[k].group for k in (a1, a3)} == {"series 3"} and v.receptor(a1) == 0
    assert v.series("series 2") == [b1]
    assert post("api/series_split", {"members": [b1]})[0] == 400  # all of it
    assert post("api/series_split", {"members": [a2, b1]})[0] == 400  # of two series
    assert post("api/series_split", {"members": [0]})[0] == 400  # not a design
    # merge: series 3 into series 1; the series is gone
    status, out = post("api/series_merge", {"group": "series 3", "into": "series 1"})
    assert status == 200 and sorted(out["moved"]) == sorted([a1, a3])
    assert v.series("series 1") == sorted([a2, n, a1, a3])
    assert len({v.models[k].name for k in v.series("series 1")}) == 4
    assert post("api/series_merge", {"group": "series 3", "into": "series 1"})[0] == 400
    assert post("api/series_merge", {"group": "series 1", "into": "series 1"})[0] == 400


def test_the_series_items_are_the_same_in_the_view_and_the_model_list():
    """The model list's row had no Create Series and nothing to move a design to
    another series; the view's popup had.  Both read one function now, and the list
    keeps a group in one piece (a design made after another file was opened was listed
    after that file, its series in two)."""
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    row = ui[ui.index("row.oncontextmenu = e => {") :]
    row = row[: row.index("row.draggable = true")]
    assert '...seriesItems(m), "-",' in row
    assert "...seriesItems(c.m, c.molecule)" in ui
    items = ui[ui.index("function seriesItems(m, atoms = null)") :]
    items = items[: items.index("\n  }\n")]
    for label in (
        "Create Series from It",
        "New Analogue",
        '"Move to"',
        '"Copy to"',
        "A New Series",
    ):
        assert label in items
    assert "api/series_split" in ui and "api/series_merge" in ui
    listed = ui[ui.index("function sortedModels()") :]
    listed = listed[: listed.index("\n  }\n")]
    assert "first.get(m.group)" in listed


def test_clipping_is_the_shaders_and_leaves_out_what_it_is_told():
    """The planes were the projection's own, so nothing could be left out of them.
    They are a test in the shaders now (uSlab), the projection reaching round the whole
    scene, and a layer marked noclip is drawn with the planes wide open."""
    here = Path(boonza.__file__).parent / "data/viewer"
    gl = (here / "gl.js").read_text(encoding="utf-8")
    assert gl.count("slabAt(") >= 3 and "noclip ? open : planes" in gl  # defined, and in both FS
    cam = (here / "camera.js").read_text(encoding="utf-8")
    assert "const [n, f] = this.range();" in cam and "setClip(front, back)" in cam
    main = (here / "main.js").read_text(encoding="utf-8")
    assert "noclip: new Uint8Array(n)" in main and "function setNoClip(" in main
    ui = (here / "ui.js").read_text(encoding="utf-8")
    panel = ui[ui.index("function zclipPanel()") :]
    panel = panel[: panel.index("app.onDraw = ")]
    assert (
        'className: "sideview"' in panel and "Never clip" in panel and 'type: "range"' not in panel
    )


def test_the_ligand_force_field_is_checked_before_anything_is_built(served, monkeypatch):
    """The page's choice of a ligand force field comes with the request: one the page
    does not offer, one that is not installed and NAGL without OpenFF are refused."""
    from boonza.viewer import edit

    session = viewer.Session(boonza.from_smiles("CCO"))
    get, post = served(session)
    listing = json.loads(get("api/models")[2])
    assert set(listing["ligandffs"]["names"]) == set(edit.LIGAND_FORCE_FIELDS)
    assert listing["ligandffs"]["names"]["gaff-2.11"] is True
    status, out = post("api/assign_ff", {"m": 0, "ligandff": "mmff94"})
    assert status == 400 and "gaff-2.11, openff-2.2.1, openff-2.3.0" in out["error"]
    status, out = post("api/assign_ff", {"m": 0, "ligandff": "openff-2.2.1",
                                         "charge_model": "am2"})  # fmt: skip
    assert status == 400 and "charge_model" in out["error"]
    monkeypatch.setattr(edit, "ligand_force_fields", lambda: {
        "names": {"gaff-2.11": True, "openff-2.2.1": False, "openff-2.3.0": False},
        "nagl": False})  # fmt: skip
    status, out = post("api/assign_ff", {"m": 0, "ligandff": "openff-2.2.1"})
    assert status == 400 and "install.sh --openff" in out["error"]
    assert (
        session.ligandff == "gaff-2.11" and getattr(session, "_param", None) is None
    )  # nothing built


@pytest.mark.skipif(not _amber_tools(), reason="AmberTools (GAFF2) not installed")
def test_a_ligand_takes_the_force_field_the_page_chose(served):
    """GAFF2 unless the request names an OpenFF force field; the force-field copy is
    made again when the choice changes, and a click describes the atom with the one
    there is."""
    pytest.importorskip("openmmforcefields")
    pytest.importorskip("openff.nagl")
    session = viewer.Session(boonza.from_smiles("CC(=O)Nc1ccc(O)cc1"), ligand="all")
    get, post = served(session)
    status, out = post("api/assign_ff", {"m": 0, "a": 0})
    assert (
        status == 200
        and out["atom"]["type"].startswith("c3")
        and out["atom"]["ligandff"] == "gaff-2.11"
    )
    gaff_charge = out["atom"]["charge"]
    status, out = post("api/assign_ff", {"m": 0, "a": 0, "ligandff": "openff-2.3.0"})
    assert status == 200 and out["atom"]["ligandff"] == "openff-2.3.0"
    assert out["atom"]["type"].startswith("C1~")  # an OpenFF template's own types
    nagl = out["atom"]["charge"]
    assert nagl != gaff_charge and abs(nagl - gaff_charge) < 0.1  # NAGL, trained on AM1-BCC
    openff = session._param[1]
    assert abs(float(np.sum(openff.atoms["charge"]))) < 1e-6
    # the same force field, AM1-BCC by name: GAFF2's charges on OpenFF's types
    status, out = post("api/assign_ff", {"m": 0, "a": 0, "ligandff": "openff-2.3.0",
                                         "charge_model": "am1bcc"})  # fmt: skip
    assert out["atom"]["charge"] == gaff_charge and session._param[1] is not openff
    kept = session._param[1]
    # minimize with it, and a click after: the copy that is there, not a new one
    status, out = post("api/minimize", {"m": 0, "mode": "all", "ligandff": "openff-2.3.0",
                                        "charge_model": "am1bcc"})  # fmt: skip
    assert status == 200 and out["energy_after"] <= out["energy_before"]
    atom = json.loads(get("api/atom?m=0&a=0")[2])
    assert atom["ligandff"] == "openff-2.3.0" and session._param[1] is kept
    # GAFF2 has AM1-BCC alone: a charge model left from OpenFF is not carried to it
    status, out = post("api/assign_ff", {"m": 0, "a": 0, "ligandff": "gaff-2.11",
                                         "charge_model": "nagl"})  # fmt: skip
    assert status == 200 and out["atom"]["type"].startswith("c3")
    assert (session.ligandff, session.charge_model) == ("gaff-2.11", "auto")


def test_a_series_reports_its_properties_as_one_html_page(served, tmp_path):
    """The ``html`` button beside ``sdf``: every design's physicochemical, logD,
    solubility, absorption and druglikeness properties worked out here and written as
    one self-contained page, which also saves where it is told."""
    s = boonza.from_smiles("CC(C)Cc1ccc(cc1)C(C)C(=O)O")  # ibuprofen
    v = viewer.Viewer([viewer.Model("complex", lambda: viewer.Session(s))])
    get, post = served(v)
    first = post("api/series", {"m": 0, "atoms": list(range(s.natoms))})[1]["added"][0]
    post("api/series_add", {"m": first})
    post("api/series_note", {"m": first, "note": "the parent"})

    page = v.series_report("series 1")
    assert page.startswith("<!doctype html>")
    assert "LIG1" in page and "LIG2" in page and "the parent" in page
    assert "Log D" in page and "<svg" in page

    # the route hands it over as a file, named for the series.  It answers HTML, not
    # JSON, so it is fetched raw rather than through the fixture's post
    request = urllib.request.Request(
        post.base + "api/series_report",
        json.dumps({"group": "series 1"}).encode(),
        method="POST",
        headers={"X-Boonza-Token": post.token},
    )
    with urllib.request.urlopen(request) as r:
        assert r.status == 200
        assert r.headers["Content-Disposition"] == 'attachment; filename="series_1.html"'
        assert r.read().decode().startswith("<!doctype html>")

    # and saves where it is told, taking .html for itself
    out = post("api/series_report_save", {"group": "series 1", "path": str(tmp_path / "r")})[1]
    assert out["path"] == str(tmp_path / "r.html")
    assert Path(out["path"]).read_text(encoding="utf-8").startswith("<!doctype html>")
    assert post("api/series_report", {"group": "series 9"})[0] == 400


def test_the_series_table_carries_the_computed_properties(served):
    """The report's columns are in the viewer's own table too, so designs can be
    sorted and plotted by logD or QED without opening the page."""
    from boonza.viewer import admet

    s = boonza.from_smiles("CC(C)NCC(O)COc1cccc2ccccc12")  # propranolol
    v = viewer.Viewer([viewer.Model("complex", lambda: viewer.Session(s))])
    get, post = served(v)
    first = post("api/series", {"m": 0, "atoms": list(range(s.natoms))})[1]["added"][0]
    status, out = post("api/series_properties", {"group": "series 1"})
    assert status == 200
    computed = out["properties"][str(first)]
    for column in admet.TABLE_COLUMNS:
        assert column in computed, column
    assert computed["logD"] < computed["cLogP"]  # its amine is protonated at 7.4
    assert computed["BBB permeant"] == "yes"  # propranolol is CNS-active


def test_the_report_carries_the_fields_the_sdf_came_with(tmp_path):
    """An SDF's data fields (a measured IC50, a docking score, an ID) are what the
    chemist already knows about each design.  The page showed only what it computed, so
    the numbers the series was opened for were missing from its own report."""
    scored = tmp_path / "scored.sdf"
    rows = [("CCO", {"IC50": 12.5, "ID": "d<0>", "MW": 46.5}), ("CCN", {"IC50": 3.25, "ID": "d1"})]
    for k, (smi, fields) in enumerate(rows):
        m = boonza.from_smiles(smi)
        m._ct_props[0] = dict(fields)
        boonza.save(m, scored, append=k > 0)
    v = viewer.Viewer([])
    added = v.open(scored)
    page = v.series_report(v.models[added[0]].group)
    # columns of the table, after the computed ones; numbers sort as numbers
    assert '<th class="n" data-label="IC50" title="from the file, as given">' in page
    assert '<th data-label="ID" title="from the file, as given">' in page
    assert '<td class="n">12.5</td>' in page and '<td class="n">3.25</td>' in page
    assert "d&lt;0&gt;" in page and "d<0>" not in page  # as text, never as markup
    # a field named like a computed property stands beside it rather than replacing it
    assert 'data-label="MW (file)"' in page and 'data-label="MW"' in page
    assert '<td class="n">46.07</td>' in page and '<td class="n">46.5</td>' in page
    # a panel of its own under each design, and an axis of the plot when it is a number
    assert page.count("From the file</p>") == 2
    assert "<tr><th>IC50</th><td>3.25</td></tr>" in page
    assert '<option value="IC50">IC50</option>' in page
    assert '<option value="ID">' not in page
    # and the page says these were given, not estimated
    assert "shown as it was given" in page
    # a series made in the view has no such fields, and the page does not pretend to
    from rdkit import Chem

    from boonza.viewer import admet

    mol = Chem.MolFromSmiles("CCO")
    plain = admet.report_html([("LIG1", "CCO", "", admet.properties(mol), mol)], "series 1")
    assert "From the file" not in plain and "shown as it was given" not in plain


def test_the_html_button_sits_beside_the_sdf_one():
    """Both live on the series' header in the model list, and the report is in the
    series' menu as well."""
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    header = ui[ui.index('const header = el("label", { className: "mgroup" }') :]
    header = header[: header.index("return header")]
    assert "downloadReport(group)" in header and '"html")' in header
    assert "header.append(t, sdf, html)" in header
    own = ui[ui.index("function seriesOwnItems(") :]
    own = own[: own.index("\n  }\n")]
    assert "ADME Report" in own and "saveReportPanel" in own
    assert "api/series_report" in ui and "api/series_report_save" in ui


def test_a_surface_offers_its_two_schemes_as_buttons_and_starts_hydrophobic():
    """A surface has only two colour schemes, and a list of two hid half of what a
    surface is for behind a menu: they are buttons now, lit like Style and Material
    beside them.  A new one is hydrophobic -- it needs no charges assigned, so it
    draws at once, where an electrostatic surface waits for Amber ff19SB."""
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    # the scheme lists lead with the default, as the comment above them says they do
    assert (
        'SCHEMES_SURFACE = [["hydrophobic", "Hydrophobic"], ["electrostatic", "Electrostatic"]]'
        in ui
    )
    assert 'SURFACES = [["hydrophobic", "Hydrophobic"], ["electrostatic", "Electrostatic"]' in ui
    # the panel builds buttons for a surface and keeps the list for the other styles,
    # which have six schemes or more
    assert 'rep.style === "surface" ? segScheme : el("div", { className: "row" }, scheme)' in ui
    seg = ui[ui.index("const segScheme = el(") :]
    seg = seg[: seg.index("const scheme = el(")]
    assert "setRepColor(m, rep, k)" in seg and '"on" : ""' in seg
    # every way of making one starts hydrophobic
    assert 'rep.color = "hydrophobic"' in ui
    assert 'addSurface(kind || "hydrophobic")' in ui
    assert '["receptor", "surface", "hydrophobic"]' in ui
    assert 'rep.color = "electrostatic"' not in ui


def test_the_model_list_sorts_names_with_their_digits_as_digits():
    """A series is named LIG1, LIG2 ... LIG10, or 2PM1 ... 2PM14, and plain text order
    puts LIG10 before LIG2.  Both the model list and the series' table compare the
    digits as numbers."""
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    assert "new Intl.Collator(undefined, { numeric: true" in ui
    column = ui[ui.index("function onColumn(column, descending)") :]
    column = column[: column.index("\n  }\n")]
    assert "NATURAL(String(x), String(y))" in column
    assert "localeCompare" not in column


def test_the_2d_panel_steps_through_every_ligand(served):
    """It drew the biggest ligand and offered no way to the others, so a structure
    with four of them showed one.  Every ligand molecule is listed now, biggest
    first, and the panel steps through them."""
    s = boonza.load(DATA / "1HHO.pdb")
    session = viewer.Session(s)
    get, post = served(session)
    found = session.ligand_molecules()
    labels = [x["label"] for x in found]
    assert len(found) > 1 and "HEM143 A" in labels and "HEM147 B" in labels
    assert [x["size"] for x in found] == sorted((x["size"] for x in found), reverse=True)
    # each one can be asked for by its place in that list
    for which in range(len(found)):
        status, _, body = get(f"api/ligand2d?dark=1&which={which}")
        out = json.loads(body)
        assert status == 200 and out["which"] == which
        assert len(out["molecules"]) == len(found)
    # past the end is clamped rather than refused
    assert json.loads(get(f"api/ligand2d?which={len(found) + 5}")[2])["which"] == len(found) - 1


def test_a_ligand_bonded_to_the_protein_is_still_found(served):
    """A heme is bonded to the protein, so its fragment is the whole chain; taken by
    fragment it disappeared from the list altogether.  Those are taken by residue."""
    s = boonza.load(DATA / "1HHO.pdb")
    session = viewer.Session(s, ligand="resname HEM and chain A")
    assert [x["label"] for x in session.ligand_molecules()] == ["HEM143 A"]
    out = session.ligand2d()
    assert out["name"].startswith("HEM") and len(out["atoms"]) > 20


def test_the_2d_drawing_can_be_laid_out_as_the_reader_wants():
    """Turning, mirroring, swinging a branch and laying out again all move the
    picture only -- the structure is not touched by any of it."""
    s = boonza.from_smiles("CC(C)NCC(O)COc1cccc2ccccc12")
    session = viewer.Session(s)
    before = np.asarray(session.system.positions).copy()
    base = session.ligand2d()
    atoms = base["atoms"]
    for how in ({"rotate": 45}, {"flip": "x"}, {"flip": "y"}, {"layout": 7},
                {"branches": [[atoms[3], atoms[4], 90]]}):  # fmt: skip
        assert session.ligand2d(**how)["svg"] != base["svg"], how
    # a full turn and a turn of nothing are the drawing it started from
    assert session.ligand2d(rotate=360)["svg"] == base["svg"]
    assert session.ligand2d(branches=[[atoms[3], atoms[4], 360]])["svg"] == base["svg"]
    # a bond in a ring has no side of its own, so swinging it does nothing
    ring = [a for a in atoms if a >= 9][:2]
    assert session.ligand2d(branches=[[ring[0], ring[1], 90]])["svg"] == base["svg"]
    # nonsense is ignored rather than raising
    assert session.ligand2d(branches=[[999, 998, 90]])["svg"] == base["svg"]
    assert np.allclose(np.asarray(session.system.positions), before)  # nothing moved


def test_the_2d_drawing_shows_what_it_is_asked_to():
    """Hydrogens and stereocentres are the reader's choice: a figure usually wants
    the polar hydrogens and the R/S marked, and the screen usually does not."""
    s = boonza.from_smiles("C[C@H](N)C(=O)O")
    session = viewer.Session(s)
    counts = {h: len(session.ligand2d(hydrogens=h)["atoms"]) for h in ("none", "polar", "all")}
    assert counts["none"] < counts["polar"] < counts["all"]
    # the polar ones are those on N and O, not the methyl's
    assert counts["polar"] - counts["none"] == 3
    assert session.ligand2d(stereo=True)["svg"] != session.ligand2d(stereo=False)["svg"]


def test_the_2d_panel_only_ever_changes_the_picture():
    """It used to turn the real torsion, which is not what a 2D drawing is for: a
    diagram is a picture, and the structure is turned in the view itself.  Dragging a
    bond now swings that branch of the drawing."""
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    panel = ui[ui.index("function pickBond(e, m, atoms)") :]
    panel = panel[: panel.index("function flipSide(m)")]
    assert "draw2D.picked" in panel and "refresh2D()" in panel
    # nothing in the panel reaches for the structure any more
    for gone in ("api/set_dihedral", "api/dihedral", "turnDihedral", "reloadModel"):
        assert gone not in panel, gone
    # and it says so, where the reader will see it
    assert "click a bond to swing it" in ui
    assert "Only the DRAWING moves" in ui
    tools = ui[ui.index("function tools2D(m, out)") :]
    tools = tools[: tools.index("async function copy2D(")]
    for control in ("‹", "›", "⟲", "⟳", "↔", "↕", "↺", "R/S", "copy", "svg"):
        assert control in tools, control
    assert "draw2D.hydrogens" in tools and "draw2D.stereo" in tools


def test_a_bond_is_picked_and_swung_with_a_slider():
    """Dragging the bond was the only way to swing it, and a drag is a poor way to
    land on an angle.  A click picks the bond; a slider under the drawing then swings
    one half of it, by as much as is wanted and back to nothing again."""
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    assert "function startSwing(" not in ui and "moveSwing" not in ui  # the drag is gone
    pick = ui[ui.index("function pickBond(e, m, atoms)") :]
    pick = pick[: pick.index("function flipSide(m)")]
    assert "draw2D.picked = { i, j }" in pick
    assert "drop2D(true)" in pick  # the same bond again lets it go
    row = ui[ui.index("function swingRow(m, out)") :]
    row = row[: row.index("\n  }\n")]
    assert 'type: "range"' in row and "min: -180, max: 180" in row
    assert "atom${moving === 1" in row  # it says what will move
    assert "is in a ring: it has no side to swing" in row
    assert "slider.onchange" in row  # the server draws it once, when it is let go
    # the handle lights up when its bond is the one picked
    assert '`turn${on ? " on" : ""}`' in ui
    css = (Path(boonza.__file__).parent / "data/viewer/style.css").read_text(encoding="utf-8")
    assert ".lig2d-swing" in css and ".lig2d-svg .turn.on" in css


def test_which_half_of_a_bond_swings_can_be_chosen():
    """Either half can be the one that moves: the bond is written the other way round
    and the angle negated, which leaves the two halves in the same places relative to
    each other."""
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    flip = ui[ui.index("function flipSide(m)") :]
    flip = flip[: flip.index("\n  }\n")]
    assert "draw2D.picked = { i: p.j, j: p.i }" in flip
    assert "push([p.j, p.i, -at])" in flip
    # clicking an atom on the still half hands it the movement
    assert "if (!far.has(a)) flipSide(m);" in ui
    # a ring bond has no side of its own, and sideOf says so rather than looping
    side = ui[ui.index("function sideOf(m, i, j)") :]
    side = side[: side.index("\n  }\n")]
    assert "return null;  // a ring: no side of its own" in side
    # and the server agrees: swinging a ring bond is a no-op
    s = boonza.from_smiles("c1ccccc1O")
    session = viewer.Session(s)
    atoms = session.ligand2d()["atoms"]
    base = session.ligand2d()["svg"]
    assert session.ligand2d(branches=[[atoms[0], atoms[1], 90]])["svg"] == base


def test_the_2d_panel_sees_every_ligand_on_show(served):
    """It looked at the current model alone, so opening a receptor beside an SDF of
    designs drew whatever the receptor carried -- a glycol -- and there was no way
    from there to the designs, each of which is a model of its own."""
    rec = boonza.load(DATA / "2HYY_A.pdb.gz")
    v = viewer.Viewer([
        viewer.Model("receptor", lambda: viewer.Session(rec)),
        viewer.Model("2PM1", lambda: viewer.Session(boonza.from_smiles("c1ccccc1O"))),
        viewer.Model("2PM2", lambda: viewer.Session(boonza.from_smiles("CCOC(=O)c1ccccc1"))),
    ])  # fmt: skip
    get, post = served(v)
    status, _, body = get("api/ligands?ms=0,1,2")
    found = json.loads(body)["ligands"]
    assert status == 200
    assert {x["model"] for x in found} == {"receptor", "2PM1", "2PM2"}
    # each entry says which model and which of that model's ligands it is
    for x in found:
        assert x["k"] < len(v.session(x["m"]).ligand_molecules())
    # only the models asked for
    only = json.loads(get("api/ligands?ms=1")[2])["ligands"]
    assert {x["model"] for x in only} == {"2PM1"}
    assert json.loads(get("api/ligands?ms=")[2])["ligands"] == []
    # a model that is not there is skipped rather than refusing the lot
    assert json.loads(get("api/ligands?ms=0,99")[2])["ligands"]


def test_the_2d_panel_follows_what_is_on_show():
    """Hiding a model takes its ligands out of the list, and a model that is shown but
    not yet opened still has them -- shownModels() wants a topology, and a design
    straight out of an SDF has not been loaded, so a whole series was missing."""
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    listing = ui[ui.index("async function ligandList()") :]
    listing = listing[: listing.index("\n  }\n")]
    assert "app.live().filter(x => x.shown)" in listing
    assert "app.shownModels()" not in listing
    assert "api/ligands?ms=" in listing
    # showing or hiding a model redraws the panel
    models = ui[ui.index("app.onModels = () => {") :]
    models = models[: models.index("\n  };\n")]
    assert "refresh2D" in models
    # and a different molecule starts its own picture, rather than wearing the last
    # one's turns and swings
    assert "another molecule: its own picture, not the last one's" in ui


def test_the_swing_slider_draws_as_it_moves_and_asks_once_at_the_end():
    """A new picture from the server at every step of the slider was never going to be
    smooth: each is a whole molecule laid out and drawn again, and they queue up behind
    the slider.  The swinging half is turned in the drawing already on the page while
    it moves, and the server draws it once when the slider is let go."""
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    row = ui[ui.index("function swingRow(m, out)") :]
    row = row[: row.index("\n  }\n")]
    assert "slider.oninput = () => {" in row and "preview(+slider.value)" in row
    assert "slider.onchange = () => swingTo(+slider.value);" in row
    # nothing is asked for while it moves
    assert "swingTo" not in row.split("slider.oninput")[1].split("slider.onchange")[0]
    look = ui[ui.index("function previewer(m, out, bond, far, from)") :]
    look = look[: look.index("\n  }\n")]
    # RDKit labels every path with the atoms it belongs to; the moving pieces are those
    # whose atoms are all on the far side
    assert "atom-" in look and "atoms.every(a => mine.has(a))" in look
    # the pivot moves with them, or the bonds out of it come away from their atoms
    assert "drawing comes apart" in ui
    # a drawing's y points down and a molecule's up, so the angle is negated
    assert "const by = -(degrees - from);" in look


def test_the_2d_controls_stay_on_one_line():
    """A wrapped row of controls cost the drawing its height."""
    css = (Path(boonza.__file__).parent / "data/viewer/style.css").read_text(encoding="utf-8")
    tools = css[css.index(".lig2d-tools {") :]
    tools = tools[: tools.index("}") + 1]
    assert "flex-wrap: nowrap" in tools and "overflow-x: auto" in tools


def test_the_spots_and_handles_swing_with_the_drawing():
    """They sit over the drawing rather than in it, so an SVG transform does not reach
    them: through a swing they stayed where the atoms used to be, as dots over a
    molecule that had moved out from under them."""
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    # each one says which atoms it is on, and where it started
    assert "hit.dataset.on = String(out.atoms[k]);" in ui
    assert "turn.dataset.on = `${i},${j}`;" in ui
    assert "hit.dataset.at" in ui and "turn.dataset.at" in ui
    look = ui[ui.index("function previewer(m, out, bond, far, from)") :]
    look = look[: look.index("\n  }\n")]
    assert ".lig2d-svg .hit, .lig2d-svg .turn" in look
    assert "mark.node.style.left" in look and "mark.node.style.top" in look
    assert "dots over a molecule that has moved" in ui


def test_the_2d_drawing_is_copied_as_vector_with_no_background():
    """A drawing copied out of the panel is SVG, which an illustrator opens as shapes,
    and RDKit is asked for a transparent one, so it drops onto any colour."""
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    copier = ui[ui.index("async function copy2D(out)") :]
    copier = copier[: copier.index("\n  }\n")]
    assert "image/svg+xml" in copier and "XMLSerializer" in copier
    assert "toBlob" not in copier and "image/png" not in copier
    # the drawing itself carries no background
    s = boonza.from_smiles("c1ccccc1O")
    svg = viewer.Session(s).ligand2d()["svg"]
    assert "<rect" not in svg


def test_nothing_is_left_behind_when_a_bond_swings():
    """RDKit draws a few small marks after the bonds with no class at all -- nothing
    ties them to an atom -- so the swing left them where they were, as pale dots over
    a molecule that had moved on.  A piece that names no atom is given to the atom it
    is nearest, and goes where that one goes."""
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    look = ui[ui.index("function previewer(m, out, bond, far, from)") :]
    look = look[: look.index("\n  }\n")]
    assert "const nearest = (x, y) =>" in look
    assert 'querySelectorAll("path, ellipse, circle, line, text")' in look
    assert "no atom named: take the middle of what it draws" in look
    assert "dots over a molecule that has" in look


def test_clicking_again_or_past_it_lets_go():
    """The same bond, the same atom, the drawing past both of them, or the view
    itself: each lets go of what was picked, rather than leaving it held with no way
    out but the cross."""
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    drop = ui[ui.index("function drop2D(selection = false)") :]
    drop = drop[: drop.index("\n  }\n")]
    assert "draw2D.picked = null" in drop and "app.clearSelection()" in drop
    # the same bond again
    pick = ui[ui.index("function pickBond(e, m, atoms)") :]
    pick = pick[: pick.index("function drop2D(")]
    assert "the same bond again lets it go" in pick and "drop2D(true)" in pick
    # the same atom again
    assert "the same atom again lets it go, as clicking past it does" in ui
    # a click on the drawing that is not on anything in it
    assert 'e.target.closest(".hit, .turn, .lig2d-tools, .lig2d-swing")' in ui
    # and a click in the view
    assert '$("view").addEventListener("pointerdown"' in ui
    # choosing which half swings still wins over letting go, when a bond is held
    atom = ui[ui.index("// with a bond picked, an atom says which half should move") :]
    atom = atom[: atom.index("app.select(m, [a]")]
    assert "flipSide(m)" in atom and atom.index("flipSide") < atom.index("the same atom again")


def test_a_design_can_carry_its_own_measured_pka():
    """The pKa table has one value per functional class, which is the crude part of
    logD.  A design that has been measured says so in its own SDF field, and that value
    replaces the table for it."""
    from boonza.viewer.outputs import measured_pka

    assert measured_pka({}) == {}
    assert measured_pka({"pka_base": 9.5}) == {"base": [9.5]}
    assert measured_pka({"pka_acid": "2.2", "pka_base": "9.0,12.5"}) == {
        "acid": [2.2], "base": [9.0, 12.5]}  # fmt: skip
    # an unreadable value is dropped, not fatal: the rest of the design still computes
    assert measured_pka({"pka_base": "about nine"}) == {}
    assert measured_pka({"pka_base": "9.0,oops"}) == {"base": [9.0]}

    s = boonza.from_smiles("CC(C)NCC(O)COc1cccc2ccccc12")  # propranolol
    v = viewer.Viewer([viewer.Model("LIG1", lambda: viewer.Session(s), group="series 1")])
    plain = v.series_properties("series 1")[0]["logD"]
    v.models[0].row["pka_base"] = "9.5"
    given = v.series_properties("series 1")
    # the cache is keyed on the measured value too, or the table's number would stand
    assert given[0]["logD"] != plain
    page = v.series_report("series 1")
    assert "measured base 9.5" in page


def test_the_series_table_sorts_on_several_columns_at_once():
    """Clicking a second heading replaced the key rather than adding to it, so "by
    series, then by logD" could not be asked for.  Shift-click adds a key."""
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    assert "function byColumns(keys)" in ui
    # a plain click starts again from one column; a shift-click appends
    assert "if (e.shiftKey) {" in ui
    assert "keys.push({ column: c, descending: false })" in ui
    # onColumn returns 0 on a tie, which is what lets the next key decide
    assert "if (x === y) return 0;" in ui
    # the heading numbers the keys so their order is never a guess
    assert "keys.length > 1 ? rank + 1" in ui
    assert "shift-click to sort within the columns already chosen" in ui


# --- the ligand's numbers, live in the corner of the window ---------------------------


def _lig_session(smiles="CC(C)Cc1ccc(C(C)C(=O)O)cc1"):
    """A one-ligand session: the residue is named so the ligand selection finds it."""
    s = boonza.from_smiles(smiles)
    for r in range(s.nresidues):
        s.residues["name"][r] = "LIG"
    return viewer.Session(s)


def test_the_ligand_readout_gives_the_four_numbers_and_the_reports_own_values():
    """MW, heavy atoms, logP and logD of the ligand, for the readout at the top left.
    They must be the ADME report's own values, computed the same way: a design that read
    one logD in the corner of the window and another in its report would be worse than
    no readout at all."""
    pytest.importorskip("rdkit")
    from rdkit import Chem

    from boonza.viewer import admet

    p = _lig_session().ligand_properties()
    assert p["name"] == "LIG"
    assert p["heavy atoms"] == 15
    assert p["MW"] == pytest.approx(206.3, abs=0.1)
    want = admet.properties(Chem.MolFromSmiles("CC(C)Cc1ccc(C(C)C(=O)O)cc1"))
    for key in ("MW", "heavy atoms", "cLogP", "logD"):
        assert p[key] == want[key], key
    # an acid, so logD is well below logP -- the readout is worth having only if it moves
    assert p["logD"] < p["cLogP"] - 2


def test_the_readout_is_of_the_neutral_parent_however_the_ligand_is_drawn():
    """A ligand out of a prepared structure is drawn as the simulation needed it: the
    acid deprotonated, the amine protonated.  The readout must not change when it is,
    or the same compound would read two different logD values depending on which file
    it came from."""
    pytest.importorskip("rdkit")
    for neutral, prepared in (("CC(C)Cc1ccc(C(C)C(=O)O)cc1", "CC(C)Cc1ccc(C(C)C(=O)[O-])cc1"),
                              ("CC(C)NCC(O)COc1cccc2ccccc12",
                               "CC(C)[NH2+]CC(O)COc1cccc2ccccc12")):  # fmt: skip
        a = _lig_session(neutral).ligand_properties()
        b = _lig_session(prepared).ligand_properties()
        for key in ("MW", "heavy atoms", "cLogP", "logD"):
            assert a[key] == pytest.approx(b[key], abs=0.01), (key, prepared)


def test_the_ligand_readout_is_served_and_says_so_when_there_is_no_ligand(served):
    """The route the page polls after every edit.  No ligand is not an error that should
    empty the window: the readout hides itself instead."""
    pytest.importorskip("rdkit")
    get, _post = served(_lig_session())
    status, _headers, body = get("api/ligprops?m=0&which=0&sel=")
    assert status == 200
    out = json.loads(body)
    assert out["heavy atoms"] == 15 and out["logD"] < out["cLogP"]

    # nothing the ligand selection will have (water is not a ligand): the route answers
    # an error rather than a number, and the readout hides itself on it
    water = boonza.from_smiles("CCO")
    for r in range(water.nresidues):
        water.residues["name"][r] = "HOH"
    get, _post = served(viewer.Session(water))
    status, _headers, body = get("api/ligprops?m=0&which=0&sel=")
    assert status == 200 and "error" in json.loads(body)


def test_the_readout_refreshes_on_the_drawing_s_trigger_and_shares_its_ligand():
    """Both left-hand panels go through ligandTarget(), so the picture and the numbers
    beside it are always of the same molecule; and the numbers are refreshed from
    footerEdit(), which every edit and every selection reaches.  Hooking them to
    separate triggers is what would let them drift apart."""
    here = Path(boonza.__file__).parent / "data/viewer"
    ui = (here / "ui.js").read_text(encoding="utf-8")
    assert "async function ligandTarget()" in ui
    # the drawing asks it too, rather than keeping its own copy of the resolution
    body = ui[ui.index("async function refresh2D()") :][:1200]
    assert "await ligandTarget()" in body
    # the drawing's arrows step through the ligands the target was chosen from: it hands
    # them over, or the panel has no `all` to give its toolbar and says so instead of drawing
    assert "const { m, ids, within, all } = target;" in body
    assert "return m?.topo ? { m, ids, within, all } : null;" in ui
    footer = ui[ui.index("function footerEdit()") :]
    footer = footer[: footer.index('const box = $("footer-edit")')]
    assert "refreshLigProps" in footer and "refresh2D" in footer
    assert "api/ligprops?m=" in ui and 'add("h", out.name' in ui
    # on unless turned off, and the choice is remembered
    main = (here / "main.js").read_text(encoding="utf-8")
    assert 'ligProps: localStorage.getItem("boonza.ligprops") !== "0"' in main
    assert '{ label: "Ligand Numbers"' in ui
    style = (here / "style.css").read_text(encoding="utf-8")
    assert "#ligprops {" in style and "#ligprops[hidden]" in style
    assert 'id="ligprops"' in (here / "index.html").read_text(encoding="utf-8")


def test_an_edited_ligands_weight_is_the_whole_molecules():
    """The mass column defaults to 0.0, and an edit fills it in only for the atoms it
    touched.  Summing the column as it stood made an edited ligand's MW the mass of the
    single atom that had just been changed -- 14.01 for a carbon turned nitrogen -- so
    the missing masses are filled in atom by atom, not all or nothing."""
    pytest.importorskip("rdkit")
    session = _lig_session()
    masses = session.system.atoms["mass"]
    assert not np.asarray(masses, dtype=float).any()  # none to begin with
    masses[4] = 14.01  # as an edit of that one atom leaves it
    whole = session.ligand_properties()["MW"]
    assert whole == pytest.approx(206.3, abs=0.2), whole


# --- the membrane guides --------------------------------------------------------------


def test_the_membrane_guides_are_three_nanometres_apart_about_z_equals_zero():
    """Two planes perpendicular to z with a sphere at the origin, for turning a protein
    into a bilayer.  The midplane is z = 0 and the separation is a HYDROPHOBIC thickness,
    because that is the convention boonza's own builder already works in: bilayer() puts
    the midplane at the centre of the box and, with protein_origin, the protein's z = 0
    there, "as OPM orients structures".  30 A, not the 38-40 A the phosphates sit apart
    -- a transmembrane domain aligned to that buries polar surface in the acyl chains."""
    here = Path(boonza.__file__).parent / "data/viewer"
    main = (here / "main.js").read_text(encoding="utf-8")
    ui = (here / "ui.js").read_text(encoding="utf-8")
    body = main[main.index("function membraneGuides(") :][:4000]
    assert "const half = g.d / 2" in body  # the planes straddle z = 0, not z = d
    assert "g.radius ?? half" in body  # the sphere is inscribed: tangent to both planes
    assert "noclip" in main and "emptyLayer(" in main
    # off unless asked for, and it survives a saved session
    assert "  membrane: null," in main
    assert "membrane: state.membrane" in main and "membrane: page.membrane || null" in main
    assert "if (state.membrane) scene.layers.push(...membraneGuides(" in main
    # the default, and the number that is not the one to use, are both written down
    assert "[30, " in ui and "hydrophobic" in ui and "phosphate" in ui
    # the guides are part of the builder they place a protein for, under Build; View
    # keeps the bilayer's alone, planes and sphere, for seeing where a structure lies
    assert '{ label: "Membrane Guides…", run: () => guidesPanel()' in ui
    assert 'panel("guides", "Membrane Guides"' in ui and "sphere inscribed" in ui
    # a bilayer's planes are the size typed, x and y each, and follow it as it is typed
    assert "span: x > 0 ? [x, y] : null" in ui and "i.onchange = i.oninput = " in ui
    assert "const [sx, sy] = Array.isArray(fit) ? fit : [fit, fit];" in main
    assert '{ label: "Membrane Builder…", run: () => membranePanel()' in ui
    build = ui[ui.index("    Build: () => [") :][:900]
    assert "Membrane Builder" in build
    assert "Membrane Builder" not in ui[ui.index("const viewItems") :][:3500]


def test_a_curved_membrane_has_guides_of_its_own_shape():
    """A vesicle's guides are two spheres and a tube's two cylinders, the hydrophobic
    thickness apart about the midsurface.  The protein does not move: the origin is still
    where it sits and +z still the normal, so the centre of curvature is at z = -R."""
    main = (Path(boonza.__file__).parent / "data/viewer/main.js").read_text(encoding="utf-8")
    body = main[main.index("function curvedGuides(") :][:2200]
    assert "[R + g.d / 2, R - g.d / 2]" in body and "- R]" in body
    assert "mesh" not in body and "spheres" not in body  # lines, hiding nothing
    assert 'if (g.shape === "vesicle" || g.shape === "tube") return curvedGuides(' in main


def test_the_membrane_builder_lists_the_lipids_of_the_force_field_it_builds_in():
    """What a membrane can be made of is read from the force field's own lipid files, so
    the list differs with the resolution, and each lipid comes with its beads there --
    Martini 3's POPC is not Martini 2's -- for the page to draw."""
    v = viewer.Viewer([])
    three = {x["name"]: x for x in v.lipids("martini3")}
    two = {x["name"]: x for x in v.lipids("martini2")}
    assert {"POPC", "POPS", "CHOL"} <= set(three) and "POPC" in two
    assert set(two) != set(three) and "DLIPC" in two and "DLIPC" not in three
    popc = three["POPC"]
    assert popc["beads"][:2] == ["NC3", "PO4"] and popc["charge"] == 0
    assert len(popc["xyz"]) == 3 * len(popc["beads"]) == 3 * len(popc["types"])
    assert len(popc["bonds"]) == len(popc["beads"]) - 1  # every bead reached
    # the lipidome is a resolution of its own: sphingomyelin and PI among several
    # hundred, and its POPC with one bond more, PO4 to both glycerol beads
    more = {x["name"]: x for x in v.lipids("martini3.lipidome")}
    assert len(three) == 113 and len(more) > 600 and {"PSM", "POPI", "TO"} <= set(more)
    assert "PSM" not in three and len(more["POPC"]["bonds"]) == len(more["POPC"]["beads"])
    assert three["POPS"]["charge"] == -1
    assert three["POPC"]["types"] != two["POPC"]["types"]
    with pytest.raises(ValueError, match="all-atom membrane is not built yet"):
        v.lipids("aa")
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    assert "api/lipids?model=" in ui and "function drawLipid(" in ui
    assert '["aa", "All-atom (not yet)"]' in ui and 'o.disabled = v === "aa"' in ui


@pytest.mark.slow
@pytest.mark.parametrize("shape", ["bilayer", "vesicle", "tube"])
def test_the_membrane_builder_builds_each_shape_around_copies_of_a_protein(shape, tmp_path):
    """Build | Membrane Builder: the protein model coarse-grained where it lies against
    the guides, copies of it kept apart, lipids in the shares asked for in each leaflet,
    and a report of what each leaflet got and how much of it the protein takes."""
    v = viewer.Viewer([])
    v.build_peptide("L" * 22, "helix")
    s = v.models[0].load().system
    x = np.asarray(s.positions, float)
    axis = np.linalg.svd(x - x.mean(0))[2][0]
    z = np.array([0.0, 0.0, 1.0])
    c, k = float(axis @ z), np.cross(axis, z)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    s.positions = (x - x.mean(0)) @ (np.eye(3) + K + K @ K / (1 + c)).T  # across the membrane
    added, report = v.build_membrane(
        shape,
        "martini3",
        {"POPC": 3, "CHOL": 1},
        {"POPC": 1},
        protein=0,
        copies=2,
        distance=2.0,
        radius=4.5,
        length=7.0,
        water=1.5,
        folder=str(tmp_path / "run"),
    )
    assert report["shape"] == shape and report["copies"] == 2
    first, second = report["leaflets"]
    assert abs(first["lipids"]["POPC"] - 3 * first["lipids"]["CHOL"]) <= 3
    assert set(second["lipids"]) == {"POPC"}
    assert first["protein_area"] > 50 and second["protein_area"] > 50  # Å², two helices
    if shape != "bilayer":  # the outer leaflet is the larger one
        assert sum(first["lipids"].values()) > sum(second["lipids"].values())
    model = v.models[added[0]]
    built = model.load()
    assert built.cg and model.group == "built" and shape in model.name
    assert built.system.natoms == report["beads"]
    assert len(built.system.select("name BB").ids) == 2 * 22
    assert (tmp_path / "run" / "cg.dms").exists() and (tmp_path / "run" / "view.dms").exists()
    with pytest.raises(ValueError, match="coarse-grained already"):
        v.build_membrane(shape, "martini3", {"POPC": 1}, protein=added[0])
    with pytest.raises(ValueError, match="nm apart|needed"):
        v.build_membrane(shape, "martini3", {"POPC": 1}, protein=0, copies=40, distance=3.0,
                         radius=4.5, length=7.0, size=[6.0])  # fmt: skip


def test_the_guides_are_wireframe_so_they_never_hide_what_is_being_placed():
    """The camera starts looking down z, which is face-on to these planes: a filled plane
    washes the whole view, and a solid sphere at the origin is buried inside the protein,
    which is where it is least useful.  So the planes carry a grid and the sphere is
    three great circles -- readable from every angle, hiding nothing."""
    here = Path(boonza.__file__).parent / "data/viewer"
    main = (here / "main.js").read_text(encoding="utf-8")
    assert "MEMBRANE_GRID" in main
    body = main[main.index("function membraneGuides(") :][:4000]
    assert "great circles" in main[main.index("function membraneGuides(") - 900 :]
    assert body.count("emptyLayer(") == 2  # a faint fill, and the lines that do the work
    assert "spheres" not in body  # the sphere is lines, not an impostor that would occlude


def test_the_command_line_does_not_cover_the_atom_information():
    """The command line and the atom information are both at the top left of the view,
    so opening the line used to hide what the atom under the pointer is -- exactly what
    someone typing a selection wants to read.  Everything in that corner clears the
    line by its own measured height instead of a guessed one, so it stays right whatever
    the font or a narrow window does to it."""
    here = Path(boonza.__file__).parent / "data/viewer"
    ui = (here / "ui.js").read_text(encoding="utf-8")
    style = (here / "style.css").read_text(encoding="utf-8")
    assert "function clearsCLI()" in ui
    assert "cli.offsetHeight" in ui  # measured, not a constant that drifts
    assert ui.count("clearsCLI()") >= 4  # open, close, resize, and the start
    for rule in ("#message {", "#ligprops {"):
        line = style[style.index(rule) :][: style[style.index(rule) :].index("}")]
        assert "var(--cli-h, 0px)" in line, rule


@pytest.mark.slow
def test_a_peptide_like_ligand_has_a_ribbon(tmp_path):
    """A pseudopeptide or a peptide mimic that is one ligand residue, its atoms named
    anyhow, is traced all the same: its backbone is found from the bonds (a nitrogen,
    one to four atoms, a carbonyl; units joined carbonyl to nitrogen), sent to the page
    beside the residues' trace, and drawn by a cartoon of its own."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from boonza.analyze import backbone_strands

    def system(smiles):
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        AllChem.EmbedMolecule(mol, randomSeed=7)
        Chem.MolToMolFile(mol, str(tmp_path / "ligand.sdf"))
        return boonza.load(tmp_path / "ligand.sdf"), mol

    def traced(smiles):
        s, mol = system(smiles)
        return [[t for t, _ in run] for run in backbone_strands(s)], s, mol

    # Ala-Asp-Gln-Lys: the alpha carbons in order, the side chains' carbonyls leading nowhere
    runs, s, mol = traced("C[C@H](N)C(=O)N[C@@H](CC(=O)O)C(=O)N[C@@H](CCC(N)=O)C(=O)"
                          "N[C@@H](CCCCN)C(=O)O")  # fmt: skip
    alpha = {m[1] for m in mol.GetSubstructMatches(Chem.MolFromSmarts("[NX3][CX4]C(=O)"))}
    assert len(runs) == 1 and len(runs[0]) == 4 and set(runs[0]) == alpha
    guides = [g for _, g in backbone_strands(s)[0]]
    assert all(s.atoms["anum"][g] == 8 for g in guides)
    # a beta-alanine and a proline in the chain, and a peptoid, are one run each
    assert [
        len(r) for r in traced("C[C@H](N)C(=O)NCCC(=O)N[C@@H](C)C(=O)N1CCC[C@H]1C(=O)O")[0]
    ] == [4]
    assert [len(r) for r in traced("CC(=O)N(C)CC(=O)N(CC)CC(=O)N(Cc1ccccc1)CC(=O)N")[0]] == [3]
    # a ring of units closes on its first
    ring = traced("C[C@H]1NC(=O)[C@H](C)NC(=O)[C@H](C)NC(=O)[C@H](C)NC(=O)[C@H](C)NC1=O")[0]
    assert len(ring) == 1 and len(ring[0]) == 6 and ring[0][0] == ring[0][-1]
    # two amino acids, or an amide on a drug, are no backbone
    assert traced("C[C@H](N)C(=O)N[C@@H](C)C(=O)O")[0] == []
    assert traced("CC(C)Cc1ccc(cc1)C(C)C(=O)NCC(=O)O")[0] == []

    s, _ = system("CC(=O)N[C@@H](Cc1ccccc1)C(=O)NCCC(=O)N[C@@H](CC(C)C)C(=O)N(C)CC(=O)N")
    topo = viewer.Session(s).topology()
    assert all(t < 0 for t in topo["residues"]["trace"])  # one residue, nothing named
    (run,) = topo["strands"]
    assert len(run) == 4
    ribbon = [r for r in topo["reps"] if r["style"] == "cartoon"]
    assert [r["label"] for r in ribbon] == ["backbone"]
    assert set(s.select(ribbon[0]["sel"]).ids) == {t for t, _, _ in run}
    assert all(code in ("H", "E", "C") for _, _, code in run)  # how each point is drawn
    # a protein's residues are traced as they were, and nothing is found over them
    protein = viewer.Session(settled_peptide("GGGGGG")).topology()
    assert protein["strands"] == [] and any(t >= 0 for t in protein["residues"]["trace"])

    here = Path(boonza.__file__).parent / "data/viewer"
    geometry = (here / "geometry.js").read_text(encoding="utf-8")
    main = (here / "main.js").read_text(encoding="utf-8")
    assert "function ribbonRuns(topo, pos, inRep, ss)" in geometry
    assert "for (const seg of ribbonRuns(topo, pos, inRep, ss))" in geometry
    assert "R.trace[A.residue[a]] >= 0 || topo.strandAtoms[A.residue[a]]" in main
    # the atoms beside the ribbon meet it: no half bond into the air
    assert "for (const t of m.topo.strandAtoms[r] || []) reach[t] = 1;" in main


def _gamma_aa(tmp_path, units: int = 4, pieces: bool = False):
    """A sulfono-gamma-AA oligomer (units of N-CA-CM-N(SO2Me)-CT-C(=O)), one ligand
    residue with nothing named.  ``pieces``: cut between CA and CM of every unit but
    the first, each piece capped with a methyl that sits on the other piece's atom --
    as a molecule drawn piece by piece and never merged is saved."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Geometry import Point3D

    smiles = "CC(=O)" + "N[C@@H](C)CN(S(C)(=O)=O)CC(=O)" * units + "N"
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=11)
    if pieces:
        unit = Chem.MolFromSmarts("[NX3;H1][CX4;H1]([CH3])[CH2][NX3]S")
        cuts = sorted((m[1], m[3]) for m in mol.GetSubstructMatches(unit))[1:]
        rw, xyz = Chem.RWMol(mol), mol.GetConformer().GetPositions()
        added = []
        for ca, cm in cuts:
            rw.RemoveBond(ca, cm)
            for stays, twin in ((ca, cm), (cm, ca)):  # a methyl on each, on the other's atom
                c = rw.AddAtom(Chem.Atom(6))
                rw.AddBond(stays, c, Chem.BondType.SINGLE)
                added.append((c, xyz[twin]))
                for k in range(3):
                    h = rw.AddAtom(Chem.Atom(1))
                    rw.AddBond(c, h, Chem.BondType.SINGLE)
                    added.append((h, xyz[twin] + 0.6 * np.eye(3)[k]))
        mol = rw.GetMol()
        conf = Chem.Conformer(mol.GetNumAtoms())
        for a, x in [*enumerate(xyz), *added]:
            conf.SetAtomPosition(a, Point3D(*map(float, x)))
        mol.RemoveAllConformers()
        mol.AddConformer(conf)
        Chem.SanitizeMol(mol)
    Chem.MolToMolFile(mol, str(tmp_path / "gamma.sdf"))
    return boonza.load(tmp_path / "gamma.sdf"), Chem.MolToSmiles(Chem.MolFromSmiles(smiles))


@pytest.mark.slow
def test_a_gamma_aa_backbone_is_traced_and_superposed(tmp_path):
    """A gamma-AA unit's backbone is six atoms, N-C-C-N-C-C(=O), in the place of two
    amino acids: found from the bonds as any other unit is, so the oligomer has its
    ribbon.  The atom after each nitrogen stands where an alpha carbon would (3.6 to
    3.8 A apart), and through those it is superposed, on another of its kind or on a
    protein -- by structure or in order, since it has no sequence."""
    from rdkit import Chem

    from boonza.analyze import backbone_alphas, backbone_strands
    from boonza.build import peptide

    s, _ = _gamma_aa(tmp_path, 8)
    (run,) = backbone_strands(s)
    anum = np.asarray(s.atoms["anum"])
    (alphas,) = backbone_alphas(s)
    assert len(alphas) == 16 and all(anum[a] == 6 for a in alphas)
    # the ribbon runs through both of a unit's alpha-like carbons, as it would through
    # the two alpha carbons of N-CA-C(=O)-N-CA-C(=O); the second has the carbonyl's oxygen
    assert [t for t, _ in run] == alphas
    assert [g for _, g in run][::2] == [-1] * 8 and all(anum[g] == 8 for _, g in run[1::2])
    # the first unit whole, though its amide follows the acetyl's carbonyl: its CA is traced
    first = s.to_rdkit().GetSubstructMatch(Chem.MolFromSmarts("CC(=O)N[CH1]([CH3])"))[4]
    assert alphas[0] == first
    gaps = np.linalg.norm(np.diff(s.positions[alphas], axis=0), axis=1)
    # near where alpha carbons are (an embedded conformer: its torsions differ by platform)
    assert gaps.min() > 2.4 and gaps.max() < 4.1
    # an amino acid has one such atom, its alpha carbon
    tetra = peptide("AGAG")
    assert backbone_alphas(tetra) == [tetra.select("name CA").ids.tolist()]

    topo = viewer.Session(s).topology()
    assert topo["alphas"] == [alphas] and [len(r) for r in topo["strands"]] == [16]
    assert all(c in "HEC" for _, _, c in topo["strands"][0])
    assert [r["label"] for r in topo["reps"] if r["style"] == "cartoon"] == ["backbone"]

    # onto a copy of itself that was moved: atom for atom, and by structure
    moved = _rotated(s, 0.9, [12.0, -7.0, 3.0])
    for method in ("pair", "cealign"):
        mobile = viewer.Session(moved.clone(np.arange(moved.natoms)))
        out = mobile.align(viewer.Session(s), method)
        assert out["rmsd"] < 0.05 and out["pairs"] >= 14, (method, out)
        assert np.allclose(mobile.system.positions, s.positions, atol=0.05)
    assert boonza.cealign(moved, s, apply=False).rmsd < 0.05
    # onto a protein: its alpha carbons, by structure; in order where as many are chosen
    helix = viewer.Session(peptide("A" * 24, conformation="helix"))
    mobile = viewer.Session(s)
    out = mobile.align(helix, "cealign")
    assert out["pairs"] >= 8 and np.isfinite(out["rmsd"])
    out = mobile.align(helix, "pair", ref_sel="name CA and resid 2 to 17")
    assert out["pairs"] == 16
    with pytest.raises(ValueError, match="as many atoms"):
        mobile.align(helix, "pair")
    # it has no sequence: said, not a traceback from the aligner
    for method in ("matchmaker", "superpose"):
        with pytest.raises(ValueError, match="no residues with a sequence"):
            mobile.align(helix, method)
    # a protein is superposed as it was
    a, b = viewer.Session(peptide("ACDEFGHIKLMNPQRSTVWY")), peptide("ACDEFGHIKLMNPQRSTVWY")
    assert a.align(viewer.Session(b), "matchmaker")["rmsd"] < 0.05

    here = Path(boonza.__file__).parent / "data/viewer"
    ui = (here / "ui.js").read_text(encoding="utf-8")
    assert "const alphaLike = m =>" in ui and "topo.alphas" in ui
    panel = ui[ui.index("async function alignPanel(") :][:6000]
    assert (
        "alphaLike(m)" in panel and '"cealign"' in panel[panel.index("const how = () =>") :][:500]
    )


@pytest.mark.slow
def test_a_helix_is_turned_about_its_axis(tmp_path, served):
    """Build | Turn About Helix Axis turns a molecule about the axis of its helix and
    slides it along it: the axis is read from the trace (the alpha carbons, or what
    stands for them in a backbone found from bonds) and stays where it was, so the
    helix keeps its place and only its face and register change."""
    from boonza.build import peptide
    from boonza.viewer import edit

    # an ideal alpha helix's alpha carbons: 2.3 A from the axis, 100 degrees and 1.5 A on
    k = np.arange(12)
    ideal = np.c_[2.3 * np.cos(np.radians(100) * k), 2.3 * np.sin(np.radians(100) * k), 1.5 * k]
    centre, axis, radius = edit.helix_axis(ideal + [3.0, -2.0, 7.0])
    assert np.allclose(axis, [0, 0, 1], atol=1e-6) and abs(radius - 2.3) < 1e-6  # first to last
    assert np.allclose(centre[:2], [3.0, -2.0], atol=1e-6)
    helix = peptide("A" * 20, conformation="helix")
    ca = helix.select("name CA").ids
    centre, axis, radius = edit.helix_axis(helix.positions[ca])
    assert 2.2 < radius < 2.4
    assert axis @ (helix.positions[ca[-1]] - helix.positions[ca[0]]) > 0  # N to C
    with pytest.raises(ValueError, match="at least 4 points"):
        edit.helix_axis(helix.positions[ca[:3]])
    # a trace that does not wind: its long axis
    line = np.outer(np.arange(6.0), [1.0, 2.0, 2.0]) + [0.0, 0.0, 1.0]
    assert np.allclose(edit.helix_axis(line)[1], np.array([1.0, 2.0, 2.0]) / 3)

    boonza.save(helix, tmp_path / "helix.pdb")
    v = viewer.from_paths([tmp_path / "helix.pdb"])
    get, post = served(v)
    before = np.array(v.session(0).system.positions)
    status, out = post("api/turn_helix", {"m": 0, "degrees": 100, "slide": 1.5})
    assert status == 200 and out["trace"] == 20 and out["atoms"] == helix.natoms
    after = np.array(v.session(0).system.positions)
    c2, a2, r2 = edit.helix_axis(after[ca])
    assert a2 @ axis > 0.99999 and abs(r2 - radius) < 1e-3  # (the file's three decimals)
    step = c2 - centre
    assert abs(step @ axis - 1.5) < 1e-3 and np.linalg.norm(step - (step @ axis) * axis) < 1e-3
    # one residue of register: each alpha carbon is near where the next one was
    assert np.linalg.norm(after[ca[:-1]] - before[ca[1:]], axis=1).mean() < 1.0
    assert post("api/undo", {"m": 0})[0] == 200
    assert np.allclose(v.session(0).system.positions, before)
    # four full quarter turns are no turn; the atoms' own molecule moves, the rest stay
    for _ in range(4):
        post("api/turn_helix", {"m": 0, "atoms": [int(ca[3])], "degrees": 90})
    assert np.allclose(v.session(0).system.positions, before, atol=1e-6)

    # a backbone found from bonds is turned about the axis of its alpha-like atoms
    s, _ = _gamma_aa(tmp_path, 4)
    ses = viewer.Session(s)
    moving, trace = ses.helix_trace()
    assert len(moving) == s.natoms and len(trace) == 8
    assert ses.turn_helix((), 45)["trace"] == 8
    with pytest.raises(ValueError, match="no backbone to read an axis from"):
        viewer.Session(boonza.from_smiles("c1ccccc1")).turn_helix((), 45)

    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    # the page's sliders, bottom middle: it asks for the axis to show a turn as it is dragged
    status, out = post("api/helix_axis", {"m": 0, "atoms": [int(ca[3])]})
    assert status == 200 and out["trace"] == 20 and len(out["atoms"]) == helix.natoms
    assert abs(np.linalg.norm(out["axis"]) - 1) < 1e-6 and abs(out["radius"] - 2.3) < 0.2
    assert (
        '{ label: "Turn About Helix Axis", run: () => helixBar()' in ui and '"api/turn_helix"' in ui
    )
    assert '"api/helix_axis"' in ui
    page = Path(boonza.__file__).parent / "data/viewer"
    assert '<div id="helixbar" hidden>' in (page / "index.html").read_text(encoding="utf-8")
    assert "#helixbar { position: absolute; left: 50%;" in (page / "style.css").read_text(
        encoding="utf-8"
    )


@pytest.mark.slow
def test_cealign_takes_the_chain_that_fits(tmp_path):
    """A short helix set by structure against a complex -- a long chain and a helical
    peptide -- goes onto the peptide, which it fits atom for atom, with no chain named:
    CE over the whole reference keeps the longest path, along the long chain."""
    from boonza.build import peptide

    long = peptide("GSPGSGPSGGSPGSGSGPGSGSGSPGSGSGSGPSGSGSPG", conformation="extended")
    bound = peptide("AKLEELLKKAEELLKR", conformation="helix")
    bound.positions = bound.positions + [0.0, 15.0, 0.0]
    boonza.save(long, tmp_path / "long.pdb")
    boonza.save(bound, tmp_path / "bound.pdb")
    text = (tmp_path / "long.pdb").read_text().split("END")[0]
    for line in (tmp_path / "bound.pdb").read_text().splitlines():
        if line.startswith("ATOM"):
            text += line[:21] + "B" + line[22:] + "\n"
    (tmp_path / "complex.pdb").write_text(text + "END\n")
    ref = viewer.Session(boonza.load(tmp_path / "complex.pdb"))
    assert list(ref.system.chains["name"]) == ["A", "B"]

    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    helix = peptide("AAAAAAAAAAAA", conformation="helix")
    helix.positions = helix.positions @ turn.T + [30.0, -20.0, 9.0]
    mobile = viewer.Session(helix)
    out = mobile.align(ref, "cealign")
    # (None: the whole reference already led there; "B": its chain B, tried apart, did)
    assert out["rmsd"] < 1.5 and out["pairs"] >= 8 and out["chain"] in (None, "B")
    ca = mobile.system.positions[mobile.system.select("name CA").ids]
    on = ref.system.positions[ref.system.select("chain B and name CA").ids]
    near = np.linalg.norm(ca[:, None] - on[None], axis=2).min(axis=1)
    assert near.max() < 2.0  # on the peptide
    # a chain named is the chain taken, and one chain is never tried apart
    assert mobile.align(ref, "cealign", ref_sel="chain B and name CA")["chain"] is None


def test_overlapping_pieces_are_joined(tmp_path, served):
    """A molecule drawn in pieces, each capped with a methyl that sits on the next
    piece's atom, is several molecules with no backbone.  Build | Join Overlapping
    Pieces removes the caps and bonds the pieces where they met: the molecule it was
    drawn to be, atom for atom, with its ribbon.  The page says so when it opens."""
    from rdkit import Chem

    from boonza.viewer import edit

    whole, smiles = _gamma_aa(tmp_path, 4)
    s, _ = _gamma_aa(tmp_path, 4, pieces=True)
    assert s.nfragments == 4 and len(edit.overlaps(s)) == 6
    assert len(edit.overlaps(whole)) == 0
    with pytest.raises(ValueError, match="no atoms of separate molecules"):
        edit.join_overlaps(whole)

    v = viewer.from_paths([tmp_path / "gamma.sdf"])  # the pieces, written last
    get, post = served(v)
    topo = json.loads(get("api/topology?m=0")[2])
    assert topo["overlaps"] == 6 and topo["strands"] == []
    status, out = post("api/edit", {"m": 0, "op": "join"})
    assert status == 200 and out["joined"] == 6 and out["molecules"] == [4, 1]
    joined = v.session(0).system
    assert joined.natoms == whole.natoms and joined.nfragments == 1
    mol = joined.to_rdkit()
    Chem.SanitizeMol(mol)
    assert Chem.MolToSmiles(Chem.RemoveHs(mol)) == smiles
    # each atom that stayed is where it was, and the page is told which it was
    was = np.array(out["was"])
    assert (was >= 0).all() and len(set(was.tolist())) == joined.natoms
    assert np.allclose(joined.positions, s.positions[was])
    topo = json.loads(get("api/topology?m=0")[2])
    assert topo["overlaps"] == 0 and [len(r) for r in topo["strands"]] == [8]
    # Undo puts the pieces back
    assert post("api/undo", {"m": 0})[0] == 200
    assert v.session(0).system.nfragments == 4

    here = Path(boonza.__file__).parent / "data/viewer"
    ui = (here / "ui.js").read_text(encoding="utf-8")
    main = (here / "main.js").read_text(encoding="utf-8")
    assert '{ label: "Join Overlapping Pieces", run: joinPieces' in ui
    assert 'op: "join"' in ui and "topo.overlaps" in main


def test_a_trajectory_is_smoothed():
    """The player's "smooth" draws each atom at its average over that many frames on
    either side (VMD's smoothing window), fewer at the ends.  It is the page's doing, so
    the server's frames -- what is selected and analysed -- stay as they are; and an atom
    a frame wrapped across the box is averaged where the middle frame has it."""
    import shutil
    import subprocess

    here = Path(boonza.__file__).parent / "data/viewer"
    main = (here / "main.js").read_text(encoding="utf-8")
    ui = (here / "ui.js").read_text(encoding="utf-8")
    assert 'id="smooth"' in (here / "index.html").read_text(encoding="utf-8")
    drawn = main[main.index("async function drawnFrame(") :][:500]
    assert "Math.max(0, i - w)" in drawn and "Math.min(nframes - 1, i + w)" in drawn
    assert "if (last === first) return getFrame(model, i);" in drawn  # off: the frame itself
    assert "const f = await drawnFrame(m, k);" in main  # every frame shown goes through it
    assert "smooth: smoothing()," in main and '$("smooth").value = page.smooth || 0;' in main
    assert '$("smooth").onchange = () => app.setFrame(state.frame);' in ui
    assert 'case "smooth":' in ui

    node = shutil.which("node")
    if node is None:
        pytest.skip("node runs the averaging")
    rng = np.random.default_rng(3)
    box = np.array([[20.0, 0, 0], [4, 18, 0], [-3, 5, 16]])
    xyz = rng.uniform(2, 12, (7, 3)) + rng.normal(0, 0.5, (5, 7, 3))  # jiggling in place
    wrapped = xyz.copy()
    wrapped[1, 2] += box[0] - box[2]  # one atom, in another image in two of the frames
    wrapped[4, 2] -= box[1]
    frames = [{"pos": f.ravel().tolist(), "box": box.tolist()} for f in wrapped]
    script = f"""
      import {{ smoothed }} from {json.dumps((here / "geometry.js").as_uri())};
      const frames = {json.dumps(frames)}
        .map(f => ({{ pos: new Float32Array(f.pos), box: f.box }}));
      const open = frames.map(f => ({{ pos: f.pos, box: [[0, 0, 0], [0, 0, 0], [0, 0, 0]] }}));
      const got = [smoothed(frames, 2), smoothed(frames.slice(0, 3), 0), smoothed(open, 2)];
      console.log(JSON.stringify(got.map(f => [...f.pos])));
    """
    run = [node, "--input-type=module", "-e", script]
    out = subprocess.run(run, capture_output=True, text=True, check=True, encoding="utf-8").stdout
    whole, end, no_box = (np.array(x).reshape(7, 3) for x in json.loads(out))
    np.testing.assert_allclose(whole, xyz.mean(axis=0), atol=1e-4)
    np.testing.assert_allclose(end, xyz[:3].mean(axis=0), atol=1e-4)  # frame 1: fewer before it
    # without a box nothing can be brought back: the plain average
    np.testing.assert_allclose(no_box, wrapped.mean(axis=0), atol=1e-4)


def test_a_movie_of_the_view(served):
    """Render | Movie saves the picture of each frame (and of the view turning) as an
    MP4, written by the page itself: the browser encodes H.264, movie.js puts it in the
    container.  Where the browser has no encoder, the frames go into a zip of PNGs."""
    import io
    import shutil
    import struct
    import subprocess
    import zipfile

    here = Path(boonza.__file__).parent / "data/viewer"
    ui = (here / "ui.js").read_text(encoding="utf-8")
    main = (here / "main.js").read_text(encoding="utf-8")
    get, _post = served(viewer.Session(boonza.load(DATA / "1LYZ.cif")))
    status, headers, _body = get("movie.js")
    assert status == 200 and headers["Content-Type"].startswith("text/javascript")
    assert 'import { breathe, canEncode, crc32, h264, timeText, zipper } from "./movie.js";' in ui
    # the detailed scene is built once for the whole movie, and put back whatever happens
    assert "async function withPictureScenes(work)" in main and "await app.withPictureScenes(" in ui
    film = ui[ui.index('const film = button("Save Movie"') :][:5000]
    # the frame and the view are where they were afterwards, and Stop saves nothing
    assert "cam.rot = home.rot; cam.center = home.center;" in film
    assert "await app.setFrame(home.frame)" in film and "nothing saved" in film
    # an MP4 has no alpha, and H.264 no odd sizes
    assert 'const transparent = !mp && back.value === "none";' in film
    assert 'if (format.value === "mp4") { w -= w % 2; h -= h % 2; }' in ui
    assert "format.options[0].disabled = !canEncode();" in ui

    node = shutil.which("node")
    if node is None:
        pytest.skip("node runs the container's code")
    script = f"""
      import {{ i420, mp4, timeText, zipper }} from {json.dumps((here / "movie.js").as_uri())};
      const hex = async blob => Buffer.from(await blob.arrayBuffer()).toString("hex");
      const zip = zipper();
      zip.add("a-1.png", new Uint8Array([1, 2, 3, 4, 5]));
      zip.add("a-2.png", new Uint8Array(70000).fill(7));
      const samples = [5, 3, 4, 6].map((n, i) =>
        ({{ data: new Uint8Array(n).fill(i + 1), key: i % 2 === 0 }}));
      const movie = mp4({{ width: 640, height: 360, fps: 25, samples,
                          description: new Uint8Array([1, 100, 0, 31]) }});
      const px = [[255, 255, 255], [0, 0, 0], [255, 0, 0], [0, 0, 255]].map(c =>
        [...i420(new Uint8Array(16).map((_, k) => k % 4 === 3 ? 255 : c[k % 4]), 2, 2)]);
      const times = [timeText(12.5, "ns", 1), timeText(1250, "us", 2), timeText(3, "ns", 0)];
      const files = {{ zip: await hex(zip.finish()), mp4: await hex(movie) }};
      console.log(JSON.stringify({{ ...files, px, times }}));
    """
    run = [node, "--input-type=module", "-e", script]
    out = subprocess.run(run, capture_output=True, text=True, check=True, encoding="utf-8").stdout
    got = json.loads(out)

    # the time written on a picture: the unit asked for, with the micro sign itself
    assert got["times"] == ["12.5 ns", "1.25 \u00b5s", "3 ns"]
    assert "if (timed) drawTime(pic, timeText(p.frames[k] * ns, unit.value" in ui
    assert '["tr", "upper right"]' in ui and "clockPx, dark, corner.value);" in ui

    with zipfile.ZipFile(io.BytesIO(bytes.fromhex(got["zip"]))) as z:
        assert z.testzip() is None and z.namelist() == ["a-1.png", "a-2.png"]
        assert (
            z.read("a-1.png") == bytes([1, 2, 3, 4, 5]) and z.read("a-2.png") == bytes([7]) * 70000
        )

    data = bytes.fromhex(got["mp4"])

    def boxes(lo, hi):  # the boxes in data[lo:hi]: {type: (start of its content, end)}
        found = {}
        while lo < hi:
            size, kind = struct.unpack(">I4s", data[lo : lo + 8])
            assert size >= 8 and lo + size <= hi
            found[kind.decode()] = (lo + 8, lo + size)
            lo += size
        return found

    top = boxes(0, len(data))
    assert list(top) == ["ftyp", "moov", "mdat"]  # the index first: it plays as it arrives
    assert data[slice(*top["mdat"])] == bytes([1] * 5 + [2] * 3 + [3] * 4 + [4] * 6)
    trak = boxes(*boxes(*top["moov"])["trak"])
    mdia = boxes(*trak["mdia"])
    scale, duration = struct.unpack(">II", data[mdia["mdhd"][0] + 12 : mdia["mdhd"][0] + 20])
    assert duration / scale == pytest.approx(4 / 25)
    stbl = boxes(*boxes(*mdia["minf"])["stbl"])
    words = {
        k: struct.unpack(f">{(b - a) // 4}I", data[a:b])
        for k, (a, b) in stbl.items()
        if k != "stsd"
    }
    assert words["stsz"][1:] == (0, 4, 5, 3, 4, 6)  # each frame's size
    assert words["stss"][1:] == (2, 1, 3)  # the frames a player can seek to
    assert words["stts"][1:] == (1, 4, duration // 4)
    assert words["stco"][1:] == (1, top["mdat"][0])  # where the frames start
    stsd = data[slice(*stbl["stsd"])]
    assert stsd[12:16] == b"avc1" and struct.unpack(">HH", stsd[40:44]) == (640, 360)
    assert (
        b"avcC" + bytes([1, 100, 0, 31]) in stsd
        and b"colrnclx" + bytes([0, 1, 0, 1, 0, 1, 0]) in stsd
    )
    # BT.709 in video range: Y for each of the four pixels, then one U and one V
    white, black, red, blue = got["px"]
    assert white == [235] * 4 + [128, 128] and black == [16] * 4 + [128, 128]
    assert red == [63] * 4 + [102, 240] and blue == [32] * 4 + [240, 118]


def _write_dx(path, values, origin=(1.0, 2.0, 3.0), steps=(0.5, 0.5, 1.0)):
    nx, ny, nz = values.shape
    lines = [
        f"object 1 class gridpositions counts {nx} {ny} {nz}",
        "origin {} {} {}".format(*origin),
    ]
    lines += ["delta {} {} {}".format(*(s if d == a else 0 for d in range(3)))
              for a, s in enumerate(steps)]  # fmt: skip
    lines.append(f"object 2 class gridconnections counts {nx} {ny} {nz}")
    lines.append(f"object 3 class array type double rank 0 items {values.size} data follows")
    flat = values.reshape(-1)
    lines += [" ".join(f"{x:.6g}" for x in flat[i : i + 3]) for i in range(0, flat.size, 3)]
    lines += ['attribute "dep" string "positions"', 'object "density" class field']
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_a_density_map_is_drawn_over_the_models(served, tmp_path):
    """A .dx map (the density.dx of boonza sites, an APBS potential) opens beside a
    structure, on the command line or from the page.  It is no model: the page is sent
    the grid and draws the surface where it crosses a level, so the level is a slider."""
    import shutil
    import subprocess

    from boonza.viewer import maps

    rng = np.random.default_rng(0)
    values = rng.normal(size=(6, 5, 4)).astype(np.float32)
    _write_dx(tmp_path / "density.dx", values)
    m = maps.load_map(tmp_path / "density.dx")
    assert m.values.shape == (6, 5, 4) and np.allclose(m.values, values, atol=1e-5)
    assert m.origin.tolist() == [1, 2, 3] and np.diag(m.delta).tolist() == [0.5, 0.5, 1.0]
    assert values.min() < m.level() < values.max()
    (tmp_path / "short.dx").write_text(
        (tmp_path / "density.dx").read_text().split("data follows")[0] + "data follows\n1 2 3\n"
    )
    with pytest.raises(ValueError, match="3 values for a grid of 6 x 5 x 4"):
        maps.load_map(tmp_path / "short.dx")

    # beside a structure it is a map of the view, not a model of it
    v = viewer.from_paths([DATA / "1LYZ.cif", tmp_path / "density.dx"])
    assert len(v.models) == 1 and [x.name for x in v.maps] == ["density.dx"]
    get, post = served(v)
    info = json.loads(get("api/models")[2])["maps"]
    assert info[0]["counts"] == [6, 5, 4] and info[0]["min"] == pytest.approx(values.min())
    status, _headers, body = get("api/map?i=0")
    assert status == 200 and np.array_equal(np.frombuffer(body, "<f4").reshape(6, 5, 4), m.values)
    assert get("api/map?i=3")[0] == 404
    # opened from the page: no model is added, a map is
    status, out = post("api/open", {"path": str(tmp_path / "density.dx")})
    assert status == 200 and out["added"] == [] and len(out["maps"]) == 2
    assert post("api/map_close", {"i": 0})[0] == 200
    assert json.loads(get("api/models")[2])["maps"][0]["closed"] and get("api/map?i=0")[0] == 404
    assert get("api/map?i=1")[0] == 200

    # a saved session carries the open maps' grids, and the page's state their level and
    # look: opened again, a map is where it was without the file it came from
    saved = v.save_session(tmp_path / "s.bview", {"maps": {"1": {"level": 0.25, "style": "mesh"}}})
    (tmp_path / "density.dx").unlink()
    back = viewer.from_paths([saved])
    assert [x.name for x in back.maps] == ["density.dx"] and not back.maps[0].closed
    assert np.array_equal(back.maps[0].values, m.values)
    assert back.maps[0].origin.tolist() == [1, 2, 3]
    assert back.page["mapIndices"] == [1] and back.page["maps"]["1"]["level"] == 0.25
    # opened into a view that already has maps, the page is told where the new ones start
    v.open(saved)
    assert v.page["mapOffset"] == 2 and len(v.maps) == 3
    _write_dx(tmp_path / "density.dx", values)

    # the command line sets maps aside, so a structure and its trajectory are still that
    cli = (Path(boonza.__file__).parent / "cli.py").read_text(encoding="utf-8")
    assert "paths = [p for p in paths if not (os.path.isfile(p) and is_map(p))]" in cli
    here = Path(boonza.__file__).parent / "data/viewer"
    assert get("volume.js")[0] == 200
    main = (here / "main.js").read_text(encoding="utf-8")
    ui = (here / "ui.js").read_text(encoding="utf-8")
    assert "scene.layers.push(...maps);" in main and "await addMaps(listing.maps)" in main
    assert '{ label: "Density Maps…", run: () => mapsPanel() }' in ui
    assert "const maps = await app.addMaps(out.maps);" in ui
    assert "state.maps[(page.mapOffset || 0) + at]" in main and "maps: Object.fromEntries(" in main

    node = shutil.which("node")
    if node is None:
        pytest.skip("node draws the surface")
    # a ball of radius 5 on a grid of unequal steps: the surface at each level is the
    # sphere it should be, closed, with normals pointing out of it
    script = f"""
      import {{ heat, isosurface, peaks, wireframe }}
        from {json.dumps((here / "volume.js").as_uri())};
      const n = [33, 41, 25], d = [[0.5, 0, 0], [0, 0.4, 0], [0, 0, 0.65]], o = [-8, -8, -7.8];
      const v = new Float32Array(n[0] * n[1] * n[2]);
      for (let i = 0; i < n[0]; i++) for (let j = 0; j < n[1]; j++) for (let k = 0; k < n[2]; k++)
        v[(i * n[1] + j) * n[2] + k] =
          5 - Math.hypot(o[0] + i * 0.5, o[1] + j * 0.4, o[2] + k * 0.65);
      const out = [];
      for (const [level, below, r] of [[0, false, 5], [2, false, 3], [1, true, 6]]) {{
        const m = isosurface(v, n, o, d, level, below), P = m.position, N = m.normal;
        let worst = 0, inward = 0;
        for (let p = 0; p < P.length; p += 3) {{
          const R = Math.hypot(P[p], P[p + 1], P[p + 2]);
          worst = Math.max(worst, Math.abs(R - r));
          const dot = P[p] * N[p] + P[p + 1] * N[p + 1] + P[p + 2] * N[p + 2];
          if ((below ? -dot : dot) <= 0) inward++;
        }}
        const edges = new Map();
        for (let t = 0; t < m.index.length; t += 3) for (let e = 0; e < 3; e++) {{
          const a = m.index[t + e], b = m.index[t + (e + 1) % 3];
          const key = a < b ? a + "," + b : b + "," + a;
          edges.set(key, (edges.get(key) || 0) + 1);
        }}
        const open = [...edges.values()].filter(c => c !== 2).length;
        const lines = wireframe(m).position.length / 6;
        out.push({{ worst, inward, open, triangles: m.index.length / 3, lines }});
      }}
      const none = isosurface(v, n, o, d, 99);
      // coloured by density: how high the map gets just inside the surface, which on the
      // ball is more the smaller the surface drawn (nearer its centre, where it is 5)
      const top = level => Math.max(...peaks(v, n, isosurface(v, n, o, d, level), 3));
      const wire = wireframe(isosurface(v, n, o, d, 2));
      console.log(JSON.stringify({{ out, none: none.index.length, tops: [top(0), top(2), top(4)],
        ends: wire.vertex.length === wire.position.length / 3, heat: [heat(0), heat(1)] }}));
    """
    run = [node, "--input-type=module", "-e", script]
    got = json.loads(
        subprocess.run(run, capture_output=True, text=True, check=True, encoding="utf-8").stdout
    )
    for part in got["out"]:
        assert part["worst"] < 0.05 and part["inward"] == 0 and part["open"] == 0, part
        # the mesh is the surface cut by the grid's planes: far fewer lines than edges
        assert 0 < part["lines"] < part["triangles"]
    assert got["none"] == 0  # a level nothing reaches draws nothing
    a, b, c = got["tops"]
    assert 0 < a < b <= c <= 5.0 and c > 4.5 and a < 4.0
    assert got["ends"]  # a line's two ends know their vertices, to be coloured as the surface
    cold, hot = got["heat"]
    assert cold[2] > cold[0] and hot[0] > hot[2]  # blue to red
    # the default colouring, with one colour and (for a Binding Sites result) a colour a
    # site as the other two
    assert 'colorBy: "density",' in main
    for choice in ('["density", "by density (hot spots)"]', '["one", "one colour"]',
                   '["sites", "by binding site"]'):  # fmt: skip
        assert choice in ui, choice


@pytest.mark.slow
def test_binding_sites_are_found_on_the_trajectory_that_is_open(served, tmp_path):
    """Analyze | Binding Sites runs boonza.sites on the trajectory shown, where the
    command reads runs and writes a folder: the sites come back as a table, numbered in
    the view, and the density they were found in becomes a map.  The frames are
    superposed as the sites were measured, or a site would not be where it is drawn."""
    from boonza.symmetry import DEFAULT_LIGAND

    true = (np.array([6.0, 0.0, 0.0]), np.array([-2.0, 7.0, 1.0]))
    s = settled_peptide("AAAAAAAAAA")
    s.positions = s.positions - s.positions.mean(0)
    for _ in range(3):
        s.append(boonza.from_smiles("c1ccccc1"))
    s.cell = np.diag([40.0, 40.0, 40.0])
    heavy = s.select(DEFAULT_LIGAND).ids
    every = s.select("not protein").ids
    centre = [heavy[np.asarray(s.fragids)[heavy] == f] for f in np.unique(s.fragids[heavy])]
    whole = [every[np.asarray(s.fragids)[every] == f] for f in np.unique(s.fragids[every])]
    base = s.positions.copy()
    for c, mol in zip(centre, whole, strict=True):
        base[mol] -= base[c].mean(0)
    # two benzenes settle into two sites after frame 30, the third wanders, and the
    # protein tumbles: nothing is where it was from one frame to the next unless fitted
    r = np.random.default_rng(1)
    frames = []
    for k in range(150):
        x = base.copy()
        for ci, mol in enumerate(whole):
            x[mol] += (true[ci] + r.normal(scale=0.4, size=3) if ci < 2 and k > 30
                       else r.uniform(-18, 18, size=3))  # fmt: skip
        a = r.uniform(0, 2 * np.pi)
        spin = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0, 0, 1.0]])
        frames.append(x @ spin.T + r.normal(scale=0.05, size=3))
    s.positions = frames[0]
    with boonza.open_writer(tmp_path / "swim.dcd", s.natoms) as w:
        for x in frames:
            w.write(x, box=np.diag([40.0, 40.0, 40.0]))
    session = viewer.Session(s, boonza.open_trajectory(tmp_path / "swim.dcd", s), title="swim")
    v = viewer.Viewer([viewer.Model("swim", lambda: session)])
    _get, post = served(v)

    status, out = post("api/sites", {"m": 0, "interval_ns": 0.1})
    assert status == 200 and len(out["sites"]) == 2
    assert out["frames"] == 150 and out["copies"] == 3 and out["refit"] is True
    assert session.fit == "protein and name CA" == out["align"]
    # what is measured is the frames as drawn, the molecules of the fit kept together:
    # raw frames have a receptor of several chains in several periodic images
    assert session.whole and session.glued == "protein and name CA"
    assert out["drift"][1] < 0.5  # a rigid peptide, once superposed, has not moved
    for site in out["sites"]:
        assert 0.7 < site["occupancy"] < 0.85 and site["volume"] > 0 and len(site["pocket"]) > 5
        assert "residence_ns" in site and "dG" in site  # asked for with the interval
        # in the frame the table goes to, as that frame is now drawn, a copy sits in it
        pos = session.frame(site["frame"])[0]
        near = min(np.linalg.norm(pos[c].mean(0) - site["center"]) for c in centre)
        assert near < 1.5, near
    # the result is a model of its own -- a sphere a site, where the site is -- so it can
    # be shown, hidden and closed in the models' list, and a second run kept beside it
    assert out["added"] == [1] and out["models"][1]["name"] == "sites 1 of swim"
    assert out["models"][1]["group"] == "binding sites"
    assert out["models"][1]["sites"]["of"] == 0 and len(out["models"][1]["sites"]["sites"]) == 2
    spheres = v.session(1).system
    assert spheres.natoms == 2
    assert np.allclose(spheres.positions, [x["center"] for x in out["sites"]], atol=1e-4)
    # its density is a map that belongs to it (shown with it), drawn first where a cell
    # became part of a site
    assert out["map"] == 0 and out["maps"][0]["name"] == "sites 1 of swim"
    assert out["maps"][0]["level"] >= 20 and out["maps"][0]["of"] == 1
    # every box of the panel starts at what would be used anyway: the selections worked
    # out for this system, the command's own numbers, and what the run's folder says
    status, _headers, body = _get("api/sites_defaults?m=0")
    d = json.loads(body)
    assert status == 200 and d["ligand"] == DEFAULT_LIGAND and d["align"] == out["align"]
    assert d["receptor"] == out["receptor"] and d["receptor"].startswith(f"not ({DEFAULT_LIGAND})")
    # water and ions by what they are, not only by the coarse-grained names: an
    # all-atom water called SOL is in no list of names
    assert "and not (water or ions)" in d["receptor"]
    assert (d["enrichment"], d["spacing"], d["radius"], d["rank"], d["shell"]) == (
        20.0, 1.0, "sigma", "occupied", "center")  # fmt: skip
    # what is kept together across the box: the molecules of the fit, unless the view
    # glues something already
    assert d["glue"] == d["align"] == out["glue"]
    assert (d["buried"], d["min_volume"], d["hysteresis"]) == (0.4, 20.0, 2.0)
    assert d["interval_ns"] is None and d["nframes"] == 150
    # given a ligand, the receptor is whatever it is not
    around = json.loads(_get("api/sites_defaults?m=0&ligand=resname%20XYZ")[2])
    assert around["ligand"] == "resname XYZ" and around["receptor"].startswith("not (resname XYZ)")
    # a run's folder says how far apart its frames are and how warm it was; and a swim's
    # probes are the chain it put them in, which is how a coarse-grained run is read
    run = tmp_path / "sim_0" / "md"
    run.mkdir(parents=True)
    (run / "md.toml").write_text("production_report_interval_ns = 0.25\ntemperature = 310.0\n")
    session.path = run / "solvated.dms"
    told = session.sites_defaults()
    assert told["interval_ns"] == 0.25 and told["temperature"] == 310.0 and told["from_run"]
    probes = s.clone()
    for c in range(1, probes.nchains):
        probes.chains["name"][c] = "LIG"
    assert viewer.Session(probes).sites_selections()["ligand"] == "chain LIG"
    session.path = None
    # a receptor of one's own, a window of the frames and the command's other settings
    status, part = post("api/sites", {"m": 0, "receptor": "protein", "first": 30, "last": 130,
                                      "stride": 2, "rank": "pocket", "min_volume": 10,
                                      "interval_ns": 0.1})  # fmt: skip
    assert status == 200 and part["frames"] == 50 and part["receptor"] == "protein"
    assert (part["first"], part["last"], part["interval_ns"]) == (30, 130, 0.2)
    assert part["added"] == [2] and all(30 <= x["frame"] < 130 for x in part["sites"])
    assert part["settings"]["rank"] == "pocket" and part["settings"]["min_volume"] == 10
    # by its pocket when asked; by how long it is held when not, which is the default
    room = [x["volume"] * x["burial"] for x in part["sites"]]
    assert room == sorted(room, reverse=True) and len(room) == 2
    occupied = [x["occupancy"] for x in out["sites"]]
    assert occupied == sorted(occupied, reverse=True)
    # found again (every other frame): a third result, the others still there
    status, again = post("api/sites", {"m": 0, "stride": 2})
    assert again["frames"] == 75 and again["added"] == [3] and again["map"] == 2
    assert [x["name"] for x in again["models"][1:]] == [f"sites {k} of swim" for k in (1, 2, 3)]
    assert again["refit"] is False and "residence_ns" not in again["sites"][0]
    # closing a result closes its density with it
    assert post("api/close", {"m": 2})[0] == 200
    assert v.maps[1].closed and not v.maps[0].closed and not v.maps[2].closed
    # nothing found (a threshold nothing reaches): no model is made of it
    status, none = post("api/sites", {"m": 0, "enrichment": 1e9})
    assert status == 200 and none["sites"] == [] and none["added"] == [] and len(v.models) == 4
    assert len(again["sites"]) == 2
    # a structure alone has no trajectory to find them over, and says so
    alone = viewer.Viewer([viewer.Model("one", lambda: viewer.Session(s))])
    with pytest.raises(ValueError, match="over a trajectory"):
        alone.binding_sites(0)
    with pytest.raises(ValueError, match="the ligand: 'resname XYZ' selects 0 atoms"):
        v.binding_sites(0, ligand="resname XYZ")

    here = Path(boonza.__file__).parent / "data/viewer"
    ui = (here / "ui.js").read_text(encoding="utf-8")
    main = (here / "main.js").read_text(encoding="utf-8")
    assert '{ label: "Binding Sites (Free Binding)…", run: () => sitesPanel(),' in ui
    # frames in hand were superposed otherwise: they are fetched again
    assert "if (out.refit) { m.frames.clear(); await app.setFrame(state.frame); }" in ui
    assert "One trajectory is one run" in ui
    assert "api/sites_defaults?m=${m.index}" in ui  # the boxes are filled, not left to be guessed
    for option in ("receptor", "spacing", "radius", "rank", "shell", "buried", "min_volume",
                   "temperature", "hysteresis", "periodic", "interval_ns"):  # fmt: skip
        assert f"{option}: " in ui[ui.index('app.post("api/sites", {') :][:900], option
    assert 'addLabel(s.center, `site ${k}`, "pocket")' in main
    # a result's density is drawn while the result is shown
    assert "if (m.of !== null && !(state.models[m.of]?.shown" in main
    assert "if (m.sites || panels.sites) sitesPanel();" in ui  # a click on it: its table
    # found, the table can be put in the order of any of its numbers, the sites keeping
    # the numbers they were found with; and the numbers in the view can be turned off
    for order in ("occupied", "pocket", "agreement", "burial", "volume", "arrivals", "stay", "dG"):
        assert f"    {order}: [" in ui[ui.index("const SITES_ORDERS = {") :][:900], order
    assert "th.onclick = () => sortBy(column[h]);" in ui
    assert '{ label: "Binding Site Numbers", run: () => { toggleSiteNumbers();' in ui
    assert "if (state.siteNumbers) for (const [k, s] of (m.sites?.sites || []).entries())" in main


def test_a_representation_is_dragged_to_its_place_in_the_list():
    """The rows of the Representations list are dragged up and down to order them: a
    row dropped on the upper half of another goes before it, on the lower half after."""
    ui = (Path(viewer.__file__).parents[1] / "data" / "viewer" / "ui.js").read_text("utf-8")
    assert 'e.dataTransfer.setData("boonza/rep", String(rep.id));' in ui
    assert 'moveRep(m, e.dataTransfer.getData("boonza/rep"), rep, below(e));' in ui
    assert "rest.splice(rest.indexOf(target) + (after ? 1 : 0), 0, moved);" in ui


def _mrc(values, order="<", axes=(1, 2, 3), cell=(0, 0, 0), origin=(0, 0, 0), first=(0, 0, 0)):
    """An MRC2014 file of ``values[x, y, z]``, kept with its columns, rows and sections
    along the cell axes ``axes``."""
    held = [axes[2], axes[1], axes[0]]  # the file's (sections, rows, columns)
    data = np.asarray(values).transpose([a - 1 for a in held])
    head = np.zeros(256, f"{order}i4")
    head[:3] = data.shape[::-1]
    head[3] = {"int8": 0, "int16": 1, "float32": 2}[data.dtype.name]
    head[4:7] = [first[a - 1] for a in axes]
    head[7:10] = values.shape
    head[16:19] = axes
    reals = head.view(f"{order}f4")
    reals[10:13], reals[13:16], reals[49:52] = cell, (90, 90, 90), origin
    raw = bytearray(head.tobytes())
    raw[208:212] = b"MAP "
    raw[212:216] = b"\x11\x11\0\0" if order == ">" else b"\x44\x44\0\0"
    return bytes(raw) + data.astype(data.dtype.newbyteorder(order)).tobytes()


def test_an_mrc_map_is_read_whatever_its_axes_and_byte_order(tmp_path):
    """MRC/CCP4 maps (cryo-EM, crystallography) open as a density: the grid comes out
    along x, y, z whatever order the file keeps it in, in either byte order, placed by
    the origin where there is one and by the start indices where there is not."""
    import gzip

    from boonza.viewer.maps import _binned, is_map, load_map

    values = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    plain = tmp_path / "em.mrc"
    plain.write_bytes(_mrc(values, cell=(4, 9, 20), origin=(1, 2, 3)))
    got = load_map(plain)
    assert got.values.shape == (2, 3, 4) and np.array_equal(got.values, values)
    assert np.allclose(got.delta, np.diag([2, 3, 5])) and np.allclose(got.origin, [1, 2, 3])
    # a reconstruction starts at the level its highest hundredth is over, in one colour
    assert got.look == {"colorBy": "one"} and np.isclose(got.level(), np.quantile(values, 0.99))

    # a crystallographic map: big-endian, z the fastest axis, placed by its start indices
    turned = tmp_path / "xtal.ccp4"
    small = values.astype(np.int16)
    turned.write_bytes(_mrc(small, ">", axes=(3, 1, 2), cell=(4, 9, 20), first=(1, -2, 4)))
    got = load_map(turned)
    assert np.array_equal(got.values, values) and np.allclose(got.origin, [2, -6, 20])
    assert got.look is not None and got.look["colorBy"] == "one"

    # no cell written: a step of 1 A; and gzipped, as the EMDB hands them out
    zipped = tmp_path / "emd_1.map.gz"
    zipped.write_bytes(gzip.compress(_mrc(values)))
    assert is_map(zipped) and not is_map(tmp_path / "a.pdb.gz")
    got = load_map(zipped)
    assert np.array_equal(got.values, values) and np.allclose(got.delta, np.eye(3))

    with pytest.raises(ValueError, match="not an MRC map"):
        (tmp_path / "bad.mrc").write_bytes(b"\0" * 2000)
        load_map(tmp_path / "bad.mrc")

    # a grid too large to draw is averaged in blocks: the same map, at a coarser step
    big = np.arange(4 * 4 * 6, dtype=np.float32).reshape(4, 4, 6)
    v, origin, delta = _binned(big, np.zeros(3), np.eye(3), limit=20)
    assert v.shape == (2, 2, 3) and np.isclose(v[0, 0, 0], big[:2, :2, :2].mean())
    assert np.allclose(origin, [0.5, 0.5, 0.5]) and np.allclose(delta, 2 * np.eye(3))


def test_a_gaussian_cube_is_read_as_a_density(tmp_path):
    """A cube file is a density too: lengths in bohr, the atoms skipped, and of several
    orbitals the first."""
    from boonza.viewer.maps import BOHR, load_map

    values = np.arange(2 * 2 * 3, dtype=float).reshape(2, 2, 3)
    text = ["a cube", "written by hand", "1 1.0 2.0 3.0", "2 0.5 0 0", "2 0 0.5 0", "3 0 0 0.5",
            "8 0.0 0.0 0.0 0.0", " ".join(f"{x:.5e}" for x in values.ravel())]  # fmt: skip
    (tmp_path / "rho.cube").write_text("\n".join(text) + "\n")
    got = load_map(tmp_path / "rho.cube")
    assert np.allclose(got.values, values) and np.allclose(got.origin, BOHR * np.array([1, 2, 3]))
    assert np.allclose(got.delta, 0.5 * BOHR * np.eye(3))

    both = np.stack([values, -values], axis=-1)
    text[2], text[7:] = "-1 1.0 2.0 3.0", ["2 5 6", " ".join(f"{x:.5e}" for x in both.ravel())]
    (tmp_path / "mo.cub").write_text("\n".join(text) + "\n")
    assert np.allclose(load_map(tmp_path / "mo.cub").values, values)


def _mtz(path, cell, operators, rows, labels):
    """An MTZ file written by hand: ``rows`` of h, k, l and the columns ``labels``."""
    data = np.asarray(rows, "<f4")
    records = ["VERS MTZ:V1.1", f"NCOL {data.shape[1]} {len(data)} 0",
               "CELL " + " ".join(f"{x:.4f}" for x in cell)]  # fmt: skip
    records += [f"SYMM {op}" for op in operators]
    records += [f"COLUMN {label} {kind} 0 0 1" for label, kind in labels]
    head = np.zeros(20, "<i4")
    head[1] = 21 + data.size  # where the header starts, in words from 1
    raw = bytearray(head.tobytes())
    raw[:4], raw[8:12] = b"MTZ ", b"\x44\x41\0\0"
    text = "".join(r.ljust(80) for r in [*records, "END"])
    Path(path).write_bytes(bytes(raw) + data.tobytes() + text.encode())


def test_an_mtz_becomes_the_density_its_reflections_stand_for(tmp_path):
    """An MTZ holds the reflections of one asymmetric unit; the map is their Fourier
    sum over every reflection the symmetry makes of them.  A density built in real
    space with that symmetry, reduced to its unique reflections and written out,
    comes back as itself -- and as its two maps, cut around a structure."""
    from boonza.viewer.maps import load_maps
    from boonza.viewer.mtz import _operator, density, read_mtz

    rot, shift = _operator("-X+1/2, Y-Z, 1/4+Z")
    assert np.array_equal(rot, [[-1, 0, 0], [0, 1, -1], [0, 0, 1]])
    assert np.allclose(shift, [0.5, 0, 0.25])

    # P 21 21 21: a few blobs and their symmetry mates on a grid over the cell
    cell = [12.0, 15.0, 18.0, 90, 90, 90]
    names = ["X,Y,Z", "-X+1/2,-Y,Z+1/2", "X+1/2,-Y+1/2,-Z", "-X,Y+1/2,-Z+1/2"]
    centres = np.random.default_rng(0).random((4, 3))

    def built(n):
        grid = np.stack(np.meshgrid(*[np.arange(m) / m for m in n], indexing="ij"), axis=-1)
        rho = np.zeros(n)
        for centre in centres:
            for r, t in map(_operator, names):
                d = (grid - (r @ centre + t) + 0.5) % 1 - 0.5
                rho += np.exp(-((d * cell[:3]) ** 2).sum(-1) / (2 * 0.8**2))
        return rho

    rho = built((24, 30, 36))
    # its structure factors, F(h) = sum rho(x) exp(+2 pi i h.x), to 2.5 A; only those
    # of one asymmetric unit (h, k, l >= 0) are kept, as a file keeps them
    f = np.fft.ifftn(rho) * rho.size
    hkl = np.array([(h, k, j) for h in range(5) for k in range(7) for j in range(8)
                    if (h, k, j) != (0, 0, 0)
                    and (h / 12) ** 2 + (k / 15) ** 2 + (j / 18) ** 2 <= 1 / 2.5**2])  # fmt: skip
    fs = f[tuple(hkl.T)]
    rows = np.column_stack([hkl, np.abs(fs), np.degrees(np.angle(fs)), 0.1 * np.abs(fs),
                            np.degrees(np.angle(fs))])  # fmt: skip
    rows[3, 3:5] = np.nan  # a reflection not measured: left out, not read as zero
    labels = [("H", "H"), ("K", "H"), ("L", "H"), ("FWT", "F"), ("PHWT", "P"),
              ("DELFWT", "F"), ("PHDELWT", "P")]  # fmt: skip
    _mtz(tmp_path / "refined.mtz", cell, names, rows, labels)

    mtz = read_mtz(tmp_path / "refined.mtz")
    assert len(mtz["operators"]) == 4 and np.allclose(mtz["cell"], cell)
    got, vectors = density(mtz["cell"], mtz["operators"], mtz["data"][:, :3],
                           mtz["data"][:, 3], mtz["data"][:, 4])  # fmt: skip
    assert np.allclose(vectors, np.diag(cell[:3]))
    # the same density, to the resolution kept
    same = built(got.shape)
    assert np.corrcoef(got.ravel(), same.ravel())[0, 1] > 0.97
    # without the symmetry (the file's reflections alone) it is not that density
    alone, _ = density(mtz["cell"], mtz["operators"][:1], mtz["data"][:, :3],
                       mtz["data"][:, 3], mtz["data"][:, 4])  # fmt: skip
    assert np.corrcoef(alone.ravel(), same.ravel())[0, 1] < 0.8

    # two maps, in sigma, over the box asked for and 5 A past it -- beyond the cell's
    # edge too, where the map repeats
    atoms = np.array([[-3.0, 2, 2], [8.0, 9, 9], [2.0, 5, 5]])
    maps = load_maps(tmp_path / "refined.mtz", atoms)
    assert [m.name for m in maps] == ["refined.mtz 2mFo-DFc", "refined.mtz mFo-DFc"]
    full, diff = maps
    assert full.unit == "σ" and full.level() == 1.0 and full.look["style"] == "mesh"
    assert diff.level() == 3.0 and diff.look["both"] and not full.look["both"]
    assert (full.origin <= [-8, -3, -3]).all()
    assert (full.origin + (np.array(full.values.shape) - 1) @ full.delta >= [13, 14, 14]).all()
    at = np.rint((np.array([2.0, 5, 5]) - full.origin) @ np.linalg.inv(full.delta)).astype(int)
    cellwise = np.rint(
        np.array([2.0, 5, 5]) @ np.linalg.inv(vectors / np.array(got.shape)[:, None])
    )
    assert np.isclose(full.values[tuple(at)], got[tuple(cellwise.astype(int))], atol=1e-5)
    assert full.info()["unit"] == "σ" and full.info()["look"]["colorBy"] == "one"
    # and nothing farther than that from an atom: the neighbours in the crystal are left out
    far = np.rint((np.array([8.0, 2, 2]) - full.origin) @ np.linalg.inv(full.delta)).astype(int)
    assert full.values[tuple(far)] == 0 and (full.values != 0).mean() < 0.5

    # measured amplitudes without phases make no map: said, with the columns found
    _mtz(tmp_path / "data.mtz", cell, names, rows[:, :4], [*labels[:3], ("FP", "F")])
    with pytest.raises(ValueError, match="no map coefficients among its columns"):
        load_maps(tmp_path / "data.mtz")


def test_an_mtz_map_is_the_one_gemmi_makes(tmp_path):
    """Checked against gemmi where it is installed: the same map, point for point."""
    gemmi = pytest.importorskip("gemmi")
    from boonza.viewer.mtz import density, read_mtz

    rng = np.random.default_rng(1)
    cell = [20.0, 24.0, 31.0, 90, 105, 90]
    hkl = np.array([(h, k, j) for h in range(-4, 5) for k in range(6) for j in range(7)
                    if (h, k, j) != (0, 0, 0) and not (j == 0 and h < 0)
                    and not (h == 0 and j == 0 and k % 2)])  # fmt: skip
    amplitude, phase = rng.random(len(hkl)) * 50, rng.random(len(hkl)) * 360
    centric = hkl[:, 1] == 0  # h0l in P 21: its phase is 0 or 180
    phase[centric] = np.where(phase[centric] < 180, 0.0, 180.0)
    labels = [("H", "H"), ("K", "H"), ("L", "H"), ("FWT", "F"), ("PHWT", "P")]
    _mtz(tmp_path / "p21.mtz", cell, ["X,Y,Z", "-X,Y+1/2,-Z"],
         np.column_stack([hkl, amplitude, phase]), labels)  # fmt: skip
    mtz = read_mtz(tmp_path / "p21.mtz")
    mine, _ = density(mtz["cell"], mtz["operators"], mtz["data"][:, :3],
                      mtz["data"][:, 3], mtz["data"][:, 4])  # fmt: skip
    theirs = gemmi.Mtz()
    theirs.spacegroup, theirs.cell = gemmi.SpaceGroup("P 1 21 1"), gemmi.UnitCell(*cell)
    theirs.add_dataset("x")
    for label, kind in labels:
        theirs.add_column(label, kind)
    theirs.set_data(np.column_stack([hkl, amplitude, phase]).astype(np.float32))
    ref = np.array(theirs.transform_f_phi_to_map("FWT", "PHWT", exact_size=mine.shape))
    ref = (ref - ref.mean()) / ref.std()
    assert np.abs(ref - mine).max() < 1e-3


def test_a_map_s_level_is_quick_to_move():
    """The level of a density is dragged, so the surface is found without reading
    most of the grid: blocks the level does not pass through are skipped (the same
    surface, to the last triangle), and while the slider is held every second point
    is read (a coarser surface, still closed and still where it should be).  The
    colouring by peaks is looked up from one pass over the grid; the histogram under
    the slider counts every value once."""
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("node runs the page's code")
    here = Path(viewer.__file__).parents[1] / "data" / "viewer"
    script = f"""
      import {{ blocks, highest, histogram, isosurface, peaks, peaksFrom, wireframe }}
        from {json.dumps((here / "volume.js").as_uri())};
      const n = [41, 37, 45], d = [[0.5, 0, 0], [0.1, 0.5, 0], [0, 0, 0.45]], o = [-10, -9, -10];
      const at = (i, j, k) => [0, 1, 2].map(x => o[x] + i * d[0][x] + j * d[1][x] + k * d[2][x]);
      const v = new Float32Array(n[0] * n[1] * n[2]);
      for (let i = 0; i < n[0]; i++) for (let j = 0; j < n[1]; j++) {{
        for (let k = 0; k < n[2]; k++) {{
          const [x, y, z] = at(i, j, k);
          v[(i * n[1] + j) * n[2] + k] = 6 - Math.hypot(x, y, z);  // a ball about the origin
        }}
      }}
      const known = blocks(v, n);
      const closed = m => {{
        const edges = new Map();
        for (let t = 0; t < m.index.length; t += 3) for (let e = 0; e < 3; e++) {{
          const a = m.index[t + e], b = m.index[t + (e + 1) % 3];
          const key = a < b ? a + "," + b : b + "," + a;
          edges.set(key, (edges.get(key) || 0) + 1);
        }}
        return [...edges.values()].every(c => c === 2);
      }};
      const off = (m, r) => {{
        let worst = 0;
        const P = m.position;
        for (let p = 0; p < P.length; p += 3)
          worst = Math.max(worst, Math.abs(Math.hypot(P[p], P[p + 1], P[p + 2]) - r));
        return worst;
      }};
      const out = [];
      for (const [level, below] of [[2, false], [4, false], [1, true]]) {{
        const plain = isosurface(v, n, o, d, level, below);
        const quick = isosurface(v, n, o, d, level, below, {{ known }});
        const same = plain.index.length === quick.index.length
          && plain.position.length === quick.position.length;
        const coarse = isosurface(v, n, o, d, level, below, {{ known, step: 2 }});
        const r = below ? 7 : 6 - level;
        const hot = below ? null : peaks(v, n, quick);
        const looked = below ? null : peaksFrom(highest(v, n), n, quick);
        out.push({{ same, triangles: quick.index.length / 3, coarse: coarse.index.length / 3,
          closed: [closed(quick), closed(coarse)], off: [off(quick, r), off(coarse, r)],
          lines: [wireframe(quick).vertex.length / 2, wireframe(coarse).vertex.length / 2],
          peaks: hot ? hot.every((x, k) => x === looked[k]) : true }});
      }}
      v[5] = NaN;  // not a number: counted in no bin, and its block knows it has a hole
      const span = 12, h = histogram(v, 16, x => (x + 6) / span);
      const holes = [...blocks(v, n).holes].filter(Boolean).length;
      console.log(JSON.stringify({{ out, skipped: known.lo.length, holes,
        counted: h.reduce((a, b) => a + b, 0), points: v.length }}));
    """
    run = [node, "--input-type=module", "-e", script]
    got = json.loads(
        subprocess.run(run, capture_output=True, text=True, check=True, encoding="utf-8").stdout
    )
    for part in got["out"]:
        assert part["same"] and part["peaks"], part
        assert part["closed"] == [True, True], part
        # a quarter or so of the triangles at twice the step, and still the ball
        assert 0 < part["coarse"] < 0.4 * part["triangles"], part
        assert part["off"][0] < 0.08 and part["off"][1] < 0.25, part
        assert 0 < part["lines"][1] < part["lines"][0], part
    assert got["skipped"] > 100 and got["holes"] == 1
    assert got["counted"] == got["points"] - 1  # every number once; what is not one, never

    main = (here / "main.js").read_text("utf-8")
    ui = (here / "ui.js").read_text("utf-8")
    assert "const step = m.dragging ? coarseStep(m.counts) : 1;" in main
    assert "slider.onchange = () => { m.dragging = false; apply(); };" in ui
    # a map's change leaves the models as the card has them
    assert "function redrawMaps()" in main and "app.redrawMaps(); say(); picture();" in ui
    assert "const L = this.layers[k], same = L.source === layers[k];" in (here / "gl.js").read_text(
        "utf-8"
    )


def test_the_sequence_shows_a_ligand_and_copies_only_the_chain():
    """A ligand is a * at the end of its chain's line (checked in a browser on 2HYY:
    STI 600 after Q498 on line A), there to be clicked and right-clicked as a residue
    is; the letters copied are the chain's alone."""
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    assert 'el("span", { className: "aa lig" }, "*")' in ui
    assert "m.topo.atoms.class[m.topo.residueAtoms[r][0]] === 1" in ui  # not solvent, not the chain
    assert "polymers.find(k => named(k) === named(R.chain[r]))" in ui  # on its chain's line
    assert "rs.filter(r => !seqLigand(m, r) && (!on || on.has(r)))" in ui  # not in the text
    assert "off: () => !m.topo.editable || !chainOnly" in ui  # a ligand is not mutated
    # and what is not freed is frozen unless the panel says springs
    assert 'localStorage.getItem("boonza.minRest") === "springs" ? "springs" : "frozen"' in ui
    assert ui.count("rest: restNow(),") == 2  # Minimize and Dynamics


@pytest.mark.slow
def test_a_built_membrane_is_run_where_it_was_built():
    from boonza.viewer.outputs import Viewer

    v = Viewer([])
    (k,), _ = v.build_membrane("bilayer", "martini3", {"POPC": 1}, size=[4.0])
    start = np.array(v.session(k).system.positions)
    box = np.diag(np.asarray(v.session(k).system.cell)).copy()
    out = v.run_membrane(k, nanoseconds=0.004, temperature=310.0)
    after = np.array(v.session(k).system.positions)
    assert np.isfinite(after).all() and np.abs(after - start).max() > 0.1
    assert out["steps"] == 200 and out["energy_after"] < out["energy_before"]
    # the barostat is the bilayer's: x and y move together, and the model's box follows
    now = np.diag(np.asarray(v.session(k).system.cell))
    assert now[0] == pytest.approx(now[1]) and not np.allclose(now, box)
    # what plays back is the lipids and ions: no water bead among them
    part = out["path"]["models"][0]
    names = np.asarray(v.session(k).system.residues["name"])[
        np.asarray(v.session(k).system.atoms["residue"])[part["atoms"]]
    ]
    assert part["m"] == k and "W" not in {str(n).strip() for n in names}
    assert len(part["frames"][0]) == 3 * len(part["atoms"])
    # the all-atom Dynamics has no force field for it, and says where to go
    with pytest.raises(ValueError, match="Membrane Builder"):
        v.dynamics(k)
    with pytest.raises(ValueError, match="needs a length"):
        v.run_membrane(k, nanoseconds=0)


@pytest.mark.slow
def test_building_and_running_a_membrane_are_jobs_the_page_asks_after(served):
    """Either can take longer than the minute a browser gives one request, so each
    answers at once with a job and /api/job says how far it is, then what it made."""
    import time

    get, post = served(viewer.Session(boonza.load(DATA / "1LYZ.cif")))

    def finished(code, out):
        assert code == 200 and set(out) == {"job"}
        for _ in range(600):
            code, _, raw = get(f"api/job?id={out['job']}")
            state = json.loads(raw)
            if code != 200 or "done" in state:
                return code, state
            assert 0.0 <= state["progress"] <= 1.0
            time.sleep(0.2)
        raise AssertionError("the job never ended")

    body = {"shape": "bilayer", "model": "martini3", "upper": {"POPC": 1}, "size": [4.0]}
    code, state = finished(*post("api/membrane", body))
    assert code == 200
    (k,) = state["done"]["added"]
    assert state["done"]["report"]["shape"] == "bilayer" and len(state["done"]["models"]) == k + 1
    # asked after once it has answered, a job is gone
    assert get(f"api/job?id={'0' * 16}")[0] == 404
    code, state = finished(*post("api/membrane_run", {"m": k, "nanoseconds": 0.004}))
    assert code == 200 and state["done"]["steps"] == 200 and state["done"]["path"]["models"]
    # what goes wrong in a job is its answer, as a request's would be
    code, state = finished(*post("api/membrane_run", {"m": 0, "nanoseconds": 0.004}))
    assert code == 400 and "not a membrane built here" in state["error"]


@pytest.mark.slow
@pytest.mark.parametrize("shape", ["bilayer", "vesicle", "tube"])
def test_a_built_membrane_is_where_its_guides_were(shape):
    """The files are in the box; the model is about the origin, where the protein was
    placed against the guides: a bilayer's midplane at z = 0, a curved wall through the
    origin with its center below, a tube along x.  The protein has not moved at all."""
    from boonza import martini as mt
    from boonza.viewer.outputs import Viewer

    v = Viewer([])
    v.build_peptide("L" * 22, "helix")
    piece = v._piece(0, None, 0)
    cg = mt.martinize(piece, elastic=True, forcefield=mt.FORCEFIELD_FOR[3])
    for protein in (None, 0):
        (k,), report = v.build_membrane(shape, "martini3", {"POPC": 1}, protein=protein,
                                        radius=4.0, length=8.0)  # fmt: skip
        s = v.session(k).system
        x = np.asarray(s.positions)
        center = x[s.select("resname POPC").ids].mean(0)
        assert center[:2] == pytest.approx([0, 0], abs=1.5)
        assert center[2] == pytest.approx(0 if shape == "bilayer" else -40, abs=2.0)
        # the box is drawn around it, and for a tube its long axis is x
        box = np.diag(np.asarray(s.cell))
        origin = np.asarray(v.session(k).box_origin)
        assert (x.min(0) > origin - 3).all() and (x.max(0) < origin + box + 3).all()
        if shape == "tube":
            assert box[0] == pytest.approx(80.0)
        if protein is not None:
            assert x[: len(cg.positions)] == pytest.approx(np.asarray(cg.positions), abs=1e-3)
            assert v.session(k).topology()["box_origin"] == list(origin)


@pytest.mark.slow
def test_a_membrane_of_the_lipidomes_lipids_is_built_and_run():
    """The 2025 lipidome is a resolution of its own, "martini3.lipidome": lipids the
    2021 release has no topology for are built and run like any other."""
    v = viewer.Viewer([])
    with pytest.raises(ValueError, match="PSM"):
        v.build_membrane("bilayer", "martini3", {"POPC": 6, "PSM": 2}, size=[4.0])
    shares = {"POPC": 6, "CHOL": 2, "PSM": 2}
    (k,), report = v.build_membrane("bilayer", "martini3.lipidome", shares, size=[4.0])
    assert set(report["leaflets"][0]["lipids"]) == {"POPC", "CHOL", "PSM"}
    out = v.run_membrane(k, nanoseconds=0.004)
    assert np.isfinite(np.asarray(v.session(k).system.positions)).all()
    assert out["energy_after"] < 0


@pytest.mark.slow
def test_a_trilayer_is_built_and_run_from_the_membrane_builder():
    """The lipid droplet shape: flat like a bilayer, with a third list of what goes
    between the leaflets and how thick it is; built about the origin and run at the
    bilayer's pressure coupling."""
    v = viewer.Viewer([])
    (k,), report = v.build_membrane("trilayer", "martini3.lipidome", {"POPC": 1}, size=[5.0],
                                    between={"TO": 1}, separation=4.0)  # fmt: skip
    assert report["shape"] == "trilayer" and [x["leaflet"] for x in report["leaflets"]] == [
        "upper", "lower", "between"]  # fmt: skip
    s = v.session(k).system
    z = np.asarray(s.positions)[:, 2]
    assert abs(z[s.select("resname TO").ids].mean()) < 2.0  # the middle of it is z = 0
    out = v.run_membrane(k, nanoseconds=0.004)
    now = np.diag(np.asarray(v.session(k).system.cell))
    assert now[0] == pytest.approx(now[1]) and out["energy_after"] < 0
    with pytest.raises(ValueError, match="neutral lipids between"):
        v.build_membrane("trilayer", "martini3.lipidome", {"POPC": 1}, size=[5.0])
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    main = (Path(boonza.__file__).parent / "data/viewer/main.js").read_text(encoding="utf-8")
    assert '["trilayer", "Trilayer (lipid droplet)"]' in ui and 'leaflet("between"' in ui
    assert "sep: oil ? 10 * (+mb.sep || 0) : 0" in ui and "const lift = (g.sep || 0) / 2;" in main


def test_hydrogens_move_with_the_atoms_they_are_on():
    """Alt + drag moves the selection, and a selection made with the nonpolar hydrogens
    hidden has none of them in it: they ride with their heavy atoms, or the protein
    leaves them behind on bonds stretched across the screen."""
    main = (Path(boonza.__file__).parent / "data/viewer/main.js").read_text(encoding="utf-8")
    assert "moving = { model: m, ids: withHydrogens(m, picked), start: m.pos.slice() };" in main
    body = main[main.index("function withHydrogens(m, ids) {") :][:700]
    assert 'el[h] === "H" && el[heavy] !== "H" && on[heavy] && !on[h]' in body


@pytest.mark.slow
def test_a_run_draws_each_molecule_in_the_box():
    """A run leaves molecules wherever they wandered, out through the box's faces: drawn
    so, a membrane seems to leak.  boonza.Glue moves each, whole, by box lengths to
    where its center is in the box, whose corner need not be the origin."""
    from boonza.martini import parameters

    lipids = parameters("martini_v3.0.0_ffbonded_v2.itp", "martini_v3.0.0_phospholipids_PC_v2.itp")
    s = boonza.bilayer(
        {"POPC": 8}, numbers=True, salt=0, model="martini3", lipid_itps=lipids
    ).system()
    side = np.diag(s.cell)
    frag = np.asarray(s.fragids)
    wandered = (
        s.positions + (np.random.default_rng(0).integers(-2, 3, (frag.max() + 1, 3)) * side)[frag]
    )
    bonds = np.column_stack([s.bonds["i"], s.bonds["j"]])
    length = np.linalg.norm(s.positions[bonds[:, 0]] - s.positions[bonds[:, 1]], axis=1)
    for corner in (np.zeros(3), -side / 2):
        out = boonza.Glue(s)(wandered - corner, np.diag(side))[0] + corner
        centre = np.stack([np.bincount(frag, out[:, k]) / np.bincount(frag) for k in range(3)], 1)
        assert ((centre > corner - 1e-6) & (centre < corner + side + 1e-6)).all()  # in the box
        assert np.allclose(np.linalg.norm(out[bonds[:, 0]] - out[bonds[:, 1]], axis=1), length)
    src = (Path(boonza.__file__).parent / "martini/md.py").read_text(encoding="utf-8")
    assert "xyz = boxed(xyz, np.diag(cell))" in src


@pytest.mark.slow
def test_the_membrane_report_has_each_leaflets_areas():
    """Beside the protein's area in a leaflet: the lipids', the leaflet's whole, and the
    area a lipid comes to, which is what says whether a leaflet is packed as asked."""
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    assert '["leaflet", "lipids", "protein area", "lipid area", "total area", "area / lipid"]' in ui
    v = viewer.Viewer([])
    _, report = v.build_membrane("bilayer", "martini3", {"POPC": 1}, size=[4.0])
    leaf = report["leaflets"][0]
    assert leaf["total_area"] == 1600.0 == leaf["lipid_area"]
    assert leaf["area_per_lipid"] == round(1600.0 / sum(leaf["lipids"].values()), 1)


def test_a_built_membranes_run_tries_the_box_every_five_steps():
    """A membrane just built has its box to settle, and the barostat's usual try every
    25 steps takes twice the time over it that one every 5 does."""
    from boonza.martini import md

    src = (Path(boonza.__file__).parent / "martini/md.py").read_text(encoding="utf-8")
    assert md.SETTLE_BAROSTAT == 5
    assert src.count("SETTLE_BAROSTAT)") == 2  # the flat barostat and the isotropic one


def test_the_viewer_builds_and_runs_a_membrane_with_the_librarys_engine():
    """boonza view shows and asks; what builds a membrane and what runs it are the
    library's (boonza.membrane and martini.settle), which boonza md builds with too --
    so there is one builder, and nothing of an engine in the viewer."""
    src = (Path(boonza.__file__).parent / "viewer/outputs.py").read_text(encoding="utf-8")
    assert "built = membrane(shape, upper, lower or None, model=model," in src
    assert "ran = mt.settle(system, nanoseconds, temperature," in src
    body = src[src.index("    def build_membrane") :]
    body = body[: body.index("\n    def ", body.index("    def run_membrane") + 10)]
    for engine in ("import openmm", "_bilayer(", "_vesicle(", "_tube(", "MonteCarlo"):
        assert engine not in body, engine
    prepare = (Path(boonza.__file__).parent / "md/prepare.py").read_text(encoding="utf-8")
    assert 'm = membrane(shape, upper, lower, model=f"martini{version}",' in prepare
    # the network of a protein in a built membrane: boonza md's --elastic-kJ and -nm
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    assert "elastic_kJ: +mb.ekJ || 700, elastic_nm: +mb.enm || 0.9" in ui


@pytest.mark.slow
def test_the_membrane_builder_takes_the_number_of_each_lipid():
    """Shares of a membrane of the size typed, or the lipids counted out: then the size is
    theirs, and the report has exactly what was asked for."""
    v = viewer.Viewer([])
    _, report = v.build_membrane("bilayer", "martini3", {"POPC": 30, "POPS": 4},
                                 {"POPC": 28, "CHOL": 3}, numbers=True, size=[9.0])  # fmt: skip
    upper, lower = report["leaflets"]
    assert upper["lipids"] == {"POPC": 30, "POPS": 4} and lower["lipids"] == {"POPC": 28, "CHOL": 3}
    assert report["box"][0] == pytest.approx(np.sqrt(34 * 60.0) / 10, abs=0.01)  # not the 9 typed
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    assert '["numbers", "the number of each"]' in ui and "numbers: flat && mb.numbers" in ui
    assert "function countedSide()" in ui
    server = (Path(boonza.__file__).parent / "viewer/server.py").read_text(encoding="utf-8")
    assert '"between", "separation", "numbers"' in server


@pytest.mark.slow
def test_one_protein_in_a_built_membrane_is_asked_no_distance():
    """The distance is between copies.  A single protein is not held from its own images,
    so the size typed stands, however small, and the panel shows the distance only when
    there are several."""
    from boonza.viewer.outputs import from_paths as open_paths

    v = open_paths([str(Path(__file__).parent / "data" / "1LYZ.cif")])
    _, report = v.build_membrane("bilayer", "martini3", {"POPC": 1}, protein=0, size=[6.0],
                                 distance=5.0)  # fmt: skip
    assert report["box"][:2] == [6.0, 6.0]
    with pytest.raises(ValueError, match="make the membrane"):
        v.build_membrane("bilayer", "martini3", {"POPC": 1}, protein=0, size=[6.0], copies=2,
                         distance=5.0)  # fmt: skip
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    assert "distance: m && Math.round(+mb.copies || 1) > 1 ? +mb.distance || 0 : null" in ui


def test_the_membrane_guides_say_which_way_is_up():
    """The two planes are alike: an arrow from the origin through the +z one says which
    leaflet is the upper."""
    main = (Path(boonza.__file__).parent / "data/viewer/main.js").read_text(encoding="utf-8")
    body = main[main.index("function membraneGuides(models, g) {") :]
    body = body[: body.index("\n}\n")]
    assert "stroke(0, 0, 0, 0, 0, tip);" in body and "const top = levels[0][1]" in body


@pytest.mark.slow
@pytest.mark.parametrize("shape", ["bilayer", "tube"])
def test_a_run_writes_the_membranes_folder_again(shape, tmp_path):
    """A membrane written to a folder when it was built is written there again when a
    run ends, so ``boonza md FOLDER/topol.top`` goes on from the settled membrane and
    not from the lattice: the same beads, in the box (the model is where the guides
    were), with the box the run left."""
    from boonza.io import load

    v = viewer.Viewer([])
    kw = {"size": [5.0]} if shape == "bilayer" else {"radius": 4.0, "length": 5.0}
    (k,), report = v.build_membrane(
        shape, "martini3", {"POPC": 1}, folder=str(tmp_path / "m"), **kw
    )
    before = (tmp_path / "m" / "cg.gro").read_text()
    out = v.run_membrane(k, nanoseconds=0.004, path=False)
    assert (
        out["folder"] == str(tmp_path / "m") and (tmp_path / "m" / "cg.gro").read_text() != before
    )
    s = load(tmp_path / "m" / "topol.top", coordinates=tmp_path / "m" / "cg.gro")
    shown = v.session(k).system
    box = np.diag(np.asarray(s.cell))
    assert np.sort(box) == pytest.approx(np.sort(np.diag(np.asarray(shown.cell))), abs=0.02)
    x = np.asarray(s.positions)
    assert s.natoms == shown.natoms and x.min() > -15 and (x.max(0) < box + 15).all()
    # the same structure, turned and moved: every distance within a lipid is kept
    lipid = shown.select("resid 1 and resname POPC").ids
    d = lambda p: np.linalg.norm(p[lipid][:, None] - p[lipid][None], axis=-1)  # noqa: E731
    assert d(x) == pytest.approx(d(np.asarray(shown.positions)), abs=0.03)  # .gro: 0.01 A
    # and a membrane built without a folder writes none
    (j,), _ = v.build_membrane("bilayer", "martini3", {"POPC": 1}, size=[4.0])
    assert "folder" not in v.run_membrane(j, nanoseconds=0.004, path=False)


def test_a_long_job_shows_how_far_it_is_in_the_views_corner():
    """A run of a membrane takes minutes, and a line of small text was all that said it
    was running: every job has a box at the view's top right with its name, a bar, the
    time spent and about how long is left -- there from the click, before a step is counted."""
    data = Path(boonza.__file__).parent / "data/viewer"
    main = (data / "main.js").read_text(encoding="utf-8")
    assert '<div id="progress" hidden>' in (data / "index.html").read_text(encoding="utf-8")
    assert "#progress { position: absolute; top: 8px; right: 10px;" in (
        data / "style.css").read_text(encoding="utf-8")  # fmt: skip
    work = main[main.index("async function job(") : main.index("function showProgress")]
    assert work.index("showProgress(0, began)") < work.index("await post(url, body)")
    assert 'showProgress(1, began, "done: loading it")' in work and "about ${clock(" in main
    busy = main[main.index("async function busy(") : main.index("// --- messages")]
    assert '$("progress").hidden = true' in busy  # it goes when the whole of it is done


@pytest.mark.slow
def test_a_settling_run_minimizes_quickly_and_says_what_it_is_at():
    """To 1 kJ/mol/nm a 10 nm bilayer minimized for 38 s (minutes, with a protein) while
    the page said "starting"; to 10, 4 s, and the small steps after take up the rest.
    A production run's minimizer (boonza md's) is as it was."""

    from boonza.martini import md

    assert md.SETTLE_MINIMIZE == (10.0, 5000)
    data = Path(boonza.__file__).parent
    run = (data / "md/run.py").read_text(encoding="utf-8")
    assert "tolerance=1.0," in run and "iterations=20000" in run
    assert '"stage": job.get("stage")' in (data / "viewer/server.py").read_text(encoding="utf-8")
    assert "showProgress(s.progress || 0, began, null, s.stage)" in (
        data / "data/viewer/main.js").read_text(encoding="utf-8")  # fmt: skip
    v = viewer.Viewer([])
    (k,), _ = v.build_membrane("bilayer", "martini3", {"POPC": 1}, size=[4.0])
    said = []

    def progress(f):
        pass

    progress.stage = said.append
    out = v.run_membrane(k, nanoseconds=0.01, path=False, progress=progress)
    assert said == ["minimizing", "warming up", "running"]
    assert np.isfinite(out["energy_after"])


@pytest.mark.slow
def test_a_membrane_is_planned_before_it_is_built(tmp_path):
    """The size, and each leaflet's protein area, lipid area and lipids, are to be read
    before Build is clicked: the plan is the builder's own arithmetic, so it is what a
    build then reports -- with shares or numbers, and with the protein wherever it has
    been moved or turned to, its beads carried along and not mapped again."""
    from boonza import martini as mt

    path = tmp_path / "helix.pdb"
    boonza.save(boonza.peptide("L" * 26, conformation="helix"), path)
    v = viewer.from_paths([str(path)])
    s = v.session(0)
    x = np.asarray(s.frame(0)[0], float)
    c, sn = np.cos(1.3), np.sin(1.3)
    turn = np.array([[1, 0, 0], [0, c, -sn], [0, sn, c]])
    lying = ((x - x.mean(0)) @ turn.T).tolist()
    s.set_positions(list(range(len(x))), lying)  # lengthwise along z = 0 or near it

    def same(plan, report):
        keys = ("lipids", "protein_area", "lipid_area", "total_area", "area_per_lipid")
        return [[a[k] for k in keys] for a in plan["leaflets"]] == [
            [b[k] for k in keys] for b in report["leaflets"][:2]]  # fmt: skip

    shares = {"shape": "bilayer", "model": "martini3", "upper": {"POPC": 7, "CHOL": 3},
              "protein": 0, "size": [8.0]}  # fmt: skip
    plan = v.plan_membrane(**shares)
    assert plan["size"] == [8.0, 8.0] and plan["exact"]
    assert all(leaf["protein_area"] > 0 and leaf["number"] for leaf in plan["leaflets"])
    _, report = v.build_membrane(**shares)
    assert same(plan, report)

    # moved up: more of it in the upper leaflet, less in the lower, and no mapping again
    calls = []
    real = mt.martinize
    mt.martinize = lambda *a, **kw: calls.append(1) or real(*a, **kw)
    try:
        s.set_positions(list(range(len(x))), (np.array(lying) + [0, 0, 8.0]).tolist())
        moved = v.plan_membrane(**shares)
    finally:
        mt.martinize = real
    assert not calls
    assert moved["leaflets"][0]["protein_area"] > plan["leaflets"][0]["protein_area"]
    assert moved["leaflets"][1]["protein_area"] < plan["leaflets"][1]["protein_area"]
    assert moved["leaflets"][0]["number"] < moved["leaflets"][1]["number"]
    _, report = v.build_membrane(**shares)
    assert same(moved, report)

    counted = {"shape": "bilayer", "model": "martini3", "upper": {"POPC": 90, "POPS": 10},
               "lower": {"POPC": 80}, "protein": 0, "numbers": True}  # fmt: skip
    plan = v.plan_membrane(**counted)
    _, report = v.build_membrane(**counted)
    assert same(plan, report) and plan["leaflets"][0]["lipids"] == {"POPC": 90, "POPS": 10}
    assert plan["size"][0] == pytest.approx(report["box"][0], abs=0.01)

    # a curved one is near, and says so
    curved = v.plan_membrane(shape="vesicle", model="martini3", upper={"POPC": 1}, protein=0,
                             radius=6.0)  # fmt: skip
    assert not curved["exact"] and curved["leaflets"][0]["number"] > curved["leaflets"][1]["number"]
    # the page asks at every change, and whenever atoms move
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    assert 'app.post("api/membrane_plan", asked.body)' in ui
    assert "app.afterReload = showPlan;" in ui and "app.afterReload?.(m);" in ui
    assert "showPlan();  // every field that is typed in comes through here" in ui


@pytest.mark.slow
def test_the_membrane_builder_says_what_it_leaves_out(tmp_path):
    """Only the protein is coarse-grained: a bound lipid or a ligand in its model is not
    in the membrane that is built, and nothing said so -- a holo structure was run as
    an apo one.  The plan and the build's report now name what is left out."""
    s = boonza.peptide("L" * 26, conformation="helix")
    s.append(boonza.from_smiles("CCCCCCCC(=O)O", name="LIG"))
    path = tmp_path / "holo.mae"
    boonza.save(s, path)
    v = viewer.from_paths([str(path)])
    asked = {"shape": "bilayer", "model": "martini3", "upper": {"POPC": 1}, "protein": 0,
             "size": [6.0]}  # fmt: skip
    plan = v.plan_membrane(**asked)
    (gone,) = plan["left_out"]
    assert gone["name"] == "LIG" and gone["residues"] == 1 and gone["atoms"] > 20
    _, report = v.build_membrane(**asked)
    assert report["left_out"] == plan["left_out"]
    assert "left_out" not in v.plan_membrane(shape="bilayer", model="martini3", upper={"POPC": 1})
    ui = (Path(boonza.__file__).parent / "data/viewer/ui.js").read_text(encoding="utf-8")
    assert "leftOut(p.left_out)" in ui and "leftOut(r.left_out)" in ui


def test_the_viewer_serves_a_models_kinase_segments(served):
    s = boonza.load(DATA / "2HYY_A.pdb.gz")
    get, _post = served(viewer.Session(s))
    status, _headers, body = get("api/family?m=0&family=kinase&i=0")
    out = json.loads(body)
    assert status == 200 and [key for key, _ in out["regions"]][-1] == "aloop"
    (dom,) = out["domains"]
    resid = s.residues["resid"]
    assert dom["chain"] == "A" and dom["like"] == "ABL1"
    assert [int(resid[r]) for r in dom["regions"]["dfg"]] == [381, 382, 383]
    assert int(resid[dom["regions"]["gatekeeper"][0]]) == 315
    # helix C from the structure: a helix around Glu286, not the thirteen residues assumed
    helix = [int(resid[r]) for r in dom["regions"]["alphac"]]
    assert 286 in helix and helix == list(range(helix[0], helix[-1] + 1))
    status, _headers, body = get("api/family?m=0&family=gpcr&i=0")
    assert status == 400 and "no protein family" in json.loads(body)["error"]


@pytest.mark.parametrize("name", ["1LYZ.pdb", "2TRX.pdb"])
def test_the_viewer_finds_no_kinase_in_another_protein(served, name):
    get, _post = served(viewer.Session(boonza.load(DATA / name)))
    status, _headers, body = get("api/family?m=0&family=kinase&i=0")
    out = json.loads(body)
    assert status == 200 and out["domains"] == []


def test_the_surface_probe_radius_can_be_changed():
    """The surface was always a water's (1.4 A): the probe's radius is what decides how
    far apart atoms still merge into one surface, so the page offers it (View | Add
    Surface | Probe Radius, or ``surface probe N``) and a surface drawn with another
    is made again."""
    here = Path(boonza.__file__).parent / "data/viewer"
    surface = (here / "surface.js").read_text(encoding="utf-8")
    main = (here / "main.js").read_text(encoding="utf-8")
    ui = (here / "ui.js").read_text(encoding="utf-8")
    assert "grid = 0.5, probe = PROBE) {" in surface
    body = surface[surface.index("export function surface(") :]
    body = body[: body.index("// marching tetrahedra")]
    assert "PROBE" not in body.split("\n", 1)[1]  # the geometry reads the one given
    assert "const mesh = surface(m, ids, kind, grid, probe);" in main
    assert "s.probe === probe" in main  # another radius: not the mesh in hand
    assert '{ label: "Probe Radius", sub: () => [' in ui
    assert 'localStorage.setItem("boonza.surfaceProbe", String(r));' in ui
