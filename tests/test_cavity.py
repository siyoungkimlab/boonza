"""SiteMap-style sites of coarse-grained proteins: pair tables, beads, the grid and the CLI."""

import csv
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

import boonza
from boonza.cavity import beads as B
from boonza.cavity import grid as G
from boonza.cavity.cli import main
from boonza.cavity.forcefield import pair_table

DATA = Path(__file__).parent / "data"


def _system(model):
    s = boonza.load(str(DATA / "1TEN.pdb"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if model == "sirah":
            return boonza.sirah.sirahize(s, "protein").system()
        ff = {"martini2": "martini22", "martini3": "martini3001"}[model]
        return boonza.martinize(s, "protein", forcefield=ff).system()


@pytest.mark.slow
@pytest.mark.parametrize("model", ["martini2", "martini3", "sirah"])
def test_pairs_match_boonza(model):
    """Every pair of types in a parameterized protein has the sigma boonza gave it."""
    cg = _system(model)
    nb = cg.table("nonbonded")
    ptype = list(nb.values("type"))  # per atom
    pid = np.asarray(nb.param_ids)
    sig = nb.values("sigma")
    own = {int(p): float(s) for p, s in zip(pid, sig, strict=True)}
    name = {int(p): str(t) for p, t in zip(pid, ptype, strict=True)}
    table = pair_table(model)
    checked = 0
    for (a, b), p in nb.overrides.items():
        assert table.pair(name[int(a)], name[int(b)]) == pytest.approx(float(p["sigma"]), abs=1e-3)
        checked += 1
    if model == "sirah":  # pairs without an override follow the combining rule
        over = {tuple(sorted((int(a), int(b)))) for (a, b), _ in nb.overrides.items()}
        ids = sorted(name)
        for i in ids:
            for j in ids:
                if tuple(sorted((i, j))) in over:
                    continue
                mean = (own[i] + own[j]) / 2
                assert table.pair(name[i], name[j]) == pytest.approx(mean, abs=1e-3)
                checked += 1
    assert checked > 40


@pytest.mark.slow
@pytest.mark.parametrize("model", ["martini2", "martini3", "sirah"])
def test_beads_typed_like_boonza(model):
    s = boonza.load(str(DATA / "1TEN.pdb"))
    beads = B.coarse_grain(s, model)
    assert len(beads) > 150 and np.isfinite(beads.radius).all()
    assert 1.5 < np.median(beads.radius) < 3.0
    if model == "sirah":  # the N-terminal backbone bead takes sirahize's own type
        assert beads.types[0] == "GNz"


@pytest.mark.parametrize("model", ["martini2", "sirah"])
def test_rays_match_direct_search(model):
    """The lattice rays equal the nearest-bead search, overlapping beads included."""
    rng = np.random.default_rng(1)
    types = {"martini2": ["P5", "SC4", "Qa"], "sirah": ["GC", "GN", "Y2Ca", "A5D"]}[model]
    xyz = rng.uniform(0, 14, (80, 3))
    xyz[40:] = xyz[:40] + rng.normal(0, 1.5, (40, 3))  # pairs that overlap
    beads = B.from_arrays(model, xyz, rng.choice(types, 80))
    groups = G._by_radius(beads)
    pts = rng.uniform(-4, 18, (600, 3))
    np.testing.assert_array_equal(G._rays(pts, groups), G._rays_direct(pts, groups))
    np.testing.assert_array_equal(
        G._rays(pts, groups, step=2.0), G._rays_direct(pts, groups, step=2.0)
    )


@pytest.mark.slow
def test_structure_cli(tmp_path):
    out = tmp_path / "sites"
    assert main(["structure", str(DATA / "1MBN.pdb"), "--model", "martini3", "-o", str(out)]) == 0
    rows = list(csv.DictReader(open(out / "pockets.csv", encoding="utf-8")))
    assert rows and rows[0]["rank"] == "1"
    p = [float(r["p"]) for r in rows]
    assert p == sorted(p, reverse=True)  # best first
    view = (out / "view.pml").read_text(encoding="utf-8")
    assert "load structure.pdb, structure" in view and "pocket_1" in view
    assert not (out / "ligand.json").exists() and "create ligand" not in view
    assert "scene overview, store" in view


@pytest.mark.slow
def test_named_presets(tmp_path):
    """volume200 is the one preset and every command's default; a presets file is used by its
    path, and its preset by the command line."""
    import json

    from boonza.cavity import presets as P

    assert P.names() == ["volume200"] and P.DEFAULT == "volume200"
    assert P.presets() == P.presets("volume200")
    v = P.presets("volume200")
    mine = {**v, "martini3": {**v["martini3"], "spacing": 3.0}}
    (tmp_path / "mine.json").write_text(json.dumps(mine), encoding="utf-8")
    assert P.preset("martini3", str(tmp_path / "mine.json"))["spacing"] == 3.0
    with pytest.raises(ValueError, match="no presets"):
        P.presets("no-such-presets")
    out = tmp_path / "sites"
    assert main(["structure", str(DATA / "1MBN.pdb"), "--model", "martini3", "-o", str(out),
                 "--preset", str(tmp_path / "mine.json")]) == 0  # fmt: skip
    assert list(csv.DictReader(open(out / "pockets.csv", encoding="utf-8")))
    assert main(["structure", str(DATA / "1MBN.pdb"), "--model", "martini3", "-o", str(out),
                 "--preset", "no-such-presets"]) == 1  # fmt: skip


@pytest.mark.slow
@pytest.mark.parametrize("model", ["martini2", "martini3", "sirah"])
def test_structure_cli_finds_the_heme_pocket(model, tmp_path):
    """Myoglobin without its heme: the heme pocket is among the first sites, and --ligand
    leaves the heme out of the protein and measures every site against it."""
    out = tmp_path / "sites"
    assert main(["structure", str(DATA / "1MBN.pdb"), "--model", model, "-o", str(out),
                 "--ligand", "resname HEM"]) == 0  # fmt: skip
    rows = list(csv.DictReader(open(out / "pockets.csv", encoding="utf-8")))
    assert {"PPc", "MOc", "LVC", "PVN"} <= set(rows[0])
    first = next(int(r["rank"]) for r in rows if r["PPc"] == "True")
    assert first <= 3
    # the heme stays in the structure, which ligand.json points at
    assert json.loads((out / "ligand.json").read_text(encoding="utf-8")) == {
        "file": "structure.pdb",
        "selection": "(chain A and resid 155 and resname HEM)",
    }
    view = (out / "view.pml").read_text(encoding="utf-8")
    assert "create ligand, structure and ((chain A and resi 155 and resn HEM))" in view
    assert not (out / "ligand.pdb").exists()


def _run(tmp_path, pdb, selection="protein"):
    """A small Martini 3 run of ``pdb``'s ``selection``: its system and three jittered
    frames."""
    from boonza.trajectory import open_writer

    run = tmp_path / "md_solute"
    run.mkdir()
    s = boonza.load(str(DATA / pdb))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cg = boonza.martinize(s, selection, forcefield="martini3001").system()
    boonza.save(cg, run / "solvated.dms")
    rng = np.random.default_rng(2)
    with open_writer(str(run / "trajectory.dcd"), cg.natoms) as w:
        for _ in range(3):
            w.write(np.asarray(cg.positions, np.float32) + rng.normal(0, 0.2, (cg.natoms, 3)), None)
    return run


@pytest.mark.slow
def test_traj_cli(tmp_path):
    """Myoglobin's beads through three frames: sites grouped into pockets, then regrouped
    from the saved sites."""
    run = _run(tmp_path, "1MBN.pdb")
    out = tmp_path / "cavity"
    assert main(["traj", "--workdir", str(run), "--model", "martini3", "-o", str(out),
                 "-j", "1"]) == 0  # fmt: skip
    rows = list(csv.DictReader(open(out / "pockets.csv", encoding="utf-8")))
    assert rows and 0 < float(rows[0]["occupancy"]) <= 1
    assert (out / "sites.pkl").exists() and (out / "view.pml").exists()
    # the lean table: no ligand, so no DCA to fill
    assert list(rows[0]) == ["rank", "Vmax", "Vmedian", "p_max", "md_frame", "centre_x",
                             "centre_y", "centre_z", "occupancy", "core_residues"]  # fmt: skip
    timing = json.loads((out / "timing.json").read_text(encoding="utf-8"))
    assert {"load_and_fit", "site_finding", "grouping", "ranking", "report"} <= set(
        timing["stages_s"]
    )
    assert timing["frames"] == 3 and not timing["site_finding"]["from_cache"]
    assert timing["site_finding"]["grid_cpu"] > 0 and timing["site_finding"]["workers"] == 1
    assert "site_finding" in (out / "timing.txt").read_text(encoding="utf-8")
    # ranked by each pocket's best frame (p_max: with volume200, its largest site, so Vmax
    # falls with p_max and fixes it: p_max = 1 / (1 + exp(-0.1 sqrt(Vmax))))
    p = [float(r["p_max"]) for r in rows]
    assert p == sorted(p, reverse=True)
    for r in rows:
        from_vmax = 1 / (1 + np.exp(-0.1 * np.sqrt(float(r["Vmax"]))))
        assert float(r["p_max"]) == pytest.approx(from_vmax, abs=1e-3)
        assert float(r["Vmedian"]) <= float(r["Vmax"])
    # a second run reuses the frames' sites, here grouped by the residues lining them and
    # ranked another way, whose value the table then gives after p_max
    assert main(["traj", "--workdir", str(run), "--model", "martini3", "-o", str(out),
                 "-j", "1", "--top", "3", "--grouping", "consensus",
                 "--rank", "p_q90_open"]) == 0  # fmt: skip
    rows = list(csv.DictReader(open(out / "pockets.csv", encoding="utf-8")))
    assert list(rows[0])[3:5] == ["p_max", "p_q90_open"]
    q = [float(r["p_q90_open"]) for r in rows]
    assert q == sorted(q, reverse=True)
    assert json.loads((out / "timing.json").read_text(encoding="utf-8"))["site_finding"][
        "from_cache"
    ]


@pytest.mark.slow
def test_a_run_records_the_settings_it_was_made_under(tmp_path):
    """cavity/settings.json: the preset's values (outside and enclosure named, not buried
    among the untuned thresholds) and the pocket-level choices, both as the run used them."""
    run = _run(tmp_path, "1MBN.pdb")
    out = tmp_path / "cavity"
    assert main(["traj", "--workdir", str(run), "--model", "martini3", "-o", str(out),
                 "-j", "1"]) == 0  # fmt: skip
    from boonza.cavity.traj import MAX_MEDIAN_VOLUME, MAX_VOLUME

    doc = json.loads((out / "settings.json").read_text(encoding="utf-8"))
    assert doc["preset_name"] == "volume200" and doc["boonza"] == boonza.__version__
    sites, pockets = doc["sites"], doc["pockets"]
    assert sites["model"] == "martini3" and sites["frames"] == [None, None, 1]
    # the two tuned thresholds stand on their own, the rest stay together
    p = sites["preset"]
    assert (p["outside"], p["enclosure"]) == (2.75, 0.6) and p["spacing"] == 2.0
    assert "outside" not in p["params"] and "ray_length" in p["params"]
    # the pocket half is every choice that turns those sites into pockets, as it ran
    assert pockets == {"grouping": "centroid", "cutoff": 8.0, "max_volume": MAX_VOLUME,
                       "max_median_volume": MAX_MEDIAN_VOLUME, "rank": "p_max",
                       "representative": "overlap"}  # fmt: skip
    # another grouping names the knobs that grouping reads, and not the ones it does not
    assert main(["traj", "--workdir", str(run), "--model", "martini3", "-o", str(out),
                 "-j", "1", "--grouping", "consensus", "--rank", "p_q90_open",
                 "--rep", "largest"]) == 0  # fmt: skip
    pockets = json.loads((out / "settings.json").read_text(encoding="utf-8"))["pockets"]
    assert pockets["grouping"] == "consensus" and "cutoff" not in pockets
    assert {"similarity", "cooccur", "absorb"} <= set(pockets)
    assert (pockets["rank"], pockets["representative"]) == ("p_q90_open", "largest")


@pytest.mark.slow
def test_a_cache_from_before_the_thresholds_were_named_is_still_reused(tmp_path):
    """Naming outside and enclosure reshaped the sites.pkl key.  A cache written under the
    old shape must still match, or every run would search its frames again: the stored key
    is normalised through _finding before it is compared, so both sides agree."""
    import pickle

    from boonza.cavity.cli import _finding

    run = _run(tmp_path, "1MBN.pdb")
    out = tmp_path / "cavity"
    assert main(["traj", "--workdir", str(run), "--model", "martini3", "-o", str(out),
                 "-j", "1"]) == 0  # fmt: skip
    cache = out / "sites.pkl"
    saved = pickle.load(open(cache, "rb"))
    p = saved["key"]["preset"]
    assert "outside" in p  # today's shape
    saved["key"]["preset"] = {
        "spacing": p["spacing"],
        "ray_step": p["ray_step"],
        "params": {**p["params"], "outside": p["outside"], "enclosure": p["enclosure"]},
        "score": p["score"],
    }  # the shape written before #302
    with open(cache, "wb") as fh:
        pickle.dump(saved, fh)
    assert _finding(saved["key"]["preset"]) == p  # the old shape normalises onto the new
    assert _finding(p) == p  # and the new shape onto itself: a run must match its own cache
    assert main(["traj", "--workdir", str(run), "--model", "martini3", "-o", str(out),
                 "-j", "1"]) == 0  # fmt: skip
    assert json.loads((out / "timing.json").read_text(encoding="utf-8"))["site_finding"][
        "from_cache"
    ]


def _frame_site(frame, centre, score, residues=(1, 2, 3)):
    from boonza.cavity.traj import FrameSite

    xyz = np.asarray(centre, float) + np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0]], float)
    return FrameSite(frame, 1, score, {"n": 24.0}, xyz.astype(np.float32), frozenset(residues))


def test_centroid_groups():
    """Sites gather by their centres: two places 20 A apart are two pockets, whatever residues
    line them; a pocket's centre is its frames' mean and its medoid the frame site nearest it."""
    from boonza.cavity import traj as T

    sites = [_frame_site(k, (0.5 * k, 0, 0), 1.0 - 0.01 * k) for k in range(5)]
    sites += [_frame_site(k, (20, 0, 0), 2.0, residues=(1, 2, 3)) for k in range(3)]
    pockets = T.group(sites)
    assert sorted(len(p.sites) for p in pockets) == [3, 5]
    near = next(p for p in pockets if len(p.sites) == 5)
    assert np.allclose(near.centre, np.mean([s.xyz.mean(0) for s in sites[:5]], axis=0))
    assert near.medoid is sites[2]  # its centre is the mean of the five
    # by the residues instead, the two places are one pocket
    assert len(T.group(sites, "consensus")) == 1
    with pytest.raises(ValueError, match="grouping"):
        T.group(sites, "nonsense")


def test_pocket_counts_every_site():
    """A frame can give a pocket two sites, and both count for its centre, its medoid and
    its median volume; occupancy and p_max still go by frame."""
    from boonza.cavity import traj as T

    a = _frame_site(0, (0, 0, 0), 2.0)
    b = _frame_site(1, (4, 0, 0), 1.5)
    c = _frame_site(0, (2, 0, 0), 1.0)  # frame 0's second, smaller site
    for s, n in ((a, 400.0), (b, 300.0), (c, 40.0)):
        s.props["n"] = n
    p = T.Pocket()
    for s in (a, b, c):
        p.add(s)
    assert np.allclose(p.centre, np.mean([s.xyz.mean(0) for s in (a, b, c)], axis=0))
    assert p.medoid is c  # nearest the centre, though not its frame's best
    s = p.summary(2)
    assert s["median_volume"] == 300.0 and s["max_volume"] == 400.0
    assert s["frames"] == 2 and s["occupancy"] == 1.0
    assert s["p_max"] == pytest.approx(1 / (1 + np.exp(-2.0)))


@pytest.mark.slow
def test_traj_cli_without_sites(tmp_path):
    """A protein with no site in any frame (1TEN's first 28 residues) gives an empty
    table, not an error."""
    run = _run(tmp_path, "1TEN.pdb", "protein and resid < 830")
    out = tmp_path / "cavity"
    assert main(["traj", "--workdir", str(run), "--model", "martini3", "-o", str(out),
                 "-j", "1"]) == 0  # fmt: skip
    assert list(csv.DictReader(open(out / "pockets.csv", encoding="utf-8"))) == []


@pytest.mark.slow
def test_traj_cli_with_holo(tmp_path):
    """--holo carries a holo ligand onto the run; every pocket is measured against it, and the
    heme pocket of myoglobin is among the right ones."""
    run = _run(tmp_path, "1MBN.pdb")
    out = tmp_path / "cavity"
    holo = ["--holo", str(DATA / "1MBN.pdb"), "--holo-ligand", "resname HEM"]
    assert main(["traj", "--workdir", str(run), "--model", "martini3", "-o", str(out),
                 "-j", "1", *holo]) == 0  # fmt: skip
    rows = list(csv.DictReader(open(out / "pockets.csv", encoding="utf-8")))
    assert list(rows[0])[4:10] == ["md_frame", "DCA", "DCC", "LVC", "PVN", "fill"]
    assert not {"PPc", "MOc", "frames_PPc"} & set(rows[0])
    assert any(float(r["DCA"]) < 4.0 for r in rows)  # PPc-right
    for r in rows:
        assert float(r["fill"]) == pytest.approx(np.sqrt(float(r["LVC"]) * float(r["PVN"])),
                                                 abs=1e-3)  # fmt: skip
    view = (out / "view.pml").read_text(encoding="utf-8")
    assert "load holo.pdb, holo" in view and "create ligand, holo and (" in view
    assert json.loads((out / "ligand.json").read_text(encoding="utf-8"))["file"] == "holo.pdb"
    assert not (out / "ligand.pdb").exists()
    # ChimeraX: the same scene, every file it opens beside it, the heme as sticks
    cxc = (out / "view.cxc").read_text(encoding="utf-8").splitlines()
    opened = [line.split(" ", 1)[1] for line in cxc if line.startswith("open ")]
    assert opened[0] == "holo.pdb" and opened[1].startswith("beads.") and opened[2] == "sites.pqr"
    assert all((out / f).is_file() for f in opened)
    assert any(line.startswith("style #1/A:155 stick") for line in cxc)  # resname HEM
    assert any(line.startswith("label #3:1 residues") for line in cxc)
    # boonza view: the script runs in the console against the folder boonza view opens
    from boonza import viewer
    from boonza.viewer.console import Console

    v = viewer.from_paths([out])
    ran = Console(v).run((out / "view.py").read_text(encoding="utf-8"))
    assert not ran.get("output", "").strip()  # no traceback
    done = [(a["do"], v.models[a["m"]].name) for a in ran["actions"]]
    assert ("show", "beads") in done and done[-1] == ("center", "pocket 1")


@pytest.mark.slow
def test_grid_keeps_its_ray_step(tmp_path):
    """A grid saves and loads its ray step; enclosure at 10 A reads hits in that step."""
    from boonza.cavity import sites as S

    rng = np.random.default_rng(2)
    beads = B.from_arrays("martini3", rng.uniform(0, 20, (150, 3)), ["P2"] * 150)
    g1 = G.compute(beads, 2.0)
    g2 = G.compute(beads, 2.0, ray_step=2.0)
    assert g1.ray_step == 1.0 and g2.ray_step == 2.0
    assert g2.hit[g2.hit != G.NO_HIT].max() <= 5  # 2, 4, 6, 8, 10 A
    g2.save(tmp_path / "g.npz")
    assert G.Grid.load(tmp_path / "g.npz").ray_step == 2.0
    # a 2 A walk can only miss what a 1 A walk sees (grazing hits), never the reverse
    assert np.all(S._shut(g2.hit, 10.0, 2.0) <= S._shut(g1.hit, 10.0, 1.0) + 1e-9)


def test_volume200_ranks_by_volume():
    """volume200: rays every 2 A out to 10 A, no contact test, a score ordering by size."""
    from boonza.cavity import presets as P

    for model in ("martini2", "martini3", "sirah"):
        p = P.preset(model, "volume200")
        assert p["ray_step"] == 2.0 and p["params"]["ray_length"] == 10.0
        assert set(p["score"]) == {"intercept", "sqrt_n"} and "probe" not in p
        assert P.score({"n": 400.0}, p) > P.score({"n": 40.0}, p)


def test_sites_carry_only_what_finding_computes():
    """A site's properties are its volume and its own points' enclosure, nothing more."""
    from boonza.cavity import sites as S

    rng = np.random.default_rng(3)
    beads = B.from_arrays("martini3", rng.uniform(0, 24, (220, 3)), ["P2"] * 220)
    g = G.compute(beads, 2.0, ray_step=2.0)
    found = S.find_sites(g, {"outside": 2.75, "ray_length": 10.0, "enclosure": 0.3})
    assert found and all(set(s.props) == {"n", "enclosure_site"} for s in found)


def test_an_old_grid_with_energies_loads(tmp_path):
    """A grid saved with contact energies, before they were dropped, loads without them."""
    rng = np.random.default_rng(4)
    g = G.compute(B.from_arrays("martini3", rng.uniform(0, 12, (40, 3)), ["P2"] * 40), 2.0)
    n = len(g.ijk)
    np.savez_compressed(tmp_path / "old.npz", spacing=g.spacing, origin=g.origin, ijk=g.ijk,
                        ratio=g.ratio, dmin=g.dmin, hit=g.hit, probes=np.array(["SC3"]),
                        e_polar=np.zeros((1, n)), e_apolar=np.zeros((1, n)),
                        c_polar=np.zeros((1, n)), c_apolar=np.zeros((1, n)))  # fmt: skip
    old = G.Grid.load(tmp_path / "old.npz")
    np.testing.assert_array_equal(old.hit, g.hit)
    np.testing.assert_array_equal(old.ijk, g.ijk)


def test_a_ballooned_site_is_left_out_of_grouping():
    """A frame whose site balloons past MAX_VOLUME does not join, or set, its pocket."""
    from boonza.cavity import traj as T

    xyz = np.zeros((4, 3), np.float32)
    sites = [T.FrameSite(f, 1, 0.5, {"n": 300.0}, xyz, frozenset({1})) for f in range(4)]
    sites.append(T.FrameSite(4, 1, 3.0, {"n": 5000.0}, xyz, frozenset({1})))
    (pocket,) = T.group(sites, "centroid")
    assert len(pocket.sites) == 4 and pocket.best.score == 0.5
    (pocket,) = T.group(sites, "centroid", max_volume=0)  # 0 keeps every site
    assert len(pocket.sites) == 5 and pocket.best.score == 3.0


def test_a_pocket_huge_in_every_frame_is_ranked_last():
    """A pocket whose median site is over MAX_MEDIAN_VOLUME goes after the rest under
    every ranking, however high its value; 0 ranks by value alone."""
    from boonza.cavity import traj as T

    def pocket(volumes, score, x):
        p = T.Pocket()
        for f, n in enumerate(volumes):
            p.add(T.FrameSite(f, 1, score, {"n": n}, np.full((2, 3), x, np.float32),
                              frozenset({x})))  # fmt: skip
        return p

    groove = pocket([1600.0, 1800.0, 1400.0], 5.0, 0.0)  # huge in every frame, best p_max
    small = pocket([200.0, 300.0], 1.0, 30.0)
    balloon = pocket([150.0, 150.0, 1900.0], 2.0, 60.0)  # one big frame, median small
    pockets = [groove, small, balloon]
    summaries = {id(p): p.summary(3) for p in pockets}
    for by in T.RANKINGS:
        assert T.ranked(pockets, summaries, by)[-1] is groove
    assert T.ranked(pockets, summaries, "p_max") == [balloon, small, groove]
    assert T.ranked(pockets, summaries, "p_max", 0) == [groove, balloon, small]


def test_the_old_name_still_loads():
    """boonza sitemap was renamed boonza cavity: sites.pkl caches pickled under the old
    module name load, and the old command runs."""
    import pickle

    from boonza.cavity.traj import FrameSite

    s = FrameSite(0, 1, 0.5, {"n": 10.0}, np.zeros((1, 3), np.float32), frozenset({1}))
    old = pickle.dumps(s, protocol=0).replace(b"boonza.cavity.traj", b"boonza.sitemap.traj")
    assert type(pickle.loads(old)) is FrameSite
    from boonza.cli import main as boonza_main

    with pytest.raises(SystemExit) as e:
        boonza_main(["sitemap", "--help"])
    assert e.value.code == 0


@pytest.mark.slow
def test_frames_are_drawn_from_a_view_only_atom_for_atom():
    """cavity traj draws its frames with the run's view.dms only when that is the
    system atom for atom; one in another order (a Go run's, copied before the run
    gathered it) is left out, and the frames are the system's own."""
    from boonza.cavity.cli import _same_atoms
    from boonza.martini import martinize

    s = martinize(boonza.load(DATA / "1TEN.pdb").clone("protein")).system()
    assert _same_atoms(s.clone(), s)
    other = s.clone()
    other.reorder_atoms(np.r_[np.arange(1, s.natoms), 0])
    assert not _same_atoms(other, s)
    assert not _same_atoms(s.clone(np.arange(s.natoms - 1)), s)


def _all_atom_run(tmp_path, pdb):
    """An all-atom run of ``pdb``: its structure, three frames of it jittered as MD
    jitters one (each hydrogen riding its own atom), in a box."""
    from boonza.trajectory import open_writer

    run = tmp_path / "md"
    run.mkdir()
    s = boonza.load(str(DATA / pdb))
    s.cell = np.diag([90.0, 90.0, 90.0])
    boonza.save(s, run / "solvated.dms")
    anum = np.asarray(s.atoms["anum"])
    parent = np.arange(s.natoms)
    for i, j in zip(np.asarray(s.bonds["i"]), np.asarray(s.bonds["j"]), strict=True):
        if anum[i] == 1:
            parent[i] = j
        elif anum[j] == 1:
            parent[j] = i
    rng = np.random.default_rng(2)
    with open_writer(str(run / "trajectory.dcd"), s.natoms) as w:
        for _ in range(3):
            jitter = rng.normal(0, 0.3, (s.natoms, 3))[parent]
            w.write((np.asarray(s.positions) + jitter).astype(np.float32), s.cell)
    return run


@pytest.mark.slow
@pytest.mark.parametrize("model", ["martini2", "martini3", "sirah"])
def test_an_all_atom_run_is_mapped_onto_beads_frame_by_frame(model, tmp_path, capsys):
    """`cavity traj` on an all-atom run: fitted on its alpha carbons, every frame
    mapped onto the model's beads as boonza maps a structure, typed as `cavity
    structure` types one, and its sites found under the model's preset."""
    from boonza.cavity import traj as T
    from boonza.pockets import prepare as pp

    run = _all_atom_run(tmp_path, "1MBN.pdb")
    system, ids, coords, rmsd = T.load_run(run)
    assert T.all_atom(system, ids) and rmsd.max() > 0  # fitted on the alpha carbons
    m = B.bead_map(system, ids, model, coords[0])
    assert m.fast
    frame = system.clone(ids, structure_only=True)
    frame.positions = np.asarray(coords[1], float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = B.coarse_grain(frame, model)
    assert np.abs(m(coords[1]) - want.xyz).max() < 0.02  # the mapper's own beads
    # typed once, on the first frame, as a coarse-grained run is typed on its input
    # (Martini's backbone types follow the secondary structure DSSP reads in it)
    frame.positions = np.asarray(coords[0], float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        typed = B.coarse_grain(frame, model)
    assert [str(t) for t in m.cg.atoms["type"]] == [str(t) for t in typed.types]
    assert np.allclose(m(coords)[1], m(coords[1]))
    out = tmp_path / "cavity"
    assert main(["traj", "--workdir", str(run), "--model", model, "-o", str(out),
                 "-j", "1"]) == 0  # fmt: skip
    said = capsys.readouterr().out
    assert f"of {len(ids)} protein atoms" in said
    assert f"every frame mapped onto {len(m)} {model} beads" in said
    rows = list(csv.DictReader(open(out / "pockets.csv", encoding="utf-8")))
    assert rows and all(0 < float(r["occupancy"]) <= 1 for r in rows)
    assert len(pp.protein_ids(system)) == len(ids)


@pytest.mark.slow
@pytest.mark.parametrize("model", ["martini2", "martini3", "sirah"])
def test_a_cofactor_in_the_receptor_fills_its_pocket(model):
    """Myoglobin's heme is no protein, so by default its room is a pocket; asked to be
    part of the receptor, it is mapped as Martini and SIRAH hold a cofactor -- an inert
    bead on each of its 43 heavy atoms -- and no site reaches into it."""
    from boonza.cavity.presets import find

    s = boonza.load(str(DATA / "1MBN.pdb"))
    heme = np.asarray(s.positions)[s.select("resname HEM and not hydrogen").ids]

    def cover(atoms):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            beads = B.coarse_grain(s, model, atoms)
            found, _ = find(beads, model)
        best = 0.0
        for _, site in found:
            d = np.sqrt(((heme[:, None] - site.xyz[None]) ** 2).sum(-1)).min(1)
            best = max(best, float((d < 3.0).mean()))
        return len(beads), best

    alone, empty = cover(None)
    held, filled = cover("protein or resname HEM")
    assert held == alone + len(heme)
    assert empty > 0.5 and filled == 0.0


@pytest.mark.slow
def test_the_receptor_of_a_run(tmp_path, capsys):
    """--receptor: an all-atom run maps its cofactor with the protein; a coarse-grained
    run names it among its beads, which the protein keyword does not find; and the
    sites of each are kept apart from those of the protein alone."""
    run = _all_atom_run(tmp_path, "1MBN.pdb")
    out = tmp_path / "aa"
    assert main(["traj", "--workdir", str(run), "--model", "martini3", "-o", str(out),
                 "-j", "1", "--receptor", "protein or resname HEM"]) == 0  # fmt: skip
    assert "every frame mapped onto 414 martini3 beads" in capsys.readouterr().out
    assert main(["traj", "--workdir", str(run), "--model", "martini3", "-o", str(out),
                 "-j", "1"]) == 0  # fmt: skip
    said = capsys.readouterr().out
    assert "every frame mapped onto 371 martini3 beads" in said
    assert "sites of every frame from" not in said  # not the receptor's sites again

    from boonza.trajectory import open_writer

    cg_run = tmp_path / "cg"
    cg_run.mkdir()
    s = boonza.load(str(DATA / "1MBN.pdb"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cg = boonza.martinize(s, "protein or resname HEM", forcefield="martini3001",
                              cofactors=True).system()  # fmt: skip
    boonza.save(cg, cg_run / "solvated.dms")
    with open_writer(str(cg_run / "trajectory.dcd"), cg.natoms) as w:
        for _ in range(2):
            w.write(np.asarray(cg.positions, np.float32), None)
    assert main(["traj", "--workdir", str(cg_run), "--model", "martini3", "-o",
                 str(tmp_path / "cg_out"), "-j", "1", "--receptor", "chain A"]) == 0  # fmt: skip
    assert "of 414 receptor beads" in capsys.readouterr().out
    assert main(["structure", str(DATA / "1MBN.pdb"), "--model", "martini3", "-o",
                 str(tmp_path / "one"), "--receptor", "protein or resname HEM"]) == 0  # fmt: skip
    # --selection, the old name, still works
    assert main(["structure", str(DATA / "1MBN.pdb"), "--model", "martini3", "-o",
                 str(tmp_path / "two"), "--selection", "protein"]) == 0  # fmt: skip


def _probes(offset=(0.0, 0.0, 0.0), sequences=("Y", "S", "P"), side_chains=("K", "F", "T")):
    """All-atom probes as an all-atom swim builds them (md.swim), in the probe chain:
    ``sequences`` capped ACE to NME, ``side_chains`` as small molecules, spread out."""
    from boonza.md import swim
    from boonza.pockets.prepare import PROBE_CHAIN

    capped = dict(swim.peptide_library("SingleAminoAcid18"))
    alone = dict(swim.side_chain_library("SingleAminoAcidSideChain18"))
    out = None
    for k, mol in enumerate([capped[q] for q in sequences] + [alone[q] for q in side_chains]):
        mol = mol.copy()
        mol.chains["name"] = np.array([PROBE_CHAIN] * mol.nchains, dtype=object)
        xyz = np.asarray(mol.positions, float)
        mol.positions = xyz - xyz.mean(0) + np.asarray(offset) + [12.0 * k, 0.0, 0.0]
        if out is None:
            out = mol
        else:
            out.append(mol)
    return out


@pytest.mark.slow
@pytest.mark.parametrize("model", ["martini2", "martini3", "sirah"])
def test_all_atom_probes_are_mapped_onto_the_beads_a_swim_gives_them(model):
    """An all-atom swim's probes become the probes a coarse-grained swim of the model
    has: a capped amino acid is its residue's beads -- one BB under Martini, GN, GC and
    GO under SIRAH, nothing of its caps -- where the mapper puts them; a side chain is
    that residue's side-chain beads alone, its first bead averaged without CB where a
    ring has none."""
    s = _probes()
    pids = s.select("chain LIG").ids
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = B.probe_map(s, pids, model)
    names = [str(n) for n in m.cg.atoms["name"]]
    want = [(q, False) for q in "YSP"] + [(q, True) for q in "KFT"]
    templates = list(B._templates(want, model).values())
    assert names == [str(n) for t in templates for n in t.atoms["name"]]
    assert [str(t) for t in m.cg.atoms["type"]] == [
        str(t) for tp in templates for t in tp.atoms["type"]]  # fmt: skip
    backbone = "BB" if model != "sirah" else "GC"
    assert names.count(backbone) == 3  # one per capped amino acid, none of the caps
    xyz = np.asarray(s.positions, float)
    res = np.asarray(s.atoms["residue"])
    first = 0
    for (q, sc), template in zip(want, templates, strict=True):
        n = template.natoms
        beads = m(xyz[pids])[first : first + n]
        if not sc:  # the mapper's own beads of the middle residue, caps or none
            middle = [r for r in range(s.nresidues) if B._letter(s.residues["name"][r]) == q]
            alone = s.clone(np.flatnonzero(np.isin(res, middle)), structure_only=True)
            assert np.abs(beads - B._peptide_beads(alone, model)[0]).max() < 1e-3
        first += n
    assert first == len(m) and np.isfinite(m(xyz[pids])).all()


@pytest.mark.slow
@pytest.mark.parametrize("model", ["martini2", "martini3", "sirah"])
def test_a_side_chain_probe_on_its_amino_acid_has_its_side_chain_beads(model):
    """Put a side-chain probe's atoms where its amino acid's side chain is, and its
    beads are that side chain's, as the mapper places them on the whole residue."""
    from boonza import peptide

    for q in "KLRS":
        s = _probes(sequences=(), side_chains=(q,))
        pids = s.select("chain LIG").ids
        weights, atoms, beads, pep = B._weights(q, model)
        match = B._side_chain_match(B._graph(s, pids), q, model)
        where = {name: a for a, (_, name) in match.items()}
        xyz = np.asarray(s.positions, float)
        pxyz = np.asarray(pep.positions, float)
        for a, name in enumerate(n for _, n in atoms):
            if name in where:
                xyz[where[name]] = pxyz[a]
        s.positions = xyz
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = B.probe_map(s, pids, model)
        whole, names = B._peptide_beads(peptide(q, conformation="extended"), model)
        keep = [k for k, n in enumerate(names) if n not in B._backbone_beads(model)]
        assert [str(n) for n in m.cg.atoms["name"]] == [names[k] for k in keep]
        assert np.abs(m(xyz[pids]) - whole[keep]).max() < 1e-3, q


@pytest.mark.slow
@pytest.mark.parametrize("model", ["martini2", "martini3", "sirah"])
def test_cavity_traj_searches_an_all_atom_swim_with_its_probes_as_beads(model, tmp_path,
                                                                         capsys):  # fmt: skip
    """`cavity traj` on an all-atom swim: the protein and the probes mapped onto the
    model's beads, one system for the view and the hotspots, written out whole."""
    from boonza.trajectory import open_writer

    run = tmp_path / "md"
    run.mkdir()
    s = boonza.load(str(DATA / "1MBN.pdb"))
    s.append(_probes(offset=(0.0, 45.0, 0.0)))
    s.cell = np.diag([120.0, 120.0, 120.0])
    boonza.save(s, run / "solvated.dms")
    rng = np.random.default_rng(3)
    with open_writer(str(run / "trajectory.dcd"), s.natoms) as w:
        for _ in range(3):
            w.write((np.asarray(s.positions) + rng.normal(0, 0.1, (s.natoms, 3)))
                    .astype(np.float32), s.cell)  # fmt: skip
    out = tmp_path / "cavity"
    assert main(["traj", "--workdir", str(run), "--model", model, "-o", str(out),
                 "-j", "1"]) == 0  # fmt: skip
    said = capsys.readouterr().out
    want = [(q, False) for q in "YSP"] + [(q, True) for q in "KFT"]
    n = sum(t.natoms for t in B._templates(want, model).values())
    assert f"{n} beads of the probes, as a {model} swim has them" in said
    assert (out / "pockets.csv").exists() and (out / "timing.json").exists()
